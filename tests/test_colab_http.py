"""Failure reporting of the direct Colab HTTPS client (tools/colab/).

The client must not report success when the code it ran raised, when a
streamed response ended before its reply, or when a runtime could not be
released; and a detached job that dies must be seen as ended by its poller.
The failure shapes are those recorded on 2026-12-13
(tools/colab/evidence/colab-http-gpu-2026-12-13/run2/transcript_held.jsonl):
progress notifications followed by a broken stream, and a reply whose
``structuredContent`` carries a ``KeyboardInterrupt``.

No network and no Google credentials: the client takes a fake session.
"""
from __future__ import annotations

import importlib
import json
import pathlib
import sys
import textwrap
import time

import pytest

COLAB = pathlib.Path(__file__).resolve().parents[1] / "tools" / "colab"


@pytest.fixture(scope="module")
def ch():
    sys.path.insert(0, str(COLAB))
    try:
        yield importlib.import_module("colab_http")
    finally:
        sys.path.remove(str(COLAB))


@pytest.fixture(scope="module")
def jobs():
    sys.path.insert(0, str(COLAB))
    try:
        yield importlib.import_module("colab_jobs")
    finally:
        sys.path.remove(str(COLAB))


# -- a scripted stand-in for google.auth's AuthorizedSession -----------------


class StreamBroken(Exception):
    """Stands in for requests' ChunkedEncodingError."""


class FakeResponse:
    def __init__(self, status, ctype, text="", events=(), break_after=False):
        self.status_code = status
        self.headers = {"content-type": ctype}
        self.text = text
        self._events = events
        self._break = break_after

    def iter_lines(self, decode_unicode=True):
        for m in self._events:
            yield "data: " + json.dumps(m)
            yield ""
        if self._break:
            raise StreamBroken("Response ended prematurely")


class FakeSession:
    """Answers JSON-RPC by method, and ``tools/call`` by tool name, with the
    handler's FakeResponse; records the tool calls it saw."""

    def __init__(self, tools):
        self.tools = tools
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None, stream=None):
        body = json
        if body["method"] == "initialize":
            return reply_json(body, {"serverInfo": {"name": "fake"}})
        if body["method"].startswith("notifications/"):
            return FakeResponse(202, "application/json", "")
        name = body["params"]["name"]
        self.calls.append(name)
        return self.tools[name](body)


def reply_json(body, result, status=200):
    return FakeResponse(status, "application/json; charset=UTF-8",
                        json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result}))


def progress(i):
    return {"jsonrpc": "2.0", "method": "notifications/progress",
            "params": {"progressToken": "held-0", "progress": i}}


def tool_ok(structured):
    return {"content": [{"type": "text", "text": json.dumps(structured)}],
            "structuredContent": structured, "isError": False}


KEYBOARD_INTERRUPT = {
    "executionCount": 1, "stdout": "held 30s\nheld 60s\n",
    "executionError": {"name": "KeyboardInterrupt", "traceback": [
        "-----", "KeyboardInterrupt                         Traceback (most recent call last)",
        "KeyboardInterrupt: "]}}


def client(ch, tools):
    return ch.ColabHttp(quota_project="proj-x", session=FakeSession(tools))


# -- finding 1: code that raised is a failure ---------------------------------


def test_execution_error_is_a_failure_with_its_own_exit_status(ch):
    c = client(ch, {"execute_code": lambda b: reply_json(b, tool_ok(KEYBOARD_INTERRUPT))})
    res = c.call("execute_code", {"code": "..."})
    assert res.has_reply and not res.is_error        # the call itself worked
    assert res.execution_error["name"] == "KeyboardInterrupt"
    assert res.failed
    assert ch.exit_status(res) == 3
    s = res.summary()
    assert s["execution_error"].startswith("KeyboardInterrupt")


def test_clean_execution_succeeds(ch):
    c = client(ch, {"execute_code": lambda b: reply_json(
        b, tool_ok({"executionCount": 1, "stdout": "1\n"}))})
    res = c.call("execute_code", {"code": "print(1)"})
    assert not res.failed and ch.exit_status(res) == 0
    assert res.summary()["execution_error"] is None


def test_cli_exit_status(ch, monkeypatch, capsys):
    tools = {"execute_code": lambda b: reply_json(b, tool_ok(KEYBOARD_INTERRUPT))}
    real = ch.ColabHttp
    monkeypatch.setattr(ch, "ColabHttp", lambda *a, **k: real("proj-x", session=FakeSession(tools)))
    assert ch.main(["call", "execute_code", '{"code": "x"}']) == 3
    err = capsys.readouterr().err
    assert "KeyboardInterrupt" in err and "proj-x" not in err


# -- finding 2: a stream that ends before the reply is a failure --------------


def test_progress_then_broken_stream_is_an_error(ch):
    c = client(ch, {"execute_code": lambda b: FakeResponse(
        200, "text/event-stream", events=[progress(i) for i in range(9)], break_after=True)})
    res = c.call("execute_code", {"code": "..."})
    assert not res.has_reply and res.message == {}
    assert len(res.notifications) == 9 and res.sse_events == 9
    assert res.is_error and res.failed and ch.exit_status(res) == 1
    assert "StreamBroken" in res.error_text


def test_stream_without_reply_is_an_error_even_without_exception(ch):
    c = client(ch, {"execute_code": lambda b: FakeResponse(
        200, "text/event-stream", events=[progress(0)])})
    res = c.call("execute_code", {"code": "..."})
    assert res.is_error and "without a reply" in res.error_text


def test_reply_then_broken_stream_keeps_the_reply(ch):
    def handler(b):
        reply = {"jsonrpc": "2.0", "id": b["id"],
                 "result": tool_ok({"executionCount": 2, "stdout": "ok"})}
        return FakeResponse(200, "text/event-stream",
                            events=[progress(0), reply], break_after=True)
    res = client(ch, {"execute_code": handler}).call("execute_code", {"code": "..."})
    assert res.has_reply and not res.failed
    assert res.transport_error and "StreamBroken" in res.transport_error
    assert res.structured["stdout"] == "ok"


def test_reply_to_another_request_is_not_taken(ch):
    other = {"jsonrpc": "2.0", "id": "someone-else", "result": tool_ok({"stdout": "no"})}
    res = client(ch, {"execute_code": lambda b: FakeResponse(
        200, "text/event-stream", events=[other])}).call("execute_code", {})
    assert res.is_error and res.structured == {}


def test_http_error_body_is_an_error(ch):
    body = {"error": {"code": 403, "message": "requires a quota project",
                      "status": "PERMISSION_DENIED"}}
    res = client(ch, {"list_runtimes": lambda b: FakeResponse(
        403, "application/json", json.dumps(body))}).call("list_runtimes")
    assert res.is_error and "quota project" in res.error_text


# -- finding 4: a runtime is released only when it is confirmed gone ----------


def runtimes(names):
    return lambda b: reply_json(b, tool_ok({"runtimes": [{"name": n} for n in names]}))


def failing_tool(text="UNAVAILABLE"):
    return lambda b: reply_json(b, {"content": [{"type": "text", "text": text}],
                                    "isError": True})


def test_release_reports_exhausted_delete_retries(ch):
    c = client(ch, {"delete_runtime": failing_tool(),
                    "list_runtimes": runtimes(["runtimes/r-1"])})
    rel = c.release_runtime("runtimes/r-1", attempts=3, wait_s=0)
    assert rel["released"] is False and rel["deleted_at"] is None
    assert rel["listed"] is True and len(rel["attempts"]) == 3
    assert c.session.calls == ["delete_runtime"] * 3 + ["list_runtimes"]


def test_release_confirmed(ch):
    c = client(ch, {"delete_runtime": lambda b: reply_json(b, tool_ok({})),
                    "list_runtimes": runtimes(["runtimes/other"])})
    rel = c.release_runtime("runtimes/r-1", wait_s=0)
    assert rel["released"] is True and rel["deleted_at"] is not None
    assert rel["listed"] is False and len(rel["attempts"]) == 1


@pytest.mark.parametrize("listing", [runtimes(["runtimes/r-1"]), failing_tool("list failed")])
def test_release_not_confirmed(ch, listing):
    c = client(ch, {"delete_runtime": lambda b: reply_json(b, tool_ok({})),
                    "list_runtimes": listing})
    rel = c.release_runtime("runtimes/r-1", wait_s=0)
    assert rel["released"] is False and rel["deleted_at"] is None


def test_validation_driver_exits_4_when_the_runtime_stays(ch, monkeypatch, tmp_path):
    """Driver: create a T4, crash in the GPU check, fail to delete -> status 4,
    no deletion time, and the runtime named in the summary."""
    sys.path.insert(0, str(COLAB))
    try:
        drv = importlib.import_module("colab_http_gpu_validation")
    finally:
        sys.path.remove(str(COLAB))
    spec = {"runtimeSpecs": [{"key": {"accelerator": "T4", "shape": "SHAPE_STANDARD"},
                              "eligible": True}]}

    class Interrupted(BaseException):   # escapes the client, like Ctrl-C or SIGTERM
        pass

    def boom(b):
        raise Interrupted("stopped during the GPU check")
    tools = {"list_runtime_specs": lambda b: reply_json(b, tool_ok(spec)),
             "create_runtime": lambda b: reply_json(b, tool_ok({"name": "runtimes/r-9"})),
             "execute_code": boom,
             "delete_runtime": failing_tool(),
             "list_runtimes": runtimes(["runtimes/r-9"])}
    real = ch.ColabHttp
    monkeypatch.setattr(drv, "ColabHttp", lambda q, log_path=None: real(
        q, log_path=log_path, session=FakeSession(tools)))
    monkeypatch.setattr(drv, "colab_usage", lambda: {})
    monkeypatch.setattr(ch.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["drv", str(tmp_path), "--quota-project", "proj-x"])
    assert drv.main() == 4
    S = json.loads((tmp_path / "summary.json").read_text())
    assert S["runtime"]["name"] == "runtimes/r-9"
    assert "deleted" not in S["runtime"] and "estimated_cu" not in S
    assert S["runtime"]["release"]["released"] is False
    assert S["runtime"]["release"]["listed"] is True


# -- finding 3: detached jobs, run here with this interpreter ----------------


def run_job(jobs, tmp_path, tag, source, wait=30.0):
    work = str(tmp_path / "jobs")
    exec(compile(jobs.launch_code(tag, source, workdir=work), "<launch>", "exec"), {})
    t0 = time.time()
    while True:
        poll = capture(jobs.poll_code(tag, workdir=work))
        verdict = jobs.poll_verdict(poll)
        if verdict != "running" or time.time() - t0 > wait:
            return verdict, poll
        time.sleep(0.1)


def capture(code):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<poll>", "exec"), {})
    return json.loads(buf.getvalue().split("POLL_JSON ", 1)[1])


def test_detached_job_that_finishes(jobs, tmp_path):
    src = textwrap.dedent("""
        import json
        print("hello")
        json.dump({"state": "done", "x": 1}, open("status.json", "w"))
    """)
    verdict, poll = run_job(jobs, tmp_path, "ok", src)
    assert verdict == "exited" and poll["exit"]["returncode"] == 0
    assert poll["status"] == {"state": "done", "x": 1} and "hello" in poll["log_tail"]


def test_detached_job_that_dies_at_import_is_seen_at_once(jobs, tmp_path):
    """The old driver polled to its deadline when the job could not import
    CuPy; the supervisor's exit record ends the polling instead."""
    verdict, poll = run_job(jobs, tmp_path, "noimport", "import cupy_is_not_installed_here\n")
    assert verdict == "exited" and poll["exit"]["returncode"] != 0
    assert poll["status"] is None and "ModuleNotFoundError" in poll["log_tail"]


def test_detached_job_running_then_killed_is_vanished(jobs, tmp_path):
    import os
    import signal
    work = str(tmp_path / "jobs")
    exec(compile(jobs.launch_code("slow", "import time\ntime.sleep(60)\n", workdir=work),
                 "<launch>", "exec"), {})
    for _ in range(100):
        poll = capture(jobs.poll_code("slow", workdir=work))
        if poll["pid"]:
            break
        time.sleep(0.05)
    assert jobs.poll_verdict(poll) == "running"
    os.killpg(os.getpgid(poll["launch"]["supervisor_pid"]), signal.SIGKILL)
    for _ in range(100):
        poll = capture(jobs.poll_code("slow", workdir=work))
        if jobs.poll_verdict(poll) != "running":
            break
        time.sleep(0.05)
    assert jobs.poll_verdict(poll) == "vanished"


def test_a_tag_is_launched_once(jobs, tmp_path):
    work = str(tmp_path / "jobs")
    exec(compile(jobs.launch_code("once", "pass\n", workdir=work), "<l>", "exec"), {})
    with pytest.raises(RuntimeError, match="already launched"):
        exec(compile(jobs.launch_code("once", "pass\n", workdir=work), "<l>", "exec"), {})


def test_poll_verdicts(jobs):
    assert jobs.poll_verdict(None) == "unknown"
    assert jobs.poll_verdict({"exit": {"returncode": 0}}) == "exited"
    assert jobs.poll_verdict({"exit": None, "supervisor_alive": True}) == "running"
    assert jobs.poll_verdict({"exit": None, "exists": False}) == "vanished"


# numpy-backed stand-ins for CuPy and PyTorch, enough for the GPU job's calls
FAKE_CUPY = '''
import numpy as np
float32 = np.float32
class _Rng:
    def __init__(self, seed): self.g = np.random.default_rng(seed)
    def standard_normal(self, shape, dtype): return self.g.standard_normal(shape).astype(dtype)
class random:
    default_rng = _Rng
class linalg:
    norm = staticmethod(np.linalg.norm)
class _Dev:
    def synchronize(self): pass
class cuda:
    Device = _Dev
asnumpy = np.asarray
'''

FAKE_TORCH = '''
import numpy as np
float32 = np.float32
class T(np.ndarray):
    def cpu(self): return self
    def numpy(self): return np.asarray(self)
class Generator:
    def __init__(self, device): self.g = None
    def manual_seed(self, s): self.g = np.random.default_rng(s); return self
def randn(shape, generator, device, dtype):
    return generator.g.standard_normal(shape).astype(dtype).view(T)
class linalg:
    norm = staticmethod(np.linalg.norm)
class cuda:
    synchronize = staticmethod(lambda: None)
class _M: allow_tf32 = True
class backends:
    class cuda:
        matmul = _M
'''


@pytest.mark.parametrize("fake", ["cupy", "torch"])
def test_gpu_validation_job_runs_with_either_framework(jobs, tmp_path, fake):
    """The detached GPU job uses CuPy, else PyTorch, like the GPU check."""
    sys.path.insert(0, str(COLAB))
    try:
        drv = importlib.import_module("colab_http_gpu_validation")
    finally:
        sys.path.remove(str(COLAB))
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / f"{fake}.py").write_text(FAKE_CUPY if fake == "cupy" else FAKE_TORCH)
    if fake == "torch":
        (lib / "cupy.py").write_text("raise ImportError('no cupy here')\n")
    src = f"import sys; sys.path.insert(0, {str(lib)!r})\n" + drv.BG_JOB.format(
        tag="t", seconds=0, markdir=str(tmp_path))
    verdict, poll = run_job(jobs, tmp_path, f"gpu-{fake}", src, wait=60)
    assert verdict == "exited", poll
    assert poll["exit"]["returncode"] == 0, poll["log_tail"]
    st = poll["status"]
    assert st["state"] == "done" and st["backend"] == fake
    assert st["final_check_rel_error"] < 1e-5
    marks = (tmp_path / "launches_bg_t.log").read_text().splitlines()
    assert [m.split()[0] for m in marks] == ["start", "end"]


# -- the run driver (tools/colab/colab_run.py) against a local stand-in runtime --


@pytest.fixture(scope="module")
def run_driver():
    sys.path.insert(0, str(COLAB))
    try:
        yield importlib.import_module("colab_run")
    finally:
        sys.path.remove(str(COLAB))


class LocalRuntime:
    """Answers ``execute_code`` by running the code in a fresh interpreter
    here, and the runtime-management calls from a list; ``chunk_faults``
    corrupts that many file chunks before answering honestly."""

    def __init__(self, cwd, chunk_faults=0, keep_listed=False):
        self.cwd = cwd
        self.chunk_faults = chunk_faults
        self.keep_listed = keep_listed
        self.live = []
        self.calls = []

    def call(self, tool, arguments=None, timeout=None):
        import subprocess
        from types import SimpleNamespace
        self.calls.append(tool)
        structured, failed = {}, False
        if tool == "create_runtime":
            # the endpoint's shape (it refuses a top-level runtimeSpec)
            assert set(arguments) == {"requestId", "runtime"}
            assert arguments["runtime"]["runtimeSpec"]["variant"] == "VARIANT_GPU"
            structured = {"name": "runtimes/local-1"}
            self.live.append("runtimes/local-1")
        elif tool == "execute_code":
            p = subprocess.run([sys.executable, "-c", arguments["code"]], cwd=self.cwd,
                               capture_output=True, text=True, timeout=120)
            out = p.stdout
            if self.chunk_faults and out.startswith("CHUNK "):
                self.chunk_faults -= 1
                out = out[:-10] + "AAAAAAAAA\n"
            structured = {"stdout": out, "stderr": p.stderr}
            failed = p.returncode != 0
        elif tool == "delete_runtime":
            if not self.keep_listed:
                self.live = [n for n in self.live if n != arguments["name"]]
        elif tool == "list_runtimes":
            structured = {"runtimes": [{"name": n} for n in self.live]}
        return SimpleNamespace(structured=structured, failed=failed, is_error=failed,
                               execution_error={"x": 1} if failed else None,
                               execution_error_text=structured.get("stderr", ""),
                               error_text="", summary=lambda: {"tool": tool})


def _driver(run_driver, ch, tmp_path, **kw):
    runtime = LocalRuntime(str(tmp_path), **kw)

    class Client:
        call = staticmethod(runtime.call)

        def release_runtime(self, name):
            return ch.ColabHttp.release_runtime(self, name, attempts=1, wait_s=0)

    d = run_driver.Driver(str(tmp_path / "state"), client=Client(),
                          workdir=str(tmp_path / "jobs"))
    return d, runtime


def _repository(tmp_path):
    """A git repository with a stand-in ``tropoi.cli.main`` that writes its
    arguments and a binary file into the run directory it is given."""
    import subprocess
    repo = tmp_path / "origin"
    (repo / "src" / "tropoi" / "cli").mkdir(parents=True)
    (repo / "src" / "tropoi" / "__init__.py").write_text("")
    (repo / "src" / "tropoi" / "cli" / "__init__.py").write_text("")
    (repo / "src" / "tropoi" / "cli" / "main.py").write_text(textwrap.dedent("""
        import json, os, sys
        out = sys.argv[sys.argv.index("--out") + 1]
        os.makedirs(os.path.join(out, "states"), exist_ok=True)
        json.dump({"argv": sys.argv[1:], "opacity": os.environ["TROPOI_OPACITY_PATH"]},
                  open(os.path.join(out, "series.json"), "w"))
        open(os.path.join(out, "states", "state.npy"), "wb").write(os.urandom(200_000))
    """))
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "stand-in"], check=True)
    return repo, subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()


def test_run_driver_launches_polls_fetches_and_releases(run_driver, ch, tmp_path, monkeypatch):
    monkeypatch.setattr(run_driver, "CHUNK", 64 * 1024)
    monkeypatch.setattr(run_driver, "QUOTA_WAIT_S", 0.0)
    d, runtime = _driver(run_driver, ch, tmp_path, chunk_faults=2)
    d.create()
    repo, commit = _repository(tmp_path)
    out = str(tmp_path / "remote-runs")
    d.launch("t1", commit, ["run", "dev", "--out", out], [], repository=str(repo),
             checkout=str(tmp_path / "checkout"))
    for _ in range(200):
        p = d.poll("t1")
        if p["verdict"] != "running":
            break
        time.sleep(0.05)
    assert p["verdict"] == "exited", p["poll"]["log_tail"]
    assert p["poll"]["exit"]["returncode"] == 0
    stages = [s["stage"] for s in p["poll"]["status"]["stages"]]
    assert stages == ["checkout", "versions", "run", "done"]
    files = d.fetch(out, str(tmp_path / "local"))
    assert sorted(f["path"] for f in files) == ["series.json", "states/state.npy"]
    for f in files:
        local = tmp_path / "local" / f["path"]
        assert local.read_bytes() == (pathlib.Path(out) / f["path"]).read_bytes()
    assert runtime.chunk_faults == 0            # both corrupted chunks were refetched
    rel = d.release(1.32)
    assert rel["released"] and d.state["estimated_cu"] >= 0.0
    with pytest.raises(SystemExit):
        d.runtime                                # released: nothing more is sent to it


def test_run_driver_reports_a_runtime_it_could_not_release(run_driver, ch, tmp_path):
    d, _ = _driver(run_driver, ch, tmp_path, keep_listed=True)
    d.create()
    rel = d.release(1.32)
    assert not rel["released"] and rel["listed"] is True
    assert d.state["released"] is None and "estimated_cu" not in d.state
