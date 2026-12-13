"""Run a ``tropoi run`` experiment on a Colab GPU from a cloud session, over HTTPS.

Every step is one short ``execute_code`` call (tools/colab/colab_http.py), so
nothing is held open past the 300 s at which such calls are cut off; the run
itself is a detached job on the runtime (tools/colab/colab_jobs.py). The
local state (the runtime's name, when it was created and released, what was
launched and fetched) lives in ``STATE_DIR/runtime.json``, so each step is a
separate command that can be repeated after a lost connection.

    python tools/colab/colab_run.py STATE_DIR create [--accelerator T4]
    python tools/colab/colab_run.py STATE_DIR launch TAG --commit SHA \\
        [--opacity CASE ...] [--module pytest] -- run EXPERIMENT [arguments ...]
    python tools/colab/colab_run.py STATE_DIR poll TAG
    python tools/colab/colab_run.py STATE_DIR fetch REMOTE_DIR LOCAL_DIR
    python tools/colab/colab_run.py STATE_DIR exec 'print(1)'
    python tools/colab/colab_run.py STATE_DIR release

``launch`` writes a job that (i) clones ``AlexandreEros/Palintropos`` at the
full commit ``SHA`` into /content/Palintropos (once), (ii) for each
``--opacity CASE`` fetches the pinned SOCRATES spectral files and imports
that case's k-table (tools/radiation/opacity), (iii) runs
``python -m tropoi.cli.main ARGS`` (or ``--module``, e.g. pytest) from the checkout with ``PYTHONPATH=src``
and ``TROPOI_OPACITY_PATH`` set, and reports each stage in its
``status.json``. The packages are Colab's own (NumPy, SciPy, CuPy); the
versions are printed at the start of the job's log.

``fetch`` copies every file under ``REMOTE_DIR`` back in base64 chunks
printed by ``execute_code``, checks each file's SHA-256 against the one
computed on the runtime, and writes ``fetch-manifest.json`` (path, size,
SHA-256) in ``LOCAL_DIR``.

``release`` deletes the runtime and confirms it is no longer listed; it
exits with status 4 if it cannot confirm that. The compute-unit estimate it
prints is the runtime's lifetime times the rate given with
``--cu-per-hour`` (1.32 for a standard T4, as ``colab usage`` reported on
2026-12-13); it is an estimate, not a reading of the account.

Needs ``COLAB_QUOTA_PROJECT`` and the Colab CLI's credential
(``~/.config/colab-cli/adc.json``); run with the CLI's interpreter
(``/opt/colab-cli/bin/python -I``). Exit statuses: 0 ok, 1 a call failed,
3 the code raised on the runtime, 4 the runtime may not be released.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colab_http import ColabHttp  # noqa: E402
import colab_jobs  # noqa: E402

REPOSITORY = "https://github.com/AlexandreEros/Palintropos.git"
OPACITY = {
    # case: (fetch_socrates set, import_socrates case)
    "thai_ben2": ("core", "thai_ben2"),
    "thai_ben2_shortwave": ("shortwave", "thai_ben2_shortwave"),
    "thai_ben1": ("core", "thai_ben1"),
    "thai_ben1_shortwave": ("shortwave", "thai_ben1_shortwave"),
}
CHUNK = 3 * 1024 * 1024     # bytes of file per execute_code call (4 MiB of base64)
ATTEMPTS = 8                # per chunk: corrupted output, or the per-minute call quota
QUOTA_WAIT_S = 20.0         # after an HTTP 429 'Execute Code requests per minute per user'

JOB = r'''
import json, os, subprocess, sys, time
spec = json.loads(sys.argv[1])
status = {"stage": "start", "started": time.time(), "stages": []}
def stage(name, **extra):
    status["stages"].append({"stage": name, "t": time.time(), **extra})
    status["stage"] = name
    tmp = "status.json.tmp"
    json.dump(status, open(tmp, "w"))
    os.replace(tmp, "status.json")
def run(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)
repo, commit = spec["checkout"], spec["commit"]
stage("checkout")
if not os.path.isdir(os.path.join(repo, ".git")):
    run(["git", "clone", "-q", spec["repository"], repo])
run(["git", "-C", repo, "fetch", "-q", "origin", commit])
run(["git", "-C", repo, "checkout", "-q", "--detach", commit])
head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
assert head == commit, (head, commit)
import numpy, scipy
try:
    import cupy
    versions = {"cupy": cupy.__version__, "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion()}
except Exception as exc:
    versions = {"cupy": repr(exc)}
try:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
except OSError as exc:
    gpu = repr(exc)
versions.update(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__,
                gpu=gpu)
print("VERSIONS " + json.dumps(versions), flush=True)
stage("versions", **versions)
if spec.get("build_native"):
    # the CPU libraries a source tree used through PYTHONPATH needs
    # (tropoi.numerics.native.build); the .so files are ignored by git
    stage("build_native")
    run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=repo)
tables = os.path.join(repo, "opacity_cache", "tables")
for fetch_set, case in spec["opacity"]:
    stage("opacity:" + case)
    run([sys.executable, "-I", "tools/radiation/opacity/fetch_socrates.py", "--set", fetch_set],
        cwd=repo)
    # not -I: the importer needs tropoi from the checkout (PYTHONPATH); the
    # spectral files it reads are data in their own directory
    run([sys.executable, "tools/radiation/opacity/import_socrates.py", "--case", case],
        cwd=repo, env=dict(os.environ, PYTHONPATH=os.path.join(repo, "src")))
env = dict(os.environ, PYTHONPATH=os.path.join(repo, "src"), TROPOI_OPACITY_PATH=tables)
stage("run", argv=spec["argv"])
t0 = time.time()
rc = subprocess.run([sys.executable, "-u", "-m", spec.get("module", "tropoi.cli.main")]
                    + spec["argv"],
                    cwd=repo, env=env).returncode
stage("done", returncode=rc, run_seconds=time.time() - t0)
sys.exit(rc)
'''

MANIFEST = r'''
import hashlib, json, os
root = {root!r}
files = []
for d, _, names in os.walk(root):
    for n in sorted(names):
        p = os.path.join(d, n)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        files.append({{"path": os.path.relpath(p, root), "size": os.path.getsize(p),
                       "sha256": h.hexdigest()}})
print("MANIFEST_JSON " + json.dumps(sorted(files, key=lambda f: f["path"])))
'''

CHUNK_CODE = r'''
import base64, hashlib
with open({path!r}, "rb") as f:
    f.seek({offset})
    b = f.read({size})
print("CHUNK " + hashlib.sha256(b).hexdigest() + " " + base64.b64encode(b).decode())
'''


class Driver:
    def __init__(self, state_dir: str, client=None, workdir: str = colab_jobs.WORKDIR):
        self.workdir = workdir
        self.dir = pathlib.Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "runtime.json"
        self.state = (json.loads(self.state_path.read_text())
                      if self.state_path.exists() else {})
        self.client = client or ColabHttp(log_path=str(self.dir / "transcript.jsonl"))

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True))
        os.replace(tmp, self.state_path)

    @property
    def runtime(self) -> str:
        name = self.state.get("runtime")
        if not name or self.state.get("released"):
            raise SystemExit("no live runtime in " + str(self.state_path))
        return name

    def create(self, accelerator: str = "T4", shape: str = "SHAPE_STANDARD") -> dict:
        if self.state.get("runtime") and not self.state.get("released"):
            raise SystemExit(f"{self.state['runtime']} is already live; release it first")
        spec = {"variant": "VARIANT_GPU", "accelerator": accelerator, "shape": shape}
        res = self.client.call("create_runtime", {"requestId": str(uuid.uuid4()),
                                                  "runtime": {"runtimeSpec": spec}})
        if res.failed or not res.structured.get("name"):
            print(json.dumps(res.summary(), indent=1), file=sys.stderr)
            raise SystemExit(1)
        self.state = {"runtime": res.structured["name"], "spec": spec,
                      "created": time.time(), "released": None, "jobs": {}, "fetched": []}
        self.save()
        return self.state

    def execute(self, code: str, session: str = "driver"):
        """One ``execute_code`` call; a refusal for the per-minute call quota
        (HTTP 429) is waited out and the call repeated, up to ATTEMPTS times."""
        for attempt in range(ATTEMPTS):
            res = self.client.call("execute_code", {
                "session": f"{self.runtime}/sessions/{session}",
                "executionId": str(uuid.uuid4()), "code": code}, timeout=280)
            if "Quota exceeded" not in (getattr(res, "error_text", "") or ""):
                break
            time.sleep(QUOTA_WAIT_S)
        return res

    def launch(self, tag: str, commit: str, argv: list, opacity: list, *,
               repository: str = REPOSITORY, checkout: str = "/content/Palintropos",
               module: str = "tropoi.cli.main", build_native: bool = False) -> dict:
        if len(commit) != 40:
            raise SystemExit("--commit must be a full 40-hex commit")
        spec = {"repository": repository, "checkout": checkout, "commit": commit,
                "opacity": [list(OPACITY[c]) for c in opacity], "argv": list(argv),
                "module": module, "build_native": bool(build_native)}
        res = self.execute(colab_jobs.launch_code(tag, JOB, [json.dumps(spec)],
                                                  workdir=self.workdir), session="launcher")
        if res.failed:
            print(json.dumps(res.summary(), indent=1), file=sys.stderr)
            raise SystemExit(3 if res.execution_error else 1)
        self.state.setdefault("jobs", {})[tag] = {"spec": spec, "launched": time.time()}
        self.save()
        return spec

    def poll(self, tag: str) -> dict:
        res = self.execute(colab_jobs.poll_code(tag, workdir=self.workdir, tail_chars=3000),
                           session="poll")
        poll = colab_jobs.parse_poll(res.structured.get("stdout") or "")
        verdict = colab_jobs.poll_verdict(poll)
        rec = {"t": time.time(), "verdict": verdict,
               "status": (poll or {}).get("status"), "exit": (poll or {}).get("exit")}
        job = self.state.setdefault("jobs", {}).setdefault(tag, {})
        job["last_poll"] = rec
        self.save()
        return {"verdict": verdict, "poll": poll, "call": res.summary()}

    def fetch(self, remote: str, local: str, session: str = "fetch") -> list:
        """``session``: the kernel session the reads run in; a fresh name
        starts a fresh kernel (one that has stopped answering, as one did
        on 2026-12-13 after some 20 MB of output, can be left behind)."""
        res = self.execute(MANIFEST.format(root=remote), session=session)
        if res.failed:
            print(json.dumps(res.summary(), indent=1), file=sys.stderr)
            raise SystemExit(3 if res.execution_error else 1)
        line = next(x for x in res.structured["stdout"].splitlines()
                    if x.startswith("MANIFEST_JSON "))
        files = json.loads(line[len("MANIFEST_JSON "):])
        out = pathlib.Path(local)
        for f in files:
            target = out / f["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and _sha256(target) == f["sha256"]:
                continue
            h = hashlib.sha256()
            with open(target.with_suffix(target.suffix + ".part"), "wb") as w:
                for offset in range(0, max(f["size"], 1), CHUNK):
                    code = CHUNK_CODE.format(path=f"{remote}/{f['path']}", offset=offset,
                                             size=CHUNK)
                    for attempt in range(ATTEMPTS):
                        r = self.execute(code, session=session)
                        line = next((x for x in (r.structured.get("stdout") or "").splitlines()
                                     if x.startswith("CHUNK ")), None)
                        if line:
                            _, digest, data = line.split(" ", 2)
                            b = base64.b64decode(data)
                            if hashlib.sha256(b).hexdigest() == digest:
                                break
                        if attempt == ATTEMPTS - 1:
                            raise SystemExit(f"chunk {offset} of {f['path']} failed: "
                                             f"{json.dumps(r.summary())[:500]}")

                    w.write(b)
                    h.update(b)
            if h.hexdigest() != f["sha256"]:
                raise SystemExit(f"{f['path']}: SHA-256 differs after transfer")
            os.replace(target.with_suffix(target.suffix + ".part"), target)
        (out / "fetch-manifest.json").write_text(json.dumps(
            {"remote": remote, "runtime": self.state.get("runtime"), "files": files},
            indent=1))
        self.state.setdefault("fetched", []).append(
            {"remote": remote, "local": str(out), "t": time.time(), "files": len(files),
             "bytes": sum(f["size"] for f in files)})
        self.save()
        return files

    def release(self, cu_per_hour: float) -> dict:
        name = self.state.get("runtime")
        if not name:
            raise SystemExit("no runtime recorded")
        rel = self.client.release_runtime(name)
        if rel["released"]:
            self.state["released"] = rel["deleted_at"]
            hours = (rel["deleted_at"] - self.state["created"]) / 3600.0
            self.state["lifetime_hours"] = hours
            self.state["estimated_cu"] = hours * cu_per_hour
            self.state["cu_per_hour_assumed"] = cu_per_hour
        self.state["release"] = rel
        self.save()
        return rel


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("state_dir")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--accelerator", default="T4")
    c.add_argument("--shape", default="SHAPE_STANDARD")
    la = sub.add_parser("launch")
    la.add_argument("tag")
    la.add_argument("--commit", required=True)
    la.add_argument("--opacity", action="append", default=[], choices=sorted(OPACITY))
    la.add_argument("--build-native", action="store_true",
                    help="build the native CPU libraries in place first (setup.py build_ext)")
    la.add_argument("--module", default="tropoi.cli.main",
                    help="the module run with ARGS (default tropoi.cli.main; pytest for tests)")
    la.add_argument("argv", nargs=argparse.REMAINDER)
    p = sub.add_parser("poll")
    p.add_argument("tag")
    f = sub.add_parser("fetch")
    f.add_argument("remote")
    f.add_argument("local")
    f.add_argument("--session", default="fetch")
    e = sub.add_parser("exec")
    e.add_argument("code")
    r = sub.add_parser("release")
    r.add_argument("--cu-per-hour", type=float, default=1.32)
    a = ap.parse_args(argv)
    d = Driver(a.state_dir)
    if a.cmd == "create":
        print(json.dumps(d.create(a.accelerator, a.shape), indent=1))
    elif a.cmd == "launch":
        args = a.argv[1:] if a.argv[:1] == ["--"] else a.argv
        print(json.dumps(d.launch(a.tag, a.commit, args, a.opacity, module=a.module,
                                  build_native=a.build_native), indent=1))
    elif a.cmd == "poll":
        out = d.poll(a.tag)
        print(json.dumps({"verdict": out["verdict"], **(out["poll"] or {})}, indent=1))
        return 0 if out["poll"] else 1
    elif a.cmd == "fetch":
        files = d.fetch(a.remote, a.local, a.session)
        print(f"{len(files)} files, {sum(x['size'] for x in files)} bytes, SHA-256 checked")
    elif a.cmd == "exec":
        res = d.execute(a.code)
        print(res.structured.get("stdout", ""), end="")
        if res.structured.get("stderr"):
            print(res.structured["stderr"], file=sys.stderr, end="")
        if res.failed:
            print(res.execution_error_text or res.error_text, file=sys.stderr)
            return 3 if res.execution_error else 1
    elif a.cmd == "release":
        rel = d.release(a.cu_per_hour)
        print(json.dumps({k: rel.get(k) for k in ("name", "released", "listed",
                                                    "runtimes_left", "list_error")}, indent=1))
        if not rel["released"]:
            print(f"RUNTIME NOT RELEASED: {rel['name']}", file=sys.stderr)
            return 4
        print(f"lifetime {d.state['lifetime_hours']:.3f} h, estimated "
              f"{d.state['estimated_cu']:.2f} CU at {a.cu_per_hour} CU/h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
