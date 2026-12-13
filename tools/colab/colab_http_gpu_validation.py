"""GPU validation of the direct Colab HTTPS route (tools/colab/colab_http.py).

Provisions the smallest eligible NVIDIA GPU runtime (T4 preferred), then:

1. runs ``nvidia-smi`` and an FP32 matrix product on the GPU with CuPy
   (PyTorch if CuPy is missing), synchronized, timed with CUDA events, and
   checked against a float64 NumPy reference computed on the runtime's CPU;
2. in parallel, for longer than the endpoint's 600 s call limit:
   a. the documented mechanism: one ``execute_code`` call held open in a
      named session with a fixed ``executionId`` (and a progress token),
      reattached by repeating the identical call whenever the response stream
      ends, until the job reports completion or an error;
   b. a GPU job launched as a detached process on the runtime by one short
      call, then polled with short calls until it writes its result;
   each job appends to a marker file on start and on end, so launches can be
   counted afterwards;
3. deletes the runtime, always: in a ``finally`` block, also on SIGTERM.

    python tools/colab/colab_http_gpu_validation.py OUT_DIR \
        --quota-project PROJECT [--long-seconds 660]

OUT_DIR receives ``summary.json`` (results, timings, attempts, polls),
``nvidia-smi.txt``, the GPU check's output, and ``transcript*.jsonl``: every
JSON-RPC request and response (with the arrival time of each streamed event),
runtime tokens and the project ID redacted.
Compute-unit use is estimated from the rate ``colab usage`` (the official
Colab CLI) reports while the runtime is assigned, times the runtime's
lifetime; the CLI is optional.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colab_http import ColabHttp, _redact  # noqa: E402

PREFERENCE = [("T4", "SHAPE_STANDARD"), ("T4", "SHAPE_HIGHMEM"),
              ("L4", "SHAPE_STANDARD"), ("G4", "SHAPE_STANDARD")]

GPU_CHECK = r'''
import json, platform, subprocess, time
import numpy as np
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
info = {"python": platform.python_version(), "numpy": np.__version__,
        "gpu_query": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                     "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()}
n, reps = 4096, 5
rng = np.random.default_rng(20261213)
A = rng.standard_normal((n, n), dtype=np.float32)
B = rng.standard_normal((n, n), dtype=np.float32)
try:
    import cupy as xp
    info.update(framework="cupy", cupy=xp.__version__,
                cuda_runtime=xp.cuda.runtime.runtimeGetVersion(),
                cuda_driver=xp.cuda.runtime.driverGetVersion(),
                device=xp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    dA, dB = xp.asarray(A), xp.asarray(B)
    dC = dA @ dB; xp.cuda.Device().synchronize()            # warm-up (cuBLAS init)
    ms = []
    for _ in range(reps):
        s, e = xp.cuda.Event(), xp.cuda.Event()
        s.record(); dC = dA @ dB; e.record(); e.synchronize()
        ms.append(xp.cuda.get_elapsed_time(s, e))
    t = time.perf_counter(); dC = dA @ dB; xp.cuda.Device().synchronize()
    info["wall_ms_synchronized"] = 1e3 * (time.perf_counter() - t)
    C = xp.asnumpy(dC)
except ImportError:
    import torch as xp
    info.update(framework="torch", torch=xp.__version__, cuda_runtime=xp.version.cuda,
                device=xp.cuda.get_device_name(0))
    xp.backends.cuda.matmul.allow_tf32 = False
    dA, dB = xp.from_numpy(A).cuda(), xp.from_numpy(B).cuda()
    dC = dA @ dB; xp.cuda.synchronize()
    ms = []
    for _ in range(reps):
        s, e = xp.cuda.Event(enable_timing=True), xp.cuda.Event(enable_timing=True)
        s.record(); dC = dA @ dB; e.record(); e.synchronize(); ms.append(s.elapsed_time(e))
    t = time.perf_counter(); dC = dA @ dB; xp.cuda.synchronize()
    info["wall_ms_synchronized"] = 1e3 * (time.perf_counter() - t)
    C = dC.cpu().numpy()
t = time.perf_counter(); R = A.astype(np.float64) @ B.astype(np.float64)
info["cpu_float64_reference_s"] = time.perf_counter() - t
D = C.astype(np.float64) - R
info.update(op=f"float32 matmul {n}x{n} @ {n}x{n}", gpu_ms_cuda_events=ms,
            gpu_ms_median=float(np.median(ms)),
            tflops_median=2 * n**3 / (np.median(ms) * 1e-3) / 1e12,
            rel_frobenius_error=float(np.linalg.norm(D) / np.linalg.norm(R)),
            max_abs_error=float(np.abs(D).max()),
            max_abs_reference=float(np.abs(R).max()),
            finite=bool(np.isfinite(C).all()))
print("RESULT_JSON " + json.dumps(info))
'''

HELD_JOB = r'''
import os, time
MARK = "/content/launches_held_{eid}.log"
with open(MARK, "a") as f:
    f.write(f"start {{time.time():.3f}} pid={{os.getpid()}}\n")
t0 = time.time()
while time.time() - t0 < {seconds}:
    time.sleep(30)
    print(f"held {{time.time() - t0:.0f}}s", flush=True)
with open(MARK, "a") as f:
    f.write(f"end {{time.time():.3f}}\n")
print("HELD_DONE", round(time.time() - t0, 1), flush=True)
'''

BG_JOB = r'''
import json, os, time
import numpy as np, cupy as cp
TAG = "{tag}"
MARK, STATUS = f"/content/launches_bg_{{TAG}}.log", f"/content/bg_{{TAG}}.status.json"
def status(**kw):
    with open(STATUS + ".tmp", "w") as f:
        json.dump(kw, f)
    os.replace(STATUS + ".tmp", STATUS)
with open(MARK, "a") as f:
    f.write(f"start {{time.time():.3f}} pid={{os.getpid()}}\n")
t0 = time.time(); n = 2048; it = 0; last = t0
x = cp.random.default_rng(7).standard_normal((n, n), dtype=cp.float32)
y = x / cp.linalg.norm(x)
while time.time() - t0 < {seconds}:
    y = x @ y
    y /= cp.linalg.norm(y)                      # power iteration on the GPU
    it += 1
    if it % 50 == 0:
        cp.cuda.Device().synchronize()
        if time.time() - last >= 60:
            last = time.time()
            status(state="running", seconds=last - t0, iterations=it)
cp.cuda.Device().synchronize()
gpu_seconds = time.time() - t0
# check the device arithmetic once more at the end, against float64 on the CPU
m = 1024
A = cp.random.default_rng(11).standard_normal((m, m), dtype=cp.float32)
B = cp.random.default_rng(12).standard_normal((m, m), dtype=cp.float32)
C = cp.asnumpy(A @ B); cp.cuda.Device().synchronize()
R = cp.asnumpy(A).astype(np.float64) @ cp.asnumpy(B).astype(np.float64)
rel = float(np.linalg.norm(C - R) / np.linalg.norm(R))
with open(MARK, "a") as f:
    f.write(f"end {{time.time():.3f}} iterations={{it}}\n")
status(state="done", seconds=gpu_seconds, iterations=it,
       growth_factor_last_step=float(cp.linalg.norm(x @ y)), final_check_rel_error=rel)
'''

LAUNCH = r'''
import subprocess, sys
path = "/content/bg_{tag}.py"
open(path, "w").write({code!r})
p = subprocess.Popen([sys.executable, path], start_new_session=True,
                     stdout=open("/content/bg_{tag}.out", "w"), stderr=subprocess.STDOUT)
print("LAUNCHED pid", p.pid)
'''

POLL = r'''
import json, os
st = "/content/bg_{tag}.status.json"
print("POLL " + (open(st).read() if os.path.exists(st) else "{{}}"))
print("OUT_TAIL " + open("/content/bg_{tag}.out").read()[-500:].replace("\n", " | "))
'''

VERIFY = r'''
import glob
for p in sorted(glob.glob("/content/launches_*.log")):
    lines = open(p).read().splitlines()
    print(p, "starts=%d ends=%d" % (sum(l.startswith("start") for l in lines),
                                    sum(l.startswith("end") for l in lines)))
    print("\n".join(lines))
'''


def colab_usage() -> dict:
    try:
        out = subprocess.run(["colab", "usage"], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception as exc:
        return {"error": str(exc)}
    d = {}
    for line in out.splitlines():
        if line.startswith("Current balance:"):
            d["balance_cu"] = float(line.split(":")[1].split()[0])
        elif line.startswith("Usage rate:"):
            d["rate_cu_per_h"] = float(line.split(":")[1].split("/")[0])
        elif line.startswith("Active assignments:"):
            d["active_assignments"] = int(line.split(":")[1])
    d["t"] = time.time()
    return d


def sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--quota-project")
    ap.add_argument("--long-seconds", type=int, default=660)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    client = ColabHttp(a.quota_project, log_path=os.path.join(a.out, "transcript.jsonl"))
    S: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "endpoint": "https://colaboratory.googleapis.com/mcp",
               "scripts_sha256": {f: sha256(os.path.join(here, f)) for f in
                                  ("colab_http.py", "colab_http_gpu_validation.py")},
               "args": {"long_seconds": a.long_seconds}, "usage": {"before": colab_usage()}}

    def note(msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    def save():
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(_redact(S, (client.quota_project or "",)), f, indent=1)

    def on_term(signum, frame):
        raise SystemExit(f"signal {signum}")
    signal.signal(signal.SIGTERM, on_term)

    runtime = None
    try:
        S["server"] = client.initialize().get("serverInfo")
        specs = client.call("list_runtime_specs").structured.get("runtimeSpecs", [])
        eligible = {(s["key"]["accelerator"], s["key"]["shape"]) for s in specs if s.get("eligible")}
        S["eligible_gpu_specs"] = sorted(f"{acc}/{sh}" for acc, sh in eligible if acc != "NONE")
        S["create_attempts"] = []
        for acc, shape in PREFERENCE:
            if (acc, shape) not in eligible:
                continue
            req = {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": {
                "variant": "VARIANT_GPU", "accelerator": acc, "shape": shape}}}
            for _ in range(3):  # identical retry waits on a creation in progress
                t = time.time()
                res = client.call("create_runtime", req)
                S["create_attempts"].append({"spec": f"{acc}/{shape}", "t": t, **res.summary()})
                transient = res.transport_error or any(
                    k in res.error_text for k in ("DEADLINE_EXCEEDED", "UNAVAILABLE"))
                if not (res.is_error and transient):
                    break
            if not res.is_error and res.structured.get("name"):
                runtime = res.structured["name"]
                S["runtime"] = {"name": runtime, "spec": f"{acc}/{shape}",
                                "version": res.structured.get("version"),
                                "create_started": t, "ready": time.time()}
                break
        save()
        if not runtime:
            note("no GPU runtime could be created")
            return 2
        note(f"runtime {runtime} {S['runtime']['spec']} ready in "
             f"{S['runtime']['ready'] - S['runtime']['create_started']:.1f}s")
        S["usage"]["assigned"] = colab_usage()

        # 1. nvidia-smi and a verified GPU matmul
        session = f"{runtime}/sessions/validation"
        res = client.call("execute_code", {"session": session, "executionId": str(uuid.uuid4()),
                                           "code": GPU_CHECK})
        out = res.structured.get("stdout", "")
        open(os.path.join(a.out, "gpu_check_stdout.txt"), "w").write(out)
        open(os.path.join(a.out, "nvidia-smi.txt"), "w").write(out.split("RESULT_JSON")[0])
        S["gpu_check"] = {"call": res.summary(),
                          "executionError": res.structured.get("executionError"),
                          "stderr": res.structured.get("stderr")}
        for line in out.splitlines():
            if line.startswith("RESULT_JSON "):
                S["gpu_check"]["result"] = json.loads(line[len("RESULT_JSON "):])
        save()
        note(f"gpu check: {json.dumps(S['gpu_check'].get('result'))[:400]}")

        # 2a. documented mechanism: a held call, reattached (own client and transcript)
        held_client = ColabHttp(a.quota_project,
                                log_path=os.path.join(a.out, "transcript_held.jsonl"))
        eid = str(uuid.uuid4())
        held_args = {"session": f"{runtime}/sessions/held", "executionId": eid,
                     "code": HELD_JOB.format(eid=eid, seconds=a.long_seconds)}
        held = S["held_call"] = {"executionId": eid, "attempts": [], "submitted": time.time()}
        deadline = time.time() + a.long_seconds + 300

        def run_held():
            i = 0
            while time.time() < deadline:
                res = held_client.call("execute_code", held_args, timeout=900,
                                       progress_token=f"held-{i}")
                sc = res.structured
                held["attempts"].append({"attempt": i, "ended": time.time(), **res.summary(),
                                         "executionCount": sc.get("executionCount"),
                                         "executionError": (sc.get("executionError") or {}).get("name"),
                                         "stdout_tail": (sc.get("stdout") or "")[-300:]})
                note(f"held attempt {i}: {json.dumps(held['attempts'][-1])[:400]}")
                if sc.get("executionError") or "HELD_DONE" in (sc.get("stdout") or ""):
                    held["outcome"] = "error" if sc.get("executionError") else "done"
                    return
                i += 1
                if res.transport_error is None:
                    time.sleep(30)
            held["outcome"] = "deadline"
        th = threading.Thread(target=run_held, daemon=True)
        th.start()

        # 2b. detached GPU job, launched by one short call and polled with short calls
        tag = uuid.uuid4().hex[:12]
        bg = S["background_job"] = {"tag": tag, "polls": []}
        res = client.call("execute_code", {"session": f"{runtime}/sessions/launcher",
                                           "executionId": str(uuid.uuid4()),
                                           "code": LAUNCH.format(tag=tag, code=BG_JOB.format(
                                               tag=tag, seconds=a.long_seconds))})
        bg["launch"] = {**res.summary(), "stdout": res.structured.get("stdout")}
        bg["launched"] = time.time()
        note(f"background launch: {json.dumps(bg['launch'])[:300]}")
        bg_deadline = time.time() + a.long_seconds + 300
        while time.time() < bg_deadline:
            time.sleep(60)
            res = client.call("execute_code", {"session": f"{runtime}/sessions/poll",
                                               "executionId": str(uuid.uuid4()),
                                               "code": POLL.format(tag=tag)})
            out = res.structured.get("stdout") or ""
            stat = {}
            for line in out.splitlines():
                if line.startswith("POLL "):
                    stat = json.loads(line[5:])
            bg["polls"].append({"t": time.time(), "elapsed_s": round(res.elapsed, 2),
                                "is_error": res.is_error, "error": res.error_text[:300] or None,
                                "status": stat})
            save()
            note(f"poll: {json.dumps(bg['polls'][-1])[:300]}")
            if stat.get("state") == "done":
                bg["result"] = stat
                break
        bg["completed"] = bg.get("result") is not None
        th.join(timeout=max(0, deadline - time.time()) + 60)

        # 3. count launches
        res = client.call("execute_code", {"session": session, "executionId": str(uuid.uuid4()),
                                           "code": VERIFY})
        S["launch_markers"] = res.structured.get("stdout")
        save()
        note(f"launch markers:\n{S['launch_markers']}")
        return 0
    except BaseException as exc:
        S["exception"] = f"{type(exc).__name__}: {exc}"
        note(S["exception"])
        return 1
    finally:
        if runtime:
            for _ in range(3):
                res = client.call("delete_runtime", {"name": runtime, "allowMissing": True})
                if not res.is_error:
                    break
            S["runtime"]["deleted"] = time.time()
            S["runtime"]["delete_call"] = res.summary()
            S["runtime"]["lifetime_s"] = S["runtime"]["deleted"] - S["runtime"]["create_started"]
            left = client.call("list_runtimes").structured.get("runtimes", [])
            S["runtimes_left_after_delete"] = [r.get("name") for r in left]
            rate = S["usage"].get("assigned", {}).get("rate_cu_per_h")
            if rate is not None:
                S["estimated_cu"] = rate * S["runtime"]["lifetime_s"] / 3600
            note(f"deleted {runtime}; lifetime {S['runtime']['lifetime_s']:.0f}s; "
                 f"left: {S['runtimes_left_after_delete']}; est. CU {S.get('estimated_cu')}")
        S["usage"]["after"] = colab_usage()
        S["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()


if __name__ == "__main__":
    sys.exit(main())
