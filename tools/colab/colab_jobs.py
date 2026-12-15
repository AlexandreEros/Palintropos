"""Detached jobs on a Colab runtime, driven through short ``execute_code`` calls.

A held ``execute_code`` call dies at 300 s from Claude's cloud container and
interrupts the code it was running (tools/colab/evidence/colab-http-gpu-2026-12-13).
So long work runs as a detached process on the runtime instead:

* :func:`launch_code` returns Python source that, executed in a kernel, writes
  the job script to ``WORKDIR/<tag>/job.py`` and starts it under a small
  supervisor in a new session (``launch.json`` holds the supervisor's PID).
  The supervisor records the job's PID in ``pid.json`` and, on exit, its
  return code in ``exit.json``; the job's stdout and stderr go to
  ``out.log``. The job runs with ``WORKDIR/<tag>`` as working directory, so
  a job that writes ``status.json`` there has it reported by the poll.
* :func:`poll_code` returns source that prints one ``POLL_JSON {...}`` line:
  whether the supervisor is still alive, the exit record (if any), the job's
  own ``status.json`` (if it writes one) and the tail of its log.
* :func:`parse_poll` reads that line back; :func:`poll_verdict` turns it into
  ``running``, ``exited`` (with the return code) or ``vanished`` (neither alive
  nor exited: the runtime restarted, or the process was killed).

A poller therefore stops as soon as the job ends, however it ends, instead of
polling to a deadline because the job's own status file never appeared.

Everything here is plain text for ``execute_code``; nothing is imported on
the runtime beyond the standard library.
"""

from __future__ import annotations

import json
from typing import Optional

WORKDIR = "/content/jobs"

_SUPERVISOR = r'''
import json, os, subprocess, sys, time
d = sys.argv[1]
t0 = time.time()
with open(os.path.join(d, "out.log"), "ab") as log:
    p = subprocess.Popen([sys.executable, "-u", os.path.join(d, "job.py")] + sys.argv[2:],
                         stdout=log, stderr=subprocess.STDOUT, cwd=d)
    json.dump({"job_pid": p.pid, "supervisor_pid": os.getpid(), "started": t0},
              open(os.path.join(d, "pid.json"), "w"))
    rc = p.wait()
tmp = os.path.join(d, "exit.json.tmp")
json.dump({"returncode": rc, "started": t0, "ended": time.time()}, open(tmp, "w"))
os.replace(tmp, os.path.join(d, "exit.json"))
'''


def job_dir(tag: str, workdir: str = WORKDIR) -> str:
    return f"{workdir}/{tag}"


def launch_code(tag: str, job_source: str, args: Optional[list] = None,
                workdir: str = WORKDIR, env: Optional[dict] = None) -> str:
    """Source that writes ``job_source`` and starts it detached; prints
    ``LAUNCH_JSON {...}`` with the supervisor's PID. Refuses to start a tag
    that already has a job directory with a live or finished job."""
    return f'''
import json, os, subprocess, sys
d = {job_dir(tag, workdir)!r}
if os.path.exists(os.path.join(d, "launch.json")):
    raise RuntimeError("job " + d + " was already launched")
os.makedirs(d, exist_ok=True)
open(os.path.join(d, "job.py"), "w").write({job_source!r})
open(os.path.join(d, "supervisor.py"), "w").write({_SUPERVISOR!r})
env = dict(os.environ); env.update({dict(env or {})!r})
p = subprocess.Popen([sys.executable, os.path.join(d, "supervisor.py"), d] + {list(args or [])!r},
                     start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=open(os.path.join(d, "supervisor.err"), "w"),
                     env=env)
rec = {{"tag": {tag!r}, "dir": d, "supervisor_pid": p.pid}}
json.dump(rec, open(os.path.join(d, "launch.json"), "w"))
print("LAUNCH_JSON " + json.dumps(rec))
'''


def poll_code(tag: str, workdir: str = WORKDIR, tail_chars: int = 1500) -> str:
    """Source that prints one ``POLL_JSON {...}`` line describing the job."""
    return f'''
import json, os
d = {job_dir(tag, workdir)!r}
def _read(name):
    try:
        return json.load(open(os.path.join(d, name)))
    except (OSError, ValueError):
        return None
def _alive(pid):
    try:
        with open(f"/proc/{{pid}}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return False
launch = _read("launch.json") or {{}}
pid = _read("pid.json") or {{}}
try:
    sup_err = open(os.path.join(d, "supervisor.err")).read()[-500:]
except OSError:
    sup_err = None
try:
    tail = open(os.path.join(d, "out.log"), "rb").read()[-{tail_chars}:].decode("utf-8", "replace")
except OSError:
    tail = None
print("POLL_JSON " + json.dumps({{
    "exists": os.path.isdir(d), "launch": launch, "pid": pid,
    "supervisor_alive": bool(launch) and _alive(launch.get("supervisor_pid")),
    "job_alive": bool(pid) and _alive(pid.get("job_pid")),
    "exit": _read("exit.json"), "status": _read("status.json"),
    "supervisor_err": sup_err, "log_tail": tail}}))
'''


def parse_poll(stdout: str) -> Optional[dict]:
    """The ``POLL_JSON`` record in ``stdout``, or ``None``."""
    for line in (stdout or "").splitlines():
        if line.startswith("POLL_JSON "):
            return json.loads(line[len("POLL_JSON "):])
    return None


def poll_verdict(poll: Optional[dict]) -> str:
    """``running``, ``exited``, ``vanished`` or ``unknown`` (no record)."""
    if not poll:
        return "unknown"
    if poll.get("exit") is not None:
        return "exited"
    if poll.get("supervisor_alive") or poll.get("job_alive"):
        return "running"
    # neither process is alive and no exit record: the supervisor died (see
    # ``supervisor_err``), the processes were killed, or the runtime was
    # replaced (then the directory itself is gone)
    return "vanished"
