"""Detached job on the runtime: wait for the run's job to exit, then reduce.

    argument: JSON {"repo", "run_job_dir", "run_out", "reduce_py", "out"}

Writes status.json in its own job directory; the reduction's log is
reduce.log there.
"""
import glob
import json
import os
import subprocess
import sys
import time

spec = json.loads(sys.argv[1])
ENV = dict(os.environ, PYTHONPATH=os.path.join(spec["repo"], "src"),
           TROPOI_OPACITY_PATH=os.path.join(spec["repo"], "opacity_cache", "tables"))
HERE = os.getcwd()
status = {"started": time.time(), "stage": "waiting"}


def save():
    json.dump(status, open(os.path.join(HERE, "status.json.tmp"), "w"))
    os.replace(os.path.join(HERE, "status.json.tmp"), os.path.join(HERE, "status.json"))


save()
while not os.path.exists(os.path.join(spec["run_job_dir"], "exit.json")):
    time.sleep(30)
run_dirs = [os.path.dirname(p) for p in
            glob.glob(os.path.join(spec["run_out"], "**", "config.json"), recursive=True)]
status.update(stage="reducing", run_dirs=run_dirs)
save()
if not run_dirs:
    status.update(stage="no_run_directory", ended=time.time())
    save()
    sys.exit(2)
with open(os.path.join(HERE, "reduce.log"), "ab") as log:
    rc = subprocess.run([sys.executable, "-u", spec["reduce_py"], run_dirs[0], spec["out"]],
                        cwd=spec["repo"], env=ENV, stdout=log,
                        stderr=subprocess.STDOUT).returncode
status.update(stage="done", returncode=rc, ended=time.time())
save()
