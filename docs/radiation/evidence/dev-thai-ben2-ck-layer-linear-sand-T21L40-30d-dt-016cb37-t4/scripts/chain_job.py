"""Matched 30-day conductive-sand runs at three time steps, one after another
on one GPU, each watched for numerical health; then the skin-temperature
probe of each completed run, then the compact comparison.

Runs on the Colab runtime as a detached job (tools/colab/colab_jobs.py),
with the checkout colab_run.py prepared. Argument: a JSON spec.
"""
import glob
import json
import os
import subprocess
import sys
import time

spec = json.loads(sys.argv[1])
REPO = spec["repo"]
ENV = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"),
           TROPOI_OPACITY_PATH=os.path.join(REPO, "opacity_cache", "tables"))
HERE = os.getcwd()
status = {"started": time.time(), "runs": {}, "stage": "start"}


def save():
    tmp = os.path.join(HERE, "status.json.tmp")
    json.dump(status, open(tmp, "w"))
    os.replace(tmp, os.path.join(HERE, "status.json"))


def series_of(out):
    found = glob.glob(os.path.join(out, "**", "series.json"), recursive=True)
    if not found:
        return None, None
    try:
        return os.path.dirname(found[0]), json.load(open(found[0]))
    except (OSError, ValueError):
        return os.path.dirname(found[0]), None


def unhealthy(series, limits):
    """The first limit the latest daily sample breaks, or None."""
    for key, bound in limits.items():
        vals = series.get(key) or []
        if vals and (vals[-1] is None or not (abs(vals[-1]) <= bound)):
            return f"{key} = {vals[-1]} beyond {bound}"
    return None


for r in spec["runs"]:
    name = r["name"]
    out = os.path.join(spec["out_base"], name)
    argv = [sys.executable, "-u", "-m", "tropoi.cli.main", "run", spec["definition"]]
    for kv in r["set"]:
        argv += ["--set", kv]
    argv += ["--out", out]
    rec = {"argv": argv[3:], "started": time.time(), "state": "running"}
    status["runs"][name] = rec
    status["stage"] = "run:" + name
    save()
    with open(os.path.join(HERE, f"run-{name}.log"), "ab") as log:
        p = subprocess.Popen(argv, cwd=REPO, env=ENV, stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(5)
            run_dir, series = series_of(out)
            if series:
                rec["run_dir"] = run_dir
                rec["day"] = series["day"][-1]
                rec["last"] = {k: series[k][-1] for k in
                               ("comp_mode", "max_abs_u", "t_min", "t_max",
                                "system_energy_residual") if series.get(k)}
                why = unhealthy(series, spec["limits"])
                if why:
                    rec["stopped_unhealthy"] = why
                    p.terminate()
                    try:
                        p.wait(60)
                    except subprocess.TimeoutExpired:
                        p.kill()
            save()
    rec.update(returncode=p.returncode, ended=time.time(),
               wall_seconds=time.time() - rec["started"],
               state="stopped" if "stopped_unhealthy" in rec else
               ("completed" if p.returncode == 0 else "failed"))
    run_dir, series = series_of(out)
    rec["run_dir"] = run_dir
    save()

# The skin probe replays one day of each completed run from its checkpoint.
for r in spec["runs"]:
    rec = status["runs"][r["name"]]
    if rec["state"] != "completed":
        continue
    status["stage"] = "probe:" + r["name"]
    save()
    probe_out = os.path.join(spec["probe_base"], r["name"])
    with open(os.path.join(HERE, f"probe-{r['name']}.log"), "ab") as log:
        rc = subprocess.run([sys.executable, "-u", os.path.join(HERE, "probe.py"),
                             rec["run_dir"], probe_out, str(spec["probe_day"])],
                            cwd=HERE, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
    rec["probe_returncode"] = rc
    save()

status["stage"] = "compare"
save()
with open(os.path.join(HERE, "compare.log"), "ab") as log:
    rc = subprocess.run([sys.executable, "-u", os.path.join(HERE, "compare.py"),
                         json.dumps({n: status["runs"][n].get("run_dir") for n in status["runs"]}),
                         spec["compare_out"]],
                        cwd=HERE, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
status["compare_returncode"] = rc
status["stage"] = "done"
status["ended"] = time.time()
save()
