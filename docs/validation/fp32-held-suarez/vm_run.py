"""T4 driver of the FP32 Held-Suarez study (one Colab runtime).

Clones the branch at COMMIT, then runs the phases in order in a detached
process: ``colab exec -f vm_run.py`` starts it, a second call prints progress.
Timed phases (bench, loop, trace) run alone; the others two at a time. Every
command's return code goes to ``outcomes.json``; a failure does not stop the
rest. After it has finished, a call with another COMMIT checks that commit out
and runs the follow-up: each stepper alone for 16 s with the GPU clock, and the
traces again after a warm-up (the first ones ran at idle clocks).
``/content/up/ckpt.npz`` is checkpoint-s000144000 of hs-T42L20-prod-002.
"""
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

COMMIT = os.environ.get("COMMIT", "")
W = pathlib.Path("/content/fp32")
OUT = W / "out"
M = "python -W ignore -m tools.fp32_held_suarez.measure"
CK = "--checkpoint /content/up/ckpt.npz"
FP32 = ["cast32", "32/32/none", "32/32/constant", "32/32/profile", "64/32/none", "64/32/profile"]


def slug(v):
    return v.replace("/", "-")


def phases():
    bench = [("bench-T42L20", f"{M} bench {OUT}/bench-T42L20.json {CK} --rounds 15 --variants "
              "production,cast32,64/64/profile,32/32/profile,32/32/none,64/32/profile"),
             ("bench-T85L20", f"{M} bench {OUT}/bench-T85L20.json --grid T85L20 --rounds 5 --block 30"),
             ("bench-T127L20", f"{M} bench {OUT}/bench-T127L20.json --grid T127L20 --rounds 5 --block 20")]
    loops = ["production", "cast32", "64/64/profile", "32/32/profile", "64/32/profile"]
    loop = [(f"loop-{i}-{slug(v)}", f"{M} climate {OUT}/loop-{i}-{slug(v)}.json --variant {v} --days 20")
            for i, v in enumerate(loops + loops[::-1])]
    trace = []
    for v in ["production", "cast32", "64/64/profile", "32/32/profile", "64/32/profile"]:
        n = slug(v)
        trace += [(f"nsys-{n}", f"nsys profile -t cuda --capture-range=cudaProfilerApi "
                   f"--capture-range-end=stop -f true -o {W}/nsys-{n} {M} trace {OUT}/trace-{n}.json {CK} --variant {v}"),
                  (f"stats-{n}", f"nsys stats -q -r cuda_gpu_kern_sum -f csv -o {OUT}/stats-{n} {W}/nsys-{n}.nsys-rep")]
    short = [("tests", "python -W ignore -m pytest -q -p no:cacheprovider tests/test_fp32_held_suarez.py"),
             ("budget", f"{M} budget {OUT}/budget.json {CK}"),
             ("steperror", f"{M} steperror {OUT}/steperror.json {CK} --samples 40"),
             ("adiabatic", f"{M} adiabatic {OUT}/adiabatic.json {CK} --days 10"),
             ("divergence", f"{M} divergence {OUT}/divergence.json {CK} --days 30")]
    climate = [(f"climate-{slug(v)}", f"{M} climate {OUT}/climate-{slug(v)}.json --variant {v} --days 1200")
               for v in ["64/64/profile", "cast32", "32/32/none", "32/32/profile", "32/32/constant",
                         "64/32/profile", "64/64/none"]]
    return [("bench", bench, 1), ("loop", loop, 1), ("trace", trace, 1), ("short", short, 2),
            ("climate", climate, 2)]


def followup():
    items = []
    for v in ["production", "cast32", "64/64/profile", "32/32/profile", "64/32/profile"]:
        n = slug(v)
        items += [(f"sustained-{n}", f"{M} sustained {OUT}/sustained-{n}.json {CK} --variant {v}"),
                  (f"warm-nsys-{n}", f"nsys profile -t cuda --capture-range=cudaProfilerApi "
                   f"--capture-range-end=stop -f true -o {W}/warm-{n} {M} trace {OUT}/warm-trace-{n}.json {CK} --variant {v}"),
                  (f"warm-stats-{n}", f"nsys stats -q -r cuda_gpu_kern_sum -f csv -o {OUT}/warm-stats-{n} {W}/warm-{n}.nsys-rep")]
    return [("followup", items, 1)]


def work():
    env = dict(os.environ, PYTHONPATH="src:.")
    again = "--followup" in sys.argv
    record = OUT / "outcomes.json"
    done = json.loads(record.read_text()) if again else {}

    def one(item):
        name, cmd = item
        t = time.time()
        with open(OUT / f"{name}.log", "w") as log:
            rc = subprocess.run(cmd, shell=True, cwd=W / "repo", env=env, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        done[name] = {"command": cmd, "returncode": rc, "seconds": round(time.time() - t, 1)}
        record.write_text(json.dumps(done, indent=1))
    for phase, items, width in (followup() if again else phases()):
        with ThreadPoolExecutor(width) as pool:
            list(pool.map(one, items))
        (W / f"{phase}.done").touch()
    (W / "all.done").touch()


if __name__ == "__main__":
    if "--work" in sys.argv:
        work()
    elif not W.exists():
        OUT.mkdir(parents=True)
        subprocess.run(["git", "clone", "-q", "https://github.com/AlexandreEros/Palintropos", str(W / "repo")],
                       check=True)
        subprocess.run(["git", "-C", str(W / "repo"), "checkout", "-q", COMMIT], check=True)
        script = W / "repo/docs/validation/fp32-held-suarez/vm_run.py"
        info = subprocess.run("git -C /content/fp32/repo rev-parse HEAD; sha256sum /content/up/ckpt.npz; "
                              "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; nproc; "
                              "python -c 'import cupy,numpy,sys;print(cupy.__version__,numpy.__version__,sys.version)'",
                              shell=True, capture_output=True, text=True).stdout
        (OUT / "environment.txt").write_text(info)
        print(info)
        subprocess.Popen([sys.executable, str(script), "--work"], start_new_session=True,
                         stdout=open(W / "driver.log", "w"), stderr=subprocess.STDOUT)
    elif COMMIT and (W / "all.done").exists() and not (W / "followup.log").exists():
        subprocess.run(["git", "-C", str(W / "repo"), "fetch", "-q"], check=True)
        subprocess.run(["git", "-C", str(W / "repo"), "checkout", "-q", COMMIT], check=True)
        subprocess.Popen([sys.executable, str(W / "repo/docs/validation/fp32-held-suarez/vm_run.py"),
                          "--work", "--followup"], start_new_session=True,
                         stdout=open(W / "followup.log", "w"), stderr=subprocess.STDOUT)
        print("follow-up started at", COMMIT)
    else:
        f = OUT / "outcomes.json"
        for k, v in (json.loads(f.read_text()) if f.exists() else {}).items():
            print(k, v["returncode"], v["seconds"])
        print(sorted(p.name for p in W.glob("*.done")), (W / "driver.log").read_text()[-500:])
