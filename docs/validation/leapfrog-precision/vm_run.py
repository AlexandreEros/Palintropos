"""The T4 session of the precision study of the native leapfrog step.

    colab exec -s SESSION -f vm_run.py --env COMMIT=<commit>     # start
    colab exec -s SESSION -f vm_run.py                           # progress

/content/up holds the inputs: ``parent.tgz`` (THAI Ben 2 run C, days 915-976),
``tables.tgz`` (its opacity tables), ``argv-base.json`` (its command line) and
``hs.npz`` (hs-T42L20-prod-002, step 144000). Everything runs from one clone at
COMMIT. The timed parts run alone; the rest two at a time after them. Return codes
go to ``outcomes.json``; a failure does not stop the rest. Every run through the
public command line logs its complete command first (``cli.py``).
"""
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

W, UP = pathlib.Path("/content/w"), "/content/up"
OUT, RUNS, TREE = W / "out", W / "runs", W / "tree"
REPO = "https://github.com/AlexandreEros/Palintropos"
ID = "dev-thai-ben2-ck-layer-linear-sand"
PARENT = f"{W}/parent/{ID}-9899fb49/checkpoints/checkpoint-s000109800.npz"
COMMIT = os.environ.get("COMMIT")

#: cli.py ben2|hs NAME PRECISION DAYS|SEED [CHECKPOINT to continue from [UNTIL]]
CLI = f'''import glob, json, os, shlex, subprocess, sys
case, name, precision, what, *more = sys.argv[1:]
new = ['integration.precision="' + precision + '"'] if precision != "double" else []


def flat(doc, path=""):
    for k, v in doc.items():
        if isinstance(v, dict):
            yield from flat(v, path + k + ".")
        else:
            yield path + k + "=" + json.dumps(v)


me = [sys.executable, "-u", "-W", "ignore", "-m", "tropoi.cli.main"]
if case == "hs":        # hs-T42L20-prod-002's settings, every key of the document written out
    sets = ['integration.step="720 s"', 'integration.damping_scheme="centred"',
            "initial.seed=" + what, *new,
            # what the document leaves to the defaults
            'discretization.grid="latlon"', 'discretization.product_quadrature="fine"',
            "discretization.batched_transforms=true", "integration.t_ref=300.0",
            "integration.raw_nu=0.1", "integration.raw_alpha=0.53",
            "integration.hyperdiffusion_order=4", 'integration.hyperdiffusion_efold="0.1 d"',
            "initial.perturbation_amplitude=1e-06", "initial.perturbation_lmin=1",
            "initial.perturbation_lmax=8", "output.keep_checkpoints=3"]
    ask = [*me, "run", "held-suarez", "--show-config", *[x for s in sets for x in ("--set", s)]]
    doc = json.loads(subprocess.run(ask, capture_output=True, text=True, check=True).stdout)
    doc = {{k: v for k, v in doc["document"].items() if k not in ("model", "schema", "description")}}
    a = [*me, "run", "held-suarez", *[x for s in flat(doc) for x in ("--set", s)],
         "--keep-intermediates"]
else:                   # run C's own command line; the ground's Newton limit as the no-op change
    a = json.load(open("{UP}/argv-base.json"))
    a[a.index('time.duration="976 d"')] = 'time.duration="' + what + ' d"'
    a[a.index("surface.newton_max_iterations=50")] = "surface.newton_max_iterations=51"
    start = ["--continue-from", *glob.glob(more[0])] if more else ["--fork-from", "{PARENT}"]
    a = [*me, *a, *[x for s in new for x in ("--set", s)], "--no-capsule", *start,
         *[x for u in more[1:] for x in ("--until", u + " d")]]
a += ["--out", "{RUNS}/" + name]
print(shlex.join(a), flush=True)
os.execv(a[0], a)
'''
MODES = ("double", "mixed", "single")


def phases():
    py = f"{sys.executable} -W ignore"
    cli = f"{sys.executable} {W}/cli.py"
    ab = f"{py} tools/colab/precision_ab.py {OUT}"
    hs, ben2 = f"hs {UP}/hs.npz", f"ben2 {PARENT} {UP}/argv-base.json"
    t = f"{py} -m pytest -q -p no:cacheprovider"
    seed = 20260927                 # that of hs-T42L20-prod-002 and of the runs of #182
    trace = []
    for m in MODES:
        trace += [(f"nsys-{m}", f"nsys profile -t cuda --capture-range=cudaProfilerApi "
                   f"--capture-range-end=stop -f true -o {W}/nsys-{m} {ab}/trace-{m}.json {hs} "
                   f"--parts trace --mode {m}"),
                  (f"kernels-{m}", f"nsys stats -q -r cuda_gpu_kern_sum -f csv "
                   f"-o {OUT}/kernels-{m} {W}/nsys-{m}.nsys-rep")]
    return [
        ([("ab-hs", f"{ab}/ab-hs.json {hs} --steps 3600 --samples 40"),
          ("ab-ben2", f"{ab}/ab-ben2.json {ben2} --steps 1200"), *trace,
          *[(f"hs-{m}-1", f"{cli} hs hs-{m}-1 {m} {seed}") for m in MODES],
          *[(f"ben2-{m}-5d", f"{cli} ben2 ben2-{m}-5d {m} 920") for m in MODES],
          # stopped by hand after day 945 (mixed); a double one was cancelled at its start
          *[(f"ben2-{m}", f"{cli} ben2 ben2-{m} {m} 975") for m in ("single", "mixed")]], 1),
        ([*[(f"ben2-{m}-continued", f"{cli} ben2 ben2-{m}-continued {m} 975 "
             f"'{RUNS}/ben2-{m}/*/checkpoints/checkpoint-s000{step}.npz' {until}")
            for m, step, until in (("mixed", 112800, 945), ("single", 116400, ""))],
          ("tests-precision", f"{t} tests/test_leapfrog_precision.py tests/test_precision_option.py"),
          ("tests-step", f"{t} tests/test_leapfrog_native.py tests/test_semi_implicit.py "
                         "tests/test_pe_tendency.py"),
          ("tests-hs", f"{t} tests/test_held_suarez_experiment.py tests/test_held_suarez_scheme.py "
                       "tests/test_held_suarez_forcing.py"),
          ("tests-radiative", f"{t} tests/test_radiative_dynamical.py tests/test_radiative_spinup.py "
                              "tests/test_continuation.py tests/test_fork.py")], 2)]


def setup():
    def sh(c):
        subprocess.run(c, shell=True, check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sh(f"mkdir -p {W}/parent {W}/tables && tar xzf {UP}/parent.tgz -C {W}/parent && "
       f"tar xzf {UP}/tables.tgz -C {W}/tables && git clone -q {REPO} {TREE} && cd {TREE} && "
       f"git checkout -q {COMMIT} && "
       f"{sys.executable} setup.py -q build_ext --inplace > {W}/build.log 2>&1")
    (W / "cli.py").write_text(CLI)
    sh(f"(sha256sum {PARENT} {UP}/hs.npz; git -C {TREE} rev-parse HEAD; git -C {TREE} status --short;"
       "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; nproc;"
       f"{sys.executable} -c 'import cupy,numpy,sys;print(cupy.__version__,numpy.__version__,sys.version)')"
       f" > {OUT}/environment.txt")


def work():
    setup()
    done = {}

    def one(item):
        name, cmd = item
        env = dict(os.environ, PYTHONPATH="src:.", TROPOI_OPACITY_PATH=f"{W}/tables")
        t = time.time()
        with open(OUT / f"{name}.log", "w") as log:
            rc = subprocess.run(["bash", "-c", cmd], cwd=TREE, env=env, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        done[name] = {"command": cmd, "returncode": rc, "seconds": round(time.time() - t, 1)}
        (OUT / "outcomes.json").write_text(json.dumps(done, indent=1))
    for items, width in phases():
        with ThreadPoolExecutor(width) as pool:
            list(pool.map(one, items))
    (W / "all.done").touch()


if __name__ == "__main__":
    if "--work" in sys.argv:
        work()
    elif COMMIT and not W.exists():
        W.mkdir()
        me = W / "vm_run.py"
        me.write_text(pathlib.Path(__file__).read_text() if "__file__" in globals() else In[-1])   # noqa: F821
        subprocess.Popen([sys.executable, str(me), "--work"], start_new_session=True,
                         stdout=open(W / "driver.log", "w"), stderr=subprocess.STDOUT)
        print("started", COMMIT)
    else:
        f = OUT / "outcomes.json"
        for k, v in (json.loads(f.read_text()) if f.exists() else {}).items():
            print(k, v["returncode"], v["seconds"])
        print(sorted(p.name for p in W.glob("*.done")), (W / "driver.log").read_text()[-600:])
