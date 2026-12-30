"""The T4 session of the native leapfrog evidence: `main` against this branch.

    colab exec -s SESSION -f vm_run.py --env COMMIT=<branch commit>     # start
    colab exec -s SESSION -f vm_run.py                                  # progress

/content/up holds the inputs: ``parent.tgz`` (THAI Ben 2 run C, days 915-976),
``tables.tgz`` (its opacity tables), ``argv-base.json`` (its command line) and
``hs.npz`` (hs-T42L20-prod-002, step 144000). Two trees are cloned: ``main``
(0f90889) and ``branch``. The timed parts run alone; the tests run two at a
time after them. Return codes go to ``outcomes.json``; a failure does not stop
the rest.
"""
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

W, UP = pathlib.Path("/content/w"), "/content/up"
OUT = W / "out"
REPO = "https://github.com/AlexandreEros/Palintropos"
PARENT = f"{W}/parent/dev-thai-ben2-ck-layer-linear-sand-9899fb49/checkpoints/checkpoint-s000109800.npz"
COMMIT = os.environ.get("COMMIT")


def fork(tree):
    """Days 915-920 through the public command line, all physics on (the log
    starts with the full command)."""
    return f"cd {W}/{tree} && {sys.executable} {W}/fork.py {W}/run-{tree}"


FORK = f"""import json, os, shlex, sys
a = json.load(open('{UP}/argv-base.json'))
a[a.index('time.duration="976 d"')] = 'time.duration="920 d"'
a = [sys.executable, '-u', '-m', 'tropoi.cli.main', *a, '--no-capsule',
     '--fork-from', '{PARENT}', '--out', sys.argv[1]]
print(shlex.join(a), flush=True)
os.execv(a[0], a)
"""


def phases():
    ab = f"cd {W}/branch && {sys.executable} -W ignore tools/colab/leapfrog_ab.py {OUT}"
    t = f"cd {W}/branch && {sys.executable} -W ignore -m pytest -q -p no:cacheprovider"
    return [
        ([("fork-main", fork("main")), ("fork-branch", fork("branch")),
          ("ab-hs", f"{ab}/ab-hs.json hs {UP}/hs.npz --steps 3600"),
          ("ab-ben2", f"{ab}/ab-ben2.json ben2 {PARENT} {UP}/argv-base.json --steps 600"),
          ("fork-main-2", fork("main").replace("run-main", "run-main-2")),
          ("fork-branch-2", fork("branch").replace("run-branch", "run-branch-2"))], 1),
        ([("tests-leapfrog", f"{t} tests/test_leapfrog_native.py"),
          ("tests-pe", f"{t} tests/test_semi_implicit.py tests/test_pe_tendency.py"),
          ("tests-hs", f"{t} tests/test_held_suarez_experiment.py tests/test_held_suarez_scheme.py "
                       "tests/test_held_suarez_forcing.py"),
          ("tests-radiative", f"{t} tests/test_radiative_dynamical.py tests/test_radiative_spinup.py "
                              "tests/test_continuation.py tests/test_fork.py")], 2)]


def setup():
    def sh(c):
        subprocess.run(c, shell=True, check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sh(f"mkdir -p {W}/parent {W}/tables && tar xzf {UP}/parent.tgz -C {W}/parent && "
       f"tar xzf {UP}/tables.tgz -C {W}/tables && git clone -q {REPO} {W}/repo")
    for tree, commit in (("main", "0f90889"), ("branch", COMMIT)):
        sh(f"git -C {W}/repo worktree add -q --detach {W}/{tree} {commit} && cd {W}/{tree} && "
           f"{sys.executable} setup.py -q build_ext --inplace > {W}/build-{tree}.log 2>&1")
    (W / "fork.py").write_text(FORK)
    sh(f"(sha256sum {PARENT} {UP}/hs.npz; git -C {W}/main rev-parse HEAD; git -C {W}/branch rev-parse HEAD;"
       "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader;"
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
            rc = subprocess.run(["bash", "-c", cmd], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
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
