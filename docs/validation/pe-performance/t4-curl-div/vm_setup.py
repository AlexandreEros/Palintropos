"""Colab setup of the spectral curl/divergence evidence: three trees under
/content/w, cloned at their commits, with the CPU libraries built in each.

main = e6ec5aa, control = e6c8a0d (the coupling batched in Python), cand =
9454800 (the native kernel, bb51e0f, and the benchmark tool). The two THAI
opacity tables are uploaded to /content/up first.
"""
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

W = "/content/w"
REPO = "https://github.com/AlexandreEros/Palintropos"
TREES = {"main": "e6ec5aa", "control": "e6c8a0d", "cand": "9454800"}


def sh(c):
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print("$", c, "\n", r.stdout[-2000:], r.stderr[-1500:] if r.returncode else "", flush=True)
    if r.returncode:
        raise SystemExit(f"setup failed ({r.returncode}): {c}")


os.makedirs(f"{W}/opacity", exist_ok=True)
os.chdir(W)
sh("cp /content/up/*.npz opacity/ && sha256sum opacity/*")
sh(f"git clone -q {REPO} repo")
for tree, commit in TREES.items():
    sh(f"git -C repo worktree add -q --detach {W}/{tree} {commit} && git -C {tree} rev-parse HEAD HEAD^{{tree}}")
with ThreadPoolExecutor(2) as pool:
    list(pool.map(lambda t: sh(f"cd {t} && python setup.py -q build_ext --inplace > ../build-{t}.log 2>&1; "
                               "ls src/tropoi/*/_*native*.so"), TREES))
sh("nvidia-smi --query-gpu=name,driver_version --format=csv; python -c 'import cupy,numpy,sys;"
   "print(cupy.__version__,numpy.__version__,sys.version)'; nproc; which nsys; g++ --version | head -1; "
   "python -m pip list 2>/dev/null | grep -i -E '^(pytest|netcdf4|cupy)'")
