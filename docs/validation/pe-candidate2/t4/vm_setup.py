"""Colab setup of the candidate 2 T4 evidence: three trees under /content/w.

base = a143ebd (the post-R2 baseline), main = 89f9242 (main with candidate 1),
cand = 27d6254 (candidate 2 on that main). Uploaded: the base tree archive
(20 MB parts), two binary patches, the THAI opacity tables. The CPU libraries
are built in main and cand, so the suites compare like with like.
"""
import os
import subprocess


def sh(c):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    if r.returncode:
        raise SystemExit(f"setup failed ({r.returncode}): {c}")


W = "/content/w"
os.makedirs(W, exist_ok=True)
os.chdir(W)
G = "git -c user.name=vm -c user.email=vm@localhost"
sh("cat /content/up/main.tgz.part-* > base.tgz && sha256sum base.tgz && cat /content/up/main.sha256")
sh("tar xzf base.tgz && tar xf main.tar && rm main.tar base.tgz && mv main base")
sh("tar xzf /content/up/extra.tgz tables && mkdir -p opacity && mv tables/* opacity/ && ls opacity")
sh(f"cd base && git init -q && git add -A && {G} commit -qm 'a143ebd' && git rev-parse HEAD")
sh(f"cp -a base main && cd main && git apply --binary /content/up/p-main.patch && git add -A && {G} commit -qm '89f9242' && git rev-parse HEAD")
sh(f"cp -a main cand && cd cand && git apply --binary /content/up/p-cand.patch && git add -A && {G} commit -qm '27d6254' && git rev-parse HEAD")
for tree in ("main", "cand"):
    sh(f"cd {tree} && python setup.py -q build_ext --inplace 2>&1 | tail -3; ls src/tropoi/*/_*native*.so")
sh("nvidia-smi --query-gpu=name,driver_version --format=csv; python -c 'import cupy,numpy,sys;print(cupy.__version__,numpy.__version__,sys.version)'; which nsys ncu; ncu --version | tail -1; g++ --version | head -1")
