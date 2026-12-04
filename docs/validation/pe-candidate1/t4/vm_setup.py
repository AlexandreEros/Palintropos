import subprocess, os, pathlib
def sh(c):
    print("$", c, flush=True); r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True); assert r.returncode == 0, c
W = "/content/w"
os.makedirs(W, exist_ok=True); os.chdir(W)
sh("cat /content/up/main.tgz.part-* > main.tgz && sha256sum main.tgz && cat /content/up/main.sha256")
sh("tar xzf main.tgz && tar xf main.tar && rm main.tar main.tgz && tar xzf /content/up/extra.tgz")
G = "git -c user.name=vm -c user.email=vm@localhost"
sh(f"cd main && git init -q && git add -A && {G} commit -qm 'main a143ebd' && git rev-parse HEAD")
sh(f"cp -a main cand && cd cand && {G} am -q ../cand.patch && git log --oneline -2 && git status --porcelain | head")
sh("mkdir -p opacity && mv tables/* opacity/ && ls opacity")
sh("cat heads.txt pe_profile.source; nvidia-smi --query-gpu=name,driver_version --format=csv; python -c 'import cupy,numpy,sys;print(cupy.__version__,numpy.__version__,sys.version)'; which nsys ncu || true")
