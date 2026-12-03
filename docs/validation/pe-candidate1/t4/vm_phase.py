# usage: colab exec --env PHASE=traj|perf|fine|suite
import subprocess, os, sys, time
W = "/content/w"; OUT = f"{W}/out"; os.makedirs(OUT, exist_ok=True)
ENV = dict(os.environ, PYTHONPATH="src:.", TROPOI_OPACITY_PATH=f"{W}/opacity")
def run(tree, cmd, log, env=ENV):
    t = time.time(); print(f"[{time.strftime('%H:%M:%S')}] {tree}: {cmd}", flush=True)
    with open(f"{OUT}/{log}", "w") as f:
        p = subprocess.Popen(cmd, shell=True, cwd=f"{W}/{tree}", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line); f.flush()
            if any(k in line for k in ('"after_steps"', "passed", "failed", "Error", "error:", "bare_seconds_per_step\"", "seconds_per_step\"")):
                print("   ", line.rstrip()[:300], flush=True)
        p.wait()
    print(f"    rc={p.returncode} {time.time()-t:.0f}s", flush=True)
phase = os.environ["PHASE"]
CASES = ["hs-t42l20", "earth-t21", "thai-ck-t21"]
if phase == "traj":
    for c in CASES:
        for tree in ("main", "cand"):
            run(tree, f"python tools/colab/pe_trajectory.py {OUT}/traj-{tree}-{c}.json {c} --warm 6 --steps 72" if tree == "cand"
                else f"python ../cand/tools/colab/pe_trajectory.py {OUT}/traj-{tree}-{c}.json {c} --warm 6 --steps 72", f"traj-{tree}-{c}.log")
elif phase == "perf":
    for c in CASES:
        for i, tree in enumerate(("main", "cand", "cand", "main")):
            run(tree, f"python ../pe_profile.py {OUT}/perf-{tree}-{i} throughput {c}", f"perf-{tree}-{i}-{c}.log")
elif phase == "fine":
    env = dict(ENV, PE_PROFILE_FINE="1")
    for c in CASES:
        for tree in ("main", "cand"):
            run(tree, f"python ../pe_profile.py {OUT}/fine-{tree} sync {c}", f"fine-{tree}-{c}.log", env)
    if subprocess.run("which nsys", shell=True).returncode == 0:
        for c in ("hs-t42l20", "earth-t21"):
            for tree in ("main", "cand"):
                run(tree, f"nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi -o {OUT}/nsys-{tree}-{c} -f true python ../pe_profile.py {OUT}/nvtx-{tree} nvtx {c} && nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum -f csv -o {OUT}/stats-{tree}-{c} {OUT}/nsys-{tree}-{c}.nsys-rep", f"nsys-{tree}-{c}.log")
elif phase == "suite":
    for tree in ("main", "cand"):
        run(tree, f"python -m pytest -q -m 'not slow' -p no:cacheprovider -rfE", f"suite-{tree}.log")
subprocess.run(f"cd {W} && tar czf /content/out-{phase}.tgz out", shell=True)
print("DONE", phase, flush=True)
