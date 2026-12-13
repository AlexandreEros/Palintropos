"""Gather what is brought back from the runtime into /content/collect30:
records, series, means, final states, logs, probes, the comparison, and a
SHA-256 manifest of every file each run directory holds (so the daily
states and checkpoints left behind are identified and can be recomputed)."""
import glob
import hashlib
import json
import os
import shutil

OUT = "/content/collect30"
JOB = "/content/jobs/ts30b"
os.makedirs(OUT, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


status = json.load(open(os.path.join(JOB, "status.json")))
for name, rec in status["runs"].items():
    rd = rec["run_dir"]
    dst = os.path.join(OUT, name)
    os.makedirs(os.path.join(dst, "states"), exist_ok=True)
    manifest = []
    for d, _, names in os.walk(rd):
        for n in sorted(names):
            p = os.path.join(d, n)
            manifest.append({"path": os.path.relpath(p, rd), "size": os.path.getsize(p),
                             "sha256": sha(p)})
    json.dump(sorted(manifest, key=lambda m: m["path"]),
              open(os.path.join(dst, "files-sha256.json"), "w"), indent=1)
    for n in ("config.json", "events.jsonl", "invocations.jsonl", "experiment.json",
              "series.json", "means.npz", "manifest.json"):
        if os.path.exists(os.path.join(rd, n)):
            shutil.copy2(os.path.join(rd, n), dst)
    days = sorted(int(p.split("-d")[1][:5]) for p in glob.glob(os.path.join(rd, "states", "state-d*.npy")))
    for kind in ("state", "surface", "substrate"):
        p = os.path.join(rd, "states", f"{kind}-d{days[-1]:05d}.npy")
        shutil.copy2(p, os.path.join(dst, "states"))
    shutil.copy2(os.path.join(JOB, f"run-{name}.log"), dst)
    for f in glob.glob(os.path.join("/content/probe30", name, "*")):
        if os.path.isfile(f):
            os.makedirs(os.path.join(dst, "probe"), exist_ok=True)
            shutil.copy2(f, os.path.join(dst, "probe"))
os.makedirs(os.path.join(OUT, "job"), exist_ok=True)
for n in ("status.json", "out.log", "exit.json", "compare.log", "launch.json") + tuple(
        os.path.basename(p) for p in glob.glob(os.path.join(JOB, "probe-*.log"))):
    if os.path.exists(os.path.join(JOB, n)):
        shutil.copy2(os.path.join(JOB, n), os.path.join(OUT, "job"))
for f in glob.glob("/content/compare30/*") + glob.glob("/content/replay30/*.json"):
    os.makedirs(os.path.join(OUT, "compare"), exist_ok=True)
    shutil.copy2(f, os.path.join(OUT, "compare"))
total = 0
for d, _, names in os.walk(OUT):
    for n in names:
        total += os.path.getsize(os.path.join(d, n))
print("collected", total, "bytes")
