"""Metrics of a window of snapshots, through the same functions as the GCMs.  analyze.py TAG [FIRST_DAY LAST_DAY]"""
import json, pathlib, sys
import numpy as np
from gcm import metrics, show
B = pathlib.Path(__file__).resolve().parent; tag = sys.argv[1]; F = B/f"fields-{tag}"; G = np.load(F/"grid.npz")
lat, lon, sig, w, dt = G["lat"], G["lon"], G["sigma"], G["w"], float(G["dt"]); W = np.repeat(w[:, None] / lon.size, lon.size, 1)
day = lambda f: int(f.stem[1:]) if f.stem[0] == "d" else int(f.stem) * dt / 86400
files = sorted((f for f in F.glob("*.npz") if f.stem != "grid"), key=day)
d0, d1 = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (-1, 1e9)
files = [f for f in files if d0 < day(f) <= d1 + 1e-6]; n = len(files); t = np.array([day(f) for f in files])
am = lambda f: (f * W).sum((-2, -1))
def corr(a, b):
    a = a - am(a)[..., None, None]; b = b - am(b)[..., None, None]; return am(a * b) / np.sqrt(am(a * a) * am(b * b))
def vcorr(a, b):    # area-weighted correlation of wind vectors, means included
    return am(a[0] * b[0] + a[1] * b[1]) / np.sqrt(am(a[0]**2 + a[1]**2) * am(b[0]**2 + b[1]**2))
S, ser = {}, {k: [] for k in ("minN", "minS", "spd", "adjV", "adjZ", "adjD", "Tbar", "lagV", "band")}; prev = None
COH = np.exp(np.arange(np.log(10000.), np.log(85000.) + 1e-9, .25)); 
def toP(f, ps, P):
    lp = np.log(sig)[:, None, None] + np.log(ps); o = np.empty((P.size,) + ps.shape)
    for k, q in enumerate(P):
        i = np.clip((lp < np.log(q)).sum(0) - 1, 0, sig.size - 2); J = np.indices(ps.shape); a, b = lp[i, J[0], J[1]], lp[i + 1, J[0], J[1]]; r = (np.log(q) - a) / (b - a)
        o[k] = (1 - r) * f[i, J[0], J[1]] + r * f[i + 1, J[0], J[1]]
    return o
for f in files:
    z = np.load(f); x = {k: z[k].astype(float) for k in z.files}
    x["spd2"] = x["u"]**2 + x["v"]**2
    for k, v in x.items(): S[k] = S.get(k, 0) + v / n
    for h, sg in (("N", 1), ("S", -1)): ser["min" + h].append(x["skin"][(sg * lat > 30) & (sg * lat < 80)].min())
    V = (x["u"], x["v"]); ser["spd"].append(np.sqrt(x["spd2"].max((1, 2)))); ser["Tbar"].append(am(x["T"]))
    ser["adjV"].append(vcorr([q[:-1] for q in V], [q[1:] for q in V])); ser["adjZ"].append(corr(x["zeta"][:-1], x["zeta"][1:])); ser["adjD"].append(corr(x["delta"][:-1], x["delta"][1:]))
    ser["band"].append([corr(a[:-1], a[1:]).mean() for a in (toP(x["zeta"], x["ps"], COH), toP(x["delta"], x["ps"], COH))])
    ser["lagV"].append(vcorr(V, prev) if prev is not None else np.full(sig.size, np.nan)); prev = V
ser = {k: np.array(v) for k, v in ser.items()}
isr = np.maximum(0, np.cos(np.radians(lat))[:, None] * np.cos(np.radians(lon))[None]) * 900
m = metrics((lat, lon, S["skin"], sig[:, None, None] * S["ps"], S["u"], S["v"], S["T"], isr)); print(f"{tag}: {n} snapshots, days {t[0]:.1f}-{t[-1]:.1f}"); show({tag: m})
print("daily gyre minima (K), mean/min/max  N %.1f %.1f %.1f  S %.1f %.1f %.1f" % tuple(q for h in "NS" for q in (ser["min"+h].mean(), ser["min"+h].min(), ser["min"+h].max())))
print("10-85 kPa coherence (d ln p 0.25): zeta %.3f  delta %.3f" % tuple(ser["band"].mean(0)))
steady = am(S["u"]**2 + S["v"]**2) / am(S["spd2"]); TB = ser["Tbar"].mean(0); sg = TB[1:-1] - .5 * (TB[:-2] + TB[2:])
print(" lev  p(Pa)  Tbar   T-neighbours | adjacent-level corr: wind  zeta  delta | 1-snapshot lag wind | steady KE frac | max speed")
for k in range(sig.size):
    if k < 14 or k % 4 == 0: print(f"{k+1:4d} {sig[k]*1e5:8.1f} {TB[k]:6.1f} {sg[k-1] if 0<k<sig.size-1 else np.nan:7.2f}      | " + (f"{ser['adjV'].mean(0)[k]:6.3f} {ser['adjZ'].mean(0)[k]:6.3f} {ser['adjD'].mean(0)[k]:6.3f}" if k < sig.size - 1 else " " * 20) + f" | {np.nanmean(ser['lagV'],0)[k]:6.3f} | {steady[k]:5.2f} | {ser['spd'].mean(0)[k]:6.1f} {ser['spd'].max(0)[k]:6.1f}")
np.savez(B/f"window-{tag}-{int(t[0])}-{int(t[-1])}.npz", t=t, lat=lat, lon=lon, sigma=sig, W=W, **{"mean_" + k: v for k, v in S.items()}, **ser)
json.dump(m, open(B/f"metrics-{tag}-{int(t[0])}-{int(t[-1])}.json", "w"), indent=1)
