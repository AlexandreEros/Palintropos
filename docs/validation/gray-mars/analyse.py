"""analyse.py RUN_DIR: measurements from the daily series, year 1 against year 2."""
import json, sys, numpy as np
d = {k: np.array([np.nan if x is None else x for x in v], float) for k, v in json.load(open(sys.argv[1] + "/series.json")).items() if not isinstance(v[0], (list, dict, str))}
Y = 686.980; t = d["day"]; n = min(len(v) for v in d.values()); f = lambda x: f"{x:.5g}"
print("samples", len(t), "last day", t[-1]); p = d["mean_ps"]
print("mean_ps first/last/min/max", p[0], p[len(p) - 1], p.min(), p.max(), "change %", 100 * (p[-1] / p[0] - 1))
A = (t[:n] > 0) & (t[:n] <= Y); B = (t[:n] > Y) & (t[:n] <= 2 * Y)
for k in ("mean_ps", "mean_surface_temperature", "absorbed_stellar", "olr", "toa_net_down", "surface_net", "substrate_energy_rate", "sensible", "energy_kinetic", "energy_rate", "system_energy_residual", "energy_residual", "substrate_energy_residual"):
    v = d[k][:n]; print(f"{k:28s} year 1 mean {f(np.nanmean(v[A]))}  year 2 mean {f(np.nanmean(v[B])) if B.any() else '-'}  y2 range {f(np.nanmin(v[B]))} .. {f(np.nanmax(v[B]))}")
for k, g in (("max_abs_u", np.nanmax), ("max_wind_bottom", np.nanmax), ("t_min", np.nanmin), ("t_max", np.nanmax), ("substrate_skin_min", np.nanmin), ("substrate_skin_max", np.nanmax)):
    i = lambda M: t[:n][M][int(np.nanargmax(d[k][:n][M]) if g is np.nanmax else np.nanargmin(d[k][:n][M]))]
    print(f"{k:28s} year 1 {f(g(d[k][:n][A]))} (day {i(A):.0f})  year 2 {f(g(d[k][:n][B]))} (day {i(B):.0f})")
same = [(j, j + 687) for j in range(1, len(t) - 687)]
for k in ("mean_surface_temperature", "olr", "max_abs_u", "energy_kinetic"):
    e = np.array([d[k][b] - d[k][a] for a, b in same if b < len(d[k])]); print(f"{k:28s} year 2 minus year 1, same season: mean {f(e.mean())} rms {f(e.std())}")
# The spurious air carries energy: residual without it = residual - d<p_s>/dt x (total energy per Pa of p_s).
E = d["energy_total"]; m = min(len(p), len(E), len(d["system_energy_residual"])); s = d["seconds"][:m]
added = np.gradient(p[:m], s) * E[:m] / p[:m]; own = d["system_energy_residual"][:m] - added
for name, M in (("year 1", (t[:m] > 0) & (t[:m] <= Y)), ("year 2", (t[:m] > Y) & (t[:m] <= 2 * Y))):
    print(f"{name}: residual {f(np.nanmean(d['system_energy_residual'][:m][M]))} = energy of the added air {f(added[M].mean())} + the rest {f(np.nanmean(own[M]))} W/m2; mean p_s {f(np.polyfit(s[M], p[:m][M], 1)[0] * 86400 * Y)} Pa per year by linear fit")
