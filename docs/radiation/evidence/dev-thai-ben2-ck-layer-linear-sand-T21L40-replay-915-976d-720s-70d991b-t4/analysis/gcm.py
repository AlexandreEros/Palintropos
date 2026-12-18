"""Common metrics for the four THAI GCMs, the 760-day archive and the sand run."""
import json, pathlib, sys
import numpy as np, netCDF4
B = pathlib.Path(__file__).resolve().parent
PL = np.array([50., 100., 250., 500., 850.]) * 100
def nc(f): return netCDF4.Dataset(f)
def A(v): return np.ma.filled(np.ma.masked_invalid(v[:]).astype(float), np.nan)
def norm(lat, lon, *fs):
    """ascending lat, lon in [-180,180), no duplicate longitude"""
    lon = np.round((np.asarray(lon, float) + 180) % 360 - 180, 6); _, k = np.unique(lon, return_index=True); j = np.argsort(lat)
    return np.asarray(lat, float)[j], lon[k], [f[..., j, :][..., k] for f in fs]
def plev(p, f):
    """log-p interpolation to PL, column by column (no extrapolation)"""
    o = np.full((PL.size,) + f.shape[1:], np.nan)
    for j in range(f.shape[1]):
        for i in range(f.shape[2]):
            x, y = np.log(p[:, j, i]), f[:, j, i]; s = np.argsort(x); x, y = x[s], y[s]; g = np.isfinite(x + y)
            if g.sum() > 2: o[:, j, i] = np.interp(np.log(PL), x[g], y[g], left=np.nan, right=np.nan)
    return o
def load():
    out = {}
    d = nc(B/"thai/Ben2_time_mean_LMDG.nc"); out["LMD-G"] = (d["latitude"][:], d["longitude"][:], A(d["tsurf"]), A(d["p"]), A(d["u"]), A(d["v"]), A(d["temp"]), A(d["ISR"]))
    d = nc(B/"thai/Ben2_time_mean_ExoCAM.nc"); out["ExoCAM"] = (d["latitude"][:], d["longitude"][:], A(d["TS"]), A(d["air_pressure"]), A(d["U"]), A(d["V"]), A(d["T"]), A(d["FDSTOA"]))
    d = nc(B/"thai/Ben2_time_mean_ROCKE3D.nc"); out["ROCKE-3D"] = (d["latitude"][:], d["longitude"][:], A(d["tgrnd"]) + 273.15, A(d["p_3d"]) * 100, A(d["u"]), A(d["v"]), A(d["t"]), A(d["incsw_toa"]))
    d = nc(B/"thai/Ben2_time_mean_UM.nc"); s = lambda k: A(d["STASH_m01s" + k]); out["UM"] = (d["latitude"][:], d["longitude"][:], s("00i024"), s("00i408"), s("00i002"), s("00i003"), s("16i004"), s("01i207"))
    d = nc(B.parent/"diagnostics/uniform-L40-760d/replay/netcdf/thai_ben2_uniformL40_6h_stats.nc")
    out["760-d slab"] = (d["lat"][:], d["lon"][:], A(d["tsurf_mean"]), A(d["sigma"])[:, None, None] * A(d["ps_mean"]), A(d["ua_mean"]), A(d["va_mean"]), A(d["ta_mean"]), A(d["sw_down_toa_mean"]))
    return out
def metrics(rec):
    lat, lon, ts, p, u, v, T, isr = rec
    lat, lon, (ts, p, u, v, T, isr) = norm(lat, lon, ts, p, u, v, T, isr)
    sub = (lat[np.nanargmax(np.nanmax(isr, 1))], lon[np.nanargmax(np.nanmax(isr, 0))])
    w = np.cos(np.radians(lat))[:, None] * np.ones(lon.size); LA, LO = np.meshgrid(lat, lon, indexing="ij")
    up, vp, Tp = plev(p, u), plev(p, v), plev(p, T); sp = np.hypot(up, vp)
    m = {"substellar": [round(float(x), 1) for x in sub], "Ts_mean": float(np.nansum(ts * w) / w.sum()), "Ts_max": float(np.nanmax(ts)), "Ts_min": float(np.nanmin(ts)),
         "night_mean": float(np.nansum((ts * w)[abs(LO) > 90]) / w[abs(LO) > 90].sum())}
    for h, sg in (("N", 1), ("S", -1)):
        c = np.where((sg * LA > 30) & (sg * LA < 80), ts, np.inf); j, i = np.unravel_index(np.argmin(c), c.shape)
        dist = np.degrees(np.arccos(np.clip(np.sin(np.radians(LA)) * np.sin(np.radians(lat[j])) + np.cos(np.radians(LA)) * np.cos(np.radians(lat[j])) * np.cos(np.radians(LO - lon[i])), -1, 1)))
        near = dist < 25
        m[h] = {"Ts_min": float(ts[j, i]), "lat": float(lat[j]), "lon": float(lon[i]), "local_time": float((12 + lon[i] / 15) % 24),
                "contrast_to_night_mean": float(ts[j, i] - m["night_mean"]),
                "max_speed": {f"{int(q/100)}hPa": round(float(np.nanmax(sp[k][near])), 1) for k, q in enumerate(PL)}}
    ub = np.nanmean(up, -1); m["zonal_u_max"] = {f"{int(q/100)}hPa": [round(float(np.nanmax(ub[k])), 1), float(lat[np.nanargmax(ub[k])])] for k, q in enumerate(PL)}
    m["zonal_u_equator"] = {f"{int(q/100)}hPa": round(float(np.nanmean(ub[k][abs(lat) < 5])), 1) for k, q in enumerate(PL)}
    return m
def show(M):
    for k, m in M.items():
        print(f"{k:11s} sub={m['substellar']} Ts mean {m['Ts_mean']:.1f} max {m['Ts_max']:.1f} min {m['Ts_min']:.1f} night {m['night_mean']:.1f}")
        for h in "NS":
            g = m[h]; print(f"     {h}: {g['Ts_min']:.1f} K at lat {g['lat']:+.1f} lon {g['lon']:+.1f} (local {g['local_time']:.1f} h), {g['contrast_to_night_mean']:+.1f} vs night mean; max wind <25deg {g['max_speed']}")
        print("     zonal-mean u max", m["zonal_u_max"], "equator", m["zonal_u_equator"])
if __name__ == "__main__":
    M = {k: metrics(r) for k, r in load().items()}; show(M); json.dump(M, open(B/"gcm-metrics.json", "w"), indent=1)
