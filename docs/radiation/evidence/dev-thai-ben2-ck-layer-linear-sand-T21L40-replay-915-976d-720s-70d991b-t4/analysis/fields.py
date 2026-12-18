"""Grid fields of every mirrored snapshot of a run -> one .npz per snapshot (float32): u v T ps skin substrate."""
import glob, json, pathlib, sys
import numpy as np, cupy as cp
from tropoi.run.radiative.config import RadiativeConfig
from tropoi.run.radiative.model import build_model
from tropoi.spatial.states.primitive_equations import PrimitiveEquationsState
B = pathlib.Path(__file__).resolve().parent; tag = sys.argv[1]
arch = tag == "slab760"
rd = B.parent/"colab-mirror/runs/radiative/dev-thai-ben2-ck-layer-linear-heated-uniform-sigma-T21L40-b3fae1f-dt600-760d" if arch else next((B/f"mirror/out-{tag}").glob("*/states")).parent; out = B/f"fields-{tag}"; out.mkdir(exist_ok=True)
cfg = RadiativeConfig.from_dict(json.loads((rd/"config.json").read_text())["config"]); model = build_model(cfg); g = model.grid; K = model.nlev
if not (out/"grid.npz").exists():
    np.savez(out/"grid.npz", lat=np.degrees(np.asarray(g._latitudes_np)), lon=np.arange(g.nlon) * 360 / g.nlon, sigma=model.sigma.full_levels_array(), sigma_i=model.sigma.interfaces_array(), w=np.asarray(g._gl_weights) / 2, dt=cfg.dt)
n = 0
lev = lambda c: np.stack([cp.asnumpy(model.sh.inv_transform(c[k]).real) for k in range(K)]).reshape(K, g.nlat, g.nlon)
for f in sorted((rd/"states").glob("state-d007[0-6]*.npy" if arch else "state-s*.npy")):
    s = f.stem.split("-")[1] if arch else f.stem[-7:]; o = out/f"{s}.npz"; pre = "" if arch else "s"; sf, bf = rd/"states"/f"surface-{pre}{s}.npy", rd/"states"/f"substrate-{pre}{s}.npy"
    if o.exists() or not (sf.exists() and (arch or bf.exists())): continue
    st = PrimitiveEquationsState(cp.asarray(np.load(f))); u, v = model.wind_on_state_grid(st); sh = (K, g.nlat, g.nlon)
    np.savez(o, u=cp.asnumpy(u).reshape(sh).astype("f4"), v=cp.asnumpy(v).reshape(sh).astype("f4"), T=cp.asnumpy(model.temperature_on_state_grid(st)).reshape(sh).astype("f4"),
             ps=np.exp(cp.asnumpy(model.sh.inv_transform(st.ln_ps).real)).reshape(sh[1:]).astype("f4"), skin=np.load(sf).reshape(sh[1:]),
             zeta=lev(st.zeta).astype("f4"), delta=lev(st.delta).astype("f4"),
             **({} if arch else {"sub": np.load(bf).reshape(-1, *sh[1:])})); n += 1
print("new", n)
