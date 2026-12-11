"""Diagnostic: the Held-Suarez driver vs the general semi-implicit PE driver
given the same composition (run 002's physics at T21L10, centred, 720 s)."""
import json, pathlib, sys, hashlib
import numpy as np
from tropoi.run.held_suarez.config import development_config
from tropoi.run.held_suarez.experiment import HeldSuarezRun
from tropoi.run.radiative.config import RadiativeConfig
from tropoi.run.radiative.experiment import RadiativeRun

out = pathlib.Path(sys.argv[1]); days = int(sys.argv[2]) if len(sys.argv) > 2 else 2
hs = development_config("cmp-hs", days=days, dt=720.0, retained=True).with_(
    damping_scheme="centred", spinup_days=0, block_days=1)
f = hs.forcing
gen = RadiativeConfig(
    experiment_id="cmp-gen", radius=hs.radius, omega=hs.omega, gravity=hs.gravity,
    gas_constant=hs.r_dry, cp=hs.cp_dry, reference_pressure=f.p0,
    l_max=hs.l_max, retained_truncation=hs.retained_truncation, nlat=hs.nlat, nlon=hs.nlon,
    vertical={"kind": "uniform", "nlev": hs.nlev}, dt=hs.dt, days=hs.days,
    t_ref=hs.t_ref, raw_nu=hs.raw_nu, raw_alpha=hs.raw_alpha, damping_scheme=hs.damping_scheme,
    hyperdiffusion_order=hs.hyperdiffusion_order,
    hyperdiffusion_efold_days=hs.hyperdiffusion_efold_days,
    hyperdiffusion_reference_degree=hs.hyperdiffusion_degree,
    product_quadrature=hs.product_quadrature, batched_transforms=hs.batched_transforms,
    longwave={"kind": "none"},
    relaxation={"kind": "hs94", "free_timescale": 1.0 / f.k_a, "surface_timescale": 1.0 / f.k_s,
                "sigma_b": f.sigma_b, "t_max": f.t_max, "t_min": f.t_min,
                "delta_t_y": f.delta_t_y, "delta_theta_z": f.delta_theta_z,
                "p0": f.p0, "kappa": f.kappa},
    drag={"kind": "held_suarez", "k_f_per_day": f.k_f * 86400.0, "sigma_b": f.sigma_b},
    initial={"kind": "isothermal", "temperature": hs.t_init, "surface_pressure": hs.ps_init},
    perturbation={"kind": "vorticity_per_level", "rms": hs.perturbation_amplitude,
                  "lmin": hs.perturbation_lmin, "lmax": hs.perturbation_lmax, "seed": hs.seed},
    statistics={"spinup_days": hs.spinup_days, "block_days": hs.block_days},
    checkpoint_every_days=1, keep_checkpoints=2, state_every_days=1)
a = HeldSuarezRun(hs, out / "hs", allow_dirty=True, log=lambda s: None); a.run()
b = RadiativeRun(gen, out / "gen", allow_dirty=True, log=lambda s: None); b.run()
import cupy as cp
xa, xb = cp.asnumpy(a.stepper.state), cp.asnumpy(b.stepper.state)
res = {"steps": [a.step, b.step],
       "startup_substeps": [a.stepper.startup_substeps, b.stepper.startup_substeps],
       "bitwise_equal": bool(np.array_equal(xa, xb)),
       "max_abs_diff": float(np.abs(xa - xb).max()),
       "rel_l2_diff": float(np.linalg.norm(xa - xb) / np.linalg.norm(xa))}
sa = np.load(out / "hs" / "statistics.npz"); sb = np.load(out / "gen" / "statistics.npz")
res["statistics_keys_equal"] = sorted(sa.files) == sorted(sb.files)
res["statistics_max_rel"] = {k: float(np.nanmax(np.abs(sa[k] - sb[k]) / np.maximum(np.abs(sa[k]), 1e-300)))
                             for k in sa.files if sa[k].dtype.kind == "f" and sa[k].shape == sb[k].shape}
print(json.dumps(res, indent=1))
