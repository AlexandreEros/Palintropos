"""Test helper: the Held-Suarez (1994) composition on the general
semi-implicit PE driver, at test resolutions.

The physics is run 002's (docs/validation/held-suarez-public/
RECONSTRUCTED-INVOCATION.json); resolution, step and duration are the
caller's. ``retained=None`` gives the product-cut layout (the 2/3 rule
truncation), which the public grammar does not offer; the hyperdiffusion
reference degree is then l_max, as it was for that layout.
"""
from __future__ import annotations

DAY = 86400.0
RELAXATION = {"kind": "hs94", "free_timescale": 40 * DAY, "surface_timescale": 4 * DAY,
              "sigma_b": 0.7, "t_max": 315.0, "t_min": 200.0, "delta_t_y": 60.0,
              "delta_theta_z": 10.0, "p0": 1.0e5, "kappa": 2.0 / 7.0}
DRAG = {"kind": "held_suarez", "k_f_per_day": 1.0, "sigma_b": 0.7}


def hs_config(*, l_max=22, retained=21, nlat=32, nlon=64, nlev=10, dt=1200.0, days=5,
              hyperdiffusion_reference_degree=None, **changes):
    from tropoi.run.radiative.config import RadiativeConfig
    if hyperdiffusion_reference_degree is None:
        hyperdiffusion_reference_degree = l_max if retained is None else retained
    base = dict(experiment_id="hs-test", radius=6.371e6, omega=7.292e-5, gravity=9.8,
                gas_constant=2.0 / 7.0 * 1004.0, cp=1004.0, reference_pressure=1.0e5,
                l_max=l_max, retained_truncation=retained, nlat=nlat, nlon=nlon,
                vertical={"kind": "uniform", "nlev": nlev}, dt=dt, days=days,
                t_ref=300.0, raw_nu=0.1, raw_alpha=0.53, damping_scheme="lagged",
                hyperdiffusion_order=4, hyperdiffusion_efold_days=0.1,
                hyperdiffusion_reference_degree=hyperdiffusion_reference_degree,
                longwave={"kind": "none"}, relaxation=dict(RELAXATION), drag=dict(DRAG),
                initial={"kind": "isothermal", "temperature": 300.0,
                         "surface_pressure": 1.0e5},
                perturbation={"kind": "vorticity_per_level", "rms": 1.0e-6, "lmin": 1,
                              "lmax": 8, "seed": 20260927},
                checkpoint_every_days=1, state_every_days=1, mean_last_days=None)
    base.update(changes)
    return RadiativeConfig(**base)


def hs_parts(cfg):
    """(model, explicit_terms, dampers, semi-implicit operator, x0)."""
    from tropoi.run.radiative.model import build_model, build_processes, initial_state
    from tropoi.temporal.semi_implicit import SemiImplicitOperator
    model = build_model(cfg)
    explicit, dampers, lagged = build_processes(cfg, model)
    assert lagged == ()
    op = SemiImplicitOperator.from_model(model, t_ref=cfg.t_ref)
    x0, _, _ = initial_state(cfg)
    return model, explicit, dampers, op, x0
