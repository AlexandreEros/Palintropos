"""The semi-implicit PE driver's composable processes (CPU only):
Newtonian relaxation, the per-level vorticity perturbation, block
statistics and the column-physics switch."""
import numpy as np
import pytest

from tropoi.run.radiative.config import RadiativeConfig
from tropoi.run.radiative.model import vorticity_per_level

RELAX = {"kind": "hs94", "free_timescale": 3456000.0, "surface_timescale": 345600.0,
         "sigma_b": 0.7, "t_max": 315.0, "t_min": 200.0, "delta_t_y": 60.0,
         "delta_theta_z": 10.0, "p0": 1.0e5, "kappa": 2.0 / 7.0}
PERT = {"kind": "vorticity_per_level", "rms": 1.0e-6, "lmin": 1, "lmax": 8, "seed": 20260927}


def _cfg(**kw):
    base = dict(experiment_id="t", radius=6.371e6, omega=7.292e-5, gravity=9.8,
                gas_constant=2.0 / 7.0 * 1004.0, cp=1004.0, reference_pressure=1.0e5,
                l_max=22, retained_truncation=21, nlat=32, nlon=64,
                vertical={"kind": "uniform", "nlev": 10}, dt=720.0, days=4,
                longwave={"kind": "none"}, relaxation=dict(RELAX),
                drag={"kind": "held_suarez", "k_f_per_day": 1.0, "sigma_b": 0.7},
                initial={"kind": "isothermal", "temperature": 300.0, "surface_pressure": 1.0e5},
                perturbation=dict(PERT), statistics={"spinup_days": 0, "block_days": 2})
    base.update(kw)
    return RadiativeConfig(**base)


def test_the_composition_is_accepted_and_states_its_processes():
    cfg = _cfg()
    d = cfg.to_dict()
    assert not cfg.column_physics
    assert d["relaxation"] == RELAX and d["perturbation"] == PERT
    # the default perturbation family's fields are not part of this configuration
    assert "perturbation_wind" not in d and "seed" not in d
    assert RadiativeConfig.from_dict(d) == cfg


def test_relaxation_needs_every_parameter_and_excludes_column_physics():
    missing = dict(RELAX)
    del missing["sigma_b"]
    with pytest.raises(ValueError, match="exactly the keys"):
        _cfg(relaxation=missing)
    with pytest.raises(ValueError, match="thermal"):
        _cfg(longwave={"kind": "frierson", "tau_equator": 6.0, "tau_pole": 1.5,
                       "linear_fraction": 0.1}, shortwave={"kind": "transparent"})


def test_without_column_physics_no_column_process_may_be_given():
    with pytest.raises(ValueError, match="without column physics"):
        _cfg(convection={"timescale": 0.0})


def test_the_perturbation_replaces_the_default_family():
    with pytest.raises(ValueError, match="perturbation_wind"):
        _cfg(perturbation_wind=0.5)
    with pytest.raises(ValueError, match="retained cut"):
        _cfg(perturbation=dict(PERT, lmax=22))


def test_statistics_windows():
    with pytest.raises(ValueError, match="exactly"):
        _cfg(statistics={"spinup_days": 0})
    with pytest.raises(ValueError, match="dt must not exceed"):
        _cfg(dt=2 * 86400.0)


def test_unknown_transform_evaluator_is_refused():
    with pytest.raises(ValueError, match="transform_backend"):
        _cfg(transform_backend="fast")


def test_vorticity_per_level_draws_in_the_documented_order_and_scales_each_level():
    out, state = vorticity_per_level(PERT, 3, 22)
    rng = np.random.Generator(np.random.PCG64(PERT["seed"]))
    first = rng.standard_normal(2)
    # level 0, degree 1, order 0 keeps only the real part, before scaling
    assert out[0, 1, 0].imag == 0.0 and np.sign(out[0, 1, 0].real) == np.sign(first[0])
    for k in range(3):
        a = out[k]
        rms2 = ((np.abs(a[:, 0]) ** 2).sum() + 2 * (np.abs(a[:, 1:]) ** 2).sum()) / (4 * np.pi)
        assert np.sqrt(rms2) == pytest.approx(PERT["rms"], rel=1e-14)
        assert np.all(a[0] == 0) and np.all(a[9:] == 0)
    assert state["bit_generator"] == "PCG64"
