"""Coupled gray configurations that the tests of the boundary layer, the sponge
and the surface exchange run.

They start from the ``earth-gray-dry`` preset, so no k-table is needed, and
switch on the components under test. They are test inputs chosen to exercise
code, not experiments: nothing is claimed about the climate they produce.
"""
from __future__ import annotations

import json

import pytest

from tropoi.run.radiative.config import RadiativeConfig, earth_gray_dry

ROUGHNESS = 3.21e-5                 # m, FHZ06 Table 1


def gray_boundary_layer(days: int = 1, *, scheme: str = "fhz06", **changes) -> RadiativeConfig:
    """``earth-gray-dry`` with the dry boundary layer and the implicit surface
    exchange in place of its drag and convective adjustment, and a sponge
    above 50 hPa. ``scheme`` selects the surface layer on both sides."""
    common = {"roughness_length": ROUGHNESS, "gustiness": 0.0}
    if scheme == "monin_obukhov":
        common.update(scheme=scheme, monin_obukhov={})
    else:
        common["critical_richardson"] = 1.0
    settings = {
        "experiment_id": f"gray-boundary-layer-{scheme}", "drag": None, "convection": None,
        "sensible": {**common, "implicit": True},
        "boundary_layer": {**common, "rich_crit_pbl": 1.0, "frac_inner": 0.1},
        "sponge": {"bottom_pressure": 5.0e3, "efold_days": 0.5}}
    return earth_gray_dry(days=days).with_(**{**settings, **changes})


def gray_diurnal(days: int = 1, **changes) -> RadiativeConfig:
    """``earth-gray-dry`` on an explicit interface list, under a rotating,
    tilted, eccentric orbit, with the vertical-path shortwave."""
    nlev = 20
    settings = {
        "experiment_id": "gray-diurnal",
        "vertical": {"kind": "interfaces",
                     "sigma": [(k / nlev) ** 2 for k in range(nlev + 1)]},
        "shortwave": {"kind": "vertical_path", "tau0": 0.2, "exponent": 4.0, "p0": 1.0e5},
        "insolation": {"kind": "orbital", "stellar_constant": 1361.0, "period": 3.15e7,
                       "eccentricity": 0.1, "obliquity_deg": 25.0,
                       "perihelion_longitude_deg": 250.0, "time_of_perihelion": 0.0,
                       "spin": {"mean_solar_day": 86400.0,
                                "subsolar_longitude_at_epoch_deg": 0.0}},
        "surface": {"heat_capacity": 1.0e7, "albedo": 0.3, "emissivity": 1.0,
                    "initial_temperature": 285.0}}
    return earth_gray_dry(days=days).with_(**{**settings, **changes})


@pytest.mark.parametrize("cfg", [gray_boundary_layer(), gray_diurnal(),
                                 gray_boundary_layer(scheme="monin_obukhov")],
                         ids=lambda c: c.experiment_id)
def test_the_configurations_round_trip_with_their_hashes(cfg):
    again = RadiativeConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert again == cfg and again.sha256() == cfg.sha256()


def test_a_boundary_layer_needs_a_surface():
    with pytest.raises(ValueError, match="needs a surface"):
        gray_boundary_layer().with_(surface=None, sensible=None,
                                    shortwave={"kind": "transparent"})
