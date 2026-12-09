"""Airless configurations for tests, built from the experiment definitions.

The Python Mercury factories were retired. Their physics now lives in the
``mercury`` planet, ``sun`` star and ``vpw99`` surface definitions, and
tests build a configuration the way users do: an experiment plus overrides.
"""
from __future__ import annotations

import json

from tropoi.run.experiment import configure


def _toml(value) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k} = {_toml(v)}" for k, v in value.items()) + "}"
    return json.dumps(value)


def mercury_vpw99(columns=None, *overrides, surface="vpw99", geothermal_flux=None):
    """``mercury-vpw99`` with optional columns. Point columns also save
    every step's profiles, as the retired factory did."""
    sets = [f'surface.definition="{surface}"']
    if columns is not None:
        sets.append(f"discretization.columns={_toml(columns)}")
        if columns.get("kind") == "points":
            sets.append("output.every_step_profiles=true")
    if geothermal_flux is not None:
        sets.append(f"surface.geothermal_flux_w_m2={float(geothermal_flux)!r}")
    return configure("mercury-vpw99", *sets, *overrides)
