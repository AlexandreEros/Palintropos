"""Planet One configurations for the research tools, built from definitions.

The retired ``mercury_vpw99`` factory's options become document overrides of
the ``mercury-vpw99`` experiment. The physics comes from the ``mercury``,
``sun`` and ``vpw99`` / ``vpw99-top`` / ``vpw99-bot`` definitions in
``tropoi/inputs``. The experiment id keeps the factory's form,
``mercury-vpw99-<model>-G<flux>``, so run directories are named as before.
"""
from __future__ import annotations

import json

from tropoi.run.experiment import configure

SURFACES = {"TWO": "vpw99", "TOP": "vpw99-top", "BOT": "vpw99-bot"}


def _toml(value) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k} = {_toml(v)}" for k, v in value.items()) + "}"
    return json.dumps(value)


def mercury_vpw99(*, model: str = "TWO", geothermal_flux: float = 0.02, columns=None,
                  depth=None, top_thickness=None, max_stretch=None, cycle_steps=None,
                  spinup_cycle_steps=..., experiment_id=None):
    """``mercury-vpw99`` with the retired factory's options as overrides.
    ``spinup_cycle_steps=None`` runs without the coarse spin-up; left out,
    the definition's spin-up applies."""
    sets = [f'surface.definition="{SURFACES[model]}"',
            f"surface.geothermal_flux_w_m2={float(geothermal_flux)!r}",
            f'id="{experiment_id or f"mercury-vpw99-{model.lower()}-G{geothermal_flux:g}"}"']
    if columns is not None:
        sets.append(f"discretization.columns={_toml(columns)}")
        if columns.get("kind") == "points":
            sets.append("output.every_step_profiles=true")
    for key, value in (("surface.depth_m", depth),
                       ("discretization.top_thickness_m", top_thickness),
                       ("discretization.max_stretch", max_stretch),
                       ("integration.steps_per_cycle", cycle_steps)):
        if value is not None:
            sets.append(f"{key}={value!r}")
    if spinup_cycle_steps is not ...:
        sets.append("integration.spinup_steps_per_cycle="
                    + ("false" if spinup_cycle_steps is None else str(int(spinup_cycle_steps))))
    return configure("mercury-vpw99", *sets)
