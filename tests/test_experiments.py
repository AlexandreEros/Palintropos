"""Experiment documents, the catalogue and their resolution (CPU only)."""
from __future__ import annotations

import json
import math
import pathlib
import shutil

import pytest

from tropoi.run.experiment.catalog import (PATH_VARIABLE, builtin_directory, definitions,
                                           load, resolve)
from tropoi.run.experiment.document import DocumentError, apply_overrides, parse_override
from tropoi.temporal.schedule import duration_in, duration_seconds, parse_duration


# -- migrated experiments state the same science ------------------------------------------
#
# Recorded runs keep their own config.json and provenance; nothing here
# rewrites or re-identifies them. What is checked is that a migrated
# definition states the same experiment: the same quantities with the same
# values. It is not a hash requirement, and the document schema, its
# derivations and the solvers' configuration layout are free to change.
# Floats are equal up to the rounding of re-deriving an input (c_p from
# kappa, omega from a period: a few ulps), so a relative 1e-12 separates
# "the same input" from "a different input"; it is not a scientific
# acceptance criterion. The experiment id is an identity, not science.

_REL = 1e-12


def semantic_differences(resolved: dict, reference: dict, defaults: dict = None,
                         path: str = "") -> list:
    """Where two configuration mappings state different science. A key the
    reference omits means its default (``defaults``) - an older document
    written before the option existed."""
    out = []
    for key in sorted(set(resolved) | set(reference)):
        if key in ("experiment_id", "schema") and not path:
            continue
        here = f"{path}{key}"
        if key in reference:
            ref = reference[key]
        elif defaults is not None and key in defaults:
            ref = defaults[key]
        else:
            out.append(f"{here}: only in the {'resolved' if key in resolved else 'reference'}")
            continue
        if key not in resolved:
            out.append(f"{here}: missing from the resolved configuration")
            continue
        out += _differ(resolved[key], ref, here)
    return out


def _differ(a, b, here) -> list:
    if isinstance(a, dict) and isinstance(b, dict):
        return semantic_differences(a, b, None, here + ".")
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{here}: lengths {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differ(x, y, f"{here}[{i}]")]
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
            return [] if a == b else [f"{here}: {a!r} != {b!r}"]
        return [] if math.isclose(a, b, rel_tol=_REL, abs_tol=0.0) else [f"{here}: {a!r} != {b!r}"]
    return [] if a == b else [f"{here}: {a!r} != {b!r}"]


def _radiative_defaults() -> dict:
    import dataclasses
    from tropoi.run.radiative.config import RadiativeConfig
    out = {}
    for f in dataclasses.fields(RadiativeConfig):
        if f.default is not dataclasses.MISSING:
            out[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:
            out[f.name] = f.default_factory()
    return out


_EVIDENCE = pathlib.Path(__file__).resolve().parents[1] / "docs" / "radiation" / "evidence"


def _recorded_radiative_runs():
    return sorted(p.parent.name for p in _EVIDENCE.glob("*/config.json"))


def _definition_for(recorded: dict) -> tuple:
    """The definition and overrides that state a recorded radiative run."""
    rid = recorded["experiment_id"]
    name = rid.replace("-heated", "")
    name = name.rsplit("-T21L", 1)[0].replace("-lwck", "")
    name = {"jupiter-sl09": "jupiter-schneider-liu"}.get(name, name)
    if recorded.get("thermal_source", "linear") != "linear":
        name += "-" + recorded["thermal_source"]
    overrides = [f'time.duration="{recorded["days"]} d"',
                 f"physics.frictional_heating={str(bool(recorded.get('frictional_heating', False))).lower()}"]
    return name, overrides


def _read_recorded_insolation(recorded: dict) -> dict:
    """A recorded configuration in today's terms, by the correspondence
    docs/radiation/SHARED_PHYSICS.md records for the illumination change of
    2026-11-24 (#66): ``tidally_locked`` is a circular synchronous orbit at
    the rotation period; ``instantaneous`` with ``solar_day`` is ``orbital``
    with that mean solar day (the hour angle has since gained the equation
    of time: a documented model change, not an equivalence); a
    ``diurnal_mean`` period, absent before, has no effect at zero obliquity
    and is not compared."""
    recorded = dict(recorded)
    ins = dict(recorded.get("insolation") or {})
    kind = ins.get("kind")
    if kind == "tidally_locked":
        ins = {"kind": "orbital", "stellar_constant": ins["stellar_constant"],
               "period": 2.0 * math.pi / recorded["omega"], "eccentricity": 0.0,
               "spin": {"spins_per_orbit": 1, "subsolar_longitude_at_epoch_deg": 0.0}}
    elif kind == "instantaneous":
        ins = {**{k: v for k, v in ins.items() if k != "solar_day"}, "kind": "orbital",
               "spin": {"mean_solar_day": ins["solar_day"],
                        "subsolar_longitude_at_epoch_deg": 0.0}}
    recorded["insolation"] = ins
    return recorded


_NOT_COMPARED = {"diurnal_mean": ("period",)}


@pytest.mark.parametrize("run", _recorded_radiative_runs())
def test_definition_states_the_recorded_radiative_experiment(run):
    """Every recorded radiative run (docs/radiation/evidence) is its
    definition, with the run's duration and heating stated as overrides."""
    recorded = json.loads((_EVIDENCE / run / "config.json").read_text(encoding="utf-8"))["config"]
    name, overrides = _definition_for(recorded)
    _, resolved = resolve(name, overrides)
    current = resolved.config_dict()
    recorded = _read_recorded_insolation(recorded)
    for key in _NOT_COMPARED.get(recorded["insolation"].get("kind"), ()):
        if key not in recorded["insolation"]:
            current["insolation"] = {k: v for k, v in current["insolation"].items() if k != key}
    assert semantic_differences(current, recorded, _radiative_defaults()) == []


def _factories():
    """Temporary: the Python factories the definitions replaced, until they
    are retired. Compared by meaning, as above."""
    from tropoi.run.airless.config import PRESETS as AIRLESS
    from tropoi.run.held_suarez.config import PRESETS as HELD_SUAREZ
    from tropoi.run.radiative.config import PRESETS as RADIATIVE
    held_suarez = {"production": "held-suarez", "legacy-production": "held-suarez-legacy",
                   "development": "held-suarez-development", "smoke": "held-suarez-smoke"}
    pairs = [(name, factory) for name, factory in RADIATIVE.items()]
    pairs += [(held_suarez[name], factory) for name, factory in HELD_SUAREZ.items()]
    pairs += list(AIRLESS.items())
    return pairs


@pytest.mark.parametrize("name,factory", _factories(), ids=lambda v: v if isinstance(v, str)
                         else "")
def test_definition_states_the_factory_experiment(name, factory):
    _, resolved = resolve(name)
    assert semantic_differences(resolved.config_dict(), factory().to_dict()) == []


def test_semantic_comparison_sees_a_changed_input():
    _, resolved = resolve("earth-gray-dry")
    reference = resolved.config_dict()
    changed = dict(reference, gravity=reference["gravity"] * (1 + 1e-9))
    assert semantic_differences(resolved.config_dict(), changed) == [
        f"gravity: {reference['gravity']!r} != {changed['gravity']!r}"]
    rounded = dict(reference, cp=reference["cp"] * (1 + 4e-16))
    assert semantic_differences(resolved.config_dict(), rounded) == []


#: The two retired ``run.bve.presets`` bundles, as they were.
RETIRED_BVE_PRESETS = {
    "rh4": {"scenario": "rh4", "lmax": 21, "resolution": 4, "day_hours": 24.0,
            "duration_days": 1.0, "dt_snapshots": 21600.0, "product_quadrature": "fine",
            "viscosity": 0.0, "experiment": "validation-rh4"},
    "two-vortices-quick": {"scenario": "two_vortices", "lmax": 8, "resolution": 3,
                           "duration_days": 0.02, "dt_snapshots": 864.0,
                           "experiment": "quickstart"},
}


@pytest.mark.parametrize("name", sorted(RETIRED_BVE_PRESETS))
def test_bve_definitions_resolve_as_the_retired_presets(name):
    from tropoi.run.bve.config import BVERunConfig
    _, resolved = resolve(name)
    assert resolved.config == BVERunConfig.resolve({}, RETIRED_BVE_PRESETS[name])


def test_flag_core_definitions_resolve_as_the_flag_interface():
    from tropoi.run.pe.config import PERunConfig
    from tropoi.run.swe.config import SWERunConfig
    assert resolve("williamson2")[1].config == SWERunConfig.resolve({})
    assert resolve("pe-thermal-wave")[1].config == PERunConfig.resolve({})
    assert resolve("williamson5")[1].config == SWERunConfig.resolve(
        {"scenario": "williamson5", "grid": "latlon", "nlat": 64, "nlon": 128, "lmax": 42,
         "duration_days": 15.0, "n_snapshots": 4})


def test_unheated_factory_configurations_are_reachable_by_overrides():
    from tropoi.run.radiative.config import PRESETS
    for name in ("earth-gray-dry", "jupiter-schneider-liu"):
        unheated = PRESETS[name](frictional_heating=False)
        _, resolved = resolve(name, ["physics.frictional_heating=false"])
        assert semantic_differences(resolved.config_dict(), unheated.to_dict()) == []


def test_a_process_can_be_switched_off():
    _, resolved = resolve("earth-gray-dry", ["physics.drag=false"])
    assert resolved.config.drag is None
    with pytest.raises(DocumentError, match="or false"):
        resolve("earth-gray-dry", ["physics.drag=true"])


@pytest.mark.parametrize("name", sorted(definitions()))
def test_every_definition_resolves_and_describes_itself(name):
    document, resolved = resolve(name)
    assert document.content.get("description")
    assert resolved.experiment_id
    json.dumps(resolved.config_dict(), default=str)


# -- user definitions use the same machinery ---------------------------------------------

@pytest.mark.parametrize("name", ["held-suarez-smoke", "mercury-vpw99", "dev-thai-ben2-ck",
                                  "dev-mars-gray-flat-bl-most", "rh4"])
def test_a_copied_definition_resolves_identically(name, tmp_path):
    """Nothing a built-in definition does is unavailable to a user's own
    document: a copy (with its extends chain) outside the package resolves
    to the same configuration."""
    for source in load(name).sources:
        shutil.copy(source["path"], tmp_path / ("copy-" + source["path"].split("/")[-1]))
    for path in tmp_path.iterdir():
        text = path.read_text()
        path.write_text(text.replace('extends = "', 'extends = "copy-'))
    _, builtin = resolve(name)
    _, user = resolve(f"copy-{name}", extra=[tmp_path])
    assert user.experiment_id == f"copy-{name}"
    assert semantic_differences(user.config_dict(), builtin.config_dict()) == []


def test_user_directory_from_the_environment(tmp_path, monkeypatch):
    (tmp_path / "slow-earth.toml").write_text(
        'extends = "rh4"\ndescription = "RH4 on a slowly rotating Earth"\n'
        '[planet]\nrotation_period = "10 d"\n')
    monkeypatch.setenv(PATH_VARIABLE, str(tmp_path))
    assert not definitions()["slow-earth"].builtin
    document, resolved = resolve("slow-earth")
    assert resolved.config.day_hours == 240.0
    assert resolved.config.scenario == "rh4"
    assert [s["builtin"] for s in document.sources] == [True, False]


def test_a_name_defined_twice_is_refused(tmp_path):
    (tmp_path / "rh4.toml").write_text('model = "bve"\n')
    with pytest.raises(DocumentError, match="defined twice"):
        definitions([tmp_path])


def test_a_document_path_is_never_looked_up_by_name(tmp_path):
    path = tmp_path / "rh4.toml"
    path.write_text('model = "bve"\n[initial]\nscenario = "polar_vortices"\n')
    document, resolved = resolve(str(path))
    assert resolved.config.scenario == "polar_vortices"


def test_extends_cycle_is_refused(tmp_path):
    (tmp_path / "a.toml").write_text('extends = "b"\nmodel = "bve"\n')
    (tmp_path / "b.toml").write_text('extends = "a"\nmodel = "bve"\n')
    with pytest.raises(DocumentError, match="cycle"):
        resolve("a", extra=[tmp_path])


# -- explicit handling of inconsistent or unused input ------------------------------------

@pytest.mark.parametrize("override,message", [
    ("planet.colour=blue", "does not use: planet.colour"),
    ('time.duration="1.5 d"', "whole number of days"),
    ('atmosphere.composition="thai_ben1"', "does not use"),
])
def test_held_suarez_refuses(override, message):
    with pytest.raises(DocumentError, match=message):
        resolve("held-suarez-smoke", [override])


def test_two_spellings_of_one_quantity_in_one_document_are_refused(tmp_path):
    path = tmp_path / "spun.toml"
    path.write_text('extends = "held-suarez-smoke"\n[planet]\nrotation_period = "1 d"\n'
                    'angular_velocity_rad_s = 7e-5\n')
    with pytest.raises(DocumentError, match="not several"):
        resolve(str(path))


def test_restating_a_quantity_replaces_its_other_spelling(tmp_path):
    path = tmp_path / "spun.toml"
    path.write_text('extends = "held-suarez-smoke"\n[planet]\nrotation_period = "2 d"\n')
    document, resolved = resolve(str(path))
    assert "angular_velocity_rad_s" not in document.content["planet"]
    assert resolved.config.omega == 2.0 * math.pi / (2.0 * 86400.0)


def test_composition_and_gas_constant_together_are_refused(tmp_path):
    path = tmp_path / "gas.toml"
    path.write_text('model = "radiative"\n[atmosphere]\ncomposition = "thai_ben1"\n'
                    'gas_constant_j_kg_k = 287.0\n')
    with pytest.raises(DocumentError, match="composition determines"):
        resolve(str(path))


def test_orbit_and_tabulated_insolation_together_are_refused():
    with pytest.raises(DocumentError, match="give one or the other"):
        resolve("dev-mars-gray-flat", ['physics.insolation={kind = "diurnal_mean"}'])


def test_overrides_are_recorded_and_change_the_hash():
    base_doc, base = resolve("earth-gray-dry")
    doc, changed = resolve("earth-gray-dry", ["physics.frictional_heating=false"])
    assert doc.overrides == ("physics.frictional_heating=false",)
    assert changed.config.frictional_heating is False
    assert changed.config_sha256() != base.config_sha256()
    assert doc.sha256() != base_doc.sha256()


def test_a_planet_property_is_one_override():
    _, resolved = resolve("held-suarez-smoke", ["planet.rotation_period=inf"])
    assert resolved.config.omega == 0.0
    _, resolved = resolve("dev-mars-gray-flat", ['planet.rotation_period="24 h"'])
    assert resolved.config.omega == 2.0 * math.pi / 86400.0


def test_flag_core_planet_geometry_is_explicit():
    with pytest.raises(DocumentError, match="oblate_volumetric_mean"):
        resolve("rh4", ['planet.geometry="ideal_sphere"'])


# -- documents and durations --------------------------------------------------------------

def test_parse_override_reads_toml_and_falls_back_to_text():
    assert parse_override("planet.radius_m=3.4e6") == (["planet", "radius_m"], 3.4e6)
    assert parse_override("time.duration=10 d") == (["time", "duration"], "10 d")
    assert parse_override("output.plots=[]") == (["output", "plots"], [])
    with pytest.raises(DocumentError):
        parse_override("no-equals-sign")


def test_override_merges_into_a_table():
    doc = {"physics": {"sensible": {"implicit": False, "gustiness": 1.0}}}
    out = apply_overrides(doc, ["physics.sensible={implicit = true}"])
    assert out["physics"]["sensible"] == {"implicit": True, "gustiness": 1.0}
    assert doc["physics"]["sensible"]["implicit"] is False


@pytest.mark.parametrize("text,expected", [
    (600, (600.0, "s")), ("600", (600.0, "s")), ("10 d", (10.0, "d")),
    ("30 min", (30.0, "min")), ("inf", (math.inf, "s")),
])
def test_parse_duration(text, expected):
    assert parse_duration(text) == expected


@pytest.mark.parametrize("bad", ["-1 s", "10 sols", "ten d", True, None, "nan"])
def test_parse_duration_refuses(bad):
    with pytest.raises(ValueError):
        parse_duration(bad)


def test_duration_keeps_the_stated_unit():
    assert duration_in("0.1 d", "d") == 0.1
    assert duration_in("24 h", "h") == 24.0
    assert duration_seconds("6.1 d") == 6.1 * 86400.0


def test_builtin_definitions_ship_with_the_package():
    assert (builtin_directory() / "held-suarez.toml").is_file()
