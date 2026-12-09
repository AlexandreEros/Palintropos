"""Experiment documents, the catalogue and their resolution (CPU only)."""
from __future__ import annotations

import json
import math
import shutil

import pytest

from tropoi.run.experiment.catalog import (PATH_VARIABLE, builtin_directory, definitions,
                                           load, resolve)
from tropoi.run.experiment.document import DocumentError, apply_overrides, parse_override
from tropoi.temporal.schedule import duration_in, duration_seconds, parse_duration


# -- the recorded configurations ---------------------------------------------------------
#
# The equivalence contract of this migration: a definition that states a
# recorded experiment resolves to the configuration its Python factory
# built, hash for hash, so checkpoints resume and recorded runs keep their
# identity.

def _factories():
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
def test_definition_reproduces_the_recorded_configuration(name, factory):
    _, resolved = resolve(name)
    assert resolved.config.to_dict() == factory().to_dict()
    assert resolved.config_sha256() == factory().sha256()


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


def test_the_recorded_unheated_earth_run_is_reachable_by_overrides():
    """The recorded unheated 300-day run (docs/radiation/evidence) is the
    earth-gray-dry definition with heating off and its own id."""
    evidence = (builtin_directory().parents[4] / "docs" / "radiation" / "evidence"
                / "earth-gray-dry-T21L25-300d" / "config.json")
    recorded = json.loads(evidence.read_text(encoding="utf-8"))
    _, resolved = resolve("earth-gray-dry", ["physics.frictional_heating=false",
                                             'id="earth-gray-dry-T21L25"'])
    assert resolved.config_sha256() == recorded["config_sha256"]


@pytest.mark.parametrize("name,factory_name", [("earth-gray-dry", "earth-gray-dry"),
                                               ("jupiter-schneider-liu",
                                                "jupiter-schneider-liu")])
def test_unheated_factory_configurations_are_reachable_by_overrides(name, factory_name):
    from tropoi.run.radiative.config import PRESETS
    unheated = PRESETS[factory_name](frictional_heating=False)
    _, resolved = resolve(name, ["physics.frictional_heating=false",
                                 f'id="{unheated.experiment_id}"'])
    assert resolved.config_sha256() == unheated.sha256()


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
    assert user.config_dict() == builtin.config_dict()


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
