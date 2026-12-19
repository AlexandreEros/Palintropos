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
# values, compared exactly and key by key (a key on one side only is a
# difference). It is not a hash requirement: the document schema, its
# derivations and the solvers' configuration layout are free to change. The
# experiment id is an identity, not science, and is not compared.


def semantic_differences(resolved: dict, reference: dict, path: str = "") -> list:
    """Where two configuration mappings state different values."""
    out = []
    for key in sorted(set(resolved) | set(reference)):
        if key in ("experiment_id", "schema") and not path:
            continue
        here = f"{path}{key}"
        if key not in reference or key not in resolved:
            out.append(f"{here}: only in the {'resolved' if key in resolved else 'reference'}")
            continue
        out += _differ(resolved[key], reference[key], here)
    return out


def _differ(a, b, here) -> list:
    if isinstance(a, dict) and isinstance(b, dict):
        return semantic_differences(a, b, here + ".")
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{here}: lengths {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differ(x, y, f"{here}[{i}]")]
    if type(a) is not type(b) and not {type(a), type(b)} <= {int, float}:
        return [f"{here}: {a!r} != {b!r}"]
    return [] if a == b else [f"{here}: {a!r} != {b!r}"]


_DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"


def _recorded_radiative_runs():
    """Every recorded radiative run: the evidence sets and the published runs."""
    found = list((_DOCS / "radiation" / "evidence").glob("*/config.json"))
    found += [p for p in (_DOCS / "runs").glob("*/config.json")
              if "insolation" in json.loads(p.read_text(encoding="utf-8")).get("config", {})]
    return sorted(str(p.parent.relative_to(_DOCS)) for p in found)


def _definition_for(recorded: dict) -> tuple:
    """The definition and overrides that state a recorded radiative run."""
    rid = recorded["experiment_id"]
    overrides = [f'time.duration="{recorded["days"]} d"',
                 f"physics.frictional_heating={str(bool(recorded.get('frictional_heating', False))).lower()}"]
    from tropoi.run.experiment.catalog import definitions
    if rid in definitions():          # recorded by the document machinery
        return rid, overrides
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
    the rotation period; a ``diurnal_mean`` period, absent before, has no effect at zero obliquity
    and is not compared."""
    recorded = dict(recorded)
    ins = dict(recorded.get("insolation") or {})
    kind = ins.get("kind")
    if kind == "tidally_locked":
        ins = {"kind": "orbital", "stellar_constant": ins["stellar_constant"],
               "period": 2.0 * math.pi / recorded["omega"], "eccentricity": 0.0,
               "spin": {"spins_per_orbit": 1, "subsolar_longitude_at_epoch_deg": 0.0}}
    recorded["insolation"] = ins
    return recorded


_NOT_COMPARED = {"diurnal_mean": ("period",)}


@pytest.mark.parametrize("run", _recorded_radiative_runs())
def test_definition_states_the_recorded_radiative_experiment(run):
    """Every recorded radiative run (docs/radiation/evidence) is its
    definition, with the run's duration and heating stated as overrides."""
    recorded = json.loads((_DOCS / run / "config.json").read_text(encoding="utf-8"))["config"]
    name, overrides = _definition_for(recorded)
    _, resolved = resolve(name, overrides)
    current = resolved.config_dict()
    recorded = _read_recorded_insolation(recorded)
    for key in _NOT_COMPARED.get(recorded["insolation"].get("kind"), ()):
        if key not in recorded["insolation"]:
            current["insolation"] = {k: v for k, v in current["insolation"].items() if k != key}
    assert semantic_differences(current, recorded) == []


#: The Held-Suarez production runs (docs/held_suarez/STATUS.md): run 002 is
#: the production definition at the step and damping its provenance states.
_HELD_SUAREZ_RUNS = {
    "hs-T42L20-prod-001": [],
    "hs-T42L20-prod-002": ['integration.step="720 s"', 'integration.damping_scheme="centred"'],
}


@pytest.mark.parametrize("run", sorted(_HELD_SUAREZ_RUNS))
def test_definition_states_the_recorded_held_suarez_runs(run):
    recorded = json.loads((_DOCS / "runs" / run / "config.json").read_text(encoding="utf-8"))
    _, resolved = resolve("held-suarez", _HELD_SUAREZ_RUNS[run])
    assert semantic_differences(resolved.config_dict(), recorded["config"]) == []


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
    assert semantic_differences(resolved.config_dict(), dict(reference, extra=1)) == [
        "extra: only in the reference"]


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


def test_the_run_directory_follows_the_science_not_its_spelling():
    def directory(*overrides):
        return resolve("held-suarez-smoke", list(overrides))[1].plan["run_directory"]
    assert directory() == directory('integration.step="20 min"') == \
        directory('integration.step="1200 s"')
    assert directory('integration.step="900 s"') != directory()
    assert directory().split("/")[-1].startswith("held-suarez-smoke-")


@pytest.mark.parametrize("value", ["2", '{kind="gauss", nlat=4}', '{kind="hex", n=3}',
                                   '{kind="points", lat_deg=[0.0], lon_deg=[]}'])
def test_malformed_airless_columns_are_refused_when_resolved(value):
    with pytest.raises(DocumentError, match="discretization.columns"):
        resolve("mercury-vpw99", [f"discretization.columns={value}"])


def test_a_table_of_another_kind_replaces_the_old_one():
    points = 'discretization.columns={kind="points", lat_deg=[0.0], lon_deg=[90.0]}'
    _, resolved = resolve("mercury-vpw99", [points])
    assert resolved.config.columns == {"kind": "points", "lat_deg": [0.0], "lon_deg": [90.0]}
    _, resolved = resolve("mercury-vpw99", ["discretization.columns={nlat=45}"])
    assert resolved.config.columns == {"kind": "latlon", "nlat": 45, "nlon": 180}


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
                                  "dev-thai-ben2-ck-layer-linear-sand", "rh4"])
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


def test_a_user_document_selects_the_components_no_built_in_definition_uses(tmp_path):
    """The Monin-Obukhov surface layer, the sponge, an explicit interface list,
    the vertical-path shortwave and the equinox epoch."""
    from tropoi.run.radiative.model import build_insolation, build_sigma
    path = tmp_path / "windy.toml"
    path.write_text('''
schema = "palintropos.experiment/1"
model = "radiative"
[planet]
radius_m = 6.371e6
rotation_period = "86163.93442622951 s"   # the sidereal rotation of a 1 d solar day in a 365 d year
gravity_m_s2 = 9.81
mean_solar_day = "1 d"
subsolar_longitude_at_epoch_deg = 0.0
[orbit]
stellar_constant_w_m2 = 1361.0
period = "365 d"
eccentricity = 0.1
obliquity_deg = 25.0
perihelion_longitude_deg = 250.0
epoch = "northern_spring_equinox"
[atmosphere]
gas_constant_j_kg_k = 287.0
kappa = 0.2857
reference_pressure_pa = 1.0e5
[surface]
heat_capacity_j_m2_k = 1.0e7
albedo = 0.3
emissivity = 1.0
initial_temperature_k = 285.0
[initial]
kind = "isothermal"
temperature_k = 264.0
[physics]
convection = false
drag = false
longwave = {kind = "power_law", tau0 = 1.0, exponent = 1.0, p0 = 1.0e5}
shortwave = {kind = "vertical_path", tau0 = 0.2, exponent = 4.0, p0 = 1.0e5}
sensible = {roughness_length = 3.21e-5, gustiness = 0.0, scheme = "monin_obukhov", monin_obukhov = {}, implicit = true}
boundary_layer = {roughness_length = 3.21e-5, rich_crit_pbl = 1.0, frac_inner = 0.1, gustiness = 0.0, scheme = "monin_obukhov", monin_obukhov = {}}
sponge = {bottom_pressure = 5000.0, efold_days = 0.5}
[discretization]
l_max = 22
retained_truncation = 21
nlat = 32
nlon = 64
vertical = {kind = "interfaces", sigma = [0.0, 0.1, 0.4, 1.0]}
[integration]
step = "600 s"
[time]
duration = "1 d"
[output]
state_interval = "1 d"
''')
    cfg = resolve(str(path))[1].config
    assert cfg.sensible["scheme"] == cfg.boundary_layer["scheme"] == "monin_obukhov"
    assert cfg.sponge == {"bottom_pressure": 5000.0, "efold_days": 0.5}
    assert list(build_sigma(cfg).interfaces) == [0.0, 0.1, 0.4, 1.0]
    sky = build_insolation(cfg.insolation).illumination
    assert sky.mean_solar_day == pytest.approx(86400.0, rel=1e-13)
    ls0 = sky.solar_longitude(0.0)                        # t = 0 at the equinox
    assert min(ls0, 2.0 * math.pi - ls0) == pytest.approx(0.0, abs=1e-12)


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
        resolve("dev-thai-ben2", ['physics.insolation={kind = "diurnal_mean"}'])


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
    _, resolved = resolve("earth-gray-dry", ['planet.rotation_period="24 h"'])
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


# -- one rotation: the planet's sidereal rotation reaches the illumination ----------------

def _rotation(resolved):
    from tropoi.physics.insolation import insolation_from_spec
    spec = resolved.config.illumination if resolved.model == "airless" \
        else resolved.config.insolation
    return insolation_from_spec(spec).illumination


def _rotating_mercury(*overrides):
    """mercury-vpw99 with its 3:2 resonance restated as the sidereal rotation."""
    return resolve("mercury-vpw99", ['planet.rotation_period="58.6462 d"', *overrides])[1]


def test_the_planet_rotation_reaches_the_airless_illumination():
    ill = _rotation(_rotating_mercury())
    assert ill.rotation.angular_speed == 2.0 * math.pi / (58.6462 * 86400.0)
    # the mean solar day follows from the sidereal and orbital frequencies
    expected = 1.0 / (1.0 / (58.6462 * 86400.0) - 1.0 / ill.period_s)
    assert ill.mean_solar_day == pytest.approx(expected, rel=1e-12)


def test_an_explicit_zero_rotation_is_a_planet_that_does_not_rotate():
    _, resolved = resolve("mercury-vpw99", ["planet.rotation_period=inf"])
    assert _rotation(resolved).rotation.angular_speed == 0.0
    json.dumps(resolved.config_dict(), allow_nan=False)     # records stay strict JSON


def test_a_retrograde_rotation_keeps_its_axis():
    """Venus: the sidereal rate with the axis flipped (obliquity above 90
    deg) gives the 116.75 d solar day; the same rate with the axis dropped
    would give about 3000 d."""
    _, resolved = resolve("mercury-vpw99", [
        'planet.rotation_period="243.0226 d"', "orbit.obliquity_deg=177.36",
        "orbit.semimajor_axis_au=0.72333566", "orbit.eccentricity=0.00677672"])
    ill = _rotation(resolved)
    assert ill.rotation.is_retrograde
    n, w = 2.0 * math.pi / ill.period_s, 2.0 * math.pi / (243.0226 * 86400.0)
    assert ill.mean_solar_day == pytest.approx(2.0 * math.pi / (w + n), rel=1e-12)
    assert 116.0 < ill.mean_solar_day / 86400.0 < 117.5


def test_a_body_locked_to_its_planet_is_not_locked_to_its_star():
    """The Moon, to first order: a heliocentric orbit and the sidereal
    rotation that keeps it facing Earth. The Sun crosses every longitude in
    a synodic month; nothing stays permanently dark."""
    sidereal, year = 27.321661 * 86400.0, 365.256363 * 86400.0
    _, resolved = resolve("mercury-vpw99", [
        f'planet.rotation_period="{sidereal!r} s"', "orbit.semimajor_axis_au=1.0",
        f'orbit.period="{year!r} s"', "orbit.eccentricity=0.0"])
    ill = _rotation(resolved)
    synodic = 1.0 / (1.0 / sidereal - 1.0 / year)
    assert ill.mean_solar_day == pytest.approx(synodic, rel=1e-12)
    longitudes = sorted(ill.subsolar_point(k * synodic / 12)[1] % (2.0 * math.pi)
                        for k in range(12))
    gaps = [b - a for a, b in zip(longitudes, longitudes[1:])]
    gaps.append(2.0 * math.pi - longitudes[-1] + longitudes[0])
    assert max(gaps) < math.radians(31.0)      # twelve even steps round the globe


def test_one_rotation_drives_the_atmosphere_and_the_sky():
    _, resolved = resolve("dev-thai-ben2", ['planet.rotation_period="24 h"'])
    assert resolved.config.omega == 2.0 * math.pi / 86400.0
    assert _rotation(resolved).rotation.angular_speed == resolved.config.omega


def test_two_different_rotations_are_refused():
    with pytest.raises(DocumentError, match="one rotation"):
        resolve("dev-thai-ben2", ['planet.mean_solar_day="24 h"'])
