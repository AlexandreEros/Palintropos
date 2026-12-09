"""Reusable input definitions (tropoi/inputs): discovery, derived quantities,
use in experiments, and user definitions. CPU only."""
from __future__ import annotations

import json
import subprocess
import sys
import pathlib

import pytest

from tropoi import inputs
from tropoi.physics.planets import PLANETS
from tropoi.run.experiment import configure, resolve
from tropoi.run.experiment.components import derived
from tropoi.run.experiment.document import DocumentError

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("collection", ["planets", "stars", "surfaces", "systems"])
def test_every_builtin_definition_reads_and_derives(collection):
    known = inputs.entries(collection)
    assert known and all(e.builtin for e in known.values())
    for name in known:
        derived(collection, name)


def test_the_j2000_catalogue_covers_the_planets_and_eight_largest_moons():
    content, _ = inputs.load("systems", "j2000")
    bodies = content["bodies"]
    planets = {"mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"}
    moons = {"moon", "io", "europa", "ganymede", "callisto", "titan", "titania", "triton"}
    assert set(bodies) == planets | moons
    assert all(bodies[p]["primary"] == "sun" for p in planets)
    assert content["epoch"]["julian_date_tdb"] == 2451545.0
    for name in planets | moons:           # every catalogued body has a planet definition
        assert name in inputs.entries("planets")


@pytest.mark.parametrize("body", ["earth", "mars", "jupiter", "saturn", "venus"])
def test_obliquity_from_the_iau_pole_and_j2000_orbit_matches_the_fact_sheets(body):
    """The ICRF pole and the J2000 ecliptic orbit give the obliquity that
    physics/planets.py states (rounded fact-sheet values)."""
    orbit = derived("planets", body)["orbit"]
    assert orbit["obliquity_deg"] == pytest.approx(PLANETS[body].rotation.obliquity_deg,
                                                   abs=0.015)


@pytest.mark.parametrize("body,ls", [("earth", 282.9), ("mars", 251.0)])
def test_solar_longitude_of_perihelion(body, ls):
    assert derived("planets", body)["orbit"]["perihelion_ls_deg"] == pytest.approx(ls, abs=0.05)


def test_retrograde_rotators_have_obliquity_above_ninety_degrees():
    venus = derived("planets", "venus")
    assert venus["retrograde"] and venus["orbit"]["obliquity_deg"] > 90.0
    assert derived("planets", "uranus")["orbit"]["obliquity_deg"] > 90.0


def test_derived_orbit_period_and_irradiance():
    mars = derived("planets", "mars")["orbit"]
    assert mars["period_h"] / 24.0 == pytest.approx(686.98, abs=0.05)
    assert mars["irradiance_at_semimajor_axis_w_m2"] == pytest.approx(586.2, abs=0.2)
    earth = derived("planets", "earth")
    assert earth["sidereal_rotation_period_h"] == pytest.approx(23.9345, abs=1e-4)


def test_thai_sand_derives_its_conductivity():
    assert derived("surfaces", "thai-sand")["strata"][0]["conductivity_w_m_k"] == 2.0
    cfg = configure("mercury-vpw99", 'surface.definition="thai-sand"')
    (stratum,) = cfg.strata
    assert stratum["contact_conductivity"] == 2.0
    assert stratum["density"] == 1.0
    assert stratum["heat_capacity"]["coefficients"] == [2.0e6]
    assert stratum["bottom"] == 3.0
    assert (cfg.albedo, cfg.emissivity, cfg.geothermal_flux) == (0.3, 1.0, 0.0)


def test_a_stratum_states_thermal_inertia_or_conductivity_not_both(tmp_path):
    (tmp_path / "surfaces").mkdir()
    (tmp_path / "surfaces" / "over.toml").write_text(
        'schema = "palintropos.surface/1"\nalbedo = 0.1\nemissivity = 1.0\n'
        'geothermal_flux_w_m2 = 0.0\ndepth_m = 1.0\n'
        '[[strata]]\nvolumetric_heat_capacity_j_m3_k = 1e6\nthermal_inertia_si = 1000.0\n'
        'conductivity_w_m_k = 1.0\n')
    with pytest.raises(DocumentError, match="exactly one"):
        resolve("mercury-vpw99", ['surface.definition="over"'], extra=[tmp_path])


def test_explicit_values_override_a_definition():
    cfg = configure("mercury-vpw99", "surface.depth_m=4.0", "surface.albedo=0.2")
    assert cfg.strata[-1]["bottom"] == 4.0 and cfg.albedo == 0.2
    assert cfg.radius_m == 2440500.0            # the experiment's own radius, not the IAU mean
    _, resolved = resolve("mercury-vpw99", ['planet.radius_m=2439400.0'])
    assert resolved.config.radius_m == 2439400.0


def test_a_definition_and_the_same_values_inline_are_one_execution(tmp_path):
    """Naming a surface definition or writing its values into the document
    is the same experiment (same execution fingerprint)."""
    surface, _ = inputs.load("surfaces", "vpw99")
    document, by_name = resolve("mercury-vpw99")
    content = json.loads(json.dumps(document.content))
    content["surface"] = {k: surface[k] for k in ("albedo", "emissivity",
                                                  "geothermal_flux_w_m2", "depth_m", "strata")}
    content["planet"].pop("definition")
    content["planet"]["radius_m"] = by_name.config.radius_m
    content["star"] = {"luminosity_w": 3.828e26, "gm_m3_s2": 1.3271244e20}
    content["provenance"].update(surface["provenance"])
    path = tmp_path / "inline.json"
    path.write_text(json.dumps(content))
    _, inline = resolve(str(path))
    assert inline.execution_fingerprint() == by_name.execution_fingerprint()


def test_a_value_the_document_states_must_be_used():
    """Values a definition offers may go unused; the same value stated in
    the document may not (the airless model has no use for gravity)."""
    resolve("mercury-vpw99")                    # the mercury definition offers gravity
    with pytest.raises(DocumentError, match="planet.gravity_m_s2"):
        resolve("mercury-vpw99", ["planet.gravity_m_s2=3.7"])


def test_unknown_definition_names_the_listing_command():
    with pytest.raises(DocumentError, match="tropoi list surfaces"):
        resolve("mercury-vpw99", ['surface.definition="basalt"'])


def test_user_definitions_are_found_by_the_same_machinery(tmp_path, monkeypatch):
    (tmp_path / "surfaces").mkdir()
    (tmp_path / "surfaces" / "dense-sand.toml").write_text(
        'schema = "palintropos.surface/1"\nname = "dense sand"\nalbedo = 0.25\n'
        'emissivity = 0.9\ngeothermal_flux_w_m2 = 0.0\ndepth_m = 2.0\n'
        '[[strata]]\nname = "sand"\nvolumetric_heat_capacity_j_m3_k = 2.5e6\n'
        'conductivity_w_m_k = 1.5\n')
    monkeypatch.setenv(inputs.PATH_VARIABLE, str(tmp_path))
    assert not inputs.entries("surfaces")["dense-sand"].builtin
    document, resolved = resolve("mercury-vpw99", ['surface.definition="dense-sand"'])
    assert resolved.config.albedo == 0.25
    assert resolved.config.strata[0]["contact_conductivity"] == 1.5
    assert any(s.get("collection") == "surfaces" and not s["builtin"] for s in document.sources)


def test_the_user_data_directory_is_a_definition_root(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    (tmp_path / "tropoi" / "stars").mkdir(parents=True)
    (tmp_path / "tropoi" / "stars" / "red.toml").write_text(
        'schema = "palintropos.star/1"\nname = "a red dwarf"\ntemperature_k = 3000.0\n'
        'radius_rsun = 0.2\nsource = "test"\n')
    assert "red" in inputs.entries("stars")


def test_a_name_defined_in_two_roots_is_refused(tmp_path):
    (tmp_path / "planets").mkdir()
    (tmp_path / "planets" / "mars.toml").write_text('schema = "palintropos.planet/1"\n')
    with pytest.raises(inputs.InputError, match="defined twice"):
        inputs.entries("planets", [tmp_path])


def _tropoi(*argv, env=None):
    code = ("import sys\nfrom tropoi.cli.main import main\nrc = main(sys.argv[1:])\n"
            "assert 'cupy' not in sys.modules, 'CuPy was imported'\nsys.exit(rc)\n")
    return subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True, encoding="utf-8",
                          cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin",
                                         **(env or {})})


@pytest.mark.parametrize("argv", [("list", "planets"), ("list", "stars"), ("list", "surfaces"),
                                  ("list", "systems"), ("inspect", "planet", "mars"),
                                  ("inspect", "star", "sun"), ("inspect", "surface", "vpw99"),
                                  ("inspect", "system", "j2000"),
                                  ("inspect", "experiment", "mercury-vpw99")])
def test_discovery_and_inspection_never_import_cupy(argv, tmp_path):
    r = _tropoi(*argv, env={"XDG_DATA_HOME": str(tmp_path)})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip()


def test_inspect_reports_an_unknown_definition(tmp_path):
    r = _tropoi("inspect", "planet", "vulcan", env={"XDG_DATA_HOME": str(tmp_path)})
    assert r.returncode == 2 and "unknown planet 'vulcan'" in r.stderr


@pytest.mark.parametrize("surface", ["vpw99", "vpw99-top", "vpw99-bot"])
def test_vpw99_surfaces_state_the_ledlow_1992_law(surface):
    """The law is written once as data; it must be the law the code verifies."""
    from tropoi.physics.materials import heat_capacity_from_dict, ledlow_1992
    content, _ = inputs.load("surfaces", surface)
    for stratum in content["strata"]:
        assert heat_capacity_from_dict(stratum["heat_capacity"]).to_dict() == \
            ledlow_1992().to_dict()


def test_a_conductive_substrate_under_an_atmosphere_is_reported_unsupported():
    """thai-sand is a conductive substrate; the radiative model has a slab.
    The combination is refused by name, never collapsed into a slab."""
    with pytest.raises(DocumentError, match="'thai-sand' describes a conductive substrate, "
                                            "which the radiative model does not have"):
        resolve("dev-thai-ben2", ['surface.definition="thai-sand"'])


def test_a_planet_definition_in_an_atmospheric_experiment(tmp_path):
    """Component references are not airless-specific. Held-Suarez on the
    'earth' definition takes radius, gravity and rotation from it, unless the
    document states the protocol's own values (which then win)."""
    document, protocol = resolve("held-suarez-smoke", ['planet.definition="earth"'])
    assert protocol.config_dict() == resolve("held-suarez-smoke")[1].config_dict()
    content = json.loads(json.dumps(resolve("held-suarez-smoke")[0].content))
    content["planet"] = {"definition": "earth"}
    path = tmp_path / "hs-earth.json"
    path.write_text(json.dumps(content))
    _, resolved = resolve(str(path))
    earth = derived("planets", "earth")
    cfg = resolved.config
    assert cfg.radius == earth["radius_m"]
    assert cfg.gravity == earth["gravity_m_s2"]
    assert cfg.omega == earth["angular_velocity_rad_s"]


_FACTORIES = json.loads((ROOT / "tests" / "data" / "airless_factory_configs.json").read_text())


@pytest.mark.parametrize("key", sorted(_FACTORIES["configs"]))
def test_mercury_definitions_state_the_retired_factories(key):
    """The retired Mercury factories' configurations (recorded at main
    2537a5a), stated by the experiment and its planet, star and surface
    definitions: equal quantity by quantity, apart from the experiment id
    and the TOP/BOT material provenance text, which was corrected."""
    from test_experiments import semantic_differences
    reference = _FACTORIES["configs"][key]
    if key == "hayne2017-analogue":
        cfg = configure("mercury-hayne2017-analogue")
    else:
        _, model, flux = key.split("-")
        surface = {"TWO": "vpw99", "TOP": "vpw99-top", "BOT": "vpw99-bot"}[model]
        cfg = configure("mercury-vpw99", f'surface.definition="{surface}"',
                        f"surface.geothermal_flux_w_m2={float(flux[1:])!r}",
                        f'provenance.geothermal_flux="{reference["provenance"]["geothermal_flux"]}"')
    ours = cfg.to_dict()
    ignored = {"experiment_id"}
    if "TOP" in key or "BOT" in key:
        ignored.add("provenance.material")
    differences = [d for d in semantic_differences(ours, reference)
                   if d.split(":")[0].split(" ")[0] not in ignored]
    assert differences == []


# -- review of #119: regressions ------------------------------------------------------------

@pytest.mark.parametrize("experiment", ["held-suarez-smoke", "mercury-vpw99"])
@pytest.mark.parametrize("section", ["atmosphere", "initial", "orbit"])
def test_a_definition_in_a_section_without_definitions_is_refused(experiment, section):
    """Only planet, star and surface name definitions. Elsewhere a
    ``definition`` is refused: never accepted unread, which would run another
    experiment than the one asked for."""
    with pytest.raises(DocumentError, match=rf"{section}\.definition: only the planet, "
                                            r"star, surface sections name definitions"):
        resolve(experiment, [f'{section}.definition="nonexistent"'])


def test_explicit_strata_over_a_surface_definition_without_strata(tmp_path):
    """A boundary-only surface (albedo, emissivity, basal flux) combines with
    the document's own layers."""
    (tmp_path / "surfaces").mkdir()
    (tmp_path / "surfaces" / "boundary.toml").write_text(
        'schema = "palintropos.surface/1"\nalbedo = 0.25\nemissivity = 0.9\n'
        "geothermal_flux_w_m2 = 0.0\n")
    layer = ('surface.strata=[{name = "sand", volumetric_heat_capacity_j_m3_k = 2e6, '
             'thermal_inertia_si = 2000.0, bottom = 2.0}]')
    _, resolved = resolve("mercury-vpw99", ['surface.definition="boundary"', layer],
                          extra=[tmp_path])
    cfg = resolved.config
    assert (cfg.albedo, cfg.emissivity) == (0.25, 0.9)
    assert [s["name"] for s in cfg.strata] == ["sand"]


@pytest.mark.parametrize("collection, name", [("planets", "mars"), ("planets", "moon"),
                                              ("stars", "sun"), ("surfaces", "thai-sand")])
def test_a_definition_inspected_by_path_is_the_named_one(collection, name):
    path = str(ROOT / "src" / "tropoi" / "inputs" / collection / f"{name}.toml")
    assert derived(collection, path) == derived(collection, name)


def test_inspect_by_path_from_the_cli(tmp_path):
    path = str(ROOT / "src" / "tropoi" / "inputs" / "planets" / "mars.toml")
    r = _tropoi("inspect", "planet", path, env={"XDG_DATA_HOME": str(tmp_path)})
    assert r.returncode == 0, r.stderr
    assert "obliquity_deg" in r.stdout


def test_an_unreadable_definition_is_an_input_error(tmp_path):
    """A file that cannot be read (here a directory with a definition's
    name) is an InputError: listed as invalid, refused by inspect and by a
    document naming it, never a traceback."""
    (tmp_path / "surfaces" / "broken.toml").mkdir(parents=True)
    with pytest.raises(inputs.InputError, match="cannot be read"):
        inputs.load("surfaces", "broken", [tmp_path])
    with pytest.raises(DocumentError, match="cannot be read"):
        resolve("mercury-vpw99", ['surface.definition="broken"'], extra=[tmp_path])
    env = {"XDG_DATA_HOME": str(tmp_path / "none"), inputs.PATH_VARIABLE: str(tmp_path)}
    listed = _tropoi("list", "surfaces", env=env)
    assert listed.returncode == 1 and "broken" in listed.stdout and "INVALID" in listed.stdout
    assert "Traceback" not in listed.stderr
    inspected = _tropoi("inspect", "surface", "broken", env=env)
    assert inspected.returncode == 2 and "cannot be read" in inspected.stderr
    assert "Traceback" not in inspected.stderr


def test_an_unreadable_experiment_document_is_a_document_error(tmp_path, monkeypatch):
    """The experiment document path has the same contract (a read failure,
    e.g. permission denied, is a DocumentError)."""
    path = tmp_path / "experiment.toml"
    path.write_text('model = "airless"\n')
    real = pathlib.Path.read_bytes

    def denied(self):
        if self == path:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self)
    monkeypatch.setattr(pathlib.Path, "read_bytes", denied)
    with pytest.raises(DocumentError, match="cannot be read .Permission denied."):
        resolve(str(path))
