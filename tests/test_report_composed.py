"""The Held-Suarez report reads a run of the general PE driver: only the
reader is new; criteria and thresholds are those of the original schema."""
import json
import pathlib

from tropoi.cli.compose import expand, to_config
from tropoi.run.held_suarez.report import composed_config, config_mismatches

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "validation" / "held-suarez-public"
ARGV = json.loads((DOCS / "RECONSTRUCTED-INVOCATION.json").read_text())["argv"]
REF = json.loads((ROOT / "docs" / "held_suarez" / "REFERENCE_CONFIG.json").read_text())


def _mapped(argv):
    return composed_config(to_config(*expand(argv)).to_dict())


def test_the_reconstruction_reads_as_run_002_and_matches_the_reference():
    run = json.loads((DOCS / "evidence" / "run-002-config.json").read_text())["config"]
    got = _mapped(ARGV)
    for key in ("days", "spinup_days", "block_days", "l_max", "retained_truncation", "nlat",
                "nlon", "nlev", "radius", "omega", "gravity", "cp_dry", "kappa",
                "hyperdiffusion_order", "hyperdiffusion_efold_days"):
        assert got[key] == run[key], key
    for key in ("sigma_b", "k_f", "k_a", "k_s", "delta_t_y", "delta_theta_z", "t_max",
                "t_min", "p0", "kappa"):
        assert got["forcing"][key] == run["forcing"][key], key
    assert got["extra_processes"] == []
    assert config_mismatches(got, REF) == []


def test_a_changed_drag_timescale_is_a_reference_mismatch():
    i = ARGV.index("--drag")
    changed = ARGV[:i + 2] + ["timescale=172800.0s"] + ARGV[i + 3:]
    mm = config_mismatches(_mapped(changed), REF)
    assert len(mm) == 1 and mm[0].startswith("k_f")


def test_separate_sigma_b_values_cannot_match_the_single_reference_value():
    i = ARGV.index("--drag")
    changed = ARGV[:i + 3] + ["sigma_b=0.8"] + ARGV[i + 4:]
    assert _mapped(changed)["forcing"]["sigma_b"] is None
    assert any(m.startswith("sigma_b") for m in config_mismatches(_mapped(changed), REF))


def test_the_reference_degree_is_the_one_the_driver_applies():
    """With neither a reference degree nor a retained truncation stated, the
    driver applies the e-folding time at the 2/3-rule cut, not at l_max."""
    import dataclasses
    from tropoi.run.radiative.config import RadiativeConfig
    cfg = to_config(*expand(ARGV))
    assert _mapped(ARGV)["hyperdiffusion_reference_degree"] == 42
    bare = dataclasses.replace(cfg, l_max=63, nlat=96, nlon=192, retained_truncation=None,
                               hyperdiffusion_reference_degree=None)
    assert isinstance(bare, RadiativeConfig) and bare.retained_cut == 42
    assert composed_config(bare.to_dict())["hyperdiffusion_reference_degree"] == 42
