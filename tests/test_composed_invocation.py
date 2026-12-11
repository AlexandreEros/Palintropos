"""``tropoi run --equations ...``: the strict canonical grammar and the
archived invocation record (reproducibility policy §2, §3, §7). CPU only."""
import json
import pathlib

import pytest

from tropoi.cli.compose import CompositionError, expand, parse, canonical_argv, to_config
from tropoi.run.invocation import INVOCATION, INVOCATIONS, InvocationError, record_invocation

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs" / "validation" / "held-suarez-public"
RECON = json.loads((DOCS / "RECONSTRUCTED-INVOCATION.json").read_text(encoding="utf-8"))
ARGV = RECON["argv"]


def _options(argv):
    """[(start, end)] of each option's tokens."""
    starts = [i for i, t in enumerate(argv) if t.startswith("--")] + [len(argv)]
    return list(zip(starts[:-1], starts[1:]))


def test_the_canonical_form_is_a_fixed_point():
    comp, canon = expand(ARGV)
    assert canon == ARGV
    assert canonical_argv(parse(canon)) == canon


def test_removing_any_option_fails():
    for a, b in _options(ARGV):
        with pytest.raises(CompositionError, match="missing"):
            parse(ARGV[:a] + ARGV[b:])


def test_removing_any_key_fails():
    for i, token in enumerate(ARGV):
        if "=" in token:
            with pytest.raises(CompositionError, match="missing"):
                parse(ARGV[:i] + ARGV[i + 1:])


def test_duplicates_unknowns_and_days_are_refused():
    with pytest.raises(CompositionError, match="twice"):
        parse(ARGV + ["--sponge", "none"])
    with pytest.raises(CompositionError, match="unknown option"):
        parse(ARGV + ["--moisture", "none"])
    i = ARGV.index("--drag")
    bad = ARGV[:i + 2] + ["timescale=1d"] + ARGV[i + 3:]
    with pytest.raises(CompositionError, match="unit"):
        parse(bad)


def test_other_spellings_expand_to_the_same_canonical_invocation():
    i = ARGV.index("--drag")
    spelled = ARGV[:i + 2] + ["sigma_b=0.7", "timescale=24h"] + ARGV[i + 4:]
    assert expand(spelled)[1] == ARGV


def test_the_reconstruction_states_run_002s_recorded_configuration():
    """Meaning, not bits: every value of run 002's archived config.json."""
    run = json.loads((DOCS / "evidence" / "run-002-config.json").read_text())["config"]
    comp, canon = expand(ARGV)
    cfg = to_config(comp, canon)
    f = run["forcing"]
    assert (cfg.radius, cfg.omega, cfg.gravity, cfg.cp) == (
        run["radius"], run["omega"], run["gravity"], run["cp_dry"])
    assert cfg.gas_constant == run["kappa"] * run["cp_dry"]
    assert (cfg.l_max, cfg.retained_truncation, cfg.nlat, cfg.nlon) == (
        run["l_max"], run["retained_truncation"], run["nlat"], run["nlon"])
    assert cfg.vertical == {"kind": "uniform", "nlev": run["nlev"]}
    assert cfg.product_quadrature == run["product_quadrature"]
    assert cfg.batched_transforms == run["batched_transforms"]
    assert cfg.transform_backend == "dense"
    assert (cfg.dt, cfg.t_ref, cfg.raw_nu, cfg.raw_alpha, cfg.damping_scheme) == (
        run["dt"], run["t_ref"], run["raw_nu"], run["raw_alpha"], run["damping_scheme"])
    assert cfg.startup_substeps is run["startup_substeps"] is None
    assert cfg.hyperdiffusion_order == run["hyperdiffusion_order"]
    assert cfg.hyperdiffusion_efold_days == run["hyperdiffusion_efold_days"]
    assert cfg.hyperdiffusion_reference_degree == run["retained_truncation"]
    r = cfg.relaxation
    assert 1.0 / r["free_timescale"] == f["k_a"] and 1.0 / r["surface_timescale"] == f["k_s"]
    for key in ("sigma_b", "t_max", "t_min", "delta_t_y", "delta_theta_z", "p0", "kappa"):
        assert r[key] == f[key]
    assert cfg.drag == {"kind": "held_suarez", "k_f_per_day": 1.0, "sigma_b": f["sigma_b"]}
    assert cfg.drag["k_f_per_day"] / 86400.0 == f["k_f"]
    assert cfg.initial == {"kind": "isothermal", "temperature": run["t_init"],
                           "surface_pressure": run["ps_init"]}
    assert cfg.perturbation == {"kind": "vorticity_per_level",
                                "rms": run["perturbation_amplitude"],
                                "lmin": run["perturbation_lmin"],
                                "lmax": run["perturbation_lmax"], "seed": run["seed"]}
    assert cfg.days == run["days"]
    assert cfg.statistics == {"spinup_days": run["spinup_days"],
                              "block_days": run["block_days"]}
    assert (cfg.checkpoint_every_days, cfg.keep_checkpoints, cfg.state_every_days) == (
        run["checkpoint_every_days"], run["keep_checkpoints"], run["state_every_days"])
    assert not cfg.column_physics and cfg.sponge is None and not cfg.frictional_heating


def test_a_changed_drag_timescale_reaches_the_configuration():
    i = ARGV.index("--drag")
    changed = ARGV[:i + 2] + ["timescale=172800.0s"] + ARGV[i + 3:]
    comp, canon = expand(changed)
    assert to_config(comp, canon).drag["k_f_per_day"] == 0.5


def test_the_record_is_written_once_and_refuses_another_experiment(tmp_path):
    rd = tmp_path / "run"
    record_invocation(rd, ARGV, ARGV, {"out": str(tmp_path)})
    doc = json.loads((rd / INVOCATION).read_text())
    assert doc["argv"] == ARGV and doc["command"].startswith("tropoi run --equations")
    assert doc["source"]["package_sha256"]
    record_invocation(rd, ARGV, ARGV, {"until": "3600s"})
    lines = (rd / INVOCATIONS).read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["controls"] == {"until": "3600s"}
    i = ARGV.index("--drag")
    other = ARGV[:i + 2] + ["timescale=172800.0s"] + ARGV[i + 3:]
    with pytest.raises(InvocationError, match="another invocation"):
        record_invocation(rd, other, other, {})
    assert json.loads((rd / INVOCATION).read_text()) == doc


def test_a_non_empty_directory_without_a_record_is_refused(tmp_path):
    (tmp_path / "x").write_text("")
    with pytest.raises(InvocationError, match="not empty"):
        record_invocation(tmp_path, ARGV, ARGV, {})


def test_the_command_line_parses_back_to_the_argument_list():
    import shlex
    assert shlex.split(RECON["command"])[2:] == ARGV
