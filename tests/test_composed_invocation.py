"""``tropoi run --equations ...``: the strict canonical grammar and the
archived invocation record (reproducibility policy §2, §3, §7). CPU only."""
import json
import pathlib

import pytest

from tropoi.cli.compose import CompositionError, expand, parse, canonical_argv, to_config
from tropoi.run.invocation import (INVOCATION, INVOCATIONS, InvocationError,
                                   check_invocation, record_invocation)

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs" / "validation" / "held-suarez-public"
RECON = json.loads((DOCS / "RECONSTRUCTED-INVOCATION.json").read_text(encoding="utf-8"))
ARGV = RECON["argv"]


def _has_cuda():
    try:
        import cupy as cp
        return cp.is_available()
    except Exception:
        return False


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
    assert check_invocation(rd, ARGV) is True
    record_invocation(rd, ARGV, ARGV, {"out": str(tmp_path)}, new=True)
    doc = json.loads((rd / INVOCATION).read_text())
    assert doc["argv"] == ARGV and doc["command"].startswith("tropoi run --equations")
    assert doc["source"]["package_sha256"]
    assert check_invocation(rd, ARGV) is False
    record_invocation(rd, ARGV, ARGV, {"until": "3600s"}, new=False)
    lines = [json.loads(x) for x in (rd / INVOCATIONS).read_text().splitlines()]
    assert len(lines) == 2 and lines[1]["controls"] == {"until": "3600s"}
    assert lines[1]["source"]["package_sha256"] == doc["source"]["package_sha256"]
    i = ARGV.index("--drag")
    other = ARGV[:i + 2] + ["timescale=172800.0s"] + ARGV[i + 3:]
    with pytest.raises(InvocationError, match="another invocation"):
        check_invocation(rd, other)
    assert json.loads((rd / INVOCATION).read_text()) == doc


def test_a_non_empty_directory_without_a_record_is_refused(tmp_path):
    (tmp_path / "x").write_text("")
    with pytest.raises(InvocationError, match="not empty"):
        check_invocation(tmp_path, ARGV)


def test_a_refused_run_leaves_no_record(tmp_path, monkeypatch, capsys):
    """The driver refuses (here: a modified source tree) before the record."""
    from tropoi.cli import compose
    import tropoi.run.provenance as prov
    pytest.importorskip("cupy", reason="the driver imports CuPy")
    monkeypatch.setattr(prov, "code_identity", lambda: {"git_commit": "x", "git_dirty": True})
    import tropoi.run.radiative.experiment as ex
    monkeypatch.setattr(ex, "code_identity", lambda: {"git_commit": "x", "git_dirty": True})
    assert compose.run_command(ARGV + ["--out", str(tmp_path), "--name", "r"]) == 2
    assert "modified source tree" in capsys.readouterr().err
    assert not (tmp_path / "r" / INVOCATION).exists()


def test_the_command_line_parses_back_to_the_argument_list():
    import shlex
    assert shlex.split(RECON["command"])[2:] == ARGV


def test_every_configuration_field_comes_from_the_invocation(monkeypatch):
    """No driver input is left to a dataclass default: to_config passes every
    field, and a field added later fails here until the grammar states it."""
    import dataclasses
    import tropoi.run.radiative.config as rc
    passed = {}
    real = rc.RadiativeConfig

    def capture(**kw):
        passed.update(kw)
        return real(**kw)
    monkeypatch.setattr(rc, "RadiativeConfig", capture)
    comp, canon = expand(ARGV)
    to_config(comp, canon)
    assert set(passed) == {f.name for f in dataclasses.fields(real)}


@pytest.mark.parametrize("field,value", [("radiation_interval", 2), ("thermal_source", "x"),
                                         ("internal_heat_flux", 1.0), ("convection", {})])
def test_column_only_fields_are_refused_without_column_physics(field, value):
    import dataclasses
    comp, canon = expand(ARGV)
    cfg = to_config(comp, canon)
    with pytest.raises(ValueError, match="without column physics"):
        dataclasses.replace(cfg, **{field: value})


@pytest.mark.parametrize("option,token", [("--checkpoints", "interval=0s"),
                                          ("--checkpoints", "keep=0"),
                                          ("--states", "interval=0s")])
def test_zero_output_intervals_and_retention_are_refused(option, token):
    """A zero interval would divide by zero in the run loop; keep=0 would
    delete the checkpoint just written."""
    argv = list(ARGV)
    i = argv.index(option)
    key = token.split("=")[0]
    j = next(k for k in range(i + 1, len(argv)) if argv[k].startswith(key + "="))
    argv[j] = token
    with pytest.raises(CompositionError, match="must be >= 1"):
        to_config(*expand(argv))


def test_time_mean_is_stated():
    i = ARGV.index("--time-mean")
    assert ARGV[i + 1] == "none"
    assert to_config(*expand(ARGV)).mean_last_days is None
    last = ARGV[:i + 1] + ["last", "interval=8640000s"] + ARGV[i + 2:]
    assert to_config(*expand(last)).mean_last_days == 100


def test_the_stated_transform_evaluator_wins_over_the_environment(monkeypatch):
    """The invocation names the evaluator; TROPOI_SH_BACKEND cannot change it."""
    if not _has_cuda():
        pytest.skip("the PE model builds on the GPU: CUDA/CuPy not available")
    from tropoi.run.radiative.model import build_model
    i = ARGV.index("--grid")
    small = ARGV[:i + 2] + ["nlat=16", "nlon=32", "l_max=11", "retained_truncation=10",
                            "product_quadrature=fine", "transform=dense", "batched=true"] \
        + ARGV[i + 9:]
    j = small.index("--hyperdiffusion")
    small[j + 4] = "reference_degree=10"
    k = small.index("--vertical")
    small[k + 2] = "nlev=3"
    cfg = to_config(*expand(small))
    monkeypatch.setenv("TROPOI_SH_BACKEND", "separable")
    model = build_model(cfg)
    from tropoi.run.provenance import transform_identity
    assert transform_identity(model)["transform_backend"] == "dense"
