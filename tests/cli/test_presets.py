"""Named experiments through the public CLI, and explicit-value precedence."""
from __future__ import annotations

import pytest

from tropoi.run.bve.config import BASE_DEFAULTS, SECONDS_PER_DAY
from tropoi.run.experiment.catalog import definitions, resolve

from .conftest import (
    ADDITIVE_CONFIG_KEYS,
    LEGACY_CONFIG_KEYS,
    run_tropoi_stubbed,
)


def test_definition_value_beats_ordinary_default(stub_execute_run):
    cfg = run_tropoi_stubbed(["run", "two-vortices-quick"], stub_execute_run)
    assert cfg.lmax == 8
    assert cfg.duration_days == 0.02
    assert cfg.dt_snapshots == 864.0
    assert cfg.snapshot_mode == "interval"
    assert cfg.viscosity == 0.0
    assert cfg.out == "runs"


def test_override_beats_definition(stub_execute_run):
    cfg = run_tropoi_stubbed(
        ["run", "two-vortices-quick", "--set", "discretization.l_max=10"],
        stub_execute_run)
    assert cfg.lmax == 10
    assert cfg.scenario == "two_vortices"


def test_ordinary_default_without_definition(stub_execute_run):
    cfg = run_tropoi_stubbed(["run", "bve"], stub_execute_run)
    assert cfg.lmax == BASE_DEFAULTS["lmax"] == 21


def test_snapshot_count_replaces_the_definitions_interval(stub_execute_run):
    cfg = run_tropoi_stubbed(
        ["run", "two-vortices-quick", "--set", "output.snapshots=5"], stub_execute_run)
    assert cfg.snapshot_mode == "count"
    assert cfg.dt_snapshots == pytest.approx(0.02 * SECONDS_PER_DAY / 4)


def test_rh4_matches_documented_configuration(stub_execute_run):
    cfg = run_tropoi_stubbed(["run", "rh4"], stub_execute_run)
    assert cfg.scenario == "rh4"
    assert cfg.lmax == 21 and cfg.resolution == 4
    assert cfg.day_hours == 24.0
    assert cfg.dt_snapshots == 21600.0
    assert cfg.experiment == "validation-rh4"


def test_out_option_reaches_the_solver(stub_execute_run, tmp_path):
    cfg = run_tropoi_stubbed(["run", "rh4", "--out", str(tmp_path)], stub_execute_run)
    assert cfg.out == str(tmp_path)


@pytest.mark.parametrize("name", sorted(n for n in definitions()
                                        if resolve(n)[1].model == "bve"))
def test_every_bve_experiment_resolves(name, stub_execute_run):
    cfg = run_tropoi_stubbed(["run", name], stub_execute_run)
    assert set(cfg.to_run_config_dict()) == LEGACY_CONFIG_KEYS | ADDITIVE_CONFIG_KEYS
