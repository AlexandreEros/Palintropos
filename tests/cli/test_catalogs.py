"""Experiment/scenario listing and scenario-registry parity."""
from __future__ import annotations

import pytest

from tropoi.cli.main import SCENARIOS, main
from tropoi.run.experiment.catalog import definitions, resolve


def test_list_experiments_shows_what_run_resolves(capsys):
    assert main(["list", "experiments"]) == 0
    lines = capsys.readouterr().out.splitlines()
    listed = {line.split()[0]: line.split()[1] for line in lines}
    assert set(listed) == set(definitions())
    for name, model in listed.items():
        assert resolve(name)[1].model == model


def test_list_experiments_by_model(capsys):
    assert main(["list", "experiments", "--model", "held_suarez"]) == 0
    names = {line.split()[0] for line in capsys.readouterr().out.splitlines()}
    assert names == {n for n in definitions() if resolve(n)[1].model == "held_suarez"}


def test_list_scenarios_output(capsys):
    assert main(["list", "scenarios"]) == 0
    out = capsys.readouterr().out
    for name in SCENARIOS:
        assert name in out


def test_scenario_choices_match_initial_conditions():
    pytest.importorskip("cupy")
    from tropoi.spatial.initialization.bve import INITIAL_CONDITIONS
    assert set(SCENARIOS) == set(INITIAL_CONDITIONS)
