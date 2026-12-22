"""``tropoi viewer`` up to the window: finding runs, filtering them, and its refusals.

No GPU or display is needed. The window itself is driven by
``tools/spectral_gpu_viewer/run.sh check``.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from tropoi.cli.main import main
from tropoi.representation.visual.gpu_viewer import archive, launch, picker

RUNS = Path(__file__).resolve().parents[1] / "docs" / "runs"
RH4 = RUNS / "20260713T022748Z_rh4_rot24h_r4_l21_dt6h_4a840226"


def test_directories_of_runs_are_searched_newest_first(tmp_path):
    for age, name in enumerate(["new", "old"]):
        shutil.copytree(RH4, tmp_path / name)
        for f in ("config.json", "manifest.json"):
            if (tmp_path / name / f).is_file():
                os.utime(tmp_path / name / f, (1e9 - age * 1e6,) * 2)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "config.json").write_text("{}")
    os.utime(tmp_path / "other" / "config.json", (1e9 - 5e6,) * 2)
    shutil.copytree(RH4, tmp_path / ".cache" / "hidden")
    paths = archive.candidates([tmp_path])
    assert [p.name for p in paths] == ["new", "old", "other"]
    search = archive.Search(paths)
    infos = search.wait()
    search.stop()
    assert search.done and search.checked == 3
    assert len(infos) == 1                     # a copy is listed once, a stray config.json not at all
    assert archive.is_run(RH4) and not archive.is_run(RUNS)


def test_without_arguments_it_looks_under_the_current_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["viewer"]) != 0
    assert "no runs/ directory here" in capsys.readouterr().err
    (tmp_path / "runs").mkdir()
    assert main(["viewer"]) != 0
    assert "no saved runs under runs" in capsys.readouterr().err
    assert main(["viewer", "nowhere"]) != 0
    assert "no such run: nowhere" in capsys.readouterr().err
    monkeypatch.chdir(RUNS.parents[1])
    assert RH4.resolve() in archive.candidates(launch.search_roots([]))


def test_a_named_run_that_cannot_be_opened_says_why(tmp_path, capsys):
    (tmp_path / "config.json").write_text("{}")
    assert main(["viewer", str(tmp_path)]) != 0
    assert capsys.readouterr().err.strip()


def test_the_filter_needs_every_word():
    infos = archive.discover([RUNS])
    hits = [infos[i] for i in picker.matching(infos, "RH4 bve")]
    assert hits and all("rh4" in a.label and a.solver == "bve" for a in hits)
    assert picker.matching(infos, "") == list(range(len(infos)))
    assert picker.matching(infos, "rh4 no-such-run") == []
    assert "BVE" in picker.detail(hits[0])


def test_missing_pyglet_is_reported_with_the_command_to_install_it(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pyglet", None)
    assert main(["viewer", str(RH4)]) != 0
    assert "uv sync --extra viewer" in capsys.readouterr().err


def test_everything_missing_is_listed_at_once(monkeypatch, capsys):
    for name in ("pyglet", "cupy"):
        monkeypatch.setitem(sys.modules, name, None)
    assert main(["viewer", str(RH4)]) != 0
    err = capsys.readouterr().err
    assert "pyglet, which draws the window" in err and "CuPy (" in err


def test_size_is_checked(capsys):
    with pytest.raises(SystemExit):
        main(["viewer", "--size", "300x200"])
    assert "at least" in capsys.readouterr().err
