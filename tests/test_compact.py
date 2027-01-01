"""Compact files: a run as a few functions of time (representation/archive/compact.py)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from tropoi.representation.archive import compact as c
from tropoi.representation.archive.trop import Trop, TropError, TropWriter

DAY, ORBIT, L, K = 600.0, 600.0 * 40, 4, 3
DEGREE = np.concatenate([np.arange(m, L + 1) for m in range(L + 1)])
ORDER = np.concatenate([np.full(L + 1 - m, m) for m in range(L + 1)])
ROWS = 3 * K + 1
VARIANCE = dict(wind={r: np.where(DEGREE > 0, 1.0 / np.maximum(DEGREE * (DEGREE + 1), 1), 0.0) for r in range(2 * K)},
                T={r: np.where(ORDER == 0, 1.0, 2.0) / K for r in range(2 * K, 3 * K)}, **{"ln pₛ": {3 * K: np.where(ORDER == 0, 1.0, 2.0)}})


def write(path, states, skin, times):
    """A capsule of packed ``states`` (time, row, coefficient) and a skin temperature (time, latitude, longitude)."""
    S, ny, nx = skin.shape
    w = TropWriter(path)
    full = np.zeros((S, ROWS, L + 1, L + 1), np.complex64)
    full[:, :, DEGREE, ORDER] = states
    names = [dict(name=n, representation="spectral", units="1", offset=0.0) for n in ("zeta", "delta", "temperature")]
    axis = dict(times_s=list(map(float, times)))
    w.array("atmosphere", (3, K, L + 1, L + 1), np.complex64, full[:, :-1].reshape(S, 3, K, L + 1, L + 1), S, dict(axis, variables=names))
    surface = np.zeros((S, 2, 1, max(ny, L + 1), max(nx, L + 1)), np.complex64)
    surface[:, 0, 0, :L + 1, :L + 1], surface[:, 1, 0, :ny, :nx] = full[:, -1], skin
    w.array("surface", surface.shape[1:], np.complex64, surface, S, dict(axis, variables=[
        dict(name="ln_ps", representation="spectral", units="1", offset=0.0),
        dict(name="surface_temperature", representation="grid", units="K", offset=0.0, extent=[ny, nx])]))
    w.array("substrate", (0, 0, 0, 0), np.float32, (), 0, dict(times_s=[], variables=[]))
    flux = np.random.default_rng(3).uniform(50, 400, (2, 1, K + 1, ny, nx)).astype(np.float32)
    w.array("radiation", flux.shape[1:], np.float32, flux, 2, dict(times_s=[0.0, float(times[-1])], variables=[
        dict(name="lw_up", representation="grid", units="W", offset=0.0)]))
    w.close(dict(name="toy", run_id="toy", model="pe", solver="pe", configuration={}, constants={}, vertical={}, invocation=["tropoi", "run"],
                 horizontal=dict(l_max=L, retained_truncation=None, nlat=ny, nlon=nx, grid="latlon")))
    w.publish()
    return flux


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Two orbits at six states a day: a climate on two clocks, weather of three patterns, and a first state of its own."""
    rng = np.random.default_rng(1)
    times = np.arange(481) * DAY / 6
    clocks = [c.clock("solar day", "H", "q", DAY, 0.0, times, DAY / 6), c.clock("orbit", "M", "p", ORBIT, -0.3 * ORBIT, times, DAY / 6)]
    basis = c._Basis(times, clocks, 2)

    def pattern(n, *shape):
        x = rng.standard_normal((n, *shape)) + 1j * rng.standard_normal((n, *shape))
        return x

    climate = pattern(basis.count, ROWS, DEGREE.size) / (1 + np.arange(basis.count))[:, None, None]
    climate[0] *= 20
    series = np.stack([np.cumsum(rng.standard_normal(times.size)) for _ in range(3)], axis=1)
    series = 0.3 * (series - series.mean(0)) / series.std(0)
    x = np.einsum("tj,jrk->trk", basis.smooth(times), climate) + np.einsum("tj,jrk->trk", series, pattern(3, ROWS, DEGREE.size))
    x[0] += 5 * pattern(1, ROWS, DEGREE.size)[0]
    x[..., ORDER == 0] = x[..., ORDER == 0].real
    x[:, :2 * K, DEGREE == 0] = 0
    skin = 200 + np.einsum("tj,jyx->tyx", basis.smooth(times), rng.standard_normal((basis.count, 6, 8)))
    path = tmp_path_factory.mktemp("runs") / "toy.trop"
    flux = write(path, x.astype(np.complex64), skin.astype(np.float32), times)
    return dict(path=path, x=x.astype(np.complex64), skin=skin, times=times, clocks=clocks, flux=flux)


def made(run, name, **options):
    out = run["path"].with_name(name)
    if not out.exists():
        c.compact(run["path"], out, clocks=run["clocks"], variance=VARIANCE, log=lambda text: None, **options)
    return c._Compact(out)


def rebuilt(f):
    return np.einsum("tj,jrk->trk", f.basis.table, f.fields())


def test_clocks_have_the_harmonics_the_states_resolve():
    times = np.arange(481) * 100.0
    day = c.clock("day", "H", "q", 600.0, 0.0, times, 100.0)
    assert day.harmonics == 3 and day.tick is not None and day.functions(0.1).size == 6            # the third at two states a cycle: no sine
    assert c.clock("day", "H", "q", 650.0, 0.0, times, 100.0).functions(0.1).size == 7
    assert c.clock("day", "H", "q", 250.0, 0.0, times, 100.0).harmonics == 1
    assert c.clock("day", "H", "q", 150.0, 0.0, times, 100.0) is None                             # less than two states a cycle
    assert c.clock("year", "M", "p", 5e4, 0.0, times, 100.0) is None                              # a run of less than one cycle
    assert c.clock("year", "M", "p", 2e4, 0.0, times, 100.0, 0) is None


def test_climate_and_weather_are_found_and_what_is_left_is_what_is_recorded(run):
    f = made(run, "one.trop", modes=1)
    left, y = f.metadata["left_out"], rebuilt(f)
    assert f.basis.parts == dict(clocks=42, slow=2, modes=1, exact=2)
    for name, rows in VARIANCE.items():
        w, r = np.stack(list(rows.values())), list(rows)
        e = (np.abs(y - run["x"])[:, r] ** 2 * w).sum((1, 2)) / (4 * math.pi)
        assert left["mean_square"][name] == pytest.approx(e.mean(), rel=1e-3)
        assert left["worst"][name]["state"] == e.argmax()
    fewer, more = (made(run, f"{n}.trop", modes=m).metadata["left_out"]["held"] for n, m in (("none", 0), ("three", 3)))
    for name in VARIANCE:
        assert fewer[name] < left["held"][name] < more[name]
        assert more[name] > 1 - 1e-5                  # the run has no more than three patterns beside the clocks


def test_every_mode_gives_the_run_back(run):
    """Kept whole, the decomposition is a change of coordinates: single precision is all it loses."""
    short = run["path"].with_name("short.trop")
    write(short, run["x"][:40], run["skin"][:40].astype(np.float32), run["times"][:40])
    out = short.with_name("short-all.trop")
    day = c.clock("solar day", "H", "q", DAY, 0.0, run["times"][:40], DAY / 6)
    c.compact(short, out, clocks=[day], variance=VARIANCE, modes=40, log=lambda text: None)
    y, x = rebuilt(c._Compact(out)), run["x"][:40]
    assert np.abs(y - x).max() < 2e-5 * np.abs(x).max()


def test_more_modes_never_hold_less(run):
    """Also past the last pattern of the run, where the search has only arbitrary directions left."""
    held = [made(run, f"more-{n}.trop", modes=n).metadata["left_out"]["held"] for n in (1, 3, 40)]
    for name in VARIANCE:
        assert held[0][name] < held[1][name] and held[2][name] > held[1][name] - 1e-5
    assert made(run, "more-40.trop", modes=40).basis.parts["modes"] < 40


@pytest.mark.parametrize("states, orbit, functions, told", [(43, 7, 44, 41), (241, 6, 44, 38)])
def test_functions_that_the_states_cannot_tell_apart(tmp_path, states, orbit, functions, told):
    """More functions of the clocks than states; and an orbit of six days, where harmonic 3 of the orbit is also harmonic 1 of the day less 3
    of the orbit: the 36 states of an orbit have 36 frequencies, with the trend 38 functions."""
    rng, times = np.random.default_rng(5), np.arange(states) * DAY / 6
    clocks = [c.clock("solar day", "H", "q", DAY, 0.0, times, DAY / 6), c.clock("orbit", "M", "p", orbit * DAY, 0.0, times, DAY / 6)]
    basis = c._Basis(times, clocks, 2)
    F = rng.standard_normal((basis.count, ROWS, DEGREE.size)) + 0j
    F[:, :2 * K, DEGREE == 0] = 0
    x = np.einsum("tj,jrk->trk", basis.smooth(times), F).astype(np.complex64)
    write(tmp_path / "short.trop", x, np.ones((states, 6, 8), np.float32), times)
    said = []
    meta = c.compact(tmp_path / "short.trop", tmp_path / "out.trop", clocks=clocks, variance=VARIANCE, modes=0, log=said.append)
    assert basis.count == functions and meta["temporal"]["told_apart"] == told and any("told apart" in s for s in said)
    assert min(meta["left_out"]["held"].values()) > 1 - 1e-8
    with c._Compact(tmp_path / "out.trop") as f:
        assert np.allclose(rebuilt(f), x, atol=1e-3 * np.abs(x).max()) and np.abs(f.fields()).max() < 10 * np.abs(F).max()


def test_first_and_last_state_are_exact(run):
    f = made(run, "none.trop", modes=0)
    y = rebuilt(f)
    scale = np.abs(run["x"]).max()
    assert np.abs(y[[0, -1]] - run["x"][[0, -1]]).max() < 1e-6 * scale
    assert np.abs(y[1] - run["x"][1]).max() > 1e-3 * scale


def test_gridded_fields_are_on_the_functions_or_keep_their_samples(run):
    f = made(run, "three.trop", modes=3)
    on, G = f.grid("surface")
    skin = np.einsum("tj,jyx->tyx", f.basis.table, G[:, 0, 0])
    assert on and np.abs(skin - run["skin"]).max() < 1e-3
    on, X = f.grid("radiation")
    assert not on and np.abs(X - run["flux"]).max() < 350 / 65535


def test_lattice_gives_the_amplitude_at_each_sum_of_harmonics(run):
    t, clocks = run["times"], run["clocks"]
    basis = c._Basis(t, clocks)
    H, M = (2 * math.pi * k.phase(t) for k in clocks)
    for q, p in ((1, 0), (1, -2), (2, 3), (0, 1)):
        wave = np.exp(1j * (q * H + p * M))
        F = np.linalg.lstsq(basis.table.astype(float), wave, rcond=None)[0]
        found = {ks: abs(row @ F) for ks, row in basis.lattice().items()}
        assert found.pop((q, p)) == pytest.approx(1, abs=1e-5) and max(found.values()) < 1e-5


def test_phases_and_times_between_states(run):
    f = made(run, "three.trop", modes=3)
    b, t = f.basis, run["times"]
    at = 100
    phases = {k.name: k.phase(t[at]) for k in b.clocks}
    n = b.parts["clocks"]
    assert np.allclose(b.at_phases(phases)[0, :n], b.table[at, :n], atol=1e-5)
    assert np.allclose(b.at_phases({"orbit": phases["orbit"]})[0, :n], np.mean(
        [b.at_phases({**phases, "solar day": h})[0, :n] for h in np.arange(12) / 12], axis=0), atol=1e-5)
    assert np.allclose(b.between(at + 0.0), b.table[at], atol=1e-5)
    assert np.allclose(b.between(at + 0.25)[0, :n], b.smooth(t[at] + 0.25 * (t[1] - t[0]))[0, :n], atol=1e-5)
    with pytest.raises(ValueError, match="no clock named moon"):
        b.at_phases({"moon": 0.0})


def test_sums_over_states_are_sums_over_functions(run):
    b = made(run, "three.trop", modes=3).basis
    ptr, states, w = np.array([0, 2, 5]), np.array([3, 4, 10, 11, 12]), np.array([0.25, 0.75, 1, 1, 1]) / np.array([1, 1, 3, 3, 3])
    assert np.allclose(b.samples(ptr, states, w), [0.25 * b.table[3] + 0.75 * b.table[4], b.table[10:13].mean(0)], atol=1e-5)


def test_readers_of_capsules_refuse_it_by_name_and_the_run_is_untouched(run):
    before = c._digest(run["path"])
    f = made(run, "three.trop", modes=3)
    assert c.is_compact(f.path) and not c.is_compact(run["path"])
    assert f.metadata["parent"]["sha256"] == before == c._digest(run["path"])
    with pytest.raises(TropError, match="compact file.*toy.trop"):
        Trop(f.path)
    nameless = f.path.with_name("nameless.trop")
    with zipfile.ZipFile(nameless, "w") as z:
        z.writestr("trop.json", json.dumps({"format": c.FORMAT}))
    with pytest.raises(TropError, match="give the run it was made from$"):
        Trop(nameless)
    with pytest.raises(TropError, match="holds no states"):
        f.frames("atmosphere")
    with pytest.raises(FileExistsError):
        c.compact(run["path"], f.path, clocks=[], variance=VARIANCE)
    assert not list(f.path.parent.glob("*.partial")) and not list(f.path.parent.glob(".compact-*"))


def test_damage_is_found(run, tmp_path):
    import shutil
    f = made(run, "three.trop", modes=3)
    bad = tmp_path / "bad.trop"
    with zipfile.ZipFile(f.path) as a, zipfile.ZipFile(bad, "w") as b:
        for n in a.namelist():
            data = a.read(n)
            b.writestr(n, data[:-1] + bytes([data[-1] ^ 1]) if n == "series.npy" else data)
    with pytest.raises(TropError, match="series.npy does not match"):
        c._Compact(bad).basis
    shutil.rmtree(tmp_path)


def test_command(tmp_path):
    def tropoi(*args):
        p = subprocess.run([sys.executable, "-m", "tropoi.cli.main", *map(str, args)], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    from pathlib import Path
    sample, out = Path(__file__).parents[1] / "examples" / "W5.trop", tmp_path / "w5.trop"
    code, said = tropoi("compact", sample, "--out", out, "--modes", 20)
    assert code == 0 and "of its variance in time; rms error" in said and out.stat().st_size < sample.stat().st_size / 10
    assert tropoi("compact", sample, "--out", out)[0] != 0                      # never replaced
    code, said = tropoi("compact", out)
    assert code != 0 and "already a compact file" in said
    assert tropoi("compact", tmp_path)[0] != 0
    from tropoi.representation.visual.gpu_viewer.archive import describe
    from tropoi.representation.visual.gpu_viewer.wording import run_text
    info = describe(out)
    assert "361 states as" in run_text(info) and info.left_out["parent"]["file"] == "W5.trop"
    from tropoi.representation.visual.gpu_viewer.state import State
    from tropoi.representation.visual.gpu_viewer.wording import shown_text
    s = State(info)
    s.quantity = "kinetic_energy"
    assert shown_text(s).startswith("Reads low: ") and shown_text(s).endswith("% of wind variance")
    s.quantity = "zeta"
    assert shown_text(s).startswith("Field rebuilt, ")
    s.archive = describe(sample)
    assert shown_text(s) == "The field itself"
