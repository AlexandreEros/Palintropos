"""A spin-up that stops by itself: the stopping rule, single-precision output,
scheduled flux snapshots, and a last checkpoint that is enough on its own."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from test_continuation import CODE, _tiny_run_config, needs_cuda
from tropoi.run.experiment import configure
from tropoi.run.radiative.config import RadiativeConfig
from tropoi.run.radiative.equilibrium import forecast, settled

STOP = {"kind": "toa_equilibrium", "limit": 1.0, "hold_orbits": 10, "window_orbits": 10,
        "confidence": 0.95}
NEW = {"output_precision": "single", "save_ground": False, "radiation_steps": [0, 5, 20],
       "keep_final_checkpoint": True, "stop": STOP}


def _first_pass(means):
    return next((n for n in range(1, len(means) + 1)
                 if settled(forecast(means[:n], STOP), STOP)), None)


def test_the_forecast_is_the_textbook_prediction_interval():
    stats = pytest.importorskip("scipy.stats")
    y = np.random.default_rng(1).normal(size=10) + 0.3 * np.arange(10)
    x = np.arange(10.0)
    fit = stats.linregress(x, y)
    out = forecast([99.0, *y], STOP)            # only the window counts
    s = np.sqrt(((y - fit.intercept - fit.slope * x) ** 2).sum() / 8)
    q = stats.t.ppf(1 - 0.05 / 20, 8)
    for i, at in enumerate(range(10, 20)):
        centre = fit.intercept + fit.slope * at
        half = q * s * np.sqrt(1 + 0.1 + (at - 4.5) ** 2 / 82.5)
        assert out["lower"][i] == pytest.approx(centre - half, rel=1e-9)
        assert out["upper"][i] == pytest.approx(centre + half, rel=1e-9)


def test_the_rule_waits_for_a_settled_history():
    rng, orbits = np.random.default_rng(7), np.arange(1, 161)
    settling = -60.0 * np.exp(-orbits / 18.0) + rng.normal(scale=0.1, size=160)
    stop = _first_pass(settling)
    assert stop and np.abs(settling[stop:stop + 10]).max() < 1.0
    assert np.abs(settling[:60]).max() > 1.0 and stop > 60
    assert forecast(settling[:9], STOP) is None
    assert _first_pass(np.full(40, -1.5)) is None                    # steady, out of balance
    assert _first_pass(np.linspace(-5, 5, 41)) is None               # drifts through zero
    assert _first_pass(rng.normal(scale=0.8, size=60)) is None       # too noisy
    assert _first_pass(np.r_[np.zeros(3), [np.nan] * 40]) is None


def test_the_new_options_keep_recorded_hashes_and_round_trip():
    base = configure("dev-thai-ben1-ck")
    assert not set(NEW) & set(base.to_dict())
    cfg = base.with_(**NEW)
    assert RadiativeConfig.from_dict(json.loads(cfg.canonical_json())).sha256() == cfg.sha256()
    assert cfg.radiation_sample_steps() == {0, 5, 20, cfg.total_steps}
    same = configure(
        "dev-thai-ben1-ck", 'output.precision="single"', "output.ground=false",
        "output.radiation_steps=[0, 5, 20]", "output.keep_final_checkpoint=true",
        'time.stop={kind = "toa_equilibrium", limit_w_m2 = 1.0, hold_orbits = 10, '
        "window_orbits = 10, confidence = 0.95}")
    assert same.to_dict() == cfg.to_dict()
    for bad in (dict(output_precision="half"), dict(radiation_steps=[5, 5]),
                dict(radiation_steps=[1], radiation_every_steps=2),
                dict(stop=dict(STOP, window_orbits=2)), dict(stop={"kind": "other"}),
                dict(stop=STOP, insolation={"kind": "uniform", "flux": 1.0})):
        with pytest.raises(ValueError):
            base.with_(**bad)


@needs_cuda
def test_a_spinup_stops_resumes_and_restarts_from_its_last_checkpoint_alone(
        tmp_path, monkeypatch):
    """30 steps an orbit, 72 a day; a limit so wide that the rule holds at the
    first orbit it can, the third (step 90, inside day 2)."""
    from tropoi.representation.archive.trop import Trop
    from tropoi.run.finalize import finalize_run
    from tropoi.run.held_suarez.checkpoint import read_checkpoint
    from tropoi.run.radiative import experiment as rx
    monkeypatch.setattr(rx, "code_identity", lambda: dict(CODE))
    quiet = dict(allow_dirty=True, log=lambda s: None)
    sun = {"kind": "orbital", "stellar_constant": 900.0, "period": 36000.0, "eccentricity": 0.0,
           "spin": {"spins_per_orbit": 1, "subsolar_longitude_at_epoch_deg": 0.0}}
    plain = _tiny_run_config(days=5, state_every_steps=5, insolation=sun, dt=1200.0,
                             state_every_days=5)
    stop = dict(STOP, window_orbits=3, limit=1e9)
    cfg = plain.with_(output_precision="single", save_ground=False, radiation_steps=[0, 5, 20],
                      keep_final_checkpoint=True, stop=stop, keep_checkpoints=1)
    rd = tmp_path / "run"
    run = rx.RadiativeRun(cfg, rd, **quiet)
    result = run.run()
    assert (result["status"], result["step"], result["stop"]["orbit"]) == ("completed", 90, 3)

    # results in single precision, checkpoints in the model's own
    def dtypes(path):
        a = np.load(path)
        return {a.dtype} if isinstance(a, np.ndarray) else {a[k].dtype for k in a.files}
    outside = {t for p in rd.rglob("*.np[yz]") if p.parent.name != "checkpoints"
               for t in dtypes(p)}
    assert outside <= {np.dtype("f4"), np.dtype("c8"), np.dtype("i8")}
    names = {p.name for p in (rd / "states").iterdir()}
    assert names == {f"{k}-{t}.npy" for k in ("state", "surface")
                     for t in ["d00000", *(f"s{s:07d}" for s in range(5, 91, 5))]}
    assert {p.name for p in (rd / "samples").iterdir()} == {
        "radiation.json", *(f"radiation-s{s:07d}.npy" for s in (0, 5, 20, 90))}
    kept = sorted(p.name for p in (rd / "checkpoints").iterdir())
    assert kept == ["checkpoint-s000000072.npz", "checkpoint-s000000090.npz"]
    last = rd / "checkpoints" / kept[-1]
    arrays, meta = read_checkpoint(last)
    assert arrays["x_curr"].dtype == np.complex128
    state = np.load(rd / "states" / "state-s0000090.npy")
    assert np.array_equal(state, arrays["x_curr"].astype(np.complex64))
    assert np.array_equal(np.load(rd / "states" / "surface-s0000090.npy"),
                          arrays["surface_temperature"].astype(np.float32))

    # the orbit means are the budget's; the rule's own means match the events
    events = [json.loads(x) for x in (rd / "events.jsonl").read_text().splitlines()]
    orbits = [e for e in events if e["event"] == "orbit"]
    assert [e["step"] for e in orbits] == [30, 60, 90]
    assert [e["settled"] for e in orbits] == [False, False, True]
    for e in orbits:
        assert e["toa_net_down"] == pytest.approx(e["absorbed_stellar"] - e["olr"], abs=1e-9)

    # nothing of this touches the trajectory: an ordinary run, same steps
    other = rx.RadiativeRun(plain, tmp_path / "plain", **quiet)
    while other.step < 90:
        other.stepper.step()
    assert other.stepper.state.get().tobytes() == arrays["x_curr"].tobytes()
    held = other.coupling.physics.held_state()["fluxes"]
    assert held["lw_up"].get().tobytes() == arrays["radiation_lw_up"].tobytes()

    # interrupted in the third orbit and resumed: the same decision and state
    twin = tmp_path / "twin"
    assert rx.RadiativeRun(cfg, twin, **quiet).run(1)["status"] == "reached"
    again = rx.RadiativeRun(cfg, twin, **quiet).run()
    assert again["stop"] == result["stop"]
    a2, m2 = read_checkpoint(twin / "checkpoints" / last.name)
    assert all(a2[k].tobytes() == arrays[k].tobytes() for k in arrays) and set(a2) == set(arrays)
    assert m2["orbits"] == meta["orbits"] and m2["series"] == meta["series"]
    # and started once more, it does not go on
    assert rx.RadiativeRun(cfg, twin, **quiet).run()["step"] == 90

    # the last checkpoint alone, in an empty directory, carries the run on
    alone = tmp_path / "elsewhere" / "kept.npz"
    alone.parent.mkdir()
    shutil.copy(last, alone)
    on = rx.RadiativeRun(plain, tmp_path / "on", fork_from=alone, **quiet)
    assert not on.parent.modified and on.step == 90
    while on.step < 130:
        on.stepper.step()
        other.stepper.step()
    assert on.stepper.state.get().tobytes() == other.stepper.state.get().tobytes()
    assert on.coupling.surface_temperature.get().tobytes() \
        == other.coupling.surface_temperature.get().tobytes()

    # carried on by the ordinary command, and both parts as one capsule
    from tropoi.run.consolidate import consolidate_runs
    from tropoi.run.finalize import FinalizeError
    longer = cfg.with_(days=2, stop=dict(stop, limit=1e-12), mean_last_days=1)
    part = tmp_path / "part"
    whole = rx.RadiativeRun(cfg.with_(days=2, stop=dict(stop, limit=1e-12)), part, **quiet)
    assert whole.run()["step"] == 144
    end = sorted((part / "checkpoints").iterdir())[-1]
    fork = rx.RadiativeRun(longer.with_(days=3), tmp_path / "carried", fork_from=end, **quiet)
    assert fork.run()["step"] == 216
    def tree(d):
        return {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()}
    sources = tree(part), tree(tmp_path / "carried")
    joined = consolidate_runs([part, tmp_path / "carried"], tmp_path / "all.trop",
                              log=lambda s: None)
    assert sources == (tree(part), tree(tmp_path / "carried"))
    with Trop(joined) as t:
        t.verify()
        assert {a["dtype"] for a in t.arrays.values()} <= {"<f4", "<c8"}
        steps = t.arrays["atmosphere"]["steps"]
        assert steps == sorted({0, 144, 216, *range(5, 217, 5)})
        assert t.arrays["radiation"]["steps"] == [0, 5, 20, 144, 216]
        for i, frame in enumerate(t.frames("atmosphere")):
            source = (part if steps[i] <= 144 else tmp_path / "carried") / "states"
            name = t.metadata["directory"]["states"][i]
            assert np.load(source / name.split("/")[1])[:-1].tobytes() == frame.tobytes()
        assert json.loads(t.record("series.json"))["day"] == [0, 1, 2, 3]
        assert t.record("segments/1/config.json") == (part / "config.json").read_bytes()
        assert [(s["first_step"], s["last_step"]) for s in t.metadata["segments"]] \
            == [(0, 144), (144, 216)]
        assert t.metadata["fork"] is None
    with pytest.raises(FinalizeError, match="exists"):
        consolidate_runs([part, tmp_path / "carried"], joined)
    with pytest.raises(FinalizeError, match="starts at step 144"):
        consolidate_runs([rd, tmp_path / "carried"], tmp_path / "no.trop")
    with pytest.raises(FinalizeError, match="not a fork"):
        consolidate_runs([tmp_path / "carried", part], tmp_path / "no.trop")
    shared = tmp_path / "carried" / "states" / "state-d00002.npy"
    altered = np.load(shared)
    altered[0, 1, 0] += 1
    np.save(shared, altered)
    with pytest.raises(FinalizeError, match="different values at their junction"):
        consolidate_runs([part, tmp_path / "carried"], tmp_path / "no.trop")
    assert not list(tmp_path.glob("no.trop*"))

    with Trop(finalize_run(rd, keep_intermediates=True, log=lambda s: None)) as t:
        t.verify()
        assert t.arrays["atmosphere"]["steps"][-1] == 90
        assert t.arrays["radiation"]["steps"] == [0, 5, 20, 90] \
            == t.arrays["radiation"]["state_steps"]
