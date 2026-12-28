"""One ``.trop`` capsule from a run and the forks that carried it on.

``tropoi finalize RUN FORK [FORK ...] --out FILE.trop`` joins completed run
directories that are consecutive parts of one experiment. Each part after the
first has to be a fork (``fork.json``) of a checkpoint found in the part
before it, taken at that part's last step, with the same physics and
numerics; the state both parts saved there has to be the same bytes, and the
later part's daily series has to begin with the earlier one's. That state is
then stored once.

The records of the last part are the capsule's own: its configuration covers
the whole duration and its ``series.json`` the whole history. Those of the
earlier parts are kept beside them, byte for byte, under
``run/segments/<number>/``, and ``segments`` in the metadata says which steps,
command, code and environment belong to which part. The source directories are
only read. Checkpoints stay out, as in every capsule.
"""
from __future__ import annotations

import datetime as _dt
import json
from itertools import chain
from pathlib import Path
from typing import Callable

import numpy as np

from tropoi.representation.archive.trop import ARRAYS, SUFFIX, TropWriter
from tropoi.run.finalize import (FinalizeError, _Array, _compare, _events, _invocations, _metadata,
                                 _Plan, _plan, _records)

__all__ = ["consolidate_runs"]


def _require(condition, message: str) -> None:
    if not condition:
        raise FinalizeError(message)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_link(before: Path, after: Path, last_step: int) -> dict:
    """``after`` carries ``before`` on from its end; its fork record."""
    from tropoi.run.continuation import numerical_difference
    from tropoi.run.fork import _WINDOW_FIELDS, HELD_FLUXES, checkpoint_sha256
    _require((after / "fork.json").is_file(), f"{after} is not a fork, so it continues nothing")
    fork = _json(after / "fork.json")
    _require(fork["step"] == last_step, f"{after} starts at step {fork['step']}, but {before} "
             f"ends at step {last_step}")
    held = {checkpoint_sha256(p): p for p in
            (before / "checkpoints").glob(f"checkpoint-s{last_step:09d}.npz")}
    _require(fork["checkpoint_sha256"] in held, f"{after} was not forked from the checkpoint "
             f"{before} holds at step {last_step}")
    mine, parent = (_json(d / "config.json")["config"] for d in (after, before))
    changed = sorted(set(numerical_difference(mine, parent)) - _WINDOW_FIELDS)
    _require(not changed and HELD_FLUXES not in fork["restarted"],
             f"{after} changed the experiment ({', '.join(changed) or HELD_FLUXES}); it is "
             "another trajectory, not a part of this one")
    a, b = _json(before / "series.json"), _json(after / "series.json")
    _require(set(a) == set(b) and all(b[k][:len(v)] == v for k, v in a.items()),
             f"the daily series of {after} does not begin with that of {before}")
    return fork


def _joined(name: str, parts: list[_Array]) -> _Array:
    """The samples of all ``parts`` in time order, each step once."""
    used = [p for p in parts if p.times]
    if not used:
        return parts[-1]
    first, skip = used[0], [0] * len(used)
    for i, (a, b) in enumerate(zip(used, used[1:]), 1):
        same = all(getattr(a, k) == getattr(b, k) for k in ("frame_shape", "dtype", "variables")) \
            and a.extra.get("sampling") == b.extra.get("sampling")
        _require(same, f"{name}: the parts do not hold the same variables on the same grid")
        if b.steps[0] == a.steps[-1]:
            *_, end = a.frames()
            _require(np.asarray(end).tobytes() == np.asarray(next(iter(b.frames()))).tobytes(),
                     f"{name}: the parts saved different values at their junction, step "
                     f"{b.steps[0]}")
            skip[i] = 1
        _require(len(b.steps) == skip[i] or b.steps[skip[i]] > a.steps[-1],
                 f"{name}: the parts overlap")

    def frames():
        for part, n in zip(used, skip):
            samples = iter(part.frames())
            for _ in range(n):
                next(samples)
            yield from samples

    def series(values):
        return list(chain.from_iterable(values(p)[n:] for p, n in zip(used, skip)))
    extra = {k: v if isinstance(v, str) else series(lambda p, k=k: p.extra[k])
             for k, v in first.extra.items()}
    return _Array(first.frame_shape, first.dtype, frames, series(lambda p: p.times),
                  first.variables, series(lambda p: p.steps), extra)


def consolidate_runs(run_dirs, target, *, log: Callable[[str], None] = print) -> Path:
    """Write the capsule ``target`` from consecutive completed ``run_dirs``,
    compare it with all of them and return its path. Nothing is deleted."""
    from tropoi.run.held_suarez.experiment import code_identity
    from tropoi.run.invocation import invocation
    dirs, target = [Path(d).absolute() for d in run_dirs], Path(target).absolute()
    _require(len(dirs) > 1, "a consolidated capsule needs at least two run directories")
    _require(target.suffix == SUFFIX, f"{target}: a capsule's name ends in {SUFFIX}")
    _require(not target.exists(), f"{target} exists; choose another name")
    plans = [_plan(d) for d in dirs]
    _require(all(p.model == "radiative" for p, _ in plans),
             "only radiative runs can be carried on by a fork")
    records, segments, forks = {}, [], [None]
    for before, after, (plan, _) in zip(dirs, dirs[1:], plans):
        forks.append(_check_link(before, after, plan.arrays["atmosphere"].steps[-1]))
    for i, (run, (plan, document), fork) in enumerate(zip(dirs, plans, forks), 1):
        last = i == len(dirs)
        prefix = "" if last else f"segments/{i}/"
        records.update({prefix + n: p for n, p in _records(run, plan.consumed).items()})
        original, later = _invocations(run, document)
        steps = plan.arrays["atmosphere"].steps
        experiment = _json(run / "experiment.json") if (run / "experiment.json").is_file() else {}
        segments.append(dict(
            name=run.name, records="run/" + prefix, first_step=steps[0], last_step=steps[-1],
            first_time_s=plan.arrays["atmosphere"].times[0],
            last_time_s=plan.arrays["atmosphere"].times[-1],
            sample_steps={n: a.steps or [] for n, a in plan.arrays.items()},
            config_sha256=document.get("config_sha256"),
            execution_sha256=experiment.get("execution_sha256"), code=document.get("code"),
            environments=[e["environment"] for e in _events(run) if "environment" in e],
            initial_state=document.get("initial_state"), invocation=original,
            later_invocations=later, fork=fork))
    arrays = {n: _joined(n, [p.arrays[n] for p, _ in plans]) for n in ARRAYS}
    names = [{(s, k): v for k in p.directory for s, v in
              zip(p.arrays["atmosphere"].steps, p.directory[k])} for p, _ in plans]
    names = {k: v for part in reversed(names) for k, v in part.items()}
    layout = {k: [names[s, k] for s in arrays["atmosphere"].steps] for k in plans[-1][0].directory}
    joined = _Plan(arrays, "radiative", layout, set())
    metadata = _metadata(dirs[-1], joined, plans[-1][1], True)
    metadata.update(
        name=target.stem, invocation=segments[0]["invocation"],
        later_invocations=segments[0]["later_invocations"] + [
            x for s in segments[1:] for x in (s["invocation"], *s["later_invocations"])],
        fork=None, segments=segments,
        consolidation=dict(invocation=invocation(), code=code_identity(),
                           created=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                           note="Consecutive parts of one trajectory, each started from the "
                                "restart state the part before it ended with. The state saved "
                                "at a junction was the same in both and is stored once."))
    writer = TropWriter(target)
    try:
        for name, array in arrays.items():
            writer.array(name, array.frame_shape, array.dtype, array.frames(), len(array.times),
                         array.description())
        for name, path in records.items():
            writer.record(name, path)
        writer.close(metadata)
        _compare(writer.partial, joined, records)
    except BaseException as err:
        writer.discard()
        if isinstance(err, (OSError, ValueError, KeyError)):
            raise FinalizeError(f"no capsule was made: {err!r}") from err
        raise
    writer.publish()
    log(f"capsule: {target} ({target.stat().st_size / 2**20:.1f} MiB) from {len(dirs)} runs, "
        "which are unchanged")
    return target
