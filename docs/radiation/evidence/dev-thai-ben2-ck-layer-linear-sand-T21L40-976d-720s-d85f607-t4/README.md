# THAI Ben 2 over the THAI sand: the first 976-day launch (T4, commit d85f607), lost

This is the **first launch**, of 13 Dec 2026 (`config_sha256` `7b659ecb…`, no sponge). It is not run C. Two later records use the same definition and commit:
- the unsponged relaunch, which stopped at day 69.25;
- **run C**, with a sponge, which completed 976 days.

Both are in [`../dev-thai-ben2-ck-layer-linear-sand-T21L40-976d-720s-sponge-d85f607-t4/`](../dev-thai-ben2-ck-layer-linear-sand-T21L40-976d-720s-sponge-d85f607-t4/README.md). The verified explicit equivalent of this launch's command is in [`invocation/`](invocation/equivalence.json). It was built from the command below, because the run's own records were lost.

**Status: lost. Colab reclaimed the runtime before the run could end, and
no results survive.**
- 17:10 UTC: launched as a detached Colab job.
- 17:12 UTC: the last confirmed contact. The run had reached day 5; day 5
  alone took about 0.108 s/step (from the runner's cumulative 0.123 at day
  4 and 0.120 at day 5), and the first snapshots had been written.
- 18:25 UTC: `get_runtime` answered "Requested entity was not found",
  `list_runtimes` was empty, and `colab usage` showed 0 active assignments
  and a usage rate of 0.00/h.

When between those two times the runtime went is not known, nor why. Nobody
released it from this session. The likely cause, unverified, is Colab
reclaiming a runtime that has no browser attached. The run's state lived only
on the runtime, so nothing can be fetched or resumed.

The rest of this file is kept as written at launch, as the record of what
was attempted.

## What runs

`dev-thai-ben2-ck-layer-linear-sand` at commit `d85f607` (branch
`claude/ben2-sand-976d`). It has the same physics, resolution, initial
state, filter and diffusion as the 30-day time-step study
(`../dev-thai-ben2-ck-layer-linear-sand-T21L40-30d-dt-016cb37-t4/`).

| Setting | Value |
| --- | --- |
| Step | 720 s: 732 steps per orbit of 6.1 days (527 040 s) |
| Radiation | every 5 steps, so hourly as in the 30-day study |
| Duration | 976 days = 160 orbits = 117 120 steps |
| Snapshots | full state, skin and substrate every 122 steps, six per orbit: `states/*-s<step>.npy` (new option `output.state_interval_steps`, this commit) |
| Day-numbered states | off (`output.state_interval = "976 d"`); only the final day is written |
| Daily series | as before (`series.json`); checkpoints every day, the last 2 kept |

The resolved `config_sha256` is `7b659ecbad55a48b017b7ffcfd5437eef920cdcdb6715d7bda09b790660f1d82`,
locally and on the runtime.

Convenient command:

    tropoi run dev-thai-ben2-ck-layer-linear-sand \
      --set 'integration.step="720 s"' \
      --set physics.radiation_interval_steps=5 \
      --set 'time.duration="976 d"' \
      --set output.state_interval_steps=122 \
      --set 'output.state_interval="976 d"'

**Expected duration (an estimate).** The 30-day study's cost fit
(0.077 s per step plus 0.140 s per radiation call) gives 0.105 s per step,
or about 3.4 h for 117 120 steps. At the measured 0.108 s/step, it should end at about 20:45 UTC.

## Where things are on the runtime

The first launch (job `ben2-976d`, output `/content/runs976`) stopped
before its first step: only the longwave k-table had been imported, and
the run also needs `thai-ben2-sp-sw-42-dsa-mars-trappist1.npz`. Its reducer
(`reduce-976d`) then failed for want of a run directory. The run below is
the second launch, with `--opacity thai_ben2 --opacity thai_ben2_shortwave`.

| What | Where |
| --- | --- |
| Runtime | `runtimes/r-1ae42c17-7a62-4f00-802a-0584635a2fc7`: T4 standard, created 17:08:34 UTC, about 1.32 CU/h while it lives |
| Checkout | `/content/Palintropos` at `d85f607`, native libraries built, Ben 2 k-tables imported |
| Run job | `/content/jobs/ben2-976d-r2/`: `status.json`, `out.log` (the runner's log: a line per day with s/step and max\|u\|), `exit.json` once it ends |
| Run directory | `/content/runs976b/<experiment>-<hash>/`: `series.json`, `events.jsonl`, `states/`, `checkpoints/` |
| Reducer job | `/content/jobs/reduce-976d-r2/` (`scripts/reduce_job.py`): it waits for the run job's `exit.json`, then runs `scripts/reduce.py` |
| Reduced results | `/content/reduce976/`: `snapshots.npz` (per snapshot: zonal means of u, v, T and eddy terms, the KE spectrum, the skin map, the substrate's mean profile, extrema; float32), the smaller `snapshots-light.npz` (zonal-mean u and T, KE spectra, scalars, the skin's zonal mean, the skin map once per orbit), and copies of the run's records. Measured on the first 4 snapshots: about 40 KB and 10 KB per snapshot, so about 39 MB and 10 MB for the 961 snapshots (an extrapolation) |

The run was launched with:

    /opt/colab-cli/bin/python -I tools/colab/colab_run.py STATE launch \
      --commit d85f607f9c3f9e929f31313a0a3351d1e4b49f7c \
      --opacity thai_ben2 --opacity thai_ben2_shortwave --build-native ben2-976d-r2 -- \
      run dev-thai-ben2-ck-layer-linear-sand --set 'integration.step="720 s"' \
      --set physics.radiation_interval_steps=5 --set 'time.duration="976 d"' \
      --set output.state_interval_steps=122 --set 'output.state_interval="976 d"' \
      --out /content/runs976b

`colab/runtime-at-launch.json` is the local driver's state as launched (no
credentials in it).

## Reconnecting from a new cloud session

The credential (`~/.config/colab-cli/adc.json`) lived only in the launching
session's container. A new session needs:
1. the Colab CLI sign-in again (the phone code);
2. `COLAB_QUOTA_PROJECT` set in the environment, to the owner's project (not
   recorded here);
3. a state directory holding this `runtime.json`:

        mkdir -p /tmp/s976 && cp colab/runtime-at-launch.json /tmp/s976/runtime.json

Then, from a checkout with `tools/colab` (#132):

    # progress: stage, job alive, last lines of the runner's log
    /opt/colab-cli/bin/python -I tools/colab/colab_run.py /tmp/s976 poll ben2-976d-r2
    /opt/colab-cli/bin/python -I tools/colab/colab_run.py /tmp/s976 poll reduce-976d-r2

    # the daily series alone (small)
    /opt/colab-cli/bin/python -I tools/colab/colab_run.py /tmp/s976 exec \
      'import glob; print(open(glob.glob("/content/runs976b/*/series.json")[0]).read())'

    # once reduce-976d-r2 reports stage "done": bring the light reduction back
    # (about 10 MB, about 6 min); fetch copies a whole directory, so stage it first
    /opt/colab-cli/bin/python -I tools/colab/colab_run.py /tmp/s976 exec \
      'import shutil, os; os.makedirs("/content/bring976", exist_ok=True); [shutil.copy2("/content/reduce976/" + f, "/content/bring976/") for f in ("snapshots-light.npz", "series.json", "events.jsonl", "config.json", "invocations.jsonl", "experiment.json")]'
    /opt/colab-cli/bin/python -I tools/colab/colab_run.py /tmp/s976 fetch /content/bring976 <local dir>

    # then release the runtime (it bills while it lives)
    /opt/colab-cli/bin/python -I tools/colab/colab_run.py /tmp/s976 release

`fetch` checks every file's SHA-256 and moves about 1.8 MB a minute. Leave
the snapshots and checkpoints (about 1 MB a snapshot, about 1 GB in all) on
the runtime, unless something specific is needed from them.

`scripts/drv.py` (from the 30-day study; state directory in
`$COLAB_STATE_DIR`) launched the reducer:

    COLAB_STATE_DIR=/tmp/s976 /opt/colab-cli/bin/python -I scripts/drv.py job reduce-976d-r2 \
      scripts/reduce_job.py '{"repo": "/content/Palintropos", "run_job_dir": "/content/jobs/ben2-976d-r2",
      "run_out": "/content/runs976b", "reduce_py": "/content/tools976/reduce.py", "out": "/content/reduce976"}' \
      scripts/reduce.py=/content/tools976/reduce.py

## What is not known

- **No runtime has run this long unattended from a cloud session.** The
  longest before this one lived 31 minutes. Colab may reclaim a runtime that
  no browser is attached to. If it does, everything on it is lost: Drive is
  not reachable (`../dev-thai-ben2-ck-layer-linear-sand-T21L40-30d-dt-016cb37-t4/colab/drive-tests.md`),
  and the checkpoints live only there.
- **Nothing releases the runtime by itself when the run ends.** It bills
  until it is released or Colab reclaims it.
- **The 900 s margin found for issue #47 says nothing certain about 976 days
  at 720 s.** 720 s is below both tested steps. The jets may strengthen as
  the atmosphere equilibrates, and the run stops itself on a non-finite or
  out-of-table state.

## Measurements from the session handoff

These numbers were recorded in the session handoff (`handoff-palintropos.md`, handoff #2, commit `90ea7b0`). They are kept here because that file was removed from the proposed contents of `main` (owner decision, 18 Dec 2026). They were measured on 13 Dec 2026 and were not re-measured.

| Item | Value |
| --- | --- |
| Cumulative s/step, days 1–5 | 0.184, 0.142, 0.131, 0.123, 0.120 (day 5 alone about 0.108) |
| max\|u\|, days 1–5 (m/s) | 159.6, 237.3, 256.8, 290.6, 215.4 |
| Snapshot sizes | state 1 024 272 B, substrate 311 424 B, surface 16 512 B |
| Reduction, measured on 4 snapshots | `snapshots.npz` 161 818 B, `snapshots-light.npz` 41 381 B: about 40 KB and 10 KB per snapshot; about 39 MB and 10 MB for 961 snapshots (an extrapolation) |
| Projection | about 3.4–3.5 h; about 4.6 compute units at 1.32 CU/h (an estimate) |

The runner's speed on THAI Ben 2 went from 0.556 s/step to about 0.12 s/step through five merged changes. The two endpoints are not directly comparable: the first is a bare loop over the slab, the last the runner's full loop over the sand.

| Change | s/step after it |
| --- | --- |
| Starting point (7622a74) | 0.556 |
| Native C++ radiation (#96) | about 0.286 |
| #98 | about 0.240 |
| Native sigma column (#100) | about 0.219 |
| Native boundary-layer solve (#104) | 0.188 |
| Batched boundary-layer wind synthesis (#106) | 0.130 |
