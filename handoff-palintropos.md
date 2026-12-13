# active-memory handoff: Palintropos — THAI Ben 2 over the conductive sand toward equilibrium, run on Colab over HTTPS

**Handoff #2** · 2026-12-13 · Lineage: #1 (2026-12-13): tested the Colab CLI (kernel websocket fails), built and validated a direct HTTPS Colab client on a T4 (PR #129), and set the next objective to a real THAI Ben 2 run over the prescribed sand substrate; #2 (2026-12-13): conductive-sand Ben 2 runs of 5 and 30 days on a T4; split the work into PRs #131/#132/#133; matched 30-day study at 600/900/1200 s steps; added snapshots every N steps (PR #134); launched a 976-day run at 720 s, which was lost when Colab reclaimed the runtime; Drive found to be the missing durable store.

## 0. Instructions for Claude (read first)

You are continuing work from a previous chat. That chat is gone; this file is the complete context and the source of truth.

1. Read this whole file before replying.
2. Follow sections 3 (Style), 4 (Hard rules) and 5 (Corrections) in every reply, for the rest of this chat. They override your defaults.
3. Use the values in section 8 exactly. Never round, re-estimate, or "correct" them.
4. Do not suggest anything listed in section 7 (Changed / rejected) again unless the user brings it up.
5. Code word: None active. If the user types /amcodeword, start every reply with the phrase they choose (default "Yes Boss!").
6. Your first reply: at most 5 lines covering the goal, the current state, and the next step (section 11). Mention any files from section 13 that were not attached. Ask the questions in section 12 if there are any. End with "Ready to continue with <next step>?" Then wait for the user's go.

## 1. Mission
- **Goal:** run THAI Ben 2 over the conductive THAI sand for 976 days (160 orbits) on a Colab T4, with durable checkpoints, so the planet visibly approaches equilibrium.
- **The user's words:** "I'd love to see THAI Ben 2 over the conductive sand actually approach equilibrium." "I'm particularly interested in how the energy imbalance, surface temperatures and atmospheric circulation evolve as the planet approaches equilibrium."
- **Done looks like:**
  1. Drive access works from the cloud session and from the runtime.
  2. A short test shows that a run interrupted by losing its runtime resumes from a Drive checkpoint on a new runtime, bitwise identical to an uninterrupted run.
  3. The 976-day run relaunched from the original initial conditions, its checkpoints and reduced results kept on Drive.
  4. The results analysed and committed as evidence, and the runtime released.
- **Context:** the first 976-day attempt was lost because everything lived only on the runtime, which Colab removed between 17:12 and 18:25 UTC.

## 2. About the user (as relevant to this work)
- Owner of `AlexandreEros/Palintropos` (public GitHub repo): a portable C++/CUDA planetary engine with the Python package `tropoi` (`src/tropoi`).
- Works from an Android phone. Wants unattended GPU runs without their computer and without Claude's Colab connector.
- Has Colab Pro (`SUBSCRIPTION_TIER_PRO`).
- Physically and mathematically literate. Wants interesting physics and maths decisions brought to them (AGENTS.md).
- Their Claude credits run low at times (they mentioned a reset "in about an hour" on 2026-12-13), so keep check-ins and transfers cheap.

## 3. Style & communication
- **Language:** English.
- **Tone:** direct and evidence-first. No salesmanship. Don't declare success or failure without measurements.
- **Reply length:** concise. Report results with exact numbers, and say what is measured, what is estimated, and what is untested.
- **Formatting:** Markdown, short headings and bullets, tables for data. No emojis.
- **Working style:**
  - Measure and compare.
  - Ask before outward or costly steps that aren't already authorized.
  - Preserve evidence in Git.
  - Report problems of your own making plainly.
- **Avoid:**
  - overclaiming;
  - calling unattended runs of hours "verified" before they have been tested;
  - credentials or the quota-project ID in chat or commits;
  - leaving Colab runtimes allocated;
  - periodically checking a PR that is already green.

## 4. Hard rules (word for word)
1. "Do not expose credentials in the conversation or commit them."
2. "Release any runtime you create." / "Save the evidence and release the runtime when finished, including on failure."
3. "Do not describe hours-long unattended operation as verified unless you actually test it."
4. "I'd like to keep the current atmosphere–ground coupling unchanged, since there is no demonstrated deficiency requiring a redesign."
5. "Please don't change the coupling, tune the physics, launch longer integrations or merge anything yet." (from the 30-day study; the user later asked for the 976-day launch, so longer integrations are now wanted, but only as they ask)
6. "If the current output machinery makes that snapshot cadence difficult to express, feel free to make a straightforward improvement, but don't let it turn into a separate development project that delays the experiment."
7. "Start from the original initial conditions rather than changing the timestep of an existing checkpoint."
8. "No need to merge anything yet. Let's see what happens."
9. Latest instruction, for the handoff turn: "Do not launch anything else, merge any PRs or undertake additional implementation." The next session's task is what the handoff request names: "enable Drive access, verify durable checkpoint recovery and relaunch the 976-day THAI Ben 2 experiment."
10. "There is no need to periodically check an already-green PR."
11. The repo's AGENTS.md (loaded automatically) governs:
    - Save two equivalent commands per experiment: a verbose one with every input, defaults included, and a convenient one loading reusable JSON.
    - Inputs are data, not scripts.
    - Large datasets go in identifiable, recoverable files.
    - Find out what results tell us through mathematics, measurements and comparisons.
    - "come talk to me when there's an interesting physical or mathematical decision to make."
12. Quota-project ID: pass it only as the environment variable `COLAB_QUOTA_PROJECT`, never commit it, and redact it as `<qp>` in output.
13. Commit trailers:
    - "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    - "Claude-Session: https://claude.ai/code/session_0154UcsDLeLKD9nP2oRtsAs3" (the new session will get its own session link from its system prompt; use that)
    - No model identifiers in commits or PRs.
    - PR bodies end with "🤖 Generated with [Claude Code](https://claude.com/claude-code)" plus the session link.
14. Memory notes for this repo:
    - When the user says "end the session" after Colab GPU work, delete the runtime and confirm none is left.
    - Before releasing a runtime, copy the raw measurement outputs off it.
    - Regenerate the architecture snapshot with Python 3.12 (the patch release CI uses).
15. Enabling the Drive API in the user's Google Cloud project is the owner's decision. Claude must not enable it.

## 5. Corrections log
| # | Claude did | The user wanted / the fact |
|---|---|---|
| 1 | Said the 5-day comp_mode rise was issue-#47 growth | It is mostly spin-up plus comp_mode scaling with dt. Corrected in the 5-day README and PR #133 |
| 2 | First 976-day launch with `--opacity thai_ben2` only; it died before step 1 (`KTableError`, missing `thai-ben2-sp-sw-42-dsa-mars-trappist1.npz`) | A Ben 2 run needs `--opacity thai_ben2 --opacity thai_ben2_shortwave` |
| 3 | Regenerated the architecture snapshot with in-place-built `.so` files in `src/`; CI's `current-snapshot` failed on PR #134 | Delete `src/**/*.so` before `python -m tools.architecture.generate` (fixed in 67f50ef) |
| 4 | PR footers on #131–#133 used "_Generated by Claude Code_" | Required footer: "🤖 Generated with [Claude Code](https://claude.com/claude-code)" plus the session link (fixed) |
| 5 | Assumed a detached job on an API-created runtime would survive about 3.5 h unattended | It was gone within about 73 min of the last contact. Keep state off the runtime |
| 6 | (from handoff #1) Put an OAuth URL only inside a question box | Give links in plain message text |
| 7 | (from handoff #1) Called the websocket failure "most likely the proxy" | Keep the proxy explanation marked as a hypothesis |

## 6. Decisions
| Decision | Why |
|---|---|
| Atmosphere–ground coupling unchanged | User's call (rule 4) |
| Ben 2 long run: 720 s step, radiation every 5 steps (hourly) | User's call. 720 s lies between the two tested steps, and 732 steps make exactly one orbit |
| Snapshots every 122 steps (6 per orbit) through the new `output.state_interval_steps` | User asked; a small opt-in runner option (PR #134) |
| Day-numbered states off in the long run (`output.state_interval = "976 d"`) | Avoids duplicating the snapshots. The daily series and daily checkpoints are kept |
| Colab work goes through `tools/colab/colab_http.py` / `colab_run.py` (HTTPS JSON-RPC), detached and polled | The only route that works from the cloud container. Held calls die at 300 s |
| Separate PRs: #131 docs, #132 Colab tooling, #133 conductive sand, #134 (stacked on #133) snapshots and the 976-day attempt | User asked for independent review |
| `handoff-palintropos.md` kept as its own commit; whether it goes into `main` is the owner's call | Flagged in PR #133 |
| Recommended timestep for long Ben 2 runs: 900 s (the user chose 720 s) | 900 s was stable for 30 days and matched 600 s. Margin to the issue-#47 threshold of about 1022–1051 s is only about 12–15% |

## 7. Changed / rejected
- First 976-day launch (`ben2-976d`, `/content/runs976`) → relaunched as `ben2-976d-r2`, `/content/runs976b` (missing shortwave k-table) → lost when the runtime was reclaimed.
- "The 5-day comp_mode rise is issue #47" → spin-up plus dt scaling.
- Results held only on the runtime → must go off the runtime (Drive) during the run.
- ❌ `google.colab.drive.mount` from a runtime driven over HTTPS: it hangs waiting for a browser frontend (`request_auth`, `dfs_ephemeral`).
- ❌ Colab CLI `colab exec` and the kernel websocket from the container (101, then no frames).
- ❌ Holding one `execute_code` call open for long jobs (the stream ends at 300 s and the job gets `KeyboardInterrupt`).
- ❌ Changing the timestep of an existing checkpoint (rule 7).
- ❌ Changing the coupling or tuning the physics (rules 4 and 5).

## 8. Data & facts (exact)

**30-day study (T4, commit 016cb37; evidence `docs/radiation/evidence/dev-thai-ben2-ck-layer-linear-sand-T21L40-30d-dt-016cb37-t4/`)**

The resolved configs differ only in `integration.step` and `physics.radiation_interval_steps`: 600/6, 900/4, 1200/3. There is no sponge; the RAW filter is α 0.53, ν 0.1.

| Item | 600 s | 900 s | 1200 s |
| --- | --- | --- | --- |
| `config_sha256` | 602e47df… | e678c17e… | 780162d7… |
| Outcome | 30 d, 4320 steps | 30 d, 2880 steps | failed at step 490 (day 6.81), k-table ValueError at 40.09 K |
| Wall time | 431.5 s | 321.3 s | about 70 s |
| s/step | 0.0999 | 0.1116 | 0.136 (days 1–6, with warm-up) |
| Wall time per model day | 14.4 s | 10.7 s | about 9 s |
| comp_mode ×1200/dt, day 1 / 5 / 6 | 0.062 / 0.109 / 0.107 | 0.064 / 0.111 / 0.131 | 0.064 / 0.135 / 0.311 |
| Scaled comp_mode, days 7–30 mean | 0.0934 | 0.0934 | — |
| max\|u\|, days 7–30 (m/s) | 189–280 | 204–242 | — |
| t_min, days 7–30 (K) | 123.7 | 129.5 | — |
| t_max, days 7–30 (K) | 343.5 | 343.6 | — |
| TOA net, days 16–30 (W m⁻²) | −87.064 | −87.094 | — |
| Sensible flux, days 16–30 (W m⁻²) | 20.486 | 20.342 | — |
| Atmosphere's energy residual, days 16–30 (W m⁻²) | −0.0157 | −0.0232 | — |

- **Cost fit:** a = 0.077 s per step without radiation, b = 0.140 s per radiation call. At 720 s with radiation every 5 steps this predicts 0.105 s/step.
- **Ground budget:** residual at most 1.5e-13 W m⁻² a day; Newton solve converges in 1 iteration.
- **Not in equilibrium at day 30 (600 s run):** TOA net −73.5 W m⁻²; mean skin 279.4 K, falling about 0.46 K a day; e-folding fit about 37 d (an extrapolation).
- **Circulation, 900 s vs 600 s RMS difference at day 30:** T 0.365 K and wind 1.834 m/s, against the 600 s run's own day-to-day change of 0.72 K and 2.39 m/s.
- **Skin probe (day 29→30, 600 and 900 s):** no radiation-lag oscillation.
- **Issue #47:** critical step about 1022–1051 s on slab backgrounds, lowered by stronger jets.

**976-day attempt (lost)**

| Item | Value |
| --- | --- |
| Definition | `dev-thai-ben2-ck-layer-linear-sand` |
| Overrides | `--set 'integration.step="720 s"' --set physics.radiation_interval_steps=5 --set 'time.duration="976 d"' --set output.state_interval_steps=122 --set 'output.state_interval="976 d"'` |
| `config_sha256` | `7b659ecbad55a48b017b7ffcfd5437eef920cdcdb6715d7bda09b790660f1d82` (local and runtime) |
| Steps | 117120 (732 per orbit; orbit 527040 s = 6.1 d; 160 orbits) |
| Run directory name | `dev-thai-ben2-ck-layer-linear-sand-6664caeb` |
| Code commit | `d85f607f9c3f9e929f31313a0a3351d1e4b49f7c` |
| Runtime | `runtimes/r-1ae42c17-7a62-4f00-802a-0584635a2fc7` (created 17:08:34 UTC); gone |
| Timeline (UTC) | launched about 17:10; last contact 17:12 at day 5; at 18:25 `get_runtime` said "Requested entity was not found", `list_runtimes` was empty, `colab usage` showed 0 active, 0.00/hr |
| Early cumulative s/step | day 1 0.184, 2 0.142, 3 0.131, 4 0.123, 5 0.120; day 5 alone about 0.108 |
| max\|u\| days 1–5 (m/s) | 159.6, 237.3, 256.8, 290.6, 215.4 |
| Snapshot sizes (measured) | state 1024272 B, substrate 311424 B, surface 16512 B per snapshot |
| Reduction (measured on 4 snapshots) | `snapshots.npz` 161818 B, `snapshots-light.npz` 41381 B, so about 40 KB and 10 KB per snapshot; about 39 MB and 10 MB for 961 snapshots (extrapolation) |
| Projection | about 3.4–3.5 h; about 4.6 CU at 1.32 CU/h (estimate) |

**Colab / Drive**

| Item | Value |
| --- | --- |
| Colab CLI | google-colab-cli 0.8.1 in `/opt/colab-cli`, run with `/opt/colab-cli/bin/python -I`; credential `~/.config/colab-cli/adc.json` (lost with the container) |
| CLI OAuth scopes | `openid`, `userinfo.profile`, `userinfo.email`, `cloud-platform`, `colaboratory`, `drive.file` |
| Quota project | `<qp>`: the user's Cloud project with the Colab API enabled. The ID is in Claude memory note `project_colab_cli_from_cloud.md` and the user knows it. Never commit it |
| Drive API in `<qp>` | disabled: HTTP 403 "Google Drive API has not been used in project … or it is disabled" |
| Without any quota project | Drive returns 403 "requires a quota project" |
| `drive.mount` | hangs (no frontend) |
| execute_code base64 fetch | 16.2 MB in 9.2 min, about 1.8 MB/min; per-minute quota (HTTP 429) exists |
| T4 billing | 1.32 CU/h; CPU Standard 0.08 CU/h |
| Balance | 897.83 CU before the 30-day study's runtime was released, 897.39 CU at 19:24 UTC on 2026-12-13 |
| Longest confirmed runtime life | 31 min (30-day study, with frequent calls). The 976-day runtime was gone within 73 min of the last call |
| T4 software | Tesla T4, driver 580.82.07, CuPy 14.0.1, CUDA runtime 13.0, Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3 |

**Tests (measured):**
- CPU suite: 2211 passed / 701 skipped on #133; 2221 / 699 on #132.
- GPU suite at 016cb37: 68 passed, 2 skipped (Ben 1 k-tables absent).
- PR #134: 225 passed / 28 skipped on the targeted files.

**0.556 vs 0.122 s/step:** not directly comparable. The first was a bare loop over the slab; the second is the runner's full loop over the sand. The speed-up came from five merged changes:

| Change | s/step after it |
| --- | --- |
| Starting point (7622a74) | 0.556 |
| Native C++ radiation (#96) | about 0.286 |
| #98 | about 0.240 |
| Native sigma column (#100) | about 0.219 |
| Native boundary-layer solve (#104) | 0.188 |
| Batched boundary-layer wind synthesis (#106) | 0.130 |

## 9. People, terms & names
- **People:** the user is the repo owner (GitHub `AlexandreEros`). Codex = `chatgpt-codex-connector[bot]`, an automated PR reviewer.
- **Terms:**
  - THAI = TRAPPIST-1 Habitable Atmosphere Intercomparison; Ben 2 is its second benchmark case.
  - CU = Colab compute units.
  - comp_mode = ‖X^n − X^{n−1}_f‖/‖X^n‖ over the vorticity and divergence coefficients; it scales ∝ dt, so compare ×1200/dt.
  - Issue #47 = the 1200 s instability.
  - "Light file" = `snapshots-light.npz`.
- **Names in use:**
  - Branches: `claude/agents-plain-english-docs` (#131), `claude/colab-https-runs` (#132), `claude/thai-ben2-sand-substrate` (#133), `claude/ben2-sand-976d` (#134, base #133). The session's assigned branch is `claude/nifty-fermi-gepx4m` (#130, superseded; #129 also superseded).
  - Runner option `output.state_interval_steps` → `RadiativeConfig.state_every_steps` (0 = off; left out of the hash when 0).
  - Snapshot files `states/{state,surface,substrate}-s<step:07d>.npy`.
  - Job tags `ben2-976d-r2` and `reduce-976d-r2`; paths `/content/runs976b`, `/content/reduce976`, `/content/tools976/reduce.py`, `/content/bring976`, and `/content/jobs/<tag>/` (`status.json`, `out.log`, `exit.json`).

## 10. Work state
| Item | Status | Version / location | Notes |
|---|---|---|---|
| PR #131 (AGENTS.md, REPRODUCIBILITY.md) | draft, CI green | `claude/agents-plain-english-docs` @ defc85b | do not merge |
| PR #132 (Colab tooling) | draft, CI green | `claude/colab-https-runs` @ 8ba3050 | supersedes #129 |
| PR #133 (conductive sand, 5-day and 30-day evidence) | draft, CI green | `claude/thai-ben2-sand-substrate` @ 771afd0 | supersedes #130 |
| PR #134 (snapshots every N steps, 976-day record) | draft, CI green at 8a45bdf; this handoff commit follows | `claude/ben2-sand-976d` | base is #133 |
| 976-day evidence directory | records the loss | `docs/radiation/evidence/dev-thai-ben2-ck-layer-linear-sand-T21L40-976d-720s-d85f607-t4/` | README, `scripts/{reduce.py,reduce_job.py,drv.py}`, `colab/runtime-at-launch.json` |
| Drive helpers from the 30-day study | committed | `docs/radiation/evidence/dev-thai-ben2-ck-layer-linear-sand-T21L40-30d-dt-016cb37-t4/scripts/{drive_xfer.py,drive_mount_test.py}` and `colab/drive-tests.md` | `drive_xfer.py` mints a 1 h `drive.file` token from the ADC refresh grant |
| Durable checkpoint upload and resume | not built | — | next session (section 11) |
| Colab runtimes | none active | `list_runtimes` empty; `colab usage`: 0 active, 0.00/hr (19:24 UTC) | — |
| Scheduled check-ins for the run | all cancelled or fired | — | — |
| Memory note | updated (loss recorded) | `project_colab_cli_from_cloud.md` | the save of the loss was "not yet saved" at handoff time |

**How resume works:** rerun the same `tropoi run … --out DIR` command on a run directory that holds `checkpoints/`. The runner resumes from the newest checkpoint (`keep_checkpoints = 2`, one checkpoint per day). PR #133 has a CUDA test showing a resumed run is bitwise identical. The checkpoint size for this configuration has not been measured.

**Sign-in helper (new container; no secrets; uses the CLI's own public client).** Run it in the background as `/opt/colab-cli/bin/python -I login.py URL_FILE FIFO`, after `mkfifo -m 600 FIFO`. Give the user the URL in plain text. They paste the one-time code, and you write it to the FIFO.
```python
import json, os, sys
from google_auth_oauthlib.flow import InstalledAppFlow
from colab_cli import auth as A
import importlib.resources as r
url_file, fifo, adc = sys.argv[1], sys.argv[2], os.path.expanduser("~/.config/colab-cli/adc.json")
cfg = json.loads(r.files("colab_cli").joinpath("oauth_config.json").read_text())
flow = InstalledAppFlow.from_client_config(cfg, A.PUBLIC_SCOPES)
flow.redirect_uri = A.REMOTE_REDIRECT_URI
auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote", access_type="offline")
open(url_file, "w").write(auth_url + "\n")
code = open(fifo).read().strip()
flow.oauth2session.scope = None
tok = flow.fetch_token(code=code)
c = flow.credentials
os.makedirs(os.path.dirname(adc), exist_ok=True)
old = os.umask(0o077)
json.dump({"type": "authorized_user", "client_id": c.client_id,
           "client_secret": c.client_secret, "refresh_token": c.refresh_token}, open(adc, "w"))
os.umask(old)
print("adc written; refresh token present:", bool(c.refresh_token))
```

**Driving Colab (all measured):**
- **Create:** `/opt/colab-cli/bin/python -I tools/colab/colab_run.py STATE create --accelerator T4` (tools from #132; the main checkout on `claude/nifty-fermi-gepx4m` also has them).
- **Launch** (the command used for the lost run):
  ```
  /opt/colab-cli/bin/python -I tools/colab/colab_run.py STATE launch \
    --commit d85f607f9c3f9e929f31313a0a3351d1e4b49f7c \
    --opacity thai_ben2 --opacity thai_ben2_shortwave --build-native TAG -- \
    run dev-thai-ben2-ck-layer-linear-sand --set 'integration.step="720 s"' \
    --set physics.radiation_interval_steps=5 --set 'time.duration="976 d"' \
    --set output.state_interval_steps=122 --set 'output.state_interval="976 d"' \
    --out /content/runs976
  ```
  Options go before the tag. Setup (clone, native build, k-tables) takes about 30 s to 1 min.
- **Poll, fetch, release:** `poll TAG`, `exec 'CODE'`, `fetch REMOTE_DIR LOCAL_DIR` and `release` (`release` confirms the runtime is no longer listed).
- **Extra jobs:** `COLAB_STATE_DIR=STATE /opt/colab-cli/bin/python -I <evidence>/scripts/drv.py job TAG JOBFILE 'JSON' [SRC=DEST ...]`.

## 11. Next steps
1. **Next action:** ask the user to enable the Google Drive API (`drive.googleapis.com`) in their quota project, and to decide how the runtime gets Drive access (section 12, question 1). Then do the phone sign-in, if `~/.config/colab-cli/adc.json` is missing, and set `COLAB_QUOTA_PROJECT`.
2. **Verify Drive from the container:**
   - Mint a `drive.file` token with `drive_xfer.py` (30-day study's scripts).
   - Create a folder, upload a small file, list it, download it, and check its SHA-256.
   - Measure the upload and download rate.
3. **Build the smallest durable-checkpoint addition**, in the job script rather than the runner unless that becomes necessary:
   - On the runtime, a sidecar uploads each new checkpoint, `series.json`, `events.jsonl` and the snapshots to a Drive folder per run.
   - On a fresh runtime, download the newest checkpoint into the same run-directory name and rerun the same command to resume.
4. **Verify recovery bitwise.** This is a short GPU test that needs compute authorization:
   - Run A: an uninterrupted few-day run.
   - Run B: the same command for half the length, uploaded to Drive, its runtime deleted, then resumed on a new runtime from Drive to the full length.
   - Compare final-state SHA-256s and `series.json`.
   - Also record how long each runtime lived and whether polling kept it alive.
5. **Relaunch the 976-day run** from the original initial conditions with the section 10 command, on a new `--out`, with the sidecar running. Arrange cheap check-ins.
6. **When it ends:** fetch the light reduction and the series, release the runtime, and analyse the energy imbalance, the surface and substrate temperatures and the circulation (zonal-mean u and T, max|u|, scaled comp_mode). Separate what is measured from what is estimated. Then replace the 976-day README with the results.

## 12. Open questions ⚠️
1. **How does the runtime get Drive access for hours?** An access token lasts 1 h; the run takes about 3.5 h.
   - (a) Put a refresh token on the runtime. That places a credential on the runtime: the user's decision.
   - (b) The cloud session re-mints a 1 h `drive.file` token and writes it to the runtime every ~45 min. This needs the session alive and check-ins, which cost Claude credits.
   - (c) No Drive: the session pulls checkpoints over `execute_code` at about 1.8 MB/min. Checkpoint size is unmeasured.
   - (d) Run from a Colab notebook open in the user's browser, where `drive.mount` works.
2. **Why was the runtime reclaimed?** Idle detection or another cause is unverified. Is the runtime's lifetime longer with regular `execute_code` polling? Not tested.
3. **Should the 976-day run keep 720 s?** The user chose 720 s. 900 s was the measured recommendation, but 720 s has a larger stability margin and only costs more time.
4. **The 30-day study's uncommitted 15.8 MB** exists only in this session's filesystem (section 13). Copy it to Drive once Drive works, or let it go? Rerunning at 016cb37 on a T4 should regenerate it, but that is untested.
5. **Should `handoff-palintropos.md` go into `main`?** Owner's call.

## 13. Re-attach checklist
- [ ] `handoff-palintropos.md`: this file. Committed on `claude/ben2-sand-976d`. The quota-project ID is redacted; it is in the Claude memory note, and the user knows it.
- Everything else needed is in Git: PRs #131–#134.

**What exists only in the old session's filesystem (lost when that container goes; nothing here is needed for the relaunch):**
- `~/.config/colab-cli/adc.json`: the Colab sign-in credential. It is meant to be temporary; re-sign-in with the helper above.
- `scratchpad/ts30/full/` (12 MB) and `scratchpad/ts30/collect30/` (16 MB): the 30-day study's final states, full comparison arrays (`compare.npz`) and per-step skin probes (`skin.npz`). The committed `uncommitted-sha256.json` lists them by SHA-256 (12 files, 15.8 MB).
- `scratchpad/ts30/colab/transcript.jsonl` (43 MB): the raw HTTPS transcript of the 30-day study.
- `scratchpad/arch-venv`: the Python 3.12.16 virtualenv for the architecture snapshot (recreatable).
- `scratchpad/ts976/colab/runtime.json`: the lost runtime's latest driver state (useless now; launch state committed).
- Git worktrees under `scratchpad/wt/`: all clean and pushed.

---
<sub>Audit: 13/13 sections · 15 rules · 7 corrections · 70 data points · secrets removed: yes (quota-project ID redacted; no tokens) · generated by active-memory</sub>
