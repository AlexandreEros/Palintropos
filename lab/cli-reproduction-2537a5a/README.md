# Palintropos lab: reproducing the published experiments with the public CLI

Everything here was produced against **`origin/main` at 2537a5a** (merge of #109,
"experiment consolidation"). Nothing under `src/`, `tests/` or the built-in
definitions was changed. Your local `~/Projects/Palintropos` checkout is
161 commits behind `origin/main` and was left untouched (not pulled).

| File | Deliverable |
| --- | --- |
| [GUIDE.md](GUIDE.md) | 1. Practical guide, sections 1–8 of your request, with commands and documents |
| [REPRODUCTION-TABLE.md](REPRODUCTION-TABLE.md) | 2. Published evidence → current CLI invocation, with verdicts and obstructions |
| [SMOKE-TESTS.md](SMOKE-TESTS.md) | 3. The smoke tests actually executed, and their results |
| [QUICK-REFERENCE.md](QUICK-REFERENCE.md) | 4. Discover, inspect, override, author, run, read results |
| `experiments/` | Your own experiment documents (plain TOML, found by name via `TROPOI_EXPERIMENT_PATH`) |
| `tools/compare_config.py` | A pure JSON diff (imports nothing from Palintropos) used to compare `tropoi inspect --json` with a capsule's `config.json` |
| `runs/` | Outputs of the smoke tests (delete freely) |
| `smoke-tests.sh`, `smoke-log.txt` | The executed smoke suite (public `tropoi` commands only) and its full log |
| `compare-records.sh`, `compare-log.txt` | Every configuration comparison against recorded capsules (`tropoi inspect --json` only) |
| `tools/compare_config.py`, `tools/drift.py` | JSON diff and CSV drift arithmetic; neither imports Palintropos |
| `env.sh` | `source env.sh` before using `tropoi` here |

## Three levels of evidence

The tables in this lab keep three kinds of claim apart:

- **source**: I read the code or the documentation. Nothing was executed.
- **resolved**: `tropoi inspect` (or `--show-config`) resolved the configuration. Where a record
  exists, the resolved configuration was machine-compared with the capsule's `config.json`.
  Resolution never imports CuPy.
- **executed**: `tropoi run` actually integrated a few steps on this machine (NVIDIA MX110, 2 GB),
  and the run directory exists under `runs/`.

None of the smoke runs reproduces a published scientific result. They show only that the public
command resolves and executes the intended configuration.

## Environment: how `tropoi` was installed, and what that revealed

`env.sh` puts these on the path:

- `~/.venvs/palintropos-main`: Python 3.12, with `requirements.txt` and `pip install -e` of a clean
  worktree at `~/Projects/Palintropos-main-2537a5a`. `git status` is clean there, and it contains no native `.so`
  file (see finding 2). The worktree is registered in your `~/Projects/Palintropos` repository; remove it with `git worktree remove ~/Projects/Palintropos-main-2537a5a`.
- The CUDA runtime libraries (nvrtc, cublas, cufft, curand) from the `nvidia/*/lib` directories of
  `~/.venvs/consolidation-gpu`. Without them CuPy fails with `libnvrtc.so.11.2`.
- `TROPOI_EXPERIMENT_PATH=~/palintropos-lab/experiments`.

Findings from the installation. These are facts about main as shipped, not things I fixed:

1. **A non-editable install refuses the checkpointed and airless models.** I first ran
   `pip install .` into a fresh venv. `tropoi run held-suarez-smoke` then printed `REFUSED: cannot
   identify the source commit (git unavailable)`: `code_identity()` runs `git` in
   `parents[4]` of the installed module. Only the editable checkout install documented in the
   README (`pip install -e .`) can run Held–Suarez, radiative or airless experiments.
   `--allow-dirty` would bypass the refusal, but only by recording missing provenance.
2. **No C++ compiler on this WSL, so no native CPU libraries.** `pip install -e .` built none,
   and main's `setup.py` allows that. GPU execution does not need them: on CuPy the native code
   is compiled at run time by NVRTC from the checkout's own sources.

   **Provenance correction.** At first I copied three `.so` files from
   `~/Projects/Palintropos-experiment` into the worktree. I claimed their sources matched, but
   that was wrong: my diff pathspecs did not cover the libraries' include closures. Afterwards I
   read the SHA-256 that each binary embeds and compared it with the source-and-flag digest
   computed from the `2537a5a` checkout (`Library.digest()`, the same check as at load time):

   | library | embedded | from 2537a5a sources |
   | --- | --- | --- |
   | `physics._radiation_native` | `2e78648d…` | `2e78648d…` match |
   | `temporal._substrate_native` | `b026483d…` | `b026483d…` match |
   | `numerics._native` | `06bf29cf…` | `2ae41466…` **mismatch**: built from other sources |
   | `physics._column_diffusion_native`, `spatial._sigma_native` | absent | — |

   A digest match identifies sources and flags (clang 22.1.8 recorded), not a bit-identical
   rebuild, and nothing could be rebuilt here. Every CPU library is loaded through
   `Library.load`, which refuses a digest mismatch, so the mismatched library could not have run
   without failing the run. I did not rely on that argument. I **removed all three copied
   binaries** (they are kept aside in the session scratchpad), **set aside every earlier smoke
   run** (moved to the scratchpad as `runs-with-copied-native/`, not cited as evidence), and
   **reran the whole suite** with an install that contains no compiled native library
   (`smoke-log.txt` begins with `compiled native CPU libraries present: 0`). All results in this
   lab come from that rerun. As a consequence, CPU verification
   (`TROPOI_EXECUTION=cpu-verification`) is unavailable in this environment until a compiler
   builds the libraries from this checkout. Every run here is CUDA.
3. **Held–Suarez is CUDA-only.** Observed with the copied libraries present, before they were removed: `TROPOI_EXECUTION=cpu-verification tropoi run held-suarez-smoke`
   still imports CuPy and crashes in `HeldSuarezRun`. The radiative runs I made were also on CUDA;
   I did not try them on the CPU.
4. **The capsule catalogue needs the repository as working directory.**
   `tropoi capsule verify hs-T42L20-prod-002 --core` passes from the checkout root
   (`CORE VERIFIED: 18/141 files`). From this lab directory it says `No receipt ...; run from the
   repository root or specify --catalog PATH`.
