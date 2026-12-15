# Colab radiative pilot tooling

[radiative_pilot.py](radiative_pilot.py) times warmed-up production steps
and leaves a checkpoint. Its profiling mode uses a scratch run and supports
synchronised timings, NVTX ranges, and Python profiling.

[build_notebook.py](build_notebook.py) builds a timing notebook with the
script embedded. The preserved [Colab notebook](../../notebooks/radiative_colab_pilot.ipynb)
also carries the historical batched-heating profiling cells. Run it as
supplied to use that workflow. The [notebook index](../../notebooks/README.md)
links the resulting evidence.

## Substrate and atmosphere measurements

* [substrate_gate.py](substrate_gate.py): the substrate's regression gate on
  the T4 (representative state, timings, P5, CPU against CUDA).
* [substrate_trajectory.py](substrate_trajectory.py): one hash over a
  300-step substrate trajectory, CPU or CUDA, for comparing two checkouts.
* [substrate_nsys.py](substrate_nsys.py): the per-step kernel and
  synchronization census (P3 protocol).
* [pe_profile.py](pe_profile.py): the post-R2 primitive-equation baseline
  (throughput, component attribution with pool allocations, reduction call
  sites, NVTX capture of the measured steps for Nsight Systems; Held–Suarez,
  Earth and THAI cases). Results:
  [docs/validation/pe-performance](../../docs/validation/pe-performance/README.md).
* [atmosphere_baseline.py](atmosphere_baseline.py): the atmospheric step by
  component (throughput, synchronized components, cProfile, NVTX for Nsight).
* [bl_thomas_equivalence.py](bl_thomas_equivalence.py): the D3 study of the
  boundary layer's tridiagonal solve against the canonical `pt::thomas`.

## Colab from a cloud session, over HTTPS only

* [colab_http.py](colab_http.py): a direct client for Google's Colab MCP
  endpoint (`https://colaboratory.googleapis.com/mcp`): runtimes, sessions
  and `execute_code` over plain HTTPS, with Google OAuth credentials and a
  quota project (a Cloud project with the Colab API enabled). It needs no
  Claude connector and no connection to the runtime itself. A call counts
  as successful only when this request's JSON-RPC reply arrived; code that
  raised is reported separately (`ToolResult.execution_error`, exit status
  3); `release_runtime()` reports a runtime as released only after
  `list_runtimes` confirms it is gone.
* [colab_jobs.py](colab_jobs.py): detached jobs on a runtime, launched and
  polled with short `execute_code` calls. A supervisor records the job's
  exit code, so a poller sees at once that a job finished or died.
* [colab_http_gpu_validation.py](colab_http_gpu_validation.py): T4
  provisioning, `nvidia-smi`, a CuPy (else PyTorch) matmul verified against
  float64, and a job longer than 600 s run both as a held call and as a
  detached, polled process; the runtime is always deleted, and the driver
  exits with status 4, naming the runtime, if it cannot confirm that.
  Tests without network: `tests/test_colab_http.py`.
  Results: [evidence/colab-http-gpu-2026-12-13](evidence/colab-http-gpu-2026-12-13/README.md).
  From Claude's cloud container a held call's response stream ends at 300 s
  and the interrupted call's code is stopped, so long jobs run detached and
  are polled.
* [colab_run.py](colab_run.py): a `tropoi run` on a Colab GPU in separate
  short steps (`create`, `launch`, `poll`, `fetch`, `exec`, `release`), with
  the runtime's name and lifetime kept in `STATE_DIR/runtime.json`. `launch`
  clones the repository at a full commit, imports the k-tables it is asked
  for from the pinned SOCRATES files, and runs `python -m tropoi.cli.main`
  as a detached job; `fetch` brings a run directory back through
  `execute_code` output in base64 chunks, each and every file checked by
  SHA-256; `release` confirms the runtime is gone and estimates the compute
  units from its lifetime. Tested against a local stand-in runtime in
  `tests/test_colab_http.py`.
