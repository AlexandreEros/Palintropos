# Colab GPU through the direct HTTPS endpoint, 2026-12-13

Question: can a Claude Code cloud session (no personal computer, no Claude
Colab connector) run GPU work on Colab and keep a job running beyond a single
call's lifetime?

Route: [`colab_http.py`](../../colab_http.py), a direct JSON-RPC client for
`https://colaboratory.googleapis.com/mcp`, authenticated with the official
Colab CLI's OAuth client (user credentials, ADC file) and a quota project
(a Cloud project of the user's with `colaboratory.googleapis.com` enabled).
Driver: [`colab_http_gpu_validation.py`](../../colab_http_gpu_validation.py).

    COLAB_QUOTA_PROJECT=<project> python tools/colab/colab_http_gpu_validation.py \
        tools/colab/evidence/colab-http-gpu-2026-12-13/run2 --long-seconds 660

Each `summary.json` records the SHA-256 of the two scripts it ran. The
transcripts hold every JSON-RPC request and response (with the arrival time
of each streamed event), with runtime proxy tokens and the project ID
redacted.

## run2: the result

Tesla T4 (`T4/SHAPE_STANDARD`), driver 580.82.07, CUDA 13.0 (runtime and
driver), CuPy 14.0.1, NumPy 2.4.6, Python 3.13.18. Runtime ready 3.6 s after
`create_runtime`; deleted after 685 s; `list_runtimes` empty afterwards.

| Test | Result |
| --- | --- |
| `nvidia-smi` | Tesla T4, 15360 MiB, compute capability 7.5 ([nvidia-smi.txt](run2/nvidia-smi.txt)) |
| FP32 4096×4096 matmul, CUDA events, 5 runs | 30.9–32.9 ms, median 32.07 ms (4.29 TFLOP/s); one synchronized wall-clock run 32.09 ms |
| against a float64 NumPy reference | relative Frobenius error 1.15e-6, max abs error 9.6e-4 (max abs value 345), all finite |
| detached GPU job, 660 s (power iteration on 2048×2048) | launched by one 2.2 s call; 11 polls of ≈0.5–2.7 s each; done after 660.0 s, 112150 iterations; end-of-job FP32 check rel. error 2.6e-7 |
| launches of the detached job | 1 start, 1 end in its marker file |
| held call (documented reattach) | response stream ended at 300.03 s although progress events arrived every 30 s; the reattach returned `KeyboardInterrupt`: the job had been interrupted (1 start, 0 ends) |

Compute: `colab usage` reported 1.32 CU/h while the T4 was assigned, so
run2's 685 s ≈ 0.25 CU (run1's 323 s ≈ 0.12 CU). The displayed balance went
899.47 → 899.37 → 899.22 across the two runs.

No Claude permission prompts and no Google re-authentication on any call.
No network-setting changes were needed: the only host contacted is
`colaboratory.googleapis.com`.

## run1-interrupted

Same T4 and GPU check (same numbers to within timing noise). Its long job
was a single held `execute_code` call: the response stream ended at 300.03 s
(`ChunkedEncodingError`), the kernel received `KeyboardInterrupt` at 301 s,
and the four reattach calls (same session and `executionId`) returned that
interrupted result. The driver revision that ran it did not inspect
`executionError` and deleted the runtime at 323 s; its scripts' hashes are
in `summary.json`, and its transcript shows exactly what was sent.

## What this does and does not establish

Established, from a cloud session: GPU provisioning, CUDA execution with a
verified result, release; a GPU job longer than 600 s run as a detached
process on the runtime and followed with short calls, launched once.

Not established:

* The documented reattach mechanism for calls beyond 600 s. From this
  container every response stream ended at 300 s, before the endpoint's
  600 s `DEADLINE_EXCEEDED`, and losing the stream interrupted the held job.
  Where the 300 s limit sits (Claude's egress proxy or Google's front end) is
  not known; that it is the proxy is a hypothesis.
* Hours-long unattended operation: not tested. Neither a runtime left
  without polling for hours, nor a Claude session surviving that long, nor
  credentials persisting across cloud sessions (the ADC file lives in the
  container) has been tried.

## Later fixes to the scripts (not re-run on a GPU)

The two runs above used the scripts whose SHA-256 is in their `summary.json`.
Afterwards four defects found in review were fixed, with tests in
`tests/test_colab_http.py`: code that raised (`executionError`) now fails
the CLI (exit status 3); a response stream that ends before its reply is an
error instead of taking the last progress notification as the reply; the
detached job falls back to PyTorch like the GPU check, and its poller stops
when the job's supervisor reports an exit instead of polling to the
deadline; and a runtime is reported deleted only when `list_runtimes`
confirms it (otherwise exit status 4, naming the runtime). The recorded
results are unaffected: run2's held-call outcome was read from its
transcript, and both runtimes were confirmed absent by `list_runtimes`.
