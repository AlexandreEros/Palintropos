# R1: the substrate's arithmetic is unchanged

R1 changes the substrate library's build identity (its digest now covers the
include closure of its driver, and `pt/portable.h` gained `sqrt` and `log`)
and moves the Thomas export out of it (ABI 3 → 4). It changes no arithmetic
the substrate step performs. This directory is the evidence.

- [`trajectory.txt`](trajectory.txt): `tools/colab/substrate_trajectory.py`,
  300 backward-Euler steps of Mercury VPW99 columns (12 × 24, varied
  insolation). One SHA-256 over every state of the trajectory, `main`
  (`b7668e0`) against R1 (`300d25b`), each checkout with its own native
  library built by Clang through Zig with the host flags of
  `numerics/native/build.py`. Identical on the CPU under Python 3.12 and
  3.13, and identical on CUDA (MX110).
- T4: `tools/colab/substrate_gate.py` regenerated the consolidation audit's
  representative state at `e1081b7` (R2, which contains R1 unchanged) and its
  SHA-256 equals the audit's `ef413855…`. That record is in R2's evidence,
  `t4-e1081b7/substrate-gate.json`.

The CPU and CUDA hashes differ from each other on both checkouts. The
comparison is checkout against checkout on one backend.
