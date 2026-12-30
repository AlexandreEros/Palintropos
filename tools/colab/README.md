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
* [leapfrog_ab.py](leapfrog_ab.py): the native leapfrog step against its array
  form from a saved state: growth of the difference, conservation, step time.
  Results: [t4-leapfrog](../../docs/validation/pe-performance/t4-leapfrog/README.md).
* [precision_ab.py](precision_ab.py): the precisions of the native leapfrog step
  against each other from a saved state: error of one step, growth of the
  difference, conservation, step time. Results:
  [leapfrog-precision](../../docs/validation/leapfrog-precision/README.md).
* [atmosphere_baseline.py](atmosphere_baseline.py): the atmospheric step by
  component (throughput, synchronized components, cProfile, NVTX for Nsight).
* [bl_thomas_equivalence.py](bl_thomas_equivalence.py): the D3 study of the
  boundary layer's tridiagonal solve against the canonical `pt::thomas`.
