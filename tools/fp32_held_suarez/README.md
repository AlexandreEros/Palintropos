# FP32 Held–Suarez experiment

An experimental stepper and the measurements of the
[FP32 study](../../docs/validation/fp32-held-suarez/README.md). Needs a GPU. No
model run uses it.

- `solver.py`, `step.cu`: the compact step. State and grid types are chosen at
  compile time, and the state is held as anomalies around FP64 references.
- `cast.py`: production's own step run in FP32, the control for a change of type alone.
- `measure.py`: error, conservation, climate and timing measurements.
- `climates.py`, `figure.py`: comparison of the 1200-day runs, and the figure.

It covers Held–Suarez with centred damping over a flat surface, and refuses
anything else.
