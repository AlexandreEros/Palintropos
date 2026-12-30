"""Is the variability of a nominally steady flow the free response to its own residual?

    python -m tools.williamson.linear_response CAPSULE.trop      (CUDA)

For a zonal flow on an untilted axis (cases 2 and 3) only order m = 0 is
present. The truncated initial state ``y0`` is not exactly balanced: its
tendency ``r = F(y0)`` is small but not zero. While the departure ``d`` is
small it obeys ``d' = J d + r`` with ``J = dF/dy`` at ``y0``, so
``d(t) = integral(0..t) exp(J s) ds r``. This tool measures ``J`` from the
model by central differences, evaluates that solution and compares it with the
saved departure: once exactly in time, and once as RK4 integrates it, with the
exponential replaced by RK4's polynomial over the recorded time steps. The
eigenvalues of ``J`` are the free modes of the flow.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile

import numpy as np


def main(argv=None):
    import cupy as cp
    from scipy.linalg import expm

    from tropoi.temporal.models import build_swe_model

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capsule")
    parser.add_argument("--json")
    args = parser.parse_args(argv)
    with zipfile.ZipFile(args.capsule) as z:
        config = json.loads(z.read("run/config.json"))
        saved = np.load(io.BytesIO(z.read("atmosphere.npy")))[:, :, 0]
        steps = np.array([float(r["time_s"]) for r in csv.DictReader(io.StringIO(
            z.read("run/diagnostics/timeseries.csv").decode()))])
    if np.abs(saved[:, :, :, 1:]).max() > 0 and config.get("axis_angle_deg", 0.0):
        raise SystemExit("needs a zonal flow on an untilted axis")
    times = np.asarray(config["snapshot_times"])
    if not np.allclose(np.diff(times), times[1]):
        raise SystemExit("needs evenly spaced states")
    model = build_swe_model(config)
    n = 2 * config["lmax"] // 3                      # degrees 1..cut
    # Dimensionless unknowns, so that one finite-difference step suits all three.
    unit = np.repeat([1e-5, 1e-5, 1e4], n)

    def full(x):
        y = np.zeros_like(saved[0])
        y[:, 1:n + 1, 0] = (x * unit).reshape(3, n)
        return cp.asarray(y)

    def tendency(x):
        return cp.asnumpy(model.tendency(full(x))[:, 1:n + 1, 0].real).ravel() / unit

    series = saved[:, :, 1:n + 1, 0].real.reshape(len(times), -1) / unit
    y0, eps = series[0], 1e-3
    j = np.empty((3 * n, 3 * n))
    for k in range(3 * n):
        step = np.zeros(3 * n)
        step[k] = eps
        j[:, k] = (tendency(y0 + step) - tendency(y0 - step)) / (2 * eps)
    # exp of the augmented matrix gives the propagator and its integral together.
    augmented = np.zeros((3 * n + 1, 3 * n + 1))
    augmented[:-1, :-1], augmented[:-1, -1] = j, tendency(y0)
    exact, rk4 = expm(augmented * times[1]), []
    for start, end in zip(times[:-1], times[1:]):
        inside = steps[(steps > start - 1e-6) & (steps < end + 1e-6)]
        rk4.append(np.eye(3 * n + 1))
        for dt in np.diff(inside):
            z = augmented * dt
            rk4[-1] = (np.eye(3 * n + 1) + z @ (np.eye(3 * n + 1) + z @ (
                np.eye(3 * n + 1) + z @ (np.eye(3 * n + 1) + z / 4) / 3) / 2)) @ rk4[-1]

    def respond(propagators):
        x, out = np.append(np.zeros(3 * n), 1.0), [np.zeros(3 * n)]
        for p in propagators:
            x = p @ x
            out.append(x[:-1].copy())
        return np.array(out)

    responses = {"exact": respond([exact] * len(rk4)), "rk4": respond(rk4)}
    actual = series - y0
    waves = np.linalg.eigvals(j)
    periods = 2 * np.pi / waves.imag[waves.imag > 1e-7] / 3600
    out = {"run": config["run_id"], "retained_degree": n,
           "free_mode_periods_h": [float(periods.min()), float(periods.max())],
           "largest_growth_rate_per_day": float(waves.real.max() * 86400)}
    for i, name in enumerate(("vorticity", "divergence", "height")):
        part = slice(i * n, (i + 1) * n)
        a = actual[:, part]
        # Divergence starts at zero, so it is set against the vorticity.
        scale = np.linalg.norm(y0[part] if name != "divergence" else y0[:n])
        out[name] = {"departure_rms_over_state":
                     float(np.sqrt((a[1:] ** 2).sum(1).mean()) / scale)}
        for kind, response in responses.items():
            p = response[:, part]
            out[name][kind] = {
                "unexplained_share": float(np.linalg.norm(a - p) / np.linalg.norm(a)),
                "correlation": float((a * p).sum() / np.linalg.norm(a) / np.linalg.norm(p))}
    text = json.dumps(out, indent=1)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
