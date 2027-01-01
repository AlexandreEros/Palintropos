"""Cost and error of a compact file beside its run: GPU memory by the driver, memory of the process, time to open, and a fixed
set of plots. Each file is measured in a process of its own, with nothing else on the GPU; then two are compared.

    bench_compact.py measure FILE.trop OUT.npz [WORD ...]     only the plots with one of the words in their name
    bench_compact.py compare COMPACT.npz RUN.npz
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np

AGAIN = 8                          # repetitions, of which the median is given; a spectrum in time is followed once by that of another quantity


def used() -> int:
    """MiB in use on the GPU that CuPy uses, by its driver."""
    import cupy as cp
    return int(subprocess.run(["nvidia-smi", "--id=" + cp.cuda.Device().pci_bus_id, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.split()[0])


def process(field) -> int:
    with open("/proc/self/status") as fh:
        return next(int(line.split()[1]) for line in fh if line.startswith(field)) // 1024


def plots(S) -> dict:
    """{name: selection} for a radiative run with terrain of ``S`` states; the eddies over about a third of it."""
    def at(f):
        return dict(role="fixed", index=int(f * S))

    def axis(role):
        return dict(role=role)

    mean, sigma, none = dict(role="reduce", op="mean"), dict(role="fixed", sigma=0.7), dict(role="none")
    place, span = dict(latitude=axis("y"), longitude=axis("x")), dict(mean, first=int(0.374 * S), last=int(0.673 * S) - 1)
    section = dict(latitude=axis("x"), longitude=mean, vertical=axis("y"))
    power = dict(frequency=axis("x"), time=mean, vertical=sigma, value="power")
    return {
        "T map": dict(quantity="temperature", time=at(0.5), vertical=sigma, **place),
        "wind map": dict(quantity="wind_speed", time=at(0.5), vertical=sigma, **place),
        "zeta map": dict(quantity="zeta", time=at(0.5), vertical=sigma, **place),
        "ps map": dict(quantity="surface_pressure", time=at(0.5), vertical=none, **place),
        "w map": dict(quantity="vertical_velocity", time=at(0.5), vertical=sigma, **place),
        "T on 300 Pa": dict(quantity="temperature", time=at(0.5), vertical=dict(role="fixed", pressure=300.0), **place),
        "skin map": dict(quantity="surface_temperature", time=at(0.5), vertical=none, **place),
        "T mean section": dict(quantity="temperature", time=mean, **section),
        "u mean section": dict(quantity="u", time=mean, **section),
        "heat flux section": dict(quantity="eddy_heat_flux", time=span, **section),
        "momentum flux section": dict(quantity="eddy_momentum_flux", time=span, **section),
        "EKE section": dict(quantity="eddy_kinetic_energy", time=span, **section),
        "T latitude by time": dict(quantity="temperature", time=axis("x"), latitude=axis("y"), longitude=mean, vertical=sigma),
        "T level by time": dict(quantity="temperature", time=axis("x"), vertical=axis("y"), latitude=dict(role="fixed", value=20.0), longitude=dict(role="fixed", value=0.0)),
        "T spectrum in time by latitude": dict(quantity="temperature", latitude=axis("y"), longitude=mean, **power),
        "T spectrum in time by order": dict(quantity="temperature", domain="spectral", degree=dict(role="reduce", op="sum"), order=axis("y"), **power),
    }


def measure(path, out, words):
    idle = used()
    import cupy as cp
    cp.zeros(1)
    context = used() - idle
    from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, describe
    from tropoi.representation.visual.gpu_viewer.engine import Engine
    t0 = time.perf_counter()
    info = describe(path)
    arch = GpuArchive(info)
    cp.cuda.Device().synchronize()
    about = dict(file=str(path).rsplit("/", 1)[-1], context=context, seconds_to_open=time.perf_counter() - t0, gpu_open=used() - idle, host_open=process("VmRSS"),
                 state=arch.A.nbytes / 2**20, ms={})
    eng, S = Engine(arch), info.times.size
    points, values = dict(latitude=np.linspace(-90, 90, 181), longitude=np.linspace(-180, 180, 361)), {}
    for name, sel in plots(S).items():
        if words and not any(w in name for w in words):
            continue
        t0 = time.perf_counter()
        values[name] = eng.fetch(eng.evaluate(sel, points)[0])
        first, again = time.perf_counter() - t0, []
        for k in range(AGAIN if first < 1 and "frequency" not in sel else 1):
            if sel["time"]["role"] == "fixed":             # another state each time, as when it plays
                sel = {**sel, "time": dict(sel["time"], index=sel["time"]["index"] + 37)}
            elif "frequency" in sel:                       # another quantity, as when one is chosen in the menu
                sel = {**sel, "quantity": "zeta"}
            else:                                          # the same plot, with nothing kept from the last
                eng.memo.clear()
                eng.formed.clear()
            t0 = time.perf_counter()
            eng.evaluate(sel, points)
            eng.stream.synchronize()
            again.append(time.perf_counter() - t0)
        about["ms"][name] = 1e3 * first, 1e3 * float(np.median(again))
    about.update(gpu_after=used() - idle, host_peak=process("VmHWM"))
    np.savez_compressed(out, about=json.dumps(about), **values)
    print(json.dumps(about, indent=1))


def compare(one, other):
    a, b = np.load(one), np.load(other)
    x, y = (json.loads(str(f["about"])) for f in (a, b))
    for k in x:
        if k != "ms":
            print(f"{k}: {x[k]} | {y[k]}")
    for name in (n for n in x["ms"] if n in y["ms"]):
        v, w = (f[name].astype(np.float64) for f in (a, b))
        on = np.isfinite(v) & np.isfinite(w)
        v, w = v[on], w[on]
        print(f"{name}: first {x['ms'][name][0]:.1f} | {y['ms'][name][0]:.1f} ms, again {x['ms'][name][1]:.1f} | {y['ms'][name][1]:.1f} ms; "
              f"rms difference {np.sqrt(((v - w) ** 2).mean()):.3g} of a spread of {w.std():.3g}, largest {np.abs(v - w).max():.3g}, regression on the run {(v * w).sum() / (w * w).sum():.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        compare(*sys.argv[2:4])
