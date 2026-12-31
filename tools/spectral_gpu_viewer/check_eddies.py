"""Check zonal anomalies and the products of them against the host.

One saved state: every quantity that has a zonal anomaly, and the four eddy quantities, on the native parallels, against
the host's double-precision synthesis of the same coefficients less its longitude mean, in both layouts of the GPU data.
Two routes to one number: the zonal means of ½(u′² + v′²) and T′² against the summed power of the waves m ≥ 1 round each
parallel, which never forms a field. In time: an anomaly rebuilt from every period against the anomaly itself.

A run whose configuration gives an averaging window (Held–Suarez) also has its six climate sections compared with
``held_suarez_climate.reduce_experiment``, the CPU implementation. The selections are those of the ordinary command line.
The differences are printed as diagnostics; no threshold decides.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import cupy as cp
import numpy as np
from check_fields import compare, frame

from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, native_nodes
from tropoi.representation.visual.gpu_viewer.catalog import QUANTITIES, ZONAL, SelectionError, available, no_anomaly
from tropoi.representation.visual.gpu_viewer.engine import Engine
from tropoi.representation.visual.gpu_viewer.opening import Opening
from tropoi.representation.visual.gpu_viewer.state import EDDIES, State
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon, synthesize_wind_latlon

#: section of the CPU implementation -> quantity, units
SECTIONS = dict(u=("u", "m/s"), T=("temperature", "K"), usvs=("eddy_momentum_flux", "m² s⁻²"), vsTs=("eddy_heat_flux", "K m/s"),
                eke=("eddy_kinetic_energy", "m² s⁻²"), TsTs=("eddy_temperature_variance", "K²"))


def host_fields(info, arch, index, k, lat, lon):
    """{quantity: field} in double precision of level ``k`` of a saved state."""
    f = {n: frame(arch, n, index) for n in info.fields}
    u, v = synthesize_wind_latlon(f["zeta"][k], f["delta"][k], info.radius, lat, lon)
    if "temperature" not in f:                 # a shallow layer
        return dict(u=u, v=v, wind_speed=np.hypot(u, v), kinetic_energy=(u * u + v * v) / 2,
                    phi=synthesize_latlon(f["phi"][k], lat, lon), layer_depth=info.mean_depth + synthesize_latlon(f["phi"][k], lat, lon) / info.gravity)
    T, ln_ps = synthesize_latlon(f["temperature"][k], lat, lon), synthesize_latlon(f["ln_ps"][0], lat, lon)
    ps = np.exp(ln_ps)
    out = dict(u=u, v=v, wind_speed=np.hypot(u, v), kinetic_energy=(u * u + v * v) / 2, temperature=T, ln_ps=ln_ps,
               surface_pressure=ps, pressure=info.full_levels[k] * ps,
               zeta=synthesize_latlon(f["zeta"][k], lat, lon), delta=synthesize_latlon(f["delta"][k], lat, lon))
    if info.gas_constant:
        out["density"] = out["pressure"] / (info.gas_constant * T)
    return out


def star(a):
    return a - a.mean(axis=-1, keepdims=True)


def check_state(info, arch, log):
    (lat, _), (lon, _) = native_nodes(info)
    points, S = dict(latitude=lat, longitude=lon), info.times.size - 1
    level = lambda k: dict(role="fixed", level=k)          # noqa: E731
    for k in sorted({0, info.nlev // 2, info.nlev - 1}) if info.nlev else [0]:
        ref = host_fields(info, arch, S, k, lat, lon)
        s = {q: star(a) for q, a in ref.items()}
        want = dict(eddy_momentum_flux=s["u"] * s["v"], eddy_kinetic_energy=(s["u"] ** 2 + s["v"] ** 2) / 2)
        if "temperature" in s:
            want |= dict(eddy_heat_flux=s["v"] * s["temperature"], eddy_temperature_variance=s["temperature"] ** 2)
        for layout in ("strided", "rearranged"):
            eng, first = Engine(arch, layout=layout), first if layout == "rearranged" else {}
            for q in (*want, *s):
                sel = dict(quantity=q, time=dict(role="fixed", index=S), latitude=dict(role="y"), longitude=dict(role="x"),
                           vertical=level(k) if QUANTITIES[q].levels and info.nlev else dict(role="none"))
                if q in s:
                    sel["anomaly"] = ZONAL
                got = eng.fetch(eng.evaluate(sel, points)[0])
                if layout == "strided":
                    compare(log, f"level {k + 1}, {q}{'′' * (q in s)}", got, want.get(q, s.get(q)), QUANTITIES[q].units)
                    first[q] = got
                elif not np.array_equal(got, first[q]):
                    log(f"level {k + 1}, {q}: the rearranged layout differs by {np.abs(got - first[q]).max():.3g}")
            del eng


def check_routes(info, arch, log):
    """The same numbers without a product of fields, and through a transform in time."""
    eng, S, (lat, _) = Engine(arch), info.times.size - 1, native_nodes(info)[0]
    base = dict(time=dict(role="fixed", index=S), vertical=dict(role="x"), latitude=dict(role="y"))
    for eddy, of in (("eddy_kinetic_energy", "kinetic_energy"), ("eddy_temperature_variance", "temperature")):
        mean = eng.fetch(eng.evaluate({**base, "quantity": eddy, "longitude": dict(role="reduce", op="mean")}, dict(latitude=lat))[0])
        power = eng.fetch(eng.evaluate({**base, "quantity": of, "domain": "parallels", "value": "power", "scale": "linear",
                                        "band": dict(degree=[0, info.l_max], order=[1, info.l_max]),
                                        "order": dict(role="reduce", op="sum")}, dict(latitude=lat))[0])
        compare(log, f"zonal mean of {eddy}, against the power of the orders from 1", mean, power.astype(np.float64), QUANTITIES[eddy].units)
    for q in ("temperature", "wind_speed", "eddy_heat_flux"):         # coefficients, values and a product
        last = min(S, 24)
        sel = dict(quantity=q, vertical=dict(role="fixed", level=info.nlev - 1), latitude=dict(role="y"), longitude=dict(role="fixed", value=30.0),
                   time=dict(role="x", first=0, last=last), **({} if QUANTITIES[q].eddy else dict(anomaly=ZONAL)))
        plain = eng.fetch(eng.evaluate(sel, dict(latitude=lat))[0]).astype(np.float64)
        try:
            got, plan = eng.evaluate({**sel, "value": "signal", "window": last // 2, "frequency": dict(role="reduce", op="sum")}, dict(latitude=lat))
        except SelectionError as err:
            log(f"{q} rebuilt from every period: not evaluated, {err}")
            continue
        at = [int(np.argmin(np.abs(info.times - t))) for t in plan.windows.centres]
        compare(log, f"{q}, its anomaly rebuilt from every period in {len(at)} states", eng.fetch(got), plain[:, at], QUANTITIES[q].units)
    # weighted by surface pressure after the anomalies are formed, as any field is
    lon, one = native_nodes(info)[1][0], dict(time=dict(role="fixed", index=S), latitude=dict(role="y"))
    level, native = dict(role="fixed", level=info.nlev - 1), dict(latitude=lat, longitude=lon)
    X, ps = (eng.fetch(eng.evaluate({**one, "quantity": q, "vertical": v, "longitude": dict(role="x")}, native)[0]).astype(np.float64)
             for q, v in (("eddy_heat_flux", level), ("surface_pressure", dict(role="none"))))
    got = eng.fetch(eng.evaluate({**one, "quantity": "eddy_heat_flux", "vertical": level, "weighting": "surface_pressure",
                                  "longitude": dict(role="reduce", op="mean")}, native)[0])
    compare(log, "zonal mean of eddy_heat_flux weighted by surface pressure", got, (ps * X).mean(axis=1) / ps.mean(axis=1), "K m s⁻¹")


def check_refusals(info, log):
    s = State(info)
    for q in available(info):
        s.set_quantity(q.id)
        assert bool(s.no_anomaly()) == bool(no_anomaly(info.on(q), q.id))
        for on in (False, True):
            s.set_anomaly(on)
            assert ("anomaly" in s.selection()) == (on and not s.no_anomaly()), q.id
        s.set_anomaly(False)
    log(f"offered: {', '.join(q.id for q in available(info) if q.id in EDDIES) or 'no eddy quantity'}")


def check_sections(info, arch, log):
    """The six sections as ordinary plots, latitude by σ with means over longitude and time."""
    from tropoi.representation.archive.held_suarez import HeldSuarezStorage
    from tropoi.representation.archive.trop import is_trop, unpacked
    from tropoi.representation.diagnostics.held_suarez_sections import SectionError
    from tropoi.representation.visual.held_suarez_climate import reduce_experiment
    try:
        t0 = time.perf_counter()
        cpu = reduce_experiment(HeldSuarezStorage(unpacked(info.root) if is_trop(info.root) else info.root))
    except (SectionError, ValueError, KeyError, OSError) as err:
        log(f"six sections: not evaluated, no averaging window of the CPU implementation here ({type(err).__name__}: {err})")
        return None
    took, chosen = time.perf_counter() - t0, cpu.selection.indices
    first, last = chosen[0], chosen[-1]
    assert tuple(range(first, last + 1)) == tuple(chosen), "a range of saved states"
    log(f"six sections: saved states {first} to {last} ({len(chosen)}), days {cpu.selection.days[0]} to {cpu.selection.days[-1]}; "
        f"CPU implementation {took:.1f} s; states SHA-256 {cpu.states_sha256()[:16]}")
    eng, out = Engine(arch), {}
    for key, (q, units) in SECTIONS.items():
        state = State(info)
        Opening.of(q, x=["latitude"], y=["vertical"], mean=["longitude", f"time={first}:{last}"]).apply(state)
        sel = state.selection()
        t0 = time.perf_counter()
        got = eng.fetch(eng.evaluate(sel, dict(latitude=cpu.lat_deg))[0])       # (σ, latitude)
        ms, want = 1e3 * (time.perf_counter() - t0), cpu[key].T
        compare(log, f"section {key:4s} {QUANTITIES[q].symbol} ({ms:.0f} ms)", got, want, units)
        d = got.astype(np.float64) - want
        log(f"    relative to its largest magnitude: max {np.abs(d).max() / np.abs(want).max():.2g}, rms {np.sqrt((d ** 2).mean()) / np.abs(want).max():.2g}")
        out[key] = SimpleNamespace(gpu=got, cpu=want)
    return out


def run(infos, log=print):
    for info in infos:
        if not {"zeta", "delta"} <= set(info.fields):
            log(f"{info.run_id}: {info.solver}, which stores no divergent wind")
            continue
        log(f"{info.run_id}: {info.times.size} states, {info.nlev} levels, native grid {info.nlat} × {info.nlon}, l_max {info.l_max}")
        check_refusals(info, log)
        arch = GpuArchive(info, log=lambda *_: None)
        check_state(info, arch, log)
        if info.solver == "pe":
            check_routes(info, arch, log)
            check_sections(info, arch, log)
        arch.free()
        cp.get_default_memory_pool().free_all_blocks()
