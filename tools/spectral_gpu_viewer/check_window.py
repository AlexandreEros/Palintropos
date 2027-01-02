"""Checks of the window through its real event handlers, and of the contour and line
kernels against independent NumPy references. Needs the GPU and a display, so CI does not
run it:

    tools/spectral_gpu_viewer/run.sh check --archive DIR      # a PE archive on a Gaussian grid

The numbers compared with a reference are printed; the assertions concern behaviour
(which coordinate plays, which plot is drawn) and level bookkeeping.
"""
from __future__ import annotations

import time
import weakref
from dataclasses import replace
from pathlib import Path

import cupy as cp
import numpy as np

from tropoi.representation.visual.gpu_viewer import contours
from tropoi.representation.visual.gpu_viewer import display
from tropoi.representation.visual.gpu_viewer import globe, menus
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive, Search, gauss_nodes, triangle
from tropoi.representation.visual.gpu_viewer.dimensions import EIGHT, SPECTRAL
from tropoi.representation.visual.gpu_viewer.engine import QUANTITIES, Engine, SelectionError, in_range, layer_weights, make_plan
from tropoi.representation.visual.gpu_viewer.theme import PALE, SIZE, colour_map, pixel


def check_display(info, log):
    full, faces = info.full_levels, info.interfaces
    sel = dict(quantity="temperature", time=dict(role="fixed", index=0), vertical=dict(role="y"),
               latitude=dict(role="x"), longitude=dict(role="fixed", value=0.0))
    for scale in display.SIGMA_SCALES:
        s = display.axis_spec(info, sel, "vertical", sigma_scale=scale)
        ix, n = display.pixel_map(s, 4000), full.size
        d = s["range"][0] + (np.arange(4000) + 0.5) / 4000 * (s["range"][1] - s["range"][0])
        sig = d if scale == "linear" else np.exp(d)
        assert ix.min() >= 0 and (np.diff(ix) <= 0).all(), "sigma increases downward"
        if scale == "linear" and faces is not None:
            assert (faces[ix] <= sig + 1e-12).all() and (sig <= faces[ix + 1] + 1e-12).all()
        i0, i1, w = display.pixel_bracket(s, 4000)
        inside = (sig > full[0]) & (sig < full[-1])
        back = np.exp((1 - w) * np.log(full[i0]) + w * np.log(full[i1]))
        assert np.allclose(back[inside], sig[inside], rtol=1e-5), "ln-sigma interpolation weights"
        assert i1.max() == n - 1
    for v, step, text in ((0, 5, "0"), (-40, 10, "-40"), (2.5, 2.5, "2.5"), (0.3, 0.1, "0.3"), (290, 10, "290"),
                          (2.5e-5, 5e-6, "2.5e-5"), (100000, 2500, "100000"), (102500, 2500, "102500"),
                          (7.5, 7.5, "7.5"), (3e6, 1e6, "3e6")):
        assert display.level_text(v, step) == text, (v, step, display.level_text(v, step))
        contours.bitmap(text)
    log("display: sigma cells, interpolation weights and level texts agree")


def check_kernels(eng, log):
    """Contours of an analytic field and of a masked one; line plot against its samples."""
    ph, pw = 300, 400
    y, x = np.mgrid[0:ph, 0:pw]
    f = (np.hypot(x - 180.3, y - 140.7) * 0.25).astype(np.float32)     # circles, 4 px per unit
    f[:, :30] = np.nan
    ident = lambda n: [cp.arange(n, dtype=cp.int32), cp.arange(n, dtype=cp.int32), cp.zeros(n, cp.float32)]  # noqa: E731
    out = cp.empty((ph, pw), cp.uint32)
    sheet = cp.empty(contours.sheet_shape(pw, ph), cp.int32)
    lims, step = (5.0, 45.0), 10.0
    lut = colour_map("magnitude")
    lut_d = cp.asarray(lut)
    eng.present_contours(cp.asarray(f), ident(pw), ident(ph), out, sheet, lut_d, limits=lims, interval=step)
    got, used = eng.fetch(out), eng.fetch(eng.lim)
    assert used[2] == step
    near = np.rint(f / step) * step
    dist = np.abs(f - near) * 4.0                      # exact distance to the circle, pixels
    drawn = (near >= lims[0]) & (near <= lims[1])
    k = np.clip(np.floor(f / step), 0, 4)
    want = contours.colour(lut, np.nan_to_num((k + 0.5) * step), *lims)
    clear = ~np.isnan(f) & (~drawn | (dist > 1.6)) & (dist > 0.01)
    line = ~np.isnan(f) & drawn & (dist < 0.4)
    border = np.zeros_like(line)
    border[1:-1, 31:-1] = True
    assert (got[clear] == want[clear]).all(), "band colours"
    assert (got[line & border] != want[line & border]).all(), "lines at the levels"
    assert (got[np.isnan(f)] == 0xFF505050).all(), "mask"
    t = eng.fetch(sheet).reshape(-1, sheet.shape[-1])
    t = t[t[:, 0] >= 0]
    mx, my = contours.LABEL_BOX
    masked = np.where(np.isnan(f), np.uint32(0xFF505050), want)
    edge = np.isclose(f / step, np.rint(f / step), atol=1e-5)
    for x, y, *_ in t.tolist():                        # the bands alone, without the line, under each label
        part = np.s_[y - my:y + my + 1, x - mx:x + mx + 1]
        under = t[(t[:, 0] == x) & (t[:, 1] == y), 3:].reshape(2 * my + 1, -1).view(np.uint32)
        assert (under == masked[part])[~edge[part]].all(), "the field's own colours under a label"
    assert len(t) and (np.abs(f[t[:, 1], t[:, 0]] - t[:, 2] * step) * 4 < 0.8).all(), "labels on their lines"
    log(f"contours: bands, lines, mask and {len(t)} label anchors agree with exact circles")
    eng.present_contours(cp.asarray(f), ident(pw), ident(ph), out, None, lut_d, limits=lims, interval=1e-3)
    n = float(np.diff(lims)[0]) / float(eng.fetch(eng.lim)[2])
    assert n <= 200, "too fine an interval is coarsened"
    eng.present_contours(cp.asarray(np.full_like(f, 0.0)), ident(pw), ident(ph), out, sheet, lut_d, limits=(-1.0, 1.0),
                         interval=1.0)
    assert len(np.unique(eng.fetch(out))) == 1 and (eng.fetch(sheet)[..., 0] < 0).all(), "no line in a uniform field"
    # complex values: the key beside the plot has the colours the kernel gives (magnitude up, argument along)
    hues = colour_map("argument")
    anchors = np.degrees(np.angle(np.exp(2j * np.pi / 3 * np.arange(3))))          # 0, 2 pi / 3 and 4 pi / 3, as the engine gives them
    turn = np.concatenate([(np.arange(pw - 3) + 0.25) / (pw - 3) * 360 - 180, anchors])
    m, a = np.meshgrid((np.arange(ph) + 0.5) / ph, turn, indexing="ij")
    eng.present_phase(cp.asarray(np.stack([m, a]).astype(np.float32)), *(cp.arange(k, dtype=cp.int32) for k in (pw, ph)), out, cp.asarray(hues), pixel(PALE), limits=(0.0, 1.0))
    red, green, blue = (hues[(SIZE // 2 + k * SIZE // 3) % SIZE] for k in range(3))
    key = display.phase_key(np.concatenate([hues[((turn[:-3] + 180) / 360 * SIZE).astype(int)], [red, green, blue]]), ph)
    off = max(int(np.abs((eng.fetch(out) >> k & 255).astype(int) - (key >> k & 255).astype(int)).max()) for k in (0, 8, 16))
    log(f"complex values: the key beside the plot against the kernel: largest difference {off} of 255 in any channel")
    v = np.sin(np.linspace(0, 6, 40)).astype(np.float32)
    v[20] = np.nan
    pos = ((np.arange(40) + 0.5) * pw / 40).astype(np.float32)
    q, c = pos, np.arange(pw) + 0.5
    first = np.clip(np.searchsorted(q, c - display.LINE_REACH) - 1, 0, 38).astype(np.int32)
    last = np.clip(np.searchsorted(q, c + display.LINE_REACH, side="right") - 1, -1, 38).astype(np.int32)
    eng.present_line(cp.asarray(v), [cp.asarray(a) for a in (pos, first, last)], out, limits=(-1.5, 1.5),
                     exact_limits=True)
    img = eng.fetch(out) != 0xFF1C1816
    want = np.interp(c, pos, np.nan_to_num(v))
    col = np.array([np.flatnonzero(img[:, i]).mean() + 0.5 if img[:, i].any() else np.nan for i in range(pw)])
    err = np.abs(col - (want + 1.5) / 3 * ph)
    use = (c > pos[0] + 3) & (c < pos[-1] - 3) & ((c < pos[19] - 3) | (c > pos[21] + 3))
    gap = (c > pos[19] + 3) & (c < pos[21] - 3)
    assert not img[:, gap].any(), "line broken at a masked sample"
    log(f"line: centre within {np.nanmax(err[use]):.2f} px of the interpolated samples; broken at NaN")
    assert not np.isnan(col[use]).any()


def same(info, a, b) -> bool:
    """Equal; of a compact file to single precision, since its states are sums, rounded by how many are made at once."""
    return np.array_equal(a, b) if info.basis is None else float(np.abs(a - b).max()) <= 1e-5 * float(np.abs(b).max())


def check_ranges(eng, info, log):
    """Reductions over part of a coordinate against the same samples reduced on the host:
    the field is evaluated with that coordinate as an axis at its native nodes."""
    lat_n, w_n, lon_n = gauss_nodes(info.nlat, info.nlon)
    T, S = dict(role="fixed", index=info.times.size - 1), dict(role="fixed", sigma=0.5)
    night, day = (90.0, -90.0), (-90.0, 90.0)

    def ev(sel, points):
        v, plan = eng.evaluate(sel, points)
        return eng.fetch(v).astype(np.float64), plan

    def grid(q, vert=S):
        return ev(dict(quantity=q, time=T, vertical=vert, latitude=dict(role="y"), longitude=dict(role="x")),
                  dict(latitude=lat_n, longitude=lon_n))[0]

    for q in ("temperature", "u", "wind_speed"):      # linear (folded; u through the wind tables), nonlinear
        F = grid(q)
        for a, b in (night, day):
            m = in_range(lon_n, a, b, wrap=True)
            for op in ("mean", "min", "max"):
                got, plan = ev(dict(quantity=q, time=T, vertical=S, latitude=dict(role="y"),
                                    longitude=dict(role="reduce", op=op, first=a, last=b)), dict(latitude=lat_n))
                ref = getattr(F[:, m], op)(axis=1)
                if op != "mean":
                    assert same(info, got.ravel(), ref), (q, a, b, op)
                else:
                    log(f"range: {q} longitude mean {a:g} -> {b:g} E ({m.sum()} of {m.size} columns, "
                        f"{'folded' if plan.coords['longitude'].fold else 'expanded'}): max |GPU - host| / max |host| "
                        f"{np.abs(got.ravel() - ref).max() / np.abs(ref).max():.2e}")
        m = in_range(lat_n, 0.0, 90.0)
        got, _ = ev(dict(quantity=q, time=T, vertical=S, longitude=dict(role="x"),
                         latitude=dict(role="reduce", op="mean", first=0, last=90)), dict(longitude=lon_n))
        ref = w_n[m] @ F[m] / w_n[m].sum()
        log(f"range: {q} latitude mean 0..90 N ({m.sum()} rows): max |GPU - host| / max |host| "
            f"{np.abs(got.ravel() - ref).max() / np.abs(ref).max():.2e}")
        base = ev(dict(quantity=q, time=T, vertical=S, latitude=dict(role="y"),
                       longitude=dict(role="reduce", op="mean")), dict(latitude=lat_n))[0]
        full = ev(dict(quantity=q, time=T, vertical=S, latitude=dict(role="y"),
                       longitude=dict(role="reduce", op="mean", first=-180, last=180)), dict(latitude=lat_n))[0]
        assert same(info, base, full), "the whole circle takes the zonal-mean path"
    F3 = np.stack([grid("temperature", dict(role="fixed", level=k)) for k in range(info.nlev)])
    lo, hi = float(info.full_levels[info.nlev // 4]), float(info.full_levels[3 * info.nlev // 4])
    mk = in_range(info.full_levels, lo, hi)
    got, _ = ev(dict(quantity="temperature", time=T, latitude=dict(role="y"), longitude=dict(role="x"),
                     vertical=dict(role="reduce", op="max", first=lo, last=hi)), dict(latitude=lat_n, longitude=lon_n))
    assert same(info, got, F3[mk].max(axis=0))
    try:
        ev(dict(quantity="temperature", time=T, vertical=S, latitude=dict(role="y"),
                longitude=dict(role="reduce", op="mean", first=1.0, last=1.5)), dict(latitude=lat_n))
        raise AssertionError("an empty range must be refused")
    except SelectionError:
        pass
    log(f"range: min/max over ranges equal the host's; whole circle = zonal mean bit for bit; "
        f"sigma {lo:.3g}..{hi:.3g} max over {mk.sum()} levels; empty range refused")


def check_vertical_mean(eng, info, log):
    """Delta-sigma means against the native-level fields reduced on the host with the layer
    thicknesses; pressure (sigma p_s) against its analytic layer mean; a sub-layer interval."""
    lat_n, _, lon_n = gauss_nodes(info.nlat, info.nlon)
    T, faces = dict(role="fixed", index=info.times.size - 1), info.interfaces
    pts = dict(latitude=lat_n, longitude=lon_n)

    def ev(q, vert):
        v, plan = eng.evaluate(dict(quantity=q, time=T, vertical=vert, latitude=dict(role="y"),
                                    longitude=dict(role="x")), pts)
        return eng.fetch(v).astype(np.float64), plan

    for q in ("temperature", "u", "wind_speed"):
        F3 = np.stack([ev(q, dict(role="fixed", level=k))[0] for k in range(info.nlev)])
        for a, b in ((None, None), (0.2, 0.55), (float(faces[10]), float(faces[20]))):
            d = layer_weights(faces, faces[0] if a is None else a, faces[-1] if b is None else b)
            ref = np.tensordot(d / d.sum(), F3, 1)
            vert = dict(role="reduce", op="mean", **({} if a is None else dict(first=a, last=b)))
            got, plan = ev(q, vert)
            log(f"vertical mean: {q} over sigma {'whole column' if a is None else f'{a:.4g}..{b:.4g}'} "
                f"({'folded' if plan.coords['vertical'].fold else 'expanded'}, {int((d > 0).sum())} layers): "
                f"max |GPU - host| / max |host| {np.abs(got - ref).max() / np.abs(ref).max():.2e}")
    v, _ = eng.evaluate(dict(quantity="surface_pressure", time=T, latitude=dict(role="y"), longitude=dict(role="x")), pts)
    ps = eng.fetch(v).astype(np.float64)
    for a, b in ((float(faces[0]), float(faces[-1])), (float(faces[10]), float(faces[20]))):
        got, _ = ev("pressure", dict(role="reduce", op="mean", first=a, last=b))
        log(f"vertical mean: pressure over sigma {a:.4g}..{b:.4g} (interfaces) against p_s (a + b) / 2: "
            f"max relative difference {np.abs(got - ps * (a + b) / 2).max() / ps.max():.2e}")
    k = info.nlev // 2
    inside, _ = ev("temperature", dict(role="reduce", op="mean", first=faces[k] + 0.25 * (faces[k + 1] - faces[k]),
                                       last=faces[k] + 0.75 * (faces[k + 1] - faces[k])))
    assert same(info, inside, ev("temperature", dict(role="fixed", level=k))[0]), "an interval in one layer"
    log("vertical mean: an interval inside one layer returns that layer exactly")


def check_mass(eng, info, log):
    """Surface-pressure-weighted horizontal means against <p_s X> / <p_s> of native-grid fields
    reduced on the host; a vertical mean folded with them; refusals."""
    lat_n, w_n, lon_n = gauss_nodes(info.nlat, info.nlon)
    T, PW = dict(role="fixed", index=info.times.size - 1), "surface_pressure"
    grid = dict(latitude=dict(role="y"), longitude=dict(role="x"))

    def ev(sel, pts):
        v, plan = eng.evaluate(sel, pts)
        return eng.fetch(v).astype(np.float64), plan

    pts = dict(latitude=lat_n, longitude=lon_n)
    ps = ev(dict(quantity="surface_pressure", time=T, **grid), pts)[0]
    night = in_range(lon_n, 90.0, -90.0, wrap=True)
    for q in ("temperature", "u", "wind_speed"):
        F3 = np.stack([ev(dict(quantity=q, time=T, vertical=dict(role="fixed", level=k), **grid), pts)[0]
                       for k in range(info.nlev)])
        got, plan = ev(dict(quantity=q, time=T, vertical=dict(role="y"), latitude=dict(role="x"),
                            longitude=dict(role="reduce", op="mean"), weighting=PW), dict(latitude=lat_n))
        ref = (F3 * ps).mean(axis=2) / ps.mean(axis=1)
        got_n, _ = ev(dict(quantity=q, time=T, vertical=dict(role="y"), latitude=dict(role="reduce", op="mean"),
                           longitude=dict(role="reduce", op="mean", first=90, last=-90), weighting=PW), {})
        wgt = w_n[:, None] * night[None, :] * ps
        ref_n = (F3 * wgt).sum(axis=(1, 2)) / wgt.sum()
        got_c, plan_c = ev(dict(quantity=q, time=T, vertical=dict(role="reduce", op="mean"),
                                latitude=dict(role="reduce", op="mean"), longitude=dict(role="reduce", op="mean"),
                                weighting=PW), {})
        ref_c = np.diff(info.interfaces) @ (F3 * w_n[:, None] * ps).sum(axis=(1, 2)) / (w_n[:, None] * ps).sum()
        log(f"pₛ weights: {q} max |GPU - host| / max |host|: zonal-mean section "
            f"{np.abs(got - ref).max() / np.abs(ref).max():.2e}; night-side mean profile "
            f"{np.abs(got_n.ravel() - ref_n).max() / np.abs(ref_n).max():.2e}; mass-weighted global mean "
            f"{abs(float(got_c.ravel()[0]) - ref_c) / abs(ref_c):.2e} "
            f"(vertical mean {'folded' if plan_c.coords['vertical'].fold else 'expanded'})")
    # a time mean with p_s weights: the time mean of each state's <p_s X> / <p_s>
    S = info.times.size - 1
    secs = info.times[S - 3:S + 1]
    wt = np.array([secs[1] - secs[0], (secs[2] - secs[0]) / 2, (secs[3] - secs[1]) / 2, secs[3] - secs[2]])
    wt = wt / wt.sum()
    zonal = dict(quantity="temperature", vertical=dict(role="y"), latitude=dict(role="x"),
                 longitude=dict(role="reduce", op="mean"), weighting=PW)
    each = [ev(dict(zonal, time=dict(role="fixed", index=i)), dict(latitude=lat_n))[0] for i in range(S - 3, S + 1)]
    ref = sum(w * e for w, e in zip(wt, each))
    got = ev(dict(zonal, time=dict(role="reduce", op="mean", first=S - 3, last=S)), dict(latitude=lat_n))[0]
    spread = max(np.abs(e - ref).max() for e in each) / np.abs(ref).max()
    log(f"pₛ weights: temperature zonal-mean section, time mean of 4 states against the weighted mean of the 4 "
        f"states' sections (which differ from it by up to {spread:.2e}): {np.abs(got - ref).max() / np.abs(ref).max():.2e}")
    for bad in (dict(quantity="surface_pressure", time=T, latitude=dict(role="y"), longitude=dict(role="reduce", op="mean")),
                dict(quantity="temperature", time=T, vertical=dict(role="fixed", level=3), latitude=dict(role="y"),
                     longitude=dict(role="reduce", op="max"))):
        try:
            eng.evaluate(dict(bad, weighting=PW), dict(latitude=lat_n))
            raise AssertionError("refusal expected")
        except SelectionError:
            pass
    log("pₛ weights: refused for ln pₛ itself and with a horizontal max")


def check_band(eng, info, log):
    """Synthesis from a band of coefficients: the whole band is the unfiltered field bit for bit;
    complementary bands add up to the field (linear quantities); the m = 0 band is the zonal mean."""
    lat_n, _, lon_n = gauss_nodes(info.nlat, info.nlon)
    T, S, L = dict(role="fixed", index=info.times.size - 1), dict(role="fixed", sigma=0.5), info.l_max
    pts = dict(latitude=lat_n, longitude=lon_n)

    def ev(q, band=None, lon=dict(role="x"), p=pts):
        sel = dict(quantity=q, time=T, vertical=S, latitude=dict(role="y"), longitude=lon)
        if band:
            sel["band"] = band
        v, _ = eng.evaluate(sel, p)
        return eng.fetch(v).astype(np.float64)

    for q in ("temperature", "u", "v", "zeta"):
        full = ev(q)
        assert np.array_equal(full, ev(q, dict(degree=[0, L], order=[0, L]))), "the whole band"
        split = L // 2
        parts = ev(q, dict(degree=[0, split], order=[0, L])) + ev(q, dict(degree=[split + 1, L], order=[0, L]))
        zonal = ev(q, dict(degree=[0, L], order=[0, 0]))
        zm = ev(q, lon=dict(role="reduce", op="mean"), p=dict(latitude=lat_n)).reshape(-1, 1)
        log(f"band: {q} n <= {split} plus n > {split} against the whole field: max |difference| / max |field| "
            f"{np.abs(parts - full).max() / np.abs(full).max():.2e}; m = 0 band against the zonal mean "
            f"{np.abs(zonal - zm).max() / np.abs(zm).max():.2e}")
        assert np.ptp(zonal, axis=1).max() <= 1e-5 * np.abs(zonal).max(), "the m = 0 band has no longitude dependence"
    try:
        ev("temperature", dict(degree=[0, 3], order=[5, 8]))
        raise AssertionError("an empty band must be refused")
    except SelectionError:
        pass
    log("band: whole band bit for bit; m = 0 band independent of longitude; empty band refused")


def check_spectra(eng, info, log):
    """Power against Parseval (Gauss quadrature of the synthesised field's square on the native
    grid, exact for a band-limited field); magnitude and phase against the stored coefficients;
    a band and a time mean of power against host references."""
    lat_n, w_n, lon_n = gauss_nodes(info.nlat, info.nlon)
    w_n = w_n / w_n.sum()
    S, K, L = info.times.size - 1, info.nlev // 2, info.l_max
    T, V = dict(role="fixed", index=S), dict(role="fixed", level=K)
    SUM = dict(role="reduce", op="sum")

    def grid(q, vert=V):
        v, _ = eng.evaluate(dict(quantity=q, time=T, vertical=vert, latitude=dict(role="y"), longitude=dict(role="x")),
                            dict(latitude=lat_n, longitude=lon_n))
        return eng.fetch(v).astype(np.float64)

    def spec(q, deg=SUM, order=SUM, vert=V, time=T, **kw):
        v, plan = eng.evaluate(dict(domain="spectral", quantity=q, scale="linear", time=time, vertical=vert,
                                    degree=deg, order=order, **kw))
        return eng.fetch(v).astype(np.float64), plan

    for q in ("temperature", "zeta", "delta", "kinetic_energy"):
        if q == "delta" and "delta" not in info.fields:
            continue
        g = grid(q)
        ref = float((w_n[:, None] * (g if q == "kinetic_energy" else g * g)).sum() / g.shape[1])
        got = float(spec(q)[0].ravel()[0])
        log(f"spectrum: {q} sum of power over every (n, m) {got:.7g} against the Gauss mean of "
            f"{'K (degree <= 2L, exact on the Gauss grid)' if q == 'kinetic_energy' else 'its square'} "
            f"{ref:.7g}: relative difference {abs(got - ref) / ref:.2e}")
    g = np.log(grid("surface_pressure", dict(role="none")))
    ref = float((w_n[:, None] * g * g).sum() / g.shape[1])
    got = float(spec("ln_ps", vert=dict(role="none"))[0].ravel()[0])
    log(f"spectrum: ln pₛ sum of power against the Gauss mean of its square: relative difference {abs(got - ref) / ref:.2e}")
    # amplitude: the stored coefficient, scaled by sqrt(w_m / 4 pi)
    v, _ = spec("temperature", dict(role="x"), dict(role="y"), value="amplitude")
    _, tl, tm = triangle(L)
    c = eng.arch.states(info.fields["temperature"]["row0"] + K, S, S + 1)[0]
    mag = np.full((L + 1, L + 1), np.nan)
    ph = mag.copy()
    mag[tm, tl] = np.abs(c) * np.sqrt(np.where(tm == 0, 1.0, 2.0) / (4 * np.pi))
    ph[tm, tl] = np.degrees(np.angle(c))
    big = mag > 1e-6 * np.nanmax(mag)
    assert np.array_equal(np.isnan(v[0]), np.isnan(mag)), "the triangle m <= n"
    log(f"spectrum: magnitude against the stored coefficients: max relative difference "
        f"{np.nanmax(np.abs(v[0] - mag)) / np.nanmax(mag):.2e}; phase max difference "
        f"{np.abs((v[1] - ph + 180) % 360 - 180)[big].max():.2e}° (where |c| > 1e-6 max)")
    # band and power per degree
    full, _ = spec("temperature", dict(role="x"), SUM)
    band, _ = spec("temperature", dict(role="x"), SUM, band=dict(degree=[2, 9], order=[1, L]))
    n = np.arange(L + 1)
    c2 = np.abs(c) ** 2 * np.where(tm == 0, 1.0, 2.0) / (4 * np.pi)
    ref = np.array([c2[(tl == k) & (tm >= 1)].sum() if 2 <= k <= 9 else np.nan for k in n])
    assert np.array_equal(np.isnan(band.ravel()), np.isnan(ref)), "degrees outside the band are empty"
    log(f"spectrum: band n 2–9, m ≥ 1 per degree against the host: max relative difference "
        f"{np.nanmax(np.abs(band.ravel() - ref) / ref):.2e}; whole power per degree sums to the total "
        f"{abs(np.nansum(full) - float(spec('temperature')[0].ravel()[0])) / np.nansum(full):.2e}")
    # a time mean of power is the mean of the powers, not the power of the mean
    span = dict(role="reduce", op="mean", first=S - 3, last=S)
    got, _ = spec("temperature", time=span)
    each = [float(spec("temperature", time=dict(role="fixed", index=i))[0].ravel()[0]) for i in range(S - 3, S + 1)]
    secs = info.times[S - 3:S + 1]
    wt = np.array([secs[1] - secs[0], (secs[2] - secs[0]) / 2, (secs[3] - secs[1]) / 2, secs[3] - secs[2]])
    wt = np.full(4, 0.25) if np.allclose(wt, wt[0]) else wt / wt.sum()
    log(f"spectrum: time mean of total power over 4 states (totals {', '.join(f'{e:.7g}' for e in each)}) against "
        f"the weighted mean of the 4 totals: relative difference {abs(float(got.ravel()[0]) - wt @ each) / (wt @ each):.2e}")
    for bad in (dict(quantity="u"), dict(quantity="kinetic_energy", value="amplitude"),
                dict(quantity="temperature", value="amplitude")):
        try:
            eng.evaluate(dict(dict(domain="spectral", time=T, vertical=V, degree=dict(role="x"), order=SUM), **bad))
            raise AssertionError(f"refusal expected: {bad}")
        except SelectionError:
            pass
    log("spectrum: refused for u, for the phase of kinetic energy and for a sum of complex coefficients")


class Drive:
    def __init__(self, log, shots=None, part=""):
        self.log, self.shots, self.part = log, shots, part

    def quantities(self):
        """The buttons of the quantities, or of the share this run looks at."""
        every = ["q:" + q for _, _, ids in menus.groups() for q in ids]
        k, n = (int(v) for v in (self.part or "1/1").split("/"))
        return every[k - 1::n]

    def __call__(self, h):
        import pyglet
        key = pyglet.window.key
        self.__dict__.update(h)
        st, win = self.st, self.win
        try:
            for name in ("checks", "lines", "drags", "focus", "late", "paper", "switch"):
                if self.part in ("", "window", name):
                    getattr(self, name)(st, st["state"], key)
        finally:
            pyglet.clock.schedule_once(lambda dt: pyglet.app.exit(), 0)
        win.switch_to()

    def fire(self, name, *args):
        """Run the window's handlers now (the window itself queues events outside its loop)."""
        from pyglet.event import EventDispatcher
        EventDispatcher.dispatch_event(self.win, name, *args)
        while name == "on_draw" and self.st["late"]:           # the window gave up waiting: draw until the frame is there
            EventDispatcher.dispatch_event(self.win, name, *args)

    def draw(self, n=2, dt=0.02):
        for _ in range(n):
            time.sleep(dt)
            self.win.switch_to()
            self.fire("on_draw")
            self.win.flip()

    #: the menu a control is in, by the first part of its name
    MENUS = dict(q="quantity", limits="limits", value="shows", log="shows", vertical="at:vertical", smooth="at:vertical",
                 mass="at:vertical", sigma="at:vertical", snap="at:vertical", whole_band="at:degree", detrend="at:frequency",
                 window="at:frequency", speeds="at:frequency", clock="clock", earlier="earlier", every="earlier", which="lines")

    def reach(self, k):
        """Find a control as a user does: the box of ``k``, after opening the menu it is in where it is not in sight.
        "r:<slot>:<role>" is a role of the coordinate that has the slot."""
        s, st = self.st["state"], self.st
        self.at.arrange(s, st["open"])
        head, _, rest = k.partition(":")
        if head == "r":
            slot, role = rest.split(":")
            menu = "at:" + s.coord(slot)
            k = f"e:{s.coord(slot)}:{'sum' if role == 'mean' and s.coord(slot) in SPECTRAL else role}"
        elif k in ("field:step", "field:count", "field:every"):
            menu = "limits" if k == "field:step" else "earlier"
        elif head in ("whole", "band", "slider"):
            menu = "at:frequency" if rest == "window" else "at:" + rest
        else:
            menu = self.MENUS.get(head)
        self.shut()
        there = {**self.at.controls(s), **self.at.sliders(s)}
        if k in there or menu is None:
            return there[k]
        self.tap(there["c:" + menu[3:] if menu.startswith("at:") else "menu:" + menu])
        found = self.sheet()
        assert found is not None and found.name == menu, (k, menu, st["menu"], st["msg"])
        return {**found.buttons, **found.sliders}[k]

    def shut(self):
        """Close the open menu."""
        if self.st["menu"]:
            import pyglet
            self.press(pyglet.window.key.ESCAPE)
            assert not self.st["menu"]

    def tap(self, b):
        self.mouse("on_mouse_press", b.cx, b.cy)
        self.mouse("on_mouse_release", b.cx, b.cy)

    def click(self, k):
        if k.startswith("domain:"):
            import pyglet
            if k != "domain:" + self.st["state"].domain:
                self.press(pyglet.window.key.D)     # each domain with its own roles, unlike an exchange of one dimension
            return
        self.tap(self.reach(k))
        if not k.startswith(("field:", "menu:", "c:")):
            said = self.st["msg"]
            self.shut()
            self.st["msg"] = said                   # what the click said, not the closing of the menu

    def mouse(self, what, x, y):
        """A press, drag or release at (x, y) from the top left corner."""
        moved = (0, 0) if what == "on_mouse_drag" else ()
        self.fire(what, int(x), int(self.at.h - y), *moved, 1, 0)

    def text(self, part, name):
        """What the window shows there; empty when it shows nothing."""
        return self.canvas.words().get((part, name), "")

    def play(self, c):
        """The play button of slice ``c``: the big one when it has the timeline."""
        self.click("play" if self.st["state"].base == c else "play:" + c)

    def press(self, sym, mod=0):
        self.fire("on_key_press", sym, mod)

    def legend(self):
        """What the description says of the map's lines."""
        about = self.text("about", "about")
        return next((about[about.index(k):] for k in ("Lines: ", "Streamlines: ") if k in about), "")

    def slide(self, name, *fs):
        """Press a slider at the first fraction, drag it to the others and let go."""
        s = self.st["state"]
        b = self.reach("track" if s.base is not None and name in ("slider:" + s.base, "band:" + s.coord(s.base)) else name)
        for k, f in enumerate(fs):
            self.mouse("on_mouse_drag" if k else "on_mouse_press", b.x + f * b.w + 0.5, b.cy)
        self.mouse("on_mouse_release", b.x + fs[-1] * b.w + 0.5, b.cy)
        self.shut()

    def type(self, field, text, key):
        self.click("field:" + field)
        self.st["edit"] = (field, "")
        for ch in text:
            sym = {"-": key.MINUS, ".": key.PERIOD}.get(ch, ord(ch))
            self.press(sym)
            self.fire("on_text", ch)
        self.press(key.RETURN)
        self.shut()

    def shot(self, name):
        if self.shots:
            import pyglet
            self.draw(1)
            pyglet.image.get_buffer_manager().get_color_buffer().save(str(self.shots / f"{name}.png"))

    def frame(self):
        """The frame last shown (the other slot is still being computed)."""
        self.draw(3)
        return self.frames.hosts[1 - self.st["pending"]["slot"]].copy()

    def stalled(self, full=True):
        """Draw once as while a frame sent 7 s ago has not finished, on a card that is full or not."""
        from types import SimpleNamespace as NS
        from pyglet.event import EventDispatcher
        st, flight, real = self.st, self.st["flight"], self.st["card"]
        used = (2044 if full else 900) << 20
        st.update(flight=NS(done=False), sent=time.perf_counter() - 7, text_at=0.0,
                  card=NS(memory=lambda: (used, 2048 << 20), short=lambda: full))
        try:
            EventDispatcher.dispatch_event(self.win, "on_draw")
        finally:
            st.update(flight=flight, card=real)
        return self.text("status", "message")

    def late(self, st, s, key):
        """While a frame does not finish: the window draws, its controls answer, nothing more is started."""
        from tropoi.representation.visual.gpu_viewer import frames
        s.set_domain("grid")
        s.chosen.update(time="slice", vertical="slice", latitude="y", longitude="x")
        s.pause()
        self.click("q:temperature")
        before, sent, submit = self.frame(), [], frames.Frames.submit
        frames.Frames.submit = lambda *a: (sent.append(a), submit(*a))[1]
        try:
            t = time.perf_counter()
            assert self.stalled(full=False) == "waiting for the GPU for 7 s"
            took = time.perf_counter() - t
            assert self.stalled().startswith("waiting for the GPU for 7 s: its memory is full (2044 of 2048 MiB, all programs)")
            self.click("q:zeta")
            self.stalled()
            assert s.quantity == "zeta" and not sent, "a click is taken, and no frame is started behind the late one"
        finally:
            frames.Frames.submit = submit
        for _ in range(200):                       # a click while the real frame was under way has left a job of its own
            if not st["todo"]:
                break
            self.draw(1)
        assert not st["todo"], "a job left by a click is done once the frame before it is"
        from types import SimpleNamespace as NS
        flight, st["flight"], t = st["flight"], NS(done=False), time.perf_counter()
        for k in (key.L, key.A):                   # they use the GPU: each waits its turn
            self.press(k)
        self.click("vertical:pressure")
        held = time.perf_counter() - t
        assert len(st["todo"]) == 2 and st["eng"].layout == "strided" and s.info.vertical == "σ", "nothing reaches the GPU"
        del st["todo"][1:]                         # not the other run: switch() opens it
        st["flight"] = flight
        self.draw(2)
        assert not st["todo"] and st["eng"].layout == ("rearranged" if s.archive.basis is None else "strided") and held < 2, held
        self.press(key.L)
        assert s.play("time") == ""
        s._tpos = 0.0
        self.draw(2)
        pace, start, st["last"] = st["speed"]["time"], s._tpos, time.perf_counter()
        t = st["last"]
        for _ in range(3):
            self.stalled()
        assert s._tpos == start, "nothing moves while the frame is awaited"
        self.fire("on_draw")
        moved, meant = s._tpos - start, pace * (st["last"] - t)
        assert abs(moved - meant) < 1e-6 * meant, f"playback lost its pace: {moved} samples of {meant}"
        s.pause()
        after = self.frame()
        assert not st["late"] and self.text("status", "message") == "" and not np.array_equal(before, after)
        self.log(f"a late frame: the window drew again after {took:.2f} s, took a click and then showed the new map")

    def paper(self, st, s, key):
        """S: the plot on white paper has the values and limits of the screen, and the window stays as it was."""
        import pyglet
        from tropoi.representation.visual.gpu_viewer import frames, theme
        s.set_domain("grid")
        s.chosen.update(time="slice", vertical="slice", latitude="y", longitude="x")
        s.pause()
        st.update(style="map", interp=False, lines=False)
        shown, took = [], []
        for qid in ("zeta", "wind_speed", "temperature", "geopotential"):
            self.click("q:" + qid)
            seen = self.seen()
            screen, worn, lims = self.frame(), theme.current(), st["last_lims"]
            slot = 1 - st["pending"]["slot"]       # of the frame shown, which the saved one takes
            t = time.perf_counter()
            self.press(key.S)
            took.append(time.perf_counter() - t)
            assert st["msg"].startswith("saved "), st["msg"]
            image, page = Path(st["msg"][6:]), self.frames.hosts[slot].copy()   # before the next frame takes the slot
            before, seen = seen, self.seen()
            assert np.array_equal(before, seen), f"{qid}: the next frame of the window is not the one before"
            tables = []
            for name in (worn, theme.PAPER):
                with theme.using(name):
                    tables.append(theme.colour_map(frames.colours(qid, s.signed)))
            pairs = np.unique(np.stack([screen.ravel(), page.ravel()], -1), axis=0)
            assert set(map(tuple, pairs.tolist())) <= set(zip(*(k.tolist() for k in tables))), f"{qid}: a pixel has another value on paper"
            png = pyglet.image.load(str(image)).get_image_data()
            image.unlink()                         # written by this check
            first = png.get_data("RGB", 3 * png.width)[:3]
            assert (png.width, png.height) == (int(self.at.px), int(self.at.strip)) and tuple(first) == (255, 255, 255)
            assert theme.current() == worn and np.array_equal(screen, self.frame()) and st["last_lims"] == lims, f"{qid}: the window changed"
            shown.append(len(pairs))
        self.press(key.S, key.MOD_SHIFT)
        image = Path(st["msg"][6:])
        whole = pyglet.image.load(str(image)).get_image_data()
        image.unlink()
        assert (whole.width, whole.height) == (self.at.w, self.at.h), "Shift+S saves the whole window"
        assert s.play("time") == ""
        self.draw(3)
        self.press(key.S)
        for _ in range(200):                       # it waits its turn when a frame is under way
            if not st["todo"]:
                break
            self.draw(1)
        assert st["msg"].startswith("saved ") and s.playing and theme.current() == worn, st["msg"]
        Path(st["msg"][6:]).unlink()
        at = s._tpos
        self.draw(3)
        assert s._tpos != at, "time plays on after a picture is saved"
        s.pause()
        self.log(f"saved images: every pixel has the same entry of its map on paper as on screen ({min(shown)} to {max(shown)} entries seen in "
                 f"each of {len(shown)} maps); the window is unchanged; {min(took):.2f} to {max(took):.2f} s each")

    def seen(self):
        """What one drawing of the window puts on screen above the line at the bottom, which counts frames."""
        import pyglet
        self.draw(1)
        image = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
        rows = np.frombuffer(image.get_data("RGB", 3 * image.width), np.uint8).reshape(image.height, image.width, 3)
        return rows[image.height - int(self.at.strip):].copy()

    def switch(self, st, s, key):
        """Opening a run lets go of the previous one first: both may not fit on the GPU."""
        from tropoi.representation.visual.gpu_viewer import window
        old, held, load = weakref.ref(st["eng"]), [], window.GpuArchive
        window.GpuArchive = lambda *a, **k: (held.append(old() is not None), load(*a, **k))[1]
        try:
            self.press(key.A)
        finally:
            window.GpuArchive = load
        assert held == [False], "the previous run's engine is still held while the next one loads"
        self.draw(2)
        self.log("switching runs: the previous engine is released before the next run loads")

    def lines(self, st, s, key):
        """O and its button: each map's own lines, off by default and leaving no trace when off."""
        s.set_domain("grid")
        s.chosen.update(time="slice", vertical="slice", latitude="y", longitude="x")
        s.pause()
        st.update(style="map", interp=False)
        seen = {}
        for qid in ("zeta", "delta", "geopotential", "ln_ps", "wind_speed", "temperature"):
            self.click("q:" + qid)
            assert not st["lines"], "lines are off until asked for"
            plain = self.frame()
            self.press(key.O)
            drawn = self.frame()
            self.draw(1)
            legend, moving = self.legend(), not np.array_equal(drawn, self.frame())
            assert np.array_equal(plain, drawn) == (qid == "temperature"), qid
            assert moving == (qid in ("delta", "wind_speed")), "lights move along streamlines, contours hold still"
            blended = self.controls.blending()
            assert blended == moving, "streamlines are drawn from blended states, and only they"
            seen[qid] = legend
            self.shot("lines-" + qid)
            self.click("lines")
            assert np.array_equal(plain, self.frame()), f"{qid}: the map is unchanged once its lines are off"
        assert "km" in seen["geopotential"] and "hPa" in seen["ln_ps"] and "ψ" in seen["zeta"] and not seen["temperature"]
        self.click("q:zeta")                        # lines on over contours, then a quantity with streamlines
        self.press(key.O)
        for qid, between in (("zeta", False), ("wind_speed", True), ("delta", True), ("zeta", False)):
            self.click("q:" + qid)
            s.value["time"], s._tpos = 1.0, None
            s.play("time")
            times = []
            for _ in range(8):
                self.draw(1)
                times.append(s.value["time"])
            s.pause()
            assert max(times) > 1.0 and any(t != int(t) for t in times) == between, (qid, times)
        self.click("r:longitude:mean")             # no longer a map
        self.draw(2)
        assert not self.legend() and "not on this plot" in self.text("header", "t:lines")
        self.click("r:vertical:x")                 # latitude by σ: a plane, for the next lines that it can carry
        self.press(key.J)
        self.draw(2)
        assert self.legend() == "Streamlines: mean wind (σ̇, v)", self.legend()
        self.click("which:own")                    # the checks after this one want each quantity's own, and none shown
        self.press(key.O)
        assert not st["lines"]
        self.click("r:vertical:slice")
        self.log("lines: O and the button draw each map's own (" + "; ".join(v for v in seen.values() if v) + ")")

    def focus(self, st, s, key):
        """The panel, the globe, the menus and the units: what they change, and that nothing else does."""
        s.set_domain("grid")
        s.rng = s.full_ranges()                    # a range stays with its coordinate, and would cut the map
        s.chosen.update(time="slice", vertical="slice", latitude="y", longitude="x")
        s.pause()
        self.click("q:temperature")
        whole, lims = self.frame(), st["last_lims"]
        for k in ("menu:quantity", "menu:limits", "c:vertical", "c:order"):
            self.click(k)
            same = self.frame()
            assert st["menu"] and same.shape == whole.shape and np.array_equal(same, whole), (k, st["menu"], same.shape, st["last_lims"], lims)
            self.shot("menu-" + k.partition(":")[2])
        self.shut()
        size = whole.shape
        self.press(key.U)
        wide = self.frame()
        assert wide.shape[1] == 2 * wide.shape[0] > size[1], (size, wide.shape)
        self.shot("no-panel")
        self.click("panel")
        assert np.array_equal(self.frame(), whole), "the same picture once the panel is back"
        g, view = self.at.globe, st["view"]
        self.mouse("on_mouse_press", g.cx, g.cy)
        for dx in (10, 30, 60):
            self.mouse("on_mouse_drag", g.cx + dx, g.cy)
        self.mouse("on_mouse_release", g.cx + 60, g.cy)
        assert st["view"][1] != view[1] and np.array_equal(self.frame(), whole), "the globe turns, the plot stays"
        self.click("turn_back")
        assert st["view"] == view
        self.click("r:longitude:slice")
        self.click("r:latitude:slice")
        self.click("r:time:x")
        self.draw(2)
        g = self.at.globe                           # another row below: the panel has less room
        there = globe.under(int(g.w), globe.scene(s, True)[0], st["view"], 0.6 * g.w, 0.4 * g.h)
        self.mouse("on_mouse_press", g.x + 0.6 * g.w, g.y + 0.4 * g.h)
        self.mouse("on_mouse_release", g.x + 0.6 * g.w, g.y + 0.4 * g.h)
        off = abs(s.value["latitude"] - there[0]), abs(s.value["longitude"] - there[1])
        assert max(off) < 2, ("a click on the globe moves the slices there (whole pixels)", there, s.value, st["msg"], s.role)
        sel = s.selection()
        self.click("menu:quantity")
        for ch in "vortic":
            self.press(ord(ch))
            self.fire("on_text", ch)
        self.press(key.RETURN)
        assert s.quantity == "zeta" and st["layout"] == "strided", "found by its name; letters typed are no shortcuts"
        self.click("q:temperature")
        assert s.selection() == sel
        for unit in [u.id for u in s.clock.units()]:
            self.click("r:time:slice")
            self.click("clock:" + unit)
            self.draw(2)
            assert s.clock.unit.id == unit and s.clock.unit.name in self.text("track", "t:menu:clock")
        s.clock = s.clock.using("")
        self.click("q:kinetic_energy")
        self.click("domain:spectral")
        self.click("r:latitude:x")
        self.click("r:longitude:mean")
        self.click("r:time:slice")
        s.value["time"], s._tpos = float(s.info.times.size - 1), None
        self.draw(3)
        shown = {}
        for name in ("on", "off", "states", "means"):
            if name in ("off", "states"):
                self.click("earlier:on")
            if name == "states":
                self.click("every:h")
                for field, text in (("count", "3"), ("every", "8")):
                    self.type(field, text, key)
            if name == "means":
                self.click("earlier:mean")
            self.frame()
            self.draw(2)
            shown[name] = self.frame()
            self.shot("earlier-" + name)
        assert all(not np.array_equal(shown[a], shown[b]) for a, b in (("off", "states"), ("states", "means")))
        if np.ptp(s.info.times) >= s.clock.unit.seconds:    # by default one every sidereal day: the run must have one
            assert not np.array_equal(shown["on"], shown["off"])
        self.click("domain:grid")
        s.chosen.update(time="slice", vertical="slice", latitude="y", longitude="x")
        self.click("q:temperature")
        whole = self.frame()
        self.click("swap:latitude")                # one dimension in its other view: roles go with it
        assert (s.spectral, s.role["latitude"], s.role["longitude"]) == (True, "y", "x") and "comes with it" in st["msg"], st["msg"]
        self.click("swap:longitude")
        assert not s.directed and np.array_equal(self.frame(), whole), "and back again"
        for q in ("temperature", "u"):             # an order alone: latitude stays as it was
            self.click("q:" + q)
            whole = self.frame()
            self.click("swap:longitude")
            assert (s.domain, s.quantity, s.role["latitude"], s.role["longitude"], st["msg"]) == ("parallels", q, "y", "x", ""), st["msg"]
            waves = self.frame()
            assert not np.array_equal(waves, whole) and st["lay"]["kind"] == "field"
            self.shot("parallels-" + q)
            self.click("value:amplitude")
            assert not np.array_equal(self.frame(), waves) and st["lay"]["phase"]
            self.click("value:power")
            self.click("swap:longitude")
            assert s.domain == "grid" and np.array_equal(self.frame(), whole), "and back again"
        self.click("q:temperature")
        self.log("panel, globe, menus and units: each does its own and leaves the plot as it was")

    def carry(self, c, *spots):
        """Press the label of ``c`` and move it to each of ``spots`` without letting go."""
        b = self.at.controls(self.st["state"])["chip:" + c]
        self.mouse("on_mouse_press", b.cx, b.cy)
        for x, y in spots:
            self.mouse("on_mouse_drag", x, y)

    def drags(self, st, s, key):
        """Labels dragged through the window's handlers: the plot changes at the drop and not before."""
        s.set_domain("grid")
        s.chosen.update(time="slice", vertical="y", latitude="reduce", longitude="x")
        s.op["latitude"] = "mean"
        s.pause()
        self.click("q:temperature")
        places, plot = self.at.places(), self.at.plot
        track, nowhere = (places["track"].cx, places["track"].cy), (plot.cx, plot.cy)
        before, roles, line = self.frame(), dict(s.role), self.text("about", "about")
        self.carry("longitude", nowhere, track)
        assert np.array_equal(self.frame(), before) and s.role == roles, "nothing is evaluated again before the drop"
        assert self.text("about", "about") == "Release for σ × time, sliced in longitude, latitude mean"
        self.shot("drag")
        self.mouse("on_mouse_drag", *nowhere)
        self.mouse("on_mouse_release", *nowhere)
        assert np.array_equal(self.frame(), before) and s.role == roles and self.text("about", "about") == line
        self.carry("longitude", track)
        self.press(key.ESCAPE)                 # back where it was; the window stays open
        self.mouse("on_mouse_release", *track)
        assert s.role == roles and not self.controls.carried()
        self.carry("longitude", track)
        self.mouse("on_mouse_release", *track)
        assert s.role == dict(frequency="none", time="x", vertical="y", latitude="reduce", longitude="slice") and s.track == "longitude"
        assert not np.array_equal(self.frame(), before)
        self.click("q:lw_up" if "lw_up" in {q.id for q in s.quantities()} else "q:u")
        if s.quantity == "lw_up":              # no mean over interfaces: refused, with the reason
            on = self.at.chips(s)["latitude"]
            self.click("r:vertical:slice")
            self.carry("vertical", (on.cx, self.at.strip + 5))
            on, roles = self.at.chips(s)["latitude"], dict(s.role)
            self.mouse("on_mouse_drag", on.cx, on.cy)
            self.mouse("on_mouse_release", on.cx, on.cy)
            assert s.role == roles and "interfaces" in st["msg"], st["msg"]
        self.click("q:temperature")
        self.draw(2)
        self.log("drag: a label dropped on the track swaps roles; nothing changes before the drop, off a place, on Esc "
                 "or where the rules refuse")

    def checks(self, st, s, key):
        log = self.log
        assert s.sigma_scale == "linear" and s.track == "time" and s.playing is None
        # playback keeps its coordinate while others are moved, selected and stepped
        s.value["time"] = 0.0
        s._tpos = None
        self.press(key.SPACE)
        seen = set()
        for _ in range(6):                     # a short archive can wrap back to state 0
            self.draw(1)
            seen.add(s.value["time"])
        assert s.playing == "time" and max(seen) > 0
        for act in (lambda: self.slide("slider:vertical", 0.8), lambda: self.click("c:vertical"),
                    lambda: self.press(key.RIGHT), lambda: self.press(key.UP),
                    lambda: self.fire("on_mouse_scroll", 5, 5, 0, 1)):
            act()
            before = dict(s.value)
            seen = set()
            for _ in range(8):                 # every value shown (a short archive can wrap back)
                self.draw(1)
                seen.add(s.value["time"])
            assert s.playing == "time" and seen - {before["time"]}
            assert s.value["vertical"] == before["vertical"]
        # choosing slice on a slice changes nothing; its play button takes the track
        self.click("r:vertical:slice")
        assert s.playing == "time"
        self.play("vertical")
        assert s.role["time"] == "slice" and s.track == s.playing == "vertical"
        t = s.value["time"]
        v = s.value["vertical"]
        self.draw(6)
        assert s.value["time"] == t and s.value["vertical"] != v
        self.shot("track-vertical")
        self.click("r:vertical:mean")              # the owner is reduced: the slice left has the track, paused
        assert s.track == "time" and s.playing is None and "time" in st["msg"]
        v = dict(s.value)
        self.draw(6)
        assert s.value == v, "the slice that takes the track over waits to be played"
        self.click("r:vertical:slice")
        assert "play:latitude" not in self.at.controls(s), "only a slice or a reduction has a play button"
        self.play("time")
        assert s.playing == "time"
        self.press(key.SPACE)
        assert s.playing is None and s.track == "time"
        log("playback: unaffected by sliders, selection, steps and wheel; a slice's button gives it the track, "
            "which passes to another slice, paused, when its owner is reduced")
        # quantity without a vertical keeps the vertical's chosen role
        self.click("r:vertical:y")
        assert s.role["latitude"] == "slice" and s.role["vertical"] == "y"
        self.click("r:longitude:slice")
        self.draw()
        assert st["lay"]["kind"] == "line" and st["lay"]["y"]["coordinate"] == "vertical"
        self.shot("profile")
        self.click("r:vertical:slice")
        self.draw()
        assert st["lay"]["kind"] == "value"
        self.shot("value")
        v, _ = st["eng"].evaluate(s.selection())
        assert float(st["eng"].fetch(v).reshape(-1)[0]) == st["last_lims"][0]
        self.click("r:time:x")
        self.draw()
        assert st["lay"]["kind"] == "line" and st["lay"]["x"]["coordinate"] == "time" and s.track != "time"
        self.shot("series")
        self.click("r:time:slice")
        self.play("time")
        self.click("r:latitude:x")
        self.click("r:vertical:y")
        self.click("r:longitude:mean")
        self.click("q:u")
        self.draw()
        assert st["lay"]["kind"] == "field"
        self.shot("section-linear")
        self.click("q:ln_ps")
        self.draw()
        assert st["lay"]["kind"] == "line" and s.role["vertical"] == "none"
        self.click("q:u")
        self.draw()
        assert s.role["vertical"] == "y" and st["lay"]["kind"] == "field"
        log("plots: field, series, profile and single value follow the roles")
        self.press(key.C)
        self.draw()
        self.shot("section-contours")
        self.press(key.V)
        assert s.sigma_scale == "log"
        self.draw()
        self.shot("section-contours-log")
        # manual limits and interval, typed; shortcuts are off while typing
        lay, play = st["layout"], s.playing
        self.type("lo", "-40", key)
        self.type("hi", "60", key)
        self.type("step", "7.5", key)
        self.draw(3)
        d = self.disp()
        assert d["mode"] == "manual" and d["manual"] == (-40.0, 60.0) and d["step"] == 7.5
        assert st["last_lims"] == (-40.0, 60.0, 7.5) and (st["layout"], s.playing) == (lay, play)
        self.shot("section-manual")
        lut = self.st["centred"][1]
        a, b = (int(contours.colour(lut, v, -40, 60)) for v in (-20.0, 20.0))
        assert a & 255 < a >> 16 & 255 and b & 255 > b >> 16 & 255, "blue below zero, red above"
        self.type("step", "0.01", key)
        self.draw(3)
        self.st["msg"] = ""
        self.draw(1)
        assert st["last_lims"][2] > 0.01 and "levels" in self.text("status", "message")
        self.type("step", "", key)
        self.click("q:temperature")
        self.draw()
        assert self.disp()["mode"] == "sweep", "limits belong to their quantity"
        self.click("q:u")
        assert self.disp()["manual"] == (-40.0, 60.0)
        self.click("limits:frame")
        self.press(key.SPACE)
        self.draw(4)
        log("limits: typed values reach the GPU frame, are kept per quantity; shortcuts off while typing")
        self.press(key.SPACE)
        self.click("limits:sweep")
        self.click("q:kinetic_energy")
        for role in ("longitude:mean", "latitude:x", "vertical:y", "time:mean"):
            self.click("r:" + role)
        self.draw(3)
        shown = self.frame()
        assert s.track is None and self.frames.limits_for(s.selection(), 0.0) is None
        assert np.unique(shown).size > 1
        log("limits: a section of means, where nothing moves, has those of its own values")
        self.click("r:time:slice")
        self.click("r:longitude:x")
        self.click("r:latitude:y")
        self.click("q:temperature")
        self.draw(3)
        self.shot("map-contours")
        self.check_ranges(st, s, key)

    def check_ranges(self, st, s, key):
        self.click("r:longitude:mean")
        assert "first" not in s.selection()["longitude"], "the whole circle by default"
        self.slide("slider:longitude", 0.0, 0.25)
        self.slide("slider:longitude", 1.0, 0.75)
        assert s.selection()["longitude"] == dict(role="reduce", op="mean", first=-90.0, last=90.0)
        day = self.frame()
        self.press(key.W)
        assert s.selection()["longitude"]["first"] == 90.0 and s.selection()["longitude"]["last"] == -90.0
        assert not np.array_equal(self.frame(), day), "the night side is drawn"
        assert "33 of 64" in self.text("track", "note:longitude") or s.info.nlon != 64
        self.shot("night-mean")
        self.click("r:latitude:mean")
        self.slide("slider:latitude", 0.0, 0.5)
        assert s.selection()["latitude"]["first"] == 0.0 and s.selection()["latitude"]["last"] == 90.0
        self.click("c:longitude")
        self.press(key.R)
        assert "first" not in s.selection()["longitude"]
        self.click("r:longitude:x")
        self.click("r:latitude:y")
        self.draw(2)
        self.log("ranges: dragged ends reach the selection, W gives the other side, R the whole range")
        self.check_fewer(st, s, key)
        self.check_vertical(st, s, key)

    def check_fewer(self, st, s, key):
        """The run rebuilt from its strongest frequencies: ranked while the window draws, and every one of them the saved run again."""
        s.pause()
        saved = self.frame()
        if s.archive.basis is not None:        # a compact file is a few functions of time already
            self.press(key.Y)
            assert s.no_fewer() and s.fewer == 0 and np.array_equal(self.frame(), saved)
            return
        self.press(key.Y)
        end = time.perf_counter() + 60
        while s.ranking is None:
            self.draw(1)
            assert time.perf_counter() < end, "the ranking ends"
        few, near, eng, pts = self.frame(), {}, st["eng"], st["lay"]["points"]

        def off():                             # the values, against the saved states' at the same points
            v, w = (eng.fetch(eng.evaluate(sel, pts)[0]) for sel in (dict(s.selection(), kept=s.kept), {k: x for k, x in s.selection().items() if k != "kept"}))
            near[s.kept] = float(np.sqrt(np.mean((v - w) ** 2)))

        off()
        most = s.ranking.most
        assert s.selection()["kept"] == 2 and f"2 of {most}" in self.text("track", "what:kept")
        assert self.text("header", "shown") == "Field rebuilt from 2 frequencies"
        self.shot("fewer-two")
        self.press(key.L)
        other = self.frame()
        self.press(key.L)
        assert s.selection()["kept"] == 2 and np.mean(other != few) < 0.01, "either layout in memory shows the same"
        self.slide("kept", 0.0, 0.5)
        half = self.frame()
        off()
        assert s.kept == s.ranking.count(0.5) and half.shape == few.shape and not np.array_equal(half, few)
        self.slide("kept", 0.5, 1.0)
        every = self.frame()                   # smaller than without the row: compared with those that have it too
        off()
        self.log(f"rms difference from the saved states by frequencies kept, {s.quantity}: {near}")
        assert s.kept == most and "kept" not in s.selection(), "all of them: the saved states"
        assert every.shape == few.shape and near[most] < min(v for k, v in near.items() if k < most) and not np.array_equal(every, few) and not np.array_equal(every, half)
        self.click("fewer")
        assert s.kept is None and np.array_equal(self.frame(), saved)
        self.click("fewer")
        self.click("whole:kept")
        assert s.kept is None and st["ranker"].ranking is s.ranking, "ranked once"
        self.log("fewer frequencies: ranked while drawing, two, half the slider and all of them, in either layout in memory, and back to the saved states")

    def check_vertical(self, st, s, key):
        faces = s.info.interfaces
        self.click("r:vertical:mean")
        assert s.role["vertical"] == "reduce" and s.op["vertical"] == "mean"
        assert "first" not in s.selection()["vertical"], "the whole column by default"
        self.draw()
        assert st["lay"]["kind"] == "field" and any("Δσ" in n for n in st["pending"]["plan"].notes)
        self.slide("slider:vertical", 1.0, 0.5)
        self.draw()
        sv = s.selection()["vertical"]
        assert sv["first"] == faces[0] and 0 < sv["last"] < 1 and "layers" in self.text("track", "note:vertical")
        self.shot("column-mean-upper")
        self.click("c:vertical")
        self.press(key.R)
        assert "first" not in s.selection()["vertical"]
        self.click("r:vertical:y")
        self.click("r:latitude:x")
        self.click("r:longitude:mean")
        self.click("style:map")
        s.pause()                              # the same frame twice
        cells = self.frame()
        self.press(key.M)
        assert st["smooth"]
        smooth = self.frame()
        assert not np.array_equal(cells, smooth), "the smooth colour map differs from the cells"
        self.shot("section-smooth")
        self.press(key.M)
        again = self.frame()
        assert np.array_equal(again, cells), "cells again"
        self.log("vertical: Δσ mean over the whole column and a dragged range; R resets; M smooth colour map")
        self.click("mass")
        assert s.mass and s.selection()["weighting"] == "surface_pressure"
        self.frame()
        sel, pts = s.selection(), st["lay"]["points"]
        eng = st["eng"]
        weighted = eng.fetch(eng.evaluate(sel, pts)[0])
        plain = eng.fetch(eng.evaluate({k: v for k, v in sel.items() if k != "weighting"}, pts)[0])
        assert st["pending"]["plan"].mass_plan is not None and not np.array_equal(plain, weighted)
        assert "pₛ-weighted" in self.text("about", "about")
        self.shot("section-ps-weighted")
        self.click("r:longitude:x")
        self.click("r:latitude:y")
        assert "weighting" not in s.selection(), "no horizontal mean: nothing to weight"
        self.press(key.P)
        assert not s.mass
        self.log("pₛ weights: the toggle reaches the selection only where a horizontal mean is weighted")
        whole = self.frame()
        self.slide("band:degree", 1.0, 0.25)
        L = s.info.l_max
        assert s.selection()["band"] == dict(degree=[0, round(0.25 * L)], order=[0, L])
        assert not np.array_equal(self.frame(), whole) and " of " in self.text("header", "shown")
        self.shot("map-band-low-degrees")
        self.press(key.B)
        assert "band" not in s.selection() and np.array_equal(self.frame(), whole)
        self.log("band: a dragged degree range reaches the selection and the frame; B the whole band")
        self.check_pressure(st, s, key)
        self.check_spectrum(st, s, key)

    def check_pressure(self, st, s, key):
        """The picker, the masks and their colours, and which quantities stay on sigma."""
        from tropoi.representation.visual.gpu_viewer.theme import GROUND, pixel
        before, was = self.frame(), (s.quantity, dict(s.role), dict(s.op), s.value["vertical"])
        self.click("q:temperature")
        self.click("r:latitude:y")
        self.click("r:longitude:x")
        self.click("vertical:pressure")
        self.st["text_at"] = 0.0
        self.draw()
        assert s.info.vertical == "pressure" and "hPa" in self.text("track", "what:vertical")
        self.slide("slider:vertical", 0.97)
        assert abs(s.value["vertical"] / s.at_frac("vertical", 0.97) - 1) < 0.1, "the slider is one of pressure"
        s.value["vertical"] = 0.98 * s.ps[2]
        shown = self.frame()
        v = st["eng"].fetch(st["eng"].evaluate(s.selection(), st["lay"]["points"])[0])
        code = np.where(np.isnan(v), v.view(np.uint32) & 7, 0)
        assert {0, 1, 3} <= set(np.unique(code)), "near the greatest pressure a map meets the ground"
        ground, grey = (code == 1)[np.ix_(st["lay"]["iy"], st["lay"]["ix"])], (code > 1)[np.ix_(st["lay"]["iy"], st["lay"]["ix"])]
        assert np.array_equal(shown == pixel(GROUND), ground) and np.unique(shown[grey]).size == 1
        self.shot("pressure-masks")
        self.click("q:zeta")
        assert s.info.vertical == "σ", "vorticity stays on σ"
        self.click("vertical:pressure")
        assert "stays on them" in st["msg"] and s.info.vertical == "σ"
        self.click("q:geopotential")
        assert s.info.vertical == "pressure" and self.disp()["mode"] == "frame"
        self.click("r:time:mean")
        self.draw()
        assert "interpolated first, then averaged" in self.text("about", "about")
        self.click("r:time:slice")
        # height: the ground is where it lies above the surface, pressure has isobars, depth is the ground's
        self.click("vertical:height")
        assert "constant" in st["msg"] and s.info.vertical == "pressure"
        self.click("q:pressure")
        self.click("vertical:height")
        assert s.info.vertical == "height" and self.disp()["mode"] == "frame"
        s.value["vertical"] = 0.01 * s.heights[1]
        self.click("lines")
        self.draw()
        assert "isobars every" in self.text("about", "about").lower()
        self.click("lines")
        self.click("q:temperature")
        s.value["vertical"] = s.heights[0] + 10.0
        shown, v = self.frame(), st["eng"].fetch(st["eng"].evaluate(s.selection(), st["lay"]["points"])[0])
        code = np.where(np.isnan(v), v.view(np.uint32) & 7, 0)
        assert np.array_equal(shown == pixel(GROUND), (code == 1)[np.ix_(st["lay"]["iy"], st["lay"]["ix"])])
        if "ground_temperature" in s.info.grids:
            self.click("q:ground_temperature")
            assert s.info.vertical == "depth" and s.vertical_choices() == ("depth",)
            self.click("vertical:height")
            assert st["msg"] and s.info.vertical == "depth"
        self.click("q:temperature")
        assert s.info.vertical == "height"
        self.click("vertical:σ")
        self.click("q:" + was[0])
        s.chosen.update({c: r for c, r in was[1].items() if r != "none"})
        s.op.update(was[2])
        s.value["vertical"] = was[3]
        assert np.array_equal(self.frame(), before), "back on σ the first frame returns"
        self.log("pressure, height, depth: the picker, two colours for the masks, vorticity on σ, isobars at a height, "
                 "means after the interpolation")

    def check_spectrum(self, st, s, key):
        self.click("q:u")
        self.press(key.D)
        assert s.spectral and s.quantity == "kinetic_energy" and "spectrum" in st["msg"]
        sel = s.selection()
        assert sel["domain"] == "spectral" and sel["degree"]["role"] == "x" and sel["order"] == dict(role="reduce", op="sum")
        self.draw(3)
        assert st["lay"]["kind"] == "line" and st["lay"]["log"] and self.text("header", "shown").startswith("Energy")
        self.shot("spectrum-ke-line")
        self.click("q:temperature")
        self.click("r:longitude:y")
        self.draw(3)
        assert st["lay"]["kind"] == "field" and s.selection()["order"]["role"] == "y"
        self.shot("spectrum-power-triangle")
        self.click("value:amplitude")
        s.pause()
        tri = self.frame()
        assert st["lay"]["phase"] and s.spec_value == "amplitude"
        assert not s.allowed("latitude", "mean")[0], "no sum of complex coefficients"
        self.shot("spectrum-phase-triangle")
        self.click("r:longitude:slice")
        s.value["longitude"] = 2.0
        self.draw(3)
        assert st["lay"]["kind"] == "line" and s.selection()["order"] == dict(role="fixed", value=2)
        self.press(key.E)
        assert s.spec_value == "power"
        self.press(key.E)
        assert s.spec_value == "amplitude"
        self.click("value:power")
        self.press(key.G)
        assert not s.spec_log and s.selection()["scale"] == "linear"
        self.click("log")
        assert s.spec_log
        self.play("longitude")
        assert s.playing == "longitude"
        seen = set()
        for _ in range(8):
            self.draw(1)
            seen.add(s.selection()["order"]["value"])
        assert len(seen) > 1, "order m plays"
        for move in (lambda: s.set_frac("longitude", 0.75), lambda: s.step("longitude", -3)):
            move()
            at = s.value["longitude"]
            s.advance("longitude", 1e-3, 4.0, False)
            assert s.value["longitude"] == at, "playback goes on from where the wavenumber was put"
        self.click("r:longitude:slice")
        self.press(key.D)
        assert not s.spectral and s.role["latitude"] in ("x", "y") and "domain" not in s.selection()
        self.draw(3)
        self.click("domain:grid" if s.spectral else "domain:spectral")
        assert s.selection()["order"]["role"] == "fixed", "each domain keeps its roles"
        self.press(key.D)
        self.log("spectrum: D and its button switch domain (u -> kinetic energy), each keeps its roles; line, "
                 "triangle, magnitude and phase; E, G and their buttons; order m plays; no sum of complex coefficients")


def check_cascade(eng, info, log):
    """The panels of the energy by degree: the flux against the diagnostic on the saved coefficients, the
    energy against the engine's own spectrum on the logarithmic axis, and its sum against the mean energy."""
    from tropoi.representation.diagnostics.energy_flux import energy_flux, energy_transfer
    from tropoi.representation.visual.gpu_viewer.cascade import Flux
    from tropoi.representation.visual.gpu_viewer.engine import make_spectral_plan
    S, L, row0 = info.times.size, info.l_max, info.fields["zeta"]["row0"]
    _, tl, tm = triangle(L)
    flux, K = Flux(eng.arch), info.nlev // 2 if info.nlev else 0
    def sel(time=dict(role="fixed", index=S - 1), vert=dict(role="fixed", level=K), **kw):
        return dict(domain="spectral", quantity="kinetic_energy", scale="linear", time=time, degree=dict(role="x"),
                    order=dict(role="reduce", op="sum"), vertical=vert if info.nlev else dict(role="none"), **kw)

    def direct(states):
        c = eng.arch.states(row0 + K)[states].astype(np.complex128)
        z = np.zeros((len(c), L + 1, L + 1), complex)
        z[:, tl, tm] = c
        return energy_flux(energy_transfer(z, radius=info.radius))

    now = flux.at(make_spectral_plan(info, sel()))["now"]
    flux.at(make_spectral_plan(info, sel()))   # the level has stayed: the run starts
    flux.finish()
    got, want = flux.at(make_spectral_plan(info, sel())), direct(np.arange(S))
    size = np.abs(want).max()
    assert got["done"] == S and size > 0 and got["limit"] == size
    log(f"cascade: flux of the last state and of all {S} against the diagnostic: max difference "
        f"{np.abs(now - want[-1]).max() / size:.1e} and {np.abs(got['run'] - want).max() / size:.1e} of the largest")
    mean = make_spectral_plan(info, sel(dict(role="reduce", op="mean", first=0, last=S - 1)))
    w = mean.coords["time"].weights
    assert same(info, flux.at(mean)["now"], np.average(want, axis=0, weights=w)), "a mean of the states' fluxes"
    if S > 1:                                  # between two states: of the blended vorticity, or of the clocks at that time
        half = make_spectral_plan(info, sel(dict(role="fixed", index=S - 1.5)), interpolate_time=True)
        z = (0.5 * eng.arch.states(row0 + K, S - 2, S).sum(axis=0) if info.basis is None else
             eng.arch.states(row0 + K, functions=info.basis.between(S - 1.5))[0]).astype(np.complex128)
        assert np.abs(flux.at(half)["now"] - flux.of(z[None])[0]).max() <= 1e-6 * size, "between two states"
    # the energy of each degree: the parts add up, and the whole is the mean over the sphere
    power = eng.fetch(eng.evaluate(sel(), {})[0]).ravel().astype(np.float64)
    if "delta" in info.fields:
        div = eng.fetch(eng.evaluate(sel(spectrum="divergent_energy"), {})[0]).ravel().astype(np.float64)
        n, d = np.arange(L + 1), info.fields["delta"]["row0"]
        c2 = np.abs(eng.arch.states(d + K, S - 1, S)[0]) ** 2 * np.where(tm == 0, 1.0, 2.0) / (4 * np.pi)
        ref = np.bincount(tl, c2, L + 1) * 0.5 * info.radius ** 2 / np.maximum(n * (n + 1.0), 1)
        log(f"cascade: divergent energy of each degree against the coefficients: max difference "
            f"{np.abs(div - ref)[1:].max() / ref[1:].max():.1e} of the largest; its share of the total {div.sum() / power.sum():.2%}")
        assert (div <= power * (1 + 1e-6)).all()
    lat, w, lon = gauss_nodes(info.nlat, info.nlon)
    g = eng.fetch(eng.evaluate(dict(quantity="kinetic_energy", time=dict(role="fixed", index=S - 1), latitude=dict(role="y"),
                                    longitude=dict(role="x"), vertical=sel()["vertical"]),
                               dict(latitude=lat, longitude=lon))[0]).astype(np.float64)
    ref = float((w[:, None] * g).sum() / w.sum() / g.shape[1])
    log(f"cascade: energy summed over the degrees {power.sum():.7g} against the global mean {ref:.7g} m² s⁻²: "
        f"relative difference {abs(power.sum() - ref) / ref:.1e}")


def check_spectral_state(eng, info, log):
    """What a spectrum must share with the grid: the storage layout changes nothing, a blended
    time is the blend of the coefficients; and a single-level archive has its one sigma surface."""
    sel = dict(domain="spectral", quantity="kinetic_energy", scale="linear", time=dict(role="fixed", index=0),
               vertical=dict(role="fixed", level=info.nlev // 2), degree=dict(role="x"), order=dict(role="y"))
    strided = eng.fetch(eng.evaluate(sel)[0])
    eng.set_layout("rearranged", QUANTITIES["zeta"])
    rearranged = eng.fetch(eng.evaluate(sel)[0])
    eng.set_layout("strided", QUANTITIES["zeta"])
    assert np.array_equal(strided, rearranged, equal_nan=True), "the layout changes the kinetic-energy spectrum"

    def coefficients(t):
        v = eng.fetch(eng.evaluate(dict(sel, quantity="temperature", value="amplitude", time=dict(role="fixed", index=t)),
                                   interpolate_time=True)[0]).astype(np.float64)
        return v[0] * np.exp(1j * np.radians(v[1]))
    a, b, half = coefficients(0), coefficients(1), coefficients(0.5)
    err = np.nanmax(np.abs(half - (a + b) / 2)) / np.nanmax(np.abs(a))
    assert np.nanmax(np.abs(half - a)) > 0 and np.nanmax(np.abs(half - b)) > 0, "a blended time is a saved state"
    log(f"spectrum: kinetic energy the same in both layouts; coefficients half-way between two saved states "
        f"against the mean of the two: max |difference| / max |c| {err:.2e}")

    one = replace(info, full_levels=info.full_levels[:1], interfaces=info.interfaces[:2])
    plan = make_plan(one, dict(quantity="temperature", time=dict(role="fixed", index=0),
                               vertical=dict(role="fixed", sigma=float(one.full_levels[0])),
                               latitude=dict(role="y"), longitude=dict(role="x")),
                     dict(latitude=np.zeros(1), longitude=np.zeros(1)))
    assert plan.kl.tolist() == [0] and plan.kw.tolist() == [1.0] and not plan.kmask.any(), "a single-level archive uses its one level"
    log("vertical: a single-level archive uses its one level")


def check_picker(info, log):
    """The archive chooser: filter by typing, move, open with Enter and by a click, leave with Esc."""
    from pyglet.event import EventDispatcher
    from pyglet.window import key

    from tropoi.representation.visual.gpu_viewer import picker
    infos = [replace(info, run_id=f"run-{i}", label=f"run-{i}") for i in range(40)]

    def session(steps):
        def drive(win, st):
            def fire(name, *args):
                EventDispatcher.dispatch_event(win, name, *args)
            try:
                steps(fire, win, st)
            except BaseException as err:
                failed.append(err)
                pyglet.app.exit()
        failed = []
        import pyglet
        search = Search([])
        search.infos += infos
        chosen = picker.choose(search, drive=drive)
        search.stop()
        if failed:
            raise failed[0]
        return chosen

    def by_filter(fire, win, st):
        fire("on_draw")
        for c in "run-3":
            fire("on_text", c)
        assert len(st["shown"]) == 11
        fire("on_key_press", key.DOWN, 0)
        fire("on_key_press", key.RETURN, 0)

    def by_click(fire, win, st):
        fire("on_key_press", key.END, 0)
        assert st["at"] == 39 and st["first"] > 0
        fire("on_draw")
        fire("on_mouse_press", 50, win.height - picker.TOP - 5, 1, 0)

    def leave(fire, win, st):
        fire("on_text", "x")
        fire("on_key_press", key.ESCAPE, 0)
        assert st["filter"] == "" and len(st["shown"]) == 40
        fire("on_key_press", key.ESCAPE, 0)

    assert session(by_filter) == 30
    clicked = session(by_click)
    assert 0 < clicked < 39
    assert session(leave) is None
    log("picker: filter, keys, scrolling, click and Esc")


class Texts(Drive):
    """No text of the window is cut off or lies on another, for every quantity and kind of plot."""

    def __call__(self, h):
        import pyglet
        self.__dict__.update(h)
        self.faults, self.views = {}, 0
        try:
            self.every(self.st, self.st["state"], pyglet.window.key)
        finally:
            pyglet.clock.schedule_once(lambda dt: pyglet.app.exit(), 0)
        assert not self.faults, f"{len(self.faults)} texts are cut off or overlap"
        self.log(f"texts: none cut off or overlapping in {self.views} views of {self.st['state'].info.label}")

    def fault(self, what, where):
        """Said at once: a long run that is stopped has told what it found."""
        if what not in self.faults:
            self.faults[what] = where
            self.log(f"  {what}: {where}")

    def look(self, where, draw=True):
        from tropoi.representation.visual.gpu_viewer.layout import Box
        self.st["text_at"] = 0.0
        if draw:
            self.fire("on_draw")
        self.views += 1
        words = {**dict.fromkeys(self.canvas.boxes(), "an icon"), **self.canvas.words()}
        for k, (text, width, room) in self.canvas.cut.items():
            self.fault(f"{'/'.join(k)} needs {width} of {room:.0f} px: {text!r}", where)
        for k in self.canvas.twice:
            self.fault(f"{'/'.join(k)} is the name of two things: only the last is on screen", where)
        at = {k: Box(*b) for k, b in self.canvas.boxes().items()}
        menu = self.sheet()
        if menu is not None:                        # it lies over what is under it
            at = {k: b for k, b in at.items() if k[0] == "menu" or not b.meets(menu.box)}
        for tags in (False, True):                  # a shortcut's tag lies on its control
            these = sorted((k, b) for k, b in at.items() if (k[0] == "keys") == tags)
            for i, (k, a) in enumerate(these):
                if not (0 <= a.x and a.right <= self.at.w and 0 <= a.y and a.bottom <= self.at.h):
                    self.fault(f"{words[k]!r} leaves the window", where)
                for j, b in these[i + 1:]:
                    if a.meets(b, -1):
                        self.fault(f"{words[k]!r} on {words[j]!r}", where)

    def menus(self, where):
        """Every menu of the state shown, one after the other."""
        s = self.st["state"]
        self.at.arrange(s, self.st["open"])
        names = [k for k in self.at.controls(s) if k.startswith("menu:")] + ["c:" + c for c in EIGHT]
        for k in names:
            self.tap(self.at.controls(s)[k])
            if self.st["menu"]:
                self.look(f"{where}, {k}")
                self.shut()

    def units(self, st, s, key):
        """Times in every unit, on the timeline, on axes, in the line above the plot and in the menus."""
        flat, quantity = dict(vertical="slice", latitude="y", longitude="x"), s.quantity
        for unit in s.clock.units():
            s.clock = s.clock.using(unit.id)
            for periodic in (False, True):
                if s.set_frequency(periodic) or s.periodic != periodic:
                    continue
                views = (dict(flat, time="reduce", frequency="slice"), dict(flat, time="slice", frequency="slice"),
                         dict(time="reduce", frequency="x", vertical="slice", latitude="y", longitude="reduce"),
                         dict(time="x", frequency="y", vertical="slice", latitude="slice", longitude="slice")) if periodic else (
                         dict(flat, time="slice"), dict(flat, time="reduce"), dict(time="x", vertical="slice", latitude="y", longitude="slice"),
                         dict(time="y", vertical="slice", latitude="slice", longitude="x"), dict(time="x", vertical="slice", latitude="slice", longitude="slice"))
                for roles in views:
                    s.chosen.update(roles)
                    s.settle()
                    self.press(key.F1)
                    self.look(f"in {unit.name}, {roles}")
                self.menus(f"in {unit.name}")
            s.set_frequency(False)
            if s.archive.fields and "zeta" in s.archive.fields:
                s.set_quantity("kinetic_energy")
                s.set_domain("spectral")
                s.chosen.update(time="slice", vertical="slice", latitude="x", longitude="reduce")
                s.op["longitude"] = "mean"
                s.settle()
                for _ in range(3):
                    self.look(f"in {unit.name}, the cascade")
                self.menus(f"in {unit.name}, the cascade")
                s.set_domain("grid")
                s.set_quantity(quantity)
        s.clock = s.clock.using("")

    def every(self, st, s, key):
        if self.part.startswith("fewer"):          # all of it with the row for fewer frequencies, from before they are ranked
            self.part = self.part[5:].strip(" ")
            self.press(key.Y)
            self.look("while the frequencies are ranked")
            while s.ranking is None:
                self.draw(1)
            s.kept = s.ranking.count(0.9)
            self.look("most frequencies")
        if self.part in ("", "units"):
            self.units(st, s, key)
        if self.part in ("", "paper"):
            self.paper(st, s, key)
        if self.part not in ("units", "paper"):
            self.each(st, s, key)

    def paper(self, st, s, key):
        """The texts of saved images fit and do not overlap, with a long name of the run and with the panel closed."""
        from tropoi.representation.visual.gpu_viewer.canvas import Canvas
        pages, make, screen, info = [], Canvas.__init__, self.canvas, s.archive
        root, seen = info.root, self.views
        levels = [q for q in ("zeta", "surface_pressure", "vertical_velocity") if q in {k.id for k in s.quantities()}]
        Canvas.__init__ = lambda page, *a: (make(page, *a), pages.append(page))[0]
        object.__setattr__(info, "root", root.with_name("a-long-name-of-a-run-" * 4 + "end.trop"))
        try:
            for _ in range(2):
                for domain, quantities in (("grid", levels), ("spectral", ("zeta", "kinetic_energy"))):
                    self.click("domain:" + domain)
                    for qid in quantities:
                        self.click("q:" + qid)
                        for lines in (False, True):
                            st["lines"] = lines
                            self.draw(2)
                            self.press(key.S)
                            assert st["msg"].startswith("saved "), st["msg"]
                            Path(st["msg"][6:]).unlink()
                            self.canvas = pages[-1]
                            self.look(f"{qid} on paper, lines {lines}, panel {st['open']}", draw=False)
                            self.canvas = screen
                self.press(key.U)
                self.draw(2)
        finally:
            self.canvas, Canvas.__init__ = screen, make
            object.__setattr__(info, "root", root)
            st["lines"] = False
        self.click("domain:grid")
        self.draw(2)
        self.log(f"{self.views - seen} saved images read, with a long name of the run, with and without the panel")

    def each(self, st, s, key):
        self.click("domain:spectral")
        spectral = {q.id for q in s.quantities()}
        self.click("domain:grid")
        self.draw(12)
        flat = dict(time="slice", vertical="slice", latitude="y", longitude="x")
        views = dict(map=flat, section=dict(time="slice", vertical="y", latitude="x", longitude="reduce"),
                     history=dict(time="x", vertical="reduce", latitude="y", longitude="slice"),
                     profile=dict(time="reduce", vertical="y", latitude="slice", longitude="reduce"),
                     rows=dict(time="slice", vertical="slice", latitude="x", longitude="reduce"),
                     series=dict(time="x", vertical="slice", latitude="slice", longitude="slice"),
                     value=dict.fromkeys(flat, "slice"))
        for k in self.quantities():
            self.click(k)
            self.look(f"{k} clicked")
            if st["msg"]:
                continue
            for name, roles in views.items():
                s.chosen.update(roles)
                s.op.update(vertical="max", longitude="mean", time="mean")
                s.rng.update(s.full_ranges(), longitude=[95.0, -175.0])
                self.press(key.F1)
                self.look(f"{k} {name}")
                if k[2:] in ("temperature", "zeta", "net_down"):
                    self.menus(f"{k} {name}")
                    self.press(key.U)               # the panel folded away
                    self.look(f"{k} {name}, no panel")
                    self.press(key.U)
                if name in ("map", "section"):
                    st.update(style="contours", lines=True)
                    s.sigma_scale = "log"
                    self.press(key.F1)
                    self.look(f"{k} {name}, contours and lines")
                    st.update(style="map", lines=False)
                    s.sigma_scale = "linear"
            for kind in s.vertical_choices()[1:]:
                self.click("vertical:" + kind)
                for name, roles in views.items():
                    if roles["vertical"] != "reduce":
                        s.chosen.update(roles)
                        s.op.update(longitude="mean", time="mean")
                        st.update(lines=name == "map")
                        s.sigma_scale = "log" if name in ("section", "series") else "linear"
                        self.press(key.F1)
                        self.look(f"{k} on {kind}, {name}")
                s.chosen.update(flat, time="reduce")
                self.press(key.F1)
                self.look(f"{k} on {kind}, mean map")
                s.sigma_scale = "linear"
                st.update(lines=False)
                self.click("vertical:σ")
            if k[2:] in spectral:
                self.click("domain:spectral")
                for roles in (dict(latitude="x", longitude="reduce"), dict(latitude="x", longitude="y"),
                              dict(latitude="slice", longitude="slice")):
                    s.chosen.update(roles, time="slice", vertical="slice")
                    for value, log in (("power", True), ("power", False), ("amplitude", True)):
                        self.click("value:" + value)
                        s.spec_log = log
                        self.press(key.F1)
                        self.look(f"{k} spectrum {roles} {value}, log {log}")
                if k[2:] in ("zeta", "kinetic_energy"):
                    s.chosen.update(latitude="x", longitude="reduce")
                    self.menus(f"{k} spectrum")
                self.press(key.H)
                self.look(f"{k} spectrum, shortcuts")
                self.press(key.H)
                self.click("domain:grid")
            if k[2:] in ("terrain", "zeta", "u", "geopotential", "kinetic_energy"):       # round each parallel: the others say the same
                s.chosen.update(flat)
                self.click("swap:longitude")
                for roles in (flat, dict(flat, latitude="reduce"), dict(flat, latitude="slice", longitude="slice"), dict(flat, latitude="slice", longitude="reduce")):
                    s.chosen.update(roles)
                    for value, log in (("power", True), ("power", False), ("amplitude", True)):
                        s.op.update(latitude="mean", longitude="mean")
                        self.click("value:" + value)
                        s.spec_log = log
                        s.settle()
                        self.press(key.F1)
                        self.look(f"{k} round parallels {roles} {value}, log {log}")
                if k[2:] == "u":
                    self.menus(f"{k} round parallels")
                s.set_domain("grid")
                s.chosen.update(flat)
        s.chosen.update(flat, longitude="reduce", latitude="reduce")
        self.press(key.H)
        self.look("shortcuts")
        self.press(key.H)
        for c in s.role:                            # the messages of refused and unusual requests
            for b in ("mean", "min", "x", "slice"):
                k = "c:vertical" if (c, s.role[c]) == ("vertical", "none") else f"r:{c}:{b}"      # not there: it says so
                self.click(k)
                self.look(k)
        for k in (key.W, key.E, key.P, key.P, key.K, key.K, key.K, key.O, key.O):
            self.press(k)
            self.look(f"key {k}")
        self.stalled()
        self.look("a late frame", draw=False)


def run_texts(info, options, shots=None, log=print, part=""):
    from tropoi.representation.visual.gpu_viewer import window
    window.run([info], options, drive=Texts(log, shots, part))


def check_leaving(info, log):
    """Closing the window while a frame does not finish ends the process, without CUDA's clean-up."""
    import subprocess
    import sys
    code = """
import sys, time
from types import SimpleNamespace as NS
import pyglet
from tropoi.representation.visual.gpu_viewer import window
from tropoi.representation.visual.gpu_viewer.archive import describe
def stuck(h):
    h["st"].update(flight=NS(done=False), sent=time.perf_counter())
    pyglet.clock.schedule_once(lambda dt: h["win"].dispatch_event("on_close"), 2.0)
window.run([describe(sys.argv[1])], window.Options(), drive=stuck)
print("came back")
"""
    done = subprocess.run([sys.executable, "-c", "import sys; sys.path[:0] = " + repr(sys.path) + code, str(info.root)],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and "leaving without it" in done.stderr and "came back" not in done.stdout, done
    log("closing on a frame that does not finish ends the process")


def run(info, options, shots=None, log=print, part=""):
    from tropoi.representation.visual.gpu_viewer import window
    if info.solver != "pe" or not info.quadrature or "temperature" not in info.fields:
        raise SystemExit("check needs a PE archive on a Gaussian grid")
    if part in ("", "engine"):
        run_engine(info, log)
    if part != "engine":
        check_picker(info, log)
        window.run([info], options, drive=Drive(log, shots, part))
        if part in ("", "window"):
            check_leaving(info, log)
    log("all checks passed")


def run_engine(info, log):
    check_display(info, log)
    arch = GpuArchive(info, log=lambda *_: None)
    eng = Engine(arch)
    check_kernels(eng, log)
    check_ranges(eng, info, log)
    if info.interfaces is not None:
        check_vertical_mean(eng, info, log)
    check_mass(eng, info, log)
    check_band(eng, info, log)
    check_spectra(eng, info, log)
    check_spectral_state(eng, info, log)
    check_cascade(eng, info, log)
    del eng
    arch.free()
    cp.get_default_memory_pool().free_all_blocks()
