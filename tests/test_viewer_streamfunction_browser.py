"""Directional ψ contours through the Explorer's real Chrome renderer."""
import base64
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools.browser_cdp import OfflinePage
from tropoi.representation.diagnostics.pe_structure import mass_streamfunction
from test_viewer_explorer_browser import EXPLORED, explore, serve
from test_viewer_local_browser import until
from test_viewer_wind_browser import browser, W5
from test_viewer_wind_layer import HS


# Read the triangle paths that drawField actually fills, excluding the legend.
# Compare their screen tangents to the projected analytic mass-flux direction.
SECTION = """(async () => {
  const {drawField, streamfunctionContours} = await import('./explorer.js');
  const {lat, sigma, values} = FIELD;
  const geometry = {x: 'latitude', y: 'vertical', high_side: 'left', units: 'kg s⁻¹',
                    description: 'meridional overturning'};
  const axis = (coordinate, values, downward = false) => ({coordinate, values, downward, label: coordinate});
  const transpose = a => a[0].map((_, i) => a.map(row => row[i]));
  const draw = (swapped, reverseY, downward, sign) => {
    const phi = axis('latitude', [...lat].reverse());
    const depth = axis('vertical', reverseY ? [...sigma].reverse() : sigma, downward);
    let data = values.map(row => [...row].reverse().map(v => sign * v));
    if (reverseY) data.reverse();
    const plot = {x: swapped ? depth : phi, y: swapped ? phi : depth, values: swapped ? transpose(data) : data,
                  contours: {geometry, settings: {interval: 1e10, density: 1}},
                  title: ['Analytic section'], label: 'ψ', diverging: true};
    const canvas = document.createElement('canvas'), ctx = canvas.getContext('2d');
    const filled = [];
    let path;
    for (const [method, capture] of [
      ['beginPath', () => { path = []; }], ['moveTo', (...point) => path.push(point)],
      ['lineTo', (...point) => path.push(point)], ['fill', () => {
        if (path.length === 3) filled.push(path);
      }],
    ]) {
      const original = ctx[method].bind(ctx);
      ctx[method] = (...args) => { capture(...args); return original(...args); };
    }
    const layout = drawField(canvas, plot, 1120, 1);
    const {box, X, Y, contours} = layout;
    const heads = filled.filter(([[x, y]]) => x > box.x && x < box.x + box.w && y > box.y && y < box.y + box.h);
    const xp = X(1) - X(0), yp = Y(1) - Y(0);
    let minDot = 1, north = 0, south = 0;
    for (const [tip, a, b] of heads) {
      const dx = tip[0] - (a[0] + b[0]) / 2, dy = tip[1] - (a[1] + b[1]) / 2;
      const x = (tip[0] - 0.35 * dx - X(0)) / xp, y = (tip[1] - 0.35 * dy - Y(0)) / yp;
      const [phi, sigma] = swapped ? [y, x] : [x, y];
      if (phi > 0) north++; else south++;
      const p = Math.PI * (phi + 80) / 80, s = Math.PI * sigma;
      const v = sign * Math.PI * Math.sin(p) * Math.cos(s);
      const down = -sign * Math.PI / 80 * Math.cos(p) * Math.sin(s);
      const [u, w] = swapped ? [down * xp, v * yp] : [v * xp, down * yp];
      minDot = Math.min(minDot, (dx * u + dy * w) / (Math.hypot(dx, dy) * Math.hypot(u, w)));
    }
    return {...contours, heads: heads.length, minDot, north, south};
  };

  // One non-periodic zero contour terminates at the top and bottom. Empty and
  // fully masked fields also exercise the interval/range handling.
  const x = axis('latitude', [-40, 40]), y = axis('vertical', [0, 0.5, 1], true);
  const trace = values => streamfunctionContours({x, y}, values, geometry, 1);
  return {draws: [draw(false, false, true, 1), draw(false, true, false, -1), draw(true, true, true, 1)],
    open: trace([[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]]).sets[0].lines,
    empty: trace([[0, 0], [0, 0], [0, 0]]).sets,
    masked: trace([[null, null], [null, null], [null, null]]).sets};
})()"""


def test_overturning_arrowheads_follow_projected_mass_flux(browser):
    # Prescribe finite-volume layer transports from exact interface increments
    # of two counter-rotating cells. The diagnostic itself constructs ψ.
    lat = np.linspace(-80, 80, 81)
    sigma = np.linspace(0, 1, 36) ** 1.3
    radius, gravity = 6.371e6, 9.81
    expected = 5.5e10 * np.sin(np.pi * (lat + 80) / 80)[None, :] * np.sin(np.pi * sigma)[:, None]
    ps_v = (np.diff(expected, axis=0) / np.diff(sigma)[:, None] * gravity
            / (2 * np.pi * radius * np.cos(np.radians(lat))[None, :]))
    psi = mass_streamfunction(ps_v, sigma, lat, radius, gravity)
    np.testing.assert_allclose(psi, expected, rtol=0, atol=3e-5)
    field = dict(lat=lat.tolist(), sigma=sigma.tolist(), values=psi.tolist())

    server, thread = serve([W5])
    try:
        with OfflinePage(browser, width=1240, height=1100, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map")
            until(page, EXPLORED)
            result = page.eval(SECTION.replace("FIELD", json.dumps(field)))
            assert not page.exceptions, page.exceptions
    finally:
        server.shutdown()
        thread.join()

    assert result["empty"] == result["masked"] == []
    assert result["open"] == [dict(closed=False, points=[[1, 0], [0.5, 0], [0, 0]])]
    for case in result["draws"]:
        assert case["lines"] >= 10 and case["closed"] >= 10
        assert case["heads"] == case["arrows"] > 20
        assert case["north"] and case["south"]
        assert case["minDot"] > 0.9
        assert case["quiver"] == 0


def _capture(page, name, layout):
    """Optional Chrome evidence from the same verified page and plot canvas."""
    if not (directory := os.environ.get("TROPOI_CONTOUR_EVIDENCE")):
        return
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    image = page.eval("viewer.explorer.c.plot.toDataURL('image/png')")
    (out / f"{name}.png").write_bytes(base64.b64decode(image.split(",", 1)[1]))
    record = page.eval("""(() => {
      const e = viewer.explorer;
      return {quantity: e.data.quantity, title: e.spec.title, axes: e.data.axes,
              coordinates: e.data.coordinates, drawn: e.layout.LAYOUT};
    })()""".replace("LAYOUT", layout))
    record["browser"] = page.call("Browser.getVersion")["product"]
    (out / f"{name}.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def test_archive_contour_controls_and_wind_regression(browser):
    server, thread = serve([W5, HS])
    try:
        with OfflinePage(browser, width=1240, height=1600, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map&time=3")
            until(page, EXPLORED)
            explore(page, "quantity", "free_surface_height")
            until(page, "viewer.explorer.data?.quantity === 'free_surface_height' && " + EXPLORED)
            explore(page, "wind-lines", "auto")
            until(page, "viewer.explorer.layout?.winds?.arrows > 0 && " + EXPLORED)
            wind = page.eval("viewer.explorer.layout.winds")
            assert wind["interval"] == 2e7 and wind["lines"] == wind["closed"] == 11
            _capture(page, "w5-rotational", "winds")

            page.call("Page.navigate", url=server.url.replace("/0/", "/1/") + "?preset=zonal_mean&time=119")
            until(page, EXPLORED)
            explore(page, "quantity", "mass_streamfunction")
            until(page, "viewer.explorer.data?.quantity === 'mass_streamfunction' && " + EXPLORED)
            assert page.eval("viewer.explorer.layout.contours") is None
            assert page.eval("viewer.explorer.c['contours-units'].textContent") == "kg s⁻¹"
            assert page.eval("viewer.explorer.c['wind-fieldset'].hidden")
            requests = len(page.requests)
            page.eval("window.original = viewer.explorer.data; viewer.explorer.c['contours-enabled'].click()")
            assert page.eval("viewer.explorer.layout.contours.arrows") > 0
            assert page.eval("viewer.explorer.data === window.original && !viewer.explorer.data.companions?.wind_u")
            automatic = page.eval("viewer.explorer.layout.contours.interval")
            explore(page, "contours-density", 3)
            assert page.eval("viewer.explorer.layout.contours.interval") < automatic
            explore(page, "contours-interval", 1e10)
            assert page.eval("viewer.explorer.layout.contours.interval") == 1e10
            explore(page, "contours-interval", 1)
            assert page.eval("viewer.explorer.layout.contours.requested") == 1
            assert page.eval("viewer.explorer.layout.contours.interval") > 1
            assert page.eval("viewer.explorer.data === window.original")
            explore(page, "contours-interval", 1e10)
            _capture(page, "held-suarez-overturning", "contours")
            page.eval("viewer.explorer.c['contours-enabled'].click()")
            assert page.eval("viewer.explorer.layout.contours") is None
            assert not any("/select" in url for url in page.requests[requests:])

            page.eval("""(() => {
              const e = viewer.explorer;
              e.c['contours-enabled'].click();
              for (const [name, axis] of [['latitude', 'y'], ['vertical', 'x']]) {
                const role = e.rows[name].role;
                role.value = axis;
                role.dispatchEvent(new Event('change'));
              }
            })()""")
            until(page, "viewer.explorer.data?.axes?.x === 'vertical' && " + EXPLORED)
            assert page.eval("viewer.explorer.layout.contours.arrows") > 0
            assert not page.exceptions, page.exceptions
    finally:
        server.shutdown()
        thread.join()
