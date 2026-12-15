"""Selections that once drew or returned the wrong thing at an edge of their data.

Dry shallow-water cells, a state saved without its slab, and vertical-on-X
results (the zero face of a logarithmic axis; the skin strip of a substrate).
"""
import json

import numpy as np
import pytest

from tools.browser_cdp import OfflinePage
from tropoi.representation.diagnostics.pe_surfaces import SurfaceUnavailableError
from tropoi.representation.visual import viewer_atmosphere
from tropoi.representation.visual.selection import evaluate, parse_selection
from tropoi.representation.visual.viewer_fields import FrameProvider, _cone_coefficients
from tropoi.representation.visual.viewer_server import ViewerSession, provider_for
from test_viewer_explorer_browser import A, EXPLORED, browser, serve  # noqa: F401  (fixture)
from test_viewer_fields import MARS, W5
from test_viewer_local_browser import until

fixed = lambda v: dict(role="fixed", value=v)           # noqa: E731


def test_unavailable_surface_sample_preserves_other_times(monkeypatch):
    session = ViewerSession([MARS])
    manifest = session.manifests[0]
    provider = provider_for(session.roots[0], manifest)
    selection = dict(quantity="temperature", longitude=fixed(30), latitude=fixed(10),
                     vertical=dict(role="fixed", representation="pressure", value=500))
    real_surface = viewer_atmosphere.pressure_surface

    def evaluate_range(time):
        calls = iter(range(2))

        def surface(*args, **kwargs):
            if next(calls) == 0:
                raise SurfaceUnavailableError("no valid node")
            return real_surface(*args, **kwargs)

        monkeypatch.setattr(viewer_atmosphere, "pressure_surface", surface)
        return run(provider, manifest, **selection, time=dict(role=time, first=0, last=1))["values"]

    valid = run(provider, manifest, **selection, time=dict(role="fixed", index=1))["values"]
    assert valid is not None
    assert evaluate_range("x") == [None, pytest.approx(valid)]
    assert evaluate_range("reduce") is None

    def invalid_geometry(*args, **kwargs):
        raise ValueError("invalid column geometry")

    monkeypatch.setattr(viewer_atmosphere, "pressure_surface", invalid_geometry)
    with pytest.raises(ValueError, match="invalid column geometry"):
        run(provider, manifest, **selection, time=dict(role="fixed", index=0))


def test_unavailable_surface_masks_wind_companions(monkeypatch):
    session = ViewerSession([MARS])
    manifest = session.manifests[0]
    provider = provider_for(session.roots[0], manifest)

    def unavailable(*args, **kwargs):
        raise SurfaceUnavailableError("no valid node")

    monkeypatch.setattr(viewer_atmosphere, "pressure_surface", unavailable)
    result = run(provider, manifest, quantity="temperature", longitude=dict(role="x"),
                 latitude=dict(role="y"), vertical=dict(role="fixed", representation="pressure", value=500),
                 time=dict(role="fixed", index=0), options=dict(wind=True))
    shape = (len(result["y"]["values"]), len(result["x"]["values"]))
    for values in [result["values"], *(result["companions"][key]["values"] for key in ("wind_u", "wind_v"))]:
        masked = np.asarray(values, dtype=float)
        assert masked.shape == shape
        assert np.isnan(masked).all()


def run(provider, manifest, **sel):
    return evaluate(provider, parse_selection(manifest, json.dumps(sel)))


@pytest.fixture
def lake(tmp_path):
    """State 0: a level lake at 500 m, the W5 mountain standing out of it, dry. State 1: wet everywhere."""
    m = ViewerSession([W5]).manifests[0]
    p = m["physics"]
    g, coeff = p["gravity"], _cone_coefficients(p, m["geometry"], 63)
    state = np.zeros((2, 3, 64, 64), complex)
    state[:, 0, 1, 0] = 1e-5
    state[:, 2] = -g * coeff
    state[0, 2, 0, 0] += (500 - p["mean_depth_m"]) * g * np.sqrt(4 * np.pi)
    state[1, 2, 0, 0] += 10000 * g * np.sqrt(4 * np.pi)
    np.save(tmp_path / m["resources"]["state"]["path"], state)
    return FrameProvider(tmp_path, m), m


@pytest.mark.parametrize("key", ["zeta", "delta", "phi", "layer_depth", "free_surface_height",
                                 "free_surface_geopotential", "terrain", "u", "v", "wind_speed"])
def test_dry_shallow_water_cells_are_masked_like_the_globe(lake, key):
    provider, manifest = lake
    if key not in manifest["fields"]:
        pytest.skip(f"{key} is not in the catalogue")
    d = run(provider, manifest, quantity=key, longitude=dict(role="x"), latitude=dict(role="y"),
            vertical=dict(role="none"), time=dict(role="fixed", index=0))
    values = np.array(d["values"], dtype=float)
    mask = provider.slice(0, key)["mask"] != 0
    # Align the globe's east-positive nodes with the Explorer's signed,
    # closed longitude axis before comparing the physical cells.
    lon = np.asarray(d["x"]["values"]) % 360
    columns = np.searchsorted(provider.lon, lon)
    np.testing.assert_array_equal(provider.lon[columns], lon)
    mask = mask[:, columns]
    if d["y"]["values"][0] != provider.lat[0]:
        mask = mask[::-1]
    assert mask.any() and not mask.all()
    np.testing.assert_array_equal(np.isnan(values), mask)


def test_a_dry_sample_masks_the_time_mean(lake):
    provider, manifest = lake
    base = dict(quantity="layer_depth", longitude=dict(role="x"), latitude=dict(role="y"), vertical=dict(role="none"))

    def masked(**time):
        return np.isnan(np.array(run(provider, manifest, **base, time=time)["values"], dtype=float))

    dry, wet = masked(role="fixed", index=0), masked(role="fixed", index=1)
    assert dry.any() and not wet.any()
    np.testing.assert_array_equal(masked(role="reduce", first=0, last=1), dry)


@pytest.mark.parametrize("time", [dict(role="fixed", index=1), dict(role="reduce", first=0, last=2)])
def test_a_state_without_its_slab_keeps_the_profile(time):
    """The marker is omitted with its reason; the atmospheric profile is unchanged."""
    if not A.is_dir():
        pytest.skip(f"Missing archive: {A}")
    sel = dict(quantity="temperature", longitude=fixed(30.0), latitude=fixed(10.0),
               vertical=dict(role="y", representation="sigma"), time=time)

    def profile(drop):
        session = ViewerSession([A])
        manifest = session.manifests[0]
        if drop:
            manifest["time_axes"]["slab"]["values"].remove(manifest["time_axes"]["snapshots"]["values"][1])
        return run(provider_for(session.roots[0], manifest), manifest, **sel)

    whole, partial = profile(False), profile(True)
    assert [m["kind"] for m in whole["markers"]] == ["level", "surface"]
    assert [m["kind"] for m in partial["markers"]] == ["level"]
    assert partial["values"] == whole["values"]
    assert any("slab" in n and "not shown" in n for n in partial["notes"])
    assert "surface_temperature" not in partial["companions"]


DRAW = """(async () => {
  const {drawField, surfaceValue} = await import('./explorer.js');
  const canvas = document.createElement('canvas');
  const axis = o => ({label: o.coordinate, units: '', scale: 'linear', ...o});
  const at = (x, y) => [...canvas.getContext('2d').getImageData(Math.round(x), Math.round(y), 1, 1).data].slice(0, 3);
  %s
})()"""


def draw(browser, body):  # noqa: F811
    server, thread = serve([W5])
    try:
        with OfflinePage(browser, width=1200, height=1400, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map")
            until(page, EXPLORED)
            return page.eval(DRAW % body)
    finally:
        server.shutdown()
        thread.join()


def test_logarithmic_zero_face_on_x_has_finite_cells(browser):  # noqa: F811
    r = draw(browser, """
  const L = drawField(canvas, {title: ['t'], label: 'l', diverging: false, values: [[1, 2, 3], [4, 5, 6]],
    x: axis({coordinate: 'vertical', scale: 'log', values: [0.1, 0.3, 0.8], edges: [0, 0.2, 0.5, 1]}),
    y: axis({coordinate: 'latitude', values: [-30, 30]})}, 600, 1);
  return {x: L.xe, span: [L.x0, L.x1], pixels: L.xe.map(v => L.X(v))};""")
    assert all(v is not None for v in r["x"] + r["span"] + r["pixels"]), r
    assert r["pixels"] == sorted(r["pixels"]) and r["pixels"][-1] > r["pixels"][0], r
    assert r["x"][0] == pytest.approx(2 * np.log10(0.1) - np.log10(0.2))


@pytest.mark.parametrize("representation,sign,side", [("depth", 1, "left"), ("height_above_surface", -1, "right")])
def test_skin_strip_follows_the_rows_when_vertical_is_on_x(browser, representation, sign, side):  # noqa: F811
    """Two rows, three depths: the strip has one cell per row, beside depth 0."""
    r = draw(browser, f"""
  const L = drawField(canvas, {{title: ['t'], label: 'l', diverging: false, values: [[0, 0, 0], [0, 0, 0]],
    surface: [0, 100], x: axis({{coordinate: 'vertical', representation: '{representation}',
      values: [0.5, 1.5, 2.5].map(v => {sign} * v), edges: [0, 1, 2, 3].map(v => {sign} * v)}}),
    y: axis({{coordinate: 'latitude', values: [-30, 30]}})}}, 600, 1);
  const x = '{side}' === 'left' ? L.box.x - 8 : L.box.x + L.box.w + 8;
  const middle = k => (L.Y(L.ye[k]) + L.Y(L.ye[k + 1])) / 2 + 7;
  return {{rows: [0, 1].map(k => at(x, middle(k))), cell: at(L.box.x + L.box.w / 2 + 5, middle(0))}};""")
    assert r["rows"][0] == r["cell"], r                   # row 0: skin 0, the value of the cells
    assert r["rows"][1] != r["cell"] and r["rows"][1] not in ([0, 0, 0], [255, 255, 255]), r


def test_surface_values_index_rows_when_vertical_is_on_x(browser):  # noqa: F811
    """The skin and one-dimensional companions belong to the non-vertical coordinate under the pointer."""
    r = draw(browser, """
  return [surfaceValue({axes: {x: 'vertical', y: 'latitude'}}, [10, 20], {row: 1, column: 2}),
          surfaceValue({axes: {x: 'latitude', y: 'vertical'}}, [10, 20, 30], {row: 0, column: 2})];""")
    assert r == [20, 30]


def test_the_wind_layer_is_masked_where_the_shallow_water_layer_is_dry(lake):
    provider, manifest = lake
    d = run(provider, manifest, quantity="layer_depth", longitude=dict(role="x"), latitude=dict(role="y"),
            vertical=dict(role="none"), time=dict(role="fixed", index=0), options=dict(wind=True))
    dry = np.isnan(np.array(d["values"], dtype=float))
    assert dry.any()
    for name in ("wind_u", "wind_v"):
        np.testing.assert_array_equal(np.isnan(np.array(d["companions"][name]["values"], dtype=float)), dry)


def test_the_streamfunction_is_masked_where_the_shallow_water_layer_is_dry(lake):
    """ψ is global; its contours are drawn only where the wind is, and the energy split says what it covers."""
    provider, manifest = lake
    base = dict(quantity="layer_depth", longitude=dict(role="x"), latitude=dict(role="y"),
                vertical=dict(role="none"), options=dict(wind=True))
    d = run(provider, manifest, **base, time=dict(role="fixed", index=0))
    dry = np.isnan(np.array(d["values"], dtype=float))
    assert dry.any()
    np.testing.assert_array_equal(np.isnan(np.array(d["companions"]["psi"]["values"], dtype=float)), dry)
    assert "masked" in d["wind"]["kinetic_energy"]["coverage"]
    wet = run(provider, manifest, **base, time=dict(role="fixed", index=1))
    assert np.isfinite(np.array(wet["companions"]["psi"]["values"], dtype=float)).all()
    assert "coverage" not in wet["wind"]["kinetic_energy"]
