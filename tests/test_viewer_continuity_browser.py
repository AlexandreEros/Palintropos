"""Exercise continuity quantities in the real Explorer and local Chrome."""
import base64
import json
import os
from pathlib import Path

from test_viewer_continuity import capsule
from test_viewer_explorer_browser import EXPLORED, READY, browser, explore, explorer_level, serve
from test_viewer_local_browser import until

from tools.browser_cdp import OfflinePage


def _choose(page, label, value):
    page.eval(f"""(() => {{
      const el = document.querySelector('[aria-label="{label}"]');
      el.value = {json.dumps(str(value))};
      el.dispatchEvent(new Event("change", {{bubbles: true}}));
    }})()""")


def _capture(page, key, archive, records):
    if not (target := os.environ.get("TROPOI_CONTINUITY_EVIDENCE")):
        return
    directory = Path(target)
    directory.mkdir(parents=True, exist_ok=True)
    image = page.eval("viewer.explorer.c.plot.toDataURL('image/png')")
    (directory / (key + ".png")).write_bytes(base64.b64decode(image.split(",", 1)[1]))
    records[key] = page.eval("""(() => {
      const {data, spec} = viewer.explorer;
      return {quantity: data.quantity, axes: data.axes, coordinates: data.coordinates,
        description: data.description, units: data.presentation.units,
        vertical: data.x?.coordinate === 'vertical' ? data.x : data.y?.coordinate === 'vertical' ? data.y : null,
        title: spec.title};
    })()""")
    report = dict(archive=archive.name, browser=page.call("Browser.getVersion")["product"], cases=records)
    (directory / "cases.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")


def test_continuity_quantities_in_chrome(browser, capsule):
    archive = Path(os.environ.get("TROPOI_CONTINUITY_ARCHIVE", str(capsule))).resolve()
    server, thread = serve([archive])
    records = {}
    try:
        with OfflinePage(browser, width=1340, height=1350, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map&time=2")
            until(page, READY)
            explore(page, "quantity", "mass_flux_divergence")
            explorer_level(page, 1)
            until(page, "viewer.explorer.data?.quantity === 'mass_flux_divergence' && "
                        "viewer.explorer.data?.coordinates.vertical.value === 1 && " + READY)
            assert page.eval("viewer.explorer.spec.diverging")
            _capture(page, "01-mass-flux-divergence-map", archive, records)

            explore(page, "quantity", "surface_pressure_tendency")
            until(page, "viewer.explorer.data?.quantity === 'surface_pressure_tendency' && " + READY)
            assert page.eval("viewer.explorer.data.coordinates.vertical.role") == "none"
            assert page.eval("viewer.explorer.data.values.flat().some(x => x > 0)")
            assert page.eval("viewer.explorer.data.values.flat().some(x => x < 0)")
            _capture(page, "02-surface-pressure-tendency-map", archive, records)

            explore(page, "quantity", "sigma_dot")
            explore(page, "preset", "meridional_section")
            until(page, "viewer.explorer.data?.quantity === 'sigma_dot' && "
                        "viewer.explorer.data?.axes?.y === 'vertical' && " + EXPLORED)
            assert page.eval("viewer.explorer.data.y.values.at(0)") == 0
            assert page.eval("viewer.explorer.data.y.values.at(-1)") == 1
            assert page.eval("viewer.explorer.data.y.downward")
            assert page.eval("viewer.explorer.data.values.at(0).every(x => x === 0)")
            assert page.eval("viewer.explorer.data.values.at(-1).every(x => x === 0)")
            _capture(page, "03-sigma-velocity-section", archive, records)

            explore(page, "quantity", "cumulative_mass_flux_divergence")
            explore(page, "preset", "time_section")
            _choose(page, "Last saved time", 2)
            _choose(page, "First saved time", 0)
            until(page, "viewer.explorer.data?.quantity === 'cumulative_mass_flux_divergence' && "
                        "viewer.explorer.data?.axes?.x === 'time' && "
                        "viewer.explorer.data?.x?.values.length === 3 && " + EXPLORED)
            assert page.eval("viewer.explorer.data.values.at(0).every(x => x === 0)")
            assert page.eval("viewer.explorer.data.values.at(-1).some(x => x !== 0)")
            _capture(page, "04-cumulative-divergence-time-section", archive, records)

            explore(page, "quantity", "sigma_dot")
            explore(page, "preset", "map")
            _choose(page, "Vertical representation", "sigma")
            page.eval("""(() => {
              const input = viewer.explorer.rows.vertical.value;
              input.value = '0';
              input.dispatchEvent(new Event('change', {bubbles: true}));
            })()""")
            until(page, "viewer.explorer.data?.quantity === 'sigma_dot' && "
                        "viewer.explorer.data?.coordinates.vertical.representation === 'sigma' && "
                        "viewer.explorer.data?.coordinates.vertical.value === 0 && " + READY)
            assert page.eval("viewer.explorer.data.values.flat().every(x => x === 0)")
            assert not page.exceptions, page.exceptions
    finally:
        server.shutdown()
        thread.join()
