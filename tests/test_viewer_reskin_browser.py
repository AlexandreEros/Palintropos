"""Selection-card semantics and disclosure interactions on the production Viewer."""
from tools.browser_cdp import OfflinePage
from test_viewer_explorer_browser import browser, serve, READY, ROOT, click_field  # noqa: F401
from test_viewer_local_browser import until
from test_viewer_explorer_browser import explore


def test_cards_describe_selection_and_disclosures_do_not_evaluate(browser):
    server, thread = serve([ROOT / "runs/hs-T42L20-prod-002"])
    try:
        with OfflinePage(browser, width=1800, height=1200, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map&time=0")
            until(page, READY)
            def brief(name):
                return page.eval(f"viewer.explorer.rows.{name}.brief.textContent")
            domains = [brief("longitude"), brief("latitude")]
            assert "180°W" in domains[0] and "180°E" in domains[0] and "90" in domains[1]
            click_field(page, 20, 120)
            until(page, READY + " && Math.abs(viewer.cursor.lon - 120) < 3")
            assert [brief("longitude"), brief("latitude")] == domains
            page.eval("""window.disclosureRequests=0; const originalFetch=window.fetch;
                window.fetch=(...args)=>{disclosureRequests++; return originalFetch(...args)};""")
            # Open the card by clicking its actual on-screen summary.
            position = page.eval("""(() => {const r=document.querySelector('.coord summary').getBoundingClientRect();
                return {x:r.x+r.width/2,y:r.y+r.height/2};})()""")
            for kind in ("mousePressed", "mouseReleased"):
                page.call("Input.dispatchMouseEvent", type=kind, button="left", clickCount=1, **position)
            assert page.eval("viewer.explorer.rows.longitude.row.open")
            assert page.eval("document.querySelector('[aria-label=\"Longitude role\"]').checkVisibility()")
            page.eval("document.querySelector('.coord summary').focus()")
            page.call("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", text="\r", windowsVirtualKeyCode=13)
            page.call("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter", windowsVirtualKeyCode=13)
            until(page, "!viewer.explorer.rows.longitude.row.open")
            assert page.eval("disclosureRequests") == 0
            assert page.eval("document.querySelector('[aria-label=\"Longitude representation\"] option[value=solar]').disabled")
            assert page.eval("document.querySelector('[aria-label=\"Camera reference\"] option:last-child').disabled")
            # The map becomes a scalar when its spatial axes are fixed and time is reduced.
            page.eval("""(() => {const e=viewer.explorer; e.requested.longitude='fixed'; e.requested.latitude='fixed';
                e.requested.time='reduce'; e.times.first=e.axisValues()[0]; e.times.last=e.axisValues()[1]; e.update();})()""")
            until(page, "viewer.explorer.spec?.kind === 'value' && !viewer.explorer.pending")
            assert page.eval("viewer.explorer.c.plot.hidden")
            assert "120" in brief("longitude")
            assert page.eval("viewer.explorer.rows.time.badge.textContent") == "Reduce · Mean"
            assert "2 saved samples" in page.eval("viewer.explorer.rows.time.caption.textContent")
            assert not page.exceptions, page.exceptions
    finally:
        server.shutdown()
        thread.join()


def test_point_archive_keeps_its_column_without_an_empty_globe_column(browser):
    server, thread = serve([ROOT / "runs/airless-ceres-transient-clean-0409b46"])
    try:
        with OfflinePage(browser, width=1800, height=1200, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url)
            until(page, "document.querySelector('[data-e=png]')?.disabled === false")
            assert page.eval("viewer.explorer.data.axes.y") == "vertical"
            assert page.eval("viewer.panels.length") == 0
            assert " m" in page.eval("viewer.explorer.rows.vertical.brief.textContent")
            assert page.eval("document.querySelector('#explorer').getBoundingClientRect().width > innerWidth * .9")
            page.call("Emulation.setDeviceMetricsOverride", width=390, height=900, deviceScaleFactor=1, mobile=False)
            until(page, "document.documentElement.scrollWidth <= innerWidth")
            assert not page.exceptions, page.exceptions
    finally:
        server.shutdown()
        thread.join()


def test_globe_uses_reduced_field_and_disables_for_a_section(browser):
    server, thread = serve([ROOT / "runs/hs-T42L20-prod-002"])
    try:
        with OfflinePage(browser, width=1800, height=1200, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map")
            until(page, READY)
            assert page.eval("document.querySelector('#run-title').textContent") == "Held–Suarez"
            assert page.eval("viewer.explorer.rows.vertical.badge.hidden")
            assert page.eval("viewer.explorer.rows.time.transport.closest('.coord') === viewer.explorer.rows.time.row")
            assert page.eval("!viewer.panels[0].node.querySelector('[data-id=timeline]')")
            page.eval("viewer.panels[0].controls.winds.checked=true; viewer.panels[0].controls.winds.dispatchEvent(new Event('input'))")
            until(page,"viewer.panels[0].frame?.u && viewer.panels[0].view.scene.options.winds && !viewer.explorer.pending")
            page.eval("void viewer.panels[0].play()")
            page.eval("""(() => {const e=viewer.explorer; e.requested.time='reduce';
                e.times.first=e.axisValues()[0]; e.times.last=e.axisValues()[1]; e.update();})()""")
            until(page, "viewer.panels[0].resultKey === viewer.explorer.loaded && viewer.explorer.data.roles.time === 'reduce'")
            assert page.eval("!viewer.panels[0].playing")
            # The primary globe gets the exact plotted samples (apart from its duplicate seam).
            assert page.eval("""(() => {const d=viewer.explorer.data, f=viewer.panels[0].frame, n=f.lon.length;
                return f.values.every((v,k)=>Math.fround(d.values[Math.floor(k/n)][k%n])===v);})()""")
            assert page.eval("viewer.panels[0].view.scene.options.star === null")
            page.eval("viewer.explorer.requested.longitude='y'; viewer.explorer.requested.latitude='x'; viewer.explorer.update()")
            until(page, "viewer.panels[0].resultKey === viewer.explorer.loaded && viewer.explorer.data.axes.x === 'latitude'")
            assert page.eval("""(() => {const d=viewer.explorer.data, f=viewer.panels[0].frame, n=f.lon.length;
                return f.values.every((v,k)=>Math.fround(d.values[k%n][Math.floor(k/n)])===v);})()""")
            explore(page,"preset","profile")
            until(page,"viewer.explorer.spec?.kind === 'line' && !viewer.explorer.pending")
            assert page.eval("viewer.explorer.spec.coordinate.scale") == "linear"
            assert page.eval("viewer.panels[0].frame === null && viewer.panels[0].controls.surface.hidden")
            assert page.eval("viewer.panels[0].controls.png.disabled")
            assert not page.exceptions, page.exceptions
    finally:
        server.shutdown()
        thread.join()


def test_color_map_si_units_and_signed_scientific_range(browser):
    server, thread = serve([ROOT / "runs/hs-T42L20-prod-002"])
    try:
        with OfflinePage(browser, width=1800, height=1200, loopback_port=server.server_port) as page:
            page.call("Page.navigate",url=server.url + "?preset=map")
            until(page,READY)
            explore(page,"quantity","pressure")
            until(page,"viewer.explorer.data.quantity === 'pressure' && viewer.panels[0].resultKey === viewer.explorer.loaded")
            assert page.eval("viewer.explorer.unit.units") == "kPa"
            assert page.eval("viewer.panels[0].view.scene.options.units") == "kPa"
            page.eval('document.getElementById("link-color").checked = true')
            page.eval('document.getElementById("compare").click()')
            until(page, "viewer.panels[1]?.frame && viewer.panels[1].key === 'pressure'")
            explore(page,"colormap","gray")
            assert page.eval("viewer.panels[1].view.scene.options.colormap === 'gray'")
            assert page.eval("viewer.panels[0].view.scene.scale.lut.every(c=>c[0]===c[1] && c[1]===c[2])")
            explore(page,"range-mode","fixed")
            page.eval("""(() => {const c=viewer.explorer.c; c['range-low'].value='-1.2345'; c['range-high'].value='2.3456';
                c['range-exponent'].value='-12'; c['range-exponent'].dispatchEvent(new Event('change'));})()""")
            assert page.eval("JSON.stringify(viewer.panels[1].view.range) === JSON.stringify(viewer.explorer.layout.range)")
            actual=page.eval("viewer.explorer.fixedRange()")
            assert abs(actual[0] + 1.2345e-12) < 1e-25 and abs(actual[1] - 2.3456e-12) < 1e-25
            assert page.eval("JSON.stringify(viewer.panels[0].view.range) === JSON.stringify(viewer.explorer.layout.range)")
            assert page.eval("""(async()=>{const {magnitude,displayUnit}=await import('./presentation.js');
                return magnitude([0,0])===0 && magnitude([0,1e-5])===-5 && magnitude([-1e-20,1e-18])===-19 &&
                displayUnit('m² s⁻¹',[1e8,1e9]).factor===1e6 &&
                displayUnit('s⁻¹',[-1e-5,1e-5]).units==='10⁻⁶ s⁻¹';})()""")
            assert not page.exceptions,page.exceptions
    finally:
        server.shutdown()
        thread.join()
