"""Selection-card semantics and disclosure interactions on the production Viewer."""
from tools.browser_cdp import OfflinePage
from test_viewer_explorer_browser import browser, serve, READY, ROOT, click_field  # noqa: F401
from test_viewer_local_browser import until


def test_cards_describe_selection_and_disclosures_do_not_evaluate(browser):
    server, thread = serve([ROOT / "runs/hs-T42L20-prod-002"])
    try:
        with OfflinePage(browser, width=1800, height=1200, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map&time=0")
            until(page, READY)
            def brief(name):
                return page.eval(f"viewer.explorer.rows.{name}.brief.textContent")
            domains = [brief("longitude"), brief("latitude")]
            assert "360" in domains[0] and "90" in domains[1]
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
