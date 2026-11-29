"""Links between the Explorer, the globes and the archive picker: what each carries to the other."""
from tools.browser_cdp import OfflinePage
from test_viewer_explorer_browser import A, B30, EXPLORED, READY, browser, serve  # noqa: F401  (fixture)
from test_viewer_local_browser import until


def test_saved_times_are_carried_across_archives_in_seconds(browser):  # noqa: F811
    server, thread = serve([A, B30])
    try:
        with OfflinePage(browser, width=1400, height=1800, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map")
            until(page, READY)
            page.eval("(() => {const e = viewer.explorer, t = e.axisValues(); "
                      "e.times = {index: t[7], first: t[3], last: t[11]}; e.update();})()")
            seconds = page.eval("viewer.explorer.times")
            page.eval('(() => {const el=document.getElementById("runs"); el.selectedIndex=1;'
                      'el.dispatchEvent(new Event("change"));})()')
            until(page, 'location.pathname.endsWith("/1/") && ' + READY)
            assert page.eval("viewer.explorer.times") == seconds
            assert page.eval("(() => {const e = viewer.explorer, t = e.axisValues(), r = e.rows.time;"
                             "return ['index', 'first', 'last'].every(k => t[Number(r[k].value)] === e.times[k]);})()")
    finally:
        server.shutdown()
        thread.join()


def test_link_level_from_the_comparison_globe_moves_the_explorer(browser):  # noqa: F811
    server, thread = serve([A])
    try:
        with OfflinePage(browser, width=1400, height=1800, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map")
            until(page, READY)
            page.eval('document.getElementById("compare").click()')
            until(page, "viewer.panels.length === 2 && viewer.panels.every(p => p.frame)")
            change = """(() => {const c = viewer.panels[1].controls; c.coordinate.value = '%s';
                c.coordinate.dispatchEvent(new Event('change', {bubbles: true}));
                c['%s'].value = '%s'; c['%s'].dispatchEvent(new Event('change', {bubbles: true}));})()"""
            before = page.eval("viewer.explorer.vfixed.level")
            page.eval(change % ("native", "level", "5", "level"))                   # unlinked: the Explorer stays
            until(page, "viewer.panels[1].frame")
            assert page.eval("viewer.explorer.vfixed.level") == before != 5
            page.eval('document.getElementById("link-level").checked = true')
            page.eval(change % ("native", "level", "6", "level"))
            until(page, "viewer.explorer.vfixed.level === 6 && viewer.panels[0].controls.level.value === '6' && "
                        "viewer.panels.every(p => p.frame) && " + EXPLORED)
            page.eval(change % ("pressure", "value", "50000", "value"))
            until(page, "viewer.explorer.vfixed.representation === 'pressure' && "
                        "viewer.panels[0].controls.value.value === '50000' && "
                        "viewer.panels.every(p => p.frame) && " + EXPLORED)
    finally:
        server.shutdown()
        thread.join()


def test_globe_time_is_resolved_on_its_surfaces_own_axis(browser):  # noqa: F811
    """A surface saved on another cadence than the selection (an airless skin), made here by editing the manifest."""
    server, thread = serve([A])
    try:
        with OfflinePage(browser, width=1400, height=1800, loopback_port=server.server_port) as page:
            page.call("Page.navigate", url=server.url + "?preset=map")
            until(page, READY)
            r = page.eval("""(() => {
                const e = viewer.explorer, m = e.links.manifest, t = e.axisValues(), d = t[1] - t[0];
                m.time_axes.fine = {label: 'fine', values: Array.from({length: 2 * t.length}, (_, i) => t[0] + i * d / 2)};
                e.requested = {longitude: 'x', latitude: 'fixed', vertical: 'y', time: 'fixed'};
                e.quantity.vertical.levels.forEach(l => { l.time_axis = 'fine'; });
                e.vfixed.representation = 'native'; e.update = () => {};
                const got = () => [e.globeSelection().selection.time.index, e.timeAxis(), e.globeAxis()];
                e.times.index = t[3]; const same = got();
                const out = {same, steps: []};
                for (let i = 4; i < 8; i++) { e.setTime(m.time_axes.fine.values[i]); out.steps.push(got()[0]); }
                return out;})()""")
            assert r["same"][0] == 6 and r["same"][2] == "fine" and r["same"][1] != "fine"
            assert r["steps"] == [4, 5, 6, 7]                  # every fine sample is reachable: playback advances
    finally:
        server.shutdown()
        thread.join()
