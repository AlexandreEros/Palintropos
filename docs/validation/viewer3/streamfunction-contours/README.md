# Explorer streamfunction contours

Both plots were captured from the Explorer’s canvas in local headless Google
Chrome 158.0.8127.38, using the real viewer page and the saved-run selection
API. The adjacent JSON files record the selected field, axes, saved time and
rendered counts.

| Case | Contour interval | Paths | Arrowheads | Evidence |
| --- | --- | --- | --- | --- |
| Williamson 5, day 15, rotational ψ over free-surface height | 2 × 10⁷ m² s⁻¹, automatic | 11 closed | 56 | [Plot](w5-rotational.png) · [Record](w5-rotational.json) |
| Held–Suarez T42L20, day 1200, meridional mass ψ on latitude × σ interfaces | 10¹⁰ kg s⁻¹, manual | 43 closed, 6 open | 151 | [Plot](held-suarez-overturning.png) · [Record](held-suarez-overturning.json) |

The archive checks exercise visibility, interval, density, interval coarsening,
transposed roles and redraws without selection requests. The analytic test uses
two counter-rotating cells reconstructed through the mass-streamfunction
diagnostic. It compares the actual canvas arrowheads against the projected
mass-flux tangent for both axis orders, both vertical display directions and
a change in the sign of ψ. The existing wind tests cover solid-body rotation,
vortices, a saddle, the longitude seam, full-wind streamlines and quiver.

Set `TROPOI_BROWSER` to the local Chrome executable and
`TROPOI_CONTOUR_EVIDENCE` to an output directory, then run
`python -m pytest -q tests/test_viewer_streamfunction_browser.py` from the
repository root. The archive test uses the checked-in Williamson 5 capsule
and the local `runs/hs-T42L20-prod-002` archive.
