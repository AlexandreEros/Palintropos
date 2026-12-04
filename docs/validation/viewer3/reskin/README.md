# Viewer aesthetic reskin — 2026-12-04

## Design and scope

Implements the teal/ivory reskin direction agreed in the design discussion. The supplied V2 concept is art direction, not application code. Selection cards describe coordinate operations rather than cursor positions: axis domains, fixed values, reduction domains and saved-time intervals.

The existing JavaScript application, scientific evaluators, selection requests, renderers and data-access contracts remain in use. Changes are confined to the Viewer assets and browser acceptance tests. No framework or dependency was added.

The quantity selector serves as the analytical title. Four expandable cards expose the existing controls. Wind, contour and colour settings sit beneath the plot. The linked globe appears alongside the Explorer at widths of at least 1500 px; comparison globes and narrower layouts use the available full width. Archives without a globe do not reserve a globe column.

Local-solar-time and geodetic representations, and star-relative/inertial cameras, are disabled placeholders labelled “not yet available.” The existing body-fixed camera remains usable. No new coordinate transformation, camera frame, ephemeris, temporal interpolation or surface geometry was implemented.

On-screen provenance is accessible under “Quantity & scientific details.” Scientific interpretation and masking notes remain visible. PNG exports retain their full original provenance headers.

## Verification

Browser suite (Chrome through the repository's network-isolated CDP harness):

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_viewer_local_browser.py tests/test_viewer_explorer_browser.py tests/test_viewer_links_browser.py tests/test_viewer_wind_browser.py tests/test_viewer_streamfunction_browser.py tests/test_viewer_reskin_browser.py -k 'not airless_archive_in_the_same_application' -q -p no:cacheprovider
```

The suite completed with **20 passed, 1 deselected**. After the final layout polish, the two reskin checks and the existing narrow-width overflow check completed with **3 passed**. The existing-Ceres check was added after the large suite had started, for 21 distinct browser checks passing across these runs.

The new card check uses real mouse and keyboard events. It checks disclosure access without requests, domain summaries independent of the cursor, disabled placeholders, and the map-to-scalar transition. A second check opens an existing Ceres column archive and checks the absence of a phantom globe column and horizontal overflow.

The excluded generated-airless test fails while creating its simulation fixture: `tropoi.temporal._substrate_native` is unavailable in this Windows checkout. Its generated global airless case was not verified. An existing Ceres point-column archive was used for the airless visual check instead.

JavaScript syntax and `git diff --check` were checked. No numerical implementation changed; the historical 924-case gate was not rerun.

## Visual inspection

Real archives were rendered at 1800, 1280 and 390 px. These are headless Chrome screenshots, not mockups. No JavaScript exceptions or horizontal document overflow were observed in those captures.

Held–Suarez `hs-T42L20-prod-002`, saved state 120/120, elapsed day 1200; temperature on native level 20/20:

![Atmospheric archive, wide layout](atmosphere-wide.png)

![Atmospheric archive, narrow layout](atmosphere-narrow.png)

Ceres `airless-ceres-transient-clean-0409b46`, first saved profile. This is a point-column archive, not a global field or a climate-validation result:

![Airless column archive](airless-wide.png)
