# Viewer aesthetic reskin — 2026-12-04

## Refinement from browser comments

The masthead now says **Palintropos Viewer v0.3.1**. This labels the Viewer UI; it does not change the package version or create a release/tag. The Held–Suarez archive's `palintropos.held_suarez.config/1` identity is exposed by its reader as `physics.scenario = held_suarez`; the heading formats that as Held–Suarez, retaining the run identifier in the metadata line.

“View selection” replaces the ambiguous label, and only X/Y roles receive badges. Fixed values remain explicit; reductions state their statistic in the card caption. The default plotted σ scale is linear, with logarithmic scaling still available where all coordinates are positive.

The Colors disclosure offers variable-default, purple–yellow, blue–red, grayscale and blue–green palettes, stored per quantity. Units use a suitable SI prefix on a positive-power numerator unit. Inverse-only units retain their scientific meaning using an explicit power-of-ten multiplier: vorticity is not relabeled as frequency in Hz. Plot axes, selected quantity labels, scalar/hover readouts and exported legends use the display conversion; raw data and requests remain in base units. Data tables and companion-field readouts retain their explicitly labeled base units.

Manual ranges expose one integer exponent and two signed mantissas, initially displayed to five significant digits. The default exponent is the floor of the mean of the endpoints' base-10 absolute-value logarithms. Zero endpoints are excluded from that calculation; an all-zero range uses exponent zero. Manual limits remain stored as base-unit values. This handles signed ranges without requiring a positive geometric mean.

The **primary globe** now projects the analytical result itself, including time means/extrema and swapped longitude/latitude axes. It shares the plot's palette and range. Existing evaluators provide the selected height geometry; when no compatible geometry exists it explicitly uses a reference sphere. Profiles, sections, scalar results and non-geographic quantities disable the globe and export rather than substituting another field. Temporal controls reside in the Time card, where they operate the same selection. Comparison B remains an explicitly independent comparison selection.

Vertical exaggeration is a slider with an atmospheric default of 100× (150× for shallow-water surfaces). Its upper bound is capped when necessary to preserve positive radii over negative terrain.

The browser tests now assert the stricter globe contract rather than the former instantaneous fallback. New checks compare the globe's samples with the flat plot's reduced and transposed arrays, test palette/unit agreement and signed scientific ranges, and verify the linear σ default.

![Scientific range controls on saved Held–Suarez vorticity](color-controls.png)

## Design and scope

Implements the teal/ivory reskin direction agreed in the design discussion. The supplied V2 concept is art direction, not application code. Selection cards describe coordinate operations rather than cursor positions: axis domains, fixed values, reduction domains and saved-time intervals.

The existing JavaScript application, scientific evaluators, selection requests, renderers and data-access contracts remain in use. Changes are confined to the Viewer assets and browser acceptance tests. No framework or dependency was added.

The quantity selector serves as the analytical title. Four expandable cards expose the existing controls. Wind, contour and colour settings sit beneath the plot. The linked globe appears alongside the Explorer at widths of at least 1500 px; comparison globes and narrower layouts use the available full width. Archives without a globe do not reserve a globe column.

Local-solar-time and geodetic representations, and star-relative/inertial cameras, are disabled placeholders labelled “not yet available.” The existing body-fixed camera remains usable. No new coordinate transformation, camera frame, ephemeris, temporal interpolation or surface geometry was implemented.

On-screen provenance is accessible under “Quantity & scientific details.” Scientific interpretation and masking notes remain visible. PNG exports retain their full original provenance headers.

## Verification

After the browser-comment refinements, the complete suite below completed with **23 passed, 1 deselected**. The same generated-airless fixture remains excluded for the native-library limitation described below.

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
