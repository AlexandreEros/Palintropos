# Current scope and limitations

Palintropos's v0.3.0 baseline comprises GPU BVE, single-layer SWE and a dry
hydrostatic PE core, including completed Held–Suarez validation. The
[validation overview](VALIDATION.md) identifies tested configurations and
accepted results. It does not establish a general planetary climate model.

Since that baseline, radiative and boundary-layer physics, a conduction-only
airless-world branch, native C++ implementations and a new viewer have been
added, most of them opt-in or development work. The
[changelog](../CHANGELOG.md) labels the maturity of each; the rows below state
what remains unestablished.

| Area | Present limitation | Supporting reference |
| --- | --- | --- |
| Physics | No moisture, clouds or aerosols. Gray two-stream radiation, dry convective adjustment and a slab surface are coupled to the PE core; the supported regime is gray radiation at T21 with the two shipped presets' numerics. Correlated-k optics exist only in development presets (THAI, `dev-thai-*`), using SOCRATES tables imported locally and not shipped; no THAI comparison passes, and Ben 2's upper-level wind decoherence and Δt = 1200 s instability are open. Boundary-layer diffusion with surface stress (FHZ06) is opt-in, used only by the THAI and flat-Mars development presets, and a Monin–Obukhov surface layer only by `dev-mars-gray-flat-bl-most`; the surface and diffusion solves are not jointly implicit. The Mars presets do not reproduce Isca M-I. Constant c_p and gravity, shallow-atmosphere equations. No published radiative–dynamical benchmark has been reproduced in 3-D. The sky page is a visual prototype, not validated sky colour | [Radiation status](radiation/README.md), [opacity](radiation/OPACITY.md), [Mars M-I plan](radiation/MARS_MI_PLAN.md), [issue #47](https://github.com/AlexandreEros/Palintropos/issues/47), [sky view](SKY_VIEW.md) |
| Energy | Drag and del^8 hyperdiffusion remove energy without returning heat unless `frictional_heating` is on (measured: 5 W m^-2 in the unheated 300-day dry gray Earth run; up to 89 % of the kinetic energy per day for a 100-bar Jupiter column at T9). The radiative presets turn it on; a hand-built `RadiativeConfig` does not. The time-stepping residual is not returned. At T9 it is the RAW filter's alpha = 0.53 damping plus a one-time loss while an unbalanced seed adjusts; in the heated T21 Earth run it is below 1e-4 of the radiative throughput | [Measurements](radiation/README.md#6-energy-coupling-closure-and-the-hyperdiffusion-finding) |
| Terrain | Fixed band-limited bottom topography; imported data and analytic/function terrain are supported. Isothermal rest and the Mars worked experiment do not validate arbitrary terrain flows or climates | [Terrain guide](../src/tropoi/spatial/terrain/IMPORT.md), [Mars evidence](validation/mars_evolving_2026-10-27/README.md) |
| Quadrature | Geodesic Voronoi quadrature is approximate and orientation-dependent. Fine products reduce error but do not give exact dealiasing. The geodesic grid is deprecated and is never a default; it must be requested explicitly | [RH4 measurements](VALIDATION.md#rh4-benchmark), [factorized experiment](validation/r3_characterization.md) |
| Spectral bands | Default BVE/SWE and legacy PE store beyond the nonlinear tendency cut; general Galerkin conservation is not guaranteed. HS production retains T42 with a derivative buffer; cubic aliasing and non-polynomial forcing remain | [Conventions](../src/tropoi/spatial/CONVENTIONS.md), [PE retained truncation](../src/tropoi/temporal/tendencies/RETAINED_TRUNCATION.md) |
| Timestepping | BVE/SWE recompute CFL ceilings after accepted states; BVE explicit-viscosity stability has no separate controller. `tropoi run pe` is fixed-step and only records Courant number | [Integration](../src/tropoi/temporal/integration.py), [PE runner](../src/tropoi/run/pe/GUIDE.md#timestep-policy), [controller tests](../tests/integration/test_bve_controller.py) |
| PE accuracy | Lorenz vertical computational mode, sigma pressure-gradient error and nonzero ln-p_s mass drift remain. Column energy-exchange identities do not prove global energy conservation; no general joint spatial/vertical convergence claim | [PE assumptions](../src/tropoi/temporal/tendencies/PRIMITIVE_EQUATIONS.md#12-validation-boundaries-and-remaining-numerical-limitations), [run 002](held_suarez/STATUS.md#production-run-002--hs-t42l20-prod-002-verdicts-as-reported-never-edited) |
| HS scheme | Lagged damping has a measured mass leak (run 001 failed B2). Centred damping at 720 s passed run 002. RAW alpha=0.53 retains a small first-order term; no blanket second-order accuracy claim for the complete scheme | [Scheme algebra](../src/tropoi/temporal/SEMI_IMPLICIT.md), [measured decisions](held_suarez/DEVLOG.md), [verdicts](held_suarez/STATUS.md) |
| Execution | Atmospheric solvers require CuPy/CUDA; there is no independent CPU dynamical core. Airless runs use CUDA by default with no fallback, and run on the CPU only for explicit verification. CPU execution needs the optional native libraries, which build with GCC or Clang only (not MSVC, so not on native Windows). The native radiative CPU library is characterized against NumPy, not bitwise. CPU CI does not test CUDA numerics | [CPU/GPU boundaries](ARCHITECTURE.md#cpu-and-gpu-requirements), [native radiation](validation/radiation-native/README.md), [CI](../.github/workflows/tests.yml) |
| Scale | The default separable transform applies only to Gauss × uniform-longitude grids with 2·l_max < nlon; other grids, and every geodesic grid, fall back to the dense evaluator (with a warning), whose basis memory limits resolution on small GPUs. At the tested sizes the PE step is bound by kernel launches and host overhead. Windows display-GPU kernels may hit TDR. Published MX110 and Colab T4 environments are measurements, not universal hardware support guarantees | [Conventions](../src/tropoi/spatial/CONVENTIONS.md#5-products-timestepping-and-limits), [PE performance](validation/pe-performance/README.md), [HS evidence](held_suarez/STATUS.md) |
| Saved views | Display interpolation/quantization and masking are not solver states; no time interpolation or restart through the read-only Simulation API | [Saved runs](../src/tropoi/temporal/SAVED_RUNS.md), [atmosphere views](../src/tropoi/representation/visual/ATMOSPHERE_VIEW.md) |
| Viewer conventions | Viewer 3's latitude weighting, horizontal snapping, pressure/height coordinates, vertical measures and mask propagation are provisional, not owner-approved; a vertical mean is refused until a weighting rule is chosen | [Decision register](validation/viewer3/workspace-consolidation/DECISION_REGISTER.md), [visualization](../src/tropoi/representation/visual/README.md) |
| Airless worlds | Conduction only, with no atmosphere coupling. Mercury (VPW99) level L4 is not evaluated, and at the production step the surface temperature carries about 1 K of error in the first hours after sunrise. The Ceres fixture is a two-sol finite transient from an isothermal start, on a mesh not refined for its diurnal skin depth and with assumed materials; it is not a Ceres simulation | [Planet One status](validation/PLANET-ONE-STATUS.md), [gates](validation/PLANET-ONE-GATES.md) |
| Native migration | Stage H (the boundary-layer solve through `numerics`) is deferred indefinitely with its criteria unresolved; the substrate runner's launch criterion P3 is outstanding (40 > 20 per step); removing the Python radiative-transfer reference (R3) is not started | [Deferred work](validation/pe-performance/README.md#deferred-work-recorded), [audit](validation/CONSOLIDATION-AUDIT.md) |
| Benchmarks and archived runs | The Held–Suarez, Williamson 5 and RH4 results were measured with earlier implementations and have not been re-run with the v0.4.0 defaults (separable transform, Gauss grid, current insolation). Archived runs keep their bytes and configuration and are reproduced byte for byte from the commit their manifest records; current code is not held to their arithmetic | [Releasing](RELEASING.md#evidence-identity-and-numerical-acceptance), [Changelog](../CHANGELOG.md#changed) |

Lower-level constraints remain in the owning reference: optimized-weight caches
do not hash point coordinates; the legacy Simpson transform is not the Gauss
reference; metric divisions assume supported non-polar samplings. BVE's
`random_low_l` preset has no recorded RNG seed (unlike the deterministic
Held–Suarez perturbation). See [spherical numerics](../src/tropoi/spatial/CONVENTIONS.md)
and [`initialization/bve.py`](../src/tropoi/spatial/initialization/bve.py).

Validation still needed includes broader analytic/independent dynamical-core
benchmarks, systematic convergence and general-terrain studies. An old plan's
unexecuted target is not an accepted result. Optional architecture follow-ups
are tracked separately in [issue #19](https://github.com/AlexandreEros/Palintropos/issues/19).

The legacy `VorticityViewer` summary still labels RMS vorticity as
"Enstrophy" and uses an energy-unit label inappropriate for its area
integral ([source](../src/tropoi/representation/visual/vorticity_viewer.py)).
Use run-scoped [`DiagnosticsRecorder`](../src/tropoi/representation/diagnostics/bve.py)
and the capsule's diagnostic records for invariant measurements. This
presentation debt is not a defect in the current BVE tendency.
