# Held–Suarez run 002: inputs, execution trace and public expressibility

This is the first step of the owner's request of 11 December 2026: run
Held–Suarez run 002 again, through the ordinary PE simulator, from archived
expanded arguments ([reproducibility policy](../../REPRODUCIBILITY.md), §8).
The page lists:

- what run 002 depends on;
- which code advances its state;
- which inputs the public CLI can state today.

## Sources

Every value below comes from one of these sources:

- **Run 002's own archived record.** `runs/hs-T42L20-prod-002/config.json`
  (`config_sha256` `d1fa645d…`, created 2026-10-03), copied from the
  run's Drive backup. It is not committed; [STATUS.md](../../held_suarez/STATUS.md)
  describes it.
- **The solver.** Commit `a52ea20`, recorded in that file as clean, plus
  the protocol it hashed (`protocol_sha256` `26a8ac31…`, the protocol in
  [PROTOCOL.md](../../held_suarez/PROTOCOL.md)).

`held-suarez.toml` and current defaults were not used: that definition
states run 001.

**Run 002's command line was never recorded.** It ran from a notebook through
`python -m tropoi.run.held_suarez` with a named preset. Any command written
for it now is **reconstructed** (policy §9). The run directory itself stays
as it is.

## What advances the state (traced at `main` 2537a5a)

`tropoi run held-suarez` →
`run/experiment/models.py` (model key `held_suarez` → `HeldSuarezConfig`) →
`run/held_suarez/experiment.py` `HeldSuarezRun`, which calls
`run/held_suarez/model.py`:

- `build_model`: `PrimitiveEquationsModel` on `PlanetaryParameters.ideal_sphere(radius, 2π/omega)` with `angular_velocity = omega`; `Planet.generate(grid_type="latlon", nlat, nlon, l_max, product_quadrature)`; `SigmaGrid.uniform(nlev)`; `r_dry = kappa·cp_dry`; `retained_truncation`; `batched_transforms`.
- `build_physics`:
  - `NewtonianRelaxation(model, forcing)`, an explicit term;
  - `rayleigh_drag_damping(sigma_full, l_max+1, forcing)`, a damper;
  - `hyperdiffusion_damping(nlev, l_max, radius, efold, degree, order)`, a damper.
- `build_stepper`: `SemiImplicitOperator.from_model(model, t_ref)` and `SemiImplicitLeapfrogStepper(model.tendency, op, dt, raw_nu, raw_alpha, startup_substeps, explicit_terms, dampers, damping_scheme)`.
- `initial_state`: an isothermal resting state plus a PCG64-seeded vorticity perturbation, scaled per level to a grid RMS.
- The run loop: one `stepper.step()` per step. Each day it takes a sample (`daily_sample`) and feeds `OnlineStatistics`. States and checkpoints are written every 10 days.

**Shared with the radiative driver:**

- `PrimitiveEquationsModel`;
- `SemiImplicitLeapfrogStepper` and `SemiImplicitOperator`;
- `rayleigh_drag_damping`, which the radiative driver offers as drag kind `held_suarez`;
- `hyperdiffusion_damping`;
- the checkpoint module.

**Specific to Held–Suarez:**

- the orchestration (`HeldSuarezRun`, its config class, presets and launcher);
- the Newtonian relaxation;
- the initial-perturbation family;
- the block statistics.

An experiment identity (`held_suarez`) selects that orchestration. That is
what §6 forbids.

## Independent inputs

Legend for "Public today":

- **No**: no public flag states the input.
- **doc**: only through a document or `--set`, which is a convenience and
  not a canonical invocation.
- **Hidden**: fixed in code.

| Input | Run 002 value | Where it acts | Public today |
| --- | --- | --- | --- |
| Planet radius | 6 371 000 m | model geometry, Laplacian, hyperdiffusion coefficient | doc (`planet.radius_m`); no public flag: `tropoi run pe` takes `--radius-earth-units`, for the RK4 runner only |
| Rotation rate Ω | 7.292×10⁻⁵ s⁻¹ | Coriolis | doc (planet rotation); no public flag (`--day-hours` belongs to the RK4 runner) |
| Gravity | 9.8 m s⁻² | **not used** by the dynamics, the forcing, the semi-implicit operator or the sampling; only the report's reference-configuration match reads it | doc (`planet.gravity_m_s2`) |
| Planet mass | Earth's default in `ideal_sphere` | not used by the dynamics | Hidden |
| c_p | 1004 J kg⁻¹ K⁻¹ | thermodynamics | doc |
| κ = R/c_p | 2/7 | thermodynamics (R = κ c_p) | doc (`atmosphere.kappa`, which also sets the relaxation's κ) |
| Spectral truncation | l_max 43 stored, 42 retained | transforms, products | doc |
| Gauss grid | 64 × 128 | state grid | doc |
| Product quadrature | `fine` | nonlinear products | doc |
| Transform evaluator | dense basis matrix in run 002: the separable evaluator first appears on 2026-11-15 (`06e30a1`), after `a52ea20`, and run 002's checkpoints carry no evaluator record. Today the default is separable, unless `TROPOI_SH_BACKEND` says otherwise | every transform | **Hidden / environment variable** (forbidden in a canonical invocation, §3) |
| Batched transforms | on | arithmetic order | doc |
| Vertical grid | 20 uniform σ levels | sigma coordinate | doc (`discretization.levels`; uniform only) |
| Integrator | semi-implicit leapfrog + RAW filter | stepping | Hidden (the model key implies it) |
| Time step | 720 s | stepping | doc |
| SI reference temperature | 300 K | semi-implicit operator | doc |
| RAW ν, α | 0.1, 0.53 | time filter | doc |
| Damping scheme | centred | how dampers enter the SI solve | doc |
| Start-up substeps | stepper's rule (computed from the operator and the hooks) | RK4 start-up | Hidden (a derived quantity; derived by the ordinary implementation from the stated inputs, §2) |
| Relaxation equilibrium profile | HS94: T_max 315 K, T_min 200 K, ΔT_y 60 K, Δθ_z 10 K, p₀ 10⁵ Pa, κ 2/7 | Newtonian relaxation | doc (κ shared with the gas) |
| Relaxation rates | k_a = 1/40 day = 1/3 456 000 s; k_s = 1/4 day = 1/345 600 s | Newtonian relaxation | doc |
| Relaxation σ_b | 0.7 | Newtonian relaxation ramp | doc; **the same key also sets the drag's σ_b** |
| Drag rate | k_f = 1/1 day = 1/86 400 s | Rayleigh drag | doc |
| Drag σ_b | 0.7 | Rayleigh drag ramp | doc; the same key as the relaxation's |
| Hyperdiffusion | order 4 (∇⁸), e-folding 0.1 day = 8 640 s at degree 42 (the retained truncation) | ζ, δ, T | doc (e-folding stated in days) |
| Initial temperature | isothermal 300 K | initial state | doc |
| Initial surface pressure | 10⁵ Pa | initial state | doc |
| Perturbation | vorticity, per-level grid RMS 10⁻⁶ s⁻¹, degrees 1–8, PCG64 seed 20260927, fixed drawing order | initial state | doc |
| Duration | 1200 days = 103 680 000 s | run length | doc (whole days only) |
| Sampling | one sample per day (every 86 400 s) | statistics, series | Hidden (one sample per day) |
| Statistics window | spin-up 200 days, five 200-day blocks | block means for tiers B and C | doc (whole days only) |
| Checkpoints | every 10 days, keep 3 | resume | doc (whole days only) |
| Saved states | every 10 days | output | doc (whole days only) |

**Disabled processes (to be stated as disabled):**

- radiation, convection, surface and boundary layer;
- sponge, frictional heating and terrain (flat surface);
- moisture (not implemented).

**Execution identity (recorded, not inputs):** CuPy/CUDA, the GPU, the
source tree and the native libraries.

## Findings

- **No public flag states any of these inputs.** Most can be stated only
  through the named experiment or a document with `--set` (a §5
  convenience, which is not a canonical invocation). Three cannot be stated
  at all: the transform evaluator (environment variable), the sampling
  interval (fixed at one day), and separate σ_b values for the relaxation
  and the drag.
- **One shared σ_b.** The relaxation and the drag read one σ_b. They are
  separate HS94 parameters that happen to be equal, so the public interface
  states each one separately.
- **The transform evaluator.** It is a numerical-method input that an
  environment variable can change. It needs a flag, and the flag must win
  over the environment.
- **Days in the protocol.** The Held–Suarez protocol states rates and
  windows in days. The public interface states them in seconds: 1 day is
  86 400 s here by the protocol's definition, not by any rule of the
  architecture.
- **The current code differs from `a52ea20`.**
  - It differs in the transform evaluator and in the code of the PE tendency
    and the forcing (`git diff --stat a52ea20 2537a5a`).
  - A fresh run is therefore a new measurement, not a bitwise replay.
  - Any agreement with run 002 is reported as a diagnostic.

## Where each input is stated now

After this pull request, every input above is one argument of
`tropoi run --equations primitive-dry`. Run 002's values, labelled as a
reconstruction, are in
[RECONSTRUCTED-INVOCATION.json](RECONSTRUCTED-INVOCATION.json).

| Input | Argument |
| --- | --- |
| Governing equations | `--equations primitive-dry` |
| Radius, rotation rate, gravity | `--planet sphere radius= rotation_rate= gravity=` |
| R, c_p, reference pressure | `--atmosphere ideal-gas gas_constant= cp= reference_pressure=` |
| Truncation, Gauss grid, product quadrature, transform evaluator, batching | `--grid gauss-latlon nlat= nlon= l_max= retained_truncation= product_quadrature= transform= batched=` |
| σ levels | `--vertical uniform nlev=` |
| Integrator, step, SI reference temperature, RAW ν and α, damping scheme, start-up substeps | `--integrator semi-implicit-leapfrog dt= t_ref= raw_nu= raw_alpha= damping= startup_substeps=` (`auto`: the stepper's rule) |
| Hyperdiffusion | `--hyperdiffusion del2n order= efold= reference_degree=` |
| Relaxation: equilibrium, rates, its own σ_b | `--relaxation hs94 free_timescale= surface_timescale= sigma_b= t_max= t_min= delta_t_y= delta_theta_z= p0= kappa=` |
| Drag: rate, its own σ_b | `--drag sigma-ramp timescale= sigma_b=` |
| Disabled processes | `--sponge none --frictional-heating off --radiation none --convection none --surface none --boundary-layer none --terrain flat` |
| Initial state | `--initial isothermal temperature= surface_pressure=` |
| Perturbation | `--perturbation vorticity-per-level rms= lmin= lmax= seed=` |
| Duration | `--duration` |
| Statistics: sampling interval, spin-up, block | `--statistics zonal-blocks sample_interval= spinup= block=` |
| Time means (`means.npz`; not written by run 002) | `--time-mean none` |
| Checkpoints, saved states | `--checkpoints every interval= keep=`, `--states every interval=` |

Every option and every key is required; nothing has a default. Durations
take s, min or h. The planet's mass is still not an input: the dynamics do
not use it. The semi-implicit driver still counts the duration, the
statistics windows, the sampling interval, checkpoints and states in whole
reporting days of 86 400 s (issue #99); the grammar states them in seconds
and refuses values that are not whole multiples.
