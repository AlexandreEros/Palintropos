# The Monin–Obukhov surface layer

An opt-in alternative to the FHZ06 surface layer of `MARS_MI_PLAN.md` §2e,
implementing the formulation Isca's grey-Mars experiment actually runs.
FHZ06 remains the default; nothing about an existing run changes.

Status: implemented and tested. This closes one stated difference from
Isca — the §2e note that "the FHZ06-simplified exchange coefficient and
neutral K profile [stand] against Isca's full Monin-Obukhov forms". It
does **not** reproduce the M-I experiment, and it does not address the
other differences listed in §2e or in `MARS_MI_REQUIREMENTS_AUDIT.md`.

## 1. Provenance

The surface layer is ported from the GFDL Flexible Modeling System,
[NOAA-GFDL/FMS](https://github.com/NOAA-GFDL/FMS), at commit
`370bbf662409ade0e34ee2ae538d14c489ea108c`:

| File | What was taken from it |
|---|---|
| `monin_obukhov/include/monin_obukhov_inter.inc` | the stability functions, their integrals, the Newton solve, `drag_1d`, `diff`, `stable_mix` |
| `monin_obukhov/include/monin_obukhov.inc` | how the constants and the namelist enter those routines |
| `monin_obukhov/monin_obukhov.F90` | the namelist defaults and the iteration constants |
| `test_fms/monin_obukhov/test_monin_obukhov.F90` | the test inputs |
| `test_fms/monin_obukhov/input.r8.nml` | the answer keys of §4a |

FMS has been under Apache-2.0 since its commit `0fe5cef4` (2025-08-28). The
two modules and their test file are derivative works and stay under
Apache-2.0: they carry the FMS notice, say that they were changed, and list
the changes ([THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)).

The parts outside the surface layer are not from FMS. The depth diagnosis and
the K profile are eqs. 16–18 of Frierson, Held & Zurita-Gotor (2006), over the
similarity functions above. Isca (`ExeClim/Isca`, `d1321ac3`) is the model the
configuration is compared with: its namelist (§3), its potential-temperature
flux (§2) and the differences in §8 were read from its source.

## 2. What the scheme computes

`tropoi.physics.monin_obukhov` holds the surface layer:

- `stability_derivative_m/_t(zeta)` — φ_m, φ_t. Unstable: the
  Businger–Dyer `(1 − 16ζ)^(−1/4)` and `(1 − 16ζ)^(−1/2)`. Stable:
  `stable_option = 1` (the default), the rational
  `1 + ζ(5 + bζ)/(1 + ζ)` with `b = 1/rich_crit`; `stable_option = 2`, a
  linear branch joined to an asymptotic one at `zeta_trans`.
- `stability_integral_m/_t` — the height-integrated forms f_m, f_t, f_q.
- `solve_zeta` — the Newton iteration on `Ri = ζ f_t / f_m²`.
- `surface_drag` — FMS `monin_obukhov_drag_1d`, returning a
  `SurfaceExchange` with C_m, C_t, C_q, u\*, b\*, Ri, ζ, and the
  convergence and capping masks.
- `diffusivities(z, u*, b*)` — FMS `monin_obukhov_diff`:
  `K = κ max(u*, 1e-10) z / φ(ζ(z))`, `ζ(z) = −κ b* z / u*²`.
- `stable_mix` — the free-atmosphere mixing factor. Not used by this
  configuration (`free_atm_diff` is off in grey-Mars); implemented because
  its answer key is an exact test of the stable branch.

`tropoi.physics.boundary_layer.monin_obukhov_diffusivity_profile` is FHZ06
eqs. 17–18 with the full similarity functions, as in Isca's
`diffusivity_pbl`:

| region | K |
|---|---|
| `z < h_i` | `κ u* z / φ(ζ(z))` |
| `h_i ≤ z < h` | `K(h_i) · (z/h_i) · (1 − (z − h_i)/(h − h_i))²` |
| `z ≥ h` | 0 |

with `h_i = frac_inner · h`. Above `h_i` the scheme **freezes φ at its `h_i`
value** instead of continuing to evaluate it, so the outer layer is
neutral-shaped growth times a constant stability factor. In the neutral
limit `K(h_i)·z/h_i = κ u* z`, so this collapses onto the existing FHZ06
profile. The reduction is checked to ~1e-15 relative.

`tropoi.physics.surface.monin_obukhov_sensible_heat_flux` is the flux
assembly of `surface_flux.F90`:
`H = ρ c_p C_t |v| (T_s − θ_a)`.

## 3. Defaults

`MoninObukhovOptions` carries the defaults of `monin_obukhov_nml`. Isca's
grey-Mars test case sets **no `monin_obukhov_nml` block**, so these are also
what it runs:

| parameter | value | note |
|---|---|---|
| `rich_crit` | 2.0 | the **surface-layer** critical Richardson number |
| `drag_min` | 1e-5 | floor on every coefficient |
| `stable_option` | 1 | the rational stable φ |
| `zeta_trans` | 0.5 | `stable_option = 2` only |
| `neutral` | False | |

Module parameters rather than namelist entries: 20 iterations,
tolerance 1e-4, `zeta_min` 1e-6, `small` 1e-4 m²/s², `ustar_min` 1e-10 m/s.

Three critical Richardson numbers now coexist and are easy to confuse:

| name | value | where |
|---|---|---|
| FHZ06 `critical_richardson` | 1.0 | the FHZ06 drag coefficient only |
| `monin_obukhov.rich_crit` | 2.0 | the MOST surface layer |
| `rich_crit_pbl` | 1.0 | the boundary-layer depth, both schemes (Isca's own separate default) |

Passing `critical_richardson` to a MOST configuration is **rejected**, not
ignored, because its role passes to `rich_crit` and silently dropping it
would change the physics without saying so.

## 4. Reference agreement

Two references, neither computed by this code. The first says that this is the
FMS scheme; the second says that the scheme solves its equations.

### 4a. The FMS answer keys

FMS ships the answers of its unit tests as IEEE-754 bit patterns, one per
element and output, computed with the default namelist. They belong "to a
particular hardware/compiler/flags combination" (FMS's words), so a difference
of a few ulp would not be an error. There is none: in FMS's `drag` case (five
columns, four unstable and one stable) all 25 outputs agree exactly, and so do
the five `stable_mix` values and K_m and K_h of `diff`.

| path | drag, u\*, b\* (25) | stable_mix (5) | K_m, K_h |
|---|---|---|---|
| NumPy | exact | exact | exact |
| fused kernel, MX110 | exact | — | — |

The tests compare to 1e-13 relative, because another compiler or device may
round differently. FMS currently skips this test in its own CI, because its
constants change with the default real kind; the port uses the constants of
the real(8) keys, g = 9.80 m s⁻² and κ = 0.40.

### 4b. An independent solution

`tests/test_monin_obukhov.py` also solves the problem by other means: it
integrates (φ − 1)/ζ by adaptive quadrature instead of using the closed forms,
and finds the root of `Ri = ζ f_t / f_m²` with a bracketing method instead of
Newton's.

- The closed-form integrals agree with quadrature to 1e-11 relative, for both
  stable options, over |ζ| from 1e-3 to 40 and z/z₀ from 3 to 5e5.
- With the stopping tolerance reduced to 1e-12, the Newton solve finds the same
  root, f_m and f_t to 1e-9.
- At the default tolerance (1e-4) the coefficients, and so the FMS keys
  themselves, differ from the exact solution by the stopping error:

| FMS column | ζ | worst relative error of C_m, C_t, C_q |
|---|---|---|
| 1 | −6.79 | 1.1e-10 |
| 2 | −5.91 | 3.6e-11 |
| 3 | −0.308 | 2.9e-6 |
| 4 | −0.424 | 8.1e-9 |
| 5 | +0.112 | 1.0e-4 |

### 4c. Elementwise bit identity, between our own two implementations

On FMS's `drag` inputs the fused CUDA kernel reproduces the NumPy path
**exactly, element for element**, in `drag_m`, `drag_t`, `drag_q`, `u_star`
and `b_star`; only `richardson` differs, and by at most **2 ulp**
(3.4e-16 relative, 1.5 ε).

That difference has a single identified cause. `nvcc` contracts
`s*s + small` into `fma(s, s, small)` by default, so the denominator of
`−z·Δb/(s² + small)` is rounded **once** on the device and twice in NumPy.
Rebuilding the NumPy expression with an exactly rounded fma reproduces the
kernel's output **bit for bit on all five columns**, which is what the test
asserts. `-fmad` is left at its default on purpose: turning it off would cost
accuracy in the iteration to buy agreement in a diagnostic.

This is about internal consistency and does not generalize: see §5.

### 4d. The closure's own accuracy

The converged ζ must satisfy `Ri = ζ f_t / f_m²`.
Over a 40 000-column sweep spanning Ri from −5e6 to +4e6, wind from 1e-4 to
100 m/s and z/z₀ over five decades:

- median relative residual in Ri: **4e-7**;
- maximum: **1.5e-2**, and every column above 1e-3 has `|ζ| < 1`.

That is the scheme's stopping rule, not a defect. The test accepts the *smaller*
of the absolute and the relative correction, so for `|ζ| < 1` the bound on
ζ is effectively absolute and its relative accuracy is only `1e-4/|ζ|`.
Checked against the exact root of the closure (found by bisection, not by
Newton) on the loosest 60 columns:

| quantity | worst error against the exact root |
|---|---|
| ζ | 1.5e-2 |
| **C_m** | **5.8e-4** (median 9e-5) |

So the looseness does not reach the quantity the model uses: f_m depends
only weakly on ζ near neutral. Worth knowing if anyone ever wants ζ or the
Obukhov length itself as a diagnostic — `SurfaceExchange.zeta` is exposed
for that, with this caveat.

No column failed to converge anywhere in the sweeps (200 000 columns across
three option sets), and the iteration is nowhere near its 20-step limit:
median 2 iterations, p99 5, maximum 6.

## 5. The CUDA kernel

`tropoi.physics.monin_obukhov_cuda.surface_drag_fused` runs the whole solve
in one launch, one thread per column.

**Why it is correct to fuse.** The columns do not interact. A column leaves
the iteration the moment its own correction passes the tolerance and its
ζ is frozen from then on, so the global loop produces exactly the
trajectory a per-column loop produces; the global exit test only decides
how many times the loop spins.

**Why it is worth it.** The vectorized path cannot avoid ~25 elementwise
kernels per iteration and one device-to-host synchronization per iteration
for the `active.any()` exit test. Measured over a 20 000-column sweep, the
Newton solve needs a **median of 2 iterations and at most 6** — the 20-step
limit is never approached — so a solve is roughly 150 kernel launches and
6 synchronizations. At these grid sizes that is launch-bound, not
arithmetic-bound: 51 ms for 2048 columns is about 9 ms per iteration
for a few thousand flops.

Measured on the MX110 (2 GB), median of 20 repetitions, synchronized:

| columns | vectorized CuPy | fused kernel | speed-up |
|---|---|---|---|
| 2 048 (≈T21 product grid) | 51.3 ms | 3.31 ms | **15×** |
| 8 192 | 48.6 ms | 8.78 ms | 5.5× |
| 65 536 | 203 ms | 60.7 ms | 3.3× |

**Agreement.** On FMS's `drag` inputs the kernel is elementwise
bit-identical to the NumPy path in all five exchange coefficients and scales,
and differs only in the diagnostic Richardson number by the fma contraction
identified in §4c.
That does not generalize: over a 60 000-column randomized
sweep the worst relative difference is ~1e-13 of the field maximum, and
~2e-13 in the broadest 200 000-column sweep. It is not guaranteed
bit-identical in general — device and host `log`, `atan`
and `pow` need not round alike, and the 1e-4 stopping rule could in
principle separate two implementations by an iteration — so the path is
**opt-in** (`"fused_kernel": true` in the boundary-layer options) and
records itself in the run signature. `--use_fast_math` is deliberately off.

## 6. Configuration

Preset `dev-mars-gray-flat-bl-most`: the `-bl` preset with the surface
layer swapped. Identical in every other respect (same sponge, same implicit
exchange, `drag` and `convection` still None, same 60 days).

```
"sensible":       {"roughness_length": 3.21e-5, "gustiness": 0.0,
                   "scheme": "monin_obukhov", "monin_obukhov": {},
                   "implicit": true}
"boundary_layer": {"roughness_length": 3.21e-5, "rich_crit_pbl": 1.0,
                   "frac_inner": 0.1, "gustiness": 0.0,
                   "scheme": "monin_obukhov", "monin_obukhov": {}}
```

The scheme must be selected on **both** sides and with the same options;
`RadiativeConfig` rejects a half-selection or a mismatch, because the two
objects are evaluated separately (bulk flux in the column physics, stress
and K profile in the lagged tendency) and nothing structural would
otherwise stop a Monin-Obukhov heat flux running over an FHZ06 K profile.

**Reproducibility.** Every one of the 33 recorded radiative configurations
under `docs/radiation/evidence/` and `docs/runs/` re-hashes identically
after this change. An FHZ06 boundary-layer term's signature is byte for
byte what it was; the MOST keys appear only when the scheme is chosen.

## 7. What actually changes, in numbers

Mars column, z_a = 10 m, z₀ = 3.21e-5 m, T_s = 240 K, default options.
`C_fhz` is the FHZ06 coefficient at the same bulk Richardson number.

| case | ΔT (K) | \|v\| | Ri | ζ | L (m) | C_m | C_t | C_fhz |
|---|---|---|---|---|---|---|---|---|
| strong daytime heating | +40 | 10 | −6.2e-2 | −0.77 | −13 | 1.18e-3 | 1.25e-3 | 1.00e-3 |
| moderate daytime | +15 | 6 | −6.4e-2 | −0.80 | −12 | 1.18e-3 | 1.26e-3 | 1.00e-3 |
| near neutral | +0.2 | 8 | −4.8e-4 | −6.1e-3 | −1637 | 1.004e-3 | 1.006e-3 | 1.00e-3 |
| light nocturnal inversion | −5 | 6 | +2.1e-2 | +0.30 | 33 | 8.19e-4 | 8.19e-4 | 9.58e-4 |
| strong nocturnal inversion | −25 | 3 | +0.43 | +13.5 | 0.7 | 1.62e-4 | 1.62e-4 | 3.26e-4 |
| strong inversion, calm | −25 | 0.3 | +43 | — | — | 1.0e-5 (capped) | 1.0e-5 | **0** |

Three things to take from it:

1. **At neutral the two schemes agree** (1.004e-3 against 1.00e-3), as they
   must — both reduce to the log law.
2. **Unstable, MOST raises the coefficient ~18 %** and separates heat from
   momentum (C_t/C_m ≈ 1.06 here, and K_h/K_m reaches 3.6 in the K profile
   below). FHZ06 does neither: it uses the neutral coefficient unstable, and
   one K for both.
3. **Stable, MOST suppresses more at moderate stability and never switches
   off.** FHZ06 with Ri_c = 1 goes to *exactly zero* at Ri ≥ 1, so a calm
   Mars night decouples the surface from the air completely; MOST's rational
   stable φ plus the `drag_min` floor always leaves some exchange. That is
   the largest behavioural difference, and nocturnal inversions on Mars are
   where it will show.

K profile at h = 2 km, u\* = 0.4 m/s (m²/s), at 10/50/200/500/1000/1800 m:

| | 10 | 50 | 200 | 500 | 1000 | 1800 |
|---|---|---|---|---|---|---|
| unstable K_m | 2.8 | 20.2 | 114 | 198 | 176 | 12.7 |
| unstable K_h | 4.8 | 51.2 | 406 | 705 | 627 | 45.1 |
| neutral K_m = K_h | 1.6 | 8.0 | 32.0 | 55.6 | 49.4 | 3.6 |
| stable K_m = K_h | 0.6 | 1.5 | 3.2 | 5.5 | 4.9 | 0.35 |
| FHZ06 (neutral) | 1.6 | 8.0 | 32.0 | 55.6 | 49.4 | 3.6 |

The neutral row is the FHZ06 row, which is the identity of §2 made concrete.

None of this says the scheme improves the M-I comparison. It says what the
scheme does differently. Whether that moves a 60-day flat-Mars climate was
an experiment rather than a claim; §10 reports it, and the answer is that it
does not.

## 8. Differences from Isca that remain

Listed because they are differences, not because they are known to matter.

1. **Surface–atmosphere coupling is not jointly implicit.** Isca solves the
   surface fluxes and the vertical diffusion implicitly together
   (`surface_flux` supplies the flux derivatives, `vert_diff` solves the
   coupled column). Here the bulk sensible exchange is backward-Euler
   between bottom layer and slab, and the diffusion is a separate implicit
   column solve. Out of scope by instruction; the largest remaining
   structural difference.
2. **The solve is performed twice per step, on two grids.** The column
   physics computes the heat flux on its grid and the lagged tendency
   computes the stress and the K profile on the product grid. Isca solves
   once and passes u\*, b\* into `diffusivity`. This mirrors the existing
   FHZ06 arrangement exactly and was kept deliberately; it means the u\*
   driving the diffusivity is the product-grid one, which is the right one
   for that term, but the two solves are not the same arithmetic.
3. **The thermodynamic difference driving the heat flux.** Isca uses
   `T_s − θ_a` with `θ_a = T_a (p_s/p_a)^κ`; FHZ06 uses the dry-static-energy
   difference. The MOST path follows Isca, and forms the pressure ratio as
   `exp(g z_a/(c_p T_a))` from the Simmons–Burridge height the Richardson
   number already uses, rather than introducing a second full-level
   pressure. For a hydrostatic layer these are the same number; the two
   *schemes* differ at second order in `x = g z_a/(c_p T_a)`. Measured on a
   Mars column with `z_a = 10` m, where the FHZ06 difference is exactly
   zero, the Monin-Obukhov flux is `−ρ C_t |v| c_p T_a x²/2` — 1.7e-8 of
   the flux a one-kelvin difference would drive, and asserted against that
   closed form rather than merely bounded.
4. **The depth diagnosis.** Kept, and consistent: Isca's `do_simple` always
   takes the neutral/stable branch, and its Richardson number is built from
   `T + (g/c_p) z` where this code uses `c_p T + g z` — the `c_p` cancels,
   and that identity is tested. The one change is the calm-column
   regularization: the MOST path uses Isca's `speed² + 1e-4` offset instead
   of the FHZ06 `max(speed², 1e-12)` clamp, so the depth diagnosis and the
   surface exchange treat a calm column the same way. With a clamp a calm,
   stably stratified column looks critical at the first level; with the
   offset it looks neutral.
5. **Moisture.** `drag_q` is computed and never consumed — the model is dry.
   `roughness_moisture` defaults to `roughness_heat` rather than to
   grey-Mars's 0 m, which would send `ln(z/z_q)` to infinity; nothing else
   changes, because f_q enters nothing else.
6. **Quirks shared with Isca and FMS, reproduced or noted.**
   - A level at or below its roughness height gives `ln(zz/z₀) = 0` and a
     singular coefficient. `max(z, z₀, z_t, z_q)` prevents a *negative*
     logarithm, not a zero one. Isca shares this; neither model guards it.
   - Isca's `solve_zeta` ends on a global `maxval(corr) <= error`, and
     `corr` keeps its last value for columns that dropped out at the
     `zeta_min` test rather than by converging. A stale entry above the
     tolerance runs the loop to `max_iter` and returns `ier = 1` although
     every column has converged. No column's result changes, and Isca's
     callers ignore `ier`. Here convergence is tracked per column instead.
   - Non-convergence is **raised**, not absorbed:
     `MoninObukhovConvergenceError` names the count and the Richardson
     range of the failing columns. Nothing substitutes a neutral or clipped
     coefficient. Capped columns (`Ri ≥ 0.95 rich_crit` → `drag_min`) are
     the scheme's design and are not failures.
7. **Not attempted:** entrainment (`do_entrain` is off in grey-Mars too),
   free-atmosphere diffusion (`free_atm_diff` off), `pbl_mcm`, the
   `ind_lcl` depth option, molecular diffusion, `mo_profile` (the 10 m wind
   and 2 m temperature diagnostics), and the unstable branch of
   `pbl_depth`, which `do_simple` makes unreachable.

## 9. Tests

`tests/test_monin_obukhov.py`. CPU: the FMS answer keys; the independent
quadrature and root find of §4b; the five
regimes (neutral gives the closed-form log law, unstable enhances exchange
and favours heat over momentum, stable suppresses it monotonically,
near-critical takes `drag_min`, calm is offset-regularized); the closure
residual and the exact-root comparison; the neutral-limit identity with the
FHZ06 K profile; the depth-formulation identity; continuity of
`stable_option = 2` at the transition; option validation; the configuration
contract and the frozen signatures. GPU: NumPy↔CuPy agreement and
NumPy↔fused-kernel agreement over three option sets, the FMS keys on the
device, and a coupled run — one day closes its budget, two days resume
bit-identically through a checkpoint, and the MOST state differs from the
FHZ06 state it replaces.

## 10. The 60-day experiment (2026-11-15)

The scheme was run on the §2e flat-Mars configuration: preset
`dev-mars-gray-flat-bl-most`, `monin_obukhov: {}` (every Isca module
default), both substitutes removed, 60 days on a Colab T4 from `8e98d7b`
with a clean tree. Two runs, differing only in frictional heating, as the
FHZ06 pair does:

- **Hm**, heating on — `dev-mars-gray-flat-bl-most-heated-T21L25-60d-8e98d7b-t4`
- **Um**, heating off — `dev-mars-gray-flat-bl-most-T21L25-60d-8e98d7b-t4`

They are compared with **Hb** and **Ub**, the §2e runs of the identical
configuration with the FHZ06-simplified forms. Both pairs completed 60
days; all four means are over days 41–60, twenty daily values each.

**This is a measurement, not a judged experiment.** No criterion was
registered before these runs, and none is applied to them: M1–M7 are
historical and are not requirements from here on (`MARS_MI_PLAN.md`
§4.1). What follows is a comparison, in the sense of a DM.

### 10.1 What the swap changes

| days 41–60 mean | Hb (FHZ06) | Hm (MOST) | Ub (FHZ06) | Um (MOST) | within-run sd |
| --- | --- | --- | --- | --- | --- |
| lowest-level max wind (m s⁻¹) | 40.5 | 36.4 | 37.2 | 38.2 | 2.8 / 3.3 |
| max \|u\| anywhere (m s⁻¹) | 138.1 | 145.7 | 145.3 | 146.4 | 12.1 / 14.9 |
| BL depth, daily max (km) | 14.04 | 14.34 | 14.33 | 14.96 | 1.28 / 0.79 |
| BL kinetic sink (W m⁻²) | −0.1007 | −0.0891 | −0.1037 | −0.0880 | 0.010 / 0.014 |
| mean surface temperature (K) | 227.08 | 227.04 | 227.05 | 227.02 | 3.07 / 3.08 |
| \|mean residual\| / F | 1.49 × 10⁻⁴ | 1.48 × 10⁻⁴ | 2.87 × 10⁻³ | 3.04 × 10⁻³ | — |
| relative drift of mean p_s | −2.57 × 10⁻⁵ | −2.72 × 10⁻⁵ | −2.21 × 10⁻⁵ | −2.34 × 10⁻⁵ | — |

The last column is the standard deviation of the twenty daily values
within a run, averaged over the pair — heated / unheated. It is the only
noise estimate available: each configuration was run once, so there is no
ensemble, and the daily values are autocorrelated, which makes the true
uncertainty of a window mean *larger* than twenty independent samples
would give.

**Two differences keep their sign in both pairs**, which is what a scheme
effect looks like with one run per configuration:

- the **boundary-layer kinetic sink falls by 11–15 %** in magnitude
  (−0.101 → −0.089 heated, −0.104 → −0.088 unheated). The full forms
  remove less kinetic energy at the surface than the FHZ06 simplification
  over this climate, despite §7's stable branch never decoupling
  completely;
- the **diagnosed BL depth is slightly greater**, by 0.3 km heated and
  0.6 km unheated — 2–4 %, well inside the day-to-day spread of 0.8–1.3 km.

**Everything else is within the noise.** The mean surface temperature is
unchanged to 0.04 K, a hundredth of its own spread. The wind aloft rises
by 7.6 and 1.1 m s⁻¹ against a spread of 12–15. The energy residual is
indistinguishable between Hb and Hm (1.48 against 1.49 × 10⁻⁴ F): the
swap does not perturb the budget, and the unheated pair misses A2 by the
same factor of three in both schemes, for the reason §6 of
[the radiation report](README.md) gives ("Frictional heating becomes the
preset default").

### 10.2 One reading to avoid

Taken alone, the heated pair says the lowest-level wind fell from 40.5 to
36.4 m s⁻¹ — across the 40 m s⁻¹ line of the historical M7. It should not
be read that way, for two independent reasons. The unheated pair moves the
*other* way (37.2 → 38.2), so the sign is not a property of the scheme;
and both shifts are smaller than the 2.8–3.3 m s⁻¹ spread within either
run. M7 is in any case historical and is not re-judged here.

The same caution applies in the other direction: nothing here shows the
scheme is *worse*. The honest summary is that over 60 days at T21, with
Isca's defaults, the full Monin–Obukhov forms leave this climate where the
FHZ06 simplification left it.

### 10.3 What the comparison does not control

- **Commit and device differ.** Hb/Ub ran at `06f5356` on an L4; Hm/Um at
  `8e98d7b` on a T4. The FHZ06 configuration hashes are unchanged across
  those two commits (§6, and the preset-identity tests), but the FHZ06
  runs were not repeated at `8e98d7b`, so a commit or device contribution
  is bounded only by those identities, not measured.
- **One run per configuration**, so every difference above is a single
  realization of a chaotic flow. Sign consistency across the heated and
  unheated pairs is the substitute for a repeat, not an equal to it.
- **T21, Δt 600 s, 60 days**, none of them M-I's (IR-9, IR-10). A scheme
  difference could be real at T42 and invisible here.
- **The largest structural difference from Isca remains** — the split
  surface and diffusion solves (§8 item 1, IR-8). This experiment changed
  the forms, not the coupling, so it says nothing about that.
