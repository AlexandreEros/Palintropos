# Sigma velocity and mass continuity

V05 (B07, B10, B11) adds four derived quantities for dry primitive-equation
archives with saved spectral states on a pure-sigma grid.

| Explorer quantity | Units | Native placement | Positive sign |
| --- | --- | --- | --- |
| Material sigma velocity, `sigma_dot` | s⁻¹ | Layer interfaces, including σ = 0 and σ = 1 | Motion toward increasing σ |
| Surface-pressure tendency, `surface_pressure_tendency` | Pa s⁻¹ | Surface | Local surface pressure increases |
| Horizontal mass-flux divergence, `mass_flux_divergence` | kg m⁻² s⁻¹ | Full levels, per unit σ | Horizontal mass export |
| Cumulative horizontal mass-flux divergence, `cumulative_mass_flux_divergence` | kg m⁻² s⁻¹ | Layer interfaces | Net horizontal export above the interface |

## Discrete reconstruction

The host evaluates the saved horizontal divergence δ, Helmholtz wind **V**, log
surface pressure, and its horizontal gradient on the requested horizontal mesh.
The solver's continuity integrand is `Gₖ = δₖ + Vₖ · ∇ ln pₛ`. It is multiplied
by `pₛ/g` to give the physical divergence of horizontal mass transport per
unit σ. Gravity comes from the archive.

Let `Iᵢ = Σₖ₌₁ⁱ Gₖ Δσₖ` be the top-down integral at interface i on a column of
K layers, with `I₀ = 0`. The Explorer uses the solver's column operators to
evaluate

```text
Dσ/Dt at interface i           = σᵢ I_K − Iᵢ
surface-pressure tendency     = −pₛ I_K
horizontal mass divergence    = (pₛ/g) Gₖ
cumulative mass divergence    = (pₛ/g) Iᵢ
```

The layer closure is
`Δσₖ [∂pₛ/∂t / g + (pₛ/g) Gₖ] + (pₛ/g) Δ(Dσ/Dt)ₖ = 0`, to roundoff.
The sigma velocity is exactly zero at both ends. The cumulative divergence
starts at zero and ends at the negative surface-pressure tendency divided by
gravity.

These are the pointwise, pre-projection continuity diagnostics of the saved
state. The solver projects its nonlinear log-pressure tendency into retained
spectral space for stepping. On states within the retained truncation, the
Explorer's host synthesis and the solver have the same derivative support.
The host keeps the degree-`L+1` derivative of any stored degree-`L` mode for
exact synthesis on display points. The diagnostic is instantaneous even
when the archive is sparse. Pressure multiplication and the wind–pressure
gradient product happen before horizontal, vertical, or time reductions.

## Selection and geometry

Use the existing coordinate roles for maps, profiles, sections, reductions
and saved-time histories. Surface-pressure tendency has no vertical role.
The three vertically resolved fields support minimum and maximum over their
own native levels. The existing Gaussian area weights and saved-time weights
apply where the selected quantity and archive support them.

Interface fields retain σ = 0 and 1 on sigma and pressure axes. Fixed
sigma and pressure surfaces sample these fields linearly in σ within each
layer, consistent with the piecewise constant layer divergence. Fixed height
surfaces first invert the Simmons–Burridge hydrostatic column, treating each
layer as isothermal. Values below the local terrain are masked. The σ = 0
boundary has no finite height and is omitted from height profiles. For a
top-boundary map, the globe uses the highest full level as a finite display
shell. Full-level divergence uses the existing log-sigma interpolation,
sampled-level masks and nominal-sigma or hydrostatic placement conventions.
Archives without gravity expose sigma velocity and surface-pressure tendency.

## Verification

`tests/test_viewer_continuity.py` checks a closed-form degree-one flow on a
nonuniform column, a rest case, physical-budget closure, signs, masks,
interface placement, and nonlinear evaluation before weighted reductions.
Its CUDA test compares all four quantities directly with the PE solver's
product-grid fields and state-grid diagnostics for the same band-limited
state on matching Gaussian nodes.

`tests/test_viewer_continuity_browser.py` exercises the real Chrome Explorer:
native full-level and surface maps, a meridional sigma-velocity section,
a time–interface section, and the linked globe at σ = 0. The screenshots and
[selection metadata](cases.json) were captured from the same verified browser
session against the local Held–Suarez archive `hs-T42L20-prod-002`.

- [Horizontal mass-flux divergence map](01-mass-flux-divergence-map.png)
- [Surface-pressure tendency map](02-surface-pressure-tendency-map.png)
- [Sigma-velocity section](03-sigma-velocity-section.png)
- [Cumulative divergence time–interface section](04-cumulative-divergence-time-section.png)
