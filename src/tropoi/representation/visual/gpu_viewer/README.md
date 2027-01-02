# GPU viewer

`tropoi viewer` loads every saved state of a run (BVE, SWE or PE) into GPU
memory as complex64 and evaluates what the window shows from the stored
coefficients. There are four dimensions, and each has a physical and a spectral coordinate:

| Physical | Spectral |
|---|---|
| longitude | order m |
| latitude | degree n |
| vertical: σ, pressure, height or depth | vertical mode (not computed yet) |
| time | [frequency](#frequency) |

Each coordinate takes one role, wherever that has a meaning:

- horizontal axis;
- vertical axis;
- slice: held at one value, which you scrub or play;
- reduced (mean, min or max; over a spectral coordinate a sum), over its whole range or part of it.

Maps, meridional and zonal sections, Hovmöller diagrams, time–height
diagrams, profiles and series are all role assignments of a single GPU
evaluator. Along degree n and order m the stored coefficients themselves are shown:
power, or magnitude and phase. An order can also stand beside latitude, for the
[waves round each parallel](#waves-round-each-parallel). With temporal frequency the
same roles give maps of one oscillation, spectra, spectrograms and coherence.

Vertical modes are not computed yet, and choosing one says so. Degree has no meaning beside longitude, since the Legendre
function of a degree is another one for each order.

It opens a `.trop` capsule by streaming its arrays into GPU memory, without
unpacking it, and the directory of an unfinished or earlier run through
`viewer_manifest`, as `tropoi view` does. It never writes to either.

**Gridded quantities.** From a capsule it also shows surface and ground temperature, the
longwave and shortwave fluxes at the layer interfaces, and their net (downward positive).
They are saved values, not synthesised: axes are the native nodes, a slice takes
the nearest one, and time and the vertical are the quantity's own (depth for the ground,
σ interfaces for the fluxes, usually fewer times than the winds). Changing quantity keeps the nearest
time. Reductions follow the rules below, with depth weighted by layer thickness; a
vertical mean of the fluxes is refused, since interfaces have no thickness. Spectra,
the band, pₛ weights and blending between states do not apply. They are held as float32; an
array that would not leave enough GPU memory is left out, and choosing it says so.

```
tropoi viewer                 # choose among the runs under runs/ and docs/runs/ here
tropoi viewer DIR             # choose among the runs under DIR
tropoi viewer RUN [RUN ...]   # open the first; A steps through the others
```

The chooser opens at once and fills in while the manifests are read, the most
recently written run first; hidden directories are skipped and identical
copies are listed once. Type to filter by run name, path or model.

### Themes and saved images

The window is dark, and so is zero: nothing is the colour of the page, and strong values glow (`night`). `--theme instrument`
opens it in the greys it had before, where values about zero are near white in the middle.

S, or *Save PNG*, saves the plot with its title, axes, colours and the line above it, without buttons and panel, as ink on
white paper (`plate`), whatever the theme of the window. It goes to the current directory, or to `--out DIR`, and has the
pixels of the window: a larger window (`--size`) gives a larger image. Values, limits and lines are those on screen. Shift+S saves the whole window as it is.

| | `night` | `plate` | `instrument` |
|---|---|---|---|
| For | the window | saved images | the window, with `--theme instrument` |
| Zero of values about zero | the dark page | near white | near white |
| The least amount | the dark page | pale blue | dark violet; power: the dark plot |
| A greater amount is | lighter | darker | lighter |
| A sample without a value | grey | grey | grey |
| No such sample, as an order above its degree | dark grey | pale grey | the page |

### Opening on a selection

The command line can name the quantity and the role of each coordinate, so the window opens on
any selection its role buttons can make:

```
tropoi viewer RUN --quantity geopotential --slice time=5T_sid
tropoi viewer RUN --quantity u --x latitude --y vertical --mean longitude
tropoi viewer RUN --quantity eddy_heat_flux --x latitude --y vertical --mean longitude --mean time=21:120
tropoi viewer RUN --quantity temperature --anomaly --slice vertical=0.85
tropoi viewer RUN --quantity temperature --x time --y vertical --slice latitude=30 --slice longitude=-90
tropoi viewer RUN --quantity kinetic_energy --x degree --sum order
tropoi viewer RUN --quantity v --x order --y latitude
tropoi viewer RUN --quantity zeta --slice frequency=2.4T_sid --mean time=420:600
tropoi viewer RUN --quantity zeta --x time --y frequency --window 16T_sid --slice latitude=60 --value power
tropoi viewer RUN --quantity temperature --value signal --sum frequency=1.6T_sid:3.3T_sid --window 20T_sid
tropoi viewer RUN --quantity temperature --frequencies 2
```

| Option | Role |
|---|---|
| `--quantity Q` | what is shown, by its identifier (`temperature`, `zeta`, `wind_speed`, ...); an unknown one lists those of the run |
| `--anomaly` | the quantity less its mean round each parallel ([zonal anomalies](#zonal-anomalies-and-eddies)) |
| `--x C`, `--y C` | an axis, or part of it: `time=0:24`, `time=2T_sid:5T_sid`, `latitude=0:60`, `longitude=150:-120`, `height=0:30km` |
| `--slice C[=VALUE]` | a slice, at its usual value or the one given |
| `--mean`, `--min`, `--max` `C[=FIRST:LAST]` | a reduction, over the whole coordinate or a range |
| `--sum C[=FIRST:LAST]` | the sum of power, or of the signal, over `degree`, `order` or `frequency`; the last takes a range of periods |
| `--value V` | what is shown of a spectrum or of frequencies: `power`, `magnitude` (with phase), `coherence` or `signal` |
| `--window T` | the length of the windows of time that frequencies are found in (`16T_sid`, or a number of states) |
| `--detrend` | removes the mean and the straight-line trend of each window first |
| `--frequencies N`, `P%` | the whole run rebuilt from its N strongest [frequencies](#fewer-frequencies), or P per cent of them, and its mean |
| `--point LAT,LON` | the point that `coherence` is with |
| `--lines [WHICH]` | [lines over the plot](#lines-over-the-plot): the quantity's own, `flow`, `mass`, `wind` or `overturning` |
| `--sides C=FIRST,LAST` | the sides of the plane of a [streamfunction](#vertical-motion-and-streamfunctions), each `open` or `closed` |
| `--log-vertical` | a logarithmic axis of σ or pressure |

`C` is `time`, `frequency`, `vertical`, `latitude` or `longitude`; `pressure` or `height`, in place of
`vertical`, shows the quantity on surfaces of constant pressure (`--slice pressure=250hPa`) or
geopotential height (`--slice height=5km`); `degree` and `order`, in place of the last
two, open the spectrum, and `order` with `latitude` the waves round each parallel. Every option that names a coordinate, but `--x` and `--y`, can be repeated.

- A time is a saved state (`24`, or `-1` from the end) or the exact time of one, with a [unit](#units-of-time)
  (`5T_sid`, `5T_sol`, `12h`, `3600s`, `2earthd`). The vertical is in σ, in metres of depth for the ground, or in hPa for
  the levels of another model (`--slice vertical=250`); a pressure is in Pa, or in the unit written after it (`hPa`,
  `kPa`, `mbar`, `bar`); a height is in m, or in `km`; angles are in degrees.
- A frequency is given by its period (`frequency=2.4T_sid`, `frequency=0.5T_sid:10T_sid`) or is the `mean`; along degree or order a negative
  one is westward.
- With `--x` or `--y`, every coordinate not named is a slice, so `--x latitude` alone is a line.
  Without them the usual map (or spectrum) keeps the axes that are not given another role.
- What the window would refuse is refused here, with the same reason. For a run named on the
  command line this happens before any data is loaded, except for a pressure or height the
  run never reaches, which takes its surface pressure or its levels' geopotential to know.
- With several runs the selection is the first one's; A carries its roles to the others.

### Units of time

Times are written in sidereal days of the planet, from the rotation that the run records. The menu beside the time
changes the unit: mean solar days, from noon to noon, where the run records a star that goes round the sky; orbits where an orbital period is on record, hours, seconds, or Earth days of 86 400 s, which are always called that.
A run that records no rotation, or does not rotate, is shown in seconds, and the menu says why. The choice changes what is
written and nothing else.

A typed time needs its unit: `T_sid`, `T_sol`, `T_orb`, `earthd`, `h` or `s`. A bare `d` is refused, because it does not say
whose day it is. This is the viewer's own rule; other commands read times as before.

## Quantities

**Stored.** Every prognostic is shown as the archive stores it: ζ and δ; T and ln(pₛ / Pa)
for a primitive-equation run; the thickness geopotential anomaly φ′ for a shallow-water run.
Surface pressure in Pa is a separate, derived quantity: the exponential of the stored
logarithm.

**Elevation.** The height of the surface above the reference sphere. An archive does not
store it as a frame, because it does not change; it is rebuilt from what the archive does
hold, by Viewer 3.1's rules ([`terrain.py`](terrain.py)): the Williamson 5 cone from its
recorded shape, analysed on the run's own grid; a prepared terrain from its saved
coefficients, checked against the recorded digest; zero for a run without terrain. A terrain
whose coefficients were never saved (the `mountain` preset) is refused, with the reason.

**Geopotential Φ.** One quantity for both models: the work per unit mass that raises a parcel
from the reference sphere to where it is. On a σ level of a primitive-equation run it is the
model's own hydrostatic sum, Φₛ + R Σ Hₖⱼ Tⱼ. In a shallow-water run it is the free surface,
g (hₛ + h). Both are linear in the stored coefficients, so means fold as for temperature,
and Φ at a σ between two levels is linear in ln σ.

### Zonal anomalies and eddies

X shows the zonal anomaly of the quantity, X′ = X − [X], where [X] is the mean round the parallel at the same
saved state and level. The switch is also in the menus of the quantities and of longitude, and in `--anomaly`. It
stays on from one quantity to the next. The anomaly is taken first; slices, axes and reductions then
act on it as on any field.

- Of a quantity that is linear in the stored coefficients it is the field of the orders m ≥ 1, so nothing large is
  subtracted. Of any other (wind speed, pressures, density, saved grids), [X] is the plain mean of the native
  longitudes. A band of coefficients applies to the field first.
- It stays on native levels. On a surface of constant pressure or height a parallel can meet the ground, where it has no
  mean, so the plot goes back to σ and says so.
- Along degree or order there is no switch: the zonal mean is the order 0, and the band leaves it out.

Four quantities are formed of such anomalies, at each saved state and point, before any reduction:

| Quantity | `--quantity` | |
|---|---|---|
| Eddy momentum flux | `eddy_momentum_flux` | u′v′ |
| Eddy heat flux | `eddy_heat_flux` | v′T′ |
| Eddy kinetic energy | `eddy_kinetic_energy` | ½(u′² + v′²) |
| Eddy temperature variance | `eddy_temperature_variance` | T′² |

They are offered wherever a run stores what they need (a shallow-water run has the first and third) and take every role
and reduction of a field on σ, frequency included, but have no spectra of their own. A mean of them is the mean of the product, not
the product of the means: with `--mean longitude --mean time` they are the transient and stationary eddies together. With the
two winds and temperature they give the usual latitude × σ climate sections:

```
for q in u temperature eddy_momentum_flux eddy_heat_flux eddy_kinetic_energy eddy_temperature_variance; do
  tropoi viewer RUN --quantity $q --x latitude --y vertical --mean longitude --mean time=21:120
done
```

For a Held–Suarez run saved every 10 days, states 21 to 120 are days 210 to 1200, the window of the
[CPU figure](../HELD_SUAREZ_CLIMATE.md). Another model's output has anomalies of its saved fields, but not these products.

### Vertical motion and streamfunctions

A run stores no vertical velocity. These quantities are formed on the GPU from its saved states, for any primitive-equation run
([`columns.py`](columns.py), [`planes.py`](planes.py), where the equations are):

| Quantity | `--quantity` | |
|---|---|---|
| σ̇ | `sigma_dot` | from continuity, by the solver's own sums; at the layer interfaces, 0 at the top and at the ground |
| ω = Dp/Dt | `omega` | at the levels |
| w = Dz/Dt | `vertical_velocity` | the rate at which the air rises in geopotential height, slopes included: ∂z/∂t + V·∇z + the part of σ̇ |
| Ψ | `mass_streamfunction` | the meridional mass streamfunction: the northward mass flux above each σ, through the whole circle |
| ψ of the mass flux | `flux_streamfunction` | of the solenoidal part of the flow in the plane of the plot |
| ψ of the wind | `wind_streamfunction` | the same without the weight pₛ/g |

- **∂z/∂t** needs the heating, which is not saved, so it is found from the states beside the one shown. The line above the plot says how
  many there are to a solar day and how much of a daily cycle that catches. With fewer than two in each day the term is left out, and
  the line says so. In a mean over time on σ it is exact: the difference of the ends. On pressure or height
  the place of a sample in the column changes from state to state, so the mean is that of each state's own value, under the same rule. Waves shorter than a day are caught less well than that
  figure: over one sol of a gray Mars run in its spin-up, the rms error of the term was 48 % of it with 4 states a day in the middle of the column, 27 % with 8 and 13 % with 24
  (`circulation` of the checks, against states 6 minutes apart).
- **A mean over time** of σ̇, ω, w or Ψ is as fine as the run while that takes a few seconds (`display.MEAN_BUDGET`). Beyond that it has
  fewer samples, and the line below the plot says that it is coarser than the run; a shorter range of time brings the resolution back.
- **Ψ** is the classical diagnostic, always latitude by the vertical and always of the whole circle. The product pₛv is averaged, at each
  time before any mean. Its value at the ground is the net flow through the parallel. It is shown, not forced to 0.
- **ψ in a plane** takes any two of longitude, latitude and the vertical as axes. The third is a slice (for a degree of longitude or latitude, or a unit of
  σ) or a range, over which the flow is integrated. The transports through the edges of a grid of cells are split by Helmholtz, and ψ belongs to
  the part without divergence. The other part is where air enters or leaves the plane, and it can be large: a slice
  of longitude cuts through winds that blow across it. "Solenoidal" depends on what counts as a length; here a dφ, a cos φ dλ and
  H dσ/σ, with one scale height H for the run. The line above the plot names the open sides.
- **Sides.** At a closed side no solenoidal flow crosses; an open one it is free to cross. The top and the ground start closed, the
  cuts of a range open. A pole is always closed, and a whole circle has no sides. The menus of the lines and of the coordinates change them, and `--sides vertical=open,closed`.
- Choosing Ψ or ψ on a plot that is no such plane changes the axes, and says so; the next quantity gets the earlier ones back.
- On pressure or height, σ̇, Ψ and ψ stand where their σ surfaces lie. ψ is found on σ.
- None of the six has a spectrum, and Ψ and ψ have no zonal anomaly.

```
tropoi viewer RUN --quantity mass_streamfunction --mean time=21:120 --lines                    # the Hadley cells
tropoi viewer RUN --quantity vertical_velocity --x longitude --y height --slice latitude=18.65 --lines flow      # over Olympus Mons
tropoi viewer RUN --quantity u --x latitude --y vertical --slice longitude=30 --lines mass
```

## Lines over the plot

O draws lines over the colours, and J, or ▾ beside the button above the plot, chooses which. They are off by default. Each quantity has
lines of its own ([`overlays.py`](overlays.py)):

| Quantity | Lines |
|---|---|
| Vorticity ζ | contours of the streamfunction ψ = ∇⁻²ζ, with arrows: the rotational wind runs along them, larger ψ on its right |
| Divergence δ | streamlines of the conservative wind ∇χ, with χ = ∇⁻²δ |
| Geopotential Φ | contours of the geopotential height Φ/g, labelled in km |
| ln pₛ | isobars, labelled in hPa (bar from 10 bar up) |
| u, v, wind speed, σ̇, ω, w | streamlines of the wind in the plane of the plot |
| Ψ and ψ | their own contours, with arrows along the flow |

These can be drawn over any quantity on σ levels, pressure or height:

| `--lines` | |
|---|---|
| `flow` | streamlines of the wind in the plane, on a map or a section |
| `mass`, `wind` | contours of ψ of the mass flux or the wind in the plane |
| `overturning` | contours of Ψ, on latitude × vertical, whatever the longitude of the colours |

The interval of the contours is a round number chosen from the range of a few saved
states, so it does not change while time plays; the line above the plot states it.
Contours of Φ and ln pₛ are those of the field the colours show.

A streamline is tangent to the wind of the one instant shown: it is not the path of a parcel.
The lines start from 450 fixed positions and are traced again in every frame, so they bend with
the wind and do not jump. On a map of the whole sphere each is about 30° long, shorter in nearly calm air, and ends
at a pole or where it runs into a calm point. On a section, or a map of a part, they are traced on the picture itself: v or u along the
horizontal axis and σ̇, ω or w along the vertical one, each at the scale of its axis. The slopes are therefore as steep as the picture is stretched.
They end at the ground and at the edges. The light on a line moves downstream, faster where the
wind at its starting point is stronger; it keeps moving while time is paused. While streamlines are
drawn, time is blended between saved states as with I, without which they would step from one state
to the next.

The lines ζ, δ, Φ and ln pₛ have of their own are drawn on maps of latitude × longitude only. ψ and the winds follow a mean over time or σ
but not a minimum or maximum; the button says why when there is nothing to draw.

## Requirements

- An NVIDIA GPU and its driver.
- The `viewer` extra: `uv sync --extra viewer` in a checkout installs pyglet, CuPy and,
  on Linux, the CUDA libraries ([Install](../../../../../README.md#install)).
- A desktop session. On Windows it runs natively, without WSL, with the CUDA Toolkit 11.8.

All of this is checked before any data is read, and everything missing is listed at once.

Under WSL, the command selects Mesa's D3D12 driver (`GALLIUM_DRIVER=d3d12`)
unless that is already set, because WSLg's OpenGL otherwise runs on the CPU. CUDA
libraries installed by pip are found without `LD_LIBRARY_PATH`
([`numerics/cuda_libraries.py`](../../../numerics/cuda_libraries.py)).

## What it does not cover

`tropoi view` (Viewer 3.1) remains the way to see these:

- mass-flux divergences and the surface-pressure tendency;
- surface and ground temperatures of a run directory (a capsule has them here);
- recorded series;
- the elevation of the ground on a globe, and airless runs.

## Window

The smallest window is 1360 × 760, which is also the default (`--size` makes a larger one). A longitude–latitude map is exactly 2:1;
every other plot fills the room there is.

- **Quantity:** at the top left, by symbol, name and unit. Its menu lists every quantity and finds one as you type its name or
  symbol; what the run does not have is dimmed, and says why.
- **Title:** the axes, and below them what the values are: the field itself, a field rebuilt from some of its coefficients,
  periods or [frequencies](#fewer-frequencies), power, complex numbers, or coherence. The line above the plot says what every other coordinate does and which contours and lines are drawn.
- **Buttons above the plot:** what is shown of coefficients or oscillations, or the lines of a map; continuous colours or
  filled contours; how the limits are chosen; the run, with its record.
- **Colours:** to the right of the plot, with the two limits at their ends, which can be typed. Complex values have two bars, for magnitude and
  argument (0 to 2π). A quantity with very large or small values is shown in a power of ten of its unit, for
  example 10⁻⁵ s⁻¹, on the limits, the ticks and the contour labels alike. What you type is read in that unit too.
- **Slices:** below the plot, a row for every slice and reduction: play button, value, slider. Above the slider of a frequency stands the
  spectrum of the plot.
- **Timeline:** the lowest row is that of time while time is a slice or reduced, otherwise that of the slice played last. It has the step and
  play buttons and the unit of time. The speed is that of the slice played last, whose icon stands beside it when it is not the timeline's.
- **Panel:** the globe, the orbit and the eight coordinates, each with what it does. "Planet" (U) folds it away and gives the plot its room.
- **Last line:** what the last action has to say; otherwise how the plot was sampled. "Fewer frequencies" stands in it.

**The eight coordinates.** Click one for its menu: its role, and its range, window or unit. ⇄ exchanges a coordinate for its partner,
which takes over its role. Order takes longitude's place alone, and latitude stays as it was. Degree brings order along, and longitude brings
latitude back; the one you did not ask for keeps the axis its partner had, or enters as a sum or a mean. A slice keeps its value while its coordinate is away, and returns to it. A spectral slice that appears for the first
time says at which value it starts. D switches both horizontal dimensions at once, between the map and the spectrum, each view with the roles it had.

**The globe** shows where on the planet the plot is: the map on its shell, the parallel, meridian or place of a
section or a slice, a section as an upright wall, or, for spectra, the shape of a harmonic. Where the plot covers many harmonics, the one shown is an example and says so.
Heights above the surface are exaggerated. Drag it to turn it, ↺ turns it back; a click moves the slices of latitude and longitude there,
or the point of coherence. "Field" takes the values off it. The substellar point and the terminator are drawn where the run records its star.

**The orbit** is that of the run's own record, seen from the north and not to scale, with the phase counted from t = 0. A run
without one says "No orbit is on record"; nothing is assumed.

H shows the keys, beside their controls where these are in sight.

**Coordinates.** Each kind of coordinate has one icon and one colour wherever its label is: on an
axis, in the rows below the plot and in the panel.

| Coordinate | Icon | Colour |
|---|---|---|
| Longitude | a circle with two meridians | yellow-green |
| Order m | a circle cut in sectors | yellow-green |
| Latitude | a circle with two parallels | coral |
| Degree n | a circle in cells | coral |
| Vertical: σ, pressure, height or depth | three stacked arcs | violet |
| Vertical mode | an upright wave | violet |
| Time | a clock | near white; on paper near black, and the others darker |
| Frequency | a wave | amber |

The icon carries the identity, so they can be told apart without colour; it stays upright on the
turned label of the vertical axis. The colours are never used inside the plot, where colour is a
value. Icons are in [`icons.py`](icons.py), colours in [`theme.py`](theme.py).

**Ranges.** The menu of a coordinate on an axis has two knobs for the part that is shown; saved grids show the whole.
A range stays with its coordinate from one role to the next, as that of time does, and the line above the plot names it. A reduced σ, latitude or longitude has them too: the mean,
minimum or maximum covers only the native samples between them (ends
included), and the coloured part of the slider shows which. The row gives the
count, e.g. "33 of 64 nodes". A longitude range runs eastward from the
first knob to the second and wraps across 180° when the second is further
west, so W, which swaps the ends, turns the day side (−90° → 90° E, on Ben 2)
into the night side (90° → −90° E). Latitude ends snap to whole degrees and
longitude ends to 5°. R gives the selected coordinate its whole range back. Buttons beside the
range (↔ and "All") do the same.

**Vertical means.** A σ mean is weighted by each layer's thickness Δσ
between the archive's interfaces; for one column this is the mass-weighted
mean, since dp = pₛ dσ. The two knobs give an arbitrary σ interval: a layer
cut by an end counts with the part inside, and N snaps the knobs to
interfaces. M draws a field smoothly along σ (linear in ln σ between full
levels, as for a σ slice) instead of one cell per layer; it changes the
display, not the values.

**Pressure and height.** The menu of the vertical (or Z) puts pressure or height in the place of σ, for a
slice or an axis. The slice stays at about the same level of the run's typical column. The values are those of
[`pe_surfaces.py`](../../diagnostics/pe_surfaces.py), computed for each sample of the plot:

- Height is geopotential height, Φ/g with the run's constant g and measured from its reference sphere, not
  geometric height.
- Values are linear in ln σ between two levels: those around σ = p/pₛ, or those whose geopotentials enclose gZ
  in the column. A level stands at the σ of its
  hydrostatic pressure, not at the middle of its layer. Nothing is extrapolated.
- **Two masks.** Brown is below the ground (p > pₛ, or Z below the elevation). Grey is above the highest
  level, or between the lowest one and the ground. The pressures and heights offered go from the highest
  level to the lowest over the whole run, so each has values somewhere in it.
- **Order.** A mean, minimum or maximum over time, latitude or longitude is taken after the interpolation
  to pressure or height, and the line above the plot says so. The other order gives other numbers. A
  mean has a value only where every sample has one; a minimum or maximum is over the samples that have
  one. Where the result has none, it is brown if any sample is below the ground.
- **What stays on σ.** Vorticity and divergence do, because the run's are derivatives along σ
  surfaces. Fluxes at layer interfaces do too, and so do spectra. Pressure is not offered on pressure, nor
  geopotential on height: each is constant there. The choice returns with the next quantity that has it.
- There is no mean, minimum or maximum over pressure or height, and no pₛ weighting: both belong to layers.
- Wind speed, kinetic energy and density are formed from the interpolated wind and temperature. The band
  of coefficients applies to the field, never to the surface pressure or geopotential that
  places it.
- Geopotential, pressure and density take their limits from each frame by default: over the whole column
  their change with height hides the pattern. O draws contours of geopotential height in km on a pressure
  surface, and isobars on a height.

**Depth.** Ground temperature has depth in metres, at the layer centres and interfaces the run records, and no
other choice; nothing else has depth. A run that does not record its layers says so in place of the quantity.

**pₛ weights.** P weights the horizontal means by surface pressure:
⟨pₛX⟩/⟨pₛ⟩ on the native samples, the mass-weighted mean on a σ surface or
of a column. A time mean is then the time mean of each state's ratio. It is offered for
quantities on σ levels and refused next to a horizontal minimum or maximum.
A time mean then synthesises every state in range (seconds over 960
states; the window says so).

**Band.** The sliders in the menus of degree and order choose the degrees n and orders m whose coefficients
enter synthesis (of ζ and δ for the winds); B restores all of them. A band
of m = 0 alone is the zonal mean; complementary bands add up to the field.

**Spectra.** D switches latitude and longitude to degree n and order m. Each
domain keeps its own roles and track. A wavenumber can be an axis, a slice, or
reduced: a sum, minimum or maximum over n or m (of power). E switches
between:

- *power*, the coefficient's share of the global mean square: w_m |c|²/4π
  for orthonormal harmonics, with w_0 = 1 and w_m = 2 for m > 0, so the sum
  over every (n, m) is the area mean of the field squared. Kinetic energy
  uses ½ a²/(n(n+1)) (|ζ|² + |δ|²), whose sum is the area mean of ½|V|².
  Time and σ means are means of the power;
- *magnitude and phase*: c √(w_m/4π) as opacity (magnitude) and hue
  (arg c). Means over time or σ are means of the coefficients; there is no
  sum over n or m, and no phase of kinetic energy.

G switches between a logarithmic and a linear scale. The band limits which
coefficients are shown. Spectra exist for temperature, ζ, δ, log surface
pressure, layer-thickness geopotential and kinetic energy; u, v, wind speed
and the pointwise quantities have none and are refused. On an archive whose
retained truncation is below the stored degree (Ben 2 run C: 21 of 22), the
higher degrees are zeros: they are neither loaded nor drawn, and the axes end
at the retained truncation.

Axes along n and m are logarithmic, but for the order beside frequency ("Order and frequency" below). 0, which has no logarithm, keeps a cell of its own before 1: it holds
the mean over the sphere (n = 0) or round each circle of latitude (m = 0). The wind has no degree 0, so the
energy starts at 1. Above a spectrum by degree are the wavelengths 2πa/n. In the picture of power by n and m,
weak coefficients fade into the plot, masked ones are grey, and places with m > n are left empty.

**The cascade.** Kinetic energy by degree, summed over m, has three panels on one axis
([`cascade.py`](cascade.py)):

- the energy of each degree, the part of it in the divergent wind, and faintly behind them the saved states
  before it (below). On the logarithmic scale two dashed lines have the slopes
  n⁻⁵ᐟ³ and n⁻³. They are guides placed at a fixed height, fitted to nothing;
- the flux Π(n) of kinetic energy through each degree at the time shown: up and orange to smaller scales, down
  and blue to larger ones;
- the same flux through the whole run, in the same colours. A line marks the time shown, or two the ends of a
  mean.

**Earlier lines.** "Earlier" above the plot sets the faint lines behind the energy: whether there are any, how many (up to 30), how far
apart and in which unit, and whether each is the nearest saved state or the mean of the states in the interval around that time. By default they are 7, one
sidereal day apart. The plot says how many the run has.

Both flux panels have a square-root scale to the largest |Π| of the run at that level, which stands above
them. The flux is that of [`diagnostics.energy_flux`](../../diagnostics/energy_flux.py): advection by the
rotational wind alone, without the divergent wind, vertical advection or conversion from potential energy.
It takes every stored coefficient whatever the band. Between two saved states it is the flux of the blended
vorticity, and over a time mean the mean of the states' fluxes. A mean over σ, or a minimum or maximum, has
none. The CPU computes it: the state shown at once, the rest of the run in a thread. Nothing is stored.

### Waves round each parallel

On a parallel φ a field is a Fourier series in longitude, Σ w_m Re(G_m(φ) e^{imλ}), with w_0 = 1, w_m = 2 for m > 0 and
G_m(φ) = Σ_n c_nm P_nm(sin φ). Order beside latitude shows its terms, evaluated from the stored coefficients at any latitude:

- *power*: w_m |G_m|². Its sum over m is the zonal mean of the field squared. For kinetic energy it is ½ w_m (|U_m|² + |V_m|²);
- *magnitude and phase*: √w_m G_m, as opacity and hue.

A mean over latitude has Gauss weights. That of the power of order m is the sum over degree of the spectrum's power at that m. A mean of
the complex value is a mean of G_m; its minimum, maximum and sum are refused. This view exists for every quantity that is linear in the
coefficients, so for u and v too, which have no spectrum by degree, and for the elevation. Wind speed, pressure and density are not linear in them, the
gridded quantities have no coefficients, and surfaces of constant pressure or height mix them from place to place: these are refused, with the reason.

An order m > 0 vanishes towards the poles as cos^m φ (for u and v as cos^{m−1} φ, so m = 1 of the winds does not), which is why the picture narrows towards both poles. On a logarithmic scale
the colours cover five decades below the largest wave with m > 0, and whatever is weaker has the last colour. Only orders without data are grey.

### Frequency

F, or ⇄ between time and frequency, adds temporal frequency to the plot and takes it away again. It is
given by its period. The values are then those of the oscillations of the quantity in a window of time, and of its mean there;
nothing is removed from it first. The role of time says where the window is:

| Time | Windows | With frequency as a slice | With frequency as an axis |
|---|---|---|---|
| mean | the whole range, or shorter ones that overlap by half (two of them by more, if they are longer than half the range) | a map of one oscillation | its spectrum against latitude, σ, ... |
| slice | one, which slides through the run as time plays | how the map changes | how the spectrum changes |
| axis | up to 240 along the axis | when that oscillation is present | a spectrogram |

The slider "Window" in the menu of frequency sets the length; "Automatic" is the whole range, or an eighth of it where there must be
several or they move. A longer window tells closer frequencies apart, and a shorter one tells better when they are present. E switches
between the values:

- *magnitude and phase*: a sinusoid of amplitude A gives A, drawn as opacity, and its phase, drawn as hue. The phase is
  that at the middle of the range of time, for every window, so an oscillation that keeps its period keeps
  its colour;
- *power*: the variance that each frequency of the window contributes. Its sum over frequency is the variance of the
  tapered values about their mean;
- *coherence* with a point: how constant the phase and the ratio of amplitudes to that point are from window to window, from
  0 to 1, drawn as opacity, and the lead over the point as hue. A click on the plot moves the point. It needs three windows
  or more. The line above the plot gives the level that unrelated noise passes one time in twenty;
- *field* (`signal` on the command line): the quantity itself, in its own units, with only the periods of a range in it (below).

G switches power and magnitude between a logarithmic and a linear scale. Limits on the logarithmic one go down to 10⁻⁵ of the largest.
Playing the frequency goes through the periods with the map on screen; the spectrum above the slider, which
is of the same plot, shows where there is something to see. It is drawn as power times frequency, so that equal
areas are equal variances, up to periods of T / 2.

**What a period is.** With T the length of the window and Δt the interval between saved states, a period is one of these, and the
viewer marks which:

| | Periods | Marked |
|---|---|---|
| native | T, T/2, T/3, ... to 2Δt. What the window measures: a sum of power over them is the variance | a tick with the period; "native 50 of 360" |
| between two native ones | any other from T to 2Δt. A true value of the transform there, but not another independent one | "between native 50 and 51" |
| fitted | above T to 2T: less than a cycle was seen, and a sinusoid is fitted to it | "fitted", past a gap in the slider and a line on an axis; with east and west, the cells between lines beside the mean |
| mean | the constant part | "mean", past another line |
| hidden | native, but outside the range chosen for an axis | "slower" and "faster", cells of their own; "rest" with east and west |
| unresolved | above 2T, and below 2Δt | nowhere: the saved states cannot tell |

*Snap* (N) keeps a slice of frequency, moved or playing, on the native periods, the mean and the fit at 2T: the ones an axis has a cell for.
Without it the slice is evaluated at exactly the period chosen. Degree and order are whole numbers in either case, since there is no
harmonic between two. A slice of latitude or longitude is evaluated from the coefficients exactly where it is, so no place is more native than another.
In time the counterpart is "Blend states" (I): without it the plot shows saved states only.

**Beyond a range.** An axis of power with a limited range has a cell at each end for the native periods it leaves out, with
the sum of their power in the same windows. With the sum of power over the range they add up to the variance, and so with the cells of the
range, unless T is one of them: an axis shows more there than its own share. They hold neither the mean nor the
fit, and there is none where nothing is hidden. The limits of colour are those of the periods in the range. The
line above the plot gives their number, their share of the variance and, where there is room, how far they reach: "to 2.04 sidereal d" is the end of what was saved, not of what there is.
Beyond an eastward range lie all the westward periods too. A mean or a fit outside the range has no cell; only the range says so.
Magnitudes and coherences do not add up, and have no such cells. Such an axis takes as long to compute as the whole one.

**The signal of a range of periods.** Choose "Filter: rebuild the field" in the menu of frequency, and the periods with the ends of its range. The plot is the quantity as
the sum of those periods alone, with time as a slice that plays or as an axis:

- Each moment is the middle of its own window, whose tapered transform is cut to the range and put back there. So the states of the first and last
  half window have no signal: there is nothing on one of their sides. The window is an odd number of states.
- The signals of ranges that share no period and leave none out add up to the saved states, mean included. The mean belongs to a range that reaches it.
- The edges of a range are not sharp. With native periods T/j, a steady oscillation at the outermost one kept has 0.75 of its amplitude,
  the next one outside it 0.25, and those further in or out all or nothing. A longer window has sharper edges, and blurs in time what comes and goes.
- Neither a constant nor a straight-line trend enters a range without the mean. A trend that bends does, at the slowest periods.
- Every saved state is read, never one in several. Along an axis of time with fewer pixels than states, a range too fast to be drawn is refused, not drawn as a slower one.
- Values are of single precision, so a narrow range of a quantity with a large mean loses digits: of ln pₛ over 9 states of the Ben 2 sample, a range
  4·10⁴ times smaller than the mean is off by up to 0.9%.
- It has means over latitude, longitude and σ, but no mean over time, minimum, maximum or lines over the map.

**The mean and the slowest changes.** The mean of the window has its own place, "mean", at the end of the slider, in a cell before the
logarithmic axis, or between east and west; `--slice frequency=mean` opens it. It is the plain mean of the saved states: with one
window, the map of the time mean. Its power is its square, and its phase is 0° where it is positive and 180° where it is negative. Limits of an axis are
those of the oscillations, so a mean far larger than they are, as of temperature, only fills its cell: its slice has limits of its own. So has a map of the magnitude of a period above T / 2.
Playing goes through the periods and leaves the mean out.

The longest period is twice the window: half a cycle. A trend, a run that settles and an oscillation longer than the run show there.
What the window can say of them is limited:

- Periods longer than T are not more independent frequencies. They overlap each other and T, and tell no closer periods
  apart. A sum over frequency leaves them and the mean out, and takes at every period only its own share; the values an axis shows from T / 2 up
  are not to be added.
- A constant is fitted together with each period, so the mean does not appear as an oscillation. A trend does: half a cycle
  fits a straight line almost as well.
- *Power* there is what the fitted oscillation explains of the variance. It peaks at the period of a lone slow oscillation.
- *Magnitude* is the amplitude the oscillation would have if that were its period. It grows with the period: an oscillation of period T and amplitude 1
  can read 2.9 at 2T. Noise reads 2.3 times as high at 2T as at short periods.
- The line above the plot says how much of a cycle was seen. Coherence has no chance level for periods above T / 2.

"Remove mean and trend" (T, or `--detrend`) removes from each window its mean and its line of best fit first, to isolate an oscillation from
a drift. The mean then has no place, and the longest period is T.

**Means.** The mean of the power over latitude, longitude or σ is the mean of the spectra. The mean of magnitude and
phase, or of coherence, is the spectrum of the mean: waves that travel round the circle vanish in it. The line above the
plot says which.

**East and west.** Along degree and order, and at a latitude for one order, frequencies have a sign: a wave e^{i(mλ − 2πft)} moves
east for f > 0. The variance of m = 0, which has no direction, is divided equally between both signs.

**Order and frequency.** With these two as axes, both are linear, and the ticks of frequency count cycles per unit of the
clock, eastward (E) and westward (W) of the mean. A wave that turns s times round the planet in that unit has f = m s. All
orders of a pattern that moves without changing its shape then lie on one straight line from m = 0, and a steeper line is a
faster pattern.

- The dashed lines are at round speeds. The number on each is in turns per unit of the clock. They are guides, not fits.
- The line under the plot describes the wave at the pointer: its wavelength on the equator, frequency, period and phase speed in
  turns, degrees and m s⁻¹. The speed in m s⁻¹ needs the radius, which the output of another model does not have here.
- m = 0 and the mean have no phase speed, and no dashed line reaches them.
- This is the speed of the crests, not of the energy. Orders that share a frequency lie on a level line: each has another
  speed, so together they are not one pattern moving round the planet.
- A wave faster than the saved states can follow is folded to a false frequency here too, and can look as if it moved the other way.

V, or "Linear axes and lines of one speed" in the menu of either axis, returns to a logarithmic order and ticks of periods.

**What it cannot tell.**

- Frequencies need states at even intervals, to a thousandth of the interval: times that a file rounds to whole seconds pass, and the
  phase is then wrong by 0.2° at most, or 0.4° in a part of the run. Where a run has others too, such as its last state or a second series of snapshots, frequencies use
  the longest even sequence without a gap, each state at its own time; nothing is interpolated. The states left out stay in every other
  plot. The menu of frequency lists them, the line above the plot counts them, and the terminal gives them all when the run is
  loaded. After a gap, or a change of interval, it is the part with more states that is used. A sequence needs 8 states: the fluxes of
  a run with a few snapshots have no frequencies, and the panel says so.
- An oscillation faster than twice the interval between saved states appears at a slower, false period. Nothing in
  the saved states shows that it does.
- Whether a slow change is a trend, or part of a cycle longer than the window. Both are at the longest periods.
- A peak in a single window has no estimate of its uncertainty.
- Quantities that are not linear in the stored ones hold up to 400 MiB of synthesised states; a plot that needs more is
  refused, with a way to narrow it.

There are no lines over a map, pₛ weights, minimum or maximum of magnitudes, or cascade with frequency.

### Fewer frequencies

"Fewer frequencies" in the last line (Y, or `--frequencies 2`) puts in place of every saved state the one rebuilt from the run's mean and its
strongest frequencies in time, and a slider above the timeline says how many: from one to all, on a logarithmic scale. It is not a
filter of one plot. The state itself is replaced, so every quantity, plane, reduction, line, spectrum and flux is formed of the rebuilt states as it
is of the saved ones, and time stays an axis, a slice that plays or a mean.

- **Which are kept.** All frequencies of the run are ranked once, in 7 to 10 s for 8025 states of Mars, while the window goes on. The rank of a frequency is the
  mean of its shares of three variances in time over the whole atmosphere: of the wind, as kinetic energy, of temperature and of
  ln pₛ (wind and φ of a shallow layer, wind alone of a barotropic one). That average is a choice of this viewer. One order serves all quantities, so the best few for one of them
  alone may be others.
- **What the row says.** How many of how many; the strongest by name, as cycles in an orbit or a solar day where they are that, else by
  period; the share of each variance they hold; and the room the coefficients of the kept frequencies would take, every row of the state in single precision, beside that of the saved
  states. The viewer does not write such a file, and still loads the whole run.
- **Shares are of the stored quantities.** What is not linear in them, such as kinetic energy or a maximum, has no share of its own there.
- **The window.** The series is over whole solar days and, as nearly as it can, whole orbits; at most 5 % of the states at the end are left out for that. Otherwise the
  orbit and the day would spread over the frequencies beside them. Nothing is tapered and no trend is removed, so every frequency together gives the saved
  states. A state after the window is the series continued, which repeats itself: it is not the state that was saved there, and the line above the plot says "series continued" wherever such a state is shown.
- **A trend, or a run that settles,** is not periodic, and spreads over many frequencies.
- **Limits** of the whole run are those of the saved states, so that the colours can be compared as the slider moves.
- **Slowest plot:** time by level. With 1000 or more kept of those 8025 states it takes about 3.5 s to follow a change on an MX110, and fills the card until another plot is shown.
- **Left as saved:** elevation, and what was saved at fewer times than the states (the plot then says "The field itself", and the row why), such as radiative fluxes of a few
  snapshots. Runs with fewer than 8 states at even intervals, and other models' files, have no ranking, and the button is dimmed.

**Other climate models.** The `.gcm` files that `tropoi import-gcm` makes have frequencies too, from their values on
their own grid: no waves by order, because there are no coefficients, and no mean over levels. The files do not hold vorticity;
the winds, temperature and outgoing longwave show the same oscillations. To compare models, open them together:

```
tropoi viewer runs/<run>.trop exocam.gcm um.gcm --quantity u --slice pressure=250hPa --x frequency --y latitude --mean longitude --mean time
```

The arrows beside the name go from one to the next, which opens at the same pressure, latitude, longitude and
period. A model level has no single pressure, so the nearest one is taken by its mean pressure, which is on screen. The height is kept from
a run in σ too; from one run to another in σ, each opens at its middle level.

**Plots.** The number of axes decides the plot:

- two: a field, as a colour map or as contours;
- one: a line. On x it is a series; on y it is a profile, with the
  coordinate on y and the value on x, as in Viewer 3.1;
- none: the single value.

**Dragging.** A coordinate's label, or its name in the panel, can be dragged to another place. The
places are outlined, and the line above the plot says what letting go gives.

| Dropped on | Result |
|---|---|
| an axis, or the track | takes the place, and the coordinate that was there takes its role |
| the label of another slice or reduction | the two swap roles |
| elsewhere in the slices row | a slice |
| anywhere else, or Esc | nothing changes |

A drop is a list of clicks on the buttons below ([`drops.py`](drops.py)), tried on a copy of the state
first. One that a role does not allow changes nothing and says why. A slice that takes the track by a
drop waits to be played. A press that moves less than 4 pixels only selects the coordinate.

Choosing x or y swaps roles with the coordinate that held it. Any other role
leaves the axis empty. Choosing slice on a slice changes nothing. A quantity without a vertical coordinate ignores the
vertical's role, which returns with the next quantity that has one.

**Playback.** Playing is something done to a slice. One slice has the playback
track: the one played last or, before any has been, the first in the panel's
order (time, vertical, latitude, longitude). Its row in the panel says "on track". While any coordinate is a slice, one of them has
the track.

- ▶ beside a slice in the slices row gives it the track and plays it; the other slices keep
  their values. The large button and Space play or pause the slice that has the track.
- Moving another slider, selecting a coordinate or stepping it leaves playback alone.
- If the slice on the track is reduced, or becomes an axis nobody held, the most
  recently played of the slices left takes the track. If it takes an axis in use, the
  swap includes the track: the coordinate that leaves the axis has it.
- A track that changes hands this way is paused: a slice moves only once it is played.
- For a quantity without a vertical coordinate, the track of a vertical slice goes to
  another slice, if there is one. It returns, still playing, with the next quantity
  that has levels, unless another slice was played meanwhile.

**Sigma scale.** Linear by default: cells are bounded by the archive's layer
interfaces, as in the Viewer. Logarithmic is optional. The slider and
playback of sigma follow the same scale. The scale is display only: a slice
at constant sigma is always interpolated linearly in ln σ.

**Contours.** Filled bands with a line and labels at every multiple of the
interval; the colour bar shows the same bands. A label sits in a gap of its line, on the
field's own colours. A map that carries its own lines (O) is labelled with those only. An empty interval field picks
a round step (1, 2, 2.5 or 5 × 10ⁿ) giving at most 12 bands. More than 200
levels are never drawn: a finer interval is coarsened, and the window says so.

**Maps of colours.** The map says what kind of quantity it shows ([`theme.py`](theme.py); each quantity names its own in
[`catalog.py`](catalog.py)):

| Values | `night` | `plate` | `instrument` |
|---|---|---|---|
| about zero: ζ, δ, φ, u, v, net flux, u′v′, v′T′, any zonal anomaly, the signal of a band | pale blue, blue, dark at zero, orange, pale orange (1.3) | blue, near white at zero, red (1.4) | as `plate` |
| amounts: wind speed, kinetic energy, ½(u′² + v′²), T′², one-way fluxes; power and coherence | dark, blue, pale cyan (1.4) | pale to dark blue (1.3) | dark violet, green, yellow (1.3); power and coherence fade into the plot |
| mass and depth: ln pₛ, pₛ, p, ρ, Φ, h | dark to pale green (1.3) | as `night` | dark to pale blue (1.3) |
| argument of complex values | red at 0, green at 2π/3, blue at 4π/3, soft and light (1.5) | the same, a little darker (1.7) | the same, strong (1.8) |
| temperature: T, Tₛ, T_g | dark violet, orange, pale yellow (1.4) | as `night` | as `night` |
| elevation: hₛ | dark brown to cream (1.3) | as `night` | as `night` |

In brackets is the evenness: the largest over the smallest colour step in OKLab across 16 equal steps of value, where 1 is perfectly
even. The two signs have nearly the same lightness at the same distance from zero. A greater value is lighter, but for amounts on
paper, where the ink gets darker. Mass and depth are green where amounts are blue, so the two are not taken for each other. Every argument has one
lightness in a theme, so that equal magnitudes look equally strong; its red, green and blue are those that exist there, and its hue
still moves a little faster in some sectors. Magnitude is the strength of the hue over the page (over near white in `instrument`), and its bar shows the
three hues side by side.

The modules name a colour by its role, which [`theme.py`](theme.py) looks up in the theme in use when something is drawn. Saving draws
the plot once more in the other theme, in the window's hidden buffer, from the same selection and limits.

**Limits.** These set the colours of a field and the value axis of a line.

- *Whole run:* the range over all values of the slice that has the track. For a field this is
  12 coarse samples (48 of a frequency), so an unsampled extreme can saturate. For a line it is
  every saved state or native level, unless that exceeds 16 M samples. A plot without a slice has nothing
  that moves: its limits are its own.
- *This frame:* the range of each frame.
- *Manual:* the typed minimum and maximum. Typing either one selects this
  mode; clearing one returns to *Whole run*.

Click a number field and type; Enter, Tab or a click elsewhere applies it, and
Esc cancels. Limits and interval are remembered per quantity, and apart for its spectrum, also when
the archive changes. On a log scale they are powers of ten: −12 is 10⁻¹².

| Key | Action |
|---|---|
| Space | Play or pause the slice that has the track |
| ←/→ | Step the selected coordinate (Shift: 10 steps) |
| ↑/↓ | Select a coordinate (or click its name) |
| Q / Shift-Q | Next / previous quantity |
| A / Shift-A | Next / previous archive |
| V | Axis of σ or pressure, or of order and frequency together: linear / logarithmic |
| C | Colour map / contours |
| O | The map's own lines: contours or streamlines |
| D | Domain: grid / spectrum |
| F | Frequency: on / off |
| T | Frequency: windows as they are / less their mean and trend |
| E / Shift-E | Spectrum or frequency: power / magnitude and phase / coherence; Shift: the signal of the periods, and back |
| G | Spectrum: logarithmic / linear |
| Z | Vertical: σ / pressure / height |
| M | Smooth colour map along σ |
| P | pₛ-weighted horizontal means |
| X | Zonal anomaly: the quantity less its mean round each parallel |
| B | Whole band of coefficients |
| K | Limits: whole run / this frame / manual |
| W | Swap the ends of a longitude range (the other side of the planet) |
| R | Whole range of the selected coordinate |
| I | Blend linearly between saved states (off by default) |
| Y | [Fewer frequencies](#fewer-frequencies): the run rebuilt from the strongest / the saved states |
| N | Snap: slices of σ to native levels, of frequency to the periods an axis has a cell for |
| L | GPU memory layout: strided / rearranged |
| +/− | Playback speed |
| S | Save the plot as a PNG on white paper; Shift+S: the whole window as it is |
| H | Show every key beside its control |

### Compact files

`tropoi compact RUN.trop` writes a small copy of a long run, and the viewer opens it as any other. It holds a few
functions of time in place of the saved states ([format](../../../../../docs/ARCHITECTURE.md#compact-files)) and sums them for
the times shown, so time, frequency, bands, means and every quantity work as before. Between two states the clocks are at that very
time, and the weather is blended.

What the copy lacks is said where the plot is: `Field rebuilt, 99.1% of T variance` beside the title, and `Reads low: …` for
energies, from which the weather left out is missing. Power, oscillations and eddies have the same note in the line under the plot.
`rebuilt state` stands beside the time of every state but the first and the last, which are exact. Each gridded array is read when it is first shown.

*Fewer frequencies* is for runs with saved states, and is off. `Layout` has nothing to rearrange. Nothing is read from the
run the copy was made from: to see the saved states, open the run.

## Rules

The selection rules are the existing Viewer's
(`representation/visual/selection.py`, `viewer_atmosphere.py`):

- **Reduction order:** longitude, latitude, vertical, time.
- **Ranges (an extension):** a reduction of σ, latitude or longitude may name
  `first` and `last` (σ or degrees). It then uses the native samples in that
  range, ends included: Gauss weights renormalised over the rows in range, a
  plain mean over the longitudes in range. The Viewer has no such rule, so
  results with a range are checked against the same samples reduced on the
  host (`tools/spectral_gpu_viewer/run.sh check`), not against the Viewer. Without a range, or with
  the whole circle, evaluation is unchanged.
- **Time mean:** cell weights `(t[i+1] − t[i−1]) / 2`, with mirrored ends.
- **Latitude mean:** Gauss weights on the native nodes. Refused when the
  archive's grid is not Gaussian.
- **Longitude mean:** a plain mean over the native longitudes.
- **Vertical mean (an extension):** Δσ-weighted between the archive's
  interfaces, over the whole column or the overlap with [first, last]. The
  Viewer refuses a vertical mean (it has no approved weighting rule), so this
  is checked against the same layers reduced on the host and against the
  column mean of pressure, pₛ(a + b)/2, not against the Viewer. Refused when
  the archive records no interfaces.
- **pₛ weighting, band and spectra (extensions):** checked against host
  references and Parseval's identity (`tools/spectral_gpu_viewer/run.sh check`); the Viewer has none
  of them.
- **Frequency (an extension):** in [`periods.py`](periods.py). For n saved states Δt apart and
  a Hann taper h: X(f) = Σ h x e^{−2πift} at f = j/(nΔt) up to 1/(2Δt), at 1/(2nΔt), or at any f between for a slice. Magnitude is
  2|X|/Σh and power 2|X|²/(nΣh²). Below 2/(nΔt), where the taper's responses overlap, magnitude is that of a and b in the least-squares fit of
  c + a cos 2πft + b sin 2πft with weights h (the floating mean of Zechmeister and Kürster 2009, A&A 496, 577), and power 2/3 of the weighted
  variance that a and b explain: both are the same as above from there on. Elsewhere c only keeps the mean from leaking between the window's own frequencies. Detrended, the states are taken
  less their mean and line of best fit, without the fit and from 1/(nΔt) on. Coherence is |⟨XR*⟩|²/(⟨|X|²⟩⟨|R|²⟩) over the windows, with R at the point.
  The chance level is 1 − 0.05^{1/(K−1)} (Goodman 1957; Carter 1987), with K the number of windows less what their overlap
  takes from it (Welch 1967). The signal of the frequencies j in B, at the middle state c of a window of odd n, is x̄ (if 0 is in B) + Σ_{j∈B} (2/n) Re[X_j e^{2πijc/n}],
  with X the transform of h(x − x̄), x̄ = Σhx/Σh and h(c) = 1. Power is reduced along the other coordinates after the transform, everything else before it. Checked against
  NumPy in double precision (`tools/spectral_gpu_viewer/run.sh periods`).
- **Waves round a parallel (an extension):** the Legendre sums of the synthesis, without its sum over m. Checked against NumPy's Fourier transform
  of the synthesised field in double precision, against its zonal mean square, and, averaged over latitude, against the power by degree
  summed over n (`tools/spectral_gpu_viewer/run.sh parallels`).
- **NaN:** min and max ignore NaN; a mean propagates it.
- **Sigma slice:** linear in ln σ between the bracketing full levels.
  Masked outside the outermost full levels.
- **Wind:** latitude is clipped to ±(90 − 1e-5)°.

A linear quantity has its means folded into the coefficients before
synthesis. This is exact, and only done while every earlier reduction in
the order is also folded. A longitude mean over the whole circle keeps only
m = 0. Over part of it, every order survives: each coefficient is weighted
by the mean of `e^{imλ}` over the longitudes in range, and the Legendre sum
becomes one real matrix product (two for u or v). Everything else is synthesised on the full sample
set and then reduced on the GPU.

### Differences from the Viewer

- **Axis resolution.** Latitude and longitude axes are sampled at pixel
  resolution (capped at 16 M samples per frame), not on the Viewer's 2°
  mesh.
- **Snapping.** Slices do not snap to native levels or periods by default.
- **Time.** Time can optionally blend between saved states (I).
- **SWE dry mask.** The SWE dry-cell mask is not applied.
- **Contours.** The colour map never averages between samples. Contours need a
  continuous field, so they interpolate linearly between neighbouring samples
  (in ln σ along the vertical, on either scale). The outer half-cells keep
  the edge sample's value.
- **Signed quantities with asymmetric limits.** Zero keeps the neutral
  colour here. The Viewer puts the neutral colour halfway between the limits.

## GPU path

A gridded quantity is indexed and reduced with CuPy, then drawn by the same display stage.
For a spectral one, each evaluation runs these stages on one CUDA stream:

1. `prepare` sums the time and vertical taps (CSR) of the stored
   coefficients and multiplies each by its band factor (1 or 0). For winds
   it maps ζ and δ to ψ/a and χ/a. For Φ the vertical taps are the hydrostatic
   weights, and the elevation is a second row that does not depend on the state.
2. `legendre` (or `legendre_wind`) sums over degree for each output
   latitude:
   - Scalars use orthonormal P_lm, computed in double and stored as
     float32.
   - Winds use ∂P/∂φ and P / cos φ, so `u = −∂ψ/∂φ + ∂χ/∂λ / cos φ` and
     `v = ∂ψ/∂λ / cos φ + ∂χ/∂φ` (divided by a).
3. `fourier` evaluates one longitude column per thread, with the phases in
   registers, and applies the quantity's pointwise function.
4. CuPy reductions run, then one display stage fills the RGBA image:
   - `present`: the colour map, through a colour table;
   - `resample`, `contour_shade` and `contour_labels`: the field at every
     pixel, its bands and lines, and one label position per 150 × 90 pixel
     tile. The CPU writes the label text into the same frame, so labels stay
     on their lines during playback;
   - `present_line`: a line plot, with other lines on the same axes behind it.

On a surface of constant pressure or height every sample can need another pair of levels, so nothing is folded into the
coefficients. The stages run for ln pₛ and for each level that can be needed, and `on_pressure`
interpolates between them before any reduction. For a height they also run for the geopotential of those
levels, and `on_height` searches each column for the two around it. [`surfaces.py`](surfaces.py) picks those levels from
bounds on ln pₛ in each state: its extremes on a grid, widened by how far a field of that degree
can go beyond them between the nodes (Bernstein's inequality); for heights it uses the same bounds of every level's geopotential, read once
when height is first chosen.

A spectrum runs `prepare` alone, then takes |c|² (or c) of the kept
coefficients with their factors, scatters them into the (n, m) triangle and
reduces with CuPy; `present_phase` maps magnitude to opacity over the
page and phase to a cyclic hue. The engine is given its tables of colours by whoever draws.

A frequency ([`transform.py`](transform.py)) is one matrix product of the windows' cosines and sines with the saved
states. For a linear quantity these are the coefficients, and the result is synthesised like any
state. Wind speed, energy, surface pressure, gridded quantities and surfaces of pressure or height are synthesised first at
each saved state, held on the GPU while the frequency plays, and transformed there.

The frame then goes from the GPU to pinned host memory and on to an OpenGL
texture, on every platform: WSL2 has no CUDA–OpenGL interop. Frame N+1 is computed while frame
N is drawn.

**When the card is full.** Windows and WSL 2 lend out more memory than the card has and move it to and
from the computer's own, so a full card gives no error, only frames that take seconds. CUDA's count of free
memory leaves out other programs, so [`card.py`](card.py) asks the driver's library, NVML. When the
quantity, the roles or the vertical coordinate change, the window gives back the memory the last plots used, and with less than 256 MiB free on the card it also
drops the engine's cache. While a frame is late the last picture stays, the controls answer, nothing more is
started, playback then goes on at its pace, and after a second the bottom line says how long it has waited, naming memory only when the card is short
of it. Work the engine must finish before it goes on (the limits of a sweep, the scale of the lines, the bounds of a
surface) still blocks the window.

With a second viewer running, a frame has been seen to stay unfinished for good, on a card that was not full. CUDA then
answers nothing more in that process. After 30 s the bottom line advises opening the viewer again, and closing the window
ends the process without CUDA's clean-up, which would wait for the frame. ([`test_gpu_viewer_card.py`](../../../../../tests/test_gpu_viewer_card.py))

## Coordinates and domains

What the window shows is a [`state.State`](state.py): the quantity, one role per coordinate,
and the order in which slices were played, from which the owner of the track is worked
out. The window and the command line ([`opening.py`](opening.py)) call the same methods. What
each button, key and slider does is in [`controls.py`](controls.py). These modules and the
tables they read ([`catalog.py`](catalog.py)) import no CuPy, so their rules are tested in CI
([`test_gpu_viewer_state.py`](../../../../../tests/test_gpu_viewer_state.py),
[`test_gpu_viewer_controls.py`](../../../../../tests/test_gpu_viewer_controls.py),
[`test_gpu_viewer_drops.py`](../../../../../tests/test_gpu_viewer_drops.py)).
Where every control is, and the box a click must hit, is in [`layout.py`](layout.py), and what the
texts say in [`wording.py`](wording.py) and [`figures.py`](figures.py); these too are tested
without a GPU ([`test_gpu_viewer_layout.py`](../../../../../tests/test_gpu_viewer_layout.py)).
[`cascade.py`](cascade.py) has the panels of the energy by degree
([`test_gpu_viewer_cascade.py`](../../../../../tests/test_gpu_viewer_cascade.py)).
[`surfaces.py`](surfaces.py) has the rules of pressure and height
([`test_gpu_viewer_surfaces.py`](../../../../../tests/test_gpu_viewer_surfaces.py)).
[`periods.py`](periods.py) has the mathematics of frequencies
([`test_gpu_viewer_periods.py`](../../../../../tests/test_gpu_viewer_periods.py)).
[`frames.py`](frames.py) computes the frames on the GPU, [`pieces.py`](pieces.py) draws the plot's
surroundings, the colour bar, the track and the panel, each only reading the state, and
[`window.py`](window.py) runs the loop.
`State.selection` gives the engine its own words: `fixed` for a slice, `reduce` with an `op` for a mean,
minimum or maximum, as in Viewer 3.1's selections.

`catalog.COORDINATES` names every coordinate the window can assign a role to
(time, frequency, vertical, latitude, longitude, degree, order) and `catalog.DOMAINS`
says which of them fill the vertical and horizontal slots in each domain:
grid (latitude, longitude), spectral (degree, order) or parallels (latitude, order) horizontally, levels vertically. The panel, the layout, the
roles and the limits read these tables, so another spectral axis is a new
coordinate and domain entry plus its evaluation, not a new window.

A vertical spectral axis is not offered. The archives store values on σ
levels whose interfaces are not Gauss–Legendre nodes, so Legendre
coefficients in σ would be a fitted representation, not the native one.
Whether to adopt Gauss–Legendre nodes as native levels in a future
experiment, and what vertical synthesis would then mean, is left to a
dedicated investigation.

Measured differences and frame times: [RESULTS.md](../../../../../tools/spectral_gpu_viewer/RESULTS.md).
