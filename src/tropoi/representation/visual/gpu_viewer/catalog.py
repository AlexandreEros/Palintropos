"""What the viewer can show, and the words for it: coordinates, quantities, spectra (host side, no CuPy).

The tables the evaluator (``engine``), the state (``state``) and the window share. Whether an archive
can show a quantity, and why not, is decided here from its metadata alone.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

#: the coordinates the saved states have, and with frequency those a plot can have
NATIVE = ("time", "vertical", "latitude", "longitude")
COORDS = ("time", "frequency", "vertical", "latitude", "longitude")


@dataclass(frozen=True)
class Coordinate:
    """One coordinate a slot of the selection can hold."""
    name: str
    label: str                   # axis label
    short: str                   # panel and title name
    discrete: bool               # native samples only (time, levels, wavenumbers) or continuous


COORDINATES = {c.name: c for c in (
    Coordinate("time", "Elapsed time", "time", True),
    Coordinate("frequency", "Period", "frequency", True),
    Coordinate("vertical", "σ (native full levels)", "σ", True),
    Coordinate("pressure", "Pressure", "pressure", False),
    Coordinate("height", "Geopotential height", "height", False),
    Coordinate("latitude", "Latitude (°N)", "latitude", False),
    Coordinate("longitude", "Longitude (°E)", "longitude", False),
    Coordinate("degree", "Total wavenumber n (degree)", "degree n", True),
    Coordinate("order", "Zonal wavenumber m (order)", "order m", True),
)}

#: The selection has slots for time, frequency, the vertical and the two horizontal coordinates. A domain says
#: which coordinates a slot holds: the horizontal pair is (latitude, longitude) on the grid, (degree n,
#: order m) of the spherical-harmonic coefficients, or (latitude, order m) of the Fourier series round each
#: parallel. There is no (degree, longitude): the Legendre function of a degree is another one for each order.
#: A vertical spectral axis would be another
#: domain of the vertical slot (``sel["vertical_domain"]``), not a new code path. Frequency is there only
#: when it is asked for: time is then the place of the window it is found in (periods.py).
DOMAINS = dict(horizontal=dict(grid=("latitude", "longitude"), spectral=("degree", "order"), parallels=("latitude", "order")),
               vertical=dict(levels=("vertical",)))


def coordinates(sel) -> tuple:
    """The coordinates of a selection, in slot order (time, frequency if any, vertical, horizontal pair)."""
    return (("time",) + ("frequency",) * ("frequency" in sel) + DOMAINS["vertical"][sel.get("vertical_domain", "levels")]
            + DOMAINS["horizontal"][sel.get("domain", "grid")])


def directed(sel) -> bool:
    """The values are of waves with an order m, complex coefficients: their frequencies have a sense, east or west."""
    return "order" in coordinates(sel)


def waves(sel) -> bool:
    """The values are power, magnitude or coherence, of coefficients or of frequencies, not those of the quantity."""
    return directed(sel) or "frequency" in sel and sel.get("value") != "signal"


NO_VERTICAL_MEAN = ("no vertical mean: this archive does not record its layer interfaces, which the "
                    "native layer (Δσ) weights come from")
NO_INTERFACE_MEAN = ("no vertical mean: the fluxes are saved at the layer interfaces, which have no "
                     "thickness to weight them by")
NO_LEVEL_MEAN = ("no vertical mean: the mass of another model's layers changes from place to place, and its "
                 "files do not give it")
NO_SURFACE_MEAN = "no reduction over {} is defined here: its surfaces meet the ground"
NO_QUADRATURE = "this archive's native grid is not Gaussian, so no horizontal mean rule is defined"
#: ``sel["weighting"]``: horizontal means weighted by surface pressure (the mass of a sigma layer
#: per unit area is p_s dsigma / g), for quantities on sigma levels of a PE archive
SURFACE_PRESSURE = "surface_pressure"
#: ``sel["anomaly"]``: the values less their mean round each parallel at the same time and level, X' = X - [X]
ZONAL = "zonal"
ALONG_LEVELS = ("departures from the zonal mean are taken along native levels: on such a surface a parallel can meet the "
                "ground, and then has no mean")

FN_FIRST, FN_EXP, FN_HYPOT, FN_PRESSURE, FN_DENSITY, FN_AFFINE, FN_KE, FN_SUM = range(8)


@dataclass(frozen=True)
class Quantity:
    id: str
    name: str
    symbol: str
    units: str
    bases: tuple                 # ((kind, field), ...), kind in scalar / psi / chi / static
    fn: int
    linear: bool                 # linear (or affine) in the stored coefficients
    levels: bool                 # has a vertical coordinate in a PE archive
    signed: bool = False
    wind: int = 0                # 1 u, 2 v, 3 both (wind speed): outputs of the wind stage
    grid: str | None = None      # a gridded field of a capsule (ArchiveInfo.grids), not synthesised
    column: bool = False         # its first row is the hydrostatic sum over the levels below
    listed: bool = True          # offered as a quantity of its own (False: only as an overlay)
    colours: str = "magnitude"   # the map of its values (theme.colour_map) where they do not lie about zero
    eddy: bool = False           # formed of the zonal anomalies of its parts, at each time, before any reduction
    factors: tuple = ()          # the two quantities whose zonal anomalies it is the product of
    formed: tuple = ()           # the quantities it is formed of, column by column (columns.py)
    faces: bool = False          # its native samples are at the layers' interfaces, and it is linear in σ between them
    plane: bool = False          # it belongs to the plane of the plot's two axes (planes.py)


#: Helmholtz parts of the wind (psi from zeta; chi from delta, zero in a BVE archive).
WIND = (("psi", "zeta"), ("chi", "delta"))
CONSERVATIVE = (("psi", ""), ("chi", "delta"))


def _slope(of):
    """The gradient of a stored field: that of a χ which is the field itself, not made from δ."""
    return ("psi", ""), of


#: what the vertical motion follows from: the solver's continuity equation, G = δ + V · ∇ln pₛ in each layer
CONTINUITY = ("u", "v", "delta", "ln_ps_x", "ln_ps_y")

#: elevation (m) of the lower boundary: one static row beside the saved states
ELEVATION = ("static", "terrain")

QUANTITIES = {q.id: q for q in (
    Quantity("terrain", "Elevation", "hₛ", "m", (ELEVATION,), FN_FIRST, True, False, colours="elevation"),
    Quantity("temperature", "Air temperature", "T", "K", (("scalar", "temperature"),), FN_FIRST, True, True, colours="temperature"),
    Quantity("zeta", "Relative vorticity", "ζ", "s⁻¹", (("scalar", "zeta"),), FN_FIRST, True, True, True),
    Quantity("delta", "Horizontal divergence", "δ", "s⁻¹", (("scalar", "delta"),), FN_FIRST, True, True, True),
    Quantity("u", "Eastward wind", "u", "m s⁻¹", WIND, FN_FIRST, True, True, True, 1),
    Quantity("v", "Northward wind", "v", "m s⁻¹", WIND, FN_FIRST, True, True, True, 2),
    Quantity("wind_speed", "Wind speed", "|V|", "m s⁻¹", WIND, FN_HYPOT, False, True, False, 3),
    Quantity("kinetic_energy", "Kinetic energy", "K", "m² s⁻²", WIND, FN_KE, False, True, False, 3),
    Quantity("ln_ps", "Log surface pressure", "ln(pₛ / Pa)", "1", (("scalar", "ln_ps"),), FN_FIRST, True, False, colours="mass"),
    Quantity("surface_pressure", "Surface pressure", "pₛ", "Pa", (("scalar", "ln_ps"),), FN_EXP, False, False, colours="mass"),
    Quantity("pressure", "Air pressure", "p", "Pa", (("scalar", "ln_ps"),), FN_PRESSURE, False, True, colours="mass"),
    Quantity("density", "Air density", "ρ", "kg m⁻³", (("scalar", "temperature"), ("scalar", "ln_ps")),
             FN_DENSITY, False, True, colours="mass"),
    Quantity("phi", "Layer-thickness geopotential anomaly", "φ", "m² s⁻²", (("scalar", "phi"),), FN_FIRST,
             True, False, True),
    Quantity("layer_depth", "Layer thickness", "h", "m", (("scalar", "phi"),), FN_AFFINE, True, False, colours="mass"),
    # one diagnostic, the work per unit mass from the reference sphere, on each model's own surface:
    # the sigma level (hydrostatic) of a PE archive, the free surface g (h_s + h) of an SWE one
    Quantity("geopotential", "Geopotential", "Φ", "m² s⁻²", (("scalar", "temperature"), ELEVATION), FN_SUM,
             True, True, column=True, colours="mass"),
    Quantity("free_surface_geopotential", "Geopotential", "Φ", "m² s⁻²", (("scalar", "phi"), ELEVATION), FN_SUM,
             True, False, colours="mass"),
    Quantity("psi", "Streamfunction", "ψ", "m² s⁻¹", (("psi", "zeta"),), FN_SUM, True, True, True, listed=False),
    Quantity("chi", "Velocity potential", "χ", "m² s⁻¹", (("chi", "delta"),), FN_SUM, True, True, True, listed=False),
    # the conservative wind grad chi: the wind stage with an absent, hence zero, streamfunction
    Quantity("u_div", "Eastward conservative wind", "u", "m s⁻¹", CONSERVATIVE, FN_FIRST, True, True, True, 1, listed=False),
    Quantity("v_div", "Northward conservative wind", "v", "m s⁻¹", CONSERVATIVE, FN_FIRST, True, True, True, 2, listed=False),
    # gradients along σ, and the geopotential of the air above the ground: parts of the vertical motion
    *(Quantity(f"{of}_{axis}", f"{name}, {way} slope", symbol, units, _slope(base), FN_SUM, True, levels, True, k, column=column, listed=False)
      for of, name, symbol, units, base, levels, column in (
          ("ln_ps", "Log surface pressure", "∇ln pₛ", "m⁻¹", ("scalar", "ln_ps"), False, False),
          ("thickness", "Geopotential above the ground", "∇(Φ − Φₛ)", "m s⁻²", ("scalar", "temperature"), True, True),
          ("terrain", "Elevation", "∇hₛ", "1", ELEVATION, False, False))
      for k, axis, way in ((1, "x", "eastward"), (2, "y", "northward"))),
    Quantity("thickness", "Geopotential above the ground", "Φ − Φₛ", "m² s⁻²", (("scalar", "temperature"),), FN_SUM, True, True,
             column=True, listed=False),
    Quantity("sigma_dot", "Vertical velocity in σ", "σ̇", "s⁻¹", (), FN_FIRST, False, True, True, formed=CONTINUITY, faces=True),
    Quantity("omega", "Pressure velocity", "ω = Dp/Dt", "Pa s⁻¹", (), FN_FIRST, False, True, True, formed=(*CONTINUITY, "ln_ps")),
    Quantity("vertical_velocity", "Vertical velocity", "w = Dz/Dt", "m s⁻¹", (), FN_FIRST, False, True, True,
             formed=(*CONTINUITY, "temperature", "thickness_x", "thickness_y", "terrain_x", "terrain_y", "thickness")),
    Quantity("mass_streamfunction", "Meridional mass streamfunction", "Ψ", "kg s⁻¹", (), FN_FIRST, False, True, True,
             formed=("v", "ln_ps"), faces=True),
    Quantity("flux_streamfunction", "Streamfunction of the mass flux in the plane", "ψ", "kg s⁻¹", (), FN_FIRST, False, True, True,
             formed=(*CONTINUITY, "ln_ps"), faces=True, plane=True),
    Quantity("wind_streamfunction", "Streamfunction of the wind in the plane", "ψ", "m² s⁻¹", (), FN_FIRST, False, True, True,
             formed=CONTINUITY, faces=True, plane=True),
    Quantity("eddy_momentum_flux", "Eddy momentum flux", "u′v′", "m² s⁻²", WIND, FN_FIRST, False, True, True, eddy=True,
             factors=("u", "v")),
    Quantity("eddy_heat_flux", "Eddy heat flux", "v′T′", "K m s⁻¹", (*WIND, ("scalar", "temperature")), FN_FIRST, False, True,
             True, eddy=True, factors=("v", "temperature")),
    Quantity("eddy_kinetic_energy", "Eddy kinetic energy", "½(u′² + v′²)", "m² s⁻²", WIND, FN_KE, False, True, False, 3, eddy=True),
    Quantity("eddy_temperature_variance", "Eddy temperature variance", "T′²", "K²", (("scalar", "temperature"),), FN_FIRST, False,
             True, eddy=True, factors=("temperature", "temperature")),
    *(Quantity(i, name, symbol, units, (), FN_FIRST, False, levels, signed, grid=i, colours="temperature" if units == "K" else "magnitude")
      for i, name, symbol, units, levels, signed in (
          ("surface_temperature", "Surface temperature", "Tₛ", "K", False, False),
          ("ground_temperature", "Ground temperature", "T_g", "K", True, False),
          ("lw_up", "Upward longwave flux", "LW↑", "W m⁻²", True, False),
          ("lw_down", "Downward longwave flux", "LW↓", "W m⁻²", True, False),
          ("sw_up", "Upward shortwave flux", "SW↑", "W m⁻²", True, False),
          ("sw_down", "Downward shortwave flux", "SW↓", "W m⁻²", True, False),
          ("sw_down_direct", "Direct shortwave beam", "SW↓dir", "W m⁻²", True, False),
          ("net_down", "Net downward radiative flux", "net↓", "W m⁻²", True, True))),
)}

#: a quantity of a run -> the same one in the output of another model, on that model's own grid
#: (fluxes: at the top of the atmosphere only)
TWINS = {q: "external_" + q for q in ("temperature", "u", "v", "wind_speed", "pressure", "surface_pressure",
                                      "surface_temperature", "lw_up", "sw_up", "sw_down", "net_down")}
_TOP = dict(lw_up="Outgoing longwave flux", sw_up="Reflected shortwave flux", sw_down="Incoming shortwave flux",
            net_down="Net downward flux at the top")
QUANTITIES |= {t: replace(QUANTITIES[q], id=t, grid=t, bases=(), fn=FN_FIRST, linear=False, wind=0, column=False,
                          name=_TOP.get(q, QUANTITIES[q].name), levels=QUANTITIES[q].levels and q not in _TOP)
               for q, t in TWINS.items()}

#: quantities that are one button: of a PE run and of an SWE one, of a run and of another model's output
SAME = {**TWINS, **{t: q for q, t in TWINS.items()},
        "geopotential": "free_surface_geopotential", "free_surface_geopotential": "geopotential"}


def unavailable(info, qid) -> str:
    """Why this archive cannot show quantity ``qid``; empty when it can."""
    q = QUANTITIES[qid]
    if q.grid is not None:
        return "" if q.grid in info.grids else info.without.get(qid, "this archive does not hold it")
    if q.formed:
        if info.solver != "pe":
            return "a single layer has no motion from level to level"
        faces = info.interfaces
        if faces is None or faces.size != info.nlev + 1 or faces[0] != 0 or faces[-1] != 1:
            return "the column's sums need σ interfaces from 0 to 1"
        if not info.gravity and qid in ("mass_streamfunction", "flux_streamfunction"):
            return "this archive does not record its gravity"
        if qid == "mass_streamfunction" and not info.quadrature:
            return "this archive's native grid has no parallels to take a mean round"
        return next(filter(None, (unavailable(info, part) for part in q.formed)), "")
    missing = {f for k, f in q.bases if f and k not in ("chi", "static")} - set(info.fields)
    if q.id == "chi" and "delta" not in info.fields:
        missing = {"delta"}
    if missing:
        return f"this archive does not store {', '.join(sorted(missing))}"
    if q.id in ("pressure", "density") and info.solver != "pe":
        return "a shallow layer has no pressure levels"
    if q.id == "density" and not info.gas_constant:
        return "this archive does not record its gas constant"
    if q.id == "layer_depth" and not (info.gravity and info.mean_depth is not None):
        return "this archive does not record its gravity and mean depth"
    if ELEVATION in q.bases and not info.terrain.known:
        return info.terrain.text
    if q.id == "free_surface_geopotential" and not (info.gravity and info.mean_depth is not None):
        return "this archive does not record its gravity and mean depth"
    if q.column:
        faces = info.interfaces
        if not (info.gravity and info.gas_constant):
            return "this archive does not record its gravity and gas constant"
        if faces is None or faces.size != info.nlev + 1 or faces[0] != 0 or faces[-1] != 1:
            return "the hydrostatic sum needs σ interfaces from 0 to 1"
    return ""


def no_anomaly(info, qid) -> str:
    """Why quantity ``qid`` has no zonal anomaly on a grid here; empty when it has. Of what is linear in the coefficients
    it is the part of the orders m > 0; of anything else the mean round a parallel is that of the native longitudes."""
    q = QUANTITIES[qid]
    if q.eddy:
        return "it is made of zonal anomalies already"
    if qid == "mass_streamfunction":
        return "it is of the mean round each parallel"
    if q.plane:
        return "it belongs to the whole flow in the plane"
    return "" if q.linear or info.quadrature else "this archive's native grid has no parallels to take a mean round"


def available(info) -> list[Quantity]:
    return [q for q in QUANTITIES.values() if q.listed and not unavailable(info, q.id)]


def has_vertical(info, q: Quantity) -> bool:
    return info.solver in ("pe", "external") and q.levels and info.nlev > 0


class SelectionError(ValueError):
    pass


def faces_shown(faces, part) -> np.ndarray:
    """Where a quantity that is linear in σ between the interfaces has its samples along the vertical: the interfaces, or those
    inside the range of ``part`` and its two ends."""
    faces = np.asarray(faces, dtype=np.float64)
    if part.get("first") is None or part.get("last") is None:
        return faces
    lo, hi = np.clip(sorted((float(part["first"]), float(part["last"]))), faces[0], faces[-1])
    inside = faces[(faces > lo + RANGE_TOLERANCE) & (faces < hi - RANGE_TOLERANCE)]
    return np.unique(np.concatenate([[lo], inside, [hi]]))


def levels_shown(full, part) -> np.ndarray:
    """The native levels an axis over the range of ``part`` needs: those inside it and the next one on each side, which its ends lie
    between; all of them without a range."""
    full = np.asarray(full)
    if part.get("first") is None or part.get("last") is None:
        return np.arange(full.size)
    lo, hi = sorted((float(part["first"]), float(part["last"])))
    a, b = np.searchsorted(full, lo, side="right") - 1, np.searchsorted(full, hi, side="left")
    return np.arange(max(a, 0), min(b, full.size - 1) + 1)


RANGE_TOLERANCE = 1.0e-6      # degrees or sigma: a node on a range's edge is inside


def in_range(nodes, first, last, wrap=False):
    """Mask of native ``nodes`` between ``first`` and ``last`` (inclusive). With ``wrap``
    (longitude, degrees) the range runs eastward from ``first`` to ``last``."""
    nodes = np.asarray(nodes, dtype=np.float64)
    if not wrap:
        return (nodes >= first - RANGE_TOLERANCE) & (nodes <= last + RANGE_TOLERANCE)
    span = (last - first) % 360.0
    if span == 0.0 and last != first:
        span = 360.0
    return (nodes - first + RANGE_TOLERANCE) % 360.0 <= span + 2 * RANGE_TOLERANCE


def layer_weights(faces, first, last):
    """Thickness in sigma of each native layer inside [first, last] (layers between the
    interfaces ``faces``, top to bottom): the model's layer sum, cut at the ends."""
    faces = np.asarray(faces, dtype=np.float64)
    lo, hi = sorted((float(first), float(last)))
    return np.clip(np.minimum(faces[1:], hi) - np.maximum(faces[:-1], lo), 0.0, None)


@dataclass(frozen=True)
class Spectrum:
    """A field whose spherical-harmonic coefficients the archive stores (or a quadratic form of
    them, kinetic energy). ``units`` are the field's; power is in ``units`` squared, except for
    kinetic energy, whose spectrum is itself an energy per unit mass."""
    id: str                      # the quantity it belongs to
    name: str
    symbol: str
    units: str
    fields: tuple                # stored fields (coefficient rows)
    ke: bool = False
    of: str = ""                 # the quantity whose rows hold the fields, when it has no quantity of its own

    @property
    def power_units(self):
        return self.units if self.ke else f"({self.units})²"


SPECTRA = {s.id: s for s in (
    Spectrum("temperature", "Air temperature", "T", "K", ("temperature",)),
    Spectrum("zeta", "Relative vorticity", "ζ", "s⁻¹", ("zeta",)),
    Spectrum("delta", "Horizontal divergence", "δ", "s⁻¹", ("delta",)),
    Spectrum("ln_ps", "Log surface pressure", "ln(pₛ / Pa)", "1", ("ln_ps",)),
    Spectrum("phi", "Layer-thickness geopotential anomaly", "φ", "m² s⁻²", ("phi",)),
    Spectrum("kinetic_energy", "Kinetic energy", "K", "m² s⁻²", ("zeta", "delta"), ke=True),
    Spectrum("divergent_energy", "Kinetic energy of the divergent wind", "K", "m² s⁻²", ("delta",), ke=True,
             of="kinetic_energy"),
)}

#: why a quantity has no spectrum of its own here
NOT_SPECTRAL = dict(
    u="u is not band-limited (u cos φ is): see kinetic energy, from ζ and δ",
    v="v is not band-limited (v cos φ is): see kinetic energy, from ζ and δ",
    wind_speed="wind speed is not a spectral field: see kinetic energy",
    pressure="pressure is exp(ln pₛ) σ: see the spectrum of ln pₛ",
    surface_pressure="surface pressure is exp(ln pₛ): see the spectrum of ln pₛ, the stored field",
    terrain="elevation does not change: it has no saved states to take a spectrum of",
    geopotential="geopotential is a hydrostatic sum of temperature: see the spectrum of temperature",
    free_surface_geopotential="geopotential is φ plus the terrain's: see the spectrum of φ",
    density="density is not a spectral field",
    layer_depth="layer thickness is affine in φ: see φ",
    eddy_kinetic_energy="it is the sum of the kinetic energy of the orders from 1: see kinetic energy",
    eddy_temperature_variance="its zonal mean is the sum of the power of temperature over the orders from 1: see temperature",
    eddy_momentum_flux="it is a product of two fields, with no coefficients of its own here",
    eddy_heat_flux="it is a product of two fields, with no coefficients of its own here",
    sigma_dot="σ̇ follows from products of fields: see divergence, the stored field it is mostly made of",
    omega="ω follows from products of fields: see divergence, the stored field it is mostly made of",
    vertical_velocity="w follows from products of fields: see divergence, the stored field it is mostly made of",
    mass_streamfunction="it is of the mean round each parallel, a function of latitude",
    flux_streamfunction="it belongs to a plane of latitude, longitude or σ: on a σ level see vorticity, whose lines are ψ",
    wind_streamfunction="it belongs to a plane of latitude, longitude or σ: on a σ level see vorticity, whose lines are ψ",
    **{q.id: "saved on the grid, not as spherical-harmonic coefficients"
       for q in QUANTITIES.values() if q.grid is not None},
)


def round_parallels(qid) -> str:
    """Why a quantity has no waves round a parallel here; empty when it has: its Fourier coefficients along longitude follow from
    the stored ones where it is linear in them, the wind's two components included, and so does the kinetic energy of each order."""
    q = QUANTITIES[qid]
    if q.grid is not None or q.eddy or q.formed:
        return NOT_SPECTRAL[qid]
    if q.linear or q.fn == FN_KE:
        return ""
    return {"wind_speed": NOT_SPECTRAL["wind_speed"], "density": "density is not linear in the stored coefficients"}.get(qid) or NOT_SPECTRAL[qid]
