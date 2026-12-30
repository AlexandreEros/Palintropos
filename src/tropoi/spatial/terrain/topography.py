"""Immutable, band-limited bottom topography on the sphere.

This module is the minimal topography foundation shared by spherical
spectral cores. It deliberately distinguishes, everywhere, between

* surface **elevation** ``h_s`` in metres (geometry, gravity-independent),
* surface **geopotential** ``phi_s = g * h_s`` in m^2/s^2 (dynamics).

A :class:`Topography` stores the spectral coefficients of the surface
*elevation* at exactly the model truncation ``l_max`` in the repository's
standard dense ``(l_max+1, l_max+1)`` complex layout, resident on the GPU.
Because the field is held spectrally, it can be synthesized exactly on any
sampling a solver evaluates on (state grid, fine product grid) with the
model's own transforms — no interpolation, no per-step host-device traffic.

:meth:`Topography.surface_geopotential_lm` returns ``g * elevation_lm``,
which is byte-layout compatible with the ``surface_geopotential_lm``
argument the primitive-equations core already reserves
(``temporal/tendencies/primitive_equations.py``). No PE coupling exists yet; this only
means a later PE integration is a data change, not a schema change.

Presets
-------
``flat``
    Canonical default: all coefficients exactly zero. A model given a flat
    topography must behave bit-for-bit like one given no topography.

``mountain``
    One smooth isolated Gaussian mountain
    ``h_s(x) = h0 * exp(-(d/sigma)^2)`` where ``d`` is the great-circle
    angular distance from the center and ``sigma`` the e-folding width.
    The mountain is **defined analytically on the construction grid and
    projected onto the truncation by the backend's own analysis
    transform** (``sh.transform``); it is not constructed directly in
    spectral space. The projection is validated: the quadrature-weighted
    relative L2 residual between the analytic field and its band-limited
    synthesis must not exceed :data:`MAX_PROJECTION_RESIDUAL`, otherwise
    construction fails loudly (a too-narrow mountain cannot be silently
    smoothed into something else). The projected terrain necessarily
    carries Gibbs-type ripples; the residual bound quantifies them.

Immutability is by convention (CuPy arrays cannot be write-protected):
accessors return defensive copies of the coefficient array, and nothing in
this module ever mutates a stored array after construction.
"""
from __future__ import annotations

import math

import cupy as cp
import numpy as np

#: Presets available to configuration layers (kept in sync with
#: run/swe/config.SWE_TOPOGRAPHIES, which must stay import-light).
#: ``williamson5_cone`` is benchmark-owned: it is constructed only by the
#: ``williamson5`` shallow-water scenario and is deliberately NOT part of
#: the user-facing SWE/PE ``--topography`` vocabulary. ``imported`` is
#: terrain read from an elevation file (:meth:`Topography.from_raster`); it
#: reaches a run only as resolved coefficients, never by name.
TOPOGRAPHY_PRESETS = ("flat", "mountain", "williamson5_cone", "imported")

#: Maximum quadrature-weighted relative L2 residual accepted between the
#: analytic mountain and its band-limited projection. Above this the terrain
#: is not faithfully representable at the model truncation and construction
#: fails (widen the mountain or raise l_max) rather than silently aliasing.
MAX_PROJECTION_RESIDUAL = 0.2

#: Physical sanity cap on the mountain amplitude (m). Far above any depth
#: the shallow-water core can carry; rejects unit mistakes (e.g. km vs m).
MAX_MOUNTAIN_HEIGHT_M = 1.0e5

# ---------------------------------------------------------------------------
# Williamson et al. (1992) test case 5: the canonical conical mountain.
# ---------------------------------------------------------------------------
#: Canonical cone parameters (Williamson et al. 1992, JCP 102, case 5):
#: peak height hs0 (m), support radius R0 (rad), center (pi/6, 3*pi/2).
W5_CONE_HEIGHT_M = 2000.0
W5_CONE_RADIUS_RAD = math.pi / 9.0
W5_CONE_LAT_RAD = math.pi / 6.0
W5_CONE_LON_RAD = 3.0 * math.pi / 2.0

#: Benchmark-specific projection gate for the canonical cone. The cone is
#: C^0 with a summit cusp and a slope discontinuity at its base, so it is
#: NOT band-limited and its projection residual is a property of the
#: benchmark to REPORT, not a defect to hide. Measured quadrature-weighted
#: relative L2 residuals: Gauss-Legendre 0.0895 (l_max=15) -> 0.0121
#: (l_max=63); geodesic res4/l_max=21 0.0643. The gate only rejects
#: qualitatively degraded terrain (measured: geodesic res3/l_max=10 gives
#: 0.3276 — visibly no longer the canonical cone). It is deliberately
#: separate from the Gaussian preset's MAX_PROJECTION_RESIDUAL = 0.2,
#: which remains unchanged.
W5_CONE_MAX_PROJECTION_RESIDUAL = 0.25


class TopographyError(ValueError):
    """A topography definition is invalid or not representable as configured."""


#: Parameter names of the smoothing record of imported terrain. The
#: retained amplitude applies at the band limit ``smoothing_band_limit``
#: (``l_cut`` for the PE core, else ``l_max``). Terrain saved before the
#: rename recorded it as ``smoothing_retained_at_lmax`` with the same
#: meaning; :func:`smoothing_record` reads both.
SMOOTHING_RETAINED_KEY = "smoothing_retained_at_band_limit"
SMOOTHING_BAND_KEY = "smoothing_band_limit"
LEGACY_SMOOTHING_RETAINED_KEY = "smoothing_retained_at_lmax"


def smoothing_record(parameters) -> tuple[float | None, int | None]:
    """(retained amplitude, degree it applies at) from terrain parameters.

    Reads the current keys, falling back to the legacy
    ``smoothing_retained_at_lmax`` (whose degree is ``l_cut`` when the
    terrain was band-limited, else unrecorded: ``None``).
    """
    p = dict(parameters or {})
    if SMOOTHING_RETAINED_KEY in p:
        return p[SMOOTHING_RETAINED_KEY], p.get(SMOOTHING_BAND_KEY)
    return p.get(LEGACY_SMOOTHING_RETAINED_KEY), p.get("l_cut")


def spectral_smoothing_factors(l_max: int, retained: float) -> np.ndarray:
    """Per-degree Hoskins-type filter, amplitude ``retained`` at degree ``L``.

    ``exp(-k (l(l+1) / (L(L+1)))^2)`` with ``k = -ln(retained)``, ``L`` the
    ``l_max`` argument (the band limit the caller filters to: ``l_cut`` for
    the PE core, the model ``l_max`` otherwise): 1 at ``l = 0``,
    ``retained`` at ``l = L``, scale-selective in between. Host array of
    length ``L + 1``.
    """
    lmax = int(l_max)
    degrees = np.arange(lmax + 1, dtype=np.float64)
    ratio = degrees * (degrees + 1.0) / max(lmax * (lmax + 1.0), 1.0)
    return np.exp(math.log(float(retained)) * ratio ** 2)


def _require(name: str, value, *, lo: float | None = None,
             hi: float | None = None, positive: bool = False) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise TopographyError(f"{name} must be a real number, got {value!r}")
    if not math.isfinite(f):
        raise TopographyError(f"{name} must be finite, got {value}")
    if positive and not f > 0.0:
        raise TopographyError(f"{name} must be > 0, got {f}")
    if lo is not None and f < lo:
        raise TopographyError(f"{name} must be >= {lo}, got {f}")
    if hi is not None and f > hi:
        raise TopographyError(f"{name} must be <= {hi}, got {f}")
    return f


def williamson5_cone_elevation(lat: cp.ndarray, lon: cp.ndarray, *,
                               height_m: float = W5_CONE_HEIGHT_M,
                               lat_rad: float = W5_CONE_LAT_RAD,
                               lon_rad: float = W5_CONE_LON_RAD,
                               radius_rad: float = W5_CONE_RADIUS_RAD
                               ) -> cp.ndarray:
    """Analytic cone elevation (m) at (lat, lon) radians; Williamson 5's by default.

    The published definition (Williamson et al. 1992, case 5) uses the
    COORDINATE-PLANE angular distance — NOT great-circle distance —

        r = min(R0, sqrt(dlambda^2 + (lat - lat_c)^2))
        h_s = hs0 * (1 - r / R0)

    with the longitude difference ``dlambda`` wrapped continuously into
    [-pi, pi] around the center, so the cone is well-defined on every
    longitude branch. The result has compact support (exactly zero for
    r >= R0), a summit cusp, and a slope discontinuity at the base; these
    are properties of the analytic benchmark, deliberately preserved.
    """
    lat = cp.asarray(lat, dtype=cp.float64)
    lon = cp.asarray(lon, dtype=cp.float64)
    dlam = (lon - lon_rad + math.pi) % (2.0 * math.pi) - math.pi
    r = cp.minimum(radius_rad,
                   cp.sqrt(dlam * dlam + (lat - lat_rad) ** 2))
    return float(height_m) * (1.0 - r / radius_rad)


def _analyze_elevation(sh, analytic: cp.ndarray, *,
                       l_cut: int | None = None
                       ) -> tuple[cp.ndarray, cp.ndarray, float]:
    """Project an analytic state-grid elevation field onto the truncation.

    Shared by the Gaussian-mountain and Williamson-5-cone constructors:
    analyze once with the backend's own transform, optionally zero every
    coefficient above ``l_cut``, synthesize once, and measure the
    quadrature-weighted relative L2 residual between the analytic field and
    its band-limited synthesis. Returns ``(coeffs, synthesized, residual)``;
    the caller applies its own preset-specific residual policy.
    """
    coeffs = cp.asarray(sh.transform(analytic), dtype=cp.complex128)
    if not bool(cp.isfinite(coeffs).all()):
        raise TopographyError(
            "elevation projection produced non-finite coefficients")
    if l_cut is not None:
        coeffs[int(l_cut) + 1:, :] = 0.0
        coeffs[:, int(l_cut) + 1:] = 0.0
    synthesized = sh.inv_transform(coeffs).real
    w = cp.asarray(sh.weights, dtype=cp.float64)
    norm = float(cp.sqrt(cp.sum(w * analytic**2)))
    residual = float(cp.sqrt(cp.sum(w * (synthesized - analytic) ** 2)))
    rel = residual / norm if norm > 0.0 else math.inf
    return coeffs, synthesized, rel


class Topography:
    """Fixed (time-independent) bottom topography held spectrally on the GPU.

    Build instances with :meth:`flat` or :meth:`mountain`; the constructor
    only validates and stores already-projected coefficients.

    Parameters
    ----------
    elevation_lm : cp.ndarray
        Surface-elevation spectral coefficients (metres), dense complex
        ``(l_max+1, l_max+1)`` layout at the model truncation.
    preset : str
        Preset name (member of :data:`TOPOGRAPHY_PRESETS`), for provenance.
    parameters : dict
        Resolved preset parameters (plain floats), for provenance/summaries.
    """

    def __init__(self, elevation_lm: cp.ndarray, *, preset: str,
                 parameters: dict | None = None):
        if preset not in TOPOGRAPHY_PRESETS:
            raise TopographyError(
                f"unknown topography preset {preset!r}; "
                f"choose from {TOPOGRAPHY_PRESETS}")
        arr = cp.asarray(elevation_lm, dtype=cp.complex128)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
            raise TopographyError(
                "elevation_lm must be a square (l_max+1, l_max+1) array "
                f"with l_max >= 1, got shape {tuple(arr.shape)}")
        if not bool(cp.isfinite(arr).all()):
            raise TopographyError("elevation_lm contains NaN/Inf coefficients")
        self._elevation_lm = arr.copy()
        self._preset = str(preset)
        self._parameters = dict(parameters or {})
        self._l_max = int(arr.shape[0]) - 1
        # A preset tagged flat must be exactly zero terrain, and vice versa
        # nothing enforces a "mountain" to be nonzero (a zero-height mountain
        # is rejected earlier by parameter validation).
        self._is_flat = not bool(cp.any(arr))
        if preset == "flat" and not self._is_flat:
            raise TopographyError(
                "preset 'flat' requires all elevation coefficients to be zero")

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def l_max(self) -> int:
        return self._l_max

    @property
    def preset(self) -> str:
        return self._preset

    @property
    def parameters(self) -> dict:
        return dict(self._parameters)

    @property
    def is_flat(self) -> bool:
        """True iff every elevation coefficient is exactly zero."""
        return self._is_flat

    @property
    def elevation_lm(self) -> cp.ndarray:
        """Surface-elevation coefficients (metres); defensive copy."""
        return self._elevation_lm.copy()

    @property
    def mean_elevation_m(self) -> float:
        """Global-mean surface elevation (m), from the monopole exactly."""
        return float(self._elevation_lm[0, 0].real) / math.sqrt(4.0 * math.pi)

    def describe(self) -> str:
        """One-line human-readable summary for run summaries / inspect."""
        if self._preset == "mountain":
            p = self._parameters
            return (f"mountain (h={p.get('height_m'):g} m at "
                    f"lat {p.get('lat_deg'):g}°, "
                    f"lon {p.get('lon_deg'):g}°, "
                    f"width {p.get('width_deg'):g}°)")
        if self._preset == "williamson5_cone":
            p = self._parameters
            # A cone rebuilt from persisted coefficients (a saved initial
            # state) has no measured residual in its parameters.
            residual = p.get("projection_residual")
            measured = ("" if residual is None
                        else f"; projection residual {residual:.3f}")
            place = ("lat 30°, lon -90°, R0=pi/9"
                     if (p.get("lat_center_deg", 30.0), p.get("lon_center_deg", -90.0),
                         p.get("radius_rad", W5_CONE_RADIUS_RAD))
                     == (30.0, -90.0, W5_CONE_RADIUS_RAD)
                     else f"lat {p['lat_center_deg']:g}°, lon {p['lon_center_deg']:g}°, "
                          f"R0={p['radius_rad']:g} rad")
            return f"Williamson-5 cone (hs0={p.get('height_m'):g} m at {place}{measured})"
        if self._preset == "imported":
            p = self._parameters
            sha = str(p.get("source_sha256") or "")[:12]
            retained, band = smoothing_record(p)
            smooth = ("no smoothing" if retained is None
                      else f"smoothing {retained:g} at l = "
                      f"{'band limit' if band is None else band}")
            residual = p.get("projection_residual")
            measured = ("" if residual is None
                        else f"; projection residual {residual:.3f}")
            return (f"imported from {p.get('source_name', '?')} "
                    f"(sha256 {sha}..., {smooth}{measured})")
        return "flat"

    # ------------------------------------------------------------------
    # Derived fields
    # ------------------------------------------------------------------

    def surface_geopotential_lm(self, gravity: float) -> cp.ndarray:
        """Surface-geopotential coefficients ``phi_s = g * h_s`` (m^2/s^2).

        The returned layout matches the ``surface_geopotential_lm`` input the
        primitive-equations core reserves, so the same object can later feed
        both cores. Fresh array; the stored elevation is never aliased.
        """
        g = _require("gravity", gravity, positive=True)
        return g * self._elevation_lm

    def elevation_on(self, sh) -> cp.ndarray:
        """Synthesize the band-limited surface elevation (m) on ``sh``'s grid.

        ``sh`` is any of the model's transform objects (state or product
        sampling); synthesis is the exact basis evaluation at those points.
        """
        return sh.inv_transform(self._elevation_lm).real

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def flat(cls, l_max: int) -> "Topography":
        """The canonical flat bottom: all coefficients exactly zero."""
        if int(l_max) < 1:
            raise TopographyError(f"l_max must be >= 1, got {l_max}")
        n = int(l_max) + 1
        return cls(cp.zeros((n, n), dtype=cp.complex128), preset="flat",
                   parameters={})

    @classmethod
    def mountain(cls, planet, *, height_m: float, lat_deg: float,
                 lon_deg: float, width_deg: float,
                 l_cut: int | None = None) -> "Topography":
        """One smooth isolated Gaussian mountain, projected to the truncation.

        ``h_s(x) = height_m * exp(-(d/sigma)^2)`` with ``d`` the great-circle
        angular distance from ``(lat_deg, lon_deg)`` and ``sigma =
        width_deg`` (e-folding half-width) in radians. Evaluated analytically
        at the planet's state-grid points and analyzed once with the
        backend's own transform, so the stored field is band-limited at
        exactly the model truncation and identical for every later
        synthesis. Construction fails if the projection residual exceeds
        :data:`MAX_PROJECTION_RESIDUAL` (terrain too narrow for l_max).

        ``l_cut`` (optional) additionally zeroes every coefficient with
        degree or order above ``l_cut`` BEFORE the residual gate, so the
        gate validates the terrain actually used. The primitive-equation
        core requires terrain band-limited at its dealiased product
        truncation (2*l_max/3): its full-T pressure-gradient force reaches
        the tendency through the dealiased nonlinear pathway while
        -lap(Phi) is an exact diagonal spectral term, so terrain content
        above that cut can never cancel and would act as a permanent
        spurious momentum forcing (measured: the uncancelled per-degree
        residual equals |lap * Phi_s| exactly for l > cut). The
        shallow-water core has no such asymmetry and does not pass
        ``l_cut``.
        """
        height = _require("mountain height_m", height_m, positive=True,
                          hi=MAX_MOUNTAIN_HEIGHT_M)
        lat0 = _require("mountain lat_deg", lat_deg, lo=-90.0, hi=90.0)
        lon0 = _require("mountain lon_deg", lon_deg, lo=-360.0, hi=360.0)
        width = _require("mountain width_deg", width_deg, positive=True,
                         hi=90.0)
        if l_cut is not None and not 1 <= int(l_cut) <= planet.sh.l_max:
            raise TopographyError(
                f"l_cut must be in [1, l_max={planet.sh.l_max}], got {l_cut}")

        sh = planet.sh
        grid = planet.grid
        lat = cp.asarray(grid.point_latitudes, dtype=cp.float64)
        lon = cp.asarray(grid.point_longitudes, dtype=cp.float64)
        lat0_r = math.radians(lat0)
        lon0_r = math.radians(lon0)
        sigma = math.radians(width)

        # Great-circle angular distance from the center, clipped against
        # round-off before arccos.
        cosd = (math.sin(lat0_r) * cp.sin(lat)
                + math.cos(lat0_r) * cp.cos(lat) * cp.cos(lon - lon0_r))
        d = cp.arccos(cp.clip(cosd, -1.0, 1.0))
        analytic = height * cp.exp(-(d / sigma) ** 2)

        # Quantified band-limitedness: quadrature-weighted relative L2
        # residual between the analytic field and its truncated synthesis.
        coeffs, _, rel = _analyze_elevation(sh, analytic, l_cut=l_cut)
        effective_l = sh.l_max if l_cut is None else int(l_cut)
        if not (rel <= MAX_PROJECTION_RESIDUAL):
            raise TopographyError(
                f"mountain (height {height:g} m, width {width:g} deg) is not "
                f"representable at degree {effective_l}"
                + (f" (the dealiased cut of l_max={sh.l_max})"
                   if l_cut is not None else "")
                + f": relative projection residual {rel:.3f} exceeds "
                f"{MAX_PROJECTION_RESIDUAL}. "
                "Widen the mountain or raise the spectral resolution.")

        parameters = {
            "height_m": height, "lat_deg": lat0, "lon_deg": lon0,
            "width_deg": width, "projection_residual": rel,
        }
        if l_cut is not None:
            parameters["l_cut"] = int(l_cut)
        return cls(coeffs, preset="mountain", parameters=parameters)

    @classmethod
    def from_raster(cls, planet, raster, *, smoothing: float | None = None,
                    clip_below_m: float | None = None,
                    l_cut: int | None = None) -> "Topography":
        """Terrain from an elevation raster, projected to the truncation.

        ``raster`` is an :class:`~tropoi.spatial.terrain.raster.ElevationRaster`
        (see :func:`~tropoi.spatial.terrain.raster.read_elevation`). The
        pipeline, every step recorded in ``parameters``:

        1. resample to the planet's state-grid points: a source finer than
           :func:`~tropoi.spatial.terrain.raster.working_resolution_deg`
           (about half the shortest resolved wavelength) is area-averaged to
           it first, then sampled bilinearly (anti-aliasing);
        2. optionally clip below ``clip_below_m`` (for example 0 to put an
           ocean floor at sea level);
        3. analyze once with the backend's own transform at the full model
           truncation (as for the presets), measuring the truncation
           residual;
        4. optionally apply a Hoskins-type spectral filter
           ``exp(-k (l(l+1) / (L(L+1)))^2)`` with ``k = -ln(smoothing)``,
           i.e. amplitude ``smoothing`` retained at ``L`` (0 < s <= 1),
           where ``L`` is ``l_cut`` if given, else ``l_max``.

        ``l_cut`` band-limits the terrain at that degree before the residual
        is measured, exactly as :meth:`mountain` does for the
        primitive-equation core's dealiased cut.

        Real terrain is not band-limited, so the residual is REPORTED (as
        for the Williamson-5 cone), not used to reject; the preview shows
        the result. All-zero terrain is rejected (use :meth:`flat`).
        """
        from tropoi.spatial.terrain.raster import working_resolution_deg

        retained = None
        if smoothing is not None:
            retained = _require("smoothing", smoothing, positive=True,
                                hi=1.0)
        clip = (None if clip_below_m is None
                else _require("clip_below_m", clip_below_m))
        sh, grid = planet.sh, planet.grid
        if l_cut is not None and not 1 <= int(l_cut) <= sh.l_max:
            raise TopographyError(
                f"l_cut must be in [1, l_max={sh.l_max}], got {l_cut}")
        effective_l = sh.l_max if l_cut is None else int(l_cut)
        lat = cp.asnumpy(cp.asarray(grid.point_latitudes, dtype=cp.float64))
        lon = cp.asnumpy(cp.asarray(grid.point_longitudes, dtype=cp.float64))
        values, settings = raster.resample_to_points(
            lat, lon, working_resolution=working_resolution_deg(sh.l_max))
        if clip is not None:
            values = np.maximum(values, clip)
        if not np.isfinite(values).all():
            raise TopographyError("resampled terrain is not finite")
        if float(np.abs(values).max()) > MAX_MOUNTAIN_HEIGHT_M:
            raise TopographyError(
                f"imported relief reaches {np.abs(values).max():.3g} m, above "
                f"the {MAX_MOUNTAIN_HEIGHT_M:g} m sanity cap (units?)")
        sampled = cp.asarray(values.reshape(
            cp.asarray(grid.point_latitudes).shape), dtype=cp.float64)
        coeffs, synthesized, rel = _analyze_elevation(sh, sampled,
                                                      l_cut=l_cut)
        filtered_rel = None
        if retained is not None and retained < 1.0:
            factor = np.zeros(sh.l_max + 1)
            factor[:effective_l + 1] = spectral_smoothing_factors(
                effective_l, retained)
            factor = cp.asarray(factor)
            coeffs = coeffs * factor[:, None]
            synthesized = sh.inv_transform(coeffs).real
            w = cp.asarray(sh.weights, dtype=cp.float64)
            filtered_rel = float(
                cp.sqrt(cp.sum(w * (synthesized - sampled) ** 2))
                / cp.sqrt(cp.sum(w * sampled ** 2)))
        if not bool(cp.any(coeffs)):
            raise TopographyError(
                "the imported terrain is identically zero; use "
                "Topography.flat()")
        parameters = {k: v for k, v in raster.provenance.items()
                      if v is None or isinstance(v, (str, int, float, bool))}
        parameters.update(settings)
        parameters.update({
            "raster_shape": f"{raster.shape[0]}x{raster.shape[1]}",
            "raster_resolution_deg": raster.resolution_deg,
            "registration": raster.registration,
            "clip_below_m": clip,
            "l_cut": None if l_cut is None else int(l_cut),
            SMOOTHING_RETAINED_KEY: retained,
            SMOOTHING_BAND_KEY: (None if retained is None
                                 else int(effective_l)),
            "projection_residual": rel,
            "smoothed_residual": filtered_rel,
            "source_min_m": float(raster.elevation_m.min()),
            "source_max_m": float(raster.elevation_m.max()),
            "sampled_min_m": float(values.min()),
            "sampled_max_m": float(values.max()),
            "elevation_min_m": float(synthesized.min()),
            "elevation_max_m": float(synthesized.max()),
        })
        return cls(coeffs, preset="imported", parameters=parameters)

    @classmethod
    def williamson5_cone(cls, planet, *,
                         height_m: float = W5_CONE_HEIGHT_M,
                         lat_deg: float = 30.0, lon_deg: float = -90.0,
                         radius_rad: float = W5_CONE_RADIUS_RAD) -> "Topography":
        """A conical mountain; by default that of Williamson et al. (1992) case 5.

        The published values are hs0 = 2000 m, R0 = pi/9 and center
        (pi/6, 3*pi/2), with coordinate-plane distance and wrapped longitude
        (see :func:`williamson5_cone_elevation`). ``tropoi run swe --topography
        cone`` sets all four.

        Projection policy: the analytic cone is evaluated at the planet's
        state-grid points and analyzed ONCE with the backend's own
        transform at the full model truncation (the shallow-water core's
        linear topographic term is spectrally symmetric, so no dealiasing
        cut is applied — unlike the PE ``l_cut`` pathway). The cone is not
        band-limited: the constructor MEASURES and RECORDS its projection
        error (relative L2 residual, synthesized elevation extrema on the
        state sampling, peak undershoot) in ``parameters`` instead of
        demanding smoothness, and rejects only a qualitatively degraded
        representation (see :data:`W5_CONE_MAX_PROJECTION_RESIDUAL`).
        Because the analysis uses each backend's own quadrature, the stored
        coefficients are backend-dependent at the ~1e-2 relative level
        (measured at l_max=21); this is characterized in the test suite
        rather than hidden behind a shared construction.
        """
        height = _require("cone height_m", height_m, positive=True,
                          hi=MAX_MOUNTAIN_HEIGHT_M)
        sh = planet.sh
        grid = planet.grid
        lat = cp.asarray(grid.point_latitudes, dtype=cp.float64)
        lon = cp.asarray(grid.point_longitudes, dtype=cp.float64)
        analytic = williamson5_cone_elevation(
            lat, lon, height_m=height, radius_rad=radius_rad,
            lat_rad=W5_CONE_LAT_RAD if lat_deg == 30.0 else math.radians(lat_deg),
            lon_rad=W5_CONE_LON_RAD if lon_deg == -90.0 else math.radians(lon_deg))

        coeffs, synthesized, rel = _analyze_elevation(sh, analytic)
        if not (rel <= W5_CONE_MAX_PROJECTION_RESIDUAL):
            raise TopographyError(
                f"the Williamson-5 cone is not representable at the model "
                f"truncation l_max={sh.l_max} on this grid: relative "
                f"projection residual {rel:.3f} exceeds "
                f"{W5_CONE_MAX_PROJECTION_RESIDUAL} (the projected terrain "
                "is no longer qualitatively the canonical cone). Raise the "
                "spectral resolution.")

        elev_min = float(synthesized.min())
        elev_max = float(synthesized.max())
        parameters = {
            "height_m": height,
            "radius_rad": radius_rad,
            "lat_center_deg": lat_deg,
            "lon_center_deg": lon_deg,
            "projection_residual": rel,
            "elevation_min_m": elev_min,
            "elevation_max_m": elev_max,
            "peak_error_m": height - elev_max,
        }
        return cls(coeffs, preset="williamson5_cone", parameters=parameters)
