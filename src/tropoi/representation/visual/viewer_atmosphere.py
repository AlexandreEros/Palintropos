"""Selections of atmospheric archives: sample sets per role, existing kernels.

The selection's roles choose a set of sample points per coordinate; each
saved state is then evaluated on the tensor product of the horizontal sets
with the kernels that already defined the viewer's numbers, unchanged:

* native full levels: :func:`~tropoi.representation.diagnostics.pe_levels.
  reconstruct_levels` (exact band-limited synthesis at any points);
* a fixed σ, p, Z or Z − Zₛ surface: :func:`~tropoi.representation.
  diagnostics.pe_surfaces.pressure_surface` (linear in ln σ between the
  bracketing native levels; masked, never extrapolated);
* surface fields: exact synthesis of ln pₛ, the terrain or a BVE/SWE state;
  surface and ground temperatures bilinear between native horizontal nodes.

Horizontal sample sets, by role:

* ``x``/``y``: the 2° display mesh (latitudes −90…90; longitudes −180…180 with
  the closing meridian), as the sections always used;
* ``fixed``: the requested point, or the nearest native Gaussian node when
  snapping is requested on a Gaussian grid;
* ``reduce``: the native Gaussian state grid, where the means are exact
  quadratures (longitude: plain mean over the equally spaced longitudes;
  latitude: Gauss–Legendre weights, ∝ cos φ dφ). When either horizontal
  coordinate is reduced, an axis along the other is also taken at the native
  nodes, so the whole result lives on the grid its quadrature is defined on
  (the zonal mean's long-standing rule).

The globe of the main page draws one saved state on one surface; it asks for
the binary frame (``options.format = "frame"``), which is
:meth:`FrameProvider.slice`, the same evaluator as before.
"""
from __future__ import annotations

import numpy as np

from tropoi.representation.diagnostics.held_suarez_sections import state_grid
from tropoi.representation.diagnostics.pe_continuity import (
    STAGGERING, continuity_surface, interface_geometry, reconstruct_continuity)
from tropoi.representation.diagnostics.pe_levels import LEVEL_FIELDS, reconstruct_levels
from tropoi.representation.diagnostics.pe_structure import mass_streamfunction
from tropoi.representation.diagnostics.pe_surfaces import SurfaceUnavailableError, interpolate_log_sigma, pressure_surface
from tropoi.representation.diagnostics.spectral import kinetic_energy_modes
from tropoi.representation.visual.selection import (
    MAX_STATES, TIME_MEAN, WIND_LAYER, SelectionError, _arrange, _plain, axis, latitude_axis, longitude_axis,
    reductions, time_samples, time_weights)
from tropoi.spatial.laplacian import invert_laplacian, laplacian_eigenvalues
from tropoi.spatial.grids.quadrature import gauss_latitude_nodes
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon, synthesize_wind_latlon

REPRESENTATIONS = {
    "native": dict(label="Native full level", units=""),
    "sigma": dict(label="Nominal σ = p/pₛ", units=""),
    "pressure": dict(label="Pressure p", units="Pa"),
    "geopotential_height": dict(label="Geopotential height Z = Φ/g above the model datum", units="m"),
    "height_above_surface": dict(
        label="Geopotential height above the local surface, Z − Zₛ", units="m",
        definition="Z − Zₛ with Zₛ the terrain height: a geopotential height relative to the "
                   "lower boundary, not a geometric altitude"),
}
#: The space in which values on a fixed surface between native levels are obtained.
INTERPOLATION = {
    "native": None,
    "sigma": "linear in ln σ between the bracketing native full levels",
    "pressure": "linear in ln σ (= ln p in a column) between the bracketing native full levels "
                "at their hydrostatic positions",
    "geopotential_height": "inversion of Φ, piecewise linear in ln σ between native levels",
    "height_above_surface": "inversion of Φ, piecewise linear in ln σ between native levels, "
                            "target Φ₀ = g (h + Zₛ) per column",
}
PSI = dict(name="Meridional mass streamfunction", symbol="ψ", units="kg s⁻¹", role="diagnostic",
           origin="derived", group="Dynamics", definition=(
               "ψ(φ, σ_{k+½}) = 2πa cos φ / g · Σ_{j≤k} [pₛ v_j] Δσ_j, integrated downward from ψ = 0 at "
               "σ = 0; positive for northward mass transport above the interface."))
CONVENTIONS = dict(
    pressure="p_k = σ_k pₛ at the nominal full level (Pa)",
    geopotential_height=("Z_k = Φ_k/g, Simmons–Burridge full-level geopotential, absolute, at the "
                         "hydrostatic level position σʰ_k (m above the model datum)"),
    wind="u eastward, v northward (m s⁻¹)")
LOWEST_AIR = "Air temperature at the lowest full level, not a surface temperature"
SLAB = "Saved surface temperature Tₛ"
#: Quantities a native-level reconstruction provides along a vertical axis.
AXIS_FIELDS = (*LEVEL_FIELDS, "wind_speed", "density")
NO_VERTICAL_MEAN = ("a vertical mean needs a mass (Δp) weighting rule, which this release does not "
                    "define")
NO_QUADRATURE = ("this archive's native grid is not a Gaussian latitude–longitude grid, so no "
                 "quadrature rule for a horizontal mean is defined")
MEAN = dict(
    longitude="plain mean over the equally spaced longitudes of the native Gaussian grid",
    latitude="area-weighted mean over the native Gauss–Legendre latitudes (Gauss weights, ∝ cos φ dφ)",
    time=TIME_MEAN)
#: The wind companions of a result that carries the wind layer.
WIND_COMPANIONS = dict(wind_u=dict(label="u", units="m s⁻¹", layer="wind"),
                       wind_v=dict(label="v", units="m s⁻¹", layer="wind"))
#: Below this area-rms speed a wind is at rest: its roundoff has no meaningful split
#: (the figure path's ``evaluate.REST_SPEED_MS``).
REST_SPEED_MS = 1.0e-9
PSI_CONVENTION = (
    "ψ = ∇⁻²ζ on the sphere: ψ_lm = −a² ζ_lm / (l(l+1)), with the l = 0 coefficient (the mean, "
    "which carries no velocity) set to 0; v_rot = r̂ × ∇ψ, so the rotational wind keeps larger ψ "
    "on its right; units m² s⁻¹")
KE_SPLIT = (
    "E_rot = ½∫|∇ψ|² dA and E_div = ½∫|∇χ|² dA over the sphere, from the ζ and δ coefficients of the "
    "surface shown (area-weighted, not mass-weighted: the Helmholtz parts are orthogonal only under "
    "the uniform area measure, so only then do their energies add). Share = E_div / (E_rot + E_div)")
PSI_P_SURFACE = ("on a surface of constant pressure or height the interpolation weight varies along the "
                 "surface, so the interpolated wind has no streamfunction from the levels' ζ; use a native "
                 "level or a σ surface")


def _wind_capability(manifest, field):
    """Whether a longitude × latitude result of a quantity can carry the wind layer, and why not."""
    solver, fields = manifest["source"].get("solver"), manifest["fields"]
    if solver not in ("pe", "bve", "swe") or "u" not in fields or "v" not in fields:
        return dict(available=False, reason="this archive has no horizontal wind")
    if solver == "pe" and not field.get("levels"):
        return dict(available=False, reason="it has no vertical level, and the wind has one per level: "
                                            "show a quantity on a fixed level to draw the wind there")
    psi = (["native", "sigma"] if solver == "pe" else ["none"])
    return dict(available=True, styles=["psi_contours", "streamlines", "quiver"], definition=WIND_LAYER,
                psi_surfaces=psi, psi_unavailable=PSI_P_SURFACE if solver == "pe" else None)


def _excluded(representation, field):
    """A surface of constant p shows p; of constant Z shows Z: not offered."""
    return ((representation == "pressure" and field == "pressure") or
            (representation in ("geopotential_height", "height_above_surface")
             and field in ("geopotential_height", "geopotential")))


def _quadrature(manifest):
    g = manifest["geometry"]
    return g.get("grid") == "latlon" and bool(g.get("nlat")) and bool(g.get("nlon"))


def _horizontal_caps(quadrature):
    roles = ["x", "y", "fixed"] + (["reduce"] if quadrature else [])
    out = dict(roles=roles)
    if quadrature:
        return {c: dict(out, reduce=reductions(MEAN[c])) for c in ("longitude", "latitude")}
    return {c: dict(out, unavailable=dict(reduce=NO_QUADRATURE)) for c in ("longitude", "latitude")}


def describe(manifest) -> dict:
    """The explorer description of an atmospheric viewer manifest: per
    quantity, what each coordinate accepts."""
    fields, ops = manifest["fields"], manifest["operations"]
    full = (manifest["axes"].get("vertical") or {}).get("full_levels") or []
    interfaces = (manifest["axes"].get("vertical") or {}).get("interfaces") or []
    structure = ops.get("structure", [])
    quadrature = _quadrature(manifest)
    levels = [dict(index=k, label=f"{k + 1} · σ = {float(s):.6g}", sigma=float(s))
              for k, s in enumerate(full)]
    spectral = manifest["source"].get("solver") in ("bve", "swe", "pe")
    time = dict(roles=["x", "y", "fixed", "reduce"], reduce=reductions(MEAN["time"]))
    no_axis = "this archive has no native-level column evaluator" if "structure" not in ops else None
    quantities = {}
    for key in ops.get("map", []):
        if key == "wind":
            continue
        field = fields[key]
        staggering = field.get("staggering")
        interface = staggering == "interface"
        q = dict(presentation=field["presentation"], sources=field.get("inputs") or [key],
                 evaluation=("exact band-limited synthesis" if spectral and key != "surface_temperature"
                             else "bilinear between native slab nodes"),
                 horizontal="global", time_axis="snapshots")
        if staggering:
            q["evaluation"] = "instantaneous PE continuity from each saved state"
        coordinates = dict(_horizontal_caps(quadrature), time=time)
        if key == "ground_temperature":
            centres = manifest["axes"]["substrate"]["centres"]
            q.update(time_axis="ground", evaluation="bilinear horizontally at native substrate depths",
                     vertical=dict(domain="substrate",
                         representations=dict(depth=dict(label="Depth", units="m")),
                         levels=[dict(index=k, depth=d, label=f"{d:.6g} m", time_axis="ground")
                                 for k, d in enumerate(centres)]))
            coordinates["vertical"] = dict(roles=["fixed", "x", "y"], fixed=["depth"],
                                           axis=["depth"], per_sample=[], unavailable={})
        elif field.get("levels"):
            fixed = ["native"] + [r for r in ("sigma", "pressure", "geopotential_height", "height_above_surface")
                                  if key in ops.get(r, []) and not _excluded(r, key)]
            on_axis = bool(staggering) or ("structure" in ops and key in AXIS_FIELDS)
            per_sample = [r for r in ("geopotential_height", "height_above_surface", "pressure")
                          if (r != "height_above_surface" or "height_above_surface" in ops)] if on_axis else []
            if staggering and "geopotential_height" not in fields:
                per_sample = ["pressure"]
            # Min/Max over the native levels need no weights; the mean needs an approved rule.
            vertical = dict(roles=["fixed"] + (["x", "y", "reduce"] if on_axis else []), fixed=fixed,
                            axis=["sigma"] if on_axis else [], per_sample=per_sample,
                            reduce=reductions() if on_axis else {},
                            reduce_unavailable=dict(mean=NO_VERTICAL_MEAN), unavailable={})
            if not on_axis:
                reason = no_axis or "not reconstructed on native levels"
                vertical["unavailable"].update(x=reason, y=reason, reduce=reason)
            coordinates["vertical"] = vertical
            representations = dict(REPRESENTATIONS)
            native_levels = levels
            if interface:
                representations["native"] = dict(label="Native layer interface", units="")
                for r in ("sigma", "pressure"):
                    representations[r] = dict(representations[r], includes_zero=True)
                native_levels = [dict(index=k, label=f"Interface {k} · σ = {s:.6g}", sigma=s)
                                 for k, s in enumerate(interfaces)]
            q["vertical"] = dict(domain="atmosphere", levels=native_levels,
                                 representations=representations)
            if staggering:
                q["vertical"]["staggering"] = staggering
        else:
            coordinates["vertical"] = dict(roles=["none"])
            q["vertical"] = None
        q["coordinates"] = coordinates
        q["layers"] = dict(wind=(
            dict(available=False, reason="Wind overlays are unavailable for mass-continuity diagnostics")
            if staggering else _wind_capability(manifest, field)))
        quantities[key] = q
    if "zonal_mean" in structure and quadrature:
        only_mean = "ψ is defined from the longitude mean [pₛ v]"
        quantities["mass_streamfunction"] = dict(
            presentation=PSI, sources=["v", "ln_ps"], horizontal="global", time_axis="snapshots",
            layers=dict(
                wind=dict(available=False, reason="ψ is a latitude × σ field"),
                # Top-down integration gives northward flux +∂σψ and downward
                # flux −∂φψ (continuity), so high ψ lies on the left in (φ, σ).
                contours=dict(x="latitude", y="vertical", high_side="left", units=PSI["units"],
                              description="meridional overturning, arrows along the mass circulation")),
            evaluation="native Gaussian grid; [pₛ v] formed per state before the longitude mean",
            vertical=dict(domain="atmosphere", representations={"sigma": REPRESENTATIONS["sigma"]},
                          levels=[dict(index=k, label=f"interface {k} · σ = {float(s):.6g}", sigma=float(s))
                                  for k, s in enumerate(interfaces)]),
            coordinates=dict(
                longitude=dict(roles=["reduce"], reduce={"mean": MEAN["longitude"]},
                               reduce_unavailable=dict(min=only_mean, max=only_mean),
                               unavailable=dict(x=only_mean, y=only_mean, fixed=only_mean)),
                latitude=dict(roles=["x", "y"], unavailable=dict(
                    fixed="ψ is offered as a latitude × σ field", reduce="ψ is offered as a latitude × σ field")),
                vertical=dict(roles=["x", "y"], fixed=[], axis=["sigma"], unavailable=dict(
                    fixed="ψ is offered as a latitude × σ field", reduce=NO_VERTICAL_MEAN)),
                time=dict(roles=["fixed", "reduce"], reduce={"mean": MEAN["time"] + "; ψ is formed from the "
                                                                             "time mean of [pₛ v]"},
                          reduce_unavailable=dict(min="ψ is formed from the time mean of [pₛ v]",
                                                  max="ψ is formed from the time mean of [pₛ v]"),
                          unavailable=dict(x="ψ histories are not offered in this release",
                                           y="ψ histories are not offered in this release"))))
    for key, product in manifest["diagnostics"].items():
        if product["kind"] == "series":
            none = dict(roles=["none"])
            quantities["series:" + key] = dict(
                presentation=product["presentation"], sources=[product["path"]], horizontal="none",
                vertical=None, time_axis=product["time_axis"], recorded=key,
                evaluation="recorded by the run at its own cadence",
                coordinates=dict(longitude=none, latitude=none, vertical=none,
                                 time=dict(roles=["x"], unavailable=dict(
                                     reduce="recorded series are shown as recorded"))))
    return dict(quantities=quantities,
                horizontal=dict(kind="spectral" if spectral else manifest["geometry"].get("grid"),
                                grid=manifest["geometry"].get("grid")))


# ----------------------------------------------------------------------
# Plan: one sample set per coordinate
# ----------------------------------------------------------------------

def _native(provider):
    """Native Gaussian state grid: latitudes north to south, longitudes, Gauss weights."""
    g = provider.geometry
    lat, lon, _ = state_grid(g["nlat"], g["nlon"])
    return lat, lon, gauss_latitude_nodes(g["nlat"])[1]


def _snap(provider, coordinate, value, sel):
    if not (sel["options"]["snap"] and provider.geometry.get("grid") == "latlon"):
        return value, False
    lat, lon, _ = _native(provider)
    if coordinate == "latitude":
        return float(lat[int(np.abs(lat - value).argmin())]), True
    return float(lon[int(np.abs((lon - value % 360 + 180) % 360 - 180).argmin())]), True


def plan(provider, sel):
    key = sel["quantity"]
    quantity = provider.manifest["explorer"]["quantities"][key]
    native = any(sel[c]["role"] == "reduce" for c in ("longitude", "latitude"))
    coordinates, axes = {}, {}
    lat_n, lon_n, weights = _native(provider) if native else (None, None, None)
    out = dict(presentation=quantity["presentation"], coordinates=coordinates, axes=axes,
               max_samples=MAX_STATES, companions={}, notes=[], reverse_latitude=False)
    solar = sel["longitude"].get("representation") == "solar"
    if solar:
        out["notes"].append("Local solar noon is 12 h at the substellar meridian of each saved sample.")
        out["solar"] = sel["longitude"]["role"] != "reduce"
    for c in ("latitude", "longitude"):
        part = sel[c]
        if part["role"] == "fixed":
            value = part["value"]
            if solar and c == "longitude":
                value, snapped = value % 24, False
            else:
                value, snapped = _snap(provider, c, value, sel)
                if c == "longitude":
                    value = (value + 180) % 360 - 180
            out[c] = dict(role="fixed", points=np.array([value]))
            coordinates[c] = dict(role="fixed", value=value, requested=part["value"],
                                  sampling="native Gaussian grid node" if snapped else
                                  "exact band-limited synthesis at the requested point")
        elif native:
            points = lat_n if c == "latitude" else lon_n
            if c == "longitude" and part["role"] != "reduce":
                points = np.sort((points + 180) % 360 - 180)
            out[c] = dict(role=part["role"], points=points,
                          weights=weights if (c == "latitude" and part["role"] == "reduce") else None)
            label = (f"{points.size} Gauss–Legendre nodes" if c == "latitude" else
                     f"{points.size} equally spaced native longitudes")
            if part["role"] == "reduce":
                coordinates[c] = dict(role="reduce", op=part["op"], rule=MEAN[c], nodes=label,
                                      domain="the whole sphere" if c == "latitude" else "the full circle")
            else:
                coordinates[c] = dict(role=part["role"], sampling="native Gaussian grid nodes: " + label)
            if c == "latitude":
                out["reverse_latitude"] = True        # evaluated north to south, shown south to north
                if part["role"] != "reduce":
                    axes[c] = latitude_axis(points[::-1], label=f"Latitude ({label})")
            elif part["role"] != "reduce":
                width = 360.0 / points.size
                axes[c] = longitude_axis(points, edges=list(points - width / 2) + [points[-1] + width / 2])
                axes[c]["limits"] = [-180, 180]
        else:
            points = provider.lat if c == "latitude" else np.linspace(-180, 180, provider.lon.size + 1)
            out[c] = dict(role=part["role"], points=points)
            coordinates[c] = dict(role=part["role"], sampling="exact band-limited synthesis on the 2° display mesh")
            axes[c] = latitude_axis(points) if c == "latitude" else longitude_axis(points)
        if solar and c == "longitude" and part["role"] in ("x", "y"):
            old_axis = axes[c]
            hours = old_axis["values"] if "values" in old_axis else out[c]["points"]
            hours = np.asarray(hours) / 15 + 12
            axes[c] = axis("longitude", "solar", "Local solar hour", "h", hours,
                           ticks="solar", limits=[0, 24],
                           edges=(np.asarray(old_axis["edges"]) / 15 + 12) if old_axis.get("edges") else None)
            out[c]["points"] = hours
    if key == "mass_streamfunction":
        _psi_plan(provider, sel, out)
    elif key == "ground_temperature":
        v = sel["vertical"]
        depth = provider.manifest["axes"]["substrate"]
        out["coordinates"]["vertical"] = dict(v, sampling="native substrate cell centres")
        if v["role"] == "fixed":
            out["ground_row"] = ground_row(depth["centres"], v["value"])
        else:
            axes["vertical"] = axis("vertical", "depth", "Depth", "m", depth["centres"],
                                    edges=depth["interfaces"], downward=True)
    else:
        _vertical_plan(provider, sel, quantity, out)
    if key in STAGGERING:
        out["notes"].append("Continuity is evaluated from each saved state before coordinate reductions.")
    if sel["options"].get("wind"):
        out["companions"].update(WIND_COMPANIONS)
        out["notes"].append("Wind layer: " + WIND_LAYER + ".")
    t = sel["time"]
    if t["role"] == "fixed":
        coordinates["time"] = dict(role="fixed", axis=t["axis"], index=t["index"],
                                   seconds=provider.manifest["time_axes"][t["axis"]]["values"][t["index"]])
    out["sampling"] = "; ".join(f"{c} {d.get('sampling') or d.get('rule')}" for c, d in coordinates.items()
                                if c in ("longitude", "latitude"))
    return out


def _reference(provider):
    physics = provider.manifest["physics"]
    return physics.get("reference_pressure") or physics.get("surface_pressure")


def _sigma_axis(provider, centres, edges, label, *, interface=False):
    rows = [dict(kind="level", label=f"interface {k}" if interface else f"level {k + 1}")
            for k in range(len(centres))]
    y = axis("vertical", "sigma", label, "", centres, edges=edges,
             scale="linear" if interface else "log", downward=True, rows=rows)
    if _reference(provider):
        y["secondary"] = dict(label="nominal p ≈ σ × p_ref", factor=_reference(provider), units="Pa")
    return y


def _vertical_plan(provider, sel, quantity, out):
    v, coordinates = sel["vertical"], out["coordinates"]
    if v["role"] == "none":
        coordinates["vertical"] = dict(role="none")
        return
    rep = v["representation"]
    metadata = quantity["vertical"]
    staggering = metadata.get("staggering")
    interface = staggering == "interface"
    native_label = "native layer interfaces" if interface else "native full levels"
    if v["role"] == "fixed":
        interpolation = INTERPOLATION[rep]
        if interface and rep != "native":
            interpolation = "linear in σ between layer interfaces"
            if rep in ("geopotential_height", "height_above_surface"):
                interpolation += " after hydrostatic inversion"
        coordinates["vertical"] = dict(role="fixed", representation=rep, value=v["value"],
                                       label=metadata["representations"][rep]["label"], interpolation=interpolation)
        if (interface and provider._context.gravity is not None
                and {sel["longitude"]["role"], sel["latitude"]["role"]} == {"x", "y"}):
            out["companions"]["interface_height"] = dict(label="Interface height", units="m")
        if interface and v["value"] == 0 and rep in ("native", "sigma", "pressure"):
            out["notes"].append("The σ = 0 boundary has no finite height. The globe draws it at the highest full level.")
        return
    context = provider._context if staggering else provider._structure_context()
    heights = context.gravity is not None
    if v["role"] == "reduce":
        coordinates["vertical"] = dict(role="reduce", op=v["op"], representation="native",
                                       nodes=f"{len(metadata['levels'])} {native_label}",
                                       domain=f"the {native_label} of the column")
        out["vertical"] = dict(heights=heights)
        return
    coordinates["vertical"] = dict(role=v["role"], representation=rep, sampling=native_label)
    if rep == "sigma":
        centres, edges = context.full_levels, context.sigma_interfaces
        if interface:
            centres, edges = edges, (edges[0], *centres, edges[-1])
        out["axes"]["vertical"] = _sigma_axis(provider, centres, edges, f"Nominal σ, {native_label}",
                                              interface=interface)
    else:
        # Positions move with the column: filled from the evaluated sample in finish().
        out["axes"]["vertical"] = None
        coordinates["vertical"]["positions"] = ("this column's p = σpₛ" if rep == "pressure" else
                                                "this column's Z" if rep == "geopotential_height" else
                                                "this column's Z − Zₛ")
        if interface and rep != "pressure":
            out["notes"].append("The σ = 0 boundary has no finite geopotential height.")
    out["companions"]["pressure"] = dict(label="p", units="Pa")
    if heights and (not interface or rep in ("geopotential_height", "height_above_surface")):
        out["companions"]["geopotential_height"] = dict(label="Z", units="m")
        out["companions"]["surface_height"] = dict(label="Zₛ", units="m", surface=True)
    out["companions"]["surface_pressure"] = dict(label="pₛ", units="Pa", surface=True)
    single_column = sel["longitude"]["role"] in ("fixed", "reduce") and sel["latitude"]["role"] in ("fixed", "reduce")
    if not staggering and single_column and sel["time"]["role"] in ("fixed", "reduce"):
        for name, (label, units) in dict(temperature=("T", "K"), u=("u", "m s⁻¹"), v=("v", "m s⁻¹")).items():
            # Values of the column, tabulated under the quantity's statistic: they take it (F-1).
            out["companions"].setdefault(name, dict(label=label, units=units, statistic="quantity"))
        if sel["quantity"] == "temperature" and "surface_temperature" in provider.manifest["fields"]:
            axes = provider.manifest["time_axes"]
            if all(axes["snapshots"]["values"][i] in axes["slab"]["values"] for i in time_samples(sel)):
                out["companions"]["surface_temperature"] = dict(label="Tₛ (slab)", units="K", surface=True,
                                                                statistic="quantity")
            else:
                out["notes"].append("The slab temperature is not shown: no slab was saved at " +
                                    ("every state selected." if sel["time"]["role"] == "reduce" else "this state."))
    out["vertical"] = dict(heights=heights)


def _psi_plan(provider, sel, out):
    context = provider._structure_context()
    interfaces = list(context.sigma_interfaces)
    out["coordinates"]["vertical"] = dict(role=sel["vertical"]["role"], representation="sigma",
                                          sampling="layer interfaces")
    out["axes"]["vertical"] = _sigma_axis(provider, interfaces, [interfaces[0], *context.full_levels, interfaces[-1]],
                                          "Nominal σ at layer interfaces")
    out["companions"] = {}
    out["notes"].append("ψ is formed from the time mean of [pₛ v] over the selected states; the bottom "
                        "(σ = 1) row is the whole-column northward mass flux and is not forced to zero.")


# ----------------------------------------------------------------------
# Per-state evaluation
# ----------------------------------------------------------------------

def _wind(values):
    return np.hypot(values["u"], values["v"])


def density(pressure, temperature, gas_constant):
    """ρ = p/(R T): ideal gas, p and T at the same samples, R the run's recorded constant."""
    if not gas_constant:
        raise SelectionError("Air density needs the gas constant the run records; this run records none")
    with np.errstate(divide="ignore", invalid="ignore"):       # masked samples carry no valid T
        return np.asarray(pressure, dtype=float) / (float(gas_constant) * np.asarray(temperature, dtype=float))


def _field(values, key, gas_constant=None):
    if key == "density":
        return density(values["pressure"], values["temperature"], gas_constant)
    return _wind(values) if key in ("wind", "wind_speed") else values[key]


def _surface(provider, index, key, lat, lon):
    """A field without vertical coordinate at saved state ``index``: ``(nlat, nlon)``.

    Shallow-water samples where the layer has no thickness are NaN for every
    quantity, the predicate of ``FrameProvider.slice``."""
    times = provider.manifest["time_axes"]["snapshots"]["values"]
    if key == "surface_temperature":
        from tropoi.representation.visual.viewer_fields import _slab_map
        slab_times = provider.manifest["time_axes"]["slab"]["values"]
        if times[index] not in slab_times:
            raise SelectionError("No surface snapshot at the saved state "
                                 f"{index} (t = {times[index]} s); surface temperatures are saved at their own times")
        return _slab_map(provider._read("slab", slab_times.index(times[index])), provider.geometry, lat, lon)
    if provider.solver == "pe" and key == "terrain":
        lm = provider._terrain_lm
        return np.zeros((lat.size, lon.size)) if lm is None else synthesize_latlon(lm, lat, lon)
    frame = provider._read("state", index)
    if provider.solver == "pe":
        if key == "ln_ps":
            return np.exp(synthesize_latlon(frame[-1], lat, lon))
        if key in STAGGERING:
            values, _ = reconstruct_continuity(frame, provider._context, lat, lon, key)
            return values
        raise SelectionError(f"{key} has native levels: give the vertical coordinate a role")
    if provider.solver not in ("bve", "swe"):
        raise SelectionError("Run has no evaluator for this selection")
    return _wet(provider, frame, lat, lon, _single_layer(provider, frame, key, lat, lon))


def _wet(provider, frame, lat, lon, *fields):
    """Single-layer fields with NaN where a shallow-water layer has no thickness."""
    if provider.solver == "swe":
        thickness = provider.physics["mean_depth_m"] + synthesize_latlon(frame[2], lat, lon) / provider.physics["gravity"]
        fields = tuple(np.where(thickness > 0, f, np.nan) for f in fields)
    return fields if len(fields) > 1 else fields[0]


def _single_layer(provider, frame, key, lat, lon):
    """A barotropic or shallow-water field of one state, unmasked: ``(nlat, nlon)``."""
    swe = provider.solver == "swe"
    zeta = frame[0] if swe else frame
    delta = frame[1] if swe else np.zeros_like(zeta)
    if key in ("u", "v", "wind", "wind_speed"):
        u, v = synthesize_wind_latlon(zeta, delta, provider.radius, lat, lon)
        return np.hypot(u, v) if key in ("wind", "wind_speed") else (u if key == "u" else v)
    if key in ("zeta", "delta"):
        return synthesize_latlon(zeta if key == "zeta" else delta, lat, lon)
    terrain = (np.zeros((lat.size, lon.size)) if provider._terrain_lm is None
               else synthesize_latlon(provider._terrain_lm, lat, lon))
    if not swe:
        raise SelectionError(f"Unavailable field {key!r}")
    gravity = provider.physics["gravity"]
    phi = synthesize_latlon(frame[2], lat, lon)
    thickness = provider.physics["mean_depth_m"] + phi / gravity
    height = terrain + thickness
    values = dict(phi=phi, terrain=terrain, layer_depth=thickness, free_surface_height=height,
                  free_surface_geopotential=gravity * height)
    return values[key]


def _surface_wind(provider, index, lat, lon):
    """(u, v) of a single-layer (BVE, SWE) state, one synthesis: ``(nlat, nlon)`` each, masked like the field."""
    frame = provider._read("state", index)
    swe = provider.solver == "swe"
    zeta = frame[0] if swe else frame
    delta = frame[1] if swe else np.zeros_like(zeta)
    return _wet(provider, frame, lat, lon, *synthesize_wind_latlon(zeta, delta, provider.radius, lat, lon))


def _fixed_surface(provider, frame, key, lat, lon, rep, value, wind=False):
    """The quantity on one fixed vertical surface: ``(nlat, nlon)``, NaN where masked.

    ``wind``: return ``(values, {"wind_u": u, "wind_v": v})``, the winds on
    the same surface from the same evaluation (the kernels reconstruct them
    in any case), masked where the quantity's surface is masked."""
    context = provider._context
    if key in STAGGERING:
        values, mask, _ = continuity_surface(frame, context, lat, lon, key, rep, value)
        return np.where(mask == 0, values, np.nan)
    if rep == "native":
        if int(value) != value or not 0 <= value < context.nlev:
            raise SelectionError("Native level must be a zero-based full-level index")
        heights = context.gravity is not None
        levels = reconstruct_levels(frame, context, lat, lon, [int(value)],
                                    vorticity_divergence=key in ("zeta", "delta"), heights=heights)
        values = {name: arr[0] for name, arr in levels.values.items()}
        out = _field(values, key, context.r_dry)
        if not wind:
            return out
        return out, dict(wind_u=np.array(values["u"], dtype=float), wind_v=np.array(values["v"], dtype=float))
    if rep != "sigma" and key in ("zeta", "delta"):
        raise SelectionError("Vorticity and divergence require a native or sigma surface")
    try:
        surface = pressure_surface(frame, context, lat, lon, (rep, value))
    except SurfaceUnavailableError:
        out = np.full((len(lat), len(lon)), np.nan)
        if wind:
            return out, dict(wind_u=out.copy(), wind_v=out.copy())
        return out
    values = dict(surface.values)
    if rep in ("geopotential_height", "height_above_surface") and key == "geopotential":
        values["geopotential"] = values["geopotential_height"] * context.gravity
    if rep == "pressure" and "pressure" not in values:
        values["pressure"] = np.full(surface.mask.shape, float(value))      # the surface's own p
    out = np.array(_field(values, key, context.r_dry), dtype=float)
    out[surface.mask != 0] = np.nan
    if not wind:
        return out
    winds = {}
    for name, component in (("wind_u", "u"), ("wind_v", "v")):
        winds[name] = np.array(values[component], dtype=float)
        winds[name][surface.mask != 0] = np.nan
    return out, winds


def ground_row(centres, depth):
    for row, centre in enumerate(centres):
        if np.isclose(depth, centre, rtol=1e-9, atol=1e-12):
            return row
    raise SelectionError("Choose an archived ground depth")


def samples(provider, sel, plan_, indices):
    """Yield ``(seconds, values (nv, nlat, nlon), companions)`` per saved state."""
    key = sel["quantity"]
    lat, base_lon = plan_["latitude"]["points"], plan_["longitude"]["points"]
    times = provider.manifest["time_axes"][sel["time"]["axis"]]["values"]
    v = sel["vertical"]
    flip = (lambda a: a[..., ::-1, :]) if plan_["reverse_latitude"] else (lambda a: a)
    # The engine's own time weights (selection.time_weights), so the wind's spectral mean is
    # the same mean as the field's.
    w = time_weights([times[i] for i in indices]) if sel["time"]["role"] == "reduce" else None
    weights = {} if w is None else dict(zip(indices, w))
    for index in indices:
        lon = base_lon
        if plan_.get("solar"):
            star = provider.manifest["star"]["axes"][sel["time"]["axis"]][index]
            lon = (star["longitude"] + 15 * (base_lon - 12)) % 360
            if sel["longitude"]["role"] == "fixed":
                fixed, _ = _snap(provider, "longitude", lon[0], sel)
                lon = np.array([fixed])
        lon = lon % 360
        if key == "ground_temperature":
            from tropoi.representation.visual.viewer_fields import _slab_map
            values = provider._read("ground", index)
            if "ground_row" in plan_:
                values = values[[plan_["ground_row"]]]
            yield times[index], flip(np.stack([
                _slab_map(row, provider.geometry, lat, lon) for row in values])), {}
            continue
        if key == "mass_streamfunction":
            yield times[index], *_psi_sample(provider, index, lat, lon, flip)
            continue
        wind = sel["options"].get("wind", False)
        if wind:
            _accumulate_helmholtz(provider, sel, plan_, index, weights.get(index, 1.0))
        if v["role"] == "none":
            companions = {}
            if wind:
                u, v_ = _surface_wind(provider, index, lat, lon)
                companions = dict(wind_u=flip(u[None]), wind_v=flip(v_[None]))
            yield times[index], flip(_surface(provider, index, key, lat, lon)[None]), companions
            continue
        frame = provider._read("state", index)
        if v["role"] == "fixed":
            if "interface_height" in plan_["companions"]:
                values, mask, height = continuity_surface(
                    frame, provider._context, lat, lon, key, v["representation"], v["value"], geometry=True)
                yield times[index], flip(np.where(mask == 0, values, np.nan)[None]), {
                    "interface_height": flip(np.where(mask == 0, height, np.nan)[None])}
                continue
            result = _fixed_surface(provider, frame, key, lat, lon, v["representation"], v["value"], wind=wind)
            values, winds = result if wind else (result, {})
            yield times[index], flip(values[None]), {k: flip(a[None]) for k, a in winds.items()}
            continue
        if key in STAGGERING:
            values, companions = _continuity_stack(provider, frame, key, lat, lon, v, plan_["companions"])
            yield times[index], flip(values), {name: flip(arr) for name, arr in companions.items()}
            continue
        heights = plan_["vertical"]["heights"]
        levels = reconstruct_levels(frame, provider._context, lat, lon, None,
                                    vorticity_divergence=key in ("zeta", "delta"), heights=heights)
        companions = {}
        for name in plan_["companions"]:
            if name == "surface_pressure":
                companions[name] = flip(levels.surface_pressure[None])
            elif name == "surface_height":
                companions[name] = flip((np.zeros((lat.size, lon.size)) if levels.surface_height is None
                                         else levels.surface_height)[None])
            elif name == "surface_temperature":
                companions[name] = flip(_surface(provider, index, name, lat, lon)[None])
            else:
                companions[name] = flip(levels[name])
        yield times[index], flip(_field(levels.values, key, provider._context.r_dry)), companions


def _continuity_stack(provider, frame, key, lat, lon, vertical, requested):
    context = provider._context
    values, ps = reconstruct_continuity(frame, context, lat, lon, key)
    interface = STAGGERING[key] == "interface"
    sigma = context.sigma_interfaces if interface else context.full_levels
    companions = {}
    if "surface_pressure" in requested:
        companions["surface_pressure"] = ps[None]
        companions["pressure"] = np.asarray(sigma)[:, None, None] * ps
    if "geopotential_height" in requested:
        if interface:
            _, below = interface_geometry(frame, context, lat, lon)
            values = values[1:]                  # the top has no finite height coordinate
            companions["pressure"] = companions["pressure"][1:]
            heights = below / context.gravity
            terrain = heights[-1]
        else:
            full = reconstruct_levels(frame, context, lat, lon, winds=False,
                                      vorticity_divergence=False)
            heights = full["geopotential_height"]
            terrain = full.surface_geopotential / context.gravity
        companions["geopotential_height"] = heights
        companions["surface_height"] = terrain[None]
    return values, companions


def _surface_coefficients(provider, sel, index):
    """(ζ_lm, δ_lm or None, radius) of the wind on the selection's surface, or a reason string."""
    frame = provider._read("state", index)
    if provider.solver in ("bve", "swe"):
        return (frame[0], frame[1], provider.radius) if provider.solver == "swe" else (frame, None, provider.radius)
    context, v = provider._context, sel["vertical"]
    k_count = context.nlev
    if v["representation"] == "native":
        k = int(v["value"])
        return frame[k], frame[k_count + k], context.radius_m
    if v["representation"] == "sigma":
        # The same weight at every node (pe_surfaces: constant-σ rules), so the surface's ζ and δ are
        # this combination of the levels' coefficients. Weights: the interpolant applied to unit columns.
        values, mask, _ = interpolate_log_sigma(context.full_levels, {"w": np.eye(k_count)},
                                                np.full(k_count, float(v["value"])))
        if (mask != 0).any():
            return "the σ surface lies outside the native full levels"
        w = values["w"]
        return (np.tensordot(w, frame[:k_count], axes=1), np.tensordot(w, frame[k_count:2 * k_count], axes=1),
                context.radius_m)
    return PSI_P_SURFACE


def _accumulate_helmholtz(provider, sel, plan_, index, weight):
    """Add one state's ζ, δ coefficients (time-weighted) to ``plan_["helmholtz"]``."""
    acc = plan_.setdefault("helmholtz", dict(zeta=None, delta=None, total=0.0, reason=None, radius=None))
    if acc["reason"]:
        return
    got = _surface_coefficients(provider, sel, index)
    if isinstance(got, str):
        acc["reason"] = got
        return
    zeta, delta, radius = got
    acc["radius"] = float(radius)
    w = float(weight)
    acc["zeta"] = w * np.asarray(zeta) if acc["zeta"] is None else acc["zeta"] + w * np.asarray(zeta)
    if delta is not None:
        acc["delta"] = w * np.asarray(delta) if acc["delta"] is None else acc["delta"] + w * np.asarray(delta)
    acc["total"] += w


def helmholtz(zeta, delta, radius, lat, lon):
    """ψ on the mesh, the energy split and the rotational wind's peak speed (module constants).

    ``zeta``/``delta`` are (l, m) coefficients of one surface (``delta`` None: non-divergent)."""
    zeta = np.asarray(zeta)
    l_max = zeta.shape[0] - 1
    psi_lm = invert_laplacian(zeta, laplacian_eigenvalues(l_max, radius))
    psi = synthesize_latlon(psi_lm, lat, lon)
    rotational = float(kinetic_energy_modes(zeta, radius=radius).sum())
    divergent = 0.0 if delta is None else float(kinetic_energy_modes(delta, radius=radius).sum())
    total, area = rotational + divergent, 4.0 * np.pi * radius ** 2
    rest = bool(np.sqrt(2.0 * total / area) < REST_SPEED_MS)
    u, v = synthesize_wind_latlon(zeta, np.zeros_like(zeta), radius, lat, lon)
    return psi, dict(
        rotational_energy=rotational, divergent_energy=divergent,
        divergent_share=None if rest else divergent / total,
        rotational_rms_speed=float(np.sqrt(2.0 * rotational / area)),
        divergent_rms_speed=float(np.sqrt(2.0 * divergent / area)),
        rotational_max_speed=float(np.hypot(u, v).max()), at_rest=rest, non_divergent=delta is None)


def _wind_finish(provider, sel, plan_, payload):
    """ψ and the kinetic-energy split of the wind drawn, from the mean coefficients."""
    acc = plan_.get("helmholtz") or {}
    out = dict(definition=WIND_LAYER, components=["wind_u", "wind_v"])
    if acc.get("reason") or acc.get("zeta") is None:
        out["psi"] = dict(available=False, reason=acc.get("reason") or "no saved state")
        out["divergent"] = dict(available=False, reason=(
            "the selected surface has no spectral wind split; use a native level or a σ surface"))
        payload["wind"] = out
        return
    lat, lon = plan_["latitude"]["points"], plan_["longitude"]["points"] % 360
    zeta = acc["zeta"] / acc["total"]
    delta = None if acc["delta"] is None else acc["delta"] / acc["total"]
    psi, energy = helmholtz(zeta, delta, acc["radius"], lat, lon)
    masked = np.isnan(np.array(payload["companions"]["wind_u"]["values"], dtype=float))

    def companion(field, label, units):
        if plan_["reverse_latitude"]:
            field = field[::-1]
        values = np.array(_arrange(field[None, None], dict(time=0, vertical=1, latitude=2, longitude=3),
                                   sel["axes"]["x"], sel["axes"]["y"]), dtype=float)
        values[masked] = np.nan
        return dict(label=label, units=units, layer="wind", values=_plain(values))

    payload["companions"]["psi"] = companion(psi, "ψ (rotational)", "m² s⁻¹")
    if delta is None:
        u_div = v_div = np.zeros_like(psi)
    else:
        u_div, v_div = synthesize_wind_latlon(np.zeros_like(zeta), delta, acc["radius"], lat, lon)
    payload["companions"]["wind_divergent_u"] = companion(u_div, "Divergent u", "m s⁻¹")
    payload["companions"]["wind_divergent_v"] = companion(v_div, "Divergent v", "m s⁻¹")
    out["divergent"] = dict(available=True)
    out["psi"] = dict(available=True, convention=PSI_CONVENTION, radius_m=acc["radius"],
                      time_mean=sel["time"]["role"] == "reduce",
                      source="the time-weighted mean of the saved states' coefficients"
                      if sel["time"]["role"] == "reduce" else "the saved state's coefficients")
    out["kinetic_energy"] = dict(energy, rule=KE_SPLIT)
    if masked.any():
        out["kinetic_energy"]["coverage"] = ("Kinetic energies and the rotational maximum are of the whole sphere, "
                                             "masked cells included")
    payload["wind"] = out


def _psi_sample(provider, index, lat, lon, flip):
    """[pₛ v] of one state, longitude mean formed on the grid: ``(nlev, nlat, 1)``."""
    levels = reconstruct_levels(provider._read("state", index), provider._context, lat, lon, None,
                                vorticity_divergence=False)
    ps_v = (levels.surface_pressure[None] * levels["v"]).mean(axis=2)
    return flip(ps_v[..., None]), {}


def post(provider, sel, plan_, cube):
    """ψ from the time-reduced [pₛ v]: ``(1, nlev + 1, nlat, 1)``."""
    if sel["quantity"] != "mass_streamfunction":
        return cube
    context = provider._context
    lat = plan_["latitude"]["points"][::-1]
    psi = mass_streamfunction(cube[0, :, :, 0], context.sigma_interfaces, lat, context.radius_m, context.gravity)
    r = psi[-1]
    plan_["notes"].append(f"Bottom (σ = 1) whole-column flux: max |ψ| {float(np.abs(r).max()):.4g} kg s⁻¹, "
                          f"against max |ψ| {float(np.abs(psi).max()):.4g} kg s⁻¹ in the section.")
    return psi[None, :, :, None]


def finish(provider, sel, plan_, payload):
    """Axes whose positions come from the sample, single-column tables and markers."""
    if sel["options"].get("wind"):
        _wind_finish(provider, sel, plan_, payload)
    comp = payload.get("companions") or {}
    if plan_.get("solar") and payload.get("roles", {}).get("longitude") in ("x", "y"):
        t = sel["time"]
        index = t["index"] if t["role"] == "fixed" else t["last"]
        shown = payload[payload["roles"]["longitude"]]
        stars = provider.manifest["star"]["axes"][t["axis"]]
        shown["substellar_longitude"] = stars[index]["longitude"]
        if t["role"] in ("x", "y"):
            shown["substellar_longitudes"] = [star["longitude"] for star in stars[t["first"]:t["last"] + 1]]
    v = sel["vertical"]
    if v["role"] in ("x", "y") and plan_["axes"].get("vertical") is None:
        rep = v["representation"]
        positions = (comp["pressure"]["values"] if rep == "pressure" else comp["geopotential_height"]["values"])
        if rep == "height_above_surface":
            positions = [z - comp["surface_height"]["values"] for z in positions]
        payload[v["role"]] = axis("vertical", rep, REPRESENTATIONS[rep]["label"], REPRESENTATIONS[rep]["units"],
                                  positions, scale="log" if rep == "pressure" and min(positions) > 0 else "linear",
                                  downward=rep == "pressure")
    profile = v["role"] in ("x", "y") and all(sel[c]["role"] in ("fixed", "reduce")
                                               for c in ("longitude", "latitude", "time"))
    if profile and "temperature" in comp:
        reduced = [c for c in ("longitude", "latitude", "time") if sel[c]["role"] == "reduce"]
        # The quantity's statistic(s); level positions (p, Z) are always means (selection module docs).
        mean = (" (" + ", ".join(f"{c} {sel[c]['op']}" for c in reduced) + ")") if reduced else ""
        position = " (mean)" if reduced else ""
        sigma = list(provider._context.full_levels)
        z = comp.get("geopotential_height", {}).get("values")
        zs = comp.get("surface_height", {}).get("values")
        rows = []
        for k, s in enumerate(sigma):
            rows.append([k + 1, s, comp["pressure"]["values"][k], None if z is None else z[k],
                         None if z is None else z[k] - zs, comp["temperature"]["values"][k],
                         comp["u"]["values"][k], comp["v"]["values"][k]])
        payload["table"] = dict(columns=["Level", "σ", f"p (Pa){position}", f"Z (m){position}", f"Z − Zₛ (m){position}",
                                         f"T (K){mean}", f"u (m s⁻¹){mean}", f"v (m s⁻¹){mean}"], rows=rows)
        payload["notes"] += [LOWEST_AIR + ".", *CONVENTIONS.values()]
        if reduced:
            payload["notes"].append("Reductions are taken on native σ levels: each row is the statistic of the "
                                    "level's values over " + " and ".join(reduced) + ", and its p and Z are the "
                                    "means of that level's p_k and Z_k, not values on a surface of constant p or Z.")
        payload["markers"] = []
        if sel["quantity"] == "temperature":
            y = payload[v["role"]]["values"]
            markers = [dict(label=f"Lowest full level air T{mean} = {payload['values'][-1]:.6g} K "
                                  f"(σ {sigma[-1]:.6g})", value=payload["values"][-1], position=y[-1], kind="level")]
            slab = comp.get("surface_temperature")
            if slab is not None:
                rep = v["representation"]
                surface = (comp["surface_pressure"]["values"] if rep == "pressure" else 1.0 if rep == "sigma"
                           else comp["surface_height"]["values"] if rep == "geopotential_height" else 0.0)
                markers.append(dict(label=f"Surface Tₛ{mean} = {slab['values']:.6g} K", value=slab["values"],
                                    position=surface, kind="surface"))
                payload["notes"].append(SLAB + "; bilinear between native slab nodes (periodic in longitude), "
                                               "exactly the node value at a native node.")
            payload["markers"] = markers
    if sel["time"]["role"] in ("x", "y", "reduce"):
        payload["notes"].append("Saved states only: variations between saved states are not represented.")
