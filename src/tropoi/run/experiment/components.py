"""Component definitions inside experiment documents.

A document section may name a reusable definition from
:mod:`tropoi.inputs`::

    [planet]
    definition = "mercury"
    radius_m = 2440500.0        # an explicit value overrides the definition

    [surface]
    definition = "vpw99"
    depth_m = 4.0

:func:`expand` replaces each reference with the values the definition
gives, written in the document's own vocabulary (``planet.radius_m``,
``star.luminosity_w``, ``surface.strata``, ...). Everything the document
states explicitly, whether through ``extends``, an override or ``--set``,
takes precedence. A model then reads the expanded document exactly as if
those values had been written in it, so a definition and the equivalent
inline values resolve to the same experiment.

A definition describes more than any one model uses: an airless model has
no use for a planet's gravity. Values a definition supplies are therefore
offered, not required. A model ignores the ones it does not read, while a
value the document states explicitly must still be used (see
:class:`tropoi.run.experiment.document.Reader`).

Import-light: stdlib, plus the CPU physics loaders for derived values.
"""
from __future__ import annotations

import math
from typing import Iterable

from tropoi import inputs
from tropoi.run.experiment.document import Document, DocumentError, merge

__all__ = ["REFERENCES", "expand", "planet_values", "star_values", "surface_values"]

#: Document section -> the collection its ``definition`` key names.
REFERENCES = {"planet": "planets", "star": "stars", "surface": "surfaces"}

#: Keys that state a rotation. When the document states one, a planet
#: definition's rotation rate is not offered.
_SPIN_KEYS = ("rotation_period", "angular_velocity_rad_s", "spins_per_orbit", "mean_solar_day")

_SECONDS_PER_DAY_TDB = 86400.0      # the IAU rotation rates' day (SI seconds of TDB)


def _schema(content: dict, kind: str, source: dict) -> None:
    expected = f"palintropos.{kind}/1"
    if content.get("schema", expected) != expected:
        raise DocumentError(f"{source['path']}: schema {content.get('schema')!r}, expected "
                            f"{expected!r}")


def _check(content: dict, allowed: Iterable[str], source: dict) -> None:
    unknown = sorted(set(content) - set(allowed))
    if unknown:
        raise DocumentError(f"{source['path']}: unknown keys {unknown}")


def planet_values(content: dict, source: dict) -> dict:
    """The document values a planet definition gives: ``radius_m``,
    ``gravity_m_s2``, and ``angular_velocity_rad_s`` (and ``obliquity`` for
    a rotation stated in the orbit frame). Surface gravity is GM / R^2 with
    the mean radius, unless the definition states it."""
    _schema(content, "planet", source)
    _check(content, ("schema", "name", "description", "primary", "naif_id", "figure",
                     "gravity", "rotation", "defaults"), source)
    out: dict = {}
    figure = content.get("figure", {})
    if "mean_radius_km" in figure:
        out["radius_m"] = float(figure["mean_radius_km"]) * 1000.0
    gravity = content.get("gravity", {})
    if "surface_gravity_m_s2" in gravity:
        out["gravity_m_s2"] = float(gravity["surface_gravity_m_s2"])
    elif "gm_km3_s2" in gravity and "radius_m" in out:
        out["gravity_m_s2"] = float(gravity["gm_km3_s2"]) * 1e9 / out["radius_m"] ** 2
    rotation = content.get("rotation", {})
    frame = rotation.get("frame")
    if frame == "ICRF":
        rate = float(rotation["prime_meridian_rate_deg_per_day"])
        out["angular_velocity_rad_s"] = abs(math.radians(rate)) / _SECONDS_PER_DAY_TDB
    elif frame == "orbit":
        if "sidereal_period_h" in rotation:
            out["rotation_period"] = f"{float(rotation['sidereal_period_h'])!r} h"
    elif rotation:
        raise DocumentError(f"{source['path']}: rotation.frame must be 'ICRF' or 'orbit'")
    return out


def star_values(content: dict, source: dict) -> dict:
    """``luminosity_w`` and, when known, ``gm_m3_s2`` of a star definition."""
    from tropoi.physics.star import star_from_definition
    _schema(content, "star", source)
    try:
        star = star_from_definition(source["name"], content)
    except (KeyError, ValueError) as exc:
        raise DocumentError(f"{source['path']}: {exc}") from None
    out = {"luminosity_w": float(star.luminosity_w)}
    if star.gravitational_parameter is not None:
        out["gm_m3_s2"] = float(star.gravitational_parameter)
    return out


_SURFACE_KEYS = ("albedo", "emissivity", "geothermal_flux_w_m2", "depth_m", "strata")


def surface_values(content: dict, source: dict) -> tuple[dict, dict]:
    """``(surface values, provenance)`` of a surface definition."""
    _schema(content, "surface", source)
    _check(content, ("schema", "name", "description", "provenance") + _SURFACE_KEYS, source)
    values = {k: content[k] for k in _SURFACE_KEYS if k in content}
    return values, dict(content.get("provenance", {}))


def expand(document: Document, extra: Iterable = ()) -> tuple[Document, set]:
    """``(expanded document, offered paths)``: every ``<section>.definition``
    replaced by the values it names, under what the document states.
    ``offered`` holds the paths a model may leave unread; a key the document
    states itself is never in it."""
    content = document.content
    unsupported = sorted(s for s, t in content.items()
                         if isinstance(t, dict) and "definition" in t and s not in REFERENCES)
    if unsupported:
        raise DocumentError(
            f"{unsupported[0]}.definition: only the {', '.join(REFERENCES)} sections name "
            f"definitions ('tropoi list planets|stars|surfaces')")
    offered_tree: dict = {}
    sources = []
    for section, collection in REFERENCES.items():
        table = content.get(section)
        if not isinstance(table, dict) or "definition" not in table:
            continue
        name = table["definition"]
        if not isinstance(name, str):
            raise DocumentError(f"{section}.definition names one {inputs.COLLECTIONS[collection]}")
        try:
            body, source = inputs.load(collection, name, extra)
        except inputs.InputError as exc:
            raise DocumentError(f"{section}.definition: {exc}") from None
        sources.append(source)
        if section == "planet":
            values = planet_values(body, source)
            if any(k in table for k in _SPIN_KEYS):
                values.pop("angular_velocity_rad_s", None)
                values.pop("rotation_period", None)
            offered_tree.setdefault("planet", {}).update(values)
        elif section == "star":
            offered_tree.setdefault("star", {}).update(star_values(body, source))
        else:
            values, provenance = surface_values(body, source)
            if "strata" in table:      # explicit layers replace the definition's, if any
                values.pop("strata", None)
                values.pop("depth_m", None)
            offered_tree.setdefault("surface", {}).update(values)
            if provenance:
                offered_tree.setdefault("provenance", {}).update(provenance)
    if not sources:
        return document, set()
    offered = {f"{s}.{k}" for s, t in offered_tree.items() for k in t
               if not (isinstance(content.get(s), dict) and k in content[s])}
    expanded = merge(offered_tree, content)
    return (Document(document.name, expanded, list(document.sources) + sources,
                     document.overrides), offered)


# -- inspection ---------------------------------------------------------------------------

_G_KM3 = 1e9          # km^3 -> m^3


def _system_entry(body: str, system: str, extra) -> tuple[dict, dict]:
    content, source = inputs.load("systems", system, extra)
    entry = content.get("bodies", {}).get(body)
    if entry is None:
        raise DocumentError(f"system {system!r} has no body {body!r}")
    return entry, content


def _primary_gm(primary: str, extra) -> float | None:
    """GM (m^3 s^-2) of a primary named by a star or planet definition."""
    for collection in ("stars", "planets"):
        try:
            content, source = inputs.load(collection, primary, extra)
        except inputs.InputError:
            continue
        if collection == "stars":
            return star_values(content, source).get("gm_m3_s2")
        gm = content.get("gravity", {}).get("gm_km3_s2")
        return None if gm is None else float(gm) * _G_KM3
    return None


def derived(collection: str, name: str, extra: Iterable = ()) -> dict:
    """Quantities a definition implies (for ``tropoi inspect``): derived,
    never stored, and computed with the same functions experiments use.
    ``name`` is a name or a path; the definition's own name (its file stem)
    is what systems and catalogues know it by."""
    from tropoi.physics.constants import AU_M
    content, source = inputs.load(collection, name, extra)
    out: dict = {}
    if collection == "planets":
        values = planet_values(content, source)
        out.update(values)
        rotation = content.get("rotation", {})
        if "angular_velocity_rad_s" in values and values["angular_velocity_rad_s"] > 0:
            out["sidereal_rotation_period_h"] = (2.0 * math.pi / values["angular_velocity_rad_s"]
                                                 / 3600.0)
        if rotation.get("frame") == "ICRF":
            out["retrograde"] = float(rotation["prime_meridian_rate_deg_per_day"]) < 0
        system = content.get("defaults", {}).get("system")
        if system:
            entry, _ = _system_entry(source["name"], system, extra)
            primary = entry["primary"]
            gm = _primary_gm(primary, extra)
            a_m = (float(entry["semimajor_axis_au"]) * AU_M if "semimajor_axis_au" in entry
                   else float(entry["semimajor_axis_km"]) * 1000.0)
            orbit = {"system": system, "primary": primary, "frame": entry["frame"],
                     "semimajor_axis_m": a_m, "eccentricity": entry["eccentricity"]}
            if gm:
                # two-body period: the body's own GM counts (0.6 % for the Moon)
                own = content.get("gravity", {}).get("gm_km3_s2")
                total = gm + (float(own) * _G_KM3 if own is not None else 0.0)
                orbit["period_h"] = 2.0 * math.pi * math.sqrt(a_m ** 3 / total) / 3600.0
            if primary in inputs.entries("stars", extra):
                lum = star_values(*inputs.load("stars", primary, extra))["luminosity_w"]
                orbit["irradiance_at_semimajor_axis_w_m2"] = lum / (4.0 * math.pi * a_m * a_m)
                if rotation.get("frame") == "ICRF" and entry["frame"] == "ecliptic-j2000":
                    from tropoi.physics.orientation import axis_in_orbit_frame, spin_axis
                    axis = spin_axis(rotation["pole_ra_deg"], rotation["pole_dec_deg"],
                                     float(rotation["prime_meridian_rate_deg_per_day"]))
                    orbit.update(axis_in_orbit_frame(
                        axis, entry["inclination_deg"], entry["ascending_node_deg"],
                        entry["perihelion_longitude_deg"]))
            out["orbit"] = orbit
    elif collection == "stars":
        from tropoi.physics.star import star_from_definition
        star = star_from_definition(source["name"], content)
        out = {"temperature_k": star.temperature_k, "radius_m": star.radius_m,
               "luminosity_w": star.luminosity_w, "mass_kg": star.mass_kg,
               "gm_m3_s2": star.gravitational_parameter}
    elif collection == "surfaces":
        values, _ = surface_values(content, source)
        layers = []
        for s in values.get("strata", []):
            layer = {"name": s.get("name")}
            if "volumetric_heat_capacity_j_m3_k" in s:
                c = float(s["volumetric_heat_capacity_j_m3_k"])
                if "thermal_inertia_si" in s:
                    layer["conductivity_w_m_k"] = float(s["thermal_inertia_si"]) ** 2 / c
                else:
                    layer["thermal_inertia_si"] = math.sqrt(float(s["conductivity_w_m_k"]) * c)
            layers.append(layer)
        out = {"depth_m": values.get("depth_m"), "strata": layers}
    elif collection == "systems":
        out = {"epoch": content.get("epoch"),
               "bodies": {k: {"primary": v.get("primary"), "frame": v.get("frame")}
                          for k, v in content.get("bodies", {}).items()}}
    return out
