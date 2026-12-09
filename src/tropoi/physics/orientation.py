"""A body's spin axis relative to its own orbit, from catalogue orientations.

Catalogues state orientation in an inertial frame: the IAU pole of a body
as right ascension and declination in ICRF, and heliocentric orbits as
elements on the mean ecliptic and equinox of J2000.
:class:`tropoi.physics.rotation.Rotation` instead describes the spin in the
body's own orbit frame:

* the obliquity, the angle between the spin axis and the orbit normal;
* the longitude of the equinox.

:class:`tropoi.physics.planets.PlanetaryBody` places the orbit frame's x
axis at the northern spring equinox. The orbit's longitude of periapsis is
then the solar longitude ``L_s`` of perihelion. This module converts the
inertial form to that one.

**Conventions.**

* The ecliptic of J2000 is the ICRF equator rotated about x by the J2000
  obliquity, 84381.448 arcsec (IAU 1976, the value the J2000 mean-ecliptic
  elements use). The roughly 0.02 arcsec frame bias between ICRF and the
  dynamical J2000 equator is ignored; it is far below the 0.1 deg accuracy
  the IAU pole models claim.
* The spin axis is the right-hand-rule pole. An IAU pole whose prime
  meridian rate is negative (retrograde rotators such as Venus, Uranus,
  Titania and Triton) is reversed, so the obliquity exceeds 90 degrees, as
  :class:`Rotation` requires.
* The northern spring equinox direction is ``s x n / |s x n|``, with n the
  orbit normal and s the spin axis. This is the direction from the body to
  the star at ``L_s = 0``. ``L_s`` of perihelion is the angle in the orbit
  plane, in the direction of motion, from that direction to the star seen
  from the body at perihelion, i.e. the periapsis direction plus 180 deg.

Import-light: NumPy only.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["J2000_OBLIQUITY_DEG", "equatorial_to_ecliptic", "unit_vector",
           "orbit_normal", "periapsis_direction", "spin_axis", "axis_in_orbit_frame"]

#: Mean obliquity of the ecliptic at J2000 (IAU 1976): 84381.448 arcsec.
J2000_OBLIQUITY_DEG = 84381.448 / 3600.0


def unit_vector(ra_deg: float, dec_deg: float) -> np.ndarray:
    """The unit vector at right ascension/longitude ``ra`` and
    declination/latitude ``dec`` (degrees)."""
    a, d = math.radians(ra_deg), math.radians(dec_deg)
    return np.array([math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)])


def equatorial_to_ecliptic(v) -> np.ndarray:
    """An ICRF (J2000 equatorial) vector in J2000 ecliptic coordinates."""
    e = math.radians(J2000_OBLIQUITY_DEG)
    c, s = math.cos(e), math.sin(e)
    x, y, z = np.asarray(v, dtype=float)
    return np.array([x, c * y + s * z, -s * y + c * z])


def orbit_normal(inclination_deg: float, node_deg: float) -> np.ndarray:
    """The orbit's angular-momentum direction in its reference frame."""
    i, o = math.radians(inclination_deg), math.radians(node_deg)
    return np.array([math.sin(i) * math.sin(o), -math.sin(i) * math.cos(o), math.cos(i)])


def periapsis_direction(inclination_deg: float, node_deg: float,
                        periapsis_longitude_deg: float) -> np.ndarray:
    """The direction from the primary to periapsis. The longitude of
    periapsis is node + argument of periapsis (the "dogleg" angle)."""
    i, o = math.radians(inclination_deg), math.radians(node_deg)
    w = math.radians(periapsis_longitude_deg - node_deg)
    return np.array([math.cos(o) * math.cos(w) - math.sin(o) * math.sin(w) * math.cos(i),
                     math.sin(o) * math.cos(w) + math.cos(o) * math.sin(w) * math.cos(i),
                     math.sin(w) * math.sin(i)])


def spin_axis(pole_ra_deg: float, pole_dec_deg: float, rate_sign: float) -> np.ndarray:
    """The right-hand spin axis in J2000 ecliptic coordinates, from an IAU
    pole (ICRF) and the sign of the prime-meridian rate."""
    p = equatorial_to_ecliptic(unit_vector(pole_ra_deg, pole_dec_deg))
    return -p if rate_sign < 0 else p


def axis_in_orbit_frame(axis, inclination_deg: float, node_deg: float,
                        periapsis_longitude_deg: float) -> dict:
    """``{"obliquity_deg", "perihelion_ls_deg"}`` of a spin ``axis`` (in the
    orbit's reference frame) for an orbit given by its inclination,
    ascending node and longitude of periapsis in the same frame."""
    s = np.asarray(axis, dtype=float)
    s = s / np.linalg.norm(s)
    n = orbit_normal(inclination_deg, node_deg)
    obliquity = math.degrees(math.acos(max(-1.0, min(1.0, float(n @ s)))))
    equinox = np.cross(s, n)
    norm = float(np.linalg.norm(equinox))
    if norm < 1e-12:
        raise ValueError("the spin axis is normal to the orbit: there is no equinox, so the "
                         "solar longitude of perihelion is undefined")
    equinox /= norm
    star_at_perihelion = -periapsis_direction(inclination_deg, node_deg,
                                              periapsis_longitude_deg)
    ls = math.degrees(math.atan2(float(np.cross(equinox, star_at_perihelion) @ n),
                                 float(equinox @ star_at_perihelion)))
    return {"obliquity_deg": obliquity, "perihelion_ls_deg": ls % 360.0}
