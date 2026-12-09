# Input definitions

Reusable descriptions an experiment is built from, read by one loader
([`__init__.py`](__init__.py)) for both built-in and user definitions. One file
per definition, and the file stem is its name.

| Collection | Holds | Built in |
| --- | --- | --- |
| [`planets/`](planets/) | figure (mean and triaxial radii), gravity (GM), rotation (IAU pole and prime meridian at J2000 in ICRF, or a rotation in the body's own orbit frame), primary, default orbital system | the eight planets and the eight most massive moons (NAIF pck00011, gm_de440, JPL SSD), TRAPPIST-1e as THAI states it |
| [`stars/`](stars/) | T_eff, radius, luminosity (two or three, which must agree), GM, spectral model | the Sun (IAU 2015 B3), Proxima Centauri, ε Eridani, Procyon A, Sirius A |
| [`surfaces/`](surfaces/) | strata, albedo, emissivity, basal heat flux, depth | `vpw99` (and `vpw99-top`, `vpw99-bot`), `hayne2017`, `thai-sand` |
| [`systems/`](systems/) | Keplerian initial conditions at an epoch, with frame and primary | `j2000`: Standish & Williams Table 1 for the planets, JPL SSD mean elements for the moons |
| [`experiments/`](experiments/) | complete experiment documents (presets: conveniences) | see `tropoi list experiments` |

```bash
tropoi list planets               # every definition the resolver finds
tropoi inspect planet mars        # the definition, its source and what it implies
tropoi inspect surface thai-sand  # e.g. k = I^2 / (rho c) = 2 W m^-1 K^-1
```

**Your own definitions.** A definition root is a directory holding the same
collection subdirectories (`planets/`, `surfaces/`, ...). Roots are searched
in this order:

1. `--definitions DIR`;
2. `TROPOI_PATH`;
3. the user data directory, `$XDG_DATA_HOME/tropoi` (`~/.local/share/tropoi`),
   or `%APPDATA%\tropoi` on Windows;
4. the built-in definitions.

A name defined twice in a collection is an error. Nothing is shadowed.

**Values are stated once.** Derived quantities are computed, never
duplicated:

- surface gravity GM/R² (unless the definition states a gravity);
- the sidereal period;
- the orbital period from GM;
- the irradiance from the star's luminosity;
- the obliquity and solar longitude of perihelion, from the IAU pole and
  the J2000 orbit ([`physics/orientation.py`](../physics/orientation.py));
- a homogeneous layer's conductivity from its volumetric heat capacity and
  thermal inertia.

Units are in the key names. The IAU prime-meridian rate keeps its source's
unit, degrees per day of 86 400 s TDB. That is a data unit; nothing in the
model counts days.

**Not represented yet.**

- The time variation of the IAU pole and of its periodic terms (they are
  evaluated at J2000).
- Planet atmospheres as definitions (compositions remain in
  `physics/data/mixtures.toml`).
- Orbits taken from `systems/` by experiments. Experiments still state their
  orbital elements, and the J2000 catalogue feeds `tropoi inspect` (issue
  #111).
- A conductive substrate under an atmosphere. The radiative model has a slab
  surface, so `thai-sand` applies to airless columns only.
