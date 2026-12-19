# Third-party notices

The [0BSD license](LICENSE) covers Palintropos's original material only. This
file lists the material that has its own terms and the files whose license is
not settled.

## Incorporated material with its own terms

### CIE 1931 colour-matching functions — CC BY-SA 4.0

- File: `src/tropoi/representation/visual/data/CIE_xyz_1931_2deg.csv`, an
  unmodified copy, in the repository and the installed package.
- Attribution: International Commission on Illumination (CIE), *Colour-matching
  functions of CIE 1931 standard colorimetric observer*, 2019, Vienna, AT,
  <https://doi.org/10.25039/CIE.DS.xvudnb9b>.
- License: [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/),
  as stated in CIE's
  [dataset metadata](https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv_metadata.json).
  It allows commercial use; changed versions of the table must keep the same
  license. CIE provides the data without warranty and does not endorse this
  project.
- The generated page `docs/sky.html` (repository only) embeds weights
  integrated from this table; treat those weights as under the same license.

## Unresolved: not covered by the 0BSD license

No license is granted here for the following files. Do not assume that they
are permissively licensed.

### Monin–Obukhov kernels

- `src/tropoi/physics/monin_obukhov.py`
- `src/tropoi/physics/monin_obukhov_cuda.py`
- `tests/test_monin_obukhov.py` (test inputs and checksums copied from Isca)

They were written from `monin_obukhov_kernel.F90` of
[Isca](https://github.com/ExeClim/Isca) at `d1321ac3` (GPL-3.0) and follow it
closely. That kernel is part of GFDL's Flexible Modeling System (FMS), and
[FMS](https://github.com/NOAA-GFDL/FMS) now publishes the corresponding
routines under Apache-2.0 (`monin_obukhov/include/monin_obukhov_inter.inc`,
read at commit `370bbf66`).

### Legendre CUDA kernels

- `src/tropoi/spatial/transforms/cuda/legendre.cu` (legacy transform): the
  whole routine matches `plgndr` of *Numerical Recipes* (Press et al.) in names
  and statement order.
- `src/tropoi/spatial/transforms/cuda/sh_matrix.cu` (every GPU transform): only
  the short loop that computes `P_m^m` matches.

Their origin is not recorded. The
[publisher](https://numerical.recipes/) sells the *Numerical Recipes* code
under noncommercial single-user and commercial institutional licenses.

## Sources used without incorporating licensed code

Listed for credit. The project's assessment, not a legal opinion, is that these
uses add no license condition.

- **Isca** (GPL-3.0): `boundary_layer.py` and `surface.py` in
  `src/tropoi/physics/`, and `drag.py` and `boundary_layer.py` in
  `src/tropoi/temporal/tendencies/`, implement formulas and parameter values
  read from Isca in differently structured code; a few one-line expressions
  coincide. The 25-level grey-Mars sigma grid and the slab heat capacity in
  `src/tropoi/run/radiative/config.py`, the `dev-mars-gray-flat*` experiment
  definitions and `tests/test_radiative_dynamical.py` are copied parameter
  values.
- **NVIDIA torch-harmonics** (BSD-3-Clause): the separable transform follows
  its factorization and normalization convention. No code is included.
- **Spherical Harmonics Explorer**, Maurer GEM Lab (CC BY 4.0): the terrain
  globe follows its
  [interaction design](https://maurer-gemlab.github.io/Potential_Field_Theory/).
  No code is included.
- **refractiveindex.info database** (CC0 1.0; Polyanskiy, *Sci. Data* 11, 94,
  2024): dispersion coefficients in `src/tropoi/physics/data/rayleigh.toml`.
- **MOLA MEGDR** (NASA PDS, `MGS-M-MOLA-5-MEGDR-L3-V1.0`): the reduced Mars
  terrain and the images and pages made from it under `docs/` (repository
  only). NASA's [media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)
  state that NASA content is generally not subject to copyright in the United
  States and ask for acknowledgement; no terms specific to this dataset were
  found.

Opacity tables are not distributed: `tools/radiation/opacity` downloads the
SOCRATES/ROCKE-3D files from NASA. Python dependencies are installed
separately, under their own licenses.
