# Third-party notices

The [0BSD license](LICENSE) covers Palintropos's original material only. This
file lists the material that has its own terms, and the reference data that are
used but not distributed. It describes this revision; earlier ones are described
in [docs/LICENSING-HISTORY.md](docs/LICENSING-HISTORY.md).

## Incorporated material with its own terms

### Monin–Obukhov surface layer, from NOAA-GFDL FMS — Apache-2.0

- Files: `src/tropoi/physics/monin_obukhov.py`,
  `src/tropoi/physics/monin_obukhov_cuda.py` and
  `tests/test_monin_obukhov.py`. Each is under Apache-2.0 as a whole,
  Palintropos's changes included.
- Source: the GFDL Flexible Modeling System (FMS),
  <https://github.com/NOAA-GFDL/FMS>, commit
  `370bbf662409ade0e34ee2ae538d14c489ea108c`:
  `monin_obukhov/include/monin_obukhov_inter.inc`,
  `monin_obukhov/include/monin_obukhov.inc`,
  `monin_obukhov/monin_obukhov.F90`, and for the test inputs and answers
  `test_fms/monin_obukhov/test_monin_obukhov.F90` and
  `test_fms/monin_obukhov/input.r8.nml`. FMS has no `NOTICE` file at that
  commit.
- License: [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). Each file
  carries the FMS notice and says that it was changed; the changes are listed
  in the docstring of `monin_obukhov.py`.

### CIE 1931 colour-matching functions — CC BY-SA 4.0

- Files:
  - `src/tropoi/representation/visual/data/CIE_xyz_1931_2deg.csv`, an
    unmodified copy, in the repository and the installed package;
  - in `docs/sky.html` (repository only) and in any page written by
    `tools/sky_page.py`, two fields of the embedded JSON:
    `optics.cmf_weights` (18 × 3 numbers, the functions summed over 20 nm
    bins) and `optics.cmf_omitted_fraction` (3 numbers). The field
    `optics.cmf_license` beside them, and a comment in the page, state this.
    The rest of the page is not derived from the table.
- Attribution: International Commission on Illumination (CIE), *Colour-matching
  functions of CIE 1931 standard colorimetric observer*, 2019, Vienna, AT,
  <https://doi.org/10.25039/CIE.DS.xvudnb9b>.
- License: [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/),
  as stated in CIE's
  [dataset metadata](https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv_metadata.json).
  It allows commercial use; changed versions of the data must keep the same
  license. CIE provides the data without warranty and does not endorse this
  project.

### Colour maps "inferno" and "viridis" — CC0 1.0

- File: `src/tropoi/representation/visual/gpu_viewer/theme.py`, 33 colours of
  each map (`_STOPS`), of inferno without its darkest ones.
- Source: mpl-colormaps by Nathaniel J. Smith and Stéfan van der Walt, viridis
  with Eric Firing, <https://github.com/BIDS/colormap>, also in Matplotlib. Its
  authors waive their rights under
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) and would
  appreciate credit.

### THAI model output and tables — CC BY 4.0

Repository only; not in the installed package. The raw archive files are not
redistributed. Paths are under `docs/radiation/evidence/`, where
`REPLAY` is `dev-thai-ben2-ck-layer-linear-sand-T21L40-replay-915-976d-720s-70d991b-t4`
and `SPINUP` is `dev-thai-ben2-ck-layer-linear-sand-T21L40-976d-720s-sponge-d85f607-t4`.

| Files | Third-party content | Source |
| --- | --- | --- |
| `REPLAY/figures/ben2-{surface-temperature,zonal-wind,temperature-profiles,olr,absorbed-stellar}.png`, and the PNG and PDF of each in `REPLAY/figures/publication/` | fields of LMD-G, ExoCAM, ROCKE-3D and the UM, time-averaged and redrawn beside Palintropos's | archive |
| `REPLAY/analysis/gcm-metrics.json`, `REPLAY/flux-variability-summary.json`, the model tables in `REPLAY/README.md`, the archive minima in `SPINUP/lineage/THAI-COLD-TOP.md` | statistics computed from those fields | archive |
| `SPINUP/figures/ben2-spinup.{png,pdf}`, `SPINUP/analysis/{spinup_fig,thai_scalars}.py`, `SPINUP/thai-comparison.json`, the comparison in `SPINUP/README.md` | global means from Table 4 of the paper | paper |

- Archive: TRAPPIST-1 Habitable Atmosphere Intercomparison (THAI), NASA GSFC
  data portal, datasets
  [`ben2_lmdg`](https://ckan.emac.gsfc.nasa.gov/dataset/ben2_lmdg),
  [`ben2_exocam`](https://ckan.emac.gsfc.nasa.gov/dataset/ben2_exocam),
  [`ben2_rocke3d`](https://ckan.emac.gsfc.nasa.gov/dataset/ben2_rocke3d) (Thomas
  Fauchez) and [`ben2_um`](https://ckan.emac.gsfc.nasa.gov/dataset/ben2_um)
  (Denis Sergeev). Changes: averaged, interpolated and redrawn as listed above.
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
  This is the project's reading of the evidence, checked on 2026-12-19. All four
  records carry the license id `cc-by`, the title "Creative Commons
  Attribution" and a link to the
  [Open Definition page](https://opendefinition.org/licenses/cc-by/), with no
  version number. That page gives CC BY 4.0 as the license and says that it
  applies to data in "4.0 only"; it also links the older texts. Every version
  allows this reuse with attribution.
- Paper: Turbet et al. (2022), *Planet. Sci. J.* 3, 211,
  <https://doi.org/10.3847/PSJ/ac6cf0>, CC BY 4.0.

## Reference data not distributed

### MRI-JMA shallow-water reference fields

- Source: the archive of Yoshimura (2022), *Geosci. Model Dev.* 15, 2561,
  <https://doi.org/10.5194/gmd-15-2561-2022>, case `Williamson5/N959_1920x960`
  at `climate.mri-jma.go.jp`.
- Terms: the paper is CC BY 4.0, but neither its data statement nor the
  archive's `README.txt` and index pages state terms for the data. The question
  is open, so neither the fields nor figures of them are in this repository or
  its packages. No license to them is granted here.
- What the repository contains: the difference statistics
  (`comparison_metrics.csv`, `day0_contract.json` and the results quoted in the
  reports and `README.md`), the global mean depth that the reference model
  logged (one number, in `src/tropoi/spatial/williamson5.py` and
  `tests/test_williamson5.py`), checksums, and the notebooks that download the
  data from its source. In the project's assessment, not a legal opinion, these
  are measurements and facts, and the fields cannot be recovered from them. The
  `aeolus_w5_*.npz` files hold Palintropos output only.

## Sources used without incorporating their code

Listed for credit. The project's assessment, not a legal opinion, is that these
uses add no license condition.

- **Frierson, Held & Zurita-Gotor (2006)**, *J. Atmos. Sci.* 63, 2548: the
  slab surface, the bulk flux (eq. 10), the boundary-layer depth (eq. 16) and
  the K profile (eqs. 17–18) in `src/tropoi/physics/surface.py` and
  `boundary_layer.py`.
- **Polvani & Kushner (2002)**, *Geophys. Res. Lett.* 29(7),
  <https://doi.org/10.1029/2001GL014284>, Appendix, paragraph 24: the sponge
  in `src/tropoi/temporal/tendencies/drag.py`. The one-line expression there is
  the paper's formula as printed. It was first written after reading Isca's
  `damping_driver`, which arranges the same formula differently, and it has not
  been changed since.
- **Isca** (GPL-3.0): its source was read while the sponge and the boundary
  layer were first written. FHZ06 do not say how to place the boundary-layer
  depth between levels. Interpolating linearly in the Richardson number, and
  using the lowest level when nothing crosses, is the method of Isca's
  `pbl_depth`; the code for it here is a vectorized search with its own
  structure, not a translation. The mass correction of the FP32 leapfrog
  modes (`src/tropoi/temporal/leapfrog_native.py`) was written after reading
  `compute_corrections` in Isca's copy of GFDL's spectral core: the method,
  p_s scaled uniformly by a ratio of global means, is the same; the code is not.
  Methods and formulas are not copyrightable expression, which is why this is
  listed here and not as incorporated material.
- **Dinosaur** (Apache-2.0): `docs/runs/hs-reference-dinosaur-T42L20-001/` and
  `docs/held_suarez/REFERENCE_*.json` are results of running it at `be5409da`.
  None of its code is included.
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
  only), and the T42 terrain of `dev-mars-gray-mola`, which ships with the package
  (`src/tropoi/run/experiment/definitions/terrain/mars-mola-t42`). NASA's [media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)
  state that NASA content is generally not subject to copyright in the United
  States and ask for acknowledgement; no terms specific to this dataset were
  found.

Opacity tables are not distributed: `tools/radiation/opacity` downloads the
SOCRATES/ROCKE-3D files from NASA. Python dependencies are installed
separately, under their own licenses.
