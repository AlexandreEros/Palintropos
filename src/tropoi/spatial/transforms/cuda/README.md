# CUDA kernel sources

The GPU transforms compile their basis functions from the `.cu` files in
this directory at run time. The sources ship with the package
(`[tool.setuptools.package-data]` in `pyproject.toml`) and are located
through `importlib.resources`, so an installed distribution needs no
source checkout.

| File | Kernel | Consumer |
| --- | --- | --- |
| `sh_matrix.cu` | `generate_sph_harm_basis`: one thread per point fills that point's row of the complex basis matrix `Y`, all `(l, m)` with `m >= 0`, linear index `l(l+1)/2 + m` | `PointSetSphericalHarmonics` (both production backends), and the tables of the separable and the legacy `LatLonSphericalHarmonics` transforms |
| `legendre_stages.cu` | `legendre_analysis` / `legendre_synthesis`: the latitude stage of the separable Gauss transform. One thread per output, contracting over latitude (analysis) or degree (synthesis) against a rectangular `(nlat, l_max+1, l_max+1)` real table, with the complex field as two real accumulators | `SeparableGaussSphericalHarmonics` |
| `legendre_stages_single.cu` | The same two stages in FP32; the synthesis writes the whole half-spectrum of the inverse FFT | `SingleGaussTransform` |
| `cuda_utils.py` | `load_cuda_source(name)` and `raw_module_from_cuda(name)` → `cupy.RawModule` | Both transforms and `tropoi clear-cache` |

## Numerics

`sh_matrix.cu` evaluates `Y_lm = Q_lm(x) e^{i m λ}`, `x = sin(lat)`, where
`Q_lm = N_lm P_l^m` is normalized and carries the Condon–Shortley phase. For a
fixed order the `Q_lm` are an orthonormal family with an even weight, so they
obey a symmetric three-term relation, which the kernel climbs from `l = m`:

```
x Q_lm = c(l+1) Q_(l+1)m + c(l) Q_(l-1)m,    c(l) = sqrt((l² - m²) / (4l² - 1))
Q_00 = 1/sqrt(4π),    Q_mm = -sqrt(1 + 1/(2m)) cos(lat) Q_(m-1)(m-1)
```

`c(m) = 0` starts the climb, so no degree is a special case. `c` follows from
the standard recurrence `(l-m+1) P_{l+1}^m = (2l+1) x P_l^m - (l+m) P_{l-1}^m`
and `N_lm = sqrt((2l+1)/(4π) (l-m)!/(l+m)!)`; the sectoral ratio is
`N_mm (2m-1) / N_(m-1)(m-1)`. No factorial is formed, so nothing overflows.
At a pole every `m > 0` entry is exactly zero.

Measured against `scipy.special.sph_harm_y` (MX110, random points, 19 Dec
2026), absolute error of the matrix entries:

| `l_max` | maximum | RMS |
| ---: | ---: | ---: |
| 21 | 7e-15 | 4e-16 |
| 42 | 2e-14 | 9e-16 |
| 63 | 3e-14 | 1e-15 |
| 85 | 6e-14 | 2e-15 |
| 200 | 4e-13 | 5e-15 |
| 400 | 7e-13 | 9e-15 |

`tests/test_sh_basis_kernel.py` repeats the comparison.

`legendre_stages.cu` evaluates no basis function of its own: its tables are
built by calling `generate_sph_harm_basis` at longitude zero, where the
`e^{i m λ}` factor is 1 and the real part is exactly `N_lm P_l^m(x_j)` (the
same tabulation `representation/visual/evaluate.py` uses host-side). So the
separable transform inherits this recurrence's accuracy rather than
introducing a second set of numerics.

## Compilation and caching

CuPy compiles each module the first time it is built and caches the binary
under `~/.cupy/kernel_cache`. `tropoi clear-cache` deletes that cache and
recompiles `sh_matrix` to confirm the toolchain works; use it after a CUDA
or driver change. A compile failure surfaces at transform construction,
not at import time.
