"""Convert NCAR's case 7 file to a Palintropos initial state.

    python -m tools.williamson.import_case7 REF0007.cdf OUT_DIR [--l-max 63]

``REF0007.cdf`` (test case 7 of the STSWM distribution, NCAR) holds the
500 hPa analysis of 21 December 1978 after normal-mode initialization, and
NCAR's own T42 forecast one day later. ``OUT_DIR/initial`` is a state for
``tropoi run swe --initial-state``; ``OUT_DIR/day1.npz`` holds the forecast's
``zeta``, ``delta`` and ``h`` coefficients in the same convention. The file is
not part of this repository.

The file's harmonics are normalized to one over sin(latitude), so P_00 =
1/sqrt(2), without the Condon-Shortley phase; its vorticity is absolute, on a
planet with Omega = 7.292e-5 1/s; entries with m > n are filled with inf.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import pathlib

import numpy as np

RADIUS_M, OMEGA, GRAVITY = 6.37122e6, 7.292e-5, 9.80616


def read(path, l_max: int):
    """``(zeta, delta, h)`` coefficients of the two stored times, hours 0 and 24."""
    import netCDF4

    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        if int(d["testcase"][...]) != 7 or float(d["rot_angle"][...]) != 0.0:
            raise SystemExit(f"{path}: not an untilted case 7 file")
        raw = [np.asarray(d[n][...], float) for n in ("vorticity", "divergence", "geopotential")]
    n = raw[0].shape[1]
    if n > l_max + 1:
        raise SystemExit(f"--l-max {l_max} cannot hold the file's degree {n - 1}")
    lower = np.tri(n, dtype=bool)
    out = np.zeros((2, 3, l_max + 1, l_max + 1), dtype=complex)
    scale = math.sqrt(2 * math.pi) * (-1.0) ** np.arange(n)
    for i, a in enumerate(raw):
        z = np.where(lower, a[..., 0], 0.0) + 1j * np.where(lower, a[..., 1], 0.0)
        if not np.isfinite(z).all():
            raise SystemExit(f"{path}: missing coefficients")
        out[:, i, :n, :n] = z * scale
    out[:, 0, 1, 0] -= 2 * OMEGA * math.sqrt(4 * math.pi / 3)       # absolute -> relative
    out[:, 2] /= GRAVITY
    return out


def main(argv=None):
    from tropoi.representation.archive.initial_state import InitialState
    from tropoi.spatial.specification import (DiscretizationSpec, FluidLayerSpec, PlanetSpec,
                                              TopographySpec)

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--l-max", type=int, default=63)
    args = parser.parse_args(argv)
    start, after = read(args.source, args.l_max)
    depth = float(start[2, 0, 0].real) / math.sqrt(4 * math.pi)
    coeffs = start.copy()
    coeffs[2] *= GRAVITY
    coeffs[:, 0, 0] = 0.0
    n = args.l_max + 1
    state = InitialState(
        solver="swe", coeffs=coeffs,
        planet=PlanetSpec.ideal_sphere(RADIUS_M, 2 * math.pi / OMEGA),
        discretization=DiscretizationSpec(lmax=args.l_max, grid="latlon", resolution=4,
                                          nlat=3 * n // 2, nlon=3 * n, product_quadrature="fine"),
        fluid=FluidLayerSpec(GRAVITY, depth), topography=TopographySpec.flat(), topography_lm=None,
        label="williamson7-1978-12-21",
        provenance={"kind": "converted", "source": "NCAR STSWM test7/REF0007.cdf, hour 0",
                    "sha256": hashlib.sha256(pathlib.Path(args.source).read_bytes()).hexdigest()})
    args.out.mkdir(parents=True, exist_ok=True)
    state.save(args.out / "initial")
    np.savez(args.out / "day1.npz", zeta=after[0], delta=after[1], h=after[2])
    print(f"mean depth {depth:.4f} m; state {state.digest}")


if __name__ == "__main__":
    main()
