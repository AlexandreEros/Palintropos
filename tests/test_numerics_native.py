"""The canonical native numerics (tropoi/numerics/native) against independent
implementations, and the identity of the native builds.

* pt::thomas against numpy.linalg.solve;
* the portable functions of pt/portable.h: on the CPU, sqrt bitwise against
  NumPy (both correctly rounded) and exp, expm1, log bitwise against the C
  library through Python's math module; on the GPU, bitwise against CuPy's
  ufuncs (libdevice), which is the arithmetic contract of portable.h;
* the lookup primitives against NumPy's searchsorted, clip and astype;
* pt::blocked_pairwise_sum against a plain-Python statement of its order and,
  on the GPU, against CuPy's reduction of blocks of 16 (the order the
  correlated-k quadrature has always been summed in);
* every native source belongs to the include closure of some library, and a
  library's digest covers exactly that closure.
"""
import math
import pathlib

import numpy as np
import pytest

from tropoi.numerics.native import build, library
from tropoi.numerics.native.library import LIBRARY


def _cupy():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:                                               # noqa: BLE001
        pytest.skip("no CUDA device")
    return cp


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.int64)


# -- Thomas ---------------------------------------------------------------------------------

def test_native_thomas_matches_an_independent_solver():
    """pt::thomas against numpy.linalg.solve on diagonally dominant systems
    of 1 to the full capacity of rows; larger systems are refused."""
    rng = np.random.default_rng(11)
    cap = library.host_library().thomas_rows
    for n in (1, 2, 3, 17, 52, cap):
        lower, upper = rng.uniform(-1, 1, n - 1), rng.uniform(-1, 1, n - 1)
        diag = (np.abs(np.r_[lower, 0.0]) + np.abs(np.r_[0.0, upper])
                + rng.uniform(0.5, 2.0, n)) * rng.choice([-1.0, 1.0], n)
        rhs = rng.uniform(-10, 10, n)
        A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
        x = library.thomas_host(lower, diag, upper, rhs)
        np.testing.assert_allclose(x, np.linalg.solve(A, rhs), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(A @ x, rhs, rtol=1e-12, atol=1e-11)
    with pytest.raises(ValueError, match="rows"):
        library.thomas_host(np.ones(cap), np.full(cap + 1, 4.0), np.ones(cap), np.ones(cap + 1))


# -- portable functions (owner decision D: sqrt and log) ---------------------------------------

def _arguments():
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.uniform(1e-300, 1e-290, 50), rng.uniform(1e-12, 1.0, 500),
                        rng.uniform(1.0, 1e6, 500), np.exp(rng.uniform(-700, 700, 500)),
                        [0.0, 1.0, 2.0, 4.0, 0.5, 1e-320, np.inf]])
    signed = np.concatenate([rng.uniform(-40.0, 40.0, 1000), rng.uniform(-1e-8, 1e-8, 200),
                             [-0.0, 0.0, -745.0, 709.0]])
    return x, signed


def test_portable_sqrt_and_log_on_the_cpu():
    x, signed = _arguments()
    # sqrt is correctly rounded in IEEE 754, so any conforming implementation agrees
    assert np.array_equal(_bits(library.portable_unary("sqrt", x)), _bits(np.sqrt(x)))
    # log, exp, expm1: the host build calls the C library, as Python's math does
    for name, f, args in (("log", math.log, x[x > 0]), ("exp", math.exp, signed),
                          ("expm1", math.expm1, signed)):
        ref = np.array([f(float(v)) for v in args])
        assert np.array_equal(_bits(library.portable_unary(name, args)), _bits(ref)), name
    # IEEE special values pass through
    out = library.portable_unary("log", np.array([0.0, -1.0, np.nan, np.inf]))
    assert out[0] == -np.inf and np.isnan(out[1]) and np.isnan(out[2]) and out[3] == np.inf
    assert np.isnan(library.portable_unary("sqrt", np.array([-1.0]))[0])


_DEVICE_UNARY = r'''
#include "pt/portable.h"
extern "C" __global__ void pt_test_unary(const int f, const long long n, const double* x,
                                         double* out) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const pt::real v(x[i]);
    out[i] = (f == 0 ? pt::exp(v) : f == 1 ? pt::expm1(v) : f == 2 ? pt::sqrt(v)
                                                                   : pt::log(v)).v;
}
'''


def test_portable_functions_on_the_gpu_round_as_cupy():
    """The contract of pt/portable.h: compiled by NVRTC with CuPy's default
    flags, pt::exp, expm1, sqrt and log are bitwise CuPy's ufuncs."""
    cp = _cupy()
    options = tuple(f"-I{d}" for d in build.INCLUDE_DIRS) + build.DEVICE_OPTIONS
    fn = cp.RawModule(code=_DEVICE_UNARY, options=options).get_function("pt_test_unary")
    x, signed = _arguments()
    for f, name, args in ((0, "exp", signed), (1, "expm1", signed), (2, "sqrt", x),
                          (3, "log", x)):
        d = cp.asarray(args)
        out = cp.empty_like(d)
        fn(((d.size + 127) // 128,), (128,), (np.int32(f), np.int64(d.size), d, out))
        ref = getattr(cp, name)(d)
        assert np.array_equal(_bits(cp.asnumpy(out)), _bits(cp.asnumpy(ref))), name


# -- lookup ------------------------------------------------------------------------------------

def test_lookup_primitives_reproduce_numpy():
    rng = np.random.default_rng(2)
    grid = np.sort(rng.uniform(-5.0, 5.0, 37))
    v = np.concatenate([rng.uniform(-6.0, 6.0, 2000), grid, [np.nan, -np.inf, np.inf]])
    assert np.array_equal(library.searchsorted_left(grid, v),
                          np.searchsorted(grid, v, side="left"))
    try:
        cp = _cupy()
    except pytest.skip.Exception:
        cp = None
    if cp is not None:                                     # the GPU reference's semantics
        assert np.array_equal(library.searchsorted_left(grid, v),
                              cp.asnumpy(cp.searchsorted(cp.asarray(grid), cp.asarray(v))))
    clipped, truncated = library.clip_truncate(np.r_[v[:-3], np.nan], 0.0, 4.999999)
    ref = np.clip(np.r_[v[:-3], np.nan], 0.0, 4.999999)
    assert np.array_equal(_bits(clipped), _bits(ref))
    assert np.array_equal(truncated[:-1], ref[:-1].astype(np.int64))


# -- summation (owner decision C) ----------------------------------------------------------------

def _pairwise_reference(row):
    """The canonical order stated in Python: adjacent pairwise trees over
    blocks of 16, then a running sum of the blocks from 0.0."""
    acc = 0.0
    for start in range(0, len(row), 16):
        level = [float(v) for v in row[start:start + 16]]
        while len(level) > 1:
            level = [level[i] + level[i + 1] if i + 1 < len(level) else level[i]
                     for i in range(0, len(level), 2)]
        acc = acc + level[0]
    return acc


@pytest.mark.parametrize("n", [1, 2, 3, 15, 16, 17, 31, 33, 200, 392])
def test_blocked_pairwise_sum_follows_the_canonical_order(n):
    rng = np.random.default_rng(n)
    x = rng.lognormal(0.0, 4.0, (40, n)) * rng.choice([-1.0, 1.0], (40, n))
    got = library.blocked_pairwise_sum(x)
    ref = np.array([_pairwise_reference(r) for r in x])
    assert np.array_equal(_bits(got), _bits(ref))


@pytest.mark.parametrize("n", [5, 16, 23, 200, 392])
def test_blocked_pairwise_sum_is_cupys_reduction_of_blocks_of_16(n):
    """The correlated-k quadrature was summed on the GPU as
    acc += x[:, block].sum(axis=-1) over blocks of 16 (Radiation.chunk): the
    canonical order reproduces it bit for bit."""
    cp = _cupy()
    rng = np.random.default_rng(100 + n)
    x = rng.lognormal(0.0, 4.0, (500, n))
    d = cp.asarray(x)
    acc = cp.zeros(500)
    for start in range(0, n, 16):
        # each block contiguous, as the reference's per-chunk flux arrays were
        # (CuPy's reduction order of a strided view is not the same)
        acc += cp.ascontiguousarray(d[:, start:start + 16]).sum(axis=-1)
    assert np.array_equal(_bits(library.blocked_pairwise_sum(x)), _bits(cp.asnumpy(acc)))


# -- level-axis sum and scan (owner decision 3 of 3 December 2026) --------------------------------

def _level_sum_reference(col):
    """16 lanes from 0.0 (lane t: levels t, t + 16, ...), then a halving tree."""
    lanes = []
    for t in range(16):
        acc = 0.0
        for k in range(t, len(col), 16):
            acc = acc + float(col[k])
        lanes.append(acc)
    half = 8
    while half:
        for t in range(half):
            lanes[t] = lanes[t] + lanes[t + half]
        half //= 2
    return lanes[0]


def _level_scan_reference(col):
    """Brent-Kung inclusive scan, padded to the next power of two."""
    n, p = len(col), 1
    while p < n:
        p *= 2
    x = [float(v) for v in col] + [0.0] * (p - n)
    d = 1
    while d < p:
        for k in range(2 * d - 1, p, 2 * d):
            x[k] = x[k - d] + x[k]
        d *= 2
    d = p // 4
    while d:
        for k in range(3 * d - 1, p, 2 * d):
            x[k] = x[k - d] + x[k]
        d //= 2
    return x[:n]


def _level_columns(rng, n, m):
    x = rng.lognormal(0.0, 4.0, (n, m)) * rng.choice([-1.0, 1.0], (n, m))
    x[:, 0] = -0.0
    x[::3, 1] = -0.0
    return x


@pytest.mark.parametrize("n", [1, 2, 3, 15, 16, 17, 20, 25, 31, 32, 33, 40, 64, 100])
def test_level_sum_and_scan_follow_the_canonical_orders(n):
    rng = np.random.default_rng(200 + n)
    x = _level_columns(rng, n, 7)
    got_sum, got_scan = library.level_sum(x), library.level_inclusive_scan(x)
    ref_sum = np.array([_level_sum_reference(x[:, j]) for j in range(7)])
    ref_scan = np.array([_level_scan_reference(x[:, j]) for j in range(7)]).T
    assert np.array_equal(_bits(got_sum), _bits(ref_sum))
    assert np.array_equal(_bits(got_scan), _bits(ref_scan))


@pytest.mark.parametrize("n,m", [(20, 2278), (20, 8450), (20, 33670), (25, 2278), (25, 8450),
                                 (40, 2278)])
def test_cupy_level_sum_and_scan_are_the_canonical_orders_at_production_shapes(n, m):
    """Guard: the native column operators reproduce CuPy because CuPy's
    sum(axis=0) and cumsum(axis=0) of a level-major array follow these
    orders at the production shapes. If a CuPy release changes that, this
    fails instead of the model diverging silently. (Not checked at small
    column counts: at 40 levels with 31 or fewer columns CuPy's sum uses
    another lane count, the documented small-column exception.)"""
    cp = _cupy()
    x = _level_columns(np.random.default_rng(n * m), n, m)
    d = cp.asarray(x)
    assert np.array_equal(_bits(cp.asnumpy(d.sum(axis=0))), _bits(library.level_sum(x)))
    assert np.array_equal(_bits(cp.asnumpy(d.cumsum(axis=0))),
                          _bits(library.level_inclusive_scan(x)))


# -- build identity (owner decision B) ------------------------------------------------------------

def _libraries():
    import importlib
    out = []
    for layer in ("numerics", "physics", "spatial", "temporal"):
        try:
            mod = importlib.import_module(f"tropoi.{layer}.native.library")
            out.extend(getattr(mod, "LIBRARIES", (mod.LIBRARY,)))
        except ModuleNotFoundError:
            continue
    return out


def test_every_native_source_belongs_to_a_library():
    """No header or driver is outside every library's include closure (it
    would be shipped but neither built nor identified)."""
    covered = set()
    for lib in _libraries():
        if lib.host is not None:
            covered.update(lib.sources(lib.host))
        if lib.device is not None:
            covered.update(lib.sources(lib.device))
    shipped = {p.resolve() for root in build.INCLUDE_DIRS for p in root.rglob("*")
               if p.suffix in (".h", ".cu", ".cpp")}
    assert shipped - covered == set()


def test_a_library_digest_covers_exactly_its_include_closure(tmp_path, monkeypatch):
    """Changing a header outside a library's closure leaves its digest; a
    header inside changes it."""
    from tropoi.temporal.native.library import LIBRARY as SUBSTRATE
    closure = {p.relative_to(build.TROPOI).as_posix() for p in SUBSTRATE.sources(SUBSTRATE.host)}
    assert "numerics/native/pt/numerics/thomas.h" in closure
    assert "numerics/native/pt/numerics/summation.h" not in closure
    numerics = {p.relative_to(build.TROPOI).as_posix() for p in LIBRARY.sources(LIBRARY.host)}
    assert {"numerics/native/pt/portable.h", "numerics/native/pt/numerics/lookup.h",
            "numerics/native/pt/numerics/summation.h",
            "numerics/native/pt/numerics/thomas.h"} <= numerics
    original = pathlib.Path.read_bytes
    target = (build.TROPOI / "numerics/native/pt/numerics/summation.h").resolve()

    def edited(self):
        data = original(self)
        return data + b"// edited\n" if self.resolve() == target else data

    before = (SUBSTRATE.digest(), LIBRARY.digest())
    monkeypatch.setattr(pathlib.Path, "read_bytes", edited)
    after = (SUBSTRATE.digest(), LIBRARY.digest())
    assert after[0] == before[0] and after[1] != before[1]


def test_the_numerics_library_is_verified_on_load():
    lib = library.host_library()
    assert lib.digest == LIBRARY.digest()
    assert "-ffp-contract=off" in lib.flags


def test_library_declarations_import_only_the_standard_library():
    """setup.py imports them before tropoi's dependencies are installed."""
    import subprocess
    import sys
    code = ("import sys\n"
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('numpy', 'cupy', 'scipy'):\n"
            "            raise ImportError(name)\n"
            "sys.meta_path.insert(0, Block())\n"
            "import tropoi.numerics.native.library, tropoi.temporal.native.library\n"
            "try:\n"
            "    import tropoi.physics.native.library\n"
            "except ModuleNotFoundError as e:\n"
            "    assert e.name == 'tropoi.physics.native.library', e\n")
    src = pathlib.Path(build.TROPOI).parent
    subprocess.run([sys.executable, "-c", code], check=True, cwd=src,
                   env={"PYTHONPATH": str(src), "PATH": ""})
