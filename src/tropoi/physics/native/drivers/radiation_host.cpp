// CPU driver of the native radiative transfer (tropoi.physics._radiation_native):
// the same column composition (radiation_column.h) in loops over columns and
// spectral points, with a fixed layer capacity (larger columns are refused,
// never truncated) and the canonical spectral sum (pt::pairwise_tree per
// block of PAIRWISE_BLOCK points, then the blocks in order from 0.0: owner
// decisions A and C). No CUDA. Built once at installation (setup.py) with
// -ffp-contract=off and called through a plain C ABI with ctypes.
#include <Python.h>
#include <vector>
#include "radiation_column.h"
#include "pt/numerics/summation.h"

#ifndef PT_BUILD_DIGEST
#error "PT_BUILD_DIGEST must be defined by the build (setup.py)"
#endif
#ifndef PT_BUILD_FLAGS
#define PT_BUILD_FLAGS "unknown"
#endif

namespace ptr = pt::radiation;

namespace {
//: layer capacity of the CPU build; larger columns are refused before execution
constexpr int HOST_CAP = 256;
constexpr int META_STRIDE = 6;   // as radiation_cuda.cu

ptr::OpticsInput optics(int K, int ncol, int kind, const int* meta, const double* tables,
                        const double* q, const double* q_profiles, double gravity,
                        const double* tau, const double* ssa, const double* asym, int n_points) {
    ptr::OpticsInput o;
    o.kind = kind;
    o.n_points = n_points;
    o.gravity = gravity;
    o.tau = tau;
    o.ssa = ssa;
    o.asym = asym;
    o.n_tables = kind == ptr::TABLES ? meta[0] : 0;
    for (int i = 0; i < o.n_tables; ++i) {
        const int* m = meta + 1 + META_STRIDE * i;
        o.tables[i] = ptr::KTableView{m[0], m[1], n_points, tables + m[2], tables + m[3],
                                      tables + m[4]};
        o.q[i] = q[i];
        o.q_profile[i] = m[5] < 0 ? nullptr : q_profiles + (long long)m[5] * K * ncol;
    }
    return o;
}

// Owner of the ColumnPrep arrays of a whole batch of columns.
struct HostPrep {
    std::vector<long long> base, row;
    std::vector<double> c, qm, w, st4;
    ptr::ColumnPrep view;
    HostPrep(int K, int ncol, int n_tables) {
        const size_t nt = n_tables > 0 ? n_tables : 1, plane = (size_t)K * ncol,
                     locs = (size_t)(2 * K + 2) * ncol;
        base.resize(nt * plane);
        c.resize(nt * 4 * plane);
        qm.resize(nt * plane);
        row.resize(locs);
        w.resize(locs);
        st4.resize(locs);
        view = ptr::ColumnPrep{K, ncol, n_tables, base.data(), c.data(), qm.data(), row.data(),
                               w.data(), st4.data()};
    }
};

// The canonical spectral sum of one column: run(p, put) evaluates point p and
// puts its n_out fluxes at each interface; out (n_out, K + 1, ncol) receives
// pt::blocked_pairwise_sum over the points, interface by interface.
template <class Run>
void column_sum(int K, int ncol, int j, int n, int n_out, Run run, double* out) {
    const int B = pt::PAIRWISE_BLOCK;
    std::vector<pt::real> vals((size_t)n_out * (K + 1) * B);
    std::vector<pt::real> acc((size_t)n_out * (K + 1), pt::real(0.0));
    for (int start = 0; start < n; start += B) {
        const int w = (n - start) < B ? (n - start) : B;
        for (int l = 0; l < w; ++l)
            run(start + l, [&](int i, pt::real a, pt::real b, pt::real c) {
                const pt::real v[3] = {a, b, c};
                for (int o = 0; o < n_out; ++o) vals[((size_t)o * (K + 1) + i) * B + l] = v[o];
            });
        for (size_t oi = 0; oi < (size_t)n_out * (K + 1); ++oi)
            acc[oi] = acc[oi] + pt::pairwise_tree(&vals[oi * B], w);
    }
    for (int o = 0; o < n_out; ++o)
        for (int i = 0; i <= K; ++i)
            out[((size_t)o * (K + 1) + i) * ncol + j] = acc[(size_t)o * (K + 1) + i].v;
}
}  // namespace

extern "C" {

//: bumped whenever an exported signature changes
int pt_radiation_abi_version() { return 1; }
const char* pt_radiation_build_digest() { return PT_BUILD_DIGEST; }
const char* pt_radiation_build_flags() { return PT_BUILD_FLAGS; }
int pt_radiation_layer_capacity() { return HOST_CAP; }
int pt_radiation_max_tables() { return ptr::MAX_TABLES; }

// Thermal stream: out (2, K + 1, ncol) = (up, down) summed over the points.
// Returns the number of (layer, table) states outside a table, or -1 if the
// column exceeds the capacity.
long long pt_radiation_thermal(int K, int ncol, int n_points, const double* p_int,
                               const double* temperature, int optics_kind, const int* meta,
                               const double* tables, const double* q, const double* q_profiles,
                               double gravity, const double* tau, const double* ssa,
                               const double* asym, const double* sc, int source,
                               int planck_tabulated, const double* planck_table, int closed,
                               const double* surface_temperature,
                               const double* absorbed_bottom, const double* share_total,
                               double* out) {
    if (K < 1 || K > HOST_CAP) return -1;
    const ptr::ColumnState c{K, ncol, p_int, temperature};
    const ptr::OpticsInput o = optics(K, ncol, optics_kind, meta, tables, q, q_profiles, gravity,
                                      tau, ssa, asym, n_points);
    const ptr::PlanckInput pl{planck_tabulated,
                              ptr::PlanckTableView{n_points, sc[4], sc[5], sc[6], planck_table},
                              sc[6]};
    const ptr::ThermalBoundary b{closed, sc[7], sc[8], surface_temperature, absorbed_bottom,
                                 share_total};
    const ptr::TwoStreamConstants tc{sc[0], sc[1], sc[2], sc[3]};
    HostPrep hp(K, ncol, o.n_tables);
    long long outside = 0;
    for (int j = 0; j < ncol; ++j) {
        for (int k = 0; k < K; ++k) outside += ptr::prepare_layer_tables(o, c, k, j, hp.view);
        for (int loc = 0; loc < 2 * K + 2; ++loc)
            ptr::prepare_planck_location(c, pl, b, source, loc, j, hp.view);
    }
    for (int j = 0; j < ncol; ++j)
        column_sum(K, ncol, j, n_points, 2, [&](int p, auto put) {
            ptr::thermal_point<HOST_CAP>(c, hp.view, o, pl, b, tc, source, j, p, put);
        }, out);
    return outside;
}

// Stellar stream: out (3, K + 1, ncol) = (up, down, direct down).
long long pt_radiation_stellar(int K, int ncol, int n_points, const double* p_int,
                               const double* temperature, int optics_kind, const int* meta,
                               const double* tables, const double* q, const double* q_profiles,
                               double gravity, const double* tau, const double* ssa,
                               const double* asym, const double* sc, const double* toa,
                               const double* mu0, const double* weights,
                               const double* albedo_col, int closure, int scale, int diffuse,
                               double* out) {
    if (K < 1 || K > HOST_CAP) return -1;
    const ptr::ColumnState c{K, ncol, p_int, temperature};
    const ptr::OpticsInput o = optics(K, ncol, optics_kind, meta, tables, q, q_profiles, gravity,
                                      tau, ssa, asym, n_points);
    const ptr::StellarInput s{toa, mu0, weights, sc[9], albedo_col, closure, scale, diffuse};
    const ptr::TwoStreamConstants tc{sc[0], sc[1], sc[2], sc[3]};
    HostPrep hp(K, ncol, o.n_tables);
    long long outside = 0;
    for (int j = 0; j < ncol; ++j)
        for (int k = 0; k < K; ++k) outside += ptr::prepare_layer_tables(o, c, k, j, hp.view);
    for (int j = 0; j < ncol; ++j)
        column_sum(K, ncol, j, n_points, 3, [&](int p, auto put) {
            ptr::stellar_point<HOST_CAP>(c, hp.view, o, s, tc, j, p, put);
        }, out);
    return outside;
}

}  // extern "C"

// A minimal module object, so that setuptools can build and install the
// library as an extension; the functions above are reached through ctypes.
static struct PyModuleDef pt_module = {PyModuleDef_HEAD_INIT, "_radiation_native",
                                       "Native CPU driver of the radiative transfer (C ABI).",
                                       -1, nullptr};
PyMODINIT_FUNC PyInit__radiation_native(void) { return PyModule_Create(&pt_module); }
