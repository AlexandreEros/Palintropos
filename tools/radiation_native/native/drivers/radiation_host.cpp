// CPU driver of the native radiative transfer: the same column composition
// (radiation_column.h) in loops, with a fixed layer capacity (larger columns
// are refused, never truncated) and the canonical spectral sum
// pt::blocked_pairwise_sum. No CUDA. Prototype: built with -O2 -std=c++14
// -ffp-contract=off -fno-fast-math and called through ctypes.
#include <vector>
#include "radiation_column.h"

namespace ptr = pt::radiation;

namespace {
constexpr int HOST_CAP = 256;
constexpr int MAX_BLOCK = 64;

ptr::OpticsInput optics(int kind, const int* meta, const double* tables, const double* q,
                        double gravity, const double* tau, const double* ssa, const double* asym,
                        int n_points) {
    ptr::OpticsInput o;
    o.kind = kind;
    o.n_points = n_points;
    o.gravity = gravity;
    o.tau = tau;
    o.ssa = ssa;
    o.asym = asym;
    o.n_tables = kind == ptr::TABLES ? meta[0] : 0;
    for (int i = 0; i < o.n_tables; ++i) {
        const int* m = meta + 1 + 5 * i;
        o.tables[i] = ptr::KTableView{m[0], m[1], n_points, tables + m[2], tables + m[3],
                                      tables + m[4]};
        o.q[i] = q[i];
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

// Sum the per-point values of one column in blocks: run(p, put) evaluates
// point p; out (n_out, K + 1, ncol) receives the block-pairwise sums.
template <class Run>
void column_sum(int K, int ncol, int j, int n, int chunk, int n_out, Run run, double* out) {
    std::vector<double> vals((size_t)MAX_BLOCK * (K + 1) * n_out);
    std::vector<double> acc((size_t)(K + 1) * n_out, 0.0);
    for (int start = 0; start < n; start += chunk) {
        const int w = (n - start) < chunk ? (n - start) : chunk;
        for (int l = 0; l < w; ++l)
            run(start + l, [&](int i, pt::real a, pt::real b, pt::real c) {
                const double v[3] = {a.v, b.v, c.v};
                for (int o = 0; o < n_out; ++o) vals[((size_t)o * (K + 1) + i) * MAX_BLOCK + l] = v[o];
            });
        for (int o = 0; o < n_out; ++o)
            for (int i = 0; i <= K; ++i) {
                double* v = &vals[((size_t)o * (K + 1) + i) * MAX_BLOCK];
                for (int off = 1; off < w; off *= 2)
                    for (int l = 0; l + off < w; l += 2 * off) v[l] = (pt::real(v[l]) + pt::real(v[l + off])).v;
                double& s = acc[(size_t)o * (K + 1) + i];
                s = (pt::real(s) + pt::real(v[0])).v;
            }
    }
    for (int o = 0; o < n_out; ++o)
        for (int i = 0; i <= K; ++i) out[((size_t)o * (K + 1) + i) * ncol + j] = acc[(size_t)o * (K + 1) + i];
}
}  // namespace

extern "C" {

int pt_rad_host_capacity() { return HOST_CAP; }

// Returns the number of (layer, table) states outside a table, or -1 if the
// column exceeds the capacity or the chunk exceeds MAX_BLOCK.
long long pt_rad_thermal_host(int K, int ncol, int n_points, int chunk, const double* p_int,
                              const double* temperature, int optics_kind, const int* meta,
                              const double* tables, const double* q, double gravity,
                              const double* tau, const double* ssa, const double* asym,
                              const double* sc, int source, int planck_tabulated,
                              const double* planck_table, int closed,
                              const double* surface_temperature, const double* absorbed_bottom,
                              const double* share_total, double* out) {
    if (K < 1 || K > HOST_CAP || chunk < 1 || chunk > MAX_BLOCK) return -1;
    const ptr::ColumnState c{K, ncol, p_int, temperature};
    const ptr::OpticsInput o = optics(optics_kind, meta, tables, q, gravity, tau, ssa, asym, n_points);
    const ptr::PlanckInput pl{planck_tabulated,
                              ptr::PlanckTableView{n_points, sc[4], sc[5], sc[6], planck_table}, sc[6]};
    const ptr::ThermalBoundary b{closed, sc[7], sc[8], surface_temperature, absorbed_bottom, share_total};
    const ptr::TwoStreamConstants tc{sc[0], sc[1], sc[2], sc[3]};
    HostPrep hp(K, ncol, o.n_tables);
    long long outside = 0;
    for (int j = 0; j < ncol; ++j) {
        for (int k = 0; k < K; ++k) outside += ptr::prepare_layer_tables(o, c, k, j, hp.view);
        for (int loc = 0; loc < 2 * K + 2; ++loc)
            ptr::prepare_planck_location(c, pl, b, source, loc, j, hp.view);
    }
    for (int j = 0; j < ncol; ++j)
        column_sum(K, ncol, j, n_points, chunk, 2, [&](int p, auto put) {
            ptr::thermal_point<HOST_CAP>(c, hp.view, o, pl, b, tc, source, j, p, put);
        }, out);
    return outside;
}

long long pt_rad_stellar_host(int K, int ncol, int n_points, int chunk, const double* p_int,
                              const double* temperature, int optics_kind, const int* meta,
                              const double* tables, const double* q, double gravity,
                              const double* tau, const double* ssa, const double* asym,
                              const double* sc, const double* toa, const double* mu0,
                              const double* weights, const double* albedo_col, int closure,
                              int scale, int diffuse, double* out) {
    if (K < 1 || K > HOST_CAP || chunk < 1 || chunk > MAX_BLOCK) return -1;
    const ptr::ColumnState c{K, ncol, p_int, temperature};
    const ptr::OpticsInput o = optics(optics_kind, meta, tables, q, gravity, tau, ssa, asym, n_points);
    const ptr::StellarInput s{toa, mu0, weights, sc[9], albedo_col, closure, scale, diffuse};
    const ptr::TwoStreamConstants tc{sc[0], sc[1], sc[2], sc[3]};
    HostPrep hp(K, ncol, o.n_tables);
    long long outside = 0;
    for (int j = 0; j < ncol; ++j)
        for (int k = 0; k < K; ++k) outside += ptr::prepare_layer_tables(o, c, k, j, hp.view);
    for (int j = 0; j < ncol; ++j)
        column_sum(K, ncol, j, n_points, chunk, 3, [&](int p, auto put) {
            ptr::stellar_point<HOST_CAP>(c, hp.view, o, s, tc, j, p, put);
        }, out);
    return outside;
}

}  // extern "C"
