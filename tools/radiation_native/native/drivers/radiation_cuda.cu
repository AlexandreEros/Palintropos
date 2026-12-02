// CUDA driver of the native radiative transfer: one thread per (column,
// spectral point), compiled by NVRTC through CuPy with CuPy's default flags.
// The glue appends an extern "C" entry per specialization (layer capacity), so
// CuPy caches the module on disk.
//
// Output layout (per stream): the spectral points are grouped in chunks of
// `chunk` as Radiation does, and each chunk is a contiguous (K + 1, ncol,
// width) slab, exactly the array a chunk's two-stream call returns in the
// Python path. The per-point values can then be summed by the reference
// reduction (bitwise mode) or by sum_points below (fused mode).
#include "radiation_column.h"

namespace ptr = pt::radiation;

struct ChunkLayout {
    int K, ncol, n_points, chunk;
    PT_HD long long index(int i, int j, int p) const {
        const int start = (p / chunk) * chunk;
        const int width = (n_points - start) < chunk ? (n_points - start) : chunk;
        return (long long)start * (K + 1) * ncol + ((long long)i * ncol + j) * width + (p - start);
    }
};

// Host-assembled description of a k-table set: meta = [n_tables, then per
// table n_p, n_t, offset of ln p, offset of T, offset of ln k] into `tables`.
__device__ __forceinline__ void load_optics(ptr::OpticsInput& o, int kind, const int* meta,
                                            const double* tables, const double* q,
                                            double gravity, const double* tau,
                                            const double* ssa, const double* asym,
                                            int n_points) {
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
}

#define PT_RAD_COMMON                                                                     \
    const int K, const int ncol, const int n_points, const int chunk, const double *p_int, \
        const double *temperature, const int optics_kind, const int *meta,                \
        const double *tables, const double *q, const double gravity, const double *tau_in, \
        const double *ssa_in, const double *asym_in, const double *sc, double *up_out,     \
        double *dn_out, double *dir_out, int *outside_count

// sc (host-folded scalars): [d, 0.5 d, r3, 0.5 r3, planck t0, planck x_max,
// sigma, emissivity, 1 - emissivity, stellar albedo]
template <int CAP>
__device__ __forceinline__ void thermal_kernel(PT_RAD_COMMON, const int source,
                                               const int planck_tabulated,
                                               const double *planck_table, const int closed,
                                               const double *surface_temperature,
                                               const double *absorbed_bottom,
                                               const double *share_total) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)ncol * n_points) return;
    const int j = (int)(t / n_points), p = (int)(t % n_points);
    const ptr::ColumnState c{K, ncol, p_int, temperature};
    ptr::OpticsInput o;
    load_optics(o, optics_kind, meta, tables, q, gravity, tau_in, ssa_in, asym_in, n_points);
    const ptr::PlanckInput pl{planck_tabulated,
                              ptr::PlanckTableView{n_points, sc[4], sc[5], sc[6], planck_table},
                              sc[6]};
    const ptr::ThermalBoundary b{closed, sc[7], sc[8], surface_temperature, absorbed_bottom,
                                 share_total};
    const ptr::TwoStreamConstants tc{sc[0], sc[1], sc[2], sc[3]};
    const ChunkLayout L{K, ncol, n_points, chunk};
    const int out = ptr::thermal_point<CAP>(
        c, o, pl, b, tc, source, j, p, [&](int i, pt::real up, pt::real down, pt::real) {
            const long long idx = L.index(i, j, p);
            up_out[idx] = up.v;
            dn_out[idx] = down.v;
        });
    // the layer states are the same for every point: count them once (p == 0)
    if (p == 0 && out) atomicAdd(outside_count, out);
}

template <int CAP>
__device__ __forceinline__ void stellar_kernel(PT_RAD_COMMON, const double *toa,
                                               const double *mu0, const double *weights,
                                               const double *albedo_col, const int closure,
                                               const int scale, const int diffuse) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)ncol * n_points) return;
    const int j = (int)(t / n_points), p = (int)(t % n_points);
    const ptr::ColumnState c{K, ncol, p_int, temperature};
    ptr::OpticsInput o;
    load_optics(o, optics_kind, meta, tables, q, gravity, tau_in, ssa_in, asym_in, n_points);
    const ptr::StellarInput s{toa, mu0, weights, sc[9], albedo_col, closure, scale, diffuse};
    const ptr::TwoStreamConstants tc{sc[0], sc[1], sc[2], sc[3]};
    const ChunkLayout L{K, ncol, n_points, chunk};
    const int out = ptr::stellar_point<CAP>(
        c, o, s, tc, j, p, [&](int i, pt::real up, pt::real down, pt::real dir) {
            const long long idx = L.index(i, j, p);
            up_out[idx] = up.v;
            dn_out[idx] = down.v;
            if (dir_out) dir_out[idx] = dir.v;
        });
    if (p == 0 && out) atomicAdd(outside_count, out);
}

#define PT_THERMAL_PARAMS                                                                 \
    PT_RAD_COMMON, const int source, const int planck_tabulated, const double *planck_table, \
        const int closed, const double *surface_temperature, const double *absorbed_bottom,  \
        const double *share_total
#define PT_STELLAR_PARAMS                                                                 \
    PT_RAD_COMMON, const double *toa, const double *mu0, const double *weights,           \
        const double *albedo_col, const int closure, const int scale, const int diffuse
#define PT_COMMON_ARGS                                                                    \
    K, ncol, n_points, chunk, p_int, temperature, optics_kind, meta, tables, q, gravity,  \
        tau_in, ssa_in, asym_in, sc, up_out, dn_out, dir_out, outside_count
#define PT_THERMAL_ARGS                                                                   \
    PT_COMMON_ARGS, source, planck_tabulated, planck_table, closed, surface_temperature,  \
        absorbed_bottom, share_total
#define PT_STELLAR_ARGS                                                                   \
    PT_COMMON_ARGS, toa, mu0, weights, albedo_col, closure, scale, diffuse

// Fused-mode spectral sum: out[i, j] = sum over points, sequentially in point
// order, of the per-point values (one thread per interface and column). This
// is NOT the reference's reduction order (see the study's README).
extern "C" __global__ void pt_rad_sum_points(const int K, const int ncol, const int n_points,
                                             const int chunk, const double *a, double *out) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)(K + 1) * ncol) return;
    const int i = (int)(t / ncol), j = (int)(t % ncol);
    const ChunkLayout L{K, ncol, n_points, chunk};
    double s = 0.0;
    for (int p = 0; p < n_points; ++p) s = s + a[L.index(i, j, p)];
    out[t] = s;
}
