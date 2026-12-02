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
#include "pt/numerics/summation.h"

namespace ptr = pt::radiation;

struct ChunkLayout {
    int K, ncol, n_points, chunk;
    PT_HD long long index(int i, int j, int p) const {
        const int start = (p / chunk) * chunk;
        const int width = (n_points - start) < chunk ? (n_points - start) : chunk;
        return (long long)start * (K + 1) * ncol + ((long long)i * ncol + j) * width + (p - start);
    }
};

// Fused layout: the points of a column are taken in blocks of `chunk`; each
// block is a segment of `seg` consecutive lanes of a warp (seg a power of two
// <= 32, >= the block's width), one lane per point. At every interface the
// lanes add their values in the adjacent pairwise tree of
// pt::blocked_pairwise_sum (warp shuffles), and lane 0 writes the block sum
// to block_out (n_blocks, K + 1, ncol). Lanes past the last point compute a
// duplicate of a valid point and are left out of every addition.
struct BlockLane {
    int j, b, lane, width, seg, p;
    bool active;
};

__device__ __forceinline__ BlockLane block_lane(long long t, int n_points, int chunk, int seg) {
    const int n_blocks = (n_points + chunk - 1) / chunk;
    BlockLane L;
    L.lane = (int)(t % seg);
    const long long jb = t / seg;
    L.b = (int)(jb % n_blocks);
    L.j = (int)(jb / n_blocks);
    const int start = L.b * chunk;
    L.width = (n_points - start) < chunk ? (n_points - start) : chunk;
    L.active = L.lane < L.width;
    L.p = start + (L.active ? L.lane : L.width - 1);
    return L;
}

// The adjacent pairwise tree over the `width` lanes of a `seg`-lane segment;
// the full sum is returned on lane 0. Every lane of the warp must call it.
__device__ __forceinline__ double block_tree(double v, const BlockLane& L) {
    for (int off = 1; off < L.seg; off *= 2) {
        const double other = __shfl_down_sync(0xffffffffu, v, off, L.seg);
        if ((L.lane % (2 * off)) == 0 && L.lane + off < L.width) v = (pt::real(v) + pt::real(other)).v;
    }
    return v;
}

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


// Fused kernels: the same per-point computation, summed in blocks in the
// kernel. The grid covers ncol * n_blocks * seg threads (a multiple of 32 is
// not required: the grid is rounded up and the excess threads take part in
// the shuffles of their warp with a duplicate point).
template <int CAP>
__device__ __forceinline__ void thermal_fused(PT_RAD_COMMON, const int source,
                                              const int planck_tabulated,
                                              const double *planck_table, const int closed,
                                              const double *surface_temperature,
                                              const double *absorbed_bottom,
                                              const double *share_total, const int seg) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int n_blocks = (n_points + chunk - 1) / chunk;
    const bool in_grid = t < (long long)ncol * n_blocks * seg;
    BlockLane L = block_lane(in_grid ? t : 0, n_points, chunk, seg);
    L.seg = seg;
    const ptr::ColumnState c{K, ncol, p_int, temperature};
    ptr::OpticsInput o;
    load_optics(o, optics_kind, meta, tables, q, gravity, tau_in, ssa_in, asym_in, n_points);
    const ptr::PlanckInput pl{planck_tabulated,
                              ptr::PlanckTableView{n_points, sc[4], sc[5], sc[6], planck_table},
                              sc[6]};
    const ptr::ThermalBoundary bd{closed, sc[7], sc[8], surface_temperature, absorbed_bottom,
                                  share_total};
    const ptr::TwoStreamConstants tc{sc[0], sc[1], sc[2], sc[3]};
    const long long plane = (long long)(K + 1) * ncol;
    const int out = ptr::thermal_point<CAP>(
        c, o, pl, bd, tc, source, L.j, L.p, [&](int i, pt::real up, pt::real down, pt::real) {
            const double su = block_tree(up.v, L), sd = block_tree(down.v, L);
            if (in_grid && L.lane == 0) {
                const long long idx = (long long)L.b * plane + (long long)i * ncol + L.j;
                up_out[idx] = su;
                dn_out[idx] = sd;
            }
        });
    if (in_grid && L.active && L.p == 0 && out) atomicAdd(outside_count, out);
}

template <int CAP>
__device__ __forceinline__ void stellar_fused(PT_RAD_COMMON, const double *toa,
                                              const double *mu0, const double *weights,
                                              const double *albedo_col, const int closure,
                                              const int scale, const int diffuse,
                                              const int seg) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int n_blocks = (n_points + chunk - 1) / chunk;
    const bool in_grid = t < (long long)ncol * n_blocks * seg;
    BlockLane L = block_lane(in_grid ? t : 0, n_points, chunk, seg);
    L.seg = seg;
    const ptr::ColumnState c{K, ncol, p_int, temperature};
    ptr::OpticsInput o;
    load_optics(o, optics_kind, meta, tables, q, gravity, tau_in, ssa_in, asym_in, n_points);
    const ptr::StellarInput s{toa, mu0, weights, sc[9], albedo_col, closure, scale, diffuse};
    const ptr::TwoStreamConstants tc{sc[0], sc[1], sc[2], sc[3]};
    const long long plane = (long long)(K + 1) * ncol;
    const int out = ptr::stellar_point<CAP>(
        c, o, s, tc, L.j, L.p, [&](int i, pt::real up, pt::real down, pt::real dir) {
            const double su = block_tree(up.v, L), sd = block_tree(down.v, L),
                         sr = block_tree(dir.v, L);
            if (in_grid && L.lane == 0) {
                const long long idx = (long long)L.b * plane + (long long)i * ncol + L.j;
                up_out[idx] = su;
                dn_out[idx] = sd;
                dir_out[idx] = sr;
            }
        });
    if (in_grid && L.active && L.p == 0 && out) atomicAdd(outside_count, out);
}

// Sum of the block sums in block order from 0.0 (the running sum of
// pt::blocked_pairwise_sum): in (n_arrays, n_blocks, K + 1, ncol), out
// (n_arrays, K + 1, ncol). One launch per stream.
extern "C" __global__ void pt_rad_sum_blocks(const long long plane, const int n_blocks,
                                             const int n_arrays, const double *in, double *out) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= plane * n_arrays) return;
    const long long a = t / plane, e = t % plane;
    pt::real acc(0.0);
    for (int b = 0; b < n_blocks; ++b) acc = acc + pt::real(in[(a * n_blocks + b) * plane + e]);
    out[t] = acc.v;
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

// Native spectral sum: out[i, j] = the k-term quadrature sum of the
// per-point values in the canonical order pt::blocked_pairwise_sum (blocks of
// `chunk`), one thread per interface and column.
extern "C" __global__ void pt_rad_sum_points(const int K, const int ncol, const int n_points,
                                             const int chunk, const double *a, double *out) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)(K + 1) * ncol) return;
    const int i = (int)(t / ncol), j = (int)(t % ncol);
    const ChunkLayout L{K, ncol, n_points, chunk};
    out[t] = pt::blocked_pairwise_sum<64>(n_points, chunk, [&](int p) {
                 return pt::real(a[L.index(i, j, p)]);
             }).v;
}
