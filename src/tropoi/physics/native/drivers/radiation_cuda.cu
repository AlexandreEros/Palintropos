// CUDA driver of the native radiative transfer, compiled by NVRTC through
// CuPy with CuPy's default flags. tropoi/physics/radiation/native.py appends
// an extern "C" entry per specialization (layer capacity CAP = K), so CuPy
// caches the module on disk.
//
// Per stream, two stages (radiation_column.h):
//   prepare:  one thread per (layer or interface or surface, column) writes
//             the point-independent data (ColumnPrep) and counts the layer
//             states outside the tables;
//   transfer: the lanes of a warp segment hold one block of PAIRWISE_BLOCK
//             spectral points of one column and add their fluxes at each
//             interface in the adjacent pairwise tree of
//             pt::blocked_pairwise_sum (warp shuffles); lane 0 writes the
//             block sum (n_blocks, K + 1, ncol); pt_rad_sum_blocks then adds
//             the blocks in order from 0.0. No per-point array exists.
// A per-point transfer (each point's fluxes written in blocks of
// PAIRWISE_BLOCK, as the Python reference's chunks) is kept for the
// migration gates only, until the reference is removed (stage R3).
#include "radiation_column.h"
#include "pt/numerics/summation.h"

namespace ptr = pt::radiation;

// -- per-point layout (gate) ---------------------------------------------------------------
struct BlockLayout {
    int K, ncol, n_points;
    PT_HD long long index(int i, int j, int p) const {
        const int B = pt::PAIRWISE_BLOCK;
        const int start = (p / B) * B;
        const int width = (n_points - start) < B ? (n_points - start) : B;
        return (long long)start * (K + 1) * ncol + ((long long)i * ncol + j) * width + (p - start);
    }
};

// -- warp segments ---------------------------------------------------------------------------
struct BlockLane {
    int j, b, lane, width, seg, p;
    bool active;
};

__device__ __forceinline__ BlockLane block_lane(long long t, int n_points, int seg) {
    const int B = pt::PAIRWISE_BLOCK;
    const int n_blocks = (n_points + B - 1) / B;
    BlockLane L;
    L.seg = seg;
    L.lane = (int)(t % seg);
    const long long jb = t / seg;
    L.b = (int)(jb % n_blocks);
    L.j = (int)(jb / n_blocks);
    const int start = L.b * B;
    L.width = (n_points - start) < B ? (n_points - start) : B;
    L.active = L.lane < L.width;
    L.p = start + (L.active ? L.lane : L.width - 1);
    return L;
}

// pt::pairwise_tree over the `width` lanes of a `seg`-lane segment (seg a
// power of two >= width), evaluated with shuffles: at level `off`, lane l
// (l a multiple of 2 off) adds lane l + off if that lane holds a value. The
// sum is returned on lane 0. Every lane of the warp must call it.
__device__ __forceinline__ double block_tree(double v, const BlockLane& L) {
    for (int off = 1; off < L.seg; off *= 2) {
        const double other = __shfl_down_sync(0xffffffffu, v, off, L.seg);
        if ((L.lane % (2 * off)) == 0 && L.lane + off < L.width)
            v = (pt::real(v) + pt::real(other)).v;
    }
    return v;
}

// meta = [n_tables, then per table: n_p, n_t, offset of ln p, of T, of ln k
// (in `tables`), and the index of its mass-fraction profile in `q_profiles`
// (n_profiles, K, ncol), or -1 for the scalar q[i]]
#define PT_META_STRIDE 6
__device__ __forceinline__ void load_optics(ptr::OpticsInput& o, int kind, const int* meta,
                                            const double* tables, const double* q,
                                            const double* q_profiles, long long plane,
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
        const int* m = meta + 1 + PT_META_STRIDE * i;
        o.tables[i] = ptr::KTableView{m[0], m[1], n_points, tables + m[2], tables + m[3],
                                      tables + m[4]};
        o.q[i] = q[i];
        o.q_profile[i] = m[5] < 0 ? nullptr : q_profiles + m[5] * plane;
    }
}

// sc (host-folded scalars): [d, 0.5 d, r3, 0.5 r3, planck t0, planck x_max,
// sigma, emissivity, 1 - emissivity, stellar albedo]
#define PT_RAD_COMMON                                                                      \
    const int K, const int ncol, const int n_points, const double *p_int,                  \
        const double *temperature, const int optics_kind, const int *meta,                 \
        const double *tables, const double *q, const double *q_profiles,                   \
        const double gravity, const double *tau_in, const double *ssa_in,                  \
        const double *asym_in, const double *sc, long long *prep_base, double *prep_c,     \
        double *prep_qm, long long *prep_row, double *prep_w, double *prep_st4,            \
        double *up_out, double *dn_out, double *dir_out, int *outside_count
#define PT_COMMON_ARGS                                                                     \
    K, ncol, n_points, p_int, temperature, optics_kind, meta, tables, q, q_profiles,       \
        gravity, tau_in, ssa_in, asym_in, sc, prep_base, prep_c, prep_qm, prep_row, prep_w, \
        prep_st4, up_out, dn_out, dir_out, outside_count
#define PT_THERMAL_PARAMS                                                                  \
    PT_RAD_COMMON, const int source, const int planck_tabulated, const double *planck_table, \
        const int closed, const double *surface_temperature, const double *absorbed_bottom,  \
        const double *share_total
#define PT_STELLAR_PARAMS                                                                  \
    PT_RAD_COMMON, const double *toa, const double *mu0, const double *weights,            \
        const double *albedo_col, const int closure, const int scale, const int diffuse
#define PT_THERMAL_ARGS                                                                    \
    PT_COMMON_ARGS, source, planck_tabulated, planck_table, closed, surface_temperature,   \
        absorbed_bottom, share_total
#define PT_STELLAR_ARGS                                                                    \
    PT_COMMON_ARGS, toa, mu0, weights, albedo_col, closure, scale, diffuse

#define PT_SETUP                                                                           \
    const ptr::ColumnState c{K, ncol, p_int, temperature};                                 \
    ptr::OpticsInput o;                                                                    \
    load_optics(o, optics_kind, meta, tables, q, q_profiles, (long long)K * ncol, gravity,  \
                tau_in, ssa_in, asym_in, n_points);                                        \
    ptr::ColumnPrep prep{K, ncol, o.n_tables, prep_base, prep_c, prep_qm, prep_row, prep_w,  \
                         prep_st4};                                                        \
    const ptr::TwoStreamConstants tc{sc[0], sc[1], sc[2], sc[3]};
#define PT_THERMAL_SETUP                                                                   \
    const ptr::PlanckInput pl{planck_tabulated,                                            \
                              ptr::PlanckTableView{n_points, sc[4], sc[5], sc[6], planck_table}, \
                              sc[6]};                                                      \
    const ptr::ThermalBoundary bd{closed, sc[7], sc[8], surface_temperature, absorbed_bottom, \
                                  share_total};

// -- prepare -------------------------------------------------------------------------------
template <int CAP>
__device__ __forceinline__ void thermal_prepare(PT_THERMAL_PARAMS) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)(2 * K + 2) * ncol) return;
    const int loc = (int)(t / ncol), j = (int)(t % ncol);
    PT_SETUP
    PT_THERMAL_SETUP
    (void)tc;
    if (loc < K) {
        const int n_out = ptr::prepare_layer_tables(o, c, loc, j, prep);
        if (n_out) atomicAdd(outside_count, n_out);
    }
    ptr::prepare_planck_location(c, pl, bd, source, loc, j, prep);
}

// launched only for correlated-k optics (nothing to prepare otherwise)
template <int CAP>
__device__ __forceinline__ void stellar_prepare(PT_STELLAR_PARAMS) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)K * ncol) return;
    const int k = (int)(t / ncol), j = (int)(t % ncol);
    PT_SETUP
    (void)tc;
    const int n_out = ptr::prepare_layer_tables(o, c, k, j, prep);
    if (n_out) atomicAdd(outside_count, n_out);
}

// -- transfer, per-point layout (migration gate) ---------------------------------------------
template <int CAP>
__device__ __forceinline__ void thermal_per_point(PT_THERMAL_PARAMS) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)ncol * n_points) return;
    const int j = (int)(t / n_points), p = (int)(t % n_points);
    PT_SETUP
    PT_THERMAL_SETUP
    const BlockLayout L{K, ncol, n_points};
    ptr::thermal_point<CAP>(c, prep, o, pl, bd, tc, source, j, p,
                            [&](int i, pt::real up, pt::real down, pt::real) {
                                const long long idx = L.index(i, j, p);
                                up_out[idx] = up.v;
                                dn_out[idx] = down.v;
                            });
}

template <int CAP>
__device__ __forceinline__ void stellar_per_point(PT_STELLAR_PARAMS) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)ncol * n_points) return;
    const int j = (int)(t / n_points), p = (int)(t % n_points);
    PT_SETUP
    const ptr::StellarInput s{toa, mu0, weights, sc[9], albedo_col, closure, scale, diffuse};
    const BlockLayout L{K, ncol, n_points};
    ptr::stellar_point<CAP>(c, prep, o, s, tc, j, p,
                            [&](int i, pt::real up, pt::real down, pt::real dir) {
                                const long long idx = L.index(i, j, p);
                                up_out[idx] = up.v;
                                dn_out[idx] = down.v;
                                dir_out[idx] = dir.v;
                            });
}

// -- transfer, block sums --------------------------------------------------------------------
// The grid covers ncol * n_blocks * seg threads rounded up to whole thread
// blocks; the excess threads take part in their warp's shuffles with a
// duplicate point and write nothing.
template <int CAP>
__device__ __forceinline__ void thermal_blocks(PT_THERMAL_PARAMS, const int seg) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int n_blocks = (n_points + pt::PAIRWISE_BLOCK - 1) / pt::PAIRWISE_BLOCK;
    const bool in_grid = t < (long long)ncol * n_blocks * seg;
    const BlockLane L = block_lane(in_grid ? t : 0, n_points, seg);
    PT_SETUP
    PT_THERMAL_SETUP
    const long long plane = (long long)(K + 1) * ncol;
    ptr::thermal_point<CAP>(c, prep, o, pl, bd, tc, source, L.j, L.p,
                            [&](int i, pt::real up, pt::real down, pt::real) {
                                const double su = block_tree(up.v, L);
                                const double sd = block_tree(down.v, L);
                                if (in_grid && L.lane == 0) {
                                    const long long idx = L.b * plane + (long long)i * ncol + L.j;
                                    up_out[idx] = su;
                                    dn_out[idx] = sd;
                                }
                            });
}

template <int CAP>
__device__ __forceinline__ void stellar_blocks(PT_STELLAR_PARAMS, const int seg) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int n_blocks = (n_points + pt::PAIRWISE_BLOCK - 1) / pt::PAIRWISE_BLOCK;
    const bool in_grid = t < (long long)ncol * n_blocks * seg;
    const BlockLane L = block_lane(in_grid ? t : 0, n_points, seg);
    PT_SETUP
    const ptr::StellarInput s{toa, mu0, weights, sc[9], albedo_col, closure, scale, diffuse};
    const long long plane = (long long)(K + 1) * ncol;
    ptr::stellar_point<CAP>(c, prep, o, s, tc, L.j, L.p,
                            [&](int i, pt::real up, pt::real down, pt::real dir) {
                                const double su = block_tree(up.v, L);
                                const double sd = block_tree(down.v, L);
                                const double sr = block_tree(dir.v, L);
                                if (in_grid && L.lane == 0) {
                                    const long long idx = L.b * plane + (long long)i * ncol + L.j;
                                    up_out[idx] = su;
                                    dn_out[idx] = sd;
                                    dir_out[idx] = sr;
                                }
                            });
}

// The running sum of the block sums from 0.0, in block order (the outer sum
// of pt::blocked_pairwise_sum): in (n_arrays, n_blocks, K + 1, ncol), out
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
