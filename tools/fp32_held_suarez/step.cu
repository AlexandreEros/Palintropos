// One centred semi-implicit leapfrog step of the Held-Suarez primitive
// equations in five launches and two FFTs (solver.py states the formulation).
//
// Compile-time parameters: S (real type of the spectral state and its update),
// G (real type of the grid fields and transforms), K (levels), N1 (l_max + 1),
// CUT (highest degree evolved), NLAT, NLON, NBIN (NLON / 2 + 1). Every table is
// computed in double on the host side and converted once.
//
// Spectral arrays are [row][l][m], complex as (re, im) pairs; grid arrays are
// [field][lat][lon]. State rows: zeta[K], delta[K], T'[K], q', where
// T = Tb(level) + T' and ln p_s = qb + q'.

struct S2 { S x, y; };
struct G2 { G x, y; };

#define THREAD ((int)(blockIdx.x * blockDim.x + threadIdx.x))
#define ROW (N1 * N1)

__device__ __forceinline__ S2 operator+(S2 a, S2 b) { return {a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ S2 operator-(S2 a, S2 b) { return {a.x - b.x, a.y - b.y}; }
__device__ __forceinline__ S2 operator*(S r, S2 a) { return {r * a.x, r * a.y}; }
__device__ __forceinline__ G2 narrow(S2 a) { return {(G)a.x, (G)a.y}; }
__device__ __forceinline__ S2 widen(G2 a) { return {(S)a.x, (S)a.y}; }

// 1. State -> coefficients of the 7K + 3 synthesized fields:
//    u cos(lat), v cos(lat), zeta, delta, T', (1/R) dT'/dlambda,
//    (1/R) sin(theta) dT'/dtheta (K each), the same two derivatives of q', q'.
extern "C" __global__ void spectral_fields(const S2* __restrict__ x, const S* __restrict__ inv_lap,
                                           const S* __restrict__ zonal, const S* __restrict__ cp,
                                           const S* __restrict__ cm, const S inv_r,
                                           G2* __restrict__ out) {
    const int i = THREAD;
    if (i >= (K + 1) * ROW) return;
    const int k = i / ROW, lm = i % ROW, l = lm / N1, m = lm % N1;
    // (1/R) sin(theta) d/dtheta of row r, whose degree-l' entry is scaled by w[l']
    auto snt = [&](int r, const S* w) -> S2 {
        S2 s = {(S)0, (S)0};
        const S2* c = x + (long)r * ROW;
        if (l > 0) s = s + (cp[lm - N1] * (w ? w[l - 1] : (S)1)) * c[lm - N1];
        if (l < N1 - 1) s = s + (cm[lm + N1] * (w ? w[l + 1] : (S)1)) * c[lm + N1];
        return inv_r * s;
    };
    auto lam = [&](S2 c) -> S2 { return {-zonal[m] * c.y, zonal[m] * c.x}; };
    auto put = [&](int f, S2 v) { out[(long)f * ROW + lm] = narrow(v); };
    if (k == K) {
        const S2 q = x[(long)(3 * K) * ROW + lm];
        put(7 * K, lam(q));
        put(7 * K + 1, snt(3 * K, 0));
        put(7 * K + 2, q);
        return;
    }
    const S2 z = x[(long)k * ROW + lm], d = x[(long)(K + k) * ROW + lm],
             t = x[(long)(2 * K + k) * ROW + lm];
    put(k, snt(k, inv_lap) + lam(inv_lap[l] * d));
    put(K + k, lam(inv_lap[l] * z) - snt(K + k, inv_lap));
    put(2 * K + k, z);
    put(3 * K + k, d);
    put(4 * K + k, t);
    put(5 * K + k, lam(t));
    put(6 * K + k, snt(2 * K + k, 0));
}

// 2. Legendre synthesis into the full half-spectrum of the inverse real FFT.
extern "C" __global__ void legendre_synthesis(const G* __restrict__ p, const G2* __restrict__ a,
                                              G2* __restrict__ h, const int fields) {
    const int i = THREAD;
    if (i >= fields * NLAT * NBIN) return;
    const int m = i % NBIN, j = (i / NBIN) % NLAT, f = i / (NBIN * NLAT);
    G re = 0, im = 0;
    if (m < N1) {
        const G* pj = p + (long)j * ROW + m;
        const G2* c = a + (long)f * ROW + m;
        for (int l = 0; l < N1; ++l) {
            re += pj[l * N1] * c[l * N1].x;
            im += pj[l * N1] * c[l * N1].y;
        }
    }
    h[i] = {re, m == 0 ? (G)0 : im};
}

// 4. Legendre analysis (the table carries the quadrature weights).
extern "C" __global__ void legendre_analysis(const G* __restrict__ p, const G2* __restrict__ h,
                                             G2* __restrict__ a, const int fields) {
    const int i = THREAD;
    if (i >= fields * ROW) return;
    const int m = i % N1, l = (i / N1) % N1, f = i / ROW;
    G re = 0, im = 0;
    if (m <= l) {
        const G* pl = p + l * N1 + m;
        const G2* c = h + (long)f * NLAT * NBIN + m;
        for (int j = 0; j < NLAT; ++j) {
            re += pl[(long)j * ROW] * c[j * NBIN].x;
            im += pl[(long)j * ROW] * c[j * NBIN].y;
        }
    }
    a[i] = {re, im};
}

// 3. The explicit terms N of every column. Output fields: the two components
//    of F / cos(lat), N_T, |V|^2 / 2 (K each) and N_q.
//    lat tables [NLAT]: 1 / cos(lat), f. Level tables [K]: Dsigma, interface
//    sigma (above level k), alpha, beta_k / Dsigma_k, 1 / (2 Dsigma), Tb - T_ref,
//    Tb[k] - Tb[k-1]. Forcing tables [K][NLAT]: rate, a - Tb, a, b, and
//    T_min - Tb (see solver.py).
extern "C" __global__ void column_terms(const G* __restrict__ g, const G* __restrict__ lat,
                                        const G* __restrict__ lev, const G* __restrict__ force,
                                        const G r_dry, const G kappa, const G t_ref,
                                        G* __restrict__ out) {
    const int NP = NLAT * NLON;
    const int i = THREAD;
    if (i >= NP) return;
    const int j = i / NLON;
    const G ic = lat[j], cor = lat[NLAT + j];
    const G *dsig = lev, *sig = lev + K, *alpha = lev + 2 * K, *bod = lev + 3 * K,
            *i2d = lev + 4 * K, *tbr = lev + 5 * K, *dtb = lev + 6 * K;
    auto in = [&](int f, int k) -> G { return g[(long)(f * K + k) * NP + i]; };
    const G q_lam = g[(long)(7 * K) * NP + i], q_snt = g[(long)(7 * K + 1) * NP + i],
            q = g[(long)(7 * K + 2) * NP + i];
    G u[K], v[K], t[K], a[K], d[K], total = 0, total_a = 0;
    for (int k = 0; k < K; ++k) {
        u[k] = in(0, k) * ic;
        v[k] = in(1, k) * ic;
        t[k] = in(4, k);
        a[k] = (u[k] * q_lam - v[k] * q_snt) * ic;  // V . grad q
        d[k] = in(3, k) + a[k];
        total += dsig[k] * d[k];
        total_a += dsig[k] * a[k];
    }
    const G em1 = expm1(kappa * q);
    G above = 0, above_a = 0, sd = 0;  // partial sums and sigma-dot above level k
    for (int k = 0; k < K; ++k) {
        const G below = above + dsig[k] * d[k];
        const G sdb = k < K - 1 ? sig[k + 1] * total - below : (G)0;
        G au = 0, av = 0, at = 0;  // sigma-dot dX/dsigma
        if (k < K - 1) {
            au += sdb * (u[k + 1] - u[k]);
            av += sdb * (v[k + 1] - v[k]);
            at += sdb * ((t[k + 1] - t[k]) + dtb[k + 1]);
        }
        if (k > 0) {
            au += sd * (u[k] - u[k - 1]);
            av += sd * (v[k] - v[k - 1]);
            at += sd * ((t[k] - t[k - 1]) + dtb[k]);
        }
        au *= i2d[k];
        av *= i2d[k];
        at *= i2d[k];
        const G tn = t[k] + tbr[k];  // T - T_ref
        const G wp = (a[k] - (k > 0 ? bod[k] * above : (G)0)) - alpha[k] * d[k];
        const G wp_a = (a[k] - (k > 0 ? bod[k] * above_a : (G)0)) - alpha[k] * a[k];
        const G eta = in(2, k) + cor;
        const G rt = r_dry * tn * ic;
        const int e = k * NLAT + j;
        const G teq = fmax(force[4 * K * NLAT + k],
                           force[K * NLAT + e] + (force[2 * K * NLAT + e] * em1
                                                  - force[3 * K * NLAT + e] * q * ((G)1 + em1)));
        out[(long)k * NP + i] = (eta * v[k] - au - rt * q_lam) * ic;
        out[(long)(K + k) * NP + i] = (rt * q_snt - eta * u[k] - av) * ic;
        out[(long)(2 * K + k) * NP + i] =
            (v[k] * in(6, k) - u[k] * in(5, k)) * ic - at + kappa * (tn * wp + t_ref * wp_a)
            - force[e] * (t[k] - teq);
        out[(long)(3 * K + k) * NP + i] = (G)0.5 * (u[k] * u[k] + v[k] * v[k]);
        above = below;
        above_a += dsig[k] * a[k];
        sd = sdb;
    }
    out[(long)(4 * K) * NP + i] = -total_a;
}

// 5. Weak-form curl and divergence, the centred implicit solve, and the RAW
//    filter, one (l, m) column per thread, in place in both time levels.
//    deg [9][N1]: c_l, then per degree. Matrices: G [K][K], tau [K][K],
//    nu [K], M^-1 [N1][K][K]; damping rates and factors [3K + 1][N1].
extern "C" __global__ void advance(S2* __restrict__ prev, S2* __restrict__ curr,
                                   const G2* __restrict__ a, const S* __restrict__ zonal,
                                   const S* __restrict__ cp, const S* __restrict__ cm,
                                   const S* __restrict__ c_l, const S* __restrict__ hyd,
                                   const S* __restrict__ tau, const S* __restrict__ nu,
                                   const S* __restrict__ minv, const S* __restrict__ rate,
                                   const S* __restrict__ factor, const S inv_r, const S rt_ref,
                                   const S dt, const S raw_nu, const S raw_alpha) {
    const int lm = THREAD;
    if (lm >= ROW) return;
    const int l = lm / N1, m = lm % N1;
    if (m > l || l > CUT) return;
    auto A = [&](int f, int k, int o) -> S2 { return widen(a[(long)(f * K + k) * ROW + o]); };
    auto coupled = [&](int f, int k) -> S2 {
        S2 s = cp[lm] * A(f, k, lm + N1);
        if (l > 0) s = s + cm[lm] * A(f, k, lm - N1);
        return inv_r * s;
    };
    auto at = [&](S2* x, int r) -> S2& { return x[(long)r * ROW + lm]; };
    auto R = [&](const S* w, int r) -> S { return w[r * N1 + l]; };
    auto filter = [&](int r, S2 next) {
        const S2 p = at(prev, r), c = at(curr, r);
        const S2 d = raw_nu * ((p - c) + (next - c));
        at(prev, r) = c + raw_alpha * d;
        at(curr, r) = next - ((S)1 - raw_alpha) * d;
    };
    const S cl = c_l[l];
    S2 t_star[K], rhs[K], dbar[K];
    const S2 n_q = A(4, 0, lm), q_prev = at(prev, 3 * K);
    const S2 q_star = R(factor, 3 * K) * (q_prev + dt * n_q);
    for (int k = 0; k < K; ++k)
        t_star[k] = R(factor, 2 * K + k) * (at(prev, 2 * K + k) + dt * A(2, k, lm));
    for (int k = 0; k < K; ++k) {
        const S2 fe = A(0, k, lm), fn = A(1, k, lm);
        S2 n_z = {(S)0, (S)0}, n_d = {(S)0, (S)0};
        if (l > 0) {
            n_z = S2{-zonal[m] * fn.y, zonal[m] * fn.x} - coupled(0, k);
            n_d = (S2{-zonal[m] * fe.y, zonal[m] * fe.x} + coupled(1, k)) + cl * A(3, k, lm);
        }
        S2 phi = rt_ref * q_star;
        for (int i = k; i < K; ++i) phi = phi + hyd[k * K + i] * t_star[i];  // upper triangular
        rhs[k] = at(prev, K + k) + dt * (n_d + cl * phi);
        const S2 z = at(prev, k);
        filter(k, z + ((S)2 * dt * R(factor, k)) * (n_z - R(rate, k) * z));
    }
    S2 mass = {(S)0, (S)0};
    for (int k = 0; k < K; ++k) {
        S2 s = {(S)0, (S)0};
        for (int i = 0; i < K; ++i) s = s + minv[(l * K + k) * K + i] * rhs[i];
        dbar[k] = s;
        mass = mass + nu[k] * s;
    }
    for (int k = 0; k < K; ++k) {
        S2 conv = {(S)0, (S)0};
        for (int i = 0; i <= k; ++i) conv = conv + tau[k * K + i] * dbar[i];  // lower triangular
        const S2 t = at(prev, 2 * K + k);
        filter(2 * K + k, t + ((S)2 * dt * R(factor, 2 * K + k))
                                  * ((A(2, k, lm) - conv) - R(rate, 2 * K + k) * t));
        filter(K + k, (S)2 * dbar[k] - at(prev, K + k));
    }
    filter(3 * K, q_prev + ((S)2 * dt * R(factor, 3 * K)) * ((n_q - mass) - R(rate, 3 * K) * q_prev));
}
