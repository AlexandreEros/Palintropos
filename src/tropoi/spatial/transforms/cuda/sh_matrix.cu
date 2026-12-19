#include <cupy/complex.cuh>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Orthonormal spherical harmonics on an arbitrary set of points.
//
// Write Y_lm = Q_lm(x) exp(i m lon) with x = sin(lat). For a fixed order m the
// Q_lm, l = m, m+1, ..., are (up to a constant) the polynomials orthonormal
// under the weight (1 - x^2)^m, times (1 - x^2)^(m/2). Like every orthonormal
// family with an even weight they obey the symmetric Jacobi relation
//
//     x Q_lm = c(l+1) Q_(l+1)m + c(l) Q_(l-1)m,
//     c(l)   = sqrt((l^2 - m^2) / (4 l^2 - 1)),
//
// in which c(m) = 0, so one rule climbs every degree from l = m without a
// special case. The sectoral terms follow from int |Y_mm|^2 = 1, i.e.
// Q_mm^2 proportional to (2m+1)!! / (2m)!! (1 - x^2)^m:
//
//     Q_00 = 1 / sqrt(4 pi),
//     Q_mm = -sqrt(1 + 1/(2m)) cos(lat) Q_(m-1)(m-1),
//
// the minus sign being the Condon-Shortley phase. All quantities stay of the
// size of the normalized functions, so no factorial is ever formed.
// See README.md in this directory for the accuracy measurements.

extern "C" __global__
void generate_sph_harm_basis(const double* lat, const double* lon,
                             complex<double>* Y_matrix,
                             int n_points, int l_max) {
    // Y_matrix: row-major (n_points, n_basis), basis index l(l+1)/2 + m,
    // 0 <= m <= l <= l_max. One thread fills one point's row.
    const int point = blockDim.x * blockIdx.x + threadIdx.x;
    if (point >= n_points) return;

    const int n_basis = (l_max + 1) * (l_max + 2) / 2;
    complex<double>* row = Y_matrix + (size_t)point * n_basis;

    double x, coslat;
    sincos(lat[point], &x, &coslat);
    // cos(pi/2) rounds to 6e-17; at a pole every m > 0 function is exactly 0.
    if (fabs(x) == 1.0) coslat = 0.0;

    double sectoral = 1.0 / sqrt(4.0 * M_PI);
    for (int m = 0; m <= l_max; ++m) {
        if (m > 0) sectoral *= -sqrt(1.0 + 0.5 / m) * coslat;

        double sin_m, cos_m;
        sincos(m * lon[point], &sin_m, &cos_m);

        const double m2 = (double)m * m;
        double below = 0.0;       // Q_(l-1)m
        double here = sectoral;   // Q_lm
        double c_here = 0.0;      // c(l)
        for (int l = m; l <= l_max; ++l) {
            row[l * (l + 1) / 2 + m] = complex<double>(here * cos_m, here * sin_m);

            const double next2 = (l + 1.0) * (l + 1.0);
            const double c_next = sqrt((next2 - m2) / (4.0 * next2 - 1.0));
            const double above = (x * here - c_here * below) / c_next;
            below = here;
            here = above;
            c_here = c_next;
        }
    }
}
