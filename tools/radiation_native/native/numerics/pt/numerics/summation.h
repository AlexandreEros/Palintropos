// Ordered summation (proposed: tropoi/numerics/native/pt/numerics/summation.h).
//
// blocked_pairwise_sum adds n values in blocks of `block`: within a block, an
// adjacent pairwise tree (v0 + v1, v2 + v3, ..., then pairs of pairs; an odd
// value at the end of a level carries up unchanged); across blocks, a running
// sum from 0.0 in block order. This is the order in which the correlated-k
// quadrature has always been summed (Radiation: per chunk of 16 points,
// CuPy sum(axis=-1), measured to be this tree; then acc += chunk_sum), so it
// is the reference arithmetic. Its error is O(log2(block) + n / block) units
// in the last place, against O(n) for a plain running sum. No physics.
#pragma once
#include "pt/portable.h"

namespace pt {

// value(i) returns the i-th addend; block <= MAX_BLOCK.
template <int MAX_BLOCK, class Value>
PT_HD real blocked_pairwise_sum(const int n, const int block, Value value) {
    real acc(0.0);
    real v[MAX_BLOCK];
    for (int start = 0; start < n; start += block) {
        const int w = (n - start) < block ? (n - start) : block;
        for (int i = 0; i < w; ++i) v[i] = value(start + i);
        for (int off = 1; off < w; off *= 2)
            for (int i = 0; i + off < w; i += 2 * off) v[i] = v[i] + v[i + off];
        acc = acc + v[0];
    }
    return acc;
}

}  // namespace pt
