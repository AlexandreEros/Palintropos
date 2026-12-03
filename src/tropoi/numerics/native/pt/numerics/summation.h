// The canonical ordered summation (tropoi.numerics). No physics.
//
// blocked_pairwise_sum adds n values in blocks of PAIRWISE_BLOCK = 16: within
// a block, an adjacent pairwise tree (v0 + v1, v2 + v3, ..., then pairs of
// pairs; an odd value at the end of a level carries up unchanged); across
// blocks, a running sum from 0.0 in block order. The block is part of the
// arithmetic, not a memory bound: a driver may hold any number of values at
// once, but must add them in this order (a GPU driver may evaluate the tree
// with warp shuffles; see tropoi/physics/native/drivers/radiation_cuda.cu).
//
// This is the order in which CuPy's reductions (CUB) were measured to add a
// block of 16, so the correlated-k quadrature keeps its GPU arithmetic bit
// for bit; it is the order on the CPU too (docs/validation/radiation-native,
// owner decisions A and C). Its error grows as O(log2(16) + n / 16) units in
// the last place, against O(n) for a plain running sum.
#pragma once
#include "../portable.h"

namespace pt {

constexpr int PAIRWISE_BLOCK = 16;

// The adjacent pairwise tree of one block v[0..w), w <= PAIRWISE_BLOCK, in
// place; returns the block's sum. A driver that holds the values of a block
// at once (all interfaces of a column, say) calls this per block and adds
// the results in block order from 0.0, which is blocked_pairwise_sum.
PT_HD real pairwise_tree(real* v, const int w) {
    for (int off = 1; off < w; off *= 2)
        for (int i = 0; i + off < w; i += 2 * off) v[i] = v[i] + v[i + off];
    return v[0];
}

// value(i) returns the i-th addend.
template <class Value>
PT_HD real blocked_pairwise_sum(const int n, Value value) {
    real acc(0.0);
    real v[PAIRWISE_BLOCK];
    for (int start = 0; start < n; start += PAIRWISE_BLOCK) {
        const int w = (n - start) < PAIRWISE_BLOCK ? (n - start) : PAIRWISE_BLOCK;
        for (int i = 0; i < w; ++i) v[i] = value(start + i);
        acc = acc + pairwise_tree(v, w);
    }
    return acc;
}

}  // namespace pt
