// min_sum_row_pair.hpp
//
// The row method of min-sum over vector lanes: bp::min_sum_row_pair
// (bp/shared/bp_numerics.hpp, which says why each step is exact) for kernels
// that run a check row in every lane. The ensemble's horizontal kernels over
// many shots, the int16 node lanes and the float lanes of the direct engines
// use it.
//
// For each lane:
//
// 1. First pass over the edges, with q = posterior - c2b: min2 = min(min2,
//    max(|q|, min1)), then min1 = min(min1, |q|) (min_sum_row_fold). The kernel
//    folds the parity itself.
// 2. Once a row of degree 1 or more: form the pair {on_min1, otherwise},
//    transformed and clamped (min_sum_row_pair).
// 3. Second pass: send |q| == min1 ? on_min1 : otherwise, negated where the
//    parity says so (min_sum_row_message).
//
// A lane must get exactly what the scalar helper and finish_signed_message()
// compute; tests/cpp/bp_horizontal_edge_parity.cpp compares them, for int16
// too.
//
// The kernel supplies the lane operations `V`:
//
//     v, mask                 a vector of values, a vector of booleans
//     zero()                  all lanes 0
//     sub(a, b), mul(a, b)    mul is the normalisation; a fixed-point V puts
//                             its own scaling there
//     min(a, b), max(a, b)    (b < a) ? b : a and (a < b) ? b : a, in exactly
//                             this operand order: it makes a NaN magnitude
//                             leave both minima unchanged
//     lt(a, b), eq(a, b)      quiet ordered compares: false on a NaN, and no
//                             FE_INVALID
//     select(m, t, f)         m ? t : f
//     negate_where(m, a)      flips the sign of `a` where m holds
//
// Everything is in an anonymous namespace. The units that include this file are
// compiled for different instruction sets, and the linker would otherwise keep
// one copy of each template for all of them.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_MIN_SUM_ROW_PAIR_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_MIN_SUM_ROW_PAIR_HPP

namespace ldpc {
namespace bp {
namespace lanes {
namespace {

// The row's transform, resolved once per call. `transform` is false only
// when the transform is the identity (offset 0, normalisation 1), which the
// kernels skip; `offset_active` is `offset > 0` (the direct BpSimd order
// passes true unconditionally); `clamp_active` is `clamp > 0`, and
// `lower`/`upper` are then -clamp/+clamp. A disabled clamp is the identity,
// exactly as the scalar helper's +infinity bound is.
template <typename V>
struct MinSumRowTransform {
    typename V::v offset;
    typename V::v normalization;
    typename V::v lower;
    typename V::v upper;
    bool transform;
    bool offset_active;
    bool clamp_active;
};

// {on_min1, otherwise} per lane: see bp::MinSumRowPair.
template <typename V>
struct MinSumRowPairLanes {
    typename V::v on_min1;
    typename V::v otherwise;
};

// Pass 1: fold one edge's sign-cleared magnitude into the row minima.
template <typename V>
inline void min_sum_row_fold(typename V::v& min1,
                             typename V::v& min2,
                             typename V::v magnitude) {
    min2 = V::min(min2, V::max(magnitude, min1));
    min1 = V::min(min1, magnitude);
}

// One half of the pair: offset floored at zero, normalisation, then the
// symmetric clamp (bp::min_sum_row_magnitude).
template <typename V>
inline typename V::v min_sum_row_magnitude(typename V::v magnitude,
                                           const MinSumRowTransform<V>& t) {
    if (t.transform) {
        if (t.offset_active) {
            magnitude = V::sub(magnitude, t.offset);
            magnitude = V::select(V::lt(magnitude, V::zero()), V::zero(),
                                  magnitude);
        }
        magnitude = V::mul(magnitude, t.normalization);
    }
    if (t.clamp_active) {
        magnitude = V::select(V::lt(magnitude, t.lower), t.lower, magnitude);
        magnitude = V::select(V::lt(t.upper, magnitude), t.upper, magnitude);
    }
    return magnitude;
}

// The row's pair; `degree` must be at least one.
template <typename V>
inline MinSumRowPairLanes<V> min_sum_row_pair(typename V::v min1,
                                              typename V::v min2,
                                              int degree,
                                              typename V::v degree_one,
                                              const MinSumRowTransform<V>& t) {
    return {
        min_sum_row_magnitude<V>(degree <= 1 ? degree_one : min2, t),
        min_sum_row_magnitude<V>(min1, t),
    };
}

// The row's pair when each lane is a different row (a node lane): the lanes
// whose row has degree at most one (`degree_one_lanes`) take the stand-in in
// place of min2, per lane. A degree-zero lane forms a pair no edge reads.
template <typename V>
inline MinSumRowPairLanes<V> min_sum_row_pair_by_lane(
    typename V::v min1,
    typename V::v min2,
    typename V::mask degree_one_lanes,
    typename V::v degree_one,
    const MinSumRowTransform<V>& t) {
    return {
        min_sum_row_magnitude<V>(V::select(degree_one_lanes, degree_one, min2),
                                 t),
        min_sum_row_magnitude<V>(min1, t),
    };
}

// Pass 2: the signed message of one edge whose recomputed sign-cleared
// magnitude is `magnitude`.
template <typename V>
inline typename V::v min_sum_row_message(const MinSumRowPairLanes<V>& pair,
                                         typename V::v magnitude,
                                         typename V::v min1,
                                         typename V::mask negative) {
    return V::negate_where(
        negative,
        V::select(V::eq(magnitude, min1), pair.on_min1, pair.otherwise));
}

}  // namespace (per-TU internal linkage; see the note above)
}  // namespace lanes
}  // namespace bp
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_MIN_SUM_ROW_PAIR_HPP
