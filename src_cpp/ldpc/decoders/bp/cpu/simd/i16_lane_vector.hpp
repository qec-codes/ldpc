// i16_lane_vector.hpp
//
// The int16 vector types and operations of the int16 node lanes in this
// directory and of the ensemble's int16 kernels. A unit gets sixteen AVX2 lanes
// unless it defines LDPC_ENSEMBLE_I16_AVX512_W32 (thirty-two lanes) or
// LDPC_ENSEMBLE_I16_NEON_W8 (eight) before the include.
//
// Every helper must have internal linkage. The same names stand for different
// instruction sets, and the linker must never merge them.
//
// The last block, I16RowLanes, adapts the operations to min_sum_row_pair.hpp. A
// new width is a new file that defines the same names and constants.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_I16_LANE_VECTOR_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_I16_LANE_VECTOR_HPP

#include "min_sum_row_pair.hpp"
#include "node_lane_vocabulary.hpp"
#include "../../shared/bp_fixed_point.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(LDPC_ENSEMBLE_I16_NEON_W8)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

namespace ldpc::ensemble_simd::detail {

#if !defined(LDPC_ENSEMBLE_I16_NEON_W8)
// The eight and the sixteen words at the places p as plain loads, merged in. No gather has lanes of 16 bits, and on Zen 5
// a gather is microcoded and takes longer. The places are read 64 bits at a time, which saves loads.
template <typename Link>
[[nodiscard]] static inline __m128i staged_eight(const std::int16_t* words, const Link* p) noexcept {
    const auto word = [&](std::size_t lane) noexcept -> int {
        constexpr std::size_t kPlaces = sizeof(std::uint64_t) / sizeof(Link);
        std::uint64_t places;
        std::memcpy(&places, p + lane / kPlaces * kPlaces, sizeof(places));
        return words[static_cast<Link>(places >> (lane % kPlaces * 8U * sizeof(Link)))];
    };
    __m128i x = _mm_insert_epi16(_mm_setzero_si128(), word(0), 0);
    x = _mm_insert_epi16(x, word(1), 1);
    x = _mm_insert_epi16(x, word(2), 2);
    x = _mm_insert_epi16(x, word(3), 3);
    x = _mm_insert_epi16(x, word(4), 4);
    x = _mm_insert_epi16(x, word(5), 5);
    x = _mm_insert_epi16(x, word(6), 6);
    return _mm_insert_epi16(x, word(7), 7);
}
template <typename Link>
[[nodiscard]] static inline __m256i staged_sixteen(const std::int16_t* words, const Link* p) noexcept {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(staged_eight(words, p)), staged_eight(words, p + 8), 1);
}
#endif

// The three width constants of the x86 headers are `static constexpr`, not
// `inline constexpr`: this header is compiled into the
// W32 and W16 translation units under different `-m` flags and gives them
// different values. One `inline` name with two definitions is ill-formed, and
// consequence-free here only because every use is a constant expression:
// internal linkage makes each TU's copy its own and removes the question. The
// vector helpers below already follow the same rule.
#if defined(LDPC_ENSEMBLE_I16_AVX512_W32)
#include "i16_lane_vector_avx512.hpp"
#elif defined(LDPC_ENSEMBLE_I16_NEON_W8)
#include "i16_lane_vector_neon.hpp"
#else
#include "i16_lane_vector_avx2.hpp"
#endif

// The row method's lane vocabulary over the helpers above
// (bp/cpu/simd/min_sum_row_pair.hpp), each step the lane form of its scalar
// counterpart in bp_fixed_point.hpp. It serves the int16 cross-shot
// horizontal kernel (a lane per shot) and the int16 node lanes (a lane
// per check row). Every value it sees is a magnitude in [0, mag_max] or a
// quantised option step in the same range, so:
//   * sub never wraps (magnitude - offset >= -mag_max), which is the
//     saturating subtract of message_offset_and_normalization();
//   * mul is that function's Q0.15 normalisation, whose code 0 is the
//     identity state and issues no multiply: the lanes blend the product back
//     to the operand where the code is 0 (a per-row cost, never per edge);
//   * min/max have no unordered case, so their operand order is free;
//   * negate_where is (m ^ s) - s with s all-ones where negative: -m exactly
//     for m in [0, mag_max], the value the saturating 0 - m formed.
// Internal linkage, like every helper above.
namespace {
struct I16RowLanes {
    using v = I16Vector;
    using mask = I16Mask;
    static v zero() { return i16v_zero(); }
    static v sub(v a, v b) { return i16v_sub(a, b); }
    static v mul(v a, v q15) {
        return i16v_blend(i16v_mulhrs(a, q15), a,
                          i16v_cmpeq(q15, i16v_zero()));
    }
    static v min(v a, v b) { return i16v_min(a, b); }
    static v max(v a, v b) { return i16v_max(a, b); }
    static mask lt(v a, v b) { return i16v_cmpgt(b, a); }
    static mask eq(v a, v b) { return i16v_cmpeq(a, b); }
    static v select(mask m, v on_true, v on_false) {
        return i16v_blend(on_false, on_true, m);
    }
    static v negate_where(mask m, v a) {
        const v s = i16v_from_mask(m);
        return i16v_sub(i16v_xor(a, s), s);
    }
};
using RowPairI16 = bp::lanes::MinSumRowPairLanes<I16RowLanes>;
using RowTransformI16 = bp::lanes::MinSumRowTransform<I16RowLanes>;

// The transform of a call's options, taken once a call.
template <typename V, typename Input>
[[nodiscard]] inline bp::lanes::MinSumRowTransform<V> row_transform_of(const Input& input) noexcept {
    return {i16v_set1(input.min_sum_offset),
            i16v_set1(input.fixed_point.normalization_q15),
            i16v_set1(static_cast<std::int16_t>(-input.min_sum_clamp)),
            i16v_set1(input.min_sum_clamp),
            input.min_sum_offset > 0 || input.fixed_point.normalization_q15 != 0,
            input.min_sum_offset > 0,
            input.min_sum_clamp > 0};
}
}  // namespace

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_DECODERS_BP_CPU_SIMD_I16_LANE_VECTOR_HPP
