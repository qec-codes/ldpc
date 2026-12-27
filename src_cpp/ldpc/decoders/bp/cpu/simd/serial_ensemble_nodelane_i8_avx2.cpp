// serial_ensemble_nodelane_i8_avx2.cpp
//
// The int8 node lane (node_lane_backend.hpp) with AVX2: serial_ensemble_nodelane_i8_avx512.cpp with each tile of
// sixteen check rows processed as two halves of eight.
//
// - The arithmetic follows the scalar int8 iteration in every step: the narrowing, the sign rule `<= 0`, the degree-one
//   magnitude and the sticky saturation of the posterior.
// - Posteriors are written with one store for each active lane.
// - It serves processes that may not run the AVX-512 kernel and whose int8 members iterate with AVX2. The int8 store
//   times both at construction and keeps the faster.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX2)

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace ldpc::ensemble_simd::detail {
namespace {
constexpr std::size_t kWidth = kHorizontalVectorWidthAvx512;

inline __m256i lane_mask(std::uint32_t bits) noexcept {
    const __m256i selectors = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    return _mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(static_cast<int>(bits)), selectors), selectors);
}

// C++ int8 narrowing is low-byte truncation, then sign extension. Saturating
// packing would be a different operation for the transform and negation.
inline __m256i narrow_i8(__m256i value) noexcept {
    return _mm256_srai_epi32(_mm256_slli_epi32(value, 24), 24);
}

inline __m256i scale_i8(__m256i value, __m256i norm, __m256i rounding) noexcept {
    return narrow_i8(_mm256_srai_epi32(
        _mm256_add_epi32(_mm256_mullo_epi32(value, norm), rounding), 15));
}

template <bool Transform, bool Sticky>
void iteration(const NodeLaneI8Round& args) {
    const auto& layout = *args.layout;
    const int post_max = args.post_max == 0 ? args.mag_max : args.post_max;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi32(-1);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i ceiling = _mm256_set1_epi32(args.mag_max);
    const __m256i floor = _mm256_set1_epi32(-args.mag_max);
    const __m256i post_ceiling = _mm256_set1_epi32(post_max);
    const __m256i post_floor = _mm256_set1_epi32(-post_max);
    const __m256i offset = _mm256_set1_epi32(args.offset_q);
    const __m256i norm = _mm256_set1_epi32(args.norm_q15);
    const __m256i rounding = _mm256_set1_epi32(1 << 14);
    const __m256i degree_one_mag = _mm256_set1_epi32(args.degree_one_mag);
    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const auto tile_id = static_cast<std::size_t>(tile);
        const int begin = layout.tile_slot_begin[tile_id];
        const int end = layout.tile_slot_begin[tile_id + 1U];
        if (begin == end) continue;
        // The two halves touch disjoint posterior and message words. Finish
        // each half in order so no numerical reduction crosses a register.
        for (std::size_t half = 0; half < kWidth; half += 8U) {
            const __m256i degrees = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(layout.tile_degree.data() + tile_id * kWidth + half));
            const __m256i degree_one = _mm256_xor_si256(_mm256_cmpgt_epi32(degrees, one), ones);
            __m256i min1 = ceiling, min2 = ceiling, parity = zero;
            for (int slot = begin; slot < end; ++slot) {
                const auto slot_id = static_cast<std::size_t>(slot);
                const auto at = slot_id * kWidth + half;
                const __m256i active = lane_mask(layout.slot_active[slot_id] >> half);
                const __m256i columns = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(layout.slot_col.data() + at));
                const __m256i gathered = _mm256_mask_i32gather_epi32(
                    zero, args.posterior, columns, active, 4);
                const auto inside = static_cast<std::size_t>(slot - begin) * kWidth + half;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(args.pass_one + inside), gathered);
                const __m256i old = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(args.c2b + at)));
                __m256i incoming = _mm256_min_epi32(
                    _mm256_max_epi32(_mm256_sub_epi32(gathered, old), floor), ceiling);
                incoming = _mm256_blendv_epi8(ceiling, incoming, active);
                const __m256i magnitude = _mm256_abs_epi32(incoming);
                min2 = _mm256_min_epi32(min2, _mm256_max_epi32(magnitude, min1));
                min1 = _mm256_min_epi32(min1, magnitude);
                parity = _mm256_xor_si256(parity,
                    _mm256_xor_si256(_mm256_cmpgt_epi32(incoming, zero), ones));
            }
            const __m256i syndrome = lane_mask(args.tile_syndrome[tile_id] >> half);
            parity = _mm256_xor_si256(parity, syndrome);
            __m256i first = _mm256_blendv_epi8(min2, degree_one_mag, degree_one);
            __m256i second = _mm256_blendv_epi8(min1, degree_one_mag, degree_one);
            if constexpr (Transform) {
                first = _mm256_max_epi32(narrow_i8(_mm256_sub_epi32(first, offset)), zero);
                second = _mm256_max_epi32(narrow_i8(_mm256_sub_epi32(second, offset)), zero);
                if (args.norm_q15 != 0) {
                    first = scale_i8(first, norm, rounding);
                    second = scale_i8(second, norm, rounding);
                }
            }
            for (int slot = begin; slot < end; ++slot) {
                const auto slot_id = static_cast<std::size_t>(slot);
                const auto at = slot_id * kWidth + half;
                const std::uint32_t active_bits = (layout.slot_active[slot_id] >> half) & 255U;
                const auto inside = static_cast<std::size_t>(slot - begin) * kWidth + half;
                const __m256i gathered = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(args.pass_one + inside));
                const __m256i old = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(args.c2b + at)));
                const __m256i raw = _mm256_sub_epi32(gathered, old);
                const __m256i incoming = _mm256_min_epi32(_mm256_max_epi32(raw, floor), ceiling);
                const __m256i magnitude = _mm256_abs_epi32(incoming);
                __m256i outgoing = _mm256_blendv_epi8(second, first, _mm256_cmpeq_epi32(magnitude, min1));
                const __m256i nonpositive = _mm256_xor_si256(_mm256_cmpgt_epi32(incoming, zero), ones);
                const __m256i negative = _mm256_or_si256(
                    _mm256_andnot_si256(degree_one, _mm256_xor_si256(parity, nonpositive)),
                    _mm256_and_si256(degree_one, syndrome));
                outgoing = narrow_i8(_mm256_blendv_epi8(outgoing,
                    _mm256_sub_epi32(zero, outgoing), negative));
                const __m256i updated = _mm256_min_epi32(
                    _mm256_max_epi32(_mm256_add_epi32(raw, outgoing), post_floor), post_ceiling);
                std::uint32_t store_bits = active_bits;
                if constexpr (Sticky) {
                    const __m256i movable = _mm256_cmpgt_epi32(post_ceiling, _mm256_abs_epi32(gathered));
                    store_bits &= static_cast<std::uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(movable)));
                }
                alignas(32) std::int32_t messages[8], posteriors[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(messages), outgoing);
                _mm256_store_si256(reinterpret_cast<__m256i*>(posteriors), updated);
                for (std::size_t lane = 0; lane < 8U; ++lane) {
                    const auto bit = 1U << lane;
                    if ((active_bits & bit) != 0U)
                        args.c2b[at + lane] = static_cast<std::int8_t>(messages[lane]);
                    if ((store_bits & bit) != 0U)
                        args.posterior[layout.slot_col[at + lane]] = posteriors[lane];
                }
            }
        }
    }
}
}  // namespace

void node_lane_iteration_avx2_i8(const NodeLaneI8Round& args, bool transform, bool sticky) {
    if (transform) {
        if (sticky) iteration<true, true>(args);
        else iteration<true, false>(args);
    } else if (sticky) {
        iteration<false, true>(args);
    } else {
        iteration<false, false>(args);
    }
}
}  // namespace ldpc::ensemble_simd::detail
#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX2
