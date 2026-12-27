// serial_ensemble_nodelane_avx512_f64.cpp
//
// The float64 node lane (node_lane_backend.hpp) with AVX-512:
// serial_ensemble_nodelane_avx512.cpp with eight check rows of a wave in one
// register. The tiler is the same, at width 8.
//
// The published bytes must equal those of the scalar float64 iteration, for the
// reasons given in serial_ensemble_nodelane_avx2.cpp. This kernel keeps the
// slot of the smallest magnitude, with the last edge winning a tie, as the
// scalar code does.
//
// The unit is compiled with -mavx512f -mavx512dq only, so it must not use an
// instruction that needs AVX512VL. That is why the slot of the minimum and the
// row degrees are held as eight 64-bit integers.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512)

#include "../../shared/bp_numerics.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ldpc::ensemble_simd::detail {

namespace {

constexpr size_t kWidth = kHorizontalVectorWidthAvx512F64;

// The masked gather/scatter sign diagnostic: same shape as the f32 file's
// (GCC's -O0 inline wrappers forward the __mmask8 to a builtin declared with
// the signed QI type and the diagnostic lands here). Suppressed at the call
// sites only.

template <bool kInitialRound>
void node_lane_iteration_body(const HorizontalBatchInputF64& input,
                          const NodeLaneLayout& layout,
                          const uint32_t* tile_syndrome,
                          double* posterior,
                          double* c2b,
                          double* pass_one_posterior) {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d sign_bit = _mm512_set1_pd(-0.0);
    const __m512d big =
        _mm512_set1_pd(std::numeric_limits<double>::max());
    const __m512d degree_one =
        _mm512_set1_pd(bp::degree_one_min_sum_magnitude<double>());
    const __m512d offset = _mm512_set1_pd(input.min_sum_offset);
    // The row's minima clip here before the messages are formed
    // (bp::message_bound, bp_numerics.hpp).
    const __m512d bound = _mm512_set1_pd(bp::message_bound<double>(input.check_count));
    const __m512d normalization =
        _mm512_set1_pd(input.min_sum_normalization);
    const __m512d lower_clamp = _mm512_set1_pd(-input.min_sum_clamp);
    const __m512d upper_clamp = _mm512_set1_pd(input.min_sum_clamp);
    const __m512i one_epi64 = _mm512_set1_epi64(1);

    const bool default_transform =
        input.min_sum_offset == 0.0 &&
        input.min_sum_normalization == 1.0 &&
        input.min_sum_clamp == 0.0;

    const int* const slot_col = layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const int first_slot = tile_slot_begin[static_cast<size_t>(tile)];
        const int last_slot =
            tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first_slot == last_slot) {
            // Every row of this tile has degree zero: the scalar iteration does
            // nothing for such a row either.
            continue;
        }
        const __m512i degrees = _mm512_cvtepi32_epi64(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                layout.tile_degree.data() +
                static_cast<size_t>(tile) * kWidth)));
        const __mmask8 degree_one_lanes =
            _mm512_cmple_epi64_mask(degrees, one_epi64);
        __m512d min1 = big;
        __m512d min2 = big;
        __m512i min1_slot = _mm512_set1_epi64(-1);
        __mmask8 parity = 0;

        // Pass 1: min1/min2/argmin/parity along the row's edge slots.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const __mmask8 active = static_cast<__mmask8>(
                slot_active[static_cast<size_t>(slot)]);
            const __m256i columns =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    slot_col + static_cast<size_t>(slot) * kWidth));
// The gather/scatter sign diagnostic; see the note above kWidth.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
            const __m512d gathered = _mm512_mask_i32gather_pd(
                zero, active, columns, posterior, 8);
#pragma GCC diagnostic pop
            // Tile-local cache: canonical PCM rows contain no repeated
            // column, making this pass-one value the exact pass-two input.
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            _mm512_store_pd(pass_one_posterior + inside, gathered);
            // Round one substitutes +0.0 for the slot;
            // the subtraction stays (an elided `x - (+0.0)` would be an
            // arithmetic identity only in the default rounding mode).
            const __m512d old_c2b =
                kInitialRound ? zero
                              : _mm512_load_pd(
                                    c2b + static_cast<size_t>(slot) * kWidth);
            const __m512d message = _mm512_sub_pd(gathered, old_c2b);
            // An inactive lane must neither win a minimum nor flip parity.
            const __m512d magnitude = _mm512_mask_blend_pd(
                active, big, _mm512_andnot_pd(sign_bit, message));
            const __mmask8 sign =
                _mm512_cmp_pd_mask(message, zero, _CMP_LE_OQ) & active;

            const __mmask8 take_min1 =
                _mm512_cmp_pd_mask(magnitude, min1, _CMP_LE_OQ) &
                active;
            const __mmask8 take_min2 = _kandn_mask8(
                take_min1,
                _mm512_cmp_pd_mask(magnitude, min2, _CMP_LE_OQ) &
                    active);
            const __m512d old_min1 = min1;
            min2 = _mm512_mask_blend_pd(take_min1, min2, old_min1);
            min2 = _mm512_mask_blend_pd(take_min2, min2, magnitude);
            min1 = _mm512_mask_blend_pd(take_min1, min1, magnitude);
            min1_slot = _mm512_mask_blend_epi64(
                take_min1, min1_slot, _mm512_set1_epi64(slot));
            parity = _kxor_mask8(parity, sign);
        }

        parity = _kxor_mask8(
            parity,
            static_cast<__mmask8>(
                tile_syndrome[static_cast<size_t>(tile)]));
        // Index-recognised argmin: the minima clip in place (MINPD, the
        // bound first, so a NaN passes).
        min1 = _mm512_min_pd(bound, min1);
        min2 = _mm512_min_pd(bound, min2);

        // Pass 2: emit each edge's outgoing message and fold it into the
        // posterior, exactly where the scalar iteration does.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const __mmask8 active = static_cast<__mmask8>(
                slot_active[static_cast<size_t>(slot)]);
            const __m256i columns =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    slot_col + static_cast<size_t>(slot) * kWidth));
            double* const c2b_ptr =
                c2b + static_cast<size_t>(slot) * kWidth;
            const __m512d old_c2b =
                kInitialRound ? zero : _mm512_load_pd(c2b_ptr);
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            const __m512d gathered =
                _mm512_load_pd(pass_one_posterior + inside);

            const __mmask8 is_argmin = _mm512_cmpeq_epi64_mask(
                min1_slot, _mm512_set1_epi64(slot));
            __m512d magnitude =
                _mm512_mask_blend_pd(is_argmin, min1, min2);
            // Per-lane, unlike the cross-shot kernels: lanes are rows and a
            // wave mixes degrees.
            magnitude = _mm512_mask_blend_pd(
                is_argmin & degree_one_lanes, magnitude, degree_one);

            if (!default_transform) {
                if (input.min_sum_offset > 0.0) {
                    magnitude = _mm512_sub_pd(magnitude, offset);
                    const __mmask8 below_zero = _mm512_cmp_pd_mask(
                        magnitude, zero, _CMP_LT_OQ);
                    magnitude = _mm512_mask_blend_pd(
                        below_zero, magnitude, zero);
                }
                // A separate multiply: this TU disables contraction and never
                // emits an FMA.
                magnitude = _mm512_mul_pd(magnitude, normalization);
            }

            const __m512d incoming = _mm512_sub_pd(gathered, old_c2b);
            const __mmask8 incoming_sign =
                _mm512_cmp_pd_mask(incoming, zero, _CMP_LE_OQ);
            const __mmask8 negative =
                _kxor_mask8(parity, incoming_sign);
            __m512d new_c2b = _mm512_mask_xor_pd(
                magnitude, negative, magnitude, sign_bit);

            if (input.min_sum_clamp > 0.0) {
                const __mmask8 below = _mm512_cmp_pd_mask(
                    new_c2b, lower_clamp, _CMP_LT_OQ);
                new_c2b =
                    _mm512_mask_blend_pd(below, new_c2b, lower_clamp);
                const __mmask8 above = _mm512_cmp_pd_mask(
                    new_c2b, upper_clamp, _CMP_GT_OQ);
                new_c2b =
                    _mm512_mask_blend_pd(above, new_c2b, upper_clamp);
            }

            _mm512_mask_store_pd(c2b_ptr, active, new_c2b);
            // Conflict-free by construction: within a tile the active lanes'
            // columns are pairwise distinct (the tiler's own rule).
            const __m512d updated = _mm512_add_pd(
                gathered, _mm512_sub_pd(new_c2b, old_c2b));
// The gather/scatter sign diagnostic; see the note above kWidth.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
            _mm512_mask_i32scatter_pd(
                posterior, active, columns, updated, 8);
#pragma GCC diagnostic pop
        }
    }
}

}  // namespace

void node_lane_iteration_avx512_f64(const HorizontalBatchInputF64& input,
                                const NodeLaneLayout& layout,
                                const uint32_t* tile_syndrome,
                                double* posterior,
                                double* c2b,
                                double* pass_one_posterior) {
    node_lane_iteration_body<false>(input, layout, tile_syndrome, posterior, c2b,
                                pass_one_posterior);
}

void node_lane_iteration_initial_avx512_f64(const HorizontalBatchInputF64& input,
                                        const NodeLaneLayout& layout,
                                        const uint32_t* tile_syndrome,
                                        double* posterior,
                                        double* c2b,
                                        double* pass_one_posterior) {
    node_lane_iteration_body<true>(input, layout, tile_syndrome, posterior, c2b,
                               pass_one_posterior);
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512
