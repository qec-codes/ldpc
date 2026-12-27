// serial_ensemble_nodelane_avx512.cpp
//
// The float32 node lane (node_lane_backend.hpp) with AVX-512: one iteration of
// one shot of one member, with sixteen check rows of a wave in one register.
//
// - The published bytes must equal those of the scalar iteration. The method
//   and the reasons are those listed in serial_ensemble_nodelane_avx2.cpp, for
//   one register. This unit is compiled without
//   contraction.
// - The kernel relies on build_node_lane_layout: the rows of a tile share no
//   column, so the sixteen posterior stores do not conflict; the rows of a wave
//   are sorted by falling degree, which keeps the masked end of a tile short;
//   and a lane that is not active holds column 0 and is left out through
//   `slot_active`, so it is never loaded or stored.
//
// The terms are explained in serial_ensemble_nodelane_avx2.cpp.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512)

#include "../../shared/bp_numerics.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ldpc::ensemble_simd::detail {

namespace {

constexpr size_t kWidth = kHorizontalVectorWidthAvx512;

// The masked gather sign diagnostic, once.
//
// Under -Wsign-conversion the masked gather below is reported as
// "conversion to 'short int' from '__mmask16'". The conversion is
// not in this file and there is no sign to change: `__mmask16` is a sixteen-bit
// lane mask. In a non-optimising build GCC's own <avx512fintrin.h> defines
// `_mm512_mask_i32gather_ps` as an inline
// function that forwards its `__mmask16` (unsigned short) argument to
// `__builtin_ia32_gathersiv16sf`, and that
// builtin declares the parameter with GCC's signed `HI` type: a plain
// `short`. The diagnostic is raised inside the header and charged to the call
// site here. With -O2 the same header takes its macro path and says nothing,
// so the diagnostic is a property of the build type.
//
// Suppressed at the call site only, so a real sign
// conversion anywhere else in this kernel is still reported.

// The one body both entry points below instantiate; `kInitialRound` decides
// whether `old_c2b` is read or substituted, and nothing else differs.
//
// `kInitialRound` is a shot's first round: +0.0 stands for `old_c2b`, which is
// not read. x - (+0.0) is x for every float, both zeros included, so the round
// computes what it would from a cleared array. It writes every active lane of
// every slot, and no lane reads another, so the driver need not clear the
// array.
//
// Every magnitude has its sign cleared, so min1 and min2 are never -0 and |m|
// == min1 treats both zeros alike.
template <bool kInitialRound>
void node_lane_iteration_body(const HorizontalBatchInputF32& input,
                          const NodeLaneLayout& layout,
                          const uint32_t* tile_syndrome,
                          float* posterior,
                          float* c2b,
                          float* pass_one_posterior) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 sign_bit = _mm512_set1_ps(-0.0F);
    const __m512 big =
        _mm512_set1_ps(std::numeric_limits<float>::max());
    const __m512 degree_one =
        _mm512_set1_ps(bp::degree_one_min_sum_magnitude<float>());
    const __m512 offset = _mm512_set1_ps(input.min_sum_offset);
    // The row's minima clip here before the messages are formed
    // (bp::message_bound, bp_numerics.hpp).
    const __m512 bound = _mm512_set1_ps(bp::message_bound<float>(input.check_count));
    const __m512 normalization =
        _mm512_set1_ps(input.min_sum_normalization);
    const __m512 lower_clamp = _mm512_set1_ps(-input.min_sum_clamp);
    const __m512 upper_clamp = _mm512_set1_ps(input.min_sum_clamp);
    const __m512i one_epi32 = _mm512_set1_epi32(1);

    const bool default_transform =
        input.min_sum_offset == 0.0F &&
        input.min_sum_normalization == 1.0F &&
        input.min_sum_clamp == 0.0F;

    const int* const slot_col = layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();
    alignas(64) float updated_lanes[kWidth];

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const int first_slot = tile_slot_begin[static_cast<size_t>(tile)];
        const int last_slot =
            tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first_slot == last_slot) {
            // Every row of this tile has degree zero: the scalar iteration does
            // nothing for such a row either (no edges to read, none to write).
            continue;
        }
        const __m512i degrees = _mm512_loadu_si512(
            layout.tile_degree.data() +
            static_cast<size_t>(tile) * kWidth);
        const __mmask16 degree_one_lanes =
            _mm512_cmple_epi32_mask(degrees, one_epi32);
        __m512 min1 = big;
        __m512 min2 = big;
        __mmask16 parity = 0;

        // Pass 1: min1/min2/parity along the row's edge slots.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const __mmask16 active = static_cast<__mmask16>(
                slot_active[static_cast<size_t>(slot)]);
            const __m512i columns = _mm512_loadu_si512(
                slot_col + static_cast<size_t>(slot) * kWidth);
// The gather sign diagnostic; see the note below kWidth.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
            const __m512 gathered = _mm512_mask_i32gather_ps(
                zero, active, columns, posterior, 4);
#pragma GCC diagnostic pop
            // `inside` is tile-local, so one persistent max-tile buffer is
            // reused by every tile and never grows on a shot/round path.
            // Canonical PCM rows contain no repeated column, making this
            // pass-one value the exact pass-two input for the slot.
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            _mm512_store_ps(pass_one_posterior + inside, gathered);
            // Round one substitutes +0.0 for the slot. The compiler may
            // fold the `x - (+0.0)` that is left (this
            // TU is not built with -frounding-math); the library assumes
            // round-to-nearest, where `x - (+0.0)` is `x` for every float,
            // signed zero included, so the folded and unfolded forms publish
            // the same word. What is saved is the load, and with it the
            // clearing pass that would have had to write the value being
            // loaded.
            const __m512 old_c2b =
                kInitialRound ? zero
                              : _mm512_load_ps(
                                    c2b + static_cast<size_t>(slot) * kWidth);
            const __m512 message = _mm512_sub_ps(gathered, old_c2b);
            // An inactive lane must neither win a minimum nor flip parity.
            const __m512 magnitude = _mm512_mask_blend_ps(
                active, big, _mm512_andnot_ps(sign_bit, message));
            const __mmask16 sign =
                _mm512_cmp_ps_mask(message, zero, _CMP_LE_OQ) & active;

            // The order-free fold, std::min / std::max operand order: MINPS
            // and MAXPS return their second operand on an equal or unordered
            // compare, so a NaN magnitude never enters either minimum.
            min2 = _mm512_min_ps(_mm512_max_ps(min1, magnitude), min2);
            min1 = _mm512_min_ps(magnitude, min1);
            parity = _kxor_mask16(parity, sign);
        }

        parity = _kxor_mask16(
            parity,
            static_cast<__mmask16>(
                tile_syndrome[static_cast<size_t>(tile)]));
        // The two magnitudes a row emits, formed once per tile: `first` on
        // every edge but the argmin, `second` on the argmin (min2, or the
        // degree-one magnitude per lane, because lanes are rows of different
        // degree). Both clip at the bound first (MINPS, the bound first, so a
        // NaN passes); min1 itself stays raw for the pass-two recognition.
        // The offset / floor / separate multiply is lane-wise in the
        // magnitude alone, so transforming both candidates here equals
        // selecting first and transforming per slot.
        __m512 first = _mm512_min_ps(bound, min1);
        __m512 second = _mm512_mask_blend_ps(
            degree_one_lanes, _mm512_min_ps(bound, min2), degree_one);
        if (!default_transform) {
            if (input.min_sum_offset > 0.0F) {
                first = _mm512_sub_ps(first, offset);
                first = _mm512_mask_blend_ps(
                    _mm512_cmp_ps_mask(first, zero, _CMP_LT_OQ), first, zero);
                second = _mm512_sub_ps(second, offset);
                second = _mm512_mask_blend_ps(
                    _mm512_cmp_ps_mask(second, zero, _CMP_LT_OQ), second,
                    zero);
            }
            // A separate multiply: this TU disables contraction and never
            // emits an FMA.
            first = _mm512_mul_ps(first, normalization);
            second = _mm512_mul_ps(second, normalization);
        }

        // Pass 2: emit each edge's outgoing message and fold it into the
        // posterior, exactly where the scalar iteration does.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const __mmask16 active = static_cast<__mmask16>(
                slot_active[static_cast<size_t>(slot)]);
            float* const c2b_ptr =
                c2b + static_cast<size_t>(slot) * kWidth;
            const __m512 old_c2b =
                kInitialRound ? zero : _mm512_load_ps(c2b_ptr);
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            const __m512 gathered =
                _mm512_load_ps(pass_one_posterior + inside);

            const __m512 incoming = _mm512_sub_ps(gathered, old_c2b);
            // The argmin edge is the one whose magnitude, recomputed from the
            // two operands pass one read, equals the raw min1; ties at min1
            // force min2 == min1, so every choice among them emits the same
            // magnitude.
            const __mmask16 is_argmin = _mm512_cmp_ps_mask(
                _mm512_andnot_ps(sign_bit, incoming), min1, _CMP_EQ_OQ);
            const __m512 magnitude =
                _mm512_mask_blend_ps(is_argmin, first, second);
            const __mmask16 incoming_sign =
                _mm512_cmp_ps_mask(incoming, zero, _CMP_LE_OQ);
            const __mmask16 negative =
                _kxor_mask16(parity, incoming_sign);
            __m512 new_c2b = _mm512_mask_xor_ps(
                magnitude, negative, magnitude, sign_bit);

            if (input.min_sum_clamp > 0.0F) {
                const __mmask16 below = _mm512_cmp_ps_mask(
                    new_c2b, lower_clamp, _CMP_LT_OQ);
                new_c2b =
                    _mm512_mask_blend_ps(below, new_c2b, lower_clamp);
                const __mmask16 above = _mm512_cmp_ps_mask(
                    new_c2b, upper_clamp, _CMP_GT_OQ);
                new_c2b =
                    _mm512_mask_blend_ps(above, new_c2b, upper_clamp);
            }

            _mm512_mask_store_ps(c2b_ptr, active, new_c2b);
            const __m512 updated = _mm512_add_ps(
                gathered, _mm512_sub_ps(new_c2b, old_c2b));
            // The scatter, as stores. Conflict-free by construction: within a
            // tile the active lanes' columns are pairwise distinct (the
            // tiler admits a lane on no other terms). A padding lane carries
            // column 0, so the mask is needed and only a fully active
            // slot skips it.
            _mm512_store_ps(updated_lanes, updated);
            const int* const lane_col =
                slot_col + static_cast<size_t>(slot) * kWidth;
            const std::uint32_t active_bits = active;
            if (active_bits == 0xFFFFU) {
                for (size_t lane = 0; lane < kWidth; ++lane) {
                    posterior[static_cast<size_t>(lane_col[lane])] =
                        updated_lanes[lane];
                }
            } else {
                for (size_t lane = 0; lane < kWidth; ++lane) {
                    if (((active_bits >> lane) & 1U) != 0U) {
                        posterior[static_cast<size_t>(lane_col[lane])] =
                            updated_lanes[lane];
                    }
                }
            }
        }
    }
}

}  // namespace

void node_lane_iteration_avx512_f32(const HorizontalBatchInputF32& input,
                                const NodeLaneLayout& layout,
                                const uint32_t* tile_syndrome,
                                float* posterior,
                                float* c2b,
                                float* pass_one_posterior) {
    node_lane_iteration_body<false>(input, layout, tile_syndrome, posterior, c2b,
                                pass_one_posterior);
}

void node_lane_iteration_initial_avx512_f32(const HorizontalBatchInputF32& input,
                                        const NodeLaneLayout& layout,
                                        const uint32_t* tile_syndrome,
                                        float* posterior,
                                        float* c2b,
                                        float* pass_one_posterior) {
    node_lane_iteration_body<true>(input, layout, tile_syndrome, posterior, c2b,
                               pass_one_posterior);
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512
