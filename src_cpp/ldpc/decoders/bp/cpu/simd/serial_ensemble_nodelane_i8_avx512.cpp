// serial_ensemble_nodelane_i8_avx512.cpp
//
// The int8 node lane (node_lane_backend.hpp) with AVX-512: one iteration of one
// shot of one int8 member, with sixteen check rows of a wave in the lanes. The
// member's other kernel, layered_single_i8_avx512.hpp, puts the edges of one
// row in the lanes and falls back to scalar code on short rows; here a short
// row costs nothing extra. The int8 store times both at construction on the
// caller's matrix and keeps the faster.
//
// - The result must equal that of the member's own iteration,
//   layered_iteration_dense<int8_t> in layered_scalar_impl.inc, byte for byte.
// - The posterior is held as int32, one value a bit, in the store's own array.
//   The messages stay int8 and are stored slot by slot. That array is not the
//   store's `int8_messages_`, which is in edge order, so a member uses one
//   kernel for a whole decode.
// - The posterior stores do not conflict, because the rows of a tile share no
//   column.
//
// Terms: c2b is the message from check to bit; mag_max is the largest
// magnitude, at most 127; post_max is the largest posterior, 0 meaning mag_max;
// `sticky` means that a posterior at its limit stops moving; the default format
// has one fraction bit.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX512)

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace ldpc::ensemble_simd::detail {

namespace {

// The masked gather/scatter sign diagnostic, once. Under -Wsign-conversion
// the masked memory intrinsics below are reported as "conversion to
// 'short int' from '__mmask16'"; the conversion is inside GCC's own
// <avx512fintrin.h> in a non-optimising build and is charged to the call site.
// Suppressed at the call sites only. The float32 and int16
// siblings carry the same note.

// `static_cast<int8_t>` on sixteen dword lanes: vpmovdb truncates to the low
// byte and vpmovsxbd sign-extends it back, which is what the C++ conversion
// does on this target.
inline __m512i i8_narrow_round_trip(__m512i value) {
    return _mm512_cvtepi8_epi32(_mm512_cvtepi32_epi8(value));
}

// scale_mag<int8_t>: `(int8_t)((mag * norm_q15 + 2^14) >> 15)`, with
// norm_q15 == 0 the identity sentinel handled by the caller.
inline __m512i i8_scale_mag(__m512i magnitude, __m512i norm_q15,
                            __m512i rounding) {
    const __m512i product = _mm512_mullo_epi32(magnitude, norm_q15);
    return i8_narrow_round_trip(
        _mm512_srai_epi32(_mm512_add_epi32(product, rounding), 15));
}

// One member's round: every tile, both passes. `kTransform` and `kSticky` are
// the direct family's own two compile-time arms.
// One tile has one 16-dword gather stream in each pass.
//
// Each lane is a whole row and follows the scalar row step by step:
//
// - message = clamp(posterior[col] - c2b[slot], -mag_max, mag_max), and the
//   sign is `message <= 0`. Every value fits an int32, so each clamp is exact.
// - m2 = min(m2, max(av, m1)), then m1 = min(m1, av): the two smallest
//   magnitudes with multiplicity, seeded at mag_max.
// - An inactive lane is given the message +mag_max. That moves neither minimum,
//   and since `<= 0` is false it adds nothing to the parity.
// - c1 = m2 and c2 = m1 are transformed, and an edge with av == m1 takes c1, so
//   tied edges send the same.
// - A row of one edge sends the quantised bound of 100 LLR with the syndrome's
//   sign. It is blended in lane by lane, for a wave mixes degrees.
// - posterior = clamp(posterior + new_c2b - old_c2b, -post_max, post_max).
//   Under STICKY a posterior already at the limit keeps its value; the test
//   comes before the update, and c2b is written either way.
//
// The transform cannot leave the int8 range: normalization_q15() is at most
// 32767, below one, so scale_mag never raises a magnitude. The negation still
// narrows to int8 before both readers, as static_cast<int8_t>(-g) does.
template <bool kTransform, bool kSticky>
void node_lane_iteration_body_i8(const NodeLaneI8Round& args) {
    constexpr size_t kLogicalWidth = kHorizontalVectorWidthAvx512;
    const NodeLaneLayout& layout = *args.layout;
    const int magnitude_max = args.mag_max;
    const int posterior_max =
        args.post_max == 0 ? magnitude_max : args.post_max;

    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i ceiling = _mm512_set1_epi32(magnitude_max);
    const __m512i floor_value = _mm512_set1_epi32(-magnitude_max);
    const __m512i posterior_ceiling = _mm512_set1_epi32(posterior_max);
    const __m512i posterior_floor = _mm512_set1_epi32(-posterior_max);
    const __m512i offset = _mm512_set1_epi32(args.offset_q);
    const __m512i normalization = _mm512_set1_epi32(args.norm_q15);
    const __m512i rounding = _mm512_set1_epi32(1 << 14);
    const __m512i degree_one_magnitude =
        _mm512_set1_epi32(args.degree_one_mag);
    const bool has_normalization = args.norm_q15 != 0;

    const int* const slot_col = layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const int first_slot = tile_slot_begin[static_cast<size_t>(tile)];
        const int last_slot = tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first_slot == last_slot) {
            // Every row of this tile has degree zero: the scalar iteration does
            // nothing for such a row either.
            continue;
        }
        struct TileState {
            __m512i min1, min2, first, second;
            __mmask16 degree_one_lanes, parity, syndrome;
        };
        TileState state;
        const __m512i degrees = _mm512_loadu_si512(
            layout.tile_degree.data() + static_cast<size_t>(tile) * kLogicalWidth);
        state.degree_one_lanes = _mm512_cmple_epi32_mask(degrees, one);
        state.min1 = ceiling;
        state.min2 = ceiling;
        state.parity = 0;

        // Pass 1: the two minima with multiplicity, and the row parity, along
        // each lane's edge slots.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const size_t slot_base =
                static_cast<size_t>(slot) * kLogicalWidth;
            const __mmask16 active = static_cast<__mmask16>(
                slot_active[static_cast<size_t>(slot)]);
            const __m512i columns = _mm512_loadu_si512(
                slot_col + slot_base);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
            const __m512i gathered = _mm512_mask_i32gather_epi32(
                zero, active, columns, args.posterior, 4);
#pragma GCC diagnostic pop
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kLogicalWidth;
            // The gathered posterior is cached for pass two; nothing writes it
            // in between, because a tile's lanes are column-disjoint and a row
            // names each column once.
            _mm512_storeu_si512(
                reinterpret_cast<__m512i*>(args.pass_one + inside), gathered);
            const __m512i old_c2b = _mm512_cvtepi8_epi32(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(
                    args.c2b + slot_base)));
            __m512i message =
                _mm512_sub_epi32(gathered, old_c2b);
            message = _mm512_min_epi32(
                _mm512_max_epi32(message, floor_value), ceiling);
            // An inactive lane carries +mag_max: neutral for both accumulators
            // and for the parity.
            message = _mm512_mask_blend_epi32(active, ceiling, message);
            const __m512i magnitude = _mm512_abs_epi32(message);
            state.min2 = _mm512_min_epi32(state.min2,
                                    _mm512_max_epi32(magnitude, state.min1));
            state.min1 = _mm512_min_epi32(state.min1, magnitude);
            state.parity = _kxor_mask16(
                state.parity, _mm512_cmple_epi32_mask(message, zero));
        }

        state.syndrome = static_cast<__mmask16>(
            args.tile_syndrome[static_cast<size_t>(tile)]);
        state.parity = _kxor_mask16(state.parity, state.syndrome);

        // The two exclude-self magnitudes, per lane, once per tile. Both are
        // at most mag_max, so the reference's narrowing cast is the identity
        // here and only the transform below needs the round trip.
        state.first = state.min2;
        state.second = state.min1;
        // A degree-one row emits the quantised 100-LLR bound instead, and the
        // value-select then cannot distinguish the two.
        state.first = _mm512_mask_blend_epi32(
            state.degree_one_lanes, state.first, degree_one_magnitude);
        state.second = _mm512_mask_blend_epi32(
            state.degree_one_lanes, state.second, degree_one_magnitude);
        if constexpr (kTransform) {
            state.first = _mm512_max_epi32(
                i8_narrow_round_trip(_mm512_sub_epi32(state.first, offset)), zero);
            state.second = _mm512_max_epi32(
                i8_narrow_round_trip(_mm512_sub_epi32(state.second, offset)), zero);
            if (has_normalization) {
                state.first = i8_scale_mag(state.first, normalization, rounding);
                state.second = i8_scale_mag(state.second, normalization, rounding);
            }
        }

        // Pass 2: emit each edge's outgoing message and fold it into the
        // posterior, exactly where the scalar iteration does.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const size_t slot_base =
                static_cast<size_t>(slot) * kLogicalWidth;
            const __mmask16 active = static_cast<__mmask16>(
                slot_active[static_cast<size_t>(slot)]);
            const __m512i columns = _mm512_loadu_si512(
                slot_col + slot_base);
            std::int8_t* const c2b_ptr =
                args.c2b + slot_base;
            const __m512i old_c2b = _mm512_cvtepi8_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(c2b_ptr)));
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kLogicalWidth;
            const __m512i gathered = _mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(args.pass_one + inside));

            const __m512i raw = _mm512_sub_epi32(gathered, old_c2b);
            __m512i incoming = _mm512_min_epi32(
                _mm512_max_epi32(raw, floor_value), ceiling);
            const __m512i magnitude = _mm512_abs_epi32(incoming);
            // Value-select, exactly as the reference: under a tie min2 == min1
            // so every tied edge emits the same magnitude.
            __m512i outgoing = _mm512_mask_blend_epi32(
                _mm512_cmpeq_epi32_mask(magnitude, state.min1), state.second, state.first);
            // `parity != (incoming <= 0)` per lane, except on a degree-one
            // lane, where the reference takes the sign from the syndrome
            // alone.
            const __mmask16 nonpositive =
                _mm512_cmple_epi32_mask(incoming, zero);
            const __mmask16 negative = static_cast<__mmask16>(
                (_kxor_mask16(state.parity, nonpositive) &
                 static_cast<__mmask16>(~state.degree_one_lanes)) |
                (state.syndrome & state.degree_one_lanes));
            // The negation narrows to int8 as the reference's
            // `g = static_cast<int8_t>(-g)` does. The message and the posterior
            // update both read the narrowed value, so it is narrowed once,
            // here.
            outgoing = i8_narrow_round_trip(
                _mm512_mask_sub_epi32(outgoing, negative, zero, outgoing));
            _mm_mask_storeu_epi8(c2b_ptr, active,
                                 _mm512_cvtepi32_epi8(outgoing));

            __m512i updated = _mm512_add_epi32(raw, outgoing);
            updated = _mm512_min_epi32(
                _mm512_max_epi32(updated, posterior_floor),
                posterior_ceiling);
            __mmask16 store = active;
            if constexpr (kSticky) {
                // Frozen on the current posterior, tested before the update.
                const __mmask16 frozen = _mm512_cmpge_epi32_mask(
                    _mm512_abs_epi32(gathered), posterior_ceiling);
                store = static_cast<__mmask16>(active & ~frozen);
            }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
            _mm512_mask_i32scatter_epi32(args.posterior, store, columns,
                                         updated, 4);
#pragma GCC diagnostic pop
        }
    }
}

}  // namespace

void node_lane_iteration_avx512_i8(const NodeLaneI8Round& args, bool transform,
                               bool sticky) {
    if (transform) {
        if (sticky) {
            node_lane_iteration_body_i8<true, true>(args);
        } else {
            node_lane_iteration_body_i8<true, false>(args);
        }
    } else if (sticky) {
        node_lane_iteration_body_i8<false, true>(args);
    } else {
        node_lane_iteration_body_i8<false, false>(args);
    }
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX512
