// serial_ensemble_nodelane_i16_avx512.cpp
//
// The int16 node lane (node_lane_backend.hpp) with AVX-512: one iteration of
// one shot of one member, with sixteen check rows of a wave in the lanes, on
// fixed-point messages. The layout and the tiles are those of the float32
// kernel, serial_ensemble_nodelane_avx512.cpp.
//
// - The result must equal the scalar int16 oracle
//   (run_horizontal_batch_scalar<int16_t>) byte for byte. It differs from
//   float32, as any quantised format does.
// - The messages stay int16 and are stored slot by slot, so they need no
//   gather. The posterior is addressed by column and is held as int32, because
//   AVX-512 has no 16-bit gather. Its values always fit an int16.
// - On a layout with NodeLaneReads the posterior is a row of int16 words, and a
//   slot reads whole registers of them through one permutation.
// - The unit needs AVX512BW and AVX512VL, unlike the float32 kernel, and has a
//   CPU check of its own.
//
// Terms: c2b is the message from check to bit, one an edge; min1 and min2 are
// the two smallest magnitudes of a row; mag_max is the largest magnitude,
// 32767, and -32768 is never stored; Q10.5 is the default format, with five
// fraction bits; adds, subs and mulhrs are the saturating add and subtract and
// the rounding multiply (a * b + 2^14) >> 15.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512)

#include "../../shared/bp_fixed_point.hpp"
#include "i16_lane_vector.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace ldpc::ensemble_simd::detail {

namespace {

// The sixteen-word vocabulary with AVX-512 predicates.
struct NodeLanes : I16RowLanes {
    using mask = __mmask16;
    static mask lt(v a, v b) { return _mm256_cmplt_epi16_mask(a, b); }
    static mask eq(v a, v b) { return _mm256_cmpeq_epi16_mask(a, b); }
    static v select(mask m, v t, v f) { return _mm256_mask_blend_epi16(m, f, t); }
    static v negate_where(mask m, v a) { return _mm256_mask_sub_epi16(a, m, zero(), a); }
    static constexpr std::size_t kLanes = kHorizontalVectorWidthAvx512;
    static v load(const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    static void store(std::int16_t* p, v a) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a); }
    static v min(v a, v b) { return _mm256_min_epu16(a, b); }
    static v max(v a, v b) { return _mm256_max_epu16(a, b); }
    static v lanes_of(std::uint32_t bits) { return _mm256_movm_epi16(static_cast<mask>(bits)); }
    static v signs(v a) { return _mm256_srai_epi16(a, 15); }
    static v signed_by(v a, v s) { return _mm256_sign_epi16(a, _mm256_or_si256(s, _mm256_set1_epi16(1))); }
    static v pick(mask m, v t, v f) { return select(m, t, f); }
    static void prepare(v&, v&) {}
};

// The sixteen words at the columns p, by plain loads (i16_lane_vector_avx2.hpp). A padding lane reads the word of
// column 0, which no result uses.
inline __m128i staged_four(const std::int32_t* words, const int* p) noexcept {
    __m128i x = _mm_cvtsi32_si128(words[p[0]]);
    x = _mm_insert_epi32(x, words[p[1]], 1);
    x = _mm_insert_epi32(x, words[p[2]], 2);
    return _mm_insert_epi32(x, words[p[3]], 3);
}
// vpmovdw is exact: every staged value is inside the int16 range.
inline __m256i staged_columns(const std::int32_t* words, const int* p) noexcept {
    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(staged_four(words, p)), staged_four(words, p + 4), 1);
    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(staged_four(words, p + 8)), staged_four(words, p + 12), 1);
    return _mm512_cvtepi32_epi16(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1));
}
// Each step has one counterpart in bp/shared/bp_fixed_point.hpp, which the
// oracle runs:
//
// - message = fp_symmetric(fp_subs(posterior[col], c2b[edge])). This rules out
//   -32768, so |message| is safe.
// - The sign is `value <= 0`.
// - min1 and min2 are the two smallest magnitudes, ties included. Every edge at
//   the minimum takes the transformed min2; on a tie both magnitudes are the
//   same.
// - A row of one edge sends the magnitude of 100 LLR in the configured format,
//   chosen lane by lane.
// - Offset and normalisation are a saturating subtract, a floor at zero and
//   mulhrs. A normalization_q15 of zero means one and issues no multiply.
// - posterior = fp_adddelta(posterior, new_c2b, old_c2b), widened and
//   saturated once.
//
// The rows of a tile share no column, so their updates commute exactly.
//
// `kInitialRound` is a shot's first round: 0 stands for `old_c2b`, which is not
// read, and subtracting 0 never saturates. The round writes every active lane,
// so the driver need not clear the array.
//
// The posterior is read by column and written with sixteen scalar stores.
template <bool kInitialRound>
void node_lane_iteration_body_i16(const HorizontalBatchInputI16& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome,
                              std::int32_t* posterior,
                              std::int16_t* c2b,
                              std::int16_t* pass_one_posterior) {
    constexpr size_t kLogicalWidth = kHorizontalVectorWidthAvx512;
    const __m256i zero = _mm256_setzero_si256();
    // `max_epi16(v, -mag_max)`: the symmetric repair that makes vpabsw safe.
    const __m256i magnitude_floor =
        _mm256_set1_epi16(static_cast<short>(-kFixedPointMagnitudeMax));
    // The two-minima seed is the ceiling; see message_minimum_sentinel().
    const __m256i sentinel = _mm256_set1_epi16(kFixedPointMagnitudeMax);
    const __m256i degree_one = _mm256_set1_epi16(
        input.fixed_point.degree_one_magnitude);
    const __m512i one_epi32 = _mm512_set1_epi32(1);
    const auto transform = row_transform_of<NodeLanes>(input);

    const int* const slot_col = layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();
    // The store loop's landing pad: sixteen dwords per slot, stack-resident.
    alignas(64) std::int32_t updated_lanes[kLogicalWidth];

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        if (input.cutoff && input.cutoff->load(std::memory_order_relaxed) < input.cutoff_path) return;
        const int first_slot = tile_slot_begin[static_cast<size_t>(tile)];
        const int last_slot =
            tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first_slot == last_slot) {
            // Every row of this tile has degree zero: the scalar iteration does
            // nothing for such a row either (no edges to read, none to write).
            continue;
        }
        struct TileState {
            __m256i min1, min2;
            __mmask16 degree_one_lanes, parity;
        };
        TileState state;
        const __m512i degrees = _mm512_loadu_si512(
            layout.tile_degree.data() + static_cast<size_t>(tile) * kLogicalWidth);
        state.degree_one_lanes = _mm512_cmple_epi32_mask(degrees, one_epi32);
        state.min1 = sentinel;
        state.min2 = sentinel;
        state.parity = 0;

        // Pass 1: min1/min2/parity along the row's edge slots.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const size_t slot_base =
                static_cast<size_t>(slot) * kLogicalWidth;
            const __mmask16 active = static_cast<__mmask16>(
                slot_active[static_cast<size_t>(slot)]);
            const __m256i gathered = staged_columns(posterior, slot_col + slot_base);
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kLogicalWidth;
            // Round one substitutes zero for the slot.
            // The subtraction itself stays, exactly as the span stream's
            // `C2bSource::Initial` keeps it: eliding it would drop the
            // symmetric repair that the saturating form below still applies.
            // What is saved is the load, and with it the clearing pass that
            // would have had to write the value being loaded.
            const __m256i old_c2b =
                kInitialRound ? zero
                              : _mm256_load_si256(
                                    reinterpret_cast<const __m256i*>(
                                        c2b + slot_base));
            // message_difference(): saturating subtract, then the symmetric
            // repair that makes abs() safe.
            const __m256i message = _mm256_max_epi16(
                _mm256_subs_epi16(gathered, old_c2b), magnitude_floor);
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(pass_one_posterior + inside),
                gathered);
            // An inactive lane must neither win a minimum nor flip parity.
            const __m256i magnitude = _mm256_mask_blend_epi16(
                active, sentinel, _mm256_abs_epi16(message));
            const __mmask16 sign =
                _mm256_mask_cmp_epi16_mask(active, message, zero, _MM_CMPINT_LE);

            bp::lanes::min_sum_row_fold<NodeLanes>(state.min1, state.min2, magnitude);
            state.parity = _kxor_mask16(state.parity, sign);
        }

        state.parity = _kxor_mask16(
            state.parity,
            static_cast<__mmask16>(
                tile_syndrome[static_cast<size_t>(tile)]));

        const auto pair = bp::lanes::min_sum_row_pair_by_lane<NodeLanes>(
            state.min1, state.min2, state.degree_one_lanes, degree_one, transform);

        // Pass 2: emit each edge's outgoing message and fold it into the
        // posterior, exactly where the scalar iteration does.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const size_t slot_base =
                static_cast<size_t>(slot) * kLogicalWidth;
            const __mmask16 active = static_cast<__mmask16>(
                slot_active[static_cast<size_t>(slot)]);
            std::int16_t* const c2b_ptr =
                c2b + slot_base;
            const __m256i old_c2b =
                kInitialRound ? zero : _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(c2b_ptr));
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kLogicalWidth;
            const __m256i saved =
                _mm256_load_si256(reinterpret_cast<const __m256i*>(
                    pass_one_posterior + inside));

            const __m256i incoming = _mm256_max_epi16(
                _mm256_subs_epi16(saved, old_c2b), magnitude_floor);
            const __mmask16 incoming_sign =
                _mm256_cmp_epi16_mask(incoming, zero, _MM_CMPINT_LE);
            const __mmask16 negative =
                _kxor_mask16(state.parity, incoming_sign);
            const __m256i new_c2b = bp::lanes::min_sum_row_message<NodeLanes>(
                pair, _mm256_abs_epi16(incoming), state.min1, negative);

            // vmovdqu16 with a write mask: word granularity has no aligned
            // masked store form, and the block is aligned either way (the
            // pool is 64-byte aligned and a slot is thirty-two bytes).
            _mm256_mask_storeu_epi16(c2b_ptr, active, new_c2b);
            // message_advance(): one wide old-posterior + new - old
            // expression and one final saturation. `incoming` remains the
            // message-generation input, but cannot be reused here because
            // its saturated subtraction may have discarded cancellation.
            const __m256i updated =
                i16v_adddelta(saved, new_c2b, old_c2b);
            // The scatter, as stores. Conflict-free by construction: within
            // a tile the active lanes' columns are pairwise distinct (the
            // tiler's own rule). A padding lane carries column 0, so the mask
            // is needed and only a fully active slot skips it.
            _mm512_store_si512(updated_lanes, _mm512_cvtepi16_epi32(updated));
            const int* const lane_col = slot_col + slot_base;
            const std::uint32_t active_bits = active;
            if (active_bits == 0xFFFFU) {
                for (size_t lane = 0; lane < kLogicalWidth; ++lane) {
                    posterior[static_cast<size_t>(lane_col[lane])] =
                        updated_lanes[lane];
                }
            } else {
                for (size_t lane = 0; lane < kLogicalWidth; ++lane) {
                    if (((active_bits >> lane) & 1U) != 0U) {
                        posterior[static_cast<size_t>(lane_col[lane])] =
                            updated_lanes[lane];
                    }
                }
            }
        }
    }
}

// The sixteen words of one register of NodeLaneReads: the class of its sources, their first words and its index, which
// both move on.
template <std::size_t kClass, typename Link>
inline __m256i planned_words(const std::int16_t* words, const Link*& source, const std::uint16_t*& index) noexcept {
    const Link* const s = source;
    source += std::size_t{1} << kClass;
    if constexpr (kClass == 0U) return NodeLanes::load(words + s[0]);
    if constexpr (kClass == 4U) return staged_words(words, s);
    const __m256i place = _mm256_load_si256(reinterpret_cast<const __m256i*>(index));
    index += kHorizontalVectorWidthAvx512;
    if constexpr (kClass == 1U) {
        return _mm256_permutex2var_epi16(NodeLanes::load(words + s[0]), place, NodeLanes::load(words + s[1]));
    } else {
        const auto two = [&](std::size_t i) {
            return _mm512_inserti64x4(_mm512_castsi256_si512(NodeLanes::load(words + s[i])), NodeLanes::load(words + s[i + 1U]), 1);
        };
        const __m512i wide = _mm512_castsi256_si512(place);
        const __m256i low = _mm512_castsi512_si256(_mm512_permutex2var_epi16(two(0), wide, two(2)));
        if constexpr (kClass == 2U) return low;
        // Bit six of a place says which four sources hold the word.
        const __m256i high = _mm512_castsi512_si256(_mm512_permutex2var_epi16(two(4), wide, two(6)));
        return _mm256_mask_blend_epi16(_mm256_movepi16_mask(_mm256_slli_epi16(place, 9)), low, high);
    }
}
#include "node_lane_reads_i16.inc"

}  // namespace

void node_lane_gather_avx512_i16(std::int16_t* to, const std::int16_t* from, const std::uint16_t* at,
                                 std::size_t count, const std::int16_t* ceiling) {
    gather_words(to, from, at, count, ceiling);
}

void node_lane_iteration_avx512_i16(const HorizontalBatchInputI16& input,
                                const NodeLaneLayout& layout,
                                const uint32_t* tile_syndrome,
                                std::int32_t* posterior,
                                std::int16_t* c2b,
                                std::int16_t* pass_one_posterior) {
    node_lane_iteration_body_i16<false>(input, layout, tile_syndrome, posterior, c2b, pass_one_posterior);
}

void node_lane_iteration_initial_avx512_i16(const HorizontalBatchInputI16& input,
                                        const NodeLaneLayout& layout,
                                        const uint32_t* tile_syndrome,
                                        std::int32_t* posterior,
                                        std::int16_t* c2b,
                                        std::int16_t* pass_one_posterior) {
    node_lane_iteration_body_i16<true>(input, layout, tile_syndrome, posterior, c2b, pass_one_posterior);
}

void node_lane_iteration_linked_avx512_i16(const HorizontalBatchInputI16& input,
                                           const NodeLaneLayout& layout,
                                           const uint32_t* tile_syndrome,
                                           std::int16_t* words,
                                           std::int16_t* c2b,
                                           std::int16_t* pass_one,
                                           bool initial_round,
                                           std::int16_t* posterior) {
    run_node_lane_reads(input, layout, tile_syndrome, words, c2b, pass_one, initial_round, posterior);
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512
