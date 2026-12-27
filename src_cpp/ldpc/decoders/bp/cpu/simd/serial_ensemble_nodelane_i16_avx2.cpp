// serial_ensemble_nodelane_i16_avx2.cpp
//
// The int16 node lane (node_lane_backend.hpp) with AVX2: one iteration of one
// shot of one member, with sixteen check rows of a wave in the lanes. The
// layout, the tiles and the results are those of
// serial_ensemble_nodelane_i16_avx512.cpp. The messages fill one 256-bit
// register of words; the posterior, held as int32, takes two. Held as int16
// (node_lane_iteration_linked_avx2_i16, NodeLaneReads) it takes one.
//
// - The result must equal the scalar int16 oracle
//   (run_horizontal_batch_scalar<int16_t>) byte for byte.
// - On int32 posteriors a lane that is not active stays out of the minima and
//   the parity, and its c2b word is written back unchanged. On int16 posteriors
//   it reads the largest word, which changes no message.
// - The arithmetic is i16_lane_vector.hpp's and is not repeated here.
//
// The terms are explained in serial_ensemble_nodelane_i16_avx512.cpp.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2)

#include "../../shared/bp_fixed_point.hpp"
#include "i16_lane_vector.hpp"

#include <immintrin.h>

#include <cassert>
#include <cstddef>
#include <cstdint>

namespace ldpc::ensemble_simd::detail {

namespace {

// Sixteen lanes: the AVX-512 int16 node lane's width, kept exactly.
constexpr size_t kWidth = kHorizontalVectorWidthAvx512;

// The dword half's vocabulary. The word half is the shared one; only the
// int32-staged posterior needs these, and only because AVX2 has no 512-bit
// integer register to hold sixteen dwords at once.

// The low and high eight lanes of a sixteen-lane mask, as dword masks (the
// form `vpgatherdd` reads: it tests the high bit of each element).
[[nodiscard]] inline __m256i dword_lane_mask_lo(std::uint32_t bits) noexcept {
    const __m256i selector = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i selected = _mm256_and_si256(
        _mm256_set1_epi32(static_cast<int>(bits)), selector);
    return _mm256_cmpeq_epi32(selected, selector);
}

[[nodiscard]] inline __m256i dword_lane_mask_hi(std::uint32_t bits) noexcept {
    return dword_lane_mask_lo(bits >> 8);
}

// vpmovdw, spelled for AVX2. The pack interleaves 128-bit halves, so the
// permute restores lane order; the saturation is unreachable because every
// staged posterior value is inside the int16 range by construction.
[[nodiscard]] inline __m256i narrow_dwords(__m256i lo, __m256i hi) noexcept {
    return _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xD8);
}

}  // namespace

namespace {

// The one body both entry points instantiate; `kInitialRound` decides whether
// `old_c2b` is read or substituted, and nothing else differs. The tiles, the
// slots and the two passes are the AVX-512 sibling's; the row between them is
// the row method (min_sum_row_pair.hpp).
// `kPadded` (node_lane_iteration_padded_avx2_i16): `padded_col` is the layout's
// slot_col with every inactive lane pointed at one spare posterior word past
// the caller's columns, so the gathers need no mask and the scatter and the
// c2b store run whole; an inactive lane's c2b word is then left undefined
// (its caller reads only the active slots).
//
// The row method over I16RowLanes, one lane a check row:
//
// - First pass: min2 = min(min2, max(|q|, min1)), then min1 = min(min1, |q|),
//   with q = posterior - c2b, saturating. An inactive lane folds the sentinel,
//   which moves neither.
// - Then one pair of magnitudes a lane, transformed and clamped
//   (min_sum_row_pair_by_lane): min2, or the degree-one magnitude on a row of
//   one edge, and min1.
// - Second pass: |q| == min1 takes the first of the pair, and the sign is
//   applied as (m ^ s) - s.
//
// Choosing by value is exact: on a tie min2 == min1, and the only edge of a
// degree-one row is its own minimum. The clamp is symmetric, so clamping before
// the sign is the same as after, and a magnitude in [0, mag_max] negates
// exactly.
//
// AVX2 has no scatter. The posterior is written with sixteen scalar stores
// under the mask of active lanes, which do not conflict because the rows of a
// tile share no column.
template <bool kInitialRound, bool kPadded = false>
void node_lane_iteration_body_i16_avx2(const HorizontalBatchInputI16& input,
                                   const NodeLaneLayout& layout,
                                   const uint32_t* tile_syndrome,
                                   std::int32_t* posterior,
                                   std::int16_t* c2b,
                                   std::int16_t* pass_one_posterior,
                                   const int* padded_col = nullptr) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i zero_dword = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi16(1);
    // `max_epi16(v, -mag_max)`: the symmetric repair that makes vpabsw safe.
    const __m256i magnitude_floor =
        _mm256_set1_epi16(static_cast<short>(-kFixedPointMagnitudeMax));
    // The two-minima seed is the ceiling; see message_minimum_sentinel().
    const __m256i sentinel = _mm256_set1_epi16(kFixedPointMagnitudeMax);
    const __m256i degree_one =
        _mm256_set1_epi16(input.fixed_point.degree_one_magnitude);
    const __m256i two_epi32 = _mm256_set1_epi32(2);
    const auto row_transform = row_transform_of<I16RowLanes>(input);

    const int* const slot_col = kPadded ? padded_col : layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();

    // The scatter's landing pad: sixteen dwords, written once per slot and
    // read back by the masked store loop. Stack-resident and reused, so this
    // is not an allocation per slot.
    alignas(32) std::int32_t updated_lanes[kWidth];

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        if (input.cutoff && input.cutoff->load(std::memory_order_relaxed) < input.cutoff_path) return;
        const int first_slot = tile_slot_begin[static_cast<size_t>(tile)];
        const int last_slot = tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first_slot == last_slot) {
            // Every row of this tile has degree zero: the scalar iteration does
            // nothing for such a row either.
            continue;
        }
        const int* const degrees =
            layout.tile_degree.data() + static_cast<size_t>(tile) * kWidth;
        // `degree <= 1`, i.e. `2 > degree`, as a word mask.
        const __m256i degree_one_lanes = narrow_dwords(
            _mm256_cmpgt_epi32(
                two_epi32,
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(degrees))),
            _mm256_cmpgt_epi32(
                two_epi32, _mm256_loadu_si256(
                               reinterpret_cast<const __m256i*>(degrees + 8))));

        __m256i min1 = sentinel;
        __m256i min2 = sentinel;
        __m256i parity = _mm256_setzero_si256();

        // Pass 1: min1/min2/parity along the row's edge slots. No position is
        // kept: pass 2 selects by value.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<size_t>(slot)];
            const __m256i active = i16m_lane(active_bits);
            const int* const columns =
                slot_col + static_cast<size_t>(slot) * kWidth;
            const __m256i gathered = kPadded
                ? narrow_dwords(
                      _mm256_i32gather_epi32(
                          reinterpret_cast<const int*>(posterior),
                          _mm256_loadu_si256(
                              reinterpret_cast<const __m256i*>(columns)), 4),
                      _mm256_i32gather_epi32(
                          reinterpret_cast<const int*>(posterior),
                          _mm256_loadu_si256(
                              reinterpret_cast<const __m256i*>(columns + 8)), 4))
                : narrow_dwords(
                _mm256_mask_i32gather_epi32(
                    zero_dword, reinterpret_cast<const int*>(posterior),
                    _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(columns)),
                    dword_lane_mask_lo(active_bits), 4),
                _mm256_mask_i32gather_epi32(
                    zero_dword, reinterpret_cast<const int*>(posterior),
                    _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(columns + 8)),
                    dword_lane_mask_hi(active_bits), 4));
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            // Round one substitutes zero for the slot;
            // the subtraction itself stays, exactly as at AVX-512.
            const __m256i old_c2b =
                kInitialRound ? zero
                              : _mm256_load_si256(
                                    reinterpret_cast<const __m256i*>(
                                        c2b + static_cast<size_t>(slot) *
                                                  kWidth));
            // message_difference(): saturating subtract, then the symmetric
            // repair that makes abs() safe.
            const __m256i message = _mm256_max_epi16(
                _mm256_subs_epi16(gathered, old_c2b), magnitude_floor);
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(pass_one_posterior + inside),
                gathered);
            // An inactive lane folds the sentinel, which moves neither
            // minimum: max(|m|, 0) is |m|, max(|m|, mag_max) the sentinel.
            bp::lanes::min_sum_row_fold<I16RowLanes>(
                min1, min2,
                _mm256_max_epi16(_mm256_abs_epi16(message),
                                 _mm256_andnot_si256(active, sentinel)));
            // The strict sign test `v <= 0` is `1 > v`; an inactive lane
            // must not flip parity.
            parity = _mm256_xor_si256(
                parity,
                _mm256_and_si256(_mm256_cmpgt_epi16(one, message), active));
        }

        parity = _mm256_xor_si256(
            parity, i16m_lane(tile_syndrome[static_cast<size_t>(tile)]));
        // The row's transformed and clamped pair, once per lane; a lane whose
        // row has degree one takes the stand-in on its one slot.
        const RowPairI16 pair =
            bp::lanes::min_sum_row_pair_by_lane<I16RowLanes>(
                min1, min2, degree_one_lanes, degree_one, row_transform);
        // The negation's range (debug builds): (m ^ s) - s is -m only for m
        // in [0, mag_max]; -32768 would wrap where the scalar 0 - m
        // saturates. Every pair magnitude is in range by construction.
        assert(_mm256_movemask_epi8(_mm256_or_si256(
                   _mm256_cmpgt_epi16(zero, pair.on_min1),
                   _mm256_cmpgt_epi16(zero, pair.otherwise))) == 0);

        // Pass 2: emit each edge's outgoing message and fold it into the
        // posterior, exactly where the scalar iteration does.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<size_t>(slot)];
            const int* const columns =
                slot_col + static_cast<size_t>(slot) * kWidth;
            std::int16_t* const c2b_ptr =
                c2b + static_cast<size_t>(slot) * kWidth;
            // (a padded layout's inactive lanes land on the spare word and keep no c2b word)
            const bool complete = kPadded || active_bits == 0xffffU;
            // The slab is read only where the store below has to preserve
            // something: a complete slot overwrites all sixteen words, and
            // round one is entitled to find the block unwritten.
            const __m256i slab =
                kInitialRound && complete
                    ? zero
                    : _mm256_load_si256(
                          reinterpret_cast<const __m256i*>(c2b_ptr));
            const __m256i old_c2b = kInitialRound ? zero : slab;
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            const __m256i gathered = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(pass_one_posterior + inside));

            // The same difference pass 1 folded, so `|incoming| == min1`
            // finds the minimum's slot (and every slot tied with it, whose
            // pair halves are then equal).
            const __m256i incoming = _mm256_max_epi16(
                _mm256_subs_epi16(gathered, old_c2b), magnitude_floor);
            const __m256i negative =
                _mm256_xor_si256(parity, _mm256_cmpgt_epi16(one, incoming));
            const __m256i new_c2b =
                bp::lanes::min_sum_row_message<I16RowLanes>(
                    pair, _mm256_abs_epi16(incoming), min1, negative);

            // The AVX-512 object's masked word store, spelled as a blend
            // against the slab it just read: an inactive lane's
            // word is preserved, byte for byte.
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(c2b_ptr),
                complete ? new_c2b
                         : i16v_blend(slab, new_c2b, i16m_lane(active_bits)));
            // message_advance(): one wide old-posterior + new - old expression
            // and one final saturation.
            const __m256i updated = i16v_adddelta(gathered, new_c2b, old_c2b);
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(updated_lanes),
                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(updated)));
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(updated_lanes + 8),
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256(updated, 1)));
            // The scatter, as stores. Conflict-free by construction: within a
            // tile the active lanes' columns are pairwise distinct. A padding
            // lane carries column 0, so the mask is needed and the fully
            // active fast path is the only one allowed to skip it.
            if (complete) {
                for (size_t lane = 0; lane < kWidth; ++lane) {
                    posterior[static_cast<size_t>(columns[lane])] =
                        updated_lanes[lane];
                }
            } else {
                for (size_t lane = 0; lane < kWidth; ++lane) {
                    if (((active_bits >> lane) & 1U) != 0U) {
                        posterior[static_cast<size_t>(columns[lane])] =
                            updated_lanes[lane];
                    }
                }
            }
        }
    }
}

struct NodeLanes : I16RowLanes {
    static constexpr std::size_t kLanes = kWidth;
    static v load(const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    static void store(std::int16_t* p, v a) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a); }
    static v min(v a, v b) { return _mm256_min_epu16(a, b); }
    static v max(v a, v b) { return _mm256_max_epu16(a, b); }
    static v lanes_of(std::uint32_t bits) { return i16m_lane(bits); }
    static v signs(v a) { return _mm256_srai_epi16(a, 15); }
    static v signed_by(v a, v s) { return _mm256_sign_epi16(a, _mm256_or_si256(s, _mm256_set1_epi16(1))); }
    // The first value is kept as its difference from the second: two operations take the place of a blend by bytes.
    static v pick(mask m, v change, v f) { return _mm256_xor_si256(f, _mm256_and_si256(change, m)); }
    static void prepare(v& a, v& b) { a = _mm256_xor_si256(a, b); }
};

// The sixteen words of one register of NodeLaneReads: a load, a look-up in the halves of two registers, or the words.
template <std::size_t kClass, typename Link>
[[nodiscard]] inline __m256i planned_words(const std::int16_t* words, const Link*& source,
                                           const std::uint16_t*& index) noexcept {
    const Link* const s = source;
    source += std::size_t{1} << kClass;
    if constexpr (kClass == 0U) return NodeLanes::load(words + s[0]);
    if constexpr (kClass != 1U) return staged_words(words, s);
    const __m256i place = NodeLanes::load(reinterpret_cast<const std::int16_t*>(index));
    index += kWidth;
    const __m256i upper = _mm256_xor_si256(place, _mm256_set1_epi8(-128));
    const auto one = [&](std::size_t i) noexcept {
        const auto half = [&](std::size_t from) noexcept {
            return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(words + s[i] + from)));
        };
        return _mm256_or_si256(_mm256_shuffle_epi8(half(0), place), _mm256_shuffle_epi8(half(kWidth / 2U), upper));
    };
    return _mm256_blendv_epi8(one(0), one(1), _mm256_add_epi8(place, place));
}
#include "node_lane_reads_i16.inc"

}  // namespace

void node_lane_gather_avx2_i16(std::int16_t* to, const std::int16_t* from, const std::uint16_t* at,
                               std::size_t count, const std::int16_t* ceiling) {
    gather_words(to, from, at, count, ceiling);
}

void node_lane_iteration_avx2_i16(const HorizontalBatchInputI16& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome,
                              std::int32_t* posterior,
                              std::int16_t* c2b,
                              std::int16_t* pass_one_posterior) {
    node_lane_iteration_body_i16_avx2<false>(input, layout, tile_syndrome,
                                         posterior, c2b, pass_one_posterior);
}

void node_lane_iteration_initial_avx2_i16(const HorizontalBatchInputI16& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      std::int32_t* posterior,
                                      std::int16_t* c2b,
                                      std::int16_t* pass_one_posterior) {
    node_lane_iteration_body_i16_avx2<true>(input, layout, tile_syndrome,
                                        posterior, c2b, pass_one_posterior);
}

void node_lane_iteration_padded_avx2_i16(const HorizontalBatchInputI16& input,
                                     const NodeLaneLayout& layout,
                                     const int* padded_col,
                                     const uint32_t* tile_syndrome,
                                     std::int32_t* posterior,
                                     std::int16_t* c2b,
                                     std::int16_t* pass_one_posterior,
                                     bool initial_round) {
    if (initial_round)
        node_lane_iteration_body_i16_avx2<true, true>(input, layout, tile_syndrome, posterior, c2b,
                                                  pass_one_posterior, padded_col);
    else
        node_lane_iteration_body_i16_avx2<false, true>(input, layout, tile_syndrome, posterior, c2b,
                                                   pass_one_posterior, padded_col);
}

void node_lane_iteration_linked_avx2_i16(const HorizontalBatchInputI16& input,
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

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2
