// serial_ensemble_nodelane_avx2.cpp
//
// The float32 node lane (node_lane_backend.hpp) with AVX2: one iteration of one
// shot of one member, with sixteen check rows of a wave in the lanes. A tile is
// processed as two halves of eight rows, lanes 0-7 and then 8-15, so that the
// layout, its price and its padding limit are those of the AVX-512 kernel.
// Eight-lane tiles would double the number of slots, and the gathers and stores
// of a slot are what costs time.
//
// - The published bytes must equal those of the scalar iteration; the reasons
//   are above the iteration. This unit is compiled without contraction.
// - A lane that is not active holds column 0, which is a real column. Its
//   posterior and its c2b must never be written.
//
// Terms: c2b is the message from check to bit; m = |posterior - old c2b| of an
// edge; min1 and min2 are the two smallest m of a row; `first` is the magnitude
// sent on every edge but the smallest and `second` the one sent on it; the
// initial round is a shot's first, whose c2b are all +0 and are not loaded.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2)

#include "../../shared/bp_numerics.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ldpc::ensemble_simd::detail {

namespace {

// Sixteen lanes: the AVX-512 f32 node lane's width, kept exactly.
constexpr size_t kWidth = kHorizontalVectorWidthAvx512;
// Eight f32 lanes per ymm half.
constexpr size_t kHalf = 8;
constexpr std::uint32_t kHalfLanes = 0xffU;

// The low eight bits of `bits` as a ymm lane mask (all-ones where set).
[[nodiscard]] inline __m256 lane_mask(std::uint32_t bits) noexcept {
    const __m256i select = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    return _mm256_castsi256_ps(_mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32(static_cast<int>(bits)), select),
        select));
}

// Per-half running state of one tile. Pass one accumulates the two minima
// and the parity; between the passes finish_half adds the two outgoing
// magnitudes a row can emit.
struct HalfState {
    __m256 min1;
    __m256 min2;
    __m256 parity;
    __m256 first;   // emitted on every edge but the argmin
    __m256 second;  // emitted on the argmin edge
};

// The constants every half reads, built once per round.
struct Constants {
    __m256 zero;
    __m256 sign_bit;
    __m256 big;
    __m256 degree_one;
    __m256 offset;
    __m256 normalization;
    __m256 lower_clamp;
    __m256 upper_clamp;
    __m256 bound;
    bool default_transform;
    bool has_offset;
    bool has_clamp;
};

// std::min(left, right) is `(right < left) ? right : left`; MINPS returns its
// second operand on an equal or unordered comparison. std::max likewise.
[[gnu::always_inline]] inline __m256 vmin_std(__m256 left,
                                              __m256 right) noexcept {
    return _mm256_min_ps(right, left);
}
[[gnu::always_inline]] inline __m256 vmax_std(__m256 left,
                                              __m256 right) noexcept {
    return _mm256_max_ps(right, left);
}

[[gnu::always_inline]] inline void begin_half(const Constants& k,
                                              HalfState& s) noexcept {
    s.min1 = k.big;
    s.min2 = k.big;
    s.parity = k.zero;
}

// Pass one of one slot on one half: gather, cache, and fold the message into
// the half's two minima and parity. `bits` holds the half's eight lane bits
// in its low byte. An inactive lane's magnitude is FLT_MAX and its sign is
// masked, so it can neither win a minimum nor flip the parity.
template <bool kInitialRound>
[[gnu::always_inline]] inline void pass_one_half(
    const Constants& k, std::uint32_t bits, const int* columns,
    const float* posterior, const float* c2b, float* pass_one,
    HalfState& s) noexcept {
    const __m256 active = lane_mask(bits);
    const __m256 gathered = _mm256_mask_i32gather_ps(
        k.zero, posterior,
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(columns)), active,
        4);
    // Canonical PCM rows contain no repeated column, so this pass-one value
    // is the exact pass-two input for the slot.
    _mm256_store_ps(pass_one, gathered);
    // Round one substitutes +0.0 for the slot. The
    // compiler may fold the `x - (+0.0)` that is left; under the
    // round-to-nearest mode the library assumes, the folded and unfolded
    // forms publish the same word, as at AVX-512.
    const __m256 old_c2b = kInitialRound ? k.zero : _mm256_load_ps(c2b);
    const __m256 message = _mm256_sub_ps(gathered, old_c2b);
    const __m256 magnitude = _mm256_blendv_ps(
        k.big, _mm256_andnot_ps(k.sign_bit, message), active);
    s.parity = _mm256_xor_ps(
        s.parity,
        _mm256_and_ps(_mm256_cmp_ps(message, k.zero, _CMP_LE_OQ), active));
    s.min2 = vmin_std(s.min2, vmax_std(magnitude, s.min1));
    s.min1 = vmin_std(s.min1, magnitude);
}

// Between the passes, once per tile and half: fold in the syndrome and form
// the two magnitudes a row emits: `first` (min1) on every edge but the
// argmin, `second` on the argmin edge (min2, or the degree-one magnitude on a
// degree-one row). The offset / floor / separate multiply is a lane-wise
// function of the magnitude alone, so applying it here to both candidates and
// selecting per slot in pass two yields exactly the values the scalar
// computes by selecting first and transforming per edge.
[[gnu::always_inline]] inline void finish_half(const Constants& k,
                                               const int* degrees,
                                               std::uint32_t syndrome_bits,
                                               HalfState& s) noexcept {
    s.parity = _mm256_xor_ps(s.parity, lane_mask(syndrome_bits));
    const __m256i degree =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(degrees));
    // `degree <= 1`, the negation of the strict compare.
    const __m256 degree_one_lanes = _mm256_castsi256_ps(_mm256_andnot_si256(
        _mm256_cmpgt_epi32(degree, _mm256_set1_epi32(1)),
        _mm256_set1_epi32(-1)));
    __m256 first = _mm256_min_ps(k.bound, s.min1);
    __m256 second = _mm256_blendv_ps(_mm256_min_ps(k.bound, s.min2), k.degree_one,
                                     degree_one_lanes);
    if (!k.default_transform) {
        if (k.has_offset) {
            first = _mm256_sub_ps(first, k.offset);
            first = _mm256_blendv_ps(
                first, k.zero, _mm256_cmp_ps(first, k.zero, _CMP_LT_OQ));
            second = _mm256_sub_ps(second, k.offset);
            second = _mm256_blendv_ps(
                second, k.zero, _mm256_cmp_ps(second, k.zero, _CMP_LT_OQ));
        }
        // A separate multiply: this TU disables contraction and never emits
        // an FMA.
        first = _mm256_mul_ps(first, k.normalization);
        second = _mm256_mul_ps(second, k.normalization);
    }
    s.first = first;
    s.second = second;
}

// Pass two of one slot on one half: the outgoing message, its store into the
// slab (inactive lanes preserved), and the updated posterior values written
// to `updated` for the caller's lane stores. The argmin edge is the one whose
// magnitude equals min1: pass two recomputes the magnitude from the same two
// operands pass one read, and where several edges tie at min1, min2 == min1,
// so every choice among them emits the same magnitude. A NaN magnitude is
// never min1 (the std-ordered fold ignores it, as the scalar `<=` ladder
// does) and so emits `first`, as the scalar emits min1 for a non-argmin edge.
template <bool kInitialRound>
[[gnu::always_inline]] inline void pass_two_half(
    const Constants& k, std::uint32_t bits, float* c2b, const float* pass_one,
    const HalfState& s, float* updated) noexcept {
    const __m256 old_c2b = kInitialRound ? k.zero : _mm256_load_ps(c2b);
    const __m256 gathered = _mm256_load_ps(pass_one);

    const __m256 incoming = _mm256_sub_ps(gathered, old_c2b);
    const __m256 is_argmin = _mm256_cmp_ps(
        _mm256_andnot_ps(k.sign_bit, incoming), s.min1, _CMP_EQ_OQ);
    const __m256 magnitude = _mm256_blendv_ps(s.first, s.second, is_argmin);
    const __m256 incoming_sign = _mm256_cmp_ps(incoming, k.zero, _CMP_LE_OQ);
    const __m256 negative = _mm256_xor_ps(s.parity, incoming_sign);
    __m256 new_c2b =
        _mm256_xor_ps(magnitude, _mm256_and_ps(negative, k.sign_bit));

    if (k.has_clamp) {
        const __m256 below = _mm256_cmp_ps(new_c2b, k.lower_clamp, _CMP_LT_OQ);
        new_c2b = _mm256_blendv_ps(new_c2b, k.lower_clamp, below);
        const __m256 above = _mm256_cmp_ps(new_c2b, k.upper_clamp, _CMP_GT_OQ);
        new_c2b = _mm256_blendv_ps(new_c2b, k.upper_clamp, above);
    }

    // The opmask store, spelled per half: an inactive lane's c2b word is
    // preserved byte for byte.
    if (bits == kHalfLanes) {
        _mm256_store_ps(c2b, new_c2b);
    } else if (bits != 0U) {
        const __m256 active = lane_mask(bits);
        if constexpr (kInitialRound) {
            _mm256_maskstore_ps(c2b, _mm256_castps_si256(active), new_c2b);
        } else {
            _mm256_store_ps(c2b, _mm256_blendv_ps(old_c2b, new_c2b, active));
        }
    }
    _mm256_store_ps(updated,
                    _mm256_add_ps(gathered, _mm256_sub_ps(new_c2b, old_c2b)));
}

// The one body both entry points below instantiate; `kInitialRound` decides
// whether `old_c2b` is read or substituted, and nothing else differs.
//
// One half of a tile, over all of its slots:
//
// - First pass: min2 = min(min2, max(m, min1)), then min1 = min(min1, m), in
//   the operand order of std::min and std::max (vmin_std). An inactive lane has
//   m = FLT_MAX. The parity collects `message <= 0`.
// - Between: the parity takes the syndrome. `first` is min1 and `second` is
//   min2, or the degree-one magnitude on a row of one edge. Both are clipped at
//   bp::message_bound and transformed once.
// - Second pass: an edge with |m| == min1 (the unclipped one) takes `second`.
//   Then sign, clamp, c2b, and posterior = gathered + (new - old).
//
// Why the bytes are those of the scalar iteration:
//
// - The rows of a tile share no column, so their updates commute exactly and
//   the lane stores do not conflict.
// - min1 and min2 are the two smallest magnitudes in any order. When several
//   edges attain min1, min2 == min1, so the scalar rule (the last such edge
//   wins) and this one send the same magnitude.
// - A NaN magnitude, or one above FLT_MAX, never becomes min1 here or in the
//   scalar code, and both send min1 on such an edge.
// - The transform depends on the magnitude alone, so transforming both
//   candidates before the choice equals choosing first.
// - x - (+0.0) is x for every float, so the initial round reads nothing and
//   still computes the same. It writes every active lane, so the c2b array
//   needs no clearing.
template <bool kInitialRound>
void node_lane_iteration_body_avx2(const HorizontalBatchInputF32& input,
                               const NodeLaneLayout& layout,
                               const uint32_t* tile_syndrome,
                               float* posterior,
                               float* c2b,
                               float* pass_one_posterior) {
    Constants k;
    k.zero = _mm256_setzero_ps();
    k.sign_bit = _mm256_set1_ps(-0.0F);
    k.big = _mm256_set1_ps(std::numeric_limits<float>::max());
    k.degree_one = _mm256_set1_ps(bp::degree_one_min_sum_magnitude<float>());
    k.offset = _mm256_set1_ps(input.min_sum_offset);
    k.normalization = _mm256_set1_ps(input.min_sum_normalization);
    k.lower_clamp = _mm256_set1_ps(-input.min_sum_clamp);
    k.upper_clamp = _mm256_set1_ps(input.min_sum_clamp);
    k.bound = _mm256_set1_ps(bp::message_bound<float>(input.check_count));
    k.default_transform = input.min_sum_offset == 0.0F &&
                          input.min_sum_normalization == 1.0F &&
                          input.min_sum_clamp == 0.0F;
    k.has_offset = input.min_sum_offset > 0.0F;
    k.has_clamp = input.min_sum_clamp > 0.0F;

    const int* const slot_col = layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();

    // The scatter's landing pad: eight floats, written once per slot and half
    // and read back by the lane-store loop. Stack-resident and reused.
    alignas(32) float updated_lanes[kHalf];

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const int first_slot = tile_slot_begin[static_cast<size_t>(tile)];
        const int last_slot = tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first_slot == last_slot) {
            // Every row of this tile has degree zero: the scalar iteration does
            // nothing for such a row either (no edges to read, none to write).
            continue;
        }
        const int* const degrees =
            layout.tile_degree.data() + static_cast<size_t>(tile) * kWidth;
        const std::uint32_t syndrome_bits =
            tile_syndrome[static_cast<size_t>(tile)];
        // Each eight-row half runs both passes before the next half starts:
        // the halves are column-disjoint rows of one tile, so their order is
        // free, and finishing one before the other halves the posterior lines
        // a tile keeps live between its gather and its lane stores.
        for (size_t half = 0; half < kWidth; half += kHalf) {
            HalfState s;
            begin_half(k, s);
            // Pass 1: min1/min2/parity along the rows' edge slots.
            for (int slot = first_slot; slot < last_slot; ++slot) {
                const size_t base = static_cast<size_t>(slot) * kWidth + half;
                pass_one_half<kInitialRound>(
                    k, slot_active[static_cast<size_t>(slot)] >> half,
                    slot_col + base, posterior, c2b + base,
                    pass_one_posterior +
                        static_cast<size_t>(slot - first_slot) * kHalf,
                    s);
            }
            finish_half(k, degrees + half, syndrome_bits >> half, s);
            // Pass 2: emit each edge's outgoing message and fold it into the
            // posterior, exactly where the scalar iteration does.
            for (int slot = first_slot; slot < last_slot; ++slot) {
                const std::uint32_t bits =
                    (slot_active[static_cast<size_t>(slot)] >> half) &
                    kHalfLanes;
                const size_t base = static_cast<size_t>(slot) * kWidth + half;
                pass_two_half<kInitialRound>(
                    k, bits, c2b + base,
                    pass_one_posterior +
                        static_cast<size_t>(slot - first_slot) * kHalf,
                    s, updated_lanes);
                // The scatter, as lane stores. Conflict-free by construction:
                // within a tile the active lanes' columns are pairwise
                // distinct.
                const int* const columns = slot_col + base;
                if (bits == kHalfLanes) {
                    for (size_t lane = 0; lane < kHalf; ++lane) {
                        posterior[static_cast<size_t>(columns[lane])] =
                            updated_lanes[lane];
                    }
                } else {
                    std::uint32_t remaining = bits;
                    while (remaining != 0U) {
                        const auto lane =
                            static_cast<size_t>(__builtin_ctz(remaining));
                        posterior[static_cast<size_t>(columns[lane])] =
                            updated_lanes[lane];
                        remaining &= remaining - 1U;
                    }
                }
            }
        }
    }
}

}  // namespace

void node_lane_iteration_avx2_f32(const HorizontalBatchInputF32& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome,
                              float* posterior,
                              float* c2b,
                              float* pass_one_posterior) {
    node_lane_iteration_body_avx2<false>(input, layout, tile_syndrome, posterior,
                                     c2b, pass_one_posterior);
}

void node_lane_iteration_initial_avx2_f32(const HorizontalBatchInputF32& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      float* posterior,
                                      float* c2b,
                                      float* pass_one_posterior) {
    node_lane_iteration_body_avx2<true>(input, layout, tile_syndrome, posterior,
                                    c2b, pass_one_posterior);
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2
