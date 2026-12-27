// serial_ensemble_nodelane_i16_neon.cpp
//
// The int16 node lane (node_lane_backend.hpp) with NEON: one iteration of one
// shot of one member, with eight check rows of a wave in the lanes. The layout,
// the tiles and the results are those of
// serial_ensemble_nodelane_i16_avx512.cpp. The messages fill one 128-bit
// register of words; the posterior, held as int32, takes two.
//
// Three versions of the iteration are here:
//
// - node_lane_iteration_neon_i16, for the ensemble, keeps the slot of the
//   smallest message.
// - node_lane_iteration_neon_i16_row, for sector passing, finds it again by
//   value and gives the same result.
// - node_lane_iteration_linked_neon_i16 does the same on int16 posteriors
//   (NodeLaneReads).
//
// NEON has neither gather nor scatter. On int32 posteriors a lane that is not
// active names column 0, a real column of another row: loading it is harmless
// because every fold masks the lane, but the posterior must never be written
// there. Slot numbers stay int32.
//
// The terms are explained in serial_ensemble_nodelane_i16_avx512.cpp.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON)

#define LDPC_ENSEMBLE_I16_NEON_W8 1
#include "../../shared/bp_fixed_point.hpp"
#include "i16_lane_vector.hpp"

#include <arm_neon.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ldpc::ensemble_simd::detail {
namespace {

constexpr size_t kWidth = kHorizontalVectorWidthNeonI16;

[[nodiscard]] inline int32x4_t gather4(const std::int32_t* base,
                                       const int* columns) noexcept {
    int32x4_t g = vdupq_n_s32(0);
    g = vld1q_lane_s32(base + columns[0], g, 0);
    g = vld1q_lane_s32(base + columns[1], g, 1);
    g = vld1q_lane_s32(base + columns[2], g, 2);
    g = vld1q_lane_s32(base + columns[3], g, 3);
    return g;
}

// vpackssdw + vpermq: eight int32 lanes to eight saturated int16 lanes.
[[nodiscard]] inline int16x8_t narrow_dwords(int32x4_t lo,
                                             int32x4_t hi) noexcept {
    return vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
}

[[nodiscard]] inline uint16x8_t narrow_masks(uint32x4_t lo,
                                             uint32x4_t hi) noexcept {
    return vcombine_u16(vmovn_u32(lo), vmovn_u32(hi));
}

// A 16-bit lane mask widened to the int32 lanes it selects (vpmovsxwd of a
// value mask is the value mask).
[[nodiscard]] inline uint32x4_t widen_lo(uint16x8_t mask) noexcept {
    return vreinterpretq_u32_s32(
        vmovl_s16(vget_low_s16(vreinterpretq_s16_u16(mask))));
}
[[nodiscard]] inline uint32x4_t widen_hi(uint16x8_t mask) noexcept {
    return vreinterpretq_u32_s32(
        vmovl_s16(vget_high_s16(vreinterpretq_s16_u16(mask))));
}

template <bool kInitialRound>
void node_lane_iteration_body_i16_neon(const HorizontalBatchInputI16& input,
                                   const NodeLaneLayout& layout,
                                   const uint32_t* tile_syndrome,
                                   std::int32_t* posterior,
                                   std::int16_t* c2b,
                                   std::int16_t* pass_one_posterior) {
    const int16x8_t zero = vdupq_n_s16(0);
    const int16x8_t magnitude_floor =
        vdupq_n_s16(static_cast<short>(-kFixedPointMagnitudeMax));
    const int16x8_t sentinel = vdupq_n_s16(kFixedPointMagnitudeMax);
    const int16x8_t degree_one =
        vdupq_n_s16(input.fixed_point.degree_one_magnitude);
    const int16x8_t offset = vdupq_n_s16(input.min_sum_offset);
    const int16x8_t normalization =
        vdupq_n_s16(input.fixed_point.normalization_q15);
    const int16x8_t clamp_low =
        vdupq_n_s16(static_cast<std::int16_t>(-input.min_sum_clamp));
    const int16x8_t clamp_high = vdupq_n_s16(input.min_sum_clamp);
    const int32x4_t one_epi32 = vdupq_n_s32(1);
    const bool default_transform =
        input.min_sum_offset == 0 &&
        input.fixed_point.normalization_q15 == 0 &&
        input.min_sum_clamp == 0;
    const bool has_offset = input.min_sum_offset > 0;
    const bool has_normalization = input.fixed_point.normalization_q15 != 0;
    const bool has_clamp = input.min_sum_clamp > 0;

    const int* const slot_col = layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        if (input.cutoff && input.cutoff->load(std::memory_order_relaxed) < input.cutoff_path) return;
        const int first_slot = tile_slot_begin[static_cast<size_t>(tile)];
        const int last_slot = tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first_slot == last_slot) {
            continue;
        }
        const int* const degrees =
            layout.tile_degree.data() + static_cast<size_t>(tile) * kWidth;
        const int32x4_t degree_lo = vld1q_s32(degrees);
        const int32x4_t degree_hi = vld1q_s32(degrees + 4);
        const uint16x8_t degree_one_lanes = narrow_masks(
            vmvnq_u32(vcgtq_s32(degree_lo, one_epi32)),
            vmvnq_u32(vcgtq_s32(degree_hi, one_epi32)));

        int16x8_t min1 = sentinel;
        int16x8_t min2 = sentinel;
        int32x4_t min1_slot_lo = vdupq_n_s32(-1);
        int32x4_t min1_slot_hi = vdupq_n_s32(-1);
        uint16x8_t parity = vdupq_n_u16(0);

        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<size_t>(slot)];
            const uint16x8_t active = i16m_lane(active_bits);
            const int* const columns =
                slot_col + static_cast<size_t>(slot) * kWidth;
            // The masked gather's zero fallback, blended in after unmasked
            // lane loads of the tiler's column-0 placeholders.
            const int16x8_t gathered = i16v_blend(
                zero,
                narrow_dwords(gather4(posterior, columns),
                              gather4(posterior, columns + 4)),
                active);
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            vst1q_s16(pass_one_posterior + inside, gathered);
            const int16x8_t old_c2b =
                kInitialRound
                    ? zero
                    : vld1q_s16(c2b + static_cast<size_t>(slot) * kWidth);
            const int16x8_t message =
                vmaxq_s16(vqsubq_s16(gathered, old_c2b), magnitude_floor);
            const int16x8_t magnitude =
                i16v_blend(sentinel, vabsq_s16(message), active);
            // ~(message > 0) & active, ~(magnitude > min) & active.
            const uint16x8_t sign = vbicq_u16(active, vcgtq_s16(message, zero));
            const uint16x8_t take_min1 =
                vbicq_u16(active, vcgtq_s16(magnitude, min1));
            const uint16x8_t take_min2 = vbicq_u16(
                vbicq_u16(active, vcgtq_s16(magnitude, min2)), take_min1);
            const int16x8_t old_min1 = min1;
            min2 = i16v_blend(min2, old_min1, take_min1);
            min2 = i16v_blend(min2, magnitude, take_min2);
            min1 = i16v_blend(min1, magnitude, take_min1);
            const int32x4_t slot_vector = vdupq_n_s32(slot);
            min1_slot_lo =
                vbslq_s32(widen_lo(take_min1), slot_vector, min1_slot_lo);
            min1_slot_hi =
                vbslq_s32(widen_hi(take_min1), slot_vector, min1_slot_hi);
            parity = veorq_u16(parity, sign);
        }
        parity = veorq_u16(
            parity, i16m_lane(tile_syndrome[static_cast<size_t>(tile)]));

        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<size_t>(slot)];
            const uint16x8_t active = i16m_lane(active_bits);
            const int* const columns =
                slot_col + static_cast<size_t>(slot) * kWidth;
            std::int16_t* const c2b_ptr =
                c2b + static_cast<size_t>(slot) * kWidth;
            const bool complete = active_bits == kI16AllLaneBits;
            const int16x8_t slab =
                (kInitialRound && complete) ? zero : vld1q_s16(c2b_ptr);
            const int16x8_t old_c2b = kInitialRound ? zero : slab;
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            const int16x8_t gathered = vld1q_s16(pass_one_posterior + inside);
            const int32x4_t slot_vector = vdupq_n_s32(slot);
            const uint16x8_t is_argmin =
                narrow_masks(vceqq_s32(min1_slot_lo, slot_vector),
                             vceqq_s32(min1_slot_hi, slot_vector));
            int16x8_t magnitude = i16v_blend(min1, min2, is_argmin);
            magnitude = i16v_blend(magnitude, degree_one,
                                   vandq_u16(is_argmin, degree_one_lanes));
            if (!default_transform) {
                if (has_offset) {
                    magnitude =
                        vmaxq_s16(vqsubq_s16(magnitude, offset), zero);
                }
                if (has_normalization) {
                    magnitude = i16v_mulhrs(magnitude, normalization);
                }
            }
            const int16x8_t incoming =
                vmaxq_s16(vqsubq_s16(gathered, old_c2b), magnitude_floor);
            const uint16x8_t incoming_sign = vmvnq_u16(vcgtq_s16(incoming, zero));
            const uint16x8_t negative = veorq_u16(parity, incoming_sign);
            int16x8_t new_c2b =
                i16v_blend(magnitude, vqsubq_s16(zero, magnitude), negative);
            if (has_clamp) {
                new_c2b = vminq_s16(new_c2b, clamp_high);
                new_c2b = vmaxq_s16(new_c2b, clamp_low);
            }
            vst1q_s16(c2b_ptr,
                      complete ? new_c2b : i16v_blend(slab, new_c2b, active));
            const int16x8_t updated = i16v_adddelta(gathered, new_c2b, old_c2b);
            const int32x4_t updated_lo = vmovl_s16(vget_low_s16(updated));
            const int32x4_t updated_hi = vmovl_s16(vget_high_s16(updated));
            if (complete) {
                vst1q_lane_s32(posterior + columns[0], updated_lo, 0);
                vst1q_lane_s32(posterior + columns[1], updated_lo, 1);
                vst1q_lane_s32(posterior + columns[2], updated_lo, 2);
                vst1q_lane_s32(posterior + columns[3], updated_lo, 3);
                vst1q_lane_s32(posterior + columns[4], updated_hi, 0);
                vst1q_lane_s32(posterior + columns[5], updated_hi, 1);
                vst1q_lane_s32(posterior + columns[6], updated_hi, 2);
                vst1q_lane_s32(posterior + columns[7], updated_hi, 3);
            } else {
                if (active_bits & 0x01U) vst1q_lane_s32(posterior + columns[0], updated_lo, 0);
                if (active_bits & 0x02U) vst1q_lane_s32(posterior + columns[1], updated_lo, 1);
                if (active_bits & 0x04U) vst1q_lane_s32(posterior + columns[2], updated_lo, 2);
                if (active_bits & 0x08U) vst1q_lane_s32(posterior + columns[3], updated_lo, 3);
                if (active_bits & 0x10U) vst1q_lane_s32(posterior + columns[4], updated_hi, 0);
                if (active_bits & 0x20U) vst1q_lane_s32(posterior + columns[5], updated_hi, 1);
                if (active_bits & 0x40U) vst1q_lane_s32(posterior + columns[6], updated_hi, 2);
                if (active_bits & 0x80U) vst1q_lane_s32(posterior + columns[7], updated_hi, 3);
            }
        }
    }
}

// The row method at eight lanes: the AVX2 object's row
// (serial_ensemble_nodelane_i16_avx2.cpp) over this file's loads and stores.
// Pass 1 keeps the two minima by value, with no slot; one transformed and
// clamped pair per tile lane follows the syndrome fold; pass 2 recomputes
// |q| from the same saturating difference and takes the min1 half where
// |q| == min1, then the sign by (m ^ s) - s. A tie makes min2 == min1, so
// selecting by value gives every tied slot the magnitude the argmin gives its
// winner; the AVX2 iteration states the rest of the argument, and the parity
// test holds this body to the slot-argmin body above on the same inputs.
template <bool kInitialRound>
void node_lane_iteration_body_i16_neon_row(const HorizontalBatchInputI16& input,
                                       const NodeLaneLayout& layout,
                                       const uint32_t* tile_syndrome,
                                       std::int32_t* posterior,
                                       std::int16_t* c2b,
                                       std::int16_t* pass_one_posterior) {
    const int16x8_t zero = vdupq_n_s16(0);
    const int16x8_t one = vdupq_n_s16(1);
    const int16x8_t sentinel = vdupq_n_s16(kFixedPointMagnitudeMax);
    const int16x8_t degree_one =
        vdupq_n_s16(input.fixed_point.degree_one_magnitude);
    const int32x4_t two_epi32 = vdupq_n_s32(2);
    const RowTransformI16 row_transform = row_transform_of<I16RowLanes>(input);

    const int* const slot_col = layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        if (input.cutoff && input.cutoff->load(std::memory_order_relaxed) < input.cutoff_path) return;
        const int first_slot = tile_slot_begin[static_cast<size_t>(tile)];
        const int last_slot = tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first_slot == last_slot) {
            continue;
        }
        const int* const degrees =
            layout.tile_degree.data() + static_cast<size_t>(tile) * kWidth;
        // `degree <= 1`, i.e. `2 > degree`, as a word mask.
        const uint16x8_t degree_one_lanes =
            narrow_masks(vcgtq_s32(two_epi32, vld1q_s32(degrees)),
                         vcgtq_s32(two_epi32, vld1q_s32(degrees + 4)));

        int16x8_t min1 = sentinel;
        int16x8_t min2 = sentinel;
        uint16x8_t parity = vdupq_n_u16(0);

        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<size_t>(slot)];
            const int* const columns =
                slot_col + static_cast<size_t>(slot) * kWidth;
            const int16x8_t gathered = narrow_dwords(
                gather4(posterior, columns), gather4(posterior, columns + 4));
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            vst1q_s16(pass_one_posterior + inside, gathered);
            const int16x8_t old_c2b =
                kInitialRound
                    ? zero
                    : vld1q_s16(c2b + static_cast<size_t>(slot) * kWidth);
            // A positive sentinel leaves both minima and parity unchanged.
            const int16x8_t incoming = vqsubq_s16(gathered, old_c2b);
            const int16x8_t message = active_bits == kI16AllLaneBits
                ? incoming
                : vbslq_s16(i16m_lane(active_bits), incoming, sentinel);
            // Saturating absolute value maps -32768 to 32767 in both passes.
            // The signed difference already has the required sign.
            bp::lanes::min_sum_row_fold<I16RowLanes>(
                min1, min2, vqabsq_s16(message));
            parity = veorq_u16(parity, vcgtq_s16(one, message));
        }
        parity = veorq_u16(
            parity, i16m_lane(tile_syndrome[static_cast<size_t>(tile)]));
        const RowPairI16 pair =
            bp::lanes::min_sum_row_pair_by_lane<I16RowLanes>(
                min1, min2, degree_one_lanes, degree_one, row_transform);

        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<size_t>(slot)];
            const int* const columns =
                slot_col + static_cast<size_t>(slot) * kWidth;
            std::int16_t* const c2b_ptr =
                c2b + static_cast<size_t>(slot) * kWidth;
            const bool complete = active_bits == kI16AllLaneBits;
            const int16x8_t slab =
                (kInitialRound && complete) ? zero : vld1q_s16(c2b_ptr);
            const int16x8_t old_c2b = kInitialRound ? zero : slab;
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            const int16x8_t gathered = vld1q_s16(pass_one_posterior + inside);
            const int16x8_t incoming = vqsubq_s16(gathered, old_c2b);
            const uint16x8_t negative =
                veorq_u16(parity, vcgtq_s16(one, incoming));
            const int16x8_t new_c2b =
                bp::lanes::min_sum_row_message<I16RowLanes>(
                    pair, vqabsq_s16(incoming), min1, negative);
            // Clamp once at the symmetric word rails in the scatter's lanes.
            const auto sums = i16v_adddelta_sums(gathered, new_c2b, old_c2b);
            const int32x4_t upper = vdupq_n_s32(kFixedPointMagnitudeMax);
            const int32x4_t lower = vdupq_n_s32(-kFixedPointMagnitudeMax);
            const int32x4_t updated_lo = vmaxq_s32(lower, vminq_s32(upper, sums.val[0]));
            const int32x4_t updated_hi = vmaxq_s32(lower, vminq_s32(upper, sums.val[1]));
            if (complete) {
                vst1q_s16(c2b_ptr, new_c2b);
                vst1q_lane_s32(posterior + columns[0], updated_lo, 0);
                vst1q_lane_s32(posterior + columns[1], updated_lo, 1);
                vst1q_lane_s32(posterior + columns[2], updated_lo, 2);
                vst1q_lane_s32(posterior + columns[3], updated_lo, 3);
                vst1q_lane_s32(posterior + columns[4], updated_hi, 0);
                vst1q_lane_s32(posterior + columns[5], updated_hi, 1);
                vst1q_lane_s32(posterior + columns[6], updated_hi, 2);
                vst1q_lane_s32(posterior + columns[7], updated_hi, 3);
            } else {
                // An inactive lane's word is preserved; its column 0 is somebody's real column.
                vst1q_s16(c2b_ptr, i16v_blend(slab, new_c2b, i16m_lane(active_bits)));
                if (active_bits & 0x01U) vst1q_lane_s32(posterior + columns[0], updated_lo, 0);
                if (active_bits & 0x02U) vst1q_lane_s32(posterior + columns[1], updated_lo, 1);
                if (active_bits & 0x04U) vst1q_lane_s32(posterior + columns[2], updated_lo, 2);
                if (active_bits & 0x08U) vst1q_lane_s32(posterior + columns[3], updated_lo, 3);
                if (active_bits & 0x10U) vst1q_lane_s32(posterior + columns[4], updated_hi, 0);
                if (active_bits & 0x20U) vst1q_lane_s32(posterior + columns[5], updated_hi, 1);
                if (active_bits & 0x40U) vst1q_lane_s32(posterior + columns[6], updated_hi, 2);
                if (active_bits & 0x80U) vst1q_lane_s32(posterior + columns[7], updated_hi, 3);
            }
        }
    }
}

struct NodeLanes : I16RowLanes {
    static constexpr std::size_t kLanes = kWidth;
    static v load(const std::int16_t* p) { return vld1q_s16(p); }
    static void store(std::int16_t* p, v a) { vst1q_s16(p, a); }
    static uint16x8_t bits(v a) { return vreinterpretq_u16_s16(a); }
    static v min(v a, v b) { return vreinterpretq_s16_u16(vminq_u16(bits(a), bits(b))); }
    static v max(v a, v b) { return vreinterpretq_s16_u16(vmaxq_u16(bits(a), bits(b))); }
    static v lanes_of(std::uint32_t lanes) { return i16v_from_mask(i16m_lane(lanes)); }
    static v signs(v a) { return vshrq_n_s16(a, 15); }
    static v signed_by(v a, v s) { return negate_where(vcltzq_s16(s), a); }
    static v pick(mask m, v t, v f) { return select(m, t, f); }
    // Without this the compiler moves the negation of both into the loop that sends them, once for each slot.
    static void prepare(v& a, v& b) { __asm__("" : "+w"(a), "+w"(b)); }
};

// words[i] in lane 0. The load scales the position itself, so a word costs one
// operation, where a lane load needs its address computed first and two more.
[[nodiscard]] inline int16x4_t word_at(const std::int16_t* words, std::uint64_t i) noexcept {
    int16x4_t x;
    __asm__("ldr %h0, [%1, %2, lsl #1]" : "=w"(x) : "r"(words), "r"(i),
            "m"(*reinterpret_cast<const std::int16_t(*)[1 << 30]>(words)));
    return x;
}

// The eight words at the linked positions, joined in pairs.
template <typename Link>
[[nodiscard]] inline int16x8_t staged_words(const std::int16_t* words,
                                            const Link* links) noexcept {
    const auto half = [words](const Link* p) noexcept {
        std::uint64_t at[sizeof(Link) / 2];
        std::memcpy(at, p, sizeof(at));
        const auto word = [&](unsigned i) noexcept {
            constexpr unsigned kBits = 8 * sizeof(Link), kEach = 64 / kBits;
            return word_at(words, static_cast<Link>(at[i / kEach] >> (i % kEach * kBits)));
        };
        const int16x4_t a = vzip1_s16(word(0), word(1)), b = vzip1_s16(word(2), word(3));
        return vzip1_s32(vreinterpret_s32_s16(a), vreinterpret_s32_s16(b));
    };
    return vreinterpretq_s16_s32(vcombine_s32(half(links), half(links + 4)));
}

// The eight words of one register of NodeLaneReads: the class of its sources, their first words and the places of its
// bytes, which both move on.
template <std::size_t kClass, typename Link>
[[nodiscard]] inline int16x8_t planned_words(const std::int16_t* words, const Link*& source,
                                             const std::uint16_t*& index) noexcept {
    const Link* const s = source;
    source += std::size_t{1} << kClass;
    if constexpr (kClass == 0U) return NodeLanes::load(words + s[0]);
    if constexpr (kClass == 3U) return staged_words(words, s);
    const auto at = [&](std::size_t i) noexcept { return vreinterpretq_u8_s16(vld1q_s16(words + s[i])); };
    const uint8x16_t place = vreinterpretq_u8_u16(vld1q_u16(index));
    index += kWidth;
    if constexpr (kClass == 1U) return vreinterpretq_s16_u8(vqtbl2q_u8({{at(0), at(1)}}, place));
    else return vreinterpretq_s16_u8(vqtbl4q_u8({{at(0), at(1), at(2), at(3)}}, place));
}
#include "node_lane_reads_i16.inc"

}  // namespace

void node_lane_iteration_linked_neon_i16(const HorizontalBatchInputI16& input,
                                     const NodeLaneLayout& layout,
                                     const uint32_t* tile_syndrome,
                                     std::int16_t* words,
                                     std::int16_t* c2b,
                                     std::int16_t* pass_one,
                                     bool initial_round,
                                     std::int16_t* posterior) {
    run_node_lane_reads(input, layout, tile_syndrome, words, c2b, pass_one, initial_round, posterior);
}

void node_lane_gather_neon_i16(std::int16_t* to, const std::int16_t* from, const std::uint16_t* at,
                               std::size_t count, const std::int16_t* ceiling) {
    gather_words(to, from, at, count, ceiling);
}

void node_lane_iteration_neon_i16_row(const HorizontalBatchInputI16& input,
                                  const NodeLaneLayout& layout,
                                  const uint32_t* tile_syndrome,
                                  std::int32_t* posterior,
                                  std::int16_t* c2b,
                                  std::int16_t* pass_one_posterior) {
    node_lane_iteration_body_i16_neon_row<false>(input, layout, tile_syndrome,
                                             posterior, c2b, pass_one_posterior);
}

void node_lane_iteration_initial_neon_i16_row(const HorizontalBatchInputI16& input,
                                          const NodeLaneLayout& layout,
                                          const uint32_t* tile_syndrome,
                                          std::int32_t* posterior,
                                          std::int16_t* c2b,
                                          std::int16_t* pass_one_posterior) {
    node_lane_iteration_body_i16_neon_row<true>(input, layout, tile_syndrome,
                                            posterior, c2b, pass_one_posterior);
}

void node_lane_iteration_neon_i16(const HorizontalBatchInputI16& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome,
                              std::int32_t* posterior,
                              std::int16_t* c2b,
                              std::int16_t* pass_one_posterior) {
    node_lane_iteration_body_i16_neon<false>(input, layout, tile_syndrome,
                                         posterior, c2b, pass_one_posterior);
}

void node_lane_iteration_initial_neon_i16(const HorizontalBatchInputI16& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      std::int32_t* posterior,
                                      std::int16_t* c2b,
                                      std::int16_t* pass_one_posterior) {
    node_lane_iteration_body_i16_neon<true>(input, layout, tile_syndrome,
                                        posterior, c2b, pass_one_posterior);
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON
