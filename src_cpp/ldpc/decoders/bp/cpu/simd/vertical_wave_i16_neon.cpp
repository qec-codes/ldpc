// vertical_wave_i16_neon.cpp
//
// The int16 vertical wave (vertical_wave_i16.hpp) with NEON:
// vertical_wave_i16_kernel.inc written out for eight columns a register, over
// the same records, messages and int32 posterior.
//
// - The result must equal the scalar int16 oracle byte for byte.
// - The minima are compared in 16-bit lanes, since a gather is a lane load at
//   any width. Magnitudes, places and counts all fit, and signed compares order
//   them. Only the meta word needs 32 bits: its fields are narrowed after the
//   gather and packed again before the store.
// - vqrdmulh equals the x86 rounding multiply on every pair that arises here.
//   They differ only at -32768 x -32768, and the magnitude is never negative.
// - A negative message is 0 minus the magnitude, saturating, as in the oracle.

#include "vertical_wave_i16_internal.hpp"

#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_NEON)

#include <arm_neon.h>

#include <bit>
#include <cstddef>
#include <cstdint>

namespace ldpc {
namespace bp_simd {

namespace {

constexpr std::size_t kWidth = static_cast<std::size_t>(kVerticalWaveWidthI16);
static_assert(kWidth == 8, "the int16 NEON wave is eight lanes wide");

inline uint16x8_t expand8(std::uint32_t bits) {
    const uint16x8_t select = {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U};
    return vceqq_u16(vandq_u16(vdupq_n_u16(static_cast<std::uint16_t>(bits)),
                               select),
                     select);
}

inline std::uint32_t bits8(uint16x8_t mask) {
    const int16x8_t shifts = {0, 1, 2, 3, 4, 5, 6, 7};
    return vaddvq_u16(vshlq_u16(vshrq_n_u16(mask, 15), shifts));
}

// Eight dwords by index under a lane mask; the fallback fills the rest.
inline void gather8(std::int32_t fallback, std::uint32_t live, const int* idx,
                    const std::int32_t* base, std::int32_t out[8]) {
    for (int lane = 0; lane < 8; ++lane) {
        out[lane] = ((live >> lane) & 1U)
                        ? base[static_cast<std::size_t>(idx[lane])]
                        : fallback;
    }
}

inline void scatter8(std::int32_t* base, std::uint32_t live, const int* idx,
                     const std::int32_t in[8]) {
    for (int lane = 0; lane < 8; ++lane) {
        if ((live >> lane) & 1U) {
            base[static_cast<std::size_t>(idx[lane])] = in[lane];
        }
    }
}

inline int16x8_t narrow_words(const std::int32_t words[8]) {
    return vcombine_s16(vmovn_s32(vld1q_s32(words)),
                        vmovn_s32(vld1q_s32(words + 4)));
}

inline uint16x8_t narrow_field(const std::uint32_t words[8], int shift,
                               std::uint32_t mask) {
    const uint32x4_t lo = vandq_u32(
        vshlq_u32(vld1q_u32(words), vdupq_n_s32(-shift)), vdupq_n_u32(mask));
    const uint32x4_t hi = vandq_u32(
        vshlq_u32(vld1q_u32(words + 4), vdupq_n_s32(-shift)),
        vdupq_n_u32(mask));
    return vcombine_u16(vmovn_u32(lo), vmovn_u32(hi));
}

// A row's strict total order in sixteen-bit lanes: smaller magnitude
// first and, on an exact tie, the later edge first.
inline uint16x8_t key_less(int16x8_t left_abs, int16x8_t left_local,
                           int16x8_t right_abs, int16x8_t right_local) {
    return vorrq_u16(vcltq_s16(left_abs, right_abs),
                     vandq_u16(vceqq_s16(left_abs, right_abs),
                               vcgtq_s16(left_local, right_local)));
}

// (mask ? b : a), the operand order of _mm512_mask_blend_*.
inline int16x8_t blend(uint16x8_t mask, int16x8_t a, int16x8_t b) {
    return vbslq_s16(mask, b, a);
}
inline uint16x8_t andnot(uint16x8_t a, uint16x8_t b) {  // ~a & b
    return vbicq_u16(b, a);
}

}  // namespace

void vertical_wave_round_neon_i16(const VerticalWaveGraphI16& graph,
                                  const VerticalWaveLayout& layout,
                                  VerticalWaveStateI16::Impl& state,
                                  std::int32_t* posterior) {
    const int16x8_t zero_w = vdupq_n_s16(0);
    const int16x8_t magnitude_floor = vdupq_n_s16(
        static_cast<std::int16_t>(-ensemble_simd::kFixedPointMagnitudeMax));
    const int16x8_t offset_w = vdupq_n_s16(graph.min_sum_offset);
    const int16x8_t normalization_w = vdupq_n_s16(graph.normalization_q15);
    const int16x8_t clamp_high_w = vdupq_n_s16(graph.min_sum_clamp);
    const int16x8_t clamp_low_w =
        vdupq_n_s16(static_cast<std::int16_t>(-graph.min_sum_clamp));
    const int16x8_t big_w =
        vdupq_n_s16(static_cast<std::int16_t>(kVerticalWaveI16MagnitudeMax));
    const int16x8_t degree_one_w = vdupq_n_s16(graph.degree_one_magnitude);
    const std::int32_t big_pair = pack_record_i16_pair(
        kVerticalWaveI16MagnitudeMax, kVerticalWaveI16MagnitudeMax);
    const int16x8_t zero_i = vdupq_n_s16(0);
    const int16x8_t one_i = vdupq_n_s16(1);
    const int16x8_t two_i = vdupq_n_s16(2);
    const int16x8_t three_i = vdupq_n_s16(3);
    const bool has_offset = graph.min_sum_offset > 0;
    const bool has_normalization = graph.normalization_q15 != 0;
    const bool has_clamp = graph.min_sum_clamp > 0;

    std::int32_t* const record = state.record.data();
    const std::int32_t* const channel_staged = state.channel_staged.data();
    std::int16_t* const b2c = state.b2c.data();
    std::int16_t* const parked = state.parked.data();
    std::int16_t* const message = state.message.data();
    std::int32_t* const stash_pair = state.stash_pair.data();
    std::int32_t* const stash_min3 = state.stash_min3.data();
    std::int32_t* const stash_meta = state.stash_meta.data();
    std::int16_t* const row_messages = state.row_messages.data();

    const int* const tile_col = layout.tile_col.data();
    const std::uint32_t* const tile_active = layout.tile_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();
    const int* const slot_row = layout.slot_row.data();
    const int* const slot_local = layout.slot_local_plus_one.data();
    const std::uint32_t* const slot_active = layout.slot_active.data();
    const std::uint32_t* const slot_degree_one = layout.slot_degree_one.data();
    const int* const edge_pos = layout.edge_pos.data();

    alignas(16) std::int32_t words[8];
    alignas(16) std::int32_t pair_words[8];
    alignas(16) std::int32_t min3_words[8];
    alignas(16) std::uint32_t meta_words[8];
    alignas(16) int record_index[8];

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const int first_slot = tile_slot_begin[static_cast<std::size_t>(tile)];
        const int last_slot =
            tile_slot_begin[static_cast<std::size_t>(tile) + 1U];
        const std::uint32_t columns_present =
            tile_active[static_cast<std::size_t>(tile)];
        const int* const columns =
            tile_col + static_cast<std::size_t>(tile) * kWidth;

        gather8(0, columns_present, columns, channel_staged, words);
        int16x8_t running = narrow_words(words);

        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::size_t inside =
                static_cast<std::size_t>(slot - first_slot) * kWidth;
            const std::uint32_t active_bits =
                slot_active[static_cast<std::size_t>(slot)];
            const uint16x8_t active = expand8(active_bits);
            const int* const rows =
                slot_row + static_cast<std::size_t>(slot) * kWidth;
            for (int lane = 0; lane < 8; ++lane) {
                record_index[lane] = rows[lane] * kRecordI16Stride;
            }
            const int16x8_t target_local = narrow_words(
                slot_local + static_cast<std::size_t>(slot) * kWidth);

            gather8(big_pair, active_bits, record_index,
                    record + kRecordI16PairWord, pair_words);
            gather8(kVerticalWaveI16MagnitudeMax, active_bits, record_index,
                    record + kRecordI16Min3Word, min3_words);
            gather8(0, active_bits, record_index, record + kRecordI16MetaWord,
                    words);
            for (int lane = 0; lane < 8; ++lane) {
                meta_words[lane] = static_cast<std::uint32_t>(words[lane]);
            }
            // Stashed for the backward scan, as dwords.
            vst1q_s32(stash_pair + inside, vld1q_s32(pair_words));
            vst1q_s32(stash_pair + inside + 4, vld1q_s32(pair_words + 4));
            vst1q_s32(stash_min3 + inside, vld1q_s32(min3_words));
            vst1q_s32(stash_min3 + inside + 4, vld1q_s32(min3_words + 4));
            vst1q_s32(stash_meta + inside, vld1q_s32(words));
            vst1q_s32(stash_meta + inside + 4, vld1q_s32(words + 4));

            // min1 is the pair's low word, min2 its high word.
            const int16x8_t min1 = narrow_words(pair_words);
            const int16x8_t min2 = vreinterpretq_s16_u16(vcombine_u16(
                vshrn_n_u32(vreinterpretq_u32_s32(vld1q_s32(pair_words)), 16),
                vshrn_n_u32(vreinterpretq_u32_s32(vld1q_s32(pair_words + 4)),
                            16)));
            const int16x8_t incoming =
                vld1q_s16(b2c + static_cast<std::size_t>(slot) * kWidth);

            const int16x8_t min1_local = vreinterpretq_s16_u16(
                narrow_field(meta_words, 0, kRecordLocalMask));
            const uint16x8_t is_argmin = vceqq_s16(target_local, min1_local);
            int16x8_t magnitude = blend(is_argmin, min1, min2);
            const uint16x8_t degree_one_lanes =
                expand8(slot_degree_one[static_cast<std::size_t>(slot)]);
            magnitude = blend(vandq_u16(is_argmin, degree_one_lanes),
                              magnitude, degree_one_w);
            if (has_offset) {
                magnitude = vmaxq_s16(vqsubq_s16(magnitude, offset_w), zero_w);
            }
            if (has_normalization) {
                magnitude = vqrdmulhq_s16(magnitude, normalization_w);
            }
            const uint16x8_t row_parity = vcombine_u16(
                vmovn_u32(vtstq_u32(vld1q_u32(meta_words),
                                    vdupq_n_u32(kRecordParityBit))),
                vmovn_u32(vtstq_u32(vld1q_u32(meta_words + 4),
                                    vdupq_n_u32(kRecordParityBit))));
            const uint16x8_t incoming_sign = vcleq_s16(incoming, zero_w);
            const uint16x8_t negative = veorq_u16(row_parity, incoming_sign);
            int16x8_t emitted =
                blend(negative, magnitude, vqsubq_s16(zero_w, magnitude));
            if (has_clamp) {
                emitted = vminq_s16(emitted, clamp_high_w);
                emitted = vmaxq_s16(emitted, clamp_low_w);
            }
            vst1q_s16(message + inside, emitted);
            vst1q_s16(parked + inside, running);
            running = blend(
                active, running,
                vmaxq_s16(vqaddq_s16(running, emitted), magnitude_floor));
        }

        // Publish the full posterior, once per column, widened to the
        // staged dwords.
        vst1q_s32(words, vmovl_s16(vget_low_s16(running)));
        vst1q_s32(words + 4, vmovl_s16(vget_high_s16(running)));
        scatter8(posterior, columns_present, columns, words);

        int16x8_t suffix = zero_w;
        for (int slot = last_slot - 1; slot >= first_slot; --slot) {
            const std::size_t inside =
                static_cast<std::size_t>(slot - first_slot) * kWidth;
            const std::uint32_t active_bits =
                slot_active[static_cast<std::size_t>(slot)];
            const uint16x8_t active = expand8(active_bits);
            std::int16_t* const b2c_slot =
                b2c + static_cast<std::size_t>(slot) * kWidth;

            const int16x8_t guard_value = vld1q_s16(parked + inside);
            const int16x8_t stored =
                vmaxq_s16(vqaddq_s16(guard_value, suffix), magnitude_floor);
            const int16x8_t old_value = vld1q_s16(b2c_slot);
            vst1q_s16(b2c_slot, blend(active, old_value, stored));
            const uint16x8_t changed =
                vandq_u16(active, vmvnq_u16(vceqq_s16(stored, old_value)));

            const int16x8_t slot0_abs = narrow_words(stash_pair + inside);
            const int16x8_t slot1_abs = vreinterpretq_s16_u16(vcombine_u16(
                vshrn_n_u32(vreinterpretq_u32_s32(
                                vld1q_s32(stash_pair + inside)), 16),
                vshrn_n_u32(vreinterpretq_u32_s32(
                                vld1q_s32(stash_pair + inside + 4)), 16)));
            const int16x8_t slot2_abs = narrow_words(stash_min3 + inside);
            for (int lane = 0; lane < 8; ++lane) {
                meta_words[lane] = static_cast<std::uint32_t>(
                    stash_meta[inside + static_cast<std::size_t>(lane)]);
            }
            const int16x8_t slot0_local = vreinterpretq_s16_u16(
                narrow_field(meta_words, 0, kRecordLocalMask));
            const int16x8_t slot1_local = vreinterpretq_s16_u16(
                narrow_field(meta_words, kRecordMin2Shift, kRecordLocalMask));
            const int16x8_t slot2_local = vreinterpretq_s16_u16(
                narrow_field(meta_words, kRecordMin3Shift, kRecordLocalMask));
            const int16x8_t known = vreinterpretq_s16_u16(
                narrow_field(meta_words, kRecordKnownShift, kRecordKnownMask));
            const uint16x8_t old_parity = vcombine_u16(
                vmovn_u32(vtstq_u32(vld1q_u32(meta_words),
                                    vdupq_n_u32(kRecordParityBit))),
                vmovn_u32(vtstq_u32(vld1q_u32(meta_words + 4),
                                    vdupq_n_u32(kRecordParityBit))));
            const int16x8_t target_local = narrow_words(
                slot_local + static_cast<std::size_t>(slot) * kWidth);

            const uint16x8_t sign_before = vcleq_s16(old_value, zero_w);
            const uint16x8_t sign_after = vcleq_s16(stored, zero_w);
            const uint16x8_t new_parity =
                veorq_u16(old_parity, veorq_u16(sign_before, sign_after));
            const int16x8_t abs_new = vabsq_s16(stored);
            const uint16x8_t at_three = vceqq_s16(known, three_i);
            const int16x8_t bound_abs = blend(at_three, slot1_abs, slot2_abs);
            const int16x8_t bound_local =
                blend(at_three, slot1_local, slot2_local);
            const uint16x8_t fits =
                key_less(abs_new, target_local, bound_abs, bound_local);

            const uint16x8_t evict0 = vceqq_s16(target_local, slot0_local);
            const uint16x8_t evict1 =
                andnot(evict0, vceqq_s16(target_local, slot1_local));
            const uint16x8_t evict2 = andnot(
                vorrq_u16(evict0, evict1),
                vandq_u16(at_three, vceqq_s16(target_local, slot2_local)));
            const uint16x8_t evicted =
                vorrq_u16(evict0, vorrq_u16(evict1, evict2));
            const uint16x8_t shift_from_two = vorrq_u16(evict0, evict1);

            const int16x8_t kept0_abs = blend(evict0, slot0_abs, slot1_abs);
            const int16x8_t kept0_local =
                blend(evict0, slot0_local, slot1_local);
            const int16x8_t kept1_abs =
                blend(shift_from_two, slot1_abs, slot2_abs);
            const int16x8_t kept1_local =
                blend(shift_from_two, slot1_local, slot2_local);
            const int16x8_t kept2_abs = blend(evicted, slot2_abs, big_w);
            const int16x8_t kept2_local = blend(evicted, slot2_local, zero_i);
            const int16x8_t kept_length =
                blend(evicted, known, vsubq_s16(known, one_i));

            const uint16x8_t before0 =
                key_less(abs_new, target_local, kept0_abs, kept0_local);
            const uint16x8_t before1 = andnot(
                before0,
                key_less(abs_new, target_local, kept1_abs, kept1_local));
            const uint16x8_t last_place =
                vmvnq_u16(vorrq_u16(before0, before1));

            const int16x8_t fill1_abs = blend(before1, kept1_abs, abs_new);
            const int16x8_t fill1_local =
                blend(before1, kept1_local, target_local);
            const int16x8_t inserted0_abs = blend(before0, kept0_abs, abs_new);
            const int16x8_t inserted0_local =
                blend(before0, kept0_local, target_local);
            const int16x8_t inserted1_abs =
                blend(before0, fill1_abs, kept0_abs);
            const int16x8_t inserted1_local =
                blend(before0, fill1_local, kept0_local);
            const int16x8_t inserted2_abs =
                blend(last_place, kept1_abs, abs_new);
            const int16x8_t inserted2_local =
                blend(last_place, kept1_local, target_local);
            const int16x8_t inserted_length =
                vminq_s16(vaddq_s16(kept_length, one_i), three_i);

            const int16x8_t final0_abs =
                blend(fits, kept0_abs, inserted0_abs);
            const int16x8_t final0_local =
                blend(fits, kept0_local, inserted0_local);
            const int16x8_t final1_abs =
                blend(fits, kept1_abs, inserted1_abs);
            const int16x8_t final1_local =
                blend(fits, kept1_local, inserted1_local);
            const int16x8_t final2_abs =
                blend(fits, kept2_abs, inserted2_abs);
            const int16x8_t final2_local =
                blend(fits, kept2_local, inserted2_local);
            const int16x8_t final_length =
                blend(fits, kept_length, inserted_length);

            const uint16x8_t rescan_mask = vandq_u16(
                changed,
                vorrq_u16(vcltq_s16(known, two_i),
                          andnot(fits, vcltq_s16(final_length, two_i))));

            // Re-pack the meta word in dword lanes: locals and the prefix
            // length widened from their sixteen-bit lanes.
            const uint32x4_t local_mask32 = vdupq_n_u32(kRecordLocalMask);
            const uint32x4_t known_mask32 = vdupq_n_u32(kRecordKnownMask);
            const uint32x4_t parity_bit32 = vdupq_n_u32(kRecordParityBit);
            auto pack_meta = [&](uint16x4_t l0, uint16x4_t l1, uint16x4_t l2,
                                 uint16x4_t len, uint16x4_t parity) {
                uint32x4_t meta = vandq_u32(vmovl_u16(l0), local_mask32);
                meta = vorrq_u32(
                    meta, vshlq_n_u32(vandq_u32(vmovl_u16(l1), local_mask32),
                                      kRecordMin2Shift));
                meta = vorrq_u32(
                    meta, vshlq_n_u32(vandq_u32(vmovl_u16(l2), local_mask32),
                                      kRecordMin3Shift));
                meta = vorrq_u32(
                    meta, vshlq_n_u32(vandq_u32(vmovl_u16(len), known_mask32),
                                      kRecordKnownShift));
                const uint32x4_t parity32 = vmovl_u16(parity);
                return vbslq_u32(vceqq_u32(parity32, vdupq_n_u32(0U)), meta,
                                 vorrq_u32(meta, parity_bit32));
            };
            const uint16x8_t f0l = vreinterpretq_u16_s16(final0_local);
            const uint16x8_t f1l = vreinterpretq_u16_s16(final1_local);
            const uint16x8_t f2l = vreinterpretq_u16_s16(final2_local);
            const uint16x8_t flen = vreinterpretq_u16_s16(final_length);
            vst1q_u32(meta_words,
                      pack_meta(vget_low_u16(f0l), vget_low_u16(f1l),
                                vget_low_u16(f2l), vget_low_u16(flen),
                                vget_low_u16(new_parity)));
            vst1q_u32(meta_words + 4,
                      pack_meta(vget_high_u16(f0l), vget_high_u16(f1l),
                                vget_high_u16(f2l), vget_high_u16(flen),
                                vget_high_u16(new_parity)));
            // The pair word: min1 in the low half, min2 in the high half.
            const uint16x8_t f0a = vreinterpretq_u16_s16(final0_abs);
            const uint16x8_t f1a = vreinterpretq_u16_s16(final1_abs);
            vst1q_s32(pair_words,
                      vreinterpretq_s32_u32(vorrq_u32(
                          vmovl_u16(vget_low_u16(f0a)),
                          vshlq_n_u32(vmovl_u16(vget_low_u16(f1a)),
                                      kRecordI16Min2Shift))));
            vst1q_s32(pair_words + 4,
                      vreinterpretq_s32_u32(vorrq_u32(
                          vmovl_u16(vget_high_u16(f0a)),
                          vshlq_n_u32(vmovl_u16(vget_high_u16(f1a)),
                                      kRecordI16Min2Shift))));
            vst1q_s32(min3_words, vmovl_s16(vget_low_s16(final2_abs)));
            vst1q_s32(min3_words + 4, vmovl_s16(vget_high_s16(final2_abs)));
            for (int lane = 0; lane < 8; ++lane) {
                words[lane] = static_cast<std::int32_t>(meta_words[lane]);
            }

            const int* const rows =
                slot_row + static_cast<std::size_t>(slot) * kWidth;
            for (int lane = 0; lane < 8; ++lane) {
                record_index[lane] = rows[lane] * kRecordI16Stride;
            }
            const std::uint32_t changed_bits = bits8(changed);
            scatter8(record + kRecordI16PairWord, changed_bits, record_index,
                     pair_words);
            scatter8(record + kRecordI16Min3Word, changed_bits, record_index,
                     min3_words);
            scatter8(record + kRecordI16MetaWord, changed_bits, record_index,
                     words);

            std::uint32_t remaining = bits8(rescan_mask);
            while (remaining != 0U) {
                const int lane = std::countr_zero(remaining);
                remaining &= remaining - 1U;
                const int row = rows[static_cast<std::size_t>(lane)];
                const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
                const int degree =
                    graph.csr_ptr[static_cast<std::size_t>(row) + 1U] - start;
                for (int local = 0; local < degree; ++local) {
                    row_messages[static_cast<std::size_t>(local)] =
                        b2c[static_cast<std::size_t>(
                            edge_pos[static_cast<std::size_t>(start +
                                                              local)])];
                }
                const bool parity =
                    (meta_words[static_cast<std::size_t>(lane)] &
                     kRecordParityBit) != 0U;
                refresh_row_record_minima_i16(
                    row_messages, degree, parity,
                    record + static_cast<std::size_t>(row) *
                                 static_cast<std::size_t>(kRecordI16Stride));
            }

            suffix = blend(active, suffix,
                           vmaxq_s16(vqaddq_s16(suffix,
                                                vld1q_s16(message + inside)),
                                     magnitude_floor));
        }
    }
}

}  // namespace bp_simd
}  // namespace ldpc

#endif  // LDPC_HAVE_BP_VERTICAL_WAVE_I16_NEON
