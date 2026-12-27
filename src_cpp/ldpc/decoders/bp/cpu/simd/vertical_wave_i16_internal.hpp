// vertical_wave_i16_internal.hpp
//
// The record of a check row for the int16 vertical wave
// (vertical_wave_i16.hpp), the scalar code that builds and rescans one, and the
// state of a member. Private to vertical_wave_i16.cpp and the kernels.
//
// A record is three int32 words:
//
//     record[row * 3 + 0]   bits  0..15  min1
//                           bits 16..31  min2
//     record[row * 3 + 1]   min3
//     record[row * 3 + 2]   the meta word:
//                           bits  0..8   place of min1 in the row, plus 1
//                           bits  9..17  place of min2, plus 1
//                           bits 18..26  place of min3, plus 1
//                           bits 27..28  how many of them can be trusted
//                           bit  29      sign parity
//
// The meta word and pack_record_meta are those of vertical_wave_internal.hpp. A
// magnitude is at most 32767, so two fit a word without loss.
//
// An empty slot holds the magnitude 32767, which a real edge can also have. It
// still loses every comparison: ties go to the later edge, and the place of an
// empty slot is 0 while a real one is at least 1. Read whether a slot is filled
// from the count, never from its magnitude.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_I16_INTERNAL_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_I16_INTERNAL_HPP

#include "vertical_wave_i16.hpp"
#include "vertical_wave_internal.hpp"

#include "../../shared/bp_fixed_point.hpp"

#include <cstddef>
#include <cstdint>

namespace ldpc {
namespace bp_simd {

// The int16 format's magnitude ceiling, which is also this object's empty-slot
// sentinel. One definition, the ensemble's.
inline constexpr std::int32_t kVerticalWaveI16MagnitudeMax =
    static_cast<std::int32_t>(ensemble_simd::kFixedPointMagnitudeMax);

// The three-dword record's geometry, named once. `kRecordI16Stride` is the
// only number an addressing site may use. The layout publishes rows and
// nothing scaled, so this object scales the row it is handed and no
// addressing site can pick up the other precision's stride by accident.
inline constexpr int kRecordI16Stride = 3;
inline constexpr int kRecordI16PairWord = 0;
inline constexpr int kRecordI16Min3Word = 1;
inline constexpr int kRecordI16MetaWord = 2;
inline constexpr std::uint32_t kRecordI16MagnitudeMask = 0xFFFFU;
inline constexpr int kRecordI16Min2Shift = 16;

// min1 and min2 into one dword. Both are in [0, 32767] by the argument in the
// banner, so the mask is a statement of the field width and never a truncation.
static inline std::int32_t pack_record_i16_pair(
    std::int32_t min1_abs, std::int32_t min2_abs) noexcept {
    return static_cast<std::int32_t>(
        (static_cast<std::uint32_t>(min1_abs) & kRecordI16MagnitudeMask) |
        ((static_cast<std::uint32_t>(min2_abs) & kRecordI16MagnitudeMask)
         << kRecordI16Min2Shift));
}

// Only the round reads the magnitudes back, in vector registers, where the two
// fields are an AND and a logical shift.

// The minima half of a row fold: the three smallest |message| in CSR order
// under the `<=` ladder, so the latest equal magnitude wins, over row-local
// indices. Writes the three magnitudes and returns the packed locals +
// `known`, without the sign parity: the caller owns that bit, because the
// two callers own it differently.
static inline std::uint32_t fold_row_minima_i16(
    const std::int16_t* row_messages, int degree,
    std::int32_t* record_out) noexcept {
    std::int32_t min1 = kVerticalWaveI16MagnitudeMax;
    std::int32_t min2 = min1;
    std::int32_t min3 = min1;
    int local1 = 0;
    int local2 = 0;
    int local3 = 0;
    for (int local = 0; local < degree; ++local) {
        const std::int16_t value =
            row_messages[static_cast<std::size_t>(local)];
        // ensemble_simd::message_magnitude<int16_t>. Safe, and the reason it
        // is safe is the symmetric repair every stored value has been through:
        // -32768 is never a payload, so negation cannot overflow.
        const std::int32_t magnitude =
            value < 0 ? -static_cast<std::int32_t>(value)
                      : static_cast<std::int32_t>(value);
        if (magnitude <= min1) {
            min3 = min2;
            local3 = local2;
            min2 = min1;
            local2 = local1;
            min1 = magnitude;
            local1 = local + 1;
        } else if (magnitude <= min2) {
            min3 = min2;
            local3 = local2;
            min2 = magnitude;
            local2 = local + 1;
        } else if (magnitude <= min3) {
            min3 = magnitude;
            local3 = local + 1;
        }
    }
    const int known =
        (local1 == 0) ? 0 : ((local2 == 0) ? 1 : ((local3 == 0) ? 2 : 3));
    record_out[kRecordI16PairWord] = pack_record_i16_pair(min1, min2);
    record_out[kRecordI16Min3Word] = min3;
    return pack_record_meta(local1, local2, local3, known, /*parity=*/false);
}

// The builder: minima and the sign parity, the latter an XOR fold of
// `negative_sign(message)` over the row's edges seeded with `syndrome_bit`.
// Used at shot start.
//
// `negative_sign(v)` is `v <= 0`, so a channel with a zero or a negative
// quantised prior needs the fold; it runs on every channel.
static inline void build_row_record_i16(const std::int16_t* row_messages,
                                        int degree, bool syndrome_bit,
                                        std::int32_t* record_out) noexcept {
    const std::uint32_t minima =
        fold_row_minima_i16(row_messages, degree, record_out);
    bool parity = syndrome_bit;
    for (int local = 0; local < degree; ++local) {
        // bp::negative_sign at int16: the strict `v <= 0` rule.
        parity ^= (row_messages[static_cast<std::size_t>(local)] <= 0);
    }
    record_out[kRecordI16MetaWord] = static_cast<std::int32_t>(
        parity ? (minima | kRecordParityBit) : minima);
}

// The rescan: minima and `known` only. The parity is left alone:
// the incremental update keeps it exact in O(1) before it ever asks for a
// rescan, so re-folding it would spend a comparison per edge to arrive at the
// identical bit. `parity` is the bit the caller already computed for this row.
static inline void refresh_row_record_minima_i16(
    const std::int16_t* row_messages, int degree, bool parity,
    std::int32_t* record_out) noexcept {
    const std::uint32_t minima =
        fold_row_minima_i16(row_messages, degree, record_out);
    record_out[kRecordI16MetaWord] = static_cast<std::int32_t>(
        parity ? (minima | kRecordParityBit) : minima);
}

struct VerticalWaveStateI16::Impl {
    void (*round)(const VerticalWaveGraphI16&, const VerticalWaveLayout&,
                  Impl&, std::int32_t*) = nullptr;
    // [row * kRecordI16Stride + field]: the packed record above.
    ensemble_simd::detail::AlignedVector<std::int32_t> record;
    // Shot- and member-independent copy of `record`, parity seeded false.
    ensemble_simd::detail::AlignedVector<std::int32_t> record_template;
    bool template_valid = false;
    int template_check_count = 0;

    // [bit]: the quantised channel prior, staged one dword per bit so the
    // column iteration can reload a column's starting posterior with a dword
    // gather. There is no 16-bit gather; this is the same widening the int16
    // node-lane object performs on its posterior, for the same instruction.
    ensemble_simd::detail::AlignedVector<std::int32_t> channel_staged;

    // [slot * width + lane]: the bit-to-check messages, slot-major, int16.
    ensemble_simd::detail::AlignedVector<std::int16_t> b2c;

    // Per-tile scratch, all [slot-in-tile * width + lane]. The three stashes
    // hold the three gathered record dwords as gathered (packed), so the
    // forward scan's saving carries into the backward scan's reload.
    ensemble_simd::detail::AlignedVector<std::int16_t> parked;
    ensemble_simd::detail::AlignedVector<std::int16_t> message;
    ensemble_simd::detail::AlignedVector<std::int32_t> stash_pair;
    ensemble_simd::detail::AlignedVector<std::int32_t> stash_min3;
    ensemble_simd::detail::AlignedVector<std::int32_t> stash_meta;
    // Lane-extraction landing pad for the per-lane minima rescan.
    ensemble_simd::detail::AlignedVector<std::int32_t> lane_pad;
    // The rescan's row-message landing pad. Sized by the adoption gate's own
    // proven bound on the maximum row degree.
    ensemble_simd::detail::AlignedVector<std::int16_t> row_messages;
};

#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX2)
void vertical_wave_round_avx2_i16(const VerticalWaveGraphI16& graph,
                                  const VerticalWaveLayout& layout,
                                  VerticalWaveStateI16::Impl& state,
                                  std::int32_t* posterior);
#endif

#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX512)
// One complete round in the packed layout. Declared here, defined in the
// AVX-512 translation unit, called through the baseline dispatch that owns the
// CPUID + XSAVE/OSXSAVE + XGETBV probe.
void vertical_wave_round_avx512_i16(const VerticalWaveGraphI16& graph,
                                    const VerticalWaveLayout& layout,
                                    VerticalWaveStateI16::Impl& state,
                                    std::int32_t* posterior);
#endif
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_NEON)
// The AArch64 object (vertical_wave_i16_neon.cpp): eight word lanes.
void vertical_wave_round_neon_i16(const VerticalWaveGraphI16& graph,
                                  const VerticalWaveLayout& layout,
                                  VerticalWaveStateI16::Impl& state,
                                  std::int32_t* posterior);
#endif

}  // namespace bp_simd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_I16_INTERNAL_HPP
