// vertical_wave_internal.hpp
//
// The packed word of a check row's record in the int16 vertical wave
// (vertical_wave_i16_internal.hpp holds the rest of the record):
//
//     bits  0..8   place of min1 in the row, plus 1
//     bits  9..17  place of min2, plus 1
//     bits 18..26  place of min3, plus 1
//     bits 27..28  how many of them can be trusted
//     bit  29      sign parity
//
// A place of 0 means that there is no such edge.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_INTERNAL_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_INTERNAL_HPP

#include "vertical_wave.hpp"

#include "node_lane_backend_internal.hpp"

#include <cstdint>

namespace ldpc {
namespace bp_simd {

inline constexpr std::uint32_t kRecordLocalMask = 0x1FFU;
inline constexpr int kRecordMin2Shift = 9;
inline constexpr int kRecordMin3Shift = 18;
inline constexpr int kRecordKnownShift = 27;
inline constexpr std::uint32_t kRecordKnownMask = 0x3U;
inline constexpr int kRecordParityShift = 29;
inline constexpr std::uint32_t kRecordParityBit = 1U << kRecordParityShift;

inline std::uint32_t pack_record_meta(int min1_local_plus_one,
                                      int min2_local_plus_one,
                                      int min3_local_plus_one,
                                      int known,
                                      bool parity) noexcept {
    return (static_cast<std::uint32_t>(min1_local_plus_one) &
            kRecordLocalMask) |
           ((static_cast<std::uint32_t>(min2_local_plus_one) &
             kRecordLocalMask)
            << kRecordMin2Shift) |
           ((static_cast<std::uint32_t>(min3_local_plus_one) &
             kRecordLocalMask)
            << kRecordMin3Shift) |
           ((static_cast<std::uint32_t>(known) & kRecordKnownMask)
            << kRecordKnownShift) |
           (parity ? kRecordParityBit : 0U);
}

}  // namespace bp_simd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_INTERNAL_HPP
