// capabilities.hpp
//
// Which schedules, precisions, fraction widths and member counts the CUDA
// decoders accept. The registration table of the bindings and the constructors
// of the decoders read the same predicates, so what is advertised is what runs.
//
// Needs neither CUDA headers nor a device.
#pragma once
#include <cstddef>
#include "../../bp/shared/bp_enums.hpp"
#include "../../bp/shared/bp_fixed_point.hpp"

namespace ldpc::gpu::capability {
enum class Family { Bp, Ensemble, Repair, Sector };

constexpr bool serial(BpSchedule schedule) noexcept {
  return schedule == BpSchedule::SerialHorizontalCheckwise ||
         schedule == BpSchedule::SerialVerticalBitwise;
}
constexpr bool schedule_supported(Family family, int message_bits,
                                  BpSchedule schedule) noexcept {
  if (message_bits != 0 && message_bits != 8 && message_bits != 16) return false;
  if (family == Family::Repair) return false; // no BP stage
  if (family != Family::Bp) return serial(schedule);
  return serial(schedule) || schedule == BpSchedule::Flooding ||
         schedule == BpSchedule::SingleScanFlooding;
}
constexpr bool pair_supported(Family family, int message_bits,
                              BpSchedule schedule, BpCheckUpdate update) noexcept {
  if (!schedule_supported(family, message_bits, schedule)) return false;
  if (message_bits != 0 || family == Family::Ensemble || family == Family::Sector)
    return update == BpCheckUpdate::MinSum;
  return update == BpCheckUpdate::MinSum || update == BpCheckUpdate::ProductSum ||
         (!serial(schedule) && update == BpCheckUpdate::ProductSumProbabilityRatios);
}
// An integer width W admits F in [0, W - 2]: one sign bit and at least one
// further bit (integer_bits + F >= 1, ensemble_simd::validate_integer_bits).
constexpr int minimum_fraction(int) noexcept { return 0; }
constexpr int maximum_fraction(int message_bits) noexcept {
  return message_bits == 8 || message_bits == 16 ? message_bits - 2 : 0;
}
// The CUDA omitted fraction: the shared rule, large-cohort case included
// (ensemble_simd::default_fractional_bits, kLargeCohortMembers; `role` names
// an owner that states its own int8 rule, as on the CPU), except at
// int16: the direct owner and every ensemble member update their int16
// posterior in place, so an omitted count is the in-place stores' Q10.5
// (ensemble_simd::kFixedPointInPlaceFracBits), as on the CPU. At Q9.6 the
// posterior saturates at 512 LLR where BP fails on the BB codes: on bb72 at
// p = 0.002 (30 rounds) BP + LSD-0 failed 7,189 times against float32's 91 in
// 160,000 shots, at Q10.5 82 (McNemar p = 0.30).
constexpr int default_fraction(int message_bits, BpSchedule schedule, std::size_t member_count,
                               ensemble_simd::FractionRole role = ensemble_simd::FractionRole::DirectLane) noexcept {
  return message_bits == 16 ? ensemble_simd::kFixedPointInPlaceFracBits
                            : ensemble_simd::default_fractional_bits(
                                  message_bits, schedule, role, member_count);
}
constexpr bool mixed_axes_supported(int message_bits) noexcept {
  return message_bits == 0 || message_bits == 8 || message_bits == 16;
}
// The members of an EveryLayer cohort keep the configured width.
constexpr bool configured_member_width_supported(unsigned members, int threads) noexcept {
  return members >= 2 && (threads == 128 || threads == 256);
}
// Floating-point publication/repair is distinct from integer BP message storage.
// Sector paths may use integer local storage with either physical precision;
// BP and ensemble owners refuse float64 with integer messages in this sentence.
inline constexpr const char* kF64IntegerRefusal =
    "CUDA float64 decoding uses floating BP messages (message_bits=0): integer storage "
    "(precision='i16' or 'i8') runs on float32";
constexpr bool precision_supported(Family family, bool f64, int message_bits) noexcept {
  if (message_bits != 0 && message_bits != 8 && message_bits != 16) return false;
  if (family == Family::Repair) return message_bits == 0;
  if (family == Family::Sector) return true;
  return !f64 || message_bits == 0; // public precision vocabulary
}
} // namespace ldpc::gpu::capability
