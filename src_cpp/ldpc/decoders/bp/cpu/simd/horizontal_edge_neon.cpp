// horizontal_edge_neon.cpp
//
// The NEON lanes of horizontal_edge.hpp: four float32, two float64 or eight
// int16 edges of a check row at once. The row itself is in
// horizontal_edge_rows.inc.
//
// This unit is compiled without contraction, so that no `a + (b - c)` is fused.

#include "horizontal_edge_internal.hpp"

#include "../../shared/bp_numerics.hpp"
#include "bp_simd_engine.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace ldpc {
namespace bp_simd {
namespace detail {
namespace {

struct F32Lanes {
    using Value = float;
    using Vector = float32x4_t;
    using Mask = uint32x4_t;
    static constexpr int kWidth = 4;

    explicit F32Lanes(const EdgeRound<float>&) noexcept {}
    static constexpr float greatest() noexcept { return std::numeric_limits<float>::max(); }

    static Vector set(float value) noexcept { return vdupq_n_f32(value); }
    static Vector load(const float* from) noexcept { return vld1q_f32(from); }
    static void store(float* to, Vector value) noexcept { vst1q_f32(to, value); }
    static Vector subtract(Vector left, Vector right) noexcept { return vsubq_f32(left, right); }
    static Vector add(Vector left, Vector right) noexcept { return vaddq_f32(left, right); }
    static Vector replace(Vector before, Vector old, Vector, Vector message) noexcept {
        return add(before, subtract(message, old));
    }
    static Vector magnitude(Vector value) noexcept { return vabsq_f32(value); }

    static Mask none() noexcept { return vdupq_n_u32(0); }
    static Mask all(bool value) noexcept { return vdupq_n_u32(value ? 0xFFFFFFFFU : 0U); }
    static Mask first_lanes(int count) noexcept {
        static constexpr std::uint32_t kLane[] = {0, 1, 2, 3};
        return vcltq_u32(vld1q_u32(kLane), vdupq_n_u32(static_cast<std::uint32_t>(count)));
    }
    template <bool kFlooding>
    static Vector zero_band() noexcept { return set(kFlooding ? bp::llr_zero_tolerance<float>() : 0.0F); }
    static Mask not_positive(Vector value, Vector band) noexcept { return vcleq_f32(value, band); }
    static Mask equal(Vector left, Vector right) noexcept { return vceqq_f32(left, right); }
    static Mask both(Mask left, Mask right) noexcept { return vandq_u32(left, right); }
    static Mask differ(Mask left, Mask right) noexcept { return veorq_u32(left, right); }
    static unsigned bits(Mask mask) noexcept {
        static constexpr std::uint32_t kBit[] = {1, 2, 4, 8};
        return vaddvq_u32(vandq_u32(mask, vld1q_u32(kBit)));
    }
    // A set lane is an odd word, so the low bit of their sum is the parity.
    static bool odd_count(Mask mask) noexcept { return (vaddvq_u32(mask) & 1U) != 0; }
    static Vector select(Mask mask, Vector yes, Vector no) noexcept { return vbslq_f32(mask, yes, no); }
    static Vector negate_where(Vector value, Mask mask) noexcept {
        return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(value), vandq_u32(mask, vdupq_n_u32(1U << 31))));
    }

    // FMINNM ignores a quiet NaN, and FMAX and an arithmetic operation leave
    // only quiet ones. The compiler may drop the first round's subtraction of
    // zero, so its magnitudes take the compare, which ignores every NaN.
    template <bool kInitial>
    static void fold_minima(Vector magnitude, Vector& least, Vector& second) noexcept {
        second = vminnmq_f32(second, vmaxq_f32(magnitude, least));
        least = kInitial ? vbslq_f32(vcltq_f32(magnitude, least), magnitude, least) : vminnmq_f32(least, magnitude);
    }
    // Two halves (a1 <= a2) and (b1 <= b2) merge to min(a1, b1) and
    // min(max(a1, b1), min(a2, b2)), from four lanes to one.
    static void two_minima(Vector least, Vector second, float& min1, float& min2) noexcept {
        const float32x2_t a1 = vget_low_f32(least), b1 = vget_high_f32(least);
        const float32x2_t a2 = vget_low_f32(second), b2 = vget_high_f32(second);
        const float32x2_t n1 = vmin_f32(a1, b1);
        const float32x2_t n2 = vmin_f32(vmax_f32(a1, b1), vmin_f32(a2, b2));
        min1 = vminv_f32(n1);
        min2 = std::min(vmaxv_f32(n1), vminv_f32(n2));
    }

    // NEON has neither gather nor scatter.
    template <Columns kind>
    static Vector read(const float* values, const int* columns) noexcept {
        if constexpr (kind == Columns::Singles) {
            Vector lanes = vld1q_dup_f32(values + columns[0]);
            lanes = vld1q_lane_f32(values + columns[1], lanes, 1);
            lanes = vld1q_lane_f32(values + columns[2], lanes, 2);
            return vld1q_lane_f32(values + columns[3], lanes, 3);
        } else if constexpr (kind == Columns::Pairs) {
            return vcombine_f32(vld1_f32(values + columns[0]), vld1_f32(values + columns[2]));
        } else {
            return vld1q_f32(values + columns[0]);
        }
    }
    template <Columns kind>
    static void write(float* values, const int* columns, Vector updated) noexcept {
        if constexpr (kind == Columns::Singles) {
            vst1q_lane_f32(values + columns[0], updated, 0);
            vst1q_lane_f32(values + columns[1], updated, 1);
            vst1q_lane_f32(values + columns[2], updated, 2);
            vst1q_lane_f32(values + columns[3], updated, 3);
        } else if constexpr (kind == Columns::Pairs) {
            vst1_f32(values + columns[0], vget_low_f32(updated));
            vst1_f32(values + columns[2], vget_high_f32(updated));
        } else {
            vst1q_f32(values + columns[0], updated);
        }
    }
};

struct F64Lanes {
    using Value = double;
    using Vector = float64x2_t;
    using Mask = uint64x2_t;
    static constexpr int kWidth = 2;

    explicit F64Lanes(const EdgeRound<double>&) noexcept {}
    static constexpr double greatest() noexcept { return std::numeric_limits<double>::max(); }

    static Vector set(double value) noexcept { return vdupq_n_f64(value); }
    static Vector load(const double* from) noexcept { return vld1q_f64(from); }
    static void store(double* to, Vector value) noexcept { vst1q_f64(to, value); }
    static Vector subtract(Vector left, Vector right) noexcept { return vsubq_f64(left, right); }
    static Vector add(Vector left, Vector right) noexcept { return vaddq_f64(left, right); }
    static Vector replace(Vector before, Vector old, Vector, Vector message) noexcept {
        return add(before, subtract(message, old));
    }
    static Vector magnitude(Vector value) noexcept { return vabsq_f64(value); }

    static Mask none() noexcept { return vdupq_n_u64(0); }
    static Mask all(bool value) noexcept { return vdupq_n_u64(value ? ~0ULL : 0ULL); }
    static Mask first_lanes(int count) noexcept {
        static constexpr std::uint64_t kLane[] = {0, 1};
        return vcltq_u64(vld1q_u64(kLane), vdupq_n_u64(static_cast<std::uint64_t>(count)));
    }
    template <bool kFlooding>
    static Vector zero_band() noexcept { return set(kFlooding ? bp::llr_zero_tolerance<double>() : 0.0); }
    static Mask not_positive(Vector value, Vector band) noexcept { return vcleq_f64(value, band); }
    static Mask equal(Vector left, Vector right) noexcept { return vceqq_f64(left, right); }
    static Mask both(Mask left, Mask right) noexcept { return vandq_u64(left, right); }
    static Mask differ(Mask left, Mask right) noexcept { return veorq_u64(left, right); }
    static unsigned bits(Mask mask) noexcept {
        return static_cast<unsigned>((vgetq_lane_u64(mask, 0) & 1U) | (vgetq_lane_u64(mask, 1) & 2U));
    }
    static bool odd_count(Mask mask) noexcept { return (vaddvq_u64(mask) & 1U) != 0; }
    static Vector select(Mask mask, Vector yes, Vector no) noexcept { return vbslq_f64(mask, yes, no); }
    static Vector negate_where(Vector value, Mask mask) noexcept {
        return vreinterpretq_f64_u64(
            veorq_u64(vreinterpretq_u64_f64(value), vandq_u64(mask, vdupq_n_u64(1ULL << 63))));
    }

    template <bool kInitial>
    static void fold_minima(Vector magnitude, Vector& least, Vector& second) noexcept {
        second = vminnmq_f64(second, vmaxq_f64(magnitude, least));
        least = kInitial ? vbslq_f64(vcltq_f64(magnitude, least), magnitude, least) : vminnmq_f64(least, magnitude);
    }
    static void two_minima(Vector least, Vector second, double& min1, double& min2) noexcept {
        min1 = vminvq_f64(least);
        min2 = std::min(vmaxvq_f64(least), vminvq_f64(second));
    }

    template <Columns kind>
    static Vector read(const double* values, const int* columns) noexcept {
        if constexpr (kind == Columns::Singles) {
            return vld1q_lane_f64(values + columns[1], vld1q_dup_f64(values + columns[0]), 1);
        } else {
            return vld1q_f64(values + columns[0]);
        }
    }
    template <Columns kind>
    static void write(double* values, const int* columns, Vector updated) noexcept {
        if constexpr (kind == Columns::Singles) {
            vst1q_lane_f64(values + columns[0], updated, 0);
            vst1q_lane_f64(values + columns[1], updated, 1);
        } else {
            vst1q_f64(values + columns[0], updated);
        }
    }
};

template <bool kWide = false, bool kSticky = false>
struct I16Lanes {
    using Value = std::int16_t;
    using Vector = int16x8_t;
    using Mask = uint16x8_t;
    static constexpr int kWidth = 8;

    explicit I16Lanes(const EdgeRound<std::int16_t>& round) noexcept
        : high_(vdupq_n_s16(round.post_max)),
          low_(vdupq_n_s16(static_cast<std::int16_t>(-round.post_max))),
          greatest_(round.mag_max) {}
    std::int16_t greatest() const noexcept { return greatest_; }

    static Vector set(std::int16_t value) noexcept { return vdupq_n_s16(value); }
    static Vector load(const std::int16_t* from) noexcept { return vld1q_s16(from); }
    static void store(std::int16_t* to, Vector value) noexcept { vst1q_s16(to, value); }
    static Vector subtract(Vector left, Vector right) noexcept { return vqsubq_s16(left, right); }
    // A posterior plus a message, at its ceiling.
    Vector add(Vector left, Vector right) const noexcept {
        return vmaxq_s16(vminq_s16(vqaddq_s16(left, right), high_), low_);
    }
    // sat(before - old + message), as in the AVX2 lanes.
    Vector replace(Vector before, Vector old, Vector incoming, Vector message) const noexcept {
        if constexpr (kWide) {
            // What the saturation of `incoming` cut off, by differences that wrap.
            const auto wrapped = [](Vector left, Vector right) noexcept {
                return vreinterpretq_s16_u16(vsubq_u16(vreinterpretq_u16_s16(left), vreinterpretq_u16_s16(right)));
            };
            message = vqaddq_s16(message, wrapped(wrapped(before, old), incoming));
        }
        const Vector updated = add(incoming, message);
        if constexpr (kSticky) return select(vcgtq_s16(high_, magnitude(before)), updated, before);
        return updated;
    }
    // Saturating, as a saturating difference may be -32768.
    static Vector magnitude(Vector value) noexcept { return vqabsq_s16(value); }

    static Mask none() noexcept { return vdupq_n_u16(0); }
    static Mask all(bool value) noexcept { return vdupq_n_u16(value ? 0xFFFFU : 0U); }
    static Mask first_lanes(int count) noexcept {
        static constexpr std::uint16_t kLane[] = {0, 1, 2, 3, 4, 5, 6, 7};
        return vcltq_u16(vld1q_u16(kLane), vdupq_n_u16(static_cast<std::uint16_t>(count)));
    }
    template <bool>
    static Vector zero_band() noexcept { return set(0); }
    static Mask not_positive(Vector value, Vector band) noexcept { return vcleq_s16(value, band); }
    static Mask equal(Vector left, Vector right) noexcept { return vceqq_s16(left, right); }
    static Mask both(Mask left, Mask right) noexcept { return vandq_u16(left, right); }
    static Mask differ(Mask left, Mask right) noexcept { return veorq_u16(left, right); }
    static bool odd_count(Mask mask) noexcept { return (vaddvq_u16(mask) & 1U) != 0; }
    static Vector select(Mask mask, Vector yes, Vector no) noexcept { return vbslq_s16(mask, yes, no); }
    // x ^ -1 - (-1) is -x, and x ^ 0 - 0 is x.
    static Vector negate_where(Vector value, Mask mask) noexcept {
        const Vector flip = vreinterpretq_s16_u16(mask);
        return vsubq_s16(veorq_s16(value, flip), flip);
    }

    template <bool>
    static void fold_minima(Vector magnitude, Vector& least, Vector& second) noexcept {
        second = vminq_s16(second, vmaxq_s16(magnitude, least));
        least = vminq_s16(least, magnitude);
    }
    static void two_minima(Vector least, Vector second, std::int16_t& min1, std::int16_t& min2) noexcept {
        const auto merge = [&](Vector b1, Vector b2) noexcept {
            second = vminq_s16(vmaxq_s16(least, b1), vminq_s16(second, b2));
            least = vminq_s16(least, b1);
        };
        merge(vextq_s16(least, least, 4), vextq_s16(second, second, 4));
        merge(vextq_s16(least, least, 2), vextq_s16(second, second, 2));
        merge(vextq_s16(least, least, 1), vextq_s16(second, second, 1));
        min1 = vgetq_lane_s16(least, 0);
        min2 = vgetq_lane_s16(second, 0);
    }

    template <Columns kind>
    static Vector read(const std::int16_t* values, const int* columns) noexcept {
        if constexpr (kind == Columns::Singles) {
            Vector lanes = vld1q_dup_s16(values + columns[0]);
            lanes = vld1q_lane_s16(values + columns[1], lanes, 1);
            lanes = vld1q_lane_s16(values + columns[2], lanes, 2);
            lanes = vld1q_lane_s16(values + columns[3], lanes, 3);
            lanes = vld1q_lane_s16(values + columns[4], lanes, 4);
            lanes = vld1q_lane_s16(values + columns[5], lanes, 5);
            lanes = vld1q_lane_s16(values + columns[6], lanes, 6);
            return vld1q_lane_s16(values + columns[7], lanes, 7);
        } else if constexpr (kind == Columns::Pairs) {
            // Two values move as a float, which stays in the vector registers.
            const auto pair = [values](int column) noexcept {
                float both;
                std::memcpy(&both, values + column, sizeof(both));
                return both;
            };
            float32x4_t lanes = vdupq_n_f32(pair(columns[0]));
            lanes = vsetq_lane_f32(pair(columns[2]), lanes, 1);
            lanes = vsetq_lane_f32(pair(columns[4]), lanes, 2);
            return vreinterpretq_s16_f32(vsetq_lane_f32(pair(columns[6]), lanes, 3));
        } else {
            return vcombine_s16(vld1_s16(values + columns[0]), vld1_s16(values + columns[4]));
        }
    }
    template <Columns kind>
    static void write(std::int16_t* values, const int* columns, Vector updated) noexcept {
        if constexpr (kind == Columns::Singles) {
            vst1q_lane_s16(values + columns[0], updated, 0);
            vst1q_lane_s16(values + columns[1], updated, 1);
            vst1q_lane_s16(values + columns[2], updated, 2);
            vst1q_lane_s16(values + columns[3], updated, 3);
            vst1q_lane_s16(values + columns[4], updated, 4);
            vst1q_lane_s16(values + columns[5], updated, 5);
            vst1q_lane_s16(values + columns[6], updated, 6);
            vst1q_lane_s16(values + columns[7], updated, 7);
        } else if constexpr (kind == Columns::Pairs) {
            const auto pair = [values](int column, float both) noexcept {
                std::memcpy(values + column, &both, sizeof(both));
            };
            const float32x4_t lanes = vreinterpretq_f32_s16(updated);
            pair(columns[0], vgetq_lane_f32(lanes, 0));
            pair(columns[2], vgetq_lane_f32(lanes, 1));
            pair(columns[4], vgetq_lane_f32(lanes, 2));
            pair(columns[6], vgetq_lane_f32(lanes, 3));
        } else {
            vst1_s16(values + columns[0], vget_low_s16(updated));
            vst1_s16(values + columns[4], vget_high_s16(updated));
        }
    }

private:
    Vector high_;
    Vector low_;
    std::int16_t greatest_;
};

#include "horizontal_edge_rows.inc"

}  // namespace

void horizontal_edge_round_neon(const EdgeRound<float>& round) noexcept { run_serial_rows<F32Lanes>(round); }
void horizontal_edge_round_neon(const EdgeRound<double>& round) noexcept { run_serial_rows<F64Lanes>(round); }
void flooding_edge_round_neon(const EdgeRound<float>& round) noexcept { run_flooding_rows<F32Lanes>(round); }
void flooding_edge_round_neon(const EdgeRound<double>& round) noexcept { run_flooding_rows<F64Lanes>(round); }
void horizontal_edge_round_neon(const EdgeRound<std::int16_t>& round) noexcept { run_serial_int_rows<I16Lanes>(round); }
void flooding_edge_round_neon(const EdgeRound<std::int16_t>& round) noexcept { run_flooding_rows<I16Lanes<>>(round); }

}  // namespace detail
}  // namespace bp_simd
}  // namespace ldpc
