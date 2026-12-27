// bp_fixed_point.hpp
//
// Fixed-point arithmetic for integer messages, shared by the CPU and CUDA
// decoders: the format, the conversion from and to LLRs, and the saturating
// operations of the int16 kernels. It also resolves an omitted fraction width
// (default_fractional_bits) and an omitted integer width
// (resolved_integer_bits, validate_integer_bits) for every message width and
// decoder.
//
// - Every operation has one exact vector instruction or short sequence, so the
//   scalar oracle and the vector kernels cannot drift apart. The comment of
//   each operation names it.
// - Between precisions only accuracy may be compared.
// - Messages, posteriors and priors are integer codes. Dequantisation is an
//   exact scale by a power of two, which keeps signs and order. Repair and most
//   aggregate scores read floating values.
//
// `message_precision` and `message_frac_bits` are the options that select this
// arithmetic. The names are in namespace ensemble_simd.
//
//     Qi.f       one sign bit, i integer bits, f fraction bits. The stored code is round(llr * 2^f), its value code * 2^-f
//     Q9.6       the int16 default of sector passing: step 1/64, range +-511.98 (kFixedPointDefaultFracBits)
//     Q10.5      the int16 default on a matrix, CPU and CUDA: step 1/32, range +-1023.97 (kFixedPointInPlaceFracBits)
//     frac_bits  f. At int16 a CPU ensemble on a matrix takes 5 to 8, direct CPU BP and CUDA on a matrix 0 to 14
//     I, F, J    integer bits, fraction bits and posterior integer bits: the message ceiling is 2^(I+F) - 1, an omitted
//                I fills the storage (127 or 32767), and J >= I widens the ceiling of the accumulators
//     mag_max    32767. The code -32768 is never stored, so the int16 vector kernels mark inactive lanes with it
//     OMS, NMS   offset and normalised min-sum, the two message transforms
//     c2b        the check-to-bit message, one an edge and lane

#ifndef LDPC_DECODERS_BP_SHARED_BP_FIXED_POINT_HPP
#define LDPC_DECODERS_BP_SHARED_BP_FIXED_POINT_HPP

#include "bp_enums.hpp"
#include "bp_numerics.hpp"
#include "../../../core/error.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace ldpc::ensemble_simd {

// The int16 fractions that sector passing and the CPU ensembles on a matrix
// accept: even the finest grid retains the +/-100 channel range. Direct CPU BP
// and CUDA on a matrix accept 0 to 14.
inline constexpr int kFixedPointMinFracBits = 5;
inline constexpr int kFixedPointMaxFracBits = 8;
inline constexpr int kFixedPointDefaultFracBits = 6;
// The in-place stores' omitted int16 fraction: Q10.5, a +-1023.97 LLR
// ceiling. The owners whose int16 posterior is updated in place and handed on
// resolve an omitted int16 count to this, past default_fractional_bits(): on
// the CPU the direct BP lane with its repair pipelines and the serial
// ensemble's int16 store, on CUDA the direct owner and every ensemble member
// (gpu::capability::default_fraction). The posterior saturates at the ceiling during the
// rounds and from then on is no longer the prior plus the sum of its messages,
// so where BP fails the stored hard decisions drift from float32's and a repair
// starts from worse values. The posteriors of failed shots on large codes pass
// the ceiling of Q9.6, hence the wider range here. The sector's local store
// keeps kFixedPointDefaultFracBits.
inline constexpr int kFixedPointInPlaceFracBits = 5;
// CPU int8 fraction band [0, 6]: a sign bit and at least one integer bit.
inline constexpr int kInt8MaxFracBits = 6;

// The omitted fraction, resolved by context. An int8 message has one spare
// bit to trade between range and grid, and which side of the trade a decoder
// needs depends on the schedule it uses and on what its posteriors feed, so
// the default is per format and schedule, never per format alone. The
// numbers live here, once.
//
// A role names an owner that states its own int8 rule; every other entry is
// DirectLane.
enum class FractionRole {
    // Direct BP, ensemble stores and members: int8 Q6.1, and Q5.2 on the
    // serial-vertical schedule.
    DirectLane,
    // BP+OSD-0 and BP+LSD-0, plain and as window inners: int8 Q5.2 on every
    // schedule.
    RepairLane,
    // The compact sector's local message store: int8 Q6.1 on every axis. Its
    // int8 posterior shares the message width, and Q5.2's 31.75 LLR ceiling
    // saturates on dense sectors.
    SectorLocal,
};

// "No fraction was named": the caller resolves it with
// default_fractional_bits(). Every explicit count is >= 0, so the sentinel
// cannot collide with one.
inline constexpr int kFractionalBitsFromContext = -1;

// The large cohort. An int8 horizontal member of an ensemble of
// kLargeCohortMembers or more runs Q4.3 (3) on both backends.
inline constexpr std::size_t kLargeCohortMembers = 16;

// `message_bits` is the stored width: 8, 16 or 32 for the integer formats; 0
// (floating) answers 0.
// `member_count` is the ensemble's (1 for every other owner).
constexpr int default_fractional_bits(
    int message_bits, BpSchedule schedule,
    FractionRole role = FractionRole::DirectLane,
    std::size_t member_count = 1) noexcept {
    switch (message_bits) {
        case 8:
            if (role == FractionRole::DirectLane &&
                schedule == BpSchedule::SerialHorizontalCheckwise &&
                member_count >= kLargeCohortMembers)
                return 3;
            return role == FractionRole::RepairLane ||
                           (role == FractionRole::DirectLane &&
                            schedule == BpSchedule::SerialVerticalBitwise)
                       ? 2
                       : 1;
        case 16:
            // The in-place owners, CPU and CUDA, resolve past this
            // (kFixedPointInPlaceFracBits).
            return kFixedPointDefaultFracBits;
        case 32:
            return 12;
        default:
            return 0;
    }
}

static_assert(default_fractional_bits(8, BpSchedule::SerialHorizontalCheckwise) == 1 &&
              default_fractional_bits(8, BpSchedule::SingleScanFlooding) == 1 &&
              default_fractional_bits(8, BpSchedule::SerialVerticalBitwise) == 2);
static_assert(default_fractional_bits(8, BpSchedule::SerialHorizontalCheckwise,
                                      FractionRole::RepairLane) == 2 &&
              default_fractional_bits(8, BpSchedule::SingleScanFlooding,
                                      FractionRole::RepairLane) == 2 &&
              default_fractional_bits(8, BpSchedule::SerialVerticalBitwise,
                                      FractionRole::RepairLane) == 2);
static_assert(default_fractional_bits(8, BpSchedule::SerialHorizontalCheckwise,
                                      FractionRole::SectorLocal) == 1 &&
              default_fractional_bits(8, BpSchedule::SerialVerticalBitwise,
                                      FractionRole::SectorLocal) == 1);
static_assert(default_fractional_bits(8, BpSchedule::SerialHorizontalCheckwise,
                                      FractionRole::DirectLane, 15) == 1 &&
              default_fractional_bits(8, BpSchedule::SerialHorizontalCheckwise,
                                      FractionRole::DirectLane, 16) == 3 &&
              default_fractional_bits(8, BpSchedule::SerialVerticalBitwise,
                                      FractionRole::DirectLane, 64) == 2 &&
              default_fractional_bits(16, BpSchedule::SerialHorizontalCheckwise,
                                      FractionRole::DirectLane, 64) == 6);
static_assert(default_fractional_bits(16, BpSchedule::SerialVerticalBitwise) == 6 &&
              default_fractional_bits(32, BpSchedule::SerialHorizontalCheckwise) == 12 &&
              default_fractional_bits(0, BpSchedule::SerialVerticalBitwise) == 0);

// The integer width. An integer message is one sign bit, I integer bits and F
// fraction bits: its code ceiling is M = 2^(I+F) - 1, +/-(2^I - 2^-F) LLR, and
// the storage width W only bounds the sum (1 + I + F <= W). "No count was
// named" fills the width, I = W - 1 - F, which gives the
// ceilings 127 and 32767. The posterior accumulator has its own count J >= I
// (ceiling P = 2^(J+F) - 1 <= the width); omitted, J = I and P = M.
inline constexpr int kIntegerBitsFillWidth = -1;
inline constexpr int kPosteriorBitsFromMessages = -1;

// 0 at floating messages (`message_bits == 0`), as default_fractional_bits.
constexpr int resolved_integer_bits(int message_bits, int fraction,
                                    int integer_bits) noexcept {
    return message_bits == 0 ? 0
           : integer_bits == kIntegerBitsFillWidth ? message_bits - 1 - fraction
                                                   : integer_bits;
}

constexpr int integer_code_ceiling(int fraction, int integer_bits) noexcept {
    return (1 << (fraction + integer_bits)) - 1;
}

// The rules on a resolved fraction; a named count at floating messages refuses.
inline void validate_integer_bits(int message_bits, int fraction,
                                  int integer_bits, int posterior_integer_bits) {
    if (message_bits == 0) {
        if (integer_bits != kIntegerBitsFillWidth ||
            posterior_integer_bits != kPosteriorBitsFromMessages)
            throw std::invalid_argument(
                "integer_bits and posterior_integer_bits require integer messages");
        return;
    }
    const int i = resolved_integer_bits(message_bits, fraction, integer_bits);
    const int j = posterior_integer_bits == kPosteriorBitsFromMessages
                      ? i : posterior_integer_bits;
    // Each count is bounded by the room the width leaves before any sum, so
    // no caller-controlled count can overflow the arithmetic.
    const int room = message_bits - 1 - fraction;
    if (i < 0) throw std::invalid_argument("integer_bits must be non-negative");
    if (i > room)
        throw std::invalid_argument(
            "1 sign + integer_bits + fractional_bits must fit message_bits");
    if (i + fraction < 1)
        throw std::invalid_argument("integer_bits + fractional_bits must be at least 1");
    if (j < i)
        throw std::invalid_argument("posterior_integer_bits must be at least integer_bits");
    if (j > room)
        throw std::invalid_argument(
            "1 sign + posterior_integer_bits + fractional_bits must fit message_bits");
}

static_assert(integer_code_ceiling(1, resolved_integer_bits(8, 1, kIntegerBitsFillWidth)) == 127 &&
              integer_code_ceiling(2, resolved_integer_bits(8, 2, kIntegerBitsFillWidth)) == 127);
static_assert(integer_code_ceiling(6, resolved_integer_bits(16, 6, kIntegerBitsFillWidth)) == 32767);
static_assert(resolved_integer_bits(0, 0, kIntegerBitsFillWidth) == 0);

// The symmetric magnitude ceiling. Signed 16-bit saturation is asymmetric
// (-32768 has no positive twin), and an unrepaired -32768 would make `abs()`
// overflow, so every stored value is pulled back to -32767 by fp_symmetric().
// The freed bit pattern is then payload-distinct and serves as the vector
// kernels' inactive-lane poison.
inline constexpr std::int16_t kFixedPointMagnitudeMax = 32767;
inline constexpr std::int16_t kFixedPointPoison =
    std::numeric_limits<std::int16_t>::min();

// The int-lane-only half of a batch input's numeric vocabulary. The three
// `min_sum_*` fields of HorizontalBatchInput keep their meaning at int16
// (offset and clamp are simply carried in quantised steps), but a
// normalisation scale has no int16 spelling, so it travels here as the Q0.15
// rounding multiplier the kernels apply. The degree-one magnitude is the
// canonical finite BP bound (100 LLR) expressed in this run's Q format. Both
// values are computed once at configuration, never in a hot loop. Read only
// by the integer instantiations; the f32 and f64 objects never look at them.
struct FixedPointPlan {
    // Zero means identity, no multiply at all. Q0.15 cannot represent 1.0
    // exactly (32767/32768 is the closest), so "no normalisation" has to be a
    // distinct state rather than a value, exactly as `min_sum_clamp == 0`
    // means "no clamp" on the float path.
    std::int16_t normalization_q15 = 0;

    // Zero is invalid for an int16 execution input. A default-constructed
    // plan is inert until its owner selects a Q format and quantises the one
    // shared `bp::degree_one_min_sum_magnitude()` value into it. Keeping the
    // code in the plan prevents every scalar/vector executor from re-deriving
    // it and, critically, prevents the storage ceiling from becoming a
    // different degree-one rule.
    std::int16_t degree_one_magnitude = 0;
};

// ---------------------------------------------------------------------------
// Saturating primitives: one vector instruction each
// ---------------------------------------------------------------------------

LDPC_HOST_DEVICE inline std::int16_t fp_saturate(std::int32_t value) noexcept {
    if (value > 32767) {
        return std::int16_t{32767};
    }
    if (value < -32768) {
        return std::int16_t{-32768};
    }
    return static_cast<std::int16_t>(value);
}

// `_mm256_adds_epi16`.
LDPC_HOST_DEVICE inline std::int16_t fp_adds(std::int16_t lhs, std::int16_t rhs) noexcept {
    return fp_saturate(static_cast<std::int32_t>(lhs) +
                       static_cast<std::int32_t>(rhs));
}

// `_mm256_subs_epi16`.
LDPC_HOST_DEVICE inline std::int16_t fp_subs(std::int16_t lhs, std::int16_t rhs) noexcept {
    return fp_saturate(static_cast<std::int32_t>(lhs) -
                       static_cast<std::int32_t>(rhs));
}

// `_mm256_max_epi16(v, -mag_max)`: the symmetric repair. Applied after every
// saturating operation whose result is stored or whose magnitude is taken.
LDPC_HOST_DEVICE inline std::int16_t fp_symmetric(std::int16_t value) noexcept {
    return value < -kFixedPointMagnitudeMax ? -kFixedPointMagnitudeMax
                                            : value;
}

// One widened posterior-replacement expression followed by one final
// saturation. This is not `fp_adds(a, fp_subs(g, o))` and not
// `fp_adds(fp_subs(a, o), g)`: either nested spelling loses cancellation
// information when its intermediate saturates. The direct fixed-point BP
// kernels use this same rule. The vector vocabulary keeps the common case in
// native int16 and widens only a register whose `g - o` truly overflows.
LDPC_HOST_DEVICE inline std::int16_t fp_adddelta(std::int16_t posterior,
                                std::int16_t new_c2b,
                                std::int16_t old_c2b) noexcept {
    return fp_symmetric(fp_saturate(
        static_cast<std::int32_t>(posterior) +
        static_cast<std::int32_t>(new_c2b) -
        static_cast<std::int32_t>(old_c2b)));
}

// `_mm256_mulhrs_epi16`: `(a * b + 2^14) >> 15`, the rounding Q0.15 multiply.
// Both operands are magnitudes here (`a` in [0, 32767], `b` in [1, 32767]),
// so the product cannot leave the int16 range and no saturation is possible.
LDPC_HOST_DEVICE inline std::int16_t fp_mulhrs(std::int16_t lhs, std::int16_t rhs) noexcept {
    const std::int32_t product =
        static_cast<std::int32_t>(lhs) * static_cast<std::int32_t>(rhs);
    return static_cast<std::int16_t>((product + 0x4000) >> 15);
}

// ---------------------------------------------------------------------------
// The quantisation pair
// ---------------------------------------------------------------------------

LDPC_HOST_DEVICE inline double fixed_point_step(int frac_bits) noexcept {
    return std::ldexp(1.0, -frac_bits);
}

// `round(llr * 2^f)`, saturated symmetrically. `std::nearbyint` under the
// default rounding mode is round-half-to-even, which is the same rule the
// vector conversion would use; the quantisation runs once per bit at
// configuration time, never in a hot loop, so it is written in
// double regardless of the ensemble's own scalar type.
LDPC_HOST_DEVICE inline std::int16_t fixed_point_quantize(double llr,
                                         int frac_bits) noexcept {
    assert(!std::isnan(llr));  // every caller validates finiteness first
    if (!std::isfinite(llr)) {
        return llr > 0.0 ? kFixedPointMagnitudeMax : -kFixedPointMagnitudeMax;
    }
    const double scaled = std::nearbyint(std::ldexp(llr, frac_bits));
    if (scaled >= static_cast<double>(kFixedPointMagnitudeMax)) {
        return kFixedPointMagnitudeMax;
    }
    if (scaled <= -static_cast<double>(kFixedPointMagnitudeMax)) {
        return -kFixedPointMagnitudeMax;
    }
    return static_cast<std::int16_t>(scaled);
}

// The one fixed-point spelling of the shared BP degree-one rule. This must be
// evaluated after the fraction-bit choice is known: at Q9.6 it is 6400, not
// the int16 storage ceiling 32767. The admitted [5, 8] band keeps 100 LLR
// representable, but routing through the ordinary quantiser also makes the
// saturation rule explicit should that band ever change.
LDPC_HOST_DEVICE inline std::int16_t fixed_point_degree_one_magnitude(
    int frac_bits) noexcept {
    return fixed_point_quantize(
        static_cast<double>(bp::degree_one_min_sum_magnitude<double>()),
        frac_bits);
}

// ---------------------------------------------------------------------------
// The transform surface, validated once at configuration
// ---------------------------------------------------------------------------

inline void validate_fixed_point_frac_bits(int frac_bits) {
    if (frac_bits < kFixedPointMinFracBits ||
        frac_bits > kFixedPointMaxFracBits) {
        LDPC_THROW(
            "fractional_bits must be in [5, 8]");
    }
}

// The quantised offset rule. An offset that rounds to zero steps would
// silently decode as plain min-sum while its configuration said otherwise,
// so it is refused, and the message names the two settings that the caller
// can raise.
inline std::int16_t fixed_point_quantize_offset(double offset,
                                                int frac_bits) {
    if (!(offset > 0.0)) {
        return std::int16_t{0};
    }
    const std::int16_t steps = fixed_point_quantize(offset, frac_bits);
    if (steps <= 0) {
        LDPC_THROW(
            "min_sum_offset quantises to zero at this message_frac_bits; "
            "raise message_frac_bits or the offset");
    }
    return steps;
}

// The same rule for the clamp: a clamp that quantises to zero would read as
// "no clamp" and let every message through.
inline std::int16_t fixed_point_quantize_clamp(double clamp,
                                               int frac_bits) {
    if (!(clamp > 0.0)) {
        return std::int16_t{0};
    }
    const std::int16_t steps = fixed_point_quantize(clamp, frac_bits);
    if (steps <= 0) {
        LDPC_THROW(
            "min_sum_clamp quantises to zero at this message_frac_bits; "
            "raise message_frac_bits or the clamp");
    }
    return steps;
}

// Q0.15 has no representation for a scale of one or above (the format's
// span is [0, 32767/32768]), so a normalisation above one is rejected rather
// than silently saturated to "almost one". Exactly one is the identity state
// and applies no multiply at all.
inline std::int16_t fixed_point_normalization_q15(double normalization) {
    if (!(normalization > 0.0)) {
        LDPC_THROW(
            "integer message precision requires a positive "
            "min_sum_normalization");
    }
    if (normalization == 1.0) {
        return std::int16_t{0};
    }
    if (normalization > 1.0) {
        LDPC_THROW(
            "integer message precision requires min_sum_normalization in "
            "(0, 1]");
    }
    const double scaled = std::nearbyint(std::ldexp(normalization, 15));
    if (scaled < 1.0) {
        LDPC_THROW(
            "min_sum_normalization quantises to zero in the Q0.15 message "
            "scale");
    }
    return static_cast<std::int16_t>(
        scaled > 32767.0 ? 32767.0 : scaled);
}

// ---------------------------------------------------------------------------
// The precision-dispatched message arithmetic
// ---------------------------------------------------------------------------
//
// The scalar oracle is one template over the message type. These helpers are
// what make that possible: at `float` and `double` every one of them is the
// oracle's float expression; at `int16_t` each is the saturating mirror of the
// vector instruction the lanes issue.

// `posterior - c2b`, the exclude-self reconstruction.
template <typename Scalar>
LDPC_HOST_DEVICE inline Scalar message_difference(Scalar lhs, Scalar rhs) noexcept {
    if constexpr (std::is_integral_v<Scalar>) {
        return fp_symmetric(fp_subs(lhs, rhs));
    } else {
        return lhs - rhs;
    }
}

// The magnitude the two-minima state folds. The int form is safe precisely
// because every value reaching it has been through message_difference()'s
// symmetric repair.
template <typename Scalar>
LDPC_HOST_DEVICE inline Scalar message_magnitude(Scalar value) noexcept {
    if constexpr (std::is_integral_v<Scalar>) {
        return value < 0 ? static_cast<Scalar>(-value) : value;
    } else {
        return std::fabs(value);
    }
}

// The two-minima seed. At int16 this is mag_max itself rather than a value
// above every magnitude: the format has no headroom above its own ceiling, so
// a genuine mag_max magnitude ties with the seed and, under the `<=` rule the
// float kernel also uses, replaces it. The oracle and the lanes agree on that
// by construction because they share this one definition.
template <typename Scalar>
LDPC_HOST_DEVICE inline Scalar message_minimum_sentinel() noexcept {
    if constexpr (std::is_integral_v<Scalar>) {
        return static_cast<Scalar>(kFixedPointMagnitudeMax);
    } else {
        return std::numeric_limits<Scalar>::max();
    }
}

// The magnitude a degree-one row emits. The float rule is FloatTraits'
// +/-100 LLR bound (numeric_limits<T>::max() would overflow a posterior that
// several such rows touch); the int rule is the same 100-LLR value already
// quantised into this run's plan. The storage ceiling is only a saturation
// policy and is not a replacement numeric rule.
template <typename Scalar>
LDPC_HOST_DEVICE inline Scalar message_degree_one_magnitude(
    const FixedPointPlan& plan) noexcept {
    if constexpr (std::is_integral_v<Scalar>) {
        return static_cast<Scalar>(plan.degree_one_magnitude);
    } else {
        (void)plan;
        return bp::degree_one_min_sum_magnitude<Scalar>();
    }
}

// Offset then normalisation, in that order, on a non-negative magnitude.
// The int form floors the offset subtraction at zero exactly as the float
// form does, then applies the Q0.15 rounding multiply; `normalization_q15`
// of zero is the identity state and issues no multiply.
template <typename Scalar>
LDPC_HOST_DEVICE inline Scalar message_offset_and_normalization(
    Scalar magnitude,
    Scalar offset,
    Scalar normalization,
    const FixedPointPlan& plan) noexcept {
    if constexpr (std::is_integral_v<Scalar>) {
        (void)normalization;
        Scalar value = magnitude;
        if (offset > 0) {
            value = fp_subs(value, offset);
            if (value < 0) {
                value = 0;
            }
        }
        if (plan.normalization_q15 != 0) {
            value = fp_mulhrs(value, plan.normalization_q15);
        }
        return value;
    } else {
        (void)plan;
        return bp::apply_offset_and_normalization<Scalar>(
            magnitude, offset, normalization);
    }
}

// The signed clamp, applied to the finished message.
template <typename Scalar>
LDPC_HOST_DEVICE inline Scalar message_clamp(Scalar value, Scalar clamp) noexcept {
    return bp::clamp_value<Scalar>(value, -clamp, clamp);
}

// The posterior update. The float form keeps its own expression exactly:
// `posterior += new_c2b - old_c2b`, whose two roundings are part of its
// contract. The int form evaluates that same ternary in int32 and
// saturates once. It must not reconstruct through a saturating subtract and
// add: saturation is non-associative, and doing so can change a later hard
// decision even though `incoming` remains the correct value for message
// generation.
template <typename Scalar>
LDPC_HOST_DEVICE inline Scalar message_advance(Scalar posterior,
                              Scalar incoming,
                              Scalar old_c2b,
                              Scalar new_c2b) noexcept {
    if constexpr (std::is_integral_v<Scalar>) {
        (void)incoming;
        return fp_adddelta(posterior, new_c2b, old_c2b);
    } else {
        (void)incoming;
        return posterior + (new_c2b - old_c2b);
    }
}

}  // namespace ldpc::ensemble_simd

#endif  // LDPC_DECODERS_BP_SHARED_BP_FIXED_POINT_HPP
