// bp_numerics.hpp
//
// The numeric rules of BP as free functions for the CPU and CUDA: conversions
// between probability, LLR, ratio and E, their bounds, the min-sum and
// product-sum check updates with offset, normalisation and clamp, and the
// values that a repair receives. Nothing here has state, and no kernel may
// spell one of these rules again.
//
// - LLR = log(P(0)/P(1)), ratio = P(0)/P(1), E = tanh(LLR/2). LLRs add; ratios
//   multiply; products of E give the parity rule of a check.
// - FloatTraits<T> bounds the domains: probabilities to [p_min, 1-p_min],
//   ratios to [ratio_min, ratio_max]. A stored E may reach -1 or 1 through
//   rounding; the inverse map first clips it (clamp_E()).
// - min_sum_row_pair gives the one pair of transformed and clamped magnitudes
//   that a row emits. Its vector twin is bp/cpu/simd/min_sum_row_pair.hpp.
// - sanitize_handoff_llr prepares a row for a repair: NaN becomes 0, an
//   infinity the largest finite value of its sign, and a finite value stays as
//   it is.

#ifndef LDPC_DECODERS_BP_SHARED_BP_NUMERICS_HPP
#define LDPC_DECODERS_BP_SHARED_BP_NUMERICS_HPP

#include "../../../core/platform.hpp"
#include "bp_traits.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ldpc {
namespace bp {

// The algebraic zero-syndrome shortcut is only valid without evidence for a
// flipped bit. Resolve this at the channel/call boundary, before quantisation
// can erase a weak negative prior. Signed zero retains the established tie
// behaviour. Ratio-domain callers pass the neutral value one instead of zero.
template <typename T>
LDPC_HOST_DEVICE inline bool allows_zero_syndrome_shortcut(
    const T* priors, int bit_count, T neutral = T(0)) {
    for (int bit = 0; bit < bit_count; ++bit) {
        if (priors[bit] < neutral) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Zero tolerances
// ---------------------------------------------------------------------------
// Hard decisions must be deterministic even when a posterior lands exactly on
// the decision boundary. A small epsilon-derived tolerance pushes "exactly
// zero LLR" (and the ratio-domain equivalent "ratio exactly one") onto the
// `bit = 1` side, as in ldpc 2.

// The band around llr == 0 that is still treated as non-positive,
// llr_zero_tolerance<T>(), is defined in decoders/core/channel_numeric_limits.hpp
// (included through bp_traits.hpp): the channel boundary reads it too.

// Width of the band around ratio == 1 that is still treated as "bit = 1".
template <typename T>
LDPC_HOST_DEVICE constexpr T ratio_zero_tolerance() {
    return std::numeric_limits<T>::epsilon() * static_cast<T>(16);
}

// ---------------------------------------------------------------------------
// Generic clamping
// ---------------------------------------------------------------------------

// Clamp `value` into the closed interval [lo, hi].
template <typename T>
LDPC_HOST_DEVICE inline T clamp_value(T value, T lo, T hi) {
    if (value < lo) {
        return lo;
    }
    if (value > hi) {
        return hi;
    }
    return value;
}

// Symmetric magnitude clamp used by the optional min-sum/product-sum clamp
// controls. A non-positive `clamp` means "clamping disabled", matching the
// public option surface where a clamp value of 0 turns the control off.
template <typename T>
LDPC_HOST_DEVICE inline T clamp_magnitude(T value, T clamp) {
    if (clamp <= static_cast<T>(0)) {
        return value;
    }
    return clamp_value(value, -clamp, clamp);
}

// Finite stand-in for the "minimum over no other edges" in degree-1 min-sum
// rows. Mathematically that message is infinite because the single check fully
// determines its lone bit, but using numeric_limits<T>::max() can overflow when
// several such checks touch the same posterior.
template <typename T>
LDPC_HOST_DEVICE constexpr T degree_one_min_sum_magnitude() {
    return FloatTraits<T>::max_llr();
}

// The LLR bounds of the floating-point rounds, with L = max(T) / 4 and d an
// upper bound of the column degree: the check count, which a canonical H
// meets, since a column has at most one edge per row (the CUDA rounds take
// d = INT_MAX, which every plan meets, so their message bound is a
// compile-time constant). Every channel prior is
// clipped at Lp = L / 2 where it is loaded (prior_bound), and every row clips
// the two minima its check-to-bit messages are formed from at Lm = L / (2d)
// (message_bound) (a serial-vertical row summary included) before the
// offset, the normalisation and the configured clamp (skipped at 0). With
// normalisation at most one and a nonnegative offset every message is within
// Lm, so a posterior (its prior plus at most d messages) stays within
// Lp + d * Lm = L and a bit-to-check value within L + Lm; the in-place serial
// updates keep that up to rounding, a relative drift far inside the factor
// four to max(T). Posteriors and bit-to-check values are never clipped, no
// value is infinite or NaN, a run whose values stay inside the bounds is
// unchanged by them, and a NaN passes through every clip (the vector forms
// take the bound as MINPS's first operand or clip through an ordered
// compare).
template <typename T>
LDPC_HOST_DEVICE constexpr T llr_saturation() {
    return std::numeric_limits<T>::max() / static_cast<T>(4);
}

template <typename T>
LDPC_HOST_DEVICE constexpr T prior_bound() {
    return llr_saturation<T>() / static_cast<T>(2);
}

template <typename T>
LDPC_HOST_DEVICE constexpr T message_bound(int degree_bound) {
    const T degree = static_cast<T>(degree_bound > 1 ? degree_bound : 1);
    return llr_saturation<T>() / (static_cast<T>(2) * degree);
}

template <typename T>
LDPC_HOST_DEVICE inline T saturate_llr(T value, T bound) {
    return !(std::fabs(value) > bound) ? value : std::copysign(bound, value);
}

// A row minimum, a magnitude, clipped at the message bound: one MINSS, and a
// NaN passes.
template <typename T>
LDPC_HOST_DEVICE inline T clip_minimum(T magnitude, T bound) {
    return magnitude > bound ? bound : magnitude;
}

// Load `count` channel priors under the prior bound.
template <typename T>
LDPC_HOST_DEVICE inline void saturate_priors(const T* source, T* target, int count) {
    for (int i = 0; i < count; ++i) {
        target[i] = saturate_llr<T>(source[i], prior_bound<T>());
    }
}

// ---------------------------------------------------------------------------
// The repair hand-off sanitise
// ---------------------------------------------------------------------------
// Every reliability row a repair solver (OSD, LSD, a sector block solve;
// CPU and CUDA) receives passes through this one rule at the hand-off:
// NaN becomes 0 (no evidence either way), +inf becomes +bound and -inf
// becomes -bound. Every finite value passes unchanged, bit for bit (-0.0
// included), so a run whose posteriors are finite (every run the bounds
// above admit) hands over the same bytes. `bound` is the handing store's
// representable maximum: numeric_limits<T>::max() for a floating store (an
// infinity then ranks with the most reliable finite values), the dequantised
// saturation for an integer store (handoff_llr_bound(step, ceiling)).
// A row finite by construction may skip the call: the integer lanes' batch
// row (bp_repair_pipeline.hpp add_prior_residual) is a saturated code times
// the step plus the residual of a finite prior.
// The solvers' own finiteness refusals and LSD's key_cheaper NaN order stay
// behind it as the second line of defence.
template <typename T>
LDPC_HOST_DEVICE constexpr T handoff_llr_bound() {
    return std::numeric_limits<T>::max();
}

template <typename T>
LDPC_HOST_DEVICE inline T handoff_llr_bound(T dequant_step, int code_ceiling) {
    return dequant_step * static_cast<T>(code_ceiling);
}

template <typename T>
LDPC_HOST_DEVICE inline T sanitize_handoff_llr(T value, T bound) {
    if (std::isnan(value)) {
        return static_cast<T>(0);
    }
    if (std::isinf(value)) {
        return value > static_cast<T>(0) ? bound : -bound;
    }
    return value;
}

template <typename T>
LDPC_HOST_DEVICE inline T sanitize_handoff_llr(T value) {
    return sanitize_handoff_llr<T>(value, handoff_llr_bound<T>());
}

// In place over a row the hand-off owns. A read-only scan comes first (|v| <=
// max is false exactly for NaN and +-inf, and the int reduction vectorises),
// so a finite row (every row the bounds admit) is neither branched on per
// value nor written back.
template <typename T>
LDPC_HOST_DEVICE inline void sanitize_handoff_llrs(T* llrs, std::size_t count,
                                                   T bound = handoff_llr_bound<T>()) {
    int finite = 1;
    for (std::size_t i = 0; i < count; ++i) {
        finite &= std::fabs(llrs[i]) <= std::numeric_limits<T>::max();
    }
    if (finite) {
        return;
    }
    for (std::size_t i = 0; i < count; ++i) {
        llrs[i] = sanitize_handoff_llr<T>(llrs[i], bound);
    }
}

// ---------------------------------------------------------------------------
// Sign tests and hard decisions
// ---------------------------------------------------------------------------

// True when an LLR should be treated as "bit = 1" evidence. Values inside the
// zero tolerance band count as non-positive so boundary cases are stable.
template <typename T>
LDPC_HOST_DEVICE inline bool llr_is_nonpositive(T value) {
    return value <= llr_zero_tolerance<T>();
}

// Hard decision from a posterior LLR: 1 when the LLR says "bit flipped".
template <typename T>
LDPC_HOST_DEVICE inline uint8_t hard_decision_from_llr(T value) {
    return llr_is_nonpositive<T>(value) ? 1U : 0U;
}

// Hard decision from a posterior ratio. ratio <= 1 (within tolerance) means
// P(bit = 1) >= P(bit = 0), so the decision is 1.
template <typename T>
LDPC_HOST_DEVICE inline uint8_t hard_decision_from_ratio(T ratio) {
    return ratio <= static_cast<T>(1) + ratio_zero_tolerance<T>() ? 1U : 0U;
}

// ---------------------------------------------------------------------------
// Ratio-domain bounds and conversions
// ---------------------------------------------------------------------------
// All ratio values are kept inside [ratio_min, ratio_max], the interval that
// corresponds to clamping probabilities into [p_min, 1 - p_min]. This keeps
// later divisions and E-domain conversions finite.

// Smallest representable ratio: p_min / (1 - p_min), i.e. "almost surely 1".
template <typename T>
LDPC_HOST_DEVICE inline T ratio_min() {
    constexpr T p_min = FloatTraits<T>::p_min();
    return p_min / (static_cast<T>(1.0) - p_min);
}

// Largest representable ratio: (1 - p_min) / p_min, i.e. "almost surely 0".
template <typename T>
LDPC_HOST_DEVICE inline T ratio_max() {
    constexpr T p_min = FloatTraits<T>::p_min();
    return (static_cast<T>(1.0) - p_min) / p_min;
}

// Saturate a ratio into the supported [ratio_min, ratio_max] interval.
template <typename T>
LDPC_HOST_DEVICE inline T clamp_ratio(T ratio) {
    const T r_min = ratio_min<T>();
    const T r_max = ratio_max<T>();
    if (ratio < r_min) {
        return r_min;
    }
    if (ratio > r_max) {
        return r_max;
    }
    return ratio;
}

// Convert an error probability p = P(bit = 1) into a clamped ratio
// (1 - p) / p. Callers are expected to have already clamped p away from the
// exact endpoints 0 and 1 (the channel-setup code does this).
template <typename T>
LDPC_HOST_DEVICE inline T prob1_to_ratio(T p) {
    return clamp_ratio<T>((static_cast<T>(1.0) - p) / p);
}

// Convert an LLR into a clamped ratio: ratio = exp(llr).
template <typename T>
LDPC_HOST_DEVICE inline T llr_to_ratio(T llr) {
    return clamp_ratio<T>(std::exp(llr));
}

// ---------------------------------------------------------------------------
// E-domain ("soft parity") conversions
// ---------------------------------------------------------------------------
// E = (ratio - 1) / (ratio + 1) = tanh(llr / 2). Products of E values
// combine parities at a check node: the product is positive when an even
// number of inputs lean towards "1", negative when an odd number do. This is
// the ratio-domain equivalent of the tanh product rule.

// Map a (clamped) ratio into the E domain.
template <typename T>
LDPC_HOST_DEVICE inline T ratio_to_E(T ratio) {
    return (ratio - static_cast<T>(1.0)) / (ratio + static_cast<T>(1.0));
}

// Keep an E value strictly inside (-1, 1) so the inverse map stays finite.
template <typename T>
LDPC_HOST_DEVICE inline T clamp_E(T e_value) {
    const T one = static_cast<T>(1.0);
    const T margin = std::numeric_limits<T>::epsilon();
    if (e_value > one - margin) {
        return one - margin;
    }
    if (e_value < -one + margin) {
        return -one + margin;
    }
    return e_value;
}

// Map an E value back into the (clamped) ratio domain:
// ratio = (1 + E) / (1 - E).
template <typename T>
LDPC_HOST_DEVICE inline T E_to_ratio(T e_value) {
    const T clamped = clamp_E<T>(e_value);
    return clamp_ratio<T>((static_cast<T>(1.0) + clamped) / (static_cast<T>(1.0) - clamped));
}

// Keep a tanh-product strictly inside (-1, 1) so atanh stays finite. Used by
// the LLR-domain product-sum update before its `2 * atanh(...)` step.
template <typename T>
LDPC_HOST_DEVICE inline T clamp_tanh_arg(T value) {
    const T one = static_cast<T>(1);
    const T margin = std::numeric_limits<T>::epsilon();
    if (value > one - margin) {
        return one - margin;
    }
    if (value < -one + margin) {
        return -one + margin;
    }
    return value;
}

// Gallager's phi map for the LLR-domain product-sum rule:
//   phi(x) = -log(tanh(x/2)), x >= 0
// It is its own inverse in exact arithmetic, so the same guarded primitive is
// used both to accumulate incoming magnitudes and to map an exclude-self
// phi-sum back into an outgoing LLR magnitude. The guards mirror the tanh/atanh
// product path: zero magnitude maps to a large finite phi, and zero phi maps
// back to 2 atanh(1 - epsilon), through clamp_tanh_arg().
template <typename T>
LDPC_HOST_DEVICE inline T product_sum_phi(T magnitude) {
    if (magnitude <= static_cast<T>(0)) {
        return FloatTraits<T>::max_llr();
    }
    const T t = std::tanh(magnitude * static_cast<T>(0.5));
    if (t <= static_cast<T>(0)) {
        return FloatTraits<T>::max_llr();
    }
    if (t >= static_cast<T>(1)) {
        return static_cast<T>(0);
    }
    return -std::log(t);
}

template <typename T>
LDPC_HOST_DEVICE inline T product_sum_phi_inverse(T phi_value) {
    if (phi_value <= static_cast<T>(0)) {
        return static_cast<T>(2) * std::atanh(clamp_tanh_arg<T>(static_cast<T>(1)));
    }
    return product_sum_phi<T>(phi_value);
}

// ---------------------------------------------------------------------------
// Configurable message transforms
// ---------------------------------------------------------------------------
// Both check-update families expose three optional outgoing-message controls:
//
//   * offset:        subtract a constant from the magnitude (floored at 0),
//                    the classic "offset min-sum" correction;
//   * normalisation: scale the magnitude, the "normalised min-sum" knob;
//   * clamp:         saturate the final signed message (0 disables).
//
// They are applied in exactly that order. The decoder passes its configured
// values in as parameters so these functions stay stateless and shareable.

// Apply the offset (floored at zero) followed by the normalisation scale.
template <typename T>
LDPC_HOST_DEVICE inline T apply_offset_and_normalization(T magnitude, T offset, T normalization) {
    T mag = magnitude;
    if (offset > static_cast<T>(0)) {
        mag -= offset;
        if (mag < static_cast<T>(0)) {
            mag = static_cast<T>(0);
        }
    }
    return mag * normalization;
}

// Build the final signed outgoing message from a non-negative magnitude and a
// sign decision: offset, normalise, apply the sign, then optionally clamp.
template <typename T>
LDPC_HOST_DEVICE inline T finish_signed_message(T magnitude,
                                                bool negative,
                                                T offset,
                                                T normalization,
                                                T clamp) {
    const T mag = apply_offset_and_normalization<T>(magnitude, offset, normalization);
    T value = negative ? -mag : mag;
    if (clamp > static_cast<T>(0)) {
        value = clamp_value<T>(value, -clamp, clamp);
    }
    return value;
}

// ---------------------------------------------------------------------------
// The min-sum row pair (the row method)
// ---------------------------------------------------------------------------
// A min-sum row emits only two magnitudes: `on_min1` to an edge whose own
// magnitude equals the row minimum min1, and `otherwise` to every other edge.
// The row method forms both once per row (transformed and clamped) and
// each edge then selects one by equality with min1 and applies its sign. That
// is exact against finish_signed_message() per edge, for every value:
//
//   * Equality instead of an argmin id. Canonical rows name each column once,
//     so an edge sees the magnitude the row fold saw. When several edges
//     attain min1 the fold leaves min2 == min1, so both halves of the pair
//     are the same value and it does not matter which edge takes which. The
//     fold is std::min/std::max over sign-cleared magnitudes: a NaN magnitude
//     changes neither minimum and equals nothing, exactly as the argmin
//     recurrence `m <= min1 ? ... : m <= min2 ? ... : skip` ignores it.
//   * Clamp before sign. The clamp is the symmetric clamp_value(x, -c, c),
//     and clamp_value(-x, -c, c) == -clamp_value(x, -c, c) bit for bit for
//     every x (-0, +-inf and NaN included) and every normalisation (negative,
//     -0 and NaN included), so clamping the pair and then negating equals
//     negating and then clamping. No normalisation guard is needed.
//   * Degree one. A lone edge that attains min1 receives the finite
//     degree-one stand-in instead of min2 (the +MAX seed).
//   * Degree zero. A degree-zero row has no edge and forms no pair; callers
//     skip it, because its +MAX seed times a normalisation above one would
//     raise FE_OVERFLOW that no message ever carries.
//
// A clamp that is not positive disables the clamp, as on the public option
// surface; the bound is then +infinity, for which the symmetric clamp is the
// identity on every value (a finite stand-in such as the type's maximum would
// turn an infinite message finite). DirectArithmetic selects the direct BpSimd
// engine's transform order, max(m - offset, 0) applied unconditionally
// (observable through -0 and a non-positive offset); the default is
// apply_offset_and_normalization(). bp/cpu/simd/min_sum_row_pair.hpp is the
// lane-vocabulary twin the vector kernels instantiate; the two are the same
// rule and are held to each other by tests/cpp/bp_horizontal_edge_parity.cpp.

template <typename T>
struct MinSumRowPair {
    T on_min1;    // the message magnitude for an edge whose magnitude is min1
    T otherwise;  // the message magnitude for every other edge
};

// The symmetric bound of the min-sum clamp: `clamp` when positive, otherwise
// +infinity (clamping disabled).
template <typename T>
LDPC_HOST_DEVICE inline T min_sum_clamp_bound(T clamp) {
    return clamp > static_cast<T>(0) ? clamp
                                     : std::numeric_limits<T>::infinity();
}

// One half of the pair: transform a row minimum, then clamp it symmetrically.
template <typename T, bool DirectArithmetic = false>
LDPC_HOST_DEVICE inline T min_sum_row_magnitude(T magnitude,
                                                T offset,
                                                T normalization,
                                                T bound) {
    T value;
    if constexpr (DirectArithmetic) {
        const T shifted = magnitude - offset;
        value = (shifted < static_cast<T>(0) ? static_cast<T>(0) : shifted) *
                normalization;
    } else {
        value = apply_offset_and_normalization<T>(magnitude, offset,
                                                  normalization);
    }
    return clamp_value<T>(value, -bound, bound);
}

// The row's pair from its folded minima. `degree` is the row's edge count and
// must be at least one (see the degree-zero rule above).
template <typename T, bool DirectArithmetic = false>
LDPC_HOST_DEVICE inline MinSumRowPair<T> min_sum_row_pair(T min1,
                                                          T min2,
                                                          int degree,
                                                          T offset,
                                                          T normalization,
                                                          T clamp) {
    static_assert(std::numeric_limits<T>::is_iec559,
                  "min_sum_row_pair is the floating-point rule; integer rows "
                  "use the lane twin over their fixed-point vocabulary");
    const T bound = min_sum_clamp_bound<T>(clamp);
    const T excluded =
        degree <= 1 ? degree_one_min_sum_magnitude<T>() : min2;
    return {
        min_sum_row_magnitude<T, DirectArithmetic>(excluded, offset,
                                                   normalization, bound),
        min_sum_row_magnitude<T, DirectArithmetic>(min1, offset,
                                                   normalization, bound),
    };
}

}  // namespace bp
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_SHARED_BP_NUMERICS_HPP
