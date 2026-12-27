// channel_llr.hpp
//
// The conversions from channel priors to log-likelihood ratios (LLRs), shared
// by every decoder family.
//
// - One clamp on every matrix route: a probability p becomes log((1 - p) / p)
//   after p is clamped into [p_min, U], where U is bsc_prob_upper_bound<T>(),
//   just below one half. So p = 0, p = 1 and p > 1/2 are accepted, the prior
//   stays finite, and every schedule at every precision reads it as "not
//   flipped". Integer lanes and integer repair owners evaluate the clamp in
//   double. Fix it here, never at a caller.
// - Sector passing keeps its own meaning (sector/shared/sector_model.hpp): p in
//   [0, 1], where 0 and 1 are fixed.
// - A bulk conversion checks its whole input before it writes the caller's
//   scratch.

#ifndef LDPC_DECODERS_CORE_CHANNEL_LLR_HPP
#define LDPC_DECODERS_CORE_CHANNEL_LLR_HPP

#include "../../core/error.hpp"
#include "channel_models.hpp"
#include "channel_numeric_limits.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace ldpc {

namespace channel_detail {

inline constexpr bool matches_bit_count(std::size_t size, int bits) noexcept {
    return bits >= 0 && size == static_cast<std::size_t>(bits);
}

// The largest probability a clamp of the documented form
// `bound - p_min` may produce, forced to stay strictly below `bound`.
//
// `p_min` is 1e-12 in every T, which is fine in float64 but is far below the
// float32 spacing at the bounds this codebase clamps to: 6.0e-8 at 0.5 and
// 1.2e-7 at 1.0. So `0.5f - 1e-12f` rounds to exactly 0.5f and
// `1.0f - 1e-12f` to exactly 1.0f: the plain clamp is a no-op in float32.
//
// For the LLR path that is a hard-decision divergence:
// p >= 0.5 would give log(0.5/0.5) = +0.0f, which the strict rule
// negative_sign(v) = (v <= 0) reads as "flipped" (the opposite bit from
// float64's ~4e-12 positive LLR). Stepping to the next representable value
// below the bound keeps the documented contract ("never claims a bit is
// more likely flipped than not") in both precisions.
//
// float64 is unaffected: `bound - p_min` is already strictly below `bound`
// there, so the branch is not taken and every existing value is bit-identical.
template <typename T>
inline T clamp_bound_strictly_below(T bound) {
    constexpr T p_min = FloatTraits<T>::p_min();
    const T candidate = bound - p_min;
    return candidate < bound
               ? candidate
               : std::nextafter(bound, static_cast<T>(0));
}

// The LLR clamp's upper bound: clamp_bound_strictly_below(0.5), stepped down
// until log((1 - p) / p) lies above the flooding schedules' hard-decision band
// (bp::llr_zero_tolerance, llr <= 16 * epsilon reads "flipped"). The serial
// schedules' strict `v <= 0` rule reads any positive prior as not flipped;
// without the step float32's bound nextafter(0.5, 0) gives a prior of 1.2e-7,
// inside its 1.9e-6 band, so the flooding schedules alone would read a clamped
// p as flipped. float32 steps to 0.5 - 17 ulps, so the sixteen float32 values
// in (0.5 - 17 ulps, 0.5), whose priors lie inside the band, clamp with p >=
// 1/2; every p below the bound keeps its prior. float64's 0.5 - p_min prior
// (4e-12) already clears its 3.6e-15 band, so float64 is bit-identical.
template <typename T>
inline T bsc_prob_upper_bound() {
    T upper = clamp_bound_strictly_below(static_cast<T>(0.5));
    while (!(std::log((static_cast<T>(1.0) - upper) / upper) >
             bp::llr_zero_tolerance<T>())) {
        upper = std::nextafter(upper, static_cast<T>(0));
    }
    return upper;
}

// Convert a probability already proven finite. Bulk callers validate the
// complete vector first for strong exception safety and avoid repeating the
// same finite check inside the transform loop.
template <typename T>
inline T bsc_prob_to_llr_prevalidated(T p) {
    constexpr T p_min = FloatTraits<T>::p_min();
    static const T upper = bsc_prob_upper_bound<T>();
    if (p < p_min) {
        p = p_min;
    }
    if (p > upper) {
        p = upper;
    }
    return std::log((static_cast<T>(1.0) - p) / p);
}

}  // namespace channel_detail

// Convert one binary-symmetric-channel crossover probability into a channel
// LLR. p is clamped into [p_min, U] (p_min = FloatTraits<T>::p_min()); U is
// channel_detail::bsc_prob_upper_bound<T>(): 0.5 - p_min in float64 and
// 0.5 - 17 ulps in float32, the greatest value below one half whose prior
// every schedule reads as not flipped.
template <typename T>
inline T bsc_prob_to_llr(T p) {
    if (!std::isfinite(static_cast<double>(p))) {
        LDPC_THROW("channel probabilities must be finite");
    }
    return channel_detail::bsc_prob_to_llr_prevalidated(p);
}

namespace channel_detail {

template <typename T>
inline void validate_finite_values(const std::vector<T>& values,
                                   const char* message) {
    for (T value : values) {
        if (!std::isfinite(static_cast<double>(value))) {
            LDPC_THROW(message);
        }
    }
}

template <typename T>
inline void validate_finite_llrs(const std::vector<T>& llrs) {
    validate_finite_values(llrs, "channel LLR values must be finite");
}

template <typename T>
inline void validate_finite_channel_probabilities(
    const std::vector<T>& probabilities) {
    validate_finite_values(probabilities,
                           "channel probabilities must be finite");
}

// Resolve one generic request channel without copying an existing LLR vector.
// `bsc_scratch` belongs to the decoder instance (and therefore to one worker
// clone); callers should pre-size it at construction so decode-time conversion
// does not allocate.
template <typename T>
inline const std::vector<T>& resolve_request_llrs(
    const ChannelModel<T>& channel,
    int bit_count,
    std::vector<T>& bsc_scratch) {
    if (const auto* llr_channel = std::get_if<LlrChannel<T>>(&channel)) {
        if (!matches_bit_count(llr_channel->llrs.size(), bit_count)) {
            LDPC_THROW("LlrChannel size does not match bit_count");
        }
        validate_finite_llrs(llr_channel->llrs);
        return llr_channel->llrs;
    }
    const auto& bsc = std::get<BinarySymmetricChannel<T>>(channel);
    if (!matches_bit_count(bsc.probabilities.size(), bit_count)) {
        LDPC_THROW("BinarySymmetricChannel size does not match bit_count");
    }
    validate_finite_channel_probabilities(bsc.probabilities);
    if (!matches_bit_count(bsc_scratch.size(), bit_count)) {
        bsc_scratch.resize(static_cast<size_t>(bit_count));
    }
    for (int bit = 0; bit < bit_count; ++bit) {
        bsc_scratch[static_cast<size_t>(bit)] =
            bsc_prob_to_llr_prevalidated<T>(
                bsc.probabilities[static_cast<size_t>(bit)]);
    }
    return bsc_scratch;
}

// The one integer image of a prior weight, which the gate and the descent of
// the LSD refinement read on every backend. Sums and comparisons over it are
// exact and do not depend on the order of summation. It is computed on the
// host; a device receives the integers.
//
// The fixed-point image of a prior weight: llround(w * 2^20), clamped to
// [-2^31, 2^31] units (2048 weight units either way, far outside any real
// prior). NaN and +infinity take the upper clamp, -infinity the lower. With at
// most 2^31 columns a sum stays inside 2^62, so int64 sums never overflow.
inline std::int64_t fixed_prior_weight(double weight) noexcept {
    constexpr double kScale = 1048576.0;      // 2^20
    constexpr double kClamp = 2147483648.0;   // 2^31
    const double scaled = weight * kScale;
    if (!(scaled < kClamp)) return static_cast<std::int64_t>(kClamp);
    if (scaled <= -kClamp) return -static_cast<std::int64_t>(kClamp);
    return static_cast<std::int64_t>(std::llround(scaled));
}

// fixed_prior_weight over a weight array (a sector's group priors).
inline std::vector<std::int64_t> fixed_prior_weights(std::span<const double> weights) {
    std::vector<std::int64_t> fixed(weights.size());
    for (std::size_t bit = 0; bit < weights.size(); ++bit) fixed[bit] = fixed_prior_weight(weights[bit]);
    return fixed;
}

// fixed_prior_weight of log((1 - p) / p), taken in double on the probability
// read into [0, 1], as every owner accepts it (a channel probability of 0 is
// +infinity, the upper clamp; 1 and above is -infinity, the lower; a negative
// one weighs as 0). A positive probability whose ratio overflows takes
// log1p(-p) - log(p), its finite log odds, so it never costs as much as an
// impossible event.
template <typename T>
inline std::vector<std::int64_t> fixed_prior_weights_from_probs(std::span<const T> probabilities) {
    std::vector<std::int64_t> fixed(probabilities.size());
    for (std::size_t bit = 0; bit < probabilities.size(); ++bit) {
        const double given = static_cast<double>(probabilities[bit]);
        const double p = given < 0.0 ? 0.0 : given > 1.0 ? 1.0 : given;  // NaN is refused before (finite priors)
        const double ratio = (1.0 - p) / p;
        fixed[bit] = fixed_prior_weight(p > 0.0 && std::isinf(ratio) ? std::log1p(-p) - std::log(p)
                                                                     : std::log(ratio));
    }
    return fixed;
}

// fixed_prior_weight of each LLR as given (an owner whose channel is LLRs).
template <typename T>
inline std::vector<std::int64_t> fixed_prior_weights_from_llrs(std::span<const T> llrs) {
    std::vector<std::int64_t> fixed(llrs.size());
    for (std::size_t bit = 0; bit < llrs.size(); ++bit) fixed[bit] = fixed_prior_weight(static_cast<double>(llrs[bit]));
    return fixed;
}

// Stores unchecked LLRs in `target`, as many as both hold, each within +-bound,
// and returns whether one is negative. NaN fails the comparison, so it takes the bound.
// One pass, which vectorises: one selection a value, a flag as wide as one.
template <typename Source, typename T>
inline bool load_bounded_llrs(std::span<const Source> source, std::span<T> target, T bound) noexcept {
    using Flag = std::conditional_t<sizeof(T) == sizeof(std::uint32_t), std::uint32_t, std::uint64_t>;
    const std::size_t count = source.size() < target.size() ? source.size() : target.size();
    Flag negative = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const T value = static_cast<T>(source[i]);
        const T stored = std::fabs(value) < bound ? value : std::copysign(bound, value);
        target[i] = stored;
        negative |= static_cast<Flag>(stored < T(0));
    }
    return negative != 0;
}

// `current` after load_bounded_llrs().
template <typename Source, typename T>
inline std::vector<T> with_bounded_llrs(std::vector<T> current, std::span<const Source> source, T bound) {
    load_bounded_llrs(source, std::span<T>(current), bound);
    return current;
}

// The error probability 1 / (1 + exp(llr)) of each finite LLR.
template <typename T>
inline std::vector<T> probs_from_llrs(const std::vector<T>& llrs) {
    std::vector<T> probs(llrs.size());
    for (std::size_t bit = 0; bit < llrs.size(); ++bit) {
        const double odds = std::exp(-std::fabs(static_cast<double>(llrs[bit])));
        probs[bit] = static_cast<T>((llrs[bit] < T(0) ? 1.0 : odds) / (1.0 + odds));
    }
    return probs;
}

}  // namespace channel_detail

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_CHANNEL_LLR_HPP
