// channel_numeric_limits.hpp
//
// The two numeric limits the channel-prior boundary of every decoder family
// reads, and that belief propagation shares: FloatTraits<T> (the probability
// floor p_min and the conservative LLR bound) and the hard-decision band
// around llr == 0 (bp::llr_zero_tolerance). They live in decoders/core/ so
// that core/channel_llr.hpp depends on no decoder family; the BP headers
// bp/shared/bp_traits.hpp and bp/shared/bp_numerics.hpp include this file and
// keep every other numeric rule.
//
// Design constraints: host and device compilable (LDPC_HOST_DEVICE), no
// dependency beyond <limits>.
//
// Extension point: a limit belongs here only when the channel boundary itself
// reads it; a BP rule stays in bp/shared/bp_numerics.hpp.

#ifndef LDPC_DECODERS_CORE_CHANNEL_NUMERIC_LIMITS_HPP
#define LDPC_DECODERS_CORE_CHANNEL_NUMERIC_LIMITS_HPP

#include "../../core/platform.hpp"

#include <limits>

namespace ldpc {

template <typename T>
struct FloatTraits {
    // Conservative LLR bounds used when clamping or initialising extremes.
    LDPC_HOST_DEVICE static constexpr T max_llr() { return static_cast<T>(100.0); }
    // Smallest probability used when converting probabilities into LLRs or
    // ratios; defines every derived saturation bound (see bp_numerics.hpp).
    LDPC_HOST_DEVICE static constexpr T p_min() { return static_cast<T>(1e-12); }
};

namespace bp {

// Width of the band around llr == 0 that is still treated as non-positive.
template <typename T>
LDPC_HOST_DEVICE constexpr T llr_zero_tolerance() {
    return std::numeric_limits<T>::epsilon() * static_cast<T>(16);
}

}  // namespace bp
}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_CHANNEL_NUMERIC_LIMITS_HPP
