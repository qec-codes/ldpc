// bp_traits.hpp
//
// FloatTraits<T> under the path that BP code includes: the bounds of
// probabilities and ratios, defined in decoders/core/channel_numeric_limits.hpp
// for every family. A numeric constant that both the CPU and the CUDA code of
// BP need goes here.
//
// A bound does not mean that every schedule clamps its posterior to it, nor
// that two schedules or backends give the same bytes.

#ifndef LDPC_DECODERS_BP_SHARED_BP_TRAITS_HPP
#define LDPC_DECODERS_BP_SHARED_BP_TRAITS_HPP

#include "../../../core/platform.hpp"
#include "../../core/channel_numeric_limits.hpp"

#endif  // LDPC_DECODERS_BP_SHARED_BP_TRAITS_HPP
