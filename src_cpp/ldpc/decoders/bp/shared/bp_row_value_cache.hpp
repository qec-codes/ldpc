// bp_row_value_cache.hpp
//
// The value rule: a min-sum check row as its two smallest magnitudes and a sign
// parity, without the edges that hold them. The scalar layered rows
// (bp/cpu/simd/layered_scalar_impl.inc) fold their magnitudes with it, and the
// incremental cache of the CUDA sector kernel
// (sector/shared/sector_vertical_cache.hpp) updates its records with it.
//
// - Equal magnitudes count one by one, so a tie leaves min2 == min1.
// - An edge of magnitude min1 gets min2 and every other edge min1.

#ifndef LDPC_DECODERS_BP_SHARED_BP_ROW_VALUE_CACHE_HPP
#define LDPC_DECODERS_BP_SHARED_BP_ROW_VALUE_CACHE_HPP

#include "../../../core/platform.hpp"

namespace ldpc {
namespace bp {

// Fold one magnitude into (min1, min2): std::min / std::max, in exactly this
// operand order, so a NaN magnitude changes neither minimum.
template <typename T>
LDPC_HOST_DEVICE inline void value_row_fold(T& min1, T& min2, T magnitude) {
    const T higher = (magnitude < min1) ? min1 : magnitude;
    min2 = (higher < min2) ? higher : min2;
    min1 = (magnitude < min1) ? magnitude : min1;
}

// One edge of the row changes from magnitude `old_magnitude` (negative flag
// `old_negative`) to `new_magnitude` (`new_negative`). Returns false when the
// old magnitude was a minimum and moved, i.e. the caller must rescan the row
// (the parity is then left for the rescan to rebuild); otherwise the summary
// is updated in O(1) and true is returned.
template <typename T, typename P>
LDPC_HOST_DEVICE inline bool value_row_replace(T& min1,
                                               T& min2,
                                               P& parity,
                                               T old_magnitude,
                                               P old_negative,
                                               T new_magnitude,
                                               P new_negative) {
    const bool unchanged = old_magnitude == new_magnitude;
    if (!unchanged && (old_magnitude == min1 || old_magnitude == min2)) {
        return false;
    }
    parity = static_cast<P>(parity ^ old_negative ^ new_negative);
    if (!unchanged) {
        value_row_fold<T>(min1, min2, new_magnitude);
    }
    return true;
}

}  // namespace bp
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_SHARED_BP_ROW_VALUE_CACHE_HPP
