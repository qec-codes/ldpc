// shared/sector_interface_approx.hpp
//
// Tables of the approximate interface rule, SectorInterfaceRule::MinSum, for single shots: the first-cycle messages
// that leave one member out (MinSumGroupLanes), laid out as in sector_group_lanes.hpp. The kernels that read them are
// in simd/sector_kernels.inc.
//
// A further approximate rule adds its tables here and its kernels beside the min-sum ones.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_INTERFACE_APPROX_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_INTERFACE_APPROX_HPP

#include "sector_group_lanes.hpp"
#include "sector_initial_priors.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ldpc::sector_detail {

// The all-groups route of the min-sum rule: the rule-neutral lane layout
// (sector_group_lanes.hpp) with MinSum's cycle-0 exclusions of the other
// members' priors (prepare_minsum_initial_priors) in its member order, the
// signs as lane bits per member row.
template <typename T>
struct MinSumGroupLanes {
    GroupLanes<T> lanes;
    std::vector<T> excl_mag;               // member blocks
    std::vector<std::uint16_t> excl_neg;   // [member rows]
};

template <typename T>
inline MinSumGroupLanes<T> prepare_minsum_group_lanes(int columns, const int* group_ptr, const int* group_parent,
                                                      const double* lambda, int parents, T cap) {
    std::vector<T> alpha(static_cast<std::size_t>(columns));
    std::vector<T> magnitude(static_cast<std::size_t>(parents), std::numeric_limits<T>::infinity());
    std::vector<std::uint8_t> negative(static_cast<std::size_t>(parents), 0U);
    prepare_minsum_initial_priors<T>(columns, group_ptr, group_parent, lambda, cap, alpha.data(),
                                     magnitude.data(), negative.data());
    MinSumGroupLanes<T> b;
    b.lanes = prepare_group_lanes<T>(columns, group_ptr, group_parent, lambda);
    b.excl_mag = b.lanes.member_order(magnitude.data());
    b.excl_neg = b.lanes.member_row_bits(negative.data());
    return b;
}

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_INTERFACE_APPROX_HPP
