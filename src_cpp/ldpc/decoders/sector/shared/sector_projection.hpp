// shared/sector_projection.hpp
//
// Tables that map between a SectorModel's kept error mechanisms and the columns
// of the caller's model, for the CPU and CUDA decoders.
//
// The spans of OriginalParentTables borrow the model's storage and are valid
// only as long as it lives. input_to_parent_index must stay the inverse of
// SectorModel::original_index.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_PROJECTION_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_PROJECTION_HPP
#include "sector_model.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace ldpc::sector_detail {
// Inverse of the model's original_index: input parent column -> stochastic
// parent, or -1 where a deterministic column publishes its fixed bit instead.
// This is the map the gather projection form reads; original_index itself is
// the map the scatter form reads. They must stay exact inverses.
inline std::vector<int> input_to_parent_index(const SectorModel& model) {
    std::vector<int> inverse(std::size_t(model.input_parent_count()), -1);
    for (int parent = 0; parent < model.parent_count(); ++parent)
      inverse[std::size_t(model.original_index()[std::size_t(parent)])] = parent;
    return inverse;
}

// The table set that carries a stochastic parent vector back to the original
// input-parent and observable spaces. The spans borrow the model's own
// storage and are valid only while that model is.
struct OriginalParentTables {
    std::span<const int> original_index, obs_ptr, obs_ind;
    std::span<const std::uint8_t> fixed, syndrome_shift, logical_shift;
};

inline OriginalParentTables original_parent_tables(const SectorModel& model) {
    return {model.original_index(), model.obs_parent_ptr(), model.obs_parent_ind(),
            model.fixed_bits(), model.syndrome_shift(), model.logical_shift()};
}
} // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_PROJECTION_HPP
