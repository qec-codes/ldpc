// shared/sector_schedule.hpp
//
// Prepares the visiting order of each path in each sector, for the CPU and CUDA decoders. An order addresses the graph
// that is really decoded, after any rewrite (sector_rewrite_plan.hpp).
//
// With path_axes, each axis draws one seeded family of orders, and a path takes the entry of its rank within its axis.
// A flooding path has no order, and its two entries stay empty. Checks and dependency waves come from the shared axis
// utilities (utils/); no arithmetic of a decode is here.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_SCHEDULE_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_SCHEDULE_HPP
#include "sector_model.hpp"
#include "sector_options.hpp"
#include "../../../utils/axis_orders.hpp"
#include "../../../utils/lane_colouring.hpp"

#include <algorithm>

namespace ldpc {
template <typename T>
std::vector<std::vector<int>> prepare_sector_orders(const SectorModel& model,
                                                    const SectorOptions<T>& options) {
    validate_sector_options(options);
    std::vector<std::vector<int>> result(static_cast<std::size_t>(options.paths) * 2U);
    if (sector_uses_flooding(options)) return result;
    // A whole model's default classes of checks fill the row lanes. A cut window, whose model names its sector, and a
    // named colouring keep the colouring's own.
    const auto refine = options.layered_colouring.strategy == SerialEnsembleColouring::Auto &&
        model.logical_sector() == -1 ? &axis_layering::fill_lanes : nullptr;
    axis_layering::WaveDecomposition waves;
    std::vector<int> unit_scratch, opposite_scratch;
    // Each path's axis and its rank among the paths on that axis (path_axes).
    std::vector<SectorAxis> axis_of;
    std::vector<int> rank_of;
    if (!options.path_axes.empty()) {
        int ranks[2] = {0, 0};
        for (const SectorAxis axis : options.path_axes) {
            axis_of.push_back(axis);
            rank_of.push_back(ranks[axis == SectorAxis::Vertical]++);
        }
    }
    for (int sector = 0; sector < 2; ++sector) {
        const auto& g = model.local_graph(sector);
        const auto incidence = [&](bool horizontal) {
            return horizontal ? axis_layering::AxisIncidence{g.csr_ptr.data(), g.csr_ind.data(),
                g.csc_ptr.data(), g.csc_row.data(), g.rows, g.columns}
                : axis_layering::AxisIncidence{g.csc_ptr.data(), g.csc_row.data(),
                g.csr_ptr.data(), g.csr_ind.data(), g.columns, g.rows};
        };
        if (!axis_of.empty()) {
            for (const bool horizontal : {true, false}) {
                const auto axis = horizontal ? SectorAxis::Horizontal : SectorAxis::Vertical;
                const int count = static_cast<int>(std::count(axis_of.begin(), axis_of.end(), axis));
                if (!count) continue;
                auto generated = axis_layering::build_path_orders(incidence(horizontal), count, options.seed,
                    sector, horizontal, options.layered, axis_layering::LayerBalance::None,
                    options.layered_colouring, refine);
                for (int path = 0; path < options.paths; ++path)
                    if (axis_of[static_cast<std::size_t>(path)] == axis)
                        result[static_cast<std::size_t>(path) * 2U + static_cast<std::size_t>(sector)] = std::move(
                            generated[static_cast<std::size_t>(rank_of[static_cast<std::size_t>(path)])]);
            }
        } else if (options.explicit_orders.empty()) {
            auto generated = axis_layering::build_path_orders(incidence(options.axis == SectorAxis::Horizontal),
                options.paths, options.seed, sector, options.axis == SectorAxis::Horizontal,
                options.layered, axis_layering::LayerBalance::None, options.layered_colouring, refine);
            for (int path = 0; path < options.paths; ++path)
                result[static_cast<std::size_t>(path) * 2U + static_cast<std::size_t>(sector)] =
                    std::move(generated[static_cast<std::size_t>(path)]);
        } else {
            for (int path = 0; path < options.paths; ++path) {
                const auto index = static_cast<std::size_t>(path) * 2U + static_cast<std::size_t>(sector);
                const auto axis = incidence(sector_path_axis(options, path, sector) == SectorAxis::Horizontal);
                const auto& order = options.explicit_orders[index];
                axis_layering::build_wave_decomposition(axis.unit_ptr, axis.unit_ind, order,
                    axis.unit_count, axis.opposite_count, waves, unit_scratch, opposite_scratch);
                result[index] = order;
            }
        }
    }
    return result;
}
} // namespace ldpc
#endif
