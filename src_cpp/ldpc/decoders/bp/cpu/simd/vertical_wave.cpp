// vertical_wave.cpp
//
// The tiler of vertical_wave.hpp and the decision whether to use the wave.
// Compiled for the baseline instruction set. The two stay together here, so
// that the shape that is priced is the shape that runs.

#include "vertical_wave.hpp"

#include "../../../../core/pcm.hpp"
#include "../../../../utils/axis_layer_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ldpc {
namespace bp_simd {

VerticalWavePolicyDecision vertical_wave_policy(
    const VerticalWavePolicyInput& input) noexcept {
    VerticalWavePolicyDecision decision;
    if (!input.enabled) {
        decision.decline_reason = kVerticalWaveDisabledReason;
        return decision;
    }
    if (!input.compiled) {
        decision.decline_reason = kVerticalWaveNotCompiledReason;
        return decision;
    }
    if (!input.runtime_available) {
        decision.decline_reason = kVerticalWaveNoRuntimeReason;
        return decision;
    }
    if (input.bit_count <= 0 || input.check_count <= 0 ||
        input.real_edges == 0 || input.total_waves == 0 ||
        input.vector_width == 0) {
        decision.decline_reason = kVerticalWaveShapeReason;
        return decision;
    }
    if (input.max_row_degree > kVerticalWaveMaxRowDegree) {
        decision.decline_reason = kVerticalWaveRowDegreeReason;
        return decision;
    }

    decision.mean_wave_size = static_cast<double>(input.total_units) /
                              static_cast<double>(input.total_waves);
    decision.lane_padding =
        static_cast<double>(input.real_edges + input.padded_lanes) /
        static_cast<double>(input.real_edges);

    // Clause one, integer: mean commuting wave >= twice the vector width.
    if (input.total_units < kVerticalWaveMeanWaveWidthMultiple *
                                input.vector_width * input.total_waves) {
        decision.decline_reason = kVerticalWaveMeanWaveReason;
        return decision;
    }
    // Clause two, exact rational so the gate cannot drift with the compiler's
    // floating-point model: (real + padded) / real <= 13 / 10.
    if ((input.real_edges + input.padded_lanes) *
            kVerticalWavePaddingCeilingDenominator >
        input.real_edges * kVerticalWavePaddingCeilingNumerator) {
        decision.decline_reason = kVerticalWavePaddingReason;
        return decision;
    }
    decision.adopt = true;
    return decision;
}

namespace {

// The plan + level pass both entry points below share. A fresh plan per call:
// the colouring is lazy, so this costs one transpose and one O(edge_count)
// pass and never a DSATUR.
axis_layering::WaveDecomposition decompose(
    const PCM& pcm,
    const int* member_order,
    std::shared_ptr<const axis_layering::AxisLayerPlan>& out_plan) {
    out_plan = axis_layering::AxisLayerPlan::build(pcm, /*horizontal=*/false);
    axis_layering::WaveDecomposition waves;
    std::vector<int> unit_scratch;
    std::vector<int> opposite_scratch;
    out_plan->wave_decomposition(
        std::span<const int>(member_order,
                             static_cast<std::size_t>(pcm.bit_count)),
        waves, unit_scratch, opposite_scratch);
    return waves;
}

}  // namespace

int vertical_wave_count(const PCM& pcm, const int* member_order) {
    if (pcm.bit_count == 0 || member_order == nullptr) {
        return 0;
    }
    std::shared_ptr<const axis_layering::AxisLayerPlan> plan;
    return decompose(pcm, member_order, plan).wave_count;
}

void build_vertical_wave_layout(const PCM& pcm,
                                const int* member_order,
                                VerticalWaveLayout& layout) {
    constexpr int width = kVerticalWaveWidthI16;
    const std::size_t lanes = static_cast<std::size_t>(width);
    layout = VerticalWaveLayout{};
    layout.width = width;
    layout.tile_slot_begin.push_back(0);
    if (pcm.bit_count == 0) {
        return;
    }
    if (member_order == nullptr) {
        LDPC_THROW("the vertical wave layout needs a member order");
    }

    // The shared layer plan's wave decomposition: the same level pass the
    // trace fingerprint hashes and the node-lane tiler groups by, so the tile
    // boundaries and the published trace cannot drift. O(edge_count); no
    // conflict graph and nothing resembling H^T*H is built. Columns that land
    // in one wave are pairwise row-disjoint, which is the whole safety
    // argument for the adoption rule below.
    std::shared_ptr<const axis_layering::AxisLayerPlan> plan;
    axis_layering::WaveDecomposition waves = decompose(pcm, member_order, plan);

    const std::vector<int>& csc_ptr = plan->csc_ptr();
    const std::vector<int>& csc_ind = plan->csc_ind();
    const std::vector<int>& csc_edge = plan->csc_edge();
    const auto degree_of = [&csc_ptr](int column) {
        return csc_ptr[static_cast<std::size_t>(column) + 1U] -
               csc_ptr[static_cast<std::size_t>(column)];
    };

    // Inside a wave, sort by descending column degree before tiling. Mandatory:
    // it is what collapses the masked ragged tail, and it stays
    // deterministic because the sort is stable over the member's own order.
    std::vector<int>& ordered = waves.ordered;
    for (int wave = 1; wave <= waves.wave_count; ++wave) {
        const auto begin = ordered.begin() +
                           static_cast<std::ptrdiff_t>(
                               waves.wave_begin[static_cast<std::size_t>(wave)]);
        const auto end =
            ordered.begin() +
            static_cast<std::ptrdiff_t>(
                waves.wave_begin[static_cast<std::size_t>(wave) + 1U]);
        std::stable_sort(begin, end, [&](int left, int right) {
            return degree_of(left) > degree_of(right);
        });
    }

    layout.wave_count = waves.wave_count;
    layout.total_waves = static_cast<std::size_t>(waves.wave_count);
    layout.total_units = static_cast<std::size_t>(pcm.bit_count);
    layout.real_edges = static_cast<std::size_t>(pcm.edge_count);
    layout.edge_pos.assign(static_cast<std::size_t>(pcm.edge_count), -1);

    // What a tile requires is that its lanes are pairwise row-disjoint, which
    // is what makes the record scatter conflict-free with no conflict
    // detection at all. Columns of one wave satisfy it by construction, so
    // `width` columns at a time inside a wave is the base layout.
    //
    // Cross-wave tail packing fills the one place that leaves empty, exactly
    // as the horizontal node lane's tiler fills it. Cutting a wave into
    // consecutive chunks leaves exactly one sub-width tile per wave, and its
    // empty lanes are pure padding: the kernel issues them on every slot of
    // that tile and they carry nothing. A column of the next wave may fill one
    // when it is row-disjoint from the columns already in the tile, and then
    // the tile is pairwise disjoint like every other.
    //
    // The iteration stays exact, for a reason the level pass itself gives. A
    // wave-w column that conflicts with the moved column must precede it in
    // the member order (otherwise the moved column's own level would not be
    // w+1), so it lies in an earlier tile of wave w and has already committed
    // its row summaries by the time this tile runs; and the moved column is
    // row-disjoint from every other column of its own wave by definition, so
    // nothing it displaced reads a summary it has not written. Outputs are
    // byte-identical; only the lane occupancy changes.
    //
    // A candidate deeper than the tail tile's own deepest column is refused: a
    // tile issues `width` lanes for as many slots as its deepest column has
    // edges, so one deeper lane makes every other lane of the tile pay for it.
    // The last wave has no next wave, so its tail tile keeps its padding; that
    // residual is one tile per member.
    std::vector<std::uint8_t> packed_away(
        static_cast<std::size_t>(pcm.bit_count), 0U);
    std::vector<int> tile_cols_buffer(lanes, -1);
    std::vector<int> row_stamp(static_cast<std::size_t>(pcm.check_count), -1);
    int stamp = 0;
    const auto mark_rows = [&](int column, int value) {
        for (int entry = csc_ptr[static_cast<std::size_t>(column)];
             entry < csc_ptr[static_cast<std::size_t>(column) + 1U]; ++entry) {
            row_stamp[static_cast<std::size_t>(
                csc_ind[static_cast<std::size_t>(entry)])] = value;
        }
    };
    for (int wave = 1; wave <= waves.wave_count; ++wave) {
        const int wave_first = waves.wave_begin[static_cast<std::size_t>(wave)];
        const int wave_last =
            waves.wave_begin[static_cast<std::size_t>(wave) + 1U];
        int cursor = wave_first;
        while (cursor < wave_last) {
            int tile_columns = 0;
            while (cursor < wave_last && tile_columns < width) {
                const int column = ordered[static_cast<std::size_t>(cursor++)];
                if (!packed_away[static_cast<std::size_t>(column)]) {
                    tile_cols_buffer[static_cast<std::size_t>(
                        tile_columns++)] = column;
                }
            }
            if (tile_columns == 0) {
                continue;
            }
            if (tile_columns < width && wave < waves.wave_count) {
                const int next_first =
                    waves.wave_begin[static_cast<std::size_t>(wave) + 1U];
                const int next_last =
                    waves.wave_begin[static_cast<std::size_t>(wave) + 2U];
                ++stamp;
                int ceiling = 0;
                for (int lane = 0; lane < tile_columns; ++lane) {
                    const int column =
                        tile_cols_buffer[static_cast<std::size_t>(lane)];
                    ceiling = std::max(ceiling, degree_of(column));
                    mark_rows(column, stamp);
                }
                for (int scan = next_first;
                     scan < next_last && tile_columns < width; ++scan) {
                    const int column = ordered[static_cast<std::size_t>(scan)];
                    if (packed_away[static_cast<std::size_t>(column)] ||
                        degree_of(column) > ceiling) {
                        continue;
                    }
                    bool disjoint = true;
                    for (int entry = csc_ptr[static_cast<std::size_t>(column)];
                         entry < csc_ptr[static_cast<std::size_t>(column) + 1U];
                         ++entry) {
                        if (row_stamp[static_cast<std::size_t>(
                                csc_ind[static_cast<std::size_t>(entry)])] ==
                            stamp) {
                            disjoint = false;
                            break;
                        }
                    }
                    if (!disjoint) {
                        continue;
                    }
                    mark_rows(column, stamp);
                    packed_away[static_cast<std::size_t>(column)] = 1U;
                    tile_cols_buffer[static_cast<std::size_t>(
                        tile_columns++)] = column;
                }
                // A tile's slot loop is bounded by its deepest column, so keep
                // this one descending like every other.
                std::stable_sort(
                    tile_cols_buffer.begin(),
                    tile_cols_buffer.begin() +
                        static_cast<std::ptrdiff_t>(tile_columns),
                    [&](int left, int right) {
                        return degree_of(left) > degree_of(right);
                    });
            }
            int max_degree = 0;
            std::uint32_t tile_active = 0;
            for (std::size_t lane = 0; lane < lanes; ++lane) {
                const int column =
                    static_cast<int>(lane) < tile_columns
                        ? tile_cols_buffer[lane]
                        : -1;
                layout.tile_col.push_back(column);
                if (column >= 0) {
                    tile_active |= std::uint32_t{1} << lane;
                    max_degree = std::max(max_degree, degree_of(column));
                }
            }
            const auto slots = static_cast<std::size_t>(layout.slot_count) + static_cast<std::size_t>(max_degree);
            if (!ensemble_simd::lane_positions_fit(slots, lanes))
                LDPC_THROW("the vertical wave layout exceeds the int edge position range");
            layout.tile_active.push_back(tile_active);
            for (int slot = 0; slot < max_degree; ++slot) {
                std::uint32_t active = 0;
                std::uint32_t degree_one = 0;
                for (std::size_t lane = 0; lane < lanes; ++lane) {
                    const int column =
                        static_cast<int>(lane) < tile_columns
                            ? tile_cols_buffer[lane]
                            : -1;
                    const int degree = column < 0 ? 0 : degree_of(column);
                    if (slot >= degree) {
                        // It is never gathered, scattered or stored.
                        layout.slot_row.push_back(0);
                        layout.slot_local_plus_one.push_back(0);
                        continue;
                    }
                    const std::size_t entry = static_cast<std::size_t>(
                        csc_ptr[static_cast<std::size_t>(column)] + slot);
                    const int row = csc_ind[entry];
                    const int edge = csc_edge[entry];
                    const int row_start =
                        pcm.csr_ptr[static_cast<std::size_t>(row)];
                    const int row_degree =
                        pcm.csr_ptr[static_cast<std::size_t>(row) + 1U] -
                        row_start;
                    layout.slot_row.push_back(row);
                    layout.slot_local_plus_one.push_back(edge - row_start + 1);
                    layout.edge_pos[static_cast<std::size_t>(edge)] =
                        layout.slot_count * width + static_cast<int>(lane);
                    active |= std::uint32_t{1} << lane;
                    if (row_degree <= 1) {
                        degree_one |= std::uint32_t{1} << lane;
                    }
                }
                layout.slot_active.push_back(active);
                layout.slot_degree_one.push_back(degree_one);
                ++layout.slot_count;
            }
            // The two halves of this tile's loss, summed as the tile
            // is built: the absent lanes cost the tile's
            // whole slot depth, and a present column costs the slots between
            // its own degree and the tile's deepest.
            layout.padding_lanes +=
                static_cast<std::size_t>(width - tile_columns) *
                static_cast<std::size_t>(max_degree);
            for (int lane = 0; lane < tile_columns; ++lane) {
                layout.degree_tail_lanes += static_cast<std::size_t>(
                    max_degree -
                    degree_of(
                        tile_cols_buffer[static_cast<std::size_t>(lane)]));
            }
            layout.max_tile_slots = std::max(layout.max_tile_slots, max_degree);
            ++layout.tile_count;
            layout.tile_slot_begin.push_back(layout.slot_count);
        }
    }

    // Padding accounting for the policy: lane slots the tiling created that
    // carry no edge. The split above is the
    // same quantity by cause, so the tiler
    // checks that identity here.
    layout.padded_lanes =
        static_cast<std::size_t>(layout.slot_count) * lanes -
        static_cast<std::size_t>(pcm.edge_count);
    if (layout.padding_lanes + layout.degree_tail_lanes !=
        layout.padded_lanes) {
        LDPC_THROW(
            "the vertical wave layout's padding split does not sum to its "
            "padded lane count");
    }
}

ensemble_simd::NodeLaneOccupancy vertical_wave_layout_occupancy(
    const VerticalWaveLayout& layout) noexcept {
    ensemble_simd::NodeLaneOccupancy occupancy;
    if (layout.width <= 0) {
        return occupancy;
    }
    occupancy.issued = static_cast<std::uint64_t>(layout.slot_count) *
                       static_cast<std::uint64_t>(layout.width);
    occupancy.live = static_cast<std::uint64_t>(layout.real_edges);
    occupancy.padding = static_cast<std::uint64_t>(layout.padding_lanes);
    occupancy.degree_tail =
        static_cast<std::uint64_t>(layout.degree_tail_lanes);
    return occupancy;
}

}  // namespace bp_simd
}  // namespace ldpc
