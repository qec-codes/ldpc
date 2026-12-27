// gpu/sector_tiles.hpp
//
// Cuts the dependency waves of a sector's schedule into tiles for the threads of a CUDA task: row tiles from the CSR
// waves, column tiles from the CSC waves. The host builds them once, at construction, from the immutable model and path
// orders. The builders hold no state of a device or a shot.
//
// The records must keep one layout across all CUDA translation units.

#pragma once
#include "../shared/sector_model.hpp"
#include "../../../utils/axis_layering.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

namespace ldpc::sector_detail {
// One task group executes a tile of independent checks: the rows of one ordered
// conflict wave that fit its lanes, each on a subgroup of 32, 16, 8 or 4 lanes
// by degree, in descending width from lane 0 (n32 rows, then n16, n8, n4), so
// every subgroup is aligned. A tile of one row uses the full-warp
// reducer. This is immutable model/path geometry.
struct alignas(16) RowTile {
    int first{}, places{};  // its rows in RowTiles::rows, its lanes in RowTiles::places
    int joins{};            // the last of its wave: the next tile's rows share columns with the wave's
    std::uint8_t n32{}, n16{}, n8{}, n4{};
    LDPC_HOST_DEVICE int count() const { return n32 + n16 + n8 + n4; }
};
// A row of a tile, its edges in the CSR arrays and the lanes that share it, read at once.
struct alignas(16) TileRow {
    int row{}, begin{}, degree{}, width{};
};
// The row tiles of a sector's paths at one task width. An entry of `places` tells four lanes which of their tile's rows
// they share; tiles with the same row counts share their entries.
struct RowTiles {
    static constexpr std::uint16_t kNoRow = 0xffff;
    std::vector<std::size_t> ptr{0};  // [paths + 1]
    std::vector<RowTile> tiles;
    std::vector<TileRow> rows;
    std::vector<std::uint16_t> places;
    std::map<std::array<std::uint8_t, 4>, int> layouts;  // the places of each set of row counts
};
// Pack each dependence wave into as few tiles as the task's lanes allow: a new
// tile starts only when the next row's subgroup no longer fits. Regrouping
// within a wave is safe because its rows have disjoint variables, and a row's
// result does not depend on its subgroup width. Empty checks need no update and
// remain represented by every local/original proof.
inline void append_row_tiles(const SectorGraph &graph, std::span<const int> order, RowTiles &out, int cooperative_threads) {
    const auto degree_of = [&](int row) { return graph.csr_ptr[row + 1] - graph.csr_ptr[row]; };
    const auto width_of = [&](int row, int edges) {  // the lanes of a row at that many edges a lane
        return std::clamp(int(std::bit_ceil(unsigned(degree_of(row) + edges - 1) / unsigned(edges))), 4, 32);
    };
    axis_layering::WaveDecomposition waves;
    std::vector<int> levels, opposite;
    axis_layering::build_wave_decomposition(graph.csr_ptr.data(), graph.csr_ind.data(), order,
                                            graph.rows, graph.columns, waves, levels, opposite);
    std::array<std::vector<int>, 4> rows;  // by subgroup width: 32, 16, 8, 4 lanes
    for (int wave = 1; wave <= waves.wave_count; ++wave) {
        for (auto &bucket : rows)
            bucket.clear();
        const auto members = std::span<const int>(waves.ordered)
                                 .subspan(waves.wave_begin[wave], waves.wave_begin[wave + 1] - waves.wave_begin[wave]);
        // A lane takes two edges of its row, and three where the task's lanes do not hold the wave at two.
        int needed = 0;
        for (const int row : members)
            if (degree_of(row)) needed += width_of(row, 2);
        const int edges = needed > cooperative_threads ? 3 : 2;
        for (const int row : members)
            if (degree_of(row)) rows[5 - std::countr_zero(unsigned(width_of(row, edges)))].push_back(row);
        RowTile tile;
        int lanes = 0;
        const auto close = [&] {
            if (tile.count() == 1) tile = RowTile{tile.first, 0, 0, 1, 0, 0, 0};
            if (const int count = tile.count()) {
                const auto [layout, fresh] =
                    out.layouts.try_emplace({tile.n32, tile.n16, tile.n8, tile.n4}, int(out.places.size()));
                if (fresh) out.places.resize(out.places.size() + std::size_t(cooperative_threads) / 4, RowTiles::kNoRow);
                tile.places = layout->second;
                auto place = out.places.begin() + tile.places;
                for (int k = 0; k < count; ++k) {
                    const int width = k < tile.n32                       ? 32
                                      : k < tile.n32 + tile.n16           ? 16
                                      : k < tile.n32 + tile.n16 + tile.n8 ? 8
                                                                          : 4;
                    out.rows[std::size_t(tile.first + k)].width = width;
                    place = std::fill_n(place, width / 4, std::uint16_t(k));
                }
                out.tiles.push_back(tile);
            }
            tile = RowTile{};
            lanes = 0;
        };
        for (int bucket = 0; bucket < 4; ++bucket) {
            const int width = 32 >> bucket;
            auto &count = bucket == 0 ? tile.n32 : bucket == 1 ? tile.n16 : bucket == 2 ? tile.n8 : tile.n4;
            for (const int row : rows[bucket]) {
                // A width's count is one byte: a 2048-lane tile closes at 255 rows of a width.
                if (lanes + width > cooperative_threads || count == std::numeric_limits<std::uint8_t>::max()) close();
                if (!tile.count()) {
                    if (out.rows.size() >= std::size_t(std::numeric_limits<int>::max()))
                        throw std::length_error("CUDA sector: row tile index overflow");
                    tile.first = int(out.rows.size());
                }
                out.rows.push_back({row, graph.csr_ptr[row], graph.csr_ptr[row + 1] - graph.csr_ptr[row]});
                lanes += width;
                ++count;
            }
        }
        close();
        if (!out.tiles.empty()) out.tiles.back().joins = 1;
    }
}
// A tile is a subset of one exact CSC dependency wave. Incidences of its
// columns are disjoint rows, so saved old-message storage never exceeds m.
struct ColumnTile {
    int columns[32]{}, saved_begin[32]{}, count{}, incidences{};
};
inline void append_column_tiles(const SectorGraph& graph, std::span<const int> order,
                         std::vector<ColumnTile>& tiles, int& saved_capacity) {
    axis_layering::WaveDecomposition waves;
    std::vector<int> levels, opposite;
    axis_layering::build_wave_decomposition(graph.csc_ptr.data(), graph.csc_row.data(), order,
        graph.columns, graph.rows, waves, levels, opposite);
    for (int wave = 1; wave <= waves.wave_count; ++wave) {
        ColumnTile tile;
        for (int index = waves.wave_begin[wave]; index < waves.wave_begin[wave + 1]; ++index) {
            const int column = waves.ordered[index];
            const int degree = graph.csc_ptr[column + 1] - graph.csc_ptr[column];
            if (!degree) continue;
            tile.columns[tile.count] = column;
            tile.saved_begin[tile.count++] = tile.incidences;
            tile.incidences += degree;
            if (tile.count == 32) {
                saved_capacity = std::max(saved_capacity, tile.incidences);
                tiles.push_back(tile); tile = ColumnTile{};
            }
        }
        if (tile.count) {
            saved_capacity = std::max(saved_capacity, tile.incidences);
            tiles.push_back(tile);
        }
    }
}
}  // namespace ldpc::sector_detail
