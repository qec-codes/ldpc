// vertical_wave.hpp
//
// The vertical wave: one shot of one ensemble member with the serial-vertical
// min-sum schedule, with several bit columns of one commuting wave in the
// vector lanes. The int16 message store runs it (vertical_wave_i16.hpp). This
// header holds the layout, its tiler and the decision whether to use it.
// BpDecoder and the float and int8 members run the two sweeps of
// vertical_sweeps.hpp.
//
// - Two columns of a wave share no check row (utils/axis_layer_plan.hpp proves
//   it), so they touch different summaries, messages and posteriors, and their
//   updates commute exactly. The order of the waves does not change.
// - Messages are stored in the order of the layout, by slot and lane, so a scan
//   loads and stores them whole. Only the rescan of a row needs another order,
//   and finds its edges through `edge_pos`.
// - The three edges of a row's summary are places within the row, packed in
//   nine bits each. The policy therefore refuses a row of more than
//   `kVerticalWaveMaxRowDegree` edges.
//
// Terms, shared with the int16 header and kernels: a lane is a bit
// column of one member, not a shot; a wave is one level of the update order,
// whose columns commute; a tile holds up to `width` columns without a common
// row, those of one wave and, in its last tile, columns of the next that fit;
// slot j is the j-th edge of each column of a tile; b2c and c2b are the
// messages from bit to check and from check to bit; the record is a row's
// summary (vertical_wave_internal.hpp); a local index is an edge's place in its
// row plus one, 0 meaning none; min1, min2 and min3 are the three smallest
// magnitudes of a row; a rescan finds them again when fewer than two of them
// can still be trusted.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_HPP

#include "node_lane_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ldpc {

class PCM;

namespace bp_simd {

// The width of every wave object: sixteen word lanes per ymm on x86-64, eight
// per 128-bit register on AArch64. LDPC_BP_SIMD_NEON is the public AArch64
// build flag, so every translation unit (the kernels, the decoder headers, the
// bindings) agrees on it.
#if defined(LDPC_BP_SIMD_NEON)
inline constexpr int kVerticalWaveWidthI16 = 8;
#else
inline constexpr int kVerticalWaveWidthI16 = 16;
#endif

// Nine bits per row-local edge index in the packed record word, stored as
// local + 1, so a row may carry at most 510 edges and still be encodable.
inline constexpr int kVerticalWaveMaxRowDegree = 510;

// The adoption gate's two measured clauses, those of the
// horizontal node-lane gate (node_lane_policy.hpp): the mean commuting wave
// must reach twice the vector width, and post-degree-sort lane padding must
// stay under the ceiling.
inline constexpr std::size_t kVerticalWaveMeanWaveWidthMultiple = 2;
inline constexpr std::size_t kVerticalWavePaddingCeilingNumerator = 13;
inline constexpr std::size_t kVerticalWavePaddingCeilingDenominator = 10;

// Stable decline reasons. Reported, never thrown: a declined route runs the
// scalar kernel and produces the same bytes.
inline constexpr const char* kVerticalWaveNotCompiledReason =
    "no vertical wave SIMD object was compiled for this architecture";
// Named the way the node lane's twin is (kNodeLaneNoRuntimeReason): the probe
// behind this sentence folds the process cap into the CPU answer, so a capped
// process on a capable host reaches it too and "the CPU does not provide" would
// be false about the machine.
inline constexpr const char* kVerticalWaveNoRuntimeReason =
    "the vertical wave backend's ISA is unavailable in this process (the CPU "
    "lacks it or LDPC_SIMD_BACKEND caps it)";
inline constexpr const char* kVerticalWaveDisabledReason =
    "the vertical wave backend is disabled by configuration";
inline constexpr const char* kVerticalWaveShapeReason =
    "the vertical wave graph or member shape is ineligible";
inline constexpr const char* kVerticalWaveRowDegreeReason =
    "a check row carries more edges than the packed row summary can index";
inline constexpr const char* kVerticalWaveMeanWaveReason =
    "the mean commuting wave is below twice the vector width";
inline constexpr const char* kVerticalWavePaddingReason =
    "post-degree-sort vertical wave padding exceeds the adoption ceiling";

// One member order's wave decomposition, tiled `width` bit columns at a time.
// A tile's lanes are pairwise row-disjoint; columns inside a wave give that
// for free, and a wave's sub-width tail tile is filled from the next wave
// only with columns that are disjoint from the ones already in it. Columns
// inside a wave are sorted by descending degree before tiling, which is what
// collapses the masked ragged tail.
struct VerticalWaveLayout {
    int width = 0;
    int wave_count = 0;
    int tile_count = 0;
    int slot_count = 0;
    // Largest slot count of any single tile; sizes the per-tile scratch.
    int max_tile_slots = 0;

    // [tile * width + lane]: the lane's bit column, -1 for a padding lane.
    std::vector<int> tile_col;
    // [tile]: lane mask of columns actually present.
    std::vector<std::uint32_t> tile_active;
    // tile -> first slot; size tile_count + 1.
    std::vector<int> tile_slot_begin;

    // [slot * width + lane]: the slot's check row, 0 on a padding lane
    // (never read: padding lanes are masked out of every gather and store).
    std::vector<int> slot_row;
    // [slot * width + lane]: the edge's row-local index plus one, the form
    // the packed record stores its argmin ids in.
    std::vector<int> slot_local_plus_one;
    // [slot]: lane mask of edge-carrying lanes.
    std::vector<std::uint32_t> slot_active;
    // [slot]: lane mask of lanes whose row has degree <= 1, which is the
    // one case message_from_summary answers with the degree-one magnitude.
    std::vector<std::uint32_t> slot_degree_one;

    // [global CSR edge id] -> its position in the slot-major b2c array
    // (slot * width + lane). The bijection that lets the minima rescan read a
    // row's edges out of a column-major message array.
    std::vector<int> edge_pos;

    // Shape facts the policy prices. `padded_lanes` counts lane slots the
    // tiling created that carry no edge.
    std::size_t total_waves = 0;
    std::size_t padded_lanes = 0;
    std::size_t real_edges = 0;
    std::size_t total_units = 0;

    // The same loss, split by cause. `padded_lanes` is one number and the two
    // cures are different, so the tiler also records which half is which:
    // `padding_lanes` are the lanes of a sub-width tail tile (a wave whose
    // column count is not a multiple of the width, whose empty lanes are
    // issued on every slot of that tile) and `degree_tail_lanes` are lanes of
    // a real column that ran out of edges before its tile's deepest column.
    // They sum to `padded_lanes` exactly, and both are functions of the
    // layout, so reading them costs nothing per shot.
    std::size_t padding_lanes = 0;
    std::size_t degree_tail_lanes = 0;
};

struct VerticalWavePolicyInput {
    bool compiled = false;
    bool runtime_available = false;
    bool enabled = true;
    // Lanes of the object that will run. Zero is refused by name.
    std::size_t vector_width = 0;
    int max_row_degree = 0;
    int bit_count = 0;
    int check_count = 0;
    std::size_t total_waves = 0;
    std::size_t padded_lanes = 0;
    std::size_t real_edges = 0;
    std::size_t total_units = 0;
};

struct VerticalWavePolicyDecision {
    bool adopt = false;
    // Reported for provenance; the gates themselves are integer.
    double mean_wave_size = 0.0;
    double lane_padding = 0.0;
    const char* decline_reason = "";
};

// Admission reads graph geometry only: wave size, lane padding and row
// degree. It does not select a route from the current syndrome.
// Pure function of the input; no CPUID, no allocation, no ordering.
VerticalWavePolicyDecision vertical_wave_policy(
    const VerticalWavePolicyInput& input) noexcept;

// The wave count of one member order on the vertical axis: the shared layer
// plan's level pass and nothing else, O(edge_count). Exposed separately
// because it is the cheap half of the tiler and it alone decides the mean-wave
// clause: a member whose waves are too small can be refused before any tile
// array is allocated, which is the common case on every non-layered order.
int vertical_wave_count(const PCM& pcm, const int* member_order);

// ISA-neutral. Tiles one member order at kVerticalWaveWidthI16, through the same
// wave decomposition, so the policy and the kernel can never disagree about the
// shape being priced. The caller declines a row above kVerticalWaveMaxRowDegree.
void build_vertical_wave_layout(const PCM& pcm,
                                const int* member_order,
                                VerticalWaveLayout& layout);

// One layout's per-round lane occupancy, in the vocabulary the horizontal
// node lane already publishes: the kernel issues one full register per tile
// per edge slot every round, so `issued` is what it does every round, `live`
// the lanes that carried an edge, and the loss splits into `padding` and
// `degree_tail` as the layout's own two fields split it. Constant time (the
// tiler summed it once), so a caller may read it inside a statistics gate
// without adding a walk to the call it counts.
ensemble_simd::NodeLaneOccupancy vertical_wave_layout_occupancy(
    const VerticalWaveLayout& layout) noexcept;

}  // namespace bp_simd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_HPP
