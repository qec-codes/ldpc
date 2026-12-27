// horizontal_wave.cpp
//
// The part of horizontal_wave.hpp that needs no vector instructions: the layout
// handle, the width, the capability checks, the decision whether to use it, the
// start of a shot and the call of a round. Compiled for the baseline
// instruction set.
//
// The tiler, the cost model and the rounds are the node lane's
// (node_lane_backend.hpp), which the ensemble runs too. This file adds only the
// driver for a single decoder. The ensemble's own driver cannot serve, because
// it walks a set of members and publishes through an ensemble record.

#include "horizontal_wave.hpp"

#include "../../../../core/pcm.hpp"
#include "../../../../utils/axis_layering.hpp"
#include "node_lane_backend_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace ldpc {
namespace bp_simd {

// The layout handle is the node-lane tiler's output. Declared incomplete in the
// header so a private node-lane type does not leak into bp_decoder.hpp, and
// defined here, where the `shared_ptr`'s deleter is captured.
struct HorizontalWaveLayout {
    ensemble_simd::detail::NodeLaneLayout tiles;
};

struct HorizontalWaveStateF32::Impl {
    // [slot * width + lane]: the slot-major check-to-bit slab.
    ensemble_simd::detail::AlignedVector<float> c2b;
    // [tile-local slot * width + lane]: pass-one gathered posterior, sized
    // from the largest tile and reused by every tile of every round.
    ensemble_simd::detail::AlignedVector<float> pass_one_posterior;
    // [tile]: syndrome lane mask, rebuilt once per shot.
    std::vector<std::uint32_t> tile_syndrome;
    // Rounds run since the last `begin_shot`. Zero selects the load-elided
    // kernel, and only zero: see the header's slab note.
    int rounds_run = 0;
};

HorizontalWaveStateF32::HorizontalWaveStateF32()
    : impl_(std::make_unique<Impl>()) {}
HorizontalWaveStateF32::~HorizontalWaveStateF32() = default;
HorizontalWaveStateF32::HorizontalWaveStateF32(
    HorizontalWaveStateF32&&) noexcept = default;
HorizontalWaveStateF32& HorizontalWaveStateF32::operator=(
    HorizontalWaveStateF32&&) noexcept = default;

int horizontal_wave_object_width() noexcept {
    return static_cast<int>(ensemble_simd::horizontal_node_lane_vector_width());
}

bool horizontal_wave_compiled(int width) noexcept {
    if (width == horizontal_wave_object_width()) {
        return ensemble_simd::horizontal_node_lane_compiled();
    }
    return false;
}

bool horizontal_wave_runtime_available(int width) noexcept {
    if (width == horizontal_wave_object_width()) {
        return ensemble_simd::horizontal_node_lane_runtime_available();
    }
    return false;
}

HorizontalWaveRoute horizontal_wave_route(std::size_t layer_count,
                                          std::size_t median_layer_size,
                                          runtime::CpuSimdBackend cap,
                                          bool cap_forced) noexcept {
    HorizontalWaveRoute route;
    runtime::KernelRequest request;
    request.precision = runtime::KernelPrecision::F32;
    request.schedule = runtime::KernelSchedule::Horizontal;
    // The node lane is the batch-one latency device whatever else this
    // decoder is configured for; at one shot no cross-shot schedule names
    // anything that ran. The ensemble states the objective the same way.
    request.objective = runtime::KernelObjective::Latency;
    request.shots = 1;
    request.members = 1;
    request.layered = true;
    request.layer_count = layer_count;
    request.median_layer_size = median_layer_size;
    request.forced = cap_forced;
    request.forced_backend = cap;

    // What exists, asked object by object. This route skips
    // `resolve_kernel_availability`: it answers the generic AVX-512 predicate, which
    // would offer a row for an object this route does not have (the int16
    // node lane occupies the 256-bit AVX-512VL row and needs BW and VL that
    // this f32 object does not). The probe below is the one that asked for this
    // object's feature set, process cap included.
    runtime::SimdKernelAvailability built;
    built.avx512_512 =
        horizontal_wave_compiled(kHorizontalWaveWidthAvx512) &&
        ensemble_simd::horizontal_node_lane_avx512_usable();
    // The AArch64 build's object is the four-lane NEON one, on its own row.
    built.neon_128 =
        horizontal_wave_compiled(kHorizontalWaveWidthNeon) &&
        horizontal_wave_runtime_available(kHorizontalWaveWidthNeon);
    // The 256-bit row is the two-halves AVX2 object, which executes the same
    // sixteen-lane layout; it is
    // offered exactly where it is the object a width-16 layout runs under this
    // decoder's cap (the zmm object may not run here, or the cap withholds
    // it), under the x86 row-length ceiling (horizontal_wave_policy). The
    // 256-bit AVX-512VL row belongs to the int16 twin, which is not this
    // device's precision.
    built.avx2_256 =
        horizontal_wave_compiled(kHorizontalWaveWidthAvx512) &&
        ensemble_simd::horizontal_node_lane_uses_avx2(
            !cap_forced ||
            runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Avx512));
    built.avx512vl_256 = false;

    const runtime::SimdKernelPlan selected =
        runtime::select_simd_kernel(request, built);
    route.kernel = selected.kernel;
    route.evidence = selected.evidence;
    route.family_selected =
        selected.family == runtime::SimdKernelFamily::NodeLane;
    // The AVX2 object runs the sixteen-lane layout as two
    // halves, so its width is the layout's.
    route.width =
        selected.kernel == runtime::SimdKernel::Avx2_256
            ? kHorizontalWaveWidthAvx512
            : static_cast<int>(runtime::simd_kernel_lane_count(
                  selected.kernel, runtime::KernelPrecision::F32));
    if (!route.family_selected ||
        !horizontal_wave_compiled(route.width) ||
        !horizontal_wave_runtime_available(route.width)) {
        // The backstop: a width no compiled node-lane object strides by, or
        // one this process may not run,
        // is a decline.
        route.family_selected = false;
        route.width = 0;
    }
    return route;
}

int horizontal_wave_count(const PCM& pcm, const int* member_order) {
    std::vector<int> row_levels;
    return horizontal_wave_count(pcm, member_order, row_levels);
}

int horizontal_wave_count(const PCM& pcm, const int* member_order,
                          std::vector<int>& row_levels) {
    if (pcm.check_count == 0 || member_order == nullptr ||
        pcm.csr_ind.empty()) {
        row_levels.clear();
        return 0;
    }
    std::vector<int> column_level;
    return axis_layering::build_schedule_levels(
        pcm.csr_ptr.data(), pcm.csr_ind.data(),
        std::span<const int>(member_order,
                             static_cast<std::size_t>(pcm.check_count)),
        pcm.check_count, pcm.bit_count, row_levels, column_level);
}

std::shared_ptr<const HorizontalWaveLayout> build_horizontal_wave_layout(
    const PCM& pcm, axis_layering::WaveDecomposition waves, int width) {
    auto layout = std::make_shared<HorizontalWaveLayout>();
    ensemble_simd::detail::build_node_lane_layout(
        pcm.check_count, pcm.bit_count, pcm.csr_ptr.data(),
        pcm.csr_ind.empty() ? nullptr : pcm.csr_ind.data(), std::move(waves),
        width, layout->tiles);
    return layout;
}

ensemble_simd::HorizontalNodeLaneShape horizontal_wave_shape(
    const HorizontalWaveLayout& layout, int check_count, int edge_count) {
    ensemble_simd::HorizontalNodeLaneShape shape;
    shape.total_waves = static_cast<std::size_t>(layout.tiles.wave_count);
    shape.total_padded_lanes =
        static_cast<std::size_t>(layout.tiles.slot_count) *
        static_cast<std::size_t>(layout.tiles.width);
    shape.total_edges = static_cast<std::size_t>(edge_count);
    shape.total_units = static_cast<std::size_t>(check_count);
    // The true minimum and median of this order's wave sizes, on the same
    // lower-median convention the ensemble pools its cohort's on.
    std::vector<int> pooled = layout.tiles.wave_units;
    ensemble_simd::detail::summarise_wave_units(pooled, shape);
    return shape;
}

HorizontalWaveDecision horizontal_wave_policy(
    const ensemble_simd::HorizontalNodeLaneShape& shape,
    int width,
    runtime::SimdKernel kernel,
    bool family_selected) noexcept {
    HorizontalWaveDecision decision;
    decision.kernel = kernel;
    // The table's refusal is binding and is answered before anything is
    // priced, exactly as the ensemble answers it
    // (serial_ensemble_route_policy.tpp): a fallback row can name a non-Scalar
    // kernel of a different family, and acting on "non-Scalar" would let the
    // cost model adopt what the table's median clause refused.
    if (!family_selected) {
        decision.decline_reason = kHorizontalWaveFamilyReason;
        return decision;
    }
    ensemble_simd::HorizontalNodeLanePolicyInput input;
    input.compiled = horizontal_wave_compiled(width);
    input.runtime_available = horizontal_wave_runtime_available(width);
    input.enabled = true;
    input.shot_count = 1;
    input.member_count = 1;
    input.check_count = shape.total_units;
    input.vector_width = static_cast<std::size_t>(width);
    input.shape = shape;
    // This route's own ceiling (see horizontal_wave.hpp): the single path's
    // alternative kernel is not the ensemble's, so the number is not either.
    input.padding_ceiling_numerator = kHorizontalWavePaddingCeilingNumerator;
    input.padding_ceiling_denominator = kHorizontalWavePaddingCeilingDenominator;
    // The x86 objects' row-length ceiling (node_lane_policy.hpp); the NEON
    // object carries none.
    input.mean_row_degree_ceiling =
        kernel == runtime::SimdKernel::Avx2_256 ||
                kernel == runtime::SimdKernel::Avx512_512
            ? ensemble_simd::kNodeLaneAvx2MeanRowDegreeCeiling
            : 0U;
    const ensemble_simd::HorizontalNodeLanePolicyDecision priced =
        ensemble_simd::horizontal_node_lane_policy(input);
    decision.adopt = priced.adopt;
    decision.mean_wave_size = priced.mean_wave_size;
    decision.lane_padding = priced.lane_padding;
    decision.decline_reason = priced.decline_reason;
    decision.width = priced.adopt ? width : 0;
    return decision;
}

void horizontal_wave_prepare_state_f32(const HorizontalWaveLayout& layout,
                                       HorizontalWaveStateF32& state) {
    auto& impl = *state.impl_;
    const std::size_t lanes =
        static_cast<std::size_t>(layout.tiles.width);
    const std::size_t slab =
        static_cast<std::size_t>(layout.tiles.slot_count) * lanes;
    const std::size_t cache =
        static_cast<std::size_t>(layout.tiles.max_tile_slots) * lanes;
    const std::size_t tiles =
        static_cast<std::size_t>(layout.tiles.tile_count);
    // The pool rule: grow to what this layout needs and keep it. The slab
    // is assigned because a re-prepare changes the tiling,
    // and a slab carried across two tilings would be read at the wrong stride.
    if (impl.c2b.size() != slab) {
        impl.c2b.assign(slab, 0.0F);
    }
    if (impl.pass_one_posterior.size() != cache) {
        impl.pass_one_posterior.assign(cache, 0.0F);
    }
    if (impl.tile_syndrome.size() != tiles) {
        impl.tile_syndrome.assign(tiles, 0U);
    }
    impl.rounds_run = 0;
}

void horizontal_wave_begin_shot_f32(const HorizontalWaveGraphF32& graph,
                                    const HorizontalWaveLayout& layout,
                                    const std::uint8_t* syndrome,
                                    HorizontalWaveStateF32& state,
                                    float* posterior) {
    auto& impl = *state.impl_;
    // `initialize_checkwise_messages()`: the posterior starts at
    // the channel prior, and the c2b slab is left to the load-elided first
    // round (see the header).
    std::copy(graph.channel_llrs,
              graph.channel_llrs + static_cast<std::size_t>(graph.bit_count),
              posterior);
    const int width = layout.tiles.width;
    const int* const tile_row = layout.tiles.tile_row.data();
    for (int tile = 0; tile < layout.tiles.tile_count; ++tile) {
        std::uint32_t mask = 0;
        for (int lane = 0; lane < width; ++lane) {
            const int row =
                tile_row[static_cast<std::size_t>(tile) *
                             static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(lane)];
            if (row >= 0 && syndrome[static_cast<std::size_t>(row)] != 0) {
                mask |= std::uint32_t{1} << lane;
            }
        }
        impl.tile_syndrome[static_cast<std::size_t>(tile)] = mask;
    }
    impl.rounds_run = 0;
}

void horizontal_wave_round_f32(const HorizontalWaveGraphF32& graph,
                               const HorizontalWaveLayout& layout,
                               HorizontalWaveStateF32& state,
                               float* posterior,
                               bool use_avx2) {
    auto& impl = *state.impl_;
    // The kernel reads exactly three fields of this record (the offset, the
    // normalisation and the clamp) plus the layout. The rest is filled so
    // the view describes the graph
    // it is traversing.
    ensemble_simd::HorizontalBatchInputF32 input;
    input.check_count = graph.check_count;
    input.bit_count = graph.bit_count;
    input.edge_count = graph.edge_count;
    input.csr_ptr = graph.csr_ptr;
    input.csr_ind = graph.csr_ind;
    input.channel_llrs = graph.channel_llrs;
    input.shot_count = 1;
    input.member_count = 1;
    input.min_sum_offset = graph.min_sum_offset;
    input.min_sum_normalization = graph.min_sum_normalization;
    input.min_sum_clamp = graph.min_sum_clamp;

    const bool initial = impl.rounds_run == 0;
    ensemble_simd::run_horizontal_node_lane_round_f32(
        input, layout.tiles, impl.tile_syndrome.data(), posterior,
        impl.c2b.data(), impl.pass_one_posterior.data(), initial, use_avx2);
    ++impl.rounds_run;
}

void horizontal_wave_export_messages_f32(const HorizontalWaveGraphF32& graph,
                                         const HorizontalWaveLayout& layout,
                                         const HorizontalWaveStateF32& state,
                                         float* out_edge_major) {
    const auto& impl = *state.impl_;
    const int width = layout.tiles.width;
    const std::size_t lanes = static_cast<std::size_t>(width);
    std::fill_n(out_edge_major, static_cast<std::size_t>(graph.edge_count),
                0.0F);
    for (int tile = 0; tile < layout.tiles.tile_count; ++tile) {
        const int first =
            layout.tiles.tile_slot_begin[static_cast<std::size_t>(tile)];
        const int last =
            layout.tiles.tile_slot_begin[static_cast<std::size_t>(tile) + 1U];
        for (int lane = 0; lane < width; ++lane) {
            const int row =
                layout.tiles.tile_row[static_cast<std::size_t>(tile) * lanes +
                                      static_cast<std::size_t>(lane)];
            if (row < 0) {
                continue;
            }
            // Slot j of a tile is the j-th CSR edge of each lane's row: the
            // bijection the tiler builds and the one this export inverts.
            const int begin = graph.csr_ptr[static_cast<std::size_t>(row)];
            const int degree =
                graph.csr_ptr[static_cast<std::size_t>(row) + 1U] - begin;
            for (int slot = first; slot < last && slot - first < degree;
                 ++slot) {
                out_edge_major[static_cast<std::size_t>(
                    begin + (slot - first))] =
                    impl.c2b[static_cast<std::size_t>(slot) * lanes +
                             static_cast<std::size_t>(lane)];
            }
        }
    }
}

}  // namespace bp_simd
}  // namespace ldpc
