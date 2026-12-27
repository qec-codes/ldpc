// Native GPU trajectories against the maintained CPU scalar oracle. Physical
// bits, proof route, cost, path and checkpoint are all observable contracts.
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"
#include "ldpc/decoders/sector/shared/sector_initial_priors.hpp"
#include "ldpc/decoders/sector/gpu/sector_tiles.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include "ldpc/decoders/core/gpu/allocation_audit.hpp"
#include "ldpc/decoders/core/gpu/repair_workspace.hpp"
#include "sector_vertical_probe.hpp"
#include "sector_lift_probe.hpp"
#include "sector_code_interface_probe.hpp"
#include "window_segments_oracle.hpp"
#include "../support/check.hpp"
#include "../support/sector_model_input.hpp"
#include "../support/csr_syndrome.hpp"
#include "runs.hpp"
#include "simulated_card.hpp"
#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/window/gpu/window_decoder.hpp"
#include "ldpc/decoders/sector/shared/physical_matrix_match.hpp"
#include "../sector_multipass_reference.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
// The memory selector's allocation-failure injector, linked with --wrap (cmake/cuda.cmake). Armed,
// `after` further device (or, with `pinned`, pinned host) allocations succeed and the next returns
// cudaErrorMemoryAllocation; `sticky` fails every later one too. `device` counts device requests.
// `scarce` further free-memory queries report no memory free.
static struct AllocationFaults {
    std::size_t after = SIZE_MAX, device = 0, failures = 0, scarce = 0;
    bool pinned = false, sticky = false;
    void arm(std::size_t skip, bool host = false, bool always = false) {
        after = skip; pinned = host; sticky = always; failures = 0;
    }
    void disarm() { after = SIZE_MAX; sticky = false; }
    bool fail(bool host) {
        if (after == SIZE_MAX || host != pinned) return false;
        if (after) { --after; return false; }
        ++failures;
        if (!sticky) after = SIZE_MAX;
        return true;
    }
} faults;
extern "C" cudaError_t __real_cudaMallocHost(void**, size_t);
extern "C" cudaError_t __real_cudaHostAlloc(void**, size_t, unsigned);
extern "C" cudaError_t __wrap_cudaMalloc(void** pointer, size_t bytes) {
    ++faults.device;
    return faults.fail(false) ? cudaErrorMemoryAllocation : simulated_card::allocate(pointer, bytes);
}
extern "C" cudaError_t __wrap_cudaFree(void* pointer) { return simulated_card::release(pointer); }
extern "C" cudaError_t __wrap_cudaMallocHost(void** pointer, size_t bytes) {
    return faults.fail(true) ? cudaErrorMemoryAllocation : __real_cudaMallocHost(pointer, bytes);
}
extern "C" cudaError_t __wrap_cudaHostAlloc(void** pointer, size_t bytes, unsigned flags) {
    return faults.fail(true) ? cudaErrorMemoryAllocation : __real_cudaHostAlloc(pointer, bytes, flags);
}
extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* free, size_t* total) {
    const auto status = simulated_card::memory(free, total);
    if (faults.scarce && status == cudaSuccess) { --faults.scarce; *free = 0; }
    return status;
}
using namespace ldpc;
bool cluster_build();  // cluster_build.cu: the device and this build's image both take clusters (9.0+)
static std::uint64_t prefix_early = 0, prefix_late = 0, prefix_failed = 0, prefix_repaired = 0;
static std::uint64_t wave_tiles = 0, wave_rows = 0, vertical_tiles = 0;
static std::uint64_t validated_payload_shots = 0;
static std::uint64_t selected_lifts = 0, selected_repairs = 0;
static std::vector<SerialEnsembleMessagePrecision> precision_formats();
static int precision_fraction(SerialEnsembleMessagePrecision, int);
using ldpc_test::require;
static SectorModelInput fixture(unsigned seed, bool dense) {
    std::mt19937 rng(seed);
    SectorModelInput in;
    in.detector_count = dense ? 8 : 6;
    in.observable_count = 2;
    for (int d = 0; d < in.detector_count; ++d)
        in.detector_sector.push_back(std::uint8_t(d & 1));
    in.parent_det_ptr.push_back(0);
    in.parent_obs_ptr.push_back(0);
    for (int j = 0; j < (dense ? 140 : 25); ++j) {
        in.probabilities.push_back(j == 0   ? 1
                                   : j == 1 ? 0
                                   : j == 2 ? 0.5
                                   : j == 3 ? .8
                                            : .001 + (rng() % 100) / 500.);
        const int degree = j == 4 ? 0 : 1 + int(rng() % 5);
        for (int k = 0; k < degree; ++k)
            in.parent_det_ind.push_back(int(rng() % unsigned(in.detector_count)));
        if (j % 3 == 0)
            in.parent_obs_ind.push_back(j % 2);
        in.parent_det_ptr.push_back(int(in.parent_det_ind.size()));
        in.parent_obs_ptr.push_back(int(in.parent_obs_ind.size()));
    }
    return in;
}
struct LaunchWitnesses {
    std::uint64_t comparisons = 0, late_paths = 0, late_repairs = 0;
    std::uint64_t all_paths = 0, repairs = 0, repeated_repairs = 0;
    std::uint64_t node_wave_tiles = 0, node_wave_rows = 0;
    std::uint64_t vertical_tiles = 0, vertical_build_edges = 0;
    std::uint64_t successful_repairs = 0, feedback_visits = 0;
    // Shots of an ordered-prefix configuration whose launch ran every path at once.
    std::uint64_t concurrent_shots = 0;
    // Shots whose logical and physical calls counted different path work.
    std::uint64_t work_spread = 0;
    unsigned repair_formats = 0, repeated_repair_formats = 0;
};
template <typename Real>
static LaunchWitnesses run_launch(std::shared_ptr<const SectorModel> model, SectorOptions<Real> options,
                       bool graphs, int cooperative_threads, std::size_t sample_shots = 129,
                       bool stream_chunks = false,
                       std::size_t chunk_shots = 7,
                       std::span<const unsigned> shifted_target_masks = {},
                       bool statistics = true) {
    LaunchWitnesses witnesses;
    auto scalar = options;
    scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
    scalar.cuda_twin = true;  // the CPU twin runs the CUDA owner's repair rules
    scalar.force_lane_width = 1;
    scalar.node_lane_mode = SectorNodeLaneMode::Off;
    ldpc::SectorDecoder<Real> cpu(model, scalar);
    gpu::SectorExecution execution{0, chunk_shots, graphs};
    execution.stream_chunks = stream_chunks;
    // This harness asserts actual iteration work; without statistics the work counters read zero and the tasks run
    // the entries without work capture (the production route).
    execution.collect_statistics = statistics;
    execution.cooperative_threads = cooperative_threads;
    gpu::SectorDecoderT<Real> gpu(model, options, execution);
    if constexpr (std::is_same_v<Real, double>) {
        require(gpu.options().llr_cap == options.llr_cap &&
                    gpu.options().min_sum_normalization == options.min_sum_normalization &&
                    gpu.options().path_min_sum_normalizations == options.path_min_sum_normalizations &&
                    gpu.options().path_message_precisions == options.path_message_precisions &&
                    gpu.options().path_message_frac_bits == options.path_message_frac_bits,
                "f64 sector option readback narrowed a configured value");
    }
    for (int path = 0; path < options.paths; ++path)
        for (int sector = 0; sector < 2; ++sector)
            require(cpu.path_order(path, sector) == gpu.path_order(path, sector),
                    "CPU/GPU path orders differ");
    const auto &launch = gpu.launch_info();
    require(launch.active_blocks_per_sm > 0 && launch.multiprocessors > 0 &&
                launch.active_blocks_per_sm * cooperative_threads / 32 <= launch.max_warps_per_sm &&
                launch.registers_per_thread > 0,
            "invalid CUDA occupancy query");
    const int checks = model->detector_count(), bits = model->input_parent_count(),
              logs = model->observable_count();
    require(shifted_target_masks.empty() || checks <= 8, "explicit target mask exceeds tiny fixture");
    const std::size_t shots = !shifted_target_masks.empty() ? shifted_target_masks.size()
                            : checks <= 8 ? std::size_t(1) << checks : sample_shots;
    std::vector<std::uint8_t> input(shots * checks), output(shots * bits), logical(shots * logs);
    std::mt19937 random(71239);
    for (std::size_t shot = 0; shot < shots; ++shot)
        for (int d = 0; d < checks; ++d)
            input[shot * checks + d] = !shifted_target_masks.empty()
                ? std::uint8_t(((shifted_target_masks[shot] >> d) & 1U) ^ model->syndrome_shift()[d])
                : checks <= 8 ? std::uint8_t((shot >> d) & 1)
                              : std::uint8_t(shot && random() % 3 == 0);
    // Grow after a one-shot graph capture, then replay the same graph shapes
    // with opposite syndrome order so skipped path records cannot stay stale.
    gpu.batch_decode_flat(std::span<const std::uint8_t>(input.data(), checks), 1,
                          std::span<std::uint8_t>(output.data(), bits));
    for (int repeat = 0; repeat < 2; ++repeat) {
        if (repeat)
            for (std::size_t shot = 0; shot < shots / 2; ++shot)
                for (int d = 0; d < checks; ++d)
                    std::swap(input[shot * checks + d], input[(shots - 1 - shot) * checks + d]);
        gpu.batch_decode_flat(input, shots, output);
        const auto results = gpu.results();
        gpu.batch_decode_flat(input, shots, logical, true);
        for (std::size_t shot = 0; shot < shots; ++shot) {
            const auto &expected =
                cpu.decode(detail::SyndromeView(input.data() + shot * checks, std::size_t(checks)));
            const auto &e = cpu.last_result();
            const auto &a = results[shot];
            if constexpr (std::is_same_v<Real, double>) {
                // The literal visit oracle implements MinSum only. Exact uses
                // the maintained scalar double decoder and the proofs below.
                if (options.interface_rule == SectorInterfaceRule::MinSum &&
                    options.intervisit_repair == SectorIntervisitRepair::Off && options.path_exchanges.empty() &&
                    !sector_uses_hard_reweight(options)) {
                    const auto literal = sector_multipass_reference::run_paths(
                        *model, scalar, detail::SyndromeView(input.data() + shot * checks, std::size_t(checks)));
                    require(expected == literal.bits && e.valid == literal.valid &&
                                e.route == literal.route && e.cost == literal.cost &&
                                e.path == literal.path && e.cycle == literal.checkpoint &&
                                cpu.counters().sector_repairs == std::uint64_t(literal.repairs) &&
                                std::equal(literal.logical.begin(), literal.logical.end(),
                                           logical.begin() + shot * logs),
                            "f64 CPU/CUDA sector differs from literal double recurrence");
                }
            }
            witnesses.successful_repairs += a.valid && a.repairs > 0;
            witnesses.feedback_visits += cpu.counters().feedback_visits;
            selected_lifts += a.route == SectorRoute::Lift;
            selected_repairs += a.repairs > 0;
            const auto &l = gpu.results()[shot];
            require(l.valid == a.valid && l.route == a.route && l.cost == a.cost &&
                        l.path == a.path && l.checkpoint == a.checkpoint,
                    "logical result metadata differs from physical output");
            if (!std::equal(expected.begin(), expected.end(), output.begin() + shot * bits) ||
                e.valid != a.valid || e.route != a.route || e.cost != a.cost || e.path != a.path ||
                e.cycle != a.checkpoint) {
                std::cerr << "interface=" << int(options.interface_rule)
                          << " axis=" << int(options.axis)
                          << " precision=" << int(options.message_precision)
                          << " frac=" << options.message_frac_bits
                          << " seed case mismatch shot=" << shot << " paths=" << options.paths
                          << " passes=" << options.passes
                          << " warm=" << options.warm
                          << " CPU route/path/cycle=" << int(e.route) << '/' << e.path << '/'
                          << e.cycle << " GPU=" << int(a.route) << '/' << a.path << '/'
                          << a.checkpoint << " cost=" << e.cost << '/' << a.cost << '\n';
                for (auto b : expected)
                    std::cerr << int(b);
                std::cerr << "\n";
                for (int j = 0; j < bits; ++j)
                    std::cerr << int(output[shot * bits + j]);
                std::cerr << "\n";
                throw std::runtime_error("CPU/GPU sector payload mismatch");
            }
            // A chunk that does not run the ordered prefix, a launch whose
            // every (shot, path) task the device holds at once, runs every
            // path of a shot; its selection still takes the first valid path
            // in order, where the CPU stops at that path.
            const std::size_t launch = shot < shots / chunk_shots * chunk_shots ? chunk_shots : shots % chunk_shots;
            const auto started = gpu.ordered_prefix(launch)
                                     ? std::max<std::uint64_t>(1, cpu.counters().paths_started)
                                     : std::uint64_t(options.paths);
            require(a.paths_started == started, "ordered path work differs from CPU prefix");
            witnesses.concurrent_shots += options.stop_at_first_valid_path && options.paths > 1 &&
                                          !gpu.ordered_prefix(launch);
            witnesses.all_paths += a.paths_started == std::uint64_t(options.paths);
            witnesses.late_paths += (a.route == SectorRoute::Threshold || a.route == SectorRoute::Lift)
                                    && a.path > 0;
            if (a.route == SectorRoute::SectorRepair) {
                ++witnesses.repairs;
                witnesses.late_repairs += a.path > 0;
                witnesses.repeated_repairs += a.path >= 3;
                const unsigned format = 1U << unsigned(sector_path_message_precision(options, a.path));
                witnesses.repair_formats |= format;
                if (a.path >= 3) witnesses.repeated_repair_formats |= format;
            }
            if (options.stop_at_first_valid_path && options.paths > 1) {
                const bool bp_valid = a.route == SectorRoute::Threshold || a.route == SectorRoute::Lift;
                prefix_early += bp_valid && a.path == 0;
                prefix_late += bp_valid && a.path > 0;
                prefix_failed += !a.valid || a.route == SectorRoute::SectorRepair;
                prefix_repaired += a.route == SectorRoute::SectorRepair;
            }
            require(gpu.results()[shot].paths_started == a.paths_started,
                    "logical and physical path work differ");
            // A path that a concurrent first-valid launch stops once a lower path
            // proved has done as much work as the scheduling let it, so its
            // node-wave and vertical work can differ between two identical calls;
            // the ordered prefix and paths run to completion repeat them exactly.
            const bool stopped_by_timing = (options.stop_at_first_valid_path && options.paths > 1 &&
                                            !gpu.ordered_prefix(launch)) ||
                                           (options.correction_limit > 0 && options.paths > 1);
            const bool same_work = l.node_wave_tiles == a.node_wave_tiles && l.node_wave_rows == a.node_wave_rows &&
                                   std::memcmp(&a.vertical, &l.vertical, sizeof(a.vertical)) == 0;
            // Per-visit solves of several paths under the row repair or a limit are counted where they run: the
            // CPU replays a path's per-visit solves when it rederives it, and a limit cuts CUDA paths by a live
            // count; a hard path's auxiliary solves run in every path of a concurrent first-valid launch.
            const bool executed_repairs = (options.intervisit_repair != SectorIntervisitRepair::Off ||
                                           sector_uses_hard_reweight(options)) &&
                                          options.paths > 1 &&
                                          (sector_detail::sector_row_repair(options) || options.correction_limit > 0);
            witnesses.work_spread += !same_work || l.repairs != a.repairs;
            require(stopped_by_timing || same_work, "logical and physical node-wave or vertical work differ");
            require((executed_repairs && stopped_by_timing) || l.repairs == a.repairs,
                    "logical and physical repair counts differ");
            if (options.node_lane_mode == SectorNodeLaneMode::Off)
                require(a.node_wave_tiles == 0 && a.node_wave_rows == 0,
                        "scalar row route reported node-wave work");
            else {
                // A tile holds up to a quarter of its launch's lanes in rows (512 at batch one).
                require(a.node_wave_rows >= 2 * a.node_wave_tiles &&
                        a.node_wave_rows <= unsigned(gpu.launch_task_threads(launch) / 4) * a.node_wave_tiles,
                        "invalid actual node-wave row count");
                wave_tiles += a.node_wave_tiles;
                wave_rows += a.node_wave_rows;
            }
            witnesses.node_wave_tiles += a.node_wave_tiles;
            witnesses.node_wave_rows += a.node_wave_rows;
            require(a.vertical.columns >= 2 * a.vertical.tiles && a.vertical.columns <= 32 * a.vertical.tiles,
                    "invalid actual vertical wave column count");
            if (options.node_lane_mode == SectorNodeLaneMode::Off)
                require(a.vertical.build_edges == 0 && a.vertical.tiles == 0, "Off reported cache/wave work");
            vertical_tiles += a.vertical.tiles;
            witnesses.vertical_tiles += a.vertical.tiles;
            witnesses.vertical_build_edges += a.vertical.build_edges;
            // Under correction_limit CUDA repairs no path of a shot its K convergences decided (such a candidate
            // never competes), where the CPU also repairs the paths that ended before the decision.
            const std::uint64_t cpu_repairs = cpu.counters().sector_repairs, gpu_repairs = std::uint64_t(a.repairs);
            if (!executed_repairs &&
                (options.correction_limit > 0 ? gpu_repairs > cpu_repairs : cpu_repairs != gpu_repairs)) {
                std::cerr << "repair count shot=" << shot << " paths=" << options.paths
                          << " first_valid=" << options.stop_at_first_valid_path
                          << " limit=" << options.correction_limit
                          << " CPU=" << cpu.counters().sector_repairs << " GPU=" << a.repairs
                          << " route=" << int(a.route) << " path=" << a.path << '\n';
                throw std::runtime_error("repair invocation count mismatch");
            }
            const std::uint8_t *physical = expected.data();
            std::vector<std::uint8_t> parent(model->parent_count()), projected(logs);
            for (int j = 0; j < model->parent_count(); ++j)
                parent[j] = physical[model->original_index()[j]];
            model->project_logicals(parent.data(), projected.data());
            require(std::equal(projected.begin(), projected.end(), logical.begin() + shot * logs),
                    "logical mismatch");
            if (a.valid)
                require(model->verify_syndrome(parent.data(), input.data() + shot * checks),
                        "invalid published proof");
            ++validated_payload_shots;
            ++witnesses.comparisons;
        }
    }
    const auto bytes = gpu.device_workspace_bytes() + gpu.pinned_workspace_bytes();
    gpu.batch_decode_flat(input, shots, output);
    require(bytes == gpu.device_workspace_bytes() + gpu.pinned_workspace_bytes(),
            "retained memory grew on reuse");
    if constexpr (std::is_same_v<Real, double>) {
        std::size_t columns = 0, edges = 0, path_bytes = 0, largest_path = 0;
        for (int sector = 0; sector < 2; ++sector) {
            columns += std::size_t(model->local_graph(sector).columns);
            edges += std::size_t(model->local_graph(sector).edge_count);
        }
        for (int path = 0; path < options.paths; ++path) {
            const auto precision = sector_path_message_precision(options, path);
            const std::size_t width = precision == SerialEnsembleMessagePrecision::Float ? sizeof(Real)
                : precision == SerialEnsembleMessagePrecision::Int16 ? sizeof(std::int16_t) : sizeof(std::int8_t);
            path_bytes += width;
            largest_path = std::max(largest_path, width);
        }
        // An ordered prefix shares one message frame a shot, at the widest path's format;
        // concurrent paths keep a frame a path. Posteriors keep a frame a path either way.
        require(gpu.local_message_storage_bytes() == std::min(shots, chunk_shots) *
                    (path_bytes * columns +
                     (gpu.ordered_prefix(std::min(shots, chunk_shots)) ? largest_path : path_bytes) * edges),
                "f64 local posterior/message storage did not retain native double width");
    }
    gpu.batch_decode_flat({}, 0, {});
    require(gpu.results().empty(), "empty results stale");
    if (graphs)
        require(gpu.graph_captures() > 0 && gpu.graph_launches() > gpu.graph_captures(),
                "graph replay not exercised");
    return witnesses;
}
static void run_case(std::shared_ptr<const SectorModel> model, SectorOptions<float> options,
                     bool graphs, std::size_t sample_shots = 129) {
    for (auto mode : {SectorNodeLaneMode::Off, SectorNodeLaneMode::Force}) {
        options.node_lane_mode = mode;
        run_launch(model, options, graphs, 32, sample_shots);
    }
}

// Equal-cost complete trajectories differ first at parent 3. Silent positive
// priors move that first difference across warp boundaries without changing
// the problem; the final differing parent remains the last published parent.
// Paddings 2044 and 2045 put it on either side of the finaliser's 2048-parent
// content-scan step. The tail layout moves the four parents the tied answers
// differ in (incidence columns 3, 4, 6 and 19) to the end of the row, so on
// rows of a multiple of four parents the decisive difference is the
// finaliser's last content key.
static void candidate_cases(int cooperative_threads = 32, bool bounded = false) {
    const std::vector<std::vector<int>> incidence{
        {1, 2, 3, 5}, {6}, {3, 4, 5}, {3, 6, 7}, {0, 2, 6}, {0, 1, 3, 5},
        {2}, {2, 3}, {0}, {5}, {1, 3, 4}, {6, 7}, {4, 7}, {2, 3, 4, 7},
        {2, 3, 5, 6}, {7}, {2, 4, 7}, {2, 3, 6}, {2, 6}, {0, 3, 7}};
    std::vector<int> order(incidence.size()), tail_order{0, 1, 2, 5, 7, 8, 9, 10, 11, 12,
                                                         13, 14, 15, 16, 17, 18, 3, 4, 6, 19};
    std::iota(order.begin(), order.end(), 0);
    for (const bool tail : {false, true})
    for (int padding : tail ? std::vector<int>{0, 28, 124, 2044}
                            : std::vector<int>{0, 2, 3, 28, 29, 60, 61, 124, 125, 2044, 2045}) {
        if (bounded && (tail ? padding != 28 : padding != 29 && padding != 125)) continue;
        const auto &columns = tail ? tail_order : order;
        SectorModelInput input;
        input.detector_count = 8;
        input.observable_count = 1;
        input.detector_sector = {0, 1, 0, 1, 0, 1, 0, 1};
        input.parent_det_ptr = input.parent_obs_ptr = {0};
        for (int j = 0; j < padding + int(incidence.size()); ++j) {
            const int column = j < padding ? -1 : columns[std::size_t(j - padding)];
            input.probabilities.push_back(column < 0 || column % 3 ? .1 : .2);
            if (column >= 0) {
                const auto &detectors = incidence[std::size_t(column)];
                input.parent_det_ind.insert(input.parent_det_ind.end(), detectors.begin(),
                                             detectors.end());
            }
            if (column == 19)
                input.parent_obs_ind.push_back(0);
            input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
            input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
        }
        auto model = std::make_shared<SectorModel>(std::move(input));
        SectorOptions<float> options;
        options.passes = 5;
        options.iterations_per_sector = 3;
        options.repair = SectorRepair::None;
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.stop_at_first_valid_path = false;
        options.backend_cap = runtime::CpuSimdBackend::Scalar;
        options.cuda_twin = true;
        options.force_lane_width = 1;
        SectorDecoder<float> single(model, options);
        options.paths = 8;
        SectorDecoder<float> cohort(model, options);
        const std::vector<std::uint8_t> target{1, 0, 1, 1, 0, 1, 0, 0};
        const auto a = single.decode(target), b = cohort.decode(target);
        require(single.last_result().valid && cohort.last_result().valid &&
                    single.last_result().cost == cohort.last_result().cost,
                "candidate fixture lost its exact physical-cost tie");
        const auto first = std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin();
        require(tail ? first == padding + 16 && a.size() % 4 == 0
                     : first == padding + 3 && a.back() != b.back(),
                "candidate fixture lost its warp-boundary/tail tie witness");
        require(cohort.last_result().path > 0 && b[std::size_t(first)] < a[std::size_t(first)],
                "candidate fixture did not select a later lexicographic winner");
        options.force_lane_width = 0;
        if (cooperative_threads == 32) run_case(model, options, true);
        else {
            options.node_lane_mode = SectorNodeLaneMode::Force;
            run_launch(model, options, true, cooperative_threads, 129);
        }
    }
}

static void prefix_workspace_cases() {
    const auto model = std::make_shared<SectorModel>(fixture(19, false));
    for (const auto& [rule, math] : {std::pair{SectorInterfaceRule::MinSum, SectorExactMath::Auto},
                                    std::pair{SectorInterfaceRule::Exact, SectorExactMath::Auto},
                                    std::pair{SectorInterfaceRule::Exact, SectorExactMath::Double}}) {
        SectorOptions<float> options;
        options.exact_math = math;
        options.paths = 4;
        options.passes = 6;
        options.iterations_per_sector = 9;
        options.interface_rule = rule;
        // All-failed prefixes must retain every path's posteriors for the rows
        // while their transient publications/messages are reused per shot.
        run_case(model, options, true);
        options.repair = SectorRepair::None;
        const gpu::SectorExecution execution{0, 7, true};
        gpu::SectorDecoder prefix(model, options, execution);
        options.stop_at_first_valid_path = false;
        gpu::SectorDecoder cohort(model, options, execution);
        constexpr std::size_t shots = 7;
        std::vector<std::uint8_t> target(shots * model->detector_count());
        std::vector<std::uint8_t> output(shots * model->input_parent_count());
        prefix.batch_decode_flat(target, shots, output);
        cohort.batch_decode_flat(target, shots, output);
        std::size_t edges = 0, rows = 0, proof = 0, local = 0;
        for (int s = 0; s < 2; ++s) {
            const auto sector_rows = std::size_t(model->local_graph(s).rows);
            rows += sector_rows;
            local = std::max(local, sector_rows);
            proof += std::size_t(model->sector(s).rows);
            edges += model->sector(s).csr_ind.size();
        }
        const auto transient = [&](std::size_t slots) {
            const auto entries = slots * model->parent_count();
            // Two aligned exact arrays, with one final padding word each for an odd float count.
            const auto words = rule == SectorInterfaceRule::MinSum ? 0 :
                               math == SectorExactMath::Double ? entries : (entries + 1) / 2;
            // The lifted parents are bit rows. The residual is a byte a group and one more, then a byte a row of a proof
            // and one more, each in whole 32-bit words.
            const auto lift = 4 * ((std::size_t(model->parent_count()) + 31) / 32);
            const auto residual = (std::size_t(model->group_count()) + 4) / 4 * 4 + (std::max(proof, local) + 4) / 4 * 4;
            return slots * (rows + 4 * edges + residual + lift) +
                   12 * entries + 2 * sizeof(double) * words;
        };
        require(cohort.device_workspace_bytes() - prefix.device_workspace_bytes() ==
                    transient(shots * options.paths) - transient(shots),
                "ordered prefix retained complete-path transient workspace");
    }
}

// Disjoint checks span full and partial subgroup tiles at widths 4/8/16;
// wide rows retain the original multiple-stride reducer. One shared parent
// creates a second dependence wave, and an empty check forces all paths on
// incompatible targets. Singleton decomposition keeps the requested degrees.
static std::shared_ptr<const SectorModel> node_wave_model() {
    SectorModelInput input;
    constexpr int rows = 25;
    input.detector_count = 2 * rows;
    input.observable_count = 2;
    input.parent_det_ptr = {0};
    input.parent_obs_ptr = {0};
    for (int row = 0; row < 2 * rows; ++row)
        input.detector_sector.push_back(std::uint8_t(row & 1));
    for (int row = 0; row < rows - 2; ++row) {
        const int degree = row < 9 ? 8 : row < 14 ? 16 : row < 19 ? 32 : 40;
        for (int edge = 0; edge < degree; ++edge) {
            input.probabilities.push_back(edge == 0 ? .5 : edge == 1 ? .8 : .02 * (edge % 7 + 1));
            input.parent_det_ind.push_back(2 * row);
            input.parent_det_ind.push_back(2 * row + 1);
            if (row == 0 && edge == 0) {
                input.parent_det_ind.push_back(2 * (rows - 1));
                input.parent_det_ind.push_back(2 * (rows - 1) + 1);
            }
            input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
            if (edge % 3 == 0)
                input.parent_obs_ind.push_back(row & 1);
            input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
        }
    }
    return std::make_shared<SectorModel>(std::move(input), SectorDecomposition::Parent);
}
static void node_wave_cases(bool quick) {
    const auto model = node_wave_model();
    for (int paths : {4, 32})
        for (bool layered : {false, true}) {
            SectorOptions<float> options;
            options.paths = paths;
            options.passes = 3;
            options.iterations_per_sector = 2;
            options.interface_rule = SectorInterfaceRule::MinSum;
            options.repair = SectorRepair::None;
            options.local_check_interval = 0;
            options.stop_at_first_valid_path = paths == 4;
            options.layered = layered;
            run_case(model, options, true, quick ? 9 : 129);
            options.interface_rule = SectorInterfaceRule::Exact;
            run_case(model, options, false, quick ? 9 : 129);
        }
}

static SectorModelInput sector_window_input(const SectorModelInput& input,
                                            const WindowSlice& slice) {
    SectorModelInput local;
    local.detector_count = slice.pcm.check_count;
    local.observable_count = input.observable_count;
    local.parent_det_ptr = local.parent_obs_ptr = {0};
    for (int row : slice.rows) local.detector_sector.push_back(input.detector_sector[row]);
    for (int col = 0; col < slice.pcm.bit_count; ++col) {
        const int parent = slice.columns[col];
        local.probabilities.push_back(input.probabilities[parent]);
        for (int row = 0; row < slice.pcm.check_count; ++row)
            for (int e = slice.pcm.csr_ptr[row]; e < slice.pcm.csr_ptr[row + 1]; ++e)
                if (slice.pcm.csr_ind[e] == col) local.parent_det_ind.push_back(row);
        local.parent_det_ptr.push_back(int(local.parent_det_ind.size()));
        local.parent_obs_ind.insert(local.parent_obs_ind.end(),
            input.parent_obs_ind.begin() + input.parent_obs_ptr[parent],
            input.parent_obs_ind.begin() + input.parent_obs_ptr[parent + 1]);
        local.parent_obs_ptr.push_back(int(local.parent_obs_ind.size()));
    }
    return local;
}

// Independent window oracle recomputes the original residual after each
// commit. It never uses the device commit incidence or local proof flags.
template<class Observe>
static void sector_window_reference(const WindowPlan& plan,
        std::vector<std::unique_ptr<ldpc::SectorDecoder<float>>>& cpu,
        std::span<const std::uint8_t> target, std::size_t shots,
        std::vector<std::uint8_t>& expected, std::vector<std::uint8_t>& residual,
        Observe observe) {
    const auto& pcm = plan.materialise_pcm();
    expected.assign(shots * pcm.bit_count, 0);
    residual.assign(target.begin(), target.end());
    for (std::size_t w = 0; w < plan.window_count(); ++w) {
        const auto& slice = plan.materialise(w);
        for (std::size_t shot = 0; shot < shots; ++shot) {
            std::vector<std::uint8_t> local(slice.rows.size());
            for (std::size_t row = 0; row < slice.rows.size(); ++row)
                local[row] = residual[shot * pcm.check_count + slice.rows[row]];
            const auto& output = cpu[w]->decode(local);
            observe(w, shot, local, output, *cpu[w]);
            for (int col : slice.commit_local_columns)
                expected[shot * pcm.bit_count + slice.columns[col]] = output[col];
        }
        residual = ldpc_test::syndromes_of(pcm, expected);
        for (std::size_t i = 0; i < residual.size(); ++i) residual[i] ^= target[i];
    }
}

// Five rounds of two detectors; six parents a round, some spanning two rounds.
struct WindowFixture {
    SectorModelInput input;
    PCM pcm, logical;
    std::vector<int> times;
};
static WindowFixture window_fixture() {
    constexpr int rounds = 5;
    SectorModelInput input;
    input.detector_count = 2 * rounds;
    input.observable_count = 0;
    input.parent_det_ptr = {0};
    input.parent_obs_ptr = {0};
    std::vector<std::vector<int>> rows(input.detector_count);
    for (int row = 0; row < input.detector_count; ++row)
        input.detector_sector.push_back(row % 2);
    for (int t = 0; t < rounds; ++t) {
        for (int kind = 0; kind < 6; ++kind) {
            const int column = int(input.probabilities.size());
            input.probabilities.push_back(kind == 5 ? .8 : .025 * (kind + 1));
            auto edge = [&](int row) {
                input.parent_det_ind.push_back(row);
                rows[row].push_back(column);
            };
            if (kind != 5)
                edge(2 * t + (kind == 1 || kind == 4));
            if (kind == 2)
                edge(2 * t + 1);
            if (kind >= 3 && kind < 5 && t + 1 < rounds)
                edge(2 * (t + 1) + (kind == 4));
            input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
            input.parent_obs_ptr.push_back(0);
        }
    }
    std::vector<int> ptr{0}, ind, times;
    for (int row = 0; row < input.detector_count; ++row) {
        ind.insert(ind.end(), rows[row].begin(), rows[row].end());
        ptr.push_back(int(ind.size()));
        times.push_back(row / 2);
    }
    PCM pcm(input.detector_count, int(input.probabilities.size()), ptr, ind);
    PCM logical(2, pcm.bit_count, {0, 4, 7}, {0, 5, 12, 29, 1, 11, 20});
    return {std::move(input), std::move(pcm), std::move(logical), std::move(times)};
}

static void window_cases(bool quick, int cooperative_threads, bool node_waves = false, bool hard = false,
                         SerialEnsembleMessagePrecision history = SerialEnsembleMessagePrecision::Float,
                         bool mixed_history = false) {
    constexpr int rounds = 5;
    auto fixture_window = window_fixture();
    if (hard)
        for (auto& probability : fixture_window.input.probabilities)
            if (probability > .5) probability = .02;
    const auto &input = fixture_window.input;
    const auto &pcm = fixture_window.pcm, &logical = fixture_window.logical;
    const auto &times = fixture_window.times;
    std::mt19937 random(28417);
    for (bool graphs : {false, true}) {
        for (int width : (hard ? std::vector<int>{3, 4, rounds} : std::vector<int>{3, rounds})) {
            for (int method = 0; method < (quick ? 1 : 3); ++method) {
                auto plan = std::make_shared<WindowPlan>(pcm, times, rounds, width, hard && width == 4 ? 2 : 1);
                SectorOptions<float> opts;
                opts.paths = 3;
                if (history != SerialEnsembleMessagePrecision::Float) {
                    opts.paths = 2;
                    opts.stop_at_first_valid_path = false;
                    opts.message_precision = history;
                    opts.llr_history = LlrHistoryMode::RoundMinimum;
                    // A mixed inner keeps a float path beside the integer one.
                    if (mixed_history) opts.path_message_precisions = {SerialEnsembleMessagePrecision::Float, history};
                }
                opts.passes = 5;
                opts.iterations_per_sector = 7;
                opts.interface_rule =
                    method ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
                opts.repair = method == 2 ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
                opts.node_lane_mode = node_waves ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
                opts.layered = node_waves;
                if (hard) {
                    opts.paths = 2;
                    opts.interface_rule = SectorInterfaceRule::Exact;
                    opts.exact_math = SectorExactMath::Double;
                    opts.stop_at_first_valid_path = false;
                    opts.proof = SectorProof::Syndrome;
                    opts.path_exchanges = {{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, true, .75},
                                           {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, .75}};
                }
                std::vector<std::unique_ptr<ldpc::SectorDecoder<float>>> cpu;
                std::vector<std::unique_ptr<gpu::SectorDecoder>> gpu;
                std::vector<gpu::SectorDecoder *> borrowed;
                for (const auto &slice : ldpc::window_detail::slices(*plan)) {
                    auto local = sector_window_input(input, slice);
                    if (hard && width < rounds) local.logical_sector = 0;
                    auto model = std::make_shared<SectorModel>(std::move(local));
                    auto scalar = opts;
                    scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
                    scalar.cuda_twin = true;
                    scalar.force_lane_width = 1;
                    scalar.node_lane_mode = SectorNodeLaneMode::Off;
                    cpu.push_back(std::make_unique<ldpc::SectorDecoder<float>>(model, scalar));
                    gpu::SectorExecution execution{0, 5, graphs};
                    execution.cooperative_threads = cooperative_threads;
                    gpu.push_back(std::make_unique<gpu::SectorDecoder>(model, opts, execution));
                    borrowed.push_back(gpu.back().get());
                }
                gpu::SlidingWindowDecoder<float> decoder(plan, borrowed, &logical, 3);
                require(decoder.chunk_shots() == 3, "sector window cap was not inherited");
                if (graphs) {
                    // Hold the outer shape/capacity fixed while a joined host
                    // call grows a borrowed sector's computational and pinned
                    // storage. Replay must observe its changed generation.
                    std::vector<std::uint8_t> target(pcm.check_count),
                        prediction(logical.check_count);
                    for (auto &bit : target)
                        bit = random() % 3 == 0;
                    decoder.batch_decode_flat(target, 1, prediction, true, false);
                    const auto expected = prediction;
                    const auto status = decoder.satisfied();
                    const auto captured = decoder.graph_captures();
                    const auto outer_bytes = decoder.window_workspace_bytes();
                    const auto &slice = plan->materialise(0);
                    std::vector<std::uint8_t> separate(5 * slice.pcm.check_count, 1),
                        physical(5 * slice.pcm.bit_count);
                    gpu.front()->batch_decode_flat(separate, 5, physical);
                    decoder.batch_decode_flat(target, 1, prediction, true, false);
                    require(prediction == expected && decoder.satisfied() == status,
                            "borrowed sector growth changed a window result");
                    require(decoder.graph_captures() > captured,
                            "borrowed sector growth retained a stale outer graph");
                    require(decoder.window_workspace_bytes() == outer_bytes,
                            "borrowed-sector regression grew the outer workspace");
                }
                for (std::size_t shots : {1U, 19U, 0U, 7U, 3U}) {
                    std::vector<std::uint8_t> target(shots * pcm.check_count),
                        actual(shots * pcm.bit_count), expected(actual.size()),
                        prediction(shots * logical.check_count);
                    for (auto &bit : target)
                        bit = random() % 3 == 0;
                    std::vector<std::uint8_t> residual;
                    sector_window_reference(*plan, cpu, target, shots, expected, residual,
                        [](auto, auto, const auto&, const auto&, const auto&) {});
                    decoder.batch_decode_flat(target, shots, actual, false, false);
                    require(actual == expected,
                            "sector device window differs from CPU residual oracle");
                    const auto status = decoder.satisfied();
                    if (history != SerialEnsembleMessagePrecision::Float && shots && shots <= 3) {
                        // An abandoned cold session keeps no generation alive.
                        decoder.start_stream(shots, false);
                        decoder.stream_close();
                        decoder.start_stream(shots, false);
                        std::vector<std::uint8_t> accumulated(prediction.size()), finished(prediction.size()), live_status(shots);
                        bool refused = false;
                        try { decoder.trim(); } catch (const std::logic_error&) { refused = true; }
                        require(refused, "history window trims under a live lease");
                        for (const auto& slice : ldpc::window_detail::slices(*plan)) {
                            while (decoder.stream_next_round() >= 0 && decoder.stream_next_round() < slice.end) {
                                const int round = decoder.stream_next_round();
                                const auto rows = decoder.stream_next_rows();
                                std::vector<std::uint8_t> values(shots * rows.size());
                                for (std::size_t shot = 0; shot < shots; ++shot)
                                    for (std::size_t row = 0; row < rows.size(); ++row)
                                        values[shot * rows.size() + row] = target[shot * pcm.check_count + rows[row]];
                                bool rejected = false;
                                try { decoder.stream_push_round(round + 1, values); }
                                catch (const std::invalid_argument&) { rejected = true; }
                                require(rejected && decoder.stream_next_round() == round, "history live exception advances state");
                                decoder.stream_push_round(round, values);
                            }
                            require(decoder.stream_decode_ready(), "history live window is not ready");
                            const auto& commit = decoder.stream_pending();
                            require(commit.corrections.empty(), "history live window publishes withheld corrections");
                            for (std::size_t b = 0; b < accumulated.size(); ++b) accumulated[b] ^= commit.logical_delta[b];
                            decoder.stream_acknowledge();
                        }
                        decoder.stream_finish(finished, live_status);
                        require(finished == accumulated && live_status == status, "history live publication or proof changes");
                        require(finished == ldpc_test::syndromes_of(logical, expected), "history live window differs from CPU cold oracle");
                        decoder.stream_close();
                        decoder.trim();
                        decoder.batch_decode_flat(target, shots, actual, false, false);
                        require(actual == expected && decoder.satisfied() == status, "history trim/readmission changes the CPU oracle result");
                    }
                    decoder.batch_decode_flat(target, shots, prediction, true, false);
                    decoder.batch_decode_flat(target, shots, prediction, true, false);
                    require(status == decoder.satisfied(),
                            "sector window logical route changed status");
                    for (std::size_t shot = 0; shot < shots; ++shot) {
                        bool valid = true;
                        for (int row = 0; row < pcm.check_count; ++row)
                            valid &= residual[shot * pcm.check_count + row] == 0;
                        require(bool(status[shot]) == valid,
                                "sector window published a false proof");
                    }
                    require(prediction == ldpc_test::syndromes_of(logical, expected), "sector window logical mismatch");
                }
                if (graphs)
                    require(decoder.graph_launches() > decoder.graph_captures(),
                            "sector window graphs did not replay");
            }
        }
    }
}

// Logical-sector windows on the window fixture with observables O = M A_s (M: each round's sector-s detector and
// the sum of them all), which factor through sector s's groups by construction: any correction c with A_s c = s_s
// has O c = M s_s, so every flagged shot must publish exactly M s_s, whatever its other sector's residual. The full
// width publishes the whole CUDA owner's logical bytes and flags; `hard` runs the feedback/hard_reweight cohort.
static void logical_sector_window_cases(int cooperative_threads, bool hard) {
    constexpr int rounds = 5, sector = 1;
    auto fixture_window = window_fixture();
    auto &input = fixture_window.input;
    if (hard)
        for (auto &probability : input.probabilities)
            if (probability > .5) probability = .02;
    const auto &pcm = fixture_window.pcm;
    const auto &times = fixture_window.times;
    std::vector<std::vector<int>> m_rows;
    for (int t = 0; t < rounds; ++t) m_rows.push_back({2 * t + sector});
    m_rows.push_back({});
    for (int t = 0; t < rounds; ++t) m_rows.back().push_back(2 * t + sector);
    input.observable_count = int(m_rows.size());
    input.parent_obs_ind.clear();
    input.parent_obs_ptr = {0};
    std::vector<std::vector<int>> obs_rows(m_rows.size());
    for (std::size_t p = 0; p < input.probabilities.size(); ++p) {
        for (std::size_t k = 0; k < m_rows.size(); ++k) {
            unsigned parity = 0;
            for (int e = input.parent_det_ptr[p]; e < input.parent_det_ptr[p + 1]; ++e)
                parity ^= std::count(m_rows[k].begin(), m_rows[k].end(), input.parent_det_ind[e]) != 0;
            if (parity) {
                input.parent_obs_ind.push_back(int(k));
                obs_rows[k].push_back(int(p));
            }
        }
        input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
    }
    std::vector<int> obs_ptr{0}, obs_ind;
    for (const auto &row : obs_rows) {
        obs_ind.insert(obs_ind.end(), row.begin(), row.end());
        obs_ptr.push_back(int(obs_ind.size()));
    }
    const PCM logical(int(m_rows.size()), pcm.bit_count, obs_ptr, obs_ind);
    const auto whole = std::make_shared<SectorModel>(input);
    const auto scope = sector_detail::logical_sector_scope(*whole, pcm, &logical);
    require(scope.sector == sector, "the constructed observables do not factor through sector 1");
    std::mt19937 random(9137);
    std::size_t flagged = 0, compared = 0;
    for (bool graphs : {false, true}) {
        for (auto [width, stride] : {std::pair{3, 1}, std::pair{4, 2}, std::pair{rounds, 1}}) {
            auto plan = std::make_shared<WindowPlan>(pcm, times, rounds, width, stride);
            SectorOptions<float> opts;
            opts.paths = 3;
            opts.passes = 5;
            opts.iterations_per_sector = 7;
            opts.interface_rule = SectorInterfaceRule::MinSum;
            opts.repair = SectorRepair::SectorLsd;
            opts.proof = SectorProof::LogicalSector;
            if (hard) {
                opts.paths = 2;
                opts.interface_rule = SectorInterfaceRule::Exact;
                opts.exact_math = SectorExactMath::Double;
                opts.stop_at_first_valid_path = false;
                opts.path_exchanges = {{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, true, .75},
                                       {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, .75}};
            }
            gpu::SectorExecution execution{0, 5, graphs};
            execution.cooperative_threads = cooperative_threads;
            std::vector<std::unique_ptr<gpu::SectorDecoder>> inners;
            std::vector<gpu::SectorDecoder *> borrowed;
            for (const auto &slice : ldpc::window_detail::slices(*plan)) {
                auto local = sector_window_input(input, slice);
                auto options = opts;
                if (width < rounds) {
                    local.logical_sector = scope.sector;
                    options.window_proof_model = whole;
                }
                inners.push_back(std::make_unique<gpu::SectorDecoder>(
                    std::make_shared<SectorModel>(std::move(local)), options, execution));
                borrowed.push_back(inners.back().get());
            }
            gpu::SlidingWindowDecoder<float> decoder(plan, borrowed, &logical, 3, whole.get());
            gpu::SectorDecoder owner(whole, opts, execution);
            for (std::size_t shots : {1U, 19U, 0U, 7U}) {
                // Realisable targets: the syndromes of random parent sets, the all-zero one included.
                std::vector<std::uint8_t> target(shots * pcm.check_count), prediction(shots * logical.check_count),
                    want(prediction.size());
                for (std::size_t shot = 1; shot < shots; ++shot)
                    for (std::size_t p = 0; p < input.probabilities.size(); ++p)
                        if (random() % 8 == 0)
                            for (int e = input.parent_det_ptr[p]; e < input.parent_det_ptr[p + 1]; ++e)
                                target[shot * pcm.check_count + input.parent_det_ind[e]] ^= 1;
                decoder.batch_decode_flat(target, shots, prediction, true, false);
                const auto status = decoder.satisfied();
                for (std::size_t shot = 0; shot < shots; ++shot) {
                    if (!status[shot]) continue;
                    ++flagged;
                    for (std::size_t k = 0; k < m_rows.size(); ++k) {
                        unsigned parity = 0;
                        for (int row : m_rows[k]) parity ^= target[shot * pcm.check_count + row];
                        require(prediction[shot * logical.check_count + k] == parity,
                                "a flagged logical-sector window shot published other than M s_s");
                    }
                }
                if (width == rounds) {
                    owner.batch_decode_flat(target, shots, want, true);
                    require(prediction == want, "a full-width logical-sector window differs from the whole owner");
                    for (std::size_t shot = 0; shot < shots; ++shot)
                        require(bool(status[shot]) == bool(owner.results()[shot].valid),
                                "a full-width logical-sector window flag differs from the whole owner");
                    compared += shots;
                }
            }
        }
    }
    require(flagged > 0 && compared > 0, "the logical-sector window cells flagged or compared no shot");
}

static void window_model_validation() {
    SectorModelInput input;
    input.detector_count = 2;
    input.detector_sector = {0, 1};
    input.probabilities = {.1, 1, 0};
    input.parent_det_ptr = {0, 1, 2, 3};
    input.parent_det_ind = {0, 1, 0};
    input.parent_obs_ptr = {0, 0, 0, 0};
    SectorOptions<float> options;
    options.interface_rule = SectorInterfaceRule::MinSum;
    options.repair = SectorRepair::None;
    gpu::SectorDecoder inner(std::make_shared<SectorModel>(std::move(input)), options);
    const auto construct = [&](const PCM &matrix) {
        auto plan = std::make_shared<WindowPlan>(matrix, std::vector<int>{0, 0}, 1, 1, 1);
        return std::make_unique<gpu::SlidingWindowDecoder<float>>(
            plan, std::vector<gpu::SectorDecoder *>{&inner});
    };
    // Moving a fixed-zero column preserves every correction and proof.
    auto valid = construct(PCM(2, 3, {0, 1, 3}, {0, 1, 2}));
    std::vector<std::uint8_t> target{1, 1}, correction(3);
    valid->batch_decode_flat(target, 1, correction);
    require(correction == std::vector<std::uint8_t>({1, 1, 0}),
            "fixed-parent window identity changed");
    for (const auto &matrix : {
             PCM(2, 3, {0, 1, 3}, {2, 0, 1}),  // moved stochastic incidence
             PCM(2, 3, {0, 3, 3}, {0, 1, 2})   // moved fixed-one offset
         }) {
        bool rejected = false;
        try {
            (void)construct(matrix);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "mismatched sector parent matrix was accepted by a window");
    }
}

static void packed_result_cases() {
    // Odd byte output widths straddle typed record boundaries. Logical output
    // can also be wider than physical output, or have no columns at all.
    for (int observables : {0, 43}) {
        auto in = fixture(31, false);
        in.observable_count = observables;
        in.parent_obs_ind.clear();
        in.parent_obs_ptr.assign(1, 0);
        for (std::size_t p = 0; p < in.probabilities.size(); ++p) {
            for (int row = 0; row < observables; ++row)
                if ((p + std::size_t(row)) % 3 == 0)
                    in.parent_obs_ind.push_back(row);
            in.parent_obs_ptr.push_back(int(in.parent_obs_ind.size()));
        }
        auto model = std::make_shared<SectorModel>(std::move(in));
        SectorOptions<float> options;
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.repair = SectorRepair::None;
        options.paths = 4;
        for (bool graphs : {false, true})
            for (bool streamed : {false, true})
                run_launch(model, options, graphs, 32, 129, streamed);
    }
    SectorModelInput in;
    in.detector_count = 3;
    in.detector_sector = {0, 0, 0};
    in.probabilities = {.1, .2};
    in.parent_det_ptr = {0, 3, 6};
    in.parent_det_ind = {0, 1, 2, 0, 1, 2};
    in.parent_obs_ptr = {0, 0, 0};
    auto model = std::make_shared<SectorModel>(std::move(in), SectorDecomposition::Parent);
    SectorOptions<float> options;
    options.interface_rule = SectorInterfaceRule::MinSum;
    options.repair = SectorRepair::None;
    options.stop_at_first_valid = false;
    options.passes = 2;
    options.iterations_per_sector = 1;
    // A cap whose (max local degree + 3) multiple leaves float is refused at
    // preparation, so no float sum of this model reaches a non-finite value.
    options.llr_cap = std::numeric_limits<float>::max();
    bool refused = false;
    try {
        gpu::SectorDecoder decoder(model, options, gpu::SectorExecution{0, 7, false, false});
    } catch (const std::exception &error) {
        refused = std::string_view(error.what()).starts_with("sector: llr_cap is too large for this model");
    }
    require(refused, "a float sector with an unbounded llr_cap constructed");
}
static SectorModelInput rewrite_fixture_input() {
    SectorModelInput input;
    input.detector_count = 6;
    input.observable_count = 1;
    input.detector_sector = {0, 0, 0, 1, 1, 1};
    input.parent_det_ptr = input.parent_obs_ptr = {0};
    for (int j = 0; j < 13; ++j) {
        input.probabilities.push_back(j == 12 ? 1.0 : j == 2 ? .7 : .02 + .01 * j);
        if (j < 6) {
            for (int d = 0; d < 6; ++d) input.parent_det_ind.push_back(d);
        } else {
            input.parent_det_ind.push_back((j - 6) % 6);
        }
        if (j % 2 == 0) input.parent_obs_ind.push_back(0);
        input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
        input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
    }
    return input;
}
// Rewrites must transform the target basis and give deterministic auxiliaries
// neutral priors. Exhaust every syndrome, including inconsistent row-XOR
// targets, with original-parent proof and both repair geometries.
static void rewrite_cases(bool typed = false, int cooperative_threads = 32, bool bounded = false) {
    const auto input = rewrite_fixture_input();
    for (int mode = 0; mode < 3; ++mode) {
        SectorRewriteOptions rewrite;
        rewrite.max_bicliques = mode == 0 ? 0 : 3;
        rewrite.max_row_xors = mode == 1 ? 0 : 3;
        auto prepared_input = input;
        if (mode == 2) {
            // Disjoint opportunities preserve a biclique after the row XOR;
            // repeated augmentation must not mix detector and group offsets.
            const std::vector<std::vector<int>> rows{
                {6, 7, 8, 9}, {6, 7, 8, 9, 10}, {0, 1, 2, 3}, {0, 1, 2, 4},
                {0, 1, 2, 5}, {0}, {1}, {2}, {6}, {7}, {8}, {9}};
            prepared_input.detector_count = 24;
            prepared_input.detector_sector.assign(24, 0);
            std::fill(prepared_input.detector_sector.begin() + 12,
                      prepared_input.detector_sector.end(), 1);
            prepared_input.parent_det_ptr = {0};
            prepared_input.parent_det_ind.clear();
            for (int j = 0; j < 13; ++j) {
                const int source = j == 11 ? 0 : j;
                for (int sector = 0; sector < 2; ++sector)
                    for (int row = 0; row < 12; ++row)
                        if (j == 12 ? row == 0 :
                            std::find(rows[row].begin(), rows[row].end(), source) != rows[row].end())
                            prepared_input.parent_det_ind.push_back(12 * sector + row);
                prepared_input.parent_det_ptr.push_back(int(prepared_input.parent_det_ind.size()));
            }
            rewrite.max_row_xors = 1;
            rewrite.max_bicliques = 4;
        }
        auto model = std::make_shared<SectorModel>(prepared_input, SectorDecomposition::Parent, rewrite);
        require(model->rewrite_plan(0).active() && model->rewrite_plan(1).active(),
                "rewrite fixture did not prepare both sectors");
        if (mode != 0)
            require(model->rewrite_plan(0).auxiliary_count() > 0,
                    "rewrite fixture lacks auxiliary columns");
        if (mode != 1)
            require(model->rewrite_plan(0).row_xor_count() > 0,
                    "rewrite fixture lacks target-basis operations");
        const auto formats = precision_formats();
        for (int config = 0; config < (bounded ? 1 : typed ? 2 * int(formats.size()) : 6); ++config) {
            SectorOptions<float> options;
            options.interface_rule = config & 1 ? SectorInterfaceRule::Exact
                                                 : SectorInterfaceRule::MinSum;
            options.repair = config / 2 == 0 ? SectorRepair::None
                            : config / 2 == 1 ? SectorRepair::SectorLsd : SectorRepair::SectorOsd;
            options.paths = 3;
            options.passes = 6;
            options.iterations_per_sector = 3 * (1 + config % 2);
            options.warm = config % 3 != 0;
            options.layered = config % 3 != 1;
            options.stop_at_first_valid_path = config % 3 == 0;
            options.stop_at_first_valid = false;
            options.node_lane_mode = config & 1 ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
            if (typed) {
                options.message_precision = formats[std::size_t(config) % formats.size()];
                options.message_frac_bits = precision_fraction(options.message_precision, config);
                options.axis = config < int(formats.size()) ? SectorAxis::Horizontal : SectorAxis::Vertical;
                options.node_lane_mode = SectorNodeLaneMode::Force;
                options.prior_policy = config & 1 ? SectorPriorPolicy::FixedMarginals : SectorPriorPolicy::Feedback;
            }
            run_launch(model, options, true, cooperative_threads, bounded ? 3 : 33);
        }
    }
}
// Parent decomposition preserves the intended row degrees. Repeated equal
// priors, neutral priors and signed priors exercise tied minima, strict-zero
// parity and integer clipping across all subgroup/warp edge tails.
static std::shared_ptr<const SectorModel> precision_degree_model() {
    SectorModelInput input;
    const std::vector<int> degrees{1, 2, 7, 8, 15, 16, 31, 32, 33, 64};
    input.detector_count = int(2 * degrees.size());
    input.observable_count = 2;
    input.parent_det_ptr = input.parent_obs_ptr = {0};
    for (int row = 0; row < input.detector_count; ++row)
        input.detector_sector.push_back(std::uint8_t(row & 1));
    for (std::size_t row = 0; row < degrees.size(); ++row)
        for (int edge = 0; edge < degrees[row]; ++edge) {
            input.probabilities.push_back(edge % 5 == 0 ? .5 : edge % 5 == 1 ? .8 : .001);
            input.parent_det_ind.push_back(int(2 * row));
            input.parent_det_ind.push_back(int(2 * row + 1));
            input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
            if (edge & 1) input.parent_obs_ind.push_back(int(row & 1));
            input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
        }
    return std::make_shared<SectorModel>(std::move(input), SectorDecomposition::Parent);
}
static std::vector<SerialEnsembleMessagePrecision> precision_formats() {
    return {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int16, SerialEnsembleMessagePrecision::Int8};
}
static int precision_fraction(SerialEnsembleMessagePrecision precision, int choice) {
    if (precision == SerialEnsembleMessagePrecision::Int16) return 5 + (choice >> 1) % 4;
    if (precision == SerialEnsembleMessagePrecision::Int8) return (choice >> 1) % 4;
    return 6;
}
// Node-wave tasks without work capture, the entries a call runs with statistics off, on every store (float, int16,
// int8 and a mixed cohort), interface (lane and double exact, min-sum), history, task width, ordered prefix, per-path
// numerics and intervisit repair, against the CPU twin: the breadth of the production kernel families. The sanitiser
// form runs fewer variants, shots and iterations. Checking every instance a kernel change touches is a gate step.
static void uncaptured_wave_cases(bool bounded) {
    int cases = 0;
    const auto model = precision_degree_model();
    const SerialEnsembleMessagePrecision F = SerialEnsembleMessagePrecision::Float, S = SerialEnsembleMessagePrecision::Int16,
        A = SerialEnsembleMessagePrecision::Int8;
    for (int store = 0; store < 4; ++store)
    for (int rule = 0; rule < 3; ++rule)
    for (int variant = 0; variant < 10; ++variant)
    for (const int threads : {32, 64, 128}) {
        // The sanitiser form keeps every store, interface, history and width on the plain variant, and one of the
        // ordered, per-path and intervisit variants a (store, interface) pair.
        if (bounded && (variant & ~1) != 0 && (variant & ~1) != std::array{2, 4, 8}[(store + rule) % 3]) continue;
        const bool intervisit = variant >= 8, ordered = !intervisit && (variant & 2), history = variant & 1;
        // CUDA refuses a floating round-minimum history under the row repair (an ordered cohort's repair).
        if (store == 0 && history && ordered) continue;
        SectorOptions<float> o;
        if (store < 3) o.message_precision = store == 0 ? F : store == 1 ? S : A;
        else o.path_message_precisions = {S, F, A, F, S, F, A, F};
        o.interface_rule = rule == 2 ? SectorInterfaceRule::MinSum : SectorInterfaceRule::Exact;
        if (rule < 2) o.exact_math = rule == 1 ? SectorExactMath::Double : SectorExactMath::Lane;
        o.llr_history = history ? LlrHistoryMode::RoundMinimum : LlrHistoryMode::Final;
        if (variant & 4) o.path_min_sum_normalizations = {.625f, .75f, .875f, 1.f, .625f, .75f, .875f, 1.f};
        o.paths = 8; o.passes = 3; o.iterations_per_sector = bounded ? 2 : 3; o.layered = true;
        o.stop_at_first_valid = false; o.stop_at_first_valid_path = ordered;
        o.repair = intervisit || history ? SectorRepair::SectorLsd : SectorRepair::None;   // a repair reads the history
        if (intervisit) o.intervisit_repair = SectorIntervisitRepair::EveryVisit;
        o.node_lane_mode = SectorNodeLaneMode::Force;
        // The ordered prefix needs more tasks than the device holds at once: 256 shots of eight paths at 64 and 128
        // lanes, 1,024 at 32. A call of 16 shots or fewer takes the 512-lane small launch, 65 the batch entry.
        const std::size_t shots = ordered ? (threads == 32 ? 1024 : 256) : bounded ? 65 : 129;
        run_launch(model, o, true, threads, shots, false, shots, {}, false);
        ++cases;
    }
    std::cout << "CUDA node-wave tasks without work capture passed: cases=" << cases << '\n';
}
static void precision_cases(bool bounded) {
    int cases = 0;
    const auto degree_model = precision_degree_model();
    for (auto precision : precision_formats())
        for (auto axis : {SectorAxis::Horizontal, SectorAxis::Vertical}) {
            for (int config = 0; config < (bounded ? 3 : 12); ++config) {
                auto model = std::make_shared<SectorModel>(fixture(31 + config % 2, false));
                SectorOptions<float> o;
                o.axis = axis;
                o.message_precision = precision;
                o.message_frac_bits = precision_fraction(precision, config);
                o.interface_rule = config & 1 ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
                o.paths = 3;
                o.passes = 6;
                o.iterations_per_sector = 6;
                o.warm = config % 3 != 1;
                o.prior_policy = config % 3 == 2 ? SectorPriorPolicy::FixedMarginals : SectorPriorPolicy::Feedback;
                o.layered = config % 3 != 0;
                o.stop_at_first_valid = config % 3 == 1;
                o.stop_at_first_valid_path = config % 2 == 0;
                o.local_check_interval = config % 3;
                o.llr_cap = 30;
                o.min_sum_normalization = .75f;
                o.min_sum_offset = o.message_frac_bits ? .5f : 0.f;
                o.min_sum_clamp = 6;
                o.repair = config % 3 == 0 ? SectorRepair::None :
                           config % 3 == 1 ? SectorRepair::SectorLsd : SectorRepair::SectorOsd;
                o.node_lane_mode = config % 2 == 0
                    ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
                run_launch(model, o, config % 3 != 0, 32, 33, config % 3 == 2);
                ++cases;
                // Above llr_cap 60 a MinSum int16 path runs the floating interface, on both backends.
                if (precision == SerialEnsembleMessagePrecision::Int16 && config == 0) {
                    auto wide = o;
                    wide.llr_cap = 61;
                    run_launch(model, wide, true, 32, 33, false);
                    ++cases;
                }
            }
            SectorOptions<float> o;
            o.axis = axis;
            o.message_precision = precision;
            o.message_frac_bits = precision_fraction(precision, 3);
            o.interface_rule = SectorInterfaceRule::MinSum;
            o.paths = 3;
            o.passes = 4;
            o.iterations_per_sector = 3;
            o.stop_at_first_valid = o.stop_at_first_valid_path = false;
            o.local_check_interval = 0;
            o.llr_cap = 2;
            o.min_sum_normalization = .75f;
            o.repair = SectorRepair::None;
            o.layered = true;
            for (bool node : {false, true}) {

                o.node_lane_mode = node ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
                const auto tiles_before = axis == SectorAxis::Horizontal ? wave_tiles : vertical_tiles;
                run_launch(degree_model, o, true, 32, bounded ? 3 : 17, false);
                if (node) require((axis == SectorAxis::Horizontal ? wave_tiles : vertical_tiles) > tiles_before, "typed node-wave case did not execute parallel nodes");
                ++cases;
            }
            SectorModelInput empty;
            empty.parent_det_ptr = empty.parent_obs_ptr = {0};
            o.paths = 33;
            o.node_lane_mode = SectorNodeLaneMode::Off;
            run_launch(std::make_shared<SectorModel>(std::move(empty)), o, true, 32, 1, false);
            ++cases;
        }
    std::cout << "CUDA typed H/V parity passed: cases=" << cases << '\n';
}
// Each wide task owns a complete CTA. Compare all published state to the
// maintained scalar decoder across the independent launch and inference axes.
static void cooperative_cases(bool bounded) {
    const auto waves = node_wave_model();
    const auto degrees = precision_degree_model();
    const auto compact = std::make_shared<SectorModel>(fixture(37, false));
    int cases = 0;
    for (int width : {64, 128})
        for (auto precision : precision_formats())
            for (int config = 0; config < (bounded ? 4 : 12); ++config) {
                const auto model = config % 3 == 0 ? compact : config % 3 == 1 ? waves : degrees;
                SectorOptions<float> o;
                o.paths = config % 4 == 3 ? 33 : 4;
                o.passes = 6;
                o.iterations_per_sector = 6;
                o.axis = config % 3 == 2 ? SectorAxis::Vertical : SectorAxis::Horizontal;
                o.node_lane_mode = config % 4 == 0 ? SectorNodeLaneMode::Off : SectorNodeLaneMode::Force;
                o.message_precision = precision;
                o.message_frac_bits = precision_fraction(precision, config);
                o.interface_rule = config & 1 ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
                o.warm = config % 3 != 0;
                o.layered = config % 2 == 0;
                o.llr_cap = 30;
                o.stop_at_first_valid_path = config % 2 == 0;
                o.stop_at_first_valid = config % 3 == 0;
                o.min_feedback_visits = o.stop_at_first_valid ? 1 : 0;
                o.local_check_interval = config % 3;
                o.repair = config % 3 == 0 ? SectorRepair::SectorLsd :
                           config % 3 == 1 ? SectorRepair::None : SectorRepair::SectorOsd;
                if (config % 4 == 3) {
                    o.layered = false;
                    for (int path = 0; path < o.paths; ++path)
                        for (int sector = 0; sector < 2; ++sector) {
                            const bool vertical = (path + sector) % 2;
                            const auto& graph = model->local_graph(sector);
                            std::vector<int> order(vertical ? graph.columns : graph.rows);
                            std::iota(order.begin(), order.end(), 0);
                            if (path & 1) std::reverse(order.begin(), order.end());
                            o.explicit_orders.push_back(std::move(order));
                            o.explicit_axes.push_back(vertical ? SectorAxis::Vertical : SectorAxis::Horizontal);
                        }
                }
                run_launch(model, o, config % 2 == 0, width, bounded ? 3 : 17, config % 3 == 2);
                ++cases;
            }
    for (int width : {64, 128}) {
        candidate_cases(width, bounded);
        rewrite_cases(true, width, bounded);
        SectorModelInput empty;
        empty.parent_det_ptr = empty.parent_obs_ptr = {0};
        const auto model = std::make_shared<SectorModel>(std::move(empty));
        SectorOptions<float> o;
        o.paths = 33; o.interface_rule = SectorInterfaceRule::MinSum; o.repair = SectorRepair::None;
        for (bool prefix : {false, true}) {
            o.stop_at_first_valid_path = prefix;
            run_launch(model, o, true, width, 1, false);
        }
    }
    require(wave_tiles && wave_rows && vertical_tiles,
            "cooperative cases did not exercise both parallel axes");
    std::cout << "CUDA cooperating CTA parity passed: primary_configs=" << cases
              << " wave_tiles=" << wave_tiles << " wave_rows=" << wave_rows
              << " vertical_tiles=" << vertical_tiles
              << " validated_physical_and_logical_shots=" << validated_payload_shots << '\n';
}
static bool same_result(const gpu::SectorResult &a, const gpu::SectorResult &b) {
    return a.valid == b.valid && a.route == b.route && a.cost == b.cost && a.path == b.path &&
           a.checkpoint == b.checkpoint && a.repairs == b.repairs && a.paths_started == b.paths_started &&
           a.node_wave_tiles == b.node_wave_tiles && a.node_wave_rows == b.node_wave_rows &&
           std::memcmp(&a.vertical, &b.vertical, sizeof(a.vertical)) == 0;
}
// One feedback path with no repair stores its local messages, two publications and one cavity at the path's width.
static void local_storage_width_cases() {
    const auto model = std::make_shared<SectorModel>(fixture(37, false));
    std::size_t fixed_bytes = 0;
    std::size_t local_values = 0;
    for (int s = 0; s < 2; ++s)
        local_values += std::size_t(model->local_graph(s).columns) + model->local_graph(s).csr_ind.size();
    for (auto precision : precision_formats()) {
        SectorOptions<float> o;
        o.message_precision = precision;
        o.message_frac_bits = precision_fraction(precision, 3);
        o.interface_rule = SectorInterfaceRule::MinSum;
        o.repair = SectorRepair::None;
        gpu::SectorDecoder decoder(model, o, gpu::SectorExecution{0, 1, false});
        std::vector<std::uint8_t> input(model->detector_count(), 1), out(model->input_parent_count());
        decoder.batch_decode_flat(input, 1, out);
        const std::size_t width = precision == SerialEnsembleMessagePrecision::Float ? sizeof(float)
            : precision == SerialEnsembleMessagePrecision::Int16 ? sizeof(std::int16_t) : sizeof(std::int8_t);
        require(decoder.local_message_storage_bytes() == width * local_values,
                "local posteriors and messages must use the path's precision");
        const auto typed_bytes = width * (local_values + 3 * std::size_t(model->parent_count()));
        const auto bytes = decoder.device_workspace_bytes();
        if (precision == SerialEnsembleMessagePrecision::Float) fixed_bytes = bytes - typed_bytes;
        require(bytes == fixed_bytes + typed_bytes, "feedback frames must use the path's precision");
    }
}
static void multipass_recurrence_cases(bool bounded) {
    std::uint64_t comparisons = 0, repairs = 0, auxiliaries = 0, cache_build_edges = 0;
    for (const auto& model : sector_multipass_reference::models()) {
        for (int s = 0; s < 2; ++s) auxiliaries += unsigned(model->rewrite_plan(s).auxiliary_count());
        const auto checks = std::size_t(model->detector_count()), bits = std::size_t(model->input_parent_count());
        const auto logs = std::size_t(model->observable_count());
        const std::size_t shots = bounded ? 9 : 19;
        std::vector<std::uint8_t> targets(shots * checks), output(shots * bits), logical(shots * logs);
        for (std::size_t shot = 0; shot < shots; ++shot) for (std::size_t d = 0; d < checks; ++d)
            targets[shot * checks + d] = model->syndrome_shift()[d] ^ std::uint8_t(shot && (((37U * shot + 13U) >> d) & 1U));
        std::size_t index = 0;
        auto configurations = sector_multipass_reference::configurations(bounded);
        const auto explicit_paths = sector_multipass_reference::explicit_configurations(*model);
        configurations.insert(configurations.end(), explicit_paths.begin(), explicit_paths.end());
        for (auto options : configurations) {
            options.node_lane_mode = SectorNodeLaneMode::Force;
            gpu::SectorExecution execution;
            execution.chunk_shots = 7; execution.use_cuda_graph = true;
            execution.collect_statistics = true;
            execution.cooperative_threads = index++ & 1U ? 128 : 32;
            execution.stream_chunks = true;
            gpu::SectorDecoder decoder(model, options, execution);
            // Alternate replay order after captures, including partial chunks.
            for (int repeat = 0; repeat < 2; ++repeat) {
                if (repeat) for (std::size_t shot = 0; shot < shots / 2; ++shot)
                    for (std::size_t d = 0; d < checks; ++d)
                        std::swap(targets[shot * checks + d], targets[(shots - 1 - shot) * checks + d]);
                decoder.batch_decode_flat(targets, shots, output);
                const auto actual = decoder.results();
                decoder.batch_decode_flat(targets, shots, logical, true);
                for (std::size_t shot = 0; shot < shots; ++shot) {
                    const auto target = std::span<const std::uint8_t>(targets.data() + shot * checks, checks);
                    auto oracle_options = options;
                    oracle_options.node_lane_mode = SectorNodeLaneMode::Off;
                    const auto expected = options.paths == 1
                        ? sector_multipass_reference::run(*model, oracle_options, target, nullptr, true)
                        : sector_multipass_reference::run_paths(*model, oracle_options, target, {}, true);
                    repairs += unsigned(expected.repairs);
                    const auto& meta = actual[shot];
                    cache_build_edges += meta.vertical.build_edges;
                    require(std::equal(expected.bits.begin(), expected.bits.end(), output.begin() + shot * bits) &&
                            std::equal(expected.logical.begin(), expected.logical.end(), logical.begin() + shot * logs) &&
                            meta.valid == expected.valid && meta.route == expected.route && meta.cost == expected.cost &&
                            meta.path == expected.path && meta.checkpoint == expected.checkpoint && meta.repairs == expected.repairs,
                            "CUDA independent complete-visit recurrence, posterior repair or graph replay differs");
                    ++comparisons;
                }
            }
        }
    }
    require(auxiliaries > 0 && repairs > 0 && cache_build_edges > 0,
            "CUDA independent recurrence must reach auxiliary, posterior repair and vertical cache state");
    std::cout << "CUDA independent multipass recurrence passed: " << comparisons << " cases, " << repairs << " repairs\n";
}

static void path_alpha_host_cases() {
    SectorOptions<float> options;
    options.paths = 3;
    options.path_min_sum_normalizations = {.5f, .5f, .5f};
    validate_sector_options(options);
    const auto uniform = sector_detail::prepare_sector_path_numerics(options);
    require(uniform.size() == 1 && uniform.front().normalization == .5f &&
            options.min_sum_normalization == 1, "uniform path alpha changed configured scalar or failed to collapse");
    options.path_min_sum_normalizations = {1, .5f, .75f};
    options.path_visit_options = {{5, 3, 0}, {2, 1, 1}, {4, 3, 0}};
    validate_sector_options(options);
    require(sector_detail::prepare_sector_path_numerics(options).size() == 3,
            "independent path alphas collapsed");
    int refusals = 0;
    for (const auto values : {std::vector<float>{1, .5f}, {1, 0, 1},
            {1, std::numeric_limits<float>::infinity(), 1},
            {1, std::numeric_limits<float>::quiet_NaN(), 1}}) {
        auto bad = options;
        bad.path_min_sum_normalizations = values;
        try { validate_sector_options(bad); }
        catch (const std::exception&) { ++refusals; }
    }
    options.message_precision = SerialEnsembleMessagePrecision::Int8;
    options.message_frac_bits = 2;
    options.path_min_sum_normalizations = {1, .5f, 1.01f};
    try { validate_sector_options(options); }
    catch (const std::exception&) { ++refusals; }
    require(refusals == 5, "path alpha validation missed a malformed or unrepresentable value");
}

static void path_fraction_host_cases() {
    SectorOptions<float> options;
    options.paths = 3;
    options.message_precision = SerialEnsembleMessagePrecision::Int8;
    options.message_frac_bits = 2;
    options.path_message_frac_bits = {3, 3, 3};
    validate_sector_options(options);
    const auto uniform = sector_detail::prepare_sector_path_numerics(options);
    require(uniform.size() == 1 && uniform.front().q8.frac_bits == 3 && options.message_frac_bits == 2,
            "uniform path fraction did not collapse or changed configured scalar");
    options.path_message_frac_bits = {0, 2, 3};
    options.path_min_sum_normalizations = {1, .5f, .75f};
    options.path_visit_options = {{5,3,0}, {2,1,1}, {4,3,0}};
    validate_sector_options(options);
    const auto independent = sector_detail::prepare_sector_path_numerics(options);
    require(independent.size() == 3 && independent[0].q8.frac_bits == 0 &&
            independent[1].q8.frac_bits == 2 && independent[2].q8.frac_bits == 3,
            "independent path fractions did not resolve");
    int refusals = 0;
    const auto refuses = [&](const auto& bad) {
        try { validate_sector_options(bad); }
        catch (const std::exception&) { ++refusals; }
    };
    for (const auto& values : {std::vector<int>{0,2}, {0,-1,3}, {0,2,4}}) {
        auto bad = options; bad.path_message_frac_bits = values; refuses(bad);
    }
    auto native = options;
    native.message_precision = SerialEnsembleMessagePrecision::Float; native.message_frac_bits = 6;
    refuses(native);
    auto wide = options;
    wide.message_precision = SerialEnsembleMessagePrecision::Int16; wide.message_frac_bits = 6;
    for (const auto& values : {std::vector<int>{4,6,8}, {5,6,9}}) {
        wide.path_message_frac_bits = values; refuses(wide);
    }
    auto rounded_zero = options;
    rounded_zero.min_sum_offset = .25f;
    refuses(rounded_zero); // valid scalar f2, invalid path f0 offset
    require(refusals == 7, "path fractions missed native, band, shape or coupled-policy refusal");
}

// The fixtures' explicit layered orders, a fixed block order per (path, sector): path 0 the colour blocks in
// canonical order, path k > 0 those blocks shuffled by the seed's path-k draw. The witness masks below were
// chosen against these orders, so the fixtures keep them whatever order family the library generates.
template <class Real>
static std::vector<std::vector<int>> fixture_orders(const SectorModel& model, const SectorOptions<Real>& options) {
    std::vector<std::vector<int>> result(static_cast<std::size_t>(options.paths) * 2U);
    for (int sector = 0; sector < 2; ++sector) {
        const auto& g = model.local_graph(sector);
        const bool horizontal = options.axis == SectorAxis::Horizontal;
        const auto axis = horizontal ? axis_layering::AxisIncidence{g.csr_ptr.data(), g.csr_ind.data(),
                g.csc_ptr.data(), g.csc_row.data(), g.rows, g.columns}
            : axis_layering::AxisIncidence{g.csc_ptr.data(), g.csc_row.data(),
                g.csr_ptr.data(), g.csr_ind.data(), g.columns, g.rows};
        const auto colouring = axis_layering::build_colouring(axis, axis_layering::LayerBalance::None, options.layered_colouring);
        std::vector<int> order(colouring.layers.size());
        for (int path = 0; path < options.paths; ++path) {
            std::iota(order.begin(), order.end(), 0);
            if (path != 0) {
                std::uint64_t state = options.seed ^ (static_cast<std::uint64_t>(path) * UINT64_C(0x9E3779B97F4A7C15)) ^
                    ((static_cast<std::uint64_t>(sector) + 1U) * UINT64_C(0xC2B2AE3D27D4EB4F)) ^
                    (horizontal ? UINT64_C(0) : UINT64_C(0x165667B19E3779F9));
                for (int index = int(order.size()) - 1; index > 0; --index)
                    std::swap(order[std::size_t(index)],
                              order[std::size_t(utils::splitmix64(state) % std::uint64_t(index + 1))]);
            }
            auto& destination = result[static_cast<std::size_t>(path) * 2U + static_cast<std::size_t>(sector)];
            for (const int layer : order)
                destination.insert(destination.end(), colouring.layers[std::size_t(layer)].begin(),
                                   colouring.layers[std::size_t(layer)].end());
        }
    }
    return result;
}

template <typename Real>
static SectorOptions<Real> mixed_storage_options(
        const SectorModel& model, SectorRepair repair, bool ordered, bool warm) {
    SectorOptions<Real> options;
    options.paths = 5;
    options.path_message_precisions = {
        SerialEnsembleMessagePrecision::Int8,
        SerialEnsembleMessagePrecision::Float,
        SerialEnsembleMessagePrecision::Int16,
        SerialEnsembleMessagePrecision::Int8,
        SerialEnsembleMessagePrecision::Float};
    options.path_message_frac_bits = {2, 0, 6, 3, 0};
    options.path_min_sum_normalizations = {
        Real(.5), Real(1), Real(.75), Real(.625), Real(.875)};
    options.path_visit_options = warm
        ? std::vector<std::vector<int>>{{5, 3, 0}, {2, 1, 1}, {4, 3, 0},
                                        {3, 2, 1}, {5, 4, 0}}
        : std::vector<std::vector<int>>{{4, 3, 0}, {4, 3, 1}, {4, 3, 0},
                                        {4, 3, 1}, {4, 3, 0}};
    options.interface_rule = SectorInterfaceRule::MinSum;
    options.local_check_interval = 0;
    options.warm = warm;
    options.stop_at_first_valid_path = ordered;
    options.repair = repair;
    auto generation = options;
    generation.path_message_precisions.clear();
    generation.path_message_frac_bits.clear();
    generation.path_min_sum_normalizations.clear();
    generation.layered = true;
    generation.axis = SectorAxis::Horizontal;
    const auto horizontal = fixture_orders(model, generation);
    generation.axis = SectorAxis::Vertical;
    const auto vertical = fixture_orders(model, generation);
    for (int path = 0; path < options.paths; ++path)
        for (int sector = 0; sector < 2; ++sector) {
            const bool use_vertical = ((path + sector) & 1) != 0;
            options.explicit_axes.push_back(
                use_vertical ? SectorAxis::Vertical : SectorAxis::Horizontal);
            options.explicit_orders.push_back(
                (use_vertical ? vertical : horizontal)
                    [static_cast<std::size_t>(path) * 2U +
                     static_cast<std::size_t>(sector)]);
        }
    return options;
}
// The float64 CUDA owner runs the float local store: an integer or mixed recipe keeps its other settings there.
template <typename Real> static void float64_float_store(SectorOptions<Real>& options) {
    if constexpr (std::is_same_v<Real, double>) {
        options.message_precision = SerialEnsembleMessagePrecision::Float;
        options.message_frac_bits = ensemble_simd::kFractionalBitsFromContext;
        options.path_message_precisions.clear();
        options.path_message_frac_bits.clear();
    }
}

// Per model and repair family of path_storage_cases (first-valid where (model + family) is odd): a later path's
// BP proof wins, and a repair wins (a later path under cost selection, the rows' path 0 under first-valid).
static constexpr std::array<std::array<unsigned, 2>, 3> mixed_late_path_masks{{
    {{10U, 1U}}, {{2U, 7U}}, {{7U, 7U}}}};
static constexpr std::array<std::array<unsigned, 2>, 3> mixed_late_repair_masks{{
    {{5U, 4U}}, {{29U, 10U}}, {{29U, 10U}}}};

static SectorModelInput tied_repair_fixture() {
    // The equal-prior pair needs repair for detector 0. The private/shared
    // triangle consumes feedback; detector 2 has a degree-one/fixed parent.
    SectorModelInput tied;
    tied.detector_count = 4;
    tied.observable_count = 2;
    tied.detector_sector = {0, 0, 1, 1};
    tied.probabilities = {.25, .25, .125, .2, .2, .15, 1};
    tied.parent_det_ptr = {0, 1, 2, 3, 4, 5, 7, 8};
    tied.parent_det_ind = {0, 0, 2, 1, 3, 1, 3, 2};
    tied.parent_obs_ptr = {0, 1, 2, 2, 3, 4, 6, 7};
    tied.parent_obs_ind = {0, 1, 0, 1, 0, 1, 1};
    return tied;
}

// Six fixed recipes, seven targets each. The first pair cannot be passed by
// a float owner behind a double API: two distinct double priors round to the
// same float, changing the threshold correction and its original-H proof. The
// last pair runs a rewritten model (auxiliary columns) on per-path visit plans.
// The float64 owner runs the float local store and refuses a cohort with an
// integer path at construction.
static void f64_cases() {
    constexpr double epsilon = 0x1p-28;
    SectorModelInput near_tie;
    near_tie.detector_count = 2;
    near_tie.observable_count = 2;
    near_tie.detector_sector = {0, 1};
    near_tie.probabilities = {1 / (1 + std::exp(1.0)),
                             1 / (1 + std::exp(1.0 + epsilon)), .125, 1};
    near_tie.parent_det_ptr = {0, 1, 2, 3, 4};
    near_tie.parent_det_ind = {0, 0, 1, 1};
    near_tie.parent_obs_ptr = {0, 1, 2, 2, 3};
    near_tie.parent_obs_ind = {0, 1, 1};
    const auto discriminator = std::make_shared<SectorModel>(near_tie, SectorDecomposition::Parent);
    require(discriminator->llr()[0] < discriminator->llr()[1] &&
                float(discriminator->llr()[0]) == float(discriminator->llr()[1]),
            "f64 discriminator priors no longer straddle a float rounding tie");

    const auto repair_model = std::make_shared<SectorModel>(tied_repair_fixture(), SectorDecomposition::Parent);
    const auto rewritten = sector_multipass_reference::models()[2];
    require(rewritten->rewrite_plan(0).auxiliary_count() +
                rewritten->rewrite_plan(1).auxiliary_count() > 0,
            "f64 rewritten fixture lost its auxiliary columns");
    {
        bool refused = false;
        try {
            gpu::SectorDecoderT<double>::validate_preparation(
                repair_model, mixed_storage_options<double>(*repair_model, SectorRepair::SectorLsd, false, true),
                gpu::SectorExecution{});
        } catch (const std::exception& e) {
            refused = std::string(e.what()).find("float64 owner runs the float local store") != std::string::npos;
        }
        require(refused, "CUDA f64 owner admitted an integer local store");
    }
    const std::array<unsigned, 7> near_masks{1, 0, 3, 1, 2, 0, 1};
    const std::array<unsigned, 7> repair_masks{0, 1, 3, 9, 11, 5, 15};
    std::uint64_t comparisons = 0, discriminators = 0, lsd = 0, osd = 0;
    std::uint64_t feedback = 0, vertical_builds = 0, h_tiles = 0, v_tiles = 0;
    for (int cell = 0; cell < 6; ++cell) {
        const bool rewrite = cell >= 4;
        const auto repair = cell < 2 ? SectorRepair::None
            : cell % 2 == 0 ? (rewrite ? SectorRepair::SectorOsd : SectorRepair::SectorLsd)
            : (rewrite ? SectorRepair::SectorLsd : SectorRepair::SectorOsd);
        const std::shared_ptr<const SectorModel> model = cell < 2 ? discriminator : rewrite ? rewritten : repair_model;
        auto options = rewrite ? mixed_storage_options<double>(*model, repair, cell == 5, repair == SectorRepair::SectorLsd)
                               : SectorOptions<double>{};
        float64_float_store(options);
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.direction = SectorDirection::XFirst;
        options.repair = repair;
        options.local_check_interval = 0;
        if (!rewrite) {
            options.axis = cell % 2 ? SectorAxis::Vertical : SectorAxis::Horizontal;
            options.passes = cell < 2 ? 2 : cell == 2 ? 5 : 6;
            options.iterations_per_sector = cell >= 2 ? 3 : 1;
            // The first pair consumes no publication; warm is inert there.
            options.warm = cell < 3;
            options.llr_cap = cell == 3 ? 1e100 : 32 + epsilon;
            if (cell >= 2) options.min_sum_normalization = .875 + epsilon;
        }
        const bool waves = cell != 0;
        options.node_lane_mode = waves ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
        const int cooperative_threads = cell == 1 || cell == 4 ? 64 : cell == 3 || cell == 5 ? 128 : 32;
        if (cell < 2) {
            auto scalar = options;
            scalar.node_lane_mode = SectorNodeLaneMode::Off;
            scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
            scalar.cuda_twin = true;
            scalar.force_lane_width = 1;
            ldpc::SectorDecoder<double> precise(model, scalar);
            SectorOptions<float> rounded;
            rounded.interface_rule = SectorInterfaceRule::MinSum;
            rounded.direction = SectorDirection::XFirst;
            rounded.axis = scalar.axis;
            rounded.passes = 2; rounded.iterations_per_sector = 1; rounded.warm = true;
            rounded.local_check_interval = 0; rounded.repair = SectorRepair::None;
            rounded.llr_cap = float(scalar.llr_cap);
            rounded.backend_cap = runtime::CpuSimdBackend::Scalar;
            rounded.cuda_twin = true;
            rounded.force_lane_width = 1;
            ldpc::SectorDecoder<float> narrowed(model, rounded);
            const std::vector<std::uint8_t> target{1, 1};
            const auto exact = precise.decode(target);
            const auto lossy = narrowed.decode(target);
            require(exact == std::vector<std::uint8_t>({1, 0, 0, 1}) &&
                        precise.last_result().valid && exact != lossy && !narrowed.last_result().valid,
                    "f64 discriminator did not distinguish a float-cast trajectory");
            ++discriminators;
            if (waves) {
                bool refused = false;
                try { ldpc::SectorDecoder<double> unsupported(model, options); }
                catch (const std::exception& e) {
                    refused = std::string(e.what()).find("node") != std::string::npos;
                }
                require(refused, "CPU f64 Force refusal was weakened by CUDA admission");
                gpu::SectorExecution execution;
                execution.cooperative_threads = cooperative_threads;
                gpu::SectorDecoderT<double>::validate_preparation(model, options, execution);
            }
        }
        auto masks = cell < 2 ? near_masks : repair_masks;
        if (rewrite) {
            const unsigned family = repair == SectorRepair::SectorOsd ? 1 : 0;
            masks = {0, mixed_late_path_masks[2][family], mixed_late_repair_masks[2][family],
                     124, 161, 198, 235};
        }
        const auto witness = run_launch(model, options, cell != 2, cooperative_threads, masks.size(),
                                       cell != 0, 4, masks);
        require(witness.comparisons == 14, "f64 cell missed a tail or reversed target");
        if (repair != SectorRepair::None) {
            require(witness.successful_repairs > 0 && witness.feedback_visits > 0,
                    "f64 cell missed successful fallback or consuming feedback visits");
            (repair == SectorRepair::SectorLsd ? lsd : osd) += witness.successful_repairs;
        }
        comparisons += witness.comparisons;
        feedback += witness.feedback_visits;
        vertical_builds += witness.vertical_build_edges;
        h_tiles += witness.node_wave_tiles;
        v_tiles += witness.vertical_tiles;
        std::cout << "f64 cell=" << cell << " rewrite=" << rewrite << " repair=" << int(repair) << " rows=" << witness.comparisons
                  << " successful_repairs=" << witness.successful_repairs
                  << " feedback_visits=" << witness.feedback_visits << '\n';
    }
    require(comparisons == 84 && discriminators == 2 && lsd && osd && feedback &&
                vertical_builds && h_tiles && v_tiles,
            "f64 panel missed its discriminator, repair, feedback or H/V wave witnesses");
    std::cout << "CUDA f64: 6 cells and the integer-store refusal, " << comparisons << " literal CPU/CUDA physical+logical rows, "
              << discriminators << " float-cast discriminators, LSD=" << lsd << " OSD=" << osd
              << " feedback=" << feedback << " H/V tiles=" << h_tiles << '/' << v_tiles << '\n';
}

template <typename Real>
static std::uint64_t mixed_storage_cpu_cases() {
    std::uint64_t comparisons = 0;
    const auto models = sector_multipass_reference::models();
    for (std::size_t index = 0; index < models.size(); ++index) {
        const auto& model = models[index];
        for (const auto repair : {SectorRepair::SectorLsd, SectorRepair::SectorOsd}) {
            auto options = mixed_storage_options<Real>(
                *model, repair, (index & 1U) != 0, repair == SectorRepair::SectorLsd);
            options.backend_cap = runtime::CpuSimdBackend::Scalar;
            options.cuda_twin = true;
            options.force_lane_width = 1;
            ldpc::SectorDecoder<Real> decoder(model, options);
            const auto checks = static_cast<std::size_t>(model->detector_count());
            std::vector<std::uint8_t> target(checks);
            for (std::size_t shot = 1; shot <= 5; ++shot) {
                for (std::size_t detector = 0; detector < checks; ++detector)
                    target[detector] = model->syndrome_shift()[detector] ^
                        std::uint8_t(((37U * shot + 13U) >> detector) & 1U);
                const auto expected = sector_multipass_reference::run_paths(
                    *model, options, target);
                const auto actual = decoder.decode(target);
                const auto result = decoder.last_result();
                require(actual == expected.bits && result.valid == expected.valid &&
                        result.route == expected.route && result.cost == expected.cost &&
                        result.path == expected.path && result.cycle == expected.checkpoint,
                        "CPU mixed path storage differs from the literal per-path recurrence");
                const auto logical = decoder.decode_logical(target);
                require(logical == expected.logical,
                        "CPU mixed path storage logical projection differs from the literal recurrence");
                ++comparisons;
            }
        }
    }
    return comparisons;
}

static void path_storage_host_cases() {
    SectorOptions<float> options;
    options.paths = 3;
    options.path_message_precisions = {
        SerialEnsembleMessagePrecision::Float,
        SerialEnsembleMessagePrecision::Int8,
        SerialEnsembleMessagePrecision::Int16};
    options.path_message_frac_bits = {0, 2, 6};
    options.path_min_sum_normalizations = {1, .5f, .75f};
    validate_sector_options(options);
    const auto numerics = sector_detail::prepare_sector_path_numerics(options);
    require(numerics.size() == 3 && numerics[1].q8.frac_bits == 2 &&
            numerics[2].q16.frac_bits == 6,
            "mixed path storage did not retain independent integer policies");
    SectorOptions<float> inherited_float;
    inherited_float.paths = 2;
    inherited_float.path_message_precisions = {
        SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Float};
    validate_sector_options(inherited_float);
    inherited_float.path_message_precisions[1] = SerialEnsembleMessagePrecision::Int8;
    validate_sector_options(inherited_float);
    int refusals = 0;
    const auto refuses = [&](auto bad) {
        try { validate_sector_options(bad); }
        catch (const std::exception&) { ++refusals; }
    };
    auto bad = options;
    bad.path_message_precisions.pop_back(); refuses(bad);
    bad = options; bad.path_refill = true; bad.stop_at_first_valid_path = true; refuses(bad);
    bad = options; bad.path_message_frac_bits[0] = 1; refuses(bad);
    auto inherited = options;
    inherited.message_precision = SerialEnsembleMessagePrecision::Int16;
    inherited.message_frac_bits = 8;
    inherited.path_message_frac_bits.clear();
    inherited.path_message_precisions = {
        SerialEnsembleMessagePrecision::Int16, SerialEnsembleMessagePrecision::Int8,
        SerialEnsembleMessagePrecision::Int16};
    inherited.paths = 3;
    inherited.path_min_sum_normalizations.clear();
    inherited.path_visit_options.clear();
    inherited.explicit_axes.clear();
    inherited.explicit_orders.clear();
    // A path whose store differs from the scalar one takes its own format's
    // default width (sector_path_message_frac_bits), not the scalar count, so
    // an omitted per-path list beside a mixed store is valid.
    validate_sector_options(inherited);
    inherited.message_precision = SerialEnsembleMessagePrecision::Int8;
    inherited.message_frac_bits = 0;
    inherited.path_message_precisions = {
        SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16,
        SerialEnsembleMessagePrecision::Int8};
    validate_sector_options(inherited);
    require(refusals == 3, "mixed path storage validation missed an unsupported shape");
    // The CPU reads no node_lane_mode (a CUDA lever): a mixed store under Force decodes as under Off.
    bad = options;
    bad.node_lane_mode = SectorNodeLaneMode::Force;
    validate_sector_options(bad);
    const auto model = sector_multipass_reference::models().front();
    ldpc::SectorDecoder<float>::validate_preparation(model, bad);
    ldpc::SectorDecoder<float> forced(model, bad), plain(model, options);
    int cpu_node_shots = 0;
    for (unsigned mask = 1; mask < 256; mask += 17, ++cpu_node_shots) {
        std::vector<std::uint8_t> target(static_cast<std::size_t>(model->detector_count()));
        for (std::size_t d = 0; d < target.size(); ++d)
            target[d] = model->syndrome_shift()[d] ^ std::uint8_t((mask >> d) & 1U);
        const auto expected = plain.decode(target);
        const auto e = plain.last_result();
        require(forced.decode(target) == expected && forced.last_result().valid == e.valid &&
                    forced.last_result().route == e.route && forced.last_result().path == e.path,
                "CPU mixed path storage under forced node lanes differs from Off");
    }
    const auto f32 = mixed_storage_cpu_cases<float>();
    const auto f64 = mixed_storage_cpu_cases<double>();
    require(f32 == 30 && f64 == 30,
            "mixed path storage CPU oracle did not cover both scalar types");
    std::cout << "mixed path storage host: 3 shared refusals, 2 accepted inherited stores, " << cpu_node_shots
              << " CPU Force shots equal to Off and "
              << f32 + f64
              << " literal CPU comparisons passed\n";
}

static void path_storage_preparation_cases() {
    const auto model = sector_multipass_reference::models().front();
    auto options = mixed_storage_options<float>(
        *model, SectorRepair::SectorLsd, false, true);
    gpu::SectorExecution execution;
    gpu::SectorDecoder::validate_preparation(model, options, execution);
    options.node_lane_mode = SectorNodeLaneMode::Force;
    gpu::SectorDecoder::validate_preparation(model, options, execution);
    options.node_lane_mode = SectorNodeLaneMode::Off;
    gpu::SectorDecoder::validate_preparation(model, options, execution);
    options.interface_rule = SectorInterfaceRule::Exact;
    options.llr_cap = 30;
    gpu::SectorDecoder::validate_preparation(model, options, execution);
    // A mixed store reads the round-minimum history through the typed mixed readers.
    options.llr_history = LlrHistoryMode::RoundMinimum;
    gpu::SectorDecoder::validate_preparation(model, options, execution);
    std::cout << "CUDA mixed path storage preparation accepted for node-wave Off/Force, finite Exact and "
                 "the round-minimum history\n";
}

static void path_storage_cases(bool node_waves = false) {
    std::uint64_t comparisons = 0, lsd_repairs = 0, osd_repairs = 0;
    std::uint64_t late_path_successes = 0, late_path_repairs = 0;
    std::uint64_t actual_wave_tiles = 0, actual_wave_rows = 0;
    std::uint64_t actual_vertical_tiles = 0, actual_vertical_build_edges = 0;
    std::size_t ordered_message_bytes_before = 0, ordered_message_bytes_after = 0;
    const auto models = sector_multipass_reference::models();
    for (std::size_t index = 0; index < models.size(); ++index) {
        const auto& model = models[index];
        for (const auto repair : {SectorRepair::SectorLsd, SectorRepair::SectorOsd}) {
            const auto repair_index = repair == SectorRepair::SectorOsd ? 1U : 0U;
            const bool ordered = ((index + (repair == SectorRepair::SectorOsd)) & 1U) != 0;
            const bool warm = repair == SectorRepair::SectorLsd;
            auto options = mixed_storage_options<float>(*model, repair, ordered, warm);
            options.node_lane_mode = node_waves
                ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
            auto oracle_options = options;
            oracle_options.backend_cap = runtime::CpuSimdBackend::Scalar;
            oracle_options.cuda_twin = true;
            oracle_options.force_lane_width = 1;
            oracle_options.node_lane_mode = SectorNodeLaneMode::Off;
            gpu::SectorExecution execution;
            execution.chunk_shots = 4;
            execution.use_cuda_graph = true;
            execution.stream_chunks = true;
            execution.collect_statistics = true;
            execution.cooperative_threads = index == 0 ? 32 : index == 1 ? 64 : 128;
            gpu::SectorDecoder decoder(model, options, execution);
            require(decoder.options().path_message_precisions ==
                        options.path_message_precisions &&
                    decoder.options().path_message_frac_bits ==
                        options.path_message_frac_bits &&
                    decoder.kernel_name().find("mixed_storage") != std::string::npos &&
                    (decoder.kernel_name().find("node_waves") != std::string::npos) == node_waves,
                    "CUDA mixed path storage option readback or kernel provenance changed");
            const auto checks = static_cast<std::size_t>(model->detector_count());
            const auto bits = static_cast<std::size_t>(model->input_parent_count());
            const auto logs = static_cast<std::size_t>(model->observable_count());
            constexpr std::size_t shots = 6;
            std::vector<std::uint8_t> input(shots * checks), output(shots * bits),
                logical(shots * logs);
            for (std::size_t shot = 0; shot < shots; ++shot) {
                const unsigned mask = shot == 0 ? 0U : shot == 1
                    ? mixed_late_path_masks[index][repair_index] : shot == 2
                    ? mixed_late_repair_masks[index][repair_index]
                    : unsigned(37U * shot + 13U);
                for (std::size_t detector = 0; detector < checks; ++detector)
                    input[shot * checks + detector] = model->syndrome_shift()[detector] ^
                        std::uint8_t((mask >> detector) & 1U);
            }
            const auto late_expected = sector_multipass_reference::run_paths(
                *model, oracle_options,
                std::span<const std::uint8_t>(input.data() + checks, checks));
            const auto repair_expected = sector_multipass_reference::run_paths(
                *model, oracle_options,
                std::span<const std::uint8_t>(input.data() + 2 * checks, checks));
            require(late_expected.valid && late_expected.path > 0 &&
                        late_expected.route != SectorRoute::SectorRepair &&
                        repair_expected.valid && repair_expected.route == SectorRoute::SectorRepair &&
                        (ordered ? repair_expected.path == 0 : repair_expected.path > 0),
                    "mixed path storage lost its late-path or repaired-path fixture");
            decoder.batch_decode_flat(
                std::span<const std::uint8_t>(input.data(), checks), 1,
                std::span<std::uint8_t>(output.data(), bits));
            std::size_t retained_vertical_bytes = 0, retained_device_bytes = 0,
                        retained_pinned_bytes = 0;
            for (int replay = 0; replay < 2; ++replay) {
                decoder.batch_decode_flat(input, shots, output);
                const auto metadata = decoder.results();
                decoder.batch_decode_flat(input, shots, logical, true);
                for (std::size_t shot = 0; shot < shots; ++shot) {
                    const auto expected = sector_multipass_reference::run_paths(
                        *model, oracle_options,
                        std::span<const std::uint8_t>(input.data() + shot * checks, checks));
                    const auto& actual = metadata[shot];
                    require(std::equal(expected.bits.begin(), expected.bits.end(),
                                       output.begin() + shot * bits) &&
                            std::equal(expected.logical.begin(), expected.logical.end(),
                                       logical.begin() + shot * logs) &&
                            actual.valid == expected.valid && actual.route == expected.route &&
                            actual.cost == expected.cost && actual.path == expected.path &&
                            actual.checkpoint == expected.checkpoint &&
                            actual.repairs == expected.repairs,
                            "CUDA mixed path storage differs from the literal recurrence");
                    if (node_waves) {
                        require(actual.node_wave_rows >= 2 * actual.node_wave_tiles &&
                                    actual.node_wave_rows <=
                                        unsigned(execution.cooperative_threads / 4) * actual.node_wave_tiles,
                                "mixed node waves reported an invalid horizontal tile");
                    } else
                        require(actual.node_wave_tiles == 0 && actual.node_wave_rows == 0 &&
                                    actual.vertical.tiles == 0 && actual.vertical.build_edges == 0,
                                "mixed Off route reported node-wave work");
                    actual_wave_tiles += actual.node_wave_tiles;
                    actual_wave_rows += actual.node_wave_rows;
                    actual_vertical_tiles += actual.vertical.tiles;
                    actual_vertical_build_edges += actual.vertical.build_edges;
                    if (replay == 0 && shot == 1)
                        require(actual.paths_started == (ordered
                                    ? static_cast<std::uint16_t>(expected.path + 1)
                                    : static_cast<std::uint16_t>(options.paths)),
                                "mixed path storage did not stop at the late winning path");
                    if (replay == 0 && shot == 2)
                        require(actual.paths_started ==
                                    static_cast<std::uint16_t>(options.paths),
                                "mixed path storage repaired before every path failed");
                    (repair == SectorRepair::SectorLsd ? lsd_repairs : osd_repairs) +=
                        static_cast<std::uint64_t>(actual.repairs);
                    late_path_successes += expected.valid && expected.path > 0 &&
                        expected.route != SectorRoute::SectorRepair;
                    late_path_repairs += expected.valid && expected.path > 0 &&
                        expected.route == SectorRoute::SectorRepair;
                    ++comparisons;
                }
                if (replay == 0) {
                    retained_vertical_bytes = decoder.vertical_workspace_bytes();
                    retained_device_bytes = decoder.device_workspace_bytes();
                    retained_pinned_bytes = decoder.pinned_workspace_bytes();
                } else
                    require(decoder.vertical_workspace_bytes() == retained_vertical_bytes &&
                                decoder.device_workspace_bytes() == retained_device_bytes &&
                                decoder.pinned_workspace_bytes() == retained_pinned_bytes,
                            "CUDA mixed replay grew retained node-wave or transport storage");
                std::reverse(input.begin(), input.end());
            }
            std::size_t columns = 0, edges = 0;
            for (int sector = 0; sector < 2; ++sector) {
                columns += static_cast<std::size_t>(model->local_graph(sector).columns);
                edges += static_cast<std::size_t>(model->local_graph(sector).edge_count);
            }
            const auto expected_local_bytes = execution.chunk_shots *
                (12U * columns + (ordered ? 4U : 12U) * edges);
            require(decoder.local_message_storage_bytes() == expected_local_bytes,
                    "CUDA mixed path storage did not retain compact typed posterior/message bytes");
            if (node_waves)
                require(decoder.vertical_workspace_bytes() > 0,
                        "CUDA mixed node waves did not retain bounded vertical scratch");
            if (ordered) {
                ordered_message_bytes_before += execution.chunk_shots * 7U * edges;
                ordered_message_bytes_after += execution.chunk_shots * 4U * edges;
            }
            require(decoder.graph_captures() > 0 &&
                        decoder.graph_launches() > decoder.graph_captures(),
                    "CUDA mixed path storage graph replay was not exercised");

            constexpr std::size_t device_shots = 3;
            gpu::Stream caller_stream;
            gpu::Buffer<std::uint8_t> device_input, device_output;
            gpu::Buffer<gpu::SectorResult> device_results;
            std::vector<std::uint8_t> raw_output(device_shots * bits);
            std::vector<gpu::SectorResult> raw_results(device_shots);
            device_input.upload(input.data(), device_shots * checks, caller_stream);
            device_output.reserve(device_shots * bits);
            device_results.reserve(device_shots);
            const auto generation = decoder.workspace_generation();
            decoder.decode_device(device_input.data(), device_output.data(),
                                  device_results.data(), device_shots,
                                  static_cast<cudaStream_t>(caller_stream));
            device_output.download(raw_output.data(), raw_output.size(), caller_stream);
            device_results.download(raw_results.data(), raw_results.size(), caller_stream);
            caller_stream.synchronize();
            require(decoder.workspace_generation() == generation,
                    "warmed CUDA mixed device route grew its workspace");
            require(decoder.vertical_workspace_bytes() == retained_vertical_bytes &&
                        decoder.device_workspace_bytes() == retained_device_bytes &&
                        decoder.pinned_workspace_bytes() == retained_pinned_bytes,
                    "CUDA mixed borrowed-device route grew retained storage");
            for (std::size_t shot = 0; shot < device_shots; ++shot) {
                const auto expected = sector_multipass_reference::run_paths(
                    *model, oracle_options,
                    std::span<const std::uint8_t>(input.data() + shot * checks, checks));
                require(std::equal(expected.bits.begin(), expected.bits.end(),
                                   raw_output.begin() + shot * bits) &&
                        raw_results[shot].valid == expected.valid &&
                        raw_results[shot].route == expected.route &&
                        raw_results[shot].path == expected.path &&
                        raw_results[shot].checkpoint == expected.checkpoint,
                        "CUDA mixed borrowed-device route differs from the literal recurrence");
            }
        }
    }
    require(comparisons == 72 && lsd_repairs && osd_repairs &&
                late_path_successes && late_path_repairs,
            "CUDA mixed path storage missed a repair family or route cell");
    require(ordered_message_bytes_before > ordered_message_bytes_after,
            "CUDA mixed ordered prefix did not reduce typed message storage");
    if (node_waves)
        require(actual_wave_tiles && actual_wave_rows && actual_vertical_tiles &&
                    actual_vertical_build_edges,
                "CUDA mixed node-wave matrix missed horizontal or vertical cache execution");
    std::cout << "CUDA mixed path storage "
              << (node_waves ? "node waves passed: " : "passed: ") << comparisons
              << " graph/stream rows, later paths/repairs, raw device routes, "
                 "LSD/OSD and exact byte accounting; ordered message bytes "
              << ordered_message_bytes_before << " -> " << ordered_message_bytes_after
              << " (saved " << ordered_message_bytes_before - ordered_message_bytes_after
              << ")";
    if (node_waves)
        std::cout << "; horizontal tiles/rows=" << actual_wave_tiles << '/'
                  << actual_wave_rows << " vertical tiles/build edges="
                  << actual_vertical_tiles << '/' << actual_vertical_build_edges;
    std::cout << '\n';
}

// Shifted-syndrome masks frozen by a bounded CPU Exact scan of the existing
// eight-detector models. These include later winners and, under cost selection,
// later repaired paths with both nonzero Float/Int8 compact indices (first-valid
// cells repair from the rows, read back as path 0); sanitizer runs never repeat
// that search.
static constexpr std::array<std::array<std::array<unsigned, 6>, 2>, 3> exact_storage_masks{{
    {{{{0U, 22U, 3U, 78U, 93U, 2U}}, {{0U, 10U, 29U, 108U, 3U, 2U}}}},
    {{{{0U, 2U, 65U, 29U, 234U, 255U}}, {{0U, 7U, 24U, 10U, 65U, 234U}}}},
    {{{{39U, 7U, 65U, 29U, 234U, 255U}}, {{39U, 22U, 24U, 10U, 65U, 234U}}}}
}};

// Exact on CUDA: the float64 owner runs the double route. Compare the complete
// published payload with scalar double on these finite fixtures; this is not a
// claim that CPU/CUDA transcendental intermediates are universally identical.
static void f64_exact_cases() {
    const auto models = sector_multipass_reference::models();
    std::uint64_t comparisons = 0, repaired = 0, feedback = 0;
    for (unsigned family = 0; family < 2; ++family) {
        const auto repair = family ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
        // The parent/rewrite fixture has independent rows and columns; the
        // compact model 0 does not guarantee both kinds of multi-node tiles.
        constexpr std::size_t model_index = 1;
        const auto& model = models[model_index];
        auto options = mixed_storage_options<double>(*model, repair, family != 0, family == 0);
        float64_float_store(options);
        options.interface_rule = SectorInterfaceRule::Exact;
        options.llr_cap = 30;
        options.node_lane_mode = family ? SectorNodeLaneMode::Off : SectorNodeLaneMode::Force;
        gpu::SectorExecution preparation;
        bool refused_cap = false;
        gpu::SectorDecoderT<double>::validate_preparation(model, options, preparation);
        auto boundary = options;
        boundary.llr_cap = 60;
        gpu::SectorDecoderT<double>::validate_preparation(model, boundary, preparation);
        boundary.llr_cap = std::nextafter(60.0, std::numeric_limits<double>::infinity());
        try { gpu::SectorDecoderT<double>::validate_preparation(model, boundary, preparation); }
        catch (const std::exception& e) {
            refused_cap = std::string(e.what()).find("Exact") != std::string::npos;
        }
        require(refused_cap, "f64 Exact admitted a double cap above 60");
        if (!family) {
            std::size_t horizontal_tiles = 0, vertical_tiles = 0;
            for (int path = 0; path < options.paths; ++path)
                for (int sector = 0; sector < 2; ++sector) {
                    const auto index = std::size_t(path * 2 + sector);
                    const auto& graph = model->local_graph(sector);
                    if (options.explicit_axes[index] == SectorAxis::Horizontal) {
                        sector_detail::RowTiles cut;
                        sector_detail::append_row_tiles(graph, options.explicit_orders[index], cut, 64);
                        for (const auto& tile : cut.tiles) horizontal_tiles += tile.count() > 1;
                    } else {
                        std::vector<sector_detail::ColumnTile> tiles;
                        int saved = 0;
                        sector_detail::append_column_tiles(graph, options.explicit_orders[index], tiles, saved);
                        for (const auto& tile : tiles) vertical_tiles += tile.count > 1;
                    }
                }
            std::cout << "f64-exact model=" << model_index << " prepared H/V tiles="
                      << horizontal_tiles << '/' << vertical_tiles << std::endl;
            require(horizontal_tiles > 0 && vertical_tiles > 0,
                    "f64 Exact fixture lacks independent H/V tiles before execution");
        }
        const auto witness = run_launch(model, options, true, family ? 32 : 64,
                                       6, true, 4, exact_storage_masks[model_index][family]);
        std::cout << "f64-exact model=" << model_index << " family=" << int(repair)
                  << " rows=" << witness.comparisons
                  << " successful_repairs=" << witness.successful_repairs
                  << " feedback_visits=" << witness.feedback_visits
                  << " H tiles/rows=" << witness.node_wave_tiles << '/' << witness.node_wave_rows
                  << " V tiles/build_edges=" << witness.vertical_tiles << '/'
                  << witness.vertical_build_edges << std::endl;
        require(witness.comparisons == 12 && witness.successful_repairs > 0 &&
                    witness.feedback_visits > 0,
                "f64 Exact missed finite mixed-path repair or feedback");
        if (!family)
            require(witness.node_wave_tiles > 0 && witness.vertical_tiles > 0 &&
                        witness.vertical_build_edges > 0,
                    "f64 Exact did not exercise both mixed H/V wave routes");
        comparisons += witness.comparisons;
        repaired += witness.successful_repairs;
        feedback += witness.feedback_visits;
    }
    require(comparisons == 24, "f64 Exact panel missed a full/tail or reverse replay");
    std::cout << "CUDA f64 Exact: 2 cells, " << comparisons
              << " maintained CPU/CUDA physical+logical rows, repaired=" << repaired
              << " feedback=" << feedback << "; 2 cap refusals and 4 admissions\n";
}

static void path_storage_exact_cases(bool node_waves = false,
                                     SectorExactMath math = SectorExactMath::Double) {
    std::uint64_t comparisons = 0, lsd_repairs = 0, osd_repairs = 0;
    std::uint64_t late_paths = 0, late_repairs = 0, repeated_repairs = 0;
    std::uint64_t actual_wave_tiles = 0, actual_wave_rows = 0;
    std::uint64_t actual_vertical_tiles = 0, actual_vertical_build_edges = 0;
    unsigned repair_formats = 0, repeated_repair_formats = 0;
    const auto models = sector_multipass_reference::models();
    for (std::size_t index = 0; index < models.size(); ++index)
        for (const auto repair : {SectorRepair::SectorLsd, SectorRepair::SectorOsd}) {
            const unsigned repair_index = repair == SectorRepair::SectorOsd ? 1U : 0U;
            const bool ordered = ((index + repair_index) & 1U) != 0;
            auto options = mixed_storage_options<float>(
                *models[index], repair, ordered, repair == SectorRepair::SectorLsd);
            options.interface_rule = SectorInterfaceRule::Exact;
            options.exact_math = math;
            options.llr_cap = 30;
            // The second int8 path runs at Q5.2, where it repeats a repair on these models.
            options.path_message_frac_bits[3] = 2;
            options.node_lane_mode = node_waves
                ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
            const int width = index == 0 ? 32 : index == 1 ? 64 : 128;
            // run_launch compares against the scalar CPU decoder. Six rows in
            // chunks of four cover full/tail shapes and reversed replay.
            const auto w = run_launch(models[index], options, true, width,
                                      6, true, 4, exact_storage_masks[index][repair_index]);
            require(w.comparisons == 12 && w.all_paths > 0 && w.late_paths > 0 &&
                        (ordered ? w.repairs > 0 : w.late_repairs > 0),
                    "Exact mixed storage missed a complete cohort, later winner or repaired path");
            comparisons += w.comparisons;
            late_paths += w.late_paths;
            late_repairs += w.late_repairs;
            repeated_repairs += w.repeated_repairs;
            actual_wave_tiles += w.node_wave_tiles;
            actual_wave_rows += w.node_wave_rows;
            actual_vertical_tiles += w.vertical_tiles;
            actual_vertical_build_edges += w.vertical_build_edges;
            repair_formats |= w.repair_formats;
            repeated_repair_formats |= w.repeated_repair_formats;
            (repair == SectorRepair::SectorLsd ? lsd_repairs : osd_repairs) += w.repairs;
        }
    const unsigned expected_formats = (1U << unsigned(SerialEnsembleMessagePrecision::Float)) |
                                      (1U << unsigned(SerialEnsembleMessagePrecision::Int16)) |
                                      (1U << unsigned(SerialEnsembleMessagePrecision::Int8));
    const bool formats_ok = repair_formats == expected_formats &&
                            repeated_repair_formats == ((1U << unsigned(SerialEnsembleMessagePrecision::Float)) |
                                                        (1U << unsigned(SerialEnsembleMessagePrecision::Int8)));
    std::cout << "exact mixed storage: comparisons=" << comparisons << " lsd/osd repairs=" << lsd_repairs << '/'
              << osd_repairs << " late/repeated repairs=" << late_repairs << '/' << repeated_repairs
              << " repair/repeated formats=" << repair_formats << '/' << repeated_repair_formats << '\n';
    require(comparisons == 72 && lsd_repairs > 0 && osd_repairs > 0 &&
                repeated_repairs > 0 && formats_ok,
            "Exact mixed storage missed repair types or nonzero compact repaired-path indices");
    if (node_waves)
        require(actual_wave_tiles && actual_wave_rows && actual_vertical_tiles &&
                    actual_vertical_build_edges,
                "Exact mixed node-wave matrix missed horizontal or vertical cache execution");
    std::cout << "CUDA mixed path storage Exact "
              << (math == SectorExactMath::Lane ? "(float lane) " : "")
              << (node_waves ? "node waves passed: " : "passed: ") << comparisons
              << " maintained CPU/CUDA/replay rows, LSD repairs=" << lsd_repairs
              << " OSD repairs=" << osd_repairs << " late paths=" << late_paths
              << " late repaired paths=" << late_repairs
              << " repeated-type repaired paths=" << repeated_repairs << '\n';
}

// A tie-rich model on which each lane site (aggregate, degree-2 publication,
// general-degree extrinsic) decides some syndrome: a double phi at any one of
// them changes decoded bits. Every syndrome, row and node-wave shapes.
// One parent on 600 sector-0 detectors: a local column of degree 600, past the int32 evidence
// bound at int16 (600 x 32767 >= 2^24) and inside it at int8.
static void evidence_degree_cases() {
    SectorModelInput in;
    in.detector_count = 1200;
    in.observable_count = 1;
    for (int d = 0; d < in.detector_count; ++d) in.detector_sector.push_back(std::uint8_t(d & 1));
    in.parent_det_ptr = in.parent_obs_ptr = {0};
    for (int j = 0; j < in.detector_count; ++j) {
        in.probabilities.push_back(.01 + .001 * (j % 7));
        if (j == 0)
            for (int d = 0; d < in.detector_count; d += 2) in.parent_det_ind.push_back(d);
        else {
            in.parent_det_ind.push_back(j - 1);
            in.parent_det_ind.push_back(j);
        }
        if (j % 5 == 0) in.parent_obs_ind.push_back(0);
        in.parent_det_ptr.push_back(int(in.parent_det_ind.size()));
        in.parent_obs_ptr.push_back(int(in.parent_obs_ind.size()));
    }
    const auto model = std::make_shared<SectorModel>(std::move(in));
    for (auto precision : {SerialEnsembleMessagePrecision::Int16, SerialEnsembleMessagePrecision::Int8}) {
        SectorOptions<float> o;
        o.message_precision = precision;
        o.message_frac_bits = precision == SerialEnsembleMessagePrecision::Int16 ? 6 : 3;
        o.repair = SectorRepair::None;
        require(gpu::sector_integer_evidence_probe(gpu::SectorDecoder(model, o)) ==
                    (precision == SerialEnsembleMessagePrecision::Int8),
                "integer evidence taken past its bound, or refused inside it");
        run_launch(model, o, false, 32, 33);
    }
}
static void exact_lane_tie_cases() {
    struct Mechanism { double p; std::vector<int> detectors; bool logical; };
    const std::vector<Mechanism> mechanisms{
        {.1, {7}, true}, {.1, {0, 2, 6}, true}, {.02, {0}, false}, {.3, {1, 2, 3, 4}, false}, {.2, {3}, false},
        {.1, {0, 5}, true}, {.05, {1, 7}, false}, {.3, {1, 2, 4}, true}, {.3, {0, 4, 5, 8}, false}, {.3, {2}, false},
        {.05, {1}, false}, {.05, {1, 6, 7}, false}, {.2, {2, 3, 4}, false}, {.02, {7}, false}, {.2, {2, 8}, false},
        {.05, {2, 5}, false}, {.3, {6}, false}, {.02, {1, 3, 6}, false}, {.02, {2, 3, 6, 7}, false},
        {.2, {3, 6}, false}, {.2, {8}, false}, {.3, {0, 1, 2, 5}, false}, {.2, {4, 5}, false}};
    SectorModelInput input;
    input.detector_count = 9;
    input.observable_count = 1;
    input.detector_sector = {1, 0, 0, 0, 0, 1, 0, 0, 1};
    input.parent_det_ptr = input.parent_obs_ptr = {0};
    for (const auto& m : mechanisms) {
        input.probabilities.push_back(m.p);
        input.parent_det_ind.insert(input.parent_det_ind.end(), m.detectors.begin(), m.detectors.end());
        if (m.logical) input.parent_obs_ind.push_back(0);
        input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
        input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
    }
    const auto model = std::make_shared<SectorModel>(std::move(input), SectorDecomposition::Compact);
    SectorOptions<float> options;
    options.paths = 3; options.iterations_per_sector = 3; options.passes = 4; options.local_check_interval = 0;
    options.layered = true; options.stop_at_first_valid_path = false; options.repair = SectorRepair::None;
    options.exact_math = SectorExactMath::Lane;
    auto scalar = options;
    scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
    scalar.cuda_twin = true;
    scalar.force_lane_width = 1;
    ldpc::SectorDecoder<float> cpu(model, scalar);
    const int checks = 9, bits = model->input_parent_count();
    std::vector<std::uint8_t> input_rows(512 * checks), output(512 * bits);
    for (int shot = 0; shot < 512; ++shot)
        for (int d = 0; d < checks; ++d)
            input_rows[shot * checks + d] = std::uint8_t(((shot >> d) & 1) ^ model->syndrome_shift()[d]);
    for (const int width : {32, 128}) {
        auto shaped = options;
        shaped.node_lane_mode = width == 128 ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
        gpu::SectorExecution execution;
        execution.chunk_shots = 512;
        execution.cooperative_threads = width;
        gpu::SectorDecoderT<float> gpu(model, shaped, execution);
        gpu.batch_decode_flat(input_rows, 512, output);
        const auto results = gpu.results();
        for (int shot = 0; shot < 512; ++shot) {
            const auto& expected = cpu.decode(
                detail::SyndromeView(input_rows.data() + shot * checks, std::size_t(checks)));
            require(std::equal(expected.begin(), expected.end(), output.begin() + shot * bits) &&
                        cpu.last_result().route == results[shot].route &&
                        cpu.last_result().cost == results[shot].cost &&
                        cpu.last_result().path == results[shot].path,
                    "exact_math = lane: CUDA differs from the CPU lane route on the tie-rich model");
        }
    }
}

static void path_alpha_cases(bool fractions = false, bool policy_rescan = false) {
    if (fractions) path_fraction_host_cases();
    else path_alpha_host_cases();
    std::uint64_t comparisons = 0, lsd_repairs = 0, osd_repairs = 0, changed = 0, refill_rows = 0,
                  uniform_rows = 0, resource_rows = 0, float_resource_rows = 0;
    const auto models = sector_multipass_reference::models();
    for (std::size_t index = 0; index < models.size(); ++index) {
        const auto& model = models[index];
        const auto checks = std::size_t(model->detector_count());
        const auto bits = std::size_t(model->input_parent_count());
        const auto logs = std::size_t(model->observable_count());
        constexpr std::size_t shots = 6;
        std::vector<std::uint8_t> input(shots * checks), output(shots * bits), logical(shots * logs);
        for (std::size_t shot = 0; shot < shots; ++shot) for (std::size_t d = 0; d < checks; ++d)
            input[shot * checks + d] = model->syndrome_shift()[d] ^ std::uint8_t(shot && (((37U * shot + 13U) >> d) & 1U));
        for (bool warm : {true, false}) {
            SectorOptions<float> options;
            options.paths = 3; options.iterations_per_sector = 3; options.passes = 5;
            options.interface_rule = SectorInterfaceRule::MinSum;
            options.local_check_interval = 0; options.warm = warm;
            options.message_precision = index == 0 ? SerialEnsembleMessagePrecision::Float : index == 1
                ? SerialEnsembleMessagePrecision::Int16 : SerialEnsembleMessagePrecision::Int8;
            options.message_frac_bits = index == 2 ? 2 : 6;
            options.path_min_sum_normalizations = {1, .5f, index == 0 ? .875f : .75f};
            if (fractions) {
                options.message_precision = index == 1 ? SerialEnsembleMessagePrecision::Int16 : SerialEnsembleMessagePrecision::Int8;
                options.message_frac_bits = index == 1 ? 6 : 2;
                options.path_min_sum_normalizations = {1, .5f, .75f};
                options.path_message_frac_bits = index == 1 ? std::vector<int>{5,8,6} : std::vector<int>{0,2,3};
                if (index == 2 && warm) options.prior_policy = SectorPriorPolicy::FixedMarginals;
            }
            options.stop_at_first_valid_path = policy_rescan ? false : warm;
            options.path_visit_options = warm ? std::vector<std::vector<int>>{{5,3,0}, {2,1,1}, {4,3,0}}
                : std::vector<std::vector<int>>{{4,2,0}, {4,2,1}, {4,2,0}};
            options.repair = warm ? SectorRepair::SectorLsd : SectorRepair::SectorOsd;
            // Generate shared layered H/V orders on each actual rewritten
            // graph, then freeze those same orders for the literal oracle.
            auto generation = options;
            generation.layered = true;
            generation.axis = SectorAxis::Horizontal;
            const auto horizontal = prepare_sector_orders(*model, generation);
            generation.axis = SectorAxis::Vertical;
            const auto vertical = prepare_sector_orders(*model, generation);
            for (int path = 0; path < 3; ++path) for (int s = 0; s < 2; ++s) {
                const bool v = (path + s) % 2 != 0;
                options.explicit_axes.push_back(v ? SectorAxis::Vertical : SectorAxis::Horizontal);
                options.explicit_orders.push_back((v ? vertical : horizontal)[std::size_t(path) * 2 + s]);
            }
            auto scalar = options;
            scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
            scalar.cuda_twin = true;
            scalar.force_lane_width = 1;
            ldpc::SectorDecoder<float> cpu(model, scalar);
            gpu::SectorExecution execution;
            execution.chunk_shots = 4; execution.use_cuda_graph = true;
            execution.stream_chunks = true;
            const int rescan_threads = index == 0 ? (warm ? 64 : 128)
                : index == 1 ? (warm ? 32 : 64) : (warm ? 128 : 32);
            execution.cooperative_threads = policy_rescan ? rescan_threads : warm ? 32 : 128;
            options.node_lane_mode = policy_rescan
                ? SectorNodeLaneMode::Off : SectorNodeLaneMode::Force;
            gpu::SectorDecoder decoder(model, options, execution);
            if (policy_rescan) {
                const auto& info = decoder.launch_info();
                const auto kernel = decoder.kernel_name();
                require(!decoder.options().stop_at_first_valid_path &&
                            decoder.options().node_lane_mode == SectorNodeLaneMode::Off &&
                            kernel.find("_static") != std::string::npos &&
                            kernel.find("node_waves") == std::string::npos,
                        "path policy rescan selected a prefix or node-wave executor");
                ++resource_rows;
                if (options.message_precision == SerialEnsembleMessagePrecision::Float) {
                    require(execution.cooperative_threads == (warm ? 64 : 128),
                            "path policy rescan missed the float task-width pair");
                    ++float_resource_rows;
                }
                std::cout << "path_policy_resource precision="
                          << static_cast<int>(options.message_precision)
                          << " warm=" << warm
                          << " cooperative_threads=" << execution.cooperative_threads
                          << " kernel=" << kernel
                          << " registers=" << info.registers_per_thread
                          << " active_blocks_per_sm=" << info.active_blocks_per_sm
                          << '\n';
            }
            require(decoder.options().path_min_sum_normalizations == options.path_min_sum_normalizations &&
                    decoder.options().path_message_frac_bits == options.path_message_frac_bits &&
                    decoder.options().message_frac_bits == options.message_frac_bits &&
                    decoder.options().min_sum_normalization == 1, "path numeric option readback changed");
            for (int replay = 0; replay < 2; ++replay) {
                decoder.batch_decode_flat(input, shots, output);
                const auto actual = decoder.results();
                decoder.batch_decode_flat(input, shots, logical, true);
                for (std::size_t shot = 0; shot < shots; ++shot) {
                    const auto target = std::span<const std::uint8_t>(input.data() + shot * checks, checks);
                    const auto expected = sector_multipass_reference::run_paths(*model, scalar, target);
                    // Integer paths run codes on both; the reference's cuda_rule rounds the floating interface.
                    const auto device = sector_multipass_reference::run_paths(*model, scalar, target, {}, true);
                    const auto& cpu_bits = cpu.decode(target);
                    const auto& meta = actual[shot];
                    require(cpu_bits == expected.bits && cpu.last_result().path == expected.path &&
                            cpu.last_result().cycle == expected.checkpoint && cpu.last_result().cost == expected.cost,
                            "CPU per-path alpha differs from literal recurrence");
                    if (!(std::equal(device.bits.begin(), device.bits.end(), output.begin() + shot * bits) &&
                          std::equal(device.logical.begin(), device.logical.end(), logical.begin() + shot * logs) &&
                          meta.valid == device.valid && meta.route == device.route && meta.cost == device.cost &&
                          meta.path == device.path && meta.checkpoint == device.checkpoint && meta.repairs == device.repairs)) {
                        std::cerr << "path policy mismatch model=" << index << " warm=" << warm
                                  << " replay=" << replay << " shot=" << shot
                                  << " physical_equal=" << std::equal(device.bits.begin(), device.bits.end(), output.begin() + shot * bits)
                                  << " logical_equal=" << std::equal(device.logical.begin(), device.logical.end(), logical.begin() + shot * logs)
                                  << " valid=" << meta.valid << '/' << device.valid
                                  << " route=" << int(meta.route) << '/' << int(device.route)
                                  << " cost=" << meta.cost << '/' << device.cost
                                  << " path=" << meta.path << '/' << device.path
                                  << " checkpoint=" << meta.checkpoint << '/' << device.checkpoint
                                  << " repairs=" << meta.repairs << '/' << device.repairs << '\n';
                    }
                    require(std::equal(device.bits.begin(), device.bits.end(), output.begin() + shot * bits) &&
                            std::equal(device.logical.begin(), device.logical.end(), logical.begin() + shot * logs) &&
                            meta.valid == device.valid && meta.route == device.route && meta.cost == device.cost &&
                            meta.path == device.path && meta.checkpoint == device.checkpoint && meta.repairs == device.repairs,
                            "CUDA per-path alpha/candidate/physical repair differs from literal recurrence");
                    (warm ? lsd_repairs : osd_repairs) += unsigned(meta.repairs);
                    auto inherited = scalar;
                    if (fractions) inherited.path_message_frac_bits.clear();
                    else inherited.path_min_sum_normalizations.clear();
                    const auto control = sector_multipass_reference::run_paths(*model, inherited, target);
                    changed += expected.bits != control.bits || expected.path != control.path || expected.checkpoint != control.checkpoint;
                    ++comparisons;
                }
                std::reverse(input.begin(), input.end());
            }
            if (fractions && index == 2 && warm) {
                auto refill_options = scalar;
                refill_options.backend_cap = options.backend_cap;
                refill_options.force_lane_width = 0;
                refill_options.path_refill = true;
                ldpc::SectorDecoder<float> refill(model, refill_options);
                std::vector<std::uint8_t> batch(output.size()), routes(shots);
                refill.batch_decode(detail::make_syndrome_rows(input.data(), checks, shots, checks),
                    detail::make_mutable_rows(batch.data(), bits, shots, bits), routes.data(), 1, false);
                for (std::size_t shot = 0; shot < shots; ++shot) {
                    const auto expected = sector_multipass_reference::run_paths(*model, scalar,
                        std::span<const std::uint8_t>(input.data() + shot * checks, checks));
                    require(std::equal(expected.bits.begin(), expected.bits.end(), batch.begin() + shot * bits) &&
                            routes[shot] == static_cast<std::uint8_t>(expected.route),
                            "CPU path refill with cached fraction priors differs from literal recurrence");
                    ++refill_rows;
                }
                require(refill.counters().path_refill_passes > 0, "fraction panel missed CPU path refill");
            }
            if (!policy_rescan && index == 0 && warm) {
                auto inherited = options;
                inherited.path_min_sum_normalizations.clear();
                inherited.path_message_frac_bits.clear();
                auto uniform_options = inherited;
                // The false policy must use the first resolved override,
                // even when it differs from the caller's scalar defaults.
                inherited.min_sum_normalization = .5f;
                uniform_options.path_min_sum_normalizations = {.5f, .5f, .5f};
                if (fractions) {
                    inherited.message_frac_bits = 3;
                    uniform_options.path_message_frac_bits = {3, 3, 3};
                }
                gpu::SectorDecoder control(model, inherited, execution), uniform(model, uniform_options, execution);
                std::vector<std::uint8_t> a(output.size()), b(output.size());
                control.batch_decode_flat(input, shots, a);
                uniform.batch_decode_flat(input, shots, b);
                require(a == b && control.device_immutable_bytes() == uniform.device_immutable_bytes(),
                        "uniform numeric overrides differ from equivalent scalars or allocated a path table");
                require(uniform.options().min_sum_normalization == 1 &&
                        uniform.options().message_frac_bits == options.message_frac_bits,
                        "uniform numeric preparation changed configured scalar readback");
                for (std::size_t shot = 0; shot < shots; ++shot) {
                    const auto expected = sector_multipass_reference::run_paths(*model, uniform_options,
                        std::span<const std::uint8_t>(input.data() + shot * checks, checks));
                    const auto &meta = uniform.results()[shot];
                    require(std::equal(expected.bits.begin(), expected.bits.end(), b.begin() + shot * bits) &&
                            meta.valid == expected.valid && meta.route == expected.route && meta.cost == expected.cost &&
                            meta.path == expected.path && meta.checkpoint == expected.checkpoint && meta.repairs == expected.repairs,
                            "uniform numeric overrides differ from literal recurrence");
                    ++uniform_rows;
                }
            }
        }
    }
    require(comparisons == 72 && lsd_repairs && osd_repairs && changed,
            "path alpha panel missed a repair family or independent numerical effect");
    require(refill_rows == (fractions ? 6 : 0), "fraction panel missed CPU refill rows");
    require(uniform_rows == (policy_rescan ? 0 : 6),
            "numeric panel missed uniform override rows");
    require(!policy_rescan || (resource_rows == 6 && float_resource_rows == 2),
            "path policy rescan missed a resource row");
    std::cout << (policy_rescan ? "path policy rescan: "
                               : fractions ? "path fractions: " : "path alpha: ")
              << comparisons << " literal CPU/CUDA/replay rows, LSD repairs=" << lsd_repairs
              << " OSD repairs=" << osd_repairs << " changed recipe witnesses=" << changed
              << " CPU refill rows=" << refill_rows << " uniform override rows=" << uniform_rows << '\n';
}

static SectorOptions<float> lsd_growth_policy(SectorOptions<float> options, int policy) {
    if (policy == 1) options.lsd.bits_per_step = 2;
    if (policy == 2) options.lsd.candidate_tie_shift = -1;
    return options;
}

struct LsdGrowthCell {
    std::shared_ptr<const SectorModel> model;
    SectorOptions<float> options;
    std::vector<unsigned> masks;
};

static std::vector<std::uint8_t> lsd_growth_target(const SectorModel& model, unsigned mask) {
    std::vector<std::uint8_t> target(std::size_t(model.detector_count()));
    for (std::size_t d = 0; d < target.size(); ++d)
        target[d] = model.syndrome_shift()[d] ^ std::uint8_t((mask >> d) & 1U);
    return target;
}

static std::vector<LsdGrowthCell> lsd_growth_panel() {
    std::vector<LsdGrowthCell> cells;
    const auto models = sector_multipass_reference::models();
    for (std::size_t index = 0; index < models.size(); ++index)
        for (auto axis : {SectorAxis::Horizontal, SectorAxis::Vertical}) {
            LsdGrowthCell cell{models[index], {}, {0}};
            auto& options = cell.options;
            options.paths = 3; options.passes = 5; options.iterations_per_sector = 3;
            options.path_visit_options = {{5, 3, 0}, {2, 1, 1}, {4, 3, 0}};
            options.path_min_sum_normalizations = {1, .5f, .75f};
            options.interface_rule = SectorInterfaceRule::MinSum;
            options.local_check_interval = 0;
            options.stop_at_first_valid_path = false;
            options.axis = axis;
            options.message_precision = index == 0 ? SerialEnsembleMessagePrecision::Float
                : index == 1 ? SerialEnsembleMessagePrecision::Int16 : SerialEnsembleMessagePrecision::Int8;
            options.message_frac_bits = index == 2 ? 2 : 6;
            auto generation = options;
            generation.layered = true;
            options.explicit_orders = fixture_orders(*cell.model, generation);
            auto scalar = options;
            scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
            scalar.cuda_twin = true;
            scalar.force_lane_width = 1;
            std::array<std::unique_ptr<ldpc::SectorDecoder<float>>, 3> decoders;
            for (int policy = 0; policy < 3; ++policy)
                decoders[policy] = std::make_unique<ldpc::SectorDecoder<float>>(
                    cell.model, lsd_growth_policy(scalar, policy));
            std::array<int, 3> witness{-1, -1, -1};
            // A fixed finite search selects regression witnesses. No random
            // retry or wider model search follows a miss.
            require(cell.model->detector_count() == 8, "LSD growth search must remain eight-detector bounded");
            for (unsigned mask = 1; mask < 256; ++mask) {
                const auto target = lsd_growth_target(*cell.model, mask);
                const auto baseline = decoders[0]->decode(target);
                if (witness[0] < 0 && decoders[0]->counters().sector_repairs)
                    witness[0] = int(mask);
                for (int policy = 1; policy < 3; ++policy) {
                    if (witness[policy] >= 0) continue;
                    const auto actual = decoders[policy]->decode(target);
                    if (actual != baseline && decoders[policy]->counters().sector_repairs)
                        witness[policy] = int(mask);
                }
                if (std::all_of(witness.begin(), witness.end(), [](int value) { return value >= 0; })) break;
            }
            require(witness[0] >= 0, "bounded LSD growth cohort never reached local repair");
            const auto append = [&](unsigned mask) {
                if (cell.masks.size() < 6 && std::find(cell.masks.begin(), cell.masks.end(), mask) == cell.masks.end())
                    cell.masks.push_back(mask);
            };
            for (int mask : witness) if (mask >= 0) append(unsigned(mask));
            append(255);
            for (unsigned mask = 1; cell.masks.size() < 6; ++mask) append(mask);
            cells.push_back(std::move(cell));
        }
    return cells;
}

static void lsd_growth_cases() {
    const auto model = sector_multipass_reference::models().front();
    SectorModelInput empty;
    empty.parent_det_ptr = empty.parent_obs_ptr = {0};
    const std::array<std::shared_ptr<const SectorModel>, 2> validation_models{
        model, std::make_shared<SectorModel>(std::move(empty))};
    int refusals = 0;
    for (const auto& validation_model : validation_models) for (int field = 0; field < 3; ++field) {
        SectorOptions<float> bad;
        const char* expected = "sector: LSD options (bits_per_step, candidate_tie_shift, refinement) require repair='lsd' or the full_lsd fallback";
        if (field == 0) {
            bad.lsd.bits_per_step = 0;
            expected = "LsdDecoder bits_per_step must be at least 1";
        } else {
            bad.repair = SectorRepair::None;
            bad = lsd_growth_policy(bad, field);
        }
        const auto refuse = [&](auto&& call) {
            try { call(); }
            catch (const std::runtime_error& e) {
                require(std::string_view(e.what()) == expected, "LSD growth refusal entered geometry/device setup");
                ++refusals;
                return;
            }
            throw std::runtime_error("LSD growth invalid or inert option was accepted");
        };
        gpu::SectorExecution execution;
        execution.device_id = -1;
        refuse([&] { validate_sector_options(bad); });
        refuse([&] { ldpc::SectorDecoder<float> rejected(validation_model, bad); });
        refuse([&] { gpu::SectorDecoder::validate_preparation(validation_model, bad, execution); });
        refuse([&] { gpu::SectorDecoder rejected(validation_model, bad, execution); });
    }
    const auto cells = lsd_growth_panel();
    std::array<std::uint64_t, 3> repairs{}, changed{};
    std::uint64_t cpu_rows = 0;
    for (const auto& cell : cells) {
        std::vector<sector_multipass_reference::Result> baseline;
        for (unsigned mask : cell.masks)
            baseline.push_back(sector_multipass_reference::run_paths(
                *cell.model, cell.options, lsd_growth_target(*cell.model, mask)));
        for (int policy = 0; policy < 3; ++policy) {
            auto options = lsd_growth_policy(cell.options, policy);
            options.backend_cap = runtime::CpuSimdBackend::Scalar;
            options.cuda_twin = true;
            options.force_lane_width = 1;
            ldpc::SectorDecoder<float> cpu(cell.model, options);
            require(cpu.options().lsd.bits_per_step == options.lsd.bits_per_step &&
                    cpu.options().lsd.candidate_tie_shift == options.lsd.candidate_tie_shift,
                    "LSD growth configured readback changed");
            for (std::size_t shot = 0; shot < cell.masks.size(); ++shot) {
                const auto target = lsd_growth_target(*cell.model, cell.masks[shot]);
                const auto expected = sector_multipass_reference::run_paths(*cell.model, options, target);
                const auto actual = cpu.decode(target);
                const auto result = cpu.last_result();
                require(actual == expected.bits && result.valid == expected.valid &&
                        result.route == expected.route && result.cost == expected.cost &&
                        result.path == expected.path && result.cycle == expected.checkpoint &&
                        cpu.counters().sector_repairs == std::uint64_t(expected.repairs) &&
                        std::isfinite(expected.cost),
                        "LSD growth CPU payload differs from independent configured reference");
                require(cpu.decode_logical(target) == expected.logical,
                        "LSD growth CPU logical output differs from independent reference");
                repairs[policy] += unsigned(expected.repairs);
                changed[policy] += policy != 0 && expected.repairs > 0 && expected.bits != baseline[shot].bits;
                ++cpu_rows;
            }
        }
    }
    std::cout << "LSD growth host witnesses: CPU rows=" << cpu_rows << " refusals=" << refusals
              << " repairs=" << repairs[0] << '/' << repairs[1] << '/' << repairs[2]
              << " changed step/tie=" << changed[1] << '/' << changed[2] << '\n';
    require(cells.size() == 6 && cpu_rows == 108 && refusals == 24 &&
            std::all_of(repairs.begin(), repairs.end(), [](auto count) { return count > 0; }) &&
            changed[1] && changed[2],
            "bounded LSD growth panel is missing an actual repair or correction-change witness");
    std::uint64_t comparisons = 0;
    for (std::size_t index = 0; index < cells.size(); ++index) for (int policy = 0; policy < 3; ++policy) {
        const auto& cell = cells[index];
        const int threads = index % 2 ? 128 : 32;
        const auto witnesses = run_launch(cell.model, lsd_growth_policy(cell.options, policy),
            true, threads, 6, false, 4, cell.masks);
        comparisons += witnesses.comparisons;
    }
    require(comparisons == 216, "LSD growth replay/tail panel lost rows");
}

static void repair_workspace_host_cases() {
    SectorModelInput empty;
    empty.parent_det_ptr = empty.parent_obs_ptr = {0};
    const std::array<std::shared_ptr<const SectorModel>, 2> models{
        sector_multipass_reference::models()[2], std::make_shared<SectorModel>(std::move(empty))};
    // The omitted budget is the device's (resolved by each repair owner).
    constexpr std::size_t default_budget = gpu::kRepairBudgetFromDevice;
    require(gpu::SectorExecution{}.repair_workspace_budget_bytes == default_budget,
            "sector repair workspace default is not the device's");
    unsigned acceptances = 0, refusals = 0;
    for (const auto& model : models)
        for (auto repair : {SectorRepair::None, SectorRepair::SectorLsd, SectorRepair::SectorOsd}) {
            SectorOptions<float> options;
            options.interface_rule = SectorInterfaceRule::MinSum;
            options.repair = repair;
            gpu::SectorExecution execution;
            execution.device_id = -1;
            for (auto budget : {std::size_t(1), default_budget}) {
                execution.repair_workspace_budget_bytes = budget;
                gpu::SectorDecoder::validate_preparation(model, options, execution);
                ++acceptances; // Positive byte capacity is priced by the concrete owner later.
            }
            execution.repair_workspace_budget_bytes = 0;
            const auto refuse = [&](auto&& call) {
                try { call(); }
                catch (const std::invalid_argument& error) {
                    require(std::string_view(error.what()) ==
                                "CUDA sector: repair_workspace_budget_bytes must be positive",
                            "sector budget refusal entered device setup or changed precedence");
                    ++refusals;
                    return;
                }
                throw std::runtime_error("zero sector repair budget was accepted");
            };
            refuse([&] { gpu::SectorDecoder::validate_preparation(model, options, execution); });
            refuse([&] { gpu::SectorDecoder rejected(model, options, execution); });
        }
    require(acceptances == 12 && refusals == 12, "sector budget host panel lost a case");
}

static std::size_t repair_budget_for_slots(const gpu::SectorDecoder& decoder,
                                         std::size_t desired_slots) {
    const auto x = decoder.repair_worker_slot_bytes(0);
    const auto z = decoder.repair_worker_slot_bytes(1);
    const auto largest = std::max(x, z);
    require(x && z && desired_slots &&
                largest <= (std::numeric_limits<std::size_t>::max() - sizeof(unsigned)) / desired_slots,
            "sector budget fixture has no repair owner or overflowed its budget");
    return largest * desired_slots + sizeof(unsigned);
}

// Four cells reuse the maintained row-XOR graph, mixed-path recipe and window
// residual oracle. Sector repair owns the rewritten local matrix and target;
// the lifted correction must still prove the original parent matrix.
static void rewritten_window_repair_cases() {
    constexpr std::size_t chunk = 4, bulk = 5;
    const auto input = rewrite_fixture_input();
    const auto matrix = [&](bool observables) {
        const int checks = observables ? input.observable_count : input.detector_count;
        const auto& offsets = observables ? input.parent_obs_ptr : input.parent_det_ptr;
        const auto& indices = observables ? input.parent_obs_ind : input.parent_det_ind;
        std::vector<std::vector<int>> rows(checks);
        for (int col = 0; col < int(input.probabilities.size()); ++col)
            for (int e = offsets[col]; e < offsets[col + 1]; ++e)
                rows[indices[e]].push_back(col);
        std::vector<int> ptr{0}, ind;
        for (const auto& row : rows) {
            ind.insert(ind.end(), row.begin(), row.end());
            ptr.push_back(int(ind.size()));
        }
        return PCM(checks, int(input.probabilities.size()), ptr, ind);
    };
    const auto pcm = matrix(false), logical = matrix(true);
    const auto original_ptr = pcm.csr_ptr, original_ind = pcm.csr_ind;
    const std::vector<int> times{0, 0, 1, 0, 0, 1};
    unsigned cells = 0, transformed_cells = 0, replay_witnesses = 0;
    std::uint64_t cpu_rows = 0, window_rows = 0, borrowed_rows = 0, beyond_slots = 0;
    for (const auto repair : {SectorRepair::SectorLsd, SectorRepair::SectorOsd})
        for (int width : {2, 3}) {
            auto plan = std::make_shared<WindowPlan>(pcm, times, 3, width, 1);
            std::vector<std::shared_ptr<const SectorModel>> models;
            std::vector<SectorOptions<float>> options;
            std::vector<std::unique_ptr<ldpc::SectorDecoder<float>>> cpu;
            for (const auto& slice : ldpc::window_detail::slices(*plan)) {
                SectorRewriteOptions rewrite;
                rewrite.max_row_xors = 3;
                auto model = std::make_shared<SectorModel>(sector_window_input(input, slice),
                                                          SectorDecomposition::Parent, rewrite);
                // First-valid selection with the one combined row: a repaired shot ran all five paths, and
                // its two solves are the two children.
                auto opts = mixed_storage_options<float>(*model, repair, true, true);
                opts.failure_aggregate = SerialEnsembleFailureAggregate::Combined;
                opts.path_min_sum_normalizations = {.125f, .1875f, .25f, .3125f, .375f};
                opts.node_lane_mode = SectorNodeLaneMode::Force;
                auto scalar = opts;
                scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
                scalar.cuda_twin = true;
                scalar.force_lane_width = 1;
                scalar.node_lane_mode = SectorNodeLaneMode::Off;
                cpu.push_back(std::make_unique<ldpc::SectorDecoder<float>>(model, scalar));
                options.push_back(std::move(opts));
                models.push_back(std::move(model));
            }
            require(plan->materialise(0).pcm.csr_ptr == pcm.csr_ptr &&
                        plan->materialise(0).pcm.csr_ind == pcm.csr_ind &&
                        plan->window_count() == std::size_t(width == 2 ? 2 : 1),
                    "rewritten window fixture lost its full first local graph or dependent tail");
            for (int s = 0; s < 2; ++s)
                require(models.front()->rewrite_plan(s).row_xor_count() > 0 &&
                            models.front()->rewrite_plan(s).auxiliary_count() == 0,
                        "rewritten window fixture lost a row-XOR sector");

            // Freeze the first cheap and basis-sensitive repaired targets from
            // this bounded host scan; no stochastic search or device discovery.
            unsigned repair_mask = 64, cheap_mask = 64;
            const auto changed_basis = [&](std::span<const std::uint8_t> target) {
                for (int s = 0; s < 2; ++s) {
                    const auto& graph = models.front()->sector(s);
                    std::vector<std::uint8_t> original(graph.rows), rewritten(graph.rows);
                    for (int r = 0; r < graph.rows; ++r) {
                        const auto d = graph.detector_of_row[r];
                        original[r] = target[d] ^ models.front()->syndrome_shift()[d];
                    }
                    models.front()->rewrite_plan(s).transform_syndrome(original.data(), rewritten.data());
                    if (original == rewritten) return false;
                }
                return true;
            };
            for (unsigned mask = 0; mask < 64; ++mask) {
                const auto target = lsd_growth_target(*models.front(), mask);
                (void)cpu.front()->decode(target);
                const auto& result = cpu.front()->last_result();
                if (result.valid && cpu.front()->counters().sector_repairs == 0 && cheap_mask == 64)
                    cheap_mask = mask;
                if (result.valid && result.route == SectorRoute::SectorRepair &&
                    cpu.front()->counters().sector_repairs == 2 && changed_basis(target) && repair_mask == 64)
                    repair_mask = mask;
            }
            require(repair_mask < 64 && cheap_mask < 64,
                    "rewritten window 64-mask preflight lacks cheap or two-child changed-basis repair");
            const auto repaired = lsd_growth_target(*models.front(), repair_mask);
            const auto cheap = lsd_growth_target(*models.front(), cheap_mask);
            ++transformed_cells;
            std::vector<std::unique_ptr<gpu::SectorDecoder>> uncapped, capped;
            std::vector<gpu::SectorDecoder*> full_inners, capped_inners;
            std::vector<std::size_t> budgets;
            std::unique_ptr<gpu::SlidingWindowDecoder<float>> full_window, capped_window;
            for (std::size_t w = 0; w < models.size(); ++w) {
                gpu::SectorExecution execution;
                execution.chunk_shots = chunk;
                execution.use_cuda_graph = true;
                execution.cooperative_threads = 128;
                uncapped.push_back(std::make_unique<gpu::SectorDecoder>(models[w], options[w], execution));
                budgets.push_back(repair_budget_for_slots(*uncapped.back(), 1));
                execution.repair_workspace_budget_bytes = budgets.back();
                capped.push_back(std::make_unique<gpu::SectorDecoder>(models[w], options[w], execution));
                for (int s = 0; s < 2; ++s) {
                    const auto bytes = uncapped.back()->repair_worker_slot_bytes(s);
                    const auto slots = (budgets.back() - sizeof(unsigned)) / bytes;
                    require(slots > 0 && slots < 3 &&
                                slots < uncapped.back()->repair_worker_slot_limit(s) &&
                                capped.back()->repair_worker_slot_limit(s) == slots &&
                                capped.back()->repair_worker_slot_bytes(s) == bytes,
                            "rewritten window repair budget did not constrain both unchanged children");
                }
                full_inners.push_back(uncapped.back().get());
                capped_inners.push_back(capped.back().get());
            }
            full_window = std::make_unique<gpu::SlidingWindowDecoder<float>>(plan, full_inners, &logical, chunk);
            capped_window = std::make_unique<gpu::SlidingWindowDecoder<float>>(plan, capped_inners, &logical, chunk);
            std::uint64_t cell_repairs = 0, cell_beyond = 0;
            std::size_t retained = 0;
            // B1, full chunk plus tail, reversed replay, then the repaired B1.
            for (int call = 0; call < 4; ++call) {
                const std::size_t shots = call == 0 || call == 3 ? 1 : bulk;
                std::vector<std::uint8_t> target(shots * pcm.check_count);
                for (std::size_t shot = 0; shot < shots; ++shot) {
                    const bool cheap_row = shots == bulk && shot == (call == 1 ? 0 : bulk - 1);
                    const auto& row = cheap_row ? cheap : repaired;
                    std::copy(row.begin(), row.end(), target.begin() + shot * pcm.check_count);
                }
                const auto original_target = target;
                std::vector<std::vector<std::uint8_t>> local_targets(models.size());
                std::vector<std::vector<sector_multipass_reference::Result>> local_results(models.size());
                std::vector<std::uint8_t> expected, residual;
                sector_window_reference(*plan, cpu, target, shots, expected, residual,
                    [&](std::size_t w, std::size_t, const auto& local, const auto& bits, const auto& decoder) {
                        auto literal = sector_multipass_reference::run_paths(*models[w], decoder.options(), local);
                        const auto& result = decoder.last_result();
                        require(bits == literal.bits && result.valid == literal.valid &&
                                    result.route == literal.route && result.cost == literal.cost &&
                                    result.path == literal.path && result.cycle == literal.checkpoint &&
                                    decoder.counters().sector_repairs == std::uint64_t(literal.repairs),
                                "rewritten window local CPU payload/repair differs from literal recurrence");
                        local_targets[w].insert(local_targets[w].end(), local.begin(), local.end());
                        local_results[w].push_back(std::move(literal));
                        ++cpu_rows;
                    });
                require(std::all_of(residual.begin(), residual.end(), [](auto bit) { return bit == 0; }),
                        "rewritten window CPU composition failed original-H proof");
                if (shots == bulk) {
                    std::size_t active = 0;
                    for (std::size_t shot = 0; shot < chunk; ++shot) {
                        const auto& r = local_results.front()[shot];
                        if (r.valid && r.route == SectorRoute::SectorRepair && r.repairs == 2) {
                            require(changed_basis(std::span<const std::uint8_t>(local_targets.front()).subspan(
                                        shot * pcm.check_count, pcm.check_count)),
                                    "rewritten local repair witness lost its transformed target");
                            ++active;
                        }
                    }
                    require(active >= 3, "rewritten window full chunk lacks repeated two-child CPU repair");
                    cell_repairs += active;
                }

                // Inspect the actual borrowed inner route on precisely the
                // first-chunk residuals used by the outer composition. Metadata
                // remains in original-shot coordinates; no host-count shortcut.
                if (shots == bulk) {
                    gpu::Stream stream;
                    for (std::size_t w = 0; w < models.size(); ++w) {
                        const auto checks = std::size_t(models[w]->detector_count());
                        const auto bits = std::size_t(models[w]->input_parent_count());
                        gpu::Buffer<std::uint8_t> device_input, device_output;
                        gpu::Buffer<gpu::SectorResult> device_results;
                        device_input.upload(local_targets[w].data(), chunk * checks, stream);
                        device_output.reserve(chunk * bits);
                        device_results.reserve(chunk);
                        capped[w]->decode_device(device_input.data(), device_output.data(), device_results.data(),
                                                 chunk, static_cast<cudaStream_t>(stream));
                        std::vector<std::uint8_t> output(chunk * bits);
                        std::vector<gpu::SectorResult> results(chunk);
                        device_output.download(output.data(), output.size(), stream);
                        device_results.download(results.data(), results.size(), stream);
                        stream.synchronize();
                        std::size_t active = 0;
                        for (std::size_t shot = 0; shot < chunk; ++shot) {
                            const auto& ref = local_results[w][shot];
                            const auto& got = results[shot];
                            require(std::equal(ref.bits.begin(), ref.bits.end(), output.begin() + shot * bits) &&
                                        got.valid == ref.valid && got.route == ref.route && got.cost == ref.cost &&
                                        got.path == ref.path && got.checkpoint == ref.checkpoint && got.repairs == ref.repairs,
                                    "rewritten borrowed window inner changed literal output or repair metadata");
                            if (got.valid && got.route == SectorRoute::SectorRepair && got.repairs == 2) {
                                ++active;
                                require(got.paths_started == 5, "rewritten repair omitted mixed complete paths");
                                if (w == 0 && shot >= std::max(capped[w]->repair_worker_slot_limit(0),
                                                              capped[w]->repair_worker_slot_limit(1)))
                                    ++cell_beyond;
                            }
                            ++borrowed_rows;
                        }
                        if (w == 0)
                            require(active > capped[w]->repair_worker_slot_limit(0) &&
                                        active > capped[w]->repair_worker_slot_limit(1),
                                    "rewritten window actual repairs did not exceed both child capacities");
                    }
                }
                std::vector<std::uint8_t> output(expected.size()), baseline(expected.size());
                full_window->batch_decode_flat(target, shots, baseline, false, false);
                capped_window->batch_decode_flat(target, shots, output, false, false);
                require(output == expected && baseline == expected &&
                            capped_window->satisfied() == full_window->satisfied() &&
                            std::all_of(capped_window->satisfied().begin(), capped_window->satisfied().end(),
                                        [](auto valid) { return valid != 0; }),
                        "rewritten window cap changed original-residual payload or proof");
                const auto status = capped_window->satisfied();
                std::vector<std::uint8_t> prediction(shots * logical.check_count), full_prediction(prediction.size());
                full_window->batch_decode_flat(target, shots, full_prediction, true, false);
                capped_window->batch_decode_flat(target, shots, prediction, true, false);
                require(prediction == full_prediction && capped_window->satisfied() == status,
                        "rewritten window logical cap changed payload or proof");
                require(prediction == ldpc_test::syndromes_of(logical, expected),
                        "rewritten window logical output differs from original observable matrix");
                const auto captures = capped_window->graph_captures(), launches = capped_window->graph_launches();
                const auto saved_prediction = prediction;
                {
                    gpu::AllocationAudit audit;
                    capped_window->batch_decode_flat(target, shots, prediction, true, false);
                    require(!audit.attempts, "rewritten window warm logical replay allocated device storage");
                }
                // A partial logical call launches one executable a segment of its execution runs, per chunk.
                const std::size_t segments = plan->full_window() ? 1 : ldpc_test::window_segments(
                    *plan, std::vector<const void*>(capped_inners.begin(), capped_inners.end()), logical, 8);
                require(prediction == saved_prediction && capped_window->satisfied() == status &&
                            capped_window->graph_captures() == captures &&
                            capped_window->graph_launches() - launches == (shots + chunk - 1) / chunk * segments,
                        "rewritten window same-shape logical call did not replay its graphs");
                ++replay_witnesses;
                window_rows += shots;
                if (shots == bulk) {
                    std::size_t current = capped_window->window_workspace_bytes();
                    for (std::size_t w = 0; w < models.size(); ++w) {
                        std::size_t full_repair = 0, capped_repair = 0;
                        for (int s = 0; s < 2; ++s) {
                            const auto bytes = capped[w]->repair_workspace_bytes(s);
                            require(bytes == capped[w]->repair_worker_slot_limit(s) *
                                                 capped[w]->repair_worker_slot_bytes(s) + sizeof(unsigned) &&
                                        bytes <= budgets[w],
                                    "rewritten window repair retained bytes violate its independent child budget");
                            capped_repair += bytes;
                            full_repair += uncapped[w]->repair_workspace_bytes(s);
                        }
                        require(capped[w]->device_immutable_bytes() == uncapped[w]->device_immutable_bytes() &&
                                    capped[w]->local_message_storage_bytes() == uncapped[w]->local_message_storage_bytes() &&
                                    capped[w]->device_owned_bytes() + full_repair ==
                                        uncapped[w]->device_owned_bytes() + capped_repair,
                                "rewritten child cap changed immutable matrices or nonrepair storage");
                        current += capped[w]->device_owned_bytes();
                    }
                    if (retained) require(current == retained, "rewritten reverse replay grew retained storage");
                    retained = current;
                }
                require(target == original_target && pcm.csr_ptr == original_ptr && pcm.csr_ind == original_ind,
                        "rewritten windows changed borrowed original targets or matrix");
            }
            require(cell_repairs == 7 && cell_beyond > 0,
                    "rewritten window lost CPU repair counts or actual beyond-capacity reuse");
            beyond_slots += cell_beyond;
            std::cout << "rewritten_window_repair family=" << (repair == SectorRepair::SectorLsd ? "lsd" : "osd")
                      << " width=" << width << " locals=" << models.size()
                      << " paths=5 formats=i8,f32,i16,i8,f32 axes=mixed"
                      << " repair_mask=" << repair_mask << " cheap_mask=" << cheap_mask
                      << " cpu_bulk_two_child_repairs=" << cell_repairs
                      << " borrowed_beyond_slots=" << cell_beyond;
            std::cout << " first_local_slots=" << capped.front()->repair_worker_slot_limit(0)
                          << '/' << capped.front()->repair_worker_slot_limit(1)
                          << " first_local_budget=" << budgets.front();
            std::cout << '\n';
            ++cells;
        }
    require(cells == 4 && transformed_cells == 4 && cpu_rows == 72 &&
                window_rows == 48 && borrowed_rows == 48 && replay_witnesses == 16 && beyond_slots > 0,
            "rewritten window repair coverage incomplete");
    std::cout << "rewritten window repair passed: cells=" << cells << " cpu_local_rows=" << cpu_rows
              << " window_rows=" << window_rows << " borrowed_rows=" << borrowed_rows
              << " graph_replays=" << replay_witnesses << " beyond_slots=" << beyond_slots << '\n';
}

static void repair_workspace_cases(bool bounded) {
    const auto ordinary = sector_multipass_reference::models()[2];
    auto impossible_input = fixture(37, false);
    const unsigned impossible_mask = 1U << impossible_input.detector_count;
    ++impossible_input.detector_count;
    impossible_input.detector_sector.push_back(0); // No column meets this new X check.
    const auto impossible = std::make_shared<SectorModel>(std::move(impossible_input));
    const auto shifted = lsd_growth_target(*impossible, impossible_mask);
    std::vector<std::uint8_t> local_target(impossible->local_graph(0).rows);
    std::vector<std::uint8_t> shifted_target(shifted.size());
    for (std::size_t d = 0; d < shifted.size(); ++d)
        shifted_target[d] = shifted[d] ^ impossible->syndrome_shift()[d];
    impossible->initialise_local_syndrome(0, shifted_target.data(), local_target.data());
    bool empty_contradiction = false;
    const auto& x = impossible->local_graph(0);
    for (int row = 0; row < x.rows; ++row)
        empty_contradiction |= local_target[row] && x.csr_ptr[row] == x.csr_ptr[row + 1];
    require(empty_contradiction, "sector-1 suppression fixture has no impossible X check");

    std::uint64_t rows = 0, late_repairs = 0, beyond_cap = 0, suppressed = 0, no_repair = 0;
    std::array<std::uint64_t, 2> family_repairs{};
    unsigned cells = 0;
    for (unsigned family = 0; family < 2; ++family)
        for (int variant = 0; variant < 3; ++variant) {
            if (bounded && variant == 1) continue;
            const bool contradiction = variant == 2;
            const auto model = contradiction ? impossible : ordinary;
            const auto repair = family ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
            const std::size_t desired_slots = variant == 1 ? 2 : 1;
            auto options = mixed_storage_options<float>(*model, repair, family != 0, family == 0);
            auto scalar = options;
            scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
            scalar.cuda_twin = true;
            scalar.force_lane_width = 1;
            scalar.node_lane_mode = SectorNodeLaneMode::Off;
            ldpc::SectorDecoder<float> cpu(model, scalar);
            gpu::SectorExecution execution;
            execution.chunk_shots = bounded ? 4 : 6;
            execution.use_cuda_graph = true;
            execution.stream_chunks = true;
            execution.cooperative_threads = family ? 128 : 32;
            gpu::SectorDecoder uncapped(model, options, execution);
            const std::array<std::size_t, 2> slot_bytes{
                uncapped.repair_worker_slot_bytes(0), uncapped.repair_worker_slot_bytes(1)};
            const auto budget = repair_budget_for_slots(uncapped, desired_slots);
            execution.repair_workspace_budget_bytes = budget;
            auto& baseline = uncapped;
            gpu::SectorDecoder capped(model, options, execution);
            require(capped.execution().repair_workspace_budget_bytes == budget,
                    "sector repair budget configured readback changed");
            std::array<std::size_t, 2> slots{};
            for (int s = 0; s < 2; ++s) {
                slots[s] = std::min(uncapped.repair_worker_slot_limit(s),
                                   (budget - sizeof(unsigned)) / slot_bytes[s]);
                require(slots[s] > 0 && slots[s] < uncapped.repair_worker_slot_limit(s) &&
                            capped.repair_worker_slot_limit(s) == slots[s] &&
                            capped.repair_worker_slot_bytes(s) == slot_bytes[s] &&
                            capped.repair_workspace_bytes(s) == 0,
                        "sector budget did not independently cap unchanged solver slots");
            }
            require(slots[slot_bytes[1] > slot_bytes[0]] == desired_slots,
                    "larger sector repair owner missed the requested one/two-slot boundary");
            const auto checks = std::size_t(model->detector_count());
            const auto bits = std::size_t(model->input_parent_count());
            const auto logs = std::size_t(model->observable_count());
            const std::size_t shots = bounded ? 5 : 9;
            std::vector<std::uint8_t> input(shots * checks);
            for (std::size_t shot = 0; shot < shots; ++shot) {
                const unsigned mask = contradiction ? impossible_mask
                    : shot % execution.chunk_shots == execution.chunk_shots - 1
                        ? mixed_late_repair_masks[2][family]
                    : shot % 3 == 0 ? 0U : shot % 3 == 1 ? mixed_late_path_masks[2][family]
                                                                  : mixed_late_repair_masks[2][family];
                const auto target = lsd_growth_target(*model, mask);
                std::copy(target.begin(), target.end(), input.begin() + shot * checks);
            }
            std::uint64_t cell_beyond = 0;
            const auto check_rows = [&](std::span<const std::uint8_t> targets, std::size_t count,
                                        const std::vector<std::uint8_t>& output,
                                        const std::vector<gpu::SectorResult>& actual, bool logical) {
                const auto width = logical ? logs : bits;
                for (std::size_t shot = 0; shot < count; ++shot) {
                    const auto target = targets.subspan(shot * checks, checks);
                    const auto expected = logical ? cpu.decode_logical(target) : cpu.decode(target);
                    const auto result = cpu.last_result();
                    const auto& got = actual[shot];
                    require(std::equal(expected.begin(), expected.end(), output.begin() + shot * width) &&
                                got.valid == result.valid && got.route == result.route && got.cost == result.cost &&
                                got.path == result.path && got.checkpoint == result.cycle &&
                                got.repairs == int(cpu.counters().sector_repairs),
                            "budgeted sector repair changed maintained CPU payload/metadata");
                    const auto literal = sector_multipass_reference::run_paths(*model, scalar, target);
                    require(got.repairs == literal.repairs && got.valid == literal.valid,
                            "budgeted repair changed independent repair admission/proof");
                    if (literal.valid)
                        require(std::equal((logical ? literal.logical : literal.bits).begin(),
                                           (logical ? literal.logical : literal.bits).end(), output.begin() + shot * width),
                                "budgeted sector payload differs from literal recurrence");
                    if (!logical) {
                        family_repairs[family] += unsigned(got.repairs);
                        no_repair += got.repairs == 0;
                        late_repairs += got.route == SectorRoute::SectorRepair && got.path > 0;
                        if (got.repairs && shot % execution.chunk_shots >= std::max(slots[0], slots[1]))
                            ++cell_beyond;
                        if (contradiction) {
                            // One failed X solve a repaired path, or a row, and never a Z solve.
                            const int attempts = !sector_detail::sector_row_repair(options) ? options.paths
                                : options.failure_aggregate == SerialEnsembleFailureAggregate::Both ? 2 : 1;
                            require(!got.valid && got.repairs == attempts,
                                    "failed X repair did not suppress Z for each repair");
                            ++suppressed;
                        }
                    }
                    ++rows;
                }
            };
            // Capture B1 first, then grow once. Repair slots may grow; replay may not.
            std::vector<std::uint8_t> first(bits), first_reference(bits);
            capped.decode(std::span<const std::uint8_t>(input).first(checks), first);
            baseline.decode(std::span<const std::uint8_t>(input).first(checks), first_reference);
            require(first == first_reference && same_result(capped.results()[0], baseline.results()[0]),
                    "budgeted cold B1 changed the output");
            std::size_t retained = 0, pinned = 0, generation = 0;
            for (int replay = 0; replay < 2; ++replay) {
                const auto& targets = input;
                for (bool logical : {false, true}) {
                    const auto width = logical ? logs : bits;
                    std::vector<std::uint8_t> output(shots * width), reference(output.size());
                    {
                        gpu::AllocationAudit audit;
                        baseline.decode_batch(targets, shots, reference, logical);
                        capped.decode_batch(targets, shots, output, logical);
                        if (replay) require(!audit.attempts, "warm budget replay attempted a device allocation");
                    }
                    require(output == reference, "repair budget changed default full payload");
                    for (std::size_t shot = 0; shot < shots; ++shot)
                        require(same_result(capped.results()[shot], baseline.results()[shot]),
                                "repair budget changed default work/winner metadata");
                    check_rows(targets, shots, output, capped.results(), logical);
                }
                std::size_t baseline_repair = 0, capped_repair = 0;
                for (int s = 0; s < 2; ++s) {
                    baseline_repair += baseline.repair_workspace_bytes(s);
                    capped_repair += capped.repair_workspace_bytes(s);
                    require(capped.repair_workspace_bytes(s) == slots[s] * slot_bytes[s] + sizeof(unsigned) &&
                                capped.repair_workspace_bytes(s) <= budget,
                            "sector repair retained bytes omitted cursor or exceeded configured budget");
                }
                require(baseline_repair > capped_repair &&
                            baseline.device_owned_bytes() - capped.device_owned_bytes() == baseline_repair - capped_repair &&
                            baseline.device_workspace_bytes() - capped.device_workspace_bytes() == baseline_repair - capped_repair,
                        "sector budget memory delta escaped repair scratch");
                require(baseline.device_immutable_bytes() == capped.device_immutable_bytes() &&
                            baseline.pinned_workspace_bytes() == capped.pinned_workspace_bytes() &&
                            baseline.local_message_storage_bytes() == capped.local_message_storage_bytes(),
                        "sector budget memory delta escaped repair scratch or changed payload storage");
                if (!replay) {
                    retained = capped.device_owned_bytes(); pinned = capped.pinned_workspace_bytes();
                    generation = capped.workspace_generation();
                } else {
                    // Each joined host call invalidates borrowed outer graphs,
                    // even when its retained allocations remain unchanged.
                    require(retained == capped.device_owned_bytes() && pinned == capped.pinned_workspace_bytes() &&
                                generation + 2 == capped.workspace_generation(),
                            "budgeted replay changed storage or graph invalidation");
                    generation = capped.workspace_generation();
                }
                for (std::size_t shot = 0; shot < shots / 2; ++shot)
                    for (std::size_t d = 0; d < checks; ++d)
                        std::swap(input[shot * checks + d], input[(shots - 1 - shot) * checks + d]);
            }
            // Caller buffers remain in original-shot coordinates, on a separate joined stream.
            const std::size_t device_shots = execution.chunk_shots;
            gpu::Stream stream;
            gpu::Buffer<std::uint8_t> device_input, device_output;
            gpu::Buffer<gpu::SectorResult> device_results;
            device_input.upload(input.data(), device_shots * checks, stream);
            device_output.reserve(device_shots * std::max(bits, logs));
            device_results.reserve(device_shots);
            for (bool logical : {false, true}) {
                const auto width = logical ? logs : bits;
                std::vector<std::uint8_t> output(device_shots * width);
                std::vector<gpu::SectorResult> results(device_shots);
                capped.decode_device(device_input.data(), device_output.data(), device_results.data(),
                                     device_shots, static_cast<cudaStream_t>(stream), logical);
                device_output.download(output.data(), output.size(), stream);
                device_results.download(results.data(), results.size(), stream);
                stream.synchronize();
                check_rows(std::span<const std::uint8_t>(input).first(device_shots * checks),
                           device_shots, output, results, logical);
            }
            capped.decode_batch({}, 0, {});
            require(capped.results().empty() && capped.device_owned_bytes() == retained &&
                        capped.pinned_workspace_bytes() == pinned && capped.workspace_generation() == generation &&
                        capped.graph_launches() > capped.graph_captures(),
                    "budgeted borrowed/empty reuse changed storage or failed to replay graphs");
            require(cell_beyond > 0, "sector budget never repaired an original ID beyond worker capacity");
            beyond_cap += cell_beyond;
            std::cout << "sector repair budget cell family=" << (family ? "osd" : "lsd")
                      << " contradiction=" << contradiction << " requested_slots=" << desired_slots
                      << " slots=" << slots[0] << '/' << slots[1] << " bytes=" << budget;
            std::cout << '\n';
            ++cells;
        }
    // Execution budgets are retained even when no repair owner exists.
    for (bool empty : {false, true}) {
        SectorModelInput input;
        input.parent_det_ptr = input.parent_obs_ptr = {0};
        const auto model = empty ? std::make_shared<SectorModel>(std::move(input)) : ordinary;
        SectorOptions<float> options;
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.repair = empty ? SectorRepair::SectorLsd : SectorRepair::None;
        gpu::SectorExecution execution;
        execution.repair_workspace_budget_bytes = 1;
        gpu::SectorDecoder decoder(model, options, execution);
        require(decoder.execution().repair_workspace_budget_bytes == 1,
                "inactive sector repair budget was discarded");
        for (int s = 0; s < 2; ++s)
            require(!decoder.repair_worker_slot_limit(s) && !decoder.repair_worker_slot_bytes(s) &&
                        !decoder.repair_workspace_bytes(s), "absent sector repair owner reports storage");
        for (int s : {-1, 2}) for (int getter = 0; getter < 3; ++getter) {
            bool rejected = false;
            try {
                if (!getter) (void)decoder.repair_worker_slot_limit(s);
                else if (getter == 1) (void)decoder.repair_worker_slot_bytes(s);
                else (void)decoder.repair_workspace_bytes(s);
            } catch (const std::out_of_range& e) {
                rejected = std::string_view(e.what()) == "CUDA sector: repair sector must be 0 or 1";
            }
            require(rejected, "sector repair diagnostic admitted an invalid index");
        }
    }
    require(cells == (bounded ? 4U : 6U) && rows == (bounded ? 112U : 288U) &&
                family_repairs[0] && family_repairs[1] &&
                late_repairs && beyond_cap && suppressed && no_repair,
            "sector repair budget panel lacks a required admission/replay witness");
    std::cout << "CUDA sector repair workspace passed: cells="
              << cells << " CPU rows=" << rows
              << " repairs=" << family_repairs[0] << '/' << family_repairs[1]
              << " beyond_cap=" << beyond_cap << " late_repairs=" << late_repairs
              << " suppressed_Z=" << suppressed << " no_repair=" << no_repair;
    std::cout << '\n';
}

static SectorModelInput logical_projection_fixture(int shape) {
    auto input = tied_repair_fixture();
    // An isolated X check makes half of the targets impossible. Silent
    // stochastic parents widen only the original observable supports; the
    // final negative prior makes the far end of the longest row nonzero.
    ++input.detector_count;
    input.detector_sector.push_back(0);
    while (input.probabilities.size() < 140) {
        input.probabilities.push_back(input.probabilities.size() == 139 ? .75 : .125);
        input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
    }
    input.observable_count = shape ? 9 : 0;
    std::vector<std::vector<int>> rows(input.observable_count);
    if (shape) {
        rows[1] = {6}; // Fixed-one parent, absent from the GPU hard vector.
        rows[2] = {0, 0, 6, 6, 139, 139}; // Cancels, including the fixed shift.
        rows[3] = {0, 0, 0}; // Odd duplicate multiplicity retains one edge.
        const std::array<int, 5> lengths{31, 32, 33, shape == 2 ? 65 : 1,
                                       shape == 2 ? 139 : 1};
        for (std::size_t r = 0; r < lengths.size(); ++r)
            for (int p = 0; int(rows[r + 4].size()) < lengths[r]; ++p)
                if (p != 6) rows[r + 4].push_back(p);
        for (int row : {5, 7, 8}) rows[row].push_back(6);
        // SectorModel cancels these before upload. This selector does not
        // claim to exercise raw duplicate edges inside the shared GPU helper.
        rows[8].insert(rows[8].end(), {139, 139});
    }
    input.parent_obs_ptr = {0};
    input.parent_obs_ind.clear();
    for (int p = 0; p < int(input.probabilities.size()); ++p) {
        for (int row = 0; row < input.observable_count; ++row)
            for (int source : rows[row])
                if (source == p) input.parent_obs_ind.push_back(row);
        input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
    }
    return input;
}

template <typename Real>
static void logical_projection_cases() {
    const auto repair = std::is_same_v<Real, float> ? SectorRepair::SectorLsd : SectorRepair::SectorOsd;
    // Three publication geometries per physical precision. The long cells reuse
    // the existing mixed H/V path policy.
    for (int shape = 0; shape < 3; ++shape) {
        const auto original = logical_projection_fixture(shape);
        const auto model = std::make_shared<SectorModel>(original, SectorDecomposition::Parent);
        const auto checks = std::size_t(model->detector_count());
        const auto bits = std::size_t(model->input_parent_count());
        const auto logs = std::size_t(model->observable_count());
        std::vector<int> row_lengths(logs);
        for (int row : model->parent_obs_ind()) ++row_lengths[row];
        if (shape) {
            require(row_lengths == std::vector<int>({0, 0, 0, 1, 31, 32, 33,
                                                      shape == 2 ? 65 : 1, shape == 2 ? 139 : 1}) &&
                        model->logical_shift()[1] == 1 && model->logical_shift()[2] == 0 &&
                        model->logical_shift()[8] == 1,
                    "logical projection fixture lost canonical supports or fixed shifts");
            require((model->parent_obs_ind().size() > logs * 32) == (shape == 2),
                    "logical projection fixture did not select the intended CSR branch");
        }
        auto options = shape == 2 ? mixed_storage_options<Real>(*model, repair, false, false)
                                  : SectorOptions<Real>{};
        float64_float_store(options);
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.direction = SectorDirection::XFirst;
        options.repair = repair;
        options.local_check_interval = 0;
        options.node_lane_mode = SectorNodeLaneMode::Off;
        if (shape != 2) {
            options.axis = std::is_same_v<Real, float> ? SectorAxis::Horizontal : SectorAxis::Vertical;
            options.passes = 3;
            options.iterations_per_sector = 2; // Total per sector: the X/Z/X plan has two X visits.
            options.min_sum_normalization = Real(.75);
        }
        std::cerr << "logical-projection begin precision=" << (std::is_same_v<Real, float> ? "f32" : "f64")
                  << " shape=" << shape << " paths=" << options.paths << '\n';
        auto scalar = options;
        scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
        scalar.cuda_twin = true;
        scalar.force_lane_width = 1;
        ldpc::SectorDecoder<Real> cpu(model, scalar);
        gpu::SectorExecution execution;
        execution.chunk_shots = 4;
        execution.use_cuda_graph = true;
        execution.stream_chunks = shape == 2;
        gpu::SectorDecoderT<Real> decoder(model, options, execution);
        const std::array<unsigned, 7> masks{1, 0, 3, 9, 17, 16, 31};
        std::uint64_t compared = 0, successful_repairs = 0, failed_repairs = 0, far_bit_witnesses = 0;
        std::size_t retained = 0, pinned = 0, captures = 0;
        for (int pass = 0; pass < 3; ++pass) {
            const std::size_t shots = pass ? masks.size() : 1;
            std::vector<std::uint8_t> targets(shots * checks), physical(shots * bits, 0xa5);
            for (std::size_t shot = 0; shot < shots; ++shot) {
                const auto mask = masks[pass == 2 ? shots - 1 - shot : shot];
                for (std::size_t d = 0; d < checks; ++d)
                    targets[shot * checks + d] = std::uint8_t((mask >> d) & 1U) ^ model->syndrome_shift()[d];
            }
            const auto saved_targets = targets;
            decoder.decode_batch(targets, shots, physical, false);
            const auto results = decoder.results();
            const auto saved_physical = physical;
            // Guard even the zero-width destination; logical metadata must
            // still be fresh, with no store outside the caller's output span.
            std::vector<std::uint8_t> guarded(shots * logs + 2, 0xa5);
            auto logical = std::span<std::uint8_t>(guarded).subspan(1, shots * logs);
            decoder.decode_batch(targets, shots, logical, true);
            require(guarded.front() == 0xa5 && guarded.back() == 0xa5 &&
                        physical == saved_physical && targets == saved_targets &&
                        decoder.results().size() == shots,
                    "logical projection changed caller storage or result shape");
            for (std::size_t shot = 0; shot < shots; ++shot) {
                const auto target = std::span<const std::uint8_t>(targets).subspan(shot * checks, checks);
                const auto& expected = cpu.decode(target);
                const auto& expected_result = cpu.last_result();
                const auto& result = results[shot];
                require(std::equal(expected.begin(), expected.end(), physical.begin() + shot * bits) &&
                            result.valid == expected_result.valid && result.route == expected_result.route &&
                            result.cost == expected_result.cost && result.path == expected_result.path &&
                            result.checkpoint == expected_result.cycle &&
                            std::uint64_t(result.repairs) == cpu.counters().sector_repairs &&
                            same_result(result, decoder.results()[shot]),
                        "logical projection changed CPU physical payload or published metadata");
                // Independent original-parent incidence XOR, including fixed
                // parents and raw repetitions. No model projection helper is
                // used for either observable expectations or the H proof.
                std::vector<std::uint8_t> projected(logs), syndrome(checks);
                for (std::size_t p = 0; p < bits; ++p) {
                    for (int e = original.parent_obs_ptr[p]; e < original.parent_obs_ptr[p + 1]; ++e)
                        projected[original.parent_obs_ind[e]] ^= expected[p];
                    for (int e = original.parent_det_ptr[p]; e < original.parent_det_ptr[p + 1]; ++e)
                        syndrome[original.parent_det_ind[e]] ^= expected[p];
                }
                require(std::equal(projected.begin(), projected.end(), logical.begin() + shot * logs),
                        "sector logical output differs from original observable XOR");
                if (result.valid)
                    require(std::equal(syndrome.begin(), syndrome.end(), target.begin()),
                            "logical projection published a false original-H proof");
                if (target.back())
                    require(!result.valid && syndrome.back() == 0,
                            "isolated-check target did not remain unresolved");
                successful_repairs += result.valid && result.route == SectorRoute::SectorRepair && result.repairs > 0;
                failed_repairs += !result.valid && result.repairs > 0;
                far_bit_witnesses += result.valid && expected.back() == 1;
                ++compared;
            }
            if (pass == 1) {
                retained = decoder.device_owned_bytes();
                pinned = decoder.pinned_workspace_bytes();
                captures = decoder.graph_captures();
            } else if (pass == 2) {
                require(retained == decoder.device_owned_bytes() && pinned == decoder.pinned_workspace_bytes() &&
                            captures == decoder.graph_captures(),
                        "logical reverse replay grew storage or recaptured the same shapes");
                decoder.decode_batch(targets, shots, physical, false);
                require(physical == saved_physical, "physical opt-out changed after logical replay");
                for (std::size_t shot = 0; shot < shots; ++shot)
                    require(same_result(results[shot], decoder.results()[shot]),
                            "physical opt-out retained stale logical metadata");
            }
        }
        decoder.decode_batch({}, 0, {}, true);
        require(decoder.results().empty() && decoder.device_owned_bytes() == retained &&
                    decoder.pinned_workspace_bytes() == pinned &&
                    decoder.graph_launches() > decoder.graph_captures() && compared == 15 &&
                    successful_repairs && failed_repairs && far_bit_witnesses,
                "logical projection missed repair, far-bit, empty-batch or replay witnesses");
        std::cout << "sector logical projection precision=" << (std::is_same_v<Real, float> ? "f32" : "f64")
                  << " shape=" << shape << " paths=" << options.paths << " CPU_rows=" << compared
                  << " successful_repairs=" << successful_repairs << " failed_repairs=" << failed_repairs
                  << " far_bit_witnesses=" << far_bit_witnesses << '\n';
    }
}

static void host_api_cases() {
    const auto model = sector_multipass_reference::models()[2];
    const auto checks = std::size_t(model->detector_count());
    std::size_t rows = 0, refusals = 0, repairs = 0;
    for (const auto repair : {SectorRepair::SectorLsd, SectorRepair::SectorOsd}) {
        const bool lsd = repair == SectorRepair::SectorLsd;
        const auto previous_repairs = repairs;
        auto options = mixed_storage_options<float>(*model, repair, lsd, lsd);
        gpu::SectorExecution execution;
        execution.chunk_shots = 3;
        execution.use_cuda_graph = true;
        gpu::SectorDecoder decoder(model, options, execution), flat_owner(model, options, execution);
        const std::array<unsigned, 3> masks{
            0U, mixed_late_path_masks[2][lsd ? 0 : 1], mixed_late_repair_masks[2][lsd ? 0 : 1]};
        std::vector<std::uint8_t> targets(3 * checks);
        std::array<sector_multipass_reference::Result, 3> oracle;
        for (std::size_t shot = 0; shot < 3; ++shot) {
            std::vector<std::uint8_t> target(checks);
            for (std::size_t row = 0; row < checks; ++row)
                target[row] = model->syndrome_shift()[row] ^ std::uint8_t((masks[shot] >> row) & 1U);
            std::copy(target.begin(), target.end(), targets.begin() + shot * checks);
            oracle[shot] = sector_multipass_reference::run_paths(*model, options, target);
            repairs += oracle[shot].repairs;
        }
        require(repairs > previous_repairs, "sector host API missed a repair family");
        const auto retained_input = targets;
        for (bool logical : {false, true}) {
            const auto width = std::size_t(logical ? model->observable_count() : model->input_parent_count());
            std::vector<std::uint8_t> single(width), batch(3 * width), reference(batch.size());
            flat_owner.batch_decode_flat(targets, 3, reference, logical);
            const auto metadata = flat_owner.results();
            for (int replay = 0; replay < 2; ++replay) {
                // Cold single, batch growth, then reversed single reuse. All
                // outputs are caller-owned and every call remains joined.
                for (std::size_t i = 0; i < 3; ++i) {
                    const auto shot = replay ? 2 - i : i;
                    const auto target = std::span<const std::uint8_t>(targets).subspan(shot * checks, checks);
                    decoder.decode(target, single, logical);
                    const auto& expected = logical ? oracle[shot].logical : oracle[shot].bits;
                    require(single == expected &&
                                std::equal(single.begin(), single.end(), reference.begin() + shot * width) &&
                                decoder.results().size() == 1 && same_result(decoder.results()[0], metadata[shot]),
                            "sector single API changed the CPU payload or the flat entry's metadata");
                    require(std::string_view(decoder.last_execution_entry()) == "host_batch" &&
                                decoder.last_execution_logical() == logical,
                            "sector single API lost shared-engine provenance");
                    ++rows;
                }
                const auto retained_single = single;
                decoder.decode_batch(targets, 3, batch, logical);
                require(batch == reference && single == retained_single && decoder.results().size() == 3,
                        "sector batch API changed payload or retained caller output");
                for (std::size_t shot = 0; shot < 3; ++shot)
                    require(same_result(decoder.results()[shot], metadata[shot]),
                            "sector batch API changed the flat entry's metadata");
            }
        }
        const auto generation = decoder.workspace_generation();
        const auto captures = decoder.graph_captures();
        std::vector<std::uint8_t> output(model->input_parent_count()), nonbinary(checks, 0);
        nonbinary[0] = 2;
        auto refusal = [&](auto call) {
            bool rejected = false;
            try { call(); } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected && decoder.workspace_generation() == generation &&
                        decoder.graph_captures() == captures,
                    "sector single API admitted invalid shape/data or entered execution");
            ++refusals;
        };
        refusal([&] { decoder.decode(std::span<const std::uint8_t>(targets).first(checks - 1), output); });
        refusal([&] { decoder.decode(targets, output); });
        refusal([&] { decoder.decode(std::span<const std::uint8_t>(targets).first(checks),
                                     std::span<std::uint8_t>(output).first(output.size() - 1)); });
        refusal([&] { decoder.decode(nonbinary, output); });
        decoder.decode_batch({}, 0, {});
        require(decoder.results().empty(), "sector empty batch API retained result rows");
        decoder.decode(std::span<const std::uint8_t>(targets).first(checks), output);
        require(output == oracle[0].bits && decoder.results().size() == 1 && targets == retained_input,
                "sector single API failed recovery after empty batch or mutated its input");
        require(decoder.graph_launches() > decoder.graph_captures(), "sector API calls did not replay graphs");
    }
    require(rows == 24 && refusals == 8 && repairs > 0, "sector host API witnesses incomplete");
}

// Three paths of six passes: the interface with its node lanes in bit 0 of `config`, the repair in bit 1.
static SectorOptions<float> three_path_options(int config) {
    SectorOptions<float> options;
    options.interface_rule = config & 1 ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
    options.node_lane_mode = config & 1 ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
    options.repair = config & 2 ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
    options.paths = 3;
    options.passes = 6;
    options.iterations_per_sector = 3;
    return options;
}
// Repair follows selection: under cost selection each path that proves nothing
// is repaired from its own state, every path of every shot at once; under
// first-valid selection the rows repair a shot no path proved. Exhaustive
// rewrite-fixture syndromes, both repair families, both selections, both
// interfaces and node lanes, graphs on and off; then heterogeneous local
// storage on the tied-repair fixture.
static void every_path_cases(int cooperative_threads) {
    LaunchWitnesses total;
    auto model = std::make_shared<SectorModel>(rewrite_fixture_input(), SectorDecomposition::Parent,
                                               SectorRewriteOptions{});
    for (int config = 0; config < 8; ++config) {
        auto options = three_path_options(config);
        options.stop_at_first_valid_path = (config & 4) != 0;
        options.stop_at_first_valid = false;
        const auto w = run_launch(model, options, config % 2 == 0, cooperative_threads, 33);
        total.repairs += w.repairs;
        total.late_repairs += w.late_repairs;
        total.successful_repairs += w.successful_repairs;
        total.work_spread += w.work_spread;
    }
    require(total.repairs > 0, "repair cases selected no repaired path");
    const auto repair_model = std::make_shared<SectorModel>(tied_repair_fixture(), SectorDecomposition::Parent);
    for (const bool ordered : {false, true})
        for (const auto repair : {SectorRepair::SectorLsd, SectorRepair::SectorOsd}) {
            auto options = mixed_storage_options<float>(*repair_model, repair, ordered, true);
            run_launch(repair_model, options, true, 32, 129);
        }
    std::cout << "every path: " << total.repairs << " repaired selections, " << total.late_repairs
              << " after path 0, " << total.work_spread << " shots whose work differed between identical calls\n";
}
// Concurrent first-valid paths: a launch whose every (shot, path) task the
// device holds at once, within the chunk's frames, runs them all, a path
// stopping at its next checkpoint once a lower path proved; the CPU runs them
// in order and stops at the first proof. Exhaustive rewrite-fixture syndromes,
// the rows' LSD/OSD (a shot every path fails reaches the repair), both
// interfaces and node lanes, graphs on and off: once the whole batch in one
// concurrent launch, once in seven-shot chunks that keep the prefix.
static void concurrent_path_cases(int cooperative_threads) {
    LaunchWitnesses total;
    auto model = std::make_shared<SectorModel>(rewrite_fixture_input(), SectorDecomposition::Parent,
                                               SectorRewriteOptions{});
    for (int config = 0; config < 8; ++config) {
        auto options = three_path_options(config);
        options.stop_at_first_valid_path = true;
        options.stop_at_first_valid = (config & 4) != 0;
        for (const std::size_t chunk : {std::size_t(4096), std::size_t(7)}) {
            const auto w = run_launch(model, options, config % 2 == 0, cooperative_threads, 33, false, chunk);
            total.concurrent_shots += w.concurrent_shots;
            total.late_paths += w.late_paths;
            total.repairs += w.repairs;
            total.work_spread += w.work_spread;
        }
    }
    require(total.concurrent_shots > 0, "no launch ran its paths at once");
    require(total.late_paths > 0 && total.repairs > 0,
            "concurrent paths selected neither a later path nor a repair");
    std::cout << "concurrent paths: " << total.concurrent_shots << " shots, " << total.late_paths
              << " later-path and " << total.repairs << " repaired selections, " << total.work_spread
              << " shots whose work differed between identical calls\n";
}
// correction_limit, the complete-round rule, against the scalar CPU oracle (bits, route, path, checkpoint and
// cost of every shot): every (shot, path) task of a launch runs at once, a path stops at its checkpoint once K paths
// converged by it, and finalise admits only the paths that converged at or before the shot's cutoff. Three models
// (the exhaustive rewrite fixture, a sparse and a dense random one), K = 1, 2 and every path, both interfaces with
// node lanes (and vertical columns), graphs on and off, whole-batch and seven-shot chunks,
// one heterogeneous-storage cohort and one intervisit repair cell. The witness is the number of shots
// whose answer the cutoff changed against the unlimited decoder, so a fixture that stopped separating K from
// first-valid selection fails.
// `bounded` keeps the shots that matter for the memory-checking tools.
static void correction_limit_cases(int cooperative_threads, bool bounded) {
    LaunchWitnesses total;
    std::uint64_t changed = 0;
    const std::array<std::shared_ptr<const SectorModel>, 3> models{{
        std::make_shared<SectorModel>(rewrite_fixture_input(), SectorDecomposition::Parent, SectorRewriteOptions{}),
        std::make_shared<SectorModel>(fixture(19, false)), std::make_shared<SectorModel>(fixture(5, true))}};
    const auto differs = [&](const std::shared_ptr<const SectorModel>& model, SectorOptions<float> options,
                             std::vector<unsigned>* picked) {
        auto limited = options;
        limited.backend_cap = runtime::CpuSimdBackend::Scalar;
        limited.cuda_twin = true;
        limited.force_lane_width = 1;
        limited.node_lane_mode = SectorNodeLaneMode::Off;
        // The cutoff's effect is read without repair where it can be (the limit's rows and cost selection's
        // every-path repair differ by design); `limited` itself names the repaired shots.
        auto bare = limited, unlimited = limited;
        if (limited.intervisit_repair == SectorIntervisitRepair::Off) bare.repair = SectorRepair::None;
        unlimited.repair = bare.repair;
        unlimited.correction_limit = 0;
        ldpc::SectorDecoder<float> k_cpu(model, limited), k_bare(model, bare), u_cpu(model, unlimited);
        std::uint64_t count = 0;
        int quota[3] = {6, 4, 3};  // bounded runs keep shots the cutoff moved, repaired ones, and a few others
        const int checks = model->detector_count();
        for (unsigned shot = 0; shot < (1U << checks); ++shot) {
            std::vector<std::uint8_t> target(static_cast<std::size_t>(checks), 0U);
            for (int d = 0; d < checks; ++d) target[std::size_t(d)] = std::uint8_t((shot >> d) & 1U);
            const auto a = k_bare.decode(target);
            const auto ra = k_bare.last_result();
            const auto b = u_cpu.decode(target);
            const auto rb = u_cpu.last_result();
            const bool moved = a != b || ra.path != rb.path || ra.cycle != rb.cycle || ra.cost != rb.cost;
            count += moved;
            (void)k_cpu.decode(target);
            const int kind = moved ? 0 : k_cpu.last_result().route == SectorRoute::SectorRepair ? 1
                                       : shot % 9 == 0 ? 2 : -1;
            if (picked && kind >= 0 && quota[kind]-- > 0) {
                unsigned mask = 0;  // run_launch XORs the model's syndrome shift back in
                for (int d = 0; d < checks; ++d)
                    mask |= unsigned(((shot >> d) & 1U) ^ model->syndrome_shift()[std::size_t(d)]) << d;
                picked->push_back(mask);
            }
        }
        return count;
    };
    for (int cell = 0; cell < (bounded ? 6 : 24); ++cell) {
        const auto &model = models[std::size_t(cell) % models.size()];
        SectorOptions<float> options;
        options.interface_rule = cell & 1 ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
        options.repair = cell & 2 ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
        options.paths = 4;
        if (cell & 4) {
            options.passes = 5;
            options.iterations_per_pass = {1, 2, 1, 2, 1};
        } else {
            options.passes = 6;
            options.iterations_per_sector = 3;
        }
        options.axis = cell & 8 ? SectorAxis::Vertical : SectorAxis::Horizontal;
        options.stop_at_first_valid = true;
        options.stop_at_first_valid_path = false;
        options.node_lane_mode = cell & 1 ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
        const int limits[3] = {1, 2, options.paths};
        options.correction_limit = limits[(cell / 3) % 3];
        std::vector<unsigned> picked;
        const auto moved = differs(model, options, bounded ? &picked : nullptr);
        require(options.correction_limit != options.paths || moved == 0,
                "without repair a limit of every path changed an answer of the unlimited decoder");
        changed += moved;
        for (const std::size_t chunk : {std::size_t(4096), std::size_t(7)}) {
            if (bounded && chunk == 4096) continue;
            const auto w = run_launch(model, options, (cell & 4) == 0, cooperative_threads, 33, false,
                                      chunk, picked);
            total.late_paths += w.late_paths;
            total.repairs += w.repairs;
            total.work_spread += w.work_spread;
        }
    }
    {
        // Heterogeneous local storage (no per-path visit records, which the limit refuses).
        SectorOptions<float> options;
        options.paths = 3;
        options.path_message_precisions = {SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Float,
                                           SerialEnsembleMessagePrecision::Int16};
        options.path_message_frac_bits = {2, 0, 6};
        options.path_min_sum_normalizations = {.5f, 1.f, .75f};
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.passes = 6;
        options.iterations_per_sector = 3;
        options.stop_at_first_valid = true;
        options.stop_at_first_valid_path = false;
        options.correction_limit = 2;
        std::vector<unsigned> picked;
        changed += differs(models[0], options, bounded ? &picked : nullptr);
        run_launch(models[0], options, true, cooperative_threads, 33, false, 7, picked);
    }
    {
        // Intervisit repair: a repaired proof converges a path like a BP proof.
        SectorOptions<float> options;
        options.paths = 4;
        options.passes = 5;
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.intervisit_repair = SectorIntervisitRepair::EveryVisit;
        options.stop_at_first_valid = true;
        options.stop_at_first_valid_path = false;
        options.correction_limit = 2;
        std::vector<unsigned> picked;
        changed += differs(models[0], options, bounded ? &picked : nullptr);
        const auto w = run_launch(models[0], options, true, cooperative_threads, 33, false, 7, picked);
        require(w.repairs > 0, "the limit with intervisit repair selected no repaired proof");
        total.repairs += w.repairs;
    }
    require(changed > 0, "the cutoff never changed an answer: the fixtures stopped separating K from first-valid");
    require(total.late_paths > 0 && total.repairs > 0, "the limit selected neither a later path nor a repair");
    std::cout << "correction limit: " << changed << " answers changed by the cutoff, " << total.late_paths
              << " later-path and " << total.repairs << " repaired selections, " << total.work_spread
              << " shots whose work differed between identical calls\n";
}
// arrival_cutoff under correction_limit on CUDA. A launch of more (shot, path) tasks than the device holds
// runs the ordered prefix, which admits in path order: CUDA equals the scalar CPU's tiled route (run_launch), two
// identical prefix calls agree and their undecided shots, repaired every path at once, equal the CPU (a later
// path's repair among them), and at K = 1 a shot some path converged on publishes the stop_at_first_valid_path
// bytes but on the seeded zero syndrome, unless an earlier path's repair (run before the ticket) wins.
// Concurrent launches (one shot and resident batches of the 64 syndromes) race tickets: a shot that took one publishes a
// proved, admitted path or a path repaired after running to its end before K tickets, at most K paths hold an
// admitted convergence (sector_arrival_probe), and a shot that took none, or at K = paths a shot every path
// converged on, publishes the complete-round bytes. The horizontal cells run a short budget (passes 4,
// iterations 2), on which some syndromes prove on no path: the unraced witness. The segmented route (intervisit
// repair) races under the same invariants.
static void arrival_cases(bool bounded) {
    const auto model = std::make_shared<SectorModel>(fixture(19, false));
    const int checks = model->detector_count(), bits = model->input_parent_count();
    const std::size_t syndromes = std::size_t(1) << checks, copies = 4096 / syndromes;
    std::vector<unsigned> masks;
    for (std::size_t copy = 0; copy < copies; ++copy)
        for (unsigned mask = 0; mask < syndromes; ++mask) masks.push_back(mask);
    const auto shifted = [&](unsigned mask) {
        std::vector<std::uint8_t> row(static_cast<std::size_t>(checks), 0U);
        for (int d = 0; d < checks; ++d) row[std::size_t(d)] = std::uint8_t(((mask >> d) & 1U) ^ model->syndrome_shift()[d]);
        return row;
    };
    std::uint64_t raced = 0, unadmitted = 0, unraced = 0, compared = 0, late_repairs = 0,
                  repaired_wins = 0, path_ordered = 0, unavailable_races = 0;
    const auto race_cell = [&](const SectorOptions<float>& o) {
        const int k = o.correction_limit;
        auto complete = o;
        complete.arrival_cutoff = false;
        // The admission is the CPU's path-order rule whatever order the paths finished in.
        auto scalar = o;
        scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
        scalar.cuda_twin = true;
        scalar.force_lane_width = 1;
        scalar.node_lane_mode = SectorNodeLaneMode::Off;
        ldpc::SectorDecoder<float> twin(model, scalar);
        for (const std::size_t target : {std::size_t(1), syndromes}) {
            if (bounded && target == 1) continue;
            gpu::SectorExecution concurrent{0, 4096, true};
            gpu::SectorDecoder race(model, o, concurrent), round(model, complete, concurrent);
            const auto available = std::size_t(race.path_capacity().available);
            // A power-of-two batch divides the exhaustive panel and fits the concurrent entry's resident tasks.
            std::size_t shots = target;
            while (shots > 1 && shots * std::size_t(o.paths) > available) shots /= 2;
            if (available < std::size_t(o.paths) && race.ordered_prefix(1)) {
                ++unavailable_races;
                std::cout << "SKIP(arrival race) one shot needs " << o.paths << " paths, device holds " << available << '\n';
                return;
            }
            require(!race.ordered_prefix(shots), "a launch within the device's path capacity must race its paths");
            for (std::size_t first = 0; first < syndromes; first += shots) {
                std::vector<std::uint8_t> input, out(shots * bits), ref(shots * bits);
                for (std::size_t m = first; m < first + shots; ++m) { const auto row = shifted(unsigned(m)); input.insert(input.end(), row.begin(), row.end()); }
                race.batch_decode_flat(input, shots, out);
                const auto record = gpu::sector_arrival_probe(race, shots);
                round.batch_decode_flat(input, shots, ref);
                for (std::size_t shot = 0; shot < shots; ++shot) {
                    const auto &a = race.results()[shot];
                    const bool same = std::equal(out.begin() + shot * bits, out.begin() + (shot + 1) * bits,
                                                 ref.begin() + shot * bits) && a.route == round.results()[shot].route &&
                                      a.cost == round.results()[shot].cost && a.path == round.results()[shot].path;
                    const auto &want = twin.decode(detail::SyndromeView(input.data() + shot * checks, std::size_t(checks)));
                    const auto &e = twin.last_result();
                    require(std::equal(want.begin(), want.end(), out.begin() + shot * bits) && e.valid == a.valid &&
                                e.route == a.route && e.path == a.path && e.cost == a.cost,
                            "a concurrent arrival launch differs from the CPU's path-order rule");
                    ++path_ordered;
                    std::vector<std::uint8_t> parent(model->parent_count());
                    for (int j = 0; j < model->parent_count(); ++j) parent[j] = out[shot * bits + model->original_index()[j]];
                    require(!a.valid || model->verify_syndrome(parent.data(), input.data() + shot * checks),
                            "an arrival answer fails the original syndrome");
                    int admitted = 0;
                    for (int path = 0; path < o.paths; ++path) {
                        admitted += record.admitted[shot * o.paths + path];
                        unadmitted += record.proved[shot * o.paths + path] && !record.admitted[shot * o.paths + path];
                    }
                    // At K = paths a shot only some paths converged on competes those under arrival, and those
                    // with every repaired path in the complete round.
                    if (k == o.paths && (record.tickets[shot] == 0 || record.tickets[shot] == o.paths))
                        require(same, "arrival at K = paths differs from the complete round");
                    if (record.tickets[shot] > 0) {
                        ++raced;
                        require(admitted <= k, "more than K paths admitted under arrival");
                        // Beside the admitted paths, a path that ran to its end before K tickets competes repaired.
                        const bool repaired = a.valid && a.route == SectorRoute::SectorRepair &&
                                              record.repaired[shot * o.paths + std::size_t(a.path)];
                        repaired_wins += repaired;
                        require(a.valid && (a.route == SectorRoute::ZeroSyndrome || repaired ||
                                            record.admitted[shot * o.paths + std::size_t(a.path)]),
                                "a raced shot published a path that was neither admitted nor repaired before K tickets");
                    } else {
                        ++unraced;
                        require(same, "a shot no path converged on differs from the complete round");
                    }
                }
            }
        }
    };
    for (int cell = 0; cell < (bounded ? 3 : 4); ++cell) {
        SectorOptions<float> o;
        o.paths = 8;
        o.passes = cell & 2 ? 6 : 4;
        o.iterations_per_sector = cell & 2 ? 3 : 2;
        o.interface_rule = cell & 1 ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
        if (cell & 1) o.exact_math = SectorExactMath::Lane;
        o.axis = cell & 2 ? SectorAxis::Vertical : SectorAxis::Horizontal;
        o.stop_at_first_valid = true;
        o.stop_at_first_valid_path = false;
        o.arrival_cutoff = true;
        for (const int k : {1, 2, o.paths}) {
            o.correction_limit = k;
            gpu::SectorExecution prefix{0, 4096, true};
            {
                gpu::SectorDecoder owner(model, o, prefix);
                const auto capacity = std::min(prefix.chunk_shots, std::size_t(owner.path_capacity().available));
                const auto resident_shots = capacity / std::size_t(o.paths);
                require(owner.ordered_prefix(4096) && !owner.ordered_prefix(resident_shots) &&
                            owner.ordered_prefix(resident_shots + 1),
                        "arrival under a limit takes the ordered prefix only on a launch the device cannot hold");
            }
            run_launch(model, o, true, 32, 0, false, 4096, masks);
            compared += masks.size();
            {
                // The ordered prefix repairs every path of an undecided shot (no path converged) at once, each from
                // its own state into its own lift frame: two identical calls publish the same bytes and metadata,
                // and every undecided shot publishes the scalar CPU's answer.
                auto scalar = o;
                scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
                scalar.cuda_twin = true;
                scalar.force_lane_width = 1;
                scalar.node_lane_mode = SectorNodeLaneMode::Off;
                ldpc::SectorDecoder<float> cpu(model, scalar);
                gpu::SectorDecoder owner(model, o, prefix);
                std::vector<std::uint8_t> input, first(masks.size() * bits), second(first.size());
                for (unsigned mask : masks) { const auto row = shifted(mask); input.insert(input.end(), row.begin(), row.end()); }
                owner.batch_decode_flat(input, masks.size(), first);
                const auto record = gpu::sector_arrival_probe(owner, masks.size());
                const auto results = owner.results();
                owner.batch_decode_flat(input, masks.size(), second);
                require(first == second, "two identical ordered-prefix arrival calls differ");
                for (std::size_t shot = 0; shot < masks.size(); ++shot) {
                    const auto &x = results[shot], &y = owner.results()[shot];
                    require(x.valid == y.valid && x.route == y.route && x.cost == y.cost && x.path == y.path &&
                                x.checkpoint == y.checkpoint && x.repairs == y.repairs,
                            "two identical ordered-prefix arrival calls differ in metadata");
                    if (record.tickets[shot]) continue;
                    const auto &expected = cpu.decode(detail::SyndromeView(input.data() + shot * checks, std::size_t(checks)));
                    const auto &e = cpu.last_result();
                    require(std::equal(expected.begin(), expected.end(), first.begin() + shot * bits) &&
                                e.valid == x.valid && e.route == x.route && e.cost == x.cost && e.path == x.path,
                            "an undecided ordered-prefix arrival shot differs from the CPU");
                    late_repairs += x.route == SectorRoute::SectorRepair && x.path > 0;
                }
            }
            if (k == 1 && !bounded) {
                // K = 1 in path order is the first-valid-path rule on a shot some path converged on, except on
                // the seeded zero syndrome; a shot none converged on repairs each path, where first-valid
                // selection repairs from the rows.
                auto first = o;
                first.arrival_cutoff = false;
                first.correction_limit = 0;
                first.stop_at_first_valid_path = true;
                gpu::SectorDecoder a(model, o, prefix), b(model, first, prefix);
                std::vector<std::uint8_t> input, out_a(masks.size() * bits), out_b(out_a.size());
                for (unsigned mask : masks) { const auto row = shifted(mask); input.insert(input.end(), row.begin(), row.end()); }
                a.batch_decode_flat(input, masks.size(), out_a);
                const auto record = gpu::sector_arrival_probe(a, masks.size());
                b.batch_decode_flat(input, masks.size(), out_b);
                for (std::size_t shot = 0; shot < masks.size(); ++shot) {
                    if (masks[shot] == 0 || record.tickets[shot] == 0) continue;
                    const auto &x = a.results()[shot], &y = b.results()[shot];
                    // An earlier path's repair, run before the ticket, may beat the first proof.
                    if (x.route == SectorRoute::SectorRepair) {
                        repaired_wins += 1;
                        continue;
                    }
                    require(std::equal(out_a.begin() + shot * bits, out_a.begin() + (shot + 1) * bits, out_b.begin() + shot * bits) &&
                                x.valid == y.valid && x.route == y.route && x.cost == y.cost && x.path == y.path &&
                                x.checkpoint == y.checkpoint,
                            "arrival at K = 1 in path order differs from stop_at_first_valid_path");
                }
            }
            race_cell(o);
        }
    }
    // The segmented route (intervisit repair) races its tickets in real time too.
    const std::uint64_t unsegmented_raced = raced;
    {
        SectorOptions<float> o;
        o.paths = 8;
        o.passes = 6;
        o.iterations_per_sector = 3;
        o.interface_rule = SectorInterfaceRule::MinSum;
        o.stop_at_first_valid = true;
        o.stop_at_first_valid_path = false;
        o.arrival_cutoff = true;
        o.correction_limit = 2;
        o.intervisit_repair = SectorIntervisitRepair::EveryVisit;
        race_cell(o);
    }
    std::cout << "CUDA arrival: " << compared << " path-order shots against the CPU, " << raced << " raced and "
              << unraced << " unraced concurrent shots, " << unadmitted << " proved paths left unadmitted, "
              << late_repairs
              << " undecided prefix shots selecting a later path's repair, " << repaired_wins
              << " decided shots won by a path repaired before K tickets, " << path_ordered
              << " concurrent shots equal to the CPU's path-order rule\n";
    if (unavailable_races && !raced) return;
    require(raced > 0 && unraced > 0 && (bounded || unadmitted > 0) && late_repairs > 0 && repaired_wins > 0 &&
                path_ordered > 0 && raced > unsegmented_raced,
            "arrival fixtures missed raced or unraced shots, a proved path left out of the admission, a raced "
            "segmented shot, an undecided prefix shot selecting a later "
            "path's repair, a decided shot won by a path repaired before K tickets, or a concurrent shot compared "
            "with the CPU's path-order rule");
}
// Unresolved shots under proof = logical_sector (without repair, and with per-path LSD repair where
// Plan::priced is set so finalise runs with shot_priced && !chosen_valid) must publish cost 0, as on the CPU,
// even when the canonical path's best-effort thresholds hold flipped parents with positive prior cost.
template <typename Real>
static void logical_sector_unresolved_cases(std::size_t chunk) {
    std::uint64_t unresolved = 0, priced_unresolved = 0;
    const std::array<std::array<int, 3>, 12> parents{{
        {{0, 1, 4}}, {{1, 2, 5}}, {{2, 3, 6}}, {{0, 3, 7}},
        {{0, 1, 5}}, {{1, 2, 6}}, {{2, 3, 7}}, {{0, 3, 4}},
        {{4, 5, -1}}, {{5, 6, -1}}, {{6, 7, -1}}, {{4, 7, -1}},
    }};
    for (int logical_sector = 0; logical_sector < 2; ++logical_sector) {
        SectorModelInput input;
        input.detector_count = 8;
        input.observable_count = 1;
        for (int d = 0; d < 8; ++d)
            input.detector_sector.push_back(std::uint8_t((d < 4) == (logical_sector == 0) ? 0 : 1));
        input.parent_det_ptr = input.parent_obs_ptr = {0};
        for (std::size_t j = 0; j < parents.size(); ++j) {
            // Every parent touches an even number of logical-sector detectors {0, 1, 2, 3}, so every odd-weight
            // syndrome on {0, 1, 2, 3} lies outside the proof sector's column space and stays unresolved even
            // with repair. Parent 8 ({4, 5}) lies outside the proof sector and flips on syndrome bits 4 and 5
            // with positive prior cost, so pricing an unresolved row would publish a nonzero cost.
            input.probabilities.push_back(j == 8 ? 0.25 : 0.05);
            for (const int d : parents[j])
                if (d >= 0) input.parent_det_ind.push_back(d);
            if (j == 0 || j == 4) input.parent_obs_ind.push_back(0);
            input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
            input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
        }
        const auto model = std::make_shared<SectorModel>(std::move(input));
        require(SectorPassPlan::algebraic_support(*model).inferred() == logical_sector,
                "unresolved logical-sector fixture does not factor through its sector");
        constexpr int checks = 8, logs = 1;
        // Every 8-bit syndrome whose logical-sector slice (bits 0-3) has odd weight (128 unique shots).
        // Duplicated at chunk >= 64 (256 shots in one chunk) so finalise runs both its 32-thread and 256-thread
        // CTA widths across logical-sector and logical-sector-small.
        constexpr std::size_t unique = 128U;
        const std::size_t copies = chunk >= 64U ? 2U : 1U, shots = copies * unique;
        std::vector<std::uint8_t> syndromes;
        syndromes.reserve(shots * std::size_t(checks));
        for (std::size_t copy = 0; copy < copies; ++copy)
            for (unsigned mask = 0; mask < 256U; ++mask) {
                const unsigned low = mask & 15U;
                if (((low ^ (low >> 1) ^ (low >> 2) ^ (low >> 3)) & 1U) == 0U) continue;
                for (int d = 0; d < checks; ++d)
                    syndromes.push_back(std::uint8_t((mask >> d) & 1U));
            }
        std::vector<std::uint8_t> logical(shots * std::size_t(logs));
        for (const auto repair : {SectorRepair::None, SectorRepair::SectorLsd}) {
            SectorOptions<Real> options;
            options.paths = 2;
            options.passes = 3;
            options.iterations_per_pass = {1, 1, 1};
            options.interface_rule = SectorInterfaceRule::MinSum;
            options.repair = repair;
            options.stop_at_first_valid_path = false;
            options.proof = SectorProof::LogicalSector;
            auto scalar = options;
            scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
            scalar.cuda_twin = true;
            scalar.force_lane_width = 1;
            ldpc::SectorDecoder<Real> cpu(model, scalar);
            std::vector<std::vector<std::uint8_t>> want;
            std::vector<typename ldpc::SectorDecoder<Real>::ShotResult> records;
            want.reserve(unique);
            records.reserve(unique);
            for (std::size_t shot = 0; shot < unique; ++shot) {
                want.push_back(cpu.decode_logical(
                    detail::SyndromeView(syndromes.data() + shot * std::size_t(checks), std::size_t(checks))));
                records.push_back(cpu.last_result());
                require(!records.back().valid && records.back().route == SectorRoute::Unresolved &&
                            records.back().cost == 0.0,
                        "unresolved logical-sector fixture did not stay unresolved with zero cost on CPU");
            }
            gpu::SectorExecution execution{0, chunk >= 64U ? shots : chunk, true};
            gpu::SectorDecoderT<Real> gpu(model, options, execution);
            gpu.batch_decode_flat(syndromes, shots, logical, true);
            for (std::size_t shot = 0; shot < shots; ++shot) {
                const std::size_t base = shot % unique;
                const auto &e = records[base];
                const auto &a = gpu.results()[shot];
                if (!std::equal(want[base].begin(), want[base].end(), logical.data() + shot * std::size_t(logs)) ||
                    e.valid != a.valid || e.route != a.route || e.cost != a.cost || e.path != a.path ||
                    e.cycle != a.checkpoint) {
                    std::cerr << "unresolved logical_sector=" << logical_sector << " repair=" << int(repair)
                              << " shot=" << shot << " CPU route/path/cycle/cost=" << int(e.route) << '/'
                              << e.path << '/' << e.cycle << '/' << e.cost << " GPU=" << int(a.route) << '/'
                              << a.path << '/' << a.checkpoint << '/' << a.cost << '\n';
                    throw std::runtime_error("CPU/GPU unresolved logical-sector payload mismatch");
                }
                ++unresolved;
                priced_unresolved += repair != SectorRepair::None;
            }
        }
    }
    require(unresolved > 0 && priced_unresolved > 0,
            "unresolved logical-sector case exercised no unresolved priced shots");
}
// proof = logical_sector against the CPU scalar decoder, beside proof = syndrome: the logical payload and the
// proof record (route, valid, cost, path, checkpoint) of every syndrome of two models whose observables factor
// through sector 0 and through sector 1, per-path, row and every-visit repair, float and integer local storage,
// f32 and f64. A tier-2 cost is a double sum in ascending group order.
// `chunk`: the shots a launch; at 8 every repair launch holds fewer problems than multiprocessors, so its
// preparations, lift and price run a whole CTA a problem.
template <typename Real>
static void logical_sector_cases(bool bounded, std::size_t chunk = 64) {
    std::uint64_t compared = 0, sector_only = 0, sector_repaired = 0, prefixed = 0, refused = 0, counted = 0, spared = 0;
    for (int logical_sector = 0; logical_sector < 2; ++logical_sector) {
        std::mt19937 random(0x5ec7U + unsigned(logical_sector));
        SectorModelInput input;
        input.detector_count = 8;
        input.observable_count = 2;
        for (int d = 0; d < 8; ++d) input.detector_sector.push_back(std::uint8_t((d < 4) == (logical_sector == 0) ? 0 : 1));
        input.parent_det_ptr = input.parent_obs_ptr = {0};
        for (int j = 0; j < 40; ++j) {
            // Bits 0-3 are the logical sector's detectors; the observables read them alone.
            const auto x = unsigned(random() % 6U);
            const unsigned mask = (x == 5 ? 0U : (x | 8U)) | (unsigned(random() & 15U) << 4);
            input.probabilities.push_back(.01 + double(random() % 40) / 400.0);
            for (int d = 0; d < 8; ++d) if (mask & (1U << d)) input.parent_det_ind.push_back(d);
            if ((mask & 15U) && (mask & 3U) != 1U) input.parent_obs_ind.push_back(0);
            if ((mask & 15U) && (mask & 6U) == 6U) input.parent_obs_ind.push_back(1);
            input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
            input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
        }
        const auto model = std::make_shared<SectorModel>(std::move(input));
        require(SectorPassPlan::algebraic_support(*model).inferred() == logical_sector,
                "logical-sector fixture does not factor through its sector");
        const int checks = model->detector_count(), logs = model->observable_count();
        // The bounded panel: the static, rows and segmented cells and the history's every-visit cell.
        for (const int cell : bounded ? std::vector<int>{0, 2, 3, 8} : std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8}) {
            SectorOptions<Real> options;
            options.paths = 4;
            options.passes = 5;
            options.iterations_per_sector = 6;
            // Exact on the f32 lane route only: CUDA double transcendentals may move a trajectory.
            options.interface_rule = SectorInterfaceRule::MinSum;
            if constexpr (std::is_same_v<Real, float>)
                if (cell % 2) {
                    options.interface_rule = SectorInterfaceRule::Exact;
                    options.exact_math = SectorExactMath::Lane;
                }
            options.repair = cell % 3 == 2 ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
            // Cells: cost selection with every path repaired; first-valid paths (rows); K = 1 (rows); every-visit
            // repair (segmented); int16 local storage; the rows; cost selection; cost selection and every-visit
            // repair under llr_history = round_minimum.
            if (cell == 1 || cell == 2 || cell == 5) {
                options.stop_at_first_valid = true;
                options.stop_at_first_valid_path = cell != 2;
                options.correction_limit = cell == 2;
            } else options.stop_at_first_valid_path = false;
            if (cell == 3 || cell == 8) options.intervisit_repair = SectorIntervisitRepair::EveryVisit;
            if (cell >= 7) options.llr_history = LlrHistoryMode::RoundMinimum;
            if (cell == 4) {
                options.message_precision = SerialEnsembleMessagePrecision::Int16;
                float64_float_store(options);
            }
            for (const auto proof : {SectorProof::Syndrome, SectorProof::LogicalSector}) {
                options.proof = proof;
                auto scalar = options;
                scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
                scalar.cuda_twin = true;
                scalar.force_lane_width = 1;
                ldpc::SectorDecoder<Real> cpu(model, scalar);
                // Every syndrome, sixteen times on the first-valid cell: more (shot, path) tasks than the device
                // holds at once, so that launch runs the ordered prefix.
                const std::size_t copies = cell == 5 ? 16 : 1, shots = copies << checks;
                std::vector<std::uint8_t> syndromes(shots * std::size_t(checks)), logical(shots * std::size_t(logs));
                for (std::size_t shot = 0; shot < shots; ++shot)
                    for (int d = 0; d < checks; ++d)
                        syndromes[shot * checks + d] = std::uint8_t((shot >> d) & 1U);
                std::vector<std::vector<std::uint8_t>> want;
                std::vector<typename ldpc::SectorDecoder<Real>::ShotResult> records;
                // The cost-selection cells on the shared interface also compare the solve counts: under
                // proof = logical_sector the CPU leaves a terminal repair unsolved where the seed or a lower path
                // holds a whole-syndrome candidate, and the CUDA owner every one of a shot that ends with one.
                const bool counts = cell == 0 || cell == 6 || cell == 7;
                std::vector<std::uint64_t> solves;
                for (std::size_t shot = 0; shot < (std::size_t(1) << checks); ++shot) {
                    want.push_back(cpu.decode_logical(detail::SyndromeView(syndromes.data() + shot * checks, std::size_t(checks))));
                    records.push_back(cpu.last_result());
                    solves.push_back(cpu.counters().sector_repairs);
                }
                {
                    gpu::SectorExecution execution{0, cell == 5 ? shots : chunk, true};
                    gpu::SectorDecoderT<Real> gpu(model, options, execution);
                    gpu.batch_decode_flat(syndromes, shots, logical, true);
                    prefixed += gpu.ordered_prefix(execution.chunk_shots);
                    for (std::size_t shot = 0; shot < shots; ++shot) {
                        const std::size_t base = shot % (std::size_t(1) << checks);
                        const auto &e = records[base];
                        const auto &a = gpu.results()[shot];
                        if (!std::equal(want[base].begin(), want[base].end(), logical.begin() + shot * logs) ||
                            e.valid != a.valid || e.route != a.route || e.cost != a.cost || e.path != a.path ||
                            e.cycle != a.checkpoint) {
                            std::cerr << "proof=" << int(proof) << " sector=" << logical_sector << " cell=" << cell
                                      << " shot=" << shot << " CPU route/path/cycle/cost=" << int(e.route) << '/'
                                      << e.path << '/' << e.cycle << '/' << e.cost << " GPU=" << int(a.route) << '/'
                                      << a.path << '/' << a.checkpoint << '/' << a.cost << '\n';
                            throw std::runtime_error("CPU/GPU logical-sector payload mismatch");
                        }
                        require(proof == SectorProof::LogicalSector || !a.sector_only,
                                "a syndrome proof published a logical-sector candidate");
                        const bool outranked = proof == SectorProof::LogicalSector && a.valid && !a.sector_only;
                        spared += counts && outranked && solves[base] > 0;
                        if (counts && std::uint64_t(a.repairs) != (outranked ? 0 : solves[base])) {
                            std::cerr << "proof=" << int(proof) << " sector=" << logical_sector << " cell=" << cell
                                      << " shot=" << shot << " CPU solves=" << solves[base] << " GPU=" << a.repairs << '\n';
                            throw std::runtime_error("CPU/GPU logical-sector solve count mismatch");
                        }
                        counted += counts && a.repairs > 0;
                        sector_only += a.sector_only;
                        sector_repaired += a.sector_only && a.route == SectorRoute::SectorRepair;
                        ++compared;
                    }
                    if (proof == SectorProof::LogicalSector) {
                        std::vector<std::uint8_t> physical(std::size_t(model->input_parent_count()));
                        try {
                            gpu.batch_decode_flat(std::span<const std::uint8_t>(syndromes.data(), std::size_t(checks)), 1, physical);
                        } catch (const std::invalid_argument &error) {
                            refused += std::string_view(error.what()).find("publishes logical calls only") != std::string_view::npos;
                        }
                    }
                }
            }
        }
    }
    require(sector_only > 0 && sector_repaired > 0, "no logical-sector proof or logical-sector repair was published");
    require(counted > 0 && spared > 0, "the logical-sector cells compared no solve count or spared no solve");
    require(bounded || prefixed > 0, "the logical-sector cells did not run the ordered prefix");
    require(refused > 0, "a logical-sector owner accepted a physical call");
    logical_sector_unresolved_cases<Real>(chunk);
    std::cout << "logical sector: " << compared << " shots compared, " << sector_only << " logical-sector proofs ("
              << sector_repaired << " repaired)\n";
}
// The option controls telemetry only. Reuse the literal visit oracle and its
// frozen late-path/repair targets, without reproducing any numerical helpers.
template <typename Real>
static void statistics_cases(bool bounded) {
    const auto models = sector_multipass_reference::models();
    std::uint64_t compared = 0, repairs = 0, h_work = 0, v_work = 0;
    int cells = 0;
    for (int cell = 0; cell < 6; ++cell) {
        if (bounded && cell != 2 && cell != 3) continue;
        const bool mixed = cell == 2 || cell == 3;
        const std::size_t index = cell == 3 ? 2 : 0;
        const auto& model = models[index];
        if (cell == 3)
            require(!model->any_negative_llr(), "statistics lost its prior-only reset witness");
        const auto repair = cell == 2 ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
        auto options = mixed ? mixed_storage_options<Real>(*model, repair, cell == 2, cell == 3)
                             : SectorOptions<Real>{};
        if (!mixed) {
            options.paths = 3;
            options.passes = 3;
            options.iterations_per_sector = 2;
            options.direction = SectorDirection::XFirst;
            options.interface_rule = SectorInterfaceRule::MinSum;
            options.repair = SectorRepair::None;
            options.stop_at_first_valid_path = false;
            options.axis = cell == 1 || cell == 4 ? SectorAxis::Vertical : SectorAxis::Horizontal;
            options.message_precision = cell == 1 ? SerialEnsembleMessagePrecision::Int16
                : cell == 5 ? SerialEnsembleMessagePrecision::Int8 : SerialEnsembleMessagePrecision::Float;
            if (cell == 1 || cell == 5)
                options.message_frac_bits = cell == 1 ? 6 : 2;
        }
        float64_float_store(options);
        options.node_lane_mode = SectorNodeLaneMode::Force;
        auto scalar = options;
        scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
        scalar.cuda_twin = true;
        scalar.force_lane_width = 1;
        scalar.node_lane_mode = SectorNodeLaneMode::Off;
        ldpc::SectorDecoder<Real> cpu(model, scalar);
        gpu::SectorExecution execution;
        require(!execution.collect_statistics, "sector statistics must default off");
        execution.chunk_shots = 4;
        execution.use_cuda_graph = cell != 5;
        execution.stream_chunks = mixed;
        execution.cooperative_threads = cell == 3 ? 128 : 32;
        gpu::SectorDecoderT<Real> off(model, options, execution);
        execution.collect_statistics = true;
        gpu::SectorDecoderT<Real> on(model, options, execution);
        require(!off.execution().collect_statistics && on.execution().collect_statistics,
                "sector statistics configuration readback changed");
        // The literal oracle lowers paths to separate one-path recurrences;
        // give it each generated order.
        auto literal_options = scalar;
        if (literal_options.explicit_orders.empty())
            literal_options.explicit_orders = prepare_sector_orders(*model, scalar);
        for (int path = 0; path < options.paths; ++path)
            for (int sector = 0; sector < 2; ++sector)
                require(cpu.path_order(path, sector) == off.path_order(path, sector) &&
                            cpu.path_order(path, sector) == on.path_order(path, sector),
                        "statistics CPU/GPU inference orders differ");
        const auto checks = std::size_t(model->detector_count());
        const auto bits = std::size_t(model->input_parent_count());
        const auto logs = std::size_t(model->observable_count());
        const auto family = repair == SectorRepair::SectorOsd ? 1U : 0U;
        const std::array<unsigned, 6> masks{0U, mixed_late_path_masks[index][family],
            mixed_late_repair_masks[index][family], 124U, 161U, 198U};
        const gpu::SectorVerticalWork zero{};
        const auto no_work = [&](const gpu::SectorResult& result) {
            return result.node_wave_tiles == 0 && result.node_wave_rows == 0 &&
                std::memcmp(&result.vertical, &zero, sizeof(zero)) == 0;
        };
        std::size_t captures = 0;
        // B1 capture, storage growth, full+tail reversed replay, empty, B1 prior.
        for (int pass = 0; pass < 5; ++pass) {
            const std::size_t shots = pass == 3 ? 0 : pass == 1 || pass == 2 ? masks.size() : 1;
            std::vector<std::uint8_t> targets(shots * checks), physical(shots * bits),
                reference(shots * bits), logical(shots * logs), logical_reference(shots * logs);
            for (std::size_t shot = 0; shot < shots; ++shot)
                for (std::size_t d = 0; d < checks; ++d)
                    targets[shot * checks + d] = model->syndrome_shift()[d] ^
                        std::uint8_t((masks[pass == 2 ? shots - 1 - shot : shot] >> d) & 1U);
            off.decode_batch(targets, shots, physical);
            on.decode_batch(targets, shots, reference);
            const auto off_results = off.results(), on_results = on.results();
            off.decode_batch(targets, shots, logical, true);
            on.decode_batch(targets, shots, logical_reference, true);
            require(physical == reference && logical == logical_reference &&
                        off_results.size() == shots && on_results.size() == shots &&
                        off.results().size() == shots && on.results().size() == shots,
                    "statistics changed physical/logical payload or result shape");
            for (std::size_t shot = 0; shot < shots; ++shot) {
                const auto target = std::span<const std::uint8_t>(targets).subspan(shot * checks, checks);
                const auto literal = sector_multipass_reference::run_paths(*model, literal_options, target);
                // the device's own oracle: the reference's cuda_rule rounds as the device does
                const auto device = sector_multipass_reference::run_paths(*model, literal_options, target, {}, true);
                const auto& expected = cpu.decode(target);
                const auto& meta = cpu.last_result();
                const auto& actual = off_results[shot];
                const bool oracle_equal = expected == literal.bits && meta.valid == literal.valid &&
                            meta.route == literal.route && meta.cost == literal.cost &&
                            meta.path == literal.path && meta.cycle == literal.checkpoint &&
                            cpu.counters().sector_repairs == std::uint64_t(literal.repairs) &&
                            std::equal(device.bits.begin(), device.bits.end(), physical.begin() + shot * bits) &&
                            std::equal(device.logical.begin(), device.logical.end(), logical.begin() + shot * logs) &&
                            actual.valid == device.valid && actual.route == device.route &&
                            actual.cost == device.cost && actual.path == device.path &&
                            actual.checkpoint == device.checkpoint && actual.repairs == device.repairs;
                if (!oracle_equal) {
                    std::cerr << "statistics mismatch T=" << (std::is_same_v<Real, float> ? "f32" : "f64")
                              << " cell/pass/shot=" << cell << '/' << pass << '/' << shot
                              << " scalar/literal bits=" << (expected == literal.bits)
                              << " GPU/device bits=" << std::equal(device.bits.begin(), device.bits.end(), physical.begin() + shot * bits)
                              << " GPU/device logical=" << std::equal(device.logical.begin(), device.logical.end(), logical.begin() + shot * logs)
                              << " valid scalar/literal/GPU=" << meta.valid << '/' << literal.valid << '/' << actual.valid
                              << " route=" << int(meta.route) << '/' << int(literal.route) << '/' << int(actual.route)
                              << " path=" << meta.path << '/' << literal.path << '/' << actual.path
                              << " checkpoint=" << meta.cycle << '/' << literal.checkpoint << '/' << actual.checkpoint
                              << " repairs=" << cpu.counters().sector_repairs << '/' << literal.repairs << '/' << actual.repairs
                              << " cost=" << std::hexfloat << meta.cost << '/' << literal.cost << '/' << actual.cost
                              << std::defaultfloat << '\n';
                    throw std::runtime_error("statistics payload or essential metadata differs from the CPU oracles");
                }
                require(no_work(actual) && no_work(off.results()[shot]),
                        "disabled statistics published work telemetry");
                for (auto result : {on_results[shot], on.results()[shot], off.results()[shot]}) {
                    result.vertical = {};
                    result.node_wave_tiles = result.node_wave_rows = 0;
                    require(same_result(actual, result), "statistics changed essential metadata");
                }
                h_work += on_results[shot].node_wave_tiles;
                v_work += on_results[shot].vertical.build_edges;
                repairs += std::uint64_t(actual.repairs);
                if (pass == 4 && !model->any_negative_llr())
                    require(no_work(on_results[shot]) && no_work(on.results()[shot]),
                            "prior-only reuse leaked previous work telemetry");
                ++compared;
            }
            if (pass == 1) captures = on.graph_captures();
            if (pass == 2 && execution.use_cuda_graph)
                require(on.graph_captures() == captures && on.graph_launches() > 0 &&
                            off.graph_captures() == on.graph_captures(),
                        "statistics replay recaptured a warmed graph shape");
        }
        if (cell == 2) require(off.ordered_prefix(4), "statistics missed ordered-prefix execution");
        if (cell == 3) require(!off.ordered_prefix(4), "statistics missed independent paths");
        if (!execution.use_cuda_graph)
            require(!off.graph_captures() && !on.graph_captures() &&
                        !off.graph_launches() && !on.graph_launches(),
                    "statistics unexpectedly captured an ordinary launch");
        ++cells;
    }
    require(h_work && v_work && repairs, "statistics panel missed H/V work or repairs");
    require(cells == (bounded ? 2 : 6) && compared == std::uint64_t(cells * 14),
            "statistics selector case accounting changed");
    std::cout << "CUDA sector statistics " << (std::is_same_v<Real, float> ? "f32" : "f64")
              << ": cells=" << cells << " rows=" << compared << " H tiles=" << h_work
              << " V build edges=" << v_work << " repairs=" << repairs << '\n';
}

template <typename Real>
static void borrowed_cases(std::shared_ptr<const SectorModel> model,
        SectorOptions<Real> options, std::span<const unsigned> masks, bool grow = false) {
    auto scalar = options;
    scalar.node_lane_mode = SectorNodeLaneMode::Off;
    scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
    scalar.cuda_twin = true;
    scalar.force_lane_width = 1;
    ldpc::SectorDecoder<Real> cpu(model, scalar);
    gpu::SectorExecution execution;
    execution.chunk_shots = grow ? 5 : 4;
    execution.cooperative_threads = 64;
    execution.collect_statistics = false;
    gpu::SectorDecoderT<Real> decoder(model, options, execution);
    const auto checks = std::size_t(model->detector_count());
    const auto bits = std::size_t(model->input_parent_count()), logs = std::size_t(model->observable_count());
    gpu::Stream stream;
    gpu::Buffer<std::uint8_t> input, output;
    gpu::Buffer<gpu::SectorResult> records;
    const std::size_t capacity = grow ? 5 : 4;
    input.reserve(capacity * checks); output.reserve(capacity * std::max(bits, logs) + 2); records.reserve(capacity + 2);
    std::size_t retained = 0, generation = 0;
    const std::array<std::size_t, 4> sizes = grow ? std::array<std::size_t, 4>{1, 5, 2, 5}
                                                  : std::array<std::size_t, 4>{4, 2, 4, 0};
    for (int pass = 0; pass < (grow ? 4 : 3); ++pass) {
        const std::size_t shots = sizes[pass];
        std::vector<std::uint8_t> target(shots * checks);
        for (std::size_t shot = 0; shot < shots; ++shot)
            for (std::size_t d = 0; d < checks; ++d)
                target[shot * checks + d] = std::uint8_t((masks[pass == 2 ? shots - 1 - shot : shot] >> d) & 1U) ^
                    model->syndrome_shift()[d];
        input.upload(target.data(), target.size(), stream);
        for (bool logical : {false, true}) {
            const auto width = logical ? logs : bits;
            std::vector<std::uint8_t> actual(shots * width + 2);
            std::vector<gpu::SectorResult> metadata(shots + 2);
            gpu::check(cudaMemsetAsync(output.data(), 0xa5, actual.size(), stream), "poison hard output");
            gpu::check(cudaMemsetAsync(records.data(), 0xa5, metadata.size() * sizeof(metadata[0]), stream),
                       "poison hard records");
            {
                gpu::AllocationAudit audit;
                decoder.decode_device(input.data(), output.data() + 1, records.data() + 1,
                                      shots, static_cast<cudaStream_t>(stream), logical);
                if (pass >= (grow ? 2 : 1)) require(audit.attempts == 0, "warm hard borrowed call allocated");
            }
            output.download(actual.data(), actual.size(), stream);
            records.download(metadata.data(), metadata.size(), stream);
            int error = -1;
            gpu::check(cudaMemcpyAsync(&error, decoder.device_error(), sizeof(error), cudaMemcpyDeviceToHost, stream),
                       "hard borrowed error flag");
            stream.synchronize();
            const auto poison = [](const gpu::SectorResult& record) {
                const auto* bytes = reinterpret_cast<const unsigned char*>(&record);
                return std::all_of(bytes, bytes + sizeof(record), [](auto b) { return b == 0xa5; });
            };
            require(error == 0 && actual.front() == 0xa5 && actual.back() == 0xa5 &&
                        poison(metadata.front()) && poison(metadata.back()), "hard borrowed bounds/error");
            for (std::size_t shot = 0; shot < shots; ++shot) {
                const auto row = std::span<const std::uint8_t>(target).subspan(shot * checks, checks);
                const auto expected = logical ? cpu.decode_logical(row) : cpu.decode(row);
                const auto& e = cpu.last_result(); const auto& a = metadata[shot + 1];
                require(std::equal(expected.begin(), expected.end(), actual.begin() + 1 + shot * width) &&
                            a.valid == e.valid && a.route == e.route && a.cost == e.cost &&
                            a.path == e.path && a.checkpoint == e.cycle &&
                            std::uint64_t(a.repairs) == cpu.counters().sector_repairs &&
                            a.node_wave_tiles == 0 && a.node_wave_rows == 0 &&
                            a.vertical.tiles == 0 && a.vertical.columns == 0 &&
                            a.vertical.build_edges == 0 && a.vertical.rescanned_rows == 0 &&
                            a.vertical.rescanned_edges == 0 && a.vertical.avoided_rescan_edges == 0,
                        "borrowed payload/proof/default-off work differs from CPU");
            }
        }
        if (!pass || (grow && pass == 1)) {
            if (pass) require(decoder.workspace_generation() > generation, "borrowed growth did not advance generation");
            retained = decoder.device_owned_bytes(); generation = decoder.workspace_generation();
        } else require(retained == decoder.device_owned_bytes() && generation == decoder.workspace_generation(),
                     "borrowed tail/replay changed owner storage");
    }
    std::cout << "borrowed " << (std::is_same_v<Real, float> ? "f32" : "f64")
              << (grow ? ": 26" : ": 20") << " physical/logical rows, canaries and default-off work\n";
}

// Reuse the native CPU gate's literal shared-bit and neutral-auxiliary witnesses.
// Intervisit inference is compared independently of GPU scheduling.
static std::shared_ptr<const SectorModel> intervisit_model(bool rewritten = false, bool impossible = false) {
    SectorModelInput in;
    in.detector_count = rewritten ? 4 : impossible ? 3 : 2;
    in.observable_count = 2;
    in.detector_sector = rewritten ? std::vector<std::uint8_t>{0, 0, 0, 1}
        : impossible ? std::vector<std::uint8_t>{0, 1, 0} : std::vector<std::uint8_t>{0, 1};
    in.probabilities = rewritten ? std::vector<double>{.25, .25, .25, .25, .1}
                                : std::vector<double>{.25, .25, .1};
    in.parent_det_ptr = rewritten ? std::vector<int>{0, 3, 7, 10, 13, 14} : std::vector<int>{0, 1, 3, 4};
    in.parent_det_ind = rewritten ? std::vector<int>{0,1,2, 0,1,2,3, 0,1,2, 0,1,2, 3}
                                 : std::vector<int>{0, 0,1, 1};
    in.parent_obs_ptr = rewritten ? std::vector<int>{0, 0, 1, 1, 1, 2} : std::vector<int>{0, 0, 1, 2};
    in.parent_obs_ind = {0, 1};
    SectorRewriteOptions rewrite;
    rewrite.max_bicliques = rewritten ? 1 : 0;
    return std::make_shared<const SectorModel>(in, SectorDecomposition::Parent, rewrite);
}
template <typename Real>
static SectorOptions<Real> intervisit_options() {
    SectorOptions<Real> o;
    o.interface_rule = SectorInterfaceRule::MinSum;
    o.direction = SectorDirection::XFirst;
    o.repair = SectorRepair::SectorLsd;
    o.intervisit_repair = SectorIntervisitRepair::EveryVisit;
    o.passes = 3; o.iterations_per_sector = 2; o.local_check_interval = 0;
    o.stop_at_first_valid = o.stop_at_first_valid_path = false;
    o.node_lane_mode = SectorNodeLaneMode::Off;
    return o;
}
template <typename Real>
static void intervisit_literal_case(int cell) {
    const auto model = intervisit_model(cell == 4);
    auto o = intervisit_options<Real>();
    if (cell == 1 || cell == 3) o.repair = SectorRepair::SectorOsd;
    if (cell == 2 || cell == 3) {
        o.message_precision = cell == 2 ? SerialEnsembleMessagePrecision::Int8 : SerialEnsembleMessagePrecision::Int16;
        o.message_frac_bits = cell == 2 ? 2 : 6;
        o.passes = 4; o.iterations_per_sector = 2; o.warm = true;
        o.explicit_axes = {SectorAxis::Horizontal, SectorAxis::Vertical};
        o.explicit_orders = {{0}, {0, 1}};
        if (cell == 3) o.iterations_per_sector = 3;
    }
    if (cell == 4) o.repair = SectorRepair::SectorOsd;
    const std::vector<std::uint8_t> target = cell == 4 ? std::vector<std::uint8_t>{1,1,1,0}
                                                      : std::vector<std::uint8_t>{1,0};
    std::vector<sector_multipass_reference::VisitTrace> trace;
    const auto literal = sector_multipass_reference::run(*model, o, target, &trace);
    require(literal.valid && literal.intervisit_successes > 0 && trace.size() >= 2 && trace[0].repaired,
            "intervisit literal did not actually repair its first visit");
    if (cell != 4) {
        require(trace[0].posterior == std::vector<double>({0,0}) &&
                    trace[0].hard == std::vector<std::uint8_t>({1,0}),
                "intervisit repair did not change the shared BP hard bit");
    } else {
        require(model->rewrite_plan(0).auxiliary_count() == 1 &&
                    trace[0].hard.size() == std::size_t(model->local_graph(0).columns) &&
                    trace[0].hard[std::size_t(model->sector(0).columns)] != 0,
                "rewritten intervisit literal missed a repaired nonzero auxiliary");
    }
    auto scalar = o; scalar.backend_cap = runtime::CpuSimdBackend::Scalar; scalar.force_lane_width = 1;
    ldpc::SectorDecoder<Real> cpu(model, scalar);
    require(cpu.decode(target) == literal.bits && cpu.last_result().route == literal.route &&
                cpu.last_result().cost == literal.cost && cpu.counters().sector_repairs == unsigned(literal.repairs),
            "CPU intervisit control differs from independent recurrence");
    const unsigned mask = cell == 4 ? 7 : 1;
    const std::array<unsigned, 5> masks{mask, 0, mask, 0, mask};
    const auto seen = run_launch(model, o, true, 64, 5, false, 3, masks);
    require(seen.comparisons == 10 && seen.repairs > 0, "intervisit joined literal gate was vacuous");
}
static void intervisit_mixed_case(SectorInterfaceRule rule, std::initializer_list<int> directions) {
    const auto model = intervisit_model();
    auto o = intervisit_options<float>();
    o.interface_rule = rule;
    o.paths = 3;
    o.repair = SectorRepair::SectorOsd;
    o.path_message_precisions = {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16};
    o.path_message_frac_bits = {0, 2, 6};
    o.path_min_sum_normalizations = {1, .5, .75};
    o.explicit_axes = {SectorAxis::Horizontal, SectorAxis::Vertical, SectorAxis::Vertical,
                      SectorAxis::Horizontal, SectorAxis::Horizontal, SectorAxis::Vertical};
    o.explicit_orders = {{0}, {0,1}, {0,1}, {0}, {0}, {0,1}};
    o.node_lane_mode = SectorNodeLaneMode::Force;
    const std::array<unsigned, 13> masks{1,0,2,3,1,0,3,2,1,0,2,3,1};
    for (const int direction : directions) {
        o.path_visit_options = {{2,1,0}, {4,2,direction}, {3,2,0}};
        gpu::SectorExecution e{0, 5, true, true};
        e.cooperative_threads = 64; e.collect_statistics = true;
        gpu::SectorDecoderT<float>::validate_preparation(model, o, e);
        const auto seen = run_launch(model, o, true, 64, 13, true, 5, masks);
        require(seen.comparisons == 26 && seen.repairs > 0 && seen.feedback_visits > 0,
                "intervisit mixed joined gate missed intervisit repair or receiving visits");
        borrowed_cases(model, o, masks, true);
    }
}
// Under a soft rule an intervisit solve reaches only the checkpoint lift: the literal trajectory with every-visit
// repair is the terminal-only one, the CPU equals the literal and CUDA equals the CPU. Witnesses: a repaired lift
// wins before the last checkpoint, a threshold proved after a successful solve keeps its route, and (rewritten) the
// solve sets a neutral auxiliary.
template <typename Real>
static void intervisit_soft_case(SectorInterfaceRule rule, bool rewritten) {
    const auto model = intervisit_model(rewritten);
    auto o = intervisit_options<Real>();
    o.interface_rule = rule;
    o.intervisit_repair = SectorIntervisitRepair::EveryVisit;
    o.passes = 4; o.iterations_per_sector = 2;
    if (rewritten) o.repair = SectorRepair::SectorOsd;
    auto off = o; off.intervisit_repair = SectorIntervisitRepair::Off;
    auto scalar = o; scalar.backend_cap = runtime::CpuSimdBackend::Scalar; scalar.force_lane_width = 1;
    ldpc::SectorDecoder<Real> cpu(model, scalar);
    const int detectors = model->detector_count(), last = o.passes - 2;
    bool early = false, kept = false, auxiliary = false;
    std::vector<unsigned> masks;
    for (unsigned mask = 0; mask < 1U << detectors; ++mask) {
        std::vector<std::uint8_t> target(std::size_t(detectors), 0);
        for (int d = 0; d < detectors; ++d) target[d] = std::uint8_t(((mask >> d) & 1U) ^ model->syndrome_shift()[d]);
        std::vector<sector_multipass_reference::VisitTrace> repaired, terminal;
        const auto literal = sector_multipass_reference::run(*model, o, target, &repaired);
        (void)sector_multipass_reference::run(*model, off, target, &terminal);
        require(repaired.size() == terminal.size(), "soft intervisit repair changed the visit count");
        for (std::size_t v = 0; v < repaired.size(); ++v)
            require(repaired[v].cavity == terminal[v].cavity && repaired[v].publication == terminal[v].publication &&
                        repaired[v].posterior == terminal[v].posterior,
                    "soft intervisit repair reached a cavity, publication or posterior");
        require(cpu.decode(target) == literal.bits && cpu.last_result().valid == literal.valid &&
                    cpu.last_result().route == literal.route && cpu.last_result().cost == literal.cost &&
                    cpu.last_result().cycle == literal.checkpoint &&
                    cpu.counters().sector_repairs == unsigned(literal.repairs),
                "CPU soft intervisit repair differs from independent recurrence");
        early |= literal.route == SectorRoute::SectorRepair && literal.checkpoint < last;
        kept |= literal.route == SectorRoute::Threshold && literal.intervisit_successes > 0;
        auxiliary |= rewritten && !repaired.empty() && repaired[0].repaired &&
                     repaired[0].hard[std::size_t(model->sector(0).columns)] != 0;
        masks.push_back(mask);
    }
    require(rewritten ? auxiliary : early && kept, "soft intervisit literal witnesses are vacuous");
    const auto seen = run_launch(model, o, true, 64, masks.size(), false, 3, masks);
    require(seen.comparisons == 2 * masks.size() && seen.repairs > 0, "soft intervisit CUDA gate was vacuous");
}
// The soft twin of the mixed cohort; same-direction paths elide one sector per stage, mixed directions run both.
static void intervisit_path_reuse_case() {
    auto o = intervisit_options<float>();
    o.paths = 3;
    o.path_message_precisions = {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16};
    o.path_message_frac_bits = {0,2,6};
    o.explicit_axes = {SectorAxis::Horizontal, SectorAxis::Horizontal, SectorAxis::Vertical,
                      SectorAxis::Horizontal, SectorAxis::Horizontal, SectorAxis::Vertical};
    o.explicit_orders = {{0,1}, {0}, {0,1}, {0}, {0,1}, {0,1}};
    gpu::SectorExecution execution; execution.chunk_shots = 1;
    const auto model = intervisit_model(false, true);
    // A repaired path almost always proves, so several paths need cost or complete-round selection.
    auto first = o; first.stop_at_first_valid_path = true;
    bool refused = false;
    try { gpu::SectorDecoder::validate_preparation(model, first, execution); }
    catch (const std::exception& error) {
        refused = std::string_view(error.what()).find("intervisit_repair with paths > 1") != std::string_view::npos;
    }
    require(refused, "intervisit repair admitted first-valid-path selection over several paths");
    const std::vector<std::uint8_t> target{1,0,1};
    auto scalar = o; scalar.backend_cap = runtime::CpuSimdBackend::Scalar; scalar.force_lane_width = 1;
    ldpc::SectorDecoder<float> cpu(model, scalar);
    const auto expected = cpu.decode(target);
    const auto meta = cpu.last_result();
    gpu::SectorDecoder::validate_preparation(model, o, execution);
    gpu::SectorDecoder decoder(model, o, execution);
    std::vector<std::uint8_t> bits(expected.size());
    decoder.decode(target, bits);
    const auto& a = decoder.results().at(0);
    require(!decoder.ordered_prefix(1) && bits == expected && a.valid == meta.valid &&
                a.route == meta.route && a.path == meta.path && a.checkpoint == meta.cycle && a.cost == meta.cost,
            "retained path frames changed canonical selected payload");
    // The CPU's attempted-solve count, terminal reuse included, is pinned to the independent reference by
    // sector_decoder_probe; here CUDA must attempt exactly the CPU's solves.
    require(!a.valid && a.repairs > 0 && a.repairs == cpu.counters().sector_repairs,
            "CUDA attempted sector solves differ from the CPU's");
}
// A valid zero seed is not a completed path. With two negative-prior X bits,
// the first real checkpoint finds the cheaper correction 110 for target 00.
static void intervisit_negative_seed_case() {
    SectorModelInput in;
    in.detector_count = in.observable_count = 2;
    in.detector_sector = {0, 1}; in.probabilities = {.75, .75, .125};
    in.parent_det_ptr = {0, 1, 2, 3}; in.parent_det_ind = {0, 0, 1};
    in.parent_obs_ptr = {0, 1, 1, 2}; in.parent_obs_ind = {0, 1};
    const auto model = std::make_shared<const SectorModel>(in, SectorDecomposition::Parent);
    auto o = intervisit_options<float>();
    o.intervisit_repair = SectorIntervisitRepair::EveryVisit;
    o.stop_at_first_valid = true;
    const std::vector<std::uint8_t> target{0, 0}, expected{1, 1, 0};
    const auto literal = sector_multipass_reference::run(*model, o, target);
    require(literal.valid && literal.bits == expected && literal.cost < 0 && literal.repairs == 0,
            "negative-prior literal did not improve its valid zero seed at the first checkpoint");
    gpu::SectorExecution e; e.chunk_shots = 1;
    gpu::SectorDecoder::validate_preparation(model, o, e);
    gpu::SectorDecoder decoder(model, o, e);
    std::vector<std::uint8_t> bits(3), logical(2);
    decoder.decode(target, bits);
    const auto a = decoder.results().at(0);
    require(bits == literal.bits && a.valid && a.route == literal.route && a.cost == literal.cost &&
                a.path == literal.path && a.checkpoint == literal.checkpoint && a.repairs == 0,
            "selected boundary confused a valid zero seed with a completed path");
    decoder.decode(target, logical, true);
    require(logical == literal.logical && decoder.results().at(0).cost == a.cost,
            "negative-prior selected boundary changed logical output on replay");
}
// Matching per-path/uncutoff owners already retain the same C*P trajectory
// and solver I/O base. Only segment state is additional.
template <typename Real>
static void intervisit_memory_cases() {
    constexpr std::size_t shots = 5;
    const auto model = intervisit_model();
    const auto options_for = [](SectorIntervisitRepair mode) {
        auto options = intervisit_options<Real>();
        options.paths = 3; options.passes = 4; options.iterations_per_sector = 2; options.warm = true;
        options.intervisit_repair = mode;
        if (mode == SectorIntervisitRepair::Off) options.repair = SectorRepair::None;
        return options;
    };
    gpu::SectorExecution execution;
    execution.chunk_shots = shots;
    execution.cooperative_threads = 64;
    for (auto mode : {SectorIntervisitRepair::Off, SectorIntervisitRepair::EveryVisit}) {
        const auto options = options_for(mode);
        gpu::SectorDecoderT<Real>::validate_preparation(model, options, execution);
        if (mode != SectorIntervisitRepair::Off) {
            auto terminal = options;
            terminal.intervisit_repair = SectorIntervisitRepair::Off;
            gpu::SectorDecoderT<Real>::validate_preparation(model, terminal, execution);
        }
    }
    gpu::Stream stream;
    gpu::Buffer<std::uint8_t> input, output;
    gpu::Buffer<gpu::SectorResult> records;
    input.reserve(shots * std::size_t(model->detector_count()));
    output.reserve(shots * std::size_t(model->input_parent_count()));
    records.reserve(shots);
    const std::array<std::uint8_t, 10> target{1, 0, 0, 0, 1, 0, 0, 1, 1, 1};
    input.upload(target.data(), target.size(), stream);
    stream.synchronize();
    for (auto mode : {SectorIntervisitRepair::Off, SectorIntervisitRepair::EveryVisit}) {
        auto options = options_for(mode);
        std::array<std::size_t, 2> live{}, reported{};
        std::size_t expected = 0;
        const int arms = mode == SectorIntervisitRepair::Off ? 1 : 2;
        for (int arm = 0; arm < arms; ++arm) {
            auto selected = options;
            if (!arm) {
                selected.intervisit_repair = SectorIntervisitRepair::Off;
            }
            gpu::AllocationAudit audit;
            {
                gpu::SectorDecoderT<Real> decoder(model, selected, execution);
                decoder.decode_device(input.data(), output.data(), records.data(), shots, stream, false);
                stream.synchronize();
                const auto allocations = audit.attempts;
                const auto generation = decoder.workspace_generation();
                decoder.decode_device(input.data(), output.data(), records.data(), shots, stream, false);
                stream.synchronize();
                require(audit.attempts == allocations && decoder.workspace_generation() == generation,
                        "matching intervisit memory owner allocated or moved on warm reuse");
                live[arm] = audit.live_bytes;
                reported[arm] = decoder.device_owned_bytes();
                require(live[arm] == reported[arm], "sector owned bytes do not match allocation audit");
                if (arm)
                    expected = shots * std::size_t(options.paths) *
                        (sizeof(std::size_t) + sizeof(unsigned) +
                         std::size_t(model->local_graph(0).columns + model->local_graph(1).columns));
            }
            require(audit.live_bytes == 0 && audit.allocations == audit.frees &&
                        audit.allocation_errors == 0 && audit.free_errors == 0,
                    "intervisit memory audit did not release all owner Buffer allocations");
        }
        if (mode != SectorIntervisitRepair::Off)
            require(live[1] >= live[0] && live[1] - live[0] == expected &&
                        reported[1] >= reported[0] && reported[1] - reported[0] == expected,
                    "intervisit retained-state delta does not match its C*P formula");
        std::cout << "intervisit memory precision=" << sizeof(Real) * 8 << " mode=" << int(mode)
                  << " C=" << shots << " P=" << options.paths << " added_bytes=" << expected
                  << " control_owned_bytes=" << reported[0] << " accounting_exact=1" << '\n';
    }
}

static void intervisit_cases(bool bounded) {
    intervisit_literal_case<float>(2);
    intervisit_literal_case<float>(4);
    intervisit_mixed_case(intervisit_options<float>().interface_rule, {1});
    intervisit_soft_case<float>(SectorInterfaceRule::MinSum, false);
    intervisit_soft_case<double>(SectorInterfaceRule::Exact, false);
    intervisit_mixed_case(SectorInterfaceRule::MinSum, {1, 0});
    intervisit_path_reuse_case();
    intervisit_negative_seed_case();
    if (!bounded) {
        intervisit_literal_case<float>(0);
        intervisit_literal_case<double>(1);
        intervisit_literal_case<float>(3);
        intervisit_soft_case<float>(SectorInterfaceRule::MinSum, true);
    }
    std::cout << "CUDA intervisit repair: literal feedback, soft rules, typed warm state, rewrites, mixed stages and cache "
                 "reuse\n";
}

// prior_policy = hard_reweight and per-path exchange records (reweight_trajectories) against the scalar CPU. The
// model keeps every prior below one half, has no deterministic parent and one observable on every parent of one X
// group (it factors through X). With eight detectors run_launch decodes every syndrome, else 129 sampled ones.
static SectorModelInput hard_reweight_input(int detectors, int parents) {
    for (unsigned seed = 0x4a1dU;; ++seed) {
        std::mt19937 random(seed);
        SectorModelInput in;
        in.detector_count = detectors;
        in.observable_count = 1;
        for (int d = 0; d < detectors; ++d) in.detector_sector.push_back(std::uint8_t(d & 1));
        in.parent_det_ptr = {0};
        for (int j = 0; j < parents; ++j) {
            in.probabilities.push_back(.01 + double(random() % 50) / 400.0);
            for (int k = 1 + int(random() % 4); k > 0; --k) in.parent_det_ind.push_back(int(random() % unsigned(detectors)));
            in.parent_det_ptr.push_back(int(in.parent_det_ind.size()));
        }
        in.parent_obs_ptr.assign(std::size_t(parents) + 1, 0);
        const SectorModel probe(in);
        const int group = probe.group_of(0)[0];
        if (group < 0) continue;
        for (int j = 0; j < parents; ++j) {
            if (probe.group_of(0)[std::size_t(j)] == group) in.parent_obs_ind.push_back(0);
            in.parent_obs_ptr[std::size_t(j) + 1] = int(in.parent_obs_ind.size());
        }
        if (SectorPassPlan::algebraic_support(SectorModel(in)).inferred() == 0) return in;
    }
}
static std::shared_ptr<const SectorModel> hard_reweight_model(int detectors, int parents) {
    return std::make_shared<const SectorModel>(hard_reweight_input(detectors, parents));
}
template <typename Real>
static SectorOptions<Real> hard_reweight_options(int paths) {
    SectorOptions<Real> o;
    o.paths = paths;
    o.passes = 5;
    o.iterations_per_pass = {2, 2, 1, 1, 2};
    o.prior_policy = SectorPriorPolicy::HardReweight;
    o.stop_at_first_valid_path = false;
    return o;
}
// One cohort at task width `width`: CUDA equals the scalar CPU (run_launch), whose decodes of the syndromes on the
// first eight detectors reach certifying auxiliary solves wherever a repair exists.
template <typename Real>
static void hard_reweight_case(const std::shared_ptr<const SectorModel> &model, SectorOptions<Real> o, int width, bool statistics = true) {
    // The production entries see two 127-shot chunks and a two-shot tail on the exhaustive fixture.
    const std::size_t chunk = statistics ? 7 : 127;
    gpu::SectorExecution execution{0, chunk, true};
    execution.cooperative_threads = width;
    execution.collect_statistics = statistics;
    gpu::SectorDecoderT<Real>::validate_preparation(model, o, execution);
    if (o.repair != SectorRepair::None && sector_uses_hard_reweight(o)) {
        auto scalar = o; scalar.backend_cap = runtime::CpuSimdBackend::Scalar; scalar.force_lane_width = 1;
        scalar.node_lane_mode = SectorNodeLaneMode::Off;
        ldpc::SectorDecoder<Real> cpu(model, scalar);
        std::uint64_t auxiliary = 0;
        for (unsigned mask = 0; mask < 256U; ++mask) {
            std::vector<std::uint8_t> target(std::size_t(model->detector_count()), 0);
            for (int d = 0; d < 8; ++d) target[std::size_t(d)] = std::uint8_t((mask >> d) & 1U);
            (void)cpu.decode(target);
            auxiliary += cpu.counters().auxiliary_repair_valid;
        }
        require(auxiliary > 0, "hard_reweight fixture reaches no certifying auxiliary solve");
    }
    // Every syndrome of an eight-detector model, sampled ones of a larger model.
    const std::size_t shots = model->detector_count() <= 8 ? 256 : 129;
    const auto seen = run_launch(model, o, true, width, shots, false, chunk, {}, statistics);
    require(seen.comparisons == 2 * shots, "hard_reweight CUDA gate compared no shots");
}
// The batch-one task (selectors `b1-tasks[-sanitize]`, `integer-b1-tasks[-sanitize]`): a configured
// 128-thread node-wave owner over homogeneous float or integer local state, an integer one with or without
// round-minimum history (its typed-history entries), runs a call whose (shot, path)
// tasks fill at most two rounds of one resident 512-thread task a multiprocessor at 512 threads.
// Shot by shot, a one-shot call's output, record and vertical cache counters equal the 128-thread batch's
// (every path runs in full, so the work is fixed). Its node waves run the 512-lane row tiles: never more tiles
// than the batch's, never fewer multi-row rows, and fewer tiles on some shot. run_launch holds a small
// call to the CPU. The batch exceeds the device's two-round capacity.
// The first call above one task a multiprocessor and the last within two take the 512-thread task, read two
// rounds in path_capacity and publish the batch's bytes and record; one shot more keeps 128 threads.
// The intervisit cell resumes its 512-thread segmented tasks after each visit's solve. `sanitize`: eight
// one-shot calls and the first two-round call a cohort, no CPU pass.
// Where both GPU controls resolve to the same entry, keep an independent reference for their first shot.
static void check_sector_cpu_shot(const std::shared_ptr<const SectorModel>& model, SectorOptions<float> options,
                                  detail::SyndromeView target, std::span<const std::uint8_t> bits,
                                  const gpu::SectorResult& result) {
    options.backend_cap = runtime::CpuSimdBackend::Scalar;
    options.force_lane_width = 1;
    options.node_lane_mode = SectorNodeLaneMode::Off;
    options.cuda_twin = true;
    ldpc::SectorDecoder<float> cpu(model, options);
    const auto& expected = cpu.decode(target);
    const auto& proof = cpu.last_result();
    require(std::equal(expected.begin(), expected.end(), bits.begin(), bits.end()) &&
                result.valid == proof.valid && result.route == proof.route && result.path == proof.path &&
                result.cost == proof.cost && result.checkpoint == proof.cycle,
            "the configured one-shot task differs from the scalar CPU");
}
static void b1_task_cases(bool bounded, bool integer = false) {
    const auto hard_model = hard_reweight_model(16, 64);
    std::vector<std::pair<std::shared_ptr<const SectorModel>, SectorOptions<float>>> cells;
    {
        SectorOptions<float> soft; soft.paths = 8; soft.layered = true; soft.stop_at_first_valid_path = false;
        soft.interface_rule = SectorInterfaceRule::Exact;
        cells.push_back({hard_model, soft});
        auto intervisit = soft;
        intervisit.intervisit_repair = SectorIntervisitRepair::EveryVisit;
        cells.push_back({hard_model, intervisit});
    }
    cells.push_back({hard_model, hard_reweight_options<float>(8)});
    {
        auto mixed = hard_reweight_options<float>(8);
        mixed.prior_policy = SectorPriorPolicy::Feedback;
        for (int path = 0; path < 8; ++path)
            mixed.path_exchanges.push_back(path % 2
                ? SectorPathExchange{SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, false, 0.75}
                : SectorPathExchange{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75});
        cells.push_back({hard_model, mixed});
    }
    {
        SectorOptions<float> vertical; vertical.paths = 4; vertical.axis = SectorAxis::Vertical;
        vertical.stop_at_first_valid_path = false; vertical.interface_rule = SectorInterfaceRule::MinSum;
        cells.push_back({precision_degree_model(), vertical});
    }
    if (integer) {
        cells.clear();
        for (auto precision : {SerialEnsembleMessagePrecision::Int16, SerialEnsembleMessagePrecision::Int8}) {
            SectorOptions<float> soft;
            soft.paths = 8; soft.layered = true; soft.stop_at_first_valid_path = false;
            soft.interface_rule = SectorInterfaceRule::Exact;
            soft.message_precision = precision;
            soft.path_min_sum_normalizations = {0.625f, 0.75f, 0.875f, 1.0f, 0.625f, 0.75f, 0.875f, 1.0f};
            cells.push_back({hard_model, soft});
            // The typed-history entries (sector_history_t512.cu): whole trajectories, and segmented ones below.
            auto history = soft; history.llr_history = LlrHistoryMode::RoundMinimum;
            cells.push_back({hard_model, history});
            if (!bounded) {
                auto uniform_history = history; uniform_history.path_min_sum_normalizations.clear();
                cells.push_back({hard_model, uniform_history});
                auto intervisit_history = history; intervisit_history.intervisit_repair = SectorIntervisitRepair::EveryVisit;
                cells.push_back({hard_model, intervisit_history});
                auto uniform = soft; uniform.path_min_sum_normalizations.clear();
                cells.push_back({hard_model, uniform});
                auto minsum = soft; minsum.interface_rule = SectorInterfaceRule::MinSum;
                cells.push_back({hard_model, minsum});
                auto exact_double = soft; exact_double.exact_math = SectorExactMath::Double;
                cells.push_back({hard_model, exact_double});
                auto intervisit = soft; intervisit.intervisit_repair = SectorIntervisitRepair::EveryVisit;
                cells.push_back({hard_model, intervisit});
                auto vertical = minsum; vertical.axis = SectorAxis::Vertical;
                cells.push_back({precision_degree_model(), vertical});
            }
        }
    }
    {
        SectorOptions<float> wide; wide.paths = 8; wide.layered = true; wide.stop_at_first_valid_path = false;
        wide.interface_rule = SectorInterfaceRule::MinSum;
        if (integer) wide.message_precision = SerialEnsembleMessagePrecision::Int16;
        // A chain row's dependency wave holds about 48 rows of degree three, wider than one 128-lane tile of 4-lane
        // subgroups, so the 512-lane tiles merge some.
        cells.push_back({ldpc_test::chain_model(96), wide});
    }
    std::uint64_t compared = 0, vertical_tiles = 0, intervisit_repairs = 0, narrowed = 0, boundary_shots = 0;
    bool two_round_call = false;
    int sms = 0;
    require(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess, "b1-tasks multiprocessors");
    for (auto &[model, o] : cells) {
        o.node_lane_mode = SectorNodeLaneMode::Force;
        gpu::SectorExecution execution{0, 256, true};
        execution.cooperative_threads = 128;
        execution.collect_statistics = true;
        gpu::SectorDecoderT<float> gpu(model, o, execution);
        const auto capacity = gpu.path_capacity();
        const bool resident = capacity.task_threads == 512;
        require(resident ? capacity.available == sms : capacity.task_threads == 128,
                "unexpected capacity for the batch-one task");
        const std::size_t paths = std::size_t(o.paths), first = std::size_t(sms) / paths + 1,
                          last = 2 * std::size_t(sms) / paths;
        const int one_width = resident && last >= 1 ? 512 : 128;
        const auto shots = std::max<std::size_t>(64, last + 1);
        require(gpu.launch_task_threads(1) == one_width && gpu.launch_task_threads(shots) == 128,
                "the batch-one or batch task width differs from its capacity rule");
        const int checks = model->detector_count(), bits = model->input_parent_count();
        std::vector<std::uint8_t> input(shots * std::size_t(checks)), batch(shots * std::size_t(bits)),
            one(static_cast<std::size_t>(bits));
        std::mt19937 random(91);
        for (auto &value : input) value = std::uint8_t(random() % 3 == 0);
        gpu.batch_decode_flat(input, shots, batch);
        const auto wide = gpu.results();
        bool merged = false;
        if (one_width == 128) {
            // The configured and batch tasks coincide. The unlaned entry independently checks their first row,
            // including the integer double-Exact form whose host and device transcendentals can differ.
            auto control_options = o;
            control_options.node_lane_mode = SectorNodeLaneMode::Off;
            gpu::SectorDecoderT<float> control(model, control_options, execution);
            control.batch_decode_flat(std::span(input).first(checks), 1, one);
            const auto &a = control.results().front(), &b = wide.front();
            require(std::equal(one.begin(), one.end(), batch.begin()) && a.valid == b.valid && a.route == b.route &&
                        a.cost == b.cost && a.path == b.path && a.checkpoint == b.checkpoint,
                    "the configured task differs from its unlaned control");
        }
        for (std::size_t shot = 0; shot < (bounded ? std::size_t(8) : std::size_t(64)); ++shot) {
            gpu.batch_decode_flat(std::span<const std::uint8_t>(input.data() + shot * std::size_t(checks), std::size_t(checks)), 1, one);
            const auto &a = gpu.results()[0];
            const auto &b = wide[shot];
            require(std::equal(one.begin(), one.end(), batch.begin() + std::ptrdiff_t(shot * std::size_t(bits))) &&
                        a.valid == b.valid && a.route == b.route && a.cost == b.cost && a.path == b.path &&
                        a.checkpoint == b.checkpoint && a.repairs == b.repairs && a.paths_started == b.paths_started &&
                        std::memcmp(&a.vertical, &b.vertical, sizeof(a.vertical)) == 0,
                    "a batch-one task differs from the 128-thread batch's");
            require(a.node_wave_tiles <= b.node_wave_tiles && a.node_wave_rows >= b.node_wave_rows &&
                        a.node_wave_rows <= unsigned(one_width / 4) * a.node_wave_tiles,
                    "the batch-one row tiles exceed the admitted task width");
            merged |= a.node_wave_tiles < b.node_wave_tiles;
            vertical_tiles += a.vertical.tiles;
            if (o.intervisit_repair != SectorIntervisitRepair::Off) intervisit_repairs += unsigned(a.repairs);
            ++compared;
        }
        // Where the 512-thread entry is resident, both two-round boundary calls take it and report two rounds.
        // One shot above the boundary uses the configured width on every device.
        if (model == cells.back().first && one_width == 512)
            require(merged, "the 512-thread task merged no tiles on the wide row fixture");
        two_round_call |= first <= last;
        require(gpu.launch_task_threads(last + 1) == 128, "a call above the two-round bound widened");
        for (const std::size_t n : {first, last}) {
            if (first > last) continue;
            require(gpu.launch_task_threads(n) == one_width && (!resident || gpu.path_capacity(n).rounds == 2),
                    "a call at the two-round boundary misstated its width or rounds");
            if (bounded && n != first) continue;
            std::vector<std::uint8_t> many(n * std::size_t(bits));
            gpu.batch_decode_flat(std::span<const std::uint8_t>(input.data(), n * std::size_t(checks)), n, many);
            for (std::size_t shot = 0; shot < n; ++shot) {
                const auto &a = gpu.results()[shot];
                const auto &b = wide[shot];
                require(std::equal(many.begin() + std::ptrdiff_t(shot * std::size_t(bits)),
                                   many.begin() + std::ptrdiff_t((shot + 1) * std::size_t(bits)),
                                   batch.begin() + std::ptrdiff_t(shot * std::size_t(bits))) &&
                            a.valid == b.valid && a.route == b.route && a.cost == b.cost && a.path == b.path &&
                            a.checkpoint == b.checkpoint && a.repairs == b.repairs && a.paths_started == b.paths_started &&
                            std::memcmp(&a.vertical, &b.vertical, sizeof(a.vertical)) == 0,
                        "a call at the two-round boundary differs from the 128-thread batch's");
                ++boundary_shots;
            }
        }
        // A 512-thread entry that cannot be resident (its registers on another architecture) reads zero
        // batch-one capacity: a one-shot call then runs at the configured width, with the same answer.
        gpu::sector_no_batch_one_probe(gpu);
        require(gpu.launch_task_threads(1) == 128, "a zero batch-one capacity still took the 512-thread task");
        for (std::size_t shot = 0; shot < 4; ++shot) {
            gpu.batch_decode_flat(std::span<const std::uint8_t>(input.data() + shot * std::size_t(checks), std::size_t(checks)), 1, one);
            const auto &a = gpu.results()[0];
            const auto &b = wide[shot];
            require(std::equal(one.begin(), one.end(), batch.begin() + std::ptrdiff_t(shot * std::size_t(bits))) &&
                        a.valid == b.valid && a.route == b.route && a.cost == b.cost && a.path == b.path,
                    "a one-shot call without the batch-one task differs from the batch");
            ++narrowed;
        }
        // Integer interfaces have their own CPU qualification; this gate holds the
        // CUDA task's complete physical payload and record to its 128-thread body.
        if (!bounded && !integer) (void)run_launch(model, o, true, 128, 16);
    }
    require(compared && (bounded || (vertical_tiles && intervisit_repairs)),
            "batch-one task cases compared no shot or met no vertical tile or intervisit solve");
    require(!two_round_call || boundary_shots, "batch-one task cases compared no shot at the two-round boundary");
    std::cout << "CUDA batch-one tasks: " << compared << " shots equal to the 128-thread batch, "
              << boundary_shots << " shots at the two-round boundary equal it, "
              << narrowed << " one-shot calls at zero batch-one capacity equal it too\n";
}
// The cluster batch-one task (selectors `cluster-tasks[-sanitize]`): the presets' per-path exchange shape (lane
// Exact, node waves, alternating feedback and hard_reweight paths) on a model whose sectors hold 2,200 columns runs
// a batch-one call as clusters of four 512-thread CTAs. Shot by shot its output, record and vertical counters equal
// the 512-thread task's and the 128-thread batch's; its row tiles, the waves cut at 2048 lanes, are never more than
// the 512-thread task's and fewer on some shot. Without work capture the entries' launch bounds admit the task on
// every device: a cluster where the device and the image take clusters, else 512 threads. `sanitize`: two paths, one
// shot, with and without work capture.
static void cluster_task_cases(bool bounded) {
    const auto model = ldpc_test::chain_model(1100);
    const int paths = bounded ? 2 : 8;
    auto o = hard_reweight_options<float>(paths);
    o.prior_policy = SectorPriorPolicy::Feedback;
    for (int path = 0; path < paths; ++path)
        o.path_exchanges.push_back(path % 2
            ? SectorPathExchange{SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, false, 0.75}
            : SectorPathExchange{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75});
    o.node_lane_mode = SectorNodeLaneMode::Force;
    std::uint64_t compared = 0;
    for (bool statistics : {true, false}) {
        gpu::SectorExecution execution{0, 256, true};
        execution.cooperative_threads = 128;
        execution.collect_statistics = statistics;
        gpu::SectorDecoderT<float> gpu(model, o, execution);
        const int width = gpu.path_capacity().task_threads;
        if (!statistics && !cluster_build()) std::cout << "SKIP(cluster) cluster-tasks: 512-thread tasks\n";
        require((statistics ? width == 128 || width == 512 || (width == 2048 && cluster_build())
                            : width == (cluster_build() ? 2048 : 512)) &&
                    gpu.launch_task_threads(1) == width && gpu.path_capacity(1).task_threads == width &&
                    gpu.launch_task_threads(1024) == 128,
                "the cluster or batch task width differs from the admitted capacity");
        const int checks = model->detector_count(), bits = model->input_parent_count();
        const std::size_t shots = bounded ? 2 : 64, singles = bounded ? 1 : 16;
        std::vector<std::uint8_t> input(shots * std::size_t(checks)), batch(shots * std::size_t(bits)),
            one(static_cast<std::size_t>(bits)), single(static_cast<std::size_t>(bits));
        std::mt19937 random(37);
        for (auto &value : input) value = std::uint8_t(random() % 97 == 0);
        gpu.batch_decode_flat(input, shots, batch);
        const auto wide = gpu.results();
        std::vector<gpu::SectorResult> clustered;
        std::vector<std::vector<std::uint8_t>> outputs;
        for (std::size_t shot = 0; shot < singles; ++shot) {
            gpu.batch_decode_flat(std::span<const std::uint8_t>(input.data() + shot * std::size_t(checks), std::size_t(checks)), 1, one);
            clustered.push_back(gpu.results()[0]);
            outputs.push_back(one);
        }
        gpu::sector_no_cluster_probe(gpu);
        require(gpu.launch_task_threads(1) == (width == 2048 ? 512 : width),
                "disabling clusters selected the wrong batch-one width");
        bool merged = false;
        for (std::size_t shot = 0; shot < singles; ++shot) {
            gpu.batch_decode_flat(std::span<const std::uint8_t>(input.data() + shot * std::size_t(checks), std::size_t(checks)), 1, single);
            const auto &a = clustered[shot], &c = gpu.results()[0], &b = wide[shot];
            require(outputs[shot] == single &&
                        std::equal(single.begin(), single.end(), batch.begin() + std::ptrdiff_t(shot * std::size_t(bits))),
                    "the batch-one output differs from the unclustered task or batch");
            for (const auto *r : {&c, &b})
                require(a.valid == r->valid && a.sector_only == r->sector_only && a.route == r->route &&
                            a.cost == r->cost && a.path == r->path && a.checkpoint == r->checkpoint &&
                            a.repairs == r->repairs && a.paths_started == r->paths_started &&
                            std::memcmp(&a.vertical, &r->vertical, sizeof(a.vertical)) == 0,
                        "the batch-one record differs from the unclustered task or batch");
            if (width != 2048 && shot == 0)
                check_sector_cpu_shot(model, o, std::span(input).first(checks), single, a);
            if (statistics) {
                require(a.node_wave_tiles <= c.node_wave_tiles && a.node_wave_rows >= c.node_wave_rows,
                        "a cluster task's row tiles are not the 512-lane waves cut at 2048 lanes");
                merged |= a.node_wave_tiles < c.node_wave_tiles;
            }
            ++compared;
        }
        if (statistics && width == 2048) require(merged, "the cluster task merged no row tile");
    }
    require(compared, "cluster task cases compared no shot");
    std::cout << "CUDA cluster batch-one tasks: " << compared << " shots equal to the unclustered task and batch\n";
}
// The forked one-shot launch (selectors `fork-tasks[-sanitize]`): a per-path exchange cohort of alternating
// feedback and hard_reweight paths runs a batch-one call (512-thread tasks, and cluster tasks on the wide model) as
// two graph branches, the soft paths' advance beside the hard paths' advances and auxiliary solves. Shot by shot,
// with graphs and without, its output and record equal the same owner's serial launch (the fork seam turned off).
// The width admission is held at its edge: of two models one detector a sector apart (2 p - 1 columns a sector), the
// one below the admission runs unbranched and the one at or above it branches its 512-thread tasks; the wide model
// branches its clusters. A model below the admission is compared through the narrow seam, which branches it.
// Without work capture every device forks (the entries' launch bounds admit the 512-thread task); with it, where the
// counting instance holds 512 threads. `sanitize`: the hard_reweight model, two shots, graphs on, no work capture.
static void fork_task_cases(bool bounded) {
    const int admitted = gpu::sector_branch_columns_probe() / 2 + 1;
    std::vector<std::shared_ptr<const SectorModel>> models{hard_reweight_model(16, 64)};
    if (!bounded)
        for (const int per_sector : {admitted - 1, admitted, 1100}) models.push_back(ldpc_test::chain_model(per_sector));
    std::uint64_t compared = 0;
    for (const auto &model : models)
    for (bool statistics : {true, false})
    for (bool graphs : {true, false}) {
        if (bounded && (!graphs || statistics)) continue;
        const int paths = 8;
        auto o = hard_reweight_options<float>(paths);
        o.prior_policy = SectorPriorPolicy::Feedback;
        for (int path = 0; path < paths; ++path)
            o.path_exchanges.push_back(path % 2
                ? SectorPathExchange{SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, false, 0.75}
                : SectorPathExchange{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75});
        o.node_lane_mode = SectorNodeLaneMode::Force;
        gpu::SectorExecution execution{0, 256, graphs};
        execution.cooperative_threads = 128;
        execution.collect_statistics = statistics;
        gpu::SectorDecoderT<float> forked(model, o, execution), serial(model, o, execution);
        if (model == models.front() || (models.size() > 1 && model == models[1])) {
            require(!gpu::sector_fork_probe(forked, 1), "a model below the width admission forked");
            gpu::sector_narrow_fork_probe(forked);
        }
        const auto width = forked.path_capacity().task_threads;
        const bool branchable = width == 512 || width == 2048;
        require((branchable || (statistics && width == 128)) && gpu::sector_fork_probe(forked, 1) == branchable &&
                    !gpu::sector_fork_probe(forked, 4096),
                "the exchange fork differs from the admitted batch-one or batch form");
        gpu::sector_no_fork_probe(serial);
        require(!gpu::sector_fork_probe(serial, 1), "the fork seam did not turn the fork off");
        // Paths that read each other (a correction limit, or a first-valid path stop) never fork.
        for (int limited = 0; limited < 2; ++limited) {
            auto reading = o;
            if (limited) reading.correction_limit = 1, reading.stop_at_first_valid = true;
            else reading.stop_at_first_valid_path = true;
            gpu::SectorDecoderT<float> other(model, reading, execution);
            require(!gpu::sector_fork_probe(other, 1), "a cohort whose paths read each other forked");
        }
        // The branch entries hold the lane Exact interface: the double Exact form runs the unbranched entries.
        {
            auto scalar = o;
            scalar.exact_math = SectorExactMath::Double;
            gpu::SectorDecoderT<float> other(model, scalar, execution);
            require(!gpu::sector_fork_probe(other, 1), "a cohort off the lane Exact interface forked");
        }
        const int checks = model->detector_count(), bits = model->input_parent_count();
        const std::size_t shots = bounded ? 2 : 24;
        std::vector<std::uint8_t> input(shots * std::size_t(checks)), a(static_cast<std::size_t>(bits)), b(static_cast<std::size_t>(bits));
        std::mt19937 random(53);
        for (auto &value : input) value = std::uint8_t(random() % (model->detector_count() > 100 ? 97 : 3) == 0);
        for (int replay = 0; replay < 2; ++replay)
        for (std::size_t shot = 0; shot < shots; ++shot) {
            const auto row = std::span<const std::uint8_t>(input.data() + shot * std::size_t(checks), std::size_t(checks));
            forked.batch_decode_flat(row, 1, a);
            serial.batch_decode_flat(row, 1, b);
            const auto &x = forked.results()[0], &y = serial.results()[0];
            if (!branchable && !replay && !shot) check_sector_cpu_shot(model, o, row, a, x);
            require(a == b && x.valid == y.valid && x.sector_only == y.sector_only && x.route == y.route &&
                        x.cost == y.cost && x.path == y.path && x.checkpoint == y.checkpoint &&
                        x.repairs == y.repairs && x.paths_started == y.paths_started &&
                        x.node_wave_tiles == y.node_wave_tiles && x.node_wave_rows == y.node_wave_rows &&
                        std::memcmp(&x.vertical, &y.vertical, sizeof(x.vertical)) == 0,
                    "a forked batch-one exchange call differs from the serial one");
            ++compared;
        }
    }
    require(compared, "fork task cases compared no shot");
    std::cout << "CUDA batch-one exchange fork policy: " << compared << " shots equal to the serial launch\n";
}
// Duplicate edges (selector `duplicate-edges`): an input H listing one (parent, detector) entry three times folds to
// the H listing it once (SectorModel XOR-reduces each parent's targets and a local row takes each column once), so
// every device row's columns are strictly ascending (the premise of iteration_row's staged edges), and CUDA decodes of
// the two inputs agree, output and record, in the 128-thread batch and the 512-thread batch-one task.
static void duplicate_edge_cases() {
    const auto in = hard_reweight_input(16, 64);
    auto tripled = in;
    const int detector = tripled.parent_det_ind[0];
    require(std::count(in.parent_det_ind.begin(), in.parent_det_ind.begin() + in.parent_det_ptr[1], detector) == 1,
            "duplicate edges: the fixture's first entry is not listed once");
    tripled.parent_det_ind.insert(tripled.parent_det_ind.begin(), {detector, detector});
    for (std::size_t j = 1; j < tripled.parent_det_ptr.size(); ++j) tripled.parent_det_ptr[j] += 2;
    const auto once = std::make_shared<const SectorModel>(in), thrice = std::make_shared<const SectorModel>(tripled);
    int two_stride_rows = 0;
    for (int sector = 0; sector < 2; ++sector) {
        const auto &a = once->local_graph(sector), &b = thrice->local_graph(sector);
        require(a.csr_ptr == b.csr_ptr && a.csr_ind == b.csr_ind, "duplicate edges: a repeated input entry changed a device row");
        for (int row = 0; row < a.rows; ++row) {
            const int begin = a.csr_ptr[row], end = a.csr_ptr[row + 1], degree = end - begin;
            for (int edge = begin + 1; edge < end; ++edge)
                require(a.csr_ind[edge - 1] < a.csr_ind[edge], "duplicate edges: a device row repeats a column");
            two_stride_rows += degree > (degree > 32 ? 32 : degree > 16 ? 16 : degree > 8 ? 8 : 4);
        }
    }
    require(two_stride_rows > 0, "duplicate edges: no row puts two edges on one lane");
    SectorOptions<float> o; o.paths = 8; o.layered = true; o.stop_at_first_valid_path = false;
    o.node_lane_mode = SectorNodeLaneMode::Force;
    gpu::SectorExecution execution{0, 256, true};
    execution.cooperative_threads = 128;
    gpu::SectorDecoderT<float> a(once, o, execution), b(thrice, o, execution);
    const int width = a.path_capacity().task_threads;
    require((width == 128 || width == 512) && a.launch_task_threads(1) == width &&
                b.path_capacity().task_threads == width && b.launch_task_threads(1) == width,
            "duplicate edges changed the batch-one task or its capacity record");
    const std::size_t shots = 64;
    const auto checks = std::size_t(once->detector_count()), bits = std::size_t(once->input_parent_count());
    std::vector<std::uint8_t> input(shots * checks), out_a(shots * bits), out_b(shots * bits);
    std::mt19937 random(17);
    for (auto &value : input) value = std::uint8_t(random() % 3 == 0);
    const auto agree = [&](std::size_t n) {
        bool equal = out_a == out_b;
        for (std::size_t shot = 0; shot < n; ++shot) {
            const auto &x = a.results()[shot], &y = b.results()[shot];
            equal &= x.valid == y.valid && x.route == y.route && x.cost == y.cost && x.path == y.path &&
                     x.checkpoint == y.checkpoint && x.repairs == y.repairs;
        }
        require(equal, "duplicate edges: the tripled entry changed a CUDA decode");
    };
    a.batch_decode_flat(input, shots, out_a);
    b.batch_decode_flat(input, shots, out_b);
    agree(shots);
    out_a.resize(bits); out_b.resize(bits);
    for (std::size_t shot = 0; shot < 8; ++shot) {
        const std::span<const std::uint8_t> row(input.data() + shot * checks, checks);
        a.batch_decode_flat(row, 1, out_a);
        b.batch_decode_flat(row, 1, out_b);
        agree(1);
    }
    std::cout << "CUDA duplicate edges: " << two_stride_rows << " two-stride rows, " << shots + 8
              << " shots equal\n";
}
// Lean calls (selector `lean-calls`): a batch-one host call skips the per-call resets and its finalise leaves the
// call state reset for the next one. On one decoder, batch-one calls follow a batch call, a second batch call and a
// device-path call (each leaves that state dirty), three or more in a row, and each equals the 64-shot batch's row and
// record for its shot. The cells use every reset finalise takes over, the segment flags (intervisit, hard reweight)
// and the proved-path minimum (hard reweight under first-valid selection), and correction_limit, whose
// converged-path counts keep their per-call reset.
static void lean_call_cases() {
    const auto model = hard_reweight_model(16, 64);
    std::vector<SectorOptions<float>> cells;
    {
        SectorOptions<float> soft; soft.paths = 8; soft.layered = true; soft.stop_at_first_valid_path = false;
        auto intervisit = soft;
        intervisit.intervisit_repair = SectorIntervisitRepair::EveryVisit;
        cells.push_back(intervisit);
        auto limited = soft;
        limited.stop_at_first_valid = true;
        limited.correction_limit = 2;
        cells.push_back(limited);
    }
    auto first_valid = hard_reweight_options<float>(8);
    first_valid.stop_at_first_valid_path = true;
    cells.push_back(first_valid);
    const std::size_t shots = 64;
    const auto checks = std::size_t(model->detector_count()), bits = std::size_t(model->input_parent_count());
    std::vector<std::uint8_t> input(shots * checks), reference(shots * bits), rows(shots * bits), one(bits);
    std::mt19937 random(23);
    for (auto &value : input) value = std::uint8_t(random() % 3 == 0);
    gpu::Stream stream;
    gpu::Buffer<std::uint8_t> device_input, device_output;
    gpu::Buffer<gpu::SectorResult> device_records;
    device_input.reserve(input.size());
    device_output.reserve(rows.size());
    device_records.reserve(shots);
    device_input.upload(input.data(), input.size(), stream);
    stream.synchronize();
    std::size_t compared = 0;
    for (auto o : cells) {
        o.node_lane_mode = SectorNodeLaneMode::Force;
        gpu::SectorExecution execution{0, 256, true};
        execution.cooperative_threads = 128;
        gpu::SectorDecoderT<float> gpu(model, o, execution);
        gpu.batch_decode_flat(input, shots, reference);
        const auto expected = gpu.results();
        // A first-valid shot's repair count depends on when its paths stop, so it is compared only without one.
        const bool repairs_fixed = !o.stop_at_first_valid_path;
        std::size_t next = 0;
        const auto lean_run = [&](int calls) {
            for (int call = 0; call < calls; ++call, ++next) {
                gpu.batch_decode_flat(std::span<const std::uint8_t>(input.data() + next * checks, checks), 1, one);
                const auto &a = gpu.results()[0];
                const auto &b = expected[next];
                require(std::equal(one.begin(), one.end(), reference.begin() + std::ptrdiff_t(next * bits)) &&
                            a.valid == b.valid && a.route == b.route && a.cost == b.cost && a.path == b.path &&
                            a.checkpoint == b.checkpoint && (!repairs_fixed || a.repairs == b.repairs),
                        "lean calls: a batch-one call differs from the batch after a state-dirtying call");
                ++compared;
            }
        };
        lean_run(4);
        gpu.batch_decode_flat(input, shots, rows);
        require(rows == reference, "lean calls: a batch after batch-one calls differs from the first batch");
        lean_run(4);
        gpu.decode_device(device_input.data(), device_output.data(), device_records.data(), shots, stream, false);
        stream.synchronize();
        lean_run(4);
    }
    std::cout << "CUDA lean calls: " << compared << " batch-one calls equal to the batch\n";
}
// Row tiles (selector `row-tiles`, host only): every nonempty row of a path's order sits in exactly one tile;
// a tile's rows come from one dependence wave and share no column; its aligned subgroups (32, 16, 8, 4 lanes by
// degree, widest first; a lone row on 32) fit the task; and a wave takes the fewest tiles its subgroups' lanes
// allow, ceil(lanes / task threads).
static void row_tile_cases() {
    std::size_t tiles_checked = 0, multi_row = 0;
    for (const auto &model : {node_wave_model(), precision_degree_model(), hard_reweight_model(16, 64)})
        for (int sector = 0; sector < 2; ++sector) {
            const auto &graph = model->local_graph(sector);
            std::vector<int> order(std::size_t(graph.rows));
            std::iota(order.begin(), order.end(), 0);
            for (int reversed = 0; reversed < 2; ++reversed) {
                if (reversed) std::reverse(order.begin(), order.end());
                axis_layering::WaveDecomposition waves;
                std::vector<int> levels, opposite;
                axis_layering::build_wave_decomposition(graph.csr_ptr.data(), graph.csr_ind.data(), order,
                                                        graph.rows, graph.columns, waves, levels, opposite);
                std::vector<int> wave_of(std::size_t(graph.rows), 0);
                for (int wave = 1; wave <= waves.wave_count; ++wave)
                    for (int index = waves.wave_begin[wave]; index < waves.wave_begin[wave + 1]; ++index)
                        wave_of[std::size_t(waves.ordered[index])] = wave;
                const auto width_of = [&](int row, int edges) {  // the lanes of a row at that many edges a lane
                    const int degree = graph.csr_ptr[row + 1] - graph.csr_ptr[row];
                    return degree > 16 * edges ? 32 : degree > 8 * edges ? 16 : degree > 4 * edges ? 8 : 4;
                };
                for (int threads : {32, 64, 128, 512}) {
                    sector_detail::RowTiles cut;
                    sector_detail::append_row_tiles(graph, order, cut, threads);
                    const auto &rows = cut.rows;
                    // A lane takes two edges of its row, or three in a wave that the lanes do not hold at two.
                    std::vector<int> seen(std::size_t(graph.rows), 0), edges_of(std::size_t(waves.wave_count) + 1, 2),
                        lanes_of_wave(std::size_t(waves.wave_count) + 1, 0), tiles_of_wave(lanes_of_wave);
                    const auto lanes_at = [&](int wave) {
                        int lanes = 0;
                        for (int row = 0; row < graph.rows; ++row)
                            if (wave_of[std::size_t(row)] == wave && graph.csr_ptr[row + 1] > graph.csr_ptr[row])
                                lanes += width_of(row, edges_of[std::size_t(wave)]);
                        return lanes;
                    };
                    for (int wave = 1; wave <= waves.wave_count; ++wave) {
                        if (lanes_at(wave) > threads) edges_of[std::size_t(wave)] = 3;
                        lanes_of_wave[std::size_t(wave)] = lanes_at(wave);
                    }
                    for (std::size_t index = 0; index < cut.tiles.size(); ++index) {
                        const auto &tile = cut.tiles[index];
                        const int count = tile.count();
                        int lane = 0;
                        require(count > 0 && (count > 1 || tile.n32 == 1), "row tile: empty, or a lone row not on 32 lanes");
                        require(32 * tile.n32 + 16 * tile.n16 + 8 * tile.n8 + 4 * tile.n4 <= threads,
                                "row tile: subgroups exceed the task's lanes");
                        std::vector<int> columns;
                        const int wave = wave_of[std::size_t(rows[std::size_t(tile.first)].row)];
                        for (int k = 0; k < count; ++k) {
                            const auto [row, begin, degree, lanes] = rows[std::size_t(tile.first + k)];
                            require(begin == graph.csr_ptr[row] && begin + degree == graph.csr_ptr[row + 1],
                                    "row tile: a row's edges");
                            const int width = k < tile.n32 ? 32 : k < tile.n32 + tile.n16 ? 16
                                : k < tile.n32 + tile.n16 + tile.n8 ? 8 : 4;
                            require(wave_of[std::size_t(row)] == wave, "row tile: rows of two dependence waves");
                            require(count == 1 || width == width_of(row, edges_of[std::size_t(wave)]),
                                    "row tile: a row off its degree's subgroup");
                            require(lanes == width, "row tile: a row's lanes");
                            for (const int past = lane + width; lane < past; lane += 4)
                                require(cut.places[std::size_t(tile.places + lane / 4)] == k, "row tile: a lane off its row");
                            ++seen[std::size_t(row)];
                            for (int e = graph.csr_ptr[row]; e < graph.csr_ptr[row + 1]; ++e) columns.push_back(graph.csr_ind[e]);
                        }
                        for (; lane < threads; lane += 4)
                            require(cut.places[std::size_t(tile.places + lane / 4)] == sector_detail::RowTiles::kNoRow,
                                    "row tile: a lane past the rows");
                        std::sort(columns.begin(), columns.end());
                        require(std::adjacent_find(columns.begin(), columns.end()) == columns.end(),
                                "row tile: two rows share a column");
                        const bool last = index + 1 == cut.tiles.size() ||
                            wave_of[std::size_t(rows[std::size_t(cut.tiles[index + 1].first)].row)] != wave;
                        require(bool(tile.joins) == last, "row tile: the task joins inside a wave, or not at its end");
                        ++tiles_of_wave[std::size_t(wave)];
                        multi_row += count > 1;
                        ++tiles_checked;
                    }
                    for (int row = 0; row < graph.rows; ++row)
                        require(seen[std::size_t(row)] == (graph.csr_ptr[row + 1] > graph.csr_ptr[row] ? 1 : 0),
                                "row tile: a nonempty row missing or repeated");
                    for (int wave = 1; wave <= waves.wave_count; ++wave)
                        require(tiles_of_wave[std::size_t(wave)] ==
                                    (lanes_of_wave[std::size_t(wave)] + threads - 1) / threads,
                                "row tile: a wave takes more tiles than its lanes need");
                }
            }
        }
    require(tiles_checked && multi_row, "row tile cases checked no multi-row tile");
    std::cout << "CUDA row tiles: " << tiles_checked << " tiles (" << multi_row << " multi-row) one wave each\n";
}
// `preempt_only` (run preempt-work): the mixed-axis arrival cohorts alone, the Preempt
// instance under the tools at widths 32 and 128 (node waves).
static void hard_reweight_cases(bool bounded, bool preempt_only = false) {
    const auto model = hard_reweight_model(8, 30), large = hard_reweight_model(16, 64);
    // CUDA refuses what reweight_trajectories does not run, before any device work.
    const auto refuses = [&](const SectorOptions<float> &o, std::string_view reason) {
        std::string what;
        try { gpu::SectorDecoder::validate_preparation(model, o, gpu::SectorExecution{}); }
        catch (const std::exception &error) { what = error.what(); }
        require(what.find(reason) != std::string::npos, "CUDA hard_reweight refusal missing");
    };
    {
        auto o = hard_reweight_options<float>(2);
        o.prior_policy = SectorPriorPolicy::Feedback;
        o.path_message_precisions = {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int8};
        o.path_exchanges = {{SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, 0.75},
                            {SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, true, 0.75}};
        refuses(o, "require floating local state on every path");
        o.path_message_precisions.clear();
        o.path_exchanges = {{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, true, 0.75},
                            {SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75}};
        o.intervisit_repair = SectorIntervisitRepair::EveryVisit;
        refuses(o, "per-path policies do not combine with intervisit_repair");
    }
    // Hard cohorts: targets warm (sparse), dense, cold, no repair; mixed records; records alone.
    const auto hard = hard_reweight_options<float>(2);
    auto dense = hard; dense.hard_reweight_dense_install = true;
    auto cold = hard; cold.warm = false;
    auto none = hard; none.repair = SectorRepair::None;
    auto mixed = hard_reweight_options<float>(4);
    mixed.prior_policy = SectorPriorPolicy::Feedback;
    mixed.interface_rule = SectorInterfaceRule::MinSum;
    mixed.path_exchanges = {{SectorPriorPolicy::Feedback, SectorInterfaceRule::MinSum, true, 0.75},
                            {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, 0.75},
                            {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, false, 0.5},
                            {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, 1.0}};
    // An exact (lane) launch whose records also run the min-sum rule, warm and cold.
    auto lane = hard_reweight_options<float>(4);
    lane.prior_policy = SectorPriorPolicy::Feedback;
    lane.exact_math = SectorExactMath::Lane;
    lane.path_exchanges = {{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, true, 0.75},
                           {SectorPriorPolicy::Feedback, SectorInterfaceRule::MinSum, true, 0.75},
                           {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, 0.5},
                           {SectorPriorPolicy::Feedback, SectorInterfaceRule::MinSum, false, 0.75}};
    auto records = mixed;
    records.path_exchanges = {{SectorPriorPolicy::Feedback, SectorInterfaceRule::MinSum, true, 0.75},
                              {SectorPriorPolicy::Feedback, SectorInterfaceRule::MinSum, false, 0.75}};
    records.paths = 2;
    auto first = hard_reweight_options<float>(3);
    first.stop_at_first_valid_path = true;
    auto vertical = hard; vertical.axis = SectorAxis::Vertical; vertical.repair = SectorRepair::SectorOsd;
    auto f64 = hard_reweight_options<double>(2);
    f64.interface_rule = SectorInterfaceRule::MinSum;
    f64.prior_policy = SectorPriorPolicy::Feedback;
    f64.repair = SectorRepair::SectorOsd;
    f64.path_exchanges = {{SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, 0.75},
                          {SectorPriorPolicy::Feedback, SectorInterfaceRule::MinSum, true, 0.75}};
    // Path-order arrival at K = 1 on a mixed-axis soft/hard cohort (two horizontal, two vertical paths): the
    // Preempt instance, whose vertical visits leave a decided shot early, equals the CPU, plain and on node waves.
    auto preempt = mixed;
    preempt.stop_at_first_valid = true;
    preempt.correction_limit = 1;
    preempt.arrival_cutoff = true;
    preempt.path_axes = {SectorAxis::Horizontal, SectorAxis::Horizontal, SectorAxis::Vertical, SectorAxis::Vertical};
    auto preempt_waves = preempt; preempt_waves.node_lane_mode = SectorNodeLaneMode::Force;
    if (preempt_only || !bounded) {
        hard_reweight_case(model, preempt, 32);
        hard_reweight_case(model, preempt_waves, 128);
        if (preempt_only) return;
    }
    hard_reweight_case(model, hard, 32);
    hard_reweight_case(model, mixed, 128);
    hard_reweight_case(model, lane, 64);
    // Same Exact and MinSum feedback and hard records, without work capture, on both floating owners.
    auto lane_waves = lane;
    lane_waves.node_lane_mode = SectorNodeLaneMode::Force;
    hard_reweight_case(model, lane_waves, 128, false);
    {
        // A 32-thread owner needs the inverse map when its one-shot entry runs at 512 threads.
        // Exercise the same nonzero target at the configured width after disabling that entry.
        gpu::SectorExecution execution{0, 1, true};
        execution.cooperative_threads = 32;
        execution.collect_statistics = false;
        gpu::SectorDecoder device(model, lane_waves, execution);
        const auto capacity = device.path_capacity();
        const int width = capacity.task_threads == 512 && capacity.rounds <= 2 ? 512 : 32;
        std::vector<std::uint8_t> target(model->detector_count()), bits(model->input_parent_count());
        target.front() = 1;
        for (int expected : {width, 32}) {
            require(device.launch_task_threads(1) == expected, "Exact exchange task width differs from admission");
            device.batch_decode_flat(target, 1, bits);
            check_sector_cpu_shot(model, lane_waves, target, bits, device.results().front());
            gpu::sector_no_batch_one_probe(device);
        }
        std::cout << "CUDA Exact exchange: 32-thread owner, one-shot width " << width << " and configured width 32\n";
    }
    if (!bounded) {
        auto wide = hard_reweight_options<double>(lane_waves.paths);
        wide.prior_policy = lane_waves.prior_policy;
        wide.path_exchanges = lane_waves.path_exchanges;
        wide.node_lane_mode = SectorNodeLaneMode::Force;
        hard_reweight_case(model, wide, 128, false);
    }
    // The presets' shape: three passes give each hard path one pause, which a path whose local proof already
    // certifies the source row skips (PathExchanges::sole_pause); with and without the history plane and waves.
    auto sole = hard_reweight_options<float>(8);
    sole.passes = 3;
    sole.iterations_per_pass = {1, 2, 4};
    sole.prior_policy = SectorPriorPolicy::Feedback;
    sole.interface_rule = SectorInterfaceRule::Exact;
    sole.layered = true;
    sole.stop_at_first_valid = true;
    for (int path = 0; path < 8; ++path)
        sole.path_exchanges.push_back(path % 2
            ? SectorPathExchange{SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, 0.75}
            : SectorPathExchange{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, true, 0.75});
    auto sole_history = sole; sole_history.llr_history = LlrHistoryMode::RoundMinimum;
    hard_reweight_case(model, sole, 128);
    hard_reweight_case(large, sole_history, 128);
    if (!bounded) {
        auto sole_waves = sole_history; sole_waves.node_lane_mode = SectorNodeLaneMode::Force;
        hard_reweight_case(large, sole_waves, 128);
        hard_reweight_case(model, sole, 32);
    }
    // The round-minimum history plane under the mixed soft/hard cohort: every repair reads it (not in the
    // bounded panel; `logical-sector-sanitize` covers the plane there).
    auto history = mixed; history.llr_history = LlrHistoryMode::RoundMinimum;
    if (!bounded) {
        hard_reweight_case(model, history, 128);
        hard_reweight_case(large, hard, 32);
        auto waves = hard; waves.node_lane_mode = SectorNodeLaneMode::Force;
        hard_reweight_case(model, waves, 128);
        auto history_waves = history; history_waves.node_lane_mode = SectorNodeLaneMode::Force;
        hard_reweight_case(model, history_waves, 128);
        hard_reweight_case(model, hard, 64);
        hard_reweight_case(model, dense, 32);
        hard_reweight_case(model, cold, 32);
        hard_reweight_case(model, none, 32);
        hard_reweight_case(large, lane, 32);
        hard_reweight_case(model, records, 32);
        hard_reweight_case(model, first, 32);
        hard_reweight_case(model, vertical, 32);
        hard_reweight_case(model, f64, 32);
        hard_reweight_case(large, mixed, 32);
        hard_reweight_case(large, dense, 64);
    }
    // proof = logical_sector: logical calls against the CPU, both sectors' auxiliary solves included.
    auto logical = hard_reweight_options<float>(2);
    logical.proof = SectorProof::LogicalSector;
    logical.joint_repair = false;  // the CPU twin has none
    gpu::SectorExecution execution{0, 64, true};
    gpu::SectorDecoder::validate_preparation(model, logical, execution);
    auto scalar = logical; scalar.backend_cap = runtime::CpuSimdBackend::Scalar; scalar.force_lane_width = 1;
    scalar.cuda_twin = true;  // the CPU twin runs every path, as the CUDA owner does (no unique-optimum exit)
    ldpc::SectorDecoder<float> cpu(model, scalar);
    gpu::SectorDecoder decoder(model, logical, execution);
    const std::size_t shots = 256;
    std::vector<std::uint8_t> syndromes(shots * 8), bits(shots);
    for (std::size_t shot = 0; shot < shots; ++shot)
        for (int d = 0; d < 8; ++d)
            syndromes[shot * 8 + std::size_t(d)] = std::uint8_t((shot >> d) & 1U);
    decoder.batch_decode_flat(syndromes, shots, bits, true);
    std::uint64_t valid = 0;
    for (std::size_t shot = 0; shot < shots; ++shot) {
        const auto want = cpu.decode_logical(detail::SyndromeView(syndromes.data() + shot * 8, 8));
        const auto &e = cpu.last_result();
        const auto &a = decoder.results()[shot];
        require(want.size() == 1 && want[0] == bits[shot] && e.valid == a.valid && e.route == a.route &&
                    e.cost == a.cost && e.path == a.path && e.cycle == a.checkpoint &&
                    // A shot that ends with a whole-syndrome candidate solves its hard paths' source rows alone.
                    std::uint64_t(a.repairs) == (a.valid && !a.sector_only ? cpu.counters().auxiliary_repairs
                                                                           : cpu.counters().sector_repairs),
                "CPU/GPU hard_reweight logical-sector payload mismatch");
        valid += a.valid;
    }
    require(valid > 0, "hard_reweight logical-sector cohort proved nothing");
}

// The zero row: a joined all-zero shot is launched once and republished, physical and logical apart; a nonzero
// shot between two of them launches and leaves the kept answer; an owner collecting statistics launches every call.
// Under lsd_refine a republished call reads the proving call's refinement counts.
static void zero_row_cases() {
    const auto model = hard_reweight_model(8, 30);
    for (const int refine : {0, 16}) {
        auto options = hard_reweight_options<float>(2);
        options.lsd.lsd_refine = std::int16_t(refine);
        const auto counts = [](const lsd_detail::RefineTotals &t) {
            return std::array<std::uint64_t, 7>{t.solves, t.shots, t.admissions, t.witnesses, t.moves, t.arena_full,
                                                t.arena_full_shots};
        };
        const std::size_t checks = std::size_t(model->detector_count());
        std::vector<std::uint8_t> zero(checks), other(checks);
        other[0] = other[3] = 1;
        const auto same = [](const gpu::SectorResult &a, const gpu::SectorResult &b) {
            return a.valid == b.valid && a.route == b.route && a.cost == b.cost && a.path == b.path &&
                   a.checkpoint == b.checkpoint && a.repairs == b.repairs && a.paths_started == b.paths_started;
        };
        for (const bool statistics : {false, true}) {
            gpu::SectorExecution execution{0, 64, true};
            execution.collect_statistics = statistics;
            gpu::SectorDecoder decoder(model, options, execution);
            for (const bool logical : {false, true}) {
                const std::size_t width =
                    std::size_t(logical ? model->observable_count() : model->input_parent_count());
                std::vector<std::uint8_t> first(width, 2), again(width, 2), between(width, 2);
                decoder.batch_decode_flat(zero, 1, first, logical);
                const auto record = decoder.results()[0];
                const auto kept = counts(decoder.refine_counts());
                require(record.valid, "the all-zero shot was not proved");
                auto launches = decoder.graph_launches();
                decoder.batch_decode_flat(zero, 1, again, logical);
                require(again == first && same(decoder.results()[0], record),
                        "a repeated all-zero shot changed its answer");
                require((decoder.graph_launches() == launches) == !statistics,
                        "the zero row launched, or statistics replayed");
                require(counts(decoder.refine_counts()) == kept,
                        "a repeated all-zero shot changed its refinement counts");
                decoder.batch_decode_flat(other, 1, between, logical);
                launches = decoder.graph_launches();
                std::fill(again.begin(), again.end(), std::uint8_t(2));
                decoder.batch_decode_flat(zero, 1, again, logical);
                require(again == first && same(decoder.results()[0], record) &&
                            (decoder.graph_launches() == launches) == !statistics &&
                            counts(decoder.refine_counts()) == kept,
                        "the zero row after another shot changed its answer");
            }
        }
    }
    std::cout << "CUDA sector zero row: physical and logical answers republished without a launch, at lsd_refine 0 "
                 "and 16\n";
}

// Vertical paths take the cached column tiles on every executor, Off included. One model, plain and with each
// kind of rewritten sector, runs every executor in every local format at both physical precisions against the
// CPU (run_launch also proves each published candidate on the original syndrome).
template <typename Real>
static void vertical_off_cases() {
    for (int graph = 0; graph < 3; ++graph) {
        SectorRewriteOptions rewrite;
        rewrite.max_row_xors = graph == 1 ? 3 : 0;
        rewrite.max_bicliques = graph == 2 ? 3 : 0;
        const auto model = std::make_shared<SectorModel>(rewrite_fixture_input(), SectorDecomposition::Parent, rewrite);
        require(graph == 0 || model->rewrite_plan(0).active(), "vertical Off fixture lost its rewrite");
        for (const auto format : precision_formats())
            // Executors: cost selection, ordered prefix, concurrent wide launch, static seven-shot chunks,
            // intervisit repair.
            for (int executor = 0; executor < 5; ++executor) {
                // The float64 owner runs the float local store.
                if (std::is_same_v<Real, double> && format != SerialEnsembleMessagePrecision::Float) continue;
                auto options = executor == 4 ? intervisit_options<Real>() : SectorOptions<Real>{};
                options.axis = SectorAxis::Vertical;
                options.node_lane_mode = SectorNodeLaneMode::Off;
                options.paths = 3;
                options.message_precision = format;
                options.message_frac_bits = precision_fraction(format, graph + executor);
                if (executor == 4) {
                    options.intervisit_repair = SectorIntervisitRepair::EveryVisit;
                } else {
                    // At double run_launch compares MinSum with a literal recurrence of fixed visit
                    // semantics; Exact compares with the maintained scalar decoder.
                    options.interface_rule = std::is_same_v<Real, float> ? SectorInterfaceRule::MinSum
                                                                         : SectorInterfaceRule::Exact;
                    options.repair = executor == 1 ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
                    options.stop_at_first_valid_path = executor != 0;
                    options.stop_at_first_valid = false;
                    options.passes = 6;
                    options.iterations_per_sector = 3;
                }
                try {
                    run_launch(model, options, true, 32, 33, false, executor == 2 ? 4096 : 7);
                } catch (const std::exception&) {
                    std::cerr << "vertical Off cell: precision=" << sizeof(Real) * 8 << " graph=" << graph
                              << " format=" << int(format) << " executor=" << executor << '\n';
                    throw;
                }
            }
    }
    std::cout << "vertical Off executors: precision=" << sizeof(Real) * 8 << " 3 graphs x "
              << (std::is_same_v<Real, double> ? 1 : precision_formats().size()) << " formats x 5 executors passed\n";
}

// Automatic mixed storage must retain its larger computational layout when a
// smaller joined call prepares transport. Test the warm borrowed route before
// a larger joined call could recompute that layout.
template <typename Real>
static void auto_owner_replay_case() {
    const auto model = intervisit_model();
    auto options = intervisit_options<Real>();
    options.paths = 3;
    options.repair = SectorRepair::SectorOsd;
    options.path_message_precisions = {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16};
    options.path_message_frac_bits = {0, 2, 6};
    options.path_min_sum_normalizations = {Real(1), Real(.5), Real(.75)};
    options.explicit_axes = {SectorAxis::Horizontal, SectorAxis::Vertical, SectorAxis::Vertical,
                            SectorAxis::Horizontal, SectorAxis::Horizontal, SectorAxis::Vertical};
    options.explicit_orders = {{0}, {0,1}, {0,1}, {0}, {0}, {0,1}};
    options.path_visit_options = {{2,1,0}, {4,2,1}, {3,2,0}};
    float64_float_store(options);
    options.node_lane_mode = SectorNodeLaneMode::Force;
    gpu::SectorExecution execution;
    execution.chunk_shots = 0; execution.stream_chunks = true;
    execution.cooperative_threads = 64;
    execution.repair_workspace_budget_bytes = 8U * 1024U * 1024U;
    gpu::SectorDecoderT<Real>::validate_preparation(model, options, execution);
    auto scalar = options;
    scalar.node_lane_mode = SectorNodeLaneMode::Off;
    scalar.backend_cap = runtime::CpuSimdBackend::Scalar; scalar.force_lane_width = 1;
    scalar.cuda_twin = true;
    ldpc::SectorDecoder<Real> cpu(model, scalar);
    const auto checks = std::size_t(model->detector_count());
    const auto bits = std::size_t(model->input_parent_count()), logs = std::size_t(model->observable_count());
    gpu::AllocationAudit audit;
    std::size_t count = 0;
    {
        gpu::SectorDecoderT<Real> owner(model, options, execution);
        count = owner.execution().chunk_shots;
        require(count > 1, "automatic mixed replay requires a chunk and tail");
        std::vector<std::uint8_t> target((count + 1) * checks);
        for (std::size_t shot = 0; shot <= count; ++shot)
            for (std::size_t d = 0; d < checks; ++d)
                target[shot * checks + d] = std::uint8_t(((shot % count) % 4 >> d) & 1U) ^ model->syndrome_shift()[d];
        gpu::Stream stream;
        gpu::Buffer<std::uint8_t> input, output;
        gpu::Buffer<gpu::SectorResult> metadata;
        input.upload(target.data(), target.size(), stream);
        output.reserve(count * std::max(bits, logs)); metadata.reserve(count);
        stream.synchronize();
        std::vector<std::uint8_t> expected[2];
        std::vector<gpu::SectorResult> records[2];
        const auto borrowed = [&](bool logical, bool warm) {
            const auto width = logical ? logs : bits;
            std::vector<std::uint8_t> actual(count * width);
            std::vector<gpu::SectorResult> result(count);
            const auto allocations = audit.attempts, generation = owner.workspace_generation();
            owner.decode_device(input.data(), output.data(), metadata.data(), count, stream, logical);
            output.download(actual.data(), actual.size(), stream);
            metadata.download(result.data(), result.size(), stream);
            int error = -1;
            gpu::check(cudaMemcpyAsync(&error, owner.device_error(), sizeof(error), cudaMemcpyDeviceToHost, stream), "automatic mixed borrowed error");
            stream.synchronize();
            require(!error, "automatic mixed borrowed numerical error");
            if (warm) {
                require(audit.attempts == allocations && owner.workspace_generation() == generation,
                        "automatic mixed borrowed replay allocated or invalidated readiness");
                require(actual == expected[logical], "joined1 changed the retained mixed computational layout");
                for (std::size_t shot = 0; shot < count; ++shot)
                    require(same_result(result[shot], records[logical][shot]), "automatic mixed borrowed metadata changed");
            } else {
                std::size_t repairs = 0;
                for (std::size_t shot = 0; shot < count; ++shot) {
                    const auto row = std::span<const std::uint8_t>(target).subspan(shot * checks, checks);
                    const auto canonical = logical ? cpu.decode_logical(row) : cpu.decode(row);
                    const auto& e = cpu.last_result(); const auto& a = result[shot];
                    require(std::equal(canonical.begin(), canonical.end(), actual.begin() + shot * width) &&
                                a.valid == e.valid && a.route == e.route && a.path == e.path &&
                                a.checkpoint == e.cycle && a.cost == e.cost && a.paths_started == options.paths &&
                                std::uint64_t(a.repairs) == cpu.counters().sector_repairs,
                            "automatic mixed borrowed differs from maintained CPU oracle");
                    repairs += a.repairs;
                    const auto physical = cpu.decode(row);
                    std::vector<std::uint8_t> parent(model->parent_count());
                    for (int p = 0; p < model->parent_count(); ++p) parent[p] = physical[model->original_index()[p]];
                    require(!a.valid || model->verify_syndrome(parent.data(), row.data()), "automatic mixed original-H proof differs");
                }
                require(repairs > 0, "automatic mixed replay did not exercise intervisit repair");
                expected[logical] = std::move(actual); records[logical] = std::move(result);
            }
        };
        borrowed(false, false); borrowed(true, false);
        for (bool logical : {false, true}) {
            const auto width = logical ? logs : bits;
            for (auto shots : {std::size_t(1), count, count + 1}) {
                std::vector<std::uint8_t> actual(shots * width);
                owner.decode_batch(std::span<const std::uint8_t>(target).first(shots * checks), shots, actual, logical);
                for (std::size_t shot = 0; shot < shots; ++shot) {
                    const auto original = shot % count;
                    require(std::equal(actual.begin() + shot * width, actual.begin() + (shot + 1) * width,
                                       expected[logical].begin() + original * width), "automatic mixed joined payload changed");
                    require(same_result(owner.results()[shot], records[logical][original]), "automatic mixed joined metadata changed");
                }
                if (shots == 1) borrowed(logical, true);
                const auto allocations = audit.attempts, captures = owner.graph_captures();
                const auto previous = actual;
                owner.decode_batch(std::span<const std::uint8_t>(target).first(shots * checks), shots, actual, logical);
                require(actual == previous && audit.attempts == allocations && owner.graph_captures() == captures,
                        "automatic mixed warm joined call changed bits, allocated or recaptured");
                for (std::size_t shot = 0; shot < shots; ++shot)
                    require(same_result(owner.results()[shot], records[logical][shot % count]), "automatic mixed warm joined metadata changed");
            }
        }
    }
    require(!audit.live_bytes && audit.allocations == audit.frees && !audit.allocation_errors && !audit.free_errors,
            "automatic mixed replay owner/caller Buffer lifetime leaked");
    std::cout << "automatic mixed owner replay precision=" << sizeof(Real) * 8 << " C=" << count
              << " physical/logical borrowedC/joined1/borrowedC/joinedC/tail/warm passed\n";
}

// Keep the detailed failure-site census in the private qualification caller.
// This maintained control fails the last device preparation allocation after
// earlier frames/children grew, then retries the same explicit owner.
template <typename Real>
static void explicit_recovery_case(int children = 2) {
    auto model = sector_multipass_reference::models()[2];
    if (children == 1) {
        auto input = fixture(37, false);
        std::fill(input.detector_sector.begin(), input.detector_sector.end(), std::uint8_t(0));
        model = std::make_shared<SectorModel>(std::move(input));
    }
    auto options = mixed_storage_options<Real>(*model,
        children ? SectorRepair::SectorOsd : SectorRepair::None, false, true);
    float64_float_store(options);
    options.node_lane_mode = SectorNodeLaneMode::Force;
    gpu::SectorExecution execution;
    execution.chunk_shots = 5; execution.stream_chunks = true;
    execution.cooperative_threads = 128;
    execution.repair_workspace_budget_bytes = 8U * 1024U * 1024U;
    gpu::SectorDecoderT<Real>::validate_preparation(model, options, execution);
    constexpr std::size_t shots = 5;
    const auto checks = std::size_t(model->detector_count());
    const auto bits = std::size_t(model->input_parent_count());
    const auto logs = std::size_t(model->observable_count());
    std::vector<std::uint8_t> targets(shots * checks);
    for (std::size_t shot = 0; shot < shots; ++shot)
        for (std::size_t d = 0; d < checks; ++d)
            targets[shot * checks + d] = model->syndrome_shift()[d] ^
                std::uint8_t(((shot % 2 ? mixed_late_repair_masks[2][1] : mixed_late_repair_masks[2][0]) >> d) & 1U);
    std::vector<std::uint8_t> expected(shots * bits), output(expected.size());
    std::vector<gpu::SectorResult> expected_results;
    std::size_t attempts = 0;
    {
        gpu::AllocationAudit audit;
        {
            gpu::SectorDecoderT<Real> reference(model, options, execution);
            reference.decode_batch(targets, shots, expected);
            attempts = audit.attempts;
            expected_results = reference.results();
            require(bool(reference.repair_worker_slot_limit(0)) == (children > 0) &&
                    bool(reference.repair_worker_slot_limit(1)) == (children > 1),
                    "explicit recovery did not prepare the requested child inventory");
            if (children == 2)
                require(std::any_of(expected_results.begin(), expected_results.end(),
                            [](const auto& result) { return result.valid && result.repairs > 0; }),
                        "explicit recovery fixture never completed repair");
        }
        require(attempts > 2 && !audit.live_bytes && audit.allocations == audit.frees && !audit.free_errors,
                "explicit recovery reference did not prepare or release Buffer storage");
    }
    auto scalar = options;
    scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
    scalar.cuda_twin = true;
    scalar.force_lane_width = 1; scalar.node_lane_mode = SectorNodeLaneMode::Off;
    ldpc::SectorDecoder<Real> cpu(model, scalar);
    std::vector<std::uint8_t> expected_logical(shots * logs);
    for (std::size_t shot = 0; shot < shots; ++shot) {
        const auto target = std::span<const std::uint8_t>(targets).subspan(shot * checks, checks);
        const auto physical = cpu.decode(target);
        const auto& e = cpu.last_result(); const auto& a = expected_results[shot];
        require(std::equal(physical.begin(), physical.end(), expected.begin() + shot * bits) &&
                    a.valid == e.valid && a.route == e.route && a.path == e.path &&
                    a.cost == e.cost && a.checkpoint == e.cycle && a.paths_started == options.paths &&
                    std::uint64_t(a.repairs) == cpu.counters().sector_repairs,
                "explicit recovery reference differs from maintained CPU proof/repair metadata");
        std::vector<std::uint8_t> parent(model->parent_count());
        for (int p = 0; p < model->parent_count(); ++p)
            parent[p] = physical[model->original_index()[p]];
        require(!a.valid || model->verify_syndrome(parent.data(), target.data()),
                "explicit recovery reference failed original-parent proof");
        const auto logical = cpu.decode_logical(target);
        std::copy(logical.begin(), logical.end(), expected_logical.begin() + shot * logs);
    }
    gpu::AllocationAudit audit(attempts - 1);
    {
        gpu::SectorDecoderT<Real> owner(model, options, execution);
        const auto initial = audit.live_bytes, generation = owner.workspace_generation();
        const auto allocations = audit.allocations;
        bool refused = false;
        try { owner.decode_batch(targets, shots, output); }
        catch (const std::bad_alloc&) { refused = true; }
        require(refused && audit.allocations > allocations && audit.live_bytes <= initial &&
                    audit.live_bytes == owner.device_owned_bytes() &&
                    owner.workspace_generation() > generation,
                "explicit failure retained grown device storage or stale preparation");
        // Rollback releases replacements; it does not restore old pointers.
        for (auto count : {std::size_t(1), shots}) {
            owner.decode_batch(std::span<const std::uint8_t>(targets).first(count * checks),
                               count, std::span<std::uint8_t>(output).first(count * bits));
            require(std::equal(output.begin(), output.begin() + count * bits, expected.begin()),
                    "same-owner explicit recovery changed physical output");
            for (std::size_t shot = 0; shot < count; ++shot)
                require(same_result(owner.results()[shot], expected_results[shot]),
                        "same-owner explicit recovery changed full native metadata");
        }
        std::vector<std::uint8_t> logical(shots * logs);
        owner.decode_batch(targets, shots, logical, true);
        require(logical == expected_logical, "explicit recovery changed logical output");
        const auto warm = audit.attempts, captures = owner.graph_captures();
        owner.decode_batch(targets, shots, output);
        require(output == expected && audit.attempts == warm && owner.graph_captures() == captures,
                "recovered explicit warm call allocated or recaptured");
        for (std::size_t shot = 0; shot < shots; ++shot)
            require(same_result(owner.results()[shot], expected_results[shot]),
                    "recovered explicit warm metadata changed");
    }
    require(!audit.live_bytes && audit.allocations == audit.frees && !audit.free_errors,
            "explicit recovery owner leaked Buffer storage");
    std::cout << "explicit mixed recovery precision=" << sizeof(Real) * 8
              << " children=" << children << " C=5 failure_at=" << attempts - 1 << " smaller/full/logical/warm passed\n";
}

// Eight paths of 6,000 degree-three parents, used to exercise a binding memory budget.
static SectorModelInput heavy_fixture() {
    std::mt19937 rng(4099);
    SectorModelInput in;
    in.detector_count = 800;
    in.observable_count = 2;
    for (int d = 0; d < in.detector_count; ++d) in.detector_sector.push_back(std::uint8_t(d & 1));
    in.parent_det_ptr.push_back(0);
    in.parent_obs_ptr.push_back(0);
    for (int j = 0; j < 6000; ++j) {
        in.probabilities.push_back(.001 + (rng() % 100) / 5000.);
        for (int k = 0; k < 3; ++k) in.parent_det_ind.push_back(int(rng() % unsigned(in.detector_count)));
        if (j % 7 == 0) in.parent_obs_ind.push_back(j % 2);
        in.parent_det_ptr.push_back(int(in.parent_det_ind.size()));
        in.parent_obs_ptr.push_back(int(in.parent_obs_ind.size()));
    }
    return in;
}
static SectorOptions<float> k1_options(int paths) {
    SectorOptions<float> options;
    options.paths = paths;
    options.interface_rule = SectorInterfaceRule::MinSum;
    options.stop_at_first_valid = true;
    options.stop_at_first_valid_path = false;
    options.correction_limit = 1;
    return options;
}
// An omitted chunk is max(floor, c*), c* the largest chunk up to the pre-cap whose complete owner (its
// own growth_bytes from cold) fits the owner budget the record holds. The pre-cap is the chunk of the full rate or
// what the memory holds; on the tiny fixture it is the largest chunk.
static void automatic_chunk_rule_cases() {
    const auto tiny = std::make_shared<SectorModel>(fixture(19, false));
    const auto heavy = std::make_shared<SectorModel>(heavy_fixture());
    SectorOptions<float> prefix;
    prefix.paths = 8;
    prefix.interface_rule = SectorInterfaceRule::MinSum;
    std::size_t bound = 0, priced_budgets = 0;
    for (const auto &model : {tiny, heavy})
        for (const auto &options : {prefix, k1_options(8)}) {
            gpu::SectorExecution execution{0, 0};
            if (model == heavy) {
                // The heavy fixture binds the device's automatic budget unless the card holds the chunk of the full
                // rate; there a budget priced at 256 shots of the same owner binds it instead.
                gpu::SectorDecoderT<float> automatic(model, options, execution);
                if (automatic.execution().chunk_shots == automatic.automatic_chunk_record().pre_cap) {
                    gpu::SectorDecoderT<float> priced(model, options, gpu::SectorExecution{0, 256});
                    execution.memory_budget_bytes = priced.growth_bytes(256, true);
                    ++priced_budgets;
                }
            }
            gpu::SectorDecoderT<float> owner(model, options, execution);
            const auto &r = owner.automatic_chunk_record();
            const auto chunk = owner.execution().chunk_shots;
            const bool stream = owner.execution().stream_chunks;
            require(r.chunk == chunk && owner.floor_chunk() == r.floor && r.floor >= 1 && r.floor <= chunk &&
                        chunk <= r.pre_cap && r.pre_cap <= 65535,
                    "the automatic chunk record is inconsistent");
            require(chunk == r.floor || owner.growth_bytes(chunk, true, stream) <= r.owner_budget,
                    "the automatic chunk exceeds its owner budget");
            require(chunk == r.pre_cap || owner.growth_bytes(chunk + 1, true, stream) > r.owner_budget,
                    "a larger chunk fits the owner budget");
            if (model == tiny) require(chunk == 65535, "the tiny fixture did not resolve the largest chunk");
            else {
                require(!execution.memory_budget_bytes || r.owner_budget == execution.memory_budget_bytes,
                        "the owner changed the priced budget");
                bound += chunk < 65535;
            }
        }
    require(bound == 2, "the automatic or priced budget did not cap both heavy configurations");
    std::cout << "automatic-chunk-rule: tiny and budget-bound owners resolve max(floor, c*); " << bound
              << " heavy owners budget-bound, " << priced_budgets << " of them by a priced budget\n";
}
// Physical bytes, logical bytes and per-shot selection of one batch through one owner.
struct ChunkDecode {
    std::vector<std::uint8_t> bits, logical;
    std::vector<gpu::SectorResult> results;
};
static ChunkDecode chunk_decode(const std::shared_ptr<const SectorModel> &model, const SectorOptions<float> &options,
                                gpu::SectorExecution execution, const std::vector<std::uint8_t> &input) {
    const auto checks = std::size_t(model->detector_count()), shots = input.size() / checks;
    gpu::SectorDecoderT<float> owner(model, options, execution);
    ChunkDecode out{std::vector<std::uint8_t>(shots * std::size_t(model->input_parent_count())),
                    std::vector<std::uint8_t>(shots * std::size_t(model->observable_count())), {}};
    owner.batch_decode_flat(input, shots, out.bits);
    out.results = owner.results();
    owner.batch_decode_flat(input, shots, out.logical, true);
    return out;
}
static void require_same_decode(const ChunkDecode &a, const ChunkDecode &b, const char *message) {
    bool same = a.bits == b.bits && a.logical == b.logical && a.results.size() == b.results.size();
    for (std::size_t shot = 0; same && shot < a.results.size(); ++shot) {
        const auto &x = a.results[shot], &y = b.results[shot];
        same = x.valid == y.valid && x.route == y.route && x.cost == y.cost && x.path == y.path &&
               x.checkpoint == y.checkpoint;
    }
    require(same, message);
}
// A larger chunk only moves a launch between forms that decode alike: a full chunk and a tail on
// opposite sides of the ordered-prefix threshold, each equal to a 257-shot owner.
static void automatic_chunk_launch_cases() {
    const auto model = std::make_shared<SectorModel>(fixture(19, false));
    const auto checks = std::size_t(model->detector_count());
    const auto batch = [&](std::size_t shots) {
        std::vector<std::uint8_t> input(shots * checks);
        std::mt19937 random(9173);
        for (auto &bit : input) bit = std::uint8_t(random() % 3 == 0);
        return input;
    };
    const gpu::SectorExecution reference{0, 257};
    SectorOptions<float> prefix;
    prefix.paths = 8;
    prefix.interface_rule = SectorInterfaceRule::MinSum;
    {
        const std::size_t full = 4096;
        gpu::SectorDecoderT<float> owner(model, prefix, gpu::SectorExecution{0, full});
        const auto tail = sector_detail::largest_fitting(1, full - 1, [&](std::size_t t) { return !owner.ordered_prefix(t); });
        require(owner.ordered_prefix(full) && !owner.ordered_prefix(tail) && owner.ordered_prefix(tail + 1),
                "the prefix recipe does not straddle the all-paths threshold");
        std::cout << "automatic-chunk-launch: prefix full " << full << ", all-paths tail " << tail << "\n";
        const auto input = batch(2 * full + tail);
        require_same_decode(chunk_decode(model, prefix, gpu::SectorExecution{0, full}, input),
                            chunk_decode(model, prefix, reference, input),
                            "a prefix chunk and an all-paths tail decode unlike a 257-shot owner");
    }
    // The repair lift runs a 128-thread CTA a problem below the multiprocessor count (one-shot
    // chunks) and a warp a problem above it (the 257-shot owner): the per-path repair and the rows alike.
    int sms = 0;
    require(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess && sms > 3 && sms <= 257,
            "the lift-width recipe needs 3 < multiprocessors <= 257");
    // Two cases. The rewrite fixture with random syndromes, whose lifts flip many groups. A chain
    // of 256 detectors (a parent on one detector, two of a sector, or one of each sector): more
    // than 128 parents and groups a sector, so every warp of the wide CTA has work, and targets of
    // a few parents' detectors, so each is solvable. The lift never reads the boundary slot
    // residual[groups] (a forest root, skipped by the peel, past every proof index): its zeroing
    // in finish_repair is not observable.
    std::vector<std::pair<std::shared_ptr<const SectorModel>, std::vector<std::uint8_t>>> cases;
    {
        auto rewrite = std::make_shared<SectorModel>(rewrite_fixture_input(), SectorDecomposition::Parent,
                                                     SectorRewriteOptions{});
        std::vector<std::uint8_t> targets(300 * std::size_t(rewrite->detector_count()));
        std::mt19937 random(9173);
        for (auto &bit : targets) bit = std::uint8_t(random() % 2);
        cases.emplace_back(rewrite, std::move(targets));
    }
    SectorModelInput chain;
    chain.detector_count = 256;
    chain.observable_count = 1;
    for (int d = 0; d < chain.detector_count; ++d) chain.detector_sector.push_back(std::uint8_t(d & 1));
    chain.parent_det_ptr = chain.parent_obs_ptr = {0};
    std::mt19937 random(9173);
    for (int d = 0; d < chain.detector_count; ++d)
        for (int step : {0, 1, 2}) {
            if (d + step >= chain.detector_count) continue;
            chain.probabilities.push_back(.02 + (random() % 100) / 1000.);
            chain.parent_det_ind.push_back(d);
            if (step) chain.parent_det_ind.push_back(d + step);
            if (d % 16 == 0 && step == 2) chain.parent_obs_ind.push_back(0);
            chain.parent_det_ptr.push_back(int(chain.parent_det_ind.size()));
            chain.parent_obs_ptr.push_back(int(chain.parent_obs_ind.size()));
        }
    const auto repaired = std::make_shared<SectorModel>(chain);
    require(repaired->parent_count() > 512 && repaired->group_count() > 2 * 128,
            "the lift-width chain no longer fills the wide CTA");
    const auto rows = std::size_t(repaired->detector_count());
    std::vector<std::uint8_t> targets(300 * rows);
    for (std::size_t shot = 0; shot < 300; ++shot)
        for (int error = 0; error < 2 + int(shot % 12); ++error) {
            const auto parent = std::size_t(random() % unsigned(chain.probabilities.size()));
            for (int e = chain.parent_det_ptr[parent]; e < chain.parent_det_ptr[parent + 1]; ++e)
                targets[shot * rows + std::size_t(chain.parent_det_ind[std::size_t(e)])] ^= 1;
        }
    cases.emplace_back(repaired, std::move(targets));
    for (const auto &[model, input] : cases)
    for (const bool first_valid : {false, true}) {
        SectorOptions<float> options;
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.stop_at_first_valid_path = first_valid;
        options.paths = 3;
        options.passes = 6;
        options.iterations_per_sector = 3;
        const auto wide = chunk_decode(model, options, gpu::SectorExecution{0, 1}, input);
        require(std::any_of(wide.results.begin(), wide.results.end(),
                            [](const auto &r) { return r.route == SectorRoute::SectorRepair; }),
                "the lift-width recipe repaired no shot");
        require_same_decode(wide, chunk_decode(model, options, reference, input),
                            "a wide repair lift decodes unlike the warp lift");
    }
}
// lsd_refine counts a call: after a refining device call, an empty one reads zero counts (the host entry's case is
// tests/cuda/test_cuda_refinement.py).
static void refine_empty_call_cases() {
    const auto in = heavy_fixture();
    const auto model = std::make_shared<SectorModel>(in);
    SectorOptions<float> options;
    options.paths = 4;
    options.interface_rule = SectorInterfaceRule::MinSum;
    options.lsd.lsd_refine = 16;
    gpu::SectorExecution execution;
    constexpr std::size_t shots = 32;
    execution.chunk_shots = shots;
    gpu::SectorDecoderT<float> decoder(model, options, execution);
    const std::size_t detectors = std::size_t(model->detector_count());
    std::vector<std::uint8_t> syndromes(shots * detectors, 0);
    std::mt19937 rng(1158);
    for (std::size_t shot = 0; shot < shots; ++shot)
        for (int flip = 0; flip < 24; ++flip) {
            const int parent = int(rng() % 6000U);
            for (int e = in.parent_det_ptr[parent]; e < in.parent_det_ptr[parent + 1]; ++e)
                syndromes[shot * detectors + std::size_t(in.parent_det_ind[e])] ^= 1U;
        }
    gpu::Stream stream;
    gpu::Buffer<std::uint8_t> input, output;
    gpu::Buffer<gpu::SectorResult> records;
    input.reserve(syndromes.size());
    output.reserve(shots * std::size_t(model->input_parent_count()));
    records.reserve(shots);
    input.upload(syndromes.data(), syndromes.size(), stream);
    decoder.decode_device(input.data(), output.data(), records.data(), shots, stream, false);
    stream.synchronize();
    const auto first = decoder.refine_counts();
    require(first.solves > 0, "refine-empty-call: the refining call refined nothing");
    decoder.decode_device(nullptr, nullptr, nullptr, 0, stream, false);
    stream.synchronize();
    const auto empty = decoder.refine_counts();
    require(empty.solves == 0 && empty.shots == 0 && empty.admissions == 0 && empty.witnesses == 0 &&
                empty.moves == 0 && empty.arena_full == 0 && empty.arena_full_shots == 0,
            "refine-empty-call: an empty device call kept the previous call's counts");
    std::cout << "refine empty call: refining call solves=" << first.solves << ", empty call 0\n";
}
template <class Real>
static ChunkDecode owner_decode(gpu::SectorDecoderT<Real> &owner, std::span<const std::uint8_t> input) {
    const auto &model = owner.model();
    const auto shots = input.size() / std::size_t(model.detector_count());
    ChunkDecode out{std::vector<std::uint8_t>(shots * std::size_t(model.input_parent_count())),
                    std::vector<std::uint8_t>(shots * std::size_t(model.observable_count())), {}};
    owner.batch_decode_flat(input, shots, out.bits);
    out.results = owner.results();
    owner.batch_decode_flat(input, shots, out.logical, true);
    return out;
}
static std::vector<std::uint8_t> memory_batch(const SectorModel &model, std::size_t shots) {
    std::vector<std::uint8_t> input(shots * std::size_t(model.detector_count()));
    std::mt19937 random(7177);
    for (auto &bit : input) bit = std::uint8_t(random() % 3 == 0);
    return input;
}
// One route through trim, regrowth and an injected allocation failure: every call equals an
// explicit 257-shot owner on the same rows and the regrown owner replays what it recaptured once. A
// failure below the ceiling retries smaller for that call only; a failure at the ceiling (an owner
// whose memory_budget holds about 256 shots) halves it for good (the repeated call allocates nothing).
template <class Real>
static void memory_route(const std::shared_ptr<const SectorModel> &model, const SectorOptions<Real> &options,
                         gpu::SectorExecution execution) {
    const auto input = memory_batch(*model, 514);
    const auto rows = [&](std::size_t shots) {
        return std::span<const std::uint8_t>(input).first(shots * std::size_t(model->detector_count()));
    };
    execution.chunk_shots = 257;
    gpu::SectorDecoderT<Real> reference(model, options, execution);
    execution.chunk_shots = 0;
    gpu::SectorDecoderT<Real> owner(model, options, execution);
    const auto cold_price = owner.growth_bytes(256, true, execution.stream_chunks);
    require_same_decode(owner_decode(owner, rows(257)), owner_decode(reference, rows(257)),
                        "an automatic owner decodes unlike an explicit one");
    owner.trim();
    require(!owner.device_workspace_bytes() && !owner.pinned_workspace_bytes(), "trim() kept mutable storage");
    const auto captures = owner.graph_captures();
    require_same_decode(owner_decode(owner, rows(257)), owner_decode(reference, rows(257)),
                        "trim() then regrowth changed the payload");
    const auto recaptured = owner.graph_captures() - captures;
    (void)owner_decode(owner, rows(257));
    require(recaptured == (execution.use_cuda_graph ? 2U : 0U) && owner.graph_captures() == captures + recaptured,
            "a regrown owner did not capture each graph once");
    const auto ceiling = owner.execution().chunk_shots;
    faults.arm(0);
    require_same_decode(owner_decode(owner, rows(514)), owner_decode(reference, rows(514)),
                        "a halved retry changed the payload");
    require(faults.failures == 1 && owner.execution().chunk_shots == (514 >= ceiling ? ceiling / 2 : ceiling),
            "a failure moved the ceiling although the failing chunk was smaller");
    auto capped_execution = execution;
    capped_execution.memory_budget_bytes = cold_price;
    gpu::SectorDecoderT<Real> capped(model, options, capped_execution);
    const auto cap = capped.execution().chunk_shots;
    require(cap < 514, "a 256-shot budget did not cap the chunk below the batch");
    faults.arm(0);
    require_same_decode(owner_decode(capped, rows(514)), owner_decode(reference, rows(514)),
                        "a halved retry at the ceiling changed the payload");
    require(faults.failures == 1 && capped.execution().chunk_shots == cap / 2,
            "a failure at the ceiling did not halve it once");
    const auto allocations = faults.device;
    require_same_decode(owner_decode(capped, rows(514)), owner_decode(reference, rows(514)),
                        "the repeated call changed the payload");
    require(faults.device == allocations && faults.failures == 1, "the repeated call retried the failed size");
    require_same_decode(owner_decode(capped, rows(276)), owner_decode(reference, rows(276)),
                        "a halved chunk and its tail changed the payload");
}
// A zero-capacity owner retries smaller as a warm one does; persistent failure ends at one shot with
// the named error, the ceiling untouched and the owner reusable (it re-admits at its next call);
// any other error propagates unhalved.
static void memory_refusal_cases(const std::shared_ptr<const SectorModel> &model, const SectorOptions<float> &options) {
    const auto input = memory_batch(*model, 257);
    gpu::SectorDecoderT<float> reference(model, options, gpu::SectorExecution{0, 257});
    const auto expected = owner_decode(reference, input);
    {
        gpu::SectorDecoderT<float> owner(model, options, gpu::SectorExecution{0, 0});
        const auto ceiling = owner.execution().chunk_shots;
        faults.arm(0);
        require_same_decode(owner_decode(owner, input), expected, "a cold halved retry changed the payload");
        require(faults.failures == 1 && owner.execution().chunk_shots == (257 >= ceiling ? ceiling / 2 : ceiling),
                "a cold failure below the ceiling moved it");
    }
    gpu::SectorDecoderT<float> owner(model, options, gpu::SectorExecution{0, 0});
    const auto admitted = owner.execution().chunk_shots;
    const auto few = std::span<const std::uint8_t>(input).first(4 * std::size_t(model->detector_count()));
    std::vector<std::uint8_t> bits(4 * std::size_t(model->input_parent_count()));
    faults.arm(0, false, true);
    std::string refusal;
    try { owner.batch_decode_flat(few, 4, bits); }
    catch (const std::invalid_argument &error) { refusal = error.what(); }
    faults.disarm();
    require(refusal == "CUDA sector: cannot fit one shot in free device memory" && faults.failures == 3 &&
                owner.execution().chunk_shots == admitted,
            "a persistent failure did not end at one shot with the named error, ceiling untouched");
    require_same_decode(owner_decode(owner, input), expected, "the owner is not reusable after the named error");
    owner.trim();
    require_same_decode(owner_decode(owner, input), expected, "re-admission changed the payload");
    require(owner.execution().chunk_shots == owner.automatic_chunk_record().chunk &&
                owner.execution().chunk_shots > 257, "trim() did not re-admit the chunk");
    gpu::SectorDecoderT<float> other(model, options, gpu::SectorExecution{0, 0});
    const auto chunk = other.execution().chunk_shots;
    bool propagated = false;
    {
        gpu::AllocationAudit audit(0);
        try { other.batch_decode_flat(few, 4, bits); } catch (const std::bad_alloc &) { propagated = true; }
    }
    require(propagated && other.execution().chunk_shots == chunk, "a non-capacity error was retried");
}
// The free bytes of the simulated card (simulated_card.hpp) the memory cases below run on: small enough
// that the automatic chunk of heavy_fixture() is bounded by the allowance, and far under the real card's.
constexpr std::size_t kSmallCard = std::size_t(4) << 30;
// A warm regrowth keeps its own chunk: an automatic owner whose chunk the simulated card's allowance bounds
// decodes a small call, then its full chunk, without halving (the regrowth adds no more than the chunk
// was composed for, though its allocate-before-free transient still holds the small call's blocks),
// and decodes as a fixed-chunk owner (built after trim(), with the memory back).
static void memory_regrowth_case() {
    const simulated_card::Scope card(kSmallCard);
    const auto in = heavy_fixture();
    const auto model = std::make_shared<SectorModel>(in);
    SectorOptions<float> prefix;
    prefix.paths = 8;
    prefix.interface_rule = SectorInterfaceRule::MinSum;
    gpu::SectorDecoderT<float> owner(model, prefix, gpu::SectorExecution{0, 0});
    const auto ceiling = owner.execution().chunk_shots;
    std::vector<std::uint8_t> input(ceiling * std::size_t(in.detector_count));
    for (std::size_t shot = 0; shot < ceiling; shot += 4) {
        const auto parent = shot % in.probabilities.size();
        for (int e = in.parent_det_ptr[parent]; e < in.parent_det_ptr[parent + 1]; ++e)
            input[shot * std::size_t(in.detector_count) + std::size_t(in.parent_det_ind[e])] ^= 1;
    }
    (void)owner_decode(owner, std::span<const std::uint8_t>(input).first(256 * std::size_t(in.detector_count)));
    const auto regrown = owner_decode(owner, input);
    require(owner.execution().chunk_shots == ceiling, "a warm regrowth to the owner's own chunk halved it");
    owner.trim();
    gpu::SectorDecoderT<float> reference(model, prefix, gpu::SectorExecution{0, 1024});
    require_same_decode(regrown, owner_decode(reference, input), "a warm regrowth changed the payload");
    std::cout << "memory: warm regrowth 256 -> " << ceiling << " shots kept the chunk\n";
}
// Eight paths with the min-sum interface rule and the owner's own chunk, or the automatic one.
static gpu::SectorDecoderT<float> memory_owner(const std::shared_ptr<SectorModel>& model, std::size_t chunk) {
    SectorOptions<float> prefix;
    prefix.paths = 8;
    prefix.interface_rule = SectorInterfaceRule::MinSum;
    return {model, prefix, gpu::SectorExecution{0, chunk}};
}
// The refusal of a chunk that the device cannot hold: it names the chunk, the bytes it needs and the remedy, comes before
// any allocation, and never halves the chunk.
static void memory_refuses(gpu::SectorDecoderT<float>& owner, const SectorModel& model, std::size_t named, std::size_t price) {
    const auto input = memory_batch(model, named);
    std::vector<std::uint8_t> bits(named * std::size_t(model.input_parent_count()));
    std::string refusal;
    try { owner.batch_decode_flat(input, named, bits); }
    catch (const std::invalid_argument &error) { refusal = error.what(); }
    for (const std::string& part : {"chunk_shots=" + std::to_string(named), std::to_string(price) + " bytes",
                                    std::string("omit it for the automatic chunk")})
        require(refusal.find(part) != std::string::npos, "the refusal of a named chunk lacks '" + part + "': " + refusal);
    require(owner.execution().chunk_shots == named && !owner.device_workspace_bytes(),
            "a refused named chunk moved or kept storage");
}
// Twice the automatic chunk, which the allowance bounds. The owner then decodes a smaller call as a fresh owner does.
static void memory_named_case() {
    const simulated_card::Scope card(kSmallCard);
    const auto model = std::make_shared<SectorModel>(heavy_fixture());
    const auto named = std::min<std::size_t>(65535, 2 * memory_owner(model, 0).execution().chunk_shots);
    auto owner = memory_owner(model, named);
    const auto price = owner.growth_bytes(named, true, false);
    std::size_t free = 0, total = 0;
    gpu::check(cudaMemGetInfo(&free, &total), "memory probe");
    require(price > gpu::RepairGrowthPlan::device_allowance(free, total),
            "the named case's chunk fits the simulated card");
    memory_refuses(owner, *model, named, price);
    const auto smaller = memory_batch(*model, 257);
    auto fresh = memory_owner(model, named);
    require_same_decode(owner_decode(owner, smaller), owner_decode(fresh, smaller),
                        "an owner that refused its named chunk decodes a smaller call unlike a fresh one");
    std::cout << "memory: named chunk " << named << " refused by name (" << price
              << " B); a 257-shot call then decodes as a fresh owner\n";
}
// The allowance clause alone: with free memory left between a named chunk's price and that price
// plus half the smaller of itself and the reserve, the whole growth fits in what is free but exceeds
// the allowance, so the chunk still refuses by name before allocating.
static void memory_named_allowance_case() {
    const auto model = std::make_shared<SectorModel>(heavy_fixture());
    std::size_t named = 0;
    {
        const simulated_card::Scope card(kSmallCard);
        named = std::max<std::size_t>(1, memory_owner(model, 0).execution().chunk_shots / 4);
    }
    auto owner = memory_owner(model, named);
    const auto price = owner.growth_bytes(named, true, false);
    std::size_t free = 0, total = 0;
    gpu::check(cudaMemGetInfo(&free, &total), "memory probe");
    const auto reserve = std::max(gpu::kRepairDeviceReserve, total / 20);
    const simulated_card::Scope card(price + std::min(price, reserve) / 2);
    gpu::check(cudaMemGetInfo(&free, &total), "memory probe");
    require(price <= free && price > gpu::RepairGrowthPlan::device_allowance(free, total),
            "the allowance case did not leave the price between the allowance and what is free");
    memory_refuses(owner, *model, named, price);
    std::cout << "memory: named chunk " << named << " (" << price << " B) refused by the allowance with "
              << free << " B free\n";
}
// Memory taken after construction: the peak-versus-allowance check refuses the owner's own chunk, so
// the call takes the largest chunk that fits and completes; trim() then re-admits against the memory free then. Each
// amount of memory left is a simulated card's.
static void memory_pressure_cases() {
    const auto in = heavy_fixture();
    const auto model = std::make_shared<SectorModel>(in);
    SectorOptions<float> prefix;
    prefix.paths = 8;
    prefix.interface_rule = SectorInterfaceRule::MinSum;
    auto card = std::make_unique<simulated_card::Scope>(kSmallCard);
    gpu::SectorDecoderT<float> owner(model, prefix, gpu::SectorExecution{0, 0});
    card.reset();
    const auto ceiling = owner.execution().chunk_shots, wave = owner.floor_chunk();
    // Mostly zero syndromes, every fourth a single parent's.
    std::vector<std::uint8_t> input(ceiling * std::size_t(in.detector_count));
    for (std::size_t shot = 0; shot < ceiling; shot += 4) {
        const auto parent = shot % in.probabilities.size();
        for (int e = in.parent_det_ptr[parent]; e < in.parent_det_ptr[parent + 1]; ++e)
            input[shot * std::size_t(in.detector_count) + std::size_t(in.parent_det_ind[e])] ^= 1;
    }
    ChunkDecode expected;
    {
        gpu::SectorDecoderT<float> reference(model, prefix, gpu::SectorExecution{0, 1024});
        expected = owner_decode(reference, input);
    }
    const auto left = owner.growth_bytes(ceiling, true, false) / 5 * 3;
    {
        const simulated_card::Scope card(left);
        require_same_decode(owner_decode(owner, input), expected, "a call under memory pressure changed the payload");
    }
    const auto fitted = owner.execution().chunk_shots;
    // Priced on the emptied owner, as a chunk of its own: the next larger chunk passes the allowance.
    owner.release_workspace();
    std::size_t free = 0, total = 0;
    gpu::check(cudaMemGetInfo(&free, &total), "memory probe");
    const auto allowance = gpu::RepairGrowthPlan::device_allowance(left, total);
    require(fitted < ceiling && owner.growth_bytes(fitted, true, false) <= allowance &&
                owner.growth_bytes(fitted + 1, true, false) > allowance,
            "memory taken after construction did not leave the largest chunk that fits");
    owner.trim();
    const auto budget = owner.automatic_chunk_record().owner_budget;
    {
        const simulated_card::Scope half(kSmallCard / 2);
        require_same_decode(owner_decode(owner, input), expected, "a smaller re-admission changed the payload");
    }
    const auto &r = owner.automatic_chunk_record();
    require(r.owner_budget < budget && owner.execution().chunk_shots == r.chunk && r.chunk < ceiling,
            "re-admission did not follow the memory free then");
    std::cout << "memory: pressure chunk " << ceiling << " -> " << fitted << ", re-admitted " << r.chunk << "\n";
    // Memory for half a resident wave admits less than the wave, and the floor is that chunk; with the memory back
    // it is at least the construction's again.
    const auto few = std::span<const std::uint8_t>(input).first(4 * std::size_t(in.detector_count));
    owner.trim();
    {
        const simulated_card::Scope below(2 * owner.growth_bytes(wave / 2, true, false));
        (void)owner_decode(owner, few);
    }
    require(wave > 1 && r.chunk < wave && r.floor == r.chunk && owner.floor_chunk() == r.chunk,
            "a re-admission below one resident wave kept the floor above its chunk");
    owner.trim();
    {
        const simulated_card::Scope back(kSmallCard);
        (void)owner_decode(owner, few);
    }
    require(r.floor >= wave && r.floor <= r.chunk, "a re-admission with the memory back did not restore the floor");
}
// A sector window grows as one unit: a failure in its last inner or in its outer pinned staging
// releases everything and reruns at half the chunk; trim() and the leases refuse by name.
static void memory_window_cases(SerialEnsembleMessagePrecision history = SerialEnsembleMessagePrecision::Float) {
    const auto w = window_fixture();
    const auto plan = std::make_shared<WindowPlan>(w.pcm, w.times, 5, 3, 1);
    SectorOptions<float> options;
    options.paths = 3;
    options.interface_rule = SectorInterfaceRule::MinSum;
    if (history != SerialEnsembleMessagePrecision::Float) {
        options.message_precision = history;
        options.llr_history = LlrHistoryMode::RoundMinimum;
    }
    const auto inners = [&] {
        std::vector<std::unique_ptr<gpu::SectorDecoder>> owned;
        for (const auto &slice : ldpc::window_detail::slices(*plan))
            owned.push_back(std::make_unique<gpu::SectorDecoder>(
                std::make_shared<SectorModel>(sector_window_input(w.input, slice)), options, gpu::SectorExecution{0, 0}));
        return owned;
    };
    const auto borrowed = [](const auto &owned) {
        std::vector<gpu::SectorDecoder *> out;
        for (const auto &inner : owned) out.push_back(inner.get());
        return out;
    };
    constexpr std::size_t shots = 64;
    std::vector<std::uint8_t> input(shots * std::size_t(w.pcm.check_count)), expected(shots * 2), actual(expected.size());
    std::mt19937 random(5011);
    for (auto &bit : input) bit = std::uint8_t(random() % 3 == 0);
    auto reference_inners = inners();
    gpu::SlidingWindowDecoder<float> reference(plan, borrowed(reference_inners), &w.logical);
    const auto before = faults.device;
    reference.batch_decode_flat(input, shots, expected, true, false);
    const auto allocations = faults.device - before;
    const auto chunk = std::min(shots, reference.chunk_shots());
    for (const bool pinned : {false, true}) {
        auto owned = inners();
        gpu::SlidingWindowDecoder<float> window(plan, borrowed(owned), &w.logical);
        faults.arm(pinned ? 0 : allocations - 1, pinned);
        window.batch_decode_flat(input, shots, actual, true, false);
        require(faults.failures == 1 && actual == expected && window.satisfied() == reference.satisfied() &&
                    window.chunk_shots() == (chunk == reference.chunk_shots() ? chunk / 2 : reference.chunk_shots()),
                pinned ? "an outer pinned failure did not rerun the window at half the chunk"
                       : "a later inner's failure did not rerun the window at half the chunk");
    }
    {
        // A window capped at 32 fails at its ceiling: the halving is committed.
        auto owned = inners();
        gpu::SlidingWindowDecoder<float> window(plan, borrowed(owned), &w.logical, 32);
        const auto cap = window.chunk_shots();
        const auto start = faults.device;
        window.batch_decode_flat(input, shots, actual, true, false);
        const auto cold = faults.device - start;
        window.trim();
        faults.arm(cold - 1);
        window.batch_decode_flat(input, shots, actual, true, false);
        require(faults.failures == 1 && actual == expected && window.chunk_shots() == cap / 2,
                "a failure at the window's ceiling did not halve it");
    }
    auto owned = inners();
    {
        gpu::SlidingWindowDecoder<float> window(plan, borrowed(owned), &w.logical);
        window.batch_decode_flat(input, shots, actual, true, false);
        const auto refused = [](auto &&call) {
            try { call(); } catch (const std::logic_error &) { return true; }
            return false;
        };
        require(refused([&] { owned.front()->trim(); }), "a composed inner trimmed itself");
        window.trim();
        require(!window.device_workspace_bytes() && !window.window_workspace_bytes(), "window trim() kept storage");
        window.batch_decode_flat(input, shots, actual, true, false);
        require(actual == expected, "window trim() then regrowth changed the payload");
        window.start_stream(4);
        gpu::SlidingWindowDecoder<float> sibling(plan, borrowed(owned), &w.logical);
        require(refused([&] { window.trim(); }) && refused([&] { sibling.trim(); }),
                "a window trimmed inners under an open live stream");
        const auto held = window.stream_workspace_bytes();
        window.stream_close();
        sibling.trim();
        window.trim();
        require(window.stream_workspace_bytes() < held, "trim() kept a closed session's storage");
    }
    // Inners trimmed before composition are re-admitted by the window before it reads their chunks.
    for (const auto &inner : owned) inner->trim();
    gpu::SlidingWindowDecoder<float> recomposed(plan, borrowed(owned), &w.logical);
    for (const auto &inner : owned)
        require(recomposed.chunk_shots() <= inner->execution().chunk_shots &&
                    inner->execution().chunk_shots == inner->automatic_chunk_record().chunk,
                "a window composed over trimmed inners read a pending chunk");
    recomposed.batch_decode_flat(input, shots, actual, true, false);
    require(actual == expected, "a window over re-admitted inners changed the payload");
    std::cout << "memory: window retries at " << chunk / 2 << " after inner and pinned failures\n";
}
// The card can hold one shot but the owner's newly admitted fraction cannot. The refusal allocates
// nothing and leaves admission pending until the next call.
static void memory_fraction_case() {
    const auto model = std::make_shared<SectorModel>(fixture(19, false));
    SectorOptions<float> options;
    options.repair = SectorRepair::None;
    gpu::SectorExecution execution{0, 0};
    execution.memory_budget_fraction = .25;
    gpu::SectorDecoder owner(model, options, execution);
    const auto price = owner.growth_bytes(1, true);
    const auto input = memory_batch(*model, 1);
    const auto expected = owner_decode(owner, input);
    owner.trim();
    {
        const simulated_card::Scope card(2 * price);
        const auto before = faults.device;
        std::string refusal;
        try { (void)owner_decode(owner, input); }
        catch (const std::invalid_argument &error) { refusal = error.what(); }
        require(refusal.find("more than the memory_budget of") != std::string::npos && faults.device == before &&
                    !owner.device_workspace_bytes() && !owner.pinned_workspace_bytes(),
                "a named fraction admitted a shot over budget after trim");
    }
    require_same_decode(owner_decode(owner, input), expected, "a refused fraction did not re-admit");
}
// Two unequal shares, each used in many windows. The full-frame correction and streamed device
// transport dominate the tiny local models, so even the capped inner chunk exceeds their sum.
static void memory_window_budget_case() {
    constexpr int rounds = 128;
    std::vector<int> ptr{0}, ind, times;
    for (int t = 0; t < rounds; ++t) {
        for (int s = 0; s < 2; ++s) {
            ind.push_back(3 * t + s);
            ind.push_back(3 * t + 2);
            ptr.push_back(int(ind.size()));
            times.push_back(t);
        }
    }
    PCM h(2 * rounds, 3 * rounds, ptr, ind), logical(1, h.bit_count, {0, 1}, {0});
    const auto plan = std::make_shared<WindowPlan>(h, times, rounds, 1, 1);
    const auto model = std::make_shared<SectorModel>(
        SectorModelInput{2, 0, {0, 1}, {0, 1, 2, 4}, {0, 1, 0, 1}, {0, 0, 0, 0}, {}, {.02, .03, .01}});
    SectorOptions<float> options;
    options.repair = SectorRepair::None;
    gpu::SectorExecution execution{0, 0, false, true};
    // Only the combined window sees the temporary shortage. A larger call
    // can use the recovered space within the original inner and outer caps.
    for (bool live : {false, true}) {
        gpu::SectorDecoder inner(model, options, execution);
        const auto floor = inner.floor_chunk();
        const auto cap = std::min(inner.execution().chunk_shots, 2 * floor);
        if (live) {
            // A borrowed inner already holds storage when the window prices its growth.
            std::vector<std::uint8_t> bits(floor * std::size_t(model->input_parent_count()));
            inner.batch_decode_flat(memory_batch(*model, floor), floor, bits);
            require(inner.device_workspace_bytes() > 0, "the borrowed sector holds no workspace");
        }
        faults.scarce = 1;
        gpu::SlidingWindowDecoder<float> automatic(plan,
            std::vector<gpu::SectorDecoder*>(plan->window_count(), &inner), &logical, cap);
        require(!faults.scarce && floor < cap && automatic.chunk_shots() == floor,
                "the temporary shortage does not narrow the window");
        const auto n = floor + 1;
        if (live) {
            // The allowance covers half the free bytes. The next shot fits
            // exactly when this covers the growth over the retained storage.
            const auto price = gpu::SlidingWindowDecoder<float>(plan,
                std::vector<gpu::SectorDecoder*>(plan->window_count(), &inner), &logical, n).composed_chunk_record().growth;
            {
                const simulated_card::Scope below(2 * price - 1);
                bool refused = false;
                try { automatic.start_stream(n); }
                catch (const std::invalid_argument &) { refused = true; }
                require(refused && automatic.chunk_shots() == floor, "a live cohort exceeds the remaining allowance");
            }
            const simulated_card::Scope partial(2 * price);
            automatic.start_stream(n);
            automatic.stream_close();
            require(n <= automatic.chunk_shots() && automatic.chunk_shots() < cap, "partial recovery misses a live cohort");
        } else {
            std::vector<std::uint8_t> zero(n * std::size_t(h.check_count)), out(n * std::size_t(h.bit_count));
            automatic.batch_decode_flat(std::span(zero).first(h.check_count), 1, std::span(out).first(h.bit_count), false, false);
            require(automatic.chunk_shots() == floor, "a small call reprices the window");
            // Fill both finite slots at the floor. Their next row fits 2,500
            // bytes, but a cold live ring and its staging for the cohort do not.
            faults.scarce = 1;
            automatic.batch_decode_flat(zero, n, out, false, false);
            require(!faults.scarce && automatic.chunk_shots() == floor, "the finite slots did not warm at the floor");
            {
                const simulated_card::Scope pressure(5000);
                bool refused = false;
                try { automatic.start_stream(n); }
                catch (const std::invalid_argument&) { refused = true; }
                require(refused && !simulated_card::refusals && automatic.chunk_shots() == floor,
                        "a warm finite batch admits a live cohort beyond its allowance");
            }
            automatic.batch_decode_flat(zero, n, out, false, false);
            require(std::all_of(out.begin(), out.end(), [](auto x) { return !x; }), "a larger window changes the zero row");
            require(automatic.chunk_shots() == cap, "the window does not recover its cap");

            // Failed growth must retain the working chunk whether the batch fills
            // the new cap or ends part-way through it.
            automatic.trim();
            for (const auto ceiling : {n, cap}) {
                faults.scarce = 1;
                gpu::SlidingWindowDecoder<float> retry(plan,
                    std::vector<gpu::SectorDecoder*>(plan->window_count(), &inner), &logical, ceiling);
                faults.scarce = 1;
                retry.batch_decode_flat(zero, n, out, false, false);
                require(!faults.scarce && retry.chunk_shots() == floor, "the window did not warm at the floor");
                const auto proof = retry.satisfied();
                faults.arm(0);
                retry.batch_decode_flat(zero, n, out, false, false);
                require(faults.failures == 1 && retry.chunk_shots() == floor && retry.satisfied() == proof &&
                            std::all_of(out.begin(), out.end(), [](auto x) { return !x; }),
                        "failed growth loses a working window chunk or changes its result");
                retry.trim();
            }
        }
    }
    gpu::SectorDecoder priced(model, options, execution);
    execution.memory_budget_bytes = priced.growth_bytes(32, true, true);
    gpu::SectorDecoder first(model, options, execution);
    execution.memory_budget_bytes = priced.growth_bytes(48, true, true);
    gpu::SectorDecoder second(model, options, execution);
    const auto budget = first.execution().memory_budget_bytes + second.execution().memory_budget_bytes;
    std::vector<gpu::SectorDecoder*> inners(plan->window_count(), &first);
    inners.back() = &second;
    gpu::SlidingWindowDecoder<float> window(plan, inners, &logical, 24);
    const auto cold = window.composed_chunk_record();
    require(cold.hi == 24 && cold.chunk < cold.hi && cold.growth <= cold.budget && cold.budget == budget,
            "a window does not price its outer device buffers within the distinct inner shares");
    constexpr std::size_t shots = 29;
    const auto input = memory_batch(*model, rounds * shots);
    std::vector<std::uint8_t> bits(shots * std::size_t(h.bit_count)), predictions(shots), again(bits.size());
    window.batch_decode_flat(input, shots, bits, false, false);
    const auto flags = window.satisfied();
    require(window.device_workspace_bytes() <= budget, "a physical window exceeds its named budget");
    window.batch_decode_flat(input, shots, predictions, true, false);
    require(window.satisfied() == flags && window.device_workspace_bytes() <= budget,
            "a logical route switch changes status or exceeds the budget");
    for (std::size_t i = 0; i < shots; ++i)
        require(predictions[i] == bits[i * h.bit_count], "a budgeted logical window changes the projection");
    window.batch_decode_flat(input, shots, again, false, false);
    require(again == bits && window.device_workspace_bytes() <= budget,
            "a physical route switch changes the output or exceeds the budget");
    window.trim();
    window.batch_decode_flat(input, shots, again, false, false);
    require(again == bits && window.chunk_shots() == cold.chunk && window.device_workspace_bytes() <= budget,
            "a trimmed window does not re-admit its named budget");
    // A one-shot inner can be admitted while its enclosing full-frame correction cannot.
    execution.memory_budget_bytes = priced.growth_bytes(1, true, true);
    gpu::SectorDecoder tiny(model, options, execution);
    std::string refusal;
    try {
        gpu::SlidingWindowDecoder<float> over(plan, std::vector<gpu::SectorDecoder*>(plan->window_count(), &tiny));
    } catch (const std::invalid_argument &error) { refusal = error.what(); }
    require(refusal.find("memory_budget cannot fit one shot") != std::string::npos && !tiny.leases().composers,
            "an over-budget outer reservation did not refuse or kept a lease");

    // A repeated fractional owner re-admits its share after trim. The closed session's retained
    // storage is part of the price when the finite route runs.
    execution.memory_budget_bytes = 0;
    execution.memory_budget_fraction = .25;
    gpu::SectorDecoder fractional(model, options, execution);
    gpu::SlidingWindowDecoder<float> reused(plan, std::vector<gpu::SectorDecoder*>(plan->window_count(), &fractional));
    reused.trim();
    {
        const simulated_card::Scope card(4 * budget);
        reused.start_stream(1);
        reused.stream_close();
        reused.batch_decode_flat(input, shots, again, false, false);
        require(again == bits && fractional.automatic_chunk_record().owner_budget == budget &&
                    reused.device_workspace_bytes() <= budget,
                "a trimmed fractional window exceeds its share or changes its output");
    }
    // A full window's physical delegation can fill the entire budget. A live session then
    // refuses its exact cohort, and a logical call can release the retained host transport.
    const auto full = std::make_shared<WindowPlan>(PCM(2, 3, {0, 2, 4}, {0, 2, 1, 2}),
                                                  std::vector<int>{0, 0}, 1, 1, 1);
    PCM observable(1, 3, {0, 1}, {0});
    // After trim the finite price sets the initial chunk. The live packet
    // fits in free memory even though it exceeds half those bytes.
    {
        gpu::SectorDecoder cold_inner(model, options, gpu::SectorExecution{0, 0, false, false});
        const auto n = cold_inner.floor_chunk() + 1;
        gpu::SlidingWindowDecoder<float> fresh(full, std::vector<gpu::SectorDecoder*>{&cold_inner}, &observable, n);
        const auto price = fresh.composed_chunk_record().growth;
        fresh.trim();
        const simulated_card::Scope card(2 * price);
        fresh.start_stream(n, true);
        fresh.stream_close();
        require(fresh.chunk_shots() == n, "a live start narrows the initial chunk after trim");
    }
    // A logical batch can leave a larger segmented price than fresh physical
    // transport. A trim resets the automatic window to its initial route.
    {
        const auto two = std::make_shared<WindowPlan>(PCM(4, 6, {0, 2, 4, 6, 8}, {0, 2, 1, 2, 3, 5, 4, 5}),
                                                     std::vector<int>{0, 0, 1, 1}, 2, 1, 1);
        PCM parity(1, 6, {0, 2}, {0, 3});
        gpu::SectorDecoder inner(model, options, gpu::SectorExecution{0, 0, false, false});
        const auto n = inner.floor_chunk() + 1;
        gpu::SlidingWindowDecoder<float> fresh(two, std::vector<gpu::SectorDecoder*>{&inner, &inner}, &parity, n);
        const auto price = fresh.composed_chunk_record().growth;
        std::vector<std::uint8_t> values(2);
        fresh.batch_decode_flat(memory_batch(*model, 4), 2, values, true, false);
        fresh.trim();
        const simulated_card::Scope card(2 * price);
        fresh.start_stream(n, true);
        fresh.stream_close();
        require(fresh.chunk_shots() == n, "a trimmed automatic window retains the logical batch price");
    }
    execution.memory_budget_fraction = 0;
    execution.memory_budget_bytes = priced.growth_bytes(16, true, true);
    gpu::SectorDecoder delegated(model, options, execution);
    gpu::SlidingWindowDecoder<float> whole(full, std::vector<gpu::SectorDecoder*>{&delegated}, &observable);
    const auto rows = memory_batch(*model, shots);
    bits.resize(shots * 3);
    whole.batch_decode_flat(rows, shots, bits, false, false);
    refusal.clear();
    try { whole.start_stream(1); }
    catch (const std::invalid_argument &error) { refusal = error.what(); }
    require(refusal.find("memory_budget") != std::string::npos, "live staging exceeded the full owner's budget");
    whole.batch_decode_flat(rows, shots, predictions, true, false);
    require(whole.device_workspace_bytes() <= execution.memory_budget_bytes, "a full logical call exceeds its budget");
    for (std::size_t i = 0; i < shots; ++i)
        require(predictions[i] == bits[3 * i], "full delegation differs from the budgeted projection");
    again.resize(bits.size());
    whole.batch_decode_flat(rows, shots, again, false, false);
    require(again == bits && whole.device_workspace_bytes() <= execution.memory_budget_bytes,
            "full delegation after projection changes the output or exceeds its budget");
}
// A failure at one shot releases the owner, so the next re-admission sizes its frames for the chunk it
// admits. A window inner admitted at one shot (no memory free) holds one task frame; a one-shot host
// call that finds no memory free fails at one shot; with memory back, the window re-admits it at a
// chunk whose launch of a shot runs every path at once, and that launch must find its frames.
static void memory_readmission_case() {
    memory_fraction_case();
    memory_window_budget_case();
    const auto w = window_fixture();
    const auto plan = std::make_shared<WindowPlan>(w.pcm, w.times, 5, 5, 5);
    SectorOptions<float> options;
    options.paths = 8;
    options.interface_rule = SectorInterfaceRule::MinSum;
    gpu::SectorExecution execution{0, 0};
    execution.use_cuda_graph = false;
    gpu::SectorDecoder inner(std::make_shared<SectorModel>(sector_window_input(w.input, plan->materialise(0))),
                             options, execution);
    inner.trim();
    faults.scarce = 1;  // the window's re-admission of its inner
    gpu::SlidingWindowDecoder<float> window(plan, std::vector<gpu::SectorDecoder *>{&inner}, &w.logical);
    require(!faults.scarce && inner.execution().chunk_shots == 1 && inner.ordered_prefix(1),
            "the inner was not admitted at one shot, its paths in order");
    constexpr std::size_t shots = 4;
    std::vector<std::uint8_t> input(shots * std::size_t(w.pcm.check_count)), expected(shots * 2), actual(expected.size());
    std::mt19937 random(5011);
    for (auto &bit : input) bit = std::uint8_t(random() % 3 == 0);
    window.batch_decode_flat(input, shots, expected, true, false);
    const auto held = inner.device_workspace_bytes();
    std::vector<std::uint8_t> bits(std::size_t(inner.model().input_parent_count()));
    faults.scarce = 1;
    std::string refusal;
    try { inner.batch_decode_flat(std::span<const std::uint8_t>(input).first(std::size_t(w.pcm.check_count)), 1, bits); }
    catch (const std::invalid_argument &error) { refusal = error.what(); }
    require(refusal == "CUDA sector: cannot fit one shot in free device memory" && !faults.scarce,
            "a one-shot call with no memory free did not end at one shot");
    window.batch_decode_flat(input, shots, actual, true, false);
    require(inner.execution().chunk_shots > 1 && !inner.ordered_prefix(1) && actual == expected &&
                inner.device_workspace_bytes() > held,
            "a re-admitted inner launched on frames sized for its old chunk");
    // Keep the input and the inner at full capacity. Adding corrections grows
    // only the result packet. Refuse its pinned half after the device allocation.
    constexpr std::size_t large = 128;
    window.trim();
    window.start_stream(large, false);
    window.stream_close();
    faults.arm(0, true);
    bool refused = false;
    try { window.start_stream(large, true); }
    catch (const gpu::CudaError& error) { refused = error.code() == cudaErrorMemoryAllocation; }
    faults.disarm();
    require(refused && faults.failures == 1, "live result growth did not reach the pinned allocation");

    // Each shot publishes 30 corrections, two logical bits and one proof.
    // The four-shot retry fits mapped staging. The same rows repeated to
    // 128 shots exceed 4096 bytes and require a copy.
    const auto publish = [&](std::size_t count) {
        window.start_stream(count, true);
        std::vector<std::uint8_t> rows(2 * count);
        for (int round = 0; round < 5; ++round) {
            for (std::size_t j = 0; j < rows.size(); ++j)
                rows[j] = input[(j / 2 % shots) * w.pcm.check_count + 2 * round + j % 2];
            window.stream_push_round(round, rows);
        }
        require(window.stream_decode_ready(), "the live result is missing after a refused growth");
        const auto result = window.stream_pending();
        window.stream_close();
        return result;
    };
    const auto small = publish(shots), copied = publish(large);
    const auto repeats = [](const auto& first, const auto& all) {
        if (first.empty() || all.size() != first.size() * (large / shots)) return false;
        for (std::size_t i = 0; i < all.size(); ++i)
            if (all[i] != first[i % first.size()]) return false;
        return true;
    };
    require(small.logical_delta == expected && repeats(small.logical_delta, copied.logical_delta) &&
                repeats(small.corrections, copied.corrections) && repeats(small.satisfied, copied.satisfied),
            "live publication changes rows or proofs across the mapped staging limit");
    std::cout << "memory-readmission: chunk 1 -> " << inner.execution().chunk_shots << ", frames regrown\n";
}
static void memory_cases() {
    const auto model = std::make_shared<SectorModel>(fixture(19, false));
    SectorOptions<float> prefix;
    prefix.paths = 8;
    prefix.interface_rule = SectorInterfaceRule::MinSum;
    auto osd = prefix;
    osd.repair = SectorRepair::SectorOsd;
    auto every_path = k1_options(8);  // cost selection repairs every path
    every_path.correction_limit = 0;
    auto six = prefix;
    six.paths = 4;
    six.stop_at_first_valid_path = false;
    six.passes = 6;
    six.iterations_per_sector = 3;
    auto mixed = prefix;
    mixed.paths = 3;
    mixed.path_message_precisions = {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int8,
                                     SerialEnsembleMessagePrecision::Int16};
    mixed.path_message_frac_bits = {0, 2, 6};
    auto vertical = prefix;
    vertical.axis = SectorAxis::Vertical;
    gpu::SectorExecution plain{0, 0};
    for (const auto *options : {&prefix, &osd, &every_path, &six, &mixed, &vertical})
        memory_route<float>(model, *options, plain);
    SectorOptions<double> f64;
    f64.paths = 8;
    f64.interface_rule = SectorInterfaceRule::MinSum;
    memory_route<double>(model, f64, plain);
    gpu::SectorExecution segmented{0, 0};
    memory_route<float>(intervisit_model(), intervisit_options<float>(), segmented);
    memory_refusal_cases(model, prefix);
    memory_window_cases();
    memory_regrowth_case();
    memory_named_case();
    memory_named_allowance_case();
    memory_pressure_cases();
}
#include "sector_code_interface_cases.inc"
template <typename Code, typename Real>
static void integer_history_literal_cases(bool bounded, SectorInterfaceRule interface,
                                          SectorExactMath math = SectorExactMath::Auto) {
    int comparisons = 0, repairs = 0;
    const auto model = sector_multipass_reference::models().front();
    for (const auto axis : {SectorAxis::Horizontal, SectorAxis::Vertical})
    for (const auto repair : {SectorRepair::SectorLsd, SectorRepair::SectorOsd})
    for (const bool intervisit : {false, true}) {
        SectorOptions<Real> options;
        options.paths = 1; options.layered = false; options.axis = axis;
        options.interface_rule = interface; options.exact_math = math;
        options.message_precision = sizeof(Code) == 1 ? SerialEnsembleMessagePrecision::Int8 : SerialEnsembleMessagePrecision::Int16;
        options.message_frac_bits = sizeof(Code) == 1 ? 1 : 6;
        options.passes = 4; options.iterations_per_sector = 3; options.iterations_per_pass = {1, 2, 3, 1};
        options.direction = SectorDirection::XFirst;
        options.repair = repair; options.stop_at_first_valid = false;
        options.llr_history = LlrHistoryMode::RoundMinimum;
        options.intervisit_repair = intervisit ? SectorIntervisitRepair::EveryVisit : SectorIntervisitRepair::Off;
        gpu::SectorExecution execution;
        execution.cooperative_threads = 32; execution.chunk_shots = 3;
        gpu::SectorDecoderT<Real> decoder(model, options, execution);
        const int samples = bounded ? 2 : 32;
        std::vector<std::uint8_t> inputs(std::size_t(samples * model->detector_count()));
        std::vector<std::uint8_t> expected;
        std::vector<sector_multipass_reference::Result> reference;
        for (int shot = 0; shot < samples; ++shot) {
            auto target = std::span<std::uint8_t>(inputs).subspan(std::size_t(shot * model->detector_count()), model->detector_count());
            for (int d = 0; d < model->detector_count(); ++d)
                target[d] = model->syndrome_shift()[d] ^ std::uint8_t(((37U * shot + 13U) >> d) & 1U);
            auto row = sector_multipass_reference::run<Code>(*model, options, target, nullptr, true);
            expected.insert(expected.end(), row.bits.begin(), row.bits.end());
            reference.push_back(std::move(row));
        }
        std::vector<std::uint8_t> actual(expected.size());
        decoder.batch_decode_flat(inputs, samples, actual);
        require(actual == expected, "integer history payload differs from literal CUDA recurrence");
        const auto& results = decoder.results();
        for (int shot = 0; shot < samples; ++shot) {
            const auto& got = results[shot]; const auto& ref = reference[shot];
            require(got.valid == ref.valid && got.route == ref.route && got.cost == ref.cost &&
                    got.path == ref.path && got.checkpoint == ref.checkpoint && got.repairs == ref.repairs,
                    "integer history metadata differs from literal CUDA recurrence");
            repairs += got.repairs; ++comparisons;
        }
        decoder.batch_decode_flat(inputs, samples, actual);
        require(actual == expected, "integer history graph/reuse changes output");
    }
    require(comparisons > 0, "integer history literal panel is empty");
    std::cout << "integer history literal i" << 8 * sizeof(Code) << " f" << 8 * sizeof(Real)
              << " interface=" << int(interface) << " math=" << int(math) << ": "
              << comparisons << " comparisons, " << repairs << " repairs\n";
}

template <typename Code> static void integer_history_literal_forms(bool bounded) {
    integer_history_literal_cases<Code, float>(bounded, SectorInterfaceRule::MinSum);
    integer_history_literal_cases<Code, float>(bounded, SectorInterfaceRule::Exact, SectorExactMath::Lane);
    integer_history_literal_cases<Code, float>(bounded, SectorInterfaceRule::Exact, SectorExactMath::Double);
}

template <typename Real>
static void integer_history_width_cases(bool bounded, SectorExactMath math = SectorExactMath::Auto) {
    const auto model = sector_multipass_reference::models().front();
    const int shots = bounded ? 3 : 17;
    std::vector<std::uint8_t> input(std::size_t(shots * model->detector_count()));
    for (int shot = 0; shot < shots; ++shot) for (int d = 0; d < model->detector_count(); ++d)
        input[std::size_t(shot * model->detector_count() + d)] = model->syndrome_shift()[d] ^ std::uint8_t(((29U * shot + 11U) >> d) & 1U);
    for (const auto precision : {SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16})
    for (bool intervisit : {false, true}) {
        SectorOptions<Real> options;
        options.message_precision = precision;
        options.path_message_frac_bits = precision == SerialEnsembleMessagePrecision::Int8
            ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{5, 6, 7, 8};
        options.paths = 4; options.passes = 4; options.iterations_per_pass = {1, 2, 3, 1};
        options.path_axes = {SectorAxis::Horizontal, SectorAxis::Vertical,
                             SectorAxis::Horizontal, SectorAxis::Vertical};
        options.layered = true; options.node_lane_mode = SectorNodeLaneMode::Force;
        options.stop_at_first_valid_path = false;
        options.interface_rule = SectorInterfaceRule::Exact; options.llr_cap = 30;
        options.exact_math = math;
        options.llr_history = LlrHistoryMode::RoundMinimum;
        options.intervisit_repair = intervisit ? SectorIntervisitRepair::EveryVisit : SectorIntervisitRepair::Off;
        std::vector<std::uint8_t> expected;
        std::vector<gpu::SectorResult> metadata;
        // Without node lanes a 32- or 64-thread owner's small call runs the 128-thread history entry (wide_launch).
        for (const auto lanes : {SectorNodeLaneMode::Force, SectorNodeLaneMode::Off})
        for (int width : {32, 64, 128}) {
            options.node_lane_mode = lanes;
            gpu::SectorExecution execution;
            execution.cooperative_threads = width; execution.chunk_shots = 3;
            execution.collect_statistics = width == 64;
            gpu::SectorDecoderT<Real> decoder(model, options, execution);
            std::vector<std::uint8_t> output(std::size_t(shots * model->input_parent_count()));
            decoder.batch_decode_flat(input, shots, output);
            const auto capacity = decoder.path_capacity();
            const int admitted = capacity.task_threads;
            const int eligible = lanes == SectorNodeLaneMode::Off ? 128 : width == 64 ? 64 : 512;
            const int rounds = admitted == 512 ? 2 : 1;
            require((admitted == width || admitted == eligible) &&
                        decoder.launch_task_threads(1) == (capacity.rounds <= rounds ? admitted : width),
                    "integer history uses an unqualified widened entry");
            if (width == 32 && lanes == SectorNodeLaneMode::Force) { expected = output; metadata = decoder.results(); }
            else {
                require(output == expected, "integer history widths change the physical correction");
                for (int shot = 0; shot < shots; ++shot) {
                    const auto& a = metadata[shot]; const auto& b = decoder.results()[shot];
                    require(a.valid == b.valid && a.route == b.route && a.path == b.path &&
                            a.checkpoint == b.checkpoint && a.cost == b.cost && a.repairs == b.repairs,
                            "integer history widths change candidate metadata");
                }
            }
            std::vector<std::uint8_t> one(model->input_parent_count());
            decoder.batch_decode_flat(std::span(input).first(model->detector_count()), 1, one);
            require(std::equal(one.begin(), one.end(), expected.begin()),
                    "the one-shot history task changed the correction");
        }
    }
}

static void integer_history_prefix_cases(bool bounded) {
    const auto model = sector_multipass_reference::models().front();
    const int shots = bounded ? 3 : 17;
    std::vector<std::uint8_t> input(std::size_t(shots * model->detector_count()));
    for (int shot = 0; shot < shots; ++shot) for (int d = 0; d < model->detector_count(); ++d)
        input[std::size_t(shot * model->detector_count() + d)] = model->syndrome_shift()[d] ^ std::uint8_t(((37U * shot + 11U) >> d) & 1U);
    for (const auto precision : {SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16})
    for (int limit : {1, 2, 4}) {
        SectorOptions<float> options;
        options.paths = 4; options.message_precision = precision;
        options.path_message_frac_bits = precision == SerialEnsembleMessagePrecision::Int8
            ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{5, 6, 7, 8};
        options.passes = 4; options.iterations_per_pass = {1, 2, 3, 1};
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.llr_history = LlrHistoryMode::RoundMinimum;
        options.stop_at_first_valid_path = false;
        options.arrival_cutoff = true; options.correction_limit = limit;
        options.stop_at_first_valid = true;
        std::vector<std::uint8_t> expected;
        std::vector<gpu::SectorResult> metadata;
        for (int chunk : {1, 256}) {
            gpu::SectorExecution execution;
            execution.chunk_shots = chunk; execution.cooperative_threads = 32;
            gpu::SectorDecoder decoder(model, options, execution);
            require(decoder.ordered_prefix(std::min(shots, chunk)) == (chunk == 1), "integer history prefix panel does not force both entries");
            std::vector<std::uint8_t> output(std::size_t(shots * model->input_parent_count()));
            decoder.batch_decode_flat(input, shots, output);
            if (chunk == 1) { expected = output; metadata = decoder.results(); }
            else {
                require(output == expected, "integer history prefix scratch changes the correction");
                for (int shot = 0; shot < shots; ++shot) {
                    const auto& a = metadata[shot]; const auto& b = decoder.results()[shot];
                    require(a.valid == b.valid && a.route == b.route && a.path == b.path &&
                            a.checkpoint == b.checkpoint && a.cost == b.cost,
                            "integer history prefix changes candidate selection");
                }
            }
        }
    }
}

static void explicit_recovery_cases() {
    explicit_recovery_case<float>();
    explicit_recovery_case<double>();
    explicit_recovery_case<float>(0);
    explicit_recovery_case<double>(1);
}

// The independent CPU recurrence qualifies every arithmetic form before its 32-thread entry supplies the width
// comparison.
static void integer_history_cases(bool bounded) {
    gpu::sector_integer_history_probe(bounded);
    integer_history_literal_forms<std::int8_t>(bounded);
    integer_history_literal_forms<std::int16_t>(bounded);
    integer_history_width_cases<float>(bounded);
    integer_history_width_cases<float>(bounded, SectorExactMath::Double);
    integer_history_prefix_cases(bounded);
}

static void integer_history_window_cases() {
    for (auto code : {SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16}) {
        window_cases(true, 32, false, false, code);
        window_cases(true, 32, false, false, code, true);
        memory_window_cases(code);
    }
}

// The run without an argument: random models under many options, empty and wide models, node waves and windows.
static void general_cases(bool bounded) {
    gpu::sector_vertical_cache_probe(bounded);
    multipass_recurrence_cases(bounded);
    precision_cases(bounded);
    rewrite_cases(true);
    local_storage_width_cases();
    vertical_off_cases<float>();
    vertical_off_cases<double>();
    packed_result_cases();
    rewrite_cases();
    int cases = 0;
    for (unsigned seed = 1; seed <= (bounded ? 2U : 6U); ++seed) {
        auto model = std::make_shared<SectorModel>(fixture(seed, seed == 2));
        for (int config = 0; config < (bounded ? 3 : 12); ++config) {
            SectorOptions<float> o;
            o.interface_rule = SectorInterfaceRule::MinSum;
            o.repair = SectorRepair::None;
            o.paths = config % 3 == 0 ? 1 : config % 3 == 1 ? 2 : 4;
            o.passes = 2 + config % 4;
            o.iterations_per_sector = 7;
            // Two passes are the independent pair, which refuses cold
            // visits and an early stop.
            o.warm = o.passes == 2 || config % 2 == 0;
            o.direction =
                config % 2 ? SectorDirection::Alternate : SectorDirection::LogicalSupport;
            o.stop_at_first_valid = o.passes != 2 && config % 3 == 1;
            o.stop_at_first_valid_path = config % 2 == 0;
            o.local_check_interval = config % 3;
            if (config >= 4) {
                o.min_sum_offset = .15f;
                o.min_sum_normalization = .75f;
                o.min_sum_clamp = 20;
            }
            if (config >= 8) o.passes = 6;
            if (o.stop_at_first_valid) o.min_feedback_visits = o.passes > 2 ? 1 : 0;
            run_case(model, o, config % 2 == 0);
            ++cases;
            o.interface_rule = SectorInterfaceRule::Exact;
            run_case(model, o, config % 2 == 0);
            ++cases;
            o.repair = config % 2 ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
            run_case(model, o, config % 2 == 0);
            ++cases;
        }
    }
    // Both independent first-valid controls, mandatory feedback, six visits,
    // and the rows or every path's repair under each solver.
    auto prefix_model = std::make_shared<SectorModel>(fixture(19, false));
    for (bool first_path : {false, true})
        for (bool first_checkpoint : {false, true})
            for (auto repair : {SectorRepair::None, SectorRepair::SectorLsd,
                                SectorRepair::SectorOsd}) {
                SectorOptions<float> o;
                o.interface_rule = SectorInterfaceRule::MinSum;
                o.paths = 4;
                o.passes = 6;
                o.iterations_per_sector = 9;
                o.min_feedback_visits = 2;
                o.stop_at_first_valid = first_checkpoint;
                o.stop_at_first_valid_path = first_path;
                o.repair = repair;
                run_case(prefix_model, o, true);
                ++cases;
            }
    for (int shape = 0; shape < 3; ++shape) {
        SectorModelInput empty;
        empty.detector_count = shape ? 2 : 0;
        empty.observable_count = shape == 2 ? 1 : 0;
        empty.detector_sector =
            shape ? std::vector<std::uint8_t>{0, 1} : std::vector<std::uint8_t>{};
        empty.parent_det_ptr = {0};
        empty.parent_obs_ptr = {0};
        if (shape == 2) {
            empty.probabilities = {1, 0};
            empty.parent_det_ptr = {0, 1, 2};
            empty.parent_det_ind = {0, 1};
            empty.parent_obs_ptr = {0, 1, 1};
            empty.parent_obs_ind = {0};
        }
        SectorOptions<float> opts;
        opts.repair = SectorRepair::None;
        opts.interface_rule = SectorInterfaceRule::MinSum;
        auto empty_model = std::make_shared<SectorModel>(std::move(empty));
        run_case(empty_model, opts, true);
        for (int paths : {4, 33}) {
            opts.paths = paths;
            run_case(empty_model, opts, true);
        }
    }
    // Compact grouping of four detector rows has at most eight columns
    // in a check, however many parents the fixture contains. Singleton
    // parent columns force the multi-stride warp edge reducer instead.
    auto wide = std::make_shared<SectorModel>(fixture(2, true), SectorDecomposition::Parent);
    require(std::max(wide->sector(0).max_row_degree, wide->sector(1).max_row_degree) > 32,
            "wide-row fixture did not enter the warp's multi-stride edge loop");
    SectorOptions<float> wide_options;
    wide_options.paths = 3;
    wide_options.passes = 5;
    wide_options.iterations_per_sector = 7;
    wide_options.stop_at_first_valid_path = false;
    for (auto rule : {SectorInterfaceRule::MinSum, SectorInterfaceRule::Exact}) {
        wide_options.interface_rule = rule;
        run_case(wide, wide_options, true);
    }
    node_wave_cases(bounded);
    candidate_cases();
    prefix_workspace_cases();
    logical_sector_cases<float>(false);
    logical_sector_cases<double>(false);
    window_cases(bounded, 32);
    window_model_validation();
    require(prefix_early && prefix_late && prefix_failed && prefix_repaired,
            "ordered-prefix fixtures did not exercise every selection/repair route");
    require(selected_lifts > 0 && selected_repairs > 0, "the fixtures must select lifts and enter repair");
    std::cout << "Ordered-prefix observations early=" << prefix_early << " late=" << prefix_late
              << " all-failed=" << prefix_failed << " repaired=" << prefix_repaired << '\n';
    require(wave_tiles > 0 && wave_rows > 0, "node-wave fixtures did not execute parallel rows");
    std::cout << "Node-wave observations tiles=" << wave_tiles << " rows=" << wave_rows << '\n';
    std::cout << "CUDA sector/window parity passed " << 2 * cases
              << " launch configurations plus empty/fixed models, node waves and windows\n";
}

int main(int argc, char** argv) {
    static constexpr Run runs[] = {
        {"general", [](bool bounded) { general_cases(bounded); }},
        {"arrival", [](bool bounded) { arrival_cases(bounded); }},
        {"auto-owner-replay", [](bool) {
             auto_owner_replay_case<float>(); auto_owner_replay_case<double>();
         }},
        {"automatic-chunk-launch", [](bool) { automatic_chunk_launch_cases(); }},
        {"automatic-chunk-rule", [](bool) { automatic_chunk_rule_cases(); }},
        {"b1-tasks", [](bool bounded) { b1_task_cases(bounded); b1_task_cases(bounded, true); }},
        {"cluster-tasks", [](bool bounded) { cluster_task_cases(bounded); }},
        {"code-interface", [](bool bounded) { code_interface_cases<float>(bounded); }},
        {"code-tables", [](bool) { gpu::sector_code_table_probe(); gpu::sector_tie_scan_probe(); }},
        {"concurrent-paths", [](bool) { concurrent_path_cases(32); concurrent_path_cases(128); }},
        {"cooperative", [](bool bounded) { cooperative_cases(bounded); }},
        {"cooperative-windows", [](bool) { for (int width : {64, 128}) window_cases(true, width, true); }},
        {"correction-limit", [](bool bounded) {
             correction_limit_cases(32, bounded); correction_limit_cases(128, bounded);
         }},
        {"duplicate-edges", [](bool) { duplicate_edge_cases(); }},
        {"every-path", [](bool) { every_path_cases(32); every_path_cases(128); }},
        {"exact-lane", [](bool) {
             for (bool node_waves : {false, true}) path_storage_exact_cases(node_waves, SectorExactMath::Lane);
             exact_lane_tie_cases();
             evidence_degree_cases();
         }},
        {"explicit-recovery", [](bool) { explicit_recovery_cases(); }},
        {"f64", [](bool) { f64_cases(); }},
        {"f64-exact", [](bool) { f64_exact_cases(); }},
        {"fork-tasks", [](bool bounded) { fork_task_cases(bounded); }},
        {"hard-reweight", [](bool bounded) { hard_reweight_cases(bounded); }},
        {"hard-reweight-windows", [](bool) {
             for (int width : {32, 128}) window_cases(true, width, width == 128, true);
         }},
        {"history-rows", [](bool bounded) { gpu::sector_history_rows_probe(bounded); }},
        {"host-api", [](bool) { host_api_cases(); }},
        {"integer-history", [](bool bounded) { integer_history_cases(bounded); }},
        {"integer-history-windows", [](bool) { integer_history_window_cases(); }},
        {"intervisit", [](bool bounded) { intervisit_cases(bounded); }},
        {"intervisit-memory", [](bool) {
             intervisit_memory_cases<float>(); intervisit_memory_cases<double>();
         }},
        {"lean-calls", [](bool) { lean_call_cases(); }},
        {"lift-index", [](bool bounded) { gpu::sector_lift_index_probe(bounded); }},
        {"logical-projection", [](bool) { logical_projection_cases<float>(); logical_projection_cases<double>(); }},
        {"logical-sector", [](bool bounded) {
             logical_sector_cases<float>(bounded); logical_sector_cases<double>(bounded);
         }},
        {"logical-sector-small", [](bool bounded) {
             logical_sector_cases<float>(bounded, 8); logical_sector_cases<double>(bounded, 8);
         }},
        {"logical-sector-windows", [](bool) {
             for (bool hard : {false, true}) for (int width : {32, 128}) logical_sector_window_cases(width, hard);
         }},
        {"lsd-growth", [](bool) { lsd_growth_cases(); }},
        {"memory", [](bool) { memory_cases(); }},
        {"memory-readmission", [](bool) { memory_readmission_case(); }},
        {"node-waves", [](bool bounded) { uncaptured_wave_cases(bounded); }},
        {"path-alpha", [](bool) { path_alpha_cases(); }},
        {"path-fractions", [](bool) { path_alpha_cases(true); }},
        {"path-policy-rescan", [](bool) { path_alpha_cases(false, true); }},
        {"path-storage", [](bool) {
             path_storage_host_cases(); path_storage_preparation_cases(); path_storage_cases();
         }},
        {"path-storage-exact", [](bool) { path_storage_exact_cases(); }},
        {"path-storage-node-waves", [](bool) { path_storage_cases(true); path_storage_exact_cases(true); }},
        {"preempt-work", [](bool) { gpu::sector_preempt_work_probe(); hard_reweight_cases(true, true); }},
        {"refine-empty-call", [](bool) { refine_empty_call_cases(); }},
        {"repair-workspace", [](bool bounded) { repair_workspace_host_cases(); repair_workspace_cases(bounded); }},
        {"rewritten-window-repair", [](bool) { rewritten_window_repair_cases(); }},
        {"row-tiles", [](bool) { row_tile_cases(); }},
        {"statistics", [](bool bounded) { statistics_cases<float>(bounded); statistics_cases<double>(bounded); }},
        {"zero-row", [](bool) { zero_row_cases(); }},
    };
    return make_run(runs, argc, argv);
}
