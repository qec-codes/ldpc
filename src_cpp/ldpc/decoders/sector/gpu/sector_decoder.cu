// The trajectories of the sector-passing decoder on the device. One task of 32, 64 or 128
// threads, or in a small launch whose paths run at once one of 512 or of a four-block
// cluster (launch_task_threads), runs one path. The task owns the path's priors,
// publications and messages, and groups and row edges cooperate inside it. A launch with
// a repair between two visits advances from the host, a stage at a time. Two blocks of
// the implementation struct are fragments included inside it at their own sites: the
// kernel selection and the launch policy (sector_decoder_kernel_policy.inc) and the
// storage views, the repair solves and the launches (sector_decoder_launch.inc).
#include "../../core/channel_llr.hpp"
#include "../../core/gpu/repair_decoder.hpp"
#include "../../core/gpu/repair_workspace.hpp"
#include "../../core/gpu/buffer_plan.hpp"
#include "../../core/gpu/buffer_watch.hpp"
#include "../../core/gpu/chunk_stream.hpp"
#include "../../core/gpu/logical_projection.cuh"
#include "../../core/gpu/runtime.hpp"
#include "../shared/sector_commit_votes.hpp"
#include "../shared/sector_numerics.hpp"
#include "../shared/sector_pass_plan.hpp"
#include "../shared/sector_schedule.hpp"
#include "../shared/sector_phi.hpp"
#include "../shared/sector_quantization.hpp"
#include "../shared/sector_vertical_cache.hpp"
#include "../shared/sector_initial_priors.hpp"
#include "../shared/sector_quantization_report.hpp"
#include "../shared/sector_projection.hpp"
#include "sector_tiles.hpp"
#include "sector_kernels.cuh"
#include "sector_joint.cuh"
#include "sector_decoder.hpp"
#include "../../../utils/axis_layering.hpp"
#include "../../../utils/axis_orders.hpp"
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <climits>
#ifdef LDPC_SECTOR_TEST_PROBES
#include <cstdio>
#include "sector_lift_probe.hpp"
#include "../sector_multipass_reference.hpp"
#include "sector_code_interface_probe.hpp"
#endif
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <optional>

namespace ldpc::gpu {
using namespace sector_kernels;
namespace {
constexpr int storage_type(SerialEnsembleMessagePrecision precision) noexcept {
    return precision == SerialEnsembleMessagePrecision::Float ? 0
        : precision == SerialEnsembleMessagePrecision::Int16 ? 1 : 2;
}

std::size_t checked_sum(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::length_error("CUDA shape overflow");
    return a + b;
}

std::size_t aligned_offset(std::size_t offset, std::size_t alignment) {
    const auto remainder = offset % alignment;
    return remainder ? checked_sum(offset, alignment - remainder) : offset;
}

std::size_t combined_alignment(std::size_t first, std::size_t second) {
    return checked_product(first / std::gcd(first, second), second);
}
// Typed records first, then the error and byte output: no padding to transfer
// or initialise. Layout depends only on a graph's chunk and output mode.
struct ResultLayout {
    std::size_t error, output, bytes;
};
ResultLayout result_layout(std::size_t shots, std::size_t width) {
    const auto records = checked_product(shots, sizeof(SectorResult));
    const auto payload = checked_product(shots, sizeof(SectorResult) + width);
    if (payload > std::numeric_limits<std::size_t>::max() - sizeof(int))
        throw std::length_error("CUDA sector result size overflow");
    return {records, records + sizeof(int), payload + sizeof(int)};
}
#ifdef LDPC_SECTOR_TEST_PROBES
#include "sector_vertical_probe.inc"
#include "sector_code_probe.inc"
#endif
// The active rows of an unrefined sector's solve (mask entries set), added to `count`.
__global__ void count_active_rows(const std::uint8_t* active, std::size_t rows, unsigned long long* count) {
    unsigned long long mine = 0;
    for (std::size_t r = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; r < rows; r += std::size_t(gridDim.x) * blockDim.x)
        mine += active[r] != 0;
    for (int offset = 16; offset; offset >>= 1) mine += __shfl_down_sync(0xffffffffu, mine, offset);
    if ((threadIdx.x & 31) == 0 && mine) atomicAdd(count, mine);
}
// Lists the slots a launch has left to run by their flags, or with `active` the rows a solve takes; the list's two words
// are zero. A warp takes its places in one step.
__global__ void list_live_slots(const unsigned *flags, const std::uint8_t *active, std::size_t slots, SlotList list) {
    const unsigned lane = threadIdx.x & 31;
    for (std::size_t first = std::size_t(blockIdx.x) * blockDim.x; first < slots;
         first += std::size_t(gridDim.x) * blockDim.x) {
        const std::size_t slot = first + threadIdx.x;
        const unsigned live = __ballot_sync(
            0xffffffffu, slot < slots && (active ? active[slot] != 0 : !(flags[slot] & SegmentState::Done)));
        if (!live) continue;
        const unsigned at = __shfl_sync(0xffffffffu, lane ? 0U : atomicAdd(list.count(), unsigned(__popc(live))), 0);
        if (live >> lane & 1U) list.slots()[at + __popc(live & ((1U << lane) - 1))] = unsigned(slot);
    }
}
// SectorOptions::commit_votes on a launch that runs a shot's paths in two parts: keeps the paths from `first` on out of
// the first. A segment read as done runs nothing, and a record that is proved without a correction takes no repair,
// no vote and no place in the selection.
__global__ void hold_paths(SectorResult *results, unsigned *flags, int paths, int first, std::size_t slots) {
    for (std::size_t slot = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; slot < slots;
         slot += std::size_t(gridDim.x) * blockDim.x) {
        if (int(slot % std::size_t(paths)) < first) continue;
        SectorResult held;
        held.proved = true;
        results[slot] = held;
        flags[slot] = SegmentState::Initialized | SegmentState::Done;
    }
}
// The votes of a shot's paths [0, ran) after one part of such a launch, one warp a shot: a path behind the settling one
// takes no repair, no vote and no place in the selection either, and a shot that has not ended starts the held paths. A
// shot whose last path is still held after the second part has ended before it.
template <class Real>
__global__ void count_votes(Plan<Real> p, Storage<Real> storage, unsigned *flags, int votes, int ran, std::size_t shots) {
    const std::size_t shot = blockIdx.x;
    if (shot >= shots) return;
    SectorResult *const records = storage.results + shot * p.paths;
    if (ran == p.paths && records[ran - 1].proved && !records[ran - 1].valid) return;
    const int settled = voted_paths(p, storage, shot, votes, ran);
    for (int path = settled + int(threadIdx.x); settled && path < ran; path += 32) {
        records[path].proved = true;
        records[path].valid = false;
    }
    for (int path = ran + int(threadIdx.x); !settled && path < p.paths; path += 32) flags[shot * p.paths + path] = 0;
}
} // namespace

#ifdef LDPC_SECTOR_TEST_PROBES
void sector_vertical_cache_probe(bool bounded) {
    DeviceGuard guard(0);
    run_vertical_probe<float>(bounded, 6, 127);
    for (int fraction = 5; fraction <= 8; ++fraction)
        if (!bounded || fraction == 5 || fraction == 8)
            run_vertical_probe<std::int16_t>(bounded, fraction, 32767);
    for (int fraction = 0; fraction <= 6; ++fraction)
        if (!bounded || fraction == 0 || fraction == 6)
            run_vertical_probe<std::int8_t>(bounded, fraction, 127);
}
void sector_preempt_work_probe() {
    DeviceGuard guard(0);
    run_preempt_work_probe<32, false>(); run_preempt_work_probe<32, true>();
    run_preempt_work_probe<128, false>(); run_preempt_work_probe<128, true>();
    run_preempt_work_probe<512, false>(); run_preempt_work_probe<512, true>();
}
void sector_tie_scan_probe() {
    DeviceGuard guard(0);
    for (int parents : {1, 5, 128, 129, 512, 3000, 3001}) run_tie_scan_probe(parents);
}
void sector_code_table_probe() {
    DeviceGuard guard(0);
    for (int f = 0; f <= 3; ++f)
        for (const double cap : {1.0, 30.0, 60.0})
            for (const int group : {2, 31}) {
                run_code_table_probe<float>(f, cap, group);
                run_code_table_probe<double>(f, cap, group);
            }
}
#endif

template <class Real> struct SectorDecoderT<Real>::Impl {
    std::shared_ptr<const SectorModel> model;
    SectorOptions<Real> options;
    SectorExecution execution;
    const bool automatic_chunk;
    // An automatic chunk is current until trim(); the next growth re-admits it (readmit).
    bool admitted = true;
    SectorLeases leases;
    SectorChunkRecord chunk_record;
    std::size_t wave_chunk = 0;  // one resident wave within the frame budget: what an admission's floor aims at
    sector_detail::SectorExecutionShape last_execution_shape;
    const char *last_execution_entry = "none";
    bool last_execution_logical = false;
    SectorLaunchInfo launch_info;
    SectorLaunchInfo history_concurrent_info;
    std::size_t bounded_segmented_wave{};
    std::unique_ptr<const SectorPassPlan> passes;
    std::vector<std::vector<int>> host_orders;
    // Some path runs prior_policy = hard_reweight: the shared rule plan (the CPU family's).
    std::shared_ptr<const sector_detail::HardReweightPlan> reweight;
    std::optional<quantization::SectorQuantizationReport> quantization_report;
    Plan<Real> plan{};
    cudaStream_t stream{};
    struct RowTileBuffers {
        Buffer<std::size_t> ptr;
        Buffer<RowTile> tiles;
        Buffer<TileRow> rows;
        Buffer<std::uint16_t> places;
        RowTileView view() const { return {ptr.data(), tiles.data(), rows.data(), places.data()}; }
        std::size_t bytes() const { return ptr.bytes() + tiles.bytes() + rows.bytes() + places.bytes(); }
    };
    struct DeviceGraph {
        Buffer<int> ptr, ind, detectors, groups, parents, orders, csc_ptr, csc_edge, csc_row, factor_order, slots;
        Buffer<int> proof_ptr, proof_ind, proof_detectors;  // original rows, for a rewritten sector only
        Buffer<sector_detail::SectorRewritePlan::RowXor> row_xors;
        Buffer<std::size_t> order_ptr;
        Buffer<std::uint8_t> vertical;
        // The same waves cut at the configured task's width, at the 512-thread batch-one task's (b1_launch) and at the
        // cluster task's 2048 lanes (cluster_launch).
        RowTileBuffers row_tiles, b1_row_tiles, cluster_row_tiles;
        Buffer<ColumnTile> column_tiles;
        Buffer<std::size_t> column_tile_ptr;
        Buffer<Real> alpha0, exclusion;
        Buffer<GroupTerm<Real>> group_terms;
        Buffer<Slot<Real>> factor_slots;
        Buffer<std::uint8_t> exclusion_negative;
    } graph[2];
    Buffer<double> lambda, cavity_phi, prefix;
    Buffer<Real> prior;  // Plan::prior on a float32 owner
    // The int8 paths' interfaces on codes: one table set per distinct int8 fraction and one view per path.
    struct DeviceCode {
        Buffer<sector_detail::SectorPhiTable> table;
        Buffer<std::int8_t> lambda;
        Buffer<std::int8_t> alpha0[2], exclusion[2];
        Buffer<std::int32_t> excl_phi[2];
        Buffer<std::uint8_t> negative[2];
        std::size_t bytes() const noexcept {
            std::size_t total = table.bytes() + lambda.bytes();
            for (int s = 0; s < 2; ++s)
                total += alpha0[s].bytes() + exclusion[s].bytes() + excl_phi[s].bytes() + negative[s].bytes();
            return total;
        }
    };
    std::vector<DeviceCode> device_code;
    // The int16 paths' interfaces on codes, one table set per distinct int16 fraction (SectorPhiTable16).
    struct DeviceCode16 {
        Buffer<CodeTable16> table;
        Buffer<std::uint32_t> phi;
        Buffer<std::int32_t> inv_entry;
        Buffer<std::int16_t> lambda;
        Buffer<std::int16_t> alpha0[2], exclusion[2];
        Buffer<std::int32_t> excl_phi[2];
        Buffer<std::uint8_t> negative[2];
        std::size_t bytes() const noexcept {
            std::size_t total = table.bytes() + phi.bytes() + inv_entry.bytes() + lambda.bytes();
            for (int s = 0; s < 2; ++s)
                total += alpha0[s].bytes() + exclusion[s].bytes() + excl_phi[s].bytes() + negative[s].bytes();
            return total;
        }
    };
    std::vector<DeviceCode16> device_code16;
    Buffer<CodeInterface<Real>> code_paths;
    Buffer<int> obs_ptr, obs_ind, original, tree_parents, tree_edges, closed_roots;
    Buffer<std::uint8_t> shift, logical_shift, fixed;
    Buffer<SectorPassPlan::Visit> schedule;
    Buffer<sector_detail::SectorPathNumerics<Real>> path_numerics;
    Buffer<std::uint8_t> path_storage_types;
    Buffer<int> path_storage_indices;
    Buffer<std::size_t> schedule_ptr;
    Buffer<int> last_checkpoint;
    Buffer<int> proof_lift;  // proof = logical_sector: Plan::proof_lift
    Buffer<std::uint8_t> segment_hard[2];
    Buffer<std::size_t> segment_cursor;
    Buffer<unsigned> segment_flags, slot_list;
    // Per-path exchange records and hard_reweight (reweight_trajectories): the immutable tables PathExchanges
    // reads (configure_exchanges) and, when a warm hard path refolds sparsely, each slot's last hard prior.
    struct DeviceExchanges {
        Buffer<std::uint8_t> policy;
        Buffer<int> targets, ptr[2], source[2], reached_ptr[2], reached[2];
        Buffer<Real> alpha0[2], target[2];
        Buffer<Real> minsum_alpha0[2], minsum_exclusion[2];
        Buffer<std::uint8_t> minsum_negative[2];
        std::size_t bytes() const noexcept {
            std::size_t total = policy.bytes() + targets.bytes();
            for (int t = 0; t < 2; ++t)
                total += ptr[t].bytes() + source[t].bytes() + reached_ptr[t].bytes() + reached[t].bytes() +
                         alpha0[t].bytes() + target[t].bytes() +
                         minsum_alpha0[t].bytes() + minsum_exclusion[t].bytes() + minsum_negative[t].bytes();
            return total;
        }
    } exchange_tables;
    PathExchanges<Real> exchanges{};
    bool sparse_priors{};
    bool soft_cohort{};      // every path soft without a record of its own, on the exchange entry (takes_soft_exchange)
    bool plain_exchanges{};  // no vertical path and no min-sum path: the cohort's records are PlainPathExchanges
    bool three_visits{};     // of these, every soft path has the visits of ThreeVisitExchanges
    Buffer<Real> hard_prior[2];
    // Bit s of entry k: some path's k-th visit is on sector s, a sector repair solves, so only that stage's
    // solver chain for s has a pending problem (per-path exchanges: some hard path's k-th pause reads s's row).
    std::vector<std::uint8_t> stage_sectors;
    // cudaMalloc supplies alignment for every admitted local code type.
    // Byte-sized allocation keeps integer storage genuinely narrow.
    Buffer<std::uint8_t> posterior[2], messages[2], row_cache, saved_messages, dirty_rows;
    Buffer<std::uint8_t> publication[2];
    Buffer<std::uint8_t> cavity;
    Buffer<unsigned> threshold, best, lift;
    Buffer<std::uint8_t> residual, local_target[2];
    Buffer<SectorResult> path_results;
    Buffer<int> error, repair_count, lowest_valid, path_conv, conv_count;
    // lsd_refine: one word a shot of a launch, the shots whose solves collected or filled their arena.
    Buffer<unsigned> refine_shots;
    // lsd_refine: both sectors' solvers count into the first seven words (lsd_detail::RefineTotals order); the
    // eighth counts the solves of the sectors the refinement cannot run on (unrefined_sectors), their rows at order 0.
    Buffer<unsigned long long> refine_totals;
    static constexpr std::size_t kRefineWords = 8;
    // lsd_refine: bit s set where sector s's compact matrix is past every kernel with a refine instance
    // (RepairDecoder::refine_fits); that sector's solver runs order 0 and counts its solves in refine_totals[7].
    unsigned unrefined_sectors = 0;
    // Plan::first_stage: the checkpoint-0 frames (bytes), publications, saved flags, prices and soft paths.
    Buffer<std::uint8_t> stage0_post, stage0_saved;
    Buffer<int> soft_index;
    Buffer<Real> stage0_pub, history[2];
    // No soft path visits the proof sector's companion behind checkpoint 0, so its publication frame still holds, in
    // the same slots, what the price reads, and `stage0_pub` stays empty.
    bool companion_stands = false;
    // Integer and mixed history: one full typed plane and canonical completed
    // count per sector. Every round-minimum history keeps independent
    // checkpoint-0 final values beside the saved frame. The common workspace
    // walk retains and prices every bank.
    Buffer<std::uint8_t> visit_history[2], stage0_final;
    Buffer<int> history_completed[2];
    Buffer<double> path_price;
    // The batch-one host call (`lean_call`: a call of one-shot chunks) skips the per-call resets of the error word,
    // proved-path minimum and segment flags; its finalise leaves them reset instead. (The converged-path counts keep
    // their reset: a call's counts stay readable after it.) `call_state_clean`: they hold their reset values now.
    // Every other launch, a workspace growth or release and a failed call clear it, and a lean call then resets
    // them first, outside any captured graph.
    bool lean_call = false, call_state_clean = false;
    // The zero row (the pipeline owner's): one all-zero host shot's published answer and record, physical [0] and
    // logical [1], kept the first time a joined one-shot call proves it. The launch is deterministic and the model
    // fixed for an owner's life, so a later all-zero shot republishes them and launches nothing. An owner that
    // collects statistics takes the ordinary route: its readbacks describe executed work. Under lsd_refine the
    // row keeps the proving call's refinement counts too, and `republished_refine` names them while the last
    // call was a republished one.
    struct ZeroRow {
        bool held = false;
        std::vector<std::uint8_t> row;
        SectorResult result;
        lsd_detail::RefineTotals refine;
        std::uint64_t unrefined = 0;
    } zero_rows[2];
    const lsd_detail::RefineTotals *republished_refine = nullptr;
    std::uint64_t republished_unrefined = 0;
    // A host call of one chunk resets the refinement counts
    // inside its launch (a graph key).
    bool refine_reset_in_launch = false;
    std::unique_ptr<RepairDecoder<Real, true>> lsd[2];
    std::unique_ptr<RepairDecoder<Real, false>> osd[2];
    // Whether repair solves sector s: both, or under proof = logical_sector the proof sector alone.
    bool repairs(int s) const noexcept { return plan.proof_sector < 0 || s == plan.proof_sector; }
    // A float32 owner runs float, int16, int8 and mixed local stores; a float64 owner runs the float store alone
    // (prepare_sector refuses the rest), so its integer and mixed entries are never named.
    static constexpr bool integer_stores = std::is_same_v<Real, float>;
    bool typed_history() const noexcept {
        return options.llr_history == LlrHistoryMode::RoundMinimum &&
            (mixed_storage || sector_path_message_precision(options, 0) != SerialEnsembleMessagePrecision::Float);
    }
    template <typename Code> VisitHistoryView<Code> history_view() {
        return {reinterpret_cast<Code *>(visit_history[0].data()),
                reinterpret_cast<Code *>(visit_history[1].data()),
                history_completed[0].data(), history_completed[1].data(),
                reinterpret_cast<Code *>(stage0_final.data())};
    }
    MixedVisitHistoryView<Real> mixed_history_view() {
        const auto view = [&]<typename Code>(int type) {
            return VisitHistoryView<Code>{
                static_cast<Code *>(offset_bytes(visit_history[0].data(), mixed_layout.posterior_offset[type][0])),
                static_cast<Code *>(offset_bytes(visit_history[1].data(), mixed_layout.posterior_offset[type][1])),
                history_completed[0].data(), history_completed[1].data()};
        };
        return {view.template operator()<Real>(0), view.template operator()<std::int16_t>(1),
                view.template operator()<std::int8_t>(2)};
    }
    // Whether sector s has an order-0 repair owner: a sector repair solves and, under hard_reweight, either
    // sector (its auxiliary solve certifies the row a consuming visit of the other reads).
    bool solves(int s) const noexcept {
        const auto &g = model->local_graph(s);
        return options.repair != SectorRepair::None && (repairs(s) || reweight) && g.rows && g.columns;
    }
    template <class Read> std::size_t repair_stat(int sector, Read read) const {
        if (sector < 0 || sector > 1)
            throw std::out_of_range("CUDA sector: repair sector must be 0 or 1");
        if (lsd[sector]) return read(*lsd[sector]);
        if (osd[sector]) return read(*osd[sector]);
        return 0;
    }
    Buffer<std::uint8_t> repair_target[2], repair_output[2], repair_ok[2], repair_active[2];
    Buffer<Real> repair_llrs[2];
    // One producer/consumer queue reused in stream order across sectors and
    // repair steps. Header is [count, cursor], followed by original shot IDs.
    // Results of at most 4096 bytes (a batch-one call's) are stored by finalise straight into mapped pinned staging.
    ChunkStream transport{true};
    std::vector<SectorResult> results;
    bool mixed_storage{};
    // A float32 cohort with a vertical path under path-order arrival launches the Preempt instance of the per-path
    // exchange entry (its vertical visits leave a decided shot early); every other launch keeps the plain one.
    bool preempt_vertical{};
    std::vector<int> host_path_storage_indices;
    std::array<SerialEnsembleMessagePrecision, 3> storage_precisions{
        SerialEnsembleMessagePrecision::Float,
        SerialEnsembleMessagePrecision::Int16,
        SerialEnsembleMessagePrecision::Int8};
    struct MixedLayout {
        std::array<int, 3> paths_per_type{};
        std::array<std::array<std::size_t, 2>, 3> posterior_offset{};
        std::array<std::array<std::size_t, 2>, 3> messages_offset{};
        std::array<std::size_t, 3> row_cache_offset{};
        std::array<std::size_t, 3> saved_offset{};
        std::array<std::size_t, 2> posterior_bytes{};
        std::array<std::size_t, 2> messages_bytes{};
        std::array<std::size_t, 2> messages_stride{};
        std::size_t row_cache_stride{}, saved_stride{};
        std::size_t row_cache_bytes{}, saved_bytes{};
    } mixed_layout;
    std::size_t capacity{}, host_capacity{}, generation{}, captures{}, launches{}, age{};
    // (shot, path) tasks the device holds at once at 128 threads a task: the
    // bound of a wide concurrent launch (wide_launch); 0 when none is taken.
    std::size_t wide_capacity{};
    // (shot, path) tasks a call may run as cluster batch-one tasks (cluster_launch); 0 when none is taken.
    std::size_t cluster_capacity{};
    // (shot, path) tasks the device holds at once as 512-thread batch-one tasks, one a multiprocessor; 0 when none
    // is taken. A call takes them while its tasks fill at most kB1Rounds rounds of that (b1_launch).
    std::size_t b1_capacity{};
    // Two rounds of 512-thread tasks end before one round of 128-thread tasks; three do not on the largest codes.
    static constexpr std::size_t kB1Rounds = 2;
    // The automatic chunk (configure) holds kChunkWaves times the shots the device runs at once, or the shots whose
    // trajectory frames fill kChunkFrameBytes where those are more, and never more than fits. Measured on superdense
    // d5 to d13, surface d5 and d7, BB72 and BB144 at p = 1e-3 on the RTX 5090, the RTX 5070 Ti and the GH200: the
    // largest chunk that fits is less than 2% faster. Half the chunk is 5 to 14% slower on the GH200 (surface d5 and d9,
    // superdense d9, BB72).
    static constexpr std::size_t kChunkWaves = 192, kChunkFrameBytes = std::size_t(16) << 30;
    bool stream_reserved{};
    struct Cache : CudaGraph {
        std::size_t shots{}, age{}, slot{};
        int first{};  // voting_paths
        bool logical{}, streamed{}, lean{}, refine_reset{};
        void clear() noexcept {
            CudaGraph::clear();
            *this = Cache{};
        }
    };
    std::array<Cache, 8> cache{};
    // Four keys (a full chunk and a tail, each with and without the logical
    // projection) is one transport slot's working set. The slot is part of the
    // key, so the streamed transport's two slots need twice as many: a cache
    // sized for one slot evicts the entry the next chunk asks for, on every call.
    std::size_t graph_capacity() const noexcept {
        return stream_reserved ? cache.size() : cache.size() / 2;
    }
    template <class T> void upload(Buffer<T> &target, std::span<const T> values) {
        target.upload(values.data(), values.size(), stream);
        // Constructor temporaries cannot be released before upload completes.
        check(cudaStreamSynchronize(stream), "sector model upload");
    }
    template <class T> void upload(Buffer<T> &target, const std::vector<T> &values) {
        upload(target, std::span<const T>(values));
    }
    Impl(std::shared_ptr<const SectorModel> m, SectorOptions<Real> opts, SectorExecution ex,
         std::unique_ptr<const SectorPassPlan> prepared_passes, std::vector<std::vector<int>> prepared_orders,
         std::shared_ptr<const sector_detail::HardReweightPlan> prepared_reweight)
        : model(std::move(m)), options(std::move(opts)), execution(ex),
          automatic_chunk(ex.chunk_shots == 0),
          passes(std::move(prepared_passes)), host_orders(std::move(prepared_orders)),
          reweight(std::move(prepared_reweight)) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create sector stream");
        try {
            configure();
        } catch (...) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
            throw;
        }
    }
    void release_fork() noexcept {
        if (join_event) (void)cudaEventDestroy(join_event);
        if (fork_event) (void)cudaEventDestroy(fork_event);
        if (side_stream) (void)cudaStreamDestroy(side_stream);
        join_event = fork_event = nullptr;
        side_stream = nullptr;
    }
    ~Impl() {
        transport.drain(stream);
        clear_cache();
        release_fork();
        if (stream)
            (void)cudaStreamDestroy(stream);
    }
    void clear_cache() noexcept {
        for (auto &entry : cache)
            entry.clear();
    }
    static std::size_t value_bytes(SerialEnsembleMessagePrecision precision) {
        if (precision == SerialEnsembleMessagePrecision::Int16) return sizeof(std::int16_t);
        if (precision == SerialEnsembleMessagePrecision::Int8) return sizeof(std::int8_t);
        return sizeof(Real);
    }
    static std::size_t value_alignment(SerialEnsembleMessagePrecision precision) {
        if (precision == SerialEnsembleMessagePrecision::Int16) return alignof(std::int16_t);
        if (precision == SerialEnsembleMessagePrecision::Int8) return alignof(std::int8_t);
        return alignof(Real);
    }
    static std::size_t cache_bytes(SerialEnsembleMessagePrecision precision) {
        if (precision == SerialEnsembleMessagePrecision::Int16)
            return sizeof(CacheRecord<std::int16_t>);
        if (precision == SerialEnsembleMessagePrecision::Int8)
            return sizeof(CacheRecord<std::int8_t>);
        return sizeof(CacheRecord<Real>);
    }
    static std::size_t cache_alignment(SerialEnsembleMessagePrecision precision) {
        if (precision == SerialEnsembleMessagePrecision::Int16)
            return alignof(CacheRecord<std::int16_t>);
        if (precision == SerialEnsembleMessagePrecision::Int8)
            return alignof(CacheRecord<std::int8_t>);
        return alignof(CacheRecord<Real>);
    }
#include "sector_decoder_kernel_policy.inc"
#include "sector_joint_launch.inc"
    // Sector s's solver I/O banks: the first-stage batch stacks the checkpoint-0 problems after the terminal ones
    // on the proof sector, so one solve covers both.
    std::size_t repair_banks(int s) const noexcept { return plan.first_stage && s == plan.proof_sector ? 2 : 1; }
    void configure() {
        mixed_storage = sector_uses_mixed_message_precision(options);
        if (mixed_storage) {
            std::vector<std::uint8_t> types(static_cast<std::size_t>(options.paths));
            host_path_storage_indices.resize(static_cast<std::size_t>(options.paths));
            for (int path = 0; path < options.paths; ++path) {
                const int type = storage_type(sector_path_message_precision(options, path));
                types[static_cast<std::size_t>(path)] = static_cast<std::uint8_t>(type);
                host_path_storage_indices[static_cast<std::size_t>(path)] =
                    mixed_layout.paths_per_type[type]++;
            }
            upload(path_storage_types, types);
            upload(path_storage_indices, host_path_storage_indices);
        }
        const auto numerics = sector_detail::prepare_sector_path_numerics(options);
        plan.normalization = numerics.front().normalization;
        plan.q16 = numerics.front().q16;
        plan.q8 = numerics.front().q8;
        if (numerics.size() > 1) {
            upload(path_numerics, numerics);
            plan.path_numerics = path_numerics.data();
        }
        soft_cohort = takes_soft_exchange();
        // A float32 cohort with a vertical path under path-order arrival launches the Preempt instance of the
        // exchange entry, so the queries below describe that instance.
        if constexpr (std::is_same_v<Real, float>)
            if (arrival())
                for (int path = 0; path < options.paths; ++path)
                    for (int s = 0; s < 2; ++s)
                        preempt_vertical |= sector_path_axis(options, path, s) == SectorAxis::Vertical;
        const auto query_entry = [&](auto kernel, SectorLaunchInfo& info) {
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                      &info.active_blocks_per_sm, kernel,
                      execution.cooperative_threads, 0),
                  "sector trajectory occupancy");
            cudaFuncAttributes attributes{};
            check(cudaFuncGetAttributes(&attributes, kernel), "sector trajectory resources");
            info.registers_per_thread = attributes.numRegs;
        };
        const auto query_trajectory = [&](auto kernel) { query_entry(kernel, launch_info); };
        if (typed_history()) {
            const auto query_history = [&]<bool NodeWaves>() {
                query_trajectory(this->template history_kernel<NodeWaves>(ordered_prefix()));
                query_entry(this->template history_kernel<NodeWaves>(false), history_concurrent_info);
            };
            if (options.node_lane_mode == SectorNodeLaneMode::Force) query_history.template operator()<true>();
            else query_history.template operator()<false>();
        } else if (exchange_route()) {
            if (options.node_lane_mode == SectorNodeLaneMode::Force)
                query_trajectory(this->template reweight_kernel<true>());
            else query_trajectory(this->template reweight_kernel<false>());
        } else if (segmented()) {
            if (mixed_storage) {
                if (options.node_lane_mode == SectorNodeLaneMode::Force)
                    query_trajectory(this->template mixed_segmented_kernel<true>());
                else query_trajectory(this->template mixed_segmented_kernel<false>());
            } else {
                if (options.node_lane_mode == SectorNodeLaneMode::Force)
                    query_trajectory(this->template segmented_kernel<true>());
                else query_trajectory(this->template segmented_kernel<false>());
            }
        } else if (mixed_storage) {
            if (options.node_lane_mode == SectorNodeLaneMode::Force) {
                if (ordered_prefix()) query_trajectory(this->template mixed_trajectory_kernel<true, true>());
                else query_trajectory(this->template mixed_trajectory_kernel<false, true>());
            } else {
                if (ordered_prefix()) query_trajectory(this->template mixed_trajectory_kernel<true, false>());
                else query_trajectory(this->template mixed_trajectory_kernel<false, false>());
            }
        } else if (options.node_lane_mode == SectorNodeLaneMode::Force) {
            if (ordered_prefix()) query_trajectory(this->template trajectory_kernel<true, true>());
            else query_trajectory(this->template trajectory_kernel<false, true>());
        } else {
            if (ordered_prefix()) query_trajectory(this->template trajectory_kernel<true, false>());
            else query_trajectory(this->template trajectory_kernel<false, false>());
        }
        int max_threads = 0;
        check(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor,
                                     execution.device_id),
              "sector SM thread capacity");
        launch_info.max_warps_per_sm = max_threads / 32;
        check(cudaDeviceGetAttribute(&launch_info.multiprocessors, cudaDevAttrMultiProcessorCount,
                                     execution.device_id),
              "sector SM count");
        if (!mixed_storage && options.node_lane_mode != SectorNodeLaneMode::Force &&
            execution.cooperative_threads != 128) {
            int blocks = 0;
            if (typed_history())
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, wide_kernel(), 128, 0),
                      "sector history wide task occupancy");
            else if (exchange_route())
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, wide_reweight_kernel(), 128, 0),
                      "sector exchange wide task occupancy");
            else if (segmented())
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, wide_segmented_kernel(), 128, 0),
                      "sector segmented wide task occupancy");
            else
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, wide_kernel(), 128, 0),
                      "sector wide task occupancy");
            wide_capacity = std::size_t(blocks) * std::size_t(launch_info.multiprocessors);
        }
        if constexpr (std::is_same_v<Real, float>)
            if (!mixed_storage && options.node_lane_mode == SectorNodeLaneMode::Force &&
                (execution.cooperative_threads == 128 || execution.cooperative_threads == 32)) {
                int blocks = 0;
                cudaFuncAttributes b1{};
                check(cudaFuncGetAttributes(&b1, b1_kernel()), "sector batch-one task resources");
                // An entry that cannot hold 512 threads (its register budget) runs no batch-one task.
                if (b1.maxThreadsPerBlock >= 512)
                    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, b1_kernel(), 512, 0),
                          "sector batch-one task occupancy");
                b1_capacity = blocks ? std::size_t(launch_info.multiprocessors) : 0;
                // The cluster form: the lane Exact per-path exchange shape without vertical preemption, on a model
                // wide enough to fill its lanes; its capacity is the clusters the device holds at once.
                int widest = 0;
                bool vertical = false;
                for (int s = 0; s < 2; ++s) {
                    widest = std::max(widest, model->local_graph(s).columns);
                    for (int path = 0; path < options.paths; ++path)
                        vertical |= sector_path_axis(options, path, s) == SectorAxis::Vertical;
                }
                if (b1_capacity && exchange_route() && !preempt_vertical && !vertical && widest >= kClusterColumns &&
                    options.interface_rule == SectorInterfaceRule::Exact && sector_exact_lane(options)) {
                    const void *kernel = execution.collect_statistics
                        ? (plan.path_numerics ? cluster_kernel<true, true>() : cluster_kernel<false, true>())
                        : (plan.path_numerics ? cluster_kernel<true, false>() : cluster_kernel<false, false>());
                    cudaLaunchConfig_t config{};
                    config.gridDim = dim3(kClusterBlocks);
                    config.blockDim = dim3(512);
                    cudaLaunchAttribute attribute{};
                    attribute.id = cudaLaunchAttributeClusterDimension;
                    attribute.val.clusterDim.x = kClusterBlocks;
                    attribute.val.clusterDim.y = attribute.val.clusterDim.z = 1;
                    config.attrs = &attribute;
                    config.numAttrs = 1;
                    // A device or context without cluster launches, an image without cluster code (gpu::cluster_image),
                    // or a query that fails takes no cluster task.
                    int clusters = 0;
                    if (!cluster_image(kernel, execution.device_id) ||
                        cudaOccupancyMaxActiveClusters(&clusters, kernel, &config) != cudaSuccess) {
                        (void)cudaGetLastError();
                        clusters = 0;
                    }
                    cluster_capacity = std::size_t(clusters);
                }
            }
        const auto &m = *model;
        plan.detectors = m.detector_count();
        plan.parents = m.parent_count();
        plan.inputs = m.input_parent_count();
        plan.observables = m.observable_count();
        plan.groups = m.group_count();
        plan.paths = options.paths;
        plan.exact = options.interface_rule == SectorInterfaceRule::Exact;
        for (int path = 0; path < plan.paths; ++path) {
            const auto precision = sector_path_message_precision(options, path);
            const bool wide = precision == SerialEnsembleMessagePrecision::Int16 && !sector_int16_codes(options);
            const auto bytes = wide ? sizeof(Real) : value_bytes(precision);
            plan.feedback_bytes = std::max(plan.feedback_bytes, static_cast<std::uint8_t>(bytes));
        }
        // An unresolved shot publishes its canonical path's thresholds: under the row repair path 0's
        // frame, which holds the paths' majority seed, else the last path's.
        plan.canonical = sector_detail::sector_row_repair(options) ? 0 : plan.paths - 1;
        plan.cap = options.llr_cap;
        plan.offset = options.min_sum_offset;
        plan.bound = options.min_sum_clamp > 0 ? std::min(Real(options.min_sum_clamp), plan.cap) : plan.cap;
        plan.check_interval = options.local_check_interval;
        plan.warm = options.warm;
        plan.first_valid = options.stop_at_first_valid;
        plan.first_path = options.stop_at_first_valid_path;
        plan.correction_limit = options.correction_limit;
        plan.arrival = arrival();
        plan.prefix = ordered_prefix();
        plan.negative = m.any_negative_llr();
        plan.proof_sector = passes->proof_sector();
        if (plan.proof_sector >= 0) {
            const auto &member = m.canonical_member(plan.proof_sector);
            const auto &parity = m.canonical_parity(plan.proof_sector);
            std::vector<int> entries(member.size());
            for (std::size_t a = 0; a < member.size(); ++a) entries[a] = member[a] << 1 | int(parity[a]);
            upload(proof_lift, entries);
            plan.proof_lift = proof_lift.data();
        }
        // The first-stage repair under proof = logical_sector, as SectorDecoder::first_stage_repair runs it. The
        // price ranks its candidates and the terminal ones from the saved checkpoint-0 frames.
        plan.first_stage = sector_first_stage_repair(options, true, plan.proof_sector >= 0);
        plan.priced = plan.first_stage && options.ensemble_b_price;
        if (plan.priced || exchange_route()) {
            std::vector<int> index(static_cast<std::size_t>(options.paths), -1);
            for (int path = 0; path < options.paths; ++path)
                if (sector_path_exchange(options, path).policy != SectorPriorPolicy::HardReweight)
                    index[static_cast<std::size_t>(path)] = plan.soft_count++;
            upload(soft_index, index);
            plan.soft_index = soft_index.data();
        }
        if (options.commit_columns.empty() && m.observable_count() == 0) options.commit_votes = 0;  // no class to vote for
        plan.joint = takes_joint_repair();
        auto costs = m.llr();
        if (options.commit_votes > 0 || plan.joint) {
            const auto words = sector_detail::commit_words(m, options.commit_columns, plan.proof_sector);
            costs.resize(costs.size() + words.size());
            std::memcpy(costs.data() + m.llr().size(), words.data(), words.size() * sizeof(std::uint64_t));
        }
        upload(lambda, costs);
        plan.lambda = lambda.data();
        if constexpr (std::is_same_v<Real, double>) plan.prior = lambda.data();
        else {
            upload(prior, std::vector<Real>(m.llr().begin(), m.llr().end()));
            plan.prior = prior.data();
        }
        // What an int8 and an int16 code interface build alike, after its table: lambda in units of the fraction,
        // and per sector the codes of the floating marginal's alpha0 (a marginal visit installs Q_f(alpha0), the
        // CPU code path's codes) and the exclusion tables; then the cap, scale and step.
        const auto fill_code_view = [&](auto &device, auto &view, const auto &host, const auto &q) {
            using Code = decltype(q.quantize(0.0));
            const Real step = Real(1) / Real(1 << q.frac_bits);
            upload(device.lambda, host.lambda);
            view.lambda = device.lambda.data();
            std::vector<Real> marginal, magnitude, phi;
            std::vector<double> wide, prefix;
            std::vector<std::uint8_t> negative;
            for (int s = 0; s < 2; ++s) {
                sector_detail::initial_local_priors<Real>(m, options, s, marginal, {magnitude, phi, wide, negative, prefix});
                std::vector<Code> codes;
                for (const Real alpha : marginal) codes.push_back(q.quantize(static_cast<double>(alpha)));
                upload(device.alpha0[s], codes);
                view.alpha0[s] = device.alpha0[s].data();
                upload(device.exclusion[s], host.excl_mag[s]);
                view.exclusion[s] = device.exclusion[s].data();
                upload(device.excl_phi[s], host.excl_phi[s]);
                view.excl_phi[s] = device.excl_phi[s].data();
                upload(device.negative[s], host.negative[s]);
                view.negative[s] = device.negative[s].data();
            }
            view.cap = Real(host.table.C) * step;
            view.scale = Real(1 << q.frac_bits);
            view.step = step;
        };
        // The host builds one code table per distinct int8 fraction.
        std::vector<CodeInterface<Real>> code_views(std::size_t(plan.paths));
        std::vector<int> code_fractions, code_first_path;
        for (int path = 0; path < plan.paths; ++path) {
            if (sector_path_message_precision(options, path) != SerialEnsembleMessagePrecision::Int8) continue;
            const auto &q = numerics[numerics.size() == 1 ? 0 : std::size_t(path)].q8;
            const auto found = std::find(code_fractions.begin(), code_fractions.end(), q.frac_bits);
            if (found != code_fractions.end()) {
                code_views[std::size_t(path)] = code_views[std::size_t(code_first_path[std::size_t(found - code_fractions.begin())])];
                continue;
            }
            code_fractions.push_back(q.frac_bits);
            code_first_path.push_back(path);
            const auto host = sector_detail::make_sector_code_interface(m, q,
                options.interface_rule == SectorInterfaceRule::MinSum);
            auto &device = device_code.emplace_back();
            auto &view = code_views[std::size_t(path)];
            upload(device.table, std::vector<sector_detail::SectorPhiTable>{host.table});
            view.table = device.table.data();
            fill_code_view(device, view, host, q);
        }
        // An int16 path runs its interface on codes under the CPU's rule (sector_int16_codes), over the int16 table
        // and the same cycle-0 tables; its record takes the path's slot in the int16 form. The exact rule is admitted
        // with llr_cap <= 60 only, so every int16 path of an exact launch has a record and its kernels read it
        // without a test; a min-sum launch above that cap has none and runs the floating interface.
        std::vector<int> code16_fractions, code16_first_path;
        device_code16.reserve(std::size_t(plan.paths));
        for (int path = 0; path < plan.paths && sector_int16_codes(options); ++path) {
            if (sector_path_message_precision(options, path) != SerialEnsembleMessagePrecision::Int16) continue;
            const auto &q = numerics[numerics.size() == 1 ? 0 : std::size_t(path)].q16;
            const auto found = std::find(code16_fractions.begin(), code16_fractions.end(), q.frac_bits);
            if (found != code16_fractions.end()) {
                code_views[std::size_t(path)] =
                    code_views[std::size_t(code16_first_path[std::size_t(found - code16_fractions.begin())])];
                continue;
            }
            code16_fractions.push_back(q.frac_bits);
            code16_first_path.push_back(path);
            const auto host = sector_detail::make_sector_code_interface(m, q,
                options.interface_rule == SectorInterfaceRule::MinSum);
            auto &device = device_code16.emplace_back();
            CodeInterface16<Real> view;
            upload(device.phi, host.table.phi);
            upload(device.inv_entry, host.table.inv_entry);
            CodeTable16 table;
            table.f = host.table.f;
            table.F = host.table.F;
            table.C = host.table.C;
            table.B = host.table.B;
            table.phi = device.phi.data();
            table.inv_entry = device.inv_entry.data();
            upload(device.table, std::vector<CodeTable16>{table});
            view.table = device.table.data();
            fill_code_view(device, view, host, q);
            std::memcpy(&code_views[std::size_t(path)], &view, sizeof view);
        }
        if (!code_fractions.empty() || !code16_fractions.empty()) {
            upload(code_paths, code_views);
            plan.code = code_paths.data();
        }
        // The expansion scatters, so it uploads the forward map.
        const auto tables = sector_detail::original_parent_tables(m);
        upload(obs_ptr, tables.obs_ptr);
        plan.obs_ptr = obs_ptr.data();
        upload(obs_ind, tables.obs_ind);
        plan.obs_ind = obs_ind.data();
        upload(original, tables.original_index);
        plan.original = original.data();
        upload(shift, tables.syndrome_shift);
        plan.shift = shift.data();
        upload(logical_shift, tables.logical_shift);
        plan.logical_shift = logical_shift.data();
        upload(fixed, tables.fixed);
        plan.fixed = fixed.data();
        upload(tree_parents, m.lift().tree_parents());
        plan.tree_parents = tree_parents.data();
        upload(tree_edges, m.lift().tree_edges());
        plan.tree_edges = tree_edges.data();
        std::vector<int> closed;
        for (int v = 0; v < plan.groups; ++v)
            if (m.lift().tree_parents()[std::size_t(v)] < 0) closed.push_back(v);
        upload(closed_roots, closed);
        plan.closed_roots = closed_roots.data();
        plan.closed_components = int(closed.size());
        std::vector<SectorPassPlan::Visit> visits;
        std::vector<std::size_t> visit_ptr{0};
        std::vector<int> checkpoints;
        companion_stands = plan.priced && exchange_route() && !mixed_storage && plan.feedback_bytes == sizeof(Real);
        for (int path = 0; path < options.paths; ++path) {
            const auto& local = passes->visits(path);
            bool saved = false;
            for (const auto &visit : local) {
                if (saved && visit.sector != plan.proof_sector &&
                    sector_path_exchange(options, path).policy != SectorPriorPolicy::HardReweight)
                    companion_stands = false;
                saved |= visit.checkpoint == 0;
            }
            if (local.size() > visits.max_size() - visits.size())
                throw std::length_error("CUDA sector: visit schedule size overflow");
            visits.insert(visits.end(), local.begin(), local.end());
            if (segmented()) {
                if (stage_sectors.size() < local.size()) stage_sectors.resize(local.size(), 0);
                for (std::size_t visit = 0; visit < local.size(); ++visit)
                    if (repairs(local[visit].sector)) stage_sectors[visit] |= std::uint8_t(1U << local[visit].sector);
            }
            visit_ptr.push_back(visits.size());
            checkpoints.push_back(passes->checkpoint_count(path) - 1);
            plan.checkpoints = std::max(plan.checkpoints, passes->checkpoint_count(path));
        }
        upload(schedule, visits);
        upload(schedule_ptr, visit_ptr);
        upload(last_checkpoint, checkpoints);
        plan.schedule = schedule.data();
        plan.schedule_ptr = schedule_ptr.data();
        plan.last_checkpoint = last_checkpoint.data();
        const auto configure_repair = [&](int s) {
            const auto &g = m.local_graph(s);
            if (solves(s)) {
                GpuOptions gpu;
                gpu.device_id = execution.device_id;
                // A launch lasts as long as its longest solve, which eight warps end sooner than four.
                gpu.cooperative_threads = 256;
                // Intervisit stages and the per-path repair use every (shot,path) row.
                // Solver scratch stays bounded by 65,535 rows; larger calls
                // loop over that bound without expanding the worker pool.
                gpu.chunk_shots = std::min<std::size_t>(65535, repair_problems(execution.chunk_shots) * repair_banks(s));
                gpu.repair_workspace_budget_bytes = execution.repair_workspace_budget_bytes;
                const PCM pcm(g.rows, g.columns, g.csr_ptr, g.csr_ind);
                if (options.repair == SectorRepair::SectorLsd) {
                    // A sector whose compact matrix no refine instance holds (past the wider kernel's checks, or
                    // tall) runs order 0, its solves counted with the reason; an option the refinement does not
                    // take (bits_per_step above 1) is refused by the owner by name.
                    auto sector_options = options.lsd;
                    if (sector_options.lsd_refine > 0 && sector_options.bits_per_step == 1 &&
                        !RepairDecoder<Real, true>::refine_fits(pcm, sector_options, gpu)) {
                        sector_options.lsd_refine = 0;
                        unrefined_sectors |= 1u << s;
                    }
                    if (options.lsd.lsd_refine > 0 && !refine_totals.capacity()) {
                        refine_totals.reserve(kRefineWords);
                        check(cudaMemsetAsync(refine_totals.data(), 0, kRefineWords * sizeof(unsigned long long),
                                              stream), "reset sector refinement counts");
                        check(cudaStreamSynchronize(stream), "reset sector refinement counts");
                    }
                    lsd[s] =
                        std::make_unique<RepairDecoder<Real, true>>(pcm, sector_options, gpu);
                    // The refinement's priors (lsd_refine): the sector's alpha0, the CPU sector's own array.
                    if (sector_options.lsd_refine > 0) {
                        std::vector<Real> alpha, magnitude, phi;
                        std::vector<double> wide, prefix;
                        std::vector<std::uint8_t> negative;
                        sector_detail::initial_local_priors<Real>(m, options, s, alpha,
                                                                  {magnitude, phi, wide, negative, prefix});
                        lsd[s]->set_refine_priors(
                            channel_detail::fixed_prior_weights(std::vector<double>(alpha.begin(), alpha.end())),
                            lsd_detail::refine_sector_constants(options.lsd.lsd_refine));
                        lsd[s]->keep_refine_counts(refine_totals.data());
                    }
                    // Launches of at most four rows per SM run at the one-shot width, as the
                    // pipeline owner's do; the LSD-0 result of a row does not depend on its width.
                    lsd[s]->fit_launch_to_count();
                } else {
                    osd[s] = std::make_unique<RepairDecoder<Real, false>>(pcm, OsdOptions<Real>{},
                                                                           gpu);
                    // The same fit: the OSD-0 result of a row does not depend on its width either.
                    osd[s]->fit_launch_to_count();
                }
            }
        };
        for (int s = 0; s < 2; ++s) {
            const auto &g = m.local_graph(s);
            // Explicit chunks keep the constructor/allocation order.
            if (!automatic_chunk) configure_repair(s);
            auto &owner = graph[s];
            auto &view = plan.sector[s];
            view.original_columns = m.sector(s).columns;
            view.row_xor_count = m.rewrite_plan(s).row_xor_count();
            upload(owner.row_xors, m.rewrite_plan(s).row_xors());
            view.row_xors = owner.row_xors.data();
            upload(owner.csc_ptr, g.csc_ptr);
            view.csc_ptr = owner.csc_ptr.data();
            upload(owner.csc_edge, g.csc_edge);
            view.csc_edge = owner.csc_edge.data();
            upload(owner.csc_row, g.csc_row);
            view.csc_row = owner.csc_row.data();
            view.rows = g.rows;
            view.columns = g.columns;
            view.edges = g.edge_count;
            upload(owner.ptr, g.csr_ptr);
            view.ptr = owner.ptr.data();
            upload(owner.ind, g.csr_ind);
            view.ind = owner.ind.data();
            upload(owner.detectors, g.detector_of_row);
            view.detectors = owner.detectors.data();
            const auto &original_graph = m.sector(s);
            view.proof_rows = original_graph.rows;
            if (m.rewrite_plan(s).active()) {
                upload(owner.proof_ptr, original_graph.csc_ptr);
                view.proof_ptr = owner.proof_ptr.data();
                upload(owner.proof_ind, original_graph.csc_row);
                view.proof_ind = owner.proof_ind.data();
                upload(owner.proof_detectors, original_graph.detector_of_row);
                view.proof_detectors = owner.proof_detectors.data();
            } else {
                view.proof_ptr = view.csc_ptr;
                view.proof_ind = view.csc_row;
                view.proof_detectors = view.detectors;
            }
            upload(owner.groups, g.group_parent_ptr);
            view.groups = owner.groups.data();
            upload(owner.parents, g.group_parent_ind);
            view.parents = owner.parents.data();
            std::vector<int> factors(static_cast<std::size_t>(g.columns));
            std::iota(factors.begin(), factors.end(), 0);
            const auto degree = [&](int group) { return g.group_parent_ptr[group + 1] - g.group_parent_ptr[group]; };
            std::stable_sort(factors.begin(), factors.end(), [&](int a, int b) {
                const int da = degree(a), db = degree(b);
                if ((da == 2) != (db == 2)) return da == 2;
                return da < db;
            });
            view.pair_factors = static_cast<int>(std::count_if(factors.begin(), factors.end(),
                [&](int group) { return degree(group) == 2; }));
            // Graph::slot_ptr and outside in one buffer. At most a quarter more slots than members.
            std::vector<int> slots;
            std::vector<Slot<Real>> factor_slots;
            for (std::size_t first = 0; first < factors.size(); first += 32) {
                const std::size_t end = std::min(first + 32, factors.size());
                std::size_t members = 0, widest = 0;
                for (std::size_t f = first; f < end; ++f) {
                    members += std::size_t(degree(factors[f]));
                    widest = std::max(widest, std::size_t(degree(factors[f])));
                }
                const bool rows = 4 * 32 * widest <= 5 * members;
                std::size_t base = factor_slots.size();
                factor_slots.resize(base + (rows ? 32 * widest : members));
                if (factor_slots.size() > std::size_t(INT_MAX) / 2)
                    throw std::length_error("CUDA sector: too many group members");
                for (std::size_t f = first; f < end; ++f) {
                    const int size = degree(factors[f]);
                    slots.push_back(int(2 * base) + int(!rows));
                    for (int k = 0; k < size; ++k) {
                        const int parent = g.group_parent_ind[g.group_parent_ptr[factors[f]] + k];
                        factor_slots[base + std::size_t(k) * (rows ? 32 : 1)] = {parent, Real(m.llr()[std::size_t(parent)])};
                    }
                    base += rows ? 1 : std::size_t(size);
                }
            }
            for (int j = 0; j < plan.parents; ++j)
                if (m.group_of(s)[std::size_t(j)] < 0) slots.push_back(j);
            view.outsiders = int(slots.size() - factors.size());
            upload(owner.slots, slots);
            view.slot_ptr = owner.slots.data();
            view.outside = view.slot_ptr + factors.size();
            upload(owner.factor_slots, factor_slots);
            view.slots = owner.factor_slots.data();
            plan.cavity_stride = std::max({plan.cavity_stride, plan.parents, int(factor_slots.size())});
            upload(owner.factor_order, factors);
            view.factor_order = owner.factor_order.data();
            std::vector<Real> alpha(g.columns), exclusion(m.parent_count());
            std::vector<std::uint8_t> exnegative(m.parent_count());
            if (options.interface_rule != SectorInterfaceRule::MinSum) {
                std::vector<double> prefix;
                sector_detail::prepare_exact_initial_priors<Real>(view.original_columns,
                    g.group_parent_ptr.data(), g.group_parent_ind.data(), m.llr().data(),
                    plan.cap, sector_detail::ExactExclusion::Phi, alpha.data(),
                    exclusion.data(), nullptr, exnegative.data(), prefix);
            } else
                sector_detail::prepare_minsum_initial_priors(view.original_columns,
                    g.group_parent_ptr.data(), g.group_parent_ind.data(), m.llr().data(), plan.cap,
                    alpha.data(), exclusion.data(), exnegative.data());
            upload(owner.alpha0, alpha);
            view.alpha0 = owner.alpha0.data();
            upload(owner.exclusion, exclusion);
            view.exclusion = owner.exclusion.data();
            upload(owner.exclusion_negative, exnegative);
            view.exclusion_negative = owner.exclusion_negative.data();
            std::vector<GroupTerm<Real>> terms;
            for (std::size_t j = 0; j < exclusion.size(); ++j) {
                const int a = m.group_of(s)[j];
                terms.push_back({a < 0 ? 0 : degree(a) == 1 ? -1 - a : 1 + a, exnegative[j] ? -exclusion[j] : exclusion[j]});
            }
            upload(owner.group_terms, terms);
            view.group_terms = owner.group_terms.data();
            std::vector<int> orders;
            std::vector<std::size_t> order_ptr{0};
            std::vector<std::uint8_t> axes;
            sector_detail::RowTiles tiles, b1_tiles, cluster_tiles;
            std::vector<ColumnTile> column_tiles;
            std::vector<std::size_t> column_tile_ptr{0};
            int saved_capacity = 0;
            const bool force = options.node_lane_mode == SectorNodeLaneMode::Force;
            for (int path = 0; path < options.paths; ++path) {
                const auto &order = host_orders[std::size_t(path) * 2U + std::size_t(s)];
                if (order.size() > orders.max_size() - orders.size())
                    throw std::length_error("CUDA sector: axis schedule size overflow");
                orders.insert(orders.end(), order.begin(), order.end());
                order_ptr.push_back(orders.size());
                axes.push_back(sector_path_axis(options, path, s) == SectorAxis::Vertical);
                // Vertical paths take cached column tiles on every route; Force adds the row tiles.
                if (axes.back()) {
                    sector_detail::append_column_tiles(g, order, column_tiles, saved_capacity);
                    plan.cache_rows = std::max(plan.cache_rows, std::size_t(g.rows));
                } else if (force) {
                    sector_detail::append_row_tiles(g, order, tiles, execution.cooperative_threads);
                    if (b1_capacity) sector_detail::append_row_tiles(g, order, b1_tiles, 512);
                    if (cluster_capacity) sector_detail::append_row_tiles(g, order, cluster_tiles, kClusterLanes);
                }
                column_tile_ptr.push_back(column_tiles.size());
                for (auto *cut : {&tiles, &b1_tiles, &cluster_tiles}) cut->ptr.push_back(cut->tiles.size());
            }
            upload(owner.orders, orders);
            view.orders = owner.orders.data();
            upload(owner.order_ptr, order_ptr);
            upload(owner.vertical, axes);
            view.order_ptr = owner.order_ptr.data();
            view.vertical = owner.vertical.data();
            plan.saved_codes = std::max(plan.saved_codes, std::size_t(saved_capacity));
            upload(owner.column_tiles, column_tiles);
            upload(owner.column_tile_ptr, column_tile_ptr);
            view.column_tiles = owner.column_tiles.data();
            view.column_tile_ptr = owner.column_tile_ptr.data();
            if (force) {
                const auto upload_tiles = [&](RowTileBuffers &to, const sector_detail::RowTiles &cut) {
                    upload(to.ptr, cut.ptr);
                    upload(to.tiles, cut.tiles);
                    upload(to.rows, cut.rows);
                    upload(to.places, cut.places);
                };
                upload_tiles(owner.row_tiles, tiles);
                view.row_tiles = owner.row_tiles.view();
                if (b1_capacity) upload_tiles(owner.b1_row_tiles, b1_tiles);
                if (cluster_capacity) upload_tiles(owner.cluster_row_tiles, cluster_tiles);
            }
        }
        // Integer evidence sums its codes in int32 while every partial float sum would be exact:
        // local column degree x storage cap < 2^24; past that the float sum stays.
        int degree = 0, storage_cap = 0;
        for (int s = 0; s < 2; ++s) {
            const auto &ptr = m.local_graph(s).csc_ptr;
            for (std::size_t c = 1; c < ptr.size(); ++c) degree = std::max(degree, ptr[c] - ptr[c - 1]);
        }
        for (int path = 0; path < options.paths; ++path) {
            const auto precision = sector_path_message_precision(options, path);
            if (precision != SerialEnsembleMessagePrecision::Float)
                storage_cap = std::max<int>(storage_cap, precision == SerialEnsembleMessagePrecision::Int16
                    ? sector_detail::Quantization<std::int16_t>::magnitude_max
                    : sector_detail::Quantization<std::int8_t>::magnitude_max);
        }
        plan.integer_evidence = std::int64_t(degree) * storage_cap < (std::int64_t(1) << 24);
        // Resolve the register variant once; warm launches compare only their current task count.
        [&] {
            if constexpr (std::is_same_v<Real, float>) {
                if (!segmented() || exchange_route() || mixed_storage || options.node_lane_mode != SectorNodeLaneMode::Force ||
                    segmented_kernel<true>() != segmented_trajectories<float, ExactLaneInterface, true, float, 128,
                                                                       false, false> || plan.correction_limit)
                    return;
                for (int s = 0; s < 2; ++s)
                    if (sector_uses_vertical(options, s) || model->rewrite_plan(s).active()) return;
                cudaDeviceProp device{};
                check(cudaGetDeviceProperties(&device, execution.device_id), "sector cache geometry");
                if (device.major != 12 || device.minor != 0 || device.l2CacheSize <= 0) return;
                int blocks = 0;
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                          &blocks, bounded_segmented_trajectories<float>, execution.cooperative_threads, 0),
                      "sector trajectory occupancy");
                if (blocks <= launch_info.active_blocks_per_sm) return;
                // A task's peak active frame over its visit phases; one resident wave of them must fit L2.
                const auto parents = std::size_t(plan.parents);
                // Checkpoint: both publications per parent, the threshold, best and lift rows; residual and hard bytes.
                auto peak = checked_sum(checked_sum(checked_product(8, parents), checked_product(12, row_words(plan.parents))),
                                        checked_sum(checked_product(2, std::size_t(plan.groups)), 1));
                for (int s = 0; s < 2; ++s) {
                    const auto &g = model->local_graph(s);
                    const auto local = checked_product(sizeof(float),
                        checked_sum(std::size_t(g.columns), std::size_t(g.edge_count)));
                    const auto multi = g.group_parent_ind.size() - std::size_t(g.singleton_groups);
                    // Prior installation: the opposite publication and cavity, this sector's posterior and
                    // messages, and ExactLane's float phi/prefix per multi-parent incidence.
                    peak = std::max(peak, checked_sum(checked_product(8, parents),
                        checked_sum(local, checked_product(2 * sizeof(float), multi))));
                    // BP and proof: this sector's posterior, messages and local target.
                    peak = std::max(peak, checked_sum(local, std::size_t(g.rows)));
                }
                const auto wave = checked_product(std::size_t(launch_info.multiprocessors), std::size_t(blocks));
                if (checked_product(wave, peak) < std::size_t(device.l2CacheSize)) bounded_segmented_wave = wave;
            }
        }();
        // The bounded exchange entry: the tasks the device holds of it, where the owner's batch entry is the instance
        // it bounds and it holds more blocks a multiprocessor than that entry. A launch of more tasks runs it.
        [&] {
            if constexpr (std::is_same_v<Real, float>) {
                if (!exchange_route() || options.node_lane_mode != SectorNodeLaneMode::Force || preempt_vertical ||
                    reweight_kernel<true>() != reweight_trajectories<float, ExactLaneInterface, true, 128, false, false>)
                    return;
                int blocks = 0;
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                          &blocks, bounded_reweight_trajectories<float, PathExchanges<float>>, execution.cooperative_threads, 0),
                      "sector trajectory occupancy");
                if (blocks > launch_info.active_blocks_per_sm)
                    launch_info.bounded_exchange_tasks = checked_product(std::size_t(launch_info.multiprocessors), std::size_t(blocks));
            }
        }();
        configure_exchanges();
        configure_joint();
        // Cache/saved-code geometry is final only after both local tile plans.
        // The automatic chunk is the smallest one at full rate (kChunkWaves): every chunk waits for
        // its last tasks and for the host's work a call, whatever its size. Each target (this one and
        // the floor, one resident wave) passes the trajectory-frame pre-cap against the memory
        // budget (the device allowance now, immutable uploads live, unless
        // memory_budget names one), then, once the repair owners exist at the larger
        // pre-cap, the complete-owner cap against the budget after their uploads.
        if (automatic_chunk) {
            const auto paths = std::size_t(options.paths);
            const auto largest = std::min<std::size_t>(65535, std::size_t(INT_MAX) / paths);
            const auto tasks_a_shot = ordered_prefix() ? std::size_t(1) : paths;
            const auto wave = std::clamp(resident_tasks() / tasks_a_shot, std::min<std::size_t>(256, largest), largest);
            auto &r = chunk_record;
            const auto visit_budget = memory_budget("sector device memory");
            wave_chunk = chunk_shots_for_budget(wave, visit_budget);
            const auto resident = std::max(resident_tasks(), launch_info.bounded_exchange_tasks);
            const auto full_rate = std::max({wave, checked_product(kChunkWaves, resident) / tasks_a_shot,
                chunk_shots_for_budget(largest, std::min(visit_budget, kChunkFrameBytes), false, false)});
            execution.chunk_shots = r.pre_cap = chunk_shots_for_budget(std::min(largest, full_rate), visit_budget);
            // Of a named memory_budget the repair of a sector takes a quarter where its own budget is omitted: with more,
            // the solver slots leave the paths a small chunk.
            if ((execution.memory_budget_bytes || execution.memory_budget_fraction) &&
                execution.repair_workspace_budget_bytes == kRepairBudgetFromDevice)
                execution.repair_workspace_budget_bytes = std::max(kRepairBudgetFloor, visit_budget / 4);
            for (int s = 0; s < 2; ++s) configure_repair(s);
            r.owner_budget = memory_budget("sector owner device memory");
            r.floor = chunk_shots_for_budget(wave_chunk, r.owner_budget, true);
            execution.chunk_shots = r.chunk = std::max(r.floor,
                chunk_shots_for_budget(r.pre_cap, r.owner_budget, true));
        }
    }
    // Per-path exchange records and hard_reweight: each path's policy and warm visits and, for the hard paths,
    // their cycle-0 marginal (the exact rule's, built as the CPU builds it), the rule plan's target lists and,
    // per distinct weight, the prepared targets in list order. A hard path pauses
    // before every visit consuming a sector with a solver, so the k-th advance leaves it at its k-th such visit
    // and stage k runs the auxiliary solves those visits name; a path with one pause skips it where its source
    // row is already certified (PathExchanges::sole_pause), so its stage has nothing to solve for it.
    void configure_exchanges() {
        if (!exchange_route()) return;
        stage_sectors.clear();
        bool soft_paths = false, hard_paths = false;
        plain_exchanges = !sector_uses_vertical(options, 0) && !sector_uses_vertical(options, 1);
        // The last visit leaves the publication a price reads as it stands, and its row takes a word a factor and a bit a
        // parent.
        three_visits = !plan.negative && (!plan.priced || companion_stands) &&
                       std::size_t(std::max(plan.sector[0].columns, plan.sector[1].columns)) + row_words(plan.parents) <=
                           std::size_t(plan.parents);
        std::vector<std::uint8_t> policy(std::size_t(options.paths));
        std::vector<int> sets(std::size_t(options.paths), 0);
        std::vector<double> weights;
        for (int path = 0; path < options.paths; ++path) {
            const auto e = sector_path_exchange(options, path);
            const bool hard = e.policy == SectorPriorPolicy::HardReweight;
            // A feedback record of the min-sum rule in an exact launch (the shared validator admits no other
            // rule mismatch) reads the min-sum cycle-0 tables.
            const bool minsum = !hard && e.rule == SectorInterfaceRule::MinSum &&
                                options.interface_rule != SectorInterfaceRule::MinSum;
            policy[std::size_t(path)] = std::uint8_t((hard ? 1U : 0U) | (e.warm ? 2U : 0U) | (minsum ? 4U : 0U));
            soft_paths |= !hard;
            hard_paths |= hard;
            plain_exchanges &= !minsum;
            const auto &visits = passes->visits(path);
            three_visits &= hard || (visits.size() == 3 && visits[0].marginal && visits[1].marginal && !visits[2].marginal &&
                                     visits[0].sector != visits[1].sector && visits[0].sector == visits[2].sector &&
                                     visits[0].checkpoint < 0 && visits[1].checkpoint >= 0);
            if (minsum && !exchanges.minsum_alpha0[0]) {
                auto rule = options;
                rule.interface_rule = SectorInterfaceRule::MinSum;
                std::vector<Real> alpha0, magnitude, phi;
                std::vector<double> wide, prefix;
                std::vector<std::uint8_t> negative;
                for (int t = 0; t < 2; ++t) {
                    sector_detail::initial_local_priors<Real>(*model, rule, t, alpha0,
                                                              {magnitude, phi, wide, negative, prefix});
                    upload(exchange_tables.minsum_alpha0[t], alpha0);
                    upload(exchange_tables.minsum_exclusion[t], magnitude);
                    upload(exchange_tables.minsum_negative[t], negative);
                    exchanges.minsum_alpha0[t] = exchange_tables.minsum_alpha0[t].data();
                    exchanges.minsum_exclusion[t] = exchange_tables.minsum_exclusion[t].data();
                    exchanges.minsum_negative[t] = exchange_tables.minsum_negative[t].data();
                }
            }
            if (!hard) continue;
            sparse_priors |= e.warm && !options.hard_reweight_dense_install;
            auto found = std::find(weights.begin(), weights.end(), e.hard_reweight_weight);
            if (found == weights.end()) found = weights.insert(weights.end(), e.hard_reweight_weight);
            sets[std::size_t(path)] = int(found - weights.begin());
        }
        three_visits &= plain_exchanges;
        upload(exchange_tables.policy, policy);
        exchanges.policy = exchange_tables.policy.data();
        upload(exchange_tables.targets, sets);
        exchanges.targets = exchange_tables.targets.data();
        if (!reweight) return;
        const auto &rules = *reweight;
        auto exact = options;
        exact.interface_rule = SectorInterfaceRule::Exact;
        std::vector<Real> magnitude, phi;
        std::vector<double> wide, prefix;
        std::vector<std::uint8_t> negative;
        for (int t = 0; t < 2; ++t) {
            const int source = 1 - t;
            auto &tables = exchange_tables;
            std::vector<Real> alpha0;
            sector_detail::initial_local_priors<Real>(*model, exact, t, alpha0, {magnitude, phi, wide, negative, prefix});
            upload(tables.alpha0[t], alpha0);
            upload(tables.ptr[t], std::vector<int>(rules.target_ptr(t).begin(), rules.target_ptr(t).end()));
            upload(tables.source[t], std::vector<int>(rules.target_source(t).begin(), rules.target_source(t).end()));
            upload(tables.reached_ptr[t], rules.rule_ptr(source));
            upload(tables.reached[t], rules.rule_target(source));
            exchanges.reached_ptr[t] = tables.reached_ptr[t].data();
            exchanges.reached[t] = tables.reached[t].data();
            const auto ids = rules.target_rule(t);
            std::vector<Real> target;
            for (const double weight : weights) {
                const auto values = rules.template targets<Real>(source, alpha0, weight);
                for (const int id : ids) target.push_back(values[std::size_t(id)]);
            }
            upload(tables.target[t], target);
            exchanges.alpha0[t] = tables.alpha0[t].data();
            exchanges.ptr[t] = tables.ptr[t].data();
            exchanges.source[t] = tables.source[t].data();
            exchanges.target[t] = tables.target[t].data();
            exchanges.rules[t] = int(ids.size());
            exchanges.solver[t] = solves(t);
        }
        for (int path = 0; path < options.paths; ++path) {
            if (!(policy[std::size_t(path)] & 1U)) continue;
            std::size_t pause = 0;
            for (const auto &visit : passes->visits(path)) {
                const int source = 1 - visit.sector;
                if (visit.marginal || !exchanges.solver[source]) continue;
                if (stage_sectors.size() <= pause) stage_sectors.resize(pause + 1, 0);
                stage_sectors[pause++] |= std::uint8_t(1U << source);
            }
            if (pause == 1) policy[std::size_t(path)] |= 8U;  // PathExchanges::sole_pause
        }
        upload(exchange_tables.policy, policy);
        exchanges.policy = exchange_tables.policy.data();
        // Soft and hard paths with a pause under cost selection (no correction_limit and no first-valid path stop,
        // whose paths read the shot's lowest valid path), on a model at least kBranchColumns wide: the batch-one and
        // cluster launches fork.
        branch_paths = soft_paths && hard_paths && !stage_sectors.empty() && options.correction_limit == 0 &&
                       !options.stop_at_first_valid_path &&
                       std::max(model->local_graph(0).columns, model->local_graph(1).columns) >= kBranchColumns;
    }
    PathExchanges<Real> exchange_state() {
        auto view = exchanges;
        for (int s = 0; s < 2; ++s) view.prior[s] = hard_prior[s].data();
        return view;
    }
    MixedLayout prepare_mixed_layout(std::size_t shots) const {
        MixedLayout layout;
        layout.paths_per_type = mixed_layout.paths_per_type;
        const auto append = [](std::size_t &total, std::size_t alignment,
                               std::size_t bytes, std::size_t &offset) {
            total = aligned_offset(total, alignment);
            offset = total;
            total = checked_sum(total, bytes);
        };
        const bool shared_prefix_scratch = ordered_prefix();
        for (int type = 0; type < 3; ++type) {
            const auto precision = storage_precisions[static_cast<std::size_t>(type)];
            const auto paths = std::size_t(layout.paths_per_type[static_cast<std::size_t>(type)]);
            const auto posterior_slots = checked_product(shots, paths);
            for (int sector = 0; sector < 2; ++sector) {
                append(layout.posterior_bytes[static_cast<std::size_t>(sector)],
                       value_alignment(precision),
                       checked_product(checked_product(posterior_slots,
                           std::size_t(plan.sector[sector].columns)), value_bytes(precision)),
                       layout.posterior_offset[static_cast<std::size_t>(type)]
                                              [static_cast<std::size_t>(sector)]);
                if (!shared_prefix_scratch)
                    append(layout.messages_bytes[static_cast<std::size_t>(sector)],
                           value_alignment(precision),
                           checked_product(checked_product(posterior_slots,
                               std::size_t(plan.sector[sector].edges)), value_bytes(precision)),
                           layout.messages_offset[static_cast<std::size_t>(type)]
                                                 [static_cast<std::size_t>(sector)]);
            }
            if (!shared_prefix_scratch) {
                append(layout.row_cache_bytes, cache_alignment(precision),
                       checked_product(checked_product(posterior_slots, plan.cache_rows),
                                       cache_bytes(precision)),
                       layout.row_cache_offset[static_cast<std::size_t>(type)]);
                append(layout.saved_bytes, value_alignment(precision),
                       checked_product(checked_product(posterior_slots, plan.saved_codes),
                                       value_bytes(precision)),
                       layout.saved_offset[static_cast<std::size_t>(type)]);
            }
        }
        if (shared_prefix_scratch) {
            std::size_t value_align = 1, cache_align = 1;
            std::array<std::size_t, 2> message_frame{};
            std::size_t cache_frame = 0, saved_frame = 0;
            for (int type = 0; type < 3; ++type) {
                if (!layout.paths_per_type[static_cast<std::size_t>(type)])
                    continue;
                const auto precision = storage_precisions[static_cast<std::size_t>(type)];
                value_align = combined_alignment(value_align, value_alignment(precision));
                cache_align = combined_alignment(cache_align, cache_alignment(precision));
                for (int sector = 0; sector < 2; ++sector)
                    message_frame[static_cast<std::size_t>(sector)] = std::max(
                        message_frame[static_cast<std::size_t>(sector)],
                        checked_product(std::size_t(plan.sector[sector].edges),
                                        value_bytes(precision)));
                cache_frame = std::max(cache_frame,
                    checked_product(plan.cache_rows, cache_bytes(precision)));
                saved_frame = std::max(saved_frame,
                    checked_product(plan.saved_codes, value_bytes(precision)));
            }
            for (int sector = 0; sector < 2; ++sector) {
                const auto s = static_cast<std::size_t>(sector);
                layout.messages_stride[s] = aligned_offset(message_frame[s], value_align);
                layout.messages_bytes[s] = checked_product(shots, layout.messages_stride[s]);
            }
            layout.row_cache_stride = aligned_offset(cache_frame, cache_align);
            layout.row_cache_bytes = checked_product(shots, layout.row_cache_stride);
            layout.saved_stride = aligned_offset(saved_frame, value_align);
            layout.saved_bytes = checked_product(shots, layout.saved_stride);
        }
        return layout;
    }
    static void *offset_bytes(std::uint8_t *base, std::size_t offset) noexcept {
        return offset ? static_cast<void *>(base + offset) : static_cast<void *>(base);
    }
    // The single allocation-count walk for cold sizing and retained growth.
    // WarmRepair preserves per-sector solver preparation order on growth;
    // dry pricing neither allocates nor runs a solver.
    template<bool WarmRepair, class Visit>
    MixedLayout visit_workspace_buffers(std::size_t shots, std::size_t chunk_bound,
                                        Visit&& visit) {
        const auto slots = checked_product(shots, std::size_t(plan.paths));
        // Prefix paths execute sequentially within a shot. Only the posterior,
        // threshold, best correction and result survive for the row repair
        // and selection; all other trajectory state is reusable after a path.
        // A smaller launch may run every path at once (prefix_launch), a frame a
        // (shot, path) for the largest such launch.
        const auto concurrent = ordered_prefix() && !mixed_storage
            ? checked_product(std::min(shots, concurrent_tasks(chunk_bound) / std::size_t(plan.paths)), std::size_t(plan.paths))
            : 0;
        const auto scratch_slots = ordered_prefix() ? std::max(shots, concurrent) : slots;
        // Hard paths publish nothing. Exchange launches run the soft paths
        // concurrently, in the same dense slots as their saved publications.
        const auto soft_slots = checked_product(shots, std::size_t(plan.soft_count));
        const auto feedback_slots = exchange_route() ? soft_slots : scratch_slots;
        const auto feedback_parents = checked_product(feedback_slots, std::size_t(plan.parents));
        const auto feedback_bytes = checked_product(std::max(feedback_parents, std::size_t(1)), plan.feedback_bytes);
        // One frame per concurrently active trajectory, reused across serial
        // sectors and (on ordered-prefix execution) across paths. Only the
        // row records are compressed; dirty bytes and messages stay separate.
        MixedLayout next_mixed_layout;
        if (mixed_storage) {
            next_mixed_layout = prepare_mixed_layout(shots);
            visit(row_cache, next_mixed_layout.row_cache_bytes);
            visit(saved_messages, next_mixed_layout.saved_bytes);
        } else {
            visit(row_cache, checked_product(checked_product(scratch_slots, plan.cache_rows), cache_bytes(sector_path_message_precision(options, 0))));
            visit(saved_messages, checked_product(checked_product(scratch_slots, plan.saved_codes), local_value_bytes()));
        }
        visit(dirty_rows, checked_product(scratch_slots, plan.cache_rows));
        for (int s = 0; s < 2; ++s) {
            visit(local_target[s], std::max(checked_product(scratch_slots,
                    std::size_t(plan.sector[s].rows)), std::size_t(1)));
            if (mixed_storage) {
                visit(posterior[s], std::max(
                    next_mixed_layout.posterior_bytes[static_cast<std::size_t>(s)],
                    std::size_t(1)));
                visit(messages[s], std::max(
                    next_mixed_layout.messages_bytes[static_cast<std::size_t>(s)],
                    std::size_t(1)));
            } else {
                const auto columns = checked_product(slots, std::size_t(plan.sector[s].columns));
                visit(posterior[s], checked_product(std::max(columns, std::size_t(1)), local_value_bytes()));
                visit(messages[s], checked_product(std::max(checked_product(scratch_slots,
                                                            std::size_t(plan.sector[s].edges)),
                                             std::size_t(1)), local_value_bytes()));
            }
            visit(publication[s], feedback_bytes);
        }
        // Both arrays have double alignment. The exact lane packs two float sums per word.
        const auto exact_words = plan.exact && plan.feedback_bytes == sizeof(Real) && feedback_parents
            ? dispatch_interface([&]<SectorInterfaceRule Interface>() {
                constexpr auto per_word = sizeof(double) / sizeof(ExactSum<Interface == ExactLaneInterface>);
                auto stored = feedback_parents;
                if constexpr (Interface == ExactLaneInterface) {
                    if (!mixed_storage && rebuilds_exact_sums(exchange_route(), options.node_lane_mode == SectorNodeLaneMode::Force,
                                            execution.collect_statistics, segmented(), preempt_vertical,
                                            execution.cooperative_threads)) {
                        // Only 512-thread and cluster launches, including a small final chunk,
                        // address the stored frames. Their task counts bound every slot index.
                        const auto tasks = std::max(kB1Rounds * b1_capacity, cluster_capacity);
                        stored = checked_product(std::min(feedback_slots, tasks), std::size_t(plan.parents));
                    }
                }
                return stored ? 1 + (stored - 1) / per_word : std::size_t(1);
            }) : 1;
        visit(cavity_phi, exact_words);
        visit(prefix, exact_words);
        visit(cavity, checked_product(checked_product(std::max(feedback_slots, std::size_t(1)),
                                                      std::size_t(std::max(plan.cavity_stride, 1))), plan.feedback_bytes));
        const auto row = std::max(row_words(plan.parents), std::size_t(1));
        visit(threshold, std::max(checked_product(slots, row), std::size_t(1)));
        visit(best, std::max(checked_product(slots, row), std::size_t(1)));
        // The per-path repair lifts every path of a shot at once, so under an ordered prefix (correction_limit
        // under arrival_cutoff) its lift and residual keep a frame a (shot, path).
        const auto lift_slots = ordered_prefix() && sector_detail::sector_per_path_repair(options) ? slots : scratch_slots;
        visit(lift, std::max(checked_product(lift_slots, row), std::size_t(1)));
        // A row repair proves its rows in a frame each.
        const auto rows = sector_detail::sector_row_repair(options) ? checked_product(shots, std::size_t(repair_rows())) : 0;
        visit(residual, checked_product(std::max(lift_slots, rows), residual_bytes(plan)));
        visit(path_results, slots);
        if (segmented()) {
            visit(segment_cursor, slots);
            visit(segment_flags, slots);
            for (int s = 0; s < 2; ++s)
                visit(segment_hard[s], checked_product(slots, std::size_t(plan.sector[s].columns)));
        }
        for (int s = 0; s < 2; ++s)
            visit(hard_prior[s], sparse_priors ? checked_product(slots, std::size_t(plan.sector[s].columns)) : 0);
        visit(error, 1);
        visit(repair_count, shots);
        visit(refine_shots, refine_counts() ? shots : 0);
        visit(lowest_valid, shots);
        visit(path_conv, plan.correction_limit ? slots : 0);
        visit(conv_count, plan.correction_limit ? checked_product(shots, std::size_t(plan.checkpoints)) : 0);
        visit(stage0_post, plan.first_stage ? checked_product(checked_product(slots,
            std::size_t(plan.sector[plan.proof_sector].columns)), local_value_bytes()) : 0);
        visit(stage0_final, options.llr_history == LlrHistoryMode::RoundMinimum && plan.first_stage ? checked_product(checked_product(slots,
            std::size_t(plan.sector[plan.proof_sector].columns)), local_value_bytes()) : 0);
        visit(stage0_saved, plan.first_stage ? slots : 0);
        visit(stage0_pub, plan.priced && !companion_stands ? checked_product(soft_slots, std::size_t(plan.parents)) : 0);
        for (int s = 0; s < 2; ++s) {
            const auto columns = checked_product(slots, std::size_t(plan.sector[s].columns));
            visit(history[s], options.llr_history == LlrHistoryMode::RoundMinimum && !typed_history() ? columns : 0);
            // History shares the full posterior census, independently of prefix scratch.
            visit(visit_history[s], typed_history() ? (mixed_storage
                ? std::max(next_mixed_layout.posterior_bytes[static_cast<std::size_t>(s)], std::size_t(1))
                : checked_product(std::max(columns, std::size_t(1)), local_value_bytes())) : 0);
            visit(history_completed[s], typed_history() ? slots : 0);
        }
        visit(path_price, plan.priced ? slots : 0);
        visit_joint_buffers(shots, slots, visit);
        // The live slots of a listed launch or the active rows of a listed solve.
        auto listed = launch_info.bounded_exchange_tasks ? slots : std::size_t(0);
        for (int s = 0; s < 2; ++s)
            if (solves(s)) listed = std::max(listed, repair_problems(shots) * repair_banks(s));
        visit(slot_list, listed ? checked_sum(listed, SlotList::kHeader) : 0);
        if (options.repair != SectorRepair::None)
            for (int s = 0; s < 2; ++s) {
                // A sector the repair never solves holds no solver I/O; every reader is keyed by repairs(s), or
                // under hard_reweight solves either sector.
                if (!repairs(s) && !reweight) continue;
                const auto &g = plan.sector[s];
                const auto problems = repair_problems(shots) * repair_banks(s);
                visit(repair_target[s],
                    std::max(checked_product(problems, std::size_t(g.rows)), std::size_t(1)));
                visit(repair_output[s],
                    std::max(checked_product(problems, std::size_t(g.columns)), std::size_t(1)));
                visit(repair_llrs[s],
                    std::max(checked_product(problems, std::size_t(g.columns)), std::size_t(1)));
                visit(repair_ok[s], problems);
                visit(repair_active[s], problems);
                if constexpr (WarmRepair) {
                    check(cudaMemsetAsync(repair_active[s].data(), 0, problems, stream),
                          "warm sector repair mask");
                    solve_repair(s, problems, stream);
                    check(cudaStreamSynchronize(stream), "warm sector repair storage");
                }
            }
        return next_mixed_layout;
    }
    // One cold request walk, in allocation order. The returned mixed layout
    // describes shots, not any larger computational layout already retained.
    MixedLayout append_workspace(BufferPlan& requests, std::size_t shots,
                                 std::size_t chunk_bound, bool host, bool streaming) {
        const auto layout = visit_workspace_buffers<false>(shots, chunk_bound, requests);
        for (int s = 0; s < 2; ++s) {
            const auto count = std::min<std::size_t>(65535, repair_problems(shots) * repair_banks(s));
            if (lsd[s]) lsd[s]->append_workspace(requests, count, lsd[s]->worker_slot_limit());
            if (osd[s]) osd[s]->append_workspace(requests, count, osd[s]->worker_slot_limit());
        }
        if (host) {
            const auto input = checked_product(shots, std::size_t(plan.detectors));
            const auto result = result_layout(shots, std::size_t(std::max(plan.inputs, plan.observables)));
            transport.visit_device_buffers(std::max(input, std::size_t(1)), result.bytes,
                                           streaming, requests);
        }
        return layout;
    }
    // Whether the arena scope open on this thread holds the whole growth. It then takes no free device memory.
    static bool carved(const BufferPlan &requests) noexcept {
        const auto *scope = active_arena_scope;
        if (!scope) return false;
        const std::size_t offset = (scope->cursor + 255) / 256 * 256;
        return offset <= scope->region->bytes && requests.block_bytes() <= scope->region->bytes - offset;
    }
    // Automatic owners prepare all reachable scratch as one cold transaction.
    // Callers return on ready capacities before constructing this plan.
    void reserve_automatic(std::size_t shots, bool host, bool streaming) {
        const bool computational_growth = shots > capacity;
        BufferPlan requests;
        const auto next_mixed_layout = append_workspace(
            requests, shots, execution.chunk_shots, host, streaming);
        if (requests.peak_bytes() && !carved(requests)) {
            // Checked against what is free: the chunk was composed to the
            // allowance's edge, so any later allocation (the first call's modules and graphs)
            // would halve it. A growth carved from an arena takes nothing of what is free.
            std::size_t free = 0, total = 0;
            check(cudaMemGetInfo(&free, &total), "sector automatic workspace growth");
            if (requests.peak_bytes() > free)
                throw SectorMemoryShortfall("CUDA sector: automatic workspace growth exceeds free device memory");
        }
        clear_cache();
        ++generation;
        call_state_clean = false;
        const auto discard = [&] {
            requests.rollback();
            capacity = host_capacity = 0;
            stream_reserved = false;
            // Retain the constructor's paths_per_type census in mixed_layout.
            // Invalid readiness forces a fresh layout before its next use.
        };
        try {
            requests.reserve();
            for (int s = 0; s < 2; ++s) {
                const auto problems = std::min<std::size_t>(65535, repair_problems(shots) * repair_banks(s));
                if (lsd[s]) lsd[s]->prepare_device(problems);
                else if (osd[s]) osd[s]->prepare_device(problems);
            }
            if (host) {
                const auto input = checked_product(shots, std::size_t(plan.detectors));
                const auto layout = result_layout(shots,
                    std::size_t(std::max(plan.inputs, plan.observables)));
                transport.reserve(std::max(input, std::size_t(1)), layout.bytes, streaming);
            }
            // A smaller joined call can grow transport after a larger borrowed
            // call. Its layout must not replace the larger prepared layout.
            if (mixed_storage && computational_growth) mixed_layout = next_mixed_layout;
            capacity = std::max(capacity, shots);
            if (host) {
                host_capacity = std::max(host_capacity, shots);
                stream_reserved |= streaming;
            }
            requests.commit();
        } catch (const CudaError& error) {
            discard();
            if (error.code() == cudaErrorMemoryAllocation) clear_refused_allocation();
            throw;
        } catch (...) {
            discard();
            throw;
        }
    }
    // The growth for a named chunk: its price first, then each buffer in the order
    // of the real walk, watched so that a refusal part-way gives everything back.
    void reserve_explicit(std::size_t shots, bool host, bool streaming) {
        if (host && segmented() && shots > std::size_t(INT_MAX) / std::size_t(plan.paths))
            throw std::invalid_argument("CUDA sector: selected repair rows must fit the path grid");
        // A named chunk refuses by name, before allocating, a growth the device cannot hold (the
        // automatic owner's check); the owner keeps what it holds and smaller calls run.
        {
            BufferPlan requests;
            append_workspace(requests, shots, execution.chunk_shots, host, streaming);
            std::size_t free = 0, total = 0;
            const bool priced = requests.peak_bytes() && !carved(requests);
            if (priced)
                check(cudaMemGetInfo(&free, &total), "sector explicit workspace growth");
            const auto allowance = RepairGrowthPlan::device_allowance(free, total);
            if (priced && (requests.increment_bytes() > allowance || requests.peak_bytes() > free))
                throw SectorMemoryShortfall("CUDA sector: chunk_shots=" + std::to_string(execution.chunk_shots) +
                    " needs " + std::to_string(requests.increment_bytes()) + " bytes of device memory (" +
                    std::to_string(requests.peak_bytes()) + " at its peak) for " + std::to_string(shots) +
                    " shots, more than the " + std::to_string(allowance) + " of the " + std::to_string(free) +
                    " free it may take; pass a smaller chunk_shots or omit it for the automatic chunk");
        }
        // One entry per buffer the growth below can replace, counted from this configuration: each buffer the
        // computational walk visits, each repair child's own and, for a host call, the transport's.
        std::size_t watched = 0;
        const auto count = [&watched](auto&, std::size_t) { ++watched; };
        visit_workspace_buffers<false>(shots, execution.chunk_shots, count);
        for (int s = 0; s < 2; ++s)
            watched += lsd[s] ? lsd[s]->watch_entries() : osd[s] ? osd[s]->watch_entries() : 0;
        if (host) transport.visit_device_buffers(1, 1, streaming, count);
        std::vector<BufferWatch::Entry> entries(watched);
        BufferWatch growth(entries);
        const auto reserve_buffer = [&](auto& buffer, std::size_t count) {
            if (count <= buffer.capacity()) return;
            growth.watch_unique(buffer);
            buffer.reserve(count);
        };
        const auto discard = [&] {
            // A mask write can precede a child's refusal. All watched storage
            // owns disjoint allocations; no work may still read them on release.
            transport.drain(stream);
            growth.rollback();
            capacity = host_capacity = 0;
            stream_reserved = false;
        };
        try {
            if (shots > capacity) {
                for (int s = 0; s < 2; ++s) {
                    if (lsd[s]) lsd[s]->watch_workspace(growth);
                    else if (osd[s]) osd[s]->watch_workspace(growth);
                }
                clear_cache();
                ++generation;
                call_state_clean = false;
                const auto next_mixed_layout = visit_workspace_buffers<true>(
                    shots, execution.chunk_shots, reserve_buffer);
                if (mixed_storage) mixed_layout = next_mixed_layout;
                capacity = shots;
            }
            if (host) {
                // Keep transport arithmetic after computational preparation,
                // including its failure boundary.
                const auto input = checked_product(shots, std::size_t(plan.detectors));
                const auto layout = result_layout(shots,
                    std::size_t(std::max(plan.inputs, plan.observables)));
                if (shots > host_capacity || (streaming && !stream_reserved)) {
                    transport.visit_device_buffers(std::max(input, std::size_t(1)),
                        layout.bytes, streaming,
                        [&](auto& buffer, std::size_t) { growth.watch_unique(buffer); });
                    clear_cache();
                    ++generation;
                    transport.reserve(std::max(input, std::size_t(1)), layout.bytes, streaming);
                    host_capacity = std::max(host_capacity, shots);
                    stream_reserved |= streaming;
                }
            }
            growth.commit();
        } catch (const CudaError& error) {
            discard();
            if (error.code() == cudaErrorMemoryAllocation) clear_refused_allocation();
            throw;
        } catch (...) {
            discard();
            throw;
        }
    }
    void reserve(std::size_t shots) {
        if (segmented() && shots > std::size_t(INT_MAX) / std::size_t(plan.paths))
            throw std::invalid_argument("CUDA sector: selected repair rows must fit the path grid");
        if (shots <= capacity)
            return;
        if (automatic_chunk) {
            reserve_automatic(shots, false, false);
            return;
        }
        reserve_explicit(shots, false, false);
    }
    void reserve_host(std::size_t shots, bool streaming) {
        if (shots <= capacity && shots <= host_capacity && (!streaming || stream_reserved))
            return;
        if (automatic_chunk) {
            reserve_automatic(shots, true, streaming);
            return;
        }
        reserve_explicit(shots, true, streaming);
    }
#include "sector_decoder_launch.inc"
};

namespace {
struct PreparedSector {
    SectorPassPlan passes;
    std::vector<std::vector<int>> orders;
    std::shared_ptr<const sector_detail::HardReweightPlan> reweight;  // some path runs hard_reweight
};

template <class Real> PreparedSector prepare_sector(const std::shared_ptr<const SectorModel>& model,
                              const SectorOptions<Real>& options, SectorExecution& execution) {
    if (!model)
        throw std::invalid_argument("CUDA sector: model must not be null");
    if constexpr (std::is_same_v<Real, double>) {
        if (options.node_lane_mode == SectorNodeLaneMode::Force) {
            // Pass/order preparation is independent of execution lanes. The
            // shared validator admits forced lanes at float32 only; prepare
            // with the lanes off and retain the original Force option in Impl.
            auto scalar_preparation = options;
            scalar_preparation.node_lane_mode = SectorNodeLaneMode::Off;
            return prepare_sector(model, scalar_preparation, execution);
        }
    }
    validate_sector_options(options);
    if (sector_uses_flooding(options))
        throw std::invalid_argument("CUDA sector: axis='flooding' runs on the CPU only (backend='cpu')");
    if constexpr (std::is_same_v<Real, double>)
        for (int path = 0; path < options.paths; ++path)
            if (sector_path_message_precision(options, path) != SerialEnsembleMessagePrecision::Float)
                throw std::invalid_argument("CUDA sector: the float64 owner runs the float local store; integer stores "
                                            "need precision='f32', or the CPU backend");
    // Per-path exchange records and hard_reweight run in floating local state, without intervisit repair
    // (reweight_trajectories).
    if (!options.path_exchanges.empty() || sector_uses_hard_reweight(options)) {
        for (int path = 0; path < options.paths; ++path)
            if (sector_path_message_precision(options, path) != SerialEnsembleMessagePrecision::Float)
                throw std::invalid_argument("CUDA sector: per-path policies and prior_policy = hard_reweight require "
                                            "floating local state on every path (integer hard paths run on the CPU, "
                                            "backend='cpu')");
        if (options.intervisit_repair != SectorIntervisitRepair::Off)
            throw std::invalid_argument("CUDA sector: per-path policies do not combine with intervisit_repair");
    }
    // Row history uses the tracked integer/mixed readers. Homogeneous floating
    // row history retains its named refusal.
    if (options.llr_history == LlrHistoryMode::RoundMinimum) {
        bool integer = false;
        for (int path = 0; path < options.paths; ++path)
            integer |= sector_path_message_precision(options, path) != SerialEnsembleMessagePrecision::Float;
        if (!integer && sector_detail::sector_row_repair(options))
            throw std::invalid_argument("CUDA sector: stop_at_first_valid_path=True (the row repair) with "
                                        "llr_history='round_minimum' on floating paths is CPU only");
    }
    if (options.path_refill)
        throw std::invalid_argument("CUDA sector: path_refill is CPU only (a CUDA launch gives every "
                                    "task, a shot or one path of it, its own warp)");
    if (options.interface_rule != SectorInterfaceRule::MinSum && options.interface_rule != SectorInterfaceRule::Exact)
        throw std::invalid_argument("CUDA sector: requires the MinSum or Exact interface");
    if (options.interface_rule == SectorInterfaceRule::Exact && options.llr_cap > 60)
        throw std::invalid_argument("CUDA sector: Exact requires llr_cap <= 60");
    if (options.fallback != SectorFallback::None)
        throw std::invalid_argument("CUDA sector: supports LSD/OSD repair; the full fallback is not implemented");
    if (options.repair_prior_residual)
        throw std::invalid_argument("CUDA sector: repair_prior_residual is CPU only");
    if (options.force_lane_width || options.backend_forced)
        throw std::invalid_argument("CUDA sector: CPU lane and backend controls do not apply");
    if (execution.chunk_shots > 65535)
        throw std::invalid_argument("CUDA sector: chunk_shots must be at most 65,535");
    const auto fraction = execution.memory_budget_fraction;
    if (fraction != 0 && !(std::isfinite(fraction) && fraction > 0 && fraction <= 1))
        throw std::invalid_argument("CUDA sector: memory_budget fraction must be in (0, 1]");
    if (fraction != 0 && execution.memory_budget_bytes)
        throw std::invalid_argument("CUDA sector: memory_budget takes bytes or a fraction, not both");
    if ((fraction != 0 || execution.memory_budget_bytes) && execution.chunk_shots)
        throw std::invalid_argument("CUDA sector: give memory_budget or chunk_shots, not both");
    if (execution.cooperative_threads != 32 && execution.cooperative_threads != 64 && execution.cooperative_threads != 128)
        throw std::invalid_argument("CUDA sector: cooperative_threads must be 32, 64 or 128");
    if (!execution.repair_workspace_budget_bytes)
        throw std::invalid_argument("CUDA sector: repair_workspace_budget_bytes must be positive");
    SectorPassPlan passes(*model, options);
    auto orders = prepare_sector_orders(*model, options);
    std::shared_ptr<const sector_detail::HardReweightPlan> reweight;
    if (sector_uses_hard_reweight(options)) {
        // A window uploads rules and numeric targets prepared from its own local model.
        reweight = std::make_shared<const sector_detail::HardReweightPlan>(model);
    }
    return {std::move(passes), std::move(orders), std::move(reweight)};
}
} // namespace

template <class Real>
void SectorDecoderT<Real>::validate_preparation(const std::shared_ptr<const SectorModel>& model,
                                         const SectorOptions<Real>& options, SectorExecution execution) {
    (void)prepare_sector(model, options, execution);
}

template <class Real>
SectorDecoderT<Real>::SectorDecoderT(std::shared_ptr<const SectorModel> model, SectorOptions<Real> options,
                             SectorExecution execution) {
    // Validate all actual local schedules and visits before creating a CUDA
    // stream, graph storage or mutable decoder workspace, and retain that work.
    auto prepared = prepare_sector(model, options, execution);
    auto prepared_passes = std::make_unique<const SectorPassPlan>(std::move(prepared.passes));
    DeviceGuard guard(execution.device_id);
    require_supported_device(execution.device_id);
    impl_ = std::make_unique<Impl>(std::move(model), std::move(options), execution,
        std::move(prepared_passes), std::move(prepared.orders), std::move(prepared.reweight));
    if (const auto reported = sector_detail::sector_report_options(impl_->options);
        reported.message_precision != SerialEnsembleMessagePrecision::Float)
        impl_->quantization_report = sector_detail::make_sector_quantization_report<Real>(*impl_->model, reported);
    // The host pass plan and device plan keep the certified sector after construction consumes its authority.
    if (impl_->options.proof == SectorProof::LogicalSector && impl_->model->logical_sector() != -1)
        impl_->options.window_proof_model.reset();
}
template <class Real>
SectorDecoderT<Real>::~SectorDecoderT() {
    if (impl_) {
        NoThrowDeviceGuard guard(impl_->execution.device_id);
        impl_.reset();
    }
}
template <class Real>
void SectorDecoderT<Real>::decode_device(const std::uint8_t *syndromes, std::uint8_t *output,
                                  SectorResult *results, std::size_t shots, void *stream, bool logical) {
    own_scratch();
    decode_body(syndromes, output, results, shots, stream, logical, false);
}
template <class Real>
void SectorDecoderT<Real>::decode_window_witness(const std::uint8_t *syndromes, std::uint8_t *output,
                                                 SectorResult *results, std::size_t shots, void *stream) {
    decode_body(syndromes, output, results, shots, stream, false, true);
}
template <class Real>
int SectorDecoderT<Real>::proof_sector() const noexcept { return impl_->plan.proof_sector; }
template <class Real>
std::string SectorDecoderT<Real>::repair_form() const {
    return sector_detail::sector_repair_form(impl_->options);
}
template <class Real> bool SectorDecoderT<Real>::joint_repair() const noexcept { return impl_->plan.joint; }
template <class Real>
void SectorDecoderT<Real>::decode_body(const std::uint8_t *syndromes, std::uint8_t *output,
                                       SectorResult *results, std::size_t shots, void *stream,
                                       bool logical, bool window_witness) {
    auto &p = *impl_;
    if (!window_witness && p.plan.proof_sector >= 0 && !logical)
        throw std::invalid_argument(kLogicalSectorPhysicalRefusal);
    if (!window_witness && p.plan.proof_sector >= 0 && p.model->logical_sector() != -1)
        throw std::invalid_argument(kLogicalSectorWindowModelRefusal);
    if (shots && !p.admitted) {
        DeviceGuard guard(p.execution.device_id);
        p.readmit();
    }
    if (shots > p.execution.chunk_shots)
        throw std::invalid_argument("CUDA sector: device shots exceed chunk_shots");
    p.last_execution_shape = sector_detail::resolve_sector_execution(
        shots, p.execution.chunk_shots, p.options.paths,
        p.prefix_launch(shots));
    p.last_execution_entry = p.segmented() ? "device_segmented" : "device_preparation";
    p.last_execution_logical = logical;
    if (!shots) {
        // An empty call counts nothing: the refinement totals of the previous call go.
        DeviceGuard guard(p.execution.device_id);
        p.reset_refine_counts(static_cast<cudaStream_t>(stream));
        return;
    }
    if ((!syndromes && p.plan.detectors) ||
        (!output && (logical ? p.plan.observables : p.plan.inputs)) || !results)
        throw std::invalid_argument("CUDA sector: null device buffer");
    DeviceGuard guard(p.execution.device_id);
    p.reserve(shots);
    p.reset_refine_counts(static_cast<cudaStream_t>(stream));
    // A window commits a row of faults, the paths' own answer: its launch goes without the joint repair, whose answers are
    // rows of observables.
    struct Restored {
        bool &value;
        const bool before;
        ~Restored() { value = before; }
    } const joint{p.plan.joint, p.plan.joint};
    if (window_witness) joint.value = false;
    p.launch(syndromes, output, results, shots, static_cast<cudaStream_t>(stream), logical);
}
template <class Real>
void SectorDecoderT<Real>::batch_decode_flat(std::span<const std::uint8_t> syndromes, std::size_t shots,
                                      std::span<std::uint8_t> output, bool logical) {
    batch_decode_host(syndromes, shots, output, logical, false);
}
template <class Real>
void SectorDecoderT<Real>::batch_decode_host(std::span<const std::uint8_t> syndromes, std::size_t shots,
                                      std::span<std::uint8_t> output, bool logical, bool validated, bool packed,
                                      std::size_t stride) {
    auto &p = *impl_;
    if (!logical && p.plan.proof_sector >= 0)
        throw std::invalid_argument(kLogicalSectorPhysicalRefusal);
    if (p.plan.proof_sector >= 0 && p.model->logical_sector() != -1)
        throw std::invalid_argument(kLogicalSectorWindowModelRefusal);
    const auto width = std::size_t(logical ? p.plan.observables : p.plan.inputs);
    const auto detectors = std::size_t(p.plan.detectors);
    const HostBatch batch{syndromes, output, shots, detectors, width, packed, packed ? stride : detectors};
    batch.require_shape("CUDA sector: batch shape mismatch");
    if (!validated) require_binary_syndrome(syndromes, "CUDA sector: syndrome must be binary");
    DeviceGuard guard(p.execution.device_id);
    if (shots && !p.admitted) p.readmit();
    p.last_execution_shape = sector_detail::resolve_sector_execution(
        shots, p.execution.chunk_shots, p.options.paths,
        p.prefix_launch(std::min(shots, p.execution.chunk_shots)));
    p.last_execution_entry = p.segmented() ? "host_batch_segmented" : "host_batch";
    p.last_execution_logical = logical;
    p.results.assign(shots, SectorResult{});
    const bool zero_shot = shots == 1 && !p.execution.collect_statistics && all_zero_row(syndromes);
    auto &zero = p.zero_rows[logical];
    if (zero_shot && zero.held) {
        batch.publish(zero.row.data(), 0, 1);
        p.results[0] = zero.result;
        p.republished_refine = &zero.refine;
        p.republished_unrefined = zero.unrefined;
        return;
    }
    own_scratch();
    if (!shots) {
        // An empty call counts nothing: the refinement totals of the previous call go, joined like every host call.
        p.reset_refine_counts(p.stream);
        if (p.refine_counts()) check(cudaStreamSynchronize(p.stream), "reset sector refinement counts");
        return;
    }
    auto chunk = std::min(shots, p.execution.chunk_shots);
    bool streaming = p.execution.stream_chunks && shots > chunk;
    try {
        // An automatic owner's capacity shortfall releases everything mutable and takes a smaller chunk,
        // committed (a repeated call does not retry the failed size); other errors propagate.
        for (;;) {
            bool priced = false;
            try {
                p.reserve_host(chunk, streaming);
                break;
            } catch (const SectorMemoryShortfall &) {
                if (!p.automatic_chunk) throw;
                priced = true;
            } catch (const CudaError &error) {
                if (!p.automatic_chunk || error.code() != cudaErrorMemoryAllocation) throw;
            }
            // A terminal failure releases the owner and leaves the chunk to re-admission at the
            // next call, whose growth sizes every frame for that chunk; a smaller chunk is committed only
            // when the failing chunk was the ceiling (a smaller call's failure says nothing about it).
            // A ceiling refused by its price, before any allocation, becomes the largest chunk that fits
            // the emptied owner now; every other failure halves the chunk.
            if (chunk == 1) {
                p.release();
                p.admitted = false;
                throw std::invalid_argument("CUDA sector: cannot fit one shot in free device memory");
            }
            p.release();
            const bool ceiling = chunk == p.execution.chunk_shots;
            chunk = ceiling && priced ? p.chunk_shots_that_fit(chunk) : chunk / 2;
            if (ceiling) p.execution.chunk_shots = chunk;
            streaming = p.execution.stream_chunks && shots > chunk;
            p.last_execution_shape = sector_detail::resolve_sector_execution(
                shots, chunk, p.options.paths, p.prefix_launch(chunk));
        }
        // Joined public use invalidates any graph borrowed by an outer owner.
        ++p.generation;
        // A call of one-shot chunks is lean: it starts from a clean call state and leaves one.
        p.lean_call = chunk == 1;
        if (p.lean_call && !p.call_state_clean) p.reset_call_state(1, p.stream);
        p.call_state_clean = false;
        p.republished_refine = nullptr;
        p.refine_reset_in_launch = p.refine_counts() && p.refine_totals.capacity() && shots <= chunk;
        if (!p.refine_reset_in_launch) p.reset_refine_counts(p.stream);
        if (p.long_tasks() && p.left_open < 0) p.left_open = 0;
        p.open_pool(shots, chunk);
        const auto refuse = [](int error) {
            if (error % kJointOpened) throw std::runtime_error("CUDA sector: non-finite posterior");
        };
        p.transport.run(batch, chunk, streaming, p.stream,
            [&](std::size_t count) { return result_layout(count, width).bytes; },
            [&](std::size_t slot, std::size_t count, bool streamed) {
                p.execute(slot, count, logical, streamed);
            },
            [&](const std::uint8_t *packet, std::size_t first, std::size_t count) {
                const auto layout = result_layout(count, width);
                int error = 0;
                std::memcpy(&error, packet + layout.error, sizeof(error));
                if (!streaming && error >= kJointOpened) p.gather_opened(first, count, std::size_t(error / kJointOpened));
                const bool repairs = p.pooled && (first + count == shots || p.pooled + chunk > p.pool_room);
                if (repairs) p.repair_gathered();
                std::memcpy(p.results.data() + first, packet, count * sizeof(SectorResult));
                refuse(error);
                p.count_left_open(p.results.data() + first, count, p.first_part[streaming ? first / chunk % 2 : 0]);
                batch.publish(packet + layout.output, first, count);
                if (repairs)
                    refuse(p.take_gathered([&](std::size_t shot, const SectorResult &result, const std::uint8_t *row) {
                        p.results[shot] = result;
                        batch.publish(row, shot, 1);
                    }));
            });
        p.call_state_clean = p.lean_call;
        p.lean_call = false;
        p.refine_reset_in_launch = false;
        if (zero_shot && p.results[0].valid) {
            batch.keep(zero.row);
            zero.result = p.results[0];
            zero.refine = p.refine_counts() ? p.device_refine_counts() : lsd_detail::RefineTotals{};
            zero.unrefined = p.refine_counts() ? p.device_unrefined_solves() : 0;
            zero.held = true;
        }
    } catch (...) {
        p.lean_call = false;
        p.refine_reset_in_launch = false;
        // Reserve can warm repair storage before a later allocation fails.
        p.transport.drain(p.stream);
        throw;
    }
}
template <class Real>
const std::vector<SectorResult> &SectorDecoderT<Real>::results() const noexcept { return impl_->results; }
template <class Real>
const SectorModel &SectorDecoderT<Real>::model() const noexcept { return *impl_->model; }
template <class Real>
const SectorOptions<Real> &SectorDecoderT<Real>::options() const noexcept { return impl_->options; }
template <class Real>
const SectorExecution &SectorDecoderT<Real>::execution() const noexcept { return impl_->execution; }
template <class Real>
const sector_detail::SectorExecutionShape &SectorDecoderT<Real>::last_execution_shape() const noexcept {
    return impl_->last_execution_shape;
}
template <class Real>
bool SectorDecoderT<Real>::ordered_prefix(std::size_t shots) const noexcept {
    return impl_->prefix_launch(shots);
}
template <class Real>
std::size_t SectorDecoderT<Real>::growth_bytes(std::size_t shots, bool host, bool streaming) {
    auto &p = *impl_;
    if (shots > std::max(p.execution.chunk_shots, p.chunk_record.pre_cap))
        throw std::invalid_argument("CUDA sector: priced shots exceed the prepared chunk");
    BufferPlan requests;
    p.append_workspace(requests, shots, std::max(shots, p.execution.chunk_shots), host, streaming);
    return requests.increment_bytes();
}
template <class Real>
std::size_t SectorDecoderT<Real>::arena_bytes(std::size_t shots) {
    auto &p = *impl_;
    if (shots > std::max(p.execution.chunk_shots, p.chunk_record.pre_cap))
        throw std::invalid_argument("CUDA sector: priced shots exceed the prepared chunk");
    BufferPlan requests;
    p.append_workspace(requests, shots, std::max(shots, p.execution.chunk_shots), false, false);
    return requests.block_bytes();
}
template <class Real>
void SectorDecoderT<Real>::prepare_device(std::size_t shots) {
    DeviceGuard guard(impl_->execution.device_id);
    impl_->reserve(shots);
}
template <class Real>
void SectorDecoderT<Real>::own_scratch() {
    std::lock_guard lock(SectorScratchHost::mutex());
    if (auto *host = impl_->leases.host) host->give_back(impl_->leases);
}
template <class Real>
std::size_t SectorDecoderT<Real>::floor_chunk() const noexcept {
    return impl_->automatic_chunk ? impl_->chunk_record.floor : impl_->execution.chunk_shots;
}
template <class Real>
const SectorChunkRecord &SectorDecoderT<Real>::automatic_chunk_record() const noexcept {
    return impl_->chunk_record;
}
template <class Real>
void SectorDecoderT<Real>::trim() {
    auto &p = *impl_;
    if (p.leases.composers)
        throw std::logic_error("CUDA sector: a window composes this owner; trim the window");
    if (p.leases.sessions)
        throw std::logic_error("CUDA sector: a live window stream borrows this owner; close it first");
    trim_workspace();
}
template <class Real>
void SectorDecoderT<Real>::trim_workspace() {
    auto &p = *impl_;
    release_workspace();
    if (p.automatic_chunk) {
        p.execution.chunk_shots = p.chunk_record.chunk;  // the last admission, until re-admitted
        p.admitted = false;
    }
}
template <class Real>
void SectorDecoderT<Real>::admit() {
    if (impl_->admitted) return;
    DeviceGuard guard(impl_->execution.device_id);
    impl_->readmit();
}
template <class Real>
void SectorDecoderT<Real>::release_workspace() {
    DeviceGuard guard(impl_->execution.device_id);
    impl_->release();
}
template <class Real>
SectorLeases &SectorDecoderT<Real>::leases() noexcept { return impl_->leases; }
template <class Real>
int SectorDecoderT<Real>::launch_task_threads(std::size_t shots) const noexcept {
    const auto &p = *impl_;
    return p.cluster_launch(shots) ? p.kClusterLanes : p.b1_launch(shots) ? 512
        : p.wide_launch(shots) ? 128 : p.execution.cooperative_threads;
}
template <class Real>
PathCapacity SectorDecoderT<Real>::path_capacity(std::size_t shots) const noexcept {
    const auto &p = *impl_;
    const int paths = p.options.paths;
    const auto bounded = [](std::size_t value) { return int(std::min<std::size_t>(value, INT_MAX)); };
    const int configured = p.execution.cooperative_threads;
    if (!shots)
        return p.cluster_launch(1)
                 ? make_path_capacity(paths, paths, bounded(p.cluster_capacity), PathCapacityUnit::DeviceTasks, p.kClusterLanes)
             : p.b1_capacity ? make_path_capacity(paths, paths, bounded(p.b1_capacity), PathCapacityUnit::DeviceTasks, 512)
             : p.wide_capacity ? make_path_capacity(paths, paths, bounded(p.wide_capacity), PathCapacityUnit::DeviceTasks, 128)
             : make_path_capacity(paths, paths, bounded(p.resident_tasks()), PathCapacityUnit::DeviceTasks, configured);
    const auto launch = std::min(shots, p.execution.chunk_shots);
    if (p.prefix_launch(launch)) return make_path_capacity(paths, paths, 1, PathCapacityUnit::DeviceTasks, configured);
    const int requested = bounded(launch * std::size_t(paths));
    return p.cluster_launch(launch)
             ? make_path_capacity(paths, requested, bounded(p.cluster_capacity), PathCapacityUnit::DeviceTasks, p.kClusterLanes)
         : p.b1_launch(launch) ? make_path_capacity(paths, requested, bounded(p.b1_capacity), PathCapacityUnit::DeviceTasks, 512)
         : p.wide_launch(launch) ? make_path_capacity(paths, requested, bounded(p.wide_capacity), PathCapacityUnit::DeviceTasks, 128)
         : make_path_capacity(paths, requested, bounded(p.resident_tasks()), PathCapacityUnit::DeviceTasks, configured);
}
template <class Real>
const char *SectorDecoderT<Real>::last_execution_entry() const noexcept { return impl_->last_execution_entry; }
template <class Real>
bool SectorDecoderT<Real>::last_execution_logical() const noexcept { return impl_->last_execution_logical; }
template <class Real>
const SectorLaunchInfo &SectorDecoderT<Real>::launch_info() const noexcept { return impl_->launch_info; }
template <class Real>
const SectorPassPlan &SectorDecoderT<Real>::pass_plan() const noexcept { return *impl_->passes; }
template <class Real>
const quantization::SectorQuantizationReport *SectorDecoderT<Real>::quantization_report() const noexcept {
    return impl_->quantization_report ? &*impl_->quantization_report : nullptr;
}
template <class Real>
std::string SectorDecoderT<Real>::kernel_name() const {
    const auto first_axis = sector_path_axis(impl_->options, 0, 0);
    bool mixed_axes = false;
    for (int path = 0; path < impl_->options.paths; ++path)
        for (int sector = 0; sector < 2; ++sector)
            mixed_axes |= sector_path_axis(impl_->options, path, sector) != first_axis;
    std::string name = mixed_axes ? "cuda_warp_paths_mixed_" : first_axis == SectorAxis::Vertical
        ? "cuda_warp_paths_vertical_" : "cuda_warp_paths_horizontal_";
    if (impl_->execution.cooperative_threads > 32)
        name.replace(0, std::string("cuda_warp").size(),
                     "cuda_task" + std::to_string(impl_->execution.cooperative_threads));
    if (impl_->mixed_storage) {
        name += "mixed_storage";
    } else {
        switch (sector_path_message_precision(impl_->options, 0)) {
        case SerialEnsembleMessagePrecision::Int16: name += "i16"; break;
        case SerialEnsembleMessagePrecision::Int8: name += "i8"; break;
        default: name += std::is_same_v<Real, double> ? "f64" : "f32"; break;
        }
    }
    if constexpr (std::is_same_v<Real, double>) name += "_physical_f64";
    name += impl_->segmented() ? "_segmented" : "_static";
    if (impl_->options.node_lane_mode == SectorNodeLaneMode::Force) name += "_node_waves";
    return name;
}
template <class Real>
const std::vector<int> &SectorDecoderT<Real>::path_order(int path, int sector) const {
    if (path < 0 || path >= impl_->options.paths || sector < 0 || sector > 1)
        throw std::invalid_argument("CUDA sector: path/sector index out of range");
    return impl_->host_orders[std::size_t(path) * 2 + sector];
}
template <class Real>
const int *SectorDecoderT<Real>::device_error() const noexcept { return impl_->error.data(); }
template <class Real>
std::size_t SectorDecoderT<Real>::workspace_generation() const noexcept { return impl_->generation; }
template <class Real>
std::size_t SectorDecoderT<Real>::graph_captures() const noexcept { return impl_->captures; }
template <class Real>
std::size_t SectorDecoderT<Real>::graph_launches() const noexcept { return impl_->launches; }
template <class Real>
std::size_t SectorDecoderT<Real>::pinned_workspace_bytes() const noexcept {
    const auto &p = *impl_;
    return p.transport.pinned_bytes() + p.joint_staging.bytes();
}
template <class Real>
std::size_t SectorDecoderT<Real>::vertical_workspace_bytes() const noexcept {
    return impl_->row_cache.bytes() + impl_->saved_messages.bytes() + impl_->dirty_rows.bytes();
}
template <class Real>
std::size_t SectorDecoderT<Real>::local_message_storage_bytes() const noexcept {
    const auto &p = *impl_;
    return p.posterior[0].bytes() + p.posterior[1].bytes() +
        p.messages[0].bytes() + p.messages[1].bytes();
}
template <class Real>
std::size_t SectorDecoderT<Real>::device_transport_bytes() const noexcept {
    return impl_->transport.device_bytes();
}
template <class Real>
std::size_t SectorDecoderT<Real>::device_immutable_bytes() const noexcept {
    const auto &p = *impl_;
    std::size_t bytes = p.lambda.bytes() + p.prior.bytes() +
        p.obs_ptr.bytes() + p.obs_ind.bytes() + p.original.bytes() + p.tree_parents.bytes() +
        p.tree_edges.bytes() + p.closed_roots.bytes() +
        p.shift.bytes() + p.logical_shift.bytes() + p.fixed.bytes() + p.schedule.bytes() +
        p.schedule_ptr.bytes() + p.last_checkpoint.bytes() + p.proof_lift.bytes() +
        p.path_numerics.bytes() + p.code_paths.bytes() + p.soft_index.bytes() +
        p.path_storage_types.bytes() + p.path_storage_indices.bytes() + p.exchange_tables.bytes() +
        p.joint_buffers.bytes();
    for (const auto &code : p.device_code) bytes += code.bytes();
    for (const auto &code : p.device_code16) bytes += code.bytes();
    for (const auto &g : p.graph)
        bytes += g.ptr.bytes() + g.ind.bytes() + g.detectors.bytes() + g.groups.bytes() +
            g.parents.bytes() + g.orders.bytes() + g.csc_ptr.bytes() + g.csc_edge.bytes() +
            g.csc_row.bytes() + g.factor_order.bytes() + g.slots.bytes() + g.factor_slots.bytes() +
            g.group_terms.bytes() + g.proof_ptr.bytes() + g.proof_ind.bytes() +
            g.proof_detectors.bytes() + g.row_xors.bytes() +
            g.order_ptr.bytes() + g.vertical.bytes() + g.row_tiles.bytes() + g.b1_row_tiles.bytes() +
            g.cluster_row_tiles.bytes() +
            g.column_tiles.bytes() + g.column_tile_ptr.bytes() + g.alpha0.bytes() +
            g.exclusion.bytes() + g.exclusion_negative.bytes();
    for (int s = 0; s < 2; ++s) {
        if (p.lsd[s]) bytes += p.lsd[s]->device_immutable_bytes();
        if (p.osd[s]) bytes += p.osd[s]->device_immutable_bytes();
    }
    return bytes;
}
template <class Real>
std::size_t SectorDecoderT<Real>::device_owned_bytes() const noexcept {
    const auto &p = *impl_;
    std::size_t bytes = device_workspace_bytes() + device_immutable_bytes() + p.refine_totals.bytes();
    // The repair workspace getter reports solver scratch only. Include any
    // retained standalone I/O exactly once.
    for (int s = 0; s < 2; ++s) {
        if (p.lsd[s]) bytes += p.lsd[s]->device_owned_bytes() -
            p.lsd[s]->device_workspace_bytes() - p.lsd[s]->device_immutable_bytes();
        if (p.osd[s]) bytes += p.osd[s]->device_owned_bytes() -
            p.osd[s]->device_workspace_bytes() - p.osd[s]->device_immutable_bytes();
    }
    return bytes;
}
template <class Real>
std::size_t SectorDecoderT<Real>::repair_worker_slot_limit(int sector) const {
    return impl_->repair_stat(sector, [](const auto& owner) { return owner.worker_slot_limit(); });
}
template <class Real>
std::size_t SectorDecoderT<Real>::repair_worker_slot_bytes(int sector) const {
    return impl_->repair_stat(sector, [](const auto& owner) { return owner.worker_slot_bytes(); });
}
template <class Real>
std::size_t SectorDecoderT<Real>::repair_workspace_bytes(int sector) const {
    return impl_->repair_stat(sector, [](const auto& owner) { return owner.device_workspace_bytes(); });
}
template <class Real>
std::size_t SectorDecoderT<Real>::repair_workspace_budget_bytes() const {
    const auto &p = *impl_;
    for (int s = 0; s < 2; ++s)
        if (const auto bytes = p.repair_stat(s, [](const auto &owner) { return owner.workspace_budget_bytes(); }))
            return bytes;
    return p.execution.repair_workspace_budget_bytes == kRepairBudgetFromDevice
        ? RepairWorkspacePlan::device_budget(query_device_facts(p.execution.device_id))
        : p.execution.repair_workspace_budget_bytes;
}
template <class Real>
std::size_t SectorDecoderT<Real>::device_workspace_bytes() const noexcept {
    const auto &p = *impl_;
    std::size_t bytes = p.cavity_phi.bytes() + p.prefix.bytes() + p.cavity.bytes() +
                        p.threshold.bytes() + p.best.bytes() + p.lift.bytes() +
                        p.residual.bytes() + p.path_results.bytes() + p.error.bytes() +
                        p.repair_count.bytes() + p.refine_shots.bytes() + p.lowest_valid.bytes() + p.path_conv.bytes() +
                        p.conv_count.bytes() +
                        p.transport.device_bytes() +
                        p.row_cache.bytes() + p.saved_messages.bytes() + p.dirty_rows.bytes() +
                        p.segment_cursor.bytes() + p.segment_flags.bytes() + p.slot_list.bytes();
    for (int s = 0; s < 2; ++s) {
        bytes += p.hard_prior[s].bytes();
        bytes += p.history[s].bytes() + p.visit_history[s].bytes() + p.history_completed[s].bytes();
        bytes += p.posterior[s].bytes() + p.messages[s].bytes() +
                 p.publication[s].bytes() + p.local_target[s].bytes() + p.repair_target[s].bytes() +
                 p.repair_output[s].bytes() + p.repair_ok[s].bytes() + p.repair_active[s].bytes() +
                 p.repair_llrs[s].bytes() + p.segment_hard[s].bytes();
        if (p.lsd[s])
            bytes += p.lsd[s]->device_workspace_bytes();
        if (p.osd[s])
            bytes += p.osd[s]->device_workspace_bytes();
    }
    bytes += p.stage0_final.bytes() + p.stage0_post.bytes() + p.stage0_saved.bytes() +
             p.stage0_pub.bytes() + p.path_price.bytes() + p.joint_bytes();
    return bytes;
}
template <class Real>
lsd_detail::RefineTotals SectorDecoderT<Real>::refine_counts() const {
    const auto &p = *impl_;
    if (!p.refine_counts()) return {};
    if (p.republished_refine) return *p.republished_refine;
    DeviceGuard guard(p.execution.device_id);
    return p.device_refine_counts();
}
template <class Real> unsigned SectorDecoderT<Real>::unrefined_sectors() const noexcept {
    return impl_->unrefined_sectors;
}
template <class Real> std::uint64_t SectorDecoderT<Real>::unrefined_solves() const {
    const auto &p = *impl_;
    if (!p.refine_counts() || !p.unrefined_sectors) return 0;
    if (p.republished_refine) return p.republished_unrefined;
    DeviceGuard guard(p.execution.device_id);
    return p.device_unrefined_solves();
}
template class SectorDecoderT<float>;
template class SectorDecoderT<double>;
#ifdef LDPC_SECTOR_TEST_PROBES
#include "sector_lift_probe.inc"
#include "sector_history_probe.inc"
#include "sector_code_interface_probe.inc"
#endif
} // namespace ldpc::gpu
