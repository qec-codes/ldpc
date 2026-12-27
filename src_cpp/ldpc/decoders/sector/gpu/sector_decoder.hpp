// gpu/sector_decoder.hpp
//
// The sector-passing decoder on CUDA. It shares the compiled model and the pass plan with the CPU decoder; the kernels
// and launches stay in sector_decoder.cu, so that host code can include this header.
//
// One task (32, 64, 128, 512 or 2048 threads) runs one path of one shot. When only the first valid
// path is wanted, or under arrival_cutoff, a shot's paths run in turn on one task, unless every
// (shot, path) task of the launch fits on the device at once; then they run together with the same
// selection. In every other launch they run together, and the selection follows in path order.

#pragma once
#include "../../../core/platform.hpp"
#include "../../core/gpu/gpu_options.hpp"
#include "../../core/path_capacity.hpp"
#include "../shared/sector_model.hpp"
#include "../shared/sector_options.hpp"
#include "../shared/sector_execution.hpp"
#include <memory>
#include <span>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc {
class SectorPassPlan;
namespace quantization {
struct SectorQuantizationReport;
}
}
namespace ldpc::gpu {
namespace window_detail { template <class T> class DeviceInner; }
// The CUDA owner's physical-call refusal under proof = logical_sector, which a logical-sector window's physical
// calls repeat.
inline constexpr const char *kLogicalSectorPhysicalRefusal =
    "CUDA sector: proof = logical_sector certifies the logical sector only, so it publishes logical calls only";
// A window's model certifies its logical sector only inside its window, whose enclosing model shows the support.
inline constexpr const char *kLogicalSectorWindowModelRefusal =
    "CUDA sector: proof = logical_sector on a window's model certifies through its window only: decode through "
    "the window: Vibe(model, detector_rounds=..., window=...)";
struct SectorExecution {
    int device_id = 0;
    std::size_t chunk_shots = 256;
    bool use_cuda_graph = true;
    bool stream_chunks = false;
    // Threads cooperating on one trajectory (32, 64 or 128); a CTA holds one task.
    int cooperative_threads = 32;
    // Per local LSD/OSD owner: retained solver scratch and admission cursor.
    // Caller payloads, immutable graphs and CUDA overhead are separate.
    std::size_t repair_workspace_budget_bytes = GpuOptions{}.repair_workspace_budget_bytes;
    // Detailed node-wave work is opt-in; proof and path metadata are always kept.
    bool collect_statistics = false;
    // The automatic chunk's budget for the owner's retained mutable device bytes after growth (the
    // owner holds none when it is priced, at construction and at re-admission after trim()): both
    // zero is 'auto', the device allowance (RepairGrowthPlan); else these bytes, or this fraction in (0, 1] of
    // the memory free. Requires an automatic chunk_shots; immutable uploads and pinned staging excluded.
    std::size_t memory_budget_bytes = 0;
    double memory_budget_fraction = 0;
};
// How construction resolved an automatic chunk (diagnostic; zero on an explicit owner): floor is
// the one-resident-wave rule; pre_cap the chunk the full rate asks for, at most the largest whose trajectory frames
// fit the budget then;
// the chunk is max(floor, the largest chunk up to pre_cap whose complete owner fits owner_budget, the
// budget after the repair owners' uploads).
struct SectorChunkRecord {
    std::size_t floor = 0, pre_cap = 0, owner_budget = 0, chunk = 0;
};
// An automatic owner's growth whose allocate-before-free peak the memory free now cannot hold. A
// joined host batch sizes its chunk again on it and halves it on cudaErrorMemoryAllocation; a borrowed device
// entry passes both to its composing owner. A named chunk's growth that adds more than
// RepairGrowthPlan::device_allowance refuses with it by name.
struct SectorMemoryShortfall : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
// The window whose region (DeviceArena) holds the call scratch of the owners it composes. That scratch serves the
// window's own calls alone: anyone else who is about to use such an owner first has the host give it back.
struct SectorScratchHost {
    // Called under mutex(), with no call of the host running. On return the owner holds no scratch of the region.
    virtual void give_back(const struct SectorLeases &owner) = 0;
    // Guards every SectorLeases::host and what a host does with its region: two owners of one window may be used
    // from two threads.
    static std::mutex &mutex() { static std::mutex value; return value; }
  protected:
    ~SectorScratchHost() = default;
};
// Windows that compose an owner, and their open live streams; trim() refuses while either is held. `host`: the window
// whose region holds the owner's call scratch, null while the scratch is the owner's own.
struct SectorLeases {
    std::size_t composers = 0, sessions = 0;
    SectorScratchHost *host = nullptr;
};
struct SectorLaunchInfo {
    int active_blocks_per_sm = 0;
    int max_warps_per_sm = 0;
    int multiprocessors = 0;
    int registers_per_thread = 0;
    // The (shot, path) tasks the device holds of the bounded exchange entry; a larger launch runs it. Zero: no launch does.
    std::size_t bounded_exchange_tasks = 0;
};
// No implicit padding: every byte copied to the host is initialised, including
// unresolved results. Keep this record stable across the host/device boundary.
struct SectorVerticalWork {
    std::uint64_t tiles = 0, columns = 0, build_edges = 0;
    std::uint64_t rescanned_rows = 0, rescanned_edges = 0, avoided_rescan_edges = 0;
    LDPC_HOST_DEVICE void add(const SectorVerticalWork& b) {
        tiles += b.tiles; columns += b.columns; build_edges += b.build_edges;
        rescanned_rows += b.rescanned_rows; rescanned_edges += b.rescanned_edges;
        avoided_rescan_edges += b.avoided_rescan_edges;
    }
};
struct SectorResult {
    double cost = 0;
    SectorVerticalWork vertical;
    // Actual independent-row tiles and rows, summed across entered paths.
    // Full-warp singleton rows and prior-only trajectories contribute zero.
    std::uint64_t node_wave_tiles = 0;
    std::uint64_t node_wave_rows = 0;
    int path = -1;
    int checkpoint = -1;
    int repairs = 0;
    // Entered complete trajectories, including the zero-syndrome prior bypass.
    std::uint16_t paths_started = 0;
    SectorRoute route = SectorRoute::Unresolved;
    // `valid`, `proved` and `sector_only` share the record's last byte: 88 bytes, no padding to transfer or
    // initialise. `proved`, on a (shot, path) record: the path's own trajectory proved (a seeded zero
    // correction is not its proof), so the per-path repair skips it. `sector_only`: the proof certifies the
    // logical sector's rows alone (proof = logical_sector, tier 2), ranked after every whole-syndrome proof.
    // `opened`, on a shot's record: the joint repair took the shot. One thread writes all of them.
    bool valid : 1 = false;
    bool proved : 1 = false;
    bool sector_only : 1 = false;
    bool opened : 1 = false;
    SectorResult() = default;
    LDPC_HOST_DEVICE SectorResult(SectorRoute r, bool ok, int p, int c, double score)
        : cost(score), path(p), checkpoint(c), route(r), valid(ok) {}
};
static_assert(sizeof(SectorResult) == 88);

template <class Real> class SectorDecoderT {
    static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>);
  public:
    static void validate_preparation(const std::shared_ptr<const SectorModel>&,
                                     const SectorOptions<Real>&, SectorExecution);
    SectorDecoderT(std::shared_ptr<const SectorModel>, SectorOptions<Real>, SectorExecution = {});
    ~SectorDecoderT();
    SectorDecoderT(const SectorDecoderT &) = delete;
    SectorDecoderT &operator=(const SectorDecoderT &) = delete;
    // One immutable syndrome and caller-owned physical/logical output. Joined
    // on return; results()[0] reports the same proof and repair metadata as batch.
    // Like gpu::Pipeline, both public entries share the host_batch engine;
    // last_execution_entry() identifies that engine.
    void decode(std::span<const std::uint8_t> syndrome, std::span<std::uint8_t> output,
                bool logical = false) {
        batch_decode_flat(syndrome, 1, output, logical);
    }
    void decode_batch(std::span<const std::uint8_t> syndromes, std::size_t shots,
                      std::span<std::uint8_t> output, bool logical = false) {
        batch_decode_flat(syndromes, shots, output, logical);
    }
    void batch_decode_flat(std::span<const std::uint8_t> syndromes, std::size_t shots,
                           std::span<std::uint8_t> output, bool logical = false);
    // Rows the caller has proven binary: the same call without the second scan.
    void batch_decode_binary(std::span<const std::uint8_t> syndromes, std::size_t shots,
                             std::span<std::uint8_t> output, bool logical) {
        batch_decode_host(syndromes, shots, output, logical, true);
    }
    // The same call with eight bits a byte: `rows` holds a little-endian row of ceil(detectors / 8) bytes every `stride`
    // bytes, and `output` takes rows of ceil(width / 8) bytes, one after the other. The bits of a syndrome beyond the
    // last detector are ignored, the unused bits of an output row are zero.
    void batch_decode_packed(std::span<const std::uint8_t> rows, std::size_t stride, std::size_t shots,
                             std::span<std::uint8_t> output, bool logical) {
        batch_decode_host(rows, shots, output, logical, true, true, stride);
    }
    // Internal borrowed device seam. All buffers belong to execution.device_id;
    // shots <= chunk_shots, input/output disjoint, stream joined before reuse.
    void decode_device(const std::uint8_t *syndromes, std::uint8_t *output, SectorResult *results,
                       std::size_t shots, void *stream, bool logical = false);
    // The sector a proof = logical_sector owner proves; -1 under proof = syndrome.
    int proof_sector() const noexcept;
    // The repair this owner runs, as explain()['repair'] names it (sector_repair_form).
    std::string repair_form() const;
    // Whether a shot whose paths disagree is repaired in both sectors together (sector_joint.cuh).
    bool joint_repair() const noexcept;
    const std::vector<SectorResult> &results() const noexcept;
    const SectorModel &model() const noexcept;
    const SectorOptions<Real> &options() const noexcept;
    const SectorExecution &execution() const noexcept;
    const SectorLaunchInfo &launch_info() const noexcept;
    const sector_detail::SectorExecutionShape &last_execution_shape() const noexcept;
    // Whether a launch of `shots` runs a shot's paths in turn on one task:
    // first-valid selection or arrival_cutoff over more than one path, except
    // in a launch that runs in stages (intervisit repair, per-path exchanges)
    // and in one whose every (shot, path) task the device holds at once.
    bool ordered_prefix(std::size_t shots) const noexcept;
    // The threads of a task in a launch of `shots`: 2048 on a cluster task, 512 on a batch-one task,
    // 128 when it spreads each path over four warps, else the configured task width.
    int launch_task_threads(std::size_t shots) const noexcept;
    // The path capacity record (decoders/core/path_capacity.hpp), in device tasks. `shots` 0 is the configuration
    // record: one shot's (shot, path) tasks against the tasks the device holds at once at the form a one-shot call
    // of the concurrent executor takes (the batch-one task, else the wide task, else the configured one), whatever
    // executor the configuration runs. A positive `shots` is a host call's record for its largest launch: an
    // ordered-prefix launch runs a shot's paths in turn on one task (available 1, rounds = paths); any other
    // launch states its tasks against the tasks the device holds at its width, so rounds above 1 read a launch
    // the device does not hold at once. The path count is never lowered to fit.
    PathCapacity path_capacity(std::size_t shots = 0) const noexcept;
    // Retained device growth a reservation of `shots` would add to the buffers held now (zero when
    // they suffice): the reservation's own buffer walk, frames, repair children and, with `host`, the
    // transport's device slots (two under `streaming`). Pure pricing. shots <= max(chunk, pre_cap).
    std::size_t growth_bytes(std::size_t shots, bool host = false, bool streaming = false);
    // Window composition seams. A window's inner decoders run one after another and none reads its call scratch
    // across calls, so they may take it from one region (DeviceArena). arena_bytes: growth_bytes as
    // blocks of a region. prepare_device: the reservation itself, inside the caller's carving scope.
    // own_scratch: scratch in a window's region goes back (SectorScratchHost), and the next call takes its own. Every
    // public decode begins with it, and so does another window's call.
    std::size_t arena_bytes(std::size_t shots);
    void prepare_device(std::size_t shots);
    void own_scratch();
    // The chunk the one-wave rule resolves (the automatic chunk's floor), or the explicit chunk.
    std::size_t floor_chunk() const noexcept;
    const SectorChunkRecord &automatic_chunk_record() const noexcept;
    // Joined release of every mutable buffer, the repair children's scratch, the transport (device
    // and pinned) and the graph cache; immutable uploads stay. An automatic owner then re-admits its
    // chunk against the memory free at its next growth. Refuses while leased (SectorLeases).
    void trim();
    // Re-admit an automatic chunk now if trim() or a terminal shortfall left it pending (a composing
    // window calls this before reading the chunk).
    void admit();
    // Internal composition seam: trim() without the lease check or re-admission.
    void release_workspace();
    SectorLeases &leases() noexcept;
    // The name of the last host entry that was called. The replay of an outer
    // graph calls none, so the name stays that of the call that captured it.
    const char *last_execution_entry() const noexcept;
    bool last_execution_logical() const noexcept;
    const SectorPassPlan &pass_plan() const noexcept;
    // The integer local state's configuration-time quantisation report, built
    // by the CPU owner's helper (sector_quantization_report.hpp) from the same
    // model and options; null at float local state.
    const quantization::SectorQuantizationReport *quantization_report() const noexcept;
    std::string kernel_name() const;
    const std::vector<int> &path_order(int path, int sector) const;
    const int *device_error() const noexcept;
    std::size_t workspace_generation() const noexcept;
    std::size_t device_workspace_bytes() const noexcept;
    // Sector 0/1; zero when no repair owner exists, invalid sector throws.
    // Prepared slot bounds are not achieved concurrency. Workspace is retained
    // child scratch/cursor only, already included in device_workspace_bytes().
    std::size_t repair_worker_slot_limit(int sector) const;
    std::size_t repair_worker_slot_bytes(int sector) const;
    std::size_t repair_workspace_bytes(int sector) const;
    // The repair scratch budget in force: the repair owners' (of an omitted budget
    // a quarter of a named memory_budget, else the device's resolution,
    // gpu::kRepairBudgetFromDevice); without repair, the value an omitted budget
    // resolves to, or the configured one.
    std::size_t repair_workspace_budget_bytes() const;
    // Owned buffer payload capacities, excluding allocator/driver/graph overhead.
    // Message and vertical storage are subsets of workspace.
    std::size_t local_message_storage_bytes() const noexcept;
    std::size_t device_immutable_bytes() const noexcept;
    std::size_t device_owned_bytes() const noexcept;
    std::size_t device_transport_bytes() const noexcept;
    std::size_t vertical_workspace_bytes() const noexcept;
    std::size_t pinned_workspace_bytes() const noexcept;
    std::size_t graph_captures() const noexcept;
    std::size_t graph_launches() const noexcept;
    // lsd_refine's counts of the last call, both sectors' solves together (zero while the keyword is off);
    // joins the owner's stream.
    lsd_detail::RefineTotals refine_counts() const;
    // lsd_refine: bit s set where sector s's compact matrix is past every kernel with a refine instance, so that
    // sector's solver runs order 0 (RepairDecoder::refine_fits; the reason is kLsdRefineRefusal); and the solves
    // the last call ran there. 0 without the refinement, or where every sector refines.
    unsigned unrefined_sectors() const noexcept;
    std::uint64_t unrefined_solves() const;

  private:
    friend struct SectorLiftProbe; // native test definition only; stable class declaration
    friend struct SectorCodeProbe; // code-interface snapshots, native test definition only
    friend struct SectorHistoryProbe; // typed-history trace, native test definition only
    template <class> friend class window_detail::DeviceInner;
    template <class> friend class SlidingWindowDecoder;
    // The caller holds the composition lease and has excluded live sessions.
    void trim_workspace();
    // A window's physical call on a logical-sector owner (DeviceInner only): the chosen candidates' parent bits, of
    // which only the proof sector is certified; the window proves that sector and publishes logical rows.
    void decode_window_witness(const std::uint8_t *syndromes, std::uint8_t *output, SectorResult *results,
                               std::size_t shots, void *stream);
    void decode_body(const std::uint8_t *syndromes, std::uint8_t *output, SectorResult *results,
                     std::size_t shots, void *stream, bool logical, bool window_witness);
    // `validated`: words a full window or the binding has checked, so the call
    // stages them without a binary scan. `packed`: batch_decode_packed's rows, syndromes `stride` bytes apart.
    void batch_decode_host(std::span<const std::uint8_t> syndromes, std::size_t shots,
                           std::span<std::uint8_t> output, bool logical, bool validated,
                           bool packed = false, std::size_t stride = 0);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// The float32 owner's spelling.
using SectorDecoder = SectorDecoderT<float>;
extern template class SectorDecoderT<float>;
extern template class SectorDecoderT<double>;
} // namespace ldpc::gpu
