// gpu/pipeline_decoder.hpp
//
// Pipeline<T>, the owner behind every CUDA decoder of a matrix: BP or an
// ensemble, with or without a repair. Internal; the Python classes use it. No
// CUDA type (streams, graphs, device pointers) may appear in the interface of
// those classes.

#pragma once
#include "../../ensemble/gpu/ensemble_decoder.hpp"
#include "../../bp/shared/bp_serial_order.hpp"
#include "../../lsd/gpu/lsd_decoder.hpp"
#include "../../osd/gpu/osd_decoder.hpp"
#include "../../core/detail/configuration_record.hpp"
#include "../../core/llr_history.hpp"
#include "../../core/gpu/device_view.hpp"
// gpu::kRepairBudgetFromDevice: the omitted repair budget a caller may pass.
#include "../../core/gpu/repair_workspace.hpp"
#include <optional>
#include <limits>
namespace ldpc::gpu {
namespace window_detail { template<class> class DeviceInner; }
enum class Repair { None, Osd, Lsd };
// The repair_batch_shots a caller leaves to the pipeline: RepairBatchPlan's
// planned_batch for a BP+LSD/OSD pipeline, no queue for any other.
inline constexpr size_t kRepairBatchFromPlan = std::numeric_limits<size_t>::max();
// Last cold joined-pipeline admission. Kept outside configuration fingerprints:
// free memory is environmental, and these values never update in kernel loops.
struct PipelineMemoryAdmission {
  size_t queries = 0, free_bytes = 0, allowance_bytes = 0, peak_bytes = 0;
};
template <class T> struct PipelineOptions {
  BpOptions<T> bp;
  std::optional<std::vector<int>> serial_order;
  GpuOptions gpu;
  OsdOptions<T> osd;
  LsdOptions<T> lsd;
  std::vector<SerialEnsembleMember> members;
  // Per-member min-sum alpha and offset: native test seams, set by no binding
  // (every member stores gpu.message_bits). Empty inherits the scalar option;
  // otherwise exactly one entry per member. They let a test fixture make members
  // converge at different rounds, which drives the shipped cutoff, arrival,
  // selection and refill-order code.
  std::vector<T> member_min_sum_normalizations;
  std::vector<T> member_min_sum_offsets;
  Repair repair = Repair::None;
  bool standalone = false;
  // Opt out of host posterior publication; computational device state remains.
  bool collect_posteriors = true;  // The binding passes false unless asked; an internal seam.
  // Which row a BP-failed shot hands to the repair (decoders/core/llr_history.hpp):
  // the final posterior, or the round-minimum plane the direct BP stage keeps
  // (RoundMinimum: a BP+OSD or BP+LSD pipeline without members and a MinSum or
  // ProductSum update, at floating or integer messages). Published posteriors
  // stay the final row either way.
  LlrHistoryMode llr_history = LlrHistoryMode::Final;
  // A joined host batch longer than one chunk gathers this many failed
  // physical LLR rows across BP chunks before a shared LSD/OSD solve and
  // flushes the final partial batch; the corrections are the per-chunk ones.
  // Omitted, the pipeline plans it (kRepairBatchFromPlan). Joined calls with
  // an automatic repair budget price BP, transport, queue and solver growth
  // together, reducing workers, then the planned queue, then the chunk to fit.
  // An explicit repair budget retains separate queue admission against
  // RepairGrowthPlan::device_allowance (repair_workspace.hpp).
  // A planned batch halves (never below two chunks' queue rows), else repairs per chunk.
  // Zero keeps per-chunk repair. Ordinary graphs capture BP/gather; the host
  // flush remains outside. Optional growth-time headroom admits fixed
  // queue and solver growth without retuning an explicit value. Single-chunk,
  // split and device calls stay immediate. The one repair owner is prepared
  // for max(gpu.chunk_shots, the resolved value), the chunk times four when
  // a resolved 'both' queues four rows a failed shot, on every queue (the
  // value counts rows; an explicit one is rounded up to whole quadruples).
  size_t repair_batch_shots = kRepairBatchFromPlan;
  int correction_limit = 1;
  // The CPU twin's `failure_aggregate` and its default, 'both', resolved to
  // 'first_two' where no repair solves a failed shot's further rows.
  SerialEnsembleFailureAggregate failure_aggregate =
      SerialEnsembleFailureAggregate::Both;
  SerialEnsembleScoreArithmetic score_arithmetic =
      SerialEnsembleScoreArithmetic::Integer;
  // RoundBoundary, or EveryLayer: the ensemble's member loop tests after every
  // wave.
  SerialEnsembleConvergenceCheck convergence_check =
      SerialEnsembleConvergenceCheck::RoundBoundary;
  // CompleteRound or Arrival, by
  // default kDefaultGpuMemberCutoff.
  GpuMemberCutoff member_cutoff = kDefaultGpuMemberCutoff;
};
// A BP+OSD-0/BP+LSD-0's omitted fraction is the repair lane's, the CPU pipelines'
// rule (ensemble_simd::FractionRole::RepairLane), written back so every reader
// sees the count that runs. A cohort and stand-alone BP keep the shared rule.
template <class T> void resolve_repair_fraction(PipelineOptions<T> &o) noexcept {
  if (o.repair != Repair::None && o.members.empty() && o.gpu.message_bits != 0 &&
      o.gpu.fractional_bits == ensemble_simd::kFractionalBitsFromContext)
    o.gpu.fractional_bits = capability::default_fraction(
        o.gpu.message_bits, o.bp.schedule, 1, ensemble_simd::FractionRole::RepairLane);
}
template <class T> class Pipeline {
public:
  // `refine_probabilities`: an integer direct owner's channel probabilities as the caller gave them, in double; its
  // refinement weighs them as the CPU integer lanes do (unclamped), where `quantization_llrs` holds the clamped prior
  // its BP lane quantises.
  Pipeline(const PCM &, const std::vector<T> &channel_llrs,
           const PipelineOptions<T> &, const PCM *logical = nullptr,
           const std::vector<T> *channel_probs = nullptr,
           const std::vector<double> *quantization_llrs = nullptr,
           const std::vector<double> *refine_probabilities = nullptr);
  ~Pipeline();
  Pipeline(const Pipeline &) = delete;
  Pipeline &operator=(const Pipeline &) = delete;
  // One immutable syndrome, one caller-owned result; no batch container or
  // iteration-array return. Unsatisfied repair is reported by satisfied().
  void decode(std::span<const uint8_t> syndrome, std::span<uint8_t> output,
              bool logical = false, bool binary_known = false) {
    batch_decode_flat(syndrome, 1, output, logical, false, binary_known);
  }
  // Arbitrary host batch, processed in bounded chunks. The configured profile
  // controls graph replay/overlap; calling either entry never changes inference.
  // Every stage is prepared before transport starts. Automatic repair budgets
  // share one cold device-growth allowance across stages. An allocation failure
  // releases newly grown scratch and retries a smaller chunk, read back as
  // admitted_chunk_shots. Explicit repair budgets keep separate stage admission;
  // a repair solver growth they cannot hold can still raise.
  // The binary check rides on the first chunk's staging copy, after a scan of
  // any later rows, so a refused batch runs no decode. `binary_known` (a bool
  // block, or rows a conversion checked) stages truth values unchecked.
  void decode_batch(std::span<const uint8_t> syndromes, size_t shots,
                    std::span<uint8_t> output, bool logical = false,
                    bool raise_unsatisfied = true, bool binary_known = false) {
    batch_decode_flat(syndromes, shots, output, logical, raise_unsatisfied, binary_known);
  }
  void batch_decode_flat(std::span<const uint8_t> syndromes, size_t shots,
                         std::span<uint8_t> output, bool logical = false,
                         bool raise_unsatisfied = true, bool binary_known = false);
  // The same call with eight bits a byte: `rows` holds a little-endian row of ceil(checks / 8) bytes every `stride`
  // bytes, and `output` takes rows of ceil(width / 8) bytes, one after the other. The bits of a syndrome beyond the
  // last check are ignored, the unused bits of an output row are zero.
  void batch_decode_packed(std::span<const uint8_t> rows, size_t stride, size_t shots, std::span<uint8_t> output,
                           bool logical = false, bool raise_unsatisfied = true);
  // A standalone solver's batch with a row of channel LLRs for each shot, one solve after the other. The published
  // blocks and counts are those of the whole call. The last row stays the channel.
  void batch_decode_channels(std::span<const uint8_t> syndromes, size_t shots, std::span<const T> llrs,
                             std::span<uint8_t> output, bool logical = false, bool binary_known = false);
  // Synchronous resident boundary, at most chunk_shots. Borrow disjoint device
  // byte arrays until completion; wait their producer streams. Binary input is
  // validated before decoding, or with defer_validation inside it, raising after
  // the call with that call's results unspecified. Only validation and
  // configured metadata reach host memory; syndromes and
  // returned corrections/logicals stay resident. Host metadata and repair
  // counters publish exactly as on batch_decode_flat.
  void batch_decode_device_into(DeviceByteView syndromes, DeviceByteView output,
                                size_t shots, bool logical = false,
                                bool defer_validation = false,
                                bool raise_unsatisfied = true);
  // Capture the executable graphs a batch of this size replays, so the first
  // timed call of that size finds them instead of capturing one. Decodes a
  // zero syndrome through the ordinary path, and leaves the published host
  // blocks (posteriors, convergence, satisfaction, rounds, selection)
  // sized for that batch: the rows the warm decode covered hold it, and any
  // rows beyond the chunk sequence it shortened to are zero-filled. None of
  // them is meaningful until a real decode has published over all of them.
  void warm(size_t shots, bool logical = false);
  // Internal asynchronous composition seam. All pointers refer to device_id;
  // input/output must be disjoint and shots must not exceed chunk_shots. The
  // caller joins its stream before reusing this owner or any borrowed buffer.
  // This emits corrections and exact satisfaction flags without host metadata.
  // satisfied may be nullptr when the caller does not consume the inner flags;
  // required repair status and numerical diagnostics remain in owner storage.
  // count_repairs adds the call's solves to device_repair_counter() (allocated).
  void decode_device(const uint8_t *syndromes, uint8_t *output,
                     uint8_t *satisfied, size_t shots, void *stream, bool count_repairs = false);
  // Device composition diagnostic; nullptr means that stage is absent.
  const int *device_error() const noexcept;
  // Internal graph lifetime witness. It advances before any device scratch a
  // borrowed graph can read moves (this owner's, its BP, ensemble or repair
  // owner's) whichever call grows it; a call that grows nothing keeps it.
  size_t workspace_generation() const noexcept;
  PipelineMemoryAdmission memory_admission() const noexcept;
  int bit_count() const noexcept;
  int check_count() const noexcept;
  const PCM &pcm() const noexcept;
  int logical_count() const noexcept;
  bool has_logical_observables() const noexcept;
  const PipelineOptions<T> &options() const noexcept;
  // The automatic chunk of a window over this owner: its limit, and 8,192 for BP alone, whose
  // window overlaps the launches of a call with its own copies.
  size_t window_chunk_shots() const noexcept;
  // Prepared identities, never measured work or achieved occupancy; no hot-loop
  // hashing; execution-only changes preserve it. A standalone solve's runtime LLRs
  // are hashed in at the next read (it mutates): single caller, never during a solve.
  const detail::ConfigurationRecord& inference_record() const;
  detail::ConfigurationRecord execution_record(size_t shots, bool logical = false) const;
  // The ensemble's path capacity record (SerialScheduleEnsembleGpu::path_capacity): the configuration record with
  // no shots, else the record of the call's head chunk (execution_record's admitted chunk), whose launch is the
  // call's largest. A pipeline without an ensemble has one path and holds it.
  PathCapacity path_capacity(size_t shots = 0, bool logical = false) const noexcept;
  // Completed host call/chunks only; null when disabled, pending, or after a
  // borrowed device composition (which does not publish host counters).
  const WorkCounters* work_counters() const noexcept;
  // An ensemble's lsd_refine counts of the last host call under collect_statistics (lsd_refine > 0); none
  // otherwise. Joins the owner's stream.
  std::optional<lsd_detail::RefineTotals> refine_counts() const;
  const std::vector<T> &posteriors() const noexcept;
  const std::vector<uint8_t> &converged() const noexcept;
  const std::vector<uint8_t> &satisfied() const noexcept;
  const std::vector<int> &iterations() const noexcept;
  const std::vector<int> &selected_members() const noexcept;
  // Witness seam; see SerialScheduleEnsembleGpu. Refused on a pipeline that
  // owns no ensemble, and `candidate_scores()` is then empty.
  void capture_candidate_scores(size_t shots);
  const std::vector<long long> &candidate_scores() const noexcept;
  size_t repair_invocations() const noexcept;
  // A composing owner (a window): the device counter its decode_device calls with count_repairs
  // then add their solves to (cumulative; null without repair), and, once its
  // call has joined, the counter's value, which repair_invocations() then
  // reports as that call's solves (0 for a value not above the last).
  const unsigned long long* device_repair_counter();
  void publish_device_repair_count(unsigned long long cumulative) noexcept;
  // Lifetime replay/capture counts; warming a newly captured graph is not a replay.
  size_t graph_launches() const noexcept;
  size_t graph_captures() const noexcept;
  // Retained cross-chunk staging (device plus pinned), and last joined call's
  // completed flushes / maximum acknowledged failures awaiting repair.
  size_t repair_batch_bytes() const noexcept;
  size_t repair_batch_flushes() const noexcept;
  size_t repair_batch_peak_acknowledged_pending() const noexcept;
  // Ordinary transport retains four shapes per slot (eight with streaming).
  // The resident array boundary retains at most two address/shape keys.
  // Computational growth invalidates both caches.
  size_t cached_graph_count() const noexcept;
  // Retained input/result staging, bounded by chunk_shots and matrix dimensions.
  size_t pinned_workspace_bytes() const noexcept;
  size_t device_workspace_bytes() const noexcept;
  // The repair scratch budget in force: as configured, or the device's
  // resolution of an omitted one (gpu::kRepairBudgetFromDevice).
  size_t repair_workspace_budget_bytes() const noexcept;
  void set_standalone_channel(std::span<const T>);

private:
  template<class> friend class window_detail::DeviceInner;
  // Borrow after decode_device with null status; valid until owner growth.
  const uint8_t* device_repair_satisfaction() const noexcept;
  // Window composition seams: the device bytes prepare_device(shots) grows (decode_device's
  // call scratch at that many shots) that growth, and its release back to empty, which keeps
  // the immutable plans, the repair counter and host-call staging (the next call regrows).
  size_t growth_bytes(size_t shots);
  void prepare_device(size_t shots);
  void release_workspace() noexcept;
  // `validated`: the input is binary by type (decode_batch's `binary_known`, or
  // a full window's physical delegation, whose words were checked), so the call
  // stages its truth values without a scan. `packed`: batch_decode_packed's rows, syndromes `stride` bytes apart.
  void batch_decode_host(std::span<const uint8_t>, size_t, std::span<uint8_t>, bool logical, bool raise_unsatisfied,
                         bool validated, bool packed = false, size_t stride = 0);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace ldpc::gpu
