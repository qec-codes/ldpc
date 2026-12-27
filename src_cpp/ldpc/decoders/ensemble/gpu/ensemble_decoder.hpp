// gpu/ensemble_decoder.hpp
//
// The CUDA serial ensemble: up to 128 members, each a serial BP decoder with its own order, decode a shot in parallel.
// It admits up to K converged members by the CPU's rule and selects by lowest prior NLL.
//
// - Each member and shot runs on a block of its own (or, for one shot, on a cluster of blocks) and waits for no other
//   member. A call that the workspace cannot hold whole, or that is at the edge of the L2 cap, runs its members as
//   refill tasks. Large launches of an integer cohort may run on shot slots or shot words.
// - The workspace, the slots and the widths are planned once, at construction. All members store their messages in one
//   format.
// - member_cutoff = CompleteRound, the default, is deterministic, and every route then publishes the CPU's payload.
//   Arrival can publish differently from run to run.
// - The L2 aggregate of a shot that no member solves is a fixed-order sum of its own and can differ from the CPU's in
//   the last bits.
// - convergence_check = EveryLayer has the CPU's accuracy but not its bytes.

#pragma once
#include "../../bp/gpu/bp_decoder.hpp"
#include "../../core/gpu/capabilities.hpp"
#include "../../core/gpu/gpu_options.hpp"
#include "../../core/gpu/work_counters.hpp"
#include "../../core/path_capacity.hpp"
#include "../serial_ensemble_options.hpp"
#include <memory>
#include <cstdint>
#include <span>
namespace ldpc {
namespace gpu {
  template <class T> class Pipeline;
}
enum class GpuEnsembleRoute { Empty, Direct, IndependentMembers, MemberRefill };
// The member cutoff: when a shot's members stop. CompleteRound (the default):
// the K-of-M complete-round cutoff, deterministic and CPU-identical. Arrival:
// the shot's K-th member to converge, in wall-clock
// order, stops the rest at their next wave join, and members not yet started
// skip the shot. Every published candidate converged, but which ones converged
// first depends on scheduling, so the selected member is not reproducible.
enum class GpuMemberCutoff { CompleteRound, Arrival };
// The native default cutoff: every native default of the ensemble owner and
// the pipelines reads this one value.
inline constexpr GpuMemberCutoff kDefaultGpuMemberCutoff = GpuMemberCutoff::CompleteRound;
enum class GpuEnsembleMemberKernel : std::uint32_t { Generic, NativeF32VerticalWindow, ShotSlots, ShotWords };
inline const char* gpu_ensemble_member_kernel_name(GpuEnsembleMemberKernel kernel) noexcept {
  return kernel == GpuEnsembleMemberKernel::NativeF32VerticalWindow ? "native-f32-vertical-window"
      : kernel == GpuEnsembleMemberKernel::ShotSlots ? "shot-slots"
      : kernel == GpuEnsembleMemberKernel::ShotWords ? "shot-words" : "generic";
}
struct GpuEnsembleExecutionInfo {
  GpuEnsembleRoute route = GpuEnsembleRoute::Empty;
  GpuEnsembleMemberKernel member_kernel = GpuEnsembleMemberKernel::Generic;
  // `launch_shots`: the shots one launch holds; a call above it runs as a
  // sequence of launches over the one workspace the plan sized.
  size_t blocks = 0, workspace_slots = 0, launch_shots = 0;
  const char* workspace_slot_unit = "shot";
  int threads_per_block = 0, threads_per_member = 0;
  int finalizer_threads = 0;
  // "complete_round", or "arrival" (requested, two or more members).
  const char* member_cutoff = "complete_round";
  // Whether the member loop, its clusters or member refill run the all-member
  // entries (correction_limit == member_count, either cutoff, RoundBoundary).
  // Native only: the pipelines' records do not carry it.
  bool all_members = false;
  // Whether a one-shot member loop runs its Paired instances (Impl::paired;
  // gpu::bp_horizontal_paired_wave). Native only.
  bool paired_rows = false;
  // The register budget of a SECS-row vertical-window refill entry held below its
  // uncapped twin's (member_refill_window_secs_kernel); 0: none.
  int member_register_cap = 0;
  // Where that choice was priced: the uncapped twin's CTAs a multiprocessor at
  // the launch width (the entry is capped iff twice this times the device's
  // multiprocessors is at most the launch's blocks); 0: not priced.
  int secs_uncapped_resident = 0;
};
inline const char* gpu_ensemble_route_name(GpuEnsembleRoute route) noexcept {
  switch (route) {
    case GpuEnsembleRoute::Empty: return "empty";
    case GpuEnsembleRoute::Direct: return "direct-bp";
    case GpuEnsembleRoute::MemberRefill: return "member-refill";
    case GpuEnsembleRoute::IndependentMembers: return "independent-members";
  }
  return "invalid";
}
namespace gpu {
// The CUDA cohort cap. A member is an independent CTA on the parallel member
// loop, so the cap is the joined finaliser's: one block of at most 1,024
// threads whose warps stride the members, four a lane.
inline constexpr std::size_t kEnsembleMemberCap = 128;
// An omitted fraction (GpuOptions::fractional_bits at the shared sentinel) is
// resolved per format, schedule and cohort size
// (capability::default_fraction). The scalar is the rule
// at the first member's axis, or at `schedule` and one member where there is no
// cohort.
inline int resolved_scalar_fraction(const GpuOptions& g,
                                    const std::vector<SerialEnsembleMember>& members,
                                    BpSchedule schedule) noexcept {
  if (g.fractional_bits != ensemble_simd::kFractionalBitsFromContext) return g.fractional_bits;
  if (!members.empty())
    schedule = members.front().axis == SerialEnsembleAxis::VerticalBits
                   ? BpSchedule::SerialVerticalBitwise : BpSchedule::SerialHorizontalCheckwise;
  return capability::default_fraction(g.message_bits, schedule, members.empty() ? 1 : members.size());
}
// One member's: the cohort's named fraction, else the rule at the member's own
// axis in a cohort of `member_count` (a mixed-axis integer cohort's members can
// resolve apart).
inline int resolved_member_fraction(const GpuOptions& g, const SerialEnsembleMember& member,
                                    std::size_t member_count) noexcept {
  if (g.fractional_bits != ensemble_simd::kFractionalBitsFromContext) return g.fractional_bits;
  return capability::default_fraction(
      g.message_bits, member.axis == SerialEnsembleAxis::VerticalBits
                          ? BpSchedule::SerialVerticalBitwise : BpSchedule::SerialHorizontalCheckwise,
      member_count);
}
// The integer bits the scalar format runs at: the named count, else the width
// its resolved fraction leaves (0 for floating messages).
inline int resolved_scalar_integer_bits(const GpuOptions& g,
                                        const std::vector<SerialEnsembleMember>& members,
                                        BpSchedule schedule) noexcept {
  return ensemble_simd::resolved_integer_bits(
      g.message_bits, resolved_scalar_fraction(g, members, schedule), g.integer_bits);
}
// One member's, at its resolved fraction: the named count, else the width it
// leaves.
inline int resolved_member_integer_bits(const GpuOptions& g, int fraction) noexcept {
  return ensemble_simd::resolved_integer_bits(g.message_bits, fraction, g.integer_bits);
}
// Internal scalar/cohort preflight shared by the native ensemble and pipeline.
// Run before device selection and before an Impl constructs CUDA resources.
// Integer admission uses the BP family's Q-format rules. The native
// owner separately validates member permutations once before preparing them.
// `normalizations` and `offsets`: per-member min-sum alpha and offset, empty
// to inherit the BP options' (C++ seams; no Python keyword reaches them).
template <class T>
void validate_ensemble_configuration(
    const std::vector<SerialEnsembleMember>&, const BpOptions<T>&,
    int correction_limit,
    const GpuOptions&, SerialEnsembleScoreArithmetic,
    std::span<const T> normalizations, std::span<const T> offsets);
// The convergence_check and member_cutoff policies' admission, the
// owner's own, so a pipeline that bypasses the owner for one member refuses
// them in the same words.
void validate_ensemble_policies(const std::vector<SerialEnsembleMember>&, const GpuOptions&,
                                int correction_limit, SerialEnsembleConvergenceCheck,
                                SerialEnsembleFailureAggregate = SerialEnsembleFailureAggregate::FirstTwo,
                                GpuMemberCutoff = kDefaultGpuMemberCutoff);
} // namespace gpu

template <class T> class SerialScheduleEnsembleGpu {
public:
  SerialScheduleEnsembleGpu(
      const PCM &, const std::vector<T> &channel_llrs,
      const std::vector<SerialEnsembleMember> &, const BpOptions<T> &,
      int correction_limit = 1,
      GpuOptions = {},
      SerialEnsembleScoreArithmetic = SerialEnsembleScoreArithmetic::Integer,
      // Per-member min-sum alpha and offset: native test seams, set by no
      // binding, that make members converge at different rounds; empty inherits.
      std::span<const T> member_min_sum_normalizations = {},
      std::span<const T> member_min_sum_offsets = {},
      // RoundBoundary (the default) or EveryLayer: floating horizontal
      // members, two or more, on the parallel member loop.
      SerialEnsembleConvergenceCheck convergence_check =
          SerialEnsembleConvergenceCheck::RoundBoundary,
      // The workspace plan's budget in bytes; 0 (every production owner) plans
      // for half the device memory free at construction. A nonzero value is a
      // test and planning seam.
      size_t workspace_budget_bytes = 0,
      // The rows a failed shot hands off (the CPU twin's `failure_aggregate`),
      // passed resolved. Both adds the SECS, the final first-two and the
      // all-member row; Combined publishes the SECS row. Above two members the owner sums the
      // SECS row in its member rounds for every call that reads it.
      SerialEnsembleFailureAggregate failure_aggregate =
          SerialEnsembleFailureAggregate::FirstTwo,
      // CompleteRound or Arrival, by default
      // kDefaultGpuMemberCutoff; one member ignores it.
      GpuMemberCutoff member_cutoff = kDefaultGpuMemberCutoff,
      // An automatic chunk (Pipeline): chunk_shots is the preferred first chunk,
      // halved at construction until its I/O rows leave one shot of whole-cohort
      // member state within the workspace budget. A named chunk (false) that
      // does not fit refuses.
      bool automatic_chunk = false);
  ~SerialScheduleEnsembleGpu();
  SerialScheduleEnsembleGpu(SerialScheduleEnsembleGpu &&) noexcept;
  SerialScheduleEnsembleGpu &operator=(SerialScheduleEnsembleGpu &&) noexcept;
  SerialScheduleEnsembleGpu(const SerialScheduleEnsembleGpu &) = delete;
  SerialScheduleEnsembleGpu &
  operator=(const SerialScheduleEnsembleGpu &) = delete;
  const std::vector<uint8_t> &decode(const std::vector<uint8_t> &);
  void batch_decode_flat(std::span<const uint8_t>, size_t shots,
                         std::span<uint8_t>);
  // Internal device composition, on this object's configured device. All
  // pointers are borrowed through the caller's stream completion. Calls on
  // one decoder must not overlap; independent objects have independent state.
  // Optional logical CSR projects the published hard state directly to output.
  // A null posterior omits only the final aggregate/selected-posterior copy.
  // `further` (a further-row hand-off, with a posterior) receives each failed
  // shot's further rows: the SECS row in [0, shots), the final first-two row in
  // [shots, 2 shots) and the all-member row in [2 shots, 3 shots), rows of n;
  // other rows are unspecified. `physical_witness` (a test seam, null in production)
  // receives a logical call's physical rows: each shot's selected member's hard
  // bits, member 0's on a failed shot (the rows the logical output projects).
  // `winner_posteriors` false (a repair pipeline that exports no posterior):
  // `posterior` receives failed shots' aggregates only, and a shot with a
  // winner leaves its row unspecified.
  void decode_device(const uint8_t *, uint8_t *correction, T *posterior,
                     uint8_t *converged, int *iterations, int *selected,
                     size_t shots, void *stream,
                     const int *logical_ptr = nullptr,
                     const int *logical_ind = nullptr, int logical_count = 0,
                     T *further = nullptr, uint8_t *physical_witness = nullptr,
                     bool winner_posteriors = true);
  // llr_history = round_minimum (the pipeline's option): failure members 0 and 1
  // keep round-minimum planes and a failed shot's first-two row reads them
  // (decoders/core/llr_history.hpp), an integer store's in its own codes; one
  // member hands its direct owner's plane. Refused, by name, where the CPU twin
  // refuses (a combined row above two members). Called at construction, before
  // any decode.
  void prepare_history();
  int bit_count() const noexcept;
  int check_count() const noexcept;
  size_t member_count() const noexcept;
  // The dispatch authority for this exact prepared chunk shape. Capacity is
  // not achieved occupancy, and configured round launches are not executed BP work.
  GpuEnsembleExecutionInfo execution_info(size_t shots) const noexcept;
  // The path capacity record (decoders/core/path_capacity.hpp), in device tasks: a member is a path. `shots` 0 is
  // the configuration record: one shot's member tasks against the member tasks a one-shot launch holds at once (the
  // multiprocessors over a member's cluster blocks; else a member a multiprocessor, or the resident member CTAs
  // where those are more). A positive `shots` is a call's record for its largest launch: its member tasks against
  // the member tasks its route runs at once (the resident member CTAs, the refill groups or the shot slots; a
  // launch on clusters and the one-member direct owner hold every task). The member count is never lowered to fit.
  PathCapacity path_capacity(size_t shots = 0) const noexcept;
  // The construction-time workspace plan: the budget, the largest launch whose
  // whole-cohort member state fits it, the largest refill launch (0 where
  // refill is unreachable), the resident refill slots, one shot's
  // whole-cohort state bytes, the member-loop CTAs the device holds at
  // once at the members' batch width (0 below two members), and
  // one shot's host I/O rows: a chunk of them comes out of the budget first.
  struct WorkspacePlan {
    size_t budget_bytes = 0, whole_shots = 0, refill_shots = 0, refill_slots = 0,
           shot_state_bytes = 0, member_slots = 0, shot_io_bytes = 0;
  };
  WorkspacePlan workspace_plan() const noexcept;
  // An automatic chunk (Pipeline): re-plans at the largest power of two in
  // [chunk_shots, limit] whose launch the whole cohort holds within the budget
  // (chunk_shots where none does), which becomes chunk_shots, and returns it; one
  // member has no cohort plan (chunk_shots).
  size_t plan_whole_cohort(size_t limit);
  std::vector<std::string> effective_order_fingerprints() const;
  size_t device_workspace_bytes() const noexcept;
  // Immutable scoring payload, separate from mutable decode workspace.
  size_t device_score_table_bytes() const noexcept;
  const int *device_error() const noexcept;
  // Borrowed [shot][WorkFieldCount], null when collection is disabled. Valid
  // after stream completion; overwritten in full by each decode/replay.
  const gpu::WorkCount* device_work_counters() const noexcept;
  const std::vector<T> &batch_posteriors() const noexcept;
  const std::vector<uint8_t> &batch_converged() const noexcept;
  const std::vector<int> &batch_iterations() const noexcept;
  const std::vector<int> &batch_selected_members() const noexcept;
  // Witness seam: retain the per-candidate score payload of each decode for
  // `shots` shots (the int64 score under Integer, the double's own bit
  // pattern under Double). Never enabled by a decoding call; a decoder that
  // was not asked for it launches with a null pointer and stores nothing.
  void capture_candidate_scores(size_t shots);
  const std::vector<long long> &candidate_scores() const noexcept;

private:
  GpuEnsembleExecutionInfo route_info(size_t shots, bool slots) const noexcept;
  void prepare_device(size_t);
  void append_workspace(gpu::BufferPlan&, size_t);
  void set_before_growth(void (*)(void*) noexcept, void*) noexcept;
  // failure_aggregate = Both above two members: decode_device's `further`
  // rows (the SECS, the final first-two and the all-member row beside the
  // first-two posterior) are published too, and the pipeline picks among its
  // four stacked solves per repaired shot: `rows` holds the first-two solves in
  // [0, shots), then the SECS, the final first-two and the all-member ones, a
  // block of `shots` rows each, `active` a mark per row (solved: it differed
  // from every earlier row; a shot whose first mark is 0 is not repaired). The
  // first-two one goes to `out`, replaced by a later one that was solved,
  // satisfies and either the kept one does not or it costs strictly less under
  // this cohort's score rule; a tie keeps the earlier row. `adjacent`: the
  // gathered queue's quadruples, rows 4 shot + k, the kept one written over the
  // others in place.
  bool has_further_failure_rows() const noexcept;
  void pick_cheaper_device(uint8_t *out, uint8_t *out_ok, const uint8_t *rows,
                           const uint8_t *rows_ok, uint8_t *active, size_t shots,
                           void *stream, bool adjacent = false) const;
  template <class> friend class gpu::Pipeline;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace ldpc
