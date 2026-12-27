// gpu/ensemble_decoder.cu
//
// The host side of the CUDA serial ensemble: validation, the plan made at
// construction (member layout, block widths and clusters, the workspace budget,
// and the executor for each number of shots) and the launches. The kernels,
// with their layout and synchronisation, are described in
// kernels/ensemble_device.inc.
//
// Member paths meet only in the decision after complete rounds and in the final
// selection. No blocks spin on each other.

#include "../../bp/gpu/kernels/bp_device.cuh"
#include "../../core/gpu/runtime.hpp"
#include "../../../runtime/memory_budget.hpp"
#include "../../core/gpu/buffer_plan.hpp"
#include "../../core/gpu/capabilities.hpp"
#include "../../core/gpu/logical_projection.cuh"
#include "../../core/llr_history.hpp"
#include "ensemble_decoder.hpp"
#include "kernels/cutoff.cuh"
#include "../serial_ensemble_capabilities.hpp"
#include "../serial_ensemble_core_validation.hpp"
#include <algorithm>
#include <bit>
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cmath>
#include <limits>
#include <type_traits>
namespace ldpc {
#ifdef LDPC_SECTOR_TEST_PROBES
// Test builds only: a positive value replaces the priced CTAs a multiprocessor
// of the uncapped f32 vertical-window SECS twin, so a test can reach the
// register cap's cliff on a device whose uncapped twin already holds two.
int secs_uncapped_resident_probe = 0;
#endif
namespace {
// Per-edge sign bytes exist only where a member can write them: a thread-route
// horizontal row (impossible at every width above 8 edges a check,
// bp_horizontal_warp_rows).
__host__ __device__ constexpr bool ensemble_edge_signs(long long e, long long m) {
  return e <= 8LL * m;
}

template <class T>
__device__ gpu::BpDeviceState<T>
member_state(T *values, uint8_t *bytes, std::int16_t *quantized,
             std::int8_t *quantized_i8, size_t index, int n, int e, int m,
             bp::RowSummary<T> *rows,
             bp::RowSummary<std::int16_t> *quantized_rows,
             std::int8_t *vertical_i8, bp::RowSummary<std::int8_t> *rows_i8) {
  const bool integer=quantized||quantized_i8;
  // Decide the stride before clearing a horizontal member's row cache:
  // mixed cohorts share the vertical layout; horizontal-only keeps no b2c/temp.
  const bool full_float = rows != nullptr;
  const bool full_i16 = quantized_rows != nullptr;
  const bool signs = ensemble_edge_signs(e, m);
  T *v = values?values + index * (size_t(n) + (integer?0:(full_float?3:1)*size_t(e))):nullptr;
  uint8_t *b = bytes?bytes + index * (size_t(n) + (signs ? size_t(e) : 0)):nullptr;
  auto *q =
      quantized ? quantized + index * (size_t(n) + (full_i16 ? 3 : 1) * size_t(e)) : nullptr;
  auto *q8 =
      quantized_i8 ? quantized_i8 + index * (size_t(n) + size_t(e)) : nullptr;
  return {v,
          v&&!integer&&full_float?v + n:nullptr,
          v&&!integer?v + n + (full_float?e:0):nullptr,
          v&&!integer&&full_float?v + n + 2 * e:nullptr,
          nullptr,
          nullptr,
          nullptr,
          b&&signs?b + n:nullptr,
          nullptr,
          b,
          q,
          q && full_i16 ? q + n : nullptr,
          q ? q + n + (full_i16 ? e : 0) : nullptr,
          q && full_i16 ? q + n + 2 * e : nullptr,
          q8,
          q8 ? q8 + n : nullptr,
          rows ? rows + index * m : nullptr,
          quantized_rows ? quantized_rows + index * m : nullptr,
          vertical_i8 ? vertical_i8 + index * (2 * size_t(e)) : nullptr,
          vertical_i8 ? vertical_i8 + index * (2 * size_t(e)) + e : nullptr,
          rows_i8 ? rows_i8 + index * m : nullptr};
}
// Publish only the requested representation; member hard state remains owned
// by BP for syndrome proof and fixed-order candidate selection.
__device__ void publish_hard(const uint8_t *hard, uint8_t *output, int n,
                             const int *logical_ptr, const int *logical_ind,
                             int logical_count) {
  if (logical_ptr) {
    gpu::project_hard_logicals(hard, output, logical_ptr, logical_ind, logical_count);
    return;
  }
  // Eight strides a thread, every load before any store: a row wider than the block
  // otherwise pays the L2 round trip once a stride.
  constexpr int run = 8;
  const int stride = int(blockDim.x);
  for (int b = threadIdx.x; b < n; b += run * stride) {
    uint8_t held[run];
    #pragma unroll
    for (int i = 0; i < run; ++i) if (b + i * stride < n) held[i] = hard[b + i * stride];
    #pragma unroll
    for (int i = 0; i < run; ++i) if (b + i * stride < n) output[b + i * stride] = held[i];
  }
}
// Values a lane holds when a warp selects over the whole cohort.
constexpr int kMemberSlots = int(gpu::kEnsembleMemberCap / 32);
static_assert(gpu::kEnsembleMemberCap % 32 == 0);
#include "kernels/ensemble_device.inc"
// The joined finaliser keeps a warp a member up to 32 members.
constexpr size_t kSharedBlockMembers = 32;
// The CUDA voice for the backend-neutral configuration rules: the cohort cap
// of the parallel member loop (a member is an independent CTA; the joined
// finaliser strides up to kMemberCap members), and the std::invalid_argument
// this surface's callers catch (Python ValueError).
struct EnsembleVoice {
  static constexpr size_t kMemberCap = gpu::kEnsembleMemberCap;
  [[noreturn]] static void refuse(const std::string &message) {
    throw std::invalid_argument(message);
  }
};
// convergence_check on this backend: RoundBoundary everywhere, EveryLayer on
// the parallel member loop for two or more floating horizontal members (the
// rounds whose waves this fragment runs itself).
void validate_convergence_check(const std::vector<SerialEnsembleMember>& members,
                                const GpuOptions& g, SerialEnsembleConvergenceCheck check) {
  if (check == SerialEnsembleConvergenceCheck::RoundBoundary) return;
  if (check != SerialEnsembleConvergenceCheck::EveryLayer)
    throw std::invalid_argument("unsupported CUDA convergence_check");
  const bool floating = g.message_bits == 0;
  const bool horizontal = std::all_of(members.begin(), members.end(), [](const auto& member) {
    return member.axis == SerialEnsembleAxis::HorizontalChecks;
  });
  if (!floating || !horizontal ||
      !gpu::capability::configured_member_width_supported(unsigned(members.size()), g.cooperative_threads))
    throw std::invalid_argument("CUDA convergence_check=EveryLayer runs on the parallel member loop: "
                                "two or more floating horizontal members, cooperative_threads=128 or 256");
}
// member_threads, the members' width seam: 0, or a power of two in [32, 256]
// pinning a cohort whose width the rule resolves (two or more members,
// RoundBoundary). EveryLayer members keep cooperative_threads.
void validate_member_threads(size_t members, const GpuOptions& g, SerialEnsembleConvergenceCheck check) {
  if (!g.member_threads) return;
  if (g.member_threads < 32 || g.member_threads > 256 || !std::has_single_bit(unsigned(g.member_threads)))
    throw std::invalid_argument("CUDA member_threads must be 0 or a power of two in [32, 256]");
  if (members < 2 || check != SerialEnsembleConvergenceCheck::RoundBoundary)
    throw std::invalid_argument("CUDA member_threads pins the members of a cohort of two or more under "
                                "convergence_check=RoundBoundary; EveryLayer members run at cooperative_threads");
}

// member_cutoff: CompleteRound or Arrival, on every route and member count
// (one member runs the direct owner and ignores it).
void validate_member_cutoff(GpuMemberCutoff cutoff) {
  if (cutoff != GpuMemberCutoff::CompleteRound && cutoff != GpuMemberCutoff::Arrival)
    throw std::invalid_argument("unsupported CUDA member_cutoff");
}

} // namespace
void gpu::validate_ensemble_policies(const std::vector<SerialEnsembleMember>& members,
                                     const GpuOptions& g, int k, SerialEnsembleConvergenceCheck check,
                                     SerialEnsembleFailureAggregate failure_aggregate,
                                     GpuMemberCutoff cutoff) {
  validate_convergence_check(members, g, check);
  validate_member_threads(members.size(), g, check);
  ensemble_core::validate_failure_aggregate<EnsembleVoice>(failure_aggregate);
  validate_member_cutoff(cutoff);
}
template <class T>
void gpu::validate_ensemble_configuration(
    const std::vector<SerialEnsembleMember>& members,
    const BpOptions<T>& bp, int k,
    const GpuOptions& g,
    SerialEnsembleScoreArithmetic score_arithmetic,
    std::span<const T> normalizations, std::span<const T> offsets) {
  if (g.bp_staging != GpuBpStaging::Auto)
    throw std::invalid_argument("bp_staging is a direct BP execution control");
  // The backend-neutral cohort and score-arithmetic rules, in this surface's
  // own order.
  ensemble_core::validate_cohort<EnsembleVoice>(bp, members, k);
  const auto check_count = [&](size_t count, const char* name) {
    if (count && count != members.size())
      throw std::invalid_argument(std::string(name) + " must have ensemble_size entries");
  };
  check_count(normalizations.size(), "member_min_sum_normalizations");
  check_count(offsets.size(), "member_min_sum_offsets");
  ensemble_core::validate_score_arithmetic<EnsembleVoice>(score_arithmetic);
  if (g.chunk_shots == 0)
    throw std::invalid_argument("CUDA chunk_shots must be positive");
  // member_refill_slots, the refill seam: a cohort of two or more members.
  if (g.member_refill_slots && members.size() < 2)
    throw std::invalid_argument("CUDA member_refill_slots caps the member refill of a cohort of two "
                                "or more members");
  if (g.message_bits != 0 && g.message_bits != 16 && g.message_bits != 8)
    throw std::invalid_argument(
        "CUDA ensembles support floating, i16 or i8 messages");
  if (std::is_same_v<T, double> && g.message_bits)
    throw std::invalid_argument(gpu::capability::kF64IntegerRefusal);
  // Options no ensemble runs, refused as the CPU ensemble refuses them: the
  // int8 store alone freezes its posterior, and a min-sum cohort has no
  // product-sum update for its transforms or approximate transcendentals.
  if (g.message_bits != 8 && !g.sticky_posterior)
    throw std::invalid_argument(ensemble_detail::kStickyDisableReason);
  if (bp.product_sum_offset != T(0) || bp.product_sum_normalization != T(1) ||
      bp.product_sum_clamp != T(0) || g.allow_approximate_math)
    throw std::invalid_argument("an ensemble takes min-sum only: product_sum_offset, "
                                "product_sum_normalization, product_sum_clamp and allow_approximate_math "
                                "configure a product-sum update it never runs");
  const int bits = g.message_bits;
  // The CPU int8 store runs no message clamp and refuses one; so does this cohort.
  if (bits == 8 && bp.min_sum_clamp != T(0))
    throw std::invalid_argument("int8 message precision runs no min_sum_clamp; leave it at 0");
  // An omitted int8 fraction resolves per axis and cohort size, so a count
  // sized against one names it, as on the CPU ensemble classes.
  if (bits == 8 && g.fractional_bits == ensemble_simd::kFractionalBitsFromContext && g.integer_counts_named())
    throw std::invalid_argument("CUDA int8 ensemble integer_bits and posterior_integer_bits need an explicit "
                                "fractional_bits: the omitted fraction is per axis and cohort size");
  for (size_t member = 0; member < members.size(); ++member) {
    const int fraction = gpu::resolved_member_fraction(g, members[member], members.size());
    const T alpha = normalizations.empty() ? bp.min_sum_normalization : normalizations[member];
    const T offset = offsets.empty() ? bp.min_sum_offset : offsets[member];
    if (!std::isfinite(alpha) || alpha <= T(0))
      throw std::invalid_argument("member min_sum_normalization must be finite and positive");
    if (alpha > T(1))
      throw std::invalid_argument(normalizations.empty() ? "min_sum_normalization must not exceed 1"
                                                         : "member min_sum_normalization must not exceed 1");
    if (!offsets.empty() && !(std::isfinite(offset) && offset >= T(0)))
      throw std::invalid_argument("member min_sum_offset must be finite and non-negative");
    if (bits) {
      if (fraction < gpu::capability::minimum_fraction(bits) ||
          fraction > gpu::capability::maximum_fraction(bits))
        throw std::invalid_argument("member fractional_bits must be in [0,6] for i8 or [0,14] for i16");
      ensemble_simd::validate_integer_bits(bits, fraction, g.integer_bits, g.posterior_integer_bits);
      (void)ensemble_simd::fixed_point_normalization_q15(alpha);
      (void)ensemble_simd::fixed_point_quantize_offset(offset, fraction);
      (void)ensemble_simd::fixed_point_quantize_clamp(bp.min_sum_clamp, fraction);
    }
  }
  // A named count reaches integer members only; a floating cohort refuses it.
  if (!bits || members.empty())
    ensemble_simd::validate_integer_bits(0, 0, g.integer_bits, g.posterior_integer_bits);
}

template <class T> struct SerialScheduleEnsembleGpu<T>::Impl {
  GpuOptions gpu_options;
  int n, m, e, limit;
  // max_iterations B: the shot horizon.
  int budget;
  // The members whose posteriors a failed shot's rows read
  // (failure_posterior_member_count: members 0 and 1 above two members, every
  // member where the further rows run), and whether a failed shot also
  // publishes the further rows (a resolved Both above two members): the SECS
  // row, the final first-two row and the all-member row. `secs`: the member
  // rounds add the members'
  // int32 SECS sums (`secs_sums`, a launch's shots x n, zeroed by the bound
  // reset); the SECS row is the first further row, or under Combined the
  // published row itself.
  int failure_members;
  bool multiple_rows, secs;
  gpu::Buffer<int> secs_sums;
  // llr_history = round_minimum (prepare_history): failure members 0 and 1's
  // round-minimum planes, a launch's shots x 2 x n (member_loop_body), read by a
  // failed shot's join; one member's are its direct owner's, shots x n.
  // An integer store's planes hold its own codes (code_history): its launches take
  // the CodeHistory instances, and each failure member's exit dequantises its plane
  // into the row the join reads, so the join is handed no plane.
  bool round_history = false, code_history = false;
  gpu::Buffer<T> history_planes;
  SerialEnsembleScoreArithmetic score_arithmetic;
  // convergence_check = EveryLayer: the member loop tests after every wave;
  // its check-parity words take this many bytes of a member block's dynamic
  // shared memory.
  bool every_layer;
  size_t every_layer_bytes;
  // member_cutoff = Arrival above one member: each launch's per-shot arrival
  // counters, reserved only then and zeroed per launch.
  bool arrival;
  // correction_limit == member_count above one member, under either cutoff,
  // RoundBoundary: the member loop, its clusters and member refill launch the
  // all-member entries; the shot slots and words keep the cutoff's entries.
  bool all_members;
  gpu::Buffer<int> arrival_counts;
  std::vector<BpDecoderGpu<T>> owners;
  gpu::Stream stream;
  gpu::Buffer<gpu::BpDevicePlan<T>> plans;
  gpu::Buffer<int> axes, errors, iterations, selected, path_rounds;
  gpu::Buffer<gpu::WorkCount> work_counters;
  // Each shot's atomic round bound, and above one candidate each path's first
  // convergence round.
  gpu::Buffer<int> shot_stopped, first_convergence_rounds;
  gpu::Buffer<uint8_t> path_done;
  gpu::Buffer<double> scores;
  // [delta[0..n), base] under score_arithmetic == Integer; empty otherwise,
  // and a null pointer selects the Double rule in the
  // kernel. `captured_scores` is the test-only readback of the per-candidate
  // score payload; production launches pass nullptr and allocate nothing.
  gpu::Buffer<long long> fixed_scores;
  gpu::Buffer<long long> captured_scores;
  std::vector<long long> host_captured_scores;
  bool capture_scores = false;
  gpu::Buffer<T> values, posterior;
  gpu::Buffer<std::int16_t> quantized;
  gpu::Buffer<std::int8_t> quantized_i8, vertical_i8;
  gpu::Buffer<bp::RowSummary<std::int8_t>> rows_i8;
  gpu::Buffer<bp::RowSummary<T>> row_summaries;
  gpu::Buffer<bp::RowSummary<std::int16_t>> quantized_row_summaries;
  bool has_vertical = false;
  bool has_horizontal = false;
  // A homogeneous integer cohort with a vertical member launches the instances
  // compiled with the integer rounds' register window (IntegerWindow); every
  // other cohort launches instances without it, at their own register counts.
  bool integer_vertical = false;
  // Integer messages run on the float32 lane only (capability::kF64IntegerRefusal):
  // a float64 owner compiles none of the integer-only member instances.
  static constexpr bool integer_lanes = std::is_same_v<T, float>;
  bool direct_bypass = false;
  size_t direct_capacity_shots = 0;
  size_t member_refill_capacity = 0;
  gpu::Buffer<unsigned long long> member_refill_cursor;
  // The shot slots (member_slot_kernel): an all-vertical cohort of one integer
  // format, unstaged, every column in the register window and rows
  // above the rescan queue's gate, without member_refill_slots,
  // runs a launch of at least slot_tasks x slot_q x slot_groups member tasks as slot_q
  // shots of one member a CTA: slot_q = 4 where four times the members' widest
  // wave fits 128 lanes, else 2, on slot_threads = clamp(bit_ceil(slot_q x
  // widest), 32, 256) lanes and slot_groups = M x floor(o x S / M) CTAs (o:
  // the entry's CTAs a multiprocessor at its slot_shared bytes, i.e. slot_q x the
  // members' queue rows of tags, then slot_q row-summary sets; S: the
  // multiprocessors). Each
  // CTA holds slot_q x slot_unit() bytes of `slot_pool`; each member a cursor
  // of `member_refill_cursor`. 0 groups where o x S < M or the workspace budget
  // does not hold the routes' per-path state up to slot_state_paths() plus the
  // pool, the cursors and the terminal rows and path metadata of the largest
  // launch. Any other launch keeps its route.
  // slot_words: the shot words form, a homogeneous horizontal int8 or int16
  // cohort (member_word_kernel, four shots a CTA), sized below. slot_tasks is
  // the least member tasks a shot slot of a launch that packs: a CTA whose
  // cursor has run out keeps the whole width for the shots it still holds, so
  // the int16 words, whose gain a task is smaller, take 16 in place of 2.
  int slot_q = 0, slot_threads = 0, slot_queue = 0, slot_tasks = 2;
  size_t slot_groups = 0, slot_shared = 0;
  bool slot_words = false;
  gpu::Buffer<uint8_t> slot_pool;
  size_t slot_unit() const noexcept {
    const size_t pad = slot_words && gpu_options.message_bits == 16 ? size_t(n) & 1 : 0;  // member_slot_body's hard_n
    return (size_t(n) + size_t(e)) * size_t(gpu_options.message_bits / 8) + size_t(n) + pad;
  }
  bool slot_launch(size_t launch) const noexcept {
    return slot_groups && launch * owners.size() >= size_t(slot_tasks) * size_t(slot_q) * slot_groups;
  }
  // The routes' per-path state an admitted cohort keeps: the paths of its
  // largest launch below the slots' floor (small calls, short last launches).
  // A packed launch touches only the pool, the terminal rows and the metadata.
  size_t slot_state_paths() const noexcept {
    const size_t M = owners.size();
    return std::max(M, M * ((size_t(slot_tasks) * size_t(slot_q) * slot_groups - 1) / M));
  }
  // The workspace plan, decided at construction for this cohort, its
  // formats and axes and the configured chunk (an automatic chunk's owner
  // re-plans it at its limit, plan_whole_cohort). The budget is a
  // share of the device memory free at construction (the rest is the pipeline's
  // repair workspace and other tenants'); a host chunk's I/O rows come out of it
  // first, and `whole_shots` is the largest launch whose whole-cohort member
  // state fits the rest (`state_budget`). A cohort the member loop can
  // refill (two or more members of one storage format) runs a larger call as
  // member refill: `member_refill_capacity` resident slots cycling through the
  // tasks, `refill_shots` shots a launch so their exported terminal rows fit
  // too. Any other cohort runs it as launches of `whole_shots` on its own
  // route. Shots are independent, so a sequence of launches over one
  // workspace publishes exactly what one launch would. The capacity rule: an
  // all-vertical floating cohort's launch of more member tasks than the device
  // holds at once runs as member refill (vertical_refill); any other launch
  // leaves the hardware to cycle a CTA a task; up to the L2 cap: a cohort of
  // one storage format that member refill can run takes it for a call of
  // min(2kS, R + 1) member tasks or more, on at most k x S groups
  // (`l2_groups`; 0 where k = o),
  // with S the multiprocessors, o the refill entry's CTAs a multiprocessor, R
  // its resident slots and k = clamp(floor(f x L2 / (S x round_bytes())), 1, o),
  // so the groups' task state stays near f L2s; above R where 2kS exceeds it, no
  // call below the edge needs more member slots than a refill call holds. The
  // refill half of the plan is prepared for it with the same formulas.
  size_t workspace_budget = 0, state_budget = 0, whole_shots = 0, refill_shots = 0, l2_groups = 0;
  bool planned_refill = false;
  // Whether member refill was left unprepared at construction (prepare_history
  // records it): a later plan then keeps whole launches, never planned refill.
  bool refill_absent = false;
  int multiprocessors = 0;
  // The shot slots' groups before the plan admits them (slot_groups).
  size_t slot_groups_max = 0;
  // The plan for launches of up to `chunk` shots: its first half, then, once the
  // kernels are prepared (`refill`), the refill half and the shot slots' admission.
  void plan_workspace(size_t chunk, bool refill = true) {
    const size_t M = owners.size();
    const size_t io = gpu::checked_product(chunk, shot_io_bytes());
    state_budget = workspace_budget > io ? workspace_budget - io : 0;
    whole_shots = std::min(chunk, state_budget / (state_bytes(M) + secs_bytes() + history_bytes()));
    planned_refill = M >= 2 && whole_shots < chunk && !refill_absent;
    if (!refill) return;
    // The refill half: the resident slots' state, then as many shots a
    // launch as the remaining budget holds exported terminal rows for.
    refill_shots = 0;
    if (refill_prepared()) {
      const size_t slots = state_bytes(std::max(M, member_refill_capacity));
      const size_t terminal = gpu::checked_product(gpu::checked_product(M, size_t(n)), sizeof(T) + 1) + secs_bytes() +
                              history_bytes();
      // A zero-column cohort exports no terminal rows: the chunk caps it.
      refill_shots = slots < state_budget ? (terminal ? std::min(chunk, (state_budget - slots) / terminal) : chunk) : 0;
    }
    if (!whole_shots && !refill_shots)
      throw std::invalid_argument(
          "CUDA ensemble workspace: one shot of this cohort needs " +
          std::to_string(state_bytes(M) + secs_bytes() + history_bytes()) + " bytes of member state, above the " +
          std::to_string(state_budget) + "-byte budget (its share of the device memory, less a chunk's I/O rows)");
    slot_groups = slot_groups_max;
    if (slot_groups) {
      const size_t launch = std::max(whole_launch_cap(), refill_launch_cap());
      // A cohort whose largest launch is below the floor never packs: it reserves nothing for the slots.
      if (gpu::checked_product(launch, M) < size_t(slot_tasks) * size_t(slot_q) * slot_groups) slot_groups = 0;
      const size_t paths = std::min(slot_groups ? slot_state_paths() : M, std::max(gpu::checked_product(M,
          whole_launch_cap()), refill_prepared() ? std::max(M, member_refill_capacity) : size_t(0)));
      const size_t need = state_bytes(paths) + gpu::checked_product(gpu::checked_product(launch, M),
          2 * sizeof(int) + 1) + 8 * M + gpu::checked_product(
          gpu::checked_product(slot_groups, size_t(slot_q)), slot_unit()) + gpu::checked_product(
          gpu::checked_product(gpu::checked_product(launch, M), size_t(n)), sizeof(T) + 1) +
          gpu::checked_product(launch, secs_bytes() + history_bytes());
      if (need > state_budget) slot_groups = 0;
      if (slot_groups) member_refill_cursor.reserve(M);
    }
  }
  // A spread launch's failure records (shot, failure member): the rows and
  // denominators of a launch of fewer shots than the multiprocessors, reserved
  // with the member-grid metadata.
  gpu::Buffer<FailedRow<T>> failed_rows;
  gpu::Buffer<T> terminal_posterior;
  gpu::Buffer<uint8_t> terminal_hard;
  gpu::Buffer<uint8_t> bytes, input, output, converged;
  std::vector<T> host_posterior;
  std::vector<uint8_t> host_converged, decoding;
  std::vector<int> host_iterations, host_selected;
  Impl(const PCM &pcm, const std::vector<T> &llrs,
       const std::vector<SerialEnsembleMember> &members, const BpOptions<T> &bp,
       int k,
       GpuOptions g, SerialEnsembleScoreArithmetic arithmetic,
       std::span<const T> normalizations, std::span<const T> offsets,
       SerialEnsembleConvergenceCheck check,
       size_t workspace_budget_bytes,
       SerialEnsembleFailureAggregate failure_aggregate, GpuMemberCutoff cutoff, bool automatic_chunk)
      : gpu_options(g), n(pcm.bit_count), m(pcm.check_count), e(pcm.edge_count),
        limit(k), budget(bp.max_iterations),
        failure_members(int(ensemble_detail::failure_posterior_member_count(members.size(), failure_aggregate))),
        multiple_rows(ensemble_detail::has_further_failure_rows(members.size(), failure_aggregate)),
        secs(ensemble_detail::secs_row(members.size(), failure_aggregate)),
        score_arithmetic(arithmetic),
        every_layer(check == SerialEnsembleConvergenceCheck::EveryLayer),
        every_layer_bytes(every_layer ? (size_t(pcm.check_count) + 31) / 32 * sizeof(unsigned) : 0),
        arrival(cutoff == GpuMemberCutoff::Arrival && members.size() > 1),
        all_members(members.size() > 1 && size_t(k) == members.size() &&
                    check == SerialEnsembleConvergenceCheck::RoundBoundary) {
    // Every member stores the cohort's format; an omitted fraction resolves at
    // each member's axis, so a mixed-axis integer cohort's members can differ.
    std::vector<int> fractions(members.size()), integers(members.size());
    std::vector<T> scales(members.size());
    for (size_t member = 0; member < members.size(); ++member) {
      const int fraction = gpu::resolved_member_fraction(g, members[member], members.size());
      scales[member] = normalizations.empty() ? bp.min_sum_normalization : normalizations[member];
      fractions[member] = g.message_bits ? fraction : 0;
      integers[member] = gpu::resolved_member_integer_bits(g, fraction);
    }
    // The cohort-wide fraction is member 0's.
    g.fractional_bits = fractions.front();
    gpu_options = g;
    std::vector<gpu::BpDevicePlan<T>> p;
    std::vector<int> a;
    // Order validation belongs to the native owner: do not rescan every
    // permutation in the pipeline's scalar preflight.
    ensemble_core::validate_members<EnsembleVoice>(members, pcm);
    // M1 follows the maintained direct-member contract in every format: no
    // failure normalisation.
    direct_bypass = members.size() == 1;
    owners.reserve(members.size());
    for (size_t index = 0; index < members.size(); ++index) {
      const auto& member = members[index];
      has_vertical |= member.axis == SerialEnsembleAxis::VerticalBits;
      has_horizontal |= member.axis == SerialEnsembleAxis::HorizontalChecks;
      auto options = bp;
      options.min_sum_normalization = scales[index];
      if (!offsets.empty())
        options.min_sum_offset = offsets[index];
      options.layered = false;
      options.layers.reset();
      options.schedule = member.axis == SerialEnsembleAxis::HorizontalChecks
                             ? BpSchedule::SerialHorizontalCheckwise
                             : BpSchedule::SerialVerticalBitwise;
      auto local = g;
      local.fractional_bits = fractions[index];
      // A floating member's owner takes no integer count (it would refuse one).
      local.integer_bits = g.message_bits ? integers[index] : ensemble_simd::kIntegerBitsFillWidth;
      if (!g.message_bits)
        local.posterior_integer_bits = ensemble_simd::kPosteriorBitsFromMessages;
      if (!direct_bypass)
        local.cooperative_threads = 32;
      if (owners.empty())
        owners.emplace_back(pcm, llrs, options, local, member.order);
      else {
        // Reuse a matching fraction's immutable codes; a new one still shares
        // member zero's graph/native priors and prepares its own codes once.
        size_t source = 0;
        for (size_t previous = 0; previous < index; ++previous)
          if (fractions[previous] == fractions[index] && integers[previous] == integers[index]) {
            source = previous;
            break;
          }
        owners.push_back(owners[source].shared_member(options, member.order, local));
      }
      p.push_back(owners.back().device_plan());
      a.push_back(member.axis == SerialEnsembleAxis::HorizontalChecks ? 0 : 1);
    }
    integer_vertical = g.message_bits != 0 && has_vertical;
    errors.reserve(1);
    if (direct_bypass) {
      stream.synchronize();
      return;
    }
    plans.upload(p.data(), p.size(), stream);
    axes.upload(a.data(), a.size(), stream);
    gpu::check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                                      g.device_id), "CUDA ensemble multiprocessor count");
    // The workspace plan's first half (see `whole_shots`); the refill half
    // needs the member loop's occupancy and follows kernel preparation.
    if (workspace_budget_bytes) workspace_budget = workspace_budget_bytes;
    else {
      size_t free_bytes = 0, total_bytes = 0;
      gpu::check(cudaMemGetInfo(&free_bytes, &total_bytes), "CUDA ensemble free memory");
      workspace_budget = free_bytes / kWorkspaceShare;
    }
    plan_workspace(g.chunk_shots, false);
    // An automatic chunk halves until one shot of the whole cohort fits
    // beside its I/O rows; a named one refuses below (plan_workspace).
    while (automatic_chunk && !whole_shots && g.chunk_shots > 1) {
      gpu_options.chunk_shots = g.chunk_shots /= 2;
      plan_workspace(g.chunk_shots, false);
    }
    // The vertical members' rescan queue: their widest wave's rows, and the row
    // summaries a staged floating member keeps beside it (member_shared_layout).
    for (size_t member = 0; member < owners.size(); ++member)
      if (a[member]) {
        queue_rows = std::max(queue_rows, owners[member].queue_rows());
        if (!g.message_bits) staged_summary_bytes = size_t(m) * sizeof(bp::RowSummary<T>);
      }
    gpu::check(cudaDeviceGetAttribute(&shared_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, g.device_id),
               "CUDA member shared-memory limit");
    // The member widths. An EveryLayer cohort's members
    // keep the configured block (validated 128 or 256). Any other cohort starts
    // a launch's member loop and refill at the wave width: with a vertical member twice the vertical
    // members' widest wave (columns) rounded up to a power of two in [32, 128];
    // on all-horizontal warp-routed rows (e > 8m) the narrowest block that takes
    // an average wave's rows a warp a row, 32m / L rounded up to a power of two
    // in [32, 256] (L the most waves an order has); on thread-routed rows 128
    // (or the member_threads seam) capped (prepare_kernels) at the widest block
    // both entries hold. The residency clause (`widths`) widens it per launch;
    // the one-shot width follows the member loop's preparation below.
    fixed_width = every_layer;
    batch_threads = g.cooperative_threads;
    if (!fixed_width) {
      int wave = 0, waves = 1;
      for (size_t member = 0; member < owners.size(); ++member)
        if (a[member]) wave = std::max(wave, owners[member].widest_wave());
        else waves = std::max(waves, owners[member].device_plan().waves);
      batch_threads = g.member_threads ? g.member_threads
          : has_vertical ? std::clamp(int(std::bit_ceil(unsigned(2 * wave))), 32, 128)
          : ensemble_edge_signs(e, m) ? 128
          : std::clamp(int(std::bit_ceil(unsigned((32 * m + waves - 1) / waves))), 32, 256);
    }
    const auto widest = [](auto kernel) {
      cudaFuncAttributes attributes{};
      gpu::check(cudaFuncGetAttributes(&attributes, kernel), "CUDA member block attributes");
      return gpu::widest_block(attributes);
    };
    std::vector<double> cost(size_t(n) * 2);
    for (int b = 0; b < n; ++b) {
      const auto costs = serial_ensemble_softplus_costs(llrs[b]);
      cost[n + b] = costs.hard1;
      cost[b] = costs.hard0;
    }
    if (score_arithmetic == SerialEnsembleScoreArithmetic::Integer) {
      // The same builder the CPU owner calls, on the same doubles, so the two
      // backends hold identical integers and the same scale.
      const auto fixed = build_serial_ensemble_score_fixed_point(
          cost.data(), cost.data() + n, n);
      std::vector<long long> packed(fixed.delta);
      packed.push_back(fixed.base);
      fixed_scores.upload(packed.data(), packed.size(), stream);
      stream.synchronize();  // the table is local and the upload asynchronous
    } else {
      // The score policy is immutable. Integer kernels consume only the
      // fixed table; its host builder still needs the exact double costs.
      scores.upload(cost.data(), cost.size(), stream);
    }
    // The native f32 vertical window's admission: two or more native-f32
    // min-sum members, vertical ones and, at one candidate, horizontal ones
    // too (HWindow), RoundBoundary.
    // The prepared graph ignores stale public CSC and already owns its maximum
    // physical column degree. Long columns keep the generic entry.
    const bool window_cohort = std::is_same_v<T, float> && members.size() >= 2 &&
        has_vertical && (!has_horizontal || limit == 1) && g.message_bits == 0 && bp.check_update == BpCheckUpdate::MinSum &&
        check == SerialEnsembleConvergenceCheck::RoundBoundary &&
        owners.front().max_column_degree() <= gpu::kBpColumnWindow;
    auto prepare_kernels = [&]() {
      int optin_bytes=0;
      gpu::check(cudaDeviceGetAttribute(&optin_bytes,cudaDevAttrMaxSharedMemoryPerBlockOptin,g.device_id),"CUDA shared-memory limit");
      if (every_layer) {
        // A bit a check in each member block: above the entry's default
        // dynamic ceiling (48 KiB less its static storage) a launch needs the
        // opt-in, set to the device's full bound as the staging rule below
        // sets it; above that bound the mode cannot run.
        // The Secs twins of these shapes (secs_twin_shape) take the same opt-in.
        std::vector<const void*> kernels{reinterpret_cast<const void*>(member_loop_kernel<T,false,true>),
                                         reinterpret_cast<const void*>(member_loop_kernel<T,true,true>),
                                         reinterpret_cast<const void*>(member_refill_kernel<T,false,true>),
                                         reinterpret_cast<const void*>(member_refill_kernel<T,true,true>)};
        if constexpr (loop_secs_twin<T,false,true,false,false,false>)
          kernels.push_back((const void*)member_loop_kernel<T,false,true,false,false,false,true>);
        if constexpr (loop_secs_twin<T,true,true,false,false,false>)
          kernels.push_back((const void*)member_loop_kernel<T,true,true,false,false,false,true>);
        if constexpr (refill_secs_twin<T,false,true,false,false,false>)
          kernels.push_back((const void*)member_refill_kernel<T,false,true,false,false,false,true>);
        if constexpr (refill_secs_twin<T,true,true,false,false,false>)
          kernels.push_back((const void*)member_refill_kernel<T,true,true,false,false,false,true>);
        for (const void* kernel : kernels) {
          cudaFuncAttributes attributes{};
          gpu::check(cudaFuncGetAttributes(&attributes, kernel), "CUDA every-layer attributes");
          const size_t room = size_t(optin_bytes) > attributes.sharedSizeBytes
              ? size_t(optin_bytes) - attributes.sharedSizeBytes : 0;
          if (every_layer_bytes > room)
            throw std::invalid_argument("CUDA convergence_check=EveryLayer keeps a parity bit a check in "
                                        "shared memory: " + std::to_string(m) + " checks exceed the "
                                        "device's per-block bound");
          if (gpu::needs_dynamic_shared_optin(every_layer_bytes, attributes))
            gpu::check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(room)),
                       "CUDA every-layer shared-memory opt-in");
        }
      }
      // The batch width's cap: the widest block the cohort's generic member-loop
      // and member-refill instances hold (their shared layouts fit any width).
      if (!fixed_width) {
        const auto cap = [&](auto loop, auto refill) {
          batch_threads = std::min({batch_threads, widest(loop), widest(refill)});
        };
        if (integer_vertical) {
          if constexpr (integer_lanes) {
            if (limit == 1) cap(member_loop_kernel<T,false,false,false,true>,
                                member_refill_kernel<T,false,false,true>);
            else cap(member_loop_kernel<T,true,false,false,true>, member_refill_kernel<T,true,false,true>);
          }
        } else if (limit == 1) cap(member_loop_kernel<T,false>, member_refill_kernel<T,false>);
        else cap(member_loop_kernel<T,true>, member_refill_kernel<T,true>);
        // Arrival launches its own entries, whose widest blocks can be narrower.
        const auto arrival_cap = [&]<bool GeneralK>() {
          if (integer_vertical) {
            if constexpr (integer_lanes)
              cap(member_loop_arrival_kernel<T,GeneralK,false,false,true,false>,
                  member_refill_arrival_kernel<T,GeneralK,false,true,false,false>);
          } else cap(member_loop_arrival_kernel<T,GeneralK,false,false,false,false>,
                   member_refill_arrival_kernel<T,GeneralK,false,false,false,false>);
        };
        if (arrival) {
          if (limit == 1) arrival_cap.template operator()<false>();
          else arrival_cap.template operator()<true>();
        }
        // So do the all-member entries (K = M).
        if (all_members) {
          if (integer_vertical) {
            if constexpr (integer_lanes)
              cap(member_loop_all_kernel<T,false,true>, member_refill_all_kernel<T,true,false>);
          } else cap(member_loop_all_kernel<T,false,false>, member_refill_all_kernel<T,false,false>);
        }
      }
      // The residency clause's widths: the wave width, then each power of two
      // up to 256 (one width under EveryLayer or the seam).
      widths.clear();
      for (int w = batch_threads; w <= (fixed_width || g.member_threads ? batch_threads : 256); w *= 2)
        widths.push_back({w});
      // The L2 cap's candidates: a cohort of two or more members.
      const bool l2_candidate = members.size() >= 2;
      if (refill_prepared() || l2_candidate) {
        int sms = 0, active = 0;
        gpu::check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                         g.device_id), "CUDA member refill SM count");
        auto kernel = reinterpret_cast<const void*>(
            k == 1 ? member_refill_kernel<T,false> : member_refill_kernel<T,true>);
        if (every_layer)
          kernel = reinterpret_cast<const void*>(
              k == 1 ? member_refill_kernel<T,false,true> : member_refill_kernel<T,true,true>);
        if constexpr (integer_lanes)
          if (integer_vertical)
            kernel = reinterpret_cast<const void*>(k == 1 ? member_refill_kernel<T,false,false,true>
                                                          : member_refill_kernel<T,true,false,true>);
        refill_shared = member_shared_layout({kernel}, true, batch_threads);
        gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active, kernel, batch_threads, every_layer_bytes + refill_shared.bytes),
            "CUDA member refill occupancy");
        if (active <= 0 || sms <= 0) throw std::runtime_error("CUDA member refill has no resident capacity");
        // The cap's k reads the round bytes of the instance the cohort runs.
        const auto l2_cap = [&] {
          l2_groups = 0;
          if (!l2_candidate) return;
          int l2 = 0;
          gpu::check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, g.device_id), "CUDA L2 cache size");
          const size_t share = has_vertical ? kL2VerticalShare : kL2HorizontalShare;
          const size_t per_sm = std::clamp<size_t>(
              share * size_t(l2) / (size_t(sms) * std::max<size_t>(round_bytes(), 1)), 1, size_t(active));
          if (per_sm < size_t(active)) l2_groups = per_sm * size_t(sms);
        };
        // A launch's groups at a width whose entry holds o CTAs a multiprocessor:
        // min(min(k, o) S, R) under the L2 cap, else R (the slots at o).
        const auto groups = [&](int o) {
          size_t slots = std::min(gpu::checked_product(g.chunk_shots, members.size()),
                                  gpu::checked_product(size_t(o), size_t(sms)));
          if (g.member_refill_slots) slots = std::min(slots, g.member_refill_slots);
          return l2_groups ? std::min(std::min(l2_groups / size_t(sms), size_t(o)) * size_t(sms), slots) : slots;
        };
        // A vertical cohort, or a mixed-axis one at one candidate, runs the
        // window instance (HWindow with a horizontal member) where the member
        // loop's is admitted and the instance holds the launch's groups a
        // multiprocessor at its width (k under the L2 cap, else the entry's
        // CTAs) the entry's occupancy sizing the groups, in three steps: the
        // groups the cap prices on the window's round bytes, if the window holds
        // them; else the groups the generic launch itself runs (the cap priced
        // on the generic round bytes), if it holds those; else the generic
        // update.
        const void* window = nullptr;
        if constexpr (std::is_same_v<T,float>)
          if (window_cohort)
            window = limit > 1 ? reinterpret_cast<const void*>(member_refill_kernel<float,true,false,false,true>)
                : mixed_window()
                ? reinterpret_cast<const void*>(member_refill_kernel<float,false,false,false,true,true>)
                : reinterpret_cast<const void*>(member_refill_kernel<float,false,false,false,true>);
        const auto holds = [&](int threads, size_t bytes, size_t launch_groups) {
          return gpu::checked_product(size_t(gpu::bp_resident_blocks(window, threads, bytes, shared_optin)),
                                      size_t(sms)) >= launch_groups;
        };
        native_v_refill = window != nullptr;
        l2_cap();
        if (native_v_refill && !holds(batch_threads, refill_shared.bytes, groups(active))) {
          // Where the window's own pricing leaves the cap unbound, a mixed-axis
          // window's generic grid serves only calls within two loop waves
          // (window_unbound); an all-vertical cohort keeps its refill rule.
          window_unbound = has_horizontal && !l2_groups;
          native_v_refill = false;
          l2_cap();
          native_v_refill = window && holds(batch_threads, refill_shared.bytes, groups(active));
        }
        if (refill_prepared()) {
          member_refill_capacity = std::min(gpu::checked_product(g.chunk_shots,members.size()),
              gpu::checked_product(size_t(active),size_t(sms)));
          if (g.member_refill_slots) member_refill_capacity = std::min(member_refill_capacity,g.member_refill_slots);
          member_refill_cursor.reserve(1);
          // The residency clause's refill half: the entry's layout and CTAs a
          // multiprocessor (o) at each width and its groups (0 where the
          // window does not hold them).
          for (auto& w : widths) {
            w.refill = w.threads == batch_threads ? refill_shared : member_shared_layout({kernel}, true, w.threads);
            int o = gpu::bp_resident_blocks(kernel, w.threads, every_layer_bytes + w.refill.bytes, shared_optin);
            w.refill_groups = groups(o);
            if (native_v_refill && !holds(w.threads, w.refill.bytes, w.refill_groups)) w.refill_groups = 0;
            if constexpr (std::is_same_v<T,float>)
              if (secs && native_v_refill && k == 1 && !has_horizontal && w.refill_groups) {
                const size_t bytes = every_layer_bytes + w.refill.bytes;
                w.secs_uncapped_resident = gpu::bp_resident_blocks(
                    (const void*)member_refill_kernel<float,false,false,false,true,false,true>,
                    w.threads, bytes, shared_optin);
#ifdef LDPC_SECTOR_TEST_PROBES
                if (secs_uncapped_resident_probe > 0) w.secs_uncapped_resident = secs_uncapped_resident_probe;
#endif
                w.secs_cap_blocks = gpu::checked_product(2 * size_t(w.secs_uncapped_resident), size_t(sms));
              }
          }
        }
      }
    };
    prepare_kernels();
    if (integer_vertical && !has_horizontal && members.size() >= 2 &&
        !g.member_refill_slots && queue_rows &&
        owners.front().max_column_degree() <= gpu::kBpColumnWindow) {
      int widest = 0;
      for (const auto& owner : owners) widest = std::max(widest, owner.widest_wave());
      slot_q = 4 * widest <= 128 ? 4 : 2;
      slot_threads = std::clamp(int(std::bit_ceil(unsigned(slot_q * widest))), 32, 256);
      slot_queue = slot_q * queue_rows;
      slot_shared = gpu::bp_queue_bytes(slot_queue) + size_t(slot_q) * size_t(m) *
          (g.message_bits == 8 ? sizeof(bp::RowSummary<std::int8_t>) : sizeof(bp::RowSummary<std::int16_t>));
      const void* kernel = nullptr;
      if constexpr (integer_lanes)
        kernel = slot_q == 4
            ? (limit == 1 ? (const void*)member_slot_kernel<T,false,4> : (const void*)member_slot_kernel<T,true,4>)
            : (limit == 1 ? (const void*)member_slot_kernel<T,false,2> : (const void*)member_slot_kernel<T,true,2>);
      const size_t o = size_t(gpu::bp_resident_blocks(kernel, slot_threads, slot_shared, shared_optin));
      slot_groups = gpu::checked_product(o, size_t(multiprocessors)) / members.size() * members.size();
      // Where the member-refill L2 residency cap binds, only on 256 lanes:
      // narrower waves expose a cache miss a wave.
      if (l2_groups && slot_threads != 256) slot_groups = 0;
    }
    // The shot words: a homogeneous horizontal integer cohort on a matrix with bits, four shots a CTA
    // on clamp(bit_ceil(16 x mean wave rows), 64, 256) lanes, k = min(o,
    // floor(L2 / (S x 4 x slot_unit()))) CTAs a multiprocessor (the words' own
    // L2 cap: their state stays within the L2, and k = 0 keeps the routes), the
    // syndrome table their shared bytes. An int16 cohort keeps the routes too
    // where its words, of half as many codes a load, leave the device idle: at
    // one CTA a multiprocessor, and below 256 lanes, on waves of few rows.
    slot_words = n && g.message_bits && !has_vertical && members.size() >= 2 &&
        !g.member_refill_slots;
    if (slot_words) {
      if (g.message_bits == 16) slot_tasks = 16;
      int l2 = 0;
      gpu::check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, g.device_id), "CUDA shot-word L2 size");
      size_t waves = 0;
      for (const auto& plan : p) waves += size_t(plan.waves);
      const size_t rows = gpu::checked_product(size_t(m), members.size());
      slot_q = 4;
      slot_threads = std::clamp(int(std::bit_ceil(unsigned((16 * rows + waves - 1) / std::max<size_t>(waves, 1)))),
                                64, 256);
      slot_shared = 4 * size_t(m);
      const void* kernel = nullptr;
      if constexpr (integer_lanes)
        kernel = g.message_bits == 8
            ? (limit == 1 ? (const void*)member_word_kernel<T,false> : (const void*)member_word_kernel<T,true>)
            : (limit == 1 ? (const void*)member_word_kernel<T,false,false,false>
                          : (const void*)member_word_kernel<T,true,false,false>);
      const size_t o = size_t(gpu::bp_resident_blocks(kernel, slot_threads, slot_shared, shared_optin));
      const size_t k = std::min(o, size_t(l2) /
          gpu::checked_product(gpu::checked_product(size_t(multiprocessors), 4), slot_unit()));
      if (g.message_bits == 8 || (k >= 2 && slot_threads == 256))
        slot_groups = gpu::checked_product(k, size_t(multiprocessors)) / members.size() * members.size();
    }
    slot_groups_max = slot_groups;
    plan_workspace(g.chunk_shots);
    const auto warp_orders = [&](int threads) {
      return std::all_of(owners.begin(), owners.end(), [&](const auto& owner) {
        const auto plan = owner.device_plan();
        return gpu::bp_horizontal_warp_rows(plan.e, plan.m, plan.m, threads);
      });
    };
    // A batch-one member on a thread-block cluster, priced like the direct
    // owner's cluster route: each member owner has already applied that rule
    // (bp_decoder.cu's one_shot_cluster_rule, on its own order's waves) to a
    // horizontal min-sum order in device memory, floating or int16/int8. The
    // cohort takes the smallest cluster any member's order earns, halved until
    // the members' blocks fit one a multiprocessor and the device holds every
    // member's cluster of the clustered member kernel at once: the all-member
    // instances at K = M, else the arrival instances under member_cutoff =
    // Arrival, the only ones it then launches.
    if (!has_vertical && !every_layer) {
      int blocks = 16;
      for (const auto& owner : owners)
        blocks = std::min(blocks, owner.staging_info().one_shot_cluster_blocks);
      while (blocks > 1 && size_t(blocks) * members.size() > size_t(multiprocessors)) blocks /= 2;
      const void* kernel = all_members ? (const void*)member_cluster_all_kernel<T> : (const void*)(arrival
          ? (limit == 1 ? member_cluster_arrival_kernel<T,false> : member_cluster_arrival_kernel<T,true>)
          : (limit == 1 ? member_cluster_kernel<T,false> : member_cluster_kernel<T,true>));
      // A Secs twin (secs_twin_shape) takes the same cluster-size permission.
      const void* twin = all_members ? (const void*)member_cluster_all_kernel<T,cluster_secs_twin<T,true,false>>
          : (const void*)(arrival
          ? (limit == 1 ? member_cluster_arrival_kernel<T,false,cluster_secs_twin<T,false,true>>
                        : member_cluster_arrival_kernel<T,true,cluster_secs_twin<T,true,true>>)
          : (limit == 1 ? member_cluster_kernel<T,false,cluster_secs_twin<T,false,false>>
                        : member_cluster_kernel<T,true,cluster_secs_twin<T,true,false>>));
      // Every instance this owner may launch at kBpClusterBlockThreads must hold that width: the entry, its Secs
      // twin and, for an integer store, their CodeHistory forms (each holds its own registers). Only an owner
      // with a cluster in reach asks: a query loads the instance (lazy module loading) and takes device memory.
      // Each must also be a 9.0+ image (gpu::cluster_image): 8.x PTX on a newer GPU has no cluster code.
      const auto holds = [&](const void* k) {
        cudaFuncAttributes attributes{};
        return cudaFuncGetAttributes(&attributes, k) == cudaSuccess &&
               attributes.maxThreadsPerBlock >= gpu::kBpClusterBlockThreads && attributes.ptxVersion >= 90;
      };
      bool fits = blocks > 1 && holds(kernel) && holds(twin);
      if constexpr (std::is_same_v<T,float>) {
        const auto coded = [&]<int Bits>() {
          return all_members
              ? holds((const void*)member_cluster_all_kernel<T,false,Bits>) &&
                holds((const void*)member_cluster_all_kernel<T,cluster_secs_twin<T,true,false>,Bits>)
              : arrival
              ? (limit == 1 ? holds((const void*)member_cluster_arrival_kernel<T,false,false,Bits>) &&
                              holds((const void*)member_cluster_arrival_kernel<T,false,cluster_secs_twin<T,false,true>,Bits>)
                            : holds((const void*)member_cluster_arrival_kernel<T,true,false,Bits>) &&
                              holds((const void*)member_cluster_arrival_kernel<T,true,cluster_secs_twin<T,true,true>,Bits>))
              : (limit == 1 ? holds((const void*)member_cluster_kernel<T,false,false,Bits>) &&
                              holds((const void*)member_cluster_kernel<T,false,cluster_secs_twin<T,false,false>,Bits>)
                            : holds((const void*)member_cluster_kernel<T,true,false,Bits>) &&
                              holds((const void*)member_cluster_kernel<T,true,cluster_secs_twin<T,true,false>,Bits>));
        };
        if (g.message_bits == 8) fits = fits && coded.template operator()<8>();
        else if (g.message_bits == 16) fits = fits && coded.template operator()<16>();
      }
      int launch = 0;
      if (blocks > 1 && (!fits ||
                         cudaDeviceGetAttribute(&launch, cudaDevAttrClusterLaunch, g.device_id) != cudaSuccess ||
                         !launch))
        blocks = 1;
      for (; blocks > 1; blocks /= 2) {
        int clusters = 0;
        const gpu::ClusterLaunch shape(blocks, 1, nullptr);
        if ((blocks <= 8 || (cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) ==
                                 cudaSuccess &&
                             cudaFuncSetAttribute(twin, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) ==
                                 cudaSuccess)) &&
            cudaOccupancyMaxActiveClusters(&clusters, kernel, &shape.config) == cudaSuccess &&
            size_t(clusters) >= members.size())
          break;
      }
      for (int k = 4; k > 0; --k) {
        int clusters = 0;
        const gpu::ClusterLaunch shape(1 << k, size_t(multiprocessors >> k), nullptr);
        if ((1 << k) <= blocks && cudaOccupancyMaxActiveClusters(&clusters, kernel, &shape.config) == cudaSuccess)
          member_cluster_shots[k] = size_t(std::min(clusters, multiprocessors >> k)) / members.size();
      }
      (void)cudaGetLastError();
    }
    // Only the shared V update is specialised. Executor, transport, member
    // initialisation and the joined finaliser keep their established policies.
    // A mixed-axis cohort's window (one candidate) is the HWindow instance.
    const void* window_loop = nullptr;
    if constexpr (std::is_same_v<T,float>) {
      if (window_cohort) {
        const auto loop = limit > 1 ? member_loop_kernel<float,true,false,true>
            : mixed_window() ? member_loop_kernel<float,false,false,true,false,true>
                             : member_loop_kernel<float,false,false,true>;
        window_loop = reinterpret_cast<const void*>(loop);
        const auto legal = [&](auto kernel, int width) {
          cudaFuncAttributes attributes{}; int active = 0;
          if (cudaFuncGetAttributes(&attributes,kernel) != cudaSuccess ||
              attributes.maxThreadsPerBlock < width ||
              cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,width,0) != cudaSuccess ||
              active < 1) {
            (void)cudaGetLastError();
            return false;
          }
          return true;
        };
        native_v_loop = legal(loop, batch_threads);
      }
    }
    // The member-loop instance a launch selects (launch_layout).
    const bool general = limit > 1;
    const void* loop = every_layer
        ? (general ? (const void*)member_loop_kernel<T,true,true>
                   : (const void*)member_loop_kernel<T,false,true>)
        : (general ? (const void*)member_loop_kernel<T,true> : (const void*)member_loop_kernel<T>);
    if constexpr (integer_lanes)
      if (integer_vertical)
        loop = general ? (const void*)member_loop_kernel<T,true,false,false,true>
                       : (const void*)member_loop_kernel<T,false,false,false,true>;
    if (native_v_loop) loop = window_loop;
    const void* priced_loop = limit == 1 ? (const void*)member_loop_kernel<T,false>
                                         : (const void*)member_loop_kernel<T,true>;
    // The member loop a vertical cohort launches, with its shared layout at its
    // width; the resident-slot query below prices the generic or K1 instance for
    // some cohorts, and its blocks are held too.
    if (queue_rows) loop_shared = member_shared_layout({loop, priced_loop}, true, batch_threads);
    if (members.size() >= 2) {
      int active = 0;
      const auto kernel = every_layer ? reinterpret_cast<const void*>(member_loop_kernel<T,false,true>)
                        : limit == 1 ? reinterpret_cast<const void*>(member_loop_kernel<T,false>)
                                     : reinterpret_cast<const void*>(member_loop_kernel<T,true>);
      const void* selected = native_v_loop ? window_loop : kernel;
      gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, selected, batch_threads,
                                                                every_layer_bytes + loop_shared.bytes),
                 "CUDA member loop occupancy");
      resident_members = gpu::checked_product(size_t(std::max(active, 0)), size_t(multiprocessors));
      // The folded check (update_member) where the words hold m and the member
      // CTAs resident at once keep their round state in the L2. Beyond it the
      // members stream that state from DRAM: the row walk's reads hit the L2
      // and cost the round nothing, while the fold's shorter rounds cost L2 hits.
      int l2 = 0;
      gpu::check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, g.device_id), "CUDA L2 cache size");
      fold = m <= 32 * gpu::kBpFoldWords && gpu::checked_product(resident_members, round_bytes()) <= size_t(l2);
    }
    // The residency clause's loop half: the launched instance's layout and CTAs
    // a multiprocessor at each width (0 where it does not hold the width).
    for (auto& w : widths) {
      w.loop = w.threads == batch_threads ? loop_shared : member_shared_layout({loop, priced_loop}, true, w.threads);
      w.loop_slots = gpu::checked_product(size_t(gpu::bp_resident_blocks(loop, w.threads,
          every_layer_bytes + w.loop.bytes, shared_optin)), size_t(multiprocessors));
    }
    // The one-shot width, whatever the configured width: a
    // cohort whose members are all horizontal and whose every wave takes the warp
    // route at 128 threads (the widest wave is bounded by m), layered or random,
    // runs each member, and up to sixteen members of one format the joined finaliser, on
    // the widest power-of-two block the member loop and that finaliser hold
    // (each member alone on its multiprocessor, so at most one member a
    // multiprocessor) else on the residency clause's width (one shot's M
    // tasks: the widest block up to 256 the member loop holds), the configured
    // width under EveryLayer; the member_threads seam on its pin. The
    // width halves until the instance holds it with its shared layout there. The
    // batch-one member cluster keeps its own blocks.
    int threads = fixed_width ? g.cooperative_threads
        : member_width(1, GpuEnsembleRoute::IndependentMembers).threads;
    if (!has_vertical && warp_orders(128) && members.size() <= size_t(multiprocessors)) {
      threads = widest(loop);
      // The launch's other entries at this width: the SECS twin, the arrival
      // entries and the all-member entries.
      const auto entries = [&]<bool GeneralK, bool EveryLayer>() {
        if constexpr (loop_secs_twin<T,GeneralK,EveryLayer,false,false,false>)
          threads = std::min(threads, widest(member_loop_kernel<T,GeneralK,EveryLayer,false,false,false,true>));
        if (arrival) {
          threads = std::min(threads, widest(member_loop_arrival_kernel<T,GeneralK,EveryLayer,false,false,false>));
          if constexpr (loop_arrival_secs_twin<T,GeneralK,EveryLayer,false,false,false>)
            threads = std::min(threads, widest(member_loop_arrival_kernel<T,GeneralK,EveryLayer,false,false,false,true>));
        }
        if constexpr (GeneralK && !EveryLayer) if (all_members) {
          threads = std::min(threads, widest(member_loop_all_kernel<T,false,false>));
          if constexpr (loop_secs_twin<T,true,false,false,false,false>)
            threads = std::min(threads, widest(member_loop_all_kernel<T,false,false,true>));
        }
      };
      if (general) every_layer ? entries.template operator()<true,true>() : entries.template operator()<true,false>();
      else every_layer ? entries.template operator()<false,true>() : entries.template operator()<false,false>();
      if (members.size() <= 16) {
        // The one-shot finaliser's wide instantiation (launch_layout's `join`).
        const auto join = limit == 1
            ? (g.collect_statistics ? ensemble_kernel<T,512,false,true>
                                    : ensemble_kernel<T,512,false,false>)
            : (g.collect_statistics ? ensemble_kernel<T,512,true,true>
                                    : ensemble_kernel<T,512,true,false>);
        threads = std::min(threads, widest(join));
      }
    }
    if (g.member_threads) threads = g.member_threads;
    while (threads > 32 && gpu::bp_resident_blocks(loop, threads,
               every_layer_bytes + member_shared_layout({loop}, true, threads).bytes, shared_optin) < 1)
      threads /= 2;
    one_shot_threads = threads;
    one_shot_shared = threads == batch_threads ? loop_shared : member_shared_layout({loop}, true, threads);
    // The paired one-shot loop (gpu::bp_horizontal_paired_wave): an f32 cohort of
    // horizontal floating members with no EveryLayer runs its
    // one-shot member loop (and its arrival twin) as the Paired instances, where
    // those hold the one-shot width with its shared layout; the native seam
    // paired_rows = false keeps the plain instances.
    if constexpr (std::is_same_v<T, float>) {
      // The waves a pair can take (fewer rows than the block has warps) must be
      // at least half the cohort's waves: a wave is about one row's chain long, so
      // they are the round's pairable share, and below half the Paired body costs
      // more on the wide waves than its few paired ones save (a cohort of 13-row
      // waves on 16 warps pairs, one of 20-row waves does not).
      long long narrow = 0, waves = 0;
      for (const auto& owner : owners) {
        narrow += owner.narrow_waves(one_shot_threads / 32);
        waves += owner.device_plan().waves;
      }
      // A wave's pairs exchange through kBpPairSlots shared slots and named barriers 1 to kBpPairSlots - 1:
      // the Paired instances are correct at 32 * kBpPairSlots threads or fewer, whatever width the loop allows.
      if (g.paired_rows && !has_vertical && !g.message_bits && !every_layer && 2 * narrow >= waves &&
          narrow && one_shot_threads <= 32 * gpu::kBpPairSlots) {
        const auto holds = [&](const void* kernel) {
          return gpu::bp_resident_blocks(kernel, one_shot_threads, every_layer_bytes + one_shot_shared.bytes,
                                         shared_optin) >= 1;
        };
        const auto shapes = [&]<bool GeneralK>() {
          return holds((const void*)member_loop_kernel<T,GeneralK,false,false,false,false,false,true>) &&
                 holds((const void*)member_loop_kernel<T,GeneralK,false,false,false,false,true,true>) &&
                 holds((const void*)member_loop_arrival_kernel<T,GeneralK,false,false,false,false,false,true>) &&
                 holds((const void*)member_loop_arrival_kernel<T,GeneralK,false,false,false,false,true,true>);
        };
        paired = general ? shapes.template operator()<true>() : shapes.template operator()<false>();
      }
      // The integer stores' paired one-shot loops: the code-plane
      // entries' (their launches alone; a 'final' integer cohort
      // keeps its entries). A pair must take a quarter of the block:
      // at least half the cohort's waves leave that many warps free,
      // or the Paired body costs more than its pairs save.
      long long roomy = 0;
      for (const auto& owner : owners) roomy += owner.narrow_waves(3 * one_shot_threads / 128);
      if (g.paired_rows && !has_vertical && g.message_bits && !every_layer && 2 * roomy >= waves && roomy &&
          one_shot_threads <= 32 * gpu::kBpPairSlots) {
        const auto holds = [&](const void* kernel) {
          return gpu::bp_resident_blocks(kernel, one_shot_threads, every_layer_bytes + one_shot_shared.bytes,
                                         shared_optin) >= 1;
        };
        // The arrival entry's Secs twin holds its own registers too.
        const auto shapes = [&]<bool GeneralK, int Bits>() {
          return holds((const void*)member_loop_paired_code_kernel<T,GeneralK,Bits>) &&
                 holds((const void*)member_loop_arrival_paired_code_kernel<T,GeneralK,Bits>) &&
                 holds((const void*)member_loop_arrival_paired_code_kernel<T,GeneralK,Bits,
                       loop_arrival_secs_twin<T,GeneralK,false,false,false,false>>);
        };
        paired_codes = g.message_bits == 8
            ? (general ? shapes.template operator()<true,8>() : shapes.template operator()<false,8>())
            : (general ? shapes.template operator()<true,16>() : shapes.template operator()<false,16>());
      }
    }
    stream.synchronize();
  }
  // The member entries' shared layout (cold, at the width the entry launches
  // at): a cohort with a vertical member above the rescan queue's gate gives
  // such a member a queue of the members' widest wave (BpDecoderGpu::queue_rows)
  // and, on the member loop and refill (one member a CTA), a floating member's
  // row summaries after it when they fit 48 KiB (an integer member's stay
  // global). Every kernel the entry launches or prices keeps the blocks per
  // multiprocessor it holds with no dynamic bytes (so the resident slots and
  // the refill capacity are those of the bare entry) and fits its
  // dynamic limit: staging gives way first, then the capacity (to 0). A
  // one-shot member loop takes its own layout at its own width
  // (`one_shot_shared`).
  struct MemberShared { int queue = 0; bool staged = false; size_t bytes = 0; };
  MemberShared loop_shared, one_shot_shared, refill_shared;
  int queue_rows = 0, shared_optin = 0;
  // The one-shot member loop runs its Paired instances (prepare_kernels).
  bool paired = false, paired_codes = false;
  // The arrival, all-member and SECS-twin entries' immutable dynamic shared-memory
  // ceilings, read once each: the default (48 KiB less the entry's static
  // bytes) and the full one (the device's opt-in bound less them), and
  // whether this owner installed the full one. Every opt-in setter installs
  // that same full ceiling, so a warm launch only compares.
  struct LaunchCeiling { const void* kernel; size_t default_bytes, full_bytes; bool installed; };
  std::vector<LaunchCeiling> launch_ceilings;
  size_t staged_summary_bytes = 0;
  MemberShared member_shared_layout(std::initializer_list<const void*> kernels, bool stage, int width) const {
    if (!queue_rows) return {};
    std::vector<int> blocks;
    for (const void* kernel : kernels) blocks.push_back(gpu::bp_resident_blocks(kernel, width, 0, shared_optin));
    const auto fits = [&](size_t bytes) {
      size_t index = 0;
      for (const void* kernel : kernels)
        if (gpu::bp_resident_blocks(kernel, width, bytes, shared_optin) < blocks[index++]) return false;
      return true;
    };
    const size_t queue = gpu::bp_queue_bytes(queue_rows);
    if (stage && staged_summary_bytes && staged_summary_bytes <= 48 * 1024 && fits(queue + staged_summary_bytes))
      return {queue_rows, true, queue + staged_summary_bytes};
    const int capacity = std::max(gpu::bp_queue_admission(queue_rows, fits), 0);
    return {capacity, false, gpu::bp_queue_bytes(capacity)};
  }
  // Prepared legality of the exact selected entry at the width its route
  // launches at (the member loop's at both member widths, the one-shot width
  // being capped on the selected instance). Each actual launch and its
  // readback use this one predicate. Growth retains its generic updates.
  bool native_v_loop = false, native_v_refill = false;
  bool native_v_window(GpuEnsembleRoute route) const noexcept {
    return route == GpuEnsembleRoute::IndependentMembers ? native_v_loop
        : route == GpuEnsembleRoute::MemberRefill && native_v_refill;
  }
  // A launch of n shots runs a member a cluster (gpu::kBpClusterBlockThreads blocks)
  // at the largest halving of the batch-one cluster whose n x M clusters fill at
  // most the multiprocessors and are resident at once (member_cluster_shots[k]
  // shots at 2^k blocks); otherwise a member a block.
  size_t member_cluster_shots[5] = {};
  // The CodeHistory cluster entries this owner gave the non-portable size permission (launch_independent).
  std::vector<const void*> cluster_permits;
  int cluster_blocks(size_t shots) const noexcept {
    for (int k = 4; k > 0; --k)
      if (shots && shots <= member_cluster_shots[k]) return 1 << k;
    return 1;
  }
  // Member-loop CTAs the device holds at once (occupancy at the batch width
  // x multiprocessors; the plan's member_slots): the folded check's rule reads it.
  size_t resident_members = 0;
  bool fold = false;
  // The member widths (constructor): a one-shot member loop's block, and every
  // other member-loop and member-refill block. `fixed_width`: an EveryLayer
  // cohort, whose batch keeps the configured width.
  bool fixed_width = false;
  int batch_threads = 0, one_shot_threads = 0;
  // The residency clause: a launch's member loop or member
  // refill starts at the wave width (`widths[0]`, batch_threads) and takes each
  // next power of two up to 256 while its selected instance holds it and the
  // launch's concurrent member tasks do not fall (min(T, o S) member-loop
  // CTAs, or the refill groups). The route is the one the wave width chose.
  struct MemberWidth {
    int threads = 0;
    MemberShared loop{}, refill{};
    size_t loop_slots = 0, refill_groups = 0;  // o S and the groups; 0: not held
    // A SECS-row vertical-window K = 1 refill launch runs member_refill_window_secs_kernel
    // (the canonical 128 registers) where its uncapped twin holds at most half the
    // launch's blocks at this width: from 2 x resident x multiprocessors blocks up.
    size_t secs_cap_blocks = std::numeric_limits<size_t>::max();  // max: not priced
    int secs_uncapped_resident = 0;  // the uncapped twin's CTAs a multiprocessor; 0: not priced
    bool secs_capped(size_t blocks) const noexcept { return blocks >= secs_cap_blocks; }

  };
  std::vector<MemberWidth> widths;
  const MemberWidth& member_width(size_t launch, GpuEnsembleRoute route) const noexcept {
    const bool refill = route == GpuEnsembleRoute::MemberRefill;
    const auto running = [&](const MemberWidth& w) {
      return std::min(launch * owners.size(), refill ? w.refill_groups : w.loop_slots);
    };
    size_t i = 0;
    while (i + 1 < widths.size() && running(widths[i + 1]) && running(widths[i + 1]) >= running(widths[i])) ++i;
    return widths[i];
  }
  int member_threads(size_t shots, GpuEnsembleRoute route) const noexcept {
    return shots == 1 && route == GpuEnsembleRoute::IndependentMembers ? one_shot_threads
                                                                       : member_width(shots, route).threads;
  }
  // The joined finaliser's block. One shot is one block, so it takes the
  // member-block width (`width`, its route's): its publication strides the
  // whole block and its candidate teams share it.
  int finalizer_threads(size_t shots, int width) const noexcept {
    // A warp a member up to 32 members; above that the warps stride them.
    const int narrow = int(std::min(owners.size(), kSharedBlockMembers)) * 32;
    return shots == 1 ? std::max(narrow, width) : narrow;
  }
  // The whole-cohort workspace plans against half the memory free at
  // construction; the composing pipeline also needs repair and transport space.
  static constexpr size_t kWorkspaceShare = 2;
  // The L2 cap's share f of the L2 a refill call's resident task state fills:
  // two L2s for an all-horizontal cohort, whose waves keep loads in flight; one
  // with a vertical member, whose dependent waves each wait on a miss.
  static constexpr size_t kL2HorizontalShare = 2, kL2VerticalShare = 1;
  // The cap's unit: the bytes one member task's round reads and writes: the
  // widest member's edge messages (horizontal c2b; vertical window b2c; vertical
  // generic b2c, c2b and temporaries), its posterior and hard bits in its
  // format, and its row summaries unless the refill entry stages them.
  size_t round_bytes() const noexcept {
    const size_t N = size_t(n), E = size_t(e), bits = size_t(gpu_options.message_bits);
    const size_t scalar = bits ? bits / 8 : sizeof(T);
    if (!has_vertical) return (E + N) * scalar + N;
    const bool window = native_v_refill ||
        (integer_vertical && owners.front().max_column_degree() <= gpu::kBpColumnWindow);
    const size_t summary = bits == 8 ? sizeof(bp::RowSummary<std::int8_t>)
        : bits == 16 ? sizeof(bp::RowSummary<std::int16_t>) : sizeof(bp::RowSummary<T>);
    return ((window ? 1 : 3) * E + N) * scalar + N + (refill_shared.staged ? 0 : size_t(m) * summary);
  }
  // A path's `bytes` slot: its n hard bytes, then its e per-edge sign bytes
  // where a member can write them (ensemble_edge_signs).
  size_t byte_stride() const noexcept {
    return size_t(n) + (ensemble_edge_signs(e, m) ? size_t(e) : 0);
  }
  // A shot's SECS sums (secs).
  size_t secs_bytes() const noexcept { return secs ? size_t(n) * sizeof(int) : 0; }
  // A shot's round-minimum planes (round_history): members 0 and 1's rows,
  // physical or in an integer store's codes, and an integer store's
  // dequantised plane rows after its code planes where
  // the further rows run (MemberWorkspace::plane_rows, plane_row_base).
  size_t history_bytes() const noexcept {
    return round_history ? 2 * size_t(n) * (code_history ? size_t(gpu_options.message_bits / 8) : sizeof(T)) +
                               (code_history && multiple_rows ? 2 * size_t(n) * sizeof(T) : 0)
                         : 0;
  }
  // An integer store's plane rows in a launch of `shots`: after its code planes.
  T* plane_row_base(size_t shots) noexcept {
    return history_planes.data() +
           (shots * 2 * size_t(n) * size_t(gpu_options.message_bits / 8) + sizeof(T) - 1) / sizeof(T);
  }
  // Bytes of mutable member state (and path metadata) `paths` member-shot
  // paths hold: reserve()'s arrays, per path.
  size_t state_bytes(size_t paths) const {
    const size_t N = size_t(n), E = size_t(e), R = size_t(m), bits = size_t(gpu_options.message_bits);
    // A path's rounds, done flag and first-convergence round, and its shot's
    // stop flag (priced a path: an upper bound that keeps the price per path).
    const size_t metadata = 3 * sizeof(int) + 1;
    size_t path = (N + (bits ? 0 : (has_vertical ? 3 : 1) * E)) * sizeof(T) + byte_stride() + metadata;
    if (bits == 8) path += N + E;
    if (bits == 16) path += (N + (has_vertical ? 3 : 1) * E) * sizeof(std::int16_t);
    if (has_vertical)
      path += bits == 8 ? 2 * E + R * sizeof(bp::RowSummary<std::int8_t>)
            : bits == 16 ? R * sizeof(bp::RowSummary<std::int16_t>) : R * sizeof(bp::RowSummary<T>);
    return gpu::checked_product(paths, path);
  }
  // One shot's I/O rows on the host route (batch_decode_flat, chunk-sized):
  // syndrome, output and posterior rows, converged, iterations and selected.
  // The device entry borrows rows of the same shape from its caller (a
  // pipeline), so the plan prices them on both entries.
  size_t shot_io_bytes() const noexcept {
    return size_t(m) + size_t(n) * (1 + sizeof(T)) + 2 * sizeof(int) + 1;
  }
  // Whether this call runs member refill: above the resident slots under the
  // member_refill_slots seam or for an all-vertical floating cohort
  // (vertical_refill, the capacity rule); a call at or above the L2 cap's edge,
  // min(2kS, resident slots + 1) member tasks (a mixed-axis window
  // the cap binds only on the generic pricing: up to two waves of the member
  // loop's resident slots, above which the loop runs); or planned above the
  // whole-cohort workspace.
  bool window_unbound = false;
  bool refill_members(size_t shots) const noexcept {
    if (!shots || !refill_shots) return false;
    if (planned_refill && shots > whole_shots) return true;
    const size_t tasks = shots * owners.size();
    return shots > 1 && (((gpu_options.member_refill_slots || vertical_refill()) &&
                          tasks > member_refill_capacity) ||
                         (l2_groups && tasks >= std::min(2 * l2_groups, member_refill_capacity + 1) &&
                          !(window_unbound && tasks > 2 * resident_members)));
  }
  // Whether the plan prepares member refill: under the seam, planned above the
  // whole-cohort budget, under the L2 cap, or for an all-vertical floating cohort.
  bool refill_prepared() const noexcept {
    return gpu_options.member_refill_slots || planned_refill || l2_groups || vertical_refill();
  }
  // An all-vertical floating cohort of one format, whose calls above the
  // resident slots refill; the integer ones keep the
  // shot slots' plan.
  bool vertical_refill() const noexcept {
    return !has_horizontal && !gpu_options.message_bits && owners.size() > 1;
  }
  // The window instance a cohort runs: the mixed-axis one (HWindow) with a
  // horizontal member.
  bool mixed_window() const noexcept { return has_horizontal; }
  // The shots one launch of this call holds: the whole call unless the plan
  // bounds its route.
  size_t launch_shots(size_t shots) const noexcept {
    return std::min(shots, refill_members(shots) ? refill_shots : std::max<size_t>(whole_shots, 1));
  }
  // The largest launch a whole-cohort route runs, and the largest refill launch.
  size_t whole_launch_cap() const noexcept {
    return std::min(gpu_options.chunk_shots, std::max<size_t>(whole_shots, 1));
  }
  size_t refill_launch_cap() const noexcept {
    return refill_prepared() ? std::min(gpu_options.chunk_shots, refill_shots) : 0;
  }
  // Stream-ordered like every other result copy, so the caller's own join
  // publishes it. A no-op unless the witness seam was opened.
  void download_captured_scores(size_t shots, cudaStream_t stream) {
    if (!capture_scores)
      return;
    const size_t slots = gpu::checked_product(shots, owners.size());
    captured_scores.download(host_captured_scores.data(), slots, stream);
  }
  template<class Reserve> void visit_buffers(size_t shots, Reserve&& reserve) {
    if (shots > gpu_options.chunk_shots)
      throw std::invalid_argument(
          "CUDA device batch exceeds configured chunk_shots");
    if (gpu_options.collect_statistics)
      reserve(work_counters, gpu::checked_product(shots, size_t(gpu::WorkFieldCount)));
    if (direct_bypass) {
      if (round_history) reserve(history_planes, gpu::checked_product(shots, size_t(n)));
      return;
    }
    // Every array below is sized by this call's launch (the plan's bound).
    const size_t launch = launch_shots(shots);
    size_t paths = gpu::checked_product(launch, owners.size());
    if (shots && refill_members(shots)) {
      // Reserve the batch-one fallback even under a one-slot refill cap, so
      // a later smaller call cannot move a pointer behind the parent's cache.
      paths = std::max(owners.size(),std::min(paths,member_refill_capacity));
      const auto terminal = gpu::checked_product(gpu::checked_product(launch,owners.size()),size_t(n));
      reserve(terminal_posterior, terminal); reserve(terminal_hard, terminal);
    }
    if (slot_groups) paths = std::min(paths, slot_state_paths());
    if (shots && slot_launch(launch)) {
      const auto terminal = gpu::checked_product(gpu::checked_product(launch,owners.size()),size_t(n));
      reserve(terminal_posterior, terminal); reserve(terminal_hard, terminal);
      reserve(slot_pool, gpu::checked_product(gpu::checked_product(slot_groups, size_t(slot_q)), slot_unit()));
    }
    {
      // The member-grid metadata, sized by the call like the member state: every
      // route (the member loop and its clusters, member refill, the shot slots)
      // indexes paths within its launch, at most the call's shots x M. A
      // smaller later call never needs more than a larger call reserved; a larger
      // call grows it, after the growth notice has cleared captured graphs.
      const size_t cap = std::min(std::max(refill_launch_cap(), whole_launch_cap()), shots);
      const size_t meta_paths = gpu::checked_product(cap, owners.size());
      reserve(path_rounds, meta_paths); reserve(path_done, meta_paths); reserve(shot_stopped, cap);
      if (limit > 1) reserve(first_convergence_rounds, meta_paths);
      reserve(failed_rows, gpu::checked_product(std::min(cap, size_t(multiprocessors)),
                                                size_t(failure_members) +
                                                    (multiple_rows && round_history
                                                         ? ensemble_detail::kFinalPosteriorTailRows
                                                         : 0)));
      if (arrival) reserve(arrival_counts, cap);
      if (secs) reserve(secs_sums, gpu::checked_product(launch, size_t(n)));
      if (round_history)
        reserve(history_planes, (gpu::checked_product(launch, history_bytes()) + sizeof(T) - 1) / sizeof(T));
    }
    reserve(values, gpu::checked_product(paths, size_t(n) + (gpu_options.message_bits?0:(has_vertical?3:1)*size_t(e))));
    reserve(bytes, gpu::checked_product(paths, byte_stride()));
    if (gpu_options.message_bits == 8)
      reserve(quantized_i8, gpu::checked_product(paths, size_t(n) + size_t(e)));
    if (gpu_options.message_bits == 16)
      reserve(quantized, gpu::checked_product(paths, size_t(n) + (has_vertical ? 3 : 1) * size_t(e)));
    if (has_vertical) {
      if (gpu_options.message_bits == 8) {
        reserve(vertical_i8, gpu::checked_product(paths, 2 * size_t(e)));
        reserve(rows_i8, gpu::checked_product(paths, m));
      } else if (gpu_options.message_bits == 16)
        reserve(quantized_row_summaries, gpu::checked_product(paths, m));
      else
        reserve(row_summaries, gpu::checked_product(paths, m));
    }
  }
  gpu::ReserveBuffers::BeforeGrowth before_growth = nullptr;
  void* growth_context = nullptr;
  gpu::ReserveBuffers growth_reserver() const noexcept {
    return {before_growth, growth_context};
  }
  void reserve(size_t shots, gpu::ReserveBuffers& reserve) {
    visit_buffers(shots, reserve);
    // Lazy logical output must cover earlier physical batches too.
    if (direct_bypass) direct_capacity_shots = std::max(direct_capacity_shots, shots);
  }
  void reserve(size_t shots) {
    auto reserve = growth_reserver();
    this->reserve(shots, reserve);
  }

};
template <class T>
SerialScheduleEnsembleGpu<T>::SerialScheduleEnsembleGpu(
    const PCM &p, const std::vector<T> &l,
    const std::vector<SerialEnsembleMember> &members, const BpOptions<T> &b,
    int k, GpuOptions g,
    SerialEnsembleScoreArithmetic arithmetic, std::span<const T> normalizations,
    std::span<const T> offsets,
    SerialEnsembleConvergenceCheck check, size_t workspace_budget_bytes,
    SerialEnsembleFailureAggregate failure_aggregate, GpuMemberCutoff cutoff, bool automatic_chunk) {
  gpu::validate_ensemble_configuration(members, b, k, g, arithmetic, normalizations, offsets);
  gpu::validate_ensemble_policies(members, g, k, check, failure_aggregate, cutoff);
  gpu::DeviceGuard guard(g.device_id);
  gpu::require_supported_device(g.device_id);
  impl_ = std::make_unique<Impl>(p, l, members, b, k, g, arithmetic,
                               normalizations, offsets, check, workspace_budget_bytes,
                               failure_aggregate, cutoff, automatic_chunk);
}
template <class T> SerialScheduleEnsembleGpu<T>::~SerialScheduleEnsembleGpu() {
  if (impl_) {
    gpu::NoThrowDeviceGuard guard(impl_->gpu_options.device_id);
    impl_.reset();
  }
}
template <class T>
SerialScheduleEnsembleGpu<T>::SerialScheduleEnsembleGpu(
    SerialScheduleEnsembleGpu &&) noexcept = default;
template <class T>
SerialScheduleEnsembleGpu<T> &SerialScheduleEnsembleGpu<T>::operator=(
    SerialScheduleEnsembleGpu &&other) noexcept {
  if (this != &other) {
    if (impl_) {
      gpu::NoThrowDeviceGuard guard(impl_->gpu_options.device_id);
      impl_.reset();
    }
    impl_ = std::move(other.impl_);
  }
  return *this;
}
template <class T>
void SerialScheduleEnsembleGpu<T>::decode_device(const uint8_t *s, uint8_t *out,
                                                 T *post, uint8_t *ok, int *it,
                                                 int *chosen, size_t shots,
                                                 void *raw_stream,
                                                 const int *logical_ptr,
                                                 const int *logical_ind,
                                                 int logical_count,
                                                 T *further, uint8_t *physical_witness,
                                                 bool winner_posteriors) {
  auto &p = *impl_;
  if (!p.multiple_rows || !post) further = nullptr;
  // The row the SECS sums land in: the first further row, or under Combined
  // the published aggregate.
  T* const secs_row = p.multiple_rows ? further : post;
  gpu::DeviceGuard guard(p.gpu_options.device_id);
  auto reserve = p.growth_reserver();
  p.reserve(shots, reserve);
  // secs: the member rounds sum the SECS row only for a call that reads it.
  int* const secs = p.secs && secs_row ? p.secs_sums.data() : nullptr;
  auto execution = execution_info(shots);
  if (!shots)
    return;
  auto stream = static_cast<cudaStream_t>(raw_stream);
  // The member routes clear the error word in their first bound reset.
  if (execution.route == GpuEnsembleRoute::Direct) {
    gpu::check(cudaMemsetAsync(p.errors.data(), 0, sizeof(int), stream),
               "clear ensemble errors");
    if (!post) {
      reserve(p.posterior, gpu::checked_product(p.direct_capacity_shots, p.n));
      post = p.posterior.data();
    }
    auto *physical = out;
    if (logical_ptr) {
      reserve(p.output, gpu::checked_product(p.direct_capacity_shots, p.n));
      physical = p.output.data();
    }
    T* const history = p.round_history ? p.history_planes.data() : nullptr;
    p.owners.front().decode_device(s, physical, post, ok, it, shots, stream, history);
    // One member's failed shot hands its round-minimum plane as its row, as the
    // CPU's bypass does (llr_history = round_minimum).
    if (history && ok) {
      hand_over_history<T><<<shots, 128, 0, stream>>>(post, history, ok, p.n);
      gpu::check(cudaGetLastError(), "CUDA single-member history hand-off");
    }
    if (physical_witness && logical_ptr)
      gpu::check(cudaMemcpyAsync(physical_witness, physical, gpu::checked_product(shots, p.n),
                                 cudaMemcpyDeviceToDevice, stream), "CUDA physical witness copy");
    auto publish = [&]<bool CaptureWork>() {
    publish_single_member<T, CaptureWork><<<shots, 128, 0, stream>>>(
        physical, out, ok, chosen, p.n, logical_ptr, logical_ind, logical_count,
        it, p.work_counters.data(), post, p.errors.data(), p.gpu_options.message_bits != 0);
    };
    if (p.gpu_options.collect_statistics) publish.template operator()<true>();
    else publish.template operator()<false>();
    gpu::check(cudaGetLastError(), "CUDA single-member publication");
    return;
  }
  // One launch sequence over shots [first, first + shots) of the call: every
  // per-shot input, output and record is sliced, and the workspace is reused.
  // `clear`: the error word, for the call's first launch to clear.
  // Secs: the launch takes the members' SECS terms (`secs` non-null), on the
  // member entries' Secs twins; the join (a one-shot or a wide launch) or
  // secs_rows after a spread launch's readers writes the SECS row (the second
  // row, or under Combined over the published row).
  // The current launch's slice of `physical_witness` (null in production).
  uint8_t *witness = nullptr;
  // CodeBits: the member entries of an integer store under round_minimum. No integer
  // store runs a float window or EveryLayer entry there.
  auto launch_layout = [&]<bool IntegerWindow = false, bool Secs = false, int CodeBits = 0>(const uint8_t *s,
      uint8_t *out, T *post,
      uint8_t *ok, int *it, int *chosen, size_t shots, gpu::WorkCount *work,
      long long *score_out, T *secs_output, T *final_two, T *all, int *clear) {
    constexpr bool CodeHistory = CodeBits != 0;
    // The rows the join's failure records read (failure_record_count): under
    // the further rows (`all`, `final_two`) the members' final rows, then the
    // planes
    // (physical, or an integer store's plane rows; otherwise the first-two
    // members', a floating store's planes in place of their rows).
    T* const plane_rows = all && p.round_history && p.code_history ? p.plane_row_base(shots) : nullptr;
    T* const join_history = all ? (p.round_history ? (p.code_history ? plane_rows : p.history_planes.data()) : nullptr)
                                : (p.round_history && !p.code_history ? p.history_planes.data() : nullptr);
    const int records = failure_record_count(p.failure_members, all != nullptr, join_history != nullptr);
    const int published_record = failure_published_record(p.failure_members, all != nullptr, join_history != nullptr);
    const gpu::BpDevicePlan<T>* const plans = p.plans.data();
    // A failed shot's readers. A launch of two or
    // more shots, fewer than the device has multiprocessors (`failed`), runs
    // them after the join: its failure members' denominators, a warp each, then
    // the per-bit pass over (shots, bit slices) where an aggregate reads it. A
    // one-shot launch's join, and a wider launch's, runs both itself, so a
    // converged one-shot graph carries no failure-only node; nothing reads an
    // unread_failure shot.
    auto* failed = !unread_failure(post) && shots > 1 && shots < size_t(p.multiprocessors)
        ? p.failed_rows.data() : nullptr;
    const auto publish_failures = [&] {
      if (!failed) return;
      failure_denominators<T><<<dim3(unsigned(shots), unsigned(records)), 32, 0, stream>>>(
          failed, chosen, p.n, records, p.errors.data());
      if (!post) return;
      const int threads = 256;
      const size_t slices = std::max<size_t>(1, std::min<size_t>(
          (size_t(p.n) + threads - 1) / threads, 2 * size_t(p.multiprocessors) / shots));
      spread_failure_aggregate<T><<<dim3(unsigned(shots), unsigned(slices)), threads, 0, stream>>>(
          failed, chosen, p.n, p.failure_members, records, published_record, post, final_two, all,
          p.errors.data());
    };
    // The SECS row (Secs): a spread launch's own kernel after its readers; a
    // one-shot or a wide launch's join writes it itself (`join_secs`).
    T* const join_secs = Secs && !failed ? (p.multiple_rows ? secs_output : post) : nullptr;
    const auto publish_secs_rows = [&] {
      if constexpr (Secs) {
        if (!failed) return;
        const int threads = 256;
        const size_t slices = std::max<size_t>(1, std::min<size_t>(
            (size_t(p.n) + threads - 1) / threads, std::max<size_t>(1, 2 * size_t(p.multiprocessors) / shots)));
        secs_rows<T><<<dim3(unsigned(shots), unsigned(slices)), threads, 0, stream>>>(
            chosen, secs, p.owners.front().device_plan().prior, p.n, int(p.owners.size()),
            p.multiple_rows ? secs_output : post);
      }
    };
    {
      MemberWorkspace<T> workspace{p.values.data(), p.bytes.data(), p.quantized.data(),
          p.quantized_i8.data(), p.row_summaries.data(), p.quantized_row_summaries.data(),
          p.vertical_i8.data(), p.rows_i8.data()};
      workspace.secs = secs;
      workspace.history = p.round_history ? p.history_planes.data() : nullptr;
      workspace.plane_rows = plane_rows;
      // The bound reset's grid: its own items, widened (grid-strided) over the SECS sums.
      const size_t secs_count = secs ? shots * size_t(p.n) : 0;
      const auto reset_blocks = [&](size_t items) {
        return unsigned(std::max((items + 127) / 128, std::min<size_t>((secs_count + 127) / 128, 65535)));
      };
      int members = int(p.owners.size());
      // The shot horizon.
      const int round_limit = p.budget;
      // Arrival: the members' entries take the launch's counters, which their
      // bounds' initialisation zeroes.
      int* const arrivals = p.arrival_counts.data();
      // An arrival entry, an all-member entry or a Secs twin raises its own
      // dynamic limit, to its full ceiling and once per owner (launch_ceilings),
      // where its launch needs it (the planning queries raised only the
      // plain entries').
      const auto arrival_optin = [&p](const void* kernel, size_t bytes) {
        if (!bytes) return;
        auto entry = std::find_if(p.launch_ceilings.begin(), p.launch_ceilings.end(),
                                  [&](const auto& c) { return c.kernel == kernel; });
        if (entry == p.launch_ceilings.end()) {
          cudaFuncAttributes attributes{};
          gpu::check(cudaFuncGetAttributes(&attributes, kernel), "CUDA arrival attributes");
          const size_t full = size_t(p.shared_optin) > attributes.sharedSizeBytes
              ? size_t(p.shared_optin) - attributes.sharedSizeBytes : 0;
          constexpr size_t kDefault = 48 * 1024;
          entry = p.launch_ceilings.insert(entry, {kernel, kDefault > attributes.sharedSizeBytes
              ? kDefault - attributes.sharedSizeBytes : 0, full, false});
        }
        if (bytes > entry->default_bytes && !entry->installed) {
          gpu::check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          int(std::max(entry->full_bytes, bytes))),
                     "CUDA arrival shared-memory opt-in");
          entry->installed = true;
        }
      };
      if (execution.route == GpuEnsembleRoute::MemberRefill) {
        // This launch's width, layout and groups (the residency clause).
        const auto& shape = p.member_width(shots, execution.route);
        workspace.queue = shape.refill.queue; workspace.staged = shape.refill.staged;
        // The shot slots keep a cursor a member (only integer vertical instances launch them).
        const bool slots = execution.member_kernel == GpuEnsembleMemberKernel::ShotSlots ||
                           execution.member_kernel == GpuEnsembleMemberKernel::ShotWords;
        gpu::check(cudaMemsetAsync(p.member_refill_cursor.data(),0,
                                   sizeof(unsigned long long) * (slots ? size_t(members) : 1),stream),
                   "reset member task refill");
        auto launch_refill = [&]<bool GeneralK>() {
          const size_t jobs = shots * size_t(members);
          const size_t bounds = GeneralK ? jobs : shots;
          // The bound reset clears the ensemble error word (`clear`) on either cutoff;
          // the all-member entries read no bound (the K = 1 reset clears the word).
          const bool all = GeneralK && execution.all_members;
          if (all)
            initialize_member_bounds<false, Secs><<<reset_blocks(shots),128,0,stream>>>(
                p.shot_stopped.data(),int(shots),round_limit,nullptr,members,clear,secs,secs_count);
          else if (p.arrival)
            initialize_arrival_bounds<Secs><<<reset_blocks(shots),128,0,stream>>>(
                p.shot_stopped.data(),arrivals,int(shots),round_limit,clear,secs,secs_count);
          else
            initialize_member_bounds<GeneralK, Secs><<<reset_blocks(bounds),128,0,stream>>>(
                p.shot_stopped.data(),int(shots),round_limit,
                p.first_convergence_rounds.data(),members,clear,secs,secs_count);
          if constexpr (!IntegerWindow && std::is_same_v<T, float>)
            if (slots) {
              auto launch_words = [&]<bool I8>() {
                if (p.arrival) {
                  arrival_optin((const void*)member_word_arrival_kernel<T,GeneralK,CodeHistory,I8>, p.slot_shared);
                  member_word_arrival_kernel<T,GeneralK,CodeHistory,I8><<<execution.blocks,p.slot_threads,p.slot_shared,stream>>>(
                      plans,members,int(shots),p.limit,s,p.path_done.data(),p.path_rounds.data(),
                      p.shot_stopped.data(),arrivals,p.terminal_posterior.data(),
                      p.terminal_hard.data(),p.member_refill_cursor.data(),p.slot_pool.data(),p.failure_members,secs,
                      workspace.history,workspace.plane_rows);
                  return;
                }
                if constexpr (CodeHistory) arrival_optin((const void*)member_word_kernel<T,GeneralK,true,I8>, p.slot_shared);
                member_word_kernel<T,GeneralK,CodeHistory,I8><<<execution.blocks,p.slot_threads,p.slot_shared,stream>>>(
                    plans,members,int(shots),p.limit,s,p.path_done.data(),p.path_rounds.data(),
                    p.shot_stopped.data(),p.first_convergence_rounds.data(),p.terminal_posterior.data(),
                    p.terminal_hard.data(),p.member_refill_cursor.data(),p.slot_pool.data(),p.failure_members,secs,
                    workspace.history,workspace.plane_rows);
              };
              return p.gpu_options.message_bits == 8 ? launch_words.template operator()<true>()
                                                     : launch_words.template operator()<false>();
            }
          if constexpr (IntegerWindow)
            if (slots) {
              auto launch_slots = [&]<int Slots>() {
                if (p.arrival) {
                  arrival_optin((const void*)member_slot_arrival_kernel<T,GeneralK,Slots,CodeHistory>, p.slot_shared);
                  member_slot_arrival_kernel<T,GeneralK,Slots,CodeHistory><<<execution.blocks,p.slot_threads,p.slot_shared,stream>>>(
                      plans,members,int(shots),p.limit,s,p.slot_queue,p.path_done.data(),p.path_rounds.data(),
                      p.shot_stopped.data(),arrivals,p.terminal_posterior.data(),
                      p.terminal_hard.data(),p.member_refill_cursor.data(),p.slot_pool.data(),p.failure_members,secs,
                      workspace.history,workspace.plane_rows);
                  return;
                }
                if constexpr (CodeHistory) arrival_optin((const void*)member_slot_kernel<T,GeneralK,Slots,true>, p.slot_shared);
                member_slot_kernel<T,GeneralK,Slots,CodeHistory><<<execution.blocks,p.slot_threads,p.slot_shared,stream>>>(
                    plans,members,int(shots),p.limit,s,p.slot_queue,p.path_done.data(),p.path_rounds.data(),
                    p.shot_stopped.data(),p.first_convergence_rounds.data(),p.terminal_posterior.data(),
                    p.terminal_hard.data(),p.member_refill_cursor.data(),p.slot_pool.data(),p.failure_members,secs,
                    workspace.history,workspace.plane_rows);
              };
              return p.slot_q == 4 ? launch_slots.template operator()<4>() : launch_slots.template operator()<2>();
            }
          auto refill = [&]<bool EveryLayer, bool VWindow = false, bool HWindow = false>() {
            if constexpr (GeneralK && !EveryLayer) if (all) {
              constexpr bool Twin = Secs && refill_secs_twin<T,true,false,IntegerWindow,VWindow,false>;
              auto kernel = member_refill_all_kernel<T,IntegerWindow,VWindow,Twin>;
              if constexpr (CodeHistory && IntegerWindow && !Twin) kernel = member_refill_all_window_code_kernel<T,CodeBits>;
              else if constexpr (CodeHistory) kernel = member_refill_all_code_kernel<T,IntegerWindow,CodeBits,Twin>;
              arrival_optin((const void*)kernel, p.every_layer_bytes + shape.refill.bytes);
              kernel<<<std::min(shape.refill_groups,jobs),shape.threads,p.every_layer_bytes + shape.refill.bytes,stream>>>(
                  plans,p.axes.data(),members,int(shots),s,workspace,p.path_done.data(),p.path_rounds.data(),
                  p.terminal_posterior.data(),p.terminal_hard.data(),p.member_refill_cursor.data(),
                  p.failure_members,p.fold);
              return;
            }
            if (p.arrival) {
              constexpr bool Twin =
                  Secs && refill_arrival_secs_twin<T,GeneralK,EveryLayer,IntegerWindow,VWindow,HWindow>;
              auto kernel = member_refill_arrival_kernel<T,GeneralK,EveryLayer,IntegerWindow,VWindow,HWindow,Twin>;
              if constexpr (CodeHistory) kernel = member_refill_arrival_code_kernel<T,GeneralK,IntegerWindow,CodeBits,Twin>;
              arrival_optin((const void*)kernel, p.every_layer_bytes + shape.refill.bytes);
              kernel<<<
                  std::min(shape.refill_groups,jobs),shape.threads,p.every_layer_bytes + shape.refill.bytes,stream>>>(
                  plans,p.axes.data(),members,int(shots),p.limit,s,workspace,
                  p.path_done.data(),p.path_rounds.data(),p.shot_stopped.data(),arrivals,
                  p.terminal_posterior.data(),p.terminal_hard.data(),p.member_refill_cursor.data(),
                  p.failure_members,p.fold);
            } else {
              constexpr bool Twin =
                  Secs && refill_secs_twin<T,GeneralK,EveryLayer,IntegerWindow,VWindow,HWindow>;
              // The vertical window's K = 1 twin at the canonical entry's register budget (secs_capped).
              if constexpr (Twin && VWindow && !GeneralK && !EveryLayer && !IntegerWindow &&
                            !HWindow) if (shape.secs_capped(std::min(shape.refill_groups,jobs))) {
                arrival_optin((const void*)member_refill_window_secs_kernel<T>, p.every_layer_bytes + shape.refill.bytes);
                member_refill_window_secs_kernel<T><<<
                    std::min(shape.refill_groups,jobs),shape.threads,p.every_layer_bytes + shape.refill.bytes,stream>>>(
                    plans,p.axes.data(),members,int(shots),p.limit,s,workspace,
                    p.path_done.data(),p.path_rounds.data(),p.shot_stopped.data(),p.first_convergence_rounds.data(),
                    p.terminal_posterior.data(),p.terminal_hard.data(),p.member_refill_cursor.data(),
                    p.failure_members);
                return;
              }
              auto kernel = member_refill_kernel<T,GeneralK,EveryLayer,IntegerWindow,VWindow,HWindow,Twin>;
              if constexpr (CodeHistory) kernel = member_refill_code_kernel<T,GeneralK,IntegerWindow,CodeBits,Twin>;
              if constexpr (Twin || CodeHistory) arrival_optin((const void*)kernel, p.every_layer_bytes + shape.refill.bytes);
              kernel<<<
                  std::min(shape.refill_groups,jobs),shape.threads,p.every_layer_bytes + shape.refill.bytes,stream>>>(
                  plans,p.axes.data(),members,int(shots),p.limit,s,workspace,
                  p.path_done.data(),p.path_rounds.data(),p.shot_stopped.data(),p.first_convergence_rounds.data(),
                  p.terminal_posterior.data(),p.terminal_hard.data(),p.member_refill_cursor.data(),
                  p.failure_members,p.fold);
            }
          };
          if constexpr (std::is_same_v<T,float> && !IntegerWindow && !CodeHistory)
            if (execution.member_kernel == GpuEnsembleMemberKernel::NativeF32VerticalWindow) {
              if constexpr (!GeneralK)
                if (p.mixed_window()) return refill.template operator()<false,true,true>();
              return refill.template operator()<false,true>();
            }
          if constexpr (!IntegerWindow && !CodeHistory)
            if (p.every_layer) return refill.template operator()<true>();
          refill.template operator()<false>();
        };
        if (p.limit == 1) launch_refill.template operator()<false>();
        else launch_refill.template operator()<true>();
      } else if (execution.route == GpuEnsembleRoute::IndependentMembers) {
        // A one-shot launch takes the one-shot width and its own shared layout,
        // any other its width by the residency clause.
        const auto& layout = shots == 1 ? p.one_shot_shared : p.member_width(shots, execution.route).loop;
        workspace.queue = layout.queue; workspace.staged = layout.staged;
        auto launch_independent = [&]<bool GeneralK>() {
          const size_t jobs = GeneralK ? shots * size_t(members) : shots;
          // The bound reset clears the ensemble error word (`clear`) on either cutoff;
          // the all-member entries read no bound (the K = 1 reset clears the word).
          const bool all = GeneralK && execution.all_members;
          if (all)
            initialize_member_bounds<false, Secs><<<reset_blocks(shots),128,0,stream>>>(
                p.shot_stopped.data(), int(shots), round_limit, nullptr, members, clear, secs, secs_count);
          else if (p.arrival)
            initialize_arrival_bounds<Secs><<<reset_blocks(shots),128,0,stream>>>(
                p.shot_stopped.data(), arrivals, int(shots), round_limit, clear, secs, secs_count);
          else
            initialize_member_bounds<GeneralK, Secs><<<reset_blocks(jobs),128,0,stream>>>(
                p.shot_stopped.data(), int(shots), round_limit,
                p.first_convergence_rounds.data(), members, clear, secs, secs_count);
          if (const int blocks = p.cluster_blocks(shots); blocks > 1) {
            const gpu::ClusterLaunch launch(blocks, shots * size_t(members), stream);
            // A CodeHistory entry takes the size permission its plain entry took at construction, once an owner.
            const auto permit = [&](const void* kernel) {
              if constexpr (CodeHistory)
                if (blocks > 8 &&
                    std::find(p.cluster_permits.begin(), p.cluster_permits.end(), kernel) == p.cluster_permits.end()) {
                  gpu::check(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1),
                             "CUDA member cluster size permission");
                  p.cluster_permits.push_back(kernel);
                }
            };
            if constexpr (GeneralK) if (all) {
              constexpr auto kernel = member_cluster_all_kernel<T,Secs && cluster_secs_twin<T,true,false>,
                                                                CodeBits>;
              permit((const void*)kernel);
              gpu::check(cudaLaunchKernelEx(&launch.config, kernel,
                  p.plans.data(), p.axes.data(), members, s, workspace, p.path_done.data(), p.path_rounds.data()),
                  "CUDA member cluster launch");
              return;
            }
            if (p.arrival) {
              constexpr bool Twin = Secs && cluster_secs_twin<T,GeneralK,true>;
              constexpr auto kernel = member_cluster_arrival_kernel<T,GeneralK,Twin,CodeBits>;
              permit((const void*)kernel);
              gpu::check(cudaLaunchKernelEx(&launch.config, kernel,
                  p.plans.data(), p.axes.data(), members, p.limit, s, workspace,
                  p.path_done.data(), p.path_rounds.data(), p.shot_stopped.data(), arrivals),
                  "CUDA member cluster launch");
              return;
            }
            constexpr auto cluster_kernel =
                member_cluster_kernel<T,GeneralK,Secs && cluster_secs_twin<T,GeneralK,false>,CodeBits>;
            permit((const void*)cluster_kernel);
            gpu::check(cudaLaunchKernelEx(&launch.config, cluster_kernel,
                p.plans.data(), p.axes.data(), members, p.limit, s, workspace,
                p.path_done.data(), p.path_rounds.data(), p.shot_stopped.data(),
                p.first_convergence_rounds.data()), "CUDA member cluster launch");
            return;
          }
          auto loop = [&]<bool EveryLayer,bool VWindow = false,bool HWindow = false>() {
            if constexpr (GeneralK && !EveryLayer) if (all) {
              constexpr bool Twin = Secs && loop_secs_twin<T,true,false,VWindow,IntegerWindow,false>;
              auto kernel = member_loop_all_kernel<T,VWindow,IntegerWindow,Twin>;
              if constexpr (CodeHistory) kernel = member_loop_all_code_kernel<T,IntegerWindow,CodeBits,Twin>;
              arrival_optin((const void*)kernel, p.every_layer_bytes + layout.bytes);
              kernel<<<shots*members, p.member_threads(shots, execution.route), p.every_layer_bytes + layout.bytes,
                       stream>>>(plans,p.axes.data(),members,s,workspace,p.path_done.data(),p.path_rounds.data(),
                                 p.fold);
              return;
            }
            // The paired one-shot instances (Impl::paired) of the plain loop and its arrival twin.
            constexpr bool PairedShape = std::is_same_v<T,float> && !EveryLayer && !VWindow && !IntegerWindow && !HWindow &&
                                         !CodeHistory;
            const bool paired = shots == 1 && p.paired;
            if (p.arrival) {
              constexpr bool Twin = Secs &&
                  loop_arrival_secs_twin<T,GeneralK,EveryLayer,VWindow,IntegerWindow,HWindow>;
              auto kernel = member_loop_arrival_kernel<T,GeneralK,EveryLayer,VWindow,IntegerWindow,HWindow,Twin>;
              if constexpr (CodeHistory) {
                kernel = member_loop_arrival_code_kernel<T,GeneralK,IntegerWindow,CodeBits,Twin>;
                if constexpr (!IntegerWindow)
                  if (shots == 1 && p.paired_codes) kernel = member_loop_arrival_paired_code_kernel<T,GeneralK,CodeBits,Twin>;
              }
              if constexpr (PairedShape)
                if (paired) kernel = member_loop_arrival_kernel<T,GeneralK,EveryLayer,VWindow,IntegerWindow,HWindow,Twin,true>;
              arrival_optin((const void*)kernel, p.every_layer_bytes + layout.bytes);
              kernel<<<shots*members,
                  p.member_threads(shots, execution.route),
                  p.every_layer_bytes + layout.bytes,stream>>>(
                  plans,p.axes.data(),members,int(shots),p.limit,s,workspace,
                  p.path_done.data(),p.path_rounds.data(),p.shot_stopped.data(),arrivals,p.fold);
              return;
            }
            constexpr bool Twin =
                Secs && loop_secs_twin<T,GeneralK,EveryLayer,VWindow,IntegerWindow,HWindow>;
            auto kernel = member_loop_kernel<T,GeneralK,EveryLayer,VWindow,IntegerWindow,HWindow,Twin>;
            if constexpr (CodeHistory && IntegerWindow && GeneralK && Twin) kernel = member_loop_window_code_kernel<T,CodeBits>;
            else if constexpr (CodeHistory) {
              kernel = member_loop_code_kernel<T,GeneralK,IntegerWindow,CodeBits,Twin>;
              if constexpr (!IntegerWindow && !Twin)
                if (shots == 1 && p.paired_codes) kernel = member_loop_paired_code_kernel<T,GeneralK,CodeBits>;
            }
            if constexpr (PairedShape)
              if (paired) kernel = member_loop_kernel<T,GeneralK,EveryLayer,VWindow,IntegerWindow,HWindow,Twin,true>;
            if (Twin || paired || CodeHistory)
              arrival_optin((const void*)kernel, p.every_layer_bytes + layout.bytes);
            kernel<<<shots*members,
                p.member_threads(shots, execution.route),
                p.every_layer_bytes + layout.bytes,stream>>>(
                plans,p.axes.data(),members,int(shots),p.limit,s,workspace,
                p.path_done.data(),p.path_rounds.data(),p.shot_stopped.data(),
                p.first_convergence_rounds.data(),p.fold);
          };
          if constexpr (std::is_same_v<T,float> && !IntegerWindow && !CodeHistory)
            if (execution.member_kernel == GpuEnsembleMemberKernel::NativeF32VerticalWindow) {
              if constexpr (!GeneralK)
                if (p.mixed_window()) return loop.template operator()<false,true,true>();
              return loop.template operator()<false,true>();
            }
          if constexpr (!IntegerWindow && !CodeHistory)
            if (p.every_layer) return loop.template operator()<true>();
          loop.template operator()<false>();
        };
        if (p.limit == 1) launch_independent.template operator()<false>();
        else launch_independent.template operator()<true>();
      }
      // The joined finaliser's block follows its route's member width.
      const int finalizer = p.finalizer_threads(shots, p.member_threads(shots, execution.route));
      auto finalize = [&]<int Bound, bool GeneralK>() {
        auto typed = [&]<bool CaptureWork>() {
        if (execution.route == GpuEnsembleRoute::MemberRefill) {
        ensemble_terminal_kernel<T,Bound,GeneralK,CaptureWork><<<shots,finalizer,0,stream>>>(
          p.plans.data(),p.axes.data(),members,p.limit,p.failure_members,p.scores.data(),
          s,out,post,ok,it,chosen,p.values.data(),p.bytes.data(),p.quantized.data(),
          p.quantized_i8.data(),p.row_summaries.data(),p.quantized_row_summaries.data(),
          p.errors.data(),p.vertical_i8.data(),p.rows_i8.data(),logical_ptr,
          logical_ind,logical_count,p.path_done.data(),p.path_rounds.data(),
          p.fixed_scores.data(),score_out,work,p.terminal_posterior.data(),p.terminal_hard.data(),
          failed,witness,winner_posteriors,
          join_secs ? secs : nullptr,p.owners.front().device_plan().prior,join_secs,
          join_history,all,final_two);
        } else {
        // One join: its warps stride the members, and a one-shot block at the
        // member-block width keeps the warps past the cohort for publication.
        ensemble_kernel<T,Bound,GeneralK,CaptureWork><<<shots,finalizer,0,stream>>>(
          plans,p.axes.data(),members,p.limit,p.failure_members,p.scores.data(),
          s,out,post,ok,it,chosen,p.values.data(),p.bytes.data(),p.quantized.data(),
          p.quantized_i8.data(),p.row_summaries.data(),p.quantized_row_summaries.data(),
          p.errors.data(),p.vertical_i8.data(),p.rows_i8.data(),logical_ptr,
          logical_ind,logical_count,p.path_done.data(),p.path_rounds.data(),
          p.fixed_scores.data(),score_out,work,failed,witness,
          winner_posteriors,join_secs ? secs : nullptr,p.owners.front().device_plan().prior,join_secs,
          join_history,all,final_two);
        }
        };
        if (p.gpu_options.collect_statistics) typed.template operator()<true>();
        else typed.template operator()<false>();
      };
      if (p.limit == 1) {
        if (members<=16) finalize.template operator()<512,false>();
        else finalize.template operator()<1024,false>();
      } else {
        if (members<=16) finalize.template operator()<512,true>();
        else finalize.template operator()<1024,true>();
      }
      publish_failures();
      publish_secs_rows();
      gpu::check(cudaGetLastError(),"CUDA multi-block ensemble");
      return;
    }
  };
  // The plan's launches: one unless the call is larger than the workspace
  // holds, then a sequence over the same workspace, stream-ordered.
  const size_t width = logical_ptr ? size_t(logical_count) : size_t(p.n);
  const size_t members = p.owners.size();
  for (size_t first = 0; first < shots; first += execution.launch_shots) {
    const size_t count = std::min(execution.launch_shots, shots - first);
    // The shot slots are decided per launch: a short last launch below their
    // floor runs the call's own route (launch_layout reads `execution`).
    if ((execution.member_kernel == GpuEnsembleMemberKernel::ShotSlots ||
         execution.member_kernel == GpuEnsembleMemberKernel::ShotWords) && !p.slot_launch(count))
      execution = route_info(shots, false);
    auto *work = p.work_counters.data()
        ? p.work_counters.data() + first * size_t(gpu::WorkFieldCount) : nullptr;
    auto *score_out = p.capture_scores ? p.captured_scores.data() + first * members : nullptr;
    witness = physical_witness && logical_ptr ? physical_witness + first * size_t(p.n) : nullptr;
    const auto slice = [&]<bool IntegerWindow>() {
      const auto launch = [&]<bool Secs>() {
      const auto run = [&]<int CodeBits>() {
      launch_layout.template operator()<IntegerWindow, Secs, CodeBits>(s + first * size_t(p.m), out + first * width,
          post ? post + first * size_t(p.n) : nullptr, ok + first, it + first, chosen + first,
          count, work, score_out, further ? further + first * size_t(p.n) : nullptr,
          further ? further + (shots + first) * size_t(p.n) : nullptr,
          further ? further + (2 * shots + first) * size_t(p.n) : nullptr,
          first ? nullptr : p.errors.data());
      };
      if constexpr (std::is_same_v<T, float>)  // integer messages run on float32 only
        if (p.code_history)
          return p.gpu_options.message_bits == 8 ? run.template operator()<8>() : run.template operator()<16>();
      run.template operator()<0>();
      };
      if (secs) launch.template operator()<true>();
      else launch.template operator()<false>();
    };
    if constexpr (std::is_same_v<T, float>)  // integer messages run on float32 only
      if (p.integer_vertical) {
        slice.template operator()<true>();
        continue;
      }
    slice.template operator()<false>();
  }
  p.download_captured_scores(shots, stream);
}
template <class T>
void SerialScheduleEnsembleGpu<T>::batch_decode_flat(std::span<const uint8_t> s,
                                                     size_t shots,
                                                     std::span<uint8_t> out) {
  auto &p = *impl_;
  gpu::DeviceGuard guard(p.gpu_options.device_id);
  if (s.size() != gpu::checked_product(shots, p.m) ||
      out.size() != gpu::checked_product(shots, p.n))
    throw std::invalid_argument("CUDA ensemble batch shape mismatch");
  gpu::reject_overlapping_rows(s, out);
  gpu::require_binary_syndrome(s, "syndrome entries must be binary");
  // The whole-batch host publications are priced against the host's headroom
  // before any of them grows.
  const size_t growth = runtime::saturating_sum(
      runtime::vector_growth_bytes(p.host_posterior, out.size()),
      runtime::saturating_sum(runtime::vector_growth_bytes(p.host_converged, shots),
          runtime::saturating_sum(runtime::vector_growth_bytes(p.host_iterations, shots),
                                  runtime::vector_growth_bytes(p.host_selected, shots))));
  runtime::require_host_growth(
      "CUDA ensemble batch_decode_flat's posterior and selection readback", growth, shots,
      runtime::saturating_sum(runtime::saturating_bytes(p.n, sizeof(p.host_posterior[0])),
                              sizeof(p.host_converged[0]) + sizeof(p.host_iterations[0]) +
                                  sizeof(p.host_selected[0])));
  p.host_posterior.reserve(out.size());
  p.host_converged.reserve(shots);
  p.host_iterations.reserve(shots);
  p.host_selected.reserve(shots);
  p.host_posterior.resize(out.size());
  p.host_converged.resize(shots);
  p.host_iterations.resize(shots);
  p.host_selected.resize(shots);
  for (size_t base = 0; base < shots; base += p.gpu_options.chunk_shots) {
    size_t count = std::min(shots - base, p.gpu_options.chunk_shots);
    p.input.upload(s.empty() ? nullptr : s.data() + base * p.m, count * p.m,
                   p.stream);
    p.output.reserve(count * p.n);
    p.posterior.reserve(count * p.n);
    p.converged.reserve(count);
    p.iterations.reserve(count);
    p.selected.reserve(count);
    decode_device(p.input.data(), p.output.data(), p.posterior.data(),
                  p.converged.data(), p.iterations.data(), p.selected.data(),
                  count, p.stream);
    p.output.download(out.empty() ? nullptr : out.data() + base * p.n,
                      count * p.n, p.stream);
    p.posterior.download(p.host_posterior.empty()
                             ? nullptr
                             : p.host_posterior.data() + base * p.n,
                         count * p.n, p.stream);
    p.converged.download(p.host_converged.data() + base, count, p.stream);
    p.iterations.download(p.host_iterations.data() + base, count, p.stream);
    p.selected.download(p.host_selected.data() + base, count, p.stream);
    int error = 0;
    p.errors.download(&error, 1, p.stream);
    p.stream.synchronize();
    if (error)
      throw std::runtime_error(
          "serial ensemble member posterior norm or aggregate is not finite");
  }
}
template <class T>
const std::vector<uint8_t> &
SerialScheduleEnsembleGpu<T>::decode(const std::vector<uint8_t> &s) {
  impl_->decoding.resize(impl_->n);
  batch_decode_flat(s, 1, impl_->decoding);
  return impl_->decoding;
}
template <class T>
void SerialScheduleEnsembleGpu<T>::append_workspace(gpu::BufferPlan& plan, size_t shots) {
  auto& p = *impl_;
  p.visit_buffers(shots, plan);
  if (p.direct_bypass) p.owners.front().append_workspace(plan, shots);
}
template <class T>
void SerialScheduleEnsembleGpu<T>::set_before_growth(
    void (*notify)(void*) noexcept, void* context) noexcept {
  impl_->before_growth = notify;
  impl_->growth_context = context;
}
template <class T>
void SerialScheduleEnsembleGpu<T>::prepare_device(size_t shots) {
  auto& p = *impl_;
  gpu::DeviceGuard guard(p.gpu_options.device_id);
  p.reserve(shots);
  if (p.direct_bypass)
    p.owners.front().prepare_device(shots);
}
template <class T>
int SerialScheduleEnsembleGpu<T>::bit_count() const noexcept {
  return impl_->n;
}
template <class T>
int SerialScheduleEnsembleGpu<T>::check_count() const noexcept {
  return impl_->m;
}
template <class T>
size_t SerialScheduleEnsembleGpu<T>::member_count() const noexcept {
  return impl_->owners.size();
}
template <class T>
bool SerialScheduleEnsembleGpu<T>::has_further_failure_rows() const noexcept {
  return impl_->multiple_rows;
}
template <class T>
void SerialScheduleEnsembleGpu<T>::pick_cheaper_device(uint8_t* out, uint8_t* out_ok,
    const uint8_t* rows, const uint8_t* rows_ok, uint8_t* active, size_t shots,
    void* stream, bool adjacent) const {
  if (!shots) return;
  const auto& p = *impl_;
  pick_cheaper<<<unsigned(shots), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      out, out_ok, rows, rows_ok, active, shots, p.n, p.scores.data(), p.fixed_scores.data(), adjacent,
      int(ensemble_detail::failure_row_count(p.owners.size(), SerialEnsembleFailureAggregate::Both)));
  gpu::check(cudaGetLastError(), "CUDA further-row pick");
}
template <class T>
GpuEnsembleExecutionInfo SerialScheduleEnsembleGpu<T>::execution_info(size_t shots) const noexcept {
  return route_info(shots, true);
}
template <class T>
PathCapacity SerialScheduleEnsembleGpu<T>::path_capacity(size_t shots) const noexcept {
  const auto& p = *impl_;
  const int members = int(p.owners.size());
  const auto bounded = [](size_t value) { return int(std::min(value, size_t(std::numeric_limits<int>::max()))); };
  if (!shots) {
    // One member runs the direct owner, which plans no member launch and holds its one task.
    const int width = int(route_info(1, true).threads_per_member);  // a one-shot launch's member task
    if (p.direct_bypass) return make_path_capacity(1, 1, 1, PathCapacityUnit::DeviceTasks, width);
    const int blocks = p.cluster_blocks(1);
    const size_t held = blocks > 1 ? size_t(p.multiprocessors / blocks)
                                   : std::max(size_t(p.multiprocessors), p.resident_members);
    return make_path_capacity(members, members, bounded(held), PathCapacityUnit::DeviceTasks, width);
  }
  const auto info = route_info(shots, true);
  const size_t tasks = info.launch_shots * size_t(members);
  size_t held = tasks;  // the direct owner, and a member a cluster: the launch holds every task
  if (info.route == GpuEnsembleRoute::MemberRefill)
    held = info.member_kernel == GpuEnsembleMemberKernel::ShotSlots ||
           info.member_kernel == GpuEnsembleMemberKernel::ShotWords ? info.workspace_slots : info.blocks;
  else if (info.route == GpuEnsembleRoute::IndependentMembers && p.cluster_blocks(info.launch_shots) <= 1)
    held = std::max(p.resident_members, size_t(1));
  return make_path_capacity(members, bounded(tasks), bounded(held), PathCapacityUnit::DeviceTasks,
                            int(info.threads_per_member));
}
// `slots`: whether a launch the shot slots admit takes them; without them, the
// route the call's other launches keep (decode_device's short last launch).
template <class T>
GpuEnsembleExecutionInfo SerialScheduleEnsembleGpu<T>::route_info(size_t shots, bool slots) const noexcept {
  const auto& p = *impl_;
  GpuEnsembleExecutionInfo info;
  if (!shots) return info;
  const int members = int(p.owners.size());
  // Whole-cohort routes are chosen, and sized, at the plan's launch.
  const size_t launch = p.direct_bypass ? shots : p.launch_shots(shots);
  info.launch_shots = launch;
  info.blocks = info.workspace_slots = launch;
  if (p.direct_bypass) {
    info.route = GpuEnsembleRoute::Direct;
    // The member's own launch: a few-shot chunk on thread-block clusters when
    // they fit (GpuBpStagingInfo::cluster_blocks), a small launch at its widest
    // block, else the configured width.
    const auto staging = p.owners.front().staging_info();
    info.blocks = shots * size_t(staging.cluster_blocks(shots));
    info.threads_per_block = info.threads_per_member =
        staging.launch_threads(shots, p.gpu_options.cooperative_threads);
  } else if (slots && p.slot_launch(launch)) {
    info.route = GpuEnsembleRoute::MemberRefill;
    info.member_kernel = p.slot_words ? GpuEnsembleMemberKernel::ShotWords : GpuEnsembleMemberKernel::ShotSlots;
    info.blocks = p.slot_groups;
    info.workspace_slots = p.slot_groups * size_t(p.slot_q);
    info.workspace_slot_unit = "path";
    info.threads_per_block = p.slot_threads;
    info.threads_per_member = p.slot_threads / p.slot_q;
    info.finalizer_threads = p.finalizer_threads(launch, p.slot_threads);
  } else if (p.refill_members(shots)) {
    info.route = GpuEnsembleRoute::MemberRefill;
    const auto& shape = p.member_width(launch, info.route);
    info.blocks = std::min(shape.refill_groups, launch * size_t(members));
    info.workspace_slots = std::max(size_t(members),p.member_refill_capacity);
    info.workspace_slot_unit = "member";
    info.threads_per_block = info.threads_per_member = shape.threads;
    info.finalizer_threads = p.finalizer_threads(launch, shape.threads);
    if (!p.arrival) {
      info.secs_uncapped_resident = shape.secs_uncapped_resident;
      if (shape.secs_capped(info.blocks)) info.member_register_cap = kWindowSecsRegisters;
    }
  } else {
    info.blocks = launch * size_t(members);
    info.route = GpuEnsembleRoute::IndependentMembers;
    const int width = p.member_threads(launch, info.route);
    info.threads_per_block = info.threads_per_member = width;
    info.finalizer_threads = p.finalizer_threads(launch, width);
    if (const int blocks = p.cluster_blocks(launch); blocks > 1) {
      // A member a cluster: blocks of the cluster width sharing the member's lanes.
      info.blocks = launch * size_t(members) * size_t(blocks);
      info.threads_per_block = gpu::kBpClusterBlockThreads;
      info.threads_per_member = blocks * gpu::kBpClusterBlockThreads;
    }
  }
  if (p.native_v_window(info.route))
    info.member_kernel = GpuEnsembleMemberKernel::NativeF32VerticalWindow;
  if (p.arrival) info.member_cutoff = "arrival";
  info.all_members = p.all_members && info.member_kernel != GpuEnsembleMemberKernel::ShotSlots &&
                     info.member_kernel != GpuEnsembleMemberKernel::ShotWords;
  info.paired_rows = info.route == GpuEnsembleRoute::IndependentMembers && launch == 1 &&
                     (p.paired || (p.paired_codes && p.code_history && (p.arrival || !p.secs || p.limit == 1))) &&
                     p.cluster_blocks(launch) <= 1 && !info.all_members;
  return info;
}
template <class T>
void SerialScheduleEnsembleGpu<T>::prepare_history() {
  auto& p = *impl_;
  const size_t members = p.owners.size();
  // A resolved Combined: no second row, and the SECS row published.
  if (members > 2 && !p.multiple_rows && p.secs)
    throw std::invalid_argument("llr_history='round_minimum' builds the first-two failure row; "
                                "failure_aggregate='combined' has none: use 'first_two' or 'both'");
  if (p.direct_bypass) p.owners.front().prepare_history();
  p.round_history = true;
  p.code_history = p.gpu_options.message_bits != 0 && !p.direct_bypass;
  // The planes are a shot's state too: the plan re-runs with them, on the
  // routes construction prepared (a call above a smaller whole launch splits).
  p.refill_absent = !p.refill_prepared();
  if (!p.direct_bypass) p.plan_workspace(p.gpu_options.chunk_shots);
}
template <class T>
std::vector<std::string> SerialScheduleEnsembleGpu<T>::effective_order_fingerprints() const {
  std::vector<std::string> result;
  result.reserve(impl_->owners.size());
  for (const auto& owner : impl_->owners) result.push_back(owner.effective_order_fingerprint());
  return result;
}
template <class T>
size_t SerialScheduleEnsembleGpu<T>::device_workspace_bytes() const noexcept {
  const auto &p = *impl_;
  return (p.direct_bypass ? p.owners.front().device_workspace_bytes() : 0) +
         p.path_rounds.bytes() + p.path_done.bytes() + p.shot_stopped.bytes() + p.work_counters.bytes() +
         p.first_convergence_rounds.bytes() + p.arrival_counts.bytes() +
         p.member_refill_cursor.bytes() + p.terminal_posterior.bytes() + p.terminal_hard.bytes() +
         p.slot_pool.bytes() + p.secs_sums.bytes() + p.history_planes.bytes() +
         p.failed_rows.bytes() +
         p.values.bytes() + p.bytes.bytes() + p.quantized.bytes() +
         p.quantized_i8.bytes() + p.vertical_i8.bytes() + p.rows_i8.bytes() +
         p.row_summaries.bytes() +
         p.quantized_row_summaries.bytes() + p.posterior.bytes() +
         p.input.bytes() + p.output.bytes() + p.converged.bytes() +
         p.iterations.bytes() + p.selected.bytes() + p.errors.bytes();
}
template <class T>
typename SerialScheduleEnsembleGpu<T>::WorkspacePlan
SerialScheduleEnsembleGpu<T>::workspace_plan() const noexcept {
  const auto& p = *impl_;
  if (p.direct_bypass) return {};
  return {p.workspace_budget, p.whole_shots, p.refill_shots,
          p.refill_shots ? p.member_refill_capacity : 0, p.state_bytes(p.owners.size()),
          p.resident_members, p.shot_io_bytes()};
}
template <class T>
size_t SerialScheduleEnsembleGpu<T>::plan_whole_cohort(size_t limit) {
  auto& p = *impl_;
  if (p.direct_bypass) return p.gpu_options.chunk_shots;
  size_t chunk = std::bit_floor(limit);
  for (; chunk > p.gpu_options.chunk_shots; chunk /= 2) {
    p.plan_workspace(chunk, false);
    if (p.whole_shots == chunk) break;
  }
  p.gpu_options.chunk_shots = chunk = std::max(chunk, p.gpu_options.chunk_shots);
  p.plan_workspace(chunk);
  return chunk;
}
template <class T>
size_t SerialScheduleEnsembleGpu<T>::device_score_table_bytes() const noexcept {
  return impl_->scores.bytes() + impl_->fixed_scores.bytes();
}
template <class T>
const int *SerialScheduleEnsembleGpu<T>::device_error() const noexcept {
  return impl_->errors.data();
}
template <class T>
const gpu::WorkCount* SerialScheduleEnsembleGpu<T>::device_work_counters() const noexcept {
  return impl_->work_counters.data();
}
template <class T>
const std::vector<T> &
SerialScheduleEnsembleGpu<T>::batch_posteriors() const noexcept {
  return impl_->host_posterior;
}
template <class T>
const std::vector<uint8_t> &
SerialScheduleEnsembleGpu<T>::batch_converged() const noexcept {
  return impl_->host_converged;
}
template <class T>
const std::vector<int> &
SerialScheduleEnsembleGpu<T>::batch_iterations() const noexcept {
  return impl_->host_iterations;
}
// Witness seam. Off by default and never enabled by a decoding call, so a
// production launch passes a null pointer and the kernel stores nothing.
template <class T>
void SerialScheduleEnsembleGpu<T>::capture_candidate_scores(size_t shots) {
  auto &p = *impl_;
  gpu::DeviceGuard guard(p.gpu_options.device_id);
  const size_t slots = gpu::checked_product(shots, p.owners.size());
  auto reserve = p.growth_reserver();
  reserve(p.captured_scores, slots);
  p.host_captured_scores.assign(slots, 0);
  p.capture_scores = true;
}
// The per-candidate score payload of the last decode: the int64 score under
// Integer, the double's own bit pattern under Double, so one comparison
// covers both rules.
template <class T>
const std::vector<long long> &
SerialScheduleEnsembleGpu<T>::candidate_scores() const noexcept {
  return impl_->host_captured_scores;
}
template <class T>
const std::vector<int> &
SerialScheduleEnsembleGpu<T>::batch_selected_members() const noexcept {
  return impl_->host_selected;
}
template void gpu::validate_ensemble_configuration<float>(
    const std::vector<SerialEnsembleMember>&, const BpOptions<float>&,
    int, const GpuOptions&,
    SerialEnsembleScoreArithmetic, std::span<const float>, std::span<const float>);
template void gpu::validate_ensemble_configuration<double>(
    const std::vector<SerialEnsembleMember>&, const BpOptions<double>&,
    int, const GpuOptions&,
    SerialEnsembleScoreArithmetic, std::span<const double>, std::span<const double>);
template class SerialScheduleEnsembleGpu<float>;
template class SerialScheduleEnsembleGpu<double>;
} // namespace ldpc

#ifdef LDPC_CUDA_ENSEMBLE_TEST
#include "ensemble_finalizer_test.inc"
#endif
