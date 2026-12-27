// bp_repair_pipeline.hpp
//
// The driver of BP with order-0 repair in which BP decodes many shots at once, one in each vector lane. It runs BP over
// blocks of shots, hands the posterior of each failed shot to a repair solver, and owns the workers, the output, the
// counters and the memory. BpSimdLsdDecoder and BpSimdOsdDecoder are its two public forms, with BpSimdRepairSurface (at
// the bottom) as their common read-backs.
//
// - The class is protected in ldpc::detail and reached only through those two headers. Never name it in ldpc.hpp.
// - A failed shot hands over its last posterior or, with llr_history = RoundMinimum, its round-minimum plane of codes,
//   which every BP route keeps. The rounding error of the priors is added back; a channel update recomputes it.
// - An exception stays inside its worker, and the lowest failing shot is reported.
// - No check runs a second time. The rows of a caller are checked to be binary once, in run_batch_any(). The proof
//   H * c == s after a repair is in debug builds only.
// - The number of shots a worker claims is set in block_size(). Worker clones are kept between calls and their number
//   is bounded by the shots at hand.

#ifndef LDPC_DECODERS_PIPELINES_BP_REPAIR_PIPELINE_HPP
#define LDPC_DECODERS_PIPELINES_BP_REPAIR_PIPELINE_HPP

#include "../bp/cpu/simd/bp_simd_decoder.hpp"
#include "../core/llr_history.hpp"
#include "../core/detail/batch_shot_failure.hpp"
#include "../core/detail/flat_rows.hpp"
#include "../core/detail/packed_byte_codec.hpp"
#include "../core/detail/smt_worker_rule.hpp"
#include "../core/logical_observables.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc {
namespace detail {

// `RepairPolicy` (order0_policy.hpp) holds the solver. BP reads the caller's rows, the engine writes solved rows straight into
// the caller's block (physical or logical), and the dense reliabilities of a failed shot go to the policy's `solve()`, whose
// row is copied out.
//
// The `diagnostics` of a worker (native width, nonzero shots) are counted once a claimed block and published through the
// last_batch_* read-backs.
template <typename T, typename RepairPolicy>
class BpRepairPipeline {
protected:
    using RepairOptions = typename RepairPolicy::Options;
    BpRepairPipeline(
        const PCM& pcm,
        const std::vector<double>& channel,
        bool channel_is_llrs,
        int max_iterations,
        int frac_bits,
        double min_sum_offset,
        int syndrome_check_interval,
        int quant_mag_bits,
        double min_sum_normalization,
        RepairOptions repair_options,
        BpSchedule schedule,
        LlrHistoryMode llr_history = LlrHistoryMode::Final)
        : bp_(pcm, channel, channel_is_llrs, max_iterations, frac_bits,
              min_sum_offset, syndrome_check_interval, quant_mag_bits,
              min_sum_normalization, schedule),
          pcm_(&bp_.immutable_pcm()),
          repair_(*pcm_, repair_options, channel, channel_is_llrs) {
        // The round-minimum history (llr_history = RoundMinimum): every BP
        // route (the cross-shot streams, the edge rows of one shot and the
        // scalar references) keeps each shot's plane of codes
        // (EngineArgs::history_out), and a failed shot hands over
        // dequantise(min code) + prior_residual, the residual being constant
        // per column, so it commutes with the minimum.
        if (llr_history != LlrHistoryMode::Final &&
            llr_history != LlrHistoryMode::RoundMinimum) {
            LDPC_THROW("llr_history must be Final or RoundMinimum");
        }
        round_history_ = llr_history == LlrHistoryMode::RoundMinimum;
        output_.assign(output_columns(false), 0U);
        if (round_history_) {
            single_shot_history_.assign(
                static_cast<std::size_t>(pcm_->bit_count), T(0));
        }
        single_shot_llrs_.assign(
            static_cast<std::size_t>(pcm_->bit_count), 0.0);
        prior_residual_.resize(bp_.channel_llrs_master().size());
        refresh_prior_residual();
    }

    // The prior residual, master prior minus its dequantised code, rewritten
    // in place from the BP stage's current channel (sized at construction, so
    // it allocates nothing).
    void refresh_prior_residual() noexcept {
        const auto& master = bp_.channel_llrs_master();
        const auto& quantised = bp_.channel_llrs_quantized();
        for (std::size_t bit = 0; bit < master.size(); ++bit) {
            prior_residual_[bit] = master[bit] - bp_.dequantize(quantised[bit]);
        }
    }

    // The channel updates: the BP stage's own setters, exactly what the
    // constructor runs (the rank-preserving quantiser; a refused channel
    // changes nothing), then the prior residual the repair rows restore. The
    // identity solvers hold no channel of their own (the
    // OSD-0 policy's construction-time priors are never read by an order-0
    // solve) except the refinement's prior weights while its count is
    // positive: those are built from the argument before BP takes it,
    // installed after, and the worker clones that copied the old ones are
    // released, as a float pipeline's channel update releases its clones.
    // Otherwise the worker slots clone only the solver and read the owner's
    // priors, so they stay. The published posterior is withdrawn.
    void update_channel(const std::vector<double>& channel, bool is_llrs) {
        std::shared_ptr<const std::vector<std::int64_t>> refine;
        if constexpr (requires { repair_.refine_weights(channel, is_llrs); }) {
            refine = repair_.refine_weights(channel, is_llrs);
        }
        if (is_llrs) {
            bp_.set_channel_llrs(channel);
        } else {
            bp_.set_channel_probs(channel);
        }
        refresh_prior_residual();
        if constexpr (requires { repair_.install_refine(refine); }) {
            if (refine) {
                repair_.install_refine(std::move(refine));
                worker_pool_.clear();
            }
        }
        posterior_published_ = false;
    }

    LlrHistoryMode llr_history() const noexcept {
        return round_history_ ? LlrHistoryMode::RoundMinimum
                              : LlrHistoryMode::Final;
    }

    // Repair solves the most recent public call attempted, single shot or
    // batch: each counted before its solve, so a solve that raises counts,
    // and published before the call raises. Zero after construction.
    std::uint64_t last_repair_invocations() const noexcept {
        return last_repair_invocations_;
    }
    // BP's dequantised posterior LLRs of the most recent public single-shot
    // call. Empty after construction, a channel update, a batch, and a call
    // that raised.
    std::vector<double> published_posterior() const {
        return posterior_published_ ? bp_.decoding_llrs() : std::vector<double>{};
    }

    // Width of one syndrome row, and of one published row: a correction or its logical flips.
    std::size_t input_checks() const noexcept {
        return static_cast<std::size_t>(pcm_->check_count);
    }
    std::size_t output_columns(bool logical) const noexcept {
        return static_cast<std::size_t>(
            logical ? repair_.logical_observable_count() : pcm_->bit_count);
    }

    void set_logical_observables(const PCM& logical_pcm) {
        bp_.set_logical_observables(logical_pcm);
        repair_.set_logical_observables(logical_pcm);
        logical_output_.assign(
            static_cast<std::size_t>(logical_pcm.check_count), 0U);
        worker_pool_.clear();
    }
    void set_logical_observables(const PCM& logical_pcm, bool logical_only) {
        set_logical_observables(logical_pcm);
        logical_only_ = logical_only;
    }
    // The output mode the binding's decode/batch_decode read, as on the
    // maintained families: logical output when set and observables exist.
    bool get_logical_only() const noexcept { return logical_only_; }
    void set_logical_only(bool enabled) noexcept { logical_only_ = enabled; }

    void clear_logical_observables() {
        bp_.clear_logical_observables();
        repair_.clear_logical_observables();
        logical_output_.clear();
        worker_pool_.clear();
    }

    // The batch witnesses every flat entry clears first: the BP failure count
    // and the stage-one provenance (non-trivial shots, native vector width).
    // An owner that validates its own arguments before
    // entering the driver clears them here first, so a rejected call leaves
    // no previous witness behind.
    void reset_batch_witness() noexcept {
        last_batch_team_narrowing_ = {};
        last_batch_bp_failed_shots_ = 0;
        last_repair_invocations_ = 0;
        posterior_published_ = false;
        bp_.last_batch_nontrivial_shots_ = 0;
        bp_.last_batch_native_vector_bytes_ = 0;
    }
    std::size_t last_batch_nontrivial_shots() const noexcept {
        return bp_.last_batch_nontrivial_shots_;
    }
    std::size_t last_batch_native_vector_bytes() const noexcept {
        return bp_.last_batch_native_vector_bytes_;
    }

    bool has_logical_observables() const noexcept {
        return bp_.has_logical_observables();
    }
    int logical_observable_count() const noexcept {
        return bp_.logical_observable_count();
    }
    bool last_converged() const noexcept { return last_converged_; }
    bool last_bp_converged() const noexcept { return last_bp_converged_; }
    int last_iters() const noexcept { return last_iters_; }
    const BpSimdDecoder<T>& bp() const noexcept { return bp_; }
    bool prepared_batch_per_shot_route(std::size_t shots, int num_threads) const {
        const int threads = detail::one_worker_a_core(resolve_thread_count(num_threads));
        if (bp_.worker_share_per_shot(shots, threads)) {
            // Affinity and the repair budget can narrow the team. The
            // first claim is the largest the BP stage receives.
            const int workers = std::min(worker_pool_.target(shots, threads), budget_workers());
            const auto claims = ClaimGeometry::parallel(shots, workers, 1, balance_block_size());
            shots = claims.chunk(shots, workers);
        }
        return bp_.prepared_per_shot_route(shots);
    }
    // The kernel plan of a flat batch of `shots` shots called with `num_threads`.
    const runtime::RouteKernelPlan& prepared_batch_plan(std::size_t shots, int num_threads) const {
        const int target = worker_pool_.target(shots, detail::one_worker_a_core(resolve_thread_count(num_threads)));
        return batch_plan(std::min(ClaimGeometry::worker_target(shots, target, tile_shots()), budget_workers()));
    }
    // The pipeline's `backend=` cap is the BP stage's: every batch worker and
    // the single-shot route read the one stage-one executor plan, so capping
    // that plan caps every BP vector route here. The repair tail is exact
    // double-precision GF(2). The worker slots, whose blocks have the width of
    // the plan, are released.
    void set_backend_request(const char* request) {
        bp_.set_backend_request(request);
        worker_pool_.clear();
    }
    const char* backend_request_name() const noexcept {
        return bp_.backend_request_name();
    }
    BpSchedule get_schedule() const noexcept { return bp_.get_schedule(); }
    const char* vertical_backend() const { return bp_.vertical_backend(); }
    const char* single_shot_backend() const {
        return bp_.single_shot_backend();
    }
    int bit_count() const noexcept { return pcm_->bit_count; }
    int check_count() const noexcept { return pcm_->check_count; }
    const RepairOptions& repair_options() const noexcept {
        return repair_.options();
    }

    // The configured clone-pool byte budget, as
    // given: 0 is the scaled default.
    std::size_t repair_pool_budget_bytes() const noexcept {
        return repair_options().repair_pool_budget_bytes;
    }
    // The sentence the last admission declined by when its retained-memory
    // budget priced fewer clones than the call asked for; empty when it did
    // not.
    const char* batch_worker_budget_decline_reason() const noexcept {
        return batch_worker_budget_decline_reason_;
    }
    // The narrowing record of the last batch (runtime::TeamNarrowing): set
    // when the pool's byte budget admitted fewer workers than the call asked
    // for (zero slots: the caller alone), empty otherwise.
    const runtime::TeamNarrowing& last_batch_team_narrowing() const noexcept {
        return last_batch_team_narrowing_;
    }

    int batch_worker_pool_size() const noexcept {
        return worker_pool_.constructed();
    }
    int batch_worker_active_workers() const noexcept {
        return worker_pool_.active();
    }
    std::uint64_t batch_worker_pool_growth_count() const noexcept {
        return worker_pool_.growth_events();
    }
    int batch_worker_pool_cap() const noexcept { return worker_pool_.cap(); }
    std::uint64_t last_batch_bp_failed_shots() const noexcept {
        return last_batch_bp_failed_shots_;
    }

#ifdef LDPC_DIRECT_SIMD_POOL_TESTING
    void set_batch_test_failure_shot(std::int64_t shot) noexcept {
        batch_test_failure_shot_ = shot;
    }
    void set_batch_test_failure_shots(std::vector<std::int64_t> shots) {
        batch_test_failure_shots_ = std::move(shots);
    }
    std::size_t single_shot_llr_scratch_capacity() const noexcept {
        return single_shot_llrs_.capacity();
    }
#endif

    const std::vector<std::uint8_t>& decode(
        const std::vector<std::uint8_t>& syndrome) {
        last_repair_invocations_ = 0;
        posterior_published_ = false;
        const auto prepared = prepare_syndrome(syndrome);
        run_one(syndrome, prepared.nonzero, output_, false);
        posterior_published_ = true;
        return output_;
    }

    const std::vector<std::uint8_t>& decode_logical(
        const std::vector<std::uint8_t>& syndrome) {
        last_repair_invocations_ = 0;
        posterior_published_ = false;
        // Configuration preflight precedes syndrome validation throughout the
        // BP family, and must not advance any per-shot state on failure.
        if (!repair_.has_logical_observables()) {
            LDPC_THROW(kLogicalObservablesNotSetReason);
        }
        const auto prepared = prepare_syndrome(syndrome);
        run_one(syndrome, prepared.nonzero, logical_output_, true);
        posterior_published_ = true;
        return logical_output_;
    }

    void batch_decode_flat(const std::uint8_t* syndromes,
                           std::size_t shots,
                           std::uint8_t* out,
                           int* iters_out,
                           int num_threads) {
        run_batch(syndromes, shots, out, output_columns(false), iters_out,
                  num_threads, false);
    }

    void batch_decode_logical_flat(const std::uint8_t* syndromes,
                                   std::size_t shots,
                                   std::uint8_t* out_logical,
                                   int* iters_out,
                                   int num_threads) {
        if (!repair_.has_logical_observables()) {
            LDPC_THROW(kLogicalObservablesNotSetReason);
        }
        run_batch(syndromes, shots, out_logical, output_columns(true),
                  iters_out, num_threads, true);
    }

    void batch_decode_flat_packed(const std::uint8_t* syndromes,
                                  std::size_t packed_stride,
                                  std::size_t shots,
                                  std::uint8_t* out,
                                  int* iters_out,
                                  int num_threads) {
        validate_packed_stride(packed_stride);
        run_batch_any(syndromes, packed_stride, true, shots, out,
                      output_columns(false), iters_out, num_threads, false);
    }

    void batch_decode_logical_flat_packed(
        const std::uint8_t* syndromes,
        std::size_t packed_stride,
        std::size_t shots,
        std::uint8_t* out_logical,
        int* iters_out,
        int num_threads) {
        if (!repair_.has_logical_observables()) {
            LDPC_THROW(kLogicalObservablesNotSetReason);
        }
        validate_packed_stride(packed_stride);
        run_batch_any(syndromes, packed_stride, true, shots, out_logical,
                      output_columns(true), iters_out, num_threads, true);
    }

    std::size_t batch_worker_retained_bytes() const noexcept {
        // The owner solver and its construction-sized posterior hand-off are
        // retained even before the first batch worker is requested.
        std::size_t bytes = retained_ceiling_add(
            repair_.retained_bytes(),
            retained_ceiling_mul(single_shot_llrs_.capacity(),
                                 sizeof(double)));
        bytes = retained_ceiling_add(
            bytes, caller_scratch_.retained_bytes());
        bytes = retained_ceiling_add(
            bytes, worker_pool_.retained_bytes());
        return bytes;
    }

    std::size_t batch_worker_retained_byte_ceiling() const noexcept {
        const std::size_t block = block_size();
        const std::size_t bit_count =
            static_cast<std::size_t>(pcm_->bit_count);
        const std::size_t check_count =
            static_cast<std::size_t>(pcm_->check_count);
        const std::size_t scratch = worker_scratch_heap_byte_ceiling(
            block, bit_count, check_count, bp_.interframe_workspace_bytes());
        const std::size_t per_slot = retained_ceiling_add(slot_repair_byte_ceiling(), scratch);
        // The configured owner keeps its own retention, priced as such.
        const std::size_t owner = retained_ceiling_add(
            retained_ceiling_add(
                repair_.retained_byte_ceiling(),
                retained_ceiling_mul(single_shot_llrs_.capacity(),
                                     sizeof(double))),
            // The serial-owner fallback retains one batch scratch block
            // outside the additional clone pool.
            scratch);
        // The resolved figure: reporting the floor here would
        // contradict the pool below, which admits against the scaled budget.
        return worker_pool_.budgeted_total_retained_byte_ceiling_resolved(
            owner, repair_options().repair_pool_budget_bytes, per_slot);
    }

    void validate_packed_stride(std::size_t packed_stride) const {
        const std::size_t min_stride = (input_checks() + 7) / 8;
        if (packed_stride < min_stride) {
            LDPC_THROW(
                "packed syndrome stride smaller than (check_count+7)/8");
        }
    }

    // The rows are checked and classified here, once. A block that the caller
    // has classified (FlatBatchAccess::with_classified) is not walked again, and
    // one lent as binary (with_binary_rows) is only classified. Packed rows have
    // nothing to check.
    void run_batch_any(const std::uint8_t* syndromes,
                       std::size_t syndrome_stride,
                       bool packed,
                       std::size_t shots,
                       std::uint8_t* out,
                       std::size_t out_width,
                       int* iters_out,
                       int num_threads,
                       bool logical,
                       BatchSatisfaction satisfaction = {},
                       std::uint64_t* repair_invocations = nullptr) {
        if (repair_invocations) *repair_invocations = 0;
        reset_batch_witness();
        if (logical && !bp_.has_logical_observables()) {
            LDPC_THROW(kLogicalObservablesNotSetReason);
        }
        std::uint8_t empty_syndrome_byte = 0;
        std::uint8_t empty_output_byte = 0;
        if (shots != 0 && syndromes == nullptr) {
            if (input_checks() != 0) {
                LDPC_THROW("direct SIMD batch syndrome pointer is null");
            }
            syndromes = &empty_syndrome_byte;
        }
        if (shots != 0 && out == nullptr) {
            if (out_width != 0) {
                LDPC_THROW("direct SIMD batch output pointer is null");
            }
            out = &empty_output_byte;
        }
        // Call-scoped (the pool rule): the batch's zero classification lives
        // for this call only and is released on every exit. A parent that
        // already classified this exact block lends its answer instead.
        const syndrome_detail::ZeroSyndromeClassification* classification =
            &batch_classification_;
        const ScopeExit release_classification(
            [this]() noexcept { batch_classification_.release(); });
        if (!packed) {
            const SyndromeRowsView rows = make_syndrome_rows(
                syndromes, syndrome_stride, shots, input_checks());
            syndrome_detail::reject_output_overlap(
                rows, MutableRowsView{out, out_width, shots, out_width},
                "syndrome and output blocks must not overlap");
            if (const auto* parent = prevalidated_batch_.classification(rows)) {
                classification = parent;
            } else {
                // A block lent as binary (a window's rows) is only classified.
                syndrome_detail::validate_batch(
                    rows, static_cast<int>(input_checks()),
                    &batch_classification_, prevalidated_batch_.binary(rows));
            }
        }
        if (shots == 0) {
            worker_pool_.deactivate();
            return;
        }

        // One worker a core.
        const int requested_threads = detail::one_worker_a_core(resolve_thread_count(num_threads));
        // A call whose share per worker is below the BP stage's per-shot
        // crossover is cut into those shares, one shot at a time on each
        // worker's own workspace, and no claim needs to fill a tile.
        const bool worker_shares = bp_.worker_share_per_shot(shots, requested_threads);
        const std::size_t claim_width = worker_shares ? 1 : tile_shots();
        const int pooled_threads = prepare_tls(requested_threads, shots, claim_width);
        const int threads = std::max(1, pooled_threads);
        const runtime::RouteKernelPlan& kernel_plan = batch_plan(threads);
        const std::size_t bit_count =
            static_cast<std::size_t>(pcm_->bit_count);
        const std::size_t check_count =
            static_cast<std::size_t>(pcm_->check_count);
        // One worker on a whole-claim lane takes full block_size() claims
        // with no guided shrinking (block_size() below).
        const bool whole_claims = threads == 1 && one_worker_whole_claims();
        // Recompute after complete per-slot memory admission. A declined
        // parallel request uses the exact one-worker claim geometry.
        const ClaimGeometry geometry =
            threads > 1
                ? ClaimGeometry::parallel(shots, threads, claim_width,
                                          balance_block_size())
                : ClaimGeometry{};
        const std::size_t block =
            threads > 1
                ? geometry.block
                : (whole_claims
                       ? block_size()
                       : std::min(balance_block_size(),
                                  std::max<std::size_t>(128, shots / 4 + 1)));

        // Shared stage workspaces can be lent only when claims cannot overlap.
        // Multiworker admission already caps the team by the aligned grain.
        const bool one_claim = threads == 1;
        std::atomic<std::size_t> next_block{0};
        BatchShotFailure failure;
        std::vector<std::uint8_t> thread_failed(
            static_cast<std::size_t>(threads), 0U);
        std::vector<std::uint64_t> thread_bp_failed(
            static_cast<std::size_t>(threads), 0U);
        std::vector<std::uint64_t> thread_repairs(
            static_cast<std::size_t>(threads), 0U);
        const auto claim = [&next_block, threads, whole_claims,
                            block, geometry](std::size_t count)
            -> std::pair<std::size_t, std::size_t> {
            std::size_t begin = next_block.load(std::memory_order_relaxed);
            for (;;) {
                if (begin >= count) {
                    return {count, 0};
                }
                const std::size_t remaining = count - begin;
                const std::size_t chunk =
                    threads > 1
                        ? geometry.chunk(remaining, threads)
                        : std::min(remaining,
                                   whole_claims
                                       ? block
                                       : std::min(block, std::max<std::size_t>(
                                                             128, remaining / 2)));
                if (next_block.compare_exchange_weak(
                        begin, begin + chunk, std::memory_order_relaxed)) {
                    return {begin, chunk};
                }
            }
        };

        // Every requested slot is reset before the team opens: the runtime
        // may grant fewer workers than requested, and every requested slot
        // is reduced below.
        for (int thread = 0; thread < threads; ++thread) {
            (pooled_threads == 0
                 ? caller_scratch_
                 : worker_pool_[static_cast<std::size_t>(thread)].scratch)
                .diagnostics.reset();
        }
        const auto run_worker = [&](int thread) {
            RepairPolicy& repair =
                pooled_threads == 0
                    ? repair_
                    : worker_pool_[static_cast<std::size_t>(thread)].repair;
            WorkerScratch& scratch =
                pooled_threads == 0
                    ? caller_scratch_
                    : worker_pool_[static_cast<std::size_t>(thread)].scratch;

            for (;;) {
                const auto claimed = claim(shots);
                const std::size_t block_begin = claimed.first, block_shots = claimed.second;
                if (block_shots == 0) {
                    break;
                }

                bool engine_completed = false;
                run_contained(
                    failure, static_cast<std::int64_t>(block_begin), [&]() {
                        // The zero-target precheck compacts this prefix in
                        // place, so restore canonical block-relative IDs for
                        // every claim and every warm call.
                        std::iota(
                            scratch.ids.begin(),
                            scratch.ids.begin() +
                                static_cast<std::vector<int>::difference_type>(
                                    block_shots),
                            0);
                        bpsimd::EngineArgs<T> args =
                            logical ? bp_.logical_engine_args()
                                    : bp_.engine_args();
                        args.syndromes =
                            syndromes + block_begin * syndrome_stride;
                        args.syndrome_stride = syndrome_stride;
                        args.syndromes_packed = packed;
                        args.shot_is_nonzero = !packed && classification->flags() != nullptr
                            ? classification->flags() + block_begin : nullptr;
                        args.kernel_plan = &kernel_plan;
                        args.shot_ids = scratch.ids.data();
                        args.shot_count = static_cast<int>(block_shots);
                        args.shot_id_scratch = scratch.ids.data();
                        args.shot_id_scratch_capacity =
                            static_cast<int>(scratch.ids.size());
                        args.interframe_workspace =
                            scratch.interframe.data() != nullptr
                                ? &scratch.interframe
                                : nullptr;
                        args.out = out + block_begin * out_width;
                        args.out_stride = out_width;
                        args.publish_output_only_converged = true;
                        args.iters_out = scratch.iters.data();
                        args.converged_out = scratch.converged.data();
                        args.posteriors_out = scratch.post.get();
                        args.posterior_stride = bit_count;
                        args.posteriors_only_failed = true;
                        // The round-minimum history: every route folds the
                        // shot's plane and writes a failed shot's row beside
                        // its posterior row.
                        const bool per_shot = one_claim || worker_shares;
                        if (round_history_) {
                            std::fill_n(scratch.history_written.begin(),
                                        block_shots, std::uint8_t{0});
                            args.history_out = scratch.history.data();
                            args.history_written =
                                scratch.history_written.data();
                            args.history_lanes = scratch.history_lanes.data();
                            args.history_lanes_capacity =
                                scratch.history_lanes.size();
                        }
                        bp_.run_engine_observed(
                            args, &scratch.diagnostics,
                            !per_shot ? nullptr
                                      : one_claim ? &bp_.scalar_ws_ : &scratch.shot_ws,
                            per_shot ? &bp_.vertical_ws_ : nullptr);
                        engine_completed = true;
                    });
                if (!engine_completed) {
                    continue;
                }

                for (std::size_t shot = 0; shot < block_shots; ++shot) {
                    if (scratch.converged[shot] == 0) {
                        ++thread_bp_failed[static_cast<std::size_t>(thread)];
                    }
                }

                for (std::size_t block_shot = 0; block_shot < block_shots;
                     ++block_shot) {
                    const std::size_t shot = block_begin + block_shot;
                    run_contained(
                        failure, static_cast<std::int64_t>(shot), [&]() {
#ifdef LDPC_DIRECT_SIMD_POOL_TESTING
                            if (static_cast<std::int64_t>(shot) ==
                                    batch_test_failure_shot_ ||
                                std::find(batch_test_failure_shots_.begin(),
                                          batch_test_failure_shots_.end(),
                                          static_cast<std::int64_t>(shot)) !=
                                    batch_test_failure_shots_.end()) {
                                LDPC_THROW(
                                    std::string("injected direct SIMD BP+") +
                                    RepairPolicy::name() +
                                    " batch failure at shot " +
                                    std::to_string(shot));
                            }
#endif
                            std::uint8_t* output_row =
                                out + shot * out_width;
                            if (iters_out != nullptr) {
                                iters_out[shot] = scratch.iters[block_shot];
                            }
                            // Iteration magnitude cannot encode
                            // convergence: both a failed non-zero
                            // zero-budget target and a converged all-zero
                            // target run zero rounds.
                            if (scratch.converged[block_shot] != 0) {
                                satisfaction.record(shot, true);
                                return;
                            }

                            const SyndromeView syndrome_view = caller_row(
                                syndromes, syndrome_stride, packed, shot,
                                check_count, scratch.syndrome_row.data());

                            const T* posterior_row =
                                bit_count == 0
                                    ? nullptr
                                    : handoff_row(
                                          scratch.post.get() +
                                              block_shot * bit_count,
                                          round_history_
                                              ? scratch.history.data() +
                                                    block_shot * bit_count
                                              : nullptr,
                                          round_history_ &&
                                              scratch.history_written
                                                      [block_shot] != 0U,
                                          scratch.iters[block_shot]);
                            for (std::size_t bit = 0; bit < bit_count;
                                 ++bit) {
                                scratch.llr_row[bit] =
                                    bp_.dequantize(posterior_row[bit]);
                            }
                            add_prior_residual(scratch.llr_row.data());
                            ++thread_repairs[static_cast<std::size_t>(
                                thread)];
                            const auto& repaired = repair.solve(
                                syndrome_view, scratch.llr_row, logical);
                            std::copy(repaired.begin(), repaired.end(),
                                      output_row);
                            satisfaction.record(shot,
                                                repair.last_satisfied());
                            if (!repair.last_satisfied()) {
                                thread_failed[static_cast<std::size_t>(
                                    thread)] = 1U;
                            }
                        });
                }
            }
        };
        batch_detail::run_worker_team(threads, run_worker);

        for (int thread = 0; thread < threads; ++thread) {
            const WorkerScratch& scratch =
                pooled_threads == 0
                    ? caller_scratch_
                    : worker_pool_[static_cast<std::size_t>(thread)].scratch;
            bp_.last_batch_nontrivial_shots_ +=
                scratch.diagnostics.nontrivial_shots;
            bp_.last_batch_native_vector_bytes_ = std::max(
                bp_.last_batch_native_vector_bytes_,
                scratch.diagnostics.native_vector_bytes);
        }
        last_batch_bp_failed_shots_ = std::accumulate(
            thread_bp_failed.begin(), thread_bp_failed.end(),
            std::uint64_t{0});
        last_repair_invocations_ = std::accumulate(
            thread_repairs.begin(), thread_repairs.end(), std::uint64_t{0});
        if (repair_invocations) *repair_invocations = last_repair_invocations_;
        failure.rethrow_if_failed();
        if (!satisfaction.allow_unresolved &&
            std::find(thread_failed.begin(), thread_failed.end(), 1U) !=
                thread_failed.end()) {
            LDPC_THROW(RepairPolicy::batch_failure_message());
        }
    }

    // Kept protected so the concrete classes' private test/access friends can
    // inspect the same narrow ownership seam without exposing it publicly.
    struct WorkerScratch {
        std::unique_ptr<T[]> post;
        std::size_t post_size = 0;
        std::vector<int> iters;
        std::vector<std::uint8_t> converged;
        std::vector<int> ids;
        std::vector<std::uint8_t> syndrome_row;
        std::vector<double> llr_row;
        bpsimd::InterframeWorkspace interframe;
        bp_detail::NativeBatchWorkerDiagnostics diagnostics;
        // The round-minimum history (round_history_ only): a failed shot's
        // plane row beside its posterior row, whether the engine wrote it,
        // and the engine's [bit][lane] plane tile.
        std::vector<T> history;
        std::vector<std::uint8_t> history_written;
        std::vector<T> history_lanes;
        // A multi-worker per-shot claim's single-shot workspace.
        bpsimd::ScalarWorkspace<T> shot_ws;

        WorkerScratch() = default;
        WorkerScratch(const WorkerScratch&) noexcept {}
        WorkerScratch& operator=(const WorkerScratch&) noexcept {
            post.reset();
            post_size = 0;
            iters.clear();
            converged.clear();
            ids.clear();
            syndrome_row.clear();
            llr_row.clear();
            interframe = bpsimd::InterframeWorkspace{};
            diagnostics.reset();
            history.clear();
            history_written.clear();
            history_lanes.clear();
            return *this;
        }
        WorkerScratch(WorkerScratch&&) = default;
        WorkerScratch& operator=(WorkerScratch&&) = default;

        void ensure(std::size_t block,
                    std::size_t bit_count,
                    std::size_t check_count,
                    std::size_t interframe_bytes,
                    bool round_history,
                    std::size_t history_lane_values) {
            // Sized on the option, not the plane: a matrix with no columns
            // has an empty plane but still marks each shot's written flag.
            if (round_history) {
                history.resize(block * bit_count);
                history_written.resize(block);
                history_lanes.resize(history_lane_values);
            }
            const std::size_t required_post = block * bit_count;
            if (post_size < required_post) {
                post = std::make_unique_for_overwrite<T[]>(required_post);
                post_size = required_post;
            }
            iters.resize(block);
            converged.resize(block);
            ids.resize(block);
            std::iota(ids.begin(), ids.end(), 0);
            syndrome_row.resize(check_count);
            llr_row.resize(bit_count);
            interframe.ensure(interframe_bytes);
        }

        std::size_t retained_bytes() const noexcept {
            return post_size * sizeof(T) +
                   iters.capacity() * sizeof(int) +
                   converged.capacity() * sizeof(std::uint8_t) +
                   ids.capacity() * sizeof(int) + syndrome_row.capacity() +
                   llr_row.capacity() * sizeof(double) +
                   interframe.retained_bytes() +
                   (history.capacity() + history_lanes.capacity()) * sizeof(T) +
                   history_written.capacity() + shot_ws.retained_bytes();
        }
    };

    struct WorkerSlot {
        RepairPolicy repair;
        WorkerScratch scratch;

        WorkerSlot(const RepairPolicy& source,
                   std::size_t block,
                   std::size_t bit_count,
                   std::size_t check_count,
                   std::size_t interframe_bytes,
                   bool round_history,
                   std::size_t history_lane_values)
            : repair(source, typename RepairPolicy::CloneTag{}) {
            // A slot's repair runs under bounded retention where the policy
            // has one: slot_repair_byte_ceiling() prices it at that bound.
            if constexpr (requires(RepairPolicy& policy) { policy.bound_retention(); }) {
                repair.bound_retention();
            }
            scratch.ensure(block, bit_count, check_count, interframe_bytes,
                           round_history, history_lane_values);
        }

        std::size_t retained_bytes() const noexcept {
            return repair.retained_bytes() + scratch.retained_bytes();
        }
    };

    int resolve_thread_count(int num_threads) const {
        return batch_detail::resolve_thread_count<
            batch_detail::SerialThreadFallback::ForceSingle>(num_threads);
    }

    // One-worker claims. The int8 lane of at least sixteen register lanes
    // under the serial horizontal schedule runs a one-worker call in claims of
    // min(1024, 16 Mi / bit_count) shots without guided shrinking; int16 and
    // the other schedules keep the 512-shot balance claims. block_size() is
    // the per-slot scratch block, a thread-independent constant, so every pool
    // slot and the retained-byte ceiling price the larger claim.
    bool one_worker_whole_claims() const noexcept {
        if constexpr (!std::is_same_v<T, std::int8_t>) {
            return false;
        } else {
            return bp_.schedule() == BpSchedule::SerialHorizontalCheckwise &&
                   bpsimd::active_vector_bytes() / sizeof(T) >= 16;
        }
    }

    // The multi-worker (and every other lane's) claim ceiling.
    std::size_t balance_block_size() const {
        const std::size_t bit_count =
            static_cast<std::size_t>(pcm_->bit_count);
        return std::clamp<std::size_t>(
            (std::size_t{16} << 20) / std::max<std::size_t>(1, bit_count),
            256, 512);
    }

    std::size_t block_size() const {
        if (!one_worker_whole_claims()) {
            return balance_block_size();
        }
        const std::size_t bit_count =
            static_cast<std::size_t>(pcm_->bit_count);
        return std::clamp<std::size_t>(
            (std::size_t{16} << 20) / std::max<std::size_t>(1, bit_count),
            256, 1024);
    }

    // Private claim geometry. Width is the process SIMD ceiling in shots,
    // unrelated to an ensemble's member count. A graph or decoder cap may
    // select a narrower executed kernel; this alignment is not its witness.
    // Division/remainder avoids overflowing
    // ceiling sums; bound the block before rounding and the team before
    // constructing expensive solver clones. The scratch ceiling is unchanged.
    struct ClaimGeometry {
        std::size_t width = 1;
        std::size_t grain = 1;
        std::size_t block = 1;
        bool aligned = true;

        static constexpr std::size_t ceil_div(std::size_t n,
                                               std::size_t d) noexcept {
            return n / d + (n % d != 0);
        }

        static constexpr ClaimGeometry parallel(
            std::size_t shots, int available_workers, std::size_t native_width,
            std::size_t ceiling) noexcept {
            // This is the hardware/live-affinity bounded target before pool
            // admission, or the actual byte-budget-admitted team afterwards.
            // It is never the raw requested thread count. Lexical OpenMP
            // callers already resolve to one worker before this seam.
            const int workers = std::max(1, available_workers);
            ceiling = std::max<std::size_t>(1, ceiling);
            const std::size_t width = std::clamp<std::size_t>(
                native_width, 1, ceiling);
            // Keep the 128-shot chunk arithmetic when its floor
            // already supplies the available team. Narrow only a call
            // with fewer 128-shot floor claims than available workers.
            const std::size_t legacy_grain = std::min<std::size_t>(128, ceiling);
            if (ceil_div(shots, legacy_grain) >= static_cast<std::size_t>(workers)) {
                const std::size_t grain = legacy_grain;
                return {width, grain, std::min(ceiling, std::max(
                    grain, shots / static_cast<std::size_t>(
                                       std::max(1, workers)) / 4 + 1)), false};
            }
            const std::size_t aligned_ceiling = ceiling - ceiling % width;
            // Use the coarsest aligned floor within a rounded equal share.
            // If fewer than one full SIMD width is available per worker,
            // worker_target caps the team by the real full/tail claims.
            // ceil(shots / grain) >= workers is equivalent, for a positive
            // batch and workers > 1, to grain <= (shots - 1) / (workers - 1).
            // Divide before alignment; neither ceiling sums nor products of
            // shot and worker counts can overflow here.
            const std::size_t claim_limit = (shots == 0 ? 0 : shots - 1) /
                static_cast<std::size_t>(std::max(1, workers - 1));
            // A claim-count bound alone could allow a nearly whole-batch
            // claim plus a tiny tail. Limit the grain to one native-width
            // rounding above an equal share of the available team as well.
            const std::size_t share_vectors = ceil_div(
                ceil_div(shots, static_cast<std::size_t>(workers)), width);
            const std::size_t fair_vectors = std::min(
                std::max<std::size_t>(1, claim_limit / width),
                std::max<std::size_t>(1, share_vectors));
            const std::size_t grain = std::min(
                aligned_ceiling,
                width * std::min(std::max<std::size_t>(1, legacy_grain / width),
                                 fair_vectors));
            const std::size_t desired = std::min(
                aligned_ceiling,
                std::max(grain, shots / static_cast<std::size_t>(
                                           std::max(1, workers)) / 4 + 1));
            const std::size_t rounded =
                desired % width == 0
                    ? desired
                    : desired + (width - desired % width);
            return {width, grain, std::min(rounded, aligned_ceiling)};
        }

        static constexpr int worker_target(std::size_t shots, int bounded,
                                            std::size_t width) noexcept {
            if (shots == 0) return 0;
            if (bounded <= 1) return bounded;
            const auto plan = parallel(shots, bounded, width, 512);
            return static_cast<int>(std::min<std::size_t>(
                static_cast<std::size_t>(bounded), ceil_div(shots, plan.grain)));
        }

        constexpr std::size_t chunk(std::size_t remaining,
                                     int workers) const noexcept {
            std::size_t size = std::min(
                remaining,
                std::min(block, std::max(grain, remaining /
                    static_cast<std::size_t>(std::max(1, workers)) / 2)));
            // A single final short range is allowed; all preceding starts
            // and lengths remain vector-aligned.
            if (aligned && size < remaining) size -= size % width;
            return size;
        }
    };


    // The shots of the process's widest tile, and the most workers that the repair budget admits.
    static std::size_t tile_shots() noexcept {
        return std::max<std::size_t>(1, bpsimd::active_vector_bytes() / sizeof(T));
    }
    int budget_workers() const {
        return worker_pool_.resolved_budget_slot_cap(
            repair_pool_budget_bytes(),
            worker_slot_heap_byte_ceiling(block_size(), static_cast<std::size_t>(bit_count()),
                                          static_cast<std::size_t>(check_count()), bp_.interframe_workspace_bytes()));
    }
    // The kernel plan of a batch with `workers` workers, each of which has a claim (BpExecutor::batch_plan): a worker's block
    // of lanes is the engine's workspace and, under the round-minimum history, the plane of its lanes.
    const runtime::RouteKernelPlan& batch_plan(int workers) const noexcept {
        return bp_.executor_.batch_plan(bp_.interframe_workspace_bytes() + history_lane_values() * sizeof(T), workers);
    }

    int prepare_tls(int thread_count, std::size_t shots,
                    std::size_t shot_width) {
        worker_pool_.deactivate();
        const int bounded_target = worker_pool_.target(shots, thread_count);
        const int target = ClaimGeometry::worker_target(
            shots, bounded_target, shot_width);
        const std::size_t block = block_size();
        const std::size_t bit_count =
            static_cast<std::size_t>(pcm_->bit_count);
        const std::size_t check_count =
            static_cast<std::size_t>(pcm_->check_count);
        const std::size_t interframe_bytes = bp_.interframe_workspace_bytes();
        for (int slot = 0;
             slot < std::min(target, worker_pool_.constructed()); ++slot) {
            worker_pool_[static_cast<std::size_t>(slot)]
                .scratch.interframe.ensure(interframe_bytes);
        }
        const std::size_t per_slot_ceiling = worker_slot_heap_byte_ceiling(
            block, bit_count, check_count, interframe_bytes);
        const std::size_t history_lanes = history_lane_values();
        std::size_t budget = 0;
        const int active = worker_pool_.activate_with_resolved_budget(
            target, repair_options().repair_pool_budget_bytes,
            per_slot_ceiling, [&](int) {
                return std::make_unique<WorkerSlot>(
                    repair_, block, bit_count, check_count,
                    interframe_bytes, round_history_, history_lanes);
            }, &budget);
        batch_worker_budget_decline_reason_ =
            active < target
                ? runtime::kExpensiveWorkerPoolBudgetDeclineReason
                : "";
        last_batch_team_narrowing_ = runtime::team_narrowing(
            target, std::max(active, 1),
            decltype(worker_pool_)::complete_slot_byte_ceiling(per_slot_ceiling), budget);
        if (active == 0 && target != 0) {
            caller_scratch_.ensure(block, bit_count, check_count,
                                   interframe_bytes, round_history_, history_lanes);
        }
        return active;
    }

    std::size_t worker_slot_heap_byte_ceiling(
        std::size_t block,
        std::size_t bit_count,
        std::size_t check_count,
        std::size_t interframe_bytes) const noexcept {
        // The round-minimum history's three blocks, priced at twice their
        // semantic maxima as the other vectors are.
        const std::size_t history =
            round_history_
                ? retained_ceiling_mul(
                      2U, retained_ceiling_add(
                              retained_ceiling_mul(
                                  retained_ceiling_add(
                                      retained_ceiling_mul(block, bit_count),
                                      history_lane_values()),
                                  sizeof(T)),
                              block))
                : 0U;
        return retained_ceiling_add(
            retained_ceiling_add(
                slot_repair_byte_ceiling(),
                worker_scratch_heap_byte_ceiling(
                    block, bit_count, check_count, interframe_bytes)),
            retained_ceiling_add(
                history,
                bpsimd::ScalarWorkspace<T>::retained_byte_ceiling(
                    bit_count, check_count,
                    static_cast<std::size_t>(pcm_->edge_count),
                    static_cast<std::size_t>(bp_.executor_.plan().max_row_degree()))));
    }

    // One slot's repair clone: its policy's bounded-retention ceiling where it
    // has one (WorkerSlot bounds the clone), else the policy's own ceiling.
    std::size_t slot_repair_byte_ceiling() const noexcept {
        if constexpr (requires(const RepairPolicy& policy) { policy.bounded_retained_byte_ceiling(); }) {
            return repair_.bounded_retained_byte_ceiling();
        } else {
            return repair_.retained_byte_ceiling();
        }
    }

    static std::size_t worker_scratch_heap_byte_ceiling(
        std::size_t block,
        std::size_t bit_count,
        std::size_t check_count,
        std::size_t interframe_bytes) noexcept {
        // `post` is an exact-size unique_ptr allocation. The other five
        // buffers are vectors and may retain geometric capacity after a
        // resize, so price twice their semantic maxima. This mirrors the
        // retained-capacity convention used by the maintained LSD ceiling
        // and keeps admission valid after the first post-solve high-water.
        std::size_t scratch = retained_ceiling_mul(
            block,
            retained_ceiling_mul(bit_count, sizeof(T)));
        std::size_t vector_storage = retained_ceiling_mul(
            block, 2U * sizeof(int) + sizeof(std::uint8_t));
        vector_storage = retained_ceiling_add(
            vector_storage,
            retained_ceiling_mul(check_count, sizeof(std::uint8_t)));
        vector_storage = retained_ceiling_add(
            vector_storage,
            retained_ceiling_mul(bit_count, sizeof(double)));
        scratch = retained_ceiling_add(
            scratch,
            retained_ceiling_mul(2U, vector_storage));
        scratch = retained_ceiling_add(scratch, interframe_bytes);
        return scratch;
    }

    void run_one(const std::vector<std::uint8_t>& syndrome, bool nonzero,
                 std::vector<std::uint8_t>& out,
                 bool logical) {
        const syndrome_detail::PreparedRow prepared{syndrome, nonzero};
        std::uint8_t written = 0;
        bp_.decode_impl(syndrome, out, logical,
                        /*publish_output_only_converged=*/true, &prepared,
                        round_history_ ? single_shot_history_.data() : nullptr,
                        &written);
        last_bp_converged_ = bp_.last_converged();
        last_iters_ = bp_.last_iters();
        if (last_bp_converged_) {
            last_converged_ = true;
            return;
        }

        if (round_history_) {
            const T* const row = handoff_row(
                bp_.posterior_q_.data(), single_shot_history_.data(),
                written != 0U, last_iters_);
            for (std::size_t bit = 0; bit < single_shot_llrs_.size(); ++bit) {
                single_shot_llrs_[bit] = bp_.dequantize(row[bit]);
            }
        } else {
            bp_.decoding_llrs_into(single_shot_llrs_.data());
        }
        add_prior_residual(single_shot_llrs_.data());
        ++last_repair_invocations_;  // before the solve: a raise still counts
        const auto& repaired = repair_.solve(
            SyndromeView(syndrome.data(), syndrome.size()),
            single_shot_llrs_, logical);
        out.assign(repaired.begin(), repaired.end());
        last_converged_ = repair_.last_satisfied();
    }

    // The row a failed shot hands to repair: its plane where BP wrote one, and
    // its posterior row (the prior) on a shot that ran no round. Every BP
    // route keeps the plane, so a shot that ran rounds without one is a
    // broken invariant, raised; a
    // matrix without a 1 passes no message, writes no plane and hands over the prior.
    const T* handoff_row(const T* posterior,
                         const T* plane,
                         bool written,
                         int iterations) const {
        if (written) {
            return plane;
        }
        if (round_history_ && iterations != 0 && pcm_->edge_count != 0) {
            LDPC_THROW(
                "llr_history='round_minimum': BP wrote no plane for a failed "
                "shot");
        }
        return posterior;
    }

    // The streams' plane tile: bit_count values per lane of this process's
    // vector object, and zero when the option is off. It is one lane where the
    // process has none: a scalar cap or a SIMD-disabled build, whose scalar
    // references keep the plane on the shot rows this value also gates.
    std::size_t history_lane_values() const noexcept {
        return round_history_
                   ? static_cast<std::size_t>(pcm_->bit_count) *
                         std::max<std::size_t>(
                             bpsimd::active_vector_bytes() / sizeof(T), 1U)
                   : 0U;
    }

    // The unpacked half of the two public C++ flat entries.
    // run_batch_any() checks its rows to be binary, unless the caller
    // has lent a classification of them or a proof that they are.
    void run_batch(const std::uint8_t* syndromes,
                   std::size_t shots,
                   std::uint8_t* out,
                   std::size_t out_width,
                   int* iters_out,
                   int num_threads,
                   bool logical) {
        run_batch_any(syndromes, input_checks(), false, shots, out,
                      out_width, iters_out, num_threads, logical);
    }

    // The caller's row `shot` as a byte row of `checks` entries: borrowed
    // when unpacked, expanded into `unpacked` (little-endian bit order) when
    // packed.
    static SyndromeView caller_row(const std::uint8_t* syndromes,
                                   std::size_t syndrome_stride,
                                   bool packed,
                                   std::size_t shot,
                                   std::size_t checks,
                                   std::uint8_t* unpacked) noexcept {
        const std::uint8_t* const row = syndromes + shot * syndrome_stride;
        if (!packed) {
            return SyndromeView(row, checks);
        }
        detail::expand_packed_row(row, unpacked, checks);
        return SyndromeView(unpacked, checks);
    }

    // A dequantised failed-shot row becomes the solver's input: the prior
    // residual restored. The row is finite by construction, a saturated code
    // times the dequantisation step plus the residual of a finite channel
    // prior (channel_llr.hpp clamps or refuses every prior), so it needs no
    // hand-off sanitise.
    void add_prior_residual(double* llrs) const {
        for (std::size_t bit = 0; bit < prior_residual_.size(); ++bit) {
            llrs[bit] += prior_residual_[bit];
        }
    }

    BpSimdDecoder<T> bp_;
    // The BP plan owns this immutable allocation. Keeping the convenience
    // pointer after bp_ in declaration order makes that lifetime structural.
    friend struct detail::FlatBatchAccess;
    syndrome_detail::PreparedRow prepare_syndrome(SyndromeView row) {
        if (prevalidated_row_.matches(row))
            return {row, prevalidated_row_.nonzero()};
        return {row, syndrome_detail::validate(row, static_cast<int>(input_checks()))};
    }
    const PCM* pcm_;
    RepairPolicy repair_;
    runtime::WorkerPool<WorkerSlot, PoolRule> worker_pool_;
    // Written by every worker preparation; a static string or the empty
    // string, so a copy owns nothing.
    const char* batch_worker_budget_decline_reason_ = "";
    runtime::TeamNarrowing last_batch_team_narrowing_{};
    // Used only when the complete ceiling of one extra clone exceeds this
    // pool's resolved byte budget. The configured owner solver handles the
    // serial repair and this one scratch block is reported as owner state.
    WorkerScratch caller_scratch_;
    std::vector<double> prior_residual_;
    std::vector<double> single_shot_llrs_;
    std::vector<std::uint8_t> output_;
    std::vector<std::uint8_t> logical_output_;
    bool last_converged_ = false;
    bool last_bp_converged_ = false;
    bool logical_only_ = false;
    // llr_history = RoundMinimum, and the single-shot route's plane row.
    bool round_history_ = false;
    std::vector<T> single_shot_history_;
    int last_iters_ = 0;
    std::uint64_t last_batch_bp_failed_shots_ = 0;
    // The family counter (last_repair_invocations) and whether bp_ holds the
    // posterior of a completed public single-shot call.
    std::uint64_t last_repair_invocations_ = 0;
    bool posterior_published_ = false;
#ifdef LDPC_DIRECT_SIMD_POOL_TESTING
    std::int64_t batch_test_failure_shot_ = -1;
    std::vector<std::int64_t> batch_test_failure_shots_;
#endif

    // Cold input scratch follows the existing owner data. Copies start empty;
    // the classification is call-scoped and retains nothing between calls.
    syndrome_detail::ValidatedBatchMarker prevalidated_batch_;
    syndrome_detail::ValidatedRowMarker prevalidated_row_;
    syndrome_detail::RetainedClassification batch_classification_;

};

struct DirectSimdBatchAccess;

// The integer lanes' public surface, written once for BpSimdLsdDecoder<T> and
// BpSimdOsdDecoder<T>, which derive from it publicly and add their
// construction and their family's named read-backs. Ordinary calls inherit
// the driver's exact signature. The read-backs nanobind binds by member
// pointer are wrappers declared here: such a pointer names this public base,
// so it converts to the concrete class.
template <typename T, typename RepairPolicy>
class BpSimdRepairSurface : private BpRepairPipeline<T, RepairPolicy> {
    using Base = BpRepairPipeline<T, RepairPolicy>;

public:
    using Base::batch_decode_flat;
    using Base::batch_decode_flat_packed;
    using Base::batch_decode_logical_flat;
    using Base::batch_decode_logical_flat_packed;
    using Base::clear_logical_observables;
    using Base::decode;
    using Base::decode_logical;
    using Base::set_logical_observables;
    using Base::get_logical_only;
    using Base::prepared_batch_per_shot_route;
    using Base::prepared_batch_plan;
    using Base::set_logical_only;

    bool has_logical_observables() const noexcept {
        return Base::has_logical_observables();
    }
    int logical_observable_count() const noexcept {
        return Base::logical_observable_count();
    }
    bool last_converged() const noexcept { return Base::last_converged(); }
    LlrHistoryMode llr_history() const noexcept { return Base::llr_history(); }
    bool last_bp_converged() const noexcept { return Base::last_bp_converged(); }
    int last_iters() const noexcept { return Base::last_iters(); }
    const BpSimdDecoder<T>& bp() const noexcept { return Base::bp(); }
    void set_backend_request(const char* request) {
        Base::set_backend_request(request);
    }
    const char* backend_request_name() const noexcept {
        return Base::backend_request_name();
    }
    BpSchedule get_schedule() const noexcept { return Base::get_schedule(); }
    const char* vertical_backend() const { return Base::vertical_backend(); }
    const char* single_shot_backend() const { return Base::single_shot_backend(); }
    int bit_count() const noexcept { return Base::bit_count(); }
    int check_count() const noexcept { return Base::check_count(); }
    int batch_worker_pool_size() const noexcept {
        return Base::batch_worker_pool_size();
    }
    int batch_worker_active_workers() const noexcept {
        return Base::batch_worker_active_workers();
    }
    std::uint64_t batch_worker_pool_growth_count() const noexcept {
        return Base::batch_worker_pool_growth_count();
    }
    int batch_worker_pool_cap() const noexcept { return Base::batch_worker_pool_cap(); }
    std::size_t repair_pool_budget_bytes() const noexcept {
        return Base::repair_pool_budget_bytes();
    }
    const char* batch_worker_budget_decline_reason() const noexcept {
        return Base::batch_worker_budget_decline_reason();
    }
    const runtime::TeamNarrowing& last_batch_team_narrowing() const noexcept {
        return Base::last_batch_team_narrowing();
    }
    std::size_t batch_worker_retained_bytes() const noexcept {
        return Base::batch_worker_retained_bytes();
    }
    std::size_t batch_worker_retained_byte_ceiling() const noexcept {
        return Base::batch_worker_retained_byte_ceiling();
    }
    std::uint64_t last_batch_bp_failed_shots() const noexcept {
        return Base::last_batch_bp_failed_shots();
    }
    // The channel updates and the last single-shot posterior (the base's).
    void update_channel_probs(const std::vector<double>& channel_probs) {
        Base::update_channel(channel_probs, false);
    }
    // The values are not checked; see BpDecoder::update_llrs().
    void update_llrs(std::span<const float> llrs) { Base::update_channel(Base::bp().updated_llrs(llrs), true); }
    void update_llrs(std::span<const double> llrs) { Base::update_channel(Base::bp().updated_llrs(llrs), true); }
    std::vector<double> published_posterior() const {
        return Base::published_posterior();
    }

#ifdef LDPC_DIRECT_SIMD_POOL_TESTING
    using Base::set_batch_test_failure_shot;
    using Base::single_shot_llr_scratch_capacity;
#endif

protected:
    BpSimdRepairSurface(const PCM& pcm, const std::vector<double>& channel,
                        bool channel_is_llrs, int max_iterations, int frac_bits,
                        double min_sum_offset, int syndrome_check_interval,
                        int quant_mag_bits, double min_sum_normalization,
                        typename RepairPolicy::Options repair_options,
                        BpSchedule schedule, LlrHistoryMode llr_history)
        : Base(pcm, channel, channel_is_llrs, max_iterations,
               BpSimdDecoder<T>::repair_frac_bits(frac_bits, schedule),
               min_sum_offset, syndrome_check_interval, quant_mag_bits,
               min_sum_normalization, repair_options, schedule, llr_history) {}
    // Read back under each family's own name (lsd_options, osd_invocations).
    using Base::repair_options;
    using Base::last_repair_invocations;

private:
    friend struct DirectSimdBatchAccess;
    // The private base keeps the scoped marker; compositions reach it through
    // the concrete types, so its prepared-input adapter needs friendship too.
    friend struct FlatBatchAccess;
};

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_BP_REPAIR_PIPELINE_HPP
