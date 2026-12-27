// detail/maintained_repair_batch_driver.hpp
//
// The batch loop of BpLsdDecoder and BpOsdDecoder for min-sum: BP decodes
// blocks of shots, one in each vector lane, and each failed shot gets one
// repair. Solved shots are written straight to the caller. The pipeline
// supplies its own workers; this driver opens no second pool and owns no
// solver.
//
// - History: a pipeline that keeps the round-minimum history
//   (maintained_round_history) has the engine write a failed shot's plane in
//   place of its posterior (EngineArgs::history_out). A failed shot whose route
//   wrote none is decoded again by the pipeline's scalar stage.
// - Few shots: when a block has fewer active shots than the crossover in
//   runtime/call_shape.hpp, they are decoded one at a time on the route of
//   decode() (prepared_per_shot_route). Both routes write the same fields and
//   the same bytes.
// - Errors: the per-shot route runs inside the one containment of its block, so
//   an exception is reported at the block's first shot, as for the engine.

#ifndef LDPC_DECODERS_PIPELINES_DETAIL_MAINTAINED_REPAIR_BATCH_DRIVER_HPP
#define LDPC_DECODERS_PIPELINES_DETAIL_MAINTAINED_REPAIR_BATCH_DRIVER_HPP

#include "../../bp/cpu/simd/native_batch_runner.hpp"
#include "../../core/detail/batch_shot_failure.hpp"
#include "../../core/detail/canonical_syndrome.hpp"
#include "../../core/detail/flat_rows.hpp"
#include "../../core/detail/pool_rule.hpp"
#include "../../core/detail/spin_wait.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc::detail {

// A smaller ceiling than the bare-BP stream runner's 4096-shot
// ID block.  A repair pipeline must retain one posterior row per failed shot
// in the active block, so bounding the block also
// bounds every worker clone by matrix shape.
inline constexpr std::size_t kMaintainedRepairBatchBlockCeiling = 256;
// Guided claims of a wide team (run_worker): the unit (32 shots, whole tiles
// of the widest lane) and the smallest team that uses them.
inline constexpr std::size_t kGuidedClaimUnit = 32;
inline constexpr int kGuidedClaimMinWorkers = 12;

template <typename T>
class MaintainedRepairBatchScratch {
public:
    MaintainedRepairBatchScratch() noexcept = default;
    MaintainedRepairBatchScratch(
        const MaintainedRepairBatchScratch&) noexcept {}
    MaintainedRepairBatchScratch& operator=(
        const MaintainedRepairBatchScratch&) noexcept {
        release();
        return *this;
    }
    MaintainedRepairBatchScratch(MaintainedRepairBatchScratch&&) noexcept =
        default;
    MaintainedRepairBatchScratch& operator=(
        MaintainedRepairBatchScratch&&) noexcept = default;

    // Allocate one complete scratch image before a worker starts.  Every
    // ordinary array is exact-size (not a geometrically grown vector), so the
    // retained-byte ceiling below is the allocation's literal capacity.
    // `history_lanes` (zero unless the owner keeps the round-minimum history)
    // sizes the engine's plane lanes and the block's written bytes.
    void ensure(std::size_t block,
                std::size_t bit_count,
                std::size_t interframe_bytes,
                std::size_t history_lanes = 0) {
        if (block > kMaintainedRepairBatchBlockCeiling) {
            LDPC_THROW("maintained repair batch block exceeds its ceiling");
        }
        if (bit_count != 0 &&
            block > std::numeric_limits<std::size_t>::max() / bit_count) {
            LDPC_THROW("maintained repair posterior block overflows");
        }
        const std::size_t posterior = block * bit_count;
        if (block_capacity_ >= block &&
            posterior_capacity_ >= posterior &&
            interframe_.retained_bytes() >= interframe_bytes &&
            history_lanes_capacity_ >= history_lanes &&
            (history_lanes == 0 || history_written_ != nullptr)) {
            return;
        }

        MaintainedRepairBatchScratch next;
        next.ids_ = make_array<int>(block);
        next.iterations_ = make_array<int>(block);
        next.converged_ = make_array<std::uint8_t>(block);
        next.exceptional_ = make_array<std::uint8_t>(block);
        next.posteriors_ = make_array<T>(posterior);
        if (history_lanes != 0) {
            next.history_written_ = make_array<std::uint8_t>(block);
            next.history_lanes_ = make_array<T>(history_lanes);
        }
        next.block_capacity_ = block;
        next.posterior_capacity_ = posterior;
        next.history_lanes_capacity_ = history_lanes;
        next.interframe_.ensure(interframe_bytes);
        *this = std::move(next);
    }

    int* ids() noexcept { return ids_.get(); }
    int* iterations() noexcept { return iterations_.get(); }
    std::uint8_t* converged() noexcept { return converged_.get(); }
    std::uint8_t* exceptional() noexcept { return exceptional_.get(); }
    T* posterior_row(std::size_t shot, std::size_t bit_count) noexcept {
        if (bit_count == 0 || posteriors_ == nullptr) {
            return nullptr;
        }
        return posteriors_.get() + shot * bit_count;
    }
    bpsimd::InterframeWorkspace* interframe() noexcept {
        return interframe_.data() == nullptr ? nullptr : &interframe_;
    }
    std::uint8_t* history_written() noexcept { return history_written_.get(); }
    T* history_lanes() noexcept { return history_lanes_.get(); }
    std::size_t history_lanes_capacity() const noexcept {
        return history_lanes_capacity_;
    }
    std::size_t block_capacity() const noexcept { return block_capacity_; }

    std::size_t retained_bytes() const noexcept {
        std::size_t bytes = retained_ceiling_mul(
            block_capacity_, 2U * sizeof(int) + 2U * sizeof(std::uint8_t));
        bytes = retained_ceiling_add(
            bytes, retained_ceiling_mul(posterior_capacity_, sizeof(T)));
        if (history_lanes_capacity_ != 0) {
            bytes = retained_ceiling_add(
                bytes, retained_ceiling_add(
                           block_capacity_,
                           retained_ceiling_mul(history_lanes_capacity_,
                                                sizeof(T))));
        }
        return retained_ceiling_add(bytes, interframe_.retained_bytes());
    }

    static std::size_t retained_byte_ceiling(
        std::size_t bit_count,
        std::size_t interframe_bytes,
        std::size_t history_lanes = 0) noexcept {
        const std::size_t block = kMaintainedRepairBatchBlockCeiling;
        std::size_t bytes = retained_ceiling_mul(
            block, 2U * sizeof(int) + 2U * sizeof(std::uint8_t));
        bytes = retained_ceiling_add(
            bytes,
            retained_ceiling_mul(
                retained_ceiling_mul(block, bit_count), sizeof(T)));
        if (history_lanes != 0) {
            bytes = retained_ceiling_add(
                bytes, retained_ceiling_add(
                           block, retained_ceiling_mul(history_lanes,
                                                       sizeof(T))));
        }
        return retained_ceiling_add(bytes, interframe_bytes);
    }

private:
    template <typename U>
    static std::unique_ptr<U[]> make_array(std::size_t count) {
        return count == 0
                   ? std::unique_ptr<U[]>{}
                   : std::make_unique_for_overwrite<U[]>(count);
    }

    void release() noexcept {
        ids_.reset();
        iterations_.reset();
        converged_.reset();
        exceptional_.reset();
        posteriors_.reset();
        history_written_.reset();
        history_lanes_.reset();
        block_capacity_ = 0;
        posterior_capacity_ = 0;
        history_lanes_capacity_ = 0;
        interframe_ = bpsimd::InterframeWorkspace{};
    }

    std::unique_ptr<int[]> ids_;
    std::unique_ptr<int[]> iterations_;
    std::unique_ptr<std::uint8_t[]> converged_;
    std::unique_ptr<std::uint8_t[]> exceptional_;
    std::unique_ptr<T[]> posteriors_;
    std::size_t block_capacity_ = 0;
    std::size_t posterior_capacity_ = 0;
    bpsimd::InterframeWorkspace interframe_;
    // The round-minimum history's engine lanes and the block's written bytes;
    // empty unless the owner keeps the history.
    std::unique_ptr<std::uint8_t[]> history_written_;
    std::unique_ptr<T[]> history_lanes_;
    std::size_t history_lanes_capacity_ = 0;
};

// Both maintained pipelines expose the same private six-operation seam to
// this driver: native policy/arguments/execute, scalar BP reconciliation,
// BP-success publication, and one repair invocation.  It remains a template
// implementation detail and creates no decoder type or public API.
template <typename T>
struct MaintainedRepairBatchDriver {
    // The claim this driver cuts a call of `shots` shots into on `target`
    // workers, and whether every such claim runs shot by shot: one rule for
    // the call and for its route readback.
    template <typename Pipeline>
    static std::size_t claim_block(const Pipeline& owner, std::size_t shots,
                                   int target, bool want_logical) noexcept {
        return std::max<std::size_t>(
            1U, std::min(kMaintainedRepairBatchBlockCeiling,
                         bp_detail::native_batch_block_size<T>(
                             owner.maintained_native_plan(), shots, target,
                             want_logical, owner.maintained_per_shot_crossover())));
    }
    template <typename Pipeline>
    static bool every_claim_per_shot(const Pipeline& owner, std::size_t shots,
                                     int num_threads, bool want_logical) {
        const int target = owner.tls_pool_.target(
            shots, owner.resolve_thread_count(num_threads));
        return bp_detail::native_batch_every_claim_per_shot(
            shots, claim_block(owner, shots, target, want_logical),
            owner.maintained_per_shot_crossover());
    }

    template <typename Pipeline>
    static bool run(
        Pipeline& owner,
        SyndromeRowsView syndromes,
        MutableRowsView out,
        std::vector<int>* out_iters,
        int num_threads,
        bool want_logical,
        std::uint64_t* out_repair_invocations,
        bool allow_native,
        const syndrome_detail::ZeroSyndromeClassification* classification,
        const char* batch_failure_message,
        BatchSatisfaction satisfaction = {}) {
        // The one-member ensemble facade owns the cross-shot policy.  `Off`
        // must remain its scalar oracle even though the maintained pipeline
        // underneath is independently eligible for automatic native batch
        // adoption.  Ordinary maintained pipeline calls pass true.
        if (!allow_native) {
            return false;
        }
        const bp_detail::BpNativeAdoptionPolicy<T> policy =
            owner.maintained_native_adoption_policy();
        if (!owner.maintained_native_admitted(policy)) {
            return false;
        }
        // A prevalidated caller that did not retain its validation-time
        // classification stays on the scalar route. The
        // validating flat entry and M=1 ensemble bypass
        // both supply it.
        if (classification == nullptr) {
            return false;
        }
        if (!classification->covers(syndromes.shots)) {
            LDPC_THROW(
                "the batch zero-syndrome classification does not cover this call");
        }

        const std::size_t shots = syndromes.shots;
        if (out_iters != nullptr) {
            out_iters->assign(shots, 0);
        }
        if (out_repair_invocations != nullptr) {
            *out_repair_invocations = 0;
        }
        if (shots == 0) {
            owner.tls_pool_.deactivate();
            return true;
        }

        const int requested_threads = owner.resolve_thread_count(num_threads);
        const int target = owner.tls_pool_.target(shots, requested_threads);
        const std::size_t block =
            claim_block(owner, shots, target, want_logical);
        bpsimd::EngineArgs<T> base =
            owner.maintained_native_args(want_logical);
        const std::size_t interframe_bytes =
            bp_detail::native_interframe_workspace_bytes<T>(
                owner.maintained_native_plan(), base);

        // The round-minimum history, for an owner that keeps it: the engine
        // folds each lane's plane in its decision pass and writes a failed
        // shot's plane where its posterior row would go, so the repair needs
        // no second BP decode.
        const bool history = owner.maintained_round_history();
        const std::size_t history_lanes = owner.maintained_history_lanes();
        // A process with no vector object (a scalar cap, a build without
        // SIMD) has no lanes for a plane: its failed shots are recovered on the
        // scalar stage, and no history row is staged or read.
        const bool history_rows = history_lanes != 0;
        const int pooled_threads = owner.prepare_tls(requested_threads, shots);
        const int threads = std::max(1, pooled_threads);
        base.kernel_plan = &owner.maintained_batch_plan(
            bp_detail::native_batch_workers(shots, block, threads));
        try {
            if (pooled_threads == 0) {
                owner.maintained_native_scratch_.ensure(
                    kMaintainedRepairBatchBlockCeiling,
                    static_cast<std::size_t>(owner.pcm_->bit_count),
                    interframe_bytes, history_lanes);
            } else {
                for (int slot = 0; slot < pooled_threads; ++slot) {
                    owner.tls_pool_[static_cast<std::size_t>(slot)]
                        .maintained_native_scratch_.ensure(
                            kMaintainedRepairBatchBlockCeiling,
                            static_cast<std::size_t>(owner.pcm_->bit_count),
                            interframe_bytes, history_lanes);
                }
            }
        } catch (...) {
            owner.tls_pool_.deactivate();
            throw;
        }

        const bool native_work_ran =
            classification->nonzero_count != 0 &&
            policy.max_iterations > 0 &&
            owner.maintained_native_plan().edge_count() > 0;
        owner.last_flat_batch_used_native_ = native_work_ran;
        // The register this call enters: the claim is
        // priced against the owner's own resolved plan, so a backend cap
        // (which is baked into that plan and does narrow the kernel) narrows
        // the reported width with it. The helper carries the vertical
        // scalar-fallback rule.
        bpsimd::EngineArgs<T> claim = base;
        claim.shot_count = static_cast<int>(std::min<std::size_t>(
            block, classification->nonzero_count));
        owner.last_flat_batch_native_vector_bytes_ =
            native_work_ran
                ? bp_detail::native_claim_vector_bytes<T>(
                      owner.maintained_native_plan(), claim)
                : 0;

        std::atomic<std::size_t> next_block{0};
        std::atomic<std::size_t> exceptional_reruns{0};
        // The sub-width claim (runtime/call_shape.hpp). The owner's flat
        // entry already sends a whole call below the crossover to its row
        // path, but a claim of a wider call can still compact below it: a
        // zero-heavy block, or a short last block. When the owner publishes
        // its per-shot route, such a claim decodes each active shot on the
        // single-shot route decode() runs (the edge row or the node-lane
        // device where one is adopted, else the scalar body) and
        // writes what the engine writes for that shot, indexed by shot id: a
        // converged shot's output row, the iteration count (the repair loop
        // reads its magnitude), the convergence flag and a failed shot's
        // posterior.
        // Returns false when the claim enters the engine instead. `claim_routes`
        // records which routes ran (bit 0 per shot, bit 1 engine), so a call
        // whose every claim went shot by shot reports no native work.
        std::atomic<unsigned> claim_routes{0U};
        const auto decode_claim_per_shot =
            [&](Pipeline& worker, const bpsimd::EngineArgs<T>& active,
                MutableRowsView rows) {
                if (!active.syndromes_packed &&
                    worker.prepared_per_shot_route(
                        static_cast<std::size_t>(active.shot_count))) {
                    claim_routes.fetch_or(1U, std::memory_order_relaxed);
                    const std::size_t checks =
                        static_cast<std::size_t>(active.check_count);
                    for (int index = 0; index < active.shot_count;
                         ++index) {
                        // Claim-local: the id, the syndrome rows and the
                        // zero flags all start at this claim's first
                        // shot, so the flag is the claim's own, never the
                        // batch classification at the same index.
                        const std::size_t shot = static_cast<std::size_t>(
                            active.shot_ids[index]);
                        const SyndromeView row =
                            active.syndromes == nullptr || checks == 0
                                ? SyndromeView()
                                : SyndromeView(
                                      active.syndromes +
                                          shot * active.syndrome_stride,
                                      checks);
                        const bool nonzero =
                            active.shot_is_nonzero != nullptr
                                ? active.shot_is_nonzero[shot] != 0U
                                : std::any_of(
                                      row.begin(), row.end(),
                                      [](std::uint8_t value) {
                                          return value != 0U;
                                      });
                        const auto& decoded =
                            worker.maintained_scalar_rerun(row, nonzero);
                        const bool converged = worker.bp_.last_converged();
                        active.iters_out[shot] = worker.bp_.last_iters();
                        active.converged_out[shot] =
                            converged ? std::uint8_t{1} : std::uint8_t{0};
                        if (converged) {
                            worker.publish_maintained_bp_success(
                                decoded, rows.row(shot), want_logical);
                        } else if (active.posteriors_out != nullptr) {
                            std::copy(worker.bp_.decoding_llrs.begin(),
                                      worker.bp_.decoding_llrs.end(),
                                      active.posteriors_out +
                                          shot * active.posterior_stride);
                        } else if (active.history_out != nullptr) {
                            // The scalar stage just kept this shot's
                            // plane: hand it over as the engine would.
                            const auto plane =
                                worker.maintained_round_history_row();
                            std::copy(plane.begin(), plane.end(),
                                      active.history_out +
                                          shot * active.posterior_stride);
                            active.history_written
                                [shot - static_cast<std::size_t>(
                                            active.exceptional_index_base)] = 1U;
                        }
                    }
                    return true;
                }
                claim_routes.fetch_or(2U, std::memory_order_relaxed);
                return false;
            };
        BatchShotFailure failure;
        std::vector<std::uint8_t> thread_failed(
            static_cast<std::size_t>(threads), 0U);
        std::vector<std::uint64_t> thread_invocations(
            static_cast<std::size_t>(threads), std::uint64_t{0});
        const std::size_t bit_count =
            static_cast<std::size_t>(owner.pcm_->bit_count);

        // The shared repairs of a team. A failed shot's repair costs many
        // converged shots, and a claim's failures are few and uneven, so the
        // claims of a wide team (often one a worker) end far apart. A worker
        // lists its claim's failed shots, repairs them itself, and once the
        // call has no claim left to take repairs the failures still listed by
        // the others. A repair
        // reads the shot's syndrome row and its posterior row in the listing
        // worker's scratch and runs on the repairing worker's own clone; it is
        // a function of those two rows alone, so the bytes are the same
        // whichever worker runs it. The listing worker reuses its scratch only
        // after every listed repair has ended. One worker lists nothing.
        struct RepairItem {
            std::size_t shot = 0;
            std::size_t block_shot = 0;
        };
        struct RepairList {
            std::mutex guard;
            std::vector<RepairItem> items;
            std::size_t next = 0;  // the first item no worker has taken
            int lent = 0;          // items another worker is repairing now
            // The items no worker has taken, readable without the guard: a
            // worker looking for work takes a list's guard only when this
            // says there is some, so idle workers do not pass the lists'
            // guards between the workers that still list and repair.
            std::atomic<int> open{0};
        };
        const bool shared_repairs = pooled_threads > 1;
        std::vector<RepairList> repair_lists(
            shared_repairs ? static_cast<std::size_t>(threads) : 0U);
        std::atomic<int> workers_out_of_claims{0};
        // One failed shot's repair on `worker` from its soft row: its plane when
        // `plane_ready`, otherwise the posterior, from which the owner recovers
        // the plane where it keeps one.
        const auto repair_shot = [&](Pipeline& worker, int thread,
                                     std::size_t shot, std::span<T> soft,
                                     bool plane_ready) {
            worker.repair_failed_bp_shot(
                syndromes.row(shot), soft, out.row(shot), want_logical,
                /*repair_thread_budget=*/1,
                &thread_invocations[static_cast<std::size_t>(thread)],
                plane_ready);
            satisfaction.record(shot, worker.last_converged_);
            if (!worker.last_converged_) {
                thread_failed[static_cast<std::size_t>(thread)] = 1U;
            }
        };
        // The same from the row that a claim kept in `scratch`.
        const auto repair_kept = [&](Pipeline& worker, int thread,
                                     MaintainedRepairBatchScratch<T>& scratch,
                                     const RepairItem item) {
            repair_shot(worker, thread, item.shot,
                        {scratch.posterior_row(item.block_shot, bit_count), bit_count},
                        history_rows && scratch.history_written()[item.block_shot] != 0U);
        };
        const auto repair_listed = [&](Pipeline& worker, int thread,
                                       MaintainedRepairBatchScratch<T>& scratch,
                                       const RepairItem item) {
            run_contained(
                failure, static_cast<std::int64_t>(item.shot), [&]() {
                    worker.last_bp_converged_ = false;
                    repair_kept(worker, thread, scratch, item);
                });
        };

        const auto run_worker = [&](int thread) {
            Pipeline& worker =
                pooled_threads == 0
                    ? owner
                    : owner.tls_pool_[static_cast<std::size_t>(thread)];
            MaintainedRepairBatchScratch<T>& scratch =
                worker.maintained_native_scratch_;
            // Guided claims. On a team of at least kGuidedClaimMinWorkers a
            // claim is the shots left over the team, in whole units of
            // kGuidedClaimUnit, at least one unit and at most `block`: full
            // blocks while the call is full, smaller claims as it
            // drains, so the team ends together. Smaller teams keep
            // `block`. Outputs do not depend on
            // the cut.
            const bool guided = threads >= kGuidedClaimMinWorkers;
            for (;;) {
                std::size_t block_begin = next_block.load(std::memory_order_relaxed);
                std::size_t block_shots = 0;
                if (guided) {
                    do {
                        if (block_begin >= shots) {
                            break;
                        }
                        const std::size_t left = shots - block_begin;
                        const std::size_t den = static_cast<std::size_t>(threads);
                        const std::size_t units =
                            ((left + den - 1) / den + kGuidedClaimUnit - 1) / kGuidedClaimUnit;
                        block_shots = std::min(
                            left, std::min(block, std::max<std::size_t>(1, units) * kGuidedClaimUnit));
                    } while (!next_block.compare_exchange_weak(
                        block_begin, block_begin + block_shots,
                        std::memory_order_relaxed, std::memory_order_relaxed));
                } else {
                    block_begin = next_block.fetch_add(block, std::memory_order_relaxed);
                    if (block_begin < shots) {
                        block_shots = std::min(block, shots - block_begin);
                    }
                }
                if (block_begin >= shots) {
                    break;
                }
                bool engine_completed = false;
                const MutableRowsView native_output{
                    out.data == nullptr ? nullptr : out.data + block_begin * out.stride,
                    out.stride, block_shots, out.width};
                run_contained(
                    failure, static_cast<std::int64_t>(block_begin), [&]() {
                        std::iota(scratch.ids(),
                                  scratch.ids() + block_shots, 0);
                        std::fill(scratch.exceptional(),
                                  scratch.exceptional() + block_shots,
                                  std::uint8_t{0});

                        bpsimd::EngineArgs<T> args = base;
                        args.syndromes =
                            syndromes.data == nullptr
                                ? nullptr
                                : syndromes.data +
                                      block_begin * syndromes.stride;
                        args.syndrome_stride = syndromes.stride;
                        args.shot_is_nonzero =
                            classification->flags() == nullptr
                                ? nullptr
                                : classification->flags() + block_begin;
                        args.shot_ids = scratch.ids();
                        args.shot_count = static_cast<int>(block_shots);
                        args.shot_id_scratch = scratch.ids();
                        args.shot_id_scratch_capacity =
                            static_cast<int>(scratch.block_capacity());
                        args.interframe_workspace = scratch.interframe();
                        args.out = native_output.data;
                        args.out_stride = native_output.stride;
                        args.publish_output_only_converged = true;
                        args.iters_out = scratch.iterations();
                        args.converged_out = scratch.converged();
                        args.exceptional_out = scratch.exceptional();
                        args.exceptional_index_base = 0;
                        // The ordinary path retains only native BP failures
                        // in this block; under the history the plane takes
                        // the posterior row.
                        args.posteriors_out =
                            history
                                ? nullptr
                                : scratch.posterior_row(0, bit_count);
                        args.posterior_stride = bit_count;
                        args.posteriors_only_failed = true;
                        if (history_rows) {
                            // A failed shot's plane takes its posterior row.
                            std::fill(scratch.history_written(),
                                      scratch.history_written() + block_shots,
                                      std::uint8_t{0});
                            args.history_out = scratch.posterior_row(0, bit_count);
                            args.history_written = scratch.history_written();
                            args.history_lanes = scratch.history_lanes();
                            args.history_lanes_capacity =
                                scratch.history_lanes_capacity();
                        }

                        bpsimd::EngineArgs<T> active;
                        std::vector<int> unused_fallback_ids;
                        if (!bp_detail::prepare_native_nontrivial_shots(
                                owner.maintained_native_plan(), args, active,
                                unused_fallback_ids) &&
                            !decode_claim_per_shot(worker, active, native_output)) {
                            bp_detail::run_native_detecting_exceptional(
                                active, [&]() {
                                    worker.maintained_native_execute(
                                        active, policy);
                                });
                        }
                        engine_completed = true;
                    });
                if (!engine_completed) {
                    continue;
                }

                for (std::size_t block_shot = 0;
                     block_shot < block_shots; ++block_shot) {
                    const std::size_t shot = block_begin + block_shot;
                    run_contained(
                        failure, static_cast<std::int64_t>(shot), [&]() {
                            bool converged =
                                scratch.converged()[block_shot] != 0U;
                            const bool exceptional =
                                scratch.exceptional()[block_shot] != 0U;
                            if (exceptional) {
                                const auto& decoded =
                                    worker.maintained_scalar_rerun(
                                        syndromes.row(shot),
                                        !classification->is_zero(shot));
                                scratch.iterations()[block_shot] =
                                    worker.bp_.last_iters();
                                converged = worker.bp_.last_converged();
                                scratch.converged()[block_shot] =
                                    converged ? std::uint8_t{1}
                                              : std::uint8_t{0};
                                exceptional_reruns.fetch_add(
                                    1, std::memory_order_relaxed);
                                if (converged) {
                                    worker.publish_maintained_bp_success(
                                        decoded, out.row(shot), want_logical);
                                }
                            }

                            int iterations =
                                scratch.iterations()[block_shot];
                            if (iterations < 0) {
                                iterations = -iterations;
                            }
                            if (out_iters != nullptr) {
                                (*out_iters)[shot] = iterations;
                            }
                            worker.last_bp_converged_ = converged;
                            if (converged) {
                                worker.last_converged_ = true;
                                satisfaction.record(shot, true);
                                return;
                            }
                            // A failed engine shot of a team is listed (the
                            // shared repairs, above) and repaired after the
                            // block's walk; an exceptional shot's posterior is
                            // this worker's own state, so it is repaired here.
                            if (shared_repairs && !exceptional) {
                                RepairList& mine =
                                    repair_lists[static_cast<std::size_t>(thread)];
                                const std::lock_guard<std::mutex> lock(mine.guard);
                                mine.items.push_back({shot, block_shot});
                                mine.open.fetch_add(1, std::memory_order_relaxed);
                                return;
                            }

                            if (exceptional) {
                                repair_shot(worker, thread, shot,
                                            worker.bp_.decoding_llrs,
                                            /*plane_ready=*/false);
                            } else {
                                repair_kept(worker, thread, scratch,
                                            {shot, block_shot});
                            }
                        });
                }
                if (shared_repairs) {
                    // This claim's listed failures, then the wait for those
                    // another worker took: the scratch rows are reused by the
                    // next claim.
                    RepairList& mine =
                        repair_lists[static_cast<std::size_t>(thread)];
                    for (;;) {
                        RepairItem item;
                        {
                            const std::lock_guard<std::mutex> lock(mine.guard);
                            if (mine.next == mine.items.size()) break;
                            item = mine.items[mine.next++];
                            mine.open.fetch_sub(1, std::memory_order_relaxed);
                        }
                        repair_listed(worker, thread, scratch, item);
                    }
                    for (;;) {
                        {
                            const std::lock_guard<std::mutex> lock(mine.guard);
                            if (mine.lent == 0) {
                                mine.items.clear();
                                mine.next = 0;
                                break;
                            }
                        }
                        std::this_thread::yield();
                    }
                }
            }
            if (!shared_repairs) {
                return;
            }
            // No claim is left: repair what the other workers still list,
            // until every worker of the team has run out of claims and lists
            // nothing (a worker counts itself only after its own list is
            // empty and returned).
            int team = threads;
#ifdef _OPENMP
            team = std::min(team, omp_get_num_threads());
#endif
            workers_out_of_claims.fetch_add(1, std::memory_order_acq_rel);
            for (;;) {
                bool repaired = false;
                for (int step = 1; step < threads; ++step) {
                    const int other = (thread + step) % threads;
                    RepairList& theirs =
                        repair_lists[static_cast<std::size_t>(other)];
                    if (theirs.open.load(std::memory_order_relaxed) <= 0) continue;
                    RepairItem item;
                    {
                        const std::lock_guard<std::mutex> lock(theirs.guard);
                        if (theirs.next == theirs.items.size()) continue;
                        item = theirs.items[theirs.next++];
                        theirs.open.fetch_sub(1, std::memory_order_relaxed);
                        ++theirs.lent;
                    }
                    repaired = true;
                    repair_listed(
                        worker, thread,
                        owner.tls_pool_[static_cast<std::size_t>(other)]
                            .maintained_native_scratch_,
                        item);
                    const std::lock_guard<std::mutex> lock(theirs.guard);
                    --theirs.lent;
                }
                if (repaired) continue;
                if (workers_out_of_claims.load(std::memory_order_acquire) >=
                    team) {
                    break;
                }
                // Nothing listed now: pause before the next look, so the
                // looking costs the working workers nothing.
                for (int poll = 0; poll < 64; ++poll) SpinWait::hint();
                std::this_thread::yield();
            }
        };

        batch_detail::run_worker_team(threads, run_worker);

        const std::uint64_t invocations = std::accumulate(
            thread_invocations.begin(), thread_invocations.end(),
            std::uint64_t{0});
        if (out_repair_invocations != nullptr) {
            *out_repair_invocations = invocations;
        }
        owner.last_flat_batch_exceptional_reruns_ =
            exceptional_reruns.load(std::memory_order_relaxed);
        if (claim_routes.load(std::memory_order_relaxed) == 1U) {
            owner.last_flat_batch_used_native_ = false;
            owner.last_flat_batch_native_vector_bytes_ = 0;
            // Every live shot ran the single-shot route, which is what the
            // owner's per-shot witness names.
            owner.last_flat_batch_per_shot_ = true;
        }
        failure.rethrow_if_failed();
        if (!satisfaction.allow_unresolved &&
            std::find(thread_failed.begin(), thread_failed.end(), 1U) !=
            thread_failed.end()) {
            LDPC_THROW(batch_failure_message);
        }
        return true;
    }
};

}  // namespace ldpc::detail

#endif  // LDPC_DECODERS_PIPELINES_DETAIL_MAINTAINED_REPAIR_BATCH_DRIVER_HPP
