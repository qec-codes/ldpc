// native_batch_runner.hpp
//
// The batch loop that BpSimdDecoder and the flat batches of BpDecoder share. It
// owns no pool: the decoder supplies one retained scratch for each worker.
//
// When a claim has fewer active shots than the decoder's crossover
// (runtime/call_shape.hpp), its callback decodes them one at a time on the
// kernel that decode() runs, with the same bytes. The decoder sets the
// crossover; zero turns this off, and every claim then enters the batch
// engine.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_NATIVE_BATCH_RUNNER_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_NATIVE_BATCH_RUNNER_HPP

#include "../../bp_executor.hpp"
#include "../../../../runtime/call_shape.hpp"
#include "../../../core/batch_types.hpp"
#include "../../../core/detail/batch_shot_failure.hpp"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc::bp_detail {

inline constexpr std::size_t kNativeBatchScratchBlockCeiling = 4096;

// Call-local execution provenance. Each worker owns and updates one instance;
// the facade reduces them only after the worker team joins. This keeps the
// benchmark witness on the route that actually ran without adding an atomic,
// allocation, or shared cache line to the message kernels.
struct NativeBatchWorkerDiagnostics {
    std::size_t nontrivial_shots = 0;
    std::size_t native_vector_bytes = 0;

    void reset() noexcept { *this = NativeBatchWorkerDiagnostics{}; }
};

struct NativeBatchScratch {
    std::vector<int> ids;
    std::vector<std::uint8_t> exceptional;
    bpsimd::InterframeWorkspace interframe;
    NativeBatchWorkerDiagnostics diagnostics;

    NativeBatchScratch() = default;
    NativeBatchScratch(const NativeBatchScratch&) noexcept {}
    NativeBatchScratch& operator=(const NativeBatchScratch&) noexcept {
        ids.clear();
        exceptional.clear();
        interframe = bpsimd::InterframeWorkspace{};
        diagnostics.reset();
        return *this;
    }
    NativeBatchScratch(NativeBatchScratch&&) = default;
    NativeBatchScratch& operator=(NativeBatchScratch&&) = default;

    std::size_t retained_bytes() const noexcept {
        return ids.capacity() * sizeof(int) + exceptional.capacity() +
               interframe.retained_bytes();
    }
};

// Vector width of this exact native claim: the width of the kernel the
// route policy chose for this call, so a witness names only a register
// the call entered. The vertical executor runs its
// scalar reference where no vector backend is available, which is what
// vertical_vector_path_active adds to the policy.
template <typename T>
std::size_t native_claim_vector_bytes(
    const BpPlan& plan,
    const bpsimd::EngineArgs<T>& active) noexcept {
    if (active.shot_count <= 0) {
        return 0;
    }
    if (plan.is_vertical()) {
        if (!bpsimd::vertical_vector_path_active(active)) {
            return 0;
        }
        return runtime::simd_kernel_vector_bytes(bpsimd::engine_kernel(
            active, runtime::KernelSchedule::Vertical));
    }
    return runtime::simd_kernel_vector_bytes(bpsimd::engine_kernel(
        active, plan.uses_flooding_recurrence()
                    ? runtime::KernelSchedule::SingleScan
                    : runtime::KernelSchedule::Horizontal));
}

template <typename T>
void record_native_claim(
    const BpPlan& plan,
    const bpsimd::EngineArgs<T>& active,
    NativeBatchWorkerDiagnostics& diagnostics) noexcept {
    if (active.shot_count <= 0) {
        return;
    }
    diagnostics.nontrivial_shots +=
        static_cast<std::size_t>(active.shot_count);
    diagnostics.native_vector_bytes = std::max(
        diagnostics.native_vector_bytes,
        native_claim_vector_bytes(plan, active));
}

// Shared pricing for the retained native worker state. Both public owners use
// it, so maintained BP and the direct facade have one sizing policy.
template <typename T>
std::size_t native_interframe_workspace_bytes(
    const BpPlan& plan,
    const bpsimd::EngineArgs<T>& args) noexcept {
    if (plan.is_vertical()) {
        if (!bpsimd::vertical_vector_path_active(args)) {
            return 0;
        }
        return bpsimd::vertical_interframe_workspace_bytes<T>(
            plan.check_count(), plan.bit_count(), plan.edge_count(),
            plan.max_col_degree());
    }
    return bpsimd::row_stream_layout<T>(
        plan.check_count(), plan.bit_count(), plan.edge_count(),
        plan.max_row_degree(), plan.uses_flooding_recurrence());
}

// One-worker whole claim. With one worker the balance blocks below buy no
// load balance, and each block boundary drains the cross-shot lanes once
// more; the loss grows with the register's lane count. A one-worker call on
// the int8 lane of at least sixteen register lanes (AVX2, AVX-512 and NEON),
// on the horizontal and flooding recurrences, therefore decodes the whole
// call, up to the scratch ceiling, as one claim. The int16 lane, the int8
// vertical recurrence, the floating lanes and every multi-worker call keep
// the balance blocks. Outputs do not depend on the block: shots are
// independent and the engine is refill-independent.
template <typename T>
bool native_batch_whole_claim(const BpPlan& plan,
                              std::size_t workers) noexcept {
    if constexpr (!std::is_same_v<T, std::int8_t>) {
        (void)plan;
        (void)workers;
        return false;
    } else {
        return workers == 1 && !plan.is_vertical() &&
               bpsimd::active_vector_bytes() / sizeof(T) >= 16;
    }
}

// The physical claim. A call of at least 512 shots per worker keeps the
// 512-shot (or balance) block. Below that the call is shared out: a worker's
// share below `per_shot_crossover` is one claim per worker and each runs shot
// by shot on the maintained single-shot route (a caller that has no per-claim
// single-shot route passes 0); a larger share is rounded up to one complete
// tile of the active vector width, so no claim enters the engine as a lone
// partial tile and fewer workers take a call of a few tiles.
//
// The logical floor. A one-worker logical call keeps the 512-shot floor, so
// small and medium batches stay one engine invocation. With several workers
// every claim drains its lanes once at its end, so fewer, larger claims win
// while each worker still has one. A call is cut into the fewest whole waves
// of claims no larger than the lane-drain floor max(128, 16 x width), one
// claim per worker per wave; a single wave is the physical cut's one claim
// per worker, rounded up to whole tiles. From four waves on the balance
// block cuts it. A single wave whose share per worker is under half a tile
// keeps the 128-shot load-balancing floor (a 64-shot call on 32 workers is one
// claim); from half a tile on it is one whole-tile claim per worker, so 256
// shots on eight workers of a 16-lane register are eight claims of 32.
template <typename T>
std::size_t native_batch_block_size(const BpPlan& plan,
                                    std::size_t shots,
                                    int threads,
                                    bool logical,
                                    std::size_t per_shot_crossover) noexcept {
    const std::size_t workers =
        static_cast<std::size_t>(std::max(1, threads));
    if (native_batch_whole_claim<T>(plan, workers)) {
        return std::min(kNativeBatchScratchBlockCeiling, shots);
    }
    const std::size_t vector_bytes = bpsimd::active_vector_bytes();
    const std::size_t width =
        vector_bytes == 0 ? 1 : vector_bytes / sizeof(T);
    const std::size_t balance = shots / (workers * std::size_t{4}) + 1;
    if (!logical) {
        const std::size_t share = (shots + workers - 1) / workers;
        if (share < per_shot_crossover) {
            return std::max<std::size_t>(share, 1);
        }
        return std::min(
            kNativeBatchScratchBlockCeiling,
            std::max(std::min<std::size_t>(512, std::max(share, width)),
                     balance));
    }

    std::size_t floor = 512;
    if (workers > 1) {
        const std::size_t wave =
            workers * std::max<std::size_t>(128, 16 * width);
        const std::size_t waves =
            std::max<std::size_t>(1, (shots + wave - 1) / wave);
        std::size_t claim = (shots + waves * workers - 1) / (waves * workers);
        const bool share_floor =
            waves > 1 || 2 * ((shots + workers - 1) / workers) < width;
        if (waves == 1) {
            claim = (claim + width - 1) / width * width;
        }
        floor = share_floor ? std::max<std::size_t>(128, claim) : claim;
    }
    return std::min(kNativeBatchScratchBlockCeiling,
                    std::max(floor, balance));
}

// Whether every claim of a physical or logical batch of `shots` engine shots,
// cut at `block`, runs shot by shot: the first claim is the widest, so the
// call does exactly when that claim is below the crossover. The prediction the
// route readback makes from the same block the call is cut at.
inline bool native_batch_every_claim_per_shot(std::size_t shots,
                                              std::size_t block,
                                              std::size_t per_shot_crossover) noexcept {
    return runtime::per_shot_route(std::min(shots, block), per_shot_crossover);
}

// How many of `threads` threads find a claim in a batch of `shots` shots cut at `block`: the workers of BpExecutor::batch_plan.
inline int native_batch_workers(std::size_t shots, std::size_t block, int threads) noexcept {
    const std::size_t claims = shots == 0 ? 0 : (shots - 1) / block + 1;
    return static_cast<int>(std::min(static_cast<std::size_t>(threads), claims));
}

// Resolve algebraic shots before entering a pointer-based message kernel.
// The optional validation-time classification is authoritative when present;
// direct-native callers leave it null and take the scan below.
template <typename T>
bool prepare_native_nontrivial_shots(
    const BpPlan& plan,
    const bpsimd::EngineArgs<T>& args,
    bpsimd::EngineArgs<T>& active,
    std::vector<int>& fallback_ids) {
    active = args;
    if (args.shot_count <= 0) {
        return true;
    }

    // An owner, which hands its plan over, has read its priors when it stored them.
    const bool allow_zero = args.kernel_plan != nullptr ? args.allow_zero_syndrome_shortcut
                                                        : bpsimd::allows_zero_syndrome_shortcut(args);
    // This prepass retires every eligible zero row. Kernels receiving the
    // remainder need neither another prior scan nor another zero-row scan.
    active.allow_zero_syndrome_shortcut = false;
    const auto syndrome_is_zero = [&](int shot) {
        if (args.shot_is_nonzero != nullptr) {
            return args.shot_is_nonzero[shot] == 0U;
        }
        if (args.check_count == 0) {
            return true;
        }
        const auto* const row =
            args.syndromes + static_cast<std::size_t>(shot) *
                                 args.syndrome_stride;
        if (!args.syndromes_packed) {
            return std::all_of(row, row + args.check_count,
                               [](std::uint8_t value) { return value == 0; });
        }
        const int full_bytes = args.check_count / 8;
        for (int byte = 0; byte < full_bytes; ++byte) {
            if (row[byte] != 0) {
                return false;
            }
        }
        const int tail_bits = args.check_count & 7;
        if (tail_bits == 0) {
            return true;
        }
        const auto mask =
            static_cast<std::uint8_t>((1U << tail_bits) - 1U);
        return (row[full_bytes] & mask) == 0;
    };

    const auto publish_posterior = [&](int shot, bool converged) {
        if (args.bit_count == 0 || args.posteriors_out == nullptr ||
            (args.posteriors_only_failed && converged)) {
            return;
        }
        T* const row = args.posteriors_out +
                       static_cast<std::size_t>(shot) *
                           args.posterior_stride;
        std::copy(args.llr_q, args.llr_q + args.bit_count, row);
    };

    const auto publish_trivial = [&](int shot, bool converged) {
        bpsimd::clear_exceptional(args, shot);
        if (bpsimd::should_publish_output(args, converged)) {
            if (converged) {
                bpsimd::publish_zero_decisions(args, shot);
            } else {
                const T tolerance = plan.uses_flooding_recurrence()
                                        ? bp::llr_zero_tolerance<T>()
                                        : T(0);
                bpsimd::publish_decisions(args, shot, false, [&](int bit) {
                    return args.llr_q[static_cast<std::size_t>(bit)] <=
                           tolerance;
                });
            }
        }
        bpsimd::publish_decode_status(
            args, shot, converged,
            converged ? 0 : args.max_iterations);
        publish_posterior(shot, converged);
    };

    if (args.max_iterations == 0 || (args.edge_count == 0 && allow_zero)) {
        for (int s = 0; s < args.shot_count; ++s) {
            const int shot = args.shot_ids[s];
            publish_trivial(shot, allow_zero && syndrome_is_zero(shot));
        }
        return true;
    }

    if (!allow_zero) return false;
    int zero_count = 0;
    for (int s = 0; s < args.shot_count; ++s) {
        zero_count += syndrome_is_zero(args.shot_ids[s]) ? 1 : 0;
    }
    if (zero_count == 0) {
        return false;
    }

    const int active_count = args.shot_count - zero_count;
    int* compact = nullptr;
    if (active_count != 0) {
        if (args.shot_id_scratch != nullptr &&
            args.shot_id_scratch_capacity >= active_count) {
            compact = args.shot_id_scratch;
        } else {
            fallback_ids.resize(static_cast<std::size_t>(active_count));
            compact = fallback_ids.data();
        }
    }

    int next = 0;
    for (int s = 0; s < args.shot_count; ++s) {
        const int shot = args.shot_ids[s];
        if (syndrome_is_zero(shot)) {
            publish_trivial(shot, true);
        } else {
            compact[next++] = shot;
        }
    }
    active.shot_ids = compact;
    active.shot_count = active_count;
    return active_count == 0;
}

struct NoNativeBatchRerun {
    void operator()(std::size_t, int) const noexcept {}
};

struct NoNativeBatchInjection {
    bool operator()(std::size_t) const noexcept { return false; }
};

// The per-shot route of a sub-width claim: `below` is the exclusive active
// shot bound (runtime::per_shot_crossover; zero disables the route),
// `vector_bytes` the register width of the per-shot object for the integer
// owner's witness (zero for a scalar body), and `run(active, shot, tid)`
// decodes one active shot of the compacted claim `active` on worker `tid`,
// publishing exactly what the engine would publish for it.
struct NoNativePerShot {
    template <typename Args>
    void operator()(const Args&, int, int) const noexcept {}
};

template <typename RunShot = NoNativePerShot>
struct NativePerShotRoute {
    std::size_t below = 0;
    std::size_t vector_bytes = 0;
    RunShot run{};
};

// Execute one already-compacted native claim while recording floating
// arithmetic that left the maintained recurrence's exact domain. From finite
// priors the min-sum recurrence forms an infinity only by an overflow and a
// NaN only by an invalid operation, so FE_INVALID/FE_OVERFLOW catches every
// non-finite result, and an exceptional intermediate that a later saturating
// operation returned to finite range; the engine reads no posterior for it
// and only clears the byte (clear_exceptional). A claim runs on one thread,
// the one whose flags are read. Pre-existing caller flags are restored after
// the probe.
template <typename T, typename Run>
void run_native_detecting_exceptional(const bpsimd::EngineArgs<T>& args,
                                      Run&& run) {
    if (args.exceptional_out == nullptr) {
        std::forward<Run>(run)();
        return;
    }

    constexpr int monitored = FE_INVALID | FE_OVERFLOW;
    const int prior = std::fetestexcept(monitored);
    std::feclearexcept(monitored);
    try {
        std::forward<Run>(run)();
    } catch (...) {
        std::feclearexcept(monitored);
        if (prior != 0) {
            std::feraiseexcept(prior);
        }
        throw;
    }
    const int raised = std::fetestexcept(monitored);
    std::feclearexcept(monitored);
    if (prior != 0) {
        std::feraiseexcept(prior);
    }
    if (raised == 0) {
        return;
    }
    // Saturating native operations can turn an overflow back into a finite
    // lane value. Conservatively rerun every active shot in this claim.
    for (int index = 0; index < args.shot_count; ++index) {
        bpsimd::mark_exceptional(args, args.shot_ids[index]);
    }
}

// One block scheduler and one engine admission point for both owners:
// BpDecoder<T>'s batches (floating T), which run a claim under
// `adoption_policy` and give a shot whose native arithmetic left the finite
// parity domain to `rerun_exceptional`, and BpSimdDecoder<T>'s (integer T),
// which count each claim in the worker's diagnostics. Scratch lookup returns
// the owning decoder's already-retained worker slot.
template <typename T, typename ScratchAt,
          typename RerunExceptional = NoNativeBatchRerun,
          typename InjectFailure = NoNativeBatchInjection,
          typename RunShot = NoNativePerShot>
void run_native_batch_blocks(
    const BpExecutor<T>& executor,
    bpsimd::EngineArgs<T> base,
    std::size_t shots,
    std::size_t block,
    int threads,
    const BpNativeAdoptionPolicy<T>* adoption_policy,
    ScratchAt&& scratch_at,
    RerunExceptional&& rerun_exceptional = {},
    InjectFailure&& inject_failure = {},
    // One bit per SimdKernel value, OR-ed for every block that actually
    // enters the engine, with the band of that block's compacted shot count.
    // Blocks partition and compact independently, so this set (not any
    // batch-global count) is what an executed-kernel witness may report.
    // One relaxed fetch_or per block; nothing per shot; nullptr costs a
    // branch per block.
    std::atomic<std::uint32_t>* executed_kernel_mask = nullptr,
    const NativePerShotRoute<RunShot>& per_shot = {}) {
    constexpr bool kFloating = std::is_floating_point_v<T>;
    std::atomic<std::size_t> next_block{0};
    detail::BatchShotFailure failure;

    // Every requested slot is reset before the team opens: the runtime may
    // grant fewer workers than requested (a dynamic team, a thread limit),
    // and the owner reduces every requested slot afterwards.
    if constexpr (!kFloating) {
        for (int tid = 0; tid < threads; ++tid) {
            scratch_at(tid).diagnostics.reset();
        }
    }
    const auto run_worker = [&](int tid) {
        NativeBatchScratch& scratch = scratch_at(tid);
        for (;;) {
            const std::size_t b0 =
                next_block.fetch_add(block, std::memory_order_relaxed);
            if (b0 >= shots) {
                break;
            }
            const std::size_t b1 = std::min(shots, b0 + block);
            const std::size_t count = b1 - b0;

            bool injected = false;
            for (std::size_t shot = b0; shot < b1; ++shot) {
                if (!inject_failure(shot)) {
                    continue;
                }
                injected = true;
                detail::run_contained(
                    failure, static_cast<std::int64_t>(shot), [&]() {
                        LDPC_THROW(
                            "injected direct SIMD BP batch failure at shot " +
                            std::to_string(shot));
                    });
            }
            if (injected) {
                continue;
            }

            bool engine_completed = false;
            detail::run_contained(
                failure, static_cast<std::int64_t>(b0), [&]() {
                    std::iota(
                        scratch.ids.begin(),
                        scratch.ids.begin() +
                            static_cast<std::vector<int>::difference_type>(
                                count),
                        static_cast<int>(b0));
                    bpsimd::EngineArgs<T> args = base;
                    args.shot_ids = scratch.ids.data();
                    args.shot_count = static_cast<int>(count);
                    args.shot_id_scratch = scratch.ids.data();
                    args.shot_id_scratch_capacity =
                        static_cast<int>(scratch.ids.size());
                    args.interframe_workspace =
                        scratch.interframe.data() != nullptr
                            ? &scratch.interframe
                            : nullptr;
                    if constexpr (kFloating) {
                        std::fill(scratch.exceptional.begin(),
                                  scratch.exceptional.begin() +
                                      static_cast<std::vector<std::uint8_t>::difference_type>(
                                          count),
                                  std::uint8_t{0});
                        args.exceptional_out = scratch.exceptional.data();
                        args.exceptional_index_base =
                            static_cast<int>(b0);
                    }
                    bpsimd::EngineArgs<T> active;
                    std::vector<int> fallback_ids;
                    if (!prepare_native_nontrivial_shots(
                            executor.plan(), args, active, fallback_ids)) {
                        if (runtime::per_shot_route(
                                static_cast<std::size_t>(active.shot_count),
                                per_shot.below)) {
                            if constexpr (!kFloating) {
                                scratch.diagnostics.nontrivial_shots +=
                                    static_cast<std::size_t>(
                                        active.shot_count);
                                scratch.diagnostics.native_vector_bytes =
                                    std::max(
                                        scratch.diagnostics.native_vector_bytes,
                                        per_shot.vector_bytes);
                            }
                            // One containment per shot, as the exceptional
                            // rerun below has: the lowest failing
                            // shot is the one reported.
                            for (int index = 0; index < active.shot_count;
                                 ++index) {
                                const int shot = active.shot_ids[index];
                                detail::run_contained(
                                    failure, static_cast<std::int64_t>(shot),
                                    [&]() { per_shot.run(active, shot, tid); });
                            }
                            engine_completed = true;
                            return;
                        }
                        if constexpr (!kFloating) {
                            record_native_claim(
                                executor.plan(), active,
                                scratch.diagnostics);
                        }
                        if (executed_kernel_mask != nullptr) {
                            executed_kernel_mask->fetch_or(
                                std::uint32_t{1}
                                    << static_cast<unsigned>(
                                           active.kernel_plan
                                               ->for_shots(static_cast<
                                                          std::size_t>(
                                                   active.shot_count))
                                               .kernel),
                                std::memory_order_relaxed);
                        }
                        if constexpr (kFloating) {
                            run_native_detecting_exceptional(active, [&]() {
                                executor.run_native_adopted(
                                    active, *adoption_policy);
                            });
                        } else {
                            executor.run(active);
                        }
                    }
                    engine_completed = true;
                });
            if constexpr (kFloating) {
                if (!engine_completed) {
                    continue;
                }
                for (std::size_t shot = b0; shot < b1; ++shot) {
                    if (scratch.exceptional[shot - b0] == 0U) {
                        continue;
                    }
                    detail::run_contained(
                        failure, static_cast<std::int64_t>(shot),
                        [&]() { rerun_exceptional(shot, tid); });
                }
            }
        }
    };

    batch_detail::run_worker_team(threads, run_worker);
    failure.rethrow_if_failed();
}

}  // namespace ldpc::bp_detail

#endif  // LDPC_DECODERS_BP_CPU_SIMD_NATIVE_BATCH_RUNNER_HPP
