// serial_ensemble_dispatch.cpp
//
// Chooses, at run time, which kernel decodes many shots of an ensemble at once,
// and calls it.
//
// Compile this file for the baseline instruction set only: it finds out what
// the CPU can do before any AVX2 or AVX-512 unit is entered. LDPC_DISABLE_SIMD
// removes every vector route and leaves the public records unchanged.
//
// It includes three parts at their own places:
// serial_ensemble_dispatch_policy.inc (work, memory and the Auto policy),
// serial_ensemble_dispatch_capabilities.inc (what this build and CPU can run)
// and serial_ensemble_nodelane_driver.inc (the drivers for one shot). The
// symbols are explained in serial_ensemble_backend.hpp.

#include "serial_ensemble_backend_internal.hpp"
#include "../../bp/shared/bp_fixed_point.hpp"
#include "serial_ensemble_edge_i16.hpp"

#include "../../bp/shared/bp_row_cache.hpp"
#include "../../../core/error.hpp"
#include "../../core/detail/spin_wait.hpp"
#include "../serial_ensemble_team.hpp"
#include "../../../runtime/backend_registry.hpp"
#include "../../../utils/axis_layering.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(LDPC_TSAN_STD_THREADS)
#include <barrier>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace ldpc::ensemble_simd {

template <typename Scalar>
struct HorizontalBatchScratch<Scalar>::Impl {
    std::vector<detail::WorkerScratch<Scalar>> workers;
    std::vector<size_t> nonzero_shots;
    std::vector<detail::TileMetrics> tile_metrics;
    // The asynchronous member cohort's one shared per-shot cutoff table.
    // Retained across calls like every other pool here, and never touched by a
    // member-major call.
    detail::AsyncCohortCutoffState async_cutoff;
};

template <typename Scalar>
HorizontalBatchScratch<Scalar>::HorizontalBatchScratch()
    : impl_(std::make_unique<Impl>()) {}

template <typename Scalar>
HorizontalBatchScratch<Scalar>::~HorizontalBatchScratch() = default;

template <typename Scalar>
HorizontalBatchScratch<Scalar>::HorizontalBatchScratch(
    HorizontalBatchScratch&&) noexcept = default;

template <typename Scalar>
HorizontalBatchScratch<Scalar>& HorizontalBatchScratch<Scalar>::operator=(
    HorizontalBatchScratch&&) noexcept = default;

template class HorizontalBatchScratch<float>;
template class HorizontalBatchScratch<double>;
template class HorizontalBatchScratch<std::int16_t>;

// The dense compatibility default for the tile-local finaliser. This virtual
// member is called from every span-stream precision, but its body is ISA
// neutral; instantiate it once here so neither an AVX2 nor an AVX-512 object
// contributes a foldable code copy.
template <typename Scalar>
bool HorizontalSpanFinaliser<Scalar>::compact_retirement_payload()
    const noexcept {
    return false;
}

template bool
HorizontalSpanFinaliser<float>::compact_retirement_payload() const noexcept;
template bool
HorizontalSpanFinaliser<double>::compact_retirement_payload() const noexcept;
template bool HorizontalSpanFinaliser<
    std::int16_t>::compact_retirement_payload() const noexcept;

template <typename Scalar>
size_t HorizontalSpanFinaliser<Scalar>::compact_posterior_members(
    size_t member_count) const noexcept {
    return member_count;
}

template size_t HorizontalSpanFinaliser<float>::compact_posterior_members(
    size_t) const noexcept;
template size_t HorizontalSpanFinaliser<double>::compact_posterior_members(
    size_t) const noexcept;
template size_t HorizontalSpanFinaliser<
    std::int16_t>::compact_posterior_members(size_t) const noexcept;

// The one path from a scratch object to its body; see the declaration.
struct HorizontalScratchAccess {
    template <typename Scalar>
    static std::unique_ptr<typename HorizontalBatchScratch<Scalar>::Impl>&
    body(HorizontalBatchScratch<Scalar>& scratch) noexcept {
        return scratch.impl_;
    }

    template <typename Scalar>
    static const std::unique_ptr<typename HorizontalBatchScratch<Scalar>::Impl>&
    body(const HorizontalBatchScratch<Scalar>& scratch) noexcept {
        return scratch.impl_;
    }
};

namespace detail {

bool runtime_has_avx2() noexcept {
#if defined(LDPC_DISABLE_SIMD)
    return false;
// Every AVX2 object this TU can dispatch to, so the probe exists whenever one
// of them does. The node-lane object is listed even though the CMake block
// that builds it also builds the cross-shot tile: a probe that answers "no"
// because a different object was not built is a silent capability decline.
#elif (defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2) || \
       defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2))
    return runtime::process_simd_backend_allows(
               runtime::CpuSimdBackend::Avx2) &&
           runtime::cpu_simd_capabilities().avx2;
#else
    return false;
#endif
}

bool runtime_has_avx512() noexcept {
#if defined(LDPC_DISABLE_SIMD)
    return false;
#elif (defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512) || \
       defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_AVX512) || \
       defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_AVX512) || \
       defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512))
    const auto& capabilities = runtime::cpu_simd_capabilities();
    return runtime::process_simd_backend_allows(
               runtime::CpuSimdBackend::Avx512) &&
           capabilities.avx512f && capabilities.avx512dq;
#else
    return false;
#endif
}

bool runtime_has_avx512bw() noexcept {
#if defined(LDPC_DISABLE_SIMD)
    return false;
#elif (defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_AVX512) ||          \
       defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_AVX512) || \
       defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512))
    return runtime_has_avx512() &&
           runtime::cpu_simd_capabilities().avx512bw;
#else
    return false;
#endif
}

// The wider probe, for the objects that work on 8-bit and 16-bit
// lanes: the int16 and int8 node lanes, the int16 edge row and the
// int16 vertical wave. It is F + DQ (everything above,
// XCR0 included, asked through the same cached answer) plus AVX512BW
// (vpaddsw/vpsubsw/vpabsw/ vpcmpw with 16-bit opmasks) and AVX512VL,
// which is what encodes those masked forms at 256 bits. A separate
// function beside runtime_has_avx512(), so an F+DQ machine without
// BW or VL keeps every backend that needs neither.
bool runtime_has_avx512bw_vl() noexcept {
#if defined(LDPC_DISABLE_SIMD)
    return false;
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512)
    return runtime_has_avx512bw() &&
           runtime::cpu_simd_capabilities().avx512vl;
#else
    return false;
#endif
}

// ISA linkage discipline: every ISA-neutral allocation body, instantiated
// once here. Written inline in the shared driver template (or as
// SpanCutoffState members), both per-ISA TUs emit their own weak COMDAT copy
// of every std::vector growth and std::fill_n body (same mangled name,
// different `-m` flags), and the linker keeps one by archive order (libstdc++'s
// `_M_default_append` uses ymm in the AVX2 copy and zmm in the AVX-512 copy).
// Defined here they are compiled with baseline flags;
// all run once per span or call.

template <typename Scalar>
PackedSyndromeView resolve_packed_syndromes(
    const HorizontalBatchInput<Scalar>& input) {
    // Does not pack on the caller's behalf: the byte-path
    // syndrome_is_zero() early-exits at the first nonzero check, while packing
    // reads all check_count. The packed form is used only when the caller
    // already has one (the Sinter b8 shot path); an empty view means the byte
    // path.
    PackedSyndromeView view;
    if (input.check_count <= 0 || input.syndromes_packed == nullptr) {
        return view;
    }
    view.bytes_per_shot =
        (static_cast<std::size_t>(input.check_count) + 7U) / 8U;
    const unsigned tail = static_cast<unsigned>(input.check_count) & 7U;
    view.last_mask = tail == 0U
                         ? std::uint8_t{0xFFU}
                         : static_cast<std::uint8_t>((1U << tail) - 1U);
    view.rows = input.syndromes_packed;
    view.stride = input.syndrome_packed_stride;
    return view;
}

void prepare_span_cutoff(SpanCutoffState& cutoff,
                         std::size_t span_capacity,
                         int correction_limit) {
    const std::size_t rounds =
        span_capacity * static_cast<std::size_t>(correction_limit);
    if (cutoff.earliest_rounds.size() < rounds) {
        cutoff.earliest_rounds.resize(rounds);
    }
    if (cutoff.earliest_counts.size() < span_capacity) {
        cutoff.earliest_counts.resize(span_capacity);
        cutoff.cutoff_round.resize(span_capacity);
        cutoff.cutoff_known.resize(span_capacity);
    }
}

void reset_span_cutoff(SpanCutoffState& cutoff,
                       std::size_t span_size,
                       int max_iterations) {
    std::fill_n(cutoff.earliest_counts.begin(),
                static_cast<std::ptrdiff_t>(span_size), 0);
    std::fill_n(cutoff.cutoff_round.begin(),
                static_cast<std::ptrdiff_t>(span_size), max_iterations);
    std::fill_n(cutoff.cutoff_known.begin(),
                static_cast<std::ptrdiff_t>(span_size),
                static_cast<std::uint8_t>(0));
}

// The cohort's shared table. Grow-only, like every other cross-shot pool: the
// stride is part of the layout, so a changed correction
// limit rebuilds the K-smallest list.
void prepare_async_cohort_cutoff(AsyncCohortCutoffState& cutoff,
                                 std::size_t shot_count,
                                 int correction_limit,
                                 bool arrival) {
    const std::size_t wanted = std::max<std::size_t>(shot_count, 1);
    // The arrival rule's ticket and admission words: grown only by a chunk
    // that runs it, so a complete-round chunk allocates neither.
    cutoff.arrival = arrival;
    if (arrival && cutoff.arrival_capacity < wanted) {
        cutoff.tickets = std::make_unique<std::atomic<int>[]>(wanted);
        cutoff.admitted =
            std::make_unique<std::atomic<std::uint64_t>[]>(2 * wanted);
        cutoff.arrival_capacity = wanted;
    }
    // K = 1 publishes through a monotone atomic-min CAS on the packed word, so
    // the guard and the K-smallest list have no writer at all and are not
    // allocated. The residency model still prices them (an upper bound the
    // gate's decisions are anchored to); only the realised block goes away.
    const bool guarded = correction_limit > 1;
    if (cutoff.capacity < wanted) {
        // std::atomic is neither copyable nor movable, so these two
        // arrays are owned outright. Value-initialised: an atomic
        // int starts at zero and an atomic_flag starts clear.
        cutoff.cutoff = std::make_unique<std::atomic<int>[]>(wanted);
        cutoff.guard.reset();
        cutoff.capacity = wanted;
        cutoff.correction_limit = 0;
    }
    if (guarded && cutoff.guard == nullptr) {
        cutoff.guard = std::make_unique<std::atomic_flag[]>(cutoff.capacity);
        cutoff.earliest_counts.resize(cutoff.capacity);
        cutoff.correction_limit = 0;
    }
    const std::size_t rounds =
        guarded ? cutoff.capacity * static_cast<std::size_t>(correction_limit)
                : std::size_t{0};
    if (cutoff.correction_limit != correction_limit ||
        cutoff.earliest_rounds.size() < rounds) {
        cutoff.earliest_rounds.assign(rounds, 0);
        cutoff.correction_limit = correction_limit;
    }
}

void reset_async_cohort_cutoff(AsyncCohortCutoffState& cutoff,
                               std::size_t shot_count) {
    const bool guarded = cutoff.correction_limit > 1;
    for (std::size_t shot = 0; shot < shot_count; ++shot) {
        // Unknown is a sentinel no lane round reaches: the span stream's
        // budget branch retires such a lane in the same round and writes the
        // same count, and a word that still holds it says the shot's cutoff is
        // not yet proven, which the parked-failure resolution reads.
        cutoff.cutoff[shot].store(kAsyncCohortCutoffUnknown,
                                  std::memory_order_relaxed);
        if (guarded) {
            cutoff.guard[shot].clear(std::memory_order_relaxed);
            cutoff.earliest_counts[shot] = 0;
        }
        if (cutoff.arrival) {
            cutoff.tickets[shot].store(0, std::memory_order_relaxed);
            cutoff.admitted[2 * shot].store(0, std::memory_order_relaxed);
            cutoff.admitted[2 * shot + 1].store(0, std::memory_order_relaxed);
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
}

void async_cohort_arrive(AsyncCohortCutoffState& cutoff, std::size_t position,
                         int member) noexcept {
    // The ticket orders the shot's convergences as they reach the table; the
    // admission bit is read only after the join, so it needs no ordering of
    // its own. The K-th ticket's store is the one other members poll.
    const int ticket =
        cutoff.tickets[position].fetch_add(1, std::memory_order_acq_rel);
    if (ticket >= cutoff.correction_limit) {
        return;
    }
    const auto bit = static_cast<unsigned>(member) % 64U;
    cutoff.admitted[2 * position + static_cast<std::size_t>(member) / 64U]
        .fetch_or(std::uint64_t{1} << bit, std::memory_order_relaxed);
    if (ticket == cutoff.correction_limit - 1) {
        cutoff.cutoff[position].store(0, std::memory_order_release);
    }
}

void async_cohort_admitted_words(const AsyncCohortCutoffState& cutoff,
                                 std::size_t position,
                                 std::uint64_t* words) noexcept {
    words[0] = cutoff.admitted[2 * position].load(std::memory_order_relaxed);
    words[1] =
        cutoff.admitted[2 * position + 1].load(std::memory_order_relaxed);
}

void async_cohort_admit(AsyncCohortCutoffState& cutoff, std::size_t position,
                        int round) noexcept {
    std::atomic<int>& word = cutoff.cutoff[position];
    if (cutoff.correction_limit == 1) {
        // K = 1: the K-smallest list is one slot and its K-th entry is the
        // minimum convergence round of the shot's members, so the whole
        // insertion is a monotone atomic-min CAS (the same published value,
        // the same non-increasing sequence, and no store to a shared guard
        // line). Same-round ties are resolved at finalisation, which admits
        // every member whose round equals the cutoff, in ascending member id.
        int published = word.load(std::memory_order_relaxed);
        while (round < published &&
               !word.compare_exchange_weak(published, round,
                                           std::memory_order_release,
                                           std::memory_order_relaxed)) {
        }
        return;
    }
    // The read path never takes this guard, and a convergence publication
    // happens at most member_count times per shot for a whole call. The wait
    // is the team wait policy (core/detail/spin_wait.hpp): it lets an
    // oversubscribed guard owner run, then blocks until the owner's release
    // below notifies it.
    ldpc::detail::SpinWait wait;
    while (cutoff.guard[position].test_and_set(std::memory_order_acquire)) {
        if (!wait.pause()) {
            if constexpr (ldpc::detail::kSpinWaitBlocks) {
                cutoff.guard[position].wait(true, std::memory_order_relaxed);
            }
        }
    }
    const int limit = cutoff.correction_limit;
    int* const rounds = cutoff.earliest_rounds.data() +
                        position * static_cast<std::size_t>(limit);
    int& count = cutoff.earliest_counts[position];
    // Keep the K smallest rounds ascending; once full the last can only stay
    // or fall, so later members' work is safely capped at that round.
    if (count < limit || round < rounds[limit - 1]) {
        const int slot = static_cast<int>(
            std::lower_bound(rounds, rounds + count, round) - rounds);
        const int last = count < limit ? count : limit - 1;
        for (int index = last; index > slot; --index) {
            rounds[index] = rounds[index - 1];
        }
        rounds[slot] = round;
        count = std::min(count + 1, limit);
        if (count == limit) {
            // Monotone by construction: every store is made under this
            // shot's guard and the list's last entry never rises.
            assert(rounds[limit - 1] <= word.load(std::memory_order_relaxed));
            word.store(rounds[limit - 1], std::memory_order_release);
        }
    }
    cutoff.guard[position].clear(std::memory_order_release);
    if constexpr (ldpc::detail::kSpinWaitBlocks) {
        // The standard library counts its own waiters and issues no wake-up
        // when the guard had none.
        cutoff.guard[position].notify_all();
    }
}

void reset_tile_metrics(std::vector<TileMetrics>& tile_metrics,
                        int thread_count,
                        bool collect_statistics) {
    if (collect_statistics) {
        tile_metrics.assign(static_cast<std::size_t>(thread_count),
                            TileMetrics{});
    } else {
        // Retain high-water capacity but expose no stale observations.
        tile_metrics.clear();
    }
}

std::size_t worker_span_capacity(std::size_t nonzero_count,
                                 std::size_t tile_count,
                                 int thread_count,
                                 int worker_id,
                                 int width,
                                 bool refill) noexcept {
    // One definition of the static worker-span partition's per-worker width,
    // published beside the byte model it feeds, so the cutoff sizing here,
    // the resident-byte model and the executed driver cannot re-derive it
    // differently.
    return horizontal_worker_span_capacity(
        nonzero_count, tile_count, static_cast<std::size_t>(thread_count),
        static_cast<std::size_t>(worker_id), static_cast<std::size_t>(width),
        refill);
}

// Release one pool's heap block outright. `clear()` retains capacity and
// `shrink_to_fit()` is non-binding, so the swap idiom is the only spelling
// that is guaranteed to hand the memory back.
template <typename Pool>
void release_pool(Pool& pool) noexcept {
    Pool().swap(pool);
}

// Size one pool to exactly `count` elements, releasing first whenever the
// retained capacity is not the requested one: a plain `resize()` never gives
// capacity back and libstdc++ grows a non-empty vector to max(requested,
// 2 * current), both leaving bytes the call's price does not describe;
// resizing from empty allocates the request and nothing more.
template <typename Pool>
void fit_pool(Pool& pool, std::size_t count) {
    if (pool.capacity() != count) {
        release_pool(pool);
    }
    pool.resize(count);
}

// Exact-fit without the touch. Reserve exactly `count` elements and leave the
// pool empty, so the pages this block occupies are still untouched when the
// team starts and the stream that owns them writes them first (see
// async_first_touch_worker()). A pool that is already exactly the right size
// is left alone: it is a reuse, its pages are resident, and re-touching them
// would only cost a pass.
template <typename Pool>
void reserve_pool(Pool& pool, std::size_t count) {
    if (pool.size() == count && pool.capacity() == count) {
        return;
    }
    if (pool.capacity() != count) {
        release_pool(pool);
        pool.reserve(count);
    } else {
        pool.clear();
    }
}

// The asynchronous cohort's variant of prepare_span_cutoff() above:
// exact, so a call priced at a narrow span cannot keep the
// record a wider earlier span grew. Member-major calls keep the grow-only
// spelling.
void fit_span_cutoff(SpanCutoffState& cutoff,
                     std::size_t span_capacity,
                     int correction_limit) {
    fit_pool(cutoff.earliest_rounds,
             span_capacity * static_cast<std::size_t>(correction_limit));
    fit_pool(cutoff.earliest_counts, span_capacity);
    fit_pool(cutoff.cutoff_round, span_capacity);
    fit_pool(cutoff.cutoff_known, span_capacity);
}

// Every pool one worker record owns, released outright: the state of a worker
// the current call does not run.
template <typename Scalar>
void release_worker_storage(WorkerScratch<Scalar>& worker) noexcept {
    release_pool(worker.posterior);
    release_pool(worker.c2b);
    release_pool(worker.history);
    release_pool(worker.syndrome_lane_bits);
    release_pool(worker.syndrome_lane_seed);
    release_pool(worker.decision_bits);
    release_pool(worker.decision_bits_wide);
    // The eighteen vertical control arrays: the largest thing an any-axis
    // worker owns, so an idle worker released under the cohort's priced gate
    // must hand them back too.
    release_pool(worker.row_min1);
    release_pool(worker.row_min2);
    release_pool(worker.row_min3);
    release_pool(worker.row_min1_edge);
    release_pool(worker.row_min2_edge);
    release_pool(worker.row_min3_edge);
    release_pool(worker.row_known);
    release_pool(worker.row_parity);
    release_pool(worker.column_parked);
    release_pool(worker.column_message);
    release_pool(worker.template_min1);
    release_pool(worker.template_min2);
    release_pool(worker.template_min3);
    release_pool(worker.template_min1_edge);
    release_pool(worker.template_min2_edge);
    release_pool(worker.template_min3_edge);
    release_pool(worker.template_known);
    release_pool(worker.template_parity);
    release_pool(worker.cutoff.earliest_rounds);
    release_pool(worker.cutoff.earliest_counts);
    release_pool(worker.cutoff.cutoff_round);
    release_pool(worker.cutoff.cutoff_known);
    worker.packed_syndromes = PackedSyndromeView{};
    worker.storage_mode = 0;
}

// The entry transition, declared in the internal header: every priced body
// the retained team still holds goes back to the allocator, and the worker
// records stay so a later regrow reuses them. See the declaration for why the
// calls that do not run a team are the ones that must do this.
template <typename Scalar>
void release_priced_worker_storage(
    std::vector<WorkerScratch<Scalar>>& worker_scratch) noexcept {
    for (WorkerScratch<Scalar>& worker : worker_scratch) {
        if ((worker.storage_mode & kStorageModeAsyncCohort) != 0) {
            release_worker_storage(worker);
        }
    }
}

template <typename Scalar>
void release_foreign_worker_storage(
    std::vector<WorkerScratch<Scalar>>& worker_scratch,
    const AsyncFirstTouchPlan& plan,
    std::size_t workers) noexcept {
    const auto own = [&plan](const WorkerScratch<Scalar>& worker) noexcept {
        return worker.posterior.capacity() == plan.posterior &&
               worker.c2b.capacity() == plan.c2b &&
               worker.history.capacity() == plan.history &&
               worker.syndrome_lane_bits.capacity() == plan.check_count &&
               worker.syndrome_lane_seed.capacity() == plan.check_count &&
               (plan.wide_decision_bits ? worker.decision_bits_wide.capacity()
                                        : worker.decision_bits.capacity()) == plan.bit_count;
    };
    bool keep = plan.active;
    for (std::size_t index = 0; keep && index < worker_scratch.size(); ++index) {
        const WorkerScratch<Scalar>& worker = worker_scratch[index];
        keep = (worker.storage_mode & kStorageModeAsyncCohort) == 0 ||
               (index < workers && own(worker));
    }
    if (!keep) {
        release_priced_worker_storage(worker_scratch);
    }
}

// The storage-ownership routine for one worker record. Rule, stated once:
//   * Member-major calls keep grow-only pools;
//   * Asynchronous-cohort calls are exact-fit because their whole-team ceiling
//     is an admission gate: an idle worker is released outright
//     (release_worker_storage()), and no high-water capacity survives a team,
//     span or storage-form change;
//   * across a storage transition the bodies the new mode does not read are
//     released in both directions (a retained body is invisible to every
//     gate).
// The span cutoff record is grow-only under an ordinary member-major call and
// released on a transition.
template <typename Scalar>
void bind_worker_storage_mode(WorkerScratch<Scalar>& worker,
                              bool async_cohort) {
    const std::uint8_t mode = static_cast<std::uint8_t>(
        (async_cohort ? kStorageModeAsyncCohort : 0U) | kStorageModeBound);
    if (worker.storage_mode != mode) {
        release_pool(worker.cutoff.earliest_rounds);
        release_pool(worker.cutoff.earliest_counts);
        release_pool(worker.cutoff.cutoff_round);
        release_pool(worker.cutoff.cutoff_known);
        worker.storage_mode = mode;
    }
}

template <typename Scalar>
AsyncFirstTouchPlan build_async_first_touch_plan(
    const HorizontalBatchInput<Scalar>& input,
    int width) noexcept {
    const std::size_t lanes = static_cast<std::size_t>(width);
    AsyncFirstTouchPlan plan;
    plan.active = true;
    plan.posterior = static_cast<std::size_t>(input.bit_count) * lanes;
    plan.c2b = static_cast<std::size_t>(input.edge_count) * lanes;
    plan.history = (input.schedule_flags & kScheduleRoundMinimumHistory) != 0U
                       ? plan.posterior
                       : 0;
    plan.check_count = static_cast<std::size_t>(input.check_count);
    plan.bit_count = static_cast<std::size_t>(input.bit_count);
    plan.wide_decision_bits = width > 16;
    return plan;
}

template <typename Scalar>
void async_first_touch_worker(WorkerScratch<Scalar>& worker,
                              const AsyncFirstTouchPlan& plan) {
    if (!plan.active) {
        return;
    }
    // Every one of these was reserved to exactly this size by
    // prepare_worker_scratch_team() before the team started, so the resize
    // below allocates nothing and cannot throw: it walks the reserved block
    // value-initialising it, on the stream that is the sole writer of it
    // afterwards. A pool that already had
    // this size is left untouched.
    worker.posterior.resize(plan.posterior);
    worker.c2b.resize(plan.c2b);
    worker.history.resize(plan.history);
    worker.syndrome_lane_bits.resize(plan.check_count);
    worker.syndrome_lane_seed.resize(plan.check_count);
    if (plan.wide_decision_bits) {
        worker.decision_bits_wide.resize(plan.bit_count);
    } else {
        worker.decision_bits.resize(plan.bit_count);
    }
}

template <typename Scalar>
void prepare_worker_scratch_team(
    const HorizontalBatchInput<Scalar>& input,
    std::vector<WorkerScratch<Scalar>>& worker_scratch,
    const PackedSyndromeView& packed,
    int thread_count,
    int width,
    std::size_t nonzero_count,
    std::size_t tile_count,
    bool refill,
    bool async_cohort,
    std::size_t cutoff_span_override) {
    const std::size_t lanes = static_cast<std::size_t>(width);
    const std::size_t threads = static_cast<std::size_t>(thread_count);
    if (worker_scratch.size() < threads) {
        // Never destroy retained idle workers when a later call requests a
        // smaller team; a subsequent regrow reuses their aligned allocations.
        worker_scratch.resize(threads);
    }
    const std::size_t posterior_count =
        static_cast<std::size_t>(input.bit_count) * lanes;
    const std::size_t c2b_count =
        static_cast<std::size_t>(input.edge_count) * lanes;
    // Members 0 and 1's round-minimum tile, one posterior's size, where the
    // call keeps the planes; released on every other call.
    const std::size_t history_count =
        (input.schedule_flags & kScheduleRoundMinimumHistory) != 0U
            ? posterior_count
            : 0;
    // Ownership first, over the whole retained team: whatever this storage
    // form does not read is released before anything is grown
    // (bind_worker_storage_mode()). An idle worker is released under
    // the asynchronous cohort (a team shrinking from three
    // workers to one would otherwise park two full states outside the admitted
    // price); the team object is never destroyed, so a regrow reuses the
    // records. A larger declined call runs the grow-only member-major route, and a
    // later admitted cohort must not sit behind its high water.
    for (std::size_t index = 0; index < worker_scratch.size(); ++index) {
        WorkerScratch<Scalar>& worker = worker_scratch[index];
        if (async_cohort && index >= threads) {
            release_worker_storage(worker);
            continue;
        }
        bind_worker_storage_mode(worker, async_cohort);
        // Width 32 alone needs a 32-bit lane word. Release the inactive slab
        // on a width transition so retained bytes always describe the route
        // that can actually read them; the <=16 paths keep uint16_t storage.
        if (width > 16) {
            release_pool(worker.decision_bits);
        } else {
            release_pool(worker.decision_bits_wide);
        }
    }
    for (int worker_id = 0; worker_id < thread_count; ++worker_id) {
        WorkerScratch<Scalar>& worker =
            worker_scratch[static_cast<std::size_t>(worker_id)];
        if (async_cohort) {
            // Exact-fit, and empty: the block is reserved here, where an
            // exception may still legally propagate, and value-initialised
            // inside the team by the stream that owns it; see
            // async_first_touch_worker(). Reserving keeps the pages
            // untouched until then; the size the model
            // charges is the reserved capacity either way.
            reserve_pool(worker.posterior, posterior_count);
            reserve_pool(worker.c2b, c2b_count);
        } else {
            worker.posterior.resize(posterior_count);
            worker.c2b.resize(c2b_count);
        }
        if (history_count == 0) {
            release_pool(worker.history);
        } else if (async_cohort) {
            reserve_pool(worker.history, history_count);
        } else {
            worker.history.resize(history_count);
        }
        if (async_cohort) {
            reserve_pool(worker.syndrome_lane_bits,
                         static_cast<std::size_t>(input.check_count));
            reserve_pool(worker.syndrome_lane_seed,
                         static_cast<std::size_t>(input.check_count));
            if (width > 16) {
                reserve_pool(worker.decision_bits_wide,
                             static_cast<std::size_t>(input.bit_count));
            } else {
                reserve_pool(worker.decision_bits,
                             static_cast<std::size_t>(input.bit_count));
            }
        } else {
            worker.syndrome_lane_bits.resize(
                static_cast<std::size_t>(input.check_count));
            worker.syndrome_lane_seed.resize(
                static_cast<std::size_t>(input.check_count));
            // One lane mask per bit, reused by every convergence test of
            // every round of every member pass this worker runs.
            if (width > 16) {
                worker.decision_bits_wide.resize(
                    static_cast<std::size_t>(input.bit_count));
            } else {
                worker.decision_bits.resize(
                    static_cast<std::size_t>(input.bit_count));
            }
        }
        // The call's packed rows, so the two span helpers reach them
        // through the scratch they already take.
        worker.packed_syndromes = packed;
        // The widest span this worker can be handed, so the span stream never
        // allocates inside the parallel region either.
        const std::size_t span_capacity =
            cutoff_span_override != 0
                ? cutoff_span_override
                : worker_span_capacity(nonzero_count, tile_count,
                                       thread_count, worker_id, width,
                                       refill);
        if (async_cohort) {
            fit_span_cutoff(worker.cutoff,
                            std::max<std::size_t>(span_capacity, 1),
                            input.correction_limit);
        } else {
            prepare_span_cutoff(worker.cutoff,
                                std::max<std::size_t>(span_capacity, 1),
                                input.correction_limit);
        }
    }
}

// ---------------------------------------------------------------------------
// Node-as-lane layout construction (ISA-neutral)
// ---------------------------------------------------------------------------

namespace {

// The one tiler. Every entry point forwards here with the same four graph
// facts; nothing about a lane value reaches it, which is why the int16 iteration
// runs the identical tiles the f32 one does and why the adoption shape
// measured at one precision is the shape executed at the other.
void build_node_lane_layout_impl(int check_count,
                                 int bit_count,
                                 const int* csr_ptr,
                                 const int* csr_ind,
                                 const int* member_order,
                                 int width,
                                 NodeLaneLayout& layout,
                                 axis_layering::WaveDecomposition* prepared = nullptr) {
    if (width < 1 || width > 32) {
        LDPC_THROW("node-lane vector width must be in [1, 32]");
    }
    const int checks = check_count;
    const size_t lanes = static_cast<size_t>(width);

    layout.width = width;
    layout.wave_count = 0;
    layout.tile_count = 0;
    layout.slot_count = 0;
    layout.max_tile_slots = 0;
    layout.slot_col.clear();
    layout.reads = {};
    layout.slot_active.clear();
    layout.tile_slot_begin.clear();
    layout.tile_row.clear();
    layout.tile_degree.clear();
    layout.wave_units.clear();
    layout.tile_slot_begin.push_back(0);
    if (checks == 0) {
        return;
    }

    axis_layering::WaveDecomposition waves;
    if (prepared == nullptr) {
        std::vector<int> row_wave;
        std::vector<int> column_wave;
        // Preserve the composed helper's complete order validation before
        // tiling an unprepared order, as the sector tilers do.
        axis_layering::build_wave_decomposition(
            csr_ptr, csr_ind,
            std::span<const int>(member_order, static_cast<size_t>(checks)),
            checks, bit_count, waves, row_wave, column_wave);
        prepared = &waves;
    }

    // The shared level pass has grouped this graph's validated order.
    // Rows in one wave are pairwise column-disjoint; stable degree sorting
    // preserves the member's order among equal-degree rows.
    const int wave_count = prepared->wave_count;
    const std::vector<int>& wave_begin = prepared->wave_begin;
    std::vector<int>& ordered = prepared->ordered;
    layout.wave_count = wave_count;
    const auto degree_of = [csr_ptr](int row) {
        return csr_ptr[static_cast<size_t>(row) + 1] -
               csr_ptr[static_cast<size_t>(row)];
    };
    for (int wave = 1; wave <= wave_count; ++wave) {
        const auto begin =
            ordered.begin() +
            static_cast<std::ptrdiff_t>(wave_begin[
                static_cast<size_t>(wave)]);
        const auto end =
            ordered.begin() +
            static_cast<std::ptrdiff_t>(wave_begin[
                static_cast<size_t>(wave) + 1U]);
        std::stable_sort(begin, end, [&](int left, int right) {
            return degree_of(left) > degree_of(right);
        });
    }

    // The wave sizes the policy's layer geometry is about, taken from the
    // boundaries the tiler is already standing on. O(wave_count) and no second
    // decomposition.
    layout.wave_units.reserve(static_cast<size_t>(wave_count));
    for (int wave = 1; wave <= wave_count; ++wave) {
        layout.wave_units.push_back(
            wave_begin[static_cast<size_t>(wave) + 1U] -
            wave_begin[static_cast<size_t>(wave)]);
    }

    // What a tile requires is that its lanes are pairwise column-disjoint:
    // that is what makes the kernels' scatter conflict-free with no conflict
    // detection at all. Rows of one wave satisfy it by construction, so
    // `width` rows at a time inside a wave is the base layout.
    //
    // Cross-wave tail packing fills the one place that leaves empty. Cutting a
    // wave into consecutive chunks leaves exactly one sub-width tile per wave,
    // and its empty lanes are pure padding: the kernel issues them on every
    // slot of that tile and they carry nothing. A row of the next wave may
    // fill one when it is column-disjoint from the rows already in the tile,
    // and then the tile is pairwise disjoint like every other.
    //
    // The iteration stays exact, for a reason the level pass itself gives. A
    // wave-w row that conflicts with the moved row must precede it in the
    // member order (otherwise the moved row's own level would not be w+1),
    // so it lies in an earlier tile of wave w and has already scattered by the
    // time this tile runs; and the moved row is column-disjoint from every
    // other row of its own wave by definition, so nothing it displaced reads a
    // posterior it has not written. The moved row therefore reads exactly the
    // posteriors it read before and is read by exactly the rows that read it
    // before. Outputs are byte-identical; only the lane occupancy changes.
    //
    // A candidate deeper than the tail tile's deepest row is refused. A
    // tile issues `width` lanes for `max degree` slots, so one deeper
    // lane makes every other lane of the tile pay for it: the deepest
    // compatible rows can cost more slots than they fill, while the bounded
    // form adds none. The last wave has no next wave, so its tail tile
    // keeps its padding; that residual is one tile per member.
    std::vector<uint8_t> packed_away(static_cast<size_t>(checks), 0U);
    std::vector<int> tile_rows_buffer(lanes, -1);
    std::vector<int> column_stamp(static_cast<size_t>(bit_count), -1);
    int stamp = 0;
    for (int wave = 1; wave <= wave_count; ++wave) {
        const int wave_first = wave_begin[static_cast<size_t>(wave)];
        const int wave_last = wave_begin[static_cast<size_t>(wave) + 1U];
        int cursor = wave_first;
        while (cursor < wave_last) {
            int tile_rows = 0;
            while (cursor < wave_last && tile_rows < width) {
                const int row = ordered[static_cast<size_t>(cursor++)];
                if (!packed_away[static_cast<size_t>(row)]) {
                    tile_rows_buffer[static_cast<size_t>(tile_rows++)] = row;
                }
            }
            if (tile_rows == 0) {
                continue;
            }
            if (tile_rows < width && wave < wave_count) {
                const int next_first =
                    wave_begin[static_cast<size_t>(wave) + 1U];
                const int next_last =
                    wave_begin[static_cast<size_t>(wave) + 2U];
                ++stamp;
                int ceiling = 0;
                for (int lane = 0; lane < tile_rows; ++lane) {
                    const int row =
                        tile_rows_buffer[static_cast<size_t>(lane)];
                    ceiling = std::max(ceiling, degree_of(row));
                    for (int slot = csr_ptr[static_cast<size_t>(row)];
                         slot < csr_ptr[static_cast<size_t>(row) + 1]; ++slot) {
                        column_stamp[static_cast<size_t>(
                            csr_ind[static_cast<size_t>(slot)])] = stamp;
                    }
                }
                for (int scan = next_first;
                     scan < next_last && tile_rows < width; ++scan) {
                    const int row = ordered[static_cast<size_t>(scan)];
                    if (packed_away[static_cast<size_t>(row)] ||
                        degree_of(row) > ceiling) {
                        continue;
                    }
                    bool disjoint = true;
                    for (int slot = csr_ptr[static_cast<size_t>(row)];
                         slot < csr_ptr[static_cast<size_t>(row) + 1]; ++slot) {
                        if (column_stamp[static_cast<size_t>(
                                csr_ind[static_cast<size_t>(slot)])] == stamp) {
                            disjoint = false;
                            break;
                        }
                    }
                    if (!disjoint) {
                        continue;
                    }
                    for (int slot = csr_ptr[static_cast<size_t>(row)];
                         slot < csr_ptr[static_cast<size_t>(row) + 1]; ++slot) {
                        column_stamp[static_cast<size_t>(
                            csr_ind[static_cast<size_t>(slot)])] = stamp;
                    }
                    packed_away[static_cast<size_t>(row)] = 1U;
                    tile_rows_buffer[static_cast<size_t>(tile_rows++)] = row;
                }
                // A tile's slot loop is bounded by its deepest row, so keep
                // this one descending like every other.
                std::stable_sort(
                    tile_rows_buffer.begin(),
                    tile_rows_buffer.begin() +
                        static_cast<std::ptrdiff_t>(tile_rows),
                    [&](int left, int right) {
                        return degree_of(left) > degree_of(right);
                    });
            }
            int max_degree = 0;
            for (size_t lane = 0; lane < lanes; ++lane) {
                const int row =
                    static_cast<int>(lane) < tile_rows
                        ? tile_rows_buffer[lane]
                        : -1;
                const int degree = row < 0 ? 0 : degree_of(row);
                layout.tile_row.push_back(row);
                layout.tile_degree.push_back(degree);
                max_degree = std::max(max_degree, degree);
            }
            layout.max_tile_slots =
                std::max(layout.max_tile_slots, max_degree);
            for (int slot = 0; slot < max_degree; ++slot) {
                uint32_t active = 0;
                for (size_t lane = 0; lane < lanes; ++lane) {
                    const int row =
                        static_cast<int>(lane) < tile_rows
                            ? tile_rows_buffer[lane]
                            : -1;
                    const int degree = row < 0 ? 0 : degree_of(row);
                    if (slot < degree) {
                        const int edge =
                            csr_ptr[static_cast<size_t>(row)] + slot;
                        layout.slot_col.push_back(
                            csr_ind[static_cast<size_t>(edge)]);
                        active |= uint32_t{1} << lane;
                    } else {
                        // Padding has no effect on the row or its output.
                        layout.slot_col.push_back(0);
                    }
                }
                layout.slot_active.push_back(active);
                ++layout.slot_count;
            }
            ++layout.tile_count;
            layout.tile_slot_begin.push_back(layout.slot_count);
        }
    }
}

}  // namespace

// The true median of a pooled wave-size multiset. The
// median of an even count is the lower of the two middles: the clause this
// feeds is a floor, so rounding a median upward would admit a cohort on a wave
// size no member actually has.
void summarise_wave_units(std::vector<int>& pooled,
                          HorizontalNodeLaneShape& shape) {
    if (pooled.empty()) {
        shape.median_units = 0;
        return;
    }
    std::sort(pooled.begin(), pooled.end());
    shape.median_units =
        static_cast<size_t>(pooled[(pooled.size() - 1U) / 2U]);
}

void build_node_lane_layout(int check_count,
                            int bit_count,
                            const int* csr_ptr,
                            const int* csr_ind,
                            const int* member_order,
                            int width,
                            NodeLaneLayout& layout) {
    build_node_lane_layout_impl(check_count, bit_count, csr_ptr, csr_ind,
                                member_order, width, layout);
}

void build_node_lane_layout(const HorizontalBatchInputF32& input,
                            const int* member_order,
                            int width,
                            NodeLaneLayout& layout) {
    build_node_lane_layout_impl(input.check_count, input.bit_count,
                                input.csr_ptr, input.csr_ind, member_order,
                                width, layout);
}

void build_node_lane_layout(int check_count,
                            int bit_count,
                            const int* csr_ptr,
                            const int* csr_ind,
                            axis_layering::WaveDecomposition waves,
                            int width,
                            NodeLaneLayout& layout) {
    build_node_lane_layout_impl(check_count, bit_count, csr_ptr, csr_ind,
                                nullptr, width, layout, &waves);
}

void build_node_lane_layout(const HorizontalBatchInputI16& input,
                            const int* member_order,
                            int width,
                            NodeLaneLayout& layout) {
    build_node_lane_layout_impl(input.check_count, input.bit_count,
                                input.csr_ptr, input.csr_ind, member_order,
                                width, layout);
}

void build_node_lane_layout(const HorizontalBatchInputF64& input,
                            const int* member_order,
                            int width,
                            NodeLaneLayout& layout) {
    build_node_lane_layout_impl(input.check_count, input.bit_count,
                                input.csr_ptr, input.csr_ind, member_order,
                                width, layout);
}

namespace {

// One register of words, one a lane: the source registers they come from, and
// each word's place in them.
template <size_t kReadLanes>
struct ReadSlot {
    std::array<int, kReadLanes> source;
    std::array<std::uint16_t, kReadLanes> place;
    // The edge of each lane in `lanes`; `fresh` marks a column's first read.
    std::array<int, kReadLanes> edge;
    uint32_t lanes = 0, fresh = 0;
    size_t sources = 0;
    // The class of the slot (NodeLaneReads::kinds), once every lane has its place (classify).
    size_t kind = 0;

    // Adds the register that begins at `word`; the place of its first word.
    size_t add(size_t word) noexcept {
        source[sources] = static_cast<int>(word);
        return sources++ * kReadLanes;
    }
    void read(size_t lane, size_t word) noexcept {
        size_t i = 0;
        while (i < sources && static_cast<size_t>(source[i]) != word / kReadLanes * kReadLanes) ++i;
        const size_t from = i < sources ? i * kReadLanes : add(word / kReadLanes * kReadLanes);
        place[lane] = static_cast<std::uint16_t>(from + word % kReadLanes);
    }
    // Finds the class for a look-up of `registers`.
    size_t classify(size_t registers) noexcept {
        bool whole = sources == 1U;
        for (size_t lane = 0; whole && lane < kReadLanes; ++lane) whole = place[lane] == lane;
        const size_t named = sources > registers ? kReadLanes : std::max(std::bit_ceil(sources), size_t{2});
        return kind = whole ? 0U : static_cast<size_t>(std::countr_zero(named));
    }
    // Adds the sources and the place of each word in them, or the words
    // themselves where the class has as many as there are lanes.
    void emit(size_t registers, AlignedVector<std::uint16_t>& index, std::vector<std::uint32_t>& stream) const {
        const size_t named = size_t{1} << kind;
        const bool words = named == kReadLanes;
        const auto index_of = [&](unsigned at) {
            if (registers >= NodeLaneReads::kAvx512) return at;
            const unsigned half = at % 8U * 2U + (at & 8U) * 16U + (at & 16U) * 4U;
            return (registers == NodeLaneReads::kNeon ? at * 2U : half) * 0x0101U + 0x0100U;
        };
        if (named != 1U && !words) {
            index.resize(index.size() + kReadLanes);
            std::transform(place.begin(), place.end(), index.end() - kReadLanes,
                           [&](unsigned at) { return static_cast<std::uint16_t>(index_of(at)); });
        }
        for (size_t i = 0; i < named; ++i)
            stream.push_back(static_cast<std::uint32_t>(words ? source[place[i] / kReadLanes] + place[i] % kReadLanes
                                                              : source[i < sources ? i : 0U]));
    }
};

template <size_t kReadLanes>
size_t build_reads(int bit_count,
                   const int* csr_ptr,
                   const int* csr_ind,
                   bool numbered,
                   NodeLaneReads::Registers registers,
                   NodeLaneLayout& layout,
                   std::vector<int>& edges) {
    using ReadSlot = ReadSlot<kReadLanes>;
    constexpr size_t kKinds = NodeLaneReads::kinds_of(kReadLanes);
    if (layout.width != static_cast<int>(kReadLanes)) LDPC_THROW("node-lane reads need as many lanes as a register has words");
    const auto columns = static_cast<size_t>(bit_count);
    const auto tiles = static_cast<size_t>(layout.tile_count);
    const auto slots = static_cast<size_t>(layout.slot_count);
    NodeLaneReads& reads = layout.reads;
    reads = {};
    const size_t idle = (columns + kReadLanes - 1U) / kReadLanes * kReadLanes;
    reads.columns = columns;
    reads.base = idle + kReadLanes;
    const size_t last_registers = numbered ? idle / kReadLanes : 0U;
    reads.kinds.assign((tiles + 1U) * kKinds, 0U);
    if (numbered) reads.column.reserve(columns);
    std::vector<std::uint32_t> stream;
    edges.assign(slots * kReadLanes, -1);

    // Each column's word; -1 until a tile reads the column and numbers it.
    std::vector<int> word(columns, -1);
    if (!numbered) std::iota(word.begin(), word.end(), 0);
    // The lanes of a tile that read one register, an edge a lane; a lane that
    // reads it more than once is in as many groups. The columns no tile has
    // read are registers of their own, the k-th of each lane the k-th.
    struct Group {
        uint32_t lanes;
        int next;
        int source;
        uint32_t size;
        std::array<int, kReadLanes> edge;
        std::array<std::uint16_t, kReadLanes> place;
    };
    constexpr size_t kDeepest = 64;
    constexpr int kWidth = static_cast<int>(kReadLanes);
    const auto opened = static_cast<int>(kDeepest);
    std::vector<ReadSlot> filled(static_cast<size_t>(layout.max_tile_slots));
    std::vector<int> by_size(std::min(filled.size(), kDeepest) * kReadLanes + 1U);
    std::vector<int> head(kDeepest + reads.base / kReadLanes + slots, -1);
    const auto groups = std::make_unique_for_overwrite<Group[]>(by_size.size());
    std::vector<size_t> order(filled.size());

    for (size_t tile = 0; tile < tiles; ++tile) {
        const auto first_slot = static_cast<size_t>(layout.tile_slot_begin[tile]);
        const size_t depth = static_cast<size_t>(layout.tile_slot_begin[tile + 1U]) - first_slot;
        const int* const rows = layout.tile_row.data() + tile * kReadLanes;
        for (size_t slot = 0; slot < depth; ++slot) {
            filled[slot].lanes = filled[slot].fresh = 0U;
            filled[slot].sources = 0U;
        }
        if (depth <= kDeepest) {
            int count = 0;
            groups[0].lanes = groups[0].size = 0U;
            groups[0].next = -1;
            for (size_t lane = 0; lane < kReadLanes; ++lane) {
                if (rows[lane] < 0) continue;
                int unread = 0;
                for (int e = csr_ptr[rows[lane]]; e < csr_ptr[rows[lane] + 1]; ++e) {
                    const int at = word[static_cast<size_t>(csr_ind[e])];
                    const int source = at < 0 ? unread : opened + at / kWidth;
                    unread += at < 0;
                    int* link = &head[static_cast<size_t>(source)];
                    int group = *link < 0 ? count : *link;
                    while ((groups[static_cast<size_t>(group)].lanes >> lane & 1U) != 0U) {
                        link = &groups[static_cast<size_t>(group)].next;
                        group = *link < 0 ? count : *link;
                    }
                    *link = group;
                    Group& held = groups[static_cast<size_t>(group)];
                    held.lanes |= uint32_t{1} << lane;
                    held.source = source;
                    held.edge[lane] = e;
                    held.place[lane] = static_cast<std::uint16_t>(at < 0 ? 0 : at % kWidth);
                    ++held.size;
                    count += group == count;
                    groups[static_cast<size_t>(count)].lanes = groups[static_cast<size_t>(count)].size = 0U;
                    groups[static_cast<size_t>(count)].next = -1;
                }
            }
            // The largest first; each goes to the first slot that is free in all
            // of its lanes, or in as many as one takes, and the rest to the next.
            std::array<int, kReadLanes + 1U> begin{};
            for (int i = 0; i < count; ++i) ++begin[kReadLanes - groups[static_cast<size_t>(i)].size];
            for (int sum = 0, *of = begin.data(); of != begin.data() + begin.size(); ++of) sum += std::exchange(*of, sum);
            for (int i = 0; i < count; ++i) {
                const Group& group = groups[static_cast<size_t>(i)];
                head[static_cast<size_t>(group.source)] = -1;
                by_size[static_cast<size_t>(begin[kReadLanes - group.size]++)] = i;
            }
            std::array<std::uint64_t, kReadLanes> open;
            open.fill(depth == kDeepest ? ~std::uint64_t{0} : (std::uint64_t{1} << depth) - 1U);
            for (int i = 0; i < count; ++i) {
                const Group& group = groups[static_cast<size_t>(by_size[static_cast<size_t>(i)])];
                for (uint32_t rest = group.lanes; rest != 0U;) {
                    std::uint64_t fit = ~std::uint64_t{0};
                    uint32_t taken = 0;
                    for (uint32_t lanes = rest; lanes != 0U; lanes &= lanes - 1U) {
                        const std::uint64_t both = fit & open[static_cast<size_t>(std::countr_zero(lanes))];
                        taken |= both == 0U ? 0U : lanes & (~lanes + 1U);
                        fit = both == 0U ? fit : both;
                    }
                    ReadSlot& slot = filled[static_cast<size_t>(std::countr_zero(fit))];
                    const std::uint64_t closed = fit & (~fit + 1U);
                    size_t from = 0;
                    if (group.source < opened) {
                        slot.fresh |= taken;
                    } else {
                        from = slot.add(static_cast<size_t>(group.source - opened) * kReadLanes);
                    }
                    slot.lanes |= taken;
                    rest ^= taken;
                    for (; taken != 0U; taken &= taken - 1U) {
                        const auto lane = static_cast<size_t>(std::countr_zero(taken));
                        open[lane] ^= closed;
                        slot.edge[lane] = group.edge[lane];
                        slot.place[lane] = static_cast<std::uint16_t>(from + group.place[lane]);
                    }
                }
            }
        } else {
            for (size_t lane = 0; lane < kReadLanes; ++lane)
                for (int i = 0; i < layout.tile_degree[tile * kReadLanes + lane]; ++i) {
                    ReadSlot& slot = filled[static_cast<size_t>(i)];
                    slot.edge[lane] = csr_ptr[rows[lane]] + i;
                    slot.lanes |= uint32_t{1} << lane;
                    const int at = word[static_cast<size_t>(csr_ind[slot.edge[lane]])];
                    if (at < 0) {
                        slot.fresh |= uint32_t{1} << lane;
                    } else {
                        slot.read(lane, static_cast<size_t>(at));
                    }
                }
        }
        // The columns read here first take the next numbers, slot by slot, and
        // the idle lanes read the register of the largest word.
        std::uint32_t* const kinds = reads.kinds.data() + tile * kKinds;
        for (size_t i = 0; i < depth; ++i) {
            ReadSlot& slot = filled[i];
            if (slot.fresh != 0U) {
                size_t at = slot.add(reads.column.size());
                for (uint32_t lanes = slot.fresh; lanes != 0U; lanes &= lanes - 1U) {
                    const auto lane = static_cast<size_t>(std::countr_zero(lanes));
                    slot.place[lane] = static_cast<std::uint16_t>(at++);
                    reads.column.push_back(static_cast<std::uint16_t>(csr_ind[slot.edge[lane]]));
                }
            }
            if (const uint32_t none = ~slot.lanes & (~0U >> (32U - kReadLanes)); none != 0U) {
                const size_t at = slot.add(idle);
                for (uint32_t lanes = none; lanes != 0U; lanes &= lanes - 1U) {
                    const auto lane = static_cast<size_t>(std::countr_zero(lanes));
                    slot.place[lane] = static_cast<std::uint16_t>(at + lane);
                }
            }
            ++kinds[slot.classify(registers)];
        }
        std::array<size_t, kKinds> next{};
        for (size_t kind = 1; kind < kKinds; ++kind) next[kind] = next[kind - 1U] + kinds[kind - 1U];
        for (size_t slot = 0; slot < depth; ++slot) order[next[filled[slot].kind]++] = slot;
        for (size_t i = 0; i < depth; ++i) {
            const ReadSlot& slot = filled[order[i]];
            const size_t at = (first_slot + i) * kReadLanes;
            slot.emit(registers, reads.index, stream);
            std::fill_n(layout.slot_col.data() + at, kReadLanes, 0);
            for (uint32_t lanes = slot.lanes; lanes != 0U; lanes &= lanes - 1U) {
                const auto lane = static_cast<size_t>(std::countr_zero(lanes));
                const int column = csr_ind[slot.edge[lane]];
                edges[at + lane] = slot.edge[lane];
                layout.slot_col[at + lane] = column;
                word[static_cast<size_t>(column)] = static_cast<int>(reads.base + at + lane);
            }
            layout.slot_active[first_slot + i] = slot.lanes;
        }
    }
    for (size_t c = 0; c < columns; ++c) {
        if (word[c] >= 0) continue;
        word[c] = static_cast<int>(reads.column.size());
        reads.column.push_back(static_cast<std::uint16_t>(c));
    }
    reads.number.resize(reads.column.size());
    for (size_t i = 0; i < reads.column.size(); ++i) reads.number[reads.column[i]] = static_cast<std::uint16_t>(i);
    // The last loop, its registers in the order of their classes.
    std::vector<ReadSlot> last(last_registers);
    std::uint32_t* const kinds = reads.kinds.data() + tiles * kKinds;
    for (size_t i = 0; i < last_registers; ++i) {
        for (size_t lane = 0; lane < kReadLanes; ++lane) {
            const size_t number = i * kReadLanes + lane;
            last[i].read(lane, number < columns ? static_cast<size_t>(word[reads.column[number]]) : idle + lane);
        }
        ++kinds[last[i].classify(registers)];
    }
    for (size_t kind = 0; kind < kKinds; ++kind)
        for (size_t i = 0; i < last_registers; ++i) {
            if (last[i].kind != kind) continue;
            reads.final_at.push_back(static_cast<std::uint16_t>(i * kReadLanes));
            last[i].emit(registers, reads.index, stream);
        }
    stream.insert(stream.end(), word.begin(), word.end());
    if (reads.base + slots * kReadLanes > size_t{1} << 16) reads.wide_source.assign(stream.begin(), stream.end());
    else reads.source.assign(stream.begin(), stream.end());
    reads.index.shrink_to_fit();
    size_t cost = 0;
    for (size_t i = 0; i < reads.kinds.size(); ++i) cost += reads.kinds[i] * (8U + (size_t{1} << i % kKinds));
    return cost;
}

}  // namespace

size_t build_node_lane_reads(int bit_count,
                             const int* csr_ptr,
                             const int* csr_ind,
                             bool numbered,
                             NodeLaneReads::Registers registers,
                             NodeLaneLayout& layout,
                             std::vector<int>& edges) {
    if (registers == NodeLaneReads::kAvx512Wide)
        return build_reads<kHorizontalVectorWidthAvx512I16>(bit_count, csr_ptr, csr_ind, numbered, registers, layout,
                                                            edges);
    return build_reads<NodeLaneReads::kLanes>(bit_count, csr_ptr, csr_ind, numbered, registers, layout, edges);
}

// The two live instantiations of every helper the shared driver template
// calls out of line (ISA linkage discipline): one definition each, compiled
// here with baseline flags, linked by every per-ISA object at both precisions.
template PackedSyndromeView resolve_packed_syndromes<float>(
    const HorizontalBatchInputF32&);
template PackedSyndromeView resolve_packed_syndromes<double>(
    const HorizontalBatchInputF64&);
template AsyncFirstTouchPlan build_async_first_touch_plan<float>(
    const HorizontalBatchInputF32&, int) noexcept;
template AsyncFirstTouchPlan build_async_first_touch_plan<double>(
    const HorizontalBatchInputF64&, int) noexcept;
template void async_first_touch_worker<float>(WorkerScratchF32&,
                                              const AsyncFirstTouchPlan&);
template void async_first_touch_worker<double>(WorkerScratchF64&,
                                               const AsyncFirstTouchPlan&);
template void prepare_worker_scratch_team<float>(
    const HorizontalBatchInputF32&, std::vector<WorkerScratchF32>&,
    const PackedSyndromeView&, int, int, std::size_t, std::size_t, bool, bool,
    std::size_t);
template void prepare_worker_scratch_team<double>(
    const HorizontalBatchInputF64&, std::vector<WorkerScratchF64>&,
    const PackedSyndromeView&, int, int, std::size_t, std::size_t, bool, bool,
    std::size_t);
template void release_priced_worker_storage<float>(
    std::vector<WorkerScratchF32>&) noexcept;
template void release_priced_worker_storage<double>(
    std::vector<WorkerScratchF64>&) noexcept;
template void release_foreign_worker_storage<float>(
    std::vector<WorkerScratchF32>&, const AsyncFirstTouchPlan&, std::size_t) noexcept;
template void release_foreign_worker_storage<double>(
    std::vector<WorkerScratchF64>&, const AsyncFirstTouchPlan&, std::size_t) noexcept;
// The third instantiation: the int16 message store shares every one of these
// helpers unchanged (they are lane bookkeeping and allocation, and the
// message format enters only in the arithmetic).
template PackedSyndromeView resolve_packed_syndromes<std::int16_t>(
    const HorizontalBatchInputI16&);
template AsyncFirstTouchPlan build_async_first_touch_plan<std::int16_t>(
    const HorizontalBatchInputI16&, int) noexcept;
template void async_first_touch_worker<std::int16_t>(
    WorkerScratchI16&, const AsyncFirstTouchPlan&);
template void prepare_worker_scratch_team<std::int16_t>(
    const HorizontalBatchInputI16&, std::vector<WorkerScratchI16>&,
    const PackedSyndromeView&, int, int, std::size_t, std::size_t, bool, bool,
    std::size_t);
template void release_priced_worker_storage<std::int16_t>(
    std::vector<WorkerScratchI16>&) noexcept;
template void release_foreign_worker_storage<std::int16_t>(
    std::vector<WorkerScratchI16>&, const AsyncFirstTouchPlan&, std::size_t) noexcept;

}  // namespace detail

AsyncCohortCutoffTable::AsyncCohortCutoffTable()
    : state_(std::make_unique<detail::AsyncCohortCutoffState>()) {}
AsyncCohortCutoffTable::~AsyncCohortCutoffTable() = default;
AsyncCohortCutoffTable::AsyncCohortCutoffTable(
    AsyncCohortCutoffTable&&) noexcept = default;
AsyncCohortCutoffTable& AsyncCohortCutoffTable::operator=(
    AsyncCohortCutoffTable&&) noexcept = default;

void AsyncCohortCutoffTable::begin_chunk(std::size_t shots,
                                         int correction_limit,
                                         bool arrival) {
    detail::prepare_async_cohort_cutoff(*state_, shots, correction_limit,
                                        arrival);
    detail::reset_async_cohort_cutoff(*state_, shots);
}

const std::atomic<int>* AsyncCohortCutoffTable::words() const noexcept {
    return state_->cutoff.get();
}

void AsyncCohortCutoffTable::publish(void* table, int shot,
                                     int round) noexcept {
    detail::async_cohort_admit(
        *static_cast<AsyncCohortCutoffTable*>(table)->state_,
                       static_cast<std::size_t>(shot), round);
}

void AsyncCohortCutoffTable::arrive(void* arrival, int shot,
                                    int /*round*/) noexcept {
    const Arrival& context = *static_cast<const Arrival*>(arrival);
    detail::async_cohort_arrive(*context.table->state_,
                                static_cast<std::size_t>(shot),
                                context.member);
}

ensemble_detail::MemberMask128 AsyncCohortCutoffTable::admitted(
    std::size_t shot) const noexcept {
    std::uint64_t words[2];
    detail::async_cohort_admitted_words(*state_, shot, words);
    return ensemble_detail::MemberMask128({words[0], words[1]});
}


#include "serial_ensemble_dispatch_policy.inc"

#include "serial_ensemble_dispatch_capabilities.inc"

namespace {

template <typename Scalar>
AsyncCohortResidency horizontal_cohort_residency(
    const HorizontalBatchScratch<Scalar>& scratch) noexcept {
    AsyncCohortResidency residency;
    const auto& body = HorizontalScratchAccess::body(scratch);
    if (!body) {
        // A moved-from scratch owns nothing.
        return residency;
    }
    residency.worker_capacity = body->workers.capacity();
    for (const detail::WorkerScratch<Scalar>& worker : body->workers) {
        ++residency.worker_records;
        residency.worker_bytes +=
            detail::async_cohort_worker_retained_bytes(worker);
    }
    // The extra state, as the model prices it: the shared cutoff table and
    // the retained control objects. The packed syndrome mirror is chunk
    // state that the member-major route holds too, and the team vector's own
    // records are the containers of the per-worker bodies already counted
    // above, so neither belongs to the figure the ceiling bounds.
    residency.extra_bytes =
        detail::async_cohort_cutoff_bytes(body->async_cutoff) +
        body->nonzero_shots.capacity() * sizeof(size_t) +
        body->tile_metrics.capacity() * sizeof(detail::TileMetrics);
    residency.shared_bytes =
        residency.extra_bytes +
        body->workers.capacity() * sizeof(detail::WorkerScratch<Scalar>);
    residency.retained_bytes =
        residency.worker_bytes + residency.shared_bytes;
    return residency;
}

template <typename Scalar>
void release_priced_scratch(HorizontalBatchScratch<Scalar>& scratch) noexcept {
    auto& body = HorizontalScratchAccess::body(scratch);
    if (!body) {
        // A moved-from scratch object owns nothing; there is nothing to hand
        // back and nothing to rebuild here.
        return;
    }
    detail::release_priced_worker_storage(body->workers);
}

}  // namespace

AsyncCohortResidency horizontal_async_cohort_residency(
    const HorizontalBatchScratchF32& scratch) noexcept {
    return horizontal_cohort_residency<float>(scratch);
}

AsyncCohortResidency horizontal_async_cohort_residency(
    const HorizontalBatchScratchF64& scratch) noexcept {
    return horizontal_cohort_residency<double>(scratch);
}

void horizontal_release_priced_scratch(
    HorizontalBatchScratchF32& scratch) noexcept {
    release_priced_scratch<float>(scratch);
}

void horizontal_release_priced_scratch(
    HorizontalBatchScratchF64& scratch) noexcept {
    release_priced_scratch<double>(scratch);
}

void horizontal_release_priced_scratch(
    HorizontalBatchScratchI16& scratch) noexcept {
    release_priced_scratch<std::int16_t>(scratch);
}

namespace {

template <typename Scalar>
HorizontalBatchReport run_horizontal_batch_force(
    const HorizontalBatchInput<Scalar>& source_input,
    HorizontalBatchOutput<Scalar>& output,
    HorizontalBatchScratch<Scalar>& scratch) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
#if defined(LDPC_DISABLE_SIMD)
    (void)input;
    (void)output;
    (void)scratch;
    LDPC_THROW("serial-ensemble SIMD was disabled at compile time");
#elif defined(LDPC_HAVE_ANY_HORIZONTAL_SIMD)
    const bool available = []() noexcept {
        if constexpr (std::is_same_v<Scalar, std::int16_t>) {
            // The integer object needs AVX-512BW on top of the F+DQ pair that
            // makes the floating selector non-scalar. The route also honours
            // the typed process cap in an AVX-512-only reduced build.
            return horizontal_i16_available();
        }
        return horizontal_selected_backend_kind() !=
               HorizontalBackendKind::Scalar;
    }();
    if (!available) {
        LDPC_THROW(
            "forced serial-ensemble SIMD is unavailable in this process (the "
            "CPU lacks the instruction set or LDPC_SIMD_BACKEND caps it)");
    }
    auto& body = HorizontalScratchAccess::body(scratch);
    if (!body) {
        body = std::make_unique<
            typename HorizontalBatchScratch<Scalar>::Impl>();
    }
    return run_selected_simd_backend(
        input, output, body->workers, body->nonzero_shots, body->tile_metrics,
        body->async_cutoff);
#else
    (void)input;
    (void)output;
    (void)scratch;
    LDPC_THROW(
        "no serial-ensemble SIMD backend was compiled for this architecture");
#endif
}

}  // namespace

HorizontalBatchReport run_horizontal_batch_prevalidated_force_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    HorizontalBatchScratchF32& scratch) {
    return run_horizontal_batch_force<float>(input, output, scratch);
}

HorizontalBatchReport run_horizontal_batch_prevalidated_force_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    HorizontalBatchScratchF64& scratch) {
    return run_horizontal_batch_force<double>(input, output, scratch);
}

// The int16 vertical cross-shot entry. It lives here because the scratch body is
// private to this translation unit, and every other cross-shot entry reaches it
// through the same accessor. The scalar oracle stays in
// serial_ensemble_vertical_i16.cpp, with the per-member arithmetic it is about.
HorizontalBatchReport run_vertical_cross_shot_batch_i16(
    const VerticalBatchInputI16& source_input,
    HorizontalBatchOutputI16& output,
    HorizontalBatchScratchI16& scratch) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
#if defined(LDPC_DISABLE_SIMD)
    (void)output;
    (void)scratch;
    LDPC_THROW("serial-ensemble SIMD was disabled at compile time");
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16) || \
    defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_AVX512) || \
    defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_NEON)
    if (!vertical_cross_shot_i16_available()) {
        LDPC_THROW(kVerticalCrossShotI16NoObjectReason);
    }
    auto& body = HorizontalScratchAccess::body(scratch);
    if (!body) {
        body = std::make_unique<HorizontalBatchScratchI16::Impl>();
    }
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_AVX512)
    const size_t requested =
        input.horizontal.vector_width != 0
            ? input.horizontal.vector_width
            : kVerticalCrossShotVectorWidthAvx2I16;
    if (requested >= kVerticalCrossShotVectorWidthAvx512I16 &&
        vertical_cross_shot_i16_widest_vector_width() ==
            kVerticalCrossShotVectorWidthAvx512I16) {
        return detail::run_vertical_cross_shot_batch_avx512_i16(
            input, output, body->workers, body->nonzero_shots,
            body->tile_metrics, body->async_cutoff);
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16)
    return detail::run_vertical_cross_shot_batch_avx2_i16(
        input, output, body->workers, body->nonzero_shots,
        body->tile_metrics, body->async_cutoff);
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_NEON)
    return detail::run_vertical_cross_shot_batch_neon_i16(
        input, output, body->workers, body->nonzero_shots,
        body->tile_metrics, body->async_cutoff);
#else
    return detail::run_vertical_cross_shot_batch_avx512_i16(
        input, output, body->workers, body->nonzero_shots,
        body->tile_metrics, body->async_cutoff);
#endif
#else
    (void)output;
    (void)scratch;
    LDPC_THROW(kVerticalCrossShotI16NoObjectReason);
#endif
}

HorizontalBatchReport run_horizontal_batch_prevalidated_force_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    HorizontalBatchScratchI16& scratch) {
    return run_horizontal_batch_force<std::int16_t>(input, output, scratch);
}

HorizontalBatchReport run_horizontal_batch_scalar_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output) {
    return detail::run_horizontal_batch_scalar<std::int16_t>(input, output);
}

void HorizontalScalarMemberScratchI16::prepare(int members,
                                               int bits,
                                               int edges,
                                               int workers) {
    if (members < 0 || bits < 0 || edges < 0) {
        LDPC_THROW(
            "the int16 scalar member scratch needs non-negative dimensions");
    }
    const size_t member_slots = static_cast<size_t>(members);
    const size_t posterior_values =
        member_slots * (static_cast<size_t>(bits) + 1U);
    const size_t c2b_values = member_slots * static_cast<size_t>(edges);
    if (posterior.size() != posterior_values) {
        posterior.assign(posterior_values, std::int16_t{0});
    }
    if (c2b.size() != c2b_values) {
        c2b.assign(c2b_values, std::int16_t{0});
    }
    if (member_converged.size() != member_slots) {
        member_converged.assign(member_slots, std::uint8_t{0});
    }
    if (member_rounds.size() != member_slots) {
        member_rounds.assign(member_slots, 0);
    }
    // Grow-only, like every worker-indexed pool here: a narrower later call
    // keeps the wider vector and the rethrow loop walks only its own team.
    if (worker_exceptions.size() < static_cast<size_t>(std::max(workers, 0))) {
        worker_exceptions.resize(static_cast<size_t>(std::max(workers, 0)));
    }
}

HorizontalBatchReport run_horizontal_batch_scalar_member_parallel_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    HorizontalScalarMemberScratchI16& scratch) {
    return detail::run_horizontal_batch_scalar_member_parallel_i16(
        input, output, scratch);
}

namespace {

// The baseline forms, for a call that runs neither the AVX2 nor the NEON object.
// Identical bytes to the vector body by construction (an int16 widens exactly
// and `step` is a power of two), so which one runs is invisible to every
// output.
template <typename Scalar>
void dequantise_baseline(const std::int16_t* source,
                         Scalar* destination,
                         size_t count,
                         Scalar step) noexcept {
    for (size_t index = 0; index < count; ++index) {
        destination[index] = static_cast<Scalar>(source[index]) * step;
    }
}

// The same runtime question the decode itself asked, asked once more here so
// the conversion runs on the object the decode ran on: the process cap is
// inside the probe, the decoder's own `backend=` cap (`forced`, `cap`) is
// asked here. Defined only where a caller exists: every use below sits under
// the same pair of macros, so a build without the AVX2 object would otherwise
// carry an unreferenced anonymous-namespace function and warn on it.
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
inline bool dequantise_use_avx2(bool forced, runtime::CpuSimdBackend cap) noexcept {
    return detail::runtime_has_avx2() &&
           (!forced || runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Avx2));
}
#endif

}  // namespace

void fixed_point_dequantise(const std::int16_t* source,
                            float* destination,
                            size_t count,
                            float step,
                            [[maybe_unused]] bool forced,
                            [[maybe_unused]] runtime::CpuSimdBackend cap) noexcept {
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
    if (dequantise_use_avx2(forced, cap)) {
        detail::fixed_point_dequantise_avx2(source, destination, count, step);
        return;
    }
#endif
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
    if (runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon) &&
        (!forced || runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Neon))) {
        detail::fixed_point_dequantise_neon(source, destination, count, step);
        return;
    }
#endif
    dequantise_baseline(source, destination, count, step);
}

void fixed_point_dequantise(const std::int16_t* source,
                            double* destination,
                            size_t count,
                            double step,
                            [[maybe_unused]] bool forced,
                            [[maybe_unused]] runtime::CpuSimdBackend cap) noexcept {
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
    if (dequantise_use_avx2(forced, cap)) {
        detail::fixed_point_dequantise_avx2(source, destination, count, step);
        return;
    }
#endif
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
    if (runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon) &&
        (!forced || runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Neon))) {
        detail::fixed_point_dequantise_neon(source, destination, count, step);
        return;
    }
#endif
    dequantise_baseline(source, destination, count, step);
}

// The tally, on its own (see the declaration): the boundary converts per row
// on demand, while the tally is a property of the whole published block.
uint64_t fixed_point_saturated_count(const std::int16_t* source,
                                     size_t count,
                                     [[maybe_unused]] bool forced,
                                     [[maybe_unused]] runtime::CpuSimdBackend cap) noexcept {
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
    if (dequantise_use_avx2(forced, cap)) {
        return detail::fixed_point_saturated_count_avx2(source, count);
    }
#endif
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
    if (runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon) &&
        (!forced || runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Neon))) {
        return detail::fixed_point_saturated_count_neon(source, count);
    }
#endif
    uint64_t saturated = 0;
    for (size_t index = 0; index < count; ++index) {
        const std::int16_t value = source[index];
        if (value == kFixedPointMagnitudeMax ||
            value == -kFixedPointMagnitudeMax) {
            ++saturated;
        }
    }
    return saturated;
}

// The int8 boundary, dispatched as the int16 conversion above; the baseline
// forms are the scalar expressions the vector bodies evaluate per element.
namespace {
template <typename Scalar>
void dequantise_int8(const std::int8_t* source,
                     Scalar* destination,
                     size_t count,
                     Scalar step,
                     [[maybe_unused]] bool forced,
                     [[maybe_unused]] runtime::CpuSimdBackend cap) noexcept {
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
    if (dequantise_use_avx2(forced, cap)) {
        detail::fixed_point_dequantise_avx2(source, destination, count, step);
        return;
    }
#endif
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
    if (runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon) &&
        (!forced || runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Neon))) {
        detail::fixed_point_dequantise_neon(source, destination, count, step);
        return;
    }
#endif
    for (size_t index = 0; index < count; ++index) {
        destination[index] = static_cast<Scalar>(source[index]) * step;
    }
}
}  // namespace

void fixed_point_dequantise(const std::int8_t* source, float* destination, size_t count, float step,
                            bool forced, runtime::CpuSimdBackend cap) noexcept {
    dequantise_int8(source, destination, count, step, forced, cap);
}

void fixed_point_dequantise(const std::int8_t* source, double* destination, size_t count, double step,
                            bool forced, runtime::CpuSimdBackend cap) noexcept {
    dequantise_int8(source, destination, count, step, forced, cap);
}

void pack_nonpositive(const std::int8_t* source,
                      size_t count,
                      std::uint8_t* packed,
                      [[maybe_unused]] bool forced,
                      [[maybe_unused]] runtime::CpuSimdBackend cap) noexcept {
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
    if (dequantise_use_avx2(forced, cap)) {
        detail::pack_nonpositive_avx2(source, count, packed);
        return;
    }
#endif
#if !defined(LDPC_DISABLE_SIMD) && defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
    if (runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon) &&
        (!forced || runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Neon))) {
        detail::pack_nonpositive_neon(source, count, packed);
        return;
    }
#endif
    for (size_t index = 0; index < count; index += 8) {
        std::uint8_t value = 0;
        for (size_t bit = 0; bit < 8 && index + bit < count; ++bit) {
            value |= static_cast<std::uint8_t>((source[index + bit] <= 0 ? 1U : 0U) << bit);
        }
        packed[index / 8U] = value;
    }
}

bool horizontal_i16_available() noexcept {
#if defined(LDPC_DISABLE_SIMD)
    return false;
#else
    bool available = false;
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
    available = detail::runtime_has_avx2();
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
    available = available ||
                runtime::process_simd_backend_allows(
                    runtime::CpuSimdBackend::Neon);
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_AVX512)
    // The width answer applies the typed process cap as well as CPUID and XCR0.
    // In an AVX-512-only build a capped wider
    // object means no object.
    available =
        available ||
        horizontal_widest_vector_width(sizeof(std::int16_t)) ==
            kHorizontalVectorWidthAvx512I16;
#endif
    return available;
#endif
}

}  // namespace ldpc::ensemble_simd

// ---------------------------------------------------------------------------
// Batch-one node-as-lane adoption policy and entry point
// ---------------------------------------------------------------------------
//
// Compiled in this translation unit; see the fragment's banner for why.
#include "serial_ensemble_nodelane_driver.inc"
