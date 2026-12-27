// The member cohort whose members start as others end: what Python cannot see of it.
//
// The shared cutoff falls to the K-th smallest round in every order of the proofs. A failure beyond it is dropped, since
// the scalar loop never gets there, and one at it is raised, the lowest member's first. Inside an OpenMP region a call runs
// one worker. The memory limit is held to the memory that the scratch has. Every word up to the cutoff is the same as with
// one member after another, and the arrival rule admits K members a shot.

// For this program only: no library build defines it.
#define LDPC_ENSEMBLE_SPAN_TRACE 1

#include "support/batch_fixture.hpp"
#include "support/check.hpp"

#include "ldpc/decoders/core/detail/smt_worker_rule.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_span_stream.hpp"
#include "ldpc/ldpc.hpp"
#include "ldpc/runtime/cpu_topology.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(_OPENMP) && !defined(LDPC_TSAN_STD_THREADS)
#define LDPC_COHORT_OPENMP 1
#ifdef __GNUC__
#include <dlfcn.h>
#define LDPC_COHORT_REGION_COUNTER 1
#endif
#endif

// Every parallel region of the program passes here first, which shows how many threads a nested call asks for.
namespace regions {
std::atomic<long long> seen{0}, nested{0};
std::atomic<bool> watching{false};
}  // namespace regions

#ifdef LDPC_COHORT_REGION_COUNTER
extern "C" void GOMP_parallel(void (*body)(void*), void* data, unsigned threads, unsigned flags) {
    using Entry = void (*)(void (*)(void*), void*, unsigned, unsigned);
    static const auto real = reinterpret_cast<Entry>(dlsym(RTLD_NEXT, "GOMP_parallel"));
    if (regions::watching) {
        ++regions::seen;
        if (omp_get_level() > 0 && threads > 1U) ++regions::nested;
    }
    real(body, data, threads, flags);
}
#endif

namespace {

using namespace ldpc_test;
namespace simd = ldpc::ensemble_simd;
using simd::HorizontalBatchInputF32, simd::HorizontalBatchOutputF32, simd::HorizontalBatchReport;
using simd::detail::AsyncCohortCutoffState, simd::detail::SpanRoundTraceEvent, simd::detail::WorkerScratchF32;
constexpr int kUnknown = simd::detail::kAsyncCohortCutoffUnknown;
constexpr auto kMemberMajor = simd::kScheduleFlagsPackedRefill, kCohort = kMemberMajor | simd::kScheduleAsyncCohort;

// The workers that the runtime grants now: OMP_NUM_THREADS or a small machine lowers them.
int granted_workers() {
    int granted = 1;
#ifdef LDPC_COHORT_OPENMP
#pragma omp parallel
#pragma omp single
    granted = omp_get_num_threads();
#endif
    return granted;
}

// The workers of a call that asks for `requested`, by the library's own rule and the runtime's grant.
int workers_for(int requested, [[maybe_unused]] int granted) {
#if defined(LDPC_TSAN_STD_THREADS)
    return requested;
#elif defined(_OPENMP)
    return std::min(simd::horizontal_resolve_available_threads(requested), granted);
#else
    return 1;
#endif
}
int workers_for(int requested) {
    static const int granted = granted_workers();
    return workers_for(requested, granted);
}

int skipped = 0;

// Whether `workers` are too few for a case that needs `needed`, which is then skipped and named.
bool too_few(const std::string& what, int workers, int needed) {
    if (workers >= needed) return false;
    ++skipped;
    std::cout << "SKIP: " << what << ": needs " << needed << " workers, has " << workers << '\n';
    return true;
}

// The published cutoff only falls, ends at the K-th smallest round, and retires a lane in the same round as the cutoff of
// one member after another, for every order of five proofs.
void every_order_of_the_proofs() {
    const std::vector<int> proofs{5, 2, 7, 2, 4};
    for (int limit = 1; limit <= 5; ++limit) {
        std::vector<int> order{0, 1, 2, 3, 4}, rounds = proofs;
        std::sort(rounds.begin(), rounds.end());
        do {
            AsyncCohortCutoffState shared;
            simd::detail::prepare_async_cohort_cutoff(shared, 1, limit);
            simd::detail::reset_async_cohort_cutoff(shared, 1);
            // At K = 1 one atomic word is the whole table.
            expect((shared.guard == nullptr) == (limit == 1) && shared.earliest_rounds.empty() == (limit == 1) &&
                       shared.earliest_counts.empty() == (limit == 1), "the lock and the list are for K > 1 alone");
            simd::detail::AsyncCohortProgress progress;
            simd::detail::AsyncCohortCutoffPolicy cohort;
            cohort.state = &shared;
            cohort.base = 0;
            cohort.progress = &progress;
            simd::detail::SpanCutoffState own;
            simd::detail::prepare_span_cutoff(own, 1, limit);
            simd::detail::reset_span_cutoff(own, 1, 9);
            simd::detail::SpanCutoffPolicy member_major;
            member_major.state = &own;
            member_major.correction_limit = limit;
            int previous = kUnknown;
            for (const int member : order) {
                cohort.admit(0, at(proofs, member), member);
                member_major.admit(0, at(proofs, member), member);
                const int published = shared.cutoff[0];
                expect(published <= previous, "the cutoff rose");
                previous = published;
                for (int round = 1; round <= 9; ++round)
                    expect(cohort.retired(0, round) == member_major.retired(0, round), "a lane retires in another round");
            }
            expect_equal(previous, at(rounds, limit - 1), "the last cutoff");
        } while (std::next_permutation(order.begin(), order.end()));
    }
}

// Two streams in a fixed order: the raising member enters its round and waits until the proving member has published the
// cutoff and, where `exported` names one, that member has ended. A wait that takes three seconds is a failure.
struct Order {
    const AsyncCohortCutoffState* shared = nullptr;
    int exported = -1;
    std::atomic<bool> raising{false}, ended{false}, late{false};

    template <typename Ready>
    void wait_for(Ready ready) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!ready() && !late) {
            late = std::chrono::steady_clock::now() > deadline;
            std::this_thread::yield();
        }
    }
};

// Lanes without a kernel. A lane's word follows a recurrence in its shot, its member and its own round. It proves at the
// round that `proofs` gives its shot, plus its member, or with all lanes of `proving` at round 2. `raising` and
// `also_raising` raise at `raising_round`.
struct Lanes {
    static constexpr int kWidth = 8;
    using Scalar = float;
    static constexpr simd::HorizontalBackendKind kBackend = simd::HorizontalBackendKind::Avx2;

    int raising = -1, raising_round = 2, also_raising = -1, proving = -1;
    const std::vector<int>* proofs = nullptr;
    Order* order = nullptr;
    std::vector<SpanRoundTraceEvent>* trace = nullptr;
    std::atomic<long long>* refills = nullptr;

    int member = -1, round = 0, taken = 0;
    std::size_t span[kWidth] = {}, shot[kWidth] = {};
    int lane_round[kWidth] = {};
    float word[kWidth] = {};

    template <typename Body>
    static void each(std::uint32_t bits, Body&& body) {
        for (; bits != 0; bits &= bits - 1) body(std::countr_zero(bits));
    }
    void bind(int lane, std::size_t to) {
        shot[lane] = to;
        lane_round[lane] = 0;
        word[lane] = 0.125F * static_cast<float>(to % 17U) + 0.0625F * static_cast<float>(member);
    }
    void begin_span(const std::size_t* shots, int size, std::uint32_t) {
        taken = std::min(kWidth, size);
        std::copy_n(shots, taken, span);
        simd::detail::span_round_trace_sink() = trace;
    }
    // Each member starts on the shots of the span's head, whatever the one before it refilled.
    void begin_member(int id, std::uint32_t) {
        member = id;
        round = 0;
        for (int lane = 0; lane < kWidth; ++lane) bind(lane, lane < taken ? span[lane] : 0);
    }
    void restore_syndrome_bits() {}
    void write_syndrome_bits(const std::size_t* bound, std::uint32_t bits) {
        if (refills != nullptr) *refills += std::popcount(bits);
        each(bits, [&](int lane) { bind(lane, bound[lane]); });
    }
    void run_round(std::uint32_t active, std::uint32_t, simd::detail::C2bSource) {
        ++round;
        each(active, [&](int lane) { word[lane] = 0.5F * word[lane] + 0.03125F * static_cast<float>(++lane_round[lane]); });
        if (order != nullptr && member == proving && round == 2) order->wait_for([&] { return order->raising.load(); });
        if ((member != raising && member != also_raising) || round != raising_round) return;
        if (order != nullptr) {
            order->raising = true;
            order->wait_for([&] { return order->shared->cutoff[0] < kUnknown; });
            if (order->exported >= 0) order->wait_for([&] { return order->ended.load(); });
        }
        throw std::runtime_error("member " + std::to_string(member));
    }
    std::uint32_t convergence_bits(std::uint32_t active) {
        if (proofs == nullptr) return member == proving && round == 2 ? active : 0;
        std::uint32_t proved = 0;
        each(active, [&](int lane) {
            if (lane_round[lane] == (*proofs)[shot[lane] % proofs->size()] + member) proved |= std::uint32_t{1} << lane;
        });
        return proved;
    }
    void seed_posterior(std::uint32_t) {}
    void secs_lane(int, std::size_t) {}
    void export_lanes(const std::size_t*, std::uint32_t, int) {
        if (order != nullptr && member == order->exported) order->ended = true;
    }
    void verify_retained_lanes(std::uint32_t) {}
    float trace_lane_state(int lane) const { return word[lane]; }
};

// A call of `members` members that owns its arrays. Without `checks` the graph has two checks of two columns each and every
// syndrome bit is set. With it the graph is a chain of that many checks, and shot s sets bit s.
struct Call : HorizontalBatchInputF32 {
    Call(int members, std::size_t shots, int threads = 8, int checks = 0) {
        const bool chain = checks > 0;
        std::vector<std::vector<int>> rows{{0, 1}, {2, 3}};
        if (chain) rows.clear();
        for (int check = 0; check < checks; ++check) rows.push_back({check, check + 1});
        graph.set_rows(rows);
        const std::size_t width = rows.size();
        graph.bit_count = chain ? checks + 1 : 4;
        graph.member_count = members;
        graph.shot_count = shots;
        graph.thread_count = threads;
        graph.schedule_flags = kCohort;
        graph.max_iterations = chain ? 3 : 8;
        graph.channel_llrs.assign(static_cast<std::size_t>(graph.bit_count), 0.5F);
        graph.syndromes.assign(shots * width, !chain);
        for (std::size_t shot = 0; chain && shot < shots; ++shot) graph.syndromes[shot * width + shot % width] = 1;
        for (int member = 0; member < members; ++member)
            for (std::size_t check = 0; check < width; ++check) graph.member_orders.push_back(static_cast<int>(check));
        static_cast<HorizontalBatchInputF32&>(*this) = graph.graph_input();
        collect_statistics = false;
    }
    Call(const Call&) = delete;
    BatchFixture<float> graph;
};

struct Scratch {
    HorizontalBatchOutputF32 output;
    std::vector<WorkerScratchF32> team;
    std::vector<std::size_t> nonzero;
    std::vector<simd::detail::TileMetrics> metrics;
    AsyncCohortCutoffState shared;

    template <typename Make>
    HorizontalBatchReport run(const HorizontalBatchInputF32& input, Make&& lanes) {
        return simd::detail::run_horizontal_batch_cross_shot<Lanes>(input, output, team, nonzero, metrics, shared,
                                                                    [&](WorkerScratchF32&, bool) { return lanes(); });
    }
};

// One run, which raises for member `raised` (-1: for none, and then the call was a cohort unless its flags ask for one
// member after another). A run with both a raising and a proving member takes the order above.
HorizontalBatchReport run(Scratch& scratch, const HorizontalBatchInputF32& input, Lanes lanes, int raised,
                          const std::string& what, int exported = -1) {
    Order order;
    order.shared = &scratch.shared;
    order.exported = exported;
    if (lanes.raising >= 0 && lanes.proving >= 0) lanes.order = &order;
    HorizontalBatchReport report;
    const std::string text = refusal([&] { report = scratch.run(input, [&] { return lanes; }); });
    expect_equal(text, raised < 0 ? "" : "member " + std::to_string(raised), what);
    expect(raised >= 0 || report.async_cohort_selected == (input.schedule_flags == kCohort), what + " took another route");
    expect(!order.late, what + " did not run both streams at once");
    return report;
}

// One member after another raises too. Calls of one shape keep their team: a mark that no lane writes is still there.
void member_major_failures_and_kept_teams() {
    for (const int threads : {1, 2, 8}) {
        for (const int member : {0, 3}) {
            Call input(4, 67, threads);
            input.schedule_flags = kMemberMajor;
            Scratch scratch;
            run(scratch, input, {.raising = member}, member, "a failure of one member after another");
            run(scratch, input, {}, -1, "the scratch after it");
        }
    }
    if (too_few("the kept team", workers_for(2), 2)) return;
    Call input(2, 67, 2);
    Scratch scratch;
    run(scratch, input, {}, -1, "the first call");
    scratch.team[0].c2b.back() = 7;
    run(scratch, input, {}, -1, "a call of the same shape");
    expect(scratch.team[0].c2b.back() == 7, "a call of the same shape built its team again");
    input.schedule_flags = kMemberMajor;
    run(scratch, input, {}, -1, "one member after another");
    expect(scratch.team[0].c2b.back() != 7, "the other route kept the priced team");
}

void failures_of_a_cohort() {
#ifdef _OPENMP
    // One worker a member, or both members of an ordered case run in one stream.
    struct Restore {
        int threads = omp_get_max_threads();
        ~Restore() { omp_set_num_threads(threads); }
    } restore;
    omp_set_num_threads(8);
#endif
    const int granted = granted_workers();
    const Lanes proving{.proving = 0};
    // Member 0 proves at round 2; `member` raises in round 4, beyond that cutoff, unless told otherwise.
    const auto failing = [](int member, int round = 4) { return Lanes{.raising = member, .raising_round = round, .proving = 0}; };

    const Call quad(4, 32);
    for (const int member : {0, 1, 2, 3, 0, 1, 2, 3}) {
        Scratch scratch;
        run(scratch, quad, {.raising = member}, member, "a failure is raised after the join");
    }
    if (too_few("the failures of a cohort", workers_for(8, granted), 2)) return;

    // Blocks of members on fewer workers: a failure at every place of a stream, uneven blocks and a refilled tail.
    for (const int members : {4, 7, 32, 64}) {
        for (int threads = 2; threads <= workers_for(3, granted); ++threads) {
            const Call input(members, 67, threads), few(members, 8, threads);
            Scratch scratch;
            for (int member = 0; member < members; ++member) {
                run(scratch, input, {.raising = member}, member, "a failure in a block");
                expect_equal(run(scratch, input, {}, -1, "the scratch after a failure in a block").async_cohort_streams, threads,
                             "the streams of a cohort of blocks");
            }
            // A block's first member fails beyond another stream's cutoff before the later members have started: they have
            // no proof yet, so the failure is raised.
            const int first = members / threads;
            for (int repeat = 0; first >= 2 && repeat < 3; ++repeat) {
                run(scratch, few, failing(first), first, "a failure before members that have not started");
                run(scratch, few, proving, -1, "the scratch after it");
            }
        }
    }
    {
        const Call input(4, 8, 2);  // the smallest case: members 0 and 1 have ended, 2 raises and 3 has not started
        Scratch scratch;
        for (int repeat = 0; repeat < 3; ++repeat) {
            run(scratch, input, failing(2), 2, "a failure before the only member that has not started", 1);
            run(scratch, input, {}, -1, "the scratch after the smallest case");
        }
    }

    // Beyond the cutoff a failure is dropped; at the cutoff it is raised, since the scalar loop runs every member that far.
    const Call pair(2, 8, 4);
    Scratch reused;
    for (int repeat = 0; repeat < 3; ++repeat) {
        const HorizontalBatchOutputF32& out = reused.output;
        run(reused, pair, failing(1), -1, "a failure beyond the cutoff");
        for (std::size_t shot = 0; shot < 8; ++shot) {
            const std::size_t proved = out.state_index(shot, 0, 2), dropped = out.state_index(shot, 1, 2);
            expect(out.converged[proved] == 1 && out.iterations[proved] == 2 && out.converged[dropped] == 0 &&
                       out.iterations[dropped] >= 2, "a dropped failure changed what the members report");
        }
        run(reused, pair, proving, -1, "the scratch after a dropped failure");
        expect(std::all_of(out.iterations.begin(), out.iterations.begin() + 16, [](int n) { return n > 0; }), "a state was not published");
        run(reused, pair, failing(1, 2), 1, "a failure at the cutoff");
        run(reused, pair, proving, -1, "the scratch after a failure at the cutoff");
    }

    // The last of 65 or 128 members. There the other worker ends its whole block first, because a member that has not
    // started forbids the drop.
    for (const int members : {65, 128}) {
        const Call wide(members, 8, 2);
        Scratch scratch;
        run(scratch, wide, failing(members - 1), -1, "a failure of a high member", members / 2 - 1);
        for (std::size_t shot = 0; shot < 8; ++shot) {
            const std::size_t dropped = scratch.output.state_index(shot, members - 1, members);
            expect(scratch.output.converged[dropped] == 0 && scratch.output.iterations[dropped] >= 2,
                   "a dropped failure changed what a high member reports");
        }
    }

    const Call four(4, 8, 4);  // members 0 and 2 are each the first of a stream on two workers or more, so both raise
    for (int repeat = 0; repeat < 3; ++repeat) {
        Scratch scratch;
        run(scratch, four, {.raising = 0, .also_raising = 2}, 0, "the lowest of two members that raise at once");
    }
    Scratch scratch;
    const HorizontalBatchReport report = run(scratch, quad, {}, -1, "a cohort without a failure");
    expect(report.async_cohort_streams >= workers_for(4) && report.effective_workers == report.async_cohort_streams,
           "a cohort has a stream for every worker it can use");
}

#ifdef LDPC_COHORT_OPENMP
// Whether the counter of regions is entered: LLVM's runtime exports the symbol, but its regions do not call it.
bool counts_regions() {
    static const bool usable = [] {
        std::atomic<int> threads{0};
        regions::watching = true;
#pragma omp parallel num_threads(2)
        ++threads;
        regions::watching = false;
        return regions::seen > 0;
    }();
    return usable;
}

// Runs `call` inside a region of `threads`, where no region of its own may ask for more than one thread.
template <typename Body>
void inside_region(int threads, const std::string& what, const Body& call) {
    const bool counted = counts_regions();
    int level = -1, team = 0;
    regions::seen = regions::nested = 0;
    regions::watching = true;
#pragma omp parallel num_threads(threads)
#pragma omp single
    {
        level = omp_get_level();
        team = omp_get_num_threads();
        call();
    }
    regions::watching = false;
    expect(level == 1 && (team > 1) == (threads > 1), what + ": the outer region has another shape");
    expect(!counted || (regions::seen > 0 && regions::nested == 0), what + ": an inner region asked for threads");
}

using Rows = std::vector<std::vector<std::uint8_t>>;

template <typename Owner>
Rows batch(Owner& owner, const Rows& syndromes, int threads) {
    Rows rows;
    if constexpr (requires { owner.ensemble_counters(); })
        owner.batch_decode(syndromes, rows, nullptr, nullptr, nullptr, nullptr, threads, nullptr);
    else owner.batch_decode(syndromes, rows, nullptr, nullptr, nullptr, threads, nullptr);
    return rows;
}

// The parallel repair of the last call: shots repaired, budgets offered and granted, teams, workers, and why it declined.
template <typename Owner>
std::string repair_of(const Owner& owner) {
    std::ostringstream text;
    text << owner.lsd_invocations() << ' ' << owner.postprocess_parallel_budgets_offered() << ' '
         << owner.postprocess_parallel_budgets_granted() << ' ' << owner.postprocess_parallel_teams_opened() << ' '
         << owner.postprocess_parallel_actual_workers_max() << ' ' << owner.tail_solver_decline_reason();
    return text.str();
}
#endif

// Inside an OpenMP region, one of a single thread as well, a call runs one worker, one member after another, says why, and
// gives the rows of a call outside. So do both repair classes and the parallel repair.
void inside_openmp() {
#ifndef LDPC_COHORT_OPENMP
    too_few("calls inside a region", 0, 1);  // no OpenMP, or a build whose joins ThreadSanitizer must see
#else
    using Policy = ldpc::SerialEnsembleExecutionPolicy;
    using Solver = ldpc::SerialEnsembleTailSolver;
    using Lsd = ldpc::EnsembleLsdDecoder<float>;
    const int request = 16, workers = std::min(workers_for(request), ldpc::runtime::hardware_worker_budget());
    if (too_few("calls inside a region", workers, 2)) return;
    const int outer = std::min(4, workers);
    struct Restore {
        int levels = omp_get_max_active_levels();
        ~Restore() { omp_set_max_active_levels(levels); }
    } restore;
    omp_set_max_active_levels(2);  // at one level the runtime would serialise an inner region by itself

    const ldpc::PCM pcm(4, 6, {0, 2, 4, 6, 8}, {0, 1, 1, 2, 2, 3, 3, 4});
    const std::vector<float> priors(6, 0.05F);
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 4;
    options.correction_limit = 1;
    options.collect_statistics = true;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Force;
    options.execution_policy = Policy::AsyncMemberCohort;
    const auto members = ldpc::SerialScheduleEnsemble<float>::generate_members(pcm, 2, 7, {});
    Rows syndromes(64, std::vector<std::uint8_t>(4, 0));
    for (std::size_t shot = 0; shot < 64; ++shot) syndromes[shot][shot % 4] = 1;

    const auto check = [&](auto& owner, const Rows& rows, int threads, const std::string& what) {
        inside_region(threads, what, [&] {
            expect(batch(owner, syndromes, request) == rows, what + ": other rows");
            const auto& counters = [&]() -> const auto& {
                if constexpr (requires { owner.ensemble_counters(); }) return owner.ensemble_counters();
                else return owner.counters();
            }();
            expect(counters.selected_execution_policy == Policy::ShotParallel && counters.effective_workers == 1 &&
                       counters.effective_workers_min == 1 &&
                       std::string(counters.auto_fallback_reason) == simd::kAsyncCohortNestedReason, what + ": another route");
        });
    };
    auto plain_options = options;
    plain_options.execution_policy = Policy::ShotParallel;
    ldpc::SerialScheduleEnsemble<float> plain(pcm, priors, members, plain_options);
    ldpc::SerialScheduleEnsemble<float> decoder(pcm, priors, members, options), serialised(pcm, priors, members, options);
    const Rows expected = batch(plain, syndromes, 1);
    check(decoder, expected, outer, "an ensemble");
    check(serialised, expected, 1, "an ensemble in a region of one thread");
    Lsd lsd(pcm, priors, members, options, {}, Solver::Auto);
    check(lsd, batch(lsd, syndromes, 1), 1, "an ensemble with LSD");
    ldpc::EnsembleOsdDecoder<float> osd(pcm, priors, members, options, {}, Solver::Auto);
    check(osd, batch(osd, syndromes, 1), 1, "an ensemble with OSD");
    expect(batch(decoder, syndromes, request) == expected &&
               decoder.counters().selected_execution_policy == Policy::AsyncMemberCohort,
           "outside the region the decoder runs its cohort again");

    // The repair's own threads, on a shot that one iteration of BP does not solve. Auto offers none.
    // Parallel asks for them and is declined inside a region.
    options.bp.max_iterations = 1;
    Lsd automatic(pcm, priors, members, options, {}, Solver::Auto);
    const auto unsolved = std::find_if(syndromes.begin(), syndromes.end(), [&](const auto& row) {
        automatic.decode(row);
        return automatic.last_used_lsd();
    });
    require(unsolved != syndromes.end(), "some shot reaches the repair");
    const std::vector<std::uint8_t> shot = *unsolved, correction = automatic.decode(shot);
    expect_equal(repair_of(automatic), "1 0 0 0 0 ", "the automatic repair outside a region");
    inside_region(outer, "the automatic repair", [&] {
        expect(automatic.decode(shot) == correction, "the automatic repair has another correction");
        expect_equal(repair_of(automatic), "1 0 0 0 0 ", "the automatic repair in a region");
    });
    const std::string declined = std::string(" 0 0 0 ") + ldpc::detail::kTailSolverNestedReason;
    Lsd parallel(pcm, priors, members, options, {}, Solver::Parallel);
    for (const std::size_t shots : {1U, 2U}) {  // two shots repair one each at a time and offer nothing
        const Rows rows(shots, shot), serial = batch(parallel, rows, 1);
        inside_region(outer, "the parallel repair", [&] {
            expect(batch(parallel, rows, outer) == serial, "the parallel repair has other rows");
            expect_equal(repair_of(parallel), (shots == 1 ? "1 1" : "2 0") + declined, "the parallel repair in a region");
        });
    }
    // One member without the ensemble's engine runs a clone of the single decoder. To ask which shots were repaired takes
    // the route that offers the repair its threads.
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    options.execution_policy = Policy::ShotParallel;
    Lsd single(pcm, priors, {members.front()}, options, {}, Solver::Parallel);
    const auto one_row = [&] {
        Rows rows;
        std::vector<std::uint8_t> repaired;
        single.batch_decode({shot}, rows, nullptr, nullptr, nullptr, &repaired, outer, nullptr);
        return rows;
    };
    const Rows one = one_row();
    inside_region(outer, "one member's repair", [&] {
        expect(single.tail_solver() == Solver::Parallel && one_row() == one, "one member's repair has another row");
        expect_equal(repair_of(single), "1 1" + declined, "one member's repair in a region");
    });
#endif
}

// What the model charges for one block of memory: its overhead, in whole pages.
std::size_t charged(std::size_t bytes) {
    constexpr std::size_t page = simd::kWorkerAllocationPageBytes;
    return bytes == 0 ? 0 : (bytes + simd::kWorkerAllocationBlockOverheadBytes + page - 1) / page * page;
}

// The price of a worker covers what the worker holds, and little more.
void price_of_a_worker() {
    constexpr std::size_t bits = 2049, checks = 257, edges = 4099;
    simd::HorizontalBatchInputI16 input;
    input.bit_count = bits;
    input.check_count = checks;
    input.edge_count = edges;
    input.correction_limit = 3;
    std::vector<simd::detail::WorkerScratchI16> workers;
    for (const std::size_t width : {16U, 32U}) {  // the decisions take 16-bit or 32-bit masks, and the other array goes
        simd::detail::prepare_worker_scratch_team(input, workers, simd::detail::PackedSyndromeView{}, 1, static_cast<int>(width),
                                                  width, 1, true, true, 1);
        const auto& worker = workers.front();
        expect(workers.size() == 1 && worker.decision_bits.capacity() == (width == 16 ? bits : 0) &&
                   worker.decision_bits_wide.capacity() == (width == 32 ? bits : 0), "a worker holds both decision arrays");
        const std::size_t held = simd::detail::async_cohort_worker_retained_bytes(worker);
        expect_equal(held, (bits + edges) * width * 2 + bits * width / 8 + 2 * checks * 4 + 5 * sizeof(int) + 1, "bytes of a worker");
        simd::HorizontalWorkerStateShape shape;
        shape.bit_count = bits;
        shape.check_count = checks;
        shape.edge_count = edges;
        shape.member_count = shape.span_capacity = 1;
        shape.correction_limit = 3;
        shape.vector_width = width;
        shape.scalar_bytes = 2;
        const std::size_t price = simd::horizontal_worker_state_bytes(shape);
        expect(held <= price && price <= held + sizeof(worker) + 10 * charged(1), "the price of a worker is another");
    }
    // Vertical members of float64 keep magnitudes and the indices of their edges as well.
    simd::detail::WorkerScratchF64 vertical;
    simd::detail::size_any_axis_worker_storage(vertical, 4097 * 8, 17 * 8, 4097, true);
    simd::HorizontalAsyncCohortShape shape;
    shape.check_count = 4097;
    shape.max_column_degree = 17;
    shape.vector_width = shape.scalar_bytes = 8;
    shape.member_count = 2;
    shape.stream_count = 1;
    const std::size_t horizontal = simd::horizontal_async_cohort_bytes(shape);
    shape.vertical_members = true;
    expect(simd::horizontal_async_cohort_bytes(shape) - horizontal >= simd::detail::async_cohort_worker_retained_bytes(vertical),
           "the price of vertical members does not cover them");
}

// The limit admits a cohort up to a number of shots and declines the next by name, and the price of the last one covers its
// shot list, its table and a record for every piece of a stream.
void price_of_the_shared_state() {
    using simd::detail::AsyncCohortStreamRecord;
    const std::size_t limit = simd::horizontal_async_cohort_byte_ceiling();
    for (const auto& [members, streams] : std::vector<std::pair<std::size_t, std::size_t>>{{64, 2}, {8, 8}, {4, 16}, {7, 3}}) {
        const std::size_t pieces = simd::horizontal_async_cohort_pieces_per_stream(streams, members), tiles = 13;
        for (std::size_t worker = 0; worker < streams; ++worker) {
            const std::size_t begin = members * tiles * worker / streams, end = members * tiles * (worker + 1) / streams;
            expect(begin == end || (end - 1) / tiles - begin / tiles + 1 <= pieces, "a stream has more pieces than records");
        }
        std::vector<AsyncCohortStreamRecord> records;
        records.resize(streams * pieces);
        simd::HorizontalAsyncCohortShape shape;
        shape.member_count = members;
        shape.stream_count = shape.thread_count = streams;
        shape.correction_limit = 1;
        const auto decide = [&](std::size_t shots) {
            shape.shot_count = shape.chunk_shots = shots;
            return simd::horizontal_async_cohort_decision(shape);
        };
        std::size_t last = 0, above = limit;
        while (above - last > 1) {
            const std::size_t middle = last + (above - last) / 2;
            (decide(middle).adopt ? last : above) = middle;
        }
        const auto admitted = decide(last), declined = decide(last + 1);
        const std::size_t held = charged(streams * sizeof(simd::detail::TileMetrics)) +
            charged(records.capacity() * sizeof(AsyncCohortStreamRecord)) + charged(last * sizeof(std::size_t)) +
            simd::horizontal_async_cohort_table_bytes(last, 1);
        expect(last > 0 && admitted.extra_bytes <= limit && admitted.extra_bytes >= held, "the last cohort costs more than its price");
        expect(declined.extra_bytes > limit && std::string(declined.decline_reason) == simd::kAsyncCohortResidencyReason,
               "the first cohort above the limit is declined by name");
    }
    constexpr std::size_t most = std::numeric_limits<std::size_t>::max();
    expect(simd::horizontal_async_cohort_pieces_per_stream(1, most) == most, "a number of pieces wraps");
}

// The limit against the memory of real calls. The streams' own state does not count, since the other route holds it too;
// what a declined call left behind is given back.
void memory_of_the_calls() {
    const int members = 2, request = 16, workers = workers_for(request);
    if (too_few("the memory of the calls", workers, members)) return;
    const std::size_t limit = simd::horizontal_async_cohort_byte_ceiling(), width = simd::horizontal_selected_vector_width();
    const auto stream_price = [&](int checks) {
        simd::HorizontalWorkerStateShape shape;
        shape.check_count = static_cast<std::size_t>(checks);
        shape.bit_count = shape.check_count + 1;
        shape.edge_count = 2 * shape.check_count;
        shape.member_count = shape.correction_limit = shape.span_capacity = 1;
        shape.vector_width = width;
        return simd::horizontal_worker_state_bytes(shape);
    };
    const auto streams_for = [&](std::size_t shots) {
        return simd::horizontal_async_cohort_streams(static_cast<std::size_t>(workers), members, (shots + width - 1) / width);
    };
    simd::HorizontalBatchScratchF32 scratch;
    HorizontalBatchOutputF32 output;
    HorizontalBatchReport report;
    simd::AsyncCohortResidency held;
    const auto call = [&](const HorizontalBatchInputF32& input, bool cohort, const std::string& what) {
        report = simd::run_horizontal_batch_prevalidated_force_f32(input, output, scratch);
        held = simd::horizontal_async_cohort_residency(scratch);
        expect(report.async_cohort_selected == cohort, what + " took another route");
        expect(!cohort || held.extra_bytes <= limit, what + " holds more than the limit");
    };
    const Call small(members, 128, request, 256);
    const auto check_small = [&](const std::string& what) {
        call(small, true, what);
        const auto streams = static_cast<std::size_t>(report.async_cohort_streams);
        expect(streams == streams_for(128) && held.worker_bytes <= streams * stream_price(256), what + " holds memory without a price");
    };
    check_small("a small cohort");
    int checks = 40000;  // the graph grows until the streams pass the limit
    while (streams_for(64) * stream_price(checks) <= limit) checks *= 2;
    Call wide(members, 64, request, checks), many(members, 1500000, request, 2);
    call(wide, true, "a cohort of large streams");
    expect(held.worker_bytes > limit, "these streams are not large");
    many.correction_limit = 2;
    call(many, false, "a cohort of too many shots");
    expect_equal(std::string(report.fallback_reason), simd::kAsyncCohortResidencyReason, "why it was declined");
    wide.member_count = 1;
    call(wide, false, "one member");
    expect(held.worker_bytes > held.worker_records * stream_price(256), "the declined call left no memory");
    check_small("a small cohort after it");
    expect(held.worker_records >= static_cast<std::size_t>(report.async_cohort_streams), "the team lost its records");
}

const std::vector<int> kProofs{3, 5, 4, 6, 3, 7, 5, 4};

// Every (shot, member, round) up to the shot's cutoff has the same word as with one member after another, and the same
// members are candidates. Up to three threads give fewer streams than tiles, so lanes are refilled; 8 give one each.
void same_words_up_to_the_cutoff(int members, std::size_t shots) {
    if (too_few("the traced cohorts", workers_for(2), 2)) return;
    struct Run {
        std::vector<SpanRoundTraceEvent> events;
        std::vector<int> cutoffs;                               // of the shots
        std::vector<std::pair<std::size_t, int>> candidates;    // state and round
        std::atomic<long long> refills{0};
        bool cohort = false;
    };
    const auto trace = [&](Run& run, int threads, std::uint32_t flags) {
        Call input(members, shots, threads);
        input.max_iterations = 7;
        input.schedule_flags = flags;
        std::vector<std::vector<SpanRoundTraceEvent>> workers(64);  // the sink belongs to a thread
        std::atomic<std::size_t> next{0};
        Scratch scratch;
        run.cohort = scratch.run(input, [&] {
            return Lanes{.proofs = &kProofs, .trace = &workers[next++ % 64], .refills = &run.refills};
        }).async_cohort_selected;
        simd::detail::span_round_trace_sink() = nullptr;
        const HorizontalBatchOutputF32& out = scratch.output;
        for (std::size_t shot = 0; shot < shots; ++shot) {
            int& cutoff = run.cutoffs.emplace_back(7);
            for (const bool keep : {false, true})
                for (int member = 0; member < members; ++member) {
                    const std::size_t state = out.state_index(shot, member, members);
                    if (out.converged[state] == 0) continue;
                    if (!keep) cutoff = std::min(cutoff, out.iterations[state]);
                    else if (out.iterations[state] <= cutoff) run.candidates.emplace_back(state, out.iterations[state]);
                }
        }
        const auto key = [](const auto& e) { return std::tuple(e.shot, e.member, e.lane_round, std::bit_cast<std::uint32_t>(e.state)); };
        for (const auto& worker : workers)
            for (const auto& event : worker)
                if (event.lane_round <= run.cutoffs[event.shot]) run.events.push_back(event);
        std::sort(run.events.begin(), run.events.end(), [&](const auto& a, const auto& b) { return key(a) < key(b); });
        std::vector<decltype(key(run.events.front()))> words;
        for (const auto& event : run.events) words.push_back(key(event));
        return words;
    };
    long long refills = 0, cohort_refills = 0;
    for (const int threads : {1, 2, 3, 4, 5, 6, 8, 12, 16}) {
        Run member_major, cohort;
        const auto expected = trace(member_major, threads, kMemberMajor), found = trace(cohort, threads, kCohort);
        expect(!expected.empty() && found == expected, "a cohort has another word before the cutoff");
        expect(cohort.cutoffs == member_major.cutoffs && cohort.candidates == member_major.candidates, "a cohort has other candidates");
        refills += member_major.refills;
        if (cohort.cohort) cohort_refills += cohort.refills;
    }
    expect_ran({{"a refill of one member after another", refills}, {"a refill in a cohort", cohort_refills}});
}

// The first K proofs of a shot. Under the arrival rule K members hold a ticket, whichever the timing gives, and the K-th sets
// the shot's word to 0; each of them reports its own round, and no other runs past its own.
// Under the rule of the complete round the word is the K-th smallest round, and stays unknown at K = M, where every member
// runs to its own proof.
void first_proofs() {
    if (too_few("the first K proofs", workers_for(2), 2)) return;
    const int members = 4;
    const std::size_t shots = 64;
    struct Rule {
        int limit;
        bool arrival;
    };
    const std::vector<Rule> rules{{1, true}, {2, true}, {4, true}, {3, false}, {4, false}};
    for (const int threads : {2, 4}) {
        for (const auto& [limit, arrival] : rules) {
            Call input(members, shots, threads);
            input.max_iterations = 12;
            input.correction_limit = limit;
            if (arrival) input.schedule_flags |= simd::kScheduleArrival;
            const std::string where = " (T=" + std::to_string(threads) + ", K=" + std::to_string(limit) + (arrival ? ", arrival)" : ")");
            Scratch scratch;
            if (!scratch.run(input, [] { return Lanes{.proofs = &kProofs}; }).async_cohort_selected) {
                too_few("a cohort" + where, 0, threads);
                continue;
            }
            const HorizontalBatchOutputF32& out = scratch.output;
            if (arrival) {  // the model prices the table with its tickets
                simd::HorizontalAsyncCohortShape shape;
                shape.shot_count = shots;
                shape.correction_limit = static_cast<std::size_t>(limit);
                const std::size_t plain = simd::horizontal_async_cohort_extra_bytes(shape);
                shape.arrival = true;
                expect(simd::detail::async_cohort_cutoff_bytes(scratch.shared) + plain <=
                           simd::horizontal_async_cohort_table_bytes(shots, shape.correction_limit) +
                               simd::horizontal_async_cohort_extra_bytes(shape), "the arrival rule's table has no price" + where);
            }
            for (std::size_t shot = 0; shot < shots; ++shot) {
                const int first = kProofs[shot % 8];
                expect_equal(scratch.shared.cutoff[shot].load(), arrival ? 0 : limit == members ? kUnknown : first + limit - 1,
                             "the shot's word" + where);
                if (!arrival && limit < members) continue;
                std::uint64_t tickets[2] = {};
                if (arrival) simd::detail::async_cohort_admitted_words(scratch.shared, shot, tickets);
                expect(!arrival || std::popcount(tickets[0]) + std::popcount(tickets[1]) == limit, "the tickets of a shot" + where);
                int proved = 0;
                for (int member = 0; member < members; ++member) {
                    const std::size_t state = out.state_index(shot, member, members);
                    if (out.converged[state] != 0) {
                        ++proved;
                        expect(out.iterations[state] == first + member, "a proof has another round" + where);
                    } else expect(out.iterations[state] <= first + member, "a member without a ticket ran on" + where);
                    if (threads == 2 && limit == 1 && member % 2 == 1)
                        expect(out.iterations[state] == 0, "a stream's second member ran a decided shot" + where);
                }
                expect_equal(proved, limit, "the proofs of a shot" + where);
            }
        }
    }
}

// Beyond the physical cores a team keeps the second threads of its cores only while each worker has enough lane groups and
// the L3 cache holds every worker's lanes.
void second_threads_of_the_cores() {
    constexpr std::size_t enough = simd::kWidenLaneGroupsPerWorker * 16 * 16;
    expect(simd::horizontal_sibling_work_fits(enough, 16, 16) && !simd::horizontal_sibling_work_fits(enough - 1, 16, 16) &&
               !simd::horizontal_sibling_work_fits(64, 16, 16) && !simd::horizontal_sibling_work_fits(std::size_t{1} << 20, 16, 0),
           "another number of shots feeds sixteen workers of sixteen lanes");
#ifdef LDPC_COHORT_OPENMP
    const auto resolve = [](int threads, auto... bytes) { return simd::horizontal_resolve_available_threads(threads, bytes...); };
    const int cores = ldpc::runtime::physical_core_budget(), logical = omp_get_max_threads();
    const std::size_t l3 = ldpc::runtime::reported_l3_cache_bytes();
    if (cores <= 0 || logical <= cores || l3 == 0) return;
    const std::size_t fit = l3 / std::max<std::size_t>(ldpc::runtime::workers_per_l3_domain(static_cast<std::size_t>(logical)), 1);
    expect(resolve(logical) == cores && resolve(logical, fit) == logical && resolve(logical, fit + 1) == cores &&
               resolve(cores, l3) == cores, "the L3 cache decides another team");
#endif
}

}  // namespace

int main() {
    if (simd::horizontal_selected_backend_kind() == simd::HorizontalBackendKind::Scalar) {
        std::cout << "SKIP: no vector lanes in this build or on this CPU\n";
        return 77;
    }
    const int workers = workers_for(16);  // before a case changes the thread count
    every_order_of_the_proofs();
    member_major_failures_and_kept_teams();
    failures_of_a_cohort();
    inside_openmp();
    price_of_a_worker();
    price_of_the_shared_state();
    memory_of_the_calls();
    same_words_up_to_the_cutoff(2, 32);
    same_words_up_to_the_cutoff(7, 67);
    same_words_up_to_the_cutoff(32, 97);
    same_words_up_to_the_cutoff(64, 193);
    first_proofs();
    second_threads_of_the_cores();
#ifdef LDPC_COHORT_OPENMP
    // One worker forms no cohort and skips; two or more skip nothing.
    const int team = ldpc::detail::one_worker_a_core(std::min(workers, ldpc::runtime::cpu_budget().logical_cpus));
    expect((team == 1) == (skipped > 0), "a team of " + std::to_string(team) + " skipped " + std::to_string(skipped) + " cases");
#endif
    std::cout << workers << " workers, " << skipped << " cases skipped\n";
    return finish();
}
