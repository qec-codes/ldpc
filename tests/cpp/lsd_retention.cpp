// lsd_retention.cpp: what an LsdDecoder<T> keeps between solves is bounded and priced, and moves no answer.
//
// Over histories of light, heavy, clean and failing shots, of moved decoders and of allocations that fail at each
// possible point: the bytes held stay under the ceiling that the library reports, the next solve is right, a warm
// decoder allocates nothing, and a worker's decoder that gives memory back after every solve makes the decisions of one
// that does not. Also the heaps of candidates that wait for the next cluster, and the ceiling's own arithmetic.

#define LDPC_LSD_TRACE 1

#include "ldpc/decoders/core/channel_llr.hpp"
#include "ldpc/decoders/lsd/lsd_decoder.hpp"
#include "support/allocation_fault.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/lsd_access.hpp"
#include "support/pcm_fixtures.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

void allocation_probe::admit(std::size_t, bool) { allocation_fault::admission(); }

namespace {

using ldpc::LsdDecoder, ldpc::PCM;
using ldpc::lsd_detail::CandidateEntry, ldpc::lsd_detail::RetentionCaps;
using ldpc_test::expect;
using Access = ldpc::lsd_detail::ClusterParallelAccess;
using Bytes = std::vector<std::uint8_t>;

PCM identity(int count) {
    return ldpc_test::pcm_where(count, count, [](int check, int bit) { return check == bit; });
}

// Runs `step` with its allocations 0, 1, 2, ... failing until none does, on a new state from `make` each time, and
// `after(state, whether it failed)` behind each.
template <typename Make, typename Step, typename After>
void with_each_allocation_failing(const std::string& where, const Make& make, const Step& step, const After& after) {
    for (long count = 0; count < 400; ++count) {
        auto state = make();
        bool threw = false;
        try {
            const allocation_fault::Arm fault(count);
            step(state);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        expect(threw == allocation_fault::fired, where + ": the exception of an allocation");
        after(state, threw);
        if (!threw) return expect(count > 0, where + ": no allocation to fail");
    }
    ldpc_test::fail(where + ": every allocation fails");
}

// ---------------------------------------------------------------------------
// The solver of a cluster
// ---------------------------------------------------------------------------

// A matrix with one entry, in its last row and column, and the solve that finds that column.
struct OneEntry {
    int checks, bits;
    std::vector<int> begins, rows;

    OneEntry(int check_count, int bit_count)
        : checks(check_count), bits(bit_count), begins(static_cast<std::size_t>(bit_count) + 1U, 0),
          rows{check_count - 1} {
        begins.back() = 1;
    }
    void configure(ldpc::Gf2ColumnEchelonSolver& solver, ldpc::Gf2BasisPool& pool) const {
        solver.configure(checks, bits, begins.data(), rows.data(), &pool);
    }
    void solve(const std::string& where, ldpc::Gf2ColumnEchelonSolver& solver, ldpc::Gf2BasisPool& pool) const {
        configure(solver, pool);
        expect(pool.row == std::vector<std::uint64_t>(pool.row.size(), 0U), where + ": the pool's row holds old words");
        solver.add_defect(checks - 1);
        expect(solver.add_column(bits - 1, bits - 1) && solver.reduce(), where + ": the solve");
        std::vector<std::uint64_t> expected(static_cast<std::size_t>(bits + 63) / 64U, 0U);
        expected.back() = std::uint64_t{1} << ((bits - 1) % 64);
        expect(solver.solution_coeff() == expected, where + ": the solution");
    }
};

// A solver changes its shape, also where checks and columns only swap their words, and after an allocation that failed.
void check_solver_of_another_shape() {
    const OneEntry old(1, 65);
    struct State {
        ldpc::Gf2BasisPool old_pool, next_pool;
        ldpc::Gf2ColumnEchelonSolver solver;
    };
    for (const auto& next : {OneEntry(65, 1), OneEntry(130, 129)}) {
        const std::string where = "a solver of " + std::to_string(next.checks) + " by " + std::to_string(next.bits);
        const auto make = [&] {
            auto state = std::make_unique<State>();
            old.solve(where + ", before", state->solver, state->old_pool);
            return state;
        };
        with_each_allocation_failing(
            where, make, [&](auto& state) { next.configure(state->solver, state->next_pool); },
            [&](auto& state, bool threw) {
                if (threw) state->solver.reset();
                next.solve(where, state->solver, state->next_pool);
                old.solve(where + ", back again", state->solver, state->old_pool);
            });
    }
}

// The basis of one solver moves into another. An allocation that fails in the middle leaves both usable.
void check_interrupted_absorb() {
    const std::vector<int> begins{0, 1, 2, 3, 4}, rows{0, 1, 2, 3};
    ldpc::Gf2BasisPool pool, next_pool;
    ldpc::Gf2ColumnEchelonSolver taking, giving;
    for (auto* solver : {&taking, &giving}) solver->configure(4, 4, begins.data(), rows.data(), &pool);
    expect(taking.add_column(0, 0) && giving.add_column(1, 1) && giving.add_column(2, 2), "the solvers to join");
    const auto fails = [](long after, auto&& step) {
        try {
            const allocation_fault::Arm fault(after);
            step();
        } catch (const std::bad_alloc&) {
            return true;
        }
        return false;
    };
    expect(fails(1, [&] { taking.absorb(giving); }) && taking.basis_size() == 2 && giving.basis_size() == 2,
           "a join that fails at its second column");
    giving.reset();
    expect(giving.basis_size() == 0, "a solver whose columns were moved away");
    taking.configure(4, 4, begins.data(), rows.data(), &next_pool);
    taking.add_defect(3);
    expect(taking.add_column(3, 3) && taking.reduce() && taking.solution_coeff()[0] == 8U, "the solver after it");
}

// The checks of a syndrome in any order give one solution, also from words far apart.
void check_defects_in_any_order() {
    constexpr int kSize = 200;
    std::vector<int> begins(kSize + 1), rows(kSize);
    std::iota(begins.begin(), begins.end(), 0);
    std::iota(rows.begin(), rows.end(), 0);
    ldpc::Gf2BasisPool pool;
    for (const std::vector<int>& checks : {std::vector<int>{3, 70, 199}, {199, 70, 3}, {70, 199, 3}}) {
        ldpc::Gf2ColumnEchelonSolver solver, base;
        std::vector<std::uint64_t> expected(4, 0U);
        for (const bool joined : {false, true}) {
            for (auto* one : {&solver, &base}) one->configure(kSize, kSize, begins.data(), rows.data(), &pool);
            for (const int check : checks) {
                solver.add_defect(check);
                expected[static_cast<std::size_t>(check / 64)] |= std::uint64_t{1} << (check % 64);
                expect(solver.add_column(check, check), "a column of its own");
            }
            if (joined) base.absorb(solver);
            auto& last = joined ? base : solver;
            expect(last.reduce() && last.solution_coeff() == expected, joined ? "a joined solver" : "a solver alone");
        }
    }
}

// Reference: the defects come after every column. Two solvers that have reduced theirs, whose columns meet the same
// checks, then join to the same solution, also where the join drops a column that depends on the others.
void check_join_of_dependent_columns() {
    std::mt19937_64 rng(5);
    int dropped = 0, solved = 0;
    for (int trial = 0; trial < 500; ++trial) {
        const int bits = 4 + trial % 9;
        PCM pcm = ldpc_test::pcm_where(8, bits, [&](int, int) { return rng() % 3 == 0; });
        pcm.ensure_csc();
        ldpc::Gf2BasisPool pool;
        ldpc::Gf2ColumnEchelonSolver early[2], late[2];
        for (auto* pair : {early, late}) {
            for (int part = 0; part < 2; ++part) {
                pair[part].configure(8, bits, pcm.csc_ptr.data(), pcm.csc_ind.data(), &pool);
                for (int bit = part; bit < bits; bit += 2) pair[part].add_column(bit, bit);
            }
        }
        late[0].absorb(late[1]);
        for (int check = 0; check < 8; ++check) {
            if (rng() % 2 == 0) continue;
            early[rng() % 2].add_defect(check);
            late[0].add_defect(check);
        }
        const int columns = early[0].basis_size() + early[1].basis_size();
        for (auto& part : early) part.reduce();
        early[0].absorb(early[1]);
        const bool valid = late[0].reduce();
        expect(early[0].reduce() == valid && (!valid || early[0].solution_coeff() == late[0].solution_coeff()),
               "a join of dependent columns: trial " + std::to_string(trial));
        dropped += valid && early[0].basis_size() < columns;
        solved += valid;
    }
    expect(dropped > 50 && solved > dropped + 50, "joins that drop a column, and joins that keep all");
}

// ---------------------------------------------------------------------------
// The decoder over a history
// ---------------------------------------------------------------------------

template <typename T>
void expect_within_ceiling(const std::string& where, const LsdDecoder<T>& decoder) {
    expect(Access::retained_bytes(decoder) <= Access::retained_ceiling(decoder), where + ": over the ceiling");
}

// On the identity every solve is its syndrome, and records one column of two words, behind two, for each defect.
template <typename T>
void expect_identity(const std::string& where, LsdDecoder<T>& decoder, std::initializer_list<Bytes> syndromes) {
    for (const Bytes& syndrome : syndromes) {
        const std::vector<T> llrs(syndrome.size(), T{1});
        expect(decoder.solve(syndrome, llrs) == syndrome && decoder.last_satisfied(), where + ": the correction");
        const auto defects = static_cast<std::size_t>(std::count(syndrome.begin(), syndrome.end(), 1U));
        expect(Access::recorded_words(decoder) == 4U * defects, where + ": the columns recorded");
        expect_within_ceiling(where, decoder);
    }
}

const Bytes kFull(6, 1U), kClean(6, 0U), kLast{0, 0, 0, 0, 0, 1};

template <typename T>
void check_warm_and_moved_decoder() {
    auto first = std::make_unique<LsdDecoder<T>>(identity(6));
    const std::vector<T> llrs(6, T{1});
    for (int round = 0; round < 3; ++round) expect_identity("a cold decoder", *first, {kFull, kClean});
    const std::size_t before = allocation_fault::allocations;
    bool right = true;
    for (const Bytes* syndrome : {&kFull, &kLast, &kClean, &kFull}) {
        right = right && first->solve(*syndrome, llrs) == *syndrome;
    }
    expect(allocation_fault::allocations == before && right, "a warm decoder allocates");

    std::vector<Bytes> none, out;
    const std::size_t kept = Access::recorded_words(*first);
    first->batch_decode(none, out, 4);
    expect(out.empty() && Access::recorded_words(*first) == kept, "an empty batch");
    LsdDecoder<T> moved(std::move(*first));
    first.reset();
    expect_identity("a moved decoder", moved, {kLast, kClean});

    // The logical row keeps its capacity through fewer observables, and the ceiling counts it.
    moved.set_logical_observables(ldpc_test::pcm_where(20, 6, [](int row, int bit) { return row % 6 == bit; }), false);
    const std::size_t capacity = Access::logical_capacity(moved), ceiling = Access::retained_ceiling(moved);
    const auto counted = [&] {
        return Access::logical_capacity(moved) == capacity && Access::retained_ceiling(moved) >= ceiling;
    };
    moved.clear_logical_observables();
    expect(counted(), "without observables");
    moved.set_logical_observables(PCM(1, 6, {0, 1}, {5}), false);
    expect(counted(), "with fewer observables");
    expect(moved.solve_logical(kLast, llrs) == Bytes{1}, "the logical row after fewer observables");
    expect_within_ceiling("with fewer observables", moved);
}

// More clusters than in the shot before, with an allocation that fails while they are made.
void check_failed_seeding() {
    const std::vector<double> llrs(6, 1.0);
    for (const int window : {0, 3}) {
        const auto make = [&, window] {
            ldpc::LsdOptions<double> options;
            options.small_cluster_enum_max_bits = window;
            auto decoder = std::make_unique<LsdDecoder<double>>(identity(6), options);
            expect(decoder->solve(kLast, llrs) == kLast, "before a failed start");
            return decoder;
        };
        const auto seed = [&](auto& decoder) { Access::seed(*decoder, kFull, llrs); };
        with_each_allocation_failing("a failed start", make, seed, [&](auto& decoder, bool) {
            for (const Bytes& syndrome : {kFull, kLast, kClean}) {
                expect(decoder->solve(syndrome, llrs) == syndrome, "after a failed start");
            }
        });
    }
}

// A decoder with the refinement and three workers' decoders take one history: at the library's caps, at caps that bind
// now and then, and at caps that give everything back after each solve.
template <typename T>
void check_bounded_history() {
    constexpr int kChecks = 48, kBits = 144;
    const PCM pcm = ldpc_test::weight_three_pcm(kChecks, kBits, 1173U);
    std::mt19937_64 rng(2026120701);
    std::vector<T> llrs;
    for (int bit = 0; bit < kBits; ++bit) {
        llrs.push_back(static_cast<T>(0.5 + static_cast<double>(rng() % 1000U) / 200.0));
    }
    ldpc::LsdOptions<T> options;
    options.lsd_refine = 8;
    LsdDecoder<T> decoder(pcm, options);
    decoder.set_channel_llrs(llrs);
    decoder.set_refine_priors(std::make_shared<const std::vector<std::int64_t>>(
                                  ldpc::channel_detail::fixed_prior_weights_from_llrs<T>(llrs)),
                              {std::numeric_limits<std::int64_t>::min(), 8, 8, 16, 1});

    const RetentionCaps library = ldpc::lsd_detail::retention_caps(kChecks, kBits, 16);
    const RetentionCaps tight{library.bits / 16, library.checks / 16, library.boundary / 16, library.descriptors / 16,
                              40000};
    const std::array caps{library, tight, RetentionCaps{1, 1, 1, 1, 0}};
    const auto within = [](const RetentionCaps& held, const RetentionCaps& cap) {
        return held.bits <= cap.bits && held.checks <= cap.checks && held.boundary <= cap.boundary &&
               held.descriptors <= cap.descriptors && held.bytes <= cap.bytes;
    };
    const auto worker = [&](const RetentionCaps& cap) {
        auto out = std::make_unique<LsdDecoder<T>>(decoder, typename LsdDecoder<T>::CloneTag{});
        Access::bound(*out, &cap);
        return out;
    };
    std::vector<std::unique_ptr<LsdDecoder<T>>> workers;
    for (const RetentionCaps& cap : caps) workers.push_back(worker(cap));
    const std::size_t bounded = Access::bounded_ceiling(decoder);
    expect(Access::retained_ceiling(*workers[0]) == bounded && bounded <= Access::retained_ceiling(decoder),
           "the ceiling of a worker's decoder");

    const auto syndrome_for = [&](int shot) {
        if (shot % 8 == 7) return Bytes(kChecks, 1U);
        Bytes error(kBits, 0U);
        for (int left = 1 + shot % 5 * (shot % 3 == 0 ? 6 : 1); left > 0; --left) error[rng() % error.size()] ^= 1U;
        return ldpc_test::syndrome_of(pcm, error);
    };
    std::vector<long long> trace, worker_trace;
    std::array<int, 3> over{};  // how often the decoder without caps holds more than each of them
    decoder.set_trace_sink(&trace);
    for (int shot = 0; shot < 320; ++shot) {
        const Bytes syndrome = syndrome_for(shot);
        trace.clear();
        const Bytes expected = decoder.solve(syndrome, llrs);
        expect(decoder.last_satisfied(), "a shot of errors is solved");
        expect_within_ceiling("the decoder without caps", decoder);
        for (std::size_t k = 0; k < caps.size(); ++k) {
            LsdDecoder<T>& bound = *workers[k];
            worker_trace.clear();
            bound.set_trace_sink(&worker_trace);
            expect(bound.solve(syndrome, llrs) == expected && bound.last_satisfied() && worker_trace == trace,
                   "a worker's decisions");
            bound.set_trace_sink(nullptr);
            expect(within(Access::held(bound), caps[k]), "a worker's decoder over its caps");
            expect_within_ceiling("a worker's decoder", bound);
            expect(Access::retained_ceiling(bound) <= bounded && Access::holds_exact_words(bound), "a worker's price");
            over[k] += within(Access::held(decoder), caps[k]) ? 0 : 1;
        }
    }
    ldpc_test::expect_ran({{"a cap that binds", over[1]}, {"a cap of nothing", over[2]}});
    decoder.set_trace_sink(nullptr);

    // A solve that ends with an exception gives memory back too.
    const Bytes light = syndrome_for(5), heavy(kChecks, 1U);
    for (long count = 0; count < 48; ++count) {
        const auto bound = worker(tight);
        expect(bound->solve(light, llrs) == decoder.solve(light, llrs), "a worker's first solve");
        bool threw = false;
        try {
            const allocation_fault::Arm fault(count);
            bound->solve(heavy, llrs);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        expect(threw, "a solve whose allocation fails");
        expect(within(Access::held(*bound), tight), "over the caps after an exception");
        expect(bound->solve(heavy, llrs) == decoder.solve(heavy, llrs) && bound->last_satisfied(),
               "the solve after an exception");
    }
}

// ---------------------------------------------------------------------------
// Candidate heaps
// ---------------------------------------------------------------------------

constexpr std::size_t kHeapBudget = 8 * 1024;  // entries, over the clusters and the spares

// At the end of a solve the small heaps stay with their clusters and the large ones wait as spares, the first ones
// first, within one budget; the same after a clean syndrome, a syndrome without a solution and an exception.
template <typename T>
void check_heaps_after_a_solve() {
    LsdDecoder<T> decoder(identity(8));
    auto& clusters = Access::clusters(decoder);
    const auto& spares = Access::candidate_spares(decoder);
    clusters.resize(8);
    const auto give = [&](const std::vector<std::size_t>& sizes) {
        for (std::size_t id = 0; id < sizes.size(); ++id) {
            std::vector<CandidateEntry>(sizes[id]).swap(clusters[id].candidates);
            clusters[id].heap_clean = sizes[id];
            clusters[id].heap_active = true;
            clusters[id].active = false;
        }
    };
    const auto capacities = [&] {
        std::vector<std::size_t> out;
        for (const auto& cluster : clusters) out.push_back(cluster.candidates.capacity());
        for (const auto& spare : spares) out.push_back(spare.capacity());
        return out;
    };
    const auto within_budget = [&](const std::string& where) {
        std::size_t sum = 0;
        for (const std::size_t capacity : capacities()) sum += capacity;
        expect(sum <= kHeapBudget, where + ": the budget of the heaps");
        expect_within_ceiling(where, decoder);
        return sum;
    };
    using Capacities = std::vector<std::size_t>;
    const std::size_t ceiling = Access::retained_ceiling(decoder);
    give({4096, 1024, 2048, 512, 2048, 128, 0, 0});
    Access::trim(decoder);
    expect(capacities() == Capacities{0, 1024, 0, 512, 0, 128, 0, 0, 4096, 2048} && clusters[4].heap_clean == 0U,
           "small and large heaps");
    within_budget("small and large heaps");
    give({4096});
    Access::reset_cluster(decoder, 0);
    expect(clusters[0].candidates.capacity() == 4096U && clusters[0].candidates.empty() &&
               clusters[0].heap_clean == 0U && !clusters[0].heap_active,
           "a cluster for the next shot");
    for (const std::size_t size : {kHeapBudget, kHeapBudget + 1U}) {
        give({size, 0, 0, 0, 0, 0, 0, 0});
        Access::trim(decoder);
        expect(capacities() == Capacities{0, 0, 0, 0, 0, 0, 0, 0, kHeapBudget}, "a heap at the budget");
    }

    const std::vector<T> llrs(8, T{1});
    const Bytes clean(8, 0U), first{1, 0, 0, 0, 0, 0, 0, 0}, four{1, 1, 1, 1, 0, 0, 0, 0};
    for (const int budget : {Access::kAlone, 4}) {
        give(Capacities(8, 4096));
        expect(Access::solve(decoder, clean, llrs, budget) == clean, "a clean syndrome with large heaps");
        expect(within_budget("a clean syndrome") == kHeapBudget, "a clean syndrome gives heaps away");
        give({4096, 1024, 2048, 512, 2048, 128, 0, kHeapBudget + 1U});
        Access::open_team_gates(decoder);
        ldpc::lsd_detail::trace_fault_countdown() = 0;
        bool threw = false;
        try {
            (void)Access::solve(decoder, four, llrs, budget);
        } catch (const std::exception&) {
            threw = true;
        }
        ldpc::lsd_detail::trace_fault_countdown() = -1;
        expect(threw && clusters[7].candidates.capacity() == 0U, "an exception with a heap over the budget");
        within_budget("an exception");
        expect(Access::solve(decoder, first, llrs, budget) == first, "the solve after an exception");
        within_budget("the solve after an exception");
    }
    expect(Access::retained_ceiling(decoder) == ceiling, "the ceiling depends on what is held");

    LsdDecoder<T> without_columns(PCM(8, 0, std::vector<int>(9, 0), {}));
    Access::clusters(without_columns).resize(8);
    Access::clusters(without_columns).back().candidates.resize(kHeapBudget + 1U);
    without_columns.solve(first, {});
    expect(!without_columns.last_satisfied() && Access::clusters(without_columns).back().candidates.capacity() == 0U,
           "a syndrome without a solution");
    expect_within_ceiling("a syndrome without a solution", without_columns);

    LsdDecoder<T> empty(PCM(0, 0, {0}, {}));
    expect(empty.solve({}, {}).empty() && empty.last_satisfied() && Access::clusters(empty).empty(), "an empty matrix");
    expect(Access::counts_every_buffer(empty), "a buffer that retained_bytes() does not count");
}

// A heap that outgrows its memory takes the smallest spare with twice its capacity, or else the largest that is large
// enough, and leaves its own as a spare. Without one it grows as a vector does.
void check_heaps_from_spares() {
    LsdDecoder<double> decoder(identity(8));
    auto& spares = Access::candidate_spares(decoder);
    const auto spare = [&](std::size_t capacity) {
        spares.emplace_back().reserve(capacity);
        return spares.back().data();
    };
    std::vector<CandidateEntry> heap;
    const auto fill = [&](int count) {
        std::vector<CandidateEntry>().swap(heap);
        heap.reserve(static_cast<std::size_t>(count));
        for (int entry = 0; entry < count; ++entry) {
            heap.push_back({static_cast<std::uint64_t>(count - entry), entry, 9 - entry});
        }
    };
    const auto holds = [&](int count) {
        bool same = heap.size() == static_cast<std::size_t>(count);
        for (int entry = 0; same && entry < count; ++entry) {
            const CandidateEntry& got = heap[static_cast<std::size_t>(entry)];
            same = got.key == static_cast<std::uint64_t>(count - entry) && got.rank == entry && got.bit == 9 - entry;
        }
        return same;
    };
    const auto* const large = spare(4096);
    fill(10);
    const auto* const own = heap.data();
    Access::grow_candidates(decoder, heap, 11);
    expect(heap.data() == large && heap.capacity() == 4096U && holds(10), "a heap takes a spare");
    expect(spares.size() == 1U && spares[0].data() == own && spares[0].empty() && spares[0].capacity() == 10U,
           "a heap leaves its memory");
    Access::grow_candidates(decoder, heap, 8193);
    expect(heap.capacity() >= 8193U && holds(10) && spares.size() == 1U, "a heap without a spare that is large enough");
    spare(40);
    fill(4);
    Access::grow_candidates(decoder, heap, 5);
    expect(heap.data() == own && holds(4) && spares.size() == 2U, "a heap takes the smallest spare of twice its size");
}

// ---------------------------------------------------------------------------
// The ceiling
// ---------------------------------------------------------------------------

void check_ceiling() {
    using ldpc::lsd_detail::retained_heap_ceiling, ldpc::lsd_detail::retention_caps;
    constexpr auto most = std::numeric_limits<std::size_t>::max();
    const auto ceiling = [](std::size_t checks, std::size_t bits, const RetentionCaps* caps = nullptr) {
        return retained_heap_ceiling<double>(checks, bits, 1, 8, 1024, false, caps);
    };
    const auto bounded = [&](std::size_t checks, std::size_t bits) {
        const RetentionCaps caps = retention_caps(checks, bits, 16);
        return ceiling(checks, bits, &caps);
    };
    expect(retained_heap_ceiling<double>(0, 0, 0, 1, 1024, false) > 0U, "an empty matrix has a price");
    expect(ceiling(most, 1) == most && ceiling(1, most) == most && bounded(most, 1) == most &&
               retained_heap_ceiling<double>(1, 1, most, 1, 1024, false) == most &&
               retained_heap_ceiling<double>(1, 1, 1, most, 1024, false) == most,
           "a ceiling over the largest number");
    const RetentionCaps caps = retention_caps(most, 1, 16);
    expect(caps.bits == most && caps.checks == most && caps.descriptors == most && caps.bytes == most,
           "a cap over the largest number");
    expect(retained_heap_ceiling<double>(65, 129, 128, 8, 1024, true) >=
               retained_heap_ceiling<double>(64, 128, 127, 4, 1024, false),
           "a larger matrix has the smaller ceiling");
    // Twice the matrix is at most twice the price of a worker's decoder, and more than three times that of the others.
    expect(bounded(4840, 26461) < ceiling(4840, 26461), "the price of a worker's decoder");
    expect(bounded(26620, 149221) <= 2U * bounded(13310, 74611) && ceiling(26620, 149221) > 3U * ceiling(13310, 74611),
           "the growth of the two prices");
}

}  // namespace

int main() {
    check_ceiling();
    check_solver_of_another_shape();
    check_interrupted_absorb();
    check_defects_in_any_order();
    check_join_of_dependent_columns();
    check_warm_and_moved_decoder<float>();
    check_warm_and_moved_decoder<double>();
    check_failed_seeding();
    check_bounded_history<float>();
    check_bounded_history<double>();
    check_heaps_after_a_solve<float>();
    check_heaps_after_a_solve<double>();
    check_heaps_from_spares();
    return ldpc_test::finish();
}
