// ensemble_rules_probe.cpp: rules of an ensemble that no published value shows. tests/ensembles/test_ensemble_rules.py
// holds the others.
//
//   The member team of PathParallelLatency stores the prior cost and the logical row of every converged member once,
//   inside the team, at every width and from the first call on; the finaliser selects by the stored costs.
//   With as many corrections asked as there are members no member waits for another.
//   A ShotParallel batch admits the candidates of the scalar route.
//   The repair stage solves each row of a failed shot once, on exactly the published row, and no other shot's.
//   The team's width follows the live CPU budget, and its workers the live affinity.
//   `--placement`, under OMP_PROC_BIND=close and OMP_PLACES=threads: a team of two runs on two physical cores. It exits
//   77 without Linux OpenMP, a close binding or places on two physical cores.
//
// LDPC_MEMBER_TEAM_SCORE_TESTING and LDPC_ENSEMBLE_REPAIR_SPY, which record what the library does, are set for this
// program alone. Without OpenMP a team has one worker.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"
#include "support/physical_core.hpp"

#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend_internal.hpp"
#include "ldpc/decoders/pipelines/ensemble_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/ensemble_osd_decoder.hpp"
#include "ldpc/runtime/cpu_topology.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

namespace ldpc {

// SerialScheduleEnsemble names this struct as a friend in this program.
struct SerialEnsembleMemberTeamScoreTestAccess {
    template <typename T>
    static const auto& member(const SerialScheduleEnsemble<T>& decoder, std::size_t id) {
        return *decoder.member_decoders_[id];
    }
    template <typename T>
    static std::size_t batch_workers(const SerialScheduleEnsemble<T>& decoder) {
        return decoder.active_workers().size();
    }
    // The costs that the team stored, in floating point or in integers, whichever the decoder compares.
    template <typename T>
    static const auto& team_scores(const SerialScheduleEnsemble<T>& decoder) { return decoder.team_scores_; }
    template <typename T>
    static const std::vector<std::uint8_t>& converged(const SerialScheduleEnsemble<T>& decoder) {
        return decoder.member_converged_;
    }
    // A member's own cost of the shot just decoded.
    template <typename T>
    static double cost(const SerialScheduleEnsemble<T>& decoder, std::size_t id) { return decoder.prior_nll_sum(id); }
    template <typename T>
    static long long integer_cost(const SerialScheduleEnsemble<T>& decoder, std::size_t id) {
        return decoder.prior_nll_sum_fixed(id);
    }
    // The rounds that the int8 member tasks share, by the shot of the last chunk.
    template <typename T>
    static const std::atomic<int>* int8_cutoffs(const SerialScheduleEnsemble<T>& decoder) {
        return decoder.int8_cohort_cutoff_.words();
    }
};

}  // namespace ldpc

namespace {

namespace seam = ldpc::ensemble_seam;
using ldpc_test::at, ldpc_test::expect, ldpc_test::fail;
using Access = ldpc::SerialEnsembleMemberTeamScoreTestAccess;
using Ensemble = ldpc::SerialScheduleEnsemble<double>;
using Options = ldpc::SerialEnsembleOptions<double>;
using Policy = ldpc::SerialEnsembleExecutionPolicy;
using Bytes = std::vector<std::uint8_t>;
using Rows = std::vector<Bytes>;

// ---------------------------------------------------------------------------
// The graph, its shots and the decoders
// ---------------------------------------------------------------------------

// Rows of four edges over columns of one and three, so that BP answers some shots within a few rounds and fails others.
constexpr int kBits = 48;
const ldpc::PCM& graph() {
    static const ldpc::PCM pcm = ldpc_test::pcm_where(24, kBits, [](int check, int bit) {
        const int offset = (bit - check * 2 + kBits) % kBits;
        return offset == 0 || offset == 5 || offset == 13 || offset == 29;
    });
    return pcm;
}

// A string as the key, because GCC 13 warns wrongly (-Wstringop-overread) about comparing byte vectors.
std::string key_of(const Bytes& syndrome) {
    return std::string(reinterpret_cast<const char*>(syndrome.data()), syndrome.size());
}

// Different syndromes, none zero, of two to five errors each.
Rows syndromes(std::size_t count, const ldpc::PCM& pcm = graph()) {
    Rows out;
    std::set<std::string> seen;
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto next = [&state] {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    const auto bits = static_cast<std::size_t>(pcm.bit_count);
    while (out.size() < count) {
        Bytes error(bits, 0U);
        for (std::size_t left = 2U + out.size() % 4U; left > 0; --left) error[next() % bits] ^= 1U;
        const Bytes syndrome = ldpc_test::syndrome_of(pcm, error);
        const bool zero = std::find(syndrome.begin(), syndrome.end(), 1U) == syndrome.end();
        if (!zero && seen.insert(key_of(syndrome)).second) out.push_back(syndrome);
    }
    return out;
}

std::vector<ldpc::SerialEnsembleMember> cohort(int members, const ldpc::PCM& pcm = graph()) {
    return Ensemble::generate_members(pcm, members, std::uint64_t{0x5EED0831ULL},
                                      std::vector{ldpc::SerialEnsembleAxis::HorizontalChecks});
}

Options scalar_options(int correction_limit, int max_iterations, Policy policy = Options{}.execution_policy) {
    Options options;
    options.bp.max_iterations = max_iterations;
    options.correction_limit = correction_limit;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    options.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Off;
    options.execution_policy = policy;
    return options;
}

const std::vector<double> kProbabilities(kBits, 0.06);

template <typename Decoder = Ensemble>
Decoder make(int members, const Options& options) {
    return Decoder(graph(), kProbabilities, cohort(members), options);
}

// The threads of the next parallel region; zero for one on each processor.
void set_threads([[maybe_unused]] int threads) {
#ifdef _OPENMP
    omp_set_num_threads(threads > 0 ? threads : omp_get_num_procs());
#endif
}

std::vector<int> team_widths([[maybe_unused]] int members) {
#ifdef _OPENMP
    return {1, 2, members};
#else
    return {1};
#endif
}

// ---------------------------------------------------------------------------
// The member team's work
// ---------------------------------------------------------------------------

// The threads that the members' records name, where every converged member has one record and no other member any.
template <typename Record>
std::set<int> once_each(const std::string& where, const std::vector<Record>& records, const Bytes& converged,
                        int width) {
    Bytes times(converged.size(), 0U);
    std::set<int> threads;
    for (const Record& record : records) {
        expect(record.member < times.size() && record.thread >= 0 && record.thread < width,
               where + ": a record of a member or a thread outside the team");
        if (record.member < times.size()) ++times[record.member];
        threads.insert(record.thread);
    }
    Bytes expected;
    for (const std::uint8_t value : converged) expected.push_back(value != 0U ? 1U : 0U);
    expect(times == expected, where + ": not once for each converged member");
    return threads;
}

// A new decoder for each width, so its first shot meets the costs of zero that the constructor leaves.
void check_team_costs(int members, int width) {
    const std::string name = std::to_string(members) + " members, " + std::to_string(width) + " threads";
    set_threads(width);
    Ensemble decoder = make(members, scalar_options(3, 12, Policy::PathParallelLatency));
    const bool integer = decoder.score_arithmetic() == ldpc::SerialEnsembleScoreArithmetic::Integer;
    std::set<int> threads;
    int scored = 0, shared = 0;
    for (const Bytes& syndrome : syndromes(32)) {
        seam::clear_seam_logs();
        (void)decoder.decode(syndrome);
        const auto& scores = Access::team_scores(decoder);
        const Bytes& converged = Access::converged(decoder);
        const std::set<int> writers = once_each(name + ", costs", seam::team_score_writes(), converged, width);
        threads.insert(writers.begin(), writers.end());
        shared += writers.size() > 1U ? 1 : 0;
        expect((integer ? scores.score_fixed.size() : scores.score.size()) == converged.size(),
               name + ": a cost for each member");
        for (std::size_t id = 0; id < converged.size(); ++id) {
            if (converged[id] == 0U) continue;
            ++scored;
            // The member's own sum exactly, because it decides ties.
            const auto is_stored = [](auto stored, auto own) { return stored == own && own != 0; };
            const bool stored = integer ? is_stored(scores.score_fixed[id], Access::integer_cost(decoder, id))
                                        : is_stored(scores.score[id], Access::cost(decoder, id));
            expect(stored && scores.finite[id] == 1U, name + ": the cost of member " + std::to_string(id));
        }
    }
    expect(scored >= 10, name + ": the members that converged");
    // The team is no wider than the CPUs of this process. An owner that sums alone shows as one writer at any width.
    if (std::min(width, ldpc::runtime::hardware_worker_budget()) == 1) {
        expect(threads.size() <= 1U, name + ": more than one writer");
    } else if (members == 8) {
        expect(threads.size() > 1U && shared >= 3, name + ": the costs come from one thread");
    }
}

// The team projects every converged member, and nothing is projected after it. The answer is the physical correction's
// projection. A call for corrections on the same decoder projects nothing.
void check_team_projections(int width) {
    constexpr int kObservables = 6;
    const std::string name = "projections, " + std::to_string(width) + " threads";
    const ldpc::PCM observables =
        ldpc_test::pcm_where(kObservables, kBits, [](int row, int bit) { return bit % kObservables == row; });
    set_threads(width);
    const Options options = scalar_options(3, 12, Policy::PathParallelLatency);
    Ensemble logical = make(8, options), physical = make(8, options);
    logical.set_logical_observables(observables, true);
    std::set<int> threads;
    int answered = 0;
    for (const Bytes& syndrome : syndromes(32)) {
        seam::clear_seam_logs();
        const Bytes found = logical.decode_logical(syndrome);
        const Bytes expected = ldpc_test::low_bit_syndrome(observables, physical.decode(syndrome));
        expect(found == expected, name + ": the logical row");
        const Bytes& converged = Access::converged(logical);
        if (std::find(converged.begin(), converged.end(), 1U) != converged.end()) {
            ++answered;
            const auto& records = seam::logical_projection_writes();
            expect(std::all_of(records.begin(), records.end(), [](const auto& record) { return record.in_team; }),
                   name + ": one after the team");
            const std::set<int> writers = once_each(name, records, converged, width);
            threads.insert(writers.begin(), writers.end());
        }
        seam::clear_seam_logs();
        expect(logical.decode(syndrome).size() == static_cast<std::size_t>(kBits) &&
                   seam::logical_projection_writes().empty(),
               name + ": a call for corrections");
    }
    expect(answered > 0 && !threads.empty(), name + ": no shot converged");
    if (std::min(width, ldpc::runtime::hardware_worker_budget()) > 1) {
        expect(threads.size() > 1U, name + ": all from one thread");
    }
}

// The hook replaces the stored costs before the finaliser runs, so that the last admitted member is the cheapest.
void check_selection_by_stored_costs() {
    constexpr int kMembers = 8;
    set_threads(kMembers);
    Ensemble decoder = make(kMembers, scalar_options(3, 12, Policy::PathParallelLatency));
    std::vector<double> costs;
    for (int member = 0; member < kMembers; ++member) costs.push_back(1000.0 - member);
    int several = 0, moved = 0;
    for (const Bytes& syndrome : syndromes(40)) {
        (void)decoder.decode(syndrome);
        const std::uint64_t mask = decoder.last_converged_member_mask();
        const int winner = decoder.last_selected_member();
        if (std::popcount(mask) < 2) continue;
        ++several;
        seam::install_team_score_poison(costs);
        (void)decoder.decode(syndrome);
        seam::clear_team_score_poison();
        const int last = static_cast<int>(std::bit_width(mask)) - 1;
        expect(decoder.last_converged_member_mask() == mask, "replaced costs change the admitted members");
        expect(decoder.last_selected_member() == last, "the finaliser does not select by the stored costs");
        moved += last != winner ? 1 : 0;
    }
    expect(several >= 5 && moved >= 3, "replaced costs move too few winners");
}

// The members' messages, edge by edge in the order of the matrix, against a scalar member's after another worker count,
// a second shot and another backend.
void check_private_member_messages() {
    if (!ldpc::bp_simd::horizontal_edge_runtime_available()) return;
    constexpr int kColumns = 257;
    std::vector<std::vector<int>> rows(32);
    for (int row = 0; row < 32; ++row) {
        const int degree = row == 0 ? 17 : 75 + row % 5;
        for (int k = 0; k < degree; ++k) at(rows, row).push_back((13 * row + 29 * k) % kColumns);
    }
    const ldpc::PCM pcm = ldpc_test::pcm_from_rows(kColumns, rows);
    std::vector<float> probabilities;
    for (int bit = 0; bit < kColumns; ++bit) probabilities.push_back(0.01F * static_cast<float>(1 + bit % 19));
    ldpc::SerialEnsembleOptions<float> options;
    options.correction_limit = 4;
    options.bp.max_iterations = 5;
    options.bp.min_sum_normalization = 0.875F;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    options.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Off;
    options.execution_policy = Policy::PathParallelLatency;
    const auto members = cohort(4, pcm);
    ldpc::SerialScheduleEnsemble<float> reference(pcm, probabilities, members, options);
    ldpc::SerialScheduleEnsemble<float> decoder(pcm, probabilities, members, options);
    reference.set_backend_request("scalar");
    const auto same = [](const float* left, const float* right, std::size_t count) {
        return std::memcmp(left, right, count * sizeof(float)) == 0;
    };
    const Rows shots = syndromes(3, pcm);
    for (const char* backend : {"auto", "scalar", "auto"}) {
        decoder.set_backend_request(backend);
        for (std::size_t shot = 0; shot < shots.size(); ++shot) {
            set_threads(shot == 1U ? 1 : 4);
            expect(reference.decode(shots[shot]) == decoder.decode(shots[shot]), "private check order: a correction");
            for (std::size_t id = 0; id < members.size(); ++id) {
                const auto &scalar = Access::member(reference, id), &member = Access::member(decoder, id);
                expect(same(scalar.decoding_llrs.data(), member.decoding_llrs.data(), kColumns),
                       "private check order: a posterior");
                expect(same(scalar.check_to_bit_messages().data(), member.check_to_bit_messages().data(),
                            pcm.csr_ind.size()),
                       "private check order: the messages of the edges");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// When a member stops early
// ---------------------------------------------------------------------------

// With as many corrections asked as there are members nothing can stop one early: the team paces nobody and the int8
// tasks share no round. One correction fewer, and both happen. The answer is ShotParallel's.
void check_team_pace() {
#ifdef _OPENMP
    set_threads(4);
    for (const auto& [limit, arrival] : {std::pair{4, false}, std::pair{4, true}, std::pair{3, false}}) {
        const std::string where = "team of 4, " + std::to_string(limit) + " corrections" + (arrival ? ", arrival" : "");
        Ensemble reference = make(4, scalar_options(limit, 12));
        Options options = scalar_options(limit, 12, Policy::PathParallelLatency);
        options.arrival_cutoff = arrival;
        Ensemble team = make(4, options);
        seam::clear_seam_logs();
        for (const Bytes& syndrome : syndromes(16)) {
            const auto answer = [&](Ensemble& decoder) {
                const Bytes row = decoder.decode(syndrome);
                return std::tuple(row, decoder.last_iters(), decoder.last_selected_member(),
                                  decoder.last_candidate_count(), decoder.last_converged_member_mask());
            };
            expect(answer(team) == answer(reference), where + ": the answer is not ShotParallel's");
        }
        expect(team.counters().selected_execution_policy == Policy::PathParallelLatency, where + ": no team ran");
        expect((seam::member_team_paces().load() > 0) == (limit == 3), where + ": the rounds that wait");
    }
#endif
}

void check_int8_tasks() {
#ifdef _OPENMP
    set_threads(4);
    const std::vector<float> probabilities(kBits, 0.06F);
    const Rows batch = syndromes(64);
    for (const int limit : {4, 3}) {
        const std::string where = "int8 tasks, " + std::to_string(limit) + " corrections";
        ldpc::SerialEnsembleOptions<float> options;
        options.bp.max_iterations = 12;
        options.correction_limit = limit;
        options.message_precision = ldpc::SerialEnsembleMessagePrecision::Int8;
        ldpc::SerialScheduleEnsemble<float> reference(graph(), probabilities, cohort(4), options);
        options.execution_policy = Policy::AsyncMemberCohort;
        ldpc::SerialScheduleEnsemble<float> tasks(graph(), probabilities, cohort(4), options);
        Rows expected, found;
        std::vector<int> expected_rounds, rounds;
        reference.batch_decode(batch, expected, &expected_rounds, nullptr, nullptr, 2);
        tasks.batch_decode(batch, found, &rounds, nullptr, nullptr, 2);
        if (tasks.counters().selected_execution_policy != Policy::AsyncMemberCohort) {
            std::cout << where << ": not run, for want of two workers or an int8 vector object\n";
            continue;
        }
        expect(found == expected && rounds == expected_rounds, where + ": the answer is not ShotParallel's");
        const std::atomic<int>* const cutoffs = Access::int8_cutoffs(tasks);
        const bool shared = std::any_of(cutoffs, cutoffs + batch.size(), [](const std::atomic<int>& cutoff) {
            return cutoff.load() != ldpc::ensemble_simd::detail::kAsyncCohortCutoffUnknown;
        });
        expect(shared == (limit == 3), where + ": the rounds that they share");
    }
#endif
}

// ---------------------------------------------------------------------------
// The candidates of a shot
// ---------------------------------------------------------------------------

using Candidates = std::map<std::string, std::tuple<ldpc::ensemble_detail::MemberMask128, std::vector<int>, int>>;

// By syndrome the mask, the members and the round at which each shot closed, since the last call.
Candidates take_candidates(const std::string& where) {
    Candidates out;
    for (const auto& record : seam::candidate_records()) {
        const std::tuple closed(record.mask, record.candidates, record.cutoff);
        expect(out.emplace(key_of(record.syndrome), closed).second, where + ": a shot was finalised twice");
    }
    seam::clear_seam_logs();
    return out;
}

void check_batch_candidates() {
    const Rows batch = syndromes(64);
    for (const int members : {4, 8}) {
        for (const int limit : {1, 3, members}) {
            const std::string where = std::to_string(members) + " members, " + std::to_string(limit) + " corrections";
            const Options options = scalar_options(limit, 12);
            seam::clear_seam_logs();
            Ensemble scalar = make(members, options);
            for (const Bytes& syndrome : batch) (void)scalar.decode(syndrome);
            const Candidates expected = take_candidates(where);
            for (const int threads : {2, 4}) {
                Ensemble parallel = make(members, options);
                Rows rows;
                parallel.batch_decode(batch, rows, nullptr, nullptr, nullptr, threads);
                expect(take_candidates(where) == expected,
                       where + ", " + std::to_string(threads) + " threads: other candidates than the scalar route");
            }
            // Members of the closing round are admitted beyond the limit.
            const bool beyond = std::any_of(expected.begin(), expected.end(), [&](const auto& entry) {
                return std::get<1>(entry.second).size() > static_cast<std::size_t>(limit);
            });
            expect(!expected.empty() && (beyond || limit == members), where + ": no candidate beyond the limit");
        }
    }
}

// ---------------------------------------------------------------------------
// The repair stage
// ---------------------------------------------------------------------------

// The rows that the repair of each shot solves in order: none for a shot that converged; else the published aggregate,
// and with the aggregate 'both' every further row that repeats no earlier one.
using SolvedRows = std::vector<std::vector<double>>;
std::vector<SolvedRows> rows_to_solve(const Options& options, int members, const Rows& shots) {
    Ensemble bare = make(members, options);
    std::vector<SolvedRows> out;
    for (const Bytes& syndrome : shots) {
        (void)bare.decode(syndrome);
        SolvedRows rows;
        if (!bare.last_converged()) {
            const auto& aggregate = bare.last_aggregate_llrs();
            rows.emplace_back(aggregate.begin(), aggregate.end());
            const auto further = bare.last_further_rows_llrs();
            for (auto first = further.begin(); first != further.end(); first += kBits) {
                const std::vector<double> row(first, first + kBits);
                const bool repeated = std::any_of(rows.begin(), rows.end(), [&](const auto& earlier) {
                    return std::memcmp(earlier.data(), row.data(), kBits * sizeof(double)) == 0;
                });
                if (!repeated) rows.push_back(row);
            }
        }
        out.push_back(rows);
    }
    return out;
}

template <typename Pipeline>
void check_repairs(const std::string& family, ldpc::SerialEnsembleFailureAggregate aggregate) {
    const Rows shots = syndromes(48);
    Options options = scalar_options(1, 2);  // two rounds, so that many shots fail
    options.failure_aggregate = aggregate;
    options.multi_row_repair = true;  // so that the bare ensemble publishes the pipeline's rows
    const std::vector<SolvedRows> expected = rows_to_solve(options, 4, shots);
    const auto failed = std::count_if(expected.begin(), expected.end(), [](const auto& rows) { return !rows.empty(); });
    expect(failed >= 5 && failed + 5 <= static_cast<int>(shots.size()), family + ": failed shots");

    std::map<std::string, std::size_t> shot_of;
    for (std::size_t shot = 0; shot < shots.size(); ++shot) shot_of[key_of(shots[shot])] = shot;
    // The solves since the last call, by shot. With several rows a repair is physical whatever the call asks.
    const auto check_solves = [&](const std::string& where, bool logical) {
        std::vector<SolvedRows> solved(shots.size());
        for (const auto& record : ldpc::detail::repair_solve_log()) {
            const std::size_t shot = shot_of.at(key_of(record.syndrome));
            solved[shot].push_back(record.llrs);
            expect(record.logical == (logical && aggregate != ldpc::SerialEnsembleFailureAggregate::Both),
                   where + ": the output of a solve");
        }
        expect(solved == expected, where + ": the rows that the repair solved");
        ldpc::detail::clear_repair_solve_log();
    };
    ldpc::detail::clear_repair_solve_log();
    for (const int threads : {1, 4}) {
        const std::string where = family + ", " + std::to_string(threads) + " threads";
        Rows rows;
        Pipeline physical = make<Pipeline>(4, options);
        physical.batch_decode(shots, rows, nullptr, nullptr, nullptr, nullptr, threads);
        check_solves(where, false);
        Pipeline logical = make<Pipeline>(4, options);
        logical.set_logical_observables(ldpc_test::pcm_where(3, kBits, [](int row, int bit) { return bit % 5 == row; }),
                                        true);
        logical.batch_decode_logical(shots, rows, nullptr, nullptr, nullptr, nullptr, threads);
        check_solves(where + ", logical", true);
    }
    Pipeline single = make<Pipeline>(4, options);
    for (const Bytes& syndrome : shots) (void)single.decode(syndrome);
    check_solves(family + ", single shots", false);
}

// ---------------------------------------------------------------------------
// Where the team runs
// ---------------------------------------------------------------------------

#if defined(__linux__) && defined(_OPENMP)

std::vector<int> cpus_of_place(int place) {
    std::vector<int> ids(static_cast<std::size_t>(omp_get_place_num_procs(place)));
    omp_get_place_proc_ids(place, ids.data());
    return ids;
}

// The one core of all `cpus`, or -1.
int core_of(const std::vector<int>& cpus) {
    std::set<int> cores;
    for (const int cpu : cpus) cores.insert(ldpc_test::core_of(cpu));
    return cores.size() == 1U ? *cores.begin() : -1;
}

bool run_on(const cpu_set_t& cpus) { return sched_setaffinity(0, sizeof(cpus), &cpus) == 0; }

int check_placement() {
    const int places = omp_get_num_places();
    cpu_set_t whole;
    CPU_ZERO(&whole);
    std::set<int> cores;
    for (int place = 0; place < places; ++place) {
        for (const int cpu : cpus_of_place(place)) {
            CPU_SET(static_cast<std::size_t>(cpu), &whole);
            cores.insert(ldpc_test::core_of(cpu));
        }
    }
    // Of three places on two cores the library leaves the choice to OpenMP.
    const bool chosen = places >= 4 || cores.size() == static_cast<std::size_t>(places);
    if (omp_get_proc_bind() != omp_proc_bind_close || cores.count(-1) != 0 || cores.size() < 2 || !chosen) {
        std::cout << "SKIP: no close binding over two physical cores, whole or with one place each\n";
        return 77;
    }
    // As the Python package leaves it, the leader may run on every place.
    expect(run_on(whole), "the affinity of the leader");
    const int leader = core_of(cpus_of_place(std::max(omp_get_place_num(), 0)));
    Ensemble decoder = make(2, scalar_options(1, 12, Policy::PathParallelLatency));
    for (const int request : {4, 2}) {
        const std::string where = "a team of two, asked for " + std::to_string(request);
        set_threads(request);
        int workers = 0;
        for (const Bytes& syndrome : syndromes(8)) {
            seam::clear_seam_logs();
            (void)decoder.decode(syndrome);
            for (const auto& record : seam::team_thread_masks()) {
                if (record.thread < 1) continue;
                ++workers;
                const int core = core_of(record.cpus);
                expect(record.place >= 0 && record.cpus == cpus_of_place(record.place),
                       where + ": a worker off its place");
                expect(core >= 0 && core != leader, where + ": a worker on the core of the leader");
            }
        }
        expect(workers > 0, where + ": no worker ran");
    }
    return ldpc_test::finish();
}

// The width of the team follows the CPU budget of the moment, in single shots and in batches, for a budget set for one
// call and for the affinity.
void check_live_budget() {
    cpu_set_t whole, one;
    if (sched_getaffinity(0, sizeof(whole), &whole) != 0 || ldpc::runtime::cpu_budget().recommended_workers < 2) {
        std::cout << "live budget: not run, for want of two CPUs\n";
        return;
    }
    std::size_t first = 0, last = CPU_SETSIZE - 1;
    while (!CPU_ISSET(first, &whole)) ++first;
    while (!CPU_ISSET(last, &whole)) --last;
    CPU_ZERO(&one);
    CPU_SET(first, &one);

    const Bytes syndrome = syndromes(1).front();
    Options options = scalar_options(1, 12, Policy::PathParallelLatency);
    options.collect_statistics = true;
    set_threads(2);
    Ensemble decoder = make(2, options);
    const Bytes expected = decoder.decode(syndrome);
    const auto check = [&](int workers, const std::string& budget) {
        const std::string where = "budget " + budget + ": ";
        const auto batch = [&](std::size_t shots, int threads) {
            Rows rows;
            decoder.batch_decode(Rows(shots, syndrome), rows, nullptr, nullptr, nullptr, threads);
            return rows == Rows(shots, expected);
        };
        expect(decoder.decode(syndrome) == expected && decoder.counters().effective_workers == workers,
               where + "a single shot");
        expect(batch(1, 2) && decoder.counters().effective_workers == workers, where + "a batch of one");
        expect(batch(2, 0) && decoder.last_path_capacity().available == workers, where + "a batch of two");
        expect(batch(2, 2) && Access::batch_workers(decoder) == static_cast<std::size_t>(workers),
               where + "a batch of two with two threads");
    };
    check(2, "of the process");
    {
        auto quota = ldpc::runtime::cpu_budget();
        quota.recommended_workers = 1;
        const ldpc::runtime::CallBudgetScope call(quota);
        check(1, "of one worker for a call");
    }
    check(2, "of the process again");
    expect(run_on(one), "the affinity to one CPU");
    if (ldpc::runtime::cpu_budget().recommended_workers != 1) {
        std::cout << "affinity of one CPU: not run, the budget stays above one worker\n";
        expect(run_on(whole), "the affinity to every CPU");
        return;
    }
    check(1, "of one CPU");
    expect(run_on(whole), "the affinity to every CPU");
    // A direct reading takes the new mask at once; a call reuses the thread's reading for a millisecond.
    (void)ldpc::runtime::cpu_budget();
    check(2, "of every CPU again");

    // A worker takes the affinity of the call, also where the first CPU of every core stays the same.
    if (omp_get_proc_bind() != omp_proc_bind_false || omp_get_dynamic() || omp_get_thread_limit() < 2 ||
        ldpc::detail::openmp_active_wait_requested()) {
        return;
    }
    cpu_set_t without_first = whole, without_last = whole;
    CPU_CLR(first, &without_first);
    CPU_CLR(last, &without_last);
    for (const cpu_set_t& mask : {without_first, without_last, whole}) {
        expect(run_on(mask), "the affinity of the next team");
        (void)ldpc::runtime::cpu_budget();
        const ldpc::runtime::CallBudgetScope scope;
        bool inside = false;
        if (auto* const team = ldpc::detail::calling_thread_team(2)) {
            const auto job = [&](int worker, int) {
                cpu_set_t actual;
                if (worker != 1) return;
                inside = sched_getaffinity(0, sizeof(actual), &actual) == 0 && CPU_EQUAL(&actual, &mask);
            };
            team->run(2, job, ldpc::detail::TeamJob::EveryMember);
        }
        expect(inside && ldpc::detail::calling_thread_teams().size() == 1U, "a worker keeps an earlier affinity");
    }
    expect(run_on(whole), "the affinity to every CPU");
}

#else

int check_placement() {
    std::cout << "SKIP: no Linux OpenMP\n";
    return 77;
}
void check_live_budget() {}

#endif

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--placement") return check_placement();
    check_private_member_messages();
    for (const int members : {4, 8}) {
        for (const int width : team_widths(members)) check_team_costs(members, width);
    }
    for (const int width : team_widths(8)) check_team_projections(width);
    check_selection_by_stored_costs();
    check_team_pace();
    check_int8_tasks();
    set_threads(0);
    check_batch_candidates();
    using Aggregate = ldpc::SerialEnsembleFailureAggregate;
    for (const Aggregate aggregate : {Aggregate::FirstTwo, Aggregate::Both}) {
        const std::string rows = aggregate == Aggregate::Both ? ", every row" : ", one row";
        check_repairs<ldpc::EnsembleLsdDecoder<double>>("LSD" + rows, aggregate);
        check_repairs<ldpc::EnsembleOsdDecoder<double>>("OSD" + rows, aggregate);
    }
    check_live_budget();
    return ldpc_test::finish();
}
