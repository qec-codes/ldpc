// batch_one_persistent_team_probe.cpp
//
// The batch-one teams that take the calling thread's persistent team (decoders/core/detail/calling_thread_team.hpp):
// the serial ensemble's member team and the LSD-0 cluster-parallel solve. Each band asserts the persistent path where
// it serves and the OpenMP region where it must decline, and that both decode the bytes the one-thread decode gives.
//   persistent  on a fresh thread, a two-member float or integer team and a forced LSD-0 team run on one persistent
//               team (the thread's team list grows to one team of width >= 2);
//   nested      a decode from inside an OpenMP region forms no persistent team (the member team refuses the region by
//               its own contract; the cohort and the LSD solve run one worker);
//   dynamic     under omp_set_dynamic(1) no persistent team forms and the region runs the team;
//   fork        a child forked after the parent's team formed decodes on a team of its own (the parent's workers do
//               not exist there), with the parent's bytes;
//   --bound     run under OMP_PROC_BIND / OMP_PLACES (the suite's own environment): no persistent team forms where the
//               runtime has places; where it has none (macOS), the request binds nothing and the plain bands run;
//   --active    run under OMP_WAIT_POLICY=active: no persistent team forms (the region's spinning threads serve).
// The bound and active runs also check the region width on a two-slot repair turn.
// The plain run expects the persistent team only where the environment admits one (no binding, no OMP_DYNAMIC, a
// thread limit of at least two, no active wait policy); elsewhere its persistent and fork bands assert the OpenMP region
// instead, so an inherited binding or active wait policy tests the declines; the nested band needs a two-thread region
// (no OMP_DYNAMIC, a thread limit of at least two). pytest and ctest pin OMP_PROC_BIND=false, OMP_DYNAMIC=false and
// OMP_WAIT_POLICY=passive for it. A missed decline is a hang, so the whole probe runs under alarm(): a band that does
// not return fails the probe. Exit 77 is the clean skip of --bound on a host without two OpenMP places.

#include "ldpc/ldpc.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/lsd_access.hpp"
#include "support/pcm_fixtures.hpp"

#include <cstdio>

#ifndef _OPENMP
int main() {
    std::puts("batch one persistent team: SKIP without OpenMP");
    return 77;
}
#else

#include <omp.h>
#include <pthread.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <functional>
#include <vector>

using ldpc_test::expect, ldpc_test::finish;

namespace {

// A (3,6)-regular-style code of 240 bits, deterministic.
ldpc::PCM test_pcm() {
    std::vector<std::vector<int>> rows(120);
    std::mt19937 rng(20261205U);
    std::vector<int> sockets;
    for (int bit = 0; bit < 240; ++bit) sockets.insert(sockets.end(), 3U, bit);
    std::shuffle(sockets.begin(), sockets.end(), rng);
    for (std::size_t socket = 0; socket < sockets.size(); ++socket) rows[socket / 6].push_back(sockets[socket]);
    for (auto& row : rows) {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    return ldpc_test::pcm_from_rows(240, rows);
}

std::vector<std::vector<std::uint8_t>> syndromes(const ldpc::PCM& pcm, int count, double p) {
    std::mt19937_64 rng(77U);
    std::bernoulli_distribution flip(p);
    std::vector<std::vector<std::uint8_t>> out;
    for (int shot = 0; shot < count; ++shot) {
        std::vector<std::uint8_t> error(static_cast<std::size_t>(pcm.bit_count), 0U);
        for (auto& e : error) e = flip(rng) ? 1U : 0U;
        out.push_back(ldpc_test::syndrome_of(pcm, error));
    }
    return out;
}

using Ensemble = ldpc::SerialScheduleEnsemble<float>;
using Precision = ldpc::SerialEnsembleMessagePrecision;
using Axis = ldpc::SerialEnsembleAxis;
using Outputs = std::vector<std::vector<std::uint8_t>>;

Ensemble make_ensemble(const ldpc::PCM& pcm, ldpc::SerialEnsembleExecutionPolicy policy,
                       Precision precision = Precision::Float, Axis axis = Axis::HorizontalChecks) {
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 6;
    options.correction_limit = 1;
    options.message_precision = precision;
    if (precision == Precision::Float) options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    if (precision == Precision::Int16) {
        options.simd_mode = ldpc::SerialEnsembleSimdMode::Force;
        // Without a vector object a forced int16 store needs the scalar cap.
        if (!(axis == Axis::VerticalBits ? ldpc::ensemble_simd::vertical_cross_shot_i16_available()
                                         : ldpc::ensemble_simd::horizontal_i16_available())) {
            options.backend_forced = true;
            options.backend_cap = ldpc::runtime::CpuSimdBackend::Scalar;
        }
    }
    options.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Off;
    options.execution_policy = policy;
    const std::vector<float> probabilities(static_cast<std::size_t>(pcm.bit_count), 0.04f);
    return Ensemble(pcm, probabilities,
                    Ensemble::generate_members(pcm, 2, std::uint64_t{0x5EEDULL},
                                               std::vector<Axis>{axis}),
                    options);
}

// The member team's decodes at `threads` (the calling thread's OpenMP request).
Outputs ensemble_outputs(const ldpc::PCM& pcm, const std::vector<std::vector<std::uint8_t>>& shots, int threads,
                         ldpc::SerialEnsembleExecutionPolicy policy,
                         Precision precision = Precision::Float, Axis axis = Axis::HorizontalChecks) {
    omp_set_num_threads(threads);
    Ensemble decoder = make_ensemble(pcm, policy, precision, axis);
    Outputs out;
    for (const auto& s : shots) out.push_back(decoder.decode(s));
    return out;
}

// The LSD-0 solve with its team forced open (work gate 0) at `budget` workers.
Outputs lsd_outputs(const ldpc::PCM& pcm, const std::vector<std::vector<std::uint8_t>>& shots, int budget,
                    bool* opened = nullptr) {
    using Access = ldpc::lsd_detail::ClusterParallelAccess;
    ldpc::LsdDecoder<float> decoder(pcm);
    Access::open_team_gates(decoder);
    std::vector<float> llrs(static_cast<std::size_t>(pcm.bit_count));
    std::mt19937 rng(9U);
    std::uniform_real_distribution<float> u(0.5f, 4.0f);
    for (auto& v : llrs) v = u(rng);
    Outputs out;
    bool any = false;
    for (const auto& s : shots) {
        out.push_back(Access::solve(decoder, s, llrs, budget > 1 ? budget : Access::kAlone));
        any = any || Access::team_opened(decoder);
    }
    if (opened) *opened = any;
    return out;
}

// A fresh thread (an empty calling-thread team list) with a main-thread-sized stack: macOS gives a secondary thread
// 512 KiB, less than a decode's frames.
template <class F>
void on_fresh_thread(F&& body) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, std::size_t{64} << 20);
    pthread_t thread;
    auto* job = new std::function<void()>(std::forward<F>(body));
    pthread_create(&thread, &attr, [](void* arg) -> void* {
        auto* f = static_cast<std::function<void()>*>(arg);
        (*f)();
        delete f;
        return nullptr;
    }, job);
    pthread_join(thread, nullptr);
    pthread_attr_destroy(&attr);
}

// Record the actual width inside each solve. Two slots take two turns
// on the member region, then the owner solves one row alone.
void check_repair_region() {
    int granted = 0;
    ldpc::ensemble_detail::run_member_team(8, 8, [&](int worker, const auto& team) {
        if (worker == 0) granted = team.width;
    });
    struct Solver {
        std::vector<std::uint8_t> result{0};
        const auto& solve(ldpc::detail::SyndromeView, int, int) {
            result[0] = static_cast<std::uint8_t>(omp_get_num_threads());
            return result;
        }
        bool last_satisfied() const { return true; }
    } owner, clone;
    const std::array<Solver*, 1> extra{&clone};
    std::vector<int> widths;
    ldpc::detail::solve_repair_rows(
        owner, {}, 5, [](std::size_t) { return 0; }, 1, [](std::size_t) {},
        [&](std::size_t, const auto& result, bool) { widths.push_back(result[0]); },
        {extra, granted});
    expect(widths.size() == 5 && widths.back() == 1, "a lone repair row must run on the owner");
    if (granted >= 4 && !omp_get_dynamic()) {
        expect(widths == std::vector<int>{granted, granted, granted, granted, 1},
               "a repair turn dropped workers from the OpenMP member team");
    }
}

std::size_t teams_on_this_thread() {
    std::size_t live = 0;
    for (const auto& team : ldpc::detail::calling_thread_teams())
        if (team->usable() && team->width() >= 2) ++live;
    return live;
}

}  // namespace

int main(int argc, char** argv) {
    alarm(240);  // a missed decline hangs: SIGALRM ends the probe with a failure
    const bool bound = argc > 1 && std::string(argv[1]) == "--bound";
    const bool active = argc > 1 && std::string(argv[1]) == "--active";
    const bool placeless = bound && omp_get_proc_bind() != omp_proc_bind_false && omp_get_num_places() == 0;
    const ldpc::PCM pcm = test_pcm();
    const auto shots = syndromes(pcm, 40, 0.05);
    const auto team = ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency;
    const auto cohort = ldpc::SerialEnsembleExecutionPolicy::AsyncMemberCohort;
    // The references: one thread, no team.
    Outputs ensemble_ref, lsd_ref;
    on_fresh_thread([&] { ensemble_ref = ensemble_outputs(pcm, shots, 1, team); lsd_ref = lsd_outputs(pcm, shots, 1); });

    const auto check_integer_teams = [&](std::size_t expected) {
        for (const auto precision : {Precision::Int16, Precision::Int8}) {
            for (const auto axis : {Axis::HorizontalChecks, Axis::VerticalBits}) {
                on_fresh_thread([&] {
                    const auto reference = ensemble_outputs(pcm, shots, 1, team, precision, axis);
                    const auto rows = ensemble_outputs(pcm, shots, 2, team, precision, axis);
                    const std::string route = std::string(precision == Precision::Int16 ? "i16" : "i8") +
                                              (axis == Axis::HorizontalChecks ? " horizontal" : " vertical");
                    expect(rows == reference, route + " team changed the decoded bytes");
                    expect(teams_on_this_thread() == expected, route + " chose the wrong worker team");
                    const auto* before = teams_on_this_thread() ? ldpc::detail::calling_thread_teams().front().get() : nullptr;
                    expect(lsd_outputs(pcm, shots, 2) == lsd_ref, route + " LSD-0 changed the decoded bytes");
                    expect(teams_on_this_thread() == expected &&
                               (!expected || ldpc::detail::calling_thread_teams().front().get() == before),
                           route + " LSD-0 and BP used different worker teams");
                });
            }
        }
    };

    if ((bound && !placeless) || active) {
        if (bound && (omp_get_proc_bind() == omp_proc_bind_false || omp_get_num_places() < 2)) {
            std::puts("batch one persistent team: SKIP (no OpenMP binding with two places)");
            return 77;
        }
        if (active && (!ldpc::detail::openmp_active_wait_requested() || ldpc::detail::one_worker_a_core(2) < 2)) {
            std::puts("batch one persistent team: SKIP (OMP_WAIT_POLICY is not active, or one physical core)");
            return 77;
        }
        std::size_t teams = 0;
        bool opened = false;
        Outputs e, l;
        on_fresh_thread([&] { e = ensemble_outputs(pcm, shots, 2, team); l = lsd_outputs(pcm, shots, 2, &opened); teams = teams_on_this_thread(); });
        check_integer_teams(0);
        on_fresh_thread(check_repair_region);
        const std::string mode = bound ? "bound" : "active";
        expect(teams == 0, mode + ": a persistent team formed");
        expect(opened, mode + ": the forced LSD-0 team did not open");
        expect(e == ensemble_ref && l == lsd_ref, mode + ": the region decoded other bytes");
        return finish();
    }

    const bool admitted = !ldpc::detail::openmp_binds_threads() && !omp_get_dynamic() &&
                          omp_get_thread_limit() >= 2 && !ldpc::detail::openmp_active_wait_requested();
    if (admitted && ldpc::detail::one_worker_a_core(2) < 2) {
        std::puts("batch one persistent team: SKIP (one physical core cannot form a team)");
        return 77;
    }
    const std::size_t expected = admitted ? 1 : 0;
    std::printf("batch one persistent team: the environment %s the persistent team\n", admitted ? "admits" : "declines");
    check_integer_teams(expected);
    // persistent: the member team takes the persistent team, and the LSD-0 team the same one.
    {
        std::size_t teams = 0, teams_after_lsd = 0;
        bool opened = false;
        Outputs e, l;
        on_fresh_thread([&] {
            e = ensemble_outputs(pcm, shots, 2, team);
            teams = teams_on_this_thread();
            l = lsd_outputs(pcm, shots, 2, &opened);
            teams_after_lsd = teams_on_this_thread();
        });
        expect(teams == expected, "persistent: the member team left " + std::to_string(teams) + " persistent teams, expected " +
                                      std::to_string(expected));
        expect(teams_after_lsd == expected, "persistent: the LSD-0 team did not reuse the member team's team");
        expect(opened, "persistent: the forced LSD-0 team did not open");
        expect(e == ensemble_ref, "persistent: the member team decoded other bytes than one thread");
        expect(l == lsd_ref, "persistent: the LSD-0 team decoded other bytes than the serial solve");
    }
    // nested: inside an OpenMP region the cohort and the LSD solve form no persistent team.
    {
        Outputs e_ref;
        on_fresh_thread([&] { e_ref = ensemble_outputs(pcm, shots, 1, cohort); });
        std::vector<std::size_t> teams(2, 0);
        std::vector<Outputs> e(2), l(2);
        omp_set_num_threads(2);
#pragma omp parallel num_threads(2)
        {
            const int t = omp_get_thread_num();
            if (t < 2) {
                Ensemble decoder = make_ensemble(pcm, cohort);
                for (const auto& s : shots) e[static_cast<std::size_t>(t)].push_back(decoder.decode(s));
                l[static_cast<std::size_t>(t)] = lsd_outputs(pcm, shots, 2);
                teams[static_cast<std::size_t>(t)] = teams_on_this_thread();
            }
        }
        for (int t = 0; t < 2; ++t) {
            expect(teams[static_cast<std::size_t>(t)] == 0, "nested: a persistent team formed inside an OpenMP region");
            expect(e[static_cast<std::size_t>(t)] == e_ref && l[static_cast<std::size_t>(t)] == lsd_ref,
                   "nested: the one-worker decode gave other bytes");
        }
    }
    // dynamic: under OMP_DYNAMIC the region runs the team.
    {
        std::size_t teams = 0;
        Outputs e, l;
        on_fresh_thread([&] {
            omp_set_dynamic(1);
            e = ensemble_outputs(pcm, shots, 2, team);
            l = lsd_outputs(pcm, shots, 2);
            teams = teams_on_this_thread();
            omp_set_dynamic(0);
        });
        expect(teams == 0, "dynamic: a persistent team formed under OMP_DYNAMIC");
        expect(e == ensemble_ref && l == lsd_ref, "dynamic: the region decoded other bytes");
    }
    // fork: the parent's team does not exist in the child, which forms its own and decodes the same bytes.
    {
        omp_set_num_threads(2);
        Ensemble decoder = make_ensemble(pcm, team);
        for (const auto& s : shots) (void)decoder.decode(s);  // the parent's team forms on this thread
        const std::size_t parent_teams = teams_on_this_thread();
        expect(parent_teams == expected, "fork: the parent left " + std::to_string(parent_teams) + " persistent teams");
        std::fflush(stdout);
        const pid_t child = fork();
        if (child == 0) {
            alarm(60);
            Outputs e;
            for (const auto& s : shots) e.push_back(decoder.decode(s));
            const bool same = e == ensemble_ref && lsd_outputs(pcm, shots, 2) == lsd_ref;
            _exit(same && teams_on_this_thread() == expected ? 0 : 3);
        }
        int status = 0;
        expect(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
               "fork: the child did not decode the parent's bytes on a team of its own (status " +
                   std::to_string(status) + ")");
    }
    return finish();
}
#endif
