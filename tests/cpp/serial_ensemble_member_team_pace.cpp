// serial_ensemble_member_team_pace.cpp: one shot decoded by a team of its members (PathParallelLatency).
//
//   Without the arrival cutoff every width of the team publishes the record of a team of one, the counts of the work
// included.
//   With it at most K members are candidates, the published one is among them, and its correction solves the syndrome.
// At K = M, and on a shot that no member can prove, the published answer is the one without the cutoff.
//   detail::MemberPace orders the rounds: member 1 reads in round i the plain word that member 0 wrote in round i - 1,
// which a thread sanitizer watches too.
//
// Exit 77 without OpenMP.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/parity_support.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/bp/cpu/simd/bp_simd_engine.hpp"
#include "ldpc/ldpc.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#ifndef _OPENMP
int main() { return 77; }
#else
#include <omp.h>

using ldpc_test::expect;

namespace {

using namespace ldpc;
using Axis = SerialEnsembleAxis;
using Backend = SerialEnsembleBackend;
using NodeLane = SerialEnsembleNodeLaneMode;
using Precision = SerialEnsembleMessagePrecision;
using Bytes = std::vector<std::uint8_t>;
using Ensemble = SerialScheduleEnsemble<float>;

constexpr int kMembers = 4;

// Rows of four bits, two rows for each bit: no error has a syndrome of odd weight. Its few wide layers suit the node lane.
PCM regular_pcm() {
    constexpr int kChecks = 384;
    std::vector<std::vector<int>> rows(kChecks);
    for (int bit = 0; bit < 2 * kChecks; ++bit) {
        const int row = bit % kChecks, step = bit < kChecks ? 1 : 16;
        rows[static_cast<std::size_t>(row)].push_back(bit);
        rows[static_cast<std::size_t>((row + step) % kChecks)].push_back(bit);
    }
    for (std::vector<int>& row : rows) std::sort(row.begin(), row.end());
    return ldpc_test::pcm_from_rows(2 * kChecks, rows);
}

struct Cell {
    std::string name;
    Precision precision;
    std::vector<Axis> axes;
    NodeLane node_lane;
};

std::unique_ptr<Ensemble> make(const Cell& cell, const PCM& pcm, int correction_limit, bool arrival) {
    SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 8;
    options.bp.min_sum_normalization = 0.75F;
    options.correction_limit = correction_limit;
    options.collect_statistics = true;
    options.message_precision = cell.precision;
    options.execution_policy = SerialEnsembleExecutionPolicy::PathParallelLatency;
    options.node_lane_mode = cell.node_lane;
    options.arrival_cutoff = arrival;
    if (cell.precision == Precision::Int16) options.simd_mode = SerialEnsembleSimdMode::Force;
    const bool layered = cell.node_lane == NodeLane::Auto;
    auto members = layered ? Ensemble::generate_layered_members(pcm, kMembers, 7, cell.axes.front())
                           : Ensemble::generate_members(pcm, kMembers, 7, cell.axes);
    auto decoder = std::make_unique<Ensemble>(
        pcm, std::vector<float>(static_cast<std::size_t>(pcm.bit_count), 0.03F), std::move(members), options);
    // The node lane takes a layered cohort under a named instruction set, here the process's own.
    if (layered) decoder->set_backend_request(bpsimd::active_simd_backend());
    return decoder;
}

struct Answer {
    Bytes correction;
    int iterations, selected;
    bool converged;
    std::uint64_t candidates;
    bool operator==(const Answer&) const = default;
};
using Work = std::tuple<std::uint64_t, std::uint64_t>;

std::pair<Answer, Work> decode(Ensemble& decoder, const Bytes& syndrome, int threads) {
    std::vector<Bytes> out;
    decoder.batch_decode({syndrome}, out, nullptr, nullptr, nullptr, threads);
    const auto& counters = decoder.counters();
    return {{out.front(), decoder.last_iters(), decoder.last_selected_member(), decoder.last_converged(),
             decoder.last_converged_member_mask()},
            {counters.total_member_rounds, counters.post_cutoff_member_rounds}};
}

// Whether the last call ran the cell's member team, on the node lane where the cell asks for it.
bool team_ran(const Cell& cell, const Ensemble& decoder) {
    const auto& counters = decoder.counters();
    const Backend backend = counters.selected_backend;
    return counters.selected_execution_policy == SerialEnsembleExecutionPolicy::PathParallelLatency &&
           (cell.node_lane != NodeLane::Auto || backend == Backend::Avx512NodeLane ||
            backend == Backend::Avx2NodeLane || backend == Backend::NeonNodeLane);
}

void check(const Cell& cell, const PCM& pcm, const std::vector<Bytes>& shots, const std::vector<Bytes>& unprovable) {
    const auto alone = make(cell, pcm, 2, false);
    std::vector<std::pair<Answer, Work>> records;
    for (const Bytes& shot : shots) records.push_back(decode(*alone, shot, 1));
    if (!team_ran(cell, *alone)) {
        std::cout << "SKIP " << cell.name << ": this host does not run its member team\n";
        return;
    }
    for (const int threads : {2, 4}) {
        const auto team = make(cell, pcm, 2, false);
        bool same = true;
        for (std::size_t shot = 0; shot < shots.size(); ++shot) {
            same = decode(*team, shots[shot], threads) == records[shot] && same;
        }
        const std::string where = cell.name + ", " + std::to_string(threads) + " threads";
        expect(same, where + ": the record of a team of one");
        const int granted = team->counters().effective_workers;
        expect(team_ran(cell, *team) && granted >= 1 && granted <= std::min(threads, omp_get_thread_limit()),
               where + ": the team that ran, " + std::to_string(granted) + " workers");
    }

    int proven = 0;
    for (const int limit : {1, 2}) {
        for (const int threads : {2, 4}) {
            const auto team = make(cell, pcm, limit, true);
            const std::string where = cell.name + ", arrival, limit " + std::to_string(limit);
            for (std::size_t call = 0; call < 3 * shots.size(); ++call) {
                const Bytes& shot = shots[call % shots.size()];
                const Answer answer = decode(*team, shot, threads).first;
                if (!answer.converged) continue;
                ++proven;
                expect(std::popcount(answer.candidates) <= limit, where + ": at most K candidates");
                expect(answer.selected >= 0 && (answer.candidates >> answer.selected & 1U) != 0,
                       where + ": the published member is a candidate");
                expect(ldpc_test::syndrome_of(pcm, answer.correction) == shot, where + ": the syndrome is solved");
            }
            expect(team_ran(cell, *team), where + ": the member team ran");
        }
    }
    expect(proven > 0, cell.name + ", arrival: some shots are proven");

    const auto same_answers = [&](int limit, const std::vector<Bytes>& syndromes, bool can_prove) {
        const auto race = make(cell, pcm, limit, true), paced = make(cell, pcm, limit, false);
        bool same = true;
        for (const Bytes& syndrome : syndromes) {
            const Answer answer = decode(*race, syndrome, 2).first;
            same = answer == decode(*paced, syndrome, 1).first && (can_prove || !answer.converged) && same;
        }
        return same;
    };
    expect(same_answers(kMembers, shots, true), cell.name + ", arrival at K = M: the answer without the cutoff");
    expect(same_answers(1, unprovable, false), cell.name + ", arrival without a proof: the answer without the cutoff");
}

// Two members, K = 1 and no proof: a shot with K = M is not paced.
void check_order() {
    constexpr int kRounds = 64;
    detail::MemberPace<2> pace(2, 1, false);
    std::vector<int> value(kRounds, 0);
    int errors = 0;
#pragma omp parallel num_threads(2) shared(pace, value) reduction(+ : errors)
    {
        const int mine[1] = {omp_get_thread_num()};
        pace.run_members(mine, omp_get_num_threads() == 2 ? 1 : 0, kRounds, [&](int member, int round) {
            const auto slot = static_cast<std::size_t>(round);
            if (member == 0) {
                value[slot] = round + 1;
            } else if (round > 0 && value[slot - 1] != round) {
                ++errors;
            }
            return false;
        });
    }
    expect(errors == 0, "member 1 reads what member 0 wrote a round before");
}

}  // namespace

int main() {
    check_order();
    const PCM pcm = regular_pcm();
    const std::vector<Bytes> shots = ldpc_test::make_syndromes(pcm, 400, 0.03, 5U);
    std::vector<Bytes> unprovable(16, Bytes(static_cast<std::size_t>(pcm.check_count), 0));
    for (std::size_t shot = 0; shot < unprovable.size(); ++shot) unprovable[shot][23 * shot] = 1;
    for (const Cell& cell : {Cell{"float, both axes", Precision::Float,
                                  {Axis::HorizontalChecks, Axis::HorizontalChecks, Axis::VerticalBits, Axis::VerticalBits},
                                  NodeLane::Off},
                             Cell{"float node lane", Precision::Float, {Axis::HorizontalChecks}, NodeLane::Auto},
                             Cell{"int16 node lane", Precision::Int16, {Axis::HorizontalChecks}, NodeLane::Auto},
                             Cell{"int16 horizontal", Precision::Int16, {Axis::HorizontalChecks}, NodeLane::Off},
                             Cell{"int16 vertical", Precision::Int16, {Axis::VerticalBits}, NodeLane::Off},
                             Cell{"int8 horizontal", Precision::Int8, {Axis::HorizontalChecks}, NodeLane::Off}}) {
        try {
            check(cell, pcm, shots, unprovable);
        } catch (const std::exception& error) {
            expect(ldpc_test::is_unavailable_isa_refusal(error.what()), cell.name + ": " + error.what());
        }
    }
    return ldpc_test::finish();
}
#endif
