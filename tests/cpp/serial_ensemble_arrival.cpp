// serial_ensemble_arrival.cpp: member_cutoff='arrival', which ends a shot at the K-th member that has a proof.
//
// Reference: each member decoded alone gives the round of its proof. Where the members run in turn, the first K by round
// and then by number are admitted, and the K-th round is the shot's; a batch on a vector kernel gives the same rows. A
// team that races admits K members that also prove alone, whichever came first. With K equal to the number of members,
// and for a shot without a proof, the answer is that of 'complete_round'.
//
// CMakeLists.txt also runs this program with OMP_THREAD_LIMIT=1, where the team has one thread and runs in turn.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace ldpc;
using ldpc_test::at, ldpc_test::expect;
using Ensemble = SerialScheduleEnsemble<float>;
using Policy = SerialEnsembleExecutionPolicy;
using Members = std::vector<SerialEnsembleMember>;
using Rows = std::vector<std::vector<std::uint8_t>>;
using Words = std::array<std::uint64_t, 2>;

namespace {

constexpr int kIterations = 10;
const PCM kPcm = ldpc_test::weight_three_pcm(48, 96, 20261102U);

ldpc_test::Tally tally;

SerialEnsembleOptions<float> options(int limit, bool arrival, int iterations = kIterations) {
    SerialEnsembleOptions<float> result;
    result.bp.max_iterations = iterations;
    result.correction_limit = limit;
    result.simd_mode = SerialEnsembleSimdMode::Off;
    result.arrival_cutoff = arrival;
    result.collect_statistics = true;
    return result;
}

Ensemble ensemble(const Members& members, const SerialEnsembleOptions<float>& options) {
    return Ensemble(kPcm, std::vector<float>(96, 0.05F), members, options);
}

Rows syndromes(std::size_t count, double p) {
    Rows rows = ldpc_test::make_syndromes(kPcm, count, p, 9U);
    std::erase_if(rows, [](const auto& row) { return std::count(row.begin(), row.end(), 0) == std::ssize(row); });
    return rows;
}

struct Batch {
    Rows rows;
    std::vector<int> iterations, selected;
    std::vector<std::uint8_t> converged;
    bool operator==(const Batch&) const = default;
};

Batch batch(Ensemble& decoder, const Rows& shots, int threads) {
    Batch out;
    decoder.batch_decode(shots, out.rows, &out.iterations, &out.converged, &out.selected, threads);
    return out;
}

// The members that have a proof when they decode alone, as (round, number), the first at the front.
std::vector<std::pair<int, int>> proofs(const Members& members, const std::vector<std::uint8_t>& syndrome) {
    std::vector<std::pair<int, int>> found;
    for (std::size_t member = 0; member < members.size(); ++member) {
        Ensemble alone = ensemble({members[member]}, options(1, false));
        alone.decode(syndrome);
        if (alone.last_converged()) found.emplace_back(alone.last_iters(), static_cast<int>(member));
    }
    std::sort(found.begin(), found.end());
    return found;
}

void check_in_turn(int count, int limit) {
    const Members members = Ensemble::generate_members(kPcm, count, 11);
    Ensemble arrival = ensemble(members, options(limit, true)), complete = ensemble(members, options(limit, false));
    const std::string where = std::to_string(count) + " members in turn: ";
    for (const auto& syndrome : syndromes(96, 0.04)) {
        const auto found = proofs(members, syndrome);
        const bool full = std::ssize(found) >= limit;
        Words admitted{};
        for (std::size_t i = 0; i < found.size() && i < static_cast<std::size_t>(limit); ++i) {
            at(admitted, found[i].second / 64) |= std::uint64_t{1} << found[i].second % 64;
        }
        arrival.decode(syndrome);
        complete.decode(syndrome);
        expect(arrival.last_converged_member_mask_words() == admitted && arrival.last_converged() == !found.empty(),
               where + "the first by round and number");
        expect(arrival.last_iters() == (full ? at(found, limit - 1).first : kIterations), where + "the K-th round");
        expect(complete.last_iters() == arrival.last_iters(), where + "the round of the complete rule");
        if (complete.last_candidate_count() > limit && complete.last_converged_member_mask_words()[count > 64] != 0) {
            tally(where + "a round with more proofs than K");
        }
    }
    expect(tally.of(where + "a round with more proofs than K") > 0, where + "no round had more proofs than K");
}

void check_without_proof() {
    const Members members = Ensemble::generate_members(kPcm, 8, 11);
    Ensemble arrival = ensemble(members, options(2, true, 1)), complete = ensemble(members, options(2, false, 1));
    for (const auto& syndrome : syndromes(64, 0.12)) {
        const std::vector<std::uint8_t> row = arrival.decode(syndrome), other = complete.decode(syndrome);
        if (complete.last_converged()) continue;
        tally("shot without a proof");
        expect(!arrival.last_converged() && row == other && arrival.last_iters() == complete.last_iters() &&
                   arrival.last_aggregate_llrs() == complete.last_aggregate_llrs(),
               "a shot without a proof");
    }
}

void check_batches() {
    const bool vector =
        ensemble_simd::horizontal_selected_backend_kind() != ensemble_simd::HorizontalBackendKind::Scalar;
    const Members members = Ensemble::generate_members(kPcm, 8, 11);
    for (const std::size_t shots : {64U, 37U}) {
        const Rows rows = syndromes(shots, 0.04);
        Ensemble scalar = ensemble(members, options(2, true));
        const Batch expected = batch(scalar, rows, 1);
        for (const bool avx2 : {false, true}) {
            if (!vector || (avx2 && !ensemble_simd::serial_ensemble_avx2_objects_compiled())) continue;
            auto forced = options(2, true);
            forced.simd_mode = SerialEnsembleSimdMode::Force;
            forced.backend_forced = avx2;
            forced.backend_cap = runtime::CpuSimdBackend::Avx2;
            Ensemble lanes = ensemble(members, forced);
            for (const int threads : {1, 4}) {
                expect(batch(lanes, rows, threads) == expected && lanes.counters().executed_chunks > 0,
                       "a batch on a vector kernel, " + std::to_string(threads) + " threads");
            }
        }
    }
    const Members four = Ensemble::generate_members(kPcm, 4, 11);
    const Rows rows = syndromes(96, 0.04);
    for (const Policy policy : {Policy::ShotParallel, Policy::PathParallelLatency, Policy::AsyncMemberCohort}) {
        for (const auto simd : {SerialEnsembleSimdMode::Off, SerialEnsembleSimdMode::Force}) {
            if (simd == SerialEnsembleSimdMode::Force && !vector) continue;
            auto first = options(4, true), all = options(4, false);
            first.execution_policy = all.execution_policy = policy;
            first.simd_mode = all.simd_mode = simd;
            Ensemble arrival = ensemble(four, first), complete = ensemble(four, all);
            const bool team = policy == Policy::PathParallelLatency;
            for (std::size_t shot = 0; shot < (team ? rows.size() : 1); ++shot) {
                const Rows part = team ? Rows{rows[shot]} : rows;
                expect(batch(arrival, part, team ? 8 : 4) == batch(complete, part, team ? 8 : 4), "K = M");
            }
            expect(!team || arrival.counters().selected_execution_policy == policy, "the team of the members ran");
        }
    }
}

// Eight members, all by checks or every other one by bits.
void check_team(bool mixed) {
    constexpr int kLimit = 2;
    std::vector<SerialEnsembleAxis> axes(8, SerialEnsembleAxis::HorizontalChecks);
    for (std::size_t i = 0; mixed && i < 8; i += 2) axes[i] = SerialEnsembleAxis::VerticalBits;
    const Members members = Ensemble::generate_members(kPcm, 8, 11, axes);
    auto racing = options(kLimit, true);
    racing.execution_policy = Policy::PathParallelLatency;
    Ensemble team = ensemble(members, racing), in_turn = ensemble(members, options(kLimit, true));
    for (const auto& syndrome : syndromes(96, 0.04)) {
        const auto found = proofs(members, syndrome);
        const std::vector<std::uint8_t> expected = in_turn.decode(syndrome);
        for (const int threads : {2, 8, 8}) {
            const Batch got = batch(team, {syndrome}, threads);
            const std::uint64_t mask = team.last_converged_member_mask();
            if (team.counters().effective_workers <= 1 || std::ssize(found) < kLimit) {
                expect(got.rows[0] == expected && mask == in_turn.last_converged_member_mask() &&
                           team.last_iters() == in_turn.last_iters() && got.converged[0] == !found.empty(),
                       "a team without a race gives the answer in turn");
                continue;
            }
            tally("shot of a team that races");
            int admitted = 0, last = 0;
            for (const auto& [round, member] : found) {
                if ((mask >> member & 1U) == 0) continue;
                ++admitted;
                last = std::max(last, round);
            }
            expect(admitted == kLimit && team.last_candidate_count() == kLimit && team.last_iters() == last,
                   "a race admits K members that prove alone, and the later round is the shot's");
            expect((mask >> at(got.selected, 0) & 1U) == 1U && ldpc_test::syndrome_of(kPcm, got.rows[0]) == syndrome,
                   "the row of a race is an admitted member's");
        }
    }
}

}  // namespace

int main() {
    check_in_turn(8, 2);
    check_in_turn(80, 3);
    check_without_proof();
    check_batches();
    check_team(false);
    check_team(true);
    tally.print();
    tally.expect_met({"shot without a proof"});
    return ldpc_test::finish();
}
