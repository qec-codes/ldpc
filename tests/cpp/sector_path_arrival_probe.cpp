// The arrival cutoff of the sector paths: with SectorOptions::arrival_cutoff a shot ends at the K-th path that converges
// (correction_limit = K) in place of the round in which the K-th does.
//
// One worker after another takes the paths in order, so its answer follows from every path's own run. A path team takes
// them as they arrive: its answer is the best of the paths it admitted, and each of those is a path that converges by
// itself. Best is the lowest tier, then the least cost, then the smallest row, then the earliest path.
//
// Exit 77 where the process has one physical core, which forms no team; what needs none has passed then.
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using Bytes = std::vector<std::uint8_t>;

// What the last call left of each path.
struct Path {
    bool valid, admitted, converged;
    int tier;
    double cost;
    Bytes row;
    auto rank() const { return std::tie(tier, cost, row); }
};

namespace ldpc::sector_detail {
struct HardReweightAccess {
    template <typename T>
    static std::vector<Path> paths(const SectorDecoder<T>& d) {
        std::vector<Path> out;
        for (const auto& record : d.path_records_) {
            out.push_back({record.valid != 0, record.admitted != 0, record.conv != std::numeric_limits<int>::max(), record.tier, record.cost,
                           record.valid ? ldpc_test::row_of(record.support.parents(), d.model().parent_count()) : Bytes(static_cast<std::size_t>(d.model().parent_count()))});
        }
        return out;
    }
    template <typename T>
    static const Bytes& logicals(const SectorDecoder<T>& d) { return d.last_logicals_; }
    // The correction that the last call for logical rows chose, as a list and as a row, in the parents of the model or of its
    // input.
    template <typename T>
    static ParentList list(SectorDecoder<T>& d) { return d.single_workspace(0).best_support[0].parents(); }
    template <typename T>
    static Bytes chosen(SectorDecoder<T>& d) { return ldpc_test::row_of(list(d), d.model().parent_count()); }
    template <typename T>
    static Bytes physical(SectorDecoder<T>& d) {
        Bytes out(static_cast<std::size_t>(d.model().input_parent_count()));
        d.publish_row(list(d), out.data(), false);
        return out;
    }
};
}  // namespace ldpc::sector_detail

namespace {

using namespace ldpc;
using namespace ldpc_test;
using Access = sector_detail::HardReweightAccess;

// Of the first `count` paths that `take` accepts, the best; -1 where there is none.
template <typename Take>
int best_of(const std::vector<Path>& paths, Take&& take) {
    int best = -1;
    for (int path = 0; path < static_cast<int>(paths.size()); ++path)
        if (at(paths, path).valid && take(at(paths, path)) && (best < 0 || at(paths, path).rank() < at(paths, best).rank())) best = path;
    return best;
}
// The answer of a team: a path it admitted, or one that never converged and has a repair.
int best_admitted(const std::vector<Path>& paths) {
    return best_of(paths, [](const Path& path) { return path.admitted || !path.converged; });
}
// The answer in path order, from paths that all ran to their own end: the paths up to the K-th that converges.
int best_in_order(const std::vector<Path>& paths, int limit) {
    int converged = 0;
    return best_of(paths, [&](const Path& path) { return converged < limit && (converged += path.converged, true); });
}
bool any_converged(const std::vector<Path>& paths) {
    return std::any_of(paths.begin(), paths.end(), [](const Path& path) { return path.converged; });
}

enum class Repair { On, Off };
// With `mixed` every other path hands hard decisions on.
template <typename T>
SectorOptions<T> options_for(int paths, int limit, bool arrival, bool mixed, Repair repair = Repair::On) {
    SectorOptions<T> o;
    o.passes = 4;
    o.iterations_per_pass = {1, 3, 2, 3};
    o.paths = paths;
    o.stop_at_first_valid = true;
    o.stop_at_first_valid_path = false;
    o.correction_limit = limit;
    o.arrival_cutoff = arrival;
    o.min_sum_normalization = static_cast<T>(0.875);
    if (repair == Repair::Off) o.repair = SectorRepair::None;
    for (int path = 0; mixed && path < paths; ++path)
        o.path_exchanges.push_back({path % 2 ? SectorPriorPolicy::HardReweight : SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75});
    if (mixed) o.warm = false;
    return o;
}

struct Shot {
    Bytes row;
    SectorRoute route;
    bool valid;
    double cost;
    int path;
    bool operator==(const Shot&) const = default;
};
template <typename T>
Shot decode(SectorDecoder<T>& d, const Bytes& syndrome, int threads) {
    Bytes row = d.decode(detail::SyndromeView(syndrome.data(), syndrome.size()), threads);
    const auto& r = d.last_result();
    return {std::move(row), r.route, r.valid, r.cost, r.path};
}

using Model = std::shared_ptr<const SectorModel>;

// Without a limit the flag changes nothing. With two passes, and so one round to stop at, every limit gives the answer of
// all paths, and the first arrival is the first path with a proof.
void one_checkpoint() {
    std::mt19937_64 rng(11101);
    const auto in = random_model(rng, 14, 36);
    const Model model = std::make_shared<const SectorModel>(in);
    const auto shots = samples(in, rng, 40, 2.5);
    SectorDecoder<float> flagged(model, options_for<float>(4, 0, true, false)), plain(model, options_for<float>(4, 0, false, false));
    expect(batch(flagged, shots, 1) == batch(plain, shots, 1), "arrival_cutoff without a limit changes a batch");
    for (const auto& shot : shots) expect(decode(flagged, shot, 4) == decode(plain, shot, 4), "arrival_cutoff without a limit changes a shot");
    const auto rows = [&](int limit, bool arrival, bool first) {
        auto o = options_for<float>(4, limit, arrival, false, Repair::Off);
        o.passes = 2;
        o.iterations_per_pass = {3, 3};
        o.stop_at_first_valid = false;
        o.stop_at_first_valid_path = first;
        SectorDecoder<float> decoder(model, o);
        return batch(decoder, shots, 1);
    };
    expect(rows(1, false, false) == rows(0, false, false) && rows(4, false, false) == rows(0, false, false), "two passes: a limit changes a row");
    expect(rows(1, true, false) == rows(0, false, true), "two passes: the first arrival is not the first path with a proof");
}

struct Seen {
    int proved = 0, unproved = 0, cut = 0, changed = 0, seeded = 0, ties = 0, empty = 0, head = 0, beyond = 0;
    std::uint64_t passes_of_all = 0, passes_at[4] = {};
};

// Six models with four paths each, under every limit, with and without the cutoff.
template <typename T>
void limits(bool mixed, Seen& seen) {
    std::mt19937_64 rng(mixed ? 11202 : 11201);
    constexpr int kPaths = 4;
    for (int trial = 0; trial < 6; ++trial) {
        const auto in = random_model(rng, 16 + 2 * trial, 44 + 6 * trial);
        const Model model = std::make_shared<const SectorModel>(in);
        const auto shots = samples(in, rng, 40, 2.5);
        const auto width = static_cast<std::size_t>(model->input_parent_count());
        const auto make = [&](int limit, bool arrival, Repair repair = Repair::On) { return SectorDecoder<T>(model, options_for<T>(kPaths, limit, arrival, mixed, repair)); };
        const auto make_first = [&](Repair repair) {
            auto o = options_for<T>(kPaths, 0, false, mixed, repair);
            o.stop_at_first_valid_path = true;
            return SectorDecoder<T>(model, o);
        };
        auto all = make(kPaths, false), all_race = make(kPaths, true);
        std::vector<Shot> whole;
        std::vector<std::vector<Path>> paths;
        std::vector<std::uint64_t> visits;
        for (const auto& shot : shots) {
            decode(all, shot, 1);
            seen.passes_of_all += all.counters().passes_run;
            whole.push_back(decode(all, shot, 4));
            paths.push_back(Access::paths(all));
            visits.push_back(all.counters().local_visits - 4U * all.counters().paths_rederived);
            expect(all.counters().arrival_shots == 0, "a call without the cutoff counts an arrival");
        }
        for (const int limit : {1, 2, 3}) {
            auto race = make(limit, true), round = make(limit, false);
            const Bytes rows = batch(race, shots, 1), complete = batch(round, shots, 1);
            const auto counters = race.counters();
            seen.changed += rows != complete;
            expect(batch(race, shots, 4) == rows && counters.arrival_shots == 0, "one worker a shot: the workers change a row, or count as a team");
            if (limit == 1) {
                auto first = make_first(Repair::On), first_plain = make_first(Repair::Off), plain = make(1, true, Repair::Off);
                batch(first, shots, 1);
                expect(counters.passes_run == first.counters().passes_run && counters.local_visits == first.counters().local_visits &&
                           counters.paths_started == first.counters().paths_started, "the first arrival works more than the first path with a proof");
                expect(batch(plain, shots, 1) == batch(first_plain, shots, 1), "the first arrival is not the first path with a proof");
            }
            for (std::size_t i = 0; i < shots.size(); ++i) {
                const auto& mine = paths[i];
                const bool some = any_converged(mine);
                const auto row_of = [&](const Bytes& all_rows) {
                    return Bytes(all_rows.begin() + static_cast<std::ptrdiff_t>(i * width), all_rows.begin() + static_cast<std::ptrdiff_t>((i + 1) * width));
                };
                // One worker: the answer in path order, or without a convergence that of the round.
                const Shot one = decode(race, shots[i], 1);
                expect(one.row == row_of(rows) && race.counters().arrival_shots == 0, "one worker decodes a shot in another way than a batch");
                const int wanted = best_in_order(mine, limit);
                if (some) expect(wanted < 0 || (one.valid && one.path == wanted), "one worker does not give the answer in path order");
                else expect(one.row == row_of(complete), "no path converges, and the row is not the round's");
                // The team's round is one worker's, and stops paths.
                const Shot by_one = decode(round, shots[i], 1);
                seen.passes_at[limit] += round.counters().passes_run;
                const Shot by_team = decode(round, shots[i], 4);
                expect(by_one == by_team, "a team's round is not one worker's");
                // The team's race. An unresolved shot may run its last path again, in four visits.
                const Shot raced = decode(race, shots[i], 4);
                const auto& c = race.counters();
                seen.cut += c.paths_cancelled > 0;
                expect(c.local_visits - 4U * c.paths_rederived <= visits[i], "a race makes more visits than all paths");
                expect(c.arrival_shots == (std::find(shots[i].begin(), shots[i].end(), 1) != shots[i].end() ? 1U : 0U), "the count of shots on the team");
                if (!some) {
                    ++seen.unproved;
                    expect(raced == by_team, "no path converges, and the race is not the round");
                    continue;
                }
                ++seen.proved;
                const auto own = Access::paths(race);
                int admitted = 0;
                for (int path = 0; path < kPaths; ++path) {
                    if (!at(own, path).admitted) continue;
                    ++admitted;
                    expect(at(own, path).valid && at(mine, path).valid && at(own, path).row == at(mine, path).row, "an admitted path has another correction than by itself");
                }
                expect(admitted <= limit, "more paths are admitted than the limit");
                expect(raced.valid && raced.path >= 0 && raced.path == best_admitted(own) && syndrome_of(in, raced.row) == shots[i], "a race does not publish the best admitted path");
                expect(raced.path >= 0 && Access::chosen(race) == at(mine, raced.path).row, "a race publishes another row than its path's");
            }
        }
        // With the limit at all paths the race is the round: without repairs always, with them where no path converges or
        // every path does.
        auto race_plain = make(kPaths, true, Repair::Off), round_plain = make(kPaths, false, Repair::Off);
        expect(batch(race_plain, shots, 1) == batch(round_plain, shots, 1), "all arrivals are not the round");
        for (std::size_t i = 0; i < shots.size(); ++i) {
            expect(decode(race_plain, shots[i], 4) == decode(round_plain, shots[i], 4), "all arrivals are not the round on a team");
            const auto converged = std::count_if(paths[i].begin(), paths[i].end(), [](const Path& path) { return path.converged; });
            if (converged == 0 || converged == kPaths) expect(decode(all_race, shots[i], 4) == whole[i], "all arrivals are not the round where every path ends alike");
        }
    }
}

// Eight paths with a limit of two, a thousand shots three times: whatever arrives first, the answer is the best admitted
// proof, and the logical row its projection. With negative LLRs the shot that equals the shift of the model starts from the
// zero correction as a further candidate.
int many_races(bool mixed, bool negative, Seen& seen) {
    std::mt19937_64 rng(mixed ? 11402 : 11401);
    auto in = factored_model(rng, 24, 70, {1, 1});
    for (std::size_t j = 0; negative && j < in.probabilities.size(); j += 9) in.probabilities[j] = 0.55 + in.probabilities[j] / 2.0;
    const Model model = std::make_shared<const SectorModel>(in);
    auto shots = samples(in, rng, 1000, 2.5);
    for (std::size_t i = 0; negative && i < shots.size(); i += 50) shots[i] = model->syndrome_shift();
    SectorDecoder<float> race(model, options_for<float>(8, 2, true, mixed));
    int raced = 0;
    for (int repeat = 0; repeat < 3; ++repeat) {
        for (const auto& shot : shots) {
            race.decode_logical(detail::SyndromeView(shot.data(), shot.size()), 8);
            const Bytes physical = Access::physical(race);
            Bytes flips(static_cast<std::size_t>(in.observable_count));
            for (int j = 0; j < static_cast<int>(physical.size()); ++j)
                for (int e = at(in.parent_obs_ptr, j); at(physical, j) && e < at(in.parent_obs_ptr, j + 1); ++e) at(flips, at(in.parent_obs_ind, e)) ^= 1U;
            expect(flips == Access::logicals(race), "the logical row is not the projection of the correction");
            const auto& r = race.last_result();
            const bool seeded = shot == model->syndrome_shift(), teamed = !seeded || model->any_negative_llr();
            expect(race.counters().arrival_shots == (teamed ? 1U : 0U), "the count of shots on the team");
            if (!teamed) {
                expect(r.route == SectorRoute::ZeroSyndrome, "the route of a zero syndrome");
                continue;
            }
            seen.seeded += seeded;
            const auto paths = Access::paths(race);
            const auto admitted = std::count_if(paths.begin(), paths.end(), [](const Path& path) { return path.admitted; });
            expect(admitted <= 2, "more paths are admitted than the limit");
            if (admitted == 0) continue;
            ++raced;
            expect(r.valid && syndrome_of(in, physical) == shot && (r.path == best_admitted(paths) || (seeded && r.path == -1 && r.route == SectorRoute::ZeroSyndrome)),
                   "a race does not publish the best admitted proof");
        }
    }
    return raced;
}

// Equal priors, so that corrections of one weight cost the same and the rows decide between them.
template <typename T>
void ties(Seen& seen) {
    std::mt19937_64 rng(11501);
    for (int trial = 0; trial < 8; ++trial) {
        auto in = random_model(rng, 12 + 2 * trial, 30 + 4 * trial);
        for (auto& p : in.probabilities) p = 0.1;
        const Model model = std::make_shared<const SectorModel>(in);
        SectorDecoder<T> decoder(model, options_for<T>(8, 0, false, false, Repair::Off));
        for (const auto& shot : samples(in, rng, 60, 2.5)) {
            const Shot one = decode(decoder, shot, 1), team = decode(decoder, shot, 8);
            expect(team == one, "a team chooses another of the paths than one worker");
            const auto paths = Access::paths(decoder);
            const int best = best_of(paths, [](const Path&) { return true; });
            if (best < 0) continue;
            expect(team.valid && team.path == best && team.row == at(paths, best).row, "the team does not publish the best path");
            for (int path = 0; path < best; ++path)
                seen.ties += at(paths, path).valid && at(paths, path).tier == at(paths, best).tier && at(paths, path).cost == at(paths, best).cost;
        }
    }
}

// The logical row comes from the winner's list: without a parent where the sector of the proof is quiet, within the head of
// the record, and past it.
void lengths_of_lists(Seen& seen) {
    std::mt19937_64 rng(11405);
    const auto in = factored_model(rng, 132, 420, std::vector<int>(65, 1));
    const Model model = std::make_shared<const SectorModel>(in);
    auto o = options_for<float>(4, 0, false, false);
    o.proof = SectorProof::LogicalSector;
    SectorDecoder<float> team(model, o), one(model, o);
    auto shots = samples(in, rng, 120, 2.5);
    for (std::size_t i = 0; i < shots.size(); ++i) {
        if (i % 3 == 0)
            for (std::size_t d = 0; d < shots[i].size(); ++d) shots[i][d] = static_cast<std::uint8_t>(d % 2 ? rng() & 1U : 0U);
        if (i % 3 == 1) {
            Bytes two(in.probabilities.size(), 0U);
            two[i] = two[2 * i] = 1U;
            shots[i] = syndrome_of(in, two);
        }
        const detail::SyndromeView view(shots[i].data(), shots[i].size());
        const Bytes want = one.decode_logical(view, 1);
        const auto &a = team.last_result(), &b = one.last_result();
        expect(team.decode_logical(view, 4) == want && a.route == b.route && a.path == b.path && a.cost == b.cost, "a team gives another logical row");
        const auto length = Access::list(team).size();
        ++(length == 0 ? seen.empty : length <= sector_detail::PathSupport::kHead ? seen.head : seen.beyond);
    }
}

}  // namespace

int main() {
    one_checkpoint();
    std::mt19937_64 rng(11001);
    const SectorDecoder<float> probe(std::make_shared<const SectorModel>(random_model(rng, 10, 24)), options_for<float>(4, 1, true, false));
    if (ldpc::detail::one_worker_a_core(probe.worker_cap()) < 2) {
        std::cout << "SKIP: one physical core cannot form a path team\n";
        return finish() == 0 ? 77 : 1;
    }
    Seen seen;
    limits<float>(false, seen);
    limits<float>(true, seen);
    limits<double>(false, seen);
    const int soft = many_races(false, false, seen), mixed = many_races(true, false, seen), negative = many_races(false, true, seen);  // hard paths take no negative LLR
    ties<float>(seen);
    lengths_of_lists(seen);
    expect_ran({{"a shot that a path proves", seen.proved}, {"a shot that no path proves", seen.unproved}, {"a path that is cut", seen.cut},
                {"a batch that the cutoff changes", seen.changed}, {"a race of soft paths", soft}, {"a race of mixed paths", mixed},
                {"a race with negative LLRs", negative}, {"a shot that starts from the zero correction", seen.seeded},
                {"a later path of equal cost that wins", seen.ties}, {"a winner without a parent", seen.empty},
                {"a winner within the head of its record", seen.head}, {"a winner past the head of its record", seen.beyond}});
    // Every path of a limit of four runs to its own end, whoever runs it, so one worker's counts show what a limit saves.
    expect(seen.passes_at[2] < seen.passes_of_all && seen.passes_at[3] < seen.passes_of_all, "a limit saves no pass");
    return finish();
}
