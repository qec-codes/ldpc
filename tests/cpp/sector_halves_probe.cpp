// sector_halves_probe.cpp
//
// SectorHalves<T> (sector_halves.hpp) against the two decoders it is made of, on random two-sector models with four
// observables, 0 and 2 on sector 0 and 1 and 3 on sector 1:
//   1. SectorPassPlan::observable_sectors names each observable's sector, and -1 for one that needs both;
//   2. at every path count and thread count a shot's row is the XOR of the rows two decoders of their own publish on
//      one thread, with each half's result record theirs; the counters hold one shot and the halves' summed paths;
//   3. a batch publishes those rows and, a shot, the later of the two routes, at every thread count, tiled and on the
//      small automatic batch that decodes shot by shot;
//   4. where the process has a core for every path, both halves' paths ran on one team of that many workers; with one
//      worker held out of the job (the team's hold seam), the only one of the second half included, the rows and the
//      records are the same;
//   5. a fault in the second half's path stage reaches the caller with its words, and the pair decodes alike after it;
//   6. the constructor refuses swapped halves, an observable in both halves and halves of two problems, and the decode
//      entries refuse a wrong width, a byte above 1 and overlapping blocks;
//   7. a resolved correction of a decoder and of the pair explains every detector and flips what the logical call predicts,
//      as an unresolved one of a decoder does (the lift joins no two solutions across a component without the boundary);
//      one shot, a batch and packed rows agree at every thread count.
// Float paths, int16 paths and the int16 recipe with round-minimum history, hard paths between soft ones.
#define LDPC_SECTOR_SPLIT_TESTING 1
#define LDPC_PERSISTENT_TEAM_TESTING 1
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/sector/sector_halves.hpp"
#include "ldpc/runtime/cpu_topology.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace ldpc;
using ldpc_test::factored_model, ldpc_test::sample, ldpc_test::expect_refusal, ldpc_test::refusal;
using ldpc_test::fail, ldpc_test::require, ldpc_test::finish;

namespace {
using Decoder = SectorDecoder<float>;
using Bytes = std::vector<std::uint8_t>;

detail::SyndromeView view(const Bytes& s) { return {s.data(), s.size()}; }

// The same parents with the observables of one sector.
SectorModelInput model_input(const SectorModelInput& in, int sector) {
    SectorModelInput half = in;
    half.parent_obs_ind.clear();
    half.parent_obs_ptr = {0};
    for (std::size_t j = 0; j + 1 < in.parent_obs_ptr.size(); ++j) {
        for (int k = in.parent_obs_ptr[j]; k < in.parent_obs_ptr[j + 1]; ++k)
            if ((in.parent_obs_ind[static_cast<std::size_t>(k)] & 1) == sector)
                half.parent_obs_ind.push_back(in.parent_obs_ind[static_cast<std::size_t>(k)]);
        half.parent_obs_ptr.push_back(static_cast<int>(half.parent_obs_ind.size()));
    }
    return half;
}
std::shared_ptr<const SectorModel> half_model(const SectorModelInput& in, int sector) {
    return std::make_shared<const SectorModel>(model_input(in, sector));
}

SectorOptions<float> recipe(int format, int paths) {
    SectorOptions<float> o;
    o.paths = paths;
    o.passes = 3;
    o.iterations_per_pass = {1, 2, 4};
    o.stop_at_first_valid = true;
    o.stop_at_first_valid_path = false;
    o.proof = SectorProof::LogicalSector;
    o.min_sum_normalization = 0.875F;
    o.path_exchanges.assign(static_cast<std::size_t>(paths), SectorPathExchange{});
    for (int p = 1; p < paths; p += 2)
        o.path_exchanges[static_cast<std::size_t>(p)].policy = SectorPriorPolicy::HardReweight;
    if (format > 0) o.message_precision = SerialEnsembleMessagePrecision::Int16;
    if (format > 1) {
        o.llr_history = LlrHistoryMode::RoundMinimum;
        o.lsd.lsd_refine = 8;
    }
    return o;
}

bool same(const Decoder::ShotResult& a, const Decoder::ShotResult& b) {
    return a.route == b.route && a.valid == b.valid && a.cost == b.cost && a.path == b.path && a.cycle == b.cycle;
}

// The threads one team gives the paths of both halves, 0 where they may run in turn. The OpenMP team of a spread binding,
// or of places that list SMT siblings, may be granted fewer than `width`. `hold`: only the team that the hold seam reaches.
int team_serves(int width, bool hold = false) {
#ifdef _OPENMP
    const bool bound = detail::openmp_binds_threads();
    const bool spread = (bound && omp_get_proc_bind() == omp_proc_bind_spread) || runtime::TeamCorePlacement::spreads(width);
    if ((!spread && bound) || (spread && hold) || omp_get_dynamic() ||
        (!spread && omp_get_thread_limit() < width) || runtime::hardware_worker_budget() < width ||
        runtime::physical_core_budget() < width)
        return 0;
    return std::min(width, omp_get_thread_limit());
#else
    (void)width;
    (void)hold;
    return 0;
#endif
}

bool proved(const Decoder& d) { return d.last_result().valid; }
bool proved(const SectorHalves<float>& pair) { return proved(pair.half(0)) && proved(pair.half(1)); }

// `flips`: what the logical calls of `owner` predict; `batch(rows, out, routes, threads, packed)`: its physical batch.
template <typename Owner, typename Batch>
long corrections(Owner& owner, Batch&& batch, const SectorModelInput& in, const std::vector<Bytes>& shots,
                 const std::vector<Bytes>& flips, const std::string& where) {
    const std::size_t n = shots.size(), parents = in.probabilities.size(), D = shots[0].size(), bytes = (parents + 7) / 8;
    Bytes flat, tight, rows, resolved;
    for (std::size_t i = 0; i < n; ++i) {
        const Bytes row = owner.decode(view(shots[i]), 1);
        resolved.push_back(proved(owner));
        Bytes flipped(flips[i].size(), 0U), eights((D + 7) / 8, 0U);
        for (std::size_t j = 0; j < parents; ++j)
            for (int k = in.parent_obs_ptr[j]; row[j] && k < in.parent_obs_ptr[j + 1]; ++k)
                flipped[static_cast<std::size_t>(in.parent_obs_ind[static_cast<std::size_t>(k)])] ^= 1U;
        require(flipped == flips[i] || (std::is_same_v<Owner, SectorHalves<float>> && !resolved[i]),
                "a correction has the flips of the logical call" + where);
        require(!resolved[i] || ldpc_test::syndrome_of(in, row) == shots[i], "a resolved correction explains every detector" + where);
        detail::pack_binary_row(shots[i].data(), eights.data(), D);
        flat.insert(flat.end(), shots[i].begin(), shots[i].end());
        tight.insert(tight.end(), eights.begin(), eights.end());
        rows.insert(rows.end(), row.begin(), row.end());
        for (const int threads : {2, 8})
            require(owner.decode(view(shots[i]), threads) == row && proved(owner) == (resolved[i] != 0), "one correction at any team" + where);
    }
    const auto unresolved = static_cast<std::uint8_t>(SectorRoute::Unresolved);
    for (const int threads : {1, 2, 8, 0})
        for (const std::size_t count : {n, std::size_t{3}, std::size_t{1}}) {
            Bytes out(count * parents, 9U), packed(count * bytes, 9U), want(count * bytes), routes(count, 9U), again(count, 9U);
            batch(detail::SyndromeRowsView{flat.data(), D, count, D}, detail::MutableRowsView{out.data(), parents, count, parents}, routes.data(), threads, false);
            batch(detail::SyndromeRowsView{tight.data(), (D + 7) / 8, count, D}, detail::MutableRowsView{packed.data(), bytes, count, parents}, again.data(), threads, true);
            for (std::size_t i = 0; i < count; ++i) {
                detail::pack_binary_row(rows.data() + i * parents, want.data() + i * bytes, parents);
                require((routes[i] != unresolved) == (resolved[i] != 0), "a batch resolves the shots that one-shot calls do" + where);
            }
            require(std::equal(out.begin(), out.end(), rows.begin()) && packed == want && routes == again, "a batch's corrections" + where);
        }
    return std::count(resolved.begin(), resolved.end(), std::uint8_t{1});
}

struct Totals {
    long corrected = 0;
    long shots = 0, unequal_routes = 0, unresolved = 0, joint = 0, repaired = 0, held = 0, faults = 0, stage_faults = 0;
};

void pair_against_stock(int format, int first, int second, std::uint64_t seed, Totals& totals) {
    std::mt19937_64 rng(seed);
    const SectorModelInput in = factored_model(rng, 28, 70, {1, 2, 1, 2});
    const std::shared_ptr<const SectorModel> model[2] = {half_model(in, 0), half_model(in, 1)};
    const int count[2] = {first, second}, total = first + second;
    std::shared_ptr<Decoder> half[2];
    std::unique_ptr<Decoder> stock[2];
    for (int h = 0; h < 2; ++h) {
        half[h] = std::make_shared<Decoder>(model[h], recipe(format, count[h]));
        stock[h] = std::make_unique<Decoder>(model[h], recipe(format, count[h]));
    }
    SectorHalves<float> pair(half[0], half[1]);
    require(pair.paths() == total && pair.path_capacity().paths == total, "the pair holds the paths of both halves");
    const std::string where = " (format " + std::to_string(format) + ", paths " + std::to_string(first) + "+" +
                              std::to_string(second) + ")";

    std::vector<Bytes> shots{Bytes(28, 0U)};
    for (int i = 1; i < 48; ++i) shots.push_back(sample(in, rng, i % 3 == 0 ? 3.0 : 1.0));
    std::vector<Bytes> want;
    std::vector<Decoder::ShotResult> result[2];
    Bytes flat, want_flat, want_routes;
    for (const Bytes& s : shots) {
        Bytes row = stock[0]->decode_logical(view(s), 1);
        const Bytes& other = stock[1]->decode_logical(view(s), 1);
        for (std::size_t o = 0; o < row.size(); ++o) {
            require((o & 1U ? row[o] : other[o]) == 0U, "a half predicts 0 for an observable it does not hold");
            row[o] ^= other[o];
        }
        for (int h = 0; h < 2; ++h) result[h].push_back(stock[h]->last_result());
        want.push_back(row);
        flat.insert(flat.end(), s.begin(), s.end());
        want_flat.insert(want_flat.end(), row.begin(), row.end());
        const auto a = static_cast<std::uint8_t>(result[0].back().route), b = static_cast<std::uint8_t>(result[1].back().route);
        want_routes.push_back(std::max(a, b));
        totals.unequal_routes += a != b;
        totals.unresolved += (result[0].back().valid && result[1].back().valid) ? 0 : 1;
        ++totals.shots;
    }

    const auto one_shot = [&](std::size_t i, int threads, const std::string& what) {
        const Bytes got = pair.decode_logical(view(shots[i]), threads);
        require(got == want[i], what + ": the row is the XOR of the two decoders' rows" + where);
        for (int h = 0; h < 2; ++h)
            require(same(pair.half(h).last_result(), result[h][i]), what + ": each half's record is its decoder's" + where);
        // One worker starts no path after a certified optimum and a team starts every path, so the two decoders'
        // own counts are read at the same number of threads.
        std::uint64_t started = 0, repairs = 0;
        for (const auto& decoder : stock) {
            decoder->decode_logical(view(shots[i]), threads);
            started += decoder->counters().paths_started;
            repairs += decoder->counters().checkpoint0_repairs;
        }
        const auto& c = pair.counters();
        require(c.shots == 1 && c.zero_syndrome == (shots[i] == shots[0] ? 1U : 0U), what + ": the counters hold one shot" + where);
        require(c.paths_started == started, what + ": " + std::to_string(c.paths_started) + " paths started, the two decoders " +
                                                std::to_string(started) + where);
        require(c.checkpoint0_repairs == repairs, what + ": the first-stage repairs are the two decoders'" + where);
    };
    for (int threads : {1, 2, 3, 4, 8, 0})
        for (std::size_t i = 0; i < shots.size(); ++i) {
            one_shot(i, threads, std::to_string(threads) + " threads");
            const int served = team_serves(total);
            if (i == 0 || threads < total || !served) continue;
            // A half of one path asks for no path job, so its path runs on the caller.
            const bool together = first > 1 && second > 1;
            const int width = std::min(together ? total : std::max(first, second), served);
            require(pair.counters().workers_used == width && pair.counters().path_capacity.available == width,
                    "one path worker per core across the two halves" + where);
            totals.joint += together;
            totals.repaired += together && pair.counters().checkpoint0_repairs > 0;
        }
    const std::size_t n = shots.size();
    for (const std::size_t size : {n, std::size_t{3}, std::size_t{1}, std::size_t{0}})
        for (int threads : {1, 2, 4, 0}) {
            Bytes out(size * 4, 9U), routes(size, 9U);
            pair.batch_decode_logical(detail::make_syndrome_rows(size ? flat.data() + (n - size) * 28 : nullptr, 28, size, 28),
                                      detail::make_mutable_rows(size ? out.data() : nullptr, 4, size, 4),
                                      size ? routes.data() : nullptr, threads);
            require(std::equal(out.begin(), out.end(), want_flat.end() - static_cast<std::ptrdiff_t>(out.size())) &&
                        std::equal(routes.begin(), routes.end(), want_routes.end() - static_cast<std::ptrdiff_t>(size)),
                    "a batch publishes the XOR of the rows and the later route" + where);
            require(pair.counters().shots == size, "a batch counts every shot once" + where);
        }
    std::vector<Bytes> own[2];
    for (const Bytes& s : shots)
        for (int h = 0; h < 2; ++h) own[h].push_back(stock[h]->decode_logical(view(s), 1));
    for (int h = 0; h < 2; ++h)
        totals.corrected += corrections(*stock[h], [&](auto in_rows, auto out, auto* routes, int threads, bool packed) {
            stock[h]->batch_decode(in_rows, out, routes, threads, false, packed);
        }, model_input(in, h), shots, own[h], where);
    totals.corrected += corrections(pair, [&](auto in_rows, auto out, auto* routes, int threads, bool packed) {
        pair.batch_decode(in_rows, out, routes, threads, packed);
    }, in, shots, want, where);
    // One late worker, then every worker from one member up: with the second half's whole share out, the caller leads it.
    if (team_serves(total, true))
        for (int held = 1 - total; held < total; ++held) {
            if (held == 0) continue;
            detail::team_testing_held_member.store(held);
            for (std::size_t i = 0; i < n; ++i) one_shot(i, total, "held out (the seam's word): " + std::to_string(held));
            detail::team_testing_held_member.store(0);
            ++totals.held;
        }

    // A path-stage fault of the second half alone: the cut seam throws at path 0's terminal repair.
    for (int threads : {1, total}) {
        for (std::size_t i = 1; i < n; ++i) {
            sector_split_seam::cut_loser.store(0);
            const std::string a = refusal([&] { stock[0]->decode_logical(view(shots[i]), 1); });
            const std::string b = refusal([&] { stock[1]->decode_logical(view(shots[i]), 1); });
            std::string both;
            if (a.empty() && !b.empty()) both = refusal([&] { pair.decode_logical(view(shots[i]), threads); });
            sector_split_seam::cut_loser.store(-1);
            if (!a.empty() || b.empty()) continue;
            require(both == b, "a fault of the second half reaches the caller with its words" + where);
            one_shot(i, threads, "after a fault");
            ++totals.faults;
            break;
        }
    }
    // A first-stage fault of both halves: the repair job follows the paths' on the same team.
    for (std::size_t i = 1; i < n; ++i) {
        sector_split_seam::first_stage_throw.store(1U);
        const std::string a = refusal([&] { stock[0]->decode_logical(view(shots[i]), total); });
        const std::string b = refusal([&] { stock[1]->decode_logical(view(shots[i]), total); });
        const std::string both = refusal([&] { pair.decode_logical(view(shots[i]), total); });
        sector_split_seam::first_stage_throw.store(0U);
        require(both == (b.empty() ? a : b), "a first-stage fault reaches the caller with its words" + where);
        if (both.empty()) continue;
        one_shot(i, total, "after a first-stage fault");
        ++totals.stage_faults;
    }
}

void sectors_and_refusals() {
    std::mt19937_64 rng(20261219U);
    const std::vector<int> own{1, 2, 1, 2};
    const SectorModelInput in = factored_model(rng, 28, 70, own), needs_both = factored_model(rng, 28, 70, {1, 2, 1, 3}),
                           other = factored_model(rng, 28, 70, own);
    const SectorModel whole(in), joint(needs_both);
    require(SectorPassPlan::observable_sectors(whole) == std::vector<int>({0, 1, 0, 1}), "each observable's sector");
    require(SectorPassPlan::observable_sectors(joint) == std::vector<int>({0, 1, 0, -1}), "an observable that needs both");
    const SectorPassPlan::LogicalSupport all = SectorPassPlan::algebraic_support(whole);
    require(all.nonempty && !all.sector[0] && !all.sector[1], "the observables together factor through neither sector");

    const auto make = [&](const SectorModelInput& input, int sector) {
        return std::make_shared<Decoder>(half_model(input, sector), recipe(0, 2));
    };
    using Pair = SectorHalves<float>;
    expect_refusal([&] { Pair(make(in, 1), make(in, 0)); }, "half 0 must prove sector 0", "swapped halves are refused");
    expect_refusal([&] { Pair(make(in, 0), make(other, 1)); }, "same detectors, partition and parents",
            "halves of two problems are refused");
    // An observable no parent flips is in neither half until its constant flip puts it in both.
    SectorModelInput fixed = in;
    for (int& o : fixed.parent_obs_ind) if (o == 2) o = 0;
    fixed.parent_det_ptr.push_back(fixed.parent_det_ptr.back());
    fixed.parent_obs_ind.push_back(2);
    fixed.parent_obs_ptr.push_back(static_cast<int>(fixed.parent_obs_ind.size()));
    fixed.probabilities.push_back(1.0);
    SectorModelInput lone[2] = {fixed, fixed};
    for (int s = 0; s < 2; ++s) {
        lone[s].parent_obs_ind.clear();
        lone[s].parent_obs_ptr = {0};
        for (std::size_t j = 0; j + 1 < fixed.parent_obs_ptr.size(); ++j) {
            for (int k = fixed.parent_obs_ptr[j]; k < fixed.parent_obs_ptr[j + 1]; ++k) {
                const int o = fixed.parent_obs_ind[static_cast<std::size_t>(k)];
                if (o == 2 || (o & 1) == s) lone[s].parent_obs_ind.push_back(o);
            }
            lone[s].parent_obs_ptr.push_back(static_cast<int>(lone[s].parent_obs_ind.size()));
        }
    }
    const auto lone_half = [&](int s) {  // one soft path: a hard path refuses a parent of probability 1
        return std::make_shared<Decoder>(std::make_shared<const SectorModel>(lone[s]), recipe(0, 1));
    };
    expect_refusal([&] { Pair(lone_half(0), lone_half(1)); }, "observable 2 is in both halves",
            "an observable in both halves is refused");

    Pair pair(make(in, 0), make(in, 1));
    require(!refusal([&] { pair.decode_logical(view(Bytes(27, 0U)), 1); }).empty(), "a short syndrome is refused");
    Bytes bad(28, 0U);
    bad[5] = 2;
    const std::string one = refusal([&] { pair.decode_logical(view(bad), 1); });
    Bytes out(8, 0U), two(56, 0U);
    two[33] = 2;
    const auto rows = detail::make_syndrome_rows(two.data(), 28, 2, 28);
    const std::string many = refusal([&] { pair.batch_decode_logical(rows, detail::make_mutable_rows(out.data(), 4, 2, 4), nullptr, 1); });
    require(!one.empty() && one == many, "a byte above 1 is refused alike by one shot and a batch");
    require(pair.counters().shots == 0, "a refused call leaves no counters");
    two[33] = 0;
    expect_refusal([&] { pair.batch_decode_logical(rows, detail::make_mutable_rows(two.data(), 4, 2, 4), nullptr, 1); },
            "must not overlap", "overlapping blocks are refused");
    expect_refusal([&] { pair.batch_decode_logical(rows, detail::make_mutable_rows(out.data(), 3, 2, 3), nullptr, 1); },
            "output block shape", "a wrong output width is refused");
    for (const std::size_t shots : {1U, 2U})
        expect_refusal([&] { pair.batch_decode_logical({two.data(), 4, shots, 4}, {out.data(), 1, shots, 4}, nullptr, 1, true); },
                "does not match check_count", "packed rows are refused with their width in bytes");
}
}  // namespace

int main() {
    const auto part = [&](const std::string& name, const auto& body) {  // every part runs, and each names its fault
        try {
            body();
        } catch (const std::exception& e) {
            fail(name + ": " + e.what());
        }
    };
    part("sectors and refusals", sectors_and_refusals);
    Totals totals;
    for (int format = 0; format < 3; ++format)
        for (const auto& [first, second] : {std::pair{1, 1}, std::pair{2, 1}, std::pair{2, 4}, std::pair{3, 2},
                                            std::pair{4, 3}, std::pair{4, 4}}) {
            const int a = first, b = second;
            part("rows", [&] { pair_against_stock(format, a, b, 20261219U + static_cast<unsigned>(8 * format + a + b), totals); });
        }
    std::cout << "sector halves probe: " << totals.shots << " shots, " << totals.unequal_routes << " with two routes, "
              << totals.unresolved << " a half leaves unproved, " << totals.corrected << " corrections, " << totals.joint << " joint jobs, " << totals.repaired
              << " with a first-stage repair, " << totals.held << " held members, " << totals.faults << " path and "
              << totals.stage_faults << " first-stage faults\n";
    part("reach", [&] {
        require(totals.unequal_routes > 0 && totals.faults > 0 && totals.corrected > 0,
                "the shots separate the halves' routes and reach the faults and the resolved corrections");
        // One worker repairs a first stage outside the team's job, which alone holds that seam.
        require(totals.stage_faults > 0 || detail::one_worker_a_core(2) < 2, "a team reaches the first-stage faults");
        require(!team_serves(8) || (totals.joint > 0 && totals.repaired > 0), "one team runs the paths and their repairs");
    });
    std::cout << "  one team for both halves: " << (team_serves(8) ? "checked\n" : "not checked (no 8 cores, or a binding that may decline)\n");
    return finish();
}
