// sector_early_end.cpp: a path ends as soon as its shot needs it no more, and two threads can share a visit.
//
// The test stands at a round, inside an iteration, inside the evaluation of a checkpoint and inside a pass over groups. The
// seams of sector_decoder.hpp and persistent_team.hpp hold the paths at each of these places. The answer never changes, and
// an exception of either thread reaches the caller.

#define LDPC_PERSISTENT_TEAM_TESTING 1
#define LDPC_SECTOR_SPLIT_TESTING 1

#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/shared/sector_phi.hpp"
#include "ldpc/decoders/sector/shared/sector_projection.hpp"
#include "ldpc/decoders/sector/simd/sector_lanes.hpp"
#include "ldpc/runtime/cpu_topology.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// The decoder's one test-access friend, defined here for this probe: whether its own rule gives each path a helper.
struct ldpc::sector_detail::HardReweightAccess {
    template <typename D> static bool splits(const D& d, int n) { return d.split_helpers(n, d.path_team(n)) > 0; }
};

namespace {

using ldpc::SectorAxis, ldpc::SectorDecoder, ldpc::SectorInterfaceRule, ldpc::SectorModel, ldpc::SectorModelInput;
using ldpc::SectorOptions, ldpc::SectorRoute;
using ldpc_test::expect, ldpc_test::random_model, ldpc_test::sample, ldpc_test::syndrome_of;

// The settled test inside a one-lane horizontal iteration. Every one-lane table reads `stop` after the same rows
// and between iterations. A test that holds at its n-th reading leaves exactly the rows before it traversed; one that
// never holds changes nothing. A tile's table reads it between iterations only.
struct SettledReadings {
    mutable int readings = 0;
    int hold_at = 0;
    static bool test(const void* context) noexcept {
        const auto* self = static_cast<const SettledReadings*>(context);
        return ++self->readings == self->hold_at;
    }
};

template <typename Q>
void test_settled_test_in_iteration() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    constexpr int kStep = sector_simd::kSettledTestRows;
    constexpr int rows = 3 * kStep + 5, columns = 96, iterations = 3, in_iteration = rows / kStep;
    const auto select = [](bool single, CpuSimdBackend isa) {
        if constexpr (std::is_same_v<Q, float>)
            return single ? sector_simd::select_sector_single_kernels_f32(isa) : sector_simd::select_sector_kernels_f32(isa, 0);
        else if constexpr (std::is_same_v<Q, std::int8_t>)
            return single ? sector_simd::select_sector_single_kernels_i8(isa) : sector_simd::select_sector_kernels_i8(isa);
        else return single ? sector_simd::select_sector_single_kernels_i16(isa) : sector_simd::select_sector_kernels_i16(isa);
    };
    const auto ref = select(true, CpuSimdBackend::Scalar);
    expect(ref.width == 1, "the settled-test reference is a one-lane body");
    std::vector<sector_simd::Kernels<Q>> single{ref}, tiled;
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512}) {
        const auto isa = sector_simd::select_sector_single_kernels_f32(cap).isa;
        const auto one = select(true, isa);
        if (one.width == 1 && std::none_of(single.begin(), single.end(), [&](const auto& t) { return std::string(t.name) == one.name; }))
            single.push_back(one);
        const auto wide = select(false, isa);
        if (wide.width > 1 && std::none_of(tiled.begin(), tiled.end(), [&](const auto& t) { return std::string(t.name) == wide.name; }))
            tiled.push_back(wide);
    }
    std::mt19937 rng(15015 + static_cast<unsigned>(sizeof(Q)));
    // Rows of degree 2 to 20 over distinct columns, in a permuted order.
    std::vector<int> rp{0}, ci, all(columns);
    std::iota(all.begin(), all.end(), 0);
    for (int row = 0; row < rows; ++row) {
        std::shuffle(all.begin(), all.end(), rng);
        ci.insert(ci.end(), all.begin(), all.begin() + 2 + static_cast<int>(rng() % 19U));
        rp.push_back(static_cast<int>(ci.size()));
    }
    const int edges = rp.back();
    std::vector<int> cp(columns + 1, 0), cr(static_cast<std::size_t>(edges)), order(rows);
    for (const int c : ci) ++cp[static_cast<std::size_t>(c) + 1];
    for (int c = 0; c < columns; ++c) cp[static_cast<std::size_t>(c) + 1] += cp[static_cast<std::size_t>(c)];
    {
        std::vector<int> fill(cp.begin(), cp.end() - 1);
        for (int row = 0; row < rows; ++row)
            for (int e = rp[static_cast<std::size_t>(row)]; e < rp[static_cast<std::size_t>(row) + 1]; ++e)
                cr[static_cast<std::size_t>(fill[static_cast<std::size_t>(ci[static_cast<std::size_t>(e)])]++)] = row;
    }
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    struct State {
        std::vector<Q> posterior, messages, plane;
        bool stopped = false;
        int iterations_executed = 0, readings = 0;
    };
    const auto same = [](const std::vector<Q>& a, const std::vector<Q>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(Q)) == 0;
    };
    // One visit of the first `row_count` rows of the order for `iterations_per_pass` iterations, from `from`; `hold_at` is the
    // reading at which the settled test holds (0: no test is given, -1: one that never holds).
    const auto visit = [&](const sector_simd::Kernels<Q>& k, const State& from, int row_count, int iterations_per_pass,
                           int hold_at, bool buffers) {
        State out = from;
        std::vector<std::uint16_t> syndrome(rows);
        for (int row = 0; row < rows; ++row) syndrome[static_cast<std::size_t>(row)] = static_cast<std::uint16_t>((row * 7 + 3) % 5 < 2 ? (1U << k.width) - 1U : 0U);
        std::vector<std::uint8_t> bytes(rows);
        for (int row = 0; row < rows; ++row) bytes[static_cast<std::size_t>(row)] = static_cast<std::uint8_t>(syndrome[static_cast<std::size_t>(row)] & 1U);
        std::vector<std::int32_t> p32(columns, 0), stash(32, 0);
        sector_simd::LocalVisitArgs<Q> a;
        a.geo = {row_count, columns, edges, 0, rp.data(), ci.data(), cp.data(), cr.data(), nullptr};
        a.tile.posterior = out.posterior.data(); a.tile.messages = out.messages.data(); a.tile.syndrome = syndrome.data();
        if (buffers) { a.tile.posterior32 = p32.data(); a.tile.row_stash = stash.data(); a.tile.syndrome_bytes = bytes.data(); }
        if constexpr (std::is_same_v<Q, float>) {
            a.tf.cap = 30.0F;
        } else {
            const auto q = sector_detail::make_quantization<Q>(std::is_same_v<Q, std::int8_t> ? 1 : 6, 30.0, 0.0, 1.0, 0.0);
            a.tf.cap = q.cap; a.tf.offset = q.offset; a.tf.clamp = q.clamp;
            a.tf.normalization_q15 = q.normalization_q15; a.tf.storage_cap = q.storage_cap;
            a.tf.default_transform = q.offset == 0 && q.clamp == 0 && q.normalization_q15 == 0;
        }
        a.order = order.data();
        a.iterations = iterations_per_pass; a.check_interval = 0;
        a.active_mask = (1U << k.width) - 1U;
        a.history = out.plane.data();
        SettledReadings settled;
        settled.hold_at = hold_at;
        if (hold_at != 0) { a.stop = &SettledReadings::test; a.stop_context = &settled; }
        k.local_visit_h_minsum(a);
        out.stopped = a.stopped; out.iterations_executed = a.iterations_executed; out.readings = settled.readings;
        return out;
    };
    const auto start = [&](int width) {
        State state;
        const auto w = static_cast<std::size_t>(width);
        state.posterior.resize(static_cast<std::size_t>(columns) * w);
        state.messages.resize(static_cast<std::size_t>(edges) * w);
        std::mt19937 values(977);
        const auto value = [&]() {
            if constexpr (std::is_same_v<Q, float>) return static_cast<float>(static_cast<int>(values() % 1201U) - 600) / 100.0F;
            else return static_cast<Q>(static_cast<int>(values() % 121U) - 60);
        };
        for (auto& x : state.posterior) x = value();
        for (auto& x : state.messages) x = value();
        state.plane.assign(state.posterior.size(), Q(77));
        return state;
    };
    const State begin = start(1);
    // The readings of a visit whose test never holds: `in_iteration` in every iteration and one between two iterations.
    const int all_readings = iterations * in_iteration + (iterations - 1);
    const State whole = visit(ref, begin, rows, iterations, 0, false);
    int visits = 0;
    for (const auto& k : single) for (const bool buffers : {false, true}) {
        const std::string label = std::string(k.name) + " q" + std::to_string(sizeof(Q)) + (buffers ? " buffers" : " body");
        const State never = visit(k, begin, rows, iterations, -1, buffers);
        expect(!never.stopped && never.readings == all_readings && never.iterations_executed == iterations &&
                same(never.posterior, whole.posterior) && same(never.messages, whole.messages) && same(never.plane, whole.plane),
                "a settled test that never holds is read " + std::to_string(all_readings) + " times and changes nothing: " + label);
        for (int n = 1; n <= all_readings; ++n) {
            // The n-th reading: the (n - 1) % (in_iteration + 1)-th of iteration (n - 1) / (in_iteration + 1), the last of
            // which is the reading between that iteration and the next.
            const int completed = (n - 1) / (in_iteration + 1), at = (n - 1) % (in_iteration + 1);
            const bool between = at == in_iteration;
            const int done = completed + (between ? 1 : 0), prefix = between ? 0 : (at + 1) * kStep - 1;
            State wanted = begin;
            if (done > 0) wanted = visit(ref, wanted, rows, done, 0, false);
            if (prefix > 0) {
                const std::vector<Q> plane = wanted.plane;
                wanted = visit(ref, wanted, prefix, 1, 0, false);
                wanted.plane = plane;  // the abandoned iteration folds nothing
            }
            const State got = visit(k, begin, rows, iterations, n, buffers);
            expect(got.stopped && got.readings == n && got.iterations_executed == done,
                    "the settled test's reading " + std::to_string(n) + " stops the visit after " + std::to_string(done) +
                    " iterations and is the last: " + label);
            expect(same(got.posterior, wanted.posterior) && same(got.messages, wanted.messages) && same(got.plane, wanted.plane),
                    "a visit stopped at reading " + std::to_string(n) + " traversed " + std::to_string(done) + " iterations and " +
                    std::to_string(prefix) + " rows: " + label);
            ++visits;
        }
    }
    for (const auto& k : tiled) {
        const State never = visit(k, start(k.width), rows, iterations, -1, false);
        expect(!never.stopped && never.readings == iterations - 1,
                "a tile's table reads the settled test between iterations only: " + std::string(k.name) + " q" + std::to_string(sizeof(Q)));
    }
    std::cout << "  settled test in an iteration q" << sizeof(Q) << (std::is_same_v<Q, float> ? " float" : "") << ": "
              << single.size() << " one-lane table(s), " << visits << " stopped visits == the scalar body's rows; "
              << tiled.size() << " tile table(s) read it between iterations\n";
}

void test_visit_pair_split() {
    std::mt19937_64 rng(91);
    const SectorModelInput in = random_model(rng, 40, 160, 3, false);
    auto model = std::make_shared<const SectorModel>(in);
    std::vector<std::vector<std::uint8_t>> syn;
    for (int k = 0; k < 24; ++k) syn.push_back(sample(in, rng));
    constexpr int paths = 2;
    bool reachable = false;
    const auto same = [](const auto& a, const auto& b) {
        return a.route == b.route && a.valid == b.valid && a.cost == b.cost && a.path == b.path && a.cycle == b.cycle;
    };
    bool split_ran = false;
    for (int cfg = 0; cfg < 3; ++cfg) {
        SectorOptions<float> o;
        o.paths = paths;
        o.stop_at_first_valid_path = cfg != 1;
        if (cfg == 1) o.interface_rule = SectorInterfaceRule::Exact;
        if (cfg == 2) o.axis = SectorAxis::Vertical;
        SectorDecoder<float> decoder(model, o);
        reachable = ldpc::sector_detail::HardReweightAccess::splits(decoder, 2 * paths);
        for (const auto& s : syn) {
            const std::vector<std::uint8_t> one = decoder.decode(s, 1);
            const auto one_result = decoder.last_result();
            const std::vector<std::uint8_t> two = decoder.decode(s, 2 * paths);
            expect(two == one && same(decoder.last_result(), one_result),
                    "visit-pair split: the split team publishes the one-worker payload and result");
            const int used = decoder.counters().workers_used;
            expect(used == 1 || used == (reachable ? 2 * paths : paths), "visit-pair split: workers_used counts the helpers");
            split_ran |= used == 2 * paths;
        }
    }
    expect(!reachable || split_ran, "visit-pair split: the split is reached where the host holds the cores");
    if (!reachable) {
        std::cout << "  visit-pair split: the decoder's rule declines it on these cores; the seam cases are skipped\n";
        return;
    }
    // The seam: a throw in the helper's visit 1, then in the worker's visit 0 while its helper runs visit 1.
    SectorOptions<float> o;
    o.paths = paths;
    SectorDecoder<float> decoder(model, o);
    const std::vector<std::uint8_t>* shot = nullptr;
    for (const auto& s : syn) {
        decoder.decode(s, 2 * paths);
        if (decoder.counters().workers_used == 2 * paths) { shot = &s; break; }
    }
    expect(shot != nullptr, "visit-pair split: some shot runs the split team");
    if (!shot) return;
    const std::vector<std::uint8_t> expected = decoder.decode(*shot, 1);
    for (std::atomic<int>* seam : {&ldpc::sector_split_seam::helper_throw, &ldpc::sector_split_seam::worker_throw}) {
        for (int path = 0; path < paths; ++path) {
            seam->store(path);
            bool threw = false;
            try {
                decoder.decode(*shot, 2 * paths);
            } catch (const std::exception& error) {
                threw = std::string(error.what()).find("split seam") != std::string::npos;
            }
            seam->store(-1);
            expect(threw, "visit-pair split: a throw on either side of the hand-off reaches the caller");
            expect(decoder.decode(*shot, 2 * paths) == expected && decoder.counters().workers_used == 2 * paths,
                    "visit-pair split: the decoder splits identically after a throw");
        }
    }
    std::cout << "  visit-pair split: reached at " << 2 * paths << " threads, both throw sites rethrown\n";
}

// A team path is cut once K paths have converged by the previous checkpoint. All paths run one order; the loser (alpha
// 1/64) fails. Float with the round-minimum history and int16 with the final one, K = 1 of two and K = 3 of four.
void test_complete_round_cut_never_repairs() {
    using namespace ldpc;
    namespace seam = sector_split_seam;
    std::mt19937_64 rng(97);
    const SectorModelInput in = random_model(rng, 40, 160, 3, false);
    auto model = std::make_shared<const SectorModel>(in);
    std::vector<std::vector<std::uint8_t>> syn;
    for (int k = 0; k < 48; ++k) syn.push_back(sample(in, rng));
    const auto same = [](const auto& a, const auto& b) {
        return a.route == b.route && a.valid == b.valid && a.cost == b.cost && a.path == b.path && a.cycle == b.cycle;
    };
    int cases = 0, held = 0, later = 0;
    for (const auto& [paths, limit] : {std::pair{2, 1}, std::pair{4, 3}}) {
#ifdef _OPENMP
        if (ldpc::detail::one_worker_a_core(ldpc::runtime::hardware_worker_budget()) < paths) continue;
#else
        continue;
#endif
        for (const bool integer : {false, true}) {
            SectorOptions<float> o;
            o.passes = 3;
            o.iterations_per_pass = {2, 2, 1};
            o.stop_at_first_valid = true;
            o.stop_at_first_valid_path = false;
            o.correction_limit = limit;
            o.paths = paths;
            o.path_min_sum_normalizations.assign(static_cast<std::size_t>(paths), 0.875F);
            o.path_min_sum_normalizations.back() = 0.015625F;
            for (int path = 0; path < paths; ++path)
                for (int s = 0; s < 2; ++s) {
                    std::vector<int> order(static_cast<std::size_t>(model->local_graph(s).rows));
                    std::iota(order.begin(), order.end(), 0);
                    o.explicit_orders.push_back(std::move(order));
                }
            if (integer) o.message_precision = SerialEnsembleMessagePrecision::Int16;
            else o.llr_history = LlrHistoryMode::RoundMinimum;
            SectorDecoder<float> decoder(model, o);
            const std::vector<std::uint8_t>* shot = nullptr;
            for (const auto& s : syn) {
                decoder.decode(s, 1);
                const auto& r = decoder.last_result();
                if (r.valid && r.path == 0 && r.cycle == 0) { shot = &s; break; }
            }
            expect(shot != nullptr, "complete-round cut: some shot is proved by path 0 at checkpoint 0");
            if (!shot) continue;
            const auto want = decoder.decode(*shot, 1);
            const auto expected = decoder.last_result();
            const auto solves = decoder.counters().sector_repairs;
            // The loser waits in its last visit for the prover's first count (or, retiring, after its failed
            // checkpoint-0 evaluation for K first counts); the prover's later counts wait for the loser's end; a
            // repair of the loser throws.
            for (const bool retire : {false, true}) {
                seam::cut_stage.store(0);
                seam::cut_retire.store(retire);
                seam::cut_prover.store(limit - 1);
                seam::cut_loser.store(paths - 1);
                std::string error;
                std::vector<std::uint8_t> got;
                try {
                    got = decoder.decode(*shot, paths);
                } catch (const std::exception& e) {
                    error = e.what();
                }
                seam::cut_loser.store(-1);
                seam::cut_prover.store(-1);
                seam::cut_retire.store(false);
                ++cases;
                held += seam::cut_stage.load() == 3;
                const std::string where = retire ? "retired at its checkpoint" : "cut inside its visit";
                expect(error.empty(), "complete-round cut: the path " + where + " runs no repair (" + error + ")");
                expect(got == want && same(decoder.last_result(), expected) &&
                            decoder.counters().sector_repairs == solves,
                        "complete-round cut (" + where + "): the team publishes the one-worker payload, result and "
                        "solve count");
            }
            // Later shots on the same owner, other cutoffs among them, read fresh path metadata.
            for (const auto& s : syn) {
                const auto one = decoder.decode(s, 1);
                const auto one_result = decoder.last_result();
                later += !(one_result.valid && one_result.cycle == 0);
                expect(decoder.decode(s, paths) == one && same(decoder.last_result(), one_result),
                        "complete-round cut: later team shots publish the one-worker payload and result");
            }
        }
    }
    if (!cases) {
        std::cout << "  complete-round cut: declined (the process holds fewer than 2 physical cores)\n";
        return;
    }
    expect(held == cases, "complete-round cut: the seam held the loser on every case");
    expect(later > 0, "complete-round cut: the later shots include other cutoffs");
    std::cout << "  complete-round cut: " << cases << " seam cases (cut inside a visit, retired at a checkpoint), "
              << "the loser never repaired\n";
}

// A path that its shot no longer needs ends the evaluation between two routes. The seam holds path cut_loser at one
// boundary until the test holds, and the prover lets it hold only once the loser waits there. A loser at alpha 1/64
// proves nothing, one at the prover's alpha proves the same. cut_evaluation_ended gives the boundary, plus 16 where
// the loser had proved, or 0 where it never came there.
void test_evaluation_cut() {
    using namespace ldpc;
    namespace seam = sector_split_seam;
#ifdef _OPENMP
    const bool team = ldpc::detail::one_worker_a_core(ldpc::runtime::hardware_worker_budget()) >= 2;
#else
    const bool team = false;
#endif
    if (!team) {
        std::cout << "  evaluation cut: declined (the process holds fewer than 2 physical cores)\n";
        return;
    }
    std::mt19937_64 rng(1601);
    const SectorModelInput in = random_model(rng, 40, 160, 3, false);
    auto model = std::make_shared<const SectorModel>(in);
    std::vector<std::vector<std::uint8_t>> dense, sparse;
    for (int k = 0; k < 64; ++k) dense.push_back(sample(in, rng));
    {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        while (sparse.size() < 64) {
            std::vector<std::uint8_t> bits(in.probabilities.size(), 0U);
            for (std::size_t j = 0; j < bits.size(); ++j) bits[j] = u(rng) < 0.25 * in.probabilities[j] ? 1U : 0U;
            auto row = syndrome_of(in, bits);
            if (std::any_of(row.begin(), row.end(), [](std::uint8_t b) { return b != 0U; })) sparse.push_back(std::move(row));
        }
    }
    // The proof sector's tier needs observables that factor through one sector: the same faults and detectors with
    // one observable on every parent that shares the first grouped parent's sector-0 group.
    SectorModelInput tier_in = in;
    {
        const std::vector<int>& group_of = model->group_of(0);
        int group = -1;
        for (std::size_t j = 0; j < group_of.size() && group < 0; ++j) group = group_of[j];
        tier_in.observable_count = 1;
        tier_in.parent_obs_ind.clear();
        tier_in.parent_obs_ptr.assign(1, 0);
        for (std::size_t j = 0; j < group_of.size(); ++j) {
            if (group >= 0 && group_of[j] == group) tier_in.parent_obs_ind.push_back(0);
            tier_in.parent_obs_ptr.push_back(static_cast<int>(tier_in.parent_obs_ind.size()));
        }
    }
    auto tier_model = std::make_shared<const SectorModel>(tier_in);
    expect(SectorPassPlan::algebraic_support(*tier_model).inferred() >= 0,
            "evaluation cut: the tier model's observable factors through one sector");
    const auto same = [](const auto& a, const auto& b) {
        return a.route == b.route && a.valid == b.valid && a.cost == b.cost && a.path == b.path && a.cycle == b.cycle;
    };
    struct Case {
        const char* name;
        bool complete_round, tier, loser_proves;
        int boundary, checkpoint, wanted;
    };
    const Case cases[] = {
        {"first valid path, nothing proved, after the deferred publication", false, false, false, 4, 0, 4},
        {"first valid path, the prover's trajectory, after the deferred publication (before its thresholds)", false,
         false, true, 4, 0, 4},
        {"first valid path, nothing proved, after the thresholds", false, false, false, 1, 0, 1},
        {"first valid path, nothing proved, before the proof sector's tier", false, true, false, 3, 0, 3},
        {"first valid path, the thresholds proved, after them", false, false, true, 1, 0, 17},
        {"first valid path, the thresholds proved, before the forest lift", false, false, true, 2, 0, 18},
        {"first valid path, the thresholds proved, before the proof sector's tier", false, true, true, 3, 0, 19},
        {"complete round, nothing proved, after the thresholds of the second checkpoint", true, false, false, 1, 1, 1},
    };
    int reached_total = 0;
    for (const Case& c : cases) {
        SectorOptions<float> o;
        o.passes = 3;
        o.iterations_per_pass = {2, 2, 1};
        o.stop_at_first_valid = true;
        o.stop_at_first_valid_path = !c.complete_round;
        if (c.complete_round) o.correction_limit = 1;
        if (c.tier) o.proof = SectorProof::LogicalSector;
        o.paths = 2;
        o.path_min_sum_normalizations = {0.875F, c.loser_proves ? 0.875F : 0.015625F};
        for (int path = 0; path < 2; ++path)
            for (int s = 0; s < 2; ++s) {
                std::vector<int> order(static_cast<std::size_t>(model->local_graph(s).rows));
                std::iota(order.begin(), order.end(), 0);
                o.explicit_orders.push_back(std::move(order));
            }
        SectorDecoder<float> decoder(c.tier ? tier_model : model, o);
        // A logical-sector proof publishes logical rows only.
        const auto decode = [&](const std::vector<std::uint8_t>& shot, int threads) -> std::vector<std::uint8_t> {
            return c.tier ? decoder.decode_logical(shot, threads) : decoder.decode(shot, threads);
        };
        // The prover's own trajectory proves where the prover does, so those cases take the sparse shots first.
        std::vector<const std::vector<std::uint8_t>*> shots;
        for (const auto* set : {c.loser_proves ? &sparse : &dense, c.loser_proves ? &dense : &sparse})
            for (const auto& shot : *set) shots.push_back(&shot);
        int tried = 0, reached = 0;
        for (const auto* shot : shots) {
            const auto want = decode(*shot, 1);
            const auto expected = decoder.last_result();
            // The prover is path 0, and it proves inside the team's region, at a checkpoint: a repair after the join
            // lowers no cutoff and counts no convergence. Its twin proves through the thresholds of the first
            // checkpoint only where it does; under the complete round its first count is its first checkpoint's.
            if (!(expected.valid && expected.path == 0)) continue;
            if (expected.route != SectorRoute::Threshold && expected.route != SectorRoute::Lift) continue;
            if (c.loser_proves && !(expected.cycle == 0 && expected.route == SectorRoute::Threshold)) continue;
            if (c.complete_round && expected.cycle != 0) continue;
            const auto solves = decoder.counters().sector_repairs;
            seam::cut_stage.store(0);
            seam::cut_retire.store(false);
            seam::cut_prover.store(0);
            seam::cut_loser.store(1);
            seam::cut_evaluation_ended.store(0);
            seam::cut_evaluation.store(c.boundary + 8 * c.checkpoint);
            std::string error;
            std::vector<std::uint8_t> got;
            try {
                got = decode(*shot, 2);
            } catch (const std::exception& e) {
                error = e.what();
            }
            const int ended = seam::cut_evaluation_ended.load();
            seam::cut_evaluation.store(0);
            seam::cut_loser.store(-1);
            seam::cut_prover.store(-1);
            ++tried;
            const std::string label = std::string("evaluation cut (") + c.name + ")";
            expect(error.empty(), label + ": no error (" + error + ")");
            expect(got == want && same(decoder.last_result(), expected) && decoder.counters().sector_repairs == solves,
                    label + ": the team publishes the one-worker payload, result and solve count");
            // The evaluation ended at the seam's boundary or never reached it; `reached` counts the case's own state
            // (nothing proved, or the thresholds' proof).
            expect(ended == 0 || (ended & 15) == c.boundary,
                    label + ": the loser's evaluation ended at boundary " + std::to_string(c.boundary) + ", read " +
                        std::to_string(ended));
            reached += ended == c.wanted;
            // A later shot on the same owner reads fresh state.
            expect(decode(*shot, 2) == want && same(decoder.last_result(), expected),
                    label + ": the next team shot publishes the one-worker payload");
            if (reached >= 3 || tried >= 16) break;
        }
        expect(reached > 0, std::string("evaluation cut (") + c.name + "): the evaluation ended at the seam's boundary " +
                                 (c.wanted >= 16 ? "after its proof" : "with nothing proved") + " on some shot (" +
                                 std::to_string(tried) + " tried)");
        reached_total += reached;
    }
    std::cout << "  evaluation cut: " << (sizeof(cases) / sizeof(cases[0])) << " seam cases, " << reached_total
              << " evaluations ended at the seam's boundary; in this binary so far " << seam::evaluations_ended[0].load()
              << " evaluations ended with nothing proved and " << seam::evaluations_ended[1].load() << " after a proof\n";
}

// The passes: a consuming visit's publication (1), its code aggregate (2), a checkpoint's deferred publication (3) and
// its members' thresholds (4). The seam holds path cut_loser at the r-th reading of one pass, as in 15; pass_stride
// makes this small model read the test often. What a cut pass leaves unfinished is never read: the call, and the next
// calls on the same decoder, publish one worker's payload. cut_pass_ended gives p + 8 r, or 0. Only vector tables run
// the deferred publication. Under commit_votes paths 0 and 1 settle the shot and path 2 is the loser.
// `shared` takes two rings of 128 detectors, one a sector, whose neighbours share a group of four parents with one prior:
// there a last visit takes its priors from a quiet exchange, which reads the test as pass 2.
void test_pass_cut() {
    using namespace ldpc;
    namespace seam = sector_split_seam;
#ifdef _OPENMP
    const bool team = ldpc::detail::one_worker_a_core(ldpc::runtime::hardware_worker_budget()) >= 2;
#else
    const bool team = false;
#endif
    if (!team) {
        std::cout << "  pass cut: declined (the process holds fewer than 2 physical cores)\n";
        return;
    }
    std::mt19937_64 rng(1701);
    struct Problem {
        SectorModelInput in;
        std::shared_ptr<const SectorModel> model;
        std::vector<std::vector<std::uint8_t>> shots;
    };
    const auto drawn = [&](SectorModelInput in) {
        Problem p{std::move(in), nullptr, {}};
        p.model = std::make_shared<const SectorModel>(p.in);
        for (int k = 0; k < 48; ++k) p.shots.push_back(sample(p.in, rng));
        std::uniform_real_distribution<double> u(0.0, 1.0);
        while (p.shots.size() < 96) {
            std::vector<std::uint8_t> bits(p.in.probabilities.size(), 0U);
            for (std::size_t j = 0; j < bits.size(); ++j) bits[j] = u(rng) < 0.25 * p.in.probabilities[j] ? 1U : 0U;
            auto row = syndrome_of(p.in, bits);
            if (std::any_of(row.begin(), row.end(), [](std::uint8_t b) { return b != 0U; })) p.shots.push_back(std::move(row));
        }
        return p;
    };
    const Problem mixed = drawn(random_model(rng, 40, 160, 0, false));
    const Problem even = drawn([] {
        constexpr int kGroups = 128;
        std::vector<ldpc_test::Fault> faults;
        for (int a = 0; a < kGroups; ++a)
            for (int k = 0; k < 4; ++k) {
                const int b = (a + 5 * k) % kGroups;
                faults.push_back({.06, {a, (a + 1) % kGroups, kGroups + b, kGroups + (b + 1) % kGroups}, {}});
            }
        std::vector<std::uint8_t> sector(2 * kGroups, 0U);
        std::fill(sector.begin() + kGroups, sector.end(), 1U);
        return ldpc_test::make_input(faults, sector, 0);
    }());
    const auto same = [](const auto& a, const auto& b) {
        return a.route == b.route && a.valid == b.valid && a.cost == b.cost && a.path == b.path && a.cycle == b.cycle;
    };
    struct Case {
        const char* name;
        bool complete_round, twin, scalar;
        int pass, read, checkpoint;
        bool votes = false, shared = false;
    };
    const Case cases[] = {
        {"first valid path, the install's publication, its first reading", false, false, false, 1, 1, 1},
        {"first valid path, the install's publication, its fifth reading", false, false, false, 1, 5, 1},
        {"first valid path, the code aggregate, its first reading", false, false, false, 2, 1, 1},
        {"first valid path, the code aggregate, its fifth reading", false, false, false, 2, 5, 1},
        {"first valid path, the code aggregate on the scalar table, its second reading", false, false, true, 2, 2, 1},
        {"first valid path, the first checkpoint's deferred publication, its first reading", false, true, false, 3, 1, 0},
        {"first valid path, the first checkpoint's deferred publication, its third reading", false, true, false, 3, 3, 0},
        {"first valid path, the second checkpoint's deferred publication, its first reading", false, true, false, 3, 1, 1},
        {"complete round, the install's publication, its second reading", true, false, false, 1, 2, 1},
        {"complete round, the code aggregate, its second reading", true, false, false, 2, 2, 1},
        {"votes, the install's publication, its first reading", false, false, false, 1, 1, 1, true},
        {"votes, the install's publication, its fifth reading", false, false, false, 1, 5, 1, true},
        {"votes, the code aggregate, its first reading", false, false, false, 2, 1, 1, true},
        {"votes, the code aggregate, its fifth reading", false, false, false, 2, 5, 1, true},
        {"votes, the code aggregate on the scalar table, its second reading", false, false, true, 2, 2, 1, true},
        {"votes, the first checkpoint's threshold, its first reading", false, true, false, 3, 1, 0, true},
        {"votes, the last checkpoint's members' thresholds, their first reading", false, true, false, 4, 1, 1, true},
        {"votes, the last checkpoint's members' thresholds, their second reading", false, true, false, 4, 2, 1, true},
        {"first valid path, the last priors of shared groups, their first reading", false, false, false, 2, 1, 1, false, true},
        {"votes, the last priors of shared groups, their first reading", false, false, false, 2, 1, 1, true, true},
        {"votes, the last thresholds of shared groups, their first reading", false, true, false, 4, 1, 1, true, true},
    };
    seam::pass_stride.store(8);
    int reached_total = 0, cases_run = 0;
    for (const Case& c : cases) {
        const auto& [in, model, shots] = c.shared ? even : mixed;
        SectorOptions<float> o;
        o.message_precision = SerialEnsembleMessagePrecision::Int16;
        o.passes = 3;
        o.iterations_per_pass = c.shared ? std::vector<int>{1, 1, 2} : std::vector<int>{2, 2, 1};
        o.stop_at_first_valid = true;
        o.stop_at_first_valid_path = !c.complete_round;
        if (c.complete_round) o.correction_limit = 1;
        o.paths = c.votes ? 3 : 2;
        o.path_min_sum_normalizations = {0.875F, c.twin ? 0.875F : 0.015625F};
        if (c.votes) {
            o.stop_at_first_valid_path = false;
            o.commit_votes = 2;
            o.commit_columns.assign(in.probabilities.size(), 1U);
            o.path_min_sum_normalizations = {0.875F, 0.875F, c.twin ? 0.875F : 0.015625F};
        }
        if (c.scalar) o.backend_cap = runtime::CpuSimdBackend::Scalar;
        for (int path = 0; path < o.paths; ++path)
            for (int s = 0; s < 2; ++s) {
                std::vector<int> order(static_cast<std::size_t>(model->local_graph(s).rows));
                std::iota(order.begin(), order.end(), 0);
                o.explicit_orders.push_back(std::move(order));
            }
        SectorDecoder<float> decoder(model, o);
        // The deferred publication (passes 1, 3 and 4) runs on the vector tables only: elsewhere the seam's reading
        // never comes, and under the complete round a loser the seam does not cut would reach its repair.
        const std::string table = decoder.single_kernel_name();
        const bool gather = table.rfind("avx", 0) == 0 || table.rfind("neon", 0) == 0;
        if (!gather && c.pass != 2) continue;
        ++cases_run;
        int tried = 0, reached = 0;
        for (std::size_t i = 0; i < shots.size(); ++i) {
            const std::vector<std::uint8_t>& shot = shots[i];
            const std::vector<std::uint8_t>& other = shots[(i + 1) % shots.size()];
            const auto want_other = decoder.decode(other, 1);
            const auto expected_other = decoder.last_result();
            const auto want = decoder.decode(shot, 1);
            const auto expected = decoder.last_result();
            if (c.votes && decoder.counters().paths_started != 2) continue;  // two votes, and no path after them
            // The prover is path 0 and proves inside the team: at the seam's checkpoint where the loser is its twin,
            // at its first under the complete round.
            if (!(expected.valid && expected.path == 0)) continue;
            if (expected.route != SectorRoute::Threshold && expected.route != SectorRoute::Lift) continue;
            if (c.twin && expected.cycle != c.checkpoint) continue;
            if (c.complete_round && expected.cycle != 0) continue;
            const auto solves = decoder.counters().sector_repairs;
            seam::cut_stage.store(0);
            seam::cut_retire.store(false);
            seam::cut_prover.store(0);
            seam::cut_loser.store(o.paths - 1);
            seam::cut_pass_ended.store(0);
            seam::marks_left.store(0);
            seam::cut_pass.store(c.pass + 8 * c.read + 64 * (c.checkpoint + 1));
            std::string error;
            std::vector<std::uint8_t> got;
            try {
                got = decoder.decode(shot, 2);
            } catch (const std::exception& e) {
                error = e.what();
            }
            const int ended = seam::cut_pass_ended.load();
            seam::cut_pass.store(0);
            seam::cut_loser.store(-1);
            seam::cut_prover.store(-1);
            ++tried;
            const std::string label = std::string("pass cut (") + c.name + ")";
            expect(error.empty(), label + ": no error (" + error + ")");
            expect(got == want && same(decoder.last_result(), expected) && decoder.counters().sector_repairs == solves,
                    label + ": the team publishes the one-worker payload, result and solve count");
            expect(ended == 0 || ended == c.pass + 8 * c.read,
                    label + ": the loser was cut at reading " + std::to_string(c.read) + " of pass " +
                        std::to_string(c.pass) + ", read " + std::to_string(ended));
            reached += ended != 0;
            // The owner's next team calls read fresh state: another shot, then this one again.
            expect(decoder.decode(other, 2) == want_other && same(decoder.last_result(), expected_other),
                    label + ": the next team call, of another shot, publishes its one-worker payload");
            expect(decoder.decode(shot, 2) == want && same(decoder.last_result(), expected),
                    label + ": the team call of the same shot after it publishes the one-worker payload");
            // A deferred threshold the test stopped inside its marks cleared what it had set.
            expect(seam::marks_left.load() == 0,
                    label + ": no team call left a deferred threshold's mark set (" +
                        std::to_string(seam::marks_left.load()) + ")");
            if (reached >= 3 || tried >= 32) break;
        }
        expect(reached > 0,
                std::string("pass cut (") + c.name + "): the loser was cut at that reading on some shot (" +
                    std::to_string(tried) + " tried)");
        reached_total += reached;
    }
    seam::pass_stride.store(0);
    std::cout << "  pass cut: " << cases_run << " of " << (sizeof(cases) / sizeof(cases[0]))
              << " seam cases on this table, " << reached_total << " paths cut at the seam's reading of a pass\n";
}

}  // namespace

int main() {
    test_visit_pair_split();
    test_complete_round_cut_never_repairs();
    test_evaluation_cut();
    test_pass_cut();
    test_settled_test_in_iteration<float>();
    test_settled_test_in_iteration<std::int16_t>();
    test_settled_test_in_iteration<std::int8_t>();
    return ldpc_test::finish();
}
