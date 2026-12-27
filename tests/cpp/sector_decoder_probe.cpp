// sector_decoder_probe.cpp: the sector decoder on whole shots.
//
//   The lift against exhaustive search, the maps of the parents, the certificate of a unique optimum.
//   Every answer is proven, and every route gives it: tables, batches, workers, single shots, path teams, refills.
//   Whole runs against the reference in sector_multipass_reference.hpp.
//   Repair between visits and at the end, its pool and budget, and the counts of the work.
//
// The kernels are in sector_lane_kernels.cpp, the integer interface in sector_code_interface.cpp, and paths that end early
// in sector_early_end.cpp.

#define LDPC_PERSISTENT_TEAM_TESTING 1
#define LDPC_SECTOR_SPLIT_TESTING 1

#include "sector_multipass_reference.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/shared/sector_phi.hpp"
#include "ldpc/decoders/sector/shared/sector_projection.hpp"
#include "ldpc/decoders/sector/simd/sector_lanes.hpp"
#include "ldpc/runtime/cpu_topology.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using ldpc::SectorAxis, ldpc::SectorDecoder, ldpc::SectorDirection, ldpc::SectorFallback, ldpc::SectorInterfaceRule;
using ldpc::SectorModel, ldpc::SectorModelInput, ldpc::SectorOptions, ldpc::SectorRepair;
using ldpc::SerialEnsembleFailureAggregate, ldpc::SectorRoute;
using ldpc_test::expect, ldpc_test::Fault, ldpc_test::batch, ldpc_test::make_input, ldpc_test::random_model;
using ldpc_test::sample, ldpc_test::syndrome_of;

// A decoder's workspaces borrow its own tables and terminal state, so the type refuses moves and copies.
static_assert(!std::is_move_constructible_v<SectorDecoder<float>> && !std::is_move_assignable_v<SectorDecoder<float>> &&
              !std::is_copy_constructible_v<SectorDecoder<double>>);

std::vector<std::uint8_t> logicals_of(const SectorModelInput& in, const std::vector<std::uint8_t>& bits) {
    std::vector<std::uint8_t> o(static_cast<std::size_t>(in.observable_count), 0U);
    for (std::size_t j = 0; j < bits.size(); ++j) {
        if (!bits[j]) continue;
        for (int k = in.parent_obs_ptr[j]; k < in.parent_obs_ptr[j + 1]; ++k) {
            o[static_cast<std::size_t>(in.parent_obs_ind[static_cast<std::size_t>(k)])] ^= 1U;
        }
    }
    return o;
}

// The reference test model: two mixed parents, the first of which flips the
// one observable, and four single-sector parents.
SectorModelInput reference_model() {
    return make_input({{.1, {0, 1, 2}, {0}}, {.15, {0, 1, 3}, {}}, {.12, {0}, {}},
                       {.08, {1}, {}}, {.04, {2}, {}}, {.06, {3}, {}}},
                      {0, 0, 1, 1}, 1);
}

// The logical sector's groups are single parents, and two equal rows of the other sector have different targets, so
// every valid result prices the logical groups in ascending order, sparse and partial blocks included.
template <typename T>
void test_sparse_sector_candidate_cost() {
    using namespace ldpc;
    constexpr int columns = 33;
    SectorModelInput input;
    input.detector_count = columns + 2;
    input.observable_count = columns;
    input.detector_sector.assign(static_cast<std::size_t>(columns), 0);
    input.detector_sector.insert(input.detector_sector.end(), 2U, 1);
    input.parent_det_ptr = input.parent_obs_ptr = {0};
    for (int j = 0; j < columns; ++j) {
        input.probabilities.push_back(0.1 + 0.002 * static_cast<double>(j % 11));
        input.parent_det_ind.push_back(j); input.parent_obs_ind.push_back(j);
        input.parent_det_ptr.push_back(static_cast<int>(input.parent_det_ind.size()));
        input.parent_obs_ptr.push_back(static_cast<int>(input.parent_obs_ind.size()));
    }
    input.probabilities.push_back(0.1);
    input.parent_det_ind.insert(input.parent_det_ind.end(), {columns, columns + 1});
    input.parent_det_ptr.push_back(static_cast<int>(input.parent_det_ind.size()));
    input.parent_obs_ptr.push_back(static_cast<int>(input.parent_obs_ind.size()));
    auto model = std::make_shared<const SectorModel>(input);
    SectorOptions<T> options;
    options.paths = 1; options.passes = 3; options.iterations_per_sector = 2;
    options.proof = SectorProof::LogicalSector; options.repair = SectorRepair::None;
    SectorDecoder<T> decoder(model, options);
    const auto& groups = model->sector(0);
    for (const std::uint64_t bits : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{1} << 7,
            std::uint64_t{1} << 8, std::uint64_t{1} << 16, std::uint64_t{1} << 32,
            (std::uint64_t{1} << 32) | (std::uint64_t{1} << 8) | 1U}) {
        std::vector<std::uint8_t> shot(static_cast<std::size_t>(columns + 2), 0U), want(static_cast<std::size_t>(columns));
        for (int j = 0; j < columns; ++j) shot[static_cast<std::size_t>(j)] = want[static_cast<std::size_t>(j)] =
            static_cast<std::uint8_t>((bits >> j) & 1U);
        shot.back() = 1U;
        double cost = 0.0;
        for (int a = 0; a < groups.columns; ++a) {
            const auto member = static_cast<std::size_t>(groups.group_parent_ptr[static_cast<std::size_t>(a)]);
            const auto j = static_cast<std::size_t>(groups.group_parent_ind[member]);
            const int detector = model->parent_det_ind()[static_cast<std::size_t>(model->parent_det_ptr()[j])];
            if (shot[static_cast<std::size_t>(detector)]) cost += static_cast<double>(static_cast<T>(model->llr()[j]));
        }
        expect(decoder.decode_logical(shot) == want, "sparse sector candidate publishes the singleton logicals");
        const auto result = decoder.last_result();
        expect(result.valid && result.route == SectorRoute::Threshold && result.cost == cost,
                "sparse sector candidate keeps its exact ascending cost across byte blocks and the tail");
    }
}

// The canonical lift of u_s, where the observable rows factor through sector 0. For random parents g with u = A_0 g:
// A_0 f = u, the sector-0 detectors of f are g's, L f = L g, and f is [lambda < 0] with the cheapest member of each
// mismatched group flipped.
void test_canonical_lift() {
    using namespace ldpc;
    std::mt19937 random(0xc11f7U);
    for (const auto decomposition : {SectorDecomposition::Compact, SectorDecomposition::Parent}) {
        SectorModelInput input;
        input.detector_count = 8; input.observable_count = 2;
        input.detector_sector = {0, 0, 0, 0, 1, 1, 1, 1};
        input.parent_det_ptr = input.parent_obs_ptr = {0};
        for (int p = 0; p < 40; ++p) {
            // Few sector-0 projections, so groups repeat; p > 1/2 parents make f0 nonzero.
            const auto x = static_cast<unsigned>(random() % 6U);
            const unsigned mask = (x == 5 ? 0U : (x | 8U)) | (static_cast<unsigned>(random() & 15U) << 4);
            input.probabilities.push_back(p % 7 == 3 ? .6 + double(random() % 30) / 100.0
                                                     : .01 + double(random() % 40) / 100.0);
            for (int d = 0; d < 8; ++d) if (mask & (1U << d)) input.parent_det_ind.push_back(d);
            if ((mask & 15U) && (mask & 3U) != 1U) input.parent_obs_ind.push_back(0);
            if ((mask & 15U) && (mask & 6U) == 6U) input.parent_obs_ind.push_back(1);
            input.parent_det_ptr.push_back(static_cast<int>(input.parent_det_ind.size()));
            input.parent_obs_ptr.push_back(static_cast<int>(input.parent_obs_ind.size()));
        }
        const SectorModel model(input, decomposition);
        expect(SectorPassPlan::algebraic_support(model).inferred() == 0, "canonical lift model factors through X");
        const SectorGraph& g = model.sector(0);
        const std::size_t N = static_cast<std::size_t>(model.parent_count());
        const auto group_bits = [&](const std::vector<std::uint8_t>& f) {
            std::vector<std::uint8_t> u(static_cast<std::size_t>(g.columns), 0U);
            for (std::size_t a = 0; a < u.size(); ++a)
                for (int k = g.group_parent_ptr[a]; k < g.group_parent_ptr[a + 1]; ++k)
                    u[a] ^= f[static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(k)])];
            return u;
        };
        const auto sector_detectors = [&](const std::vector<std::uint8_t>& f) {
            std::vector<std::uint8_t> out;
            for (int r = 0; r < g.rows; ++r) {
                const int d = g.detector_of_row[static_cast<std::size_t>(r)];
                std::uint8_t acc = 0;
                for (int e = model.det_parent_ptr()[static_cast<std::size_t>(d)]; e < model.det_parent_ptr()[static_cast<std::size_t>(d) + 1]; ++e)
                    acc ^= f[static_cast<std::size_t>(model.det_parent_ind()[static_cast<std::size_t>(e)])];
                out.push_back(acc);
            }
            return out;
        };
        std::vector<std::uint8_t> f0(N), drawn(N), want(2), got(2);
        for (std::size_t j = 0; j < N; ++j) f0[j] = model.llr()[j] < 0.0;
        const auto base = group_bits(f0);
        int flipped = 0;
        for (int trial = 0; trial < 200; ++trial) {
            for (auto& bit : drawn) bit = static_cast<std::uint8_t>(random() & 1U);
            const auto u = group_bits(drawn);
            std::size_t mismatched = 0;
            const auto f = sector_multipass_reference::canonical_lift(model, 0, u);
            expect(group_bits(f) == u, "canonical lift: A_s f = u_s");
            expect(sector_detectors(f) == sector_detectors(drawn), "canonical lift: H_s f = Hbar_s u_s");
            model.project_logicals(drawn.data(), want.data());
            model.project_logicals(f.data(), got.data());
            expect(got == want, "canonical lift: L f = Lbar u_s");
            for (std::size_t a = 0; a < u.size(); ++a) {
                int changed = -1, count = 0, cheapest = -1;
                for (int k = g.group_parent_ptr[a]; k < g.group_parent_ptr[a + 1]; ++k) {
                    const int j = g.group_parent_ind[static_cast<std::size_t>(k)];
                    if (f[static_cast<std::size_t>(j)] != f0[static_cast<std::size_t>(j)]) changed = j, ++count;
                    const double cost = std::fabs(model.llr()[static_cast<std::size_t>(j)]);
                    const double least = cheapest < 0 ? cost : std::fabs(model.llr()[static_cast<std::size_t>(cheapest)]);
                    if (cheapest < 0 || cost < least || (cost == least && j < cheapest)) cheapest = j;
                }
                expect(u[a] == base[a] ? count == 0 : count == 1 && changed == cheapest,
                        "canonical lift flips the cheapest member of each mismatched group only");
                flipped += count;
                mismatched += u[a] != base[a];
            }
            std::size_t moved = 0;
            for (std::size_t j = 0; j < N; ++j) moved += f[j] != f0[j];
            expect(moved == mismatched, "canonical lift changes no parent outside sector 0's mismatched groups");
        }
        expect(flipped > 0, "canonical lift trials flip members");
    }
}

void test_lift() {
    std::mt19937_64 rng(910);
    for (int rep = 0; rep < 300; ++rep) {
        const int g = 1 + static_cast<int>(rng() % 5);
        const int n = static_cast<int>(rng() % 9);
        std::vector<ldpc::sector_detail::LiftPlan::Endpoints> edges;
        for (int j = 0; j < n; ++j) {
            int a = static_cast<int>(rng() % static_cast<std::uint64_t>(g + 1)) - 1;
            int b = static_cast<int>(rng() % static_cast<std::uint64_t>(g + 1)) - 1;
            if (a == b && a >= 0) b = -1;
            edges.push_back({a, b});
        }
        ldpc::sector_detail::LiftPlan plan(g, edges);
        std::vector<std::uint8_t> u(static_cast<std::size_t>(g)), seed(static_cast<std::size_t>(n)),
            out(static_cast<std::size_t>(n)), scratch(plan.scratch_size());
        for (auto& x : u) x = static_cast<std::uint8_t>(rng() & 1U);
        for (auto& x : seed) x = static_cast<std::uint8_t>(rng() & 1U);
        bool possible = false;
        for (unsigned bits = 0; bits < (1U << n) && !possible; ++bits) {
            std::vector<std::uint8_t> cand(static_cast<std::size_t>(g), 0U);
            for (int j = 0; j < n; ++j) {
                if (!((bits >> j) & 1U)) continue;
                if (edges[static_cast<std::size_t>(j)].a >= 0) cand[static_cast<std::size_t>(edges[static_cast<std::size_t>(j)].a)] ^= 1U;
                if (edges[static_cast<std::size_t>(j)].b >= 0) cand[static_cast<std::size_t>(edges[static_cast<std::size_t>(j)].b)] ^= 1U;
            }
            possible = cand == u;
        }
        const bool got = plan.lift(u.data(), seed.data(), out.data(), scratch.data());
        expect(got == possible, "lift feasibility equals exhaustive search");
        if (got) {
            std::vector<std::uint8_t> cand(static_cast<std::size_t>(g), 0U);
            for (int j = 0; j < n; ++j) {
                if (!out[static_cast<std::size_t>(j)]) continue;
                if (edges[static_cast<std::size_t>(j)].a >= 0) cand[static_cast<std::size_t>(edges[static_cast<std::size_t>(j)].a)] ^= 1U;
                if (edges[static_cast<std::size_t>(j)].b >= 0) cand[static_cast<std::size_t>(edges[static_cast<std::size_t>(j)].b)] ^= 1U;
            }
            expect(cand == u, "lift output satisfies A f = u");
        }
    }
}

// Gathering reads the inverse of original_index, scattering reads original_index: they are exact inverses and publish
// the same vector. Returns the number of fixed input columns.
int check_projection_tables(const SectorModelInput& in, std::mt19937_64& rng, const std::string& label) {
    const SectorModel model(in);
    const std::vector<int> inverse = ldpc::sector_detail::input_to_parent_index(model);
    const auto tables = ldpc::sector_detail::original_parent_tables(model);
    const std::size_t inputs = static_cast<std::size_t>(model.input_parent_count());
    expect(inverse.size() == inputs, label + ": inverse spans the input parent space");
    expect(tables.original_index.size() == static_cast<std::size_t>(model.parent_count()),
            label + ": forward map spans the stochastic parents");
    expect(tables.fixed.size() == inputs, label + ": fixed bits span the input parent space");
    for (int p = 0; p < model.parent_count(); ++p)
        expect(inverse[static_cast<std::size_t>(tables.original_index[static_cast<std::size_t>(p)])] == p,
                label + ": inverse undoes the forward map");
    int mapped = 0;
    for (std::size_t c = 0; c < inputs; ++c) {
        if (inverse[c] < 0) continue;
        ++mapped;
        expect(tables.original_index[static_cast<std::size_t>(inverse[c])] == static_cast<int>(c),
                label + ": forward map undoes the inverse");
    }
    expect(mapped == model.parent_count(), label + ": exactly the stochastic parents are mapped");
    std::vector<std::uint8_t> f(static_cast<std::size_t>(model.parent_count())), gathered(inputs), scattered(inputs);
    for (int trial = 0; trial < 8; ++trial) {
        for (auto& bit : f) bit = static_cast<std::uint8_t>(rng() & 1U);
        for (std::size_t c = 0; c < inputs; ++c)  // the gather form, as project() runs it
            gathered[c] = static_cast<std::uint8_t>(
                inverse[c] < 0 ? tables.fixed[c] : f[static_cast<std::size_t>(inverse[c])]);
        model.expand_to_input(f.data(), scattered.data());  // the scatter form
        expect(gathered == scattered, label + ": gather by inverse equals scatter by forward map");
    }
    return static_cast<int>(inputs) - mapped;
}

void test_projection_tables() {
    std::mt19937_64 rng(90210);
    int models = 1, deterministic = check_projection_tables(reference_model(), rng, "projection tables (reference)");
    for (int trial = 0; trial < 8; ++trial, ++models)  // extremes give the deterministic parents, hence the -1 entries
        deterministic += check_projection_tables(random_model(rng, 10, 24, 2, true), rng, "projection tables (extremes)");
    expect(deterministic > 0, "projection tables: the deterministic -1 branch is exercised");
    std::cout << "  projection tables: " << models << " models, " << deterministic
              << " deterministic input columns\n";
}

template <typename T>
int check_decoder(const SectorModelInput& in, std::shared_ptr<const SectorModel> model,
                  const SectorOptions<T>& opt, const std::vector<std::vector<std::uint8_t>>& syndromes,
                  const std::string& label, std::map<int, int>* routes = nullptr) {
    SectorDecoder<T> dec(model, opt);
    int unresolved = 0;
    for (const auto& s : syndromes) {
        const std::vector<std::uint8_t> bits = dec.decode(s);
        const auto& r = dec.last_result();
        if (routes) (*routes)[static_cast<int>(r.route)] += 1;
        if (r.route == SectorRoute::Unresolved) {
            ++unresolved;
            expect(!r.valid, label + ": unresolved is not valid");
            continue;
        }
        expect(r.valid, label + ": non-unresolved route is valid");
        expect(syndrome_of(in, bits) == s, label + ": published correction proves the syndrome");
        // logical output is the projection of the same correction
        const std::vector<std::uint8_t> lg = dec.decode_logical(s);
        expect(lg == logicals_of(in, bits), label + ": logical output projects the same correction");
        // the reported cost is the configuration cost of the published bits
        double cost = 0.0;
        for (std::size_t j = 0; j < bits.size(); ++j) {
            const double p = in.probabilities[j];
            if (bits[j] && p > 0.0 && p < 1.0) cost += std::log1p(-p) - std::log(p);
        }
        if (r.route != SectorRoute::ZeroSyndrome) {
            expect(std::fabs(cost - r.cost) < 1e-9 * (1.0 + std::fabs(cost)), label + ": reported cost matches");
        }
    }
    return unresolved;
}

struct Problem {
    std::string name;
    SectorModelInput input;
    std::shared_ptr<const SectorModel> model;
    std::vector<std::vector<std::uint8_t>> shots;

    Problem(std::string label, SectorModelInput in, std::vector<std::vector<std::uint8_t>> syndromes)
        : name(std::move(label)), input(std::move(in)), model(std::make_shared<const SectorModel>(input)),
          shots(std::move(syndromes)) {}
};

int team_answers = 0, refill_depths = 0;

// The scalar body with one worker is the reference, and check_decoder proves its answers. The widest table, AVX2's and
// the one-lane tables must publish its rows, logical rows and routes: batches of all shots, of one tile and a shot and of
// one shot, at one and three workers, single shots and path teams.
template <typename T>
void check_routes(const Problem& problem, const SectorOptions<T>& options, const std::string& label, bool refill = false) {
    using Backend = ldpc::runtime::CpuSimdBackend;
    const std::string at = problem.name + ", " + label + (sizeof(T) == 8 ? ", float64" : "");
    const auto& shots = problem.shots;
    check_decoder<T>(problem.input, problem.model, options, shots, at);
    SectorOptions<T> scalar = options;
    scalar.backend_cap = Backend::Scalar;
    SectorDecoder<T> reference(problem.model, scalar);
    std::vector<std::uint8_t> routes, taken;
    const auto rows = batch(reference, shots, 1, &routes, false), logicals = batch(reference, shots, 1, &taken, true);
    const auto counted = reference.counters();
    expect(taken == routes, at + ": the routes of logical rows");
    const auto part = [&](const std::vector<std::uint8_t>& all, std::size_t count) {
        return std::vector<std::uint8_t>(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(all.size() / shots.size() * count));
    };
    for (int table = 0; table < 3 + refill; ++table) {
        SectorOptions<T> vector = options;
        if (table == 1) vector.backend_cap = Backend::Avx2;
        if (table == 2) vector.force_lane_width = 1;
        vector.path_refill = table == 3;
        SectorDecoder<T> decoder(problem.model, vector);
        const std::string here = at + ", " + decoder.kernel_name() + " of " + std::to_string(decoder.lane_width()) + " lanes";
        for (const std::size_t count : {shots.size(), static_cast<std::size_t>(decoder.lane_width()) + 1, std::size_t{1}}) {
            if (count > shots.size()) continue;
            const std::vector<std::vector<std::uint8_t>> some(shots.begin(), shots.begin() + static_cast<std::ptrdiff_t>(count));
            for (const int threads : {1, 3}) {
                expect(batch(decoder, some, threads, &taken, false) == part(rows, count) && taken == part(routes, count),
                       here + ": batch of " + std::to_string(count));
                if (table == 3 && count == shots.size()) {
                    // A refill counts each shot once and does the paths' work once.
                    const auto& c = decoder.counters();
                    expect(c.shots == count && c.path_refill_passes > 0 && c.paths_started == counted.paths_started &&
                               c.sector_repairs == counted.sector_repairs && c.full_fallbacks == counted.full_fallbacks,
                           here + ": the counts of a refill");
                    refill_depths += c.path_refill_passes > 1 &&
                                     c.paths_started < (c.shots - c.zero_syndrome) * static_cast<std::uint64_t>(options.paths);
                }
                expect(batch(decoder, some, threads, &taken, true) == part(logicals, count) && taken == part(routes, count),
                       here + ": logical batch of " + std::to_string(count));
            }
        }
        const std::size_t width = problem.input.probabilities.size();
        for (std::size_t shot = 0; shot < shots.size(); ++shot) {
            for (const int threads : {1, 3}) {
                const auto got = decoder.decode(shots[shot], threads);
                expect(std::equal(got.begin(), got.end(), rows.begin() + static_cast<std::ptrdiff_t>(shot * width)) &&
                           static_cast<std::uint8_t>(decoder.last_result().route) == routes[shot],
                       here + ": one shot, " + std::to_string(threads) + " threads");
                team_answers += decoder.counters().workers_used > 1;
                const auto row = decoder.decode_logical(shots[shot], threads);
                expect(std::equal(row.begin(), row.end(), logicals.begin() + static_cast<std::ptrdiff_t>(shot * row.size())),
                       here + ": one logical shot, " + std::to_string(threads) + " threads");
            }
        }
    }
}

// The settings that change what a decoder computes, on one axis with one rule of the interface.
template <typename T>
void check_settings(const Problem& problem) {
    for (const auto axis : {SectorAxis::Horizontal, SectorAxis::Vertical}) {
        for (const auto rule : {SectorInterfaceRule::Exact, SectorInterfaceRule::MinSum}) {
            const std::string side = std::string(axis == SectorAxis::Vertical ? "vertical" : "horizontal") +
                                     (rule == SectorInterfaceRule::Exact ? ", exact" : ", min-sum");
            const auto run = [&](const std::string& label, auto&& change) {
                SectorOptions<T> o;
                o.axis = axis;
                o.interface_rule = rule;
                o.paths = 3;
                o.passes = 6;
                o.iterations_per_sector = 9;
                change(o);
                check_routes<T>(problem, o, side + ", " + label);
            };
            run("first valid path", [](auto&) {});
            run("every path", [](auto& o) { o.stop_at_first_valid_path = false; });
            run("every path and checkpoint", [](auto& o) { o.stop_at_first_valid_path = o.stop_at_first_valid = false; });
            run("cold", [](auto& o) { o.warm = false; });
            run("Z first", [](auto& o) { o.direction = SectorDirection::ZFirst; });
            run("OSD and the full fallback", [](auto& o) {
                o.repair = SectorRepair::SectorOsd;
                o.fallback = SectorFallback::FullOsd;
            });
            run("layered", [](auto& o) { o.layered = true, o.passes = 3; });
            // Weak paths: shots stay unresolved, or need every kind of repair.
            for (int repair = 0; repair < 3; ++repair) {
                run("weak, repair " + std::to_string(repair), [&](auto& o) {
                    o.passes = 2;
                    o.iterations_per_sector = 1;
                    o.local_check_interval = 0;
                    o.stop_at_first_valid = false;
                    o.repair = repair == 2 ? SectorRepair::SectorLsd : SectorRepair::None;
                    o.fallback = repair == 1 ? SectorFallback::FullLsd : SectorFallback::None;
                });
            }
        }
    }
}

void check_integer_settings(const Problem& problem) {
    using Precision = ldpc::SerialEnsembleMessagePrecision;
    for (const auto& [precision, name, least, most] :
         {std::tuple{Precision::Int16, "int16", 5, 8}, std::tuple{Precision::Int8, "int8", 0, 3}}) {
        for (int setting = 0; setting < 32 * (most - least + 1); ++setting) {
            SectorOptions<float> o;
            o.message_precision = precision;
            o.message_frac_bits = least + setting / 32;
            o.interface_rule = setting & 1 ? SectorInterfaceRule::MinSum : SectorInterfaceRule::Exact;
            o.axis = setting & 2 ? SectorAxis::Vertical : SectorAxis::Horizontal;
            o.warm = setting & 4;
            o.prior_policy = setting & 8 ? ldpc::SectorPriorPolicy::FixedMarginals : ldpc::SectorPriorPolicy::Feedback;
            o.stop_at_first_valid = setting & 16;
            o.stop_at_first_valid_path = !o.stop_at_first_valid;
            o.paths = 3;
            o.passes = o.iterations_per_sector = 6;
            o.layered = true;
            check_routes<float>(problem, o, std::string(name) + ", setting " + std::to_string(setting),
                                o.stop_at_first_valid_path);
        }
    }
    SectorOptions<float> residual;
    residual.message_precision = Precision::Int16;
    residual.repair_prior_residual = true;
    residual.paths = 3;
    check_routes<float>(problem, residual, "int16 with the residual of the priors");
}

void test_routes() {
    std::mt19937_64 rng(4242);
    std::vector<std::vector<std::uint8_t>> every;
    for (unsigned s = 0; s < 16U; ++s) {
        every.emplace_back();
        for (int d = 0; d < 4; ++d) every.back().push_back(static_cast<std::uint8_t>(s >> d & 1U));
    }
    const auto drawn = [&](SectorModelInput in, const std::string& name, int shots) {
        auto syndromes = ldpc_test::samples(in, rng, shots, 1.0);
        return Problem(name, std::move(in), std::move(syndromes));
    };
    const Problem small("the small model", reference_model(), every);
    const Problem random = drawn(random_model(rng, 40, 160, 3, false), "a random model", 37);
    check_settings<float>(small);
    check_settings<float>(random);
    check_settings<double>(random);
    // Priors of 0, of 1 and above one half, repeated targets, a silent parent on an observable, equal costs, and checks
    // of one column.
    for (int trial = 0; trial < 3; ++trial) {
        SectorModelInput in = random_model(rng, 10, 24, 2, true);
        for (std::size_t j = 0; trial == 2 && j < in.probabilities.size(); ++j) {
            in.probabilities[j] = j % 3 == 0 ? 0.1 : in.probabilities[j];
        }
        const Problem extreme = drawn(std::move(in), "extreme priors " + std::to_string(trial), 24);
        check_settings<float>(extreme);
        check_settings<double>(extreme);
    }
    check_integer_settings(drawn(random_model(rng, 10, 28, 2, false), "a dense random model", 40));

    // The exact rule on lanes, also with paths that consume publications beside one of two visits.
    SectorOptions<float> lane;
    lane.exact_math = ldpc::SectorExactMath::Lane;
    lane.interface_rule = SectorInterfaceRule::Exact;
    lane.paths = 3;
    lane.passes = 5;
    check_routes<float>(random, lane, "exact on lanes");
    lane.axis = SectorAxis::Vertical;
    lane.stop_at_first_valid_path = false;
    check_routes<float>(random, lane, "exact on lanes, vertical, every path");
    lane = {};
    lane.exact_math = ldpc::SectorExactMath::Lane;
    lane.interface_rule = SectorInterfaceRule::Exact;
    lane.paths = 2;
    lane.path_visit_options = {{2, 4, 0}, {4, 4, 1}};
    check_routes<float>(random, lane, "exact on lanes, visits of each path");

    expect(refill_depths > 0, "a refill in which paths end at different depths");
#ifdef _OPENMP
    if (ldpc::detail::one_worker_a_core(3) > 1) expect(team_answers > 0, "answers of a path team");
#endif
    if (const char* cap = std::getenv("LDPC_SIMD_BACKEND"); cap != nullptr && std::string(cap) == "scalar") {
        expect(SectorDecoder<float>(random.model, {}).lane_width() == 1, "the process cap withholds every lane table");
        expect(SectorDecoder<double>(random.model, {}).lane_width() == 1, "and those of float64");
    }
}

// Models with few or no parents. An answer is the cheapest correction with the fixed parents' bits, by enumeration, and
// a syndrome that no correction has stays unresolved.
void test_tiny_models() {
    for (const SectorModelInput& in :
         {make_input({}, {}, 0), make_input({}, {}, 2), make_input({}, {0, 1}, 0), make_input({}, {0, 1}, 2),
          make_input({{1.0, {}, {}}, {0.0, {}, {}}}, {}, 0), make_input({{1.0, {0}, {0}}, {0.0, {1}, {1}}}, {0, 1}, 2),
          make_input({{1.0, {0, 1}, {}}, {0.0, {1}, {}}}, {0, 1}, 0), make_input({{.7, {}, {}}, {.1, {}, {}}}, {}, 0),
          make_input({{.7, {}, {0}}, {1.0, {}, {0}}}, {}, 1), make_input({{.1, {0}, {}}, {.2, {1}, {}}}, {0, 1}, 0),
          make_input({{.1, {0}, {}}}, {0, 1}, 0), make_input({{1.0, {0}, {}}, {0.7, {0, 1}, {}}, {0.1, {1}, {}}}, {0, 1}, 1)}) {
        std::map<std::vector<std::uint8_t>, std::pair<double, std::vector<std::uint8_t>>> cheapest;
        const std::size_t parents = in.probabilities.size();
        for (unsigned bits = 0; bits < (1U << parents); ++bits) {
            std::vector<std::uint8_t> candidate;
            double cost = 0.0;
            for (std::size_t j = 0; j < parents; ++j) {
                candidate.push_back(static_cast<std::uint8_t>(bits >> j & 1U));
                cost -= std::log(candidate[j] ? in.probabilities[j] : 1.0 - in.probabilities[j]);
            }
            if (std::isinf(cost)) continue;
            const auto [entry, first] = cheapest.try_emplace(syndrome_of(in, candidate), cost, candidate);
            if (!first) entry->second = std::min(entry->second, {cost, candidate});
        }
        std::vector<std::vector<std::uint8_t>> shots;
        for (unsigned shot = 0; shot < 35; ++shot) {
            shots.emplace_back();
            for (int d = 0; d < in.detector_count; ++d) shots.back().push_back(static_cast<std::uint8_t>(shot >> d & 1U));
        }
        const Problem problem(std::to_string(parents) + " parents, " + std::to_string(in.detector_count) + " detectors", in, shots);
        const auto check = [&]<typename T>(T, int variant) {
            SectorOptions<T> o;
            o.passes = o.iterations_per_sector = 4;
            o.paths = variant < 2 ? 1 : 3;
            o.stop_at_first_valid = false;
            o.stop_at_first_valid_path = variant & 1;
            o.local_check_interval = 0;
            o.axis = variant & 1 ? SectorAxis::Vertical : SectorAxis::Horizontal;
            o.interface_rule = static_cast<SectorInterfaceRule>(variant % 2);
            o.repair = static_cast<SectorRepair>(variant % 3);
            o.fallback = static_cast<SectorFallback>(variant % 3);
            check_routes<T>(problem, o, "variant " + std::to_string(variant));
            SectorDecoder<T> decoder(problem.model, o);
            for (std::size_t shot = 0; shot < (std::size_t{1} << in.detector_count); ++shot) {
                const auto found = cheapest.find(shots[shot]);
                const auto row = decoder.decode(shots[shot]);
                expect(decoder.last_result().valid == (found != cheapest.end()) &&
                           (found == cheapest.end() || row == found->second.second),
                       problem.name + ": the cheapest correction");
                for (std::size_t j = 0; j < parents; ++j) {
                    const double p = in.probabilities[j];
                    expect((p != 0.0 && p != 1.0) || row[j] == (p == 1.0), problem.name + ": a fixed parent");
                }
            }
            expect(batch(decoder, {}, 3, nullptr, false).empty(), problem.name + ": a batch without shots");
        };
        for (int variant = 0; variant < 6; ++variant) check(float{}, variant), check(double{}, variant);
    }
}

void test_model_facts() {
    const SectorModel model(reference_model());
    expect(model.census().mixed_parents == 2 && model.census().stochastic_parents == 6 &&
               model.census().interface_incidences == 8,
           "the census of the small model");
    const auto odd = [](std::initializer_list<double> priors) {  // the probability of an odd number of them
        double p = 0.0;
        for (const double q : priors) p += q - 2.0 * p * q;
        return p;
    };
    const double fired = odd({.1, .15, .12}) + odd({.1, .15, .08}) + odd({.1, .04}) + odd({.15, .06});
    expect(std::abs(model.fired_fraction() - fired / 4.0) < 1e-12, "the part of its detectors a shot fires");
}

// lift_lanes against the byte lift on every lane, on random forests and on fixed ones with known infeasible lanes;
// lane_word and lane_bytes; the tiled route of every width against the scalar body at 1, 7, 15, 16, 17 and 2W + 1
// shots.
void test_lift_lanes() {
    using ldpc::sector_detail::LiftPlan;
    std::mt19937_64 rng(4417);
    std::uint64_t feasible = 0, infeasible = 0;
    const auto check = [&](const LiftPlan& plan, const std::vector<std::uint16_t>& local,
                           const std::vector<std::uint16_t>& seed, const std::string& label) {
        std::vector<std::uint16_t> out(seed.size()), residual(plan.scratch_size());
        const std::uint16_t bad = plan.lift_lanes(local.data(), seed.data(), out.data(), residual.data());
        std::vector<std::uint8_t> u(local.size()), s(seed.size()), f(seed.size()), r(plan.scratch_size());
        for (int l = 0; l < 16; ++l) {
            for (std::size_t g = 0; g < u.size(); ++g) u[g] = static_cast<std::uint8_t>((local[g] >> l) & 1U);
            for (std::size_t j = 0; j < s.size(); ++j) s[j] = static_cast<std::uint8_t>((seed[j] >> l) & 1U);
            const bool ok = plan.lift(u.data(), s.data(), f.data(), r.data());
            expect(ok == !((bad >> l) & 1U), label + ": lane feasibility equals the byte lift");
            if (!ok) { ++infeasible; continue; }
            ++feasible;
            bool same = true;
            for (std::size_t j = 0; j < f.size(); ++j) same &= f[j] == ((out[j] >> l) & 1U);
            expect(same, label + ": a feasible lane's output bits equal the byte lift");
        }
        return bad;
    };
    for (int graph = 0; graph < 400; ++graph) {
        const int groups = graph % 61;
        const int parents = static_cast<int>(rng() % (groups ? 200U : 4U));
        std::vector<LiftPlan::Endpoints> edges;
        for (int j = 0; j < parents; ++j) {
            int a = static_cast<int>(rng() % static_cast<std::uint64_t>(groups + 1)) - 1;
            int b = static_cast<int>(rng() % static_cast<std::uint64_t>(groups + 1)) - 1;
            if (a == b && a >= 0) b = -1;
            edges.push_back({a, b});
        }
        const LiftPlan plan(groups, edges);
        std::vector<std::uint16_t> local(static_cast<std::size_t>(groups)), seed(static_cast<std::size_t>(parents));
        for (int sample = 0; sample < 6; ++sample) {
            for (auto& v : local) v = static_cast<std::uint16_t>(rng());
            for (auto& v : seed) v = sample == 0 ? std::uint16_t(0) : static_cast<std::uint16_t>(rng());
            check(plan, local, seed, "random forest");
        }
    }
    // A closed triangle (an odd local parity is infeasible in exactly its
    // lanes), a boundary-anchored chain (always feasible) and an isolated
    // group (feasible only where its bit is 0), disconnected in one plan.
    const LiftPlan fixed(7, {{0, 1}, {1, 2}, {2, 0}, {-1, 3}, {3, 4}, {4, 5}});
    expect(fixed.closed_components() == 2, "fixed forest: the triangle and the isolated group are closed");
    const std::vector<std::uint16_t> local{0xAAAAU, 0x0F0FU, 0x0F0FU, 0xFFFFU, 0x1234U, 0x8001U, 0x00F0U};
    for (const std::uint16_t s : {std::uint16_t(0), std::uint16_t(0xFFFFU), std::uint16_t(0x5A5AU)}) {
        const std::vector<std::uint16_t> seed(6, s);
        expect(check(fixed, local, seed, "fixed forest") == (0xAAAAU | 0x00F0U),
                "fixed forest: the triangle's odd lanes and the isolated group's set lanes are infeasible");
    }
    expect(feasible > 0 && infeasible > 0, "lane-word lift cases reach both outcomes");
    for (int width = 1; width <= 16; ++width) {
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(width));
        for (int sample = 0; sample < 64; ++sample) {
            std::uint16_t expected = 0;
            for (int l = 0; l < width; ++l) {
                bytes[static_cast<std::size_t>(l)] = static_cast<std::uint8_t>(rng());
                expected = static_cast<std::uint16_t>(expected | ((bytes[static_cast<std::size_t>(l)] & 1U) << l));
            }
            expect(ldpc::sector_detail::lane_word(bytes.data(), width) == expected,
                    "lane_word packs bit 0 of every lane byte");
        }
    }
    {
        std::vector<std::uint16_t> words(37);
        for (auto& v : words) v = static_cast<std::uint16_t>(rng());
        std::vector<std::uint8_t> bytes(words.size());
        bool same = true;
        for (int lane = 0; lane < 16; ++lane) {
            ldpc::sector_detail::lane_bytes(words.data(), words.size(), lane, bytes.data());
            for (std::size_t j = 0; j < words.size(); ++j) same &= bytes[j] == ((words[j] >> lane) & 1U);
        }
        expect(same, "lane_bytes extracts bit `lane` of every word as a 0/1 byte");
    }

    // Negative and fixed priors, cost selection, the K limit, repair between visits, and first-valid selection. Only
    // nonzero syndromes, so k shots are k lanes.
    const SectorModelInput in = random_model(rng, 24, 90, 2, true);
    std::vector<std::vector<std::uint8_t>> shots;
    while (shots.size() < 33) {
        auto s = sample(in, rng);
        if (std::any_of(s.begin(), s.end(), [](std::uint8_t b) { return b != 0; })) shots.push_back(std::move(s));
    }
    ldpc::SectorRewriteOptions rewrites;
    rewrites.max_bicliques = 8;
    const std::shared_ptr<const SectorModel> models[2] = {
        std::make_shared<const SectorModel>(in),
        std::make_shared<const SectorModel>(in, ldpc::SectorDecomposition::Parent, rewrites)};
    std::uint64_t lifted = 0, repaired = 0, tiles = 0;
    unsigned served_widths = 0;
    for (int cfg = 0; cfg < 4; ++cfg) {
        SectorOptions<float> o;
        o.paths = 3;
        o.passes = 5;
        o.iterations_per_sector = 4;
        o.repair = SectorRepair::SectorLsd;
        o.stop_at_first_valid_path = false;
        if (cfg == 1) {
            o.interface_rule = SectorInterfaceRule::Exact;
            o.correction_limit = 2;
            o.stop_at_first_valid = true;
        } else if (cfg == 2) {
            o.intervisit_repair = ldpc::SectorIntervisitRepair::EveryVisit;
            o.local_check_interval = 0;
        } else if (cfg == 3) {
            o.axis = SectorAxis::Vertical;
            o.stop_at_first_valid = o.stop_at_first_valid_path = true;
        }
        const auto& model = models[cfg & 1];
        SectorOptions<float> scalar_options = o;
        scalar_options.force_lane_width = 1;
        SectorDecoder<float> scalar(model, scalar_options);
        for (int width : {4, 8, 16}) {
            SectorOptions<float> wide = o;
            wide.force_lane_width = width;
            std::unique_ptr<SectorDecoder<float>> vec;
            try { vec = std::make_unique<SectorDecoder<float>>(model, wide); }
            catch (const std::exception&) { continue; }  // a width this build, CPU or cap does not serve
            served_widths |= static_cast<unsigned>(width);
            for (std::size_t k : {std::size_t(1), std::size_t(7), std::size_t(15), std::size_t(16), std::size_t(17),
                                  std::size_t(2 * width + 1)}) {
                const std::vector<std::vector<std::uint8_t>> tile(shots.begin(),
                                                                 shots.begin() + static_cast<std::ptrdiff_t>(k));
                std::vector<std::uint8_t> rs, rv;
                const auto expected = batch(scalar, tile, 1, &rs, false);
                const auto sc = scalar.counters();
                const auto actual = batch(*vec, tile, 1, &rv, false);
                const auto vc = vec->counters();
                expect(actual == expected && rv == rs,
                        "tiled lift at width " + std::to_string(width) + ", " + std::to_string(k) +
                        " lanes, cfg " + std::to_string(cfg) + ": bits and routes equal the scalar body");
                expect(vc.candidates_proven == sc.candidates_proven && vc.lift_valid == sc.lift_valid &&
                            vc.threshold_valid == sc.threshold_valid && vc.sector_repairs == sc.sector_repairs &&
                            vc.sector_repair_valid == sc.sector_repair_valid,
                        "tiled lift: candidate, route and repair counts equal the scalar body");
                lifted += vc.lift_valid;
                repaired += vc.sector_repair_valid;
                tiles += vc.tiles;
            }
        }
    }
    if (tiles) expect(lifted > 0 && repaired > 0, "tiled lift cases reach lifted and repaired lanes");
    std::cout << "  lane-word lift: " << feasible << " feasible / " << infeasible << " infeasible lanes; tiled "
              << tiles << " tiles, " << lifted << " lifted, " << repaired << " repaired; tile widths served (mask of 4, 8, 16) "
              << served_widths << "\n";
}

// Two corrections of equal cost that first differ at parent 0. The parents are twins (p = 0.3) with different
// observables. The first checkpoint gives {0, 1}, the feedback one {1, 0}, and selection keeps {0, 1}, the smaller at
// the first difference, on the scalar body and on a tile.
void test_content_tie() {
    const SectorModelInput in = make_input({{.3, {0, 1}, {0}}, {.3, {0, 1}, {1}}}, {0, 1}, 2);
    const auto model = std::make_shared<const SectorModel>(in);
    SectorOptions<float> o;
    o.paths = 1;
    o.passes = 3;
    o.interface_rule = SectorInterfaceRule::MinSum;
    o.repair = SectorRepair::None;
    const std::vector<std::uint8_t> target{1, 1};
    const std::vector<std::uint8_t> smaller{0, 1};
    for (int width : {1, 4, 8, 16}) {
        SectorOptions<float> w = o;
        w.force_lane_width = width;
        std::unique_ptr<SectorDecoder<float>> dec;
        try { dec = std::make_unique<SectorDecoder<float>>(model, w); }
        catch (const std::exception&) { continue; }
        std::vector<std::uint8_t> routes;
        const auto bits = batch(*dec, {target}, 1, &routes, false);
        expect(bits == smaller && dec->counters().candidates_proven == 2,
                "content tie at width " + std::to_string(width) +
                    ": two equal-cost proofs, the first differing parent decides");
        if (width == 1) {
            const auto one = dec->decode(target);
            const auto& meta = dec->last_result();
            expect(one == smaller && meta.cycle == 0 && meta.cost == model->llr()[1] &&
                        model->llr()[0] == model->llr()[1],
                    "content tie: the selected proof is the first checkpoint's, at the twins' common cost");
        }
    }
}

bool certifies(const SectorModel& m, const std::vector<std::uint8_t>& f, const std::vector<std::uint8_t>& s) {
    std::vector<int> fired, parents;
    for (int d = 0; d < m.detector_count(); ++d)
        if (s[static_cast<std::size_t>(d)] & 1U) fired.push_back(d);
    for (int j = 0; j < m.parent_count(); ++j)
        if (f[static_cast<std::size_t>(j)]) parents.push_back(j);
    std::vector<double> y(static_cast<std::size_t>(m.detector_count()));
    const double cost = m.configuration_cost(f.data());
    return m.unique_optimum(s.data(), cost, parents, fired, y.data());
}

// SectorModel::unique_optimum on hand-made cases and against enumeration: where it holds, the cheapest correction is
// unique and is the certified one. Priors are random, equal, one ulp apart, and, where it must never hold, at or above
// one half.
void test_unique_optimum_certificate() {
    // Detector 0 is X, detector 1 is Z.
    const std::vector<std::uint8_t> both{1, 1}, none{0, 0};
    const SectorModel unique(make_input({{.01, {0, 1}, {0}}, {.05, {0}, {}}, {.05, {1}, {}}}, {0, 1}, 1));
    expect(certifies(unique, {1, 0, 0}, both) && !certifies(unique, {0, 1, 1}, both),
            "certificate: the one cheapest correction certifies, a dearer one does not");
    expect(certifies(unique, {0, 0, 0}, none) && !certifies(unique, {1, 1, 1}, none),
            "certificate: on a zero syndrome the zero correction certifies, a nonzero proof of it does not");
    const SectorModel twins(
        make_input({{.01, {0, 1}, {0}}, {.01, {0, 1}, {}}, {.05, {0}, {}}, {.05, {1}, {}}}, {0, 1}, 1));
    expect(!certifies(twins, {1, 0, 0, 0}, both) && !certifies(twins, {0, 1, 0, 0}, both),
            "certificate: two corrections of equal cost certify neither");
    const SectorModel cheaper(make_input({{.05, {0, 1}, {}}, {.2, {0}, {}}, {.2, {1}, {}}}, {0, 1}, 0));
    expect(!certifies(cheaper, {1, 0, 0}, both) && certifies(cheaper, {0, 1, 1}, both),
            "certificate: a cheaper correction elsewhere blocks it, and that one certifies");
    const SectorModel spread(make_input({{.1, {0}, {0}}, {.2, {1}, {}}, {.03, {0, 1}, {}}}, {0, 1}, 1));
    expect(certifies(spread, {0, 0, 1}, both),
            "certificate: the proportional split certifies where the equal split leaves parent 1 above its cost");
    const SectorModel silent(
        make_input({{.01, {0, 1}, {0}}, {.05, {0}, {}}, {.05, {1}, {}}, {.3, {}, {0}}}, {0, 1}, 1));
    expect(!certifies(silent, {1, 0, 0, 1}, both), "certificate: a parent of E on no fired detector blocks it");
    const SectorModel half(
        make_input({{.01, {0, 1}, {0}}, {.05, {0}, {}}, {.05, {1}, {}}, {.5, {1}, {}}}, {0, 1}, 1));
    expect(!certifies(half, {1, 0, 0, 0}, both) && !certifies(half, {0, 0, 0, 0}, none),
            "certificate: a prior at one half disables it");
    // Negative costs: {a} proves D0 alone, but {a, g, h} proves it too, more cheaply; two parents of p = 3/4 on
    // one detector tie at a negative cost; a near-certain parent beside a silent one just below one half; a
    // proportional split of zero over zero.
    const SectorModel signed_priors(make_input({{.9, {0}, {}}, {.9, {1}, {0}}, {.6, {1}, {}}}, {0, 1}, 1));
    expect(!certifies(signed_priors, {1, 0, 0}, {1, 0}),
            "certificate: a correction of negative cost does not certify");
    const SectorModel three_quarters(make_input({{.75, {0}, {0}}, {.75, {0}, {1}}}, {0}, 2));
    expect(!certifies(three_quarters, {1, 0}, {1}) && !certifies(three_quarters, {0, 1}, {1}),
            "certificate: two parents of p = 3/4 tying on one detector certify neither");
    const SectorModel near_one(make_input({{1.0 - 0x1p-20, {0}, {}}, {0.5 - 0x1p-54, {}, {0}}}, {0}, 1));
    expect(!certifies(near_one, {1, 0}, {1}) && !certifies(near_one, {1, 1}, {1}),
            "certificate: a near-certain parent beside a silent near-half one does not certify");
    const SectorModel zero_split(
        make_input({{.25, {0, 1}, {}}, {.9, {2}, {}}, {.5, {0}, {}}, {.5, {1}, {}}}, {0, 1, 0}, 0));
    expect(!certifies(zero_split, {1, 1, 0, 0}, {1, 1, 1}), "certificate: a zero-over-zero split does not certify");
    const SectorModel proportional(make_input({{.1, {0, 1}, {}}, {1.0 / 3, {0}, {}}, {1.0 / 9, {1}, {}}}, {0, 1}, 0));
    expect(certifies(proportional, {1, 0, 0}, both), "certificate: a success by the proportional split alone");
    // The bound's edge: the bound scales with the cheapest prior anywhere in the model, here a parent on a third
    // detector; at p = 1/2 - 2^-40 it falls below J(A) = 4.6 and A no longer certifies, at 1/2 - 2^-10 it does.
    for (const double p : {0.5 - 0x1p-40, 0.5 - 0x1p-10}) {
        const SectorModel edge(
            make_input({{.01, {0, 1}, {0}}, {.05, {0}, {}}, {.05, {1}, {}}, {p, {2}, {}}}, {0, 1, 0}, 1));
        expect(certifies(edge, {1, 0, 0, 0}, {1, 1, 0}) == (p < 0.4999),
                "certificate: the cost bound follows the model's cheapest prior");
    }

    // Ten parents on up to three of six detectors, all 2^10 corrections, scored by the decoder's double sum and by an
    // exact sum (fixed point at 2^-60). The same detectors spread over the largest model with the test switched on
    // answer alike.
    __extension__ using Exact = __int128;
    const auto lambda = [](double p) { return std::log1p(-p) - std::log(p); };
    const double dearer = std::nextafter(lambda(0.05), std::numeric_limits<double>::infinity());
    double near = 0.05;  // the first probability below 0.05 whose prior is exactly one ulp dearer
    for (int step = 0; step < 4096 && lambda(near) != dearer; ++step) near = std::nextafter(near, 0.0);
    expect(lambda(near) == dearer, "certificate: the near prior is one ulp above");
    std::mt19937_64 rng(0xC3271F);
    constexpr int detectors = 6, parents = 10, families = 5;
    const std::vector<std::uint8_t> sectors{0, 1, 0, 1, 0, 1};
    const int apart[] = {0, 63, 64, 130, 131, SectorModel::kUniqueExitMaxDetectors - 1};
    std::vector<std::uint8_t> apart_sectors(static_cast<std::size_t>(SectorModel::kUniqueExitMaxDetectors), 0);
    for (int d = 0; d < detectors; ++d) apart_sectors[static_cast<std::size_t>(apart[d])] = sectors[static_cast<std::size_t>(d)];
    const double far[] = {1e-6, 0.05, 0.3};
    const double signed_p[] = {0.5, 0.6, 0.75};
    std::uint64_t certified[families] = {}, unique_minima = 0, exact_models = 0;
    for (int family = 0; family < families; ++family) {
        for (int trial = 0; trial < 30; ++trial) {
            std::vector<Fault> faults;
            std::vector<std::uint32_t> mask;
            for (int j = 0; j < parents; ++j) {
                Fault fault;
                fault.p = family == 0 ? std::uniform_real_distribution<double>(0.01, 0.3)(rng)
                        : family == 1 ? 0.05
                        : family == 2 ? ((rng() & 1U) ? 0.05 : near)
                        : family == 3 ? (j == trial % parents || j == (trial + 3) % parents ? signed_p[rng() % 3]
                                                                                            : 0.05)
                        : far[rng() % 3];
                std::vector<int> order(detectors);
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), rng);
                fault.dets.assign(order.begin(), order.begin() + 1 + static_cast<std::ptrdiff_t>(rng() % 3));
                if (rng() % 6 == 0) fault.dets.push_back(fault.dets.front());  // cancels: silent or one fewer
                if (rng() & 1U) fault.obs.push_back(0);
                std::uint32_t m = 0;
                for (int d : fault.dets) m ^= 1U << d;
                mask.push_back(m);
                faults.push_back(std::move(fault));
            }
            const SectorModel model(make_input(faults, sectors, 1));
            for (Fault& fault : faults)
                for (int& d : fault.dets) d = apart[d];
            const SectorModel wide(make_input(faults, apart_sectors, 1));
            bool exact_ok = model.parent_count() == parents;
            std::vector<Exact> scaled(parents, 0);
            for (int j = 0; j < parents && exact_ok; ++j) {
                const double v = std::ldexp(model.llr()[static_cast<std::size_t>(j)], 60);
                exact_ok = std::trunc(v) == v && std::fabs(v) < 0x1p100;
                scaled[static_cast<std::size_t>(j)] = static_cast<Exact>(v);
            }
            exact_models += exact_ok;
            std::vector<double> least(1U << detectors, std::numeric_limits<double>::infinity());
            std::vector<int> at_least(1U << detectors, 0), at_exact(1U << detectors, 0);
            std::vector<Exact> exact_least(1U << detectors, 0);
            std::vector<std::uint32_t> syndrome(1U << parents);
            std::vector<double> cost(1U << parents);
            std::vector<Exact> exact(1U << parents, 0);
            std::vector<std::uint8_t> bits(parents);
            for (std::uint32_t x = 0; x < (1U << parents); ++x) {
                syndrome[x] = 0;
                for (int j = 0; j < parents; ++j) {
                    bits[static_cast<std::size_t>(j)] = static_cast<std::uint8_t>((x >> j) & 1U);
                    if ((x >> j) & 1U) {
                        syndrome[x] ^= mask[static_cast<std::size_t>(j)];
                        exact[x] += scaled[static_cast<std::size_t>(j)];
                    }
                }
                const std::uint32_t t = syndrome[x];
                cost[x] = model.configuration_cost(bits.data());
                if (cost[x] < least[t]) {
                    least[t] = cost[x];
                    at_least[t] = 1;
                } else if (cost[x] == least[t]) {
                    ++at_least[t];
                }
                if (!at_exact[t] || exact[x] < exact_least[t]) {
                    exact_least[t] = exact[x];
                    at_exact[t] = 1;
                } else if (exact[x] == exact_least[t]) {
                    ++at_exact[t];
                }
            }
            for (int count : at_least) unique_minima += count == 1;
            std::vector<std::uint8_t> s(detectors), wide_s(apart_sectors.size());
            for (std::uint32_t x = 0; x < (1U << parents); ++x) {
                for (int j = 0; j < parents; ++j)
                    bits[static_cast<std::size_t>(j)] = static_cast<std::uint8_t>((x >> j) & 1U);
                for (int d = 0; d < detectors; ++d)
                    s[static_cast<std::size_t>(d)] = wide_s[static_cast<std::size_t>(apart[d])] =
                        static_cast<std::uint8_t>((syndrome[x] >> d) & 1U);
                const bool holds = certifies(model, bits, s);
                expect(certifies(wide, bits, wide_s) == holds, "certificate: detectors far apart answer as near ones");
                if (!holds) continue;
                ++certified[family];
                const std::uint32_t t = syndrome[x];
                expect(cost[x] == least[t] && at_least[t] == 1 &&
                            (!exact_ok || (exact[x] == exact_least[t] && at_exact[t] == 1)),
                        "certificate: a certified correction is the unique enumerated minimum, in doubles and "
                        "exactly (family " + std::to_string(family) + ")");
            }
        }
    }
    expect(certified[0] > 0 && certified[1] > 0 && certified[2] > 0 && certified[4] > 0,
            "certificate: random, equal, one-ulp-apart and far-dearer priors each certify somewhere");
    expect(certified[3] == 0, "certificate: no model with a prior at or above one half certifies");
    expect(exact_models > 100, "certificate: the exact sums cover most models");
    std::cout << "  unique optimum: certified " << certified[0] << " / " << certified[1] << " / " << certified[2]
              << " / " << certified[4] << " corrections (random / equal / one-ulp / far-dearer priors) of "
              << unique_minima << " unique minima; exact sums on " << exact_models << " models\n";
}

// The exit at a unique optimum publishes what cost selection publishes with correction_limit = paths, and runs fewer
// paths: batches at one and four workers, single shots, float and int16. In two models corrections of equal cost are
// common, and a tie must not end a shot.
void test_unique_optimum_exit() {
    std::mt19937_64 rng(0x0E417);
    SectorModelInput random_in = random_model(rng, 24, 70, 2, false);
    const double levels[] = {0.02, 0.05, 0.1};
    for (double& p : random_in.probabilities) p = levels[rng() % 3];
    constexpr int side = 6;
    std::vector<Fault> edges;
    std::vector<std::uint8_t> checker;
    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            const int d = r * side + c;
            checker.push_back(static_cast<std::uint8_t>((r + c) & 1));
            if (c + 1 < side) edges.push_back({.03, {d, d + 1}, {}});
            if (r + 1 < side) edges.push_back({.03, {d, d + side}, {}});
            if (c == 0) edges.push_back({.03, {d}, {0}});
            if (c + 1 == side) edges.push_back({.03, {d}, {}});
        }
    }
    for (const SectorModelInput& in : {random_in, make_input(edges, checker, 1)}) {
        const auto model = std::make_shared<const SectorModel>(in);
        std::vector<std::vector<std::uint8_t>> shots;
        while (shots.size() < 200) shots.push_back(sample(in, rng));
        for (const auto precision : {ldpc::SerialEnsembleMessagePrecision::Float,
                                     ldpc::SerialEnsembleMessagePrecision::Int16}) {
            SectorOptions<float> o;
            o.paths = 6;
            o.iterations_per_sector = 3;
            o.stop_at_first_valid = true;
            o.stop_at_first_valid_path = false;
            o.interface_rule = SectorInterfaceRule::MinSum;
            o.message_precision = precision;
            SectorOptions<float> every = o;
            every.correction_limit = o.paths;
            SectorDecoder<float> stopping(model, o), complete(model, every);
            const std::string label = precision == ldpc::SerialEnsembleMessagePrecision::Float ? "float" : "int16";
            for (int threads : {1, 4}) {
                std::vector<std::uint8_t> rs, rc;
                expect(batch(stopping, shots, threads, &rs, false) == batch(complete, shots, threads, &rc, false) &&
                            rs == rc,
                        "unique-optimum exit (" + label + "): batch bits and routes equal the complete run at " +
                            std::to_string(threads) + " workers");
                // From six tiles a worker (sector_detail::tiles_run_twice) a batch ends its certified shots too, and runs
                // the first path of the shots that change tiles twice; a smaller one runs every path.
                const auto started = stopping.counters().paths_started, every_path = complete.counters().paths_started;
                const bool twice = stopping.counters().lane_width > 1 && threads == 1;
                expect(twice ? started < every_path : started <= every_path,
                        "unique-optimum exit (" + label + "): the paths a batch starts at " + std::to_string(threads) +
                            " workers");
            }
            std::uint64_t stopped = 0;
            for (const auto& s : shots) {
                for (int threads : {1, 4}) {
                    const std::vector<std::uint8_t> a = stopping.decode(s, threads);
                    const auto ra = stopping.last_result();
                    const std::uint64_t started = stopping.counters().paths_started;
                    const bool team = stopping.counters().workers_used > 1;  // a zero syndrome runs one worker
                    const std::vector<std::uint8_t> b = complete.decode(s, threads);
                    const auto& rb = complete.last_result();
                    expect(a == b && ra.route == rb.route && ra.valid == rb.valid && ra.cost == rb.cost &&
                                ra.path == rb.path && ra.cycle == rb.cycle,
                            "unique-optimum exit (" + label + "): single-shot bits and result equal the complete " +
                                "run at " + std::to_string(threads) + " workers");
                    if (team)
                        expect(started == complete.counters().paths_started,
                                "unique-optimum exit (" + label + "): the path team runs every path");
                    stopped += threads == 1 && started < complete.counters().paths_started;
                }
            }
            expect(stopped > 0, "unique-optimum exit (" + label + "): some single shot ran fewer paths");
        }
    }
    // Priors above one half, fixed parents and a detector-silent parent: nothing certifies, every path runs.
    SectorOptions<float> o;
    o.paths = 6;
    o.stop_at_first_valid = true;
    o.stop_at_first_valid_path = false;
    const SectorModelInput extremes = random_model(rng, 24, 70, 2, true);
    SectorDecoder<float> signed_priors(std::make_shared<const SectorModel>(extremes), o);
    std::vector<std::vector<std::uint8_t>> signed_shots;
    while (signed_shots.size() < 100) signed_shots.push_back(sample(extremes, rng));
    std::vector<std::uint8_t> routes;
    batch(signed_priors, signed_shots, 1, &routes, false);
    expect(signed_priors.model().any_negative_llr() &&
                signed_priors.counters().paths_started == signed_shots.size() * static_cast<std::size_t>(o.paths),
            "unique-optimum exit: a model with a prior above one half runs every path of every shot");
}

// The path team's counts: its members leave them in their workspaces until somebody reads the call's counters.
void test_team_counters() {
    std::mt19937_64 rng(11);
    const SectorModelInput in = random_model(rng, 24, 90, 2, true);  // a prior above one half: every path runs
    SectorOptions<float> o;
    o.paths = 6;
    o.stop_at_first_valid = true;
    o.stop_at_first_valid_path = false;
    using Decoder = SectorDecoder<float>;
    Decoder team(std::make_shared<const SectorModel>(in), o);
    const auto counts = [](const Decoder& decoder) {
        const Decoder::Counters& c = decoder.counters();
        return std::array<std::uint64_t, 6>{c.shots,          c.paths_started, c.paths_skipped,
                                            c.sector_repairs, c.hard_checks,   c.candidates_proven};
    };
    std::vector<std::vector<std::uint8_t>> shots;
    while (shots.size() < 40) {
        shots.push_back(sample(in, rng));
        if (std::count(shots.back().begin(), shots.back().end(), 1) == 0) shots.pop_back();
    }
    std::array<std::uint64_t, 6> sum{}, two{}, last{};
    for (std::size_t shot = 0; shot < shots.size(); ++shot) {
        team.decode(shots[shot], 4);
        last = counts(team);
        expect(last[0] == 1 && last[1] == 6 && last[2] == 0, "team counters: a shot counts every member's path");
        expect(last == counts(team), "team counters: a second read changes nothing");
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += last[i];
        if (shot == 1) two = sum;
    }
    for (const auto& s : shots) team.decode(s, 4);
    expect(counts(team) == last, "team counters: shots nobody read leave no count behind");
    std::vector<std::uint8_t> routes;
    batch(team, shots, 1, &routes, false);
    expect(counts(team)[1] == sum[1], "team counters: a batch after a shot counts its own paths");
    for (const auto& s : shots) team.decode(s, 4);
    bool refused = false;
    try { team.decode(std::vector<std::uint8_t>(1), 4); } catch (const std::exception&) { refused = true; }
    expect(refused && counts(team) == std::array<std::uint64_t, 6>{}, "team counters: a refused call counts nothing");
    // The automatic count runs a few shots in turn on the path team, where the process has the cores for one.
    const std::vector<std::vector<std::uint8_t>> few(shots.begin(), shots.begin() + 2);
    batch(team, few, 0, &routes, false);
    if (team.counters().lane_width == 1)
        expect(counts(team) == two, "team counters: shots in turn on the team add up");
    std::cout << "  team counters: " << (team.counters().lane_width == 1 ? "two shots in turn on " : "tiles on ")
              << team.counters().workers_used << " worker(s)\n";
}

// The order in which a path team starts its paths: the longest first where a shot waits for all of them; where a path
// can end the shot, the lowest paths, those that every shot waits for in front.
void test_team_order() {
    // the times of eight paths, the even ones twice as long, each cut at the end of the first
    const std::vector<std::int64_t> expected{150, 90, 140, 80, 145, 95, 155, 85};
    const struct { int needed, workers; std::vector<int> want; } cases[] = {
        {0, 8, {6, 0, 4, 2, 5, 1, 7, 3}}, {0, 4, {6, 0, 4, 2, 5, 1, 7, 3}},
        {2, 8, {0, 1, 6, 4, 2, 5, 7, 3}}, {2, 6, {0, 1, 4, 2, 5, 3, 6, 7}}, {2, 4, {0, 1, 2, 3, 4, 5, 6, 7}},
        {2, 2, {0, 1, 2, 3, 4, 5, 6, 7}}, {1, 4, {0, 2, 1, 3, 4, 5, 6, 7}}, {3, 2, {0, 1, 2, 3, 4, 5, 6, 7}},
        {8, 8, {0, 1, 2, 3, 4, 5, 6, 7}},
    };
    for (const auto& c : cases) {
        std::vector<int> order;
        ldpc::sector_detail::order_team_paths(expected, c.needed, c.workers, order);
        expect(order == c.want, "the order of a team of " + std::to_string(c.workers) + " whose shots wait for " +
                                     std::to_string(c.needed) + " paths");
    }
    std::cout << "  team order: " << std::size(cases) << " teams\n";
}

// Apple silicon: a team whose shots a path can end starts with its lowest paths, whatever their times, and publishes
// the one-worker answer.
void test_first_deal() {
#if defined(__APPLE__) && defined(__aarch64__) && defined(_OPENMP)
    std::mt19937_64 rng(31);
    const SectorModelInput in = random_model(rng, 40, 160, 1, false);
    const auto model = std::make_shared<const SectorModel>(in);
    for (const bool votes : {true, false}) {
        SectorOptions<float> o;
        o.message_precision = ldpc::SerialEnsembleMessagePrecision::Int16;
        o.paths = 8;
        o.stop_at_first_valid = o.stop_at_first_valid_path = !votes;
        o.commit_votes = votes ? 2 : 0;
        SectorDecoder<float> team(model, o), one(model, o);
        for (const int workers : {2, 3, 4, 2}) {
            bool lowest = true;
            int deals = 0;
            for (int shot = 0; shot < 3 * 64; ++shot) {
                const auto s = sample(in, rng);
                ldpc::sector_split_seam::first_dealt.store(0U);
                expect(team.decode(s, workers) == one.decode(s, 1), "a team's first deal gives the one-worker answer");
                const unsigned dealt = ldpc::sector_split_seam::first_dealt.load();
                if (dealt == 0U) continue;  // a shot that needs no team
                ++deals;
                lowest = lowest && dealt == (1U << team.counters().workers_used) - 1U;
            }
            expect(lowest && deals > 0, std::string(votes ? "votes" : "first valid path") + ": a team of " +
                                             std::to_string(workers) + " starts with its lowest paths (" +
                                             std::to_string(deals) + " deals)");
        }
    }
    std::cout << "  first deal: a team starts with its lowest paths where one can end the shot\n";
#endif
}

// Apple silicon: the paths of short shots run on the fast cores alone, those of long shots on all members, with the
// answer of one worker. The limit is 80 us for all paths; a debug build has no short shot.
void test_short_shot_team() {
#if defined(__APPLE__) && defined(__aarch64__) && defined(_OPENMP)
    const int fast = ldpc::runtime::darwin::fast_level_cpus();
    if (fast < 2 || fast >= 8) return;
    std::mt19937_64 rng(29);
    bool shown = true;
    for (const bool small : {true, false}) {
        SectorModelInput in = small ? random_model(rng, 8, 16, 1, false) : random_model(rng, 700, 24000, 1, false);
        if (!small)
            for (double& p : in.probabilities) p *= 0.01;
        SectorOptions<float> o;
        o.message_precision = ldpc::SerialEnsembleMessagePrecision::Int16;
        o.paths = 8;
        o.stop_at_first_valid = o.stop_at_first_valid_path = false;
        const auto model = std::make_shared<const SectorModel>(in);
        SectorDecoder<float> team(model, o), one(model, o);
        const int want = small ? fast : 8;
        // The width follows the paths' measured times, so a loaded machine can take a few sorts to settle on it.
        bool settled = false;
        std::vector<double> alone_us;
        for (int shot = 0; shot < 40 * 64 && !settled; ++shot) {
            const auto s = sample(in, rng);
            const auto row = team.decode(s, 8);
            const auto begin = std::chrono::steady_clock::now();
            const auto alone = one.decode(s, 1);
            alone_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count());
            expect(row == alone, "a short shot's team gives the one-worker answer");
            settled = shot >= 64 && team.counters().workers_used == want;
        }
        std::nth_element(alone_us.begin(), alone_us.begin() + std::ssize(alone_us) / 2, alone_us.end());
        if (small && !settled && alone_us[alone_us.size() / 2] >= 20.0) shown = false;
        else expect(settled, small ? "a short shot keeps to the fast cores" : "a long shot takes the whole team");
    }
    std::cout << (shown ? "  short shots run on " + std::to_string(fast) + " workers" : "  no shot is short in this build")
              << ", long ones on 8\n";
#endif
}

// The zero syndromes of a batch take their constant row in one pass: constants of 0, of 1 and mixed (a certain silent
// fault), with a zero in every second shot, in all of them and in none, corrections and observables, packed and padded
// rows, as the one-shot entry gives. A likely silent fault leaves the zero syndromes to the decoder.
void test_batch_zero_rows() {
    for (const int observables : {1, 2}) {
        for (const double silent : {0.1, 0.9, 1.0}) {
            const auto model = std::make_shared<const SectorModel>(make_input(
                {{.1, {0, 1}, {0}}, {.08, {1, 2}, {}}, {.05, {2}, {observables - 1}}, {.07, {0}, {}}, {.06, {1, 3}, {}}, {silent, {}, {0}}},
                {0, 1, 0, 1}, observables));
            SectorDecoder<float> many(model, {}), one(model, {});
            for (const int zeros : {0, 1, 2}) {
                std::vector<std::uint8_t> rows;
                const std::size_t shots = 70, D = 4;
                for (std::size_t i = 0; i < shots; ++i)
                    for (std::size_t d = 0; d < D; ++d)
                        rows.push_back(static_cast<std::uint8_t>(zeros == 2 || (zeros == 1 && i % 2 == 0) ? 0U : (i % 15U + 1U) >> d & 1U));
                for (const bool logical : {false, true}) {
                    const std::size_t width = static_cast<std::size_t>(logical ? observables : 6);
                    for (const std::size_t stride : {width, width + 3U}) {
                        std::vector<std::uint8_t> out(shots * stride, 7U), routes(shots, 99U);
                        many.batch_decode(ldpc::detail::make_syndrome_rows(rows.data(), D, shots, D),
                                          ldpc::detail::make_mutable_rows(out.data(), stride, shots, width), routes.data(), 2, logical);
                        std::size_t zero = 0;
                        bool same = many.counters().shots == shots;
                        for (std::size_t i = 0; i < shots; ++i) {
                            const std::vector<std::uint8_t> shot(rows.begin() + static_cast<std::ptrdiff_t>(i * D),
                                                                 rows.begin() + static_cast<std::ptrdiff_t>((i + 1U) * D));
                            const auto want = logical ? one.decode_logical(shot, 1) : one.decode(shot, 1);
                            const auto at = out.begin() + static_cast<std::ptrdiff_t>(i * stride);
                            same = same && std::equal(want.begin(), want.end(), at) &&
                                   std::all_of(at + static_cast<std::ptrdiff_t>(width), at + static_cast<std::ptrdiff_t>(stride),
                                               [](std::uint8_t v) { return v == 7U; }) &&
                                   routes[i] == static_cast<std::uint8_t>(one.last_result().route);
                            zero += silent != 0.9 && std::count(shot.begin(), shot.end(), 1) == 0;
                        }
                        expect(same && many.counters().zero_syndrome == zero,
                                "a batch's zero syndromes read as the one-shot entry's: observables " + std::to_string(observables) +
                                    ", silent " + std::to_string(silent) + ", zeros " + std::to_string(zeros) + (same ? " count " : " rows ") +
                                    std::to_string(many.counters().zero_syndrome) + " of " + std::to_string(zero));
                    }
                }
            }
        }
    }
}

// Two workers' arrays never share a cache line, however small they are and whatever block lies beside them.
void test_worker_lines() {
    constexpr std::size_t line = ldpc::ensemble_simd::detail::kCacheLineBytes;
    std::vector<ldpc::ensemble_simd::detail::AlignedVector<std::uint8_t>> arrays;
    std::vector<std::unique_ptr<std::uint8_t>> others;
    std::set<std::uintptr_t> lines;
    for (std::size_t size : {1U, 16U, 60U, 130U, 1U, 1U, 200U, 8U}) {
        arrays.emplace_back(size);
        others.push_back(std::make_unique<std::uint8_t>());
        const auto first = reinterpret_cast<std::uintptr_t>(arrays.back().data());
        bool own = first % line == 0;
        for (std::uintptr_t at = first / line; at <= (first + size - 1U) / line; ++at) own = lines.insert(at).second && own;
        expect(own, "an array starts on a cache line of its own");
    }
    for (const auto& other : others)
        expect(!lines.count(reinterpret_cast<std::uintptr_t>(other.get()) / line), "an array ends on a cache line of its own");
}

// Actual sector visits, their fixed work budget, and logical-sector inference.
// Both independent marginals must run before a complete candidate is scored.
void test_pass_plan() {
    const SectorModelInput in = make_input({{.1, {0}, {}}, {.08, {1}, {0}},
                                           {.03, {0, 1}, {0}}}, {0, 1}, 1);
    auto model = std::make_shared<const SectorModel>(in);
    SectorOptions<float> options;
    options.repair = SectorRepair::None;
    options.local_check_interval = 0;
    SectorDecoder<float> decoder(model, options);
    const auto& plan = decoder.pass_plan();
    expect(plan.inferred_sector() == 1, "logical row factors exactly through Z groups");
    const auto& visits = plan.visits();
    expect(visits.size() == 3 && visits[0].sector == 1 && visits[1].sector == 0 && visits[2].sector == 1,
            "default is exactly Z-X-Z for a Z-supported logical");
    expect(visits[0].initial && visits[1].initial && !visits[2].initial,
            "first pair reads independent marginals; the third visit reads fresh evidence");
    expect(visits[0].checkpoint < 0 && visits[1].checkpoint == 0 && visits[2].checkpoint == 1,
            "candidate checkpoints begin only after both sectors ran");
    expect(visits[0].iterations == 3 && visits[1].iterations == 5 && visits[2].iterations == 2,
            "five iterations per sector are distributed, never multiplied by revisits");
    decoder.decode(std::vector<std::uint8_t>{1, 0});
    expect(decoder.counters().passes_run == 3 && decoder.counters().local_visits == 3,
            "default executes all three nonzero-shot visits even when an earlier proof exists");
    expect(decoder.counters().iterations_executed == 10, "fixed SISO budget is ten total iterations across sectors");
    // A rejected call supersedes the previous call's counters.
    for (const auto& rejected : {std::vector<std::uint8_t>{2, 0}, std::vector<std::uint8_t>{1}}) {
        decoder.decode(std::vector<std::uint8_t>{1, 0});
        expect(decoder.counters().shots == 1 && decoder.counters().passes_run == 3, "accepted call publishes counters");
        bool refused = false;
        try { decoder.decode(rejected); } catch (const std::exception&) { refused = true; }
        expect(refused && decoder.counters().shots == 0 && decoder.counters().passes_run == 0,
                "rejected decode resets the last-call counters before validation");
    }
    decoder.decode(std::vector<std::uint8_t>{0, 0});
    expect(decoder.counters().passes_run == 0 && decoder.counters().zero_syndrome == 1,
            "zero-syndrome bypass is explicitly counted without pretend passes");

    for (int count : {2, 3, 4, 5, 7, 8, 11}) {
        SectorOptions<float> o = options;
        o.passes = count;
        o.iterations_per_sector = 7;
        o.paths = 4;
        o.direction = SectorDirection::Alternate;
        SectorDecoder<float> dec(model, o);
        for (int path = 0; path < o.paths; ++path) {
            const auto& v = dec.pass_plan().visits(path);
            expect(static_cast<int>(v.size()) == count, "variable pass count is literal sector visits");
            int budget[2] = {0, 0};
            for (int index = 0; index < count; ++index) {
                expect(v[static_cast<std::size_t>(index)].sector == ((path + index) & 1), "prefix-stable alternating visit order");
                expect(v[static_cast<std::size_t>(index)].iterations >= 1, "every named visit has positive work");
                budget[v[static_cast<std::size_t>(index)].sector] += v[static_cast<std::size_t>(index)].iterations;
            }
            expect(budget[0] == 7 && budget[1] == 7, "pass count leaves each sector's total budget fixed");
        }
    }
    for (int count : {2, 4, 6}) {
        SectorOptions<float> o = options;
        o.passes = count;
        SectorDecoder<float> dec(model, o);
        expect(dec.pass_plan().visits().back().sector == 1,
                "even schedules finish in the inferred logical sector too");
    }
    const SectorModelInput ambiguous = make_input({{.1, {0, 1}, {0}}, {.12, {0, 1}, {}}}, {0, 1}, 1);
    const SectorModel amb(ambiguous);
    const ldpc::SectorPassPlan amb_plan(amb, options);
    expect(amb_plan.inferred_sector() == -1 && amb_plan.first_sector() == 0,
            "mixed logical membership inside a merged group is ambiguous, never guessed by incidence");
    const SectorModel silent(make_input({{.1, {1}, {0}}, {.1, {}, {0}}}, {0, 1}, 1));
    expect(ldpc::SectorPassPlan(silent, options).inferred_sector() == -1,
            "detector-silent logical parents prevent a false sector support claim");
    const auto mixed_only = make_input({{.1, {0, 1}, {0}}, {.2, {0, 2}, {}}}, {0, 1, 1}, 1);
    for (auto decomposition : {ldpc::SectorDecomposition::Compact, ldpc::SectorDecomposition::Parent}) {
        const SectorModel compiled(mixed_only, decomposition);
        const ldpc::SectorPassPlan same_support(compiled, options);
        expect(same_support.inferred_sector() == 1 && same_support.visits().back().sector == 1,
                "canonical logical support and final sector are invariant under decomposition");
    }

    const auto strong_input = make_input({{std::exp(-80.0), {0}, {0}},
                                          {std::exp(-80.0), {0}, {}}, {.49, {1}, {}}}, {0, 1}, 1);
    auto strong_model = std::make_shared<const SectorModel>(strong_input);
    std::vector<std::vector<std::uint8_t>> strong_shots(19);
    for (std::size_t i = 0; i < strong_shots.size(); ++i) {
        strong_shots[i] = {static_cast<std::uint8_t>(i & 1U), static_cast<std::uint8_t>((i >> 1U) & 1U)};
    }
    for (float cap : {80.0f, 1000.0f}) {
        SectorOptions<float> wide = options;
        wide.llr_cap = cap;
        wide.interface_rule = SectorInterfaceRule::Exact;
        SectorOptions<float> scalar = wide;
        scalar.force_lane_width = 1;
        SectorDecoder<float> vector_decoder(strong_model, wide), scalar_decoder(strong_model, scalar);
        std::vector<std::uint8_t> vector_routes, scalar_routes;
        expect(batch(vector_decoder, strong_shots, 3, &vector_routes, false) ==
                    batch(scalar_decoder, strong_shots, 1, &scalar_routes, false) &&
                vector_routes == scalar_routes,
                "construction-bound wide-cap initial and repeated interfaces preserve lane identity");
        check_decoder<float>(strong_input, strong_model, wide, strong_shots, "wide-cap exact interface");
    }
    for (int bad = 0; bad < 2; ++bad) {
        SectorOptions<float> o = options;
        if (bad == 0) o.passes = 12;  // six visits cannot fit a five-iteration total
        if (bad == 1) o.iterations_per_sector = 0;
        bool threw = false;
        try { SectorDecoder<float> rejected(model, o); } catch (const std::exception&) { threw = true; }
        expect(threw, "ambiguous or ineffective visit configurations are refused at construction");
    }

    // Variable-length trajectories retain lane, thread, reset, and complete
    // path identity on a nontrivial correlated model, including partial tiles.
    std::mt19937_64 rng(714);
    const SectorModelInput random = random_model(rng, 14, 35, 2, true);
    auto random_compiled = std::make_shared<const SectorModel>(random);
    std::vector<std::vector<std::uint8_t>> syndromes;
    for (int shot = 0; shot < 19; ++shot) syndromes.push_back(sample(random, rng));
    for (int count : {2, 3, 4, 5, 7, 8}) for (int axis = 0; axis < 2; ++axis) {
        SectorOptions<float> o = options;
        o.passes = count;
        o.iterations_per_sector = 6;
        o.paths = 3;
        o.axis = axis ? SectorAxis::Vertical : SectorAxis::Horizontal;
        o.direction = SectorDirection::Alternate;
        o.stop_at_first_valid_path = false;
        // Two passes are the independent pair, which refuses cold visits.
        o.warm = count == 2 || count % 2 != 0;
        SectorOptions<float> scalar = o;
        scalar.force_lane_width = 1;
        SectorDecoder<float> vector_dec(random_compiled, o), scalar_dec(random_compiled, scalar);
        std::vector<std::uint8_t> vector_routes, scalar_routes;
        const auto vector_bits = batch(vector_dec, syndromes, 3, &vector_routes, false);
        const auto scalar_bits = batch(scalar_dec, syndromes, 1, &scalar_routes, false);
        expect(vector_bits == scalar_bits && vector_routes == scalar_routes,
                "variable passes preserve scalar/SIMD/worker identity including partial tiles");
        for (std::size_t shot = 0; shot < syndromes.size(); ++shot) {
            const std::vector<std::uint8_t> one = vector_dec.decode(syndromes[shot], 3);
            expect(std::equal(one.begin(), one.end(), vector_bits.begin() + static_cast<std::ptrdiff_t>(shot * one.size())),
                    "variable passes preserve complete-path parallel identity and workspace reset");
        }
    }
}

void test_path_support() {
    using namespace ldpc;
    using Support = sector_detail::PathSupport;
    // All pairs of words three bits longer than the head include equal contents, proper prefixes, a difference at the
    // last head entry and differences and prefixes past it. A row takes a longer correction's place first, so its
    // storage holds stale entries. The flips give each word: every index once, and those outside it once more.
    constexpr int width = Support::kHead + 3, step = 700;
    constexpr unsigned end = 1U << width;
    std::vector<Support> rows(end);
    sector_detail::FlipSet flips;
    flips.resize(width * step);
    std::vector<int> longest;
    for (int j = 0; j < width; ++j) longest.push_back(step * j);
    for (unsigned word = 0; word < end; ++word) {
        std::vector<int> want, taken(width);
        for (int j = width; j-- > 0;) flips.flip(step * j);
        for (int j = 0; j < width; ++j)
            if ((word >> (width - 1 - j)) & 1U) want.push_back(step * j);
            else flips.flip(step * j);
        rows[word].assign(longest);
        rows[word].assign(flips.take(taken.data()));
        expect(std::ranges::equal(rows[word].parents(), want), "a kept correction lists the flips left set");
    }
    for (unsigned a = 0; a < end; ++a)
        for (unsigned b = 0; b < end; ++b)
            expect(sector_detail::precedes(rows[a].parents(), rows[b].parents()) == (a < b), "the lists keep the byte tie order");

    // Alternate a competing zero seed, short and long corrections on one
    // retained team. The sequential decoder always compares full rows.
    std::mt19937_64 rng(0xcad3);
    auto input = random_model(rng, 68, 713, 1, false);
    input.probabilities.front() = 0.75;
    auto model = std::make_shared<const SectorModel>(input);
    SectorOptions<float> o;
    o.paths = 4;
    o.stop_at_first_valid_path = false;
    SectorDecoder<float> team(model, o), serial(model, o);
    for (int trial = 0; trial < 72; ++trial) {
        auto shot = sample(input, rng);
        if (trial % 3 == 0) shot = model->syndrome_shift();
        if (trial % 3 == 1) {
            std::vector<std::uint8_t> bits(input.probabilities.size());
            bits[0] = bits[static_cast<std::size_t>(trial)] = 1U;
            shot = syndrome_of(input, bits);
        }
        const auto want = serial.decode(shot, 1);
        const auto got = team.decode(shot, 3);
        const auto& r = serial.last_result();
        const auto& g = team.last_result();
        expect(got == want && g.route == r.route && g.path == r.path && g.cycle == r.cycle && g.cost == r.cost,
                "the path team's merge agrees with serial selection");
    }
}

// The same local syndrome can occur on shots with different opposite projections,
// logical labels and winners. Alternate full rows, thread counts and readout modes
// and compare against a scalar owner which always runs the iterations.
void test_marginal_table() {
    using namespace ldpc;
    std::mt19937_64 rng(0x51c011);
    using Backend = runtime::CpuSimdBackend;
    auto input = random_model(rng, 36, 135, 1, false);
    // An observable equal to detector 0 factors through the first sector.
    input.parent_obs_ptr = {0};
    input.parent_obs_ind.clear();
    for (std::size_t j = 0; j < input.probabilities.size(); ++j) {
        for (int k = input.parent_det_ptr[j]; k < input.parent_det_ptr[j + 1]; ++k)
            if (input.parent_det_ind[static_cast<std::size_t>(k)] == 0) input.parent_obs_ind.push_back(0);
        input.parent_obs_ptr.push_back(static_cast<int>(input.parent_obs_ind.size()));
    }
    const auto unshifted = std::make_shared<const SectorModel>(input);
    input.probabilities.front() = 1.0;  // deterministic shift on the all-feedback path
    auto model = std::make_shared<const SectorModel>(input);
    std::vector<std::vector<std::uint8_t>> shots;
    for (std::size_t j = 1; j < 34; ++j) {
        std::vector<std::uint8_t> bits(input.probabilities.size());
        bits[0] = bits[j] = 1U;
        shots.push_back(syndrome_of(input, bits));
        shots.push_back(sample(input, rng));  // also exercise misses
    }
    for (int trial = 0; trial < 4; ++trial) {
        SectorOptions<float> o;
        o.message_precision = SerialEnsembleMessagePrecision::Int16;
        o.message_frac_bits = 5 + trial;
        o.paths = 4;
        o.direction = SectorDirection::Alternate;
        o.iterations_per_pass = {1, 2, 4};
        o.min_sum_normalization = 0.875F;
        o.llr_history = trial & 1 ? LlrHistoryMode::Final : LlrHistoryMode::RoundMinimum;
        o.stop_at_first_valid = trial < 2;
        o.stop_at_first_valid_path = false;
        o.local_check_interval = trial % 3;
        const bool mixed = trial >= 2;
        for (int p = 0; p < o.paths; ++p)
            o.path_exchanges.push_back({mixed && p % 2 ? SectorPriorPolicy::HardReweight : SectorPriorPolicy::Feedback,
                                        SectorInterfaceRule::Exact, true, 0.75});
        const auto& problem = mixed ? unshifted : model;
        SectorDecoder<float> decoder(problem, o);
        const auto cap = o.backend_cap;
        o.backend_cap = Backend::Scalar;
        SectorDecoder<float> reference(problem, o);
        std::uint64_t reused = 0;
        for (int threads : {1, 4, 2, 1}) {
            std::shuffle(shots.begin(), shots.end(), rng);
            for (const auto& shot : shots) {
                const auto want = reference.decode(shot, threads);
                const auto& r = reference.last_result();
                const auto got = decoder.decode(shot, threads);
                const auto& g = decoder.last_result();
                const auto &c = decoder.counters(), &w = reference.counters();
                // An unresolved shot runs its last path once more where another worker ran it.
                const bool work = c.paths_rederived != w.paths_rederived ||
                    (c.sector_repairs == w.sector_repairs && c.iterations_executed == w.iterations_executed &&
                     c.local_edge_iterations == w.local_edge_iterations);
                expect(got == want && g.route == r.route && g.valid == r.valid && g.cost == r.cost &&
                            g.path == r.path && g.cycle == r.cycle && work,
                        "marginal table preserves the scalar correction, path, checkpoint and work");
                expect(w.reused_iterations == 0 && c.reused_iterations <= c.iterations_executed &&
                            c.reused_edge_iterations <= c.local_edge_iterations,
                        "only a subset of vector-table iterations can be reused");
                reused += c.reused_iterations;
                expect(decoder.decode_logical(shot, threads) == reference.decode_logical(shot, threads),
                        "logical projection is evaluated on each call");
            }
        }
        const bool vector = std::string(decoder.single_kernel_name()).find("scalar") == std::string::npos;
        if (vector) expect(reused > 0, "the projected column cases exercise the marginal table");
        // The workers of a batch that deals whole shots fill one table at the same time: a fresh owner for each count, on
        // the layered order, whose one shot fills the lanes, with batches too small for a team's tiles.
        std::uint64_t batch_reused = 0;
        o.layered = true;
        SectorDecoder<float> layered(problem, o);
        o.backend_cap = cap;
        for (int threads : {1, 2, 4}) {
            SectorDecoder<float> owner(problem, o);
            for (std::size_t first = 0, round = 0; round < 6; first = (first + 11) % (shots.size() - 30), ++round) {
                const std::vector<std::vector<std::uint8_t>> part(shots.begin() + static_cast<std::ptrdiff_t>(first),
                                                                  shots.begin() + static_cast<std::ptrdiff_t>(first + 30));
                std::vector<std::uint8_t> routes, want_routes;
                const auto got = batch(owner, part, threads, &routes, false);
                const bool whole = owner.counters().lane_width == 1;
                if (whole) batch_reused += owner.counters().reused_iterations;
                expect(got == batch(layered, part, 1, &want_routes, false) && routes == want_routes,
                        "whole shots that share the marginal table publish the scalar rows");
                expect(!whole || !vector || owner.counters().reused_iterations <= owner.counters().iterations_executed,
                        "only a subset of a batch's iterations can be reused");
            }
        }
        if (vector && ldpc::detail::smt_worker_count(2, 0) > 1) {
            expect(batch_reused > 0, "the whole shots of a batch reuse the marginal table");
        }
        std::cout << "  marginal table f" << o.message_frac_bits << ": " << reused << " iterations reused, " << batch_reused
                  << " in batches\n";
    }

    // Every row of the packed key, including bit 63. The next row and a
    // small-row model with too many path states must decline before allocation.
    SectorOptions<float> o;
    o.stop_at_first_valid_path = false;
    o.message_precision = SerialEnsembleMessagePrecision::Int16;
    o.llr_history = LlrHistoryMode::RoundMinimum;
    o.paths = 2;
    for (int rows : {64, 65}) {
        std::vector<Fault> faults;
        std::vector<std::uint8_t> labels;
        for (int j = 0; j < 2 * rows; ++j) {
            labels.push_back(static_cast<std::uint8_t>(j & 1));
            faults.push_back({0.01, {j}, {}});
        }
        const SectorModel unit(make_input(faults, labels, 0));
        const SectorPassPlan plan(unit, o);
        auto bank = sector_detail::MarginalTable::prepare(unit, plan, o);
        expect(bool(bank) == (rows == 64), "marginal table has a one-word syndrome limit");
        if (!bank) continue;
        std::vector<std::uint8_t> row(64);
        const int budget = plan.visits(0).front().iterations;
        const auto sector = static_cast<std::size_t>(plan.visits(0).front().sector);
        const auto find = [&](int path, int iterations) {
            return bank[sector].find(sector_detail::MarginalTable::pack(row.data(), rows), path, iterations);
        };
        const auto zero = find(0, budget);
        expect(bool(zero), "the zero projection has its own entry");
        expect(!find(0, budget + 1), "a different visit budget misses");
        expect(find(1, budget).status != zero.status, "paths never alias");
        for (std::size_t j = 0; j < row.size(); ++j) {
            row[j] = 1U;
            expect(bank[sector].columns()[j] == (UINT64_C(1) << j), "unit column has one packed row");
            auto slot = find(0, budget);
            expect(slot && slot.status != zero.status && !slot.ready(), "distinct projected columns never alias");
            *slot.status = 2;
            row[j] = 0U;
        }
        row.front() = row.back() = 1U;
        expect(!find(0, budget), "a multi-column syndrome misses this table");
    }
    o.path_axes = {SectorAxis::Horizontal, SectorAxis::Vertical};
    const SectorPassPlan mixed_plan(*model, o);
    expect(!sector_detail::MarginalTable::prepare(*model, mixed_plan, o), "a mixed-axis cohort declines reuse");
    o.path_axes.clear();
    o.paths = 64;
    const SectorModel large(random_model(rng, 100, 880, 2, false));
    const SectorPassPlan plan(large, o);
    expect(!sector_detail::MarginalTable::prepare(large, plan, o),
            "aggregate table budget covers all paths and both sectors");
}

void test_graph_work_counters() {
    // Compact X has one edge/group; Z has three edges in two groups.
    // Equal sector budgets therefore require a weighted graph-work count.
    const auto input = make_input({{.1, {0, 1}, {}}, {.2, {0, 2, 3}, {}}}, {0, 1, 1, 1}, 0);
    auto model = std::make_shared<const SectorModel>(input);
    expect(model->local_graph(0).edge_count == 1 && model->local_graph(1).edge_count == 3 &&
            model->sector(0).columns == 1 && model->sector(1).columns == 2,
            "graph-work fixture has unequal sector edges and factor counts");
    const std::vector<std::uint8_t> syndrome{1, 1, 0, 0};
    for (auto rule : {SectorInterfaceRule::Exact, SectorInterfaceRule::MinSum}) {
        for (int passes : {2, 3, 5}) {
            SectorOptions<float> options;
            options.repair = SectorRepair::None;
            options.interface_rule = rule;
            options.direction = SectorDirection::XFirst;
            options.passes = passes;
            options.iterations_per_sector = 7;
            options.local_check_interval = 0;
            SectorDecoder<float> decoder(model, options);
            // The scalar table publishes every group of every visit; a vector table defers a float single shot's
            // publications to their readers (SectorDecoder::defers_float_publication), which changes no local work.
            auto every_group = options;
            every_group.backend_cap = ldpc::runtime::CpuSimdBackend::Scalar;
            SectorDecoder<float> eager(model, every_group);
            eager.decode(syndrome);
            const auto one = eager.counters();
            const std::uint64_t groups = static_cast<std::uint64_t>((passes + 1) / 2 + 2 * (passes / 2));
            expect(one.iterations_executed == 14 && one.local_edge_iterations == 28 &&
                    one.interface_group_publications == groups,
                    "weighted edge work and factor publications cover initial and repeated visits");
            expect(decoder.decode(syndrome) == eager.decode(syndrome) && decoder.counters().iterations_executed == 14 &&
                        decoder.counters().local_edge_iterations == 28,
                    "a deferred publication changes no answer and no local work");
            auto accumulated = one;
            accumulated.accumulate(one);
            expect(accumulated.local_edge_iterations == 56 && accumulated.interface_group_publications == 2 * groups,
                    "graph-work counters accumulate with worker counters");
            accumulated.reset();
            expect(accumulated.local_edge_iterations == 0 && accumulated.interface_group_publications == 0,
                    "graph-work counter reset clears both work units");

            // One full tile and one partial tile count as two tile traversals,
            // independent of lane width; the appended zero shot occupies none.
            std::vector<std::vector<std::uint8_t>> shots(static_cast<std::size_t>(decoder.lane_width()) + 1, syndrome);
            shots.push_back(std::vector<std::uint8_t>(4, 0U));
            std::vector<std::uint8_t> routes;
            batch(decoder, shots, 2, &routes, false);
            expect(decoder.counters().tiles == 2 && decoder.counters().local_edge_iterations == 56 &&
                    decoder.counters().interface_group_publications == 2 * groups,
                    "tile work is accumulated across workers without lane or zero-shot multiplication");
            decoder.decode(std::vector<std::uint8_t>(4, 0U));
            expect(decoder.counters().local_edge_iterations == 0 && decoder.counters().interface_group_publications == 0,
                    "zero-syndrome bypass resets graph work without reporting unexecuted visits");
        }
    }
    SectorOptions<float> early;
    early.repair = SectorRepair::None;
    early.direction = SectorDirection::XFirst;
    early.local_check_interval = 1;
    early.backend_cap = ldpc::runtime::CpuSimdBackend::Scalar;  // every group of every visit, as above
    SectorDecoder<float> decoder(model, early);
    decoder.decode(syndrome);
    expect(decoder.counters().iterations_executed == 3 && decoder.counters().local_edge_iterations == 5 &&
            decoder.counters().interface_group_publications == 4,
            "local convergence counts only executed edge iterations while all three visits publish");
}

void test_shared_terminal_pool() {
    const auto input = reference_model();
    auto model = std::make_shared<const SectorModel>(input);
    SectorOptions<float> options;
    options.paths = 4;
    options.repair = SectorRepair::SectorLsd;
    SectorDecoder<float> decoder(model, options);
    expect(decoder.terminal_pool_size() == 0, "configured solver owner needs no additional pool slot");
    decoder.decode(std::vector<std::uint8_t>{0, 0, 0, 0}, 64);
    expect(decoder.terminal_pool_size() == 0, "zero-syndrome call does not allocate a terminal worker team");
    std::vector<std::vector<std::uint8_t>> syndromes(64, {1, 0, 1, 0});
    std::vector<std::uint8_t> routes;
    const auto expected = batch(decoder, syndromes, 4, &routes, false);
    const int retained = decoder.terminal_pool_size();
    expect(decoder.counters().workers_used <= decoder.worker_cap(), "batch team obeys frozen hardware budget");
    expect(static_cast<std::size_t>(retained) * decoder.terminal_slot_byte_ceiling() <=
                ldpc::runtime::scaled_expensive_worker_pool_budget(
                    retained, 0, decoder.terminal_slot_byte_ceiling()),
            "complete retained terminal slots fit the configuration ceiling");
    decoder.decode(syndromes[0], 4);
    expect(decoder.terminal_pool_size() == retained,
            "single-shot path team reuses the same terminal pool as SIMD batch workers");
    decoder.decode(syndromes[0], 1);
    const auto serial = batch(decoder, syndromes, 1, &routes, false);
    expect(serial == expected && decoder.terminal_pool_size() == retained,
            "shrinking either route preserves outputs and retains solver capacity");
#ifdef _OPENMP
    bool nested_single = false, nested_batch = false;
#pragma omp parallel num_threads(1)
    {
        decoder.decode(syndromes[0], 64);
        nested_single = decoder.counters().workers_used == 1;
        const auto nested = batch(decoder, syndromes, 64, &routes, false);
        nested_batch = decoder.counters().workers_used == 1 && nested == expected;
    }
    expect(nested_single && nested_batch,
            "a serialised outer OpenMP region still forbids a nested team on both routes");
#endif
    expect(decoder.terminal_pool_size() == retained, "nested calls retain the existing terminal pool");
}

// A simulated share of the repair pool: below one clone the team is the owner alone, two clones give three workers,
// and an exhausted share keeps the clones that exist. Each narrowing names its reason, and the bytes stay.
void test_terminal_pool_narrowing() {
    namespace rt = ldpc::runtime;
    const auto input = reference_model();
    auto model = std::make_shared<const SectorModel>(input);
    SectorOptions<float> options;
    options.paths = 4;
    options.repair = SectorRepair::SectorLsd;
    options.stop_at_first_valid_path = false;  // every path repairs on its own worker's terminal slot
    const std::vector<std::uint8_t> syndrome{1, 0, 1, 0};
    SectorDecoder<float> reference(model, options);
    const std::vector<std::uint8_t> expected = reference.decode(syndrome, 1);
    // The team this host gives a four-path call, at the live share (a slot here costs kilobytes).
    expect(reference.decode(syndrome, 4) == expected && reference.counters().team_narrowing.reason == nullptr,
            "an affordable path team is not narrowed");
    const int team = reference.counters().path_capacity.available;
    std::vector<std::vector<std::uint8_t>> syndromes(64, syndrome);
    std::vector<std::uint8_t> routes;
    const auto expected_batch = batch(reference, syndromes, 1, &routes, false);
    struct Restore {
        ~Restore() { rt::set_memory_share_for_testing(rt::kMemoryShareFromSnapshot); }
    } restore;
    SectorDecoder<float> decoder(model, options);
    const std::size_t slot = decoder.terminal_slot_byte_ceiling();
    expect(slot > 0, "an LSD repair prices its additional terminal slots");
    const auto narrowed = [&](int requested, int admitted, std::size_t budget) {
        const auto& record = decoder.counters().team_narrowing;
        return record.requested == requested && record.admitted == admitted && record.slot_bytes == slot &&
               record.budget_bytes == budget && record.reason != nullptr &&
               std::string(record.reason) == rt::kExpensiveWorkerPoolBudgetDeclineReason &&
               decoder.counters().path_capacity.available == admitted;
    };
    rt::set_memory_share_for_testing(slot - 1);
    expect(decoder.decode(syndrome, 4) == expected, "a narrowed path team publishes the same bytes");
    if (team > 1) {
        expect(narrowed(team, 1, slot - 1) && decoder.terminal_pool_size() == 0,
                "a share below one clone runs the owner alone and says why");
    } else {
        expect(decoder.counters().team_narrowing.reason == nullptr, "a one-worker host narrows nothing");
    }
    expect(batch(decoder, syndromes, 4, &routes, false) == expected_batch,
            "a narrowed batch team publishes the same bytes");
    rt::set_memory_share_for_testing(2 * slot);
    expect(decoder.decode(syndrome, 4) == expected, "a two-clone share publishes the same bytes");
    if (team > 3) {
        expect(narrowed(team, 3, 2 * slot) && decoder.terminal_pool_size() == 2,
                "a share of two clones admits exactly two");
    } else {
        expect(decoder.counters().team_narrowing.reason == nullptr && decoder.terminal_pool_size() == team - 1,
                "a team the share affords is not narrowed");
    }
    const int retained = decoder.terminal_pool_size();
    rt::set_memory_share_for_testing(0);
    expect(decoder.decode(syndrome, retained + 1) == expected &&
                decoder.counters().team_narrowing.reason == nullptr && decoder.terminal_pool_size() == retained,
            "a call within the retained team reads no budget and is not narrowed");
    if (team > retained + 1) {
        expect(decoder.decode(syndrome, 4) == expected && narrowed(team, retained + 1, 0) &&
                    decoder.terminal_pool_size() == retained,
                "an exhausted share keeps the retained prefix and says why the team is narrower");
    }
    rt::set_memory_share_for_testing(rt::kMemoryShareFromSnapshot);
    decoder.decode(std::vector<std::uint8_t>(4, 0U), 4);
    expect(decoder.counters().team_narrowing.reason == nullptr, "a zero-syndrome call publishes no narrowing");
    std::printf("  terminal pool narrowing: team %d, slot %zu B; below one clone -> 1 worker, two clones -> %d, "
                "exhausted share keeps %d retained slot(s)\n", team, slot, std::min(team, 3), retained);
}

// Logical calls write no correction. Logical and correction calls, in turn on one decoder, publish one worker's rows
// and count the same work. More than 64 observables have no packed words. The models hold fixed parents and priors
// above one half.
void test_logical_calls_in_turn() {
    std::mt19937_64 rng(20261219);
    int listed[2] = {0, 0}, repaired = 0, unresolved = 0, seeded = 0, beaten = 0, team = 1;
    for (const int observables : {3, 64, 65, 3, 64, 65}) {
        SectorModelInput in = random_model(rng, 40, 160, observables, true);
        if (observables != 64) in.probabilities.back() = 0.7;
        auto model = std::make_shared<const SectorModel>(in);
        // Parents on an observable are fixed until the logical shift is not zero.
        for (std::size_t j = 0; std::ranges::count(model->logical_shift(), 1U) == 0; ++j) {
            if (in.parent_obs_ptr[j + 1] == in.parent_obs_ptr[j]) continue;
            in.probabilities[j] = 1.0;
            model = std::make_shared<const SectorModel>(in);
        }
        std::vector<std::vector<std::uint8_t>> syn{model->syndrome_shift()};
        for (int k = 0; k < 16; ++k) syn.push_back(sample(in, rng));
        for (std::size_t j = 0; j < 8; ++j) {  // one parent beside the fixed ones has a short proof
            syn.push_back(syn[0]);
            for (int k = in.parent_det_ptr[j]; k < in.parent_det_ptr[j + 1]; ++k)
                syn.back()[static_cast<std::size_t>(in.parent_det_ind[static_cast<std::size_t>(k)])] ^= 1U;
        }
        for (int cfg = 0; cfg < 4; ++cfg) {
            SectorOptions<float> o;
            o.paths = 4;
            o.stop_at_first_valid_path = cfg == 1;
            o.repair = cfg == 3 ? SectorRepair::None : SectorRepair::SectorLsd;
            if (cfg >= 2) {
                o.passes = 2;
                o.iterations_per_sector = 1;
                o.local_check_interval = 0;
            }
            SectorDecoder<float> one(model, o), turns(model, o);
            const std::string at = " (" + std::to_string(observables) + " observables, cfg " + std::to_string(cfg) + ")";
            std::vector<std::uint8_t> rows, logical_rows, routes;
            for (const auto& s : syn) {
                const std::vector<std::uint8_t> bits = one.decode(s, 1), logicals = logicals_of(in, bits);
                const auto want = one.last_result();
                rows.insert(rows.end(), bits.begin(), bits.end());
                logical_rows.insert(logical_rows.end(), logicals.begin(), logicals.end());
                int parents = 0;
                for (std::size_t j = 0; j < bits.size(); ++j) parents += bits[j] && in.probabilities[j] < 1.0;
                if (want.route == SectorRoute::Threshold || want.route == SectorRoute::Lift)
                    ++listed[parents > ldpc::sector_detail::PathSupport::kHead];
                beaten += want.valid && want.route != SectorRoute::ZeroSyndrome && s == model->syndrome_shift();
                repaired += want.route == SectorRoute::SectorRepair;
                unresolved += !want.valid;
                seeded += want.route == SectorRoute::ZeroSyndrome;
                for (const int threads : {2, 8}) {
                    typename SectorDecoder<float>::Counters counted[2];
                    for (int call = 0; call < 6; ++call) {
                        const bool correction = call % 2;
                        const std::vector<std::uint8_t> got =
                            call / 2 == 1 ? batch(turns, {s}, threads, &routes, !correction)
                            : correction  ? turns.decode(s, threads)
                                          : turns.decode_logical(ldpc::detail::SyndromeView(s.data(), s.size()), threads);
                        expect(got == (correction ? bits : logicals), "logical calls in turn: one worker's row" + at);
                        const auto& result = turns.last_result();
                        expect(result.route == want.route && result.valid == want.valid && result.path == want.path &&
                                    result.cycle == want.cycle && std::memcmp(&result.cost, &want.cost, sizeof(double)) == 0,
                                "logical calls in turn: one worker's result" + at);
                        counted[correction] = turns.counters();
                        team = std::max(team, turns.counters().workers_used);
                    }
                    const auto &l = counted[0], &c = counted[1];
                    // An unresolved shot runs the last path again where the caller did not hold it, so only its passes
                    // and iterations follow the schedule.
                    expect(cfg == 1 || (l.threshold_valid == c.threshold_valid && l.lift_valid == c.lift_valid &&
                                         l.sector_repairs == c.sector_repairs &&
                                         l.sector_repair_routes == c.sector_repair_routes && l.unresolved == c.unresolved &&
                                         l.paths_started == c.paths_started &&
                                         (!want.valid || (l.passes_run == c.passes_run &&
                                                          l.iterations_executed == c.iterations_executed &&
                                                          l.candidates_proven == c.candidates_proven))),
                            "logical calls in turn: a logical call counts a correction call's work" + at);
                }
            }
            // The small automatic batch runs its shots on the same team.
            for (std::size_t i = 0; i + 2 <= syn.size(); i += 2)
                for (const bool logical : {true, false}) {
                    const auto& all = logical ? logical_rows : rows;
                    const auto width = static_cast<std::ptrdiff_t>(all.size() / syn.size());
                    const auto first = static_cast<std::ptrdiff_t>(i) * width;
                    expect(batch(turns, {syn[i], syn[i + 1]}, 0, &routes, logical) ==
                                std::vector<std::uint8_t>(all.begin() + first, all.begin() + first + 2 * width),
                            "logical calls in turn: the small automatic batch" + at);
                }
        }
    }
    expect(listed[0] > 0 && listed[1] > 0 && repaired > 0 && unresolved > 0 && seeded > 0 && beaten > 0,
            "logical calls in turn: every kind of answer is reached");
    std::cout << "  logical and correction calls in turn: " << listed[0] << " short and " << listed[1] << " long proofs, "
              << repaired << " repaired, " << unresolved << " unresolved and " << seeded << " seeded answers, " << beaten
              << " seeds beaten, up to " << team << " workers\n";
}

// One populated sector, each group a parent in another order, or one group a pair of parents. A silent detector with a
// parent of its own changes no decision and gives the reference two sectors.
void test_single_sector() {
    using namespace ldpc;
    std::vector<std::vector<std::uint8_t>> shots, silent;
    for (int i = 0; i < 67; ++i) {
        auto& row = shots.emplace_back();
        for (int bit = 0; bit < 6; ++bit) row.push_back(static_cast<std::uint8_t>(((i * 37) >> bit) & 1));
        silent.push_back(row), silent.back().push_back(0);
    }
    for (std::uint8_t s = 0; s < 2; ++s)
    for (int kind : {0, 1, 2})
    for (bool logical : {false, true}) {
        std::vector<std::uint8_t> labels(6, s);
        std::vector<Fault> faults{{.18, {3, 4}, {0}}, {.5, {0, 2}, {}}, {.12, {1, 4}, {}},
                                  {.07, {1, 2}, {0}}, {.08, {3}, {}}, {.2, {2, 3}, {}}, {.08, {0}, {}}};
        // Just above a half step at six fractional bits the parent code rounds up, the float marginal to the even one.
        if (kind == 1) faults.front().p = 1.0 / (1.0 + std::exp(2.0078125 + 1e-10));
        if (kind == 2) faults.push_back({.04, {3, 4}, {0}});
        const auto model = std::make_shared<const SectorModel>(make_input(faults, labels, 1));
        faults.push_back({.001, {6}, {}}), labels.push_back(static_cast<std::uint8_t>(1 - s));
        const auto reference = std::make_shared<const SectorModel>(make_input(faults, labels, 1));
        SectorOptions<float> o;
        o.paths = 8;
        o.layered = true;
        o.min_sum_normalization = .875f;
        o.iterations_per_pass = {1, 2, 4};
        o.message_precision = SerialEnsembleMessagePrecision::Int16;
        o.message_frac_bits = 6;
        o.llr_history = LlrHistoryMode::RoundMinimum;
        o.stop_at_first_valid = true;
        o.stop_at_first_valid_path = false;
        if (logical) o.proof = SectorProof::LogicalSector;
        for (int k = 0; k < o.paths; ++k)
            o.path_exchanges.push_back({k % 2 ? SectorPriorPolicy::HardReweight : SectorPriorPolicy::Feedback});
        SectorDecoder<float> decoder(model, o), oracle(reference, o);
        std::vector<std::uint8_t> expected, routes, actual_routes;
        for (std::size_t i = 0; i < shots.size(); ++i) {
            const auto& want = logical ? oracle.decode_logical(silent[i], 1) : oracle.decode(silent[i], 1);
            const auto& got = logical ? decoder.decode_logical(shots[i], 1) : decoder.decode(shots[i], 1);
            const auto &r = oracle.last_result(), &a = decoder.last_result();
            expect(std::equal(got.begin(), got.end(), want.begin()) && a.valid == r.valid && a.route == r.route &&
                        a.cost == r.cost && a.path == r.path && a.cycle == r.cycle &&
                        decoder.counters().candidates_proven == oracle.counters().candidates_proven,
                    "permuted groups preserve the cost winner and its certificates");
            expected.insert(expected.end(), want.begin(), want.begin() + static_cast<std::ptrdiff_t>(got.size()));
            routes.push_back(static_cast<std::uint8_t>(r.route));
        }
        expect(batch(decoder, shots, 1, &actual_routes, logical) == expected && actual_routes == routes,
                "permuted groups preserve every lane including the tail");
        batch(oracle, silent, 1, &actual_routes, logical);
        const auto& c = decoder.counters();
        expect(c.candidates_proven == oracle.counters().candidates_proven && c.sector_repairs == oracle.counters().sector_repairs,
                "permuted groups preserve proof and repair counts on both sides of the rounding boundary");
        expect(c.feedback_visits && c.sector_repairs && c.unresolved && c.interface_group_publications &&
                    (!logical || c.lift_valid), "permuted groups exercise feedback, lifts, repair and unresolved shots");
    }
}

// One populated sector. The four-cycle needs row repair on four defects,
// detector 5 cannot be satisfied and the singleton's vote follows detector 0
// even on an unresolved shot. Alternate all three cases on the same owner.
void test_first_valid_rows() {
    using namespace ldpc;
    const auto input = make_input({{.1, {0}, {0}}, {.1, {1, 2}, {}}, {.1, {2, 3}, {}},
                                   {.1, {3, 4}, {}}, {.1, {1, 4}, {}}}, {1, 1, 1, 1, 1, 1}, 1);
    const auto model = std::make_shared<const SectorModel>(input);
    const std::vector<std::vector<std::uint8_t>> shots{
        {1, 1, 1, 1, 1, 0}, {0, 0, 0, 0, 0, 1}, {1, 0, 0, 0, 0, 0},
        {1, 0, 0, 0, 0, 1}, {0, 1, 1, 1, 1, 0}, {0, 0, 0, 0, 0, 1}};
    for (bool logical : {false, true})
    for (auto rows : {SerialEnsembleFailureAggregate::Both, SerialEnsembleFailureAggregate::FirstTwo,
                      SerialEnsembleFailureAggregate::Combined}) {
        SectorOptions<float> o;
        o.paths = 3;
        o.iterations_per_pass = {1, 1, 1};
        o.direction = SectorDirection::ZFirst;
        o.message_precision = SerialEnsembleMessagePrecision::Int16;
        o.failure_aggregate = rows;
        if (logical) {
            o.proof = SectorProof::LogicalSector;
            o.llr_history = LlrHistoryMode::RoundMinimum;
        } else {
            o.fallback = SectorFallback::FullLsd;
            o.repair_prior_residual = true;
        }
        auto scalar = o;
        scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
        SectorDecoder<float> oracle(model, scalar), decoder(model, o);
        std::vector<std::uint8_t> expected, routes;
        for (const auto& s : shots) {
            const auto& bits = logical ? oracle.decode_logical(s, 1) : oracle.decode(s, 1);
            const auto& result = oracle.last_result();
            const auto solves = oracle.counters().sector_repairs;
            const auto route = s[5] ? SectorRoute::Unresolved : s[1] ? SectorRoute::SectorRepair : SectorRoute::Threshold;
            expect(result.route == route && bits[0] == s[0], "the singleton vote belongs to this shot");
            if (!logical && result.valid) expect(syndrome_of(input, bits) == s, "one-sector row proves the target");
            if (logical && route == SectorRoute::Threshold)
                expect(oracle.counters().candidates_proven == 7, "both checkpoints count the sector proofs");
            const auto& team = logical ? decoder.decode_logical(s, 3) : decoder.decode(s, 3);
            const auto& actual = decoder.last_result();
            expect(team == bits && actual.route == route && actual.path == result.path && actual.cycle == result.cycle &&
                        actual.valid == result.valid && actual.cost == result.cost && decoder.counters().sector_repairs == solves &&
                        decoder.counters().full_fallbacks == (!logical && s[5]),
                    "first-valid team preserves the row, route and solve counts");
            expected.insert(expected.end(), bits.begin(), bits.end());
            routes.push_back(static_cast<std::uint8_t>(route));
        }
        o.path_refill = true;
        SectorDecoder<float> refill(model, o);
        std::vector<std::uint8_t> actual_routes;
        expect(batch(refill, shots, 1, &actual_routes, logical) == expected && actual_routes == routes,
                "refill sums only the rederived paths of this shot");
    }
}

void test_terminal_stages() {
    std::mt19937_64 rng(99);
    const SectorModelInput in = random_model(rng, 30, 90, 2, false);
    auto model = std::make_shared<const SectorModel>(in);
    std::vector<std::vector<std::uint8_t>> syn;
    for (int k = 0; k < 200; ++k) syn.push_back(sample(in, rng));
    // A weak BP budget makes repairs happen.
    SectorOptions<float> weak;
    weak.passes = 2;
    weak.iterations_per_sector = 1;
    weak.local_check_interval = 0;
    weak.repair = SectorRepair::SectorLsd;
    std::map<int, int> routes;
    check_decoder<float>(in, model, weak, syn, "weak with sector repair", &routes);
    std::cout << "  weak+repair routes: zero " << routes[0] << " thr " << routes[1] << " lift " << routes[2]
              << " repair " << routes[3] << " full " << routes[4] << " unresolved " << routes[5] << "\n";
    expect(routes[3] > 0, "sector repair route reached (non-vacuous)");
    {
        // Cost selection: every failed path is repaired as it runs and the
        // repaired candidates compete; the repair route is reached
        SectorOptions<float> every = weak;
        every.paths = 3;
        every.stop_at_first_valid_path = false;
        std::map<int, int> routes_every;
        SectorDecoder<float> dec(model, every);
        int repaired = 0;
        std::uint64_t solves = 0;
        for (const auto& s : syn) {
            const std::vector<std::uint8_t> bits = dec.decode(s);
            const auto& r = dec.last_result();
            solves += dec.counters().sector_repairs;  // counters are per call
            routes_every[static_cast<int>(r.route)] += 1;
            if (r.route != SectorRoute::Unresolved) {
                expect(syndrome_of(in, bits) == s, "every-path repair: published correction proves the syndrome");
                repaired += r.route == SectorRoute::SectorRepair;
            }
        }
        expect(repaired > 0, "every-path repair route reached (non-vacuous)");
        expect(solves >= static_cast<std::uint64_t>(repaired), "every-path repairs counted");
        // First-valid selection over several paths: the rows repair a shot no
        // path proved, once a row; a shot a path proved solves nothing, and a
        // row-repaired shot reads back path 0.
        for (auto rows : {SerialEnsembleFailureAggregate::Both, SerialEnsembleFailureAggregate::Combined}) {
            SectorOptions<float> fast = every;
            fast.stop_at_first_valid_path = true;
            fast.failure_aggregate = rows;
            SectorDecoder<float> rows_dec(model, fast);
            int row_repaired = 0;
            for (const auto& s : syn) {
                const std::vector<std::uint8_t> bits = rows_dec.decode(s);
                const auto& r = rows_dec.last_result();
                const auto count = rows_dec.counters().sector_repairs;
                const bool by_path = r.route == SectorRoute::ZeroSyndrome || r.route == SectorRoute::Threshold ||
                                     r.route == SectorRoute::Lift;
                expect(!by_path || count == 0, "the row repair solves nothing on a shot a path proved");
                expect(count <= (rows == SerialEnsembleFailureAggregate::Both ? 4U : 2U),
                        "the row repair solves each sector at most once a row");
                if (r.route == SectorRoute::SectorRepair) {
                    ++row_repaired;
                    expect(r.path == 0 && syndrome_of(in, bits) == s,
                            "a row-repaired shot reads back path 0 and proves the syndrome");
                }
            }
            expect(row_repaired > 0, "the row repair route reached (non-vacuous)");
        }
    }
    SectorOptions<float> none = weak;
    none.repair = SectorRepair::None;
    std::map<int, int> routes_none;
    const int unresolved_none = check_decoder<float>(in, model, none, syn, "weak without repair", &routes_none);
    expect(unresolved_none > 0, "no-repair configuration reports Unresolved");
    SectorOptions<float> full = none;
    full.fallback = SectorFallback::FullLsd;
    std::map<int, int> routes_full;
    const int unresolved_full = check_decoder<float>(in, model, full, syn, "weak with full fallback", &routes_full);
    expect(routes_full[4] > 0, "full fallback route reached (non-vacuous)");
    expect(unresolved_full <= unresolved_none, "full fallback does not add failures");
    // Counters name the work.
    {
        SectorDecoder<float> dec(model, weak);
        std::vector<std::uint8_t> r;
        batch(dec, syn, 2, &r, false);
        const auto& c = dec.counters();
        expect(c.shots == syn.size(), "counter shots");
        expect(c.sector_repairs > 0, "counter repairs");
        expect(c.tiles > 0 && c.local_visits > 0 && c.iterations_executed > 0, "counter work");
        expect(c.zero_syndrome + c.threshold_valid + c.lift_valid + c.sector_repair_valid +
                        c.full_fallback_valid + c.unresolved == c.shots, "counter routes partition the shots");
    }
    // An unsatisfiable syndrome: a detector nobody touches.
    {
        SectorModelInput bad = make_input({{0.1, {0}, {}}, {0.1, {1}, {}}}, {0, 1, 0}, 0);
        auto bm = std::make_shared<const SectorModel>(bad);
        SectorOptions<float> o;
        o.fallback = SectorFallback::FullLsd;
        SectorDecoder<float> dec(bm, o);
        dec.decode(std::vector<std::uint8_t>{0, 0, 1});
        expect(dec.last_result().route == SectorRoute::Unresolved, "unsatisfiable syndrome is Unresolved");
        expect(!dec.last_result().valid, "unsatisfiable syndrome is not valid");
        dec.decode(std::vector<std::uint8_t>{1, 1, 0});
        expect(dec.last_result().valid, "satisfiable syndrome on the same model is valid");
    }
    // A model with no stochastic parent (every mechanism deterministic): the
    // path-parallel route must not touch an empty slot, and the shifted
    // syndrome decides the route.
    {
        SectorModelInput fixed = make_input({{1.0, {0}, {0}}, {0.0, {1}, {}}}, {0, 1}, 1);
        auto fm = std::make_shared<const SectorModel>(fixed);
        expect(fm->parent_count() == 0, "all-deterministic model has no stochastic parent");
        SectorOptions<float> o;
        o.paths = 2;
        o.repair = SectorRepair::None;
        SectorDecoder<float> dec(fm, o);
        const std::vector<std::uint8_t> one = dec.decode(std::vector<std::uint8_t>{1, 0}, 2);
        expect(dec.last_result().route == SectorRoute::ZeroSyndrome && one == std::vector<std::uint8_t>{1, 0},
                "deterministic model: the shifted zero syndrome is the fixed correction (path-parallel)");
        const std::vector<std::uint8_t> lg = dec.decode_logical(std::vector<std::uint8_t>{1, 0}, 2);
        expect(lg == std::vector<std::uint8_t>{1}, "deterministic model: logical offset published");
        dec.decode(std::vector<std::uint8_t>{0, 0}, 2);
        expect(dec.last_result().route == SectorRoute::Unresolved, "deterministic model: unsatisfiable syndrome is Unresolved (path-parallel)");
        dec.decode(std::vector<std::uint8_t>{0, 0}, 1);
        expect(dec.last_result().route == SectorRoute::Unresolved, "deterministic model: unsatisfiable syndrome is Unresolved (sequential)");
    }
    // The parent threshold tie prefers 0.
    {
        ldpc::sector_simd::Kernels<float> k =
            ldpc::sector_simd::select_sector_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512, 0);
        const int W = k.width;
        std::vector<float> lam{1.0f, -1.0f, 2.0f};
        std::vector<float> nx(static_cast<std::size_t>(3 * W), 0.0f), nz(static_cast<std::size_t>(3 * W), 0.0f);
        for (int l = 0; l < W; ++l) {
            nx[static_cast<std::size_t>(0 * W + l)] = -1.0f;   // belief exactly 0 -> 0
            nx[static_cast<std::size_t>(1 * W + l)] = 0.5f;    // belief -0.5 -> 1
            nz[static_cast<std::size_t>(2 * W + l)] = -2.5f;   // belief -0.5 -> 1
        }
        std::vector<std::uint16_t> masks(3, 0xFFFFU);
        ldpc::sector_simd::ParentArgs<float> pa;
        pa.parents = 3;
        pa.lambda = lam.data();
        pa.n_x = nx.data();
        pa.n_z = nz.data();
        pa.mask = masks.data();
        k.belief_hard(pa);
        const std::uint16_t all = static_cast<std::uint16_t>((1U << W) - 1U);
        expect(masks[0] == 0U, "belief tie at exactly zero prefers 0");
        expect(masks[1] == all && masks[2] == all, "negative beliefs threshold to 1 in every lane");
    }
    // phi(x) in float against double over [0.01, 40], and two messages against the exact rule: the pair (25, 25) gives
    // about 24.3, not the cap.
    {
        for (double x = 0.01; x <= 40.0; x *= 1.07) {
            const double pd = ldpc::sector_detail::phi_of<double>(x);
            const float pf = ldpc::sector_detail::phi_of<float>(static_cast<float>(x));
            expect(std::fabs(static_cast<double>(pf) - pd) <= 2e-6 * (1.0 + pd), "float phi tracks double phi");
        }
        std::mt19937_64 prng(3);
        std::uniform_real_distribution<double> mag(0.05, 30.0);
        for (int rep = 0; rep < 2000; ++rep) {
            const double a = mag(prng), b = mag(prng);
            const double exact = ldpc::sector_detail::soft_xor<double>(a, b);
            const float via_phi = ldpc::sector_detail::phi_of<float>(
                ldpc::sector_detail::phi_of<float>(static_cast<float>(a)) + ldpc::sector_detail::phi_of<float>(static_cast<float>(b)));
            expect(std::fabs(static_cast<double>(via_phi) - exact) <= 1e-4 * (1.0 + exact), "float phi composition equals boxplus");
        }
        const float big = ldpc::sector_detail::phi_of<float>(ldpc::sector_detail::phi_of<float>(25.0f) + ldpc::sector_detail::phi_of<float>(25.0f));
        expect(big > 24.0f && big < 24.6f, "two strong messages combine below the cap in float");
    }
    // The cycle-0 kernel against the double rule on a group of two, for the scalar body and the widest object, from
    // 1e-4 to the cap and both signs.
    {
        using ldpc::sector_simd::ExactInitialArgs;
        ldpc::sector_simd::Kernels<float> wide =
            ldpc::sector_simd::select_sector_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512, 0);
        ldpc::sector_simd::Kernels<float> k =
            ldpc::sector_simd::select_sector_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512, 1);
        const int Wv = wide.width;
        const int ptr[2] = {0, 2};
        const int ind[2] = {0, 1};
        std::vector<double> grid;
        for (double x = 1e-4; x <= 30.0; x *= 1.9) grid.push_back(x);
        grid.push_back(30.0);
        double worst = 0.0;
        for (double xe : grid) for (int se = 0; se < 2; ++se) for (double x1 : grid) for (int s1 = 0; s1 < 2; ++s1) {
            const double ev = se ? -xe : xe;
            const double excl = s1 ? -x1 : x1;
            const float xphi[2] = {static_cast<float>(ldpc::sector_detail::phi_of<double>(x1)), 0.0f};
            const std::uint8_t xneg[2] = {static_cast<std::uint8_t>(s1), 0U};
            // scalar body, one lane
            std::vector<float> e1(1, static_cast<float>(ev)), o1(2, 0.0f);
            ExactInitialArgs<float> a1;
            a1.columns = 1; a1.group_parent_ptr = ptr; a1.group_parent_ind = ind; a1.evidence = e1.data();
            a1.excl_phi = xphi; a1.excl_neg = xneg; a1.cap = 30.0f; a1.active_mask = 1U; a1.out = o1.data();
            k.exact_extrinsic_initial(a1);
            double wanted = ldpc::sector_detail::soft_xor<double>(ev, excl);
            wanted = std::clamp(wanted, -30.0, 30.0);
            const double err = std::fabs(static_cast<double>(o1[0]) - wanted) / (1e-3 + std::fabs(wanted));
            worst = std::max(worst, err);
            expect(err <= 4e-6, "cycle-0 exact kernel equals the double boxplus (scalar body)");
            // the wide object: the same evidence in every lane, plus a
            // different evidence per lane, must equal the scalar body's bytes
            std::vector<float> ev4(static_cast<std::size_t>(Wv)), o4(2 * static_cast<std::size_t>(Wv), 0.0f);
            for (int l = 0; l < Wv; ++l) ev4[static_cast<std::size_t>(l)] = static_cast<float>(ev) * (1.0f + 0.37f * static_cast<float>(l));
            ExactInitialArgs<float> a4 = a1;
            a4.evidence = ev4.data(); a4.active_mask = 0xFFFFU; a4.out = o4.data();
            wide.exact_extrinsic_initial(a4);
            for (int l = 0; l < Wv; ++l) {
                std::vector<float> e(1, ev4[static_cast<std::size_t>(l)]), o(2, 0.0f);
                ExactInitialArgs<float> b = a1;
                b.evidence = e.data(); b.out = o.data();
                k.exact_extrinsic_initial(b);
                expect(o[0] == o4[static_cast<std::size_t>(l)] && o[1] == o4[static_cast<std::size_t>(Wv) + static_cast<std::size_t>(l)],
                        "cycle-0 exact kernel: wide object == scalar body bytes");
            }
        }
        std::cout << "  cycle-0 exact kernel worst relative error vs double boxplus: " << worst << "\n";
    }
    // A negative-LLR model on the zero syndrome under a budget where BP
    // fails: f = 0 stays a proof (seeded), so the shot is never Unresolved,
    // on both routes.
    {
        SectorModelInput neg = make_input({{0.01, {0}, {}}, {0.01, {1}, {}}, {0.6, {0, 1}, {0}}}, {0, 1}, 1);
        auto nm = std::make_shared<const SectorModel>(neg);
        SectorOptions<float> o;
        o.passes = 2;
        o.iterations_per_sector = 1;
        o.local_check_interval = 0;
        o.repair = SectorRepair::None;
        o.paths = 2;
        SectorDecoder<float> dec(nm, o);
        for (int stop = 0; stop < 2; ++stop) {
            SectorOptions<float> os = o;
            os.stop_at_first_valid_path = stop != 0;
            SectorDecoder<float> ds(nm, os);
            const std::vector<std::uint8_t> seq = ds.decode(std::vector<std::uint8_t>{0, 0}, 1);
            const SectorRoute seq_route = ds.last_result().route;
            expect(ds.last_result().valid, "seeded zero syndrome is never Unresolved");
            expect(ds.last_result().cost <= 0.0, "seeded zero syndrome keeps the cheapest proof");
            const std::vector<std::uint8_t> par = ds.decode(std::vector<std::uint8_t>{0, 0}, 2);
            expect(par == seq && ds.last_result().route == seq_route,
                    "seeded zero syndrome: path-parallel == sequential (bits and route label)");
        }
        std::vector<std::uint8_t> rb;
        std::vector<std::vector<std::uint8_t>> zs{{0, 0}, {1, 1}, {0, 0}};
        const auto ob = batch(dec, zs, 2, &rb, false);
        expect(rb[0] == rb[2] && ob[0] == ob[static_cast<std::size_t>(2 * nm->input_parent_count())],
                "seeded zero syndrome: batch lanes agree");
        dec.decode(zs[1], 1);
        expect(dec.last_result().valid, "the (1,1) syndrome is proven");
    }
}

// Settings that no route serves are refused, and an omitted fraction is the format's own.
void test_validation() {
    using namespace ldpc;
    using Precision = SerialEnsembleMessagePrecision;
    const auto refused = [](const auto& call) {
        try {
            call();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    const auto refuses = [&](const std::string& what, auto&& change) {
        SectorOptions<float> o;
        change(o);
        expect(refused([&] { validate_sector_options(o); }), "refused: " + what);
    };
    for (const auto precision : {Precision::Int16, Precision::Int8}) {
        refuses("an integer format of four fraction bits", [&](auto& o) {
            o.message_precision = precision;
            o.message_frac_bits = 4;
        });
    }
    refuses("three fraction bits beside float messages", [](auto& o) { o.message_frac_bits = 3; });
    refuses("an int8 factor above one", [](auto& o) { o.message_precision = Precision::Int8, o.min_sum_normalization = 1.01F; });
    refuses("an int8 factor below a step", [](auto& o) { o.message_precision = Precision::Int8, o.min_sum_normalization = 1e-10F; });
    refuses("an int8 offset below a step", [](auto& o) { o.message_precision = Precision::Int8, o.min_sum_offset = 1e-10F; });
    refuses("an int8 clamp below a step", [](auto& o) { o.message_precision = Precision::Int8, o.min_sum_clamp = 1e-10F; });
    refuses("feedback visits of fixed marginals",
            [](auto& o) { o.prior_policy = SectorPriorPolicy::FixedMarginals, o.min_feedback_visits = 1; });
    refuses("a refill where every path runs", [](auto& o) { o.path_refill = true, o.stop_at_first_valid_path = false; });

    SectorOptions<float> fraction;
    fraction.message_frac_bits = 6;
    validate_sector_options(fraction);
    for (const auto& [precision, width] :
         {std::pair{Precision::Float, 6}, std::pair{Precision::Int16, 6}, std::pair{Precision::Int8, 1}}) {
        SectorOptions<float> o;
        o.message_precision = precision;
        validate_sector_options(o);
        expect(sector_message_frac_bits(o) == width && sector_default_frac_bits(precision) == width,
               "an omitted fraction is the format's own");
        expect(precision == Precision::Float || sector_path_message_frac_bits(o, 0) == width, "also on a path");
        o.message_frac_bits = width;
        validate_sector_options(o);
    }

    SectorOptions<float> codes;
    expect(sector_int16_codes(codes), "an int16 path runs its interface on codes");
    codes.llr_cap = 60.0F;
    expect(sector_int16_codes(codes), "also at a cap of 60");
    codes.llr_cap = 61.0F;
    expect(!sector_int16_codes(codes), "not at a cap above it");
    codes = {};
    codes.repair_prior_residual = true;
    expect(!sector_int16_codes(codes), "nor with the residual of the priors");

    const auto model = std::make_shared<const SectorModel>(reference_model());
    const auto negative = std::make_shared<const SectorModel>(make_input({{0.7, {0}, {}}}, {0}, 0));
    SectorOptions<float> refill, lane;
    refill.path_refill = true;
    expect(refused([&] { SectorDecoder<float> decoder(negative, refill); }), "refused: a refill beside a prior above one half");
    lane.exact_math = static_cast<SectorExactMath>(7);
    expect(refused([&] { SectorDecoder<float> decoder(model, lane); }), "refused: an unknown exact_math");
    lane.exact_math = SectorExactMath::Lane;
    lane.paths = 2;
    lane.path_visit_options = {{2, 4, 0}, {2, 4, 1}};
    expect(refused([&] { SectorDecoder<float> decoder(model, lane); }), "refused: exact on lanes for independent visits alone");
    SectorOptions<double> wide;
    wide.message_precision = Precision::Int16;
    expect(SectorDecoder<double>(model, wide).lane_width() == 1, "integer messages beside float64 have one lane");
    wide.force_lane_width = 4;
    expect(refused([&] { SectorDecoder<double> decoder(model, wide); }), "refused: four lanes there");
}

// The hard path runs an auxiliary repair, but only the next path proves
// the shot. Its refinement belongs to the shot across a lane refill.
void test_refill_refinement_counts() {
    using namespace ldpc;
    auto model = std::make_shared<const SectorModel>(make_input(
        {{.01, {3, 4}, {}}, {.01, {6, 7}, {}}, {.01, {0, 3}, {0}}, {.01, {6}, {}},
         {.01, {1, 7}, {}}, {.01, {2}, {}}, {1e-8, {2, 5}, {}}, {1e-5, {0, 5}, {0}}},
        {0, 0, 0, 0, 0, 0, 1, 1}, 1));
    SectorOptions<float> o;
    o.iterations_per_sector = 3;
    o.paths = 2;
    o.path_exchanges = {{SectorPriorPolicy::HardReweight}, {SectorPriorPolicy::Feedback}};
    o.direction = SectorDirection::ZFirst;
    o.lsd.lsd_refine = 1;
    const std::vector<std::vector<std::uint8_t>> shots(2, {0, 1, 1, 1, 0, 0, 0, 0});
    SectorDecoder<float> plain(model, o);
    std::vector<std::uint8_t> expected_routes, routes;
    const auto expected = batch(plain, shots, 1, &expected_routes, false);
    expect(plain.counters().lsd_refine_shots == shots.size(), "each first path refined its shot");
    o.path_refill = true;
    SectorDecoder<float> refill(model, o);
    expect(batch(refill, shots, 1, &routes, false) == expected && routes == expected_routes,
            "lane refill preserves the second path's proof");
    const auto& c = refill.counters();
    expect(c.path_refill_passes == 2 && c.lsd_refine_solves == shots.size(),
            "each shot reaches the second path after a refinement");
    expect(c.lsd_refine_shots == shots.size(), "lane refill counts refinements from earlier paths");
}

void test_explicit_path_composition() {
    using namespace ldpc;
    std::uint64_t checked = 0, later = 0, repairs = 0, failed = 0, later_repair = 0;
    for (const auto& model : sector_multipass_reference::models()) {
        std::vector<std::vector<std::uint8_t>> targets;
        for (unsigned shot = 0; shot < 257; ++shot) {
            auto target = model->syndrome_shift();
            for (std::size_t row = 0; row < target.size(); ++row) target[row] ^= (shot >> row) & 1U;
            targets.push_back(std::move(target));
        }
        for (auto options : sector_multipass_reference::explicit_configurations(*model)) {
            options.path_refill = options.stop_at_first_valid_path && !model->any_negative_llr();
            SectorDecoder<float> decoder(model, options);
            std::vector<std::uint8_t> expected, routes;
            for (const auto& target : targets) {
                const auto oracle = sector_multipass_reference::run_paths(*model, options, target);
                expect(decoder.decode(target, 3) == oracle.bits && decoder.last_result().valid == oracle.valid &&
                        decoder.last_result().cost == oracle.cost && decoder.last_result().route == oracle.route &&
                        decoder.last_result().path == oracle.path && decoder.last_result().cycle == oracle.checkpoint,
                        "independent heterogeneous complete-path composition and checkpoint");
                expect(decoder.counters().sector_repairs == static_cast<unsigned>(oracle.repairs),
                        "solve once for each eligible checkpoint of each heterogeneous path");
                expect(decoder.decode_logical(target) == oracle.logical, "independent heterogeneous logical proof");
                expected.insert(expected.end(), oracle.bits.begin(), oracle.bits.end());
                routes.push_back(static_cast<std::uint8_t>(oracle.route));
                ++checked; later += oracle.path > 0; repairs += static_cast<std::uint64_t>(oracle.repairs);
                failed += !oracle.valid; later_repair += oracle.path > 0 && oracle.route == SectorRoute::SectorRepair;
            }
            for (int threads : {1, 3}) {
                std::vector<std::uint8_t> actual_routes;
                expect(batch(decoder, targets, threads, &actual_routes, false) == expected && actual_routes == routes,
                        "independent heterogeneous SIMD tiles and workers");
            }
        }
    }
    expect(later > 0 && repairs > 0 && failed > 0 && later_repair > 0,
            "heterogeneous oracle reaches later paths, failed repairs and later repaired paths");
    std::cout << "explicit path oracle checked=" << checked << " later=" << later << " repairs=" << repairs
              << " unresolved=" << failed << " later_repair=" << later_repair << '\n';
}

void test_multipass_recurrence() {
    using namespace ldpc;
    std::uint64_t checked = 0, repairs = 0, auxiliaries = 0;
    std::uint64_t fixed_warm_advances = 0;
    for (const auto& model : sector_multipass_reference::models()) {
        for (int s = 0; s < 2; ++s) auxiliaries += static_cast<unsigned>(model->rewrite_plan(s).auxiliary_count());
        std::vector<std::vector<std::uint8_t>> targets(19, model->syndrome_shift());
        for (std::size_t shot = 1; shot < targets.size(); ++shot)
            for (std::size_t d = 0; d < targets[shot].size(); ++d)
                targets[shot][d] ^= static_cast<std::uint8_t>(((37U * shot + 13U) >> d) & 1U);
        auto configurations = sector_multipass_reference::configurations();
        // Explicit non-natural source orders exercise the literal recurrence,
        // including both mixed sector directions and every maintained format.
        for (auto options : sector_multipass_reference::configurations(true)) {
            options.explicit_axes = {options.axis, options.axis == SectorAxis::Horizontal
                ? SectorAxis::Vertical : SectorAxis::Horizontal};
            for (int sector = 0; sector < 2; ++sector) {
                const auto& graph = model->local_graph(sector);
                const int size = options.explicit_axes[static_cast<std::size_t>(sector)] == SectorAxis::Horizontal
                    ? graph.rows : graph.columns;
                std::vector<int> order;
                for (int node = size; node > 0; --node) order.push_back(node - 1);
                options.explicit_orders.push_back(std::move(order));
            }
            configurations.push_back(std::move(options));
        }
        for (auto options : configurations) {
            SectorDecoder<float> decoder(model, options);
            std::vector<std::uint8_t> expected, expected_routes;
            for (const auto& target : targets) {
                const auto oracle = sector_multipass_reference::run(*model, options, target);
                repairs += static_cast<unsigned>(oracle.repairs);
                fixed_warm_advances += static_cast<unsigned>(oracle.fixed_marginal_warm_message_advances);
                expected.insert(expected.end(), oracle.bits.begin(), oracle.bits.end());
                expected_routes.push_back(static_cast<std::uint8_t>(oracle.route));
                const auto actual = decoder.decode(target);
                const auto& meta = decoder.last_result();
                expect(actual == oracle.bits && meta.valid == oracle.valid && meta.route == oracle.route &&
                        meta.cost == oracle.cost && meta.path == oracle.path && meta.cycle == oracle.checkpoint &&
                        decoder.counters().sector_repairs == static_cast<unsigned>(oracle.repairs),
                    "independent complete-visit recurrence: physical, posterior repair, generation and selected checkpoint");
                expect(decoder.decode_logical(target) == oracle.logical,
                    "independent multipass posterior handoff preserves original logical coordinates");
                ++checked;
            }
            for (int threads : {1, 3}) {
                std::vector<std::uint8_t> routes;
                expect(batch(decoder, targets, threads, &routes, false) == expected && routes == expected_routes,
                    "independent multipass recurrence covers reused full/partial SIMD lanes and workers");
            }
        }
        // Float64 is a distinct scalar recurrence; include the same generation
        // and local-posterior handoff boundaries without narrowing its channel.
        for (int mode = 0; mode < 2; ++mode) {
            SectorOptions<double> options;
            options.interface_rule = SectorInterfaceRule::MinSum;
            options.direction = SectorDirection::ZFirst;
            options.axis = mode & 1 ? SectorAxis::Vertical : SectorAxis::Horizontal;
            options.passes = 6; options.iterations_per_sector = 3; options.local_check_interval = 0;
            options.warm = mode != 1;
            options.explicit_axes = {options.axis, options.axis == SectorAxis::Horizontal
                ? SectorAxis::Vertical : SectorAxis::Horizontal};
            for (int sector = 0; sector < 2; ++sector) {
                const auto& graph = model->local_graph(sector);
                const int size = options.explicit_axes[static_cast<std::size_t>(sector)] == SectorAxis::Horizontal
                    ? graph.rows : graph.columns;
                std::vector<int> order;
                for (int node = size; node > 0; --node) order.push_back(node - 1);
                options.explicit_orders.push_back(std::move(order));
            }
            SectorDecoder<double> decoder(model, options);
            for (const auto& target : targets) {
                const auto oracle = sector_multipass_reference::run(*model, options, target);
                expect(decoder.decode(target) == oracle.bits && decoder.last_result().cost == oracle.cost &&
                        decoder.last_result().route == oracle.route && decoder.last_result().cycle == oracle.checkpoint,
                        "float64 independent multipass recurrence and repair posterior");
                ++checked;
            }
        }
    }
    expect(repairs > 0 && auxiliaries > 0, "independent recurrence reaches repair and neutral rewrite auxiliaries");
    expect(fixed_warm_advances > 0, "unchanged fixed marginal channels still advance retained warm messages");
    std::cout << "  independent multipass recurrence: " << checked << " cases, " << repairs << " repairs\n";
    std::cout << "  fixed-marginal warm visits changing retained messages: " << fixed_warm_advances << '\n';
}

// The Exact rule against the double replay in sector_multipass_reference.hpp, on both exact_math routes. A run whose
// decisions all clear kTieMargin agrees exactly in rows, observables, validity, route, cost and checkpoint; the others
// are near ties, counted and bounded. A posterior of exactly 0 in the replay may be one rounding step away in the decoder:
// a shot decided on one is a near tie on the lane route, and on the double route where the two differ.
void test_exact_interface_recurrence() {
    using namespace ldpc;
    constexpr double kTieMargin = 1e-3;
    std::vector<std::shared_ptr<const SectorModel>> models = sector_multipass_reference::models();
    std::vector<std::vector<std::vector<std::uint8_t>>> corpora;
    for (const auto& model : models) {
        std::vector<std::vector<std::uint8_t>> targets(19, model->syndrome_shift());
        for (std::size_t shot = 1; shot < targets.size(); ++shot)
            for (std::size_t d = 0; d < targets[shot].size(); ++d)
                targets[shot][d] ^= static_cast<std::uint8_t>(((37U * shot + 13U) >> d) & 1U);
        corpora.push_back(std::move(targets));
    }
    std::mt19937_64 rng(4242);
    for (int rep = 0; rep < 12; ++rep) {
        const SectorModelInput in = random_model(rng, 10, 24, 2, true);
        models.push_back(std::make_shared<const SectorModel>(in));
        std::vector<std::vector<std::uint8_t>> targets;
        for (int k = 0; k < 24; ++k) targets.push_back(sample(in, rng));
        corpora.push_back(std::move(targets));
    }
    std::uint64_t checked[2] = {0, 0}, ties[2] = {0, 0}, tie_agreements[2] = {0, 0};
    std::uint64_t differs_from_min_sum = 0;
    for (std::size_t m = 0; m < models.size(); ++m) {
        const auto& model = *models[m];
        for (const auto& base : sector_multipass_reference::exact_interface_configurations()) {
            auto min_sum = base;
            min_sum.interface_rule = SectorInterfaceRule::MinSum;
            for (int route = 0; route < 2; ++route) {
                auto options = base;
                options.exact_math = route ? SectorExactMath::Lane : SectorExactMath::Double;
                SectorDecoder<float> decoder(models[m], options);
                for (const auto& target : corpora[m]) {
                    const auto oracle = sector_multipass_reference::run(model, options, target);
                    if (route == 0) {
                        if (sector_multipass_reference::run(model, min_sum, target).bits != oracle.bits) ++differs_from_min_sum;
                    }
                    const auto actual = decoder.decode(target);
                    const auto& meta = decoder.last_result();
                    const bool same = actual == oracle.bits && meta.valid == oracle.valid && meta.route == oracle.route &&
                        meta.cost == oracle.cost && meta.path == oracle.path && meta.cycle == oracle.checkpoint &&
                        decoder.decode_logical(target) == oracle.logical;
                    if (oracle.margin <= kTieMargin || (oracle.zero_decisions > 0 && (route == 1 || !same))) {
                        ++ties[route];
                        if (same) ++tie_agreements[route];
                        continue;
                    }
                    expect(same, std::string("independent exact replay (") + (route ? "lane" : "double") +
                        " route): physical, logical, route, cost and checkpoint");
                    ++checked[route];
                }
            }
        }
    }
    expect(checked[0] > 0 && ties[0] * 10 <= checked[0] + ties[0],
            "exact interface replay holds at least 90% of the double-route trajectories exactly");
    expect(checked[1] > 0 && ties[1] * 4 <= checked[1] + ties[1],
            "exact interface replay holds at least 75% of the lane-route trajectories exactly");
    expect(differs_from_min_sum > 0,
            "exact interface replay reaches shots whose answer depends on the interface rule");
    std::cout << "  exact interface replay: double route " << checked[0] << " exact, " << ties[0] << " near ties ("
              << tie_agreements[0] << " agree); lane route " << checked[1] << " exact, " << ties[1] << " near ties ("
              << tie_agreements[1] << " agree); " << differs_from_min_sum << " shots differ from MinSum\n";
}

// The first checkpoint screens groups, subsequent checkpoints read the stored
// cavities. Check both against fully published rows on sampled and denser shots.
// A five-pass path also consumes a feedback publication in parent order.
void test_member_thresholds() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    namespace seam = sector_split_seam;
    const long checks_before = seam::threshold_checks.load();
    long cases_before[6];
    for (int kind = 0; kind < 6; ++kind) cases_before[kind] = seam::threshold_cases[kind].load();
    const long quiet_before[2] = {seam::quiet_checks[0].load(), seam::quiet_checks[1].load()};
    bool gather = false;
    int decoders = 0, both_cases = 0;
    // Parents of equal priors, three in each of the 24 groups of sector 0 and twelve in each of the six of sector 1.
    // Each sector's first publication has one class per group. Three groups of sector 1 share each of two detector triples.
    const auto equal_priors = [] {
        std::vector<Fault> faults;
        for (int j = 0; j < 24; ++j)
            for (const int k : {3, 4, 7}) {
                const int a = 24 + 4 * (j % 2);
                faults.push_back({.04, {j, a, a + 1, a + 2, 24 + (a + k) % 8}, {k % 2}});
            }
        std::vector<std::uint8_t> sector(32, 0U);
        std::fill(sector.begin() + 24, sector.end(), 1U);
        return make_input(faults, sector, 2);
    };
    // More groups in sector 0 than 16 bits number, a pair of 400 detectors each, with members in two groups of sector 1.
    const auto many_groups = [] {
        std::vector<Fault> faults;
        for (int a = 0; a < 400; ++a)
            for (int b = a + 1; b < 400; ++b)
                for (const int k : {0, 7}) faults.push_back({.0001, {a, b, 400 + (400 * a + b + k) % 300}, {b % 2}});
        std::vector<std::uint8_t> sector(700, 0U);
        std::fill(sector.begin() + 400, sector.end(), 1U);
        return make_input(faults, sector, 2);
    };
    for (const int trial : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18}) {
        std::mt19937_64 mrng(4700 + static_cast<unsigned>(trial));
        const bool structured = trial % 6 == 0 && trial > 0;
        const auto in = trial == 18 ? many_groups() : structured ? equal_priors()
            : random_model(mrng, 16 + 4 * (trial % 3), 90 + 30 * (trial % 4), 2, trial % 5 == 4);
        SectorRewriteOptions rewrites;
        rewrites.max_bicliques = trial == 6 ? 2 : 0;
        const auto model = std::make_shared<const SectorModel>(in, SectorDecomposition::Compact, rewrites);
        expect(model->rewrite_plan(1).auxiliary_count() == rewrites.max_bicliques, "the rewritten graph of trial 6 has auxiliary columns");
        SectorOptions<float> o;
        const bool i8 = trial % 2 == 1;
        o.message_precision = i8 ? SerialEnsembleMessagePrecision::Int8 : SerialEnsembleMessagePrecision::Int16;
        o.message_frac_bits = i8 ? trial % 3 : 5 + trial % 3;
        o.paths = 3;
        o.passes = 3 + trial % 3;
        o.stop_at_first_valid = trial % 4 == 3;
        if (structured) o.direction = SectorDirection::Alternate;  // the paths of one workspace end in either sector
        o.backend_cap = CpuSimdBackend::Scalar;
        SectorDecoder<float> oracle(model, o);
        std::vector<std::vector<std::uint8_t>> shots;
        const int half = trial == 18 ? 3 : 40;
        for (int i = 0; i < half; ++i) shots.push_back(sample(in, mrng));
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (int i = 0; i < half; ++i) {  // denser errors: more negative evidence and cavities
            std::vector<std::uint8_t> bits(in.probabilities.size(), 0U);
            for (std::size_t j = 0; j < bits.size(); ++j) bits[j] = u(mrng) < 10.0 / double(bits.size()) + 2.0 * in.probabilities[j];
            shots.push_back(syndrome_of(in, bits));
        }
        for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512}) {
            o.backend_cap = cap;
            SectorDecoder<float> lanes(model, o);
            const bool vector = std::string(lanes.single_kernel_name()).rfind("scalar", 0) != 0;
            gather = gather || vector;
            const long one_before = seam::threshold_cases[4].load(), two_before = seam::threshold_cases[5].load();
            for (const auto& shot : shots) {
                const auto want = oracle.decode(shot);
                const auto wr = oracle.last_result();
                const auto got = lanes.decode(shot);
                const auto gr = lanes.last_result();
                expect(got == want && gr.route == wr.route && gr.valid == wr.valid && gr.cost == wr.cost &&
                            gr.path == wr.path && gr.cycle == wr.cycle,
                        "member-order thresholds: the gather table decodes as the scalar table (trial " + std::to_string(trial) + ")");
            }
            // the same decoder must exercise both single- and double-sector candidates
            both_cases += seam::threshold_cases[4].load() > one_before && seam::threshold_cases[5].load() > two_before;
            ++decoders;
            // The same decoder through single shots, small and large batches, corrections and observables, again after other
            // priors, publishes what the single shots of a new scalar decoder do.
            for (const bool updated : {false, true}) {
                o.backend_cap = CpuSimdBackend::Scalar;
                SectorDecoder<float> fresh(model, o);
                std::vector<float> llrs;
                for (const double p : in.probabilities) llrs.push_back(static_cast<float>(0.8 * std::log((1.0 - p) / p)));
                if (updated) fresh.update_llrs(std::span<const float>(llrs)), lanes.update_llrs(std::span<const float>(llrs));
                bool same = true;
                for (const std::size_t count : {std::size_t{1}, std::size_t{5}, shots.size(), std::size_t{1}, shots.size()})
                    for (const bool logical : {true, false}) {
                        const std::vector<std::vector<std::uint8_t>> some(shots.end() - static_cast<std::ptrdiff_t>(count), shots.end());
                        std::vector<std::uint8_t> want, routes;
                        for (const auto& shot : some) {
                            const auto& row = logical ? fresh.decode_logical(shot) : fresh.decode(shot);
                            want.insert(want.end(), row.begin(), row.end());
                        }
                        same = same && want == (count > 1 ? batch(lanes, some, 1, &routes, logical)
                                                : logical ? lanes.decode_logical(some[0]) : lanes.decode(some[0]));
                    }
                expect(same, "one decoder through calls of every kind publishes a new one's rows (trial " + std::to_string(trial) + ")");
            }
        }
    }
    const long checks = seam::threshold_checks.load() - checks_before;
    long cases[6];
    for (int kind = 0; kind < 6; ++kind) cases[kind] = seam::threshold_cases[kind].load() - cases_before[kind];
    expect(seam::threshold_mismatches.load() == 0, "member-order thresholds == the dense pass over the two rows (" +
                std::to_string(seam::threshold_mismatches.load()) + " evaluations differ)");
    expect(!gather || (checks > 0 && cases[0] > 0 && cases[1] > 0 && cases[2] > 0 && cases[3] > 0),
            "listed thresholds: the shots cover groups without and with evidence, outside parents and the first checkpoint");
    expect(!gather || (cases[4] > 0 && cases[5] > 0 && both_cases > 0),
            "first checkpoint: one decoder has parents passing the half-prior bound on one and on both sides");
    const long quiet[2] = {seam::quiet_checks[0].load() - quiet_before[0], seam::quiet_checks[1].load() - quiet_before[1]};
    expect(!gather || (quiet[0] > 0 && quiet[1] > 0), "every vector table takes last visits' priors from a quiet exchange");
    std::cout << "  member-order thresholds: " << decoders << " decoders, " << checks << " evaluations checked, negative parents: "
              << cases[0] << " in groups without evidence, " << cases[1] << " in groups with evidence, " << cases[2]
              << " outside the visited sector, " << cases[3] << " at the first checkpoint; candidates: " << cases[4]
              << " from one sector, " << cases[5] << " from both sectors, both cases on " << both_cases << " decoders; "
              << quiet[0] << " priors and " << quiet[1] << " checkpoints after a quiet exchange\n";
}

// Reusing the hard check keeps every byte, route and counter, under a scalar cap too. The checks drop below two a
// checkpoint, and to none where every visit ends in its own local check.
void test_hard_check_reuse() {
    std::mt19937_64 rng(4803);
    const SectorModelInput in = random_model(rng, 36, 150, 2, false);
    auto model = std::make_shared<const SectorModel>(in);
    std::vector<std::vector<std::uint8_t>> syn;
    for (int k = 0; k < 29; ++k) syn.push_back(sample(in, rng));
    for (int rule = 0; rule < 2; ++rule) for (int interval : {0, 1, 2}) for (int axis = 0; axis < 2; ++axis)
    for (int precision = 0; precision < 2; ++precision) {
        SectorOptions<float> o;
        o.interface_rule = rule == 0 ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
        o.local_check_interval = interval;
        o.iterations_per_sector = 4;
        o.passes = 4;
        o.axis = axis ? SectorAxis::Vertical : SectorAxis::Horizontal;
        if (precision) o.message_precision = ldpc::SerialEnsembleMessagePrecision::Int16;
        SectorDecoder<float> dec(model, o);
        SectorOptions<float> scalar = o;
        scalar.backend_cap = ldpc::runtime::CpuSimdBackend::Scalar;
        SectorDecoder<float> sca(model, scalar);
        std::vector<std::uint8_t> routes;
        const auto lanes = batch(dec, syn, 1, &routes, false);
        const std::size_t Nin = static_cast<std::size_t>(model->input_parent_count());
        std::uint64_t checks = 0, full_rule = 0;
        for (std::size_t i = 0; i < syn.size(); ++i) {
            const std::vector<std::uint8_t> one = dec.decode(syn[i]);
            expect(std::equal(one.begin(), one.end(), lanes.begin() + static_cast<std::ptrdiff_t>(i * Nin)) &&
                    static_cast<std::uint8_t>(dec.last_result().route) == routes[i],
                    "hard-check reuse: single shot == batch lane (bits and route)");
            const auto c = dec.counters();
            checks += c.hard_checks;
            full_rule += 2U * c.checkpoints_run;
            expect(dec.decode(syn[i]) == sca.decode(syn[i]) && dec.last_result().route == sca.last_result().route,
                    "hard-check reuse: the width-1 FMA table == the scalar-capped decoder");
        }
        const std::string label = std::string("rule ") + std::to_string(rule) + " interval " + std::to_string(interval) +
                                  " axis " + std::to_string(axis) + " precision " + std::to_string(precision);
        expect(checks <= full_rule, "hard checks never exceed the full-check rule: " + label);
        if (interval == 1) expect(checks == 0, "every visit ending in its own check needs no hard check: " + label);
        else expect(checks < full_rule, "the hard-check count drops: " + label);
    }
}

// A cached local check still needs hard bytes from the active path's store.
// Compare a per-path override against a scalar-store owner with the same
// recurrence; local_check_interval=1 reaches export without another check.
template <typename T>
void test_path_store_hard_export() {
    std::mt19937_64 rng(4813);
    const auto in = random_model(rng, 12, 48, 2, false);
    const auto model = std::make_shared<const SectorModel>(in);
    std::vector<std::vector<std::uint8_t>> targets;
    for (int shot = 0; shot < 17; ++shot) targets.push_back(sample(in, rng));
    for (auto precision : {ldpc::SerialEnsembleMessagePrecision::Int8,
                           ldpc::SerialEnsembleMessagePrecision::Int16})
    for (auto axis : {SectorAxis::Horizontal, SectorAxis::Vertical})
    for (auto rule : {SectorInterfaceRule::MinSum, SectorInterfaceRule::Exact}) {
        SectorOptions<T> options;
        options.paths = 1;
        options.iterations_per_sector = 4;
        options.local_check_interval = 1;
        options.axis = axis;
        options.interface_rule = rule;
        options.message_precision = precision;
        options.min_sum_normalization = T(0.75);
        const int fraction = ldpc::sector_default_frac_bits(precision);
        SectorDecoder<T> scalar_store(model, options);
        options.message_precision = ldpc::SerialEnsembleMessagePrecision::Float;
        options.path_message_precisions = {precision};
        options.path_message_frac_bits = {fraction};
        options.path_min_sum_normalizations = {T(0.75)};
        SectorDecoder<T> path_store(model, options);
        if constexpr (std::is_same_v<T, double>) {
            bool refused = false;
            auto forced = options;
            forced.force_lane_width = 4;
            try { SectorDecoder<T> incompatible(model, forced); }
            catch (const std::exception& error) {
                refused = std::string(error.what()) ==
                    "sector: the float64 decoder runs integer local state on the width-1 body only";
            }
            expect(refused, "float64 integer path overrides refuse a width-4 float table");
        }
        std::vector<std::uint8_t> expected_routes, actual_routes;
        const auto expected = batch(scalar_store, targets, 1, &expected_routes, false);
        expect(batch(path_store, targets, 1, &actual_routes, false) == expected &&
                    actual_routes == expected_routes,
                "cached checks export the per-path integer store: batch bytes and routes");
        for (const auto& target : targets) {
            expect(path_store.decode(target) == scalar_store.decode(target) &&
                        path_store.last_result().route == scalar_store.last_result().route,
                    "cached checks export the per-path integer store: single-shot bytes and route");
            expect(path_store.decode_logical(target) == scalar_store.decode_logical(target),
                    "cached checks export the per-path integer store: logical bytes");
        }
    }
    if constexpr (std::is_same_v<T, double>) {
        SectorOptions<T> mixed;
        mixed.paths = 3;
        mixed.local_check_interval = 1;
        mixed.path_message_precisions = {ldpc::SerialEnsembleMessagePrecision::Float,
            ldpc::SerialEnsembleMessagePrecision::Int8, ldpc::SerialEnsembleMessagePrecision::Int16};
        mixed.path_message_frac_bits = {0, 2, 6};
        mixed.path_min_sum_normalizations = {T(1), T(0.5), T(0.75)};
        SectorDecoder<T> automatic(model, mixed);
        mixed.backend_cap = ldpc::runtime::CpuSimdBackend::Scalar;
        SectorDecoder<T> scalar(model, mixed);
        std::vector<std::uint8_t> automatic_routes, scalar_routes;
        expect(batch(automatic, targets, 3, &automatic_routes, false) ==
                    batch(scalar, targets, 1, &scalar_routes, false) &&
                    automatic_routes == scalar_routes,
                "float64 mixed-format paths keep scalar-sized integer tables and batch strides");
    }
}

void test_solver_pool_budget_refused() {
    // The bindings cannot spell a solver pool budget; the family prices it.
    SectorOptions<float> o;
    o.osd.repair_pool_budget_bytes = 1;
    bool refused = false;
    try { ldpc::validate_sector_options(o); } catch (const std::exception&) { refused = true; }
    expect(refused, "solver pool budgets are not read by the family");
}

// Selected visits use the literal trajectory above, independent public local
// solvers and original-parent proofs. Integer/parallel extensions use this as
// their scalar reference; this selector stays small.
template <typename T>
void test_intervisit_repair() {
    using ldpc::SectorIntervisitRepair;
    const auto in = make_input({{.25, {0}, {0}}, {.25, {0}, {1}},
        {.125, {2}, {}}, {.2, {1}, {0}}, {.2, {3}, {1}},
        {.15, {1, 3}, {0, 1}}, {1, {2}, {1}}}, {0, 0, 1, 1}, 2);
    const auto model = std::make_shared<const SectorModel>(in, ldpc::SectorDecomposition::Parent);
    SectorOptions<T> base;
    base.interface_rule = SectorInterfaceRule::Exact;
    base.repair = SectorRepair::SectorLsd;
    base.layered = false;
    base.direction = SectorDirection::XFirst;
    base.local_check_interval = 0;
    base.backend_cap = ldpc::runtime::CpuSimdBackend::Scalar;
    base.force_lane_width = 1;
    base.stop_at_first_valid = base.stop_at_first_valid_path = false;
    {
        auto options = base;
        options.paths = 2;
        options.path_visit_options = {{5, 3, 0}, {4, 2, 1}};
        options.intervisit_repair = SectorIntervisitRepair::EveryVisit;
        const ldpc::SectorPassPlan plan(*model, options);
        auto off = options;
        off.intervisit_repair = SectorIntervisitRepair::Off;
        const ldpc::SectorPassPlan terminal(*model, off);
        for (int path = 0; path < 2; ++path)
            for (int visit = 0; visit < int(plan.visits(path).size()); ++visit)
                expect(plan.repair_visit(path, visit) && !terminal.repair_visit(path, visit),
                        "every visit of each path's actual plan repairs under EveryVisit, none under Off");
    }
    unsigned rows = 0;
    std::uint64_t repaired = 0;
    for (int cell = 0; cell < 4; ++cell) {
        auto options = base;
        options.axis = cell & 1 ? SectorAxis::Vertical : SectorAxis::Horizontal;
        options.repair = cell & 1 ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
        options.warm = cell != 1;
        if (cell & 1) {
            options.passes = cell == 1 ? 4 : 6;
            options.iterations_per_sector = cell == 1 ? 4 : 3;
        } else {
            options.passes = cell == 0 ? 4 : 5;
            options.iterations_per_sector = cell == 0 ? 2 : 3;
        }
        options.intervisit_repair = SectorIntervisitRepair::EveryVisit;
        SectorDecoder<T> decoder(model, options);
        auto off = options;
        off.intervisit_repair = SectorIntervisitRepair::Off;
        SectorDecoder<T> control(model, off);
        for (unsigned mask = 0; mask < 16; ++mask) {
            std::vector<std::uint8_t> target(4);
            for (std::size_t d = 0; d < target.size(); ++d) target[d] = (mask >> d) & 1U;
            const auto unchanged = sector_multipass_reference::run(*model, off, target);
            const auto baseline = control.decode(target);
            const auto previous = control.last_result();
            expect(baseline == unchanged.bits && previous.valid == unchanged.valid &&
                        previous.route == unchanged.route && previous.cost == unchanged.cost &&
                        previous.path == unchanged.path && previous.cycle == unchanged.checkpoint &&
                        control.counters().sector_repairs == unsigned(unchanged.repairs),
                    "Off keeps the independent terminal-only trajectory");
            const auto expected = sector_multipass_reference::run(*model, options, target);
            const auto actual = decoder.decode(target);
            const auto meta = decoder.last_result();
            const auto count = decoder.counters();
            if (cell == 0 && mask == 1)
                expect(expected.intervisit_successes > 0 && meta.route == SectorRoute::SectorRepair,
                        "equal-prior cancellation triggers successful intervisit repair before publication");
            expect(actual == expected.bits && meta.valid == expected.valid &&
                        meta.route == expected.route && meta.cost == expected.cost &&
                        meta.path == expected.path && meta.cycle == expected.checkpoint,
                    "intervisit repair matches literal trajectory and candidate provenance");
            expect(count.sector_repairs == unsigned(expected.repairs),
                    "intervisit repair counts attempted local solves including terminal reuse");
            expect(!meta.valid || syndrome_of(in, actual) == target,
                    "intervisit candidate proves original-parent syndrome");
            expect(decoder.decode_logical(target) == logicals_of(in, actual),
                    "intervisit logical projection uses original parents");
            repaired += count.sector_repairs; ++rows;
        }
    }
    expect(repaired > 0, "intervisit literal fixtures reach actual repair");
    // Sector zero has an impossible isolated check and is visited twice.
    // The failed final intervisit solve must not be attempted a third time by
    // terminal repair; the other sector remains locally satisfied.
    const auto impossible = std::make_shared<const SectorModel>(
        make_input({{.25, {0}, {}}, {.25, {0}, {}}, {.1, {1}, {}}}, {0, 1, 0}, 0),
        ldpc::SectorDecomposition::Parent);
    for (auto method : {SectorRepair::SectorLsd, SectorRepair::SectorOsd}) {
        auto options = base;
        options.repair = method; options.passes = 4; options.iterations_per_sector = 2;
        options.intervisit_repair = SectorIntervisitRepair::EveryVisit;
        SectorDecoder<T> decoder(impossible, options);
        const std::vector<std::uint8_t> target{0, 0, 1};
        decoder.decode(target);
        expect(!decoder.last_result().valid && decoder.counters().sector_repairs == 2,
                "failed current-state solve is reused at terminal, invalidated on next visit");
    }
    std::cout << "  intervisit literal " << (sizeof(T) == 4 ? "f32" : "f64")
              << ": " << rows << " rows, " << repaired << " attempted repairs\n";
}

// Repair between visits: a repaired shared bit at the lift, integer state, masked lanes, mixed paths and auxiliaries.
// Mixed paths are compared with scalar runs of the same options.
template <typename T>
void test_intervisit_extended() {
    using namespace ldpc;
    const auto in = make_input({{.25, {0}, {}}, {.25, {0, 1}, {0}},
                                {.1, {1}, {1}}}, {0, 1}, 2);
    const auto model = std::make_shared<const SectorModel>(in, SectorDecomposition::Parent);
    expect(model->sector(0).group_parent_ind == std::vector<int>({0, 1}) &&
                model->sector(1).group_parent_ind == std::vector<int>({1, 2}) &&
                model->local_graph(0).columns == 2,
            "coupled witness maps private X before shared and shared before private Z");
    SectorOptions<T> base;
    base.interface_rule = SectorInterfaceRule::Exact;
    base.repair = SectorRepair::SectorLsd;
    base.direction = SectorDirection::XFirst;
    base.layered = false; base.passes = 3; base.iterations_per_sector = 2;
    base.local_check_interval = 0;
    base.stop_at_first_valid = base.stop_at_first_valid_path = false;
    base.backend_cap = runtime::CpuSimdBackend::Scalar; base.force_lane_width = 1;
    base.intervisit_repair = SectorIntervisitRepair::EveryVisit;
    const std::vector<std::uint8_t> target{1, 0};
    for (int cell = 0; cell < 4; ++cell) {
        auto options = base;
        if (cell & 1) options.repair = SectorRepair::SectorOsd;
        if (cell >= 2) {
            options.interface_rule = SectorInterfaceRule::MinSum;  // the literal replay's Exact is floating only
            options.message_precision = cell == 2 ? SerialEnsembleMessagePrecision::Int8 : SerialEnsembleMessagePrecision::Int16;
            options.message_frac_bits = cell == 2 ? 2 : 6;
            options.passes = 4; options.iterations_per_sector = 2; options.warm = true;
            options.explicit_axes = {SectorAxis::Horizontal, SectorAxis::Vertical};
            options.explicit_orders = {{0}, {0, 1}};
        } else options.warm = false;
        std::vector<sector_multipass_reference::VisitTrace> trace;
        const auto expected = sector_multipass_reference::run(*model, options, target, &trace);
        expect(trace.size() >= 2 && trace[0].sector == 0 && trace[1].sector == 1,
                "literal coupled reference executes the receiving visit");
        if (trace.size() >= 2) {
            expect(trace[0].posterior == std::vector<double>({0, 0}) &&
                        trace[0].repaired && trace[0].hard == std::vector<std::uint8_t>({1, 0}),
                    "equal native or quantized priors cancel: repair changes shared BP hard one to zero");
        }
        SectorDecoder<T> decoder(model, options);
        expect(decoder.decode(target) == expected.bits && decoder.last_result().valid &&
                    decoder.last_result().route == SectorRoute::SectorRepair &&
                    decoder.last_result().cost == expected.cost &&
                    decoder.counters().sector_repairs == unsigned(expected.repairs),
                "coupled typed trajectory, actual local solve count and repaired candidate provenance");
        if (cell < 2) expect(expected.bits == std::vector<std::uint8_t>({1, 0, 0}),
                "first coupled checkpoint has literal private-only physical correction");
        expect(syndrome_of(in, expected.bits) == target &&
                    decoder.decode_logical(target) == logicals_of(in, expected.bits),
                "coupled repair proves original syndrome and sparse physical logical map");
    }
    // A partial tile contains repaired, satisfied and bypassed lanes. Revisit
    // the repaired sector with warm state; another lane's proof request must
    // not overwrite a still-current repaired lane's hard/proof cache.
    auto lanes_options = base;
    lanes_options.passes = 4; lanes_options.iterations_per_sector = 2;
    lanes_options.local_check_interval = 1;
    std::vector<std::vector<std::uint8_t>> targets;
    for (unsigned row = 0; row < 17; ++row) targets.push_back({std::uint8_t(row & 1U), std::uint8_t((row >> 1) & 1U)});
    targets.back() = target;  // Four zero rows leave thirteen actual vector lanes after compaction.
    SectorDecoder<T> scalar(model, lanes_options);
    std::vector<std::uint8_t> expected_routes, actual_routes;
    const auto expected = batch(scalar, targets, 1, &expected_routes, false);
    const auto scalar_count = scalar.counters();
    lanes_options.force_lane_width = 0; lanes_options.backend_cap = runtime::CpuSimdBackend::Avx512;
    SectorDecoder<T> lanes(model, lanes_options);
    expect(batch(lanes, targets, 3, &actual_routes, false) == expected && actual_routes == expected_routes &&
                lanes.counters().sector_repairs == scalar_count.sector_repairs && scalar_count.sector_repairs > 0,
            "partial native tile preserves masked repaired caches and actual invocation counts");
    const auto pending = lanes.counters().shots - lanes.counters().zero_syndrome;
    // The family dispatcher applies the process cap and per-precision ISA
    // availability. Keep the vector-tail witness wherever that table exists.
    const int admitted_width = [&] {
        if constexpr (std::is_same_v<T, float>)
            return sector_simd::select_sector_kernels_f32(lanes_options.backend_cap, 0).width;
        else
            return sector_simd::select_sector_kernels_f64(lanes_options.backend_cap, 0).width;
    }();
    expect(lanes.lane_width() == admitted_width && pending == 13,
            "partial native cache gate runs the admitted table on the compacted rows");
    if (admitted_width > 1)
        expect(pending % std::size_t(admitted_width) != 0,
                "partial native cache gate runs a real vector table with a compacted tail");
    std::cout << "    native partial tile width=" << lanes.lane_width()
              << " pending=" << pending << " workers=" << lanes.counters().workers_used << '\n';
    expect(batch(lanes, targets, 3, &actual_routes, true) == batch(scalar, targets, 1, &expected_routes, true) &&
                actual_routes == expected_routes,
            "partial native tile preserves original-parent logical outputs");

    // An isolated row that nothing satisfies: every repair between visits fails once a path and once a new derivation,
    // and the terminal stage reuses the failure.
    const auto impossible = std::make_shared<const SectorModel>(
        make_input({{.25, {0}, {}}, {.25, {0, 1}, {0}}, {.1, {1}, {1}}}, {0, 1, 0}, 2),
        SectorDecomposition::Parent);
    auto mixed = base;
    mixed.paths = 3;
    mixed.passes = 2; mixed.iterations_per_sector = 1;  // one visit a sector: one attempt a path
    mixed.path_message_precisions = {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16};
    mixed.path_message_frac_bits = {0, 2, 6};
    mixed.explicit_axes = {SectorAxis::Horizontal, SectorAxis::Horizontal,
                          SectorAxis::Vertical, SectorAxis::Horizontal,
                          SectorAxis::Horizontal, SectorAxis::Vertical};
    mixed.explicit_orders = {{0, 1}, {0}, {0, 1}, {0}, {0, 1}, {0, 1}};
    const std::vector<std::uint8_t> unsatisfied{1, 0, 1};
    SectorDecoder<T> serial(impossible, mixed), team(impossible, mixed);
    const auto failed = serial.decode(unsatisfied);
    const auto failed_meta = serial.last_result();
    expect(!failed_meta.valid && serial.counters().paths_rederived == 0 && serial.counters().sector_repairs == 3,
            "three mixed paths each attempt once on unchanged impossible state");
    expect(team.decode(unsatisfied, 3) == failed && !team.last_result().valid &&
                team.last_result().route == failed_meta.route && team.last_result().path == failed_meta.path &&
                team.last_result().cycle == failed_meta.cycle && team.counters().paths_started == 3 &&
                team.counters().paths_rederived <= 1 &&
                team.counters().sector_repairs == team.counters().paths_started + team.counters().paths_rederived &&
                // A one-core process runs the paths on the owner's own slot.
                (team.counters().workers_used > 1 ? team.terminal_pool_size() > 0
                     : ldpc::detail::one_worker_a_core(ldpc::runtime::hardware_worker_budget()) == 1 &&
                           team.terminal_pool_size() == 0),
            "the path team activates one existing repair pool and keeps canonical unresolved state");
    // A repaired path almost always proves, so several paths need cost or complete-round selection.
    mixed.stop_at_first_valid_path = true;
    bool refused = false;
    try { SectorDecoder<T> first(model, mixed); }
    catch (const std::exception& error) {
        refused = std::string(error.what()).find("intervisit_repair with paths > 1") != std::string::npos;
    }
    expect(refused, "intervisit repair admitted first-valid-path selection over several paths");

    // Four identical three-row supports form a positive-saving biclique;
    // the intervisit solve must copy its neutral auxiliary along with originals.
    const auto rewritten_input = make_input({{.25, {0, 1, 2}, {}}, {.25, {0, 1, 2, 3}, {0}},
        {.25, {0, 1, 2}, {}}, {.25, {0, 1, 2}, {}}, {.1, {3}, {1}}}, {0, 0, 0, 1}, 2);
    SectorRewriteOptions rewrites; rewrites.max_bicliques = 1;
    const auto rewritten = std::make_shared<const SectorModel>(rewritten_input, SectorDecomposition::Parent, rewrites);
    expect(rewritten->rewrite_plan(0).auxiliary_count() == 1,
            "fixed rewritten witness has a real neutral local auxiliary");
    auto rewrite_options = base; rewrite_options.repair = SectorRepair::SectorOsd;
    const std::vector<std::uint8_t> rewrite_target{1, 1, 1, 0};
    std::vector<sector_multipass_reference::VisitTrace> rewrite_trace;
    const auto reference = sector_multipass_reference::run(*rewritten, rewrite_options, rewrite_target, &rewrite_trace);
    SectorDecoder<T> rewrite_decoder(rewritten, rewrite_options);
    expect(!rewrite_trace.empty() && rewrite_trace[0].repaired &&
                rewrite_trace[0].hard.size() == std::size_t(rewritten->local_graph(0).columns) &&
                rewrite_decoder.decode(rewrite_target) == reference.bits &&
                rewrite_decoder.last_result().valid == reference.valid &&
                rewrite_decoder.counters().sector_repairs == unsigned(reference.repairs),
            "intervisit rewritten solve retains auxiliary proof and independent original-group publication");
    if (!rewrite_trace.empty() && rewrite_trace[0].hard.size() == std::size_t(rewritten->local_graph(0).columns)) {
        const auto& graph = rewritten->local_graph(0);
        const PCM pcm(graph.rows, graph.columns, graph.csr_ptr, graph.csr_ind);
        std::vector<std::uint8_t> local_target(std::size_t(graph.rows), 0);
        rewritten->initialise_local_syndrome(0, rewrite_target.data(), local_target.data());
        const bool local_valid =
            ldpc_test::syndrome_of(pcm, std::span(rewrite_trace[0].hard).first(std::size_t(pcm.bit_count))) == local_target;
        expect(local_valid && rewrite_trace[0].hard[std::size_t(rewritten->sector(0).columns)] != 0,
                "nonzero repaired auxiliary satisfies every row of the full rewritten PCM");
    }
    expect(reference.valid && syndrome_of(rewritten_input, reference.bits) == rewrite_target &&
                rewrite_decoder.decode_logical(rewrite_target) == logicals_of(rewritten_input, reference.bits),
            "rewritten intervisit repair lifts and proves the original parent model");
    std::cout << "  intervisit coupled " << (sizeof(T) == 4 ? "f32" : "f64")
              << ": 4 scalar recipes, partial tile, mixed paths, first-valid refusal, rewritten auxiliary\n";
}

}  // namespace

int main() {
    test_intervisit_repair<float>();
    test_intervisit_repair<double>();
    test_intervisit_extended<float>();
    test_intervisit_extended<double>();
    test_solver_pool_budget_refused();
    test_hard_check_reuse();
    test_path_store_hard_export<float>();
    test_path_store_hard_export<double>();
    test_multipass_recurrence();
    test_exact_interface_recurrence();
    test_explicit_path_composition();
    test_validation();
    test_refill_refinement_counts();
    test_lift();
    test_lift_lanes();
    test_content_tie();
    test_unique_optimum_certificate();
    test_unique_optimum_exit();
    test_canonical_lift();
    test_sparse_sector_candidate_cost<float>();
    test_sparse_sector_candidate_cost<double>();
    test_projection_tables();
    test_model_facts();
    test_routes();
    test_tiny_models();
    test_team_counters();
    test_team_order();
    test_first_deal();
    test_short_shot_team();
    test_batch_zero_rows();
    test_worker_lines();
    test_pass_plan();
    test_graph_work_counters();
    test_path_support();
    test_marginal_table();
    test_shared_terminal_pool();
    test_terminal_pool_narrowing();
    test_logical_calls_in_turn();
    test_single_sector();
    test_first_valid_rows();
    test_terminal_stages();
    test_member_thresholds();
    expect(ldpc::sector_split_seam::threshold_mismatches.load() == 0,
           "every threshold in member order is the dense pass over the two rows");
    return ldpc_test::finish();
}
