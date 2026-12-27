// higher_order_decoder.cpp
//
// The higher-order OSD and LSD searches (src_cpp/ldpc/decoders/higher_order/) against dense references:
//   1. OSD-E and OSD-CS: the cost is the minimum over ldpc v2's candidates (the greedy pivots in ascending soft
//      input, the free columns in that order) and the order-0 correction, and the correction is that candidate where
//      the minimum is unique. An order that covers every free column gives the minimum over every solution;
//   2. LSD-E and LSD-CS: the same on the columns of every cluster, in turn, after the cluster growth, which is held
//      to its rule, the clusters that meet included;
//   3. H x = s, and a bounded worker clone, whose exit trim releases clusters, returns the owner's rows. A NaN soft
//      input is the last key, and a matrix without column lists or an order out of range is refused;
//   4. the refinement after the search: H x = s, a weight in log((1 - p) / p) that is never above the search's, the
//      rows of a bounded clone, OsdDecoder's own refined row where the OSD search stays at order 0, and the search's
//      row where it weighs less than the LSD refinement's gate;
//   5. the pipelines: a batch on a team equals the single shots, and its logical rows are the corrections' projection.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/higher_order/higher_order_decoder.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wsign-conversion"  // the references index by the matrix's int columns and rows

using ldpc_test::expect, ldpc_test::finish;

namespace {

using namespace ldpc;
using Bytes = std::vector<std::uint8_t>;
using Weights = std::vector<std::int64_t>;

long long improved[2][2] = {};  // [LSD][CS]: solves that moved off order 0, so that no check passes vacuously
long long grown = 0;            // steps of the growth rule
long long moved_on = 0;         // steps after a turn's cluster went into another one

PCM random_code(std::mt19937& rng, int checks, int bits, int column_weight) {
    std::vector<std::vector<int>> rows(static_cast<std::size_t>(checks));
    for (int bit = 0; bit < bits; ++bit)
        for (int k = 0; k < 1 + static_cast<int>(rng() % static_cast<unsigned>(column_weight)); ++k)
            {
            auto& row = rows[rng() % rows.size()];
            if (row.empty() || row.back() != bit) row.push_back(bit);
        }
    PCM pcm = ldpc_test::pcm_from_rows(bits, rows);
    pcm.ensure_csc();
    return pcm;
}

std::int64_t cost_of(const Bytes& x, const Weights& w) {
    std::int64_t sum = 0;
    for (std::size_t bit = 0; bit < x.size(); ++bit) sum += x[bit] ? w[bit] : 0;
    return sum;
}

// The search on `columns`, by solving the pivots anew for every candidate. `unique` is whether one row attains the
// minimum; `rank` is the rank of the columns.
struct Reference {
    Bytes best;
    bool unique = true;
    int rank = 0;

    Reference(const PCM& pcm, const std::vector<int>& columns, const std::vector<double>& key, const Weights& w,
              OrderMethod method, int order, const Bytes& given)
        : best(given) {
        std::vector<int> sorted = columns;
        std::sort(sorted.begin(), sorted.end(),
                  [&](int a, int b) { return key[a] < key[b] || (key[a] == key[b] && a < b); });
        const std::size_t m = static_cast<std::size_t>(pcm.check_count);
        std::vector<Bytes> basis;  // reduced columns, then the pivots each sums
        std::vector<std::size_t> lead;
        std::vector<int> pivots, free;
        const auto reduce = [&](Bytes v) {
            for (std::size_t k = 0; k < basis.size(); ++k)
                if (v[lead[k]]) for (std::size_t r = 0; r < v.size(); ++r) v[r] ^= basis[k][r];
            return v;
        };
        const auto column = [&](int bit) {
            Bytes v(m + columns.size());
            for (int k = pcm.csc_ptr[bit]; k < pcm.csc_ptr[bit + 1]; ++k) v[pcm.csc_ind[k]] = 1;
            return v;
        };
        for (const int bit : sorted) {
            Bytes v = reduce(column(bit));
            const std::size_t at = static_cast<std::size_t>(std::find(v.begin(), v.begin() + static_cast<long>(m), 1) - v.begin());
            if (at == m) { free.push_back(bit); continue; }
            v[m + pivots.size()] = 1;
            basis.push_back(v);
            lead.push_back(at);
            pivots.push_back(bit);
        }
        rank = static_cast<int>(pivots.size());
        std::int64_t best_cost = cost_of(given, w);
        const auto consider = [&](const std::vector<int>& on) {
            Bytes rhs(m + columns.size());
            for (const int bit : columns)
                if (given[bit]) { const Bytes v = column(bit); for (std::size_t r = 0; r < m; ++r) rhs[r] ^= v[r]; }
            for (const int bit : on) { const Bytes v = column(bit); for (std::size_t r = 0; r < m; ++r) rhs[r] ^= v[r]; }
            rhs = reduce(rhs);
            Bytes x = given;
            for (const int bit : columns) x[bit] = 0;
            for (const int bit : on) x[bit] = 1;
            for (std::size_t p = 0; p < pivots.size(); ++p) x[pivots[p]] = rhs[m + p];
            const std::int64_t cost = cost_of(x, w);
            if (cost == best_cost && x != best) unique = false;
            if (cost < best_cost) { best_cost = cost; best = x; unique = true; }
        };
        consider({});
        const std::size_t width = std::min(static_cast<std::size_t>(order), free.size());
        if (method == OrderMethod::Exhaustive) {
            for (std::uint64_t mask = 1; mask < std::uint64_t{1} << width; ++mask) {
                std::vector<int> on;
                for (std::size_t k = 0; k < width; ++k) if ((mask >> k) & 1U) on.push_back(free[k]);
                consider(on);
            }
        } else {
            for (const int bit : free) consider({bit});
            for (std::size_t a = 0; a < width; ++a) for (std::size_t b = a + 1; b < width; ++b) consider({free[a], free[b]});
        }
    }
};

// The growth of the order-0 clusters, each in turn, to `order` free columns: one lowest-LLR neighbour a step. A step
// that meets other clusters goes on with the union, which the largest of them keeps, or of equals the first.
void grow(const PCM& pcm, std::vector<std::set<int>>& clusters, const std::vector<double>& key, int order) {
    const Weights none(key.size());
    const auto near = [&](int bit) {
        std::set<int> bits;
        for (int k = pcm.csc_ptr[bit]; k < pcm.csc_ptr[bit + 1]; ++k)
            bits.insert(pcm.csr_ind.begin() + pcm.csr_ptr[pcm.csc_ind[k]], pcm.csr_ind.begin() + pcm.csr_ptr[pcm.csc_ind[k] + 1]);
        return bits;
    };
    for (std::size_t turn = 0; turn < clusters.size(); ++turn) {
        std::size_t id = turn;
        const std::size_t steps = std::min(static_cast<std::size_t>(order), clusters[id].size() + 1U);
        for (std::size_t step = 0; step < steps && !clusters[id].empty(); ++step) {
            const std::vector<int> list(clusters[id].begin(), clusters[id].end());
            const Reference r(pcm, list, key, none, OrderMethod::CombinationSweep, 0, Bytes(key.size()));
            if (static_cast<int>(list.size()) - r.rank >= order) break;
            int next = -1;
            for (const int bit : list)
                for (const int other : near(bit))
                    if (!clusters[id].contains(other) && (next < 0 || key[other] < key[next] || (key[other] == key[next] && other < next))) next = other;
            if (next < 0) break;
            clusters[id].insert(next);
            ++grown;
            moved_on += id != turn;
            const std::set<int> met = near(next);
            std::set<int> all;
            std::size_t keep = id;
            for (std::size_t at = 0; at < clusters.size(); ++at) {
                if (std::none_of(clusters[at].begin(), clusters[at].end(), [&](int bit) { return met.contains(bit); })) continue;
                all.insert(clusters[at].begin(), clusters[at].end());
                const std::size_t size = clusters[at].size(), best = clusters[keep].size();
                if (size > best || (size == best && at < keep)) keep = at;
            }
            for (std::set<int>& cluster : clusters)
                if (!cluster.empty() && all.contains(*cluster.begin())) cluster.clear();
            clusters[keep] = all;
            id = keep;
        }
    }
}

template <typename T, class Order0>
void solver_against_reference() {
    constexpr bool kLsd = std::is_same_v<Order0, LsdDecoder<T>>;
    using Solver = detail::HigherOrderSolver<T, Order0>;
    std::mt19937 rng(kLsd ? 11U : 7U);
    for (int trial = 0; trial < 16; ++trial) {
        const int checks = 8 + trial, bits = 2 * checks + trial % 5;
        const PCM pcm = random_code(rng, checks, bits, kLsd ? 2 : 4);
        std::vector<T> probs(static_cast<std::size_t>(bits));
        const bool uniform = trial % 4 == 3;
        for (T& p : probs) p = static_cast<T>(uniform ? 0.05 : 0.02 + 0.2 * std::uniform_real_distribution<>()(rng));
        const auto odds = std::make_shared<const Weights>(channel_detail::fixed_prior_weights_from_probs<T>(probs));
        Weights w(static_cast<std::size_t>(bits));
        for (std::size_t b = 0; b < w.size(); ++b) w[b] = std::llround(std::log(1.0 / static_cast<double>(probs[b])) * (1 << 20));
        for (const OrderMethod method : {OrderMethod::Exhaustive, OrderMethod::CombinationSweep}) {
            for (const int order : {1, 3, 7}) {
                typename Solver::Options options;
                options.method = method;
                options.order = order;
                Solver solver(pcm, options);
                solver.set_osd_refine_priors(odds);
                Solver worker(solver, typename Solver::CloneTag{});
                if constexpr (kLsd) worker.bound_retention();
                Order0 plain(pcm, options);
                const std::string tag = std::string(kLsd ? "LSD" : "OSD") + (method == OrderMethod::Exhaustive ? "-E" : "-CS") +
                                        " order " + std::to_string(order) + " trial " + std::to_string(trial);
                for (int shot = 0; shot < 12; ++shot) {
                    Bytes error(static_cast<std::size_t>(bits));
                    std::vector<T> llr(error.size());
                    std::vector<double> key(error.size());
                    for (std::size_t b = 0; b < error.size(); ++b) {
                        error[b] = std::uniform_real_distribution<>()(rng) < static_cast<double>(probs[b]);
                        llr[b] = static_cast<T>((error[b] ? 0.5 : 2.0) + (uniform ? 0.0 : 1.5 * std::normal_distribution<>()(rng)));
                        key[b] = static_cast<double>(llr[b]);
                    }
                    const Bytes s = ldpc_test::syndrome_of(pcm, error);
                    const std::span<const T> soft(llr);
                    const Bytes got = solver.solve_prevalidated(s, soft);
                    expect(solver.last_satisfied() && ldpc_test::syndrome_of(pcm, got) == s, tag + ": H x != s");
                    expect(worker.solve_prevalidated(s, soft) == got, tag + ": a bounded clone's row differs");
                    Bytes expected;
                    bool unique = true;
                    if constexpr (kLsd) {
                        std::vector<char> seen(error.size());
                        std::vector<std::set<int>> clusters, now;
                        detail::HigherOrderAccess::solve(plain, detail::SyndromeView(s), soft, 0, expected,
                            [&](const std::vector<int>& columns, int) { clusters.emplace_back(columns.begin(), columns.end()); });
                        grow(pcm, clusters, key, order);
                        detail::HigherOrderAccess::solve(plain, detail::SyndromeView(s), soft, order, expected,
                                                         [&](const std::vector<int>& columns, int rank) {
                            for (const int bit : columns) expect(!std::exchange(seen[bit], 1), tag + ": a column in two clusters");
                            const Reference r(pcm, columns, key, w, method, order, expected);
                            expect(r.rank == rank, tag + ": the cluster's rank");
                            now.emplace_back(columns.begin(), columns.end());
                            expected = r.best;
                            unique = unique && r.unique;
                        });
                        std::erase(clusters, std::set<int>{});
                        expect(now == clusters, tag + ": the clusters' growth");
                    } else {
                        std::vector<int> columns(error.size());
                        std::iota(columns.begin(), columns.end(), 0);
                        const Bytes base = plain.solve(s, llr);
                        const Reference r(pcm, columns, key, w, method, order, base);
                        improved[0][method == OrderMethod::CombinationSweep] += got != base;
                        expected = r.best;
                        unique = r.unique;
                    }
                    const std::int64_t slack = static_cast<std::int64_t>(bits);  // the fixed point's rounding
                    expect(std::abs(cost_of(got, w) - cost_of(expected, w)) <= slack, tag + ": not the reference's cost");
                    if (unique && !uniform) expect(got == expected, tag + ": not the reference's correction");
                    if constexpr (kLsd) improved[1][method == OrderMethod::CombinationSweep] += got != plain.solve(Bytes(s), llr);
                }
            }
        }
    }
}

// Faults of weight 6 to 9, and every other shot has few of them, so that corrections lie on both sides of the LSD
// refinement's gate. A correction of the search below it holds no cluster that passes it.
template <typename T, class Order0>
void refinement_after_the_search() {
    constexpr bool kLsd = std::is_same_v<Order0, LsdDecoder<T>>;
    using Solver = detail::HigherOrderSolver<T, Order0>;
    std::mt19937 rng(kLsd ? 19U : 17U);
    int moved = 0, stayed = 0, light = 0;
    for (int trial = 0; trial < 6; ++trial) {
        const PCM pcm = random_code(rng, 40, 120 + trial, 3);
        std::vector<T> probs(static_cast<std::size_t>(pcm.bit_count));
        for (T& p : probs) p = static_cast<T>(std::exp(-6.0 - 3.0 * std::uniform_real_distribution<>()(rng)));
        const auto odds = std::make_shared<const Weights>(channel_detail::fixed_prior_weights_from_probs<T>(probs));
        for (const OrderMethod method : {OrderMethod::Exhaustive, OrderMethod::CombinationSweep}) {
            for (const int count : {1, 16, 1024}) {
                typename Solver::Options options, with;
                options.method = method;
                options.order = trial % 2 ? 1 : 5;
                with = options;
                if constexpr (kLsd) with.lsd_refine = static_cast<std::int16_t>(count);
                else with.osd_refine = count;
                Solver search(pcm, options), both(pcm, with);
                search.set_osd_refine_priors(odds);
                both.set_osd_refine_priors(odds);
                Solver worker(both, typename Solver::CloneTag{});
                if constexpr (kLsd) worker.bound_retention();
                Order0 plain(pcm, options), refined(pcm, with);
                if constexpr (!kLsd) refined.set_osd_refine_priors(odds);
                const std::string tag = std::string(kLsd ? "LSD" : "OSD") + " refinement " + std::to_string(count) + " trial " +
                                        std::to_string(trial);
                for (int shot = 0; shot < 30; ++shot) {
                    Bytes error(probs.size());
                    std::vector<T> llr(error.size());
                    for (std::size_t b = 0; b < error.size(); ++b) {
                        error[b] = rng() % (shot % 2 ? 8U : 24U) == 0U;
                        llr[b] = std::normal_distribution<T>(error[b] ? T{1} : T{2}, T{1})(rng);
                    }
                    const Bytes s = ldpc_test::syndrome_of(pcm, error);
                    const std::span<const T> soft(llr);
                    const Bytes first = search.solve_prevalidated(s, soft), got = both.solve_prevalidated(s, soft);
                    expect(both.last_satisfied() && ldpc_test::syndrome_of(pcm, got) == s, tag + ": H x != s");
                    expect(cost_of(got, *odds) <= cost_of(first, *odds), tag + ": less likely than the search's correction");
                    expect(worker.solve_prevalidated(s, soft) == got, tag + ": a bounded clone's row differs");
                    moved += got != first;
                    if constexpr (kLsd) {
                        if (cost_of(first, *odds) >= lsd_detail::refine_pipeline_constants(count).gate) continue;
                        ++light;
                        expect(got == first, tag + ": a correction below the gate moved");
                    } else {
                        if (first != plain.solve(s, llr)) continue;
                        ++stayed;
                        expect(got == refined.solve(s, llr), tag + ": not the stock refinement of order 0");
                    }
                }
            }
        }
    }
    expect(moved > 0 && (kLsd ? light : stayed) > 0,
          "the refinement after a search never moved, or no search stayed at order 0 or below the gate");
    std::printf("%s: moved by the refinement %d, searches at order 0 %d, below the gate %d\n", kLsd ? "LSD" : "OSD", moved, stayed,
                light);
}

void exhaustive_is_minimal() {
    std::mt19937 rng(5U);
    for (int trial = 0; trial < 10; ++trial) {
        const int bits = 12 + trial % 4;
        const PCM pcm = random_code(rng, 6, bits, 3);
        std::vector<double> probs(static_cast<std::size_t>(bits));
        for (double& p : probs) p = 0.02 + 0.3 * std::uniform_real_distribution<>()(rng);
        const Weights odds = channel_detail::fixed_prior_weights_from_probs<double>(probs);
        using Solver = detail::HigherOrderSolver<double, OsdDecoder<double>>;
        Solver::Options options;
        options.method = OrderMethod::Exhaustive;
        options.order = 20;
        Solver solver(pcm, options);
        solver.set_osd_refine_priors(std::make_shared<const Weights>(odds));
        for (int shot = 0; shot < 8; ++shot) {
            Bytes error(static_cast<std::size_t>(bits));
            for (auto& bit : error) bit = rng() & 1U;
            const Bytes s = ldpc_test::syndrome_of(pcm, error);
            const auto weigh = [&](const Bytes& x) {
                double sum = 0.0;
                for (std::size_t b = 0; b < x.size(); ++b) sum -= x[b] ? std::log(probs[b]) : 0.0;
                return sum;
            };
            double best = std::numeric_limits<double>::infinity();
            for (unsigned mask = 0; mask < 1U << bits; ++mask) {
                Bytes x(error.size());
                for (int b = 0; b < bits; ++b) x[b] = (mask >> b) & 1U;
                if (ldpc_test::syndrome_of(pcm, x) == s) best = std::min(best, weigh(x));
            }
            expect(std::fabs(weigh(solver.solve_prevalidated(s, std::span<const double>(probs))) - best) < 1e-4,
                  "OSD-E over every free column is not minimal");
        }
    }
}

// More defects than the slots a bounded clone keeps: its exit trim releases clusters the search has read.
void a_trimmed_clone_equals_its_owner() {
    std::mt19937 rng(9U);
    const PCM pcm = random_code(rng, 6000, 12000, 2);
    using Solver = detail::HigherOrderSolver<float, LsdDecoder<float>>;
    Solver::Options options;
    options.order = 3;
    Solver solver(pcm, options);
    solver.set_osd_refine_priors(std::make_shared<const Weights>(
        channel_detail::fixed_prior_weights_from_probs<float>(std::vector<float>(12000, 0.1F))));
    Solver worker(solver, Solver::CloneTag{});
    worker.bound_retention();
    Bytes error(12000);
    std::vector<float> llr(error.size());
    for (std::size_t b = 0; b < error.size(); ++b) {
        error[b] = rng() % 4U == 0U;
        llr[b] = std::normal_distribution<float>(error[b] ? 0.5F : 2.0F, 1.0F)(rng);
    }
    const Bytes s = ldpc_test::syndrome_of(pcm, error);
    const Bytes rows = solver.solve_prevalidated(s, std::span<const float>(llr));
    expect(ldpc_test::syndrome_of(pcm, rows) == s && worker.solve_prevalidated(s, std::span<const float>(llr)) == rows,
          "a trimmed clone's row differs");
}

void a_nan_is_the_last_key() {
    std::mt19937 rng(13U);
    const PCM pcm = random_code(rng, 40, 100, 2);
    using Solver = detail::HigherOrderSolver<float, LsdDecoder<float>>;
    Solver::Options options;
    options.order = 6;
    Solver solver(pcm, options);
    solver.set_osd_refine_priors(std::make_shared<const Weights>(
        channel_detail::fixed_prior_weights_from_probs<float>(std::vector<float>(100, 0.1F))));
    for (int shot = 0; shot < 50; ++shot) {
        Bytes error(100);
        std::vector<float> nan(error.size()), last(error.size());
        for (std::size_t b = 0; b < error.size(); ++b) {
            error[b] = rng() % 8U == 0U;
            last[b] = std::normal_distribution<float>(error[b] ? 0.5F : 2.0F, 1.0F)(rng);
            nan[b] = last[b];
            if (rng() % 3U == 0U) {
                last[b] = std::numeric_limits<float>::infinity();
                nan[b] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        const Bytes s = ldpc_test::syndrome_of(pcm, error);
        const Bytes row = solver.solve_prevalidated(s, std::span<const float>(last));
        expect(solver.solve_prevalidated(s, std::span<const float>(nan)) == row, "a NaN soft input is not the last key");
    }
}

void refusals() {
    const auto refused = [](const PCM& pcm, OrderMethod method, int order) {
        try { detail::OrderSearch<float> search(pcm, method, order); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    PCM pcm(1, 2, {0, 2}, {0, 1});
    expect(refused(pcm, OrderMethod::CombinationSweep, 1), "a matrix without column lists is taken");
    pcm.ensure_csc();
    for (const int order : {-1, 0, 21}) expect(refused(pcm, OrderMethod::Exhaustive, order), "an order out of range is taken");
    expect(!refused(pcm, OrderMethod::Exhaustive, 20) && !refused(pcm, OrderMethod::CombinationSweep, 21), "an order is refused");
}

template <class Decoder>
void pipeline_batches(int refinement) {
    using T = typename Decoder::message_type;
    std::mt19937 rng(3U);
    const PCM pcm = random_code(rng, 40, 100, 3), logical = random_code(rng, 6, 100, 1);
    const std::vector<T> probs(100, static_cast<T>(0.04));
    BpOptions<T> bp;
    bp.max_iterations = 2;
    typename Decoder::Options options;
    options.order = 5;
    if constexpr (requires { options.osd_refine; }) options.osd_refine = refinement;
    else options.lsd_refine = static_cast<std::int16_t>(refinement);
    Decoder decoder(pcm, probs, bp, options);
    std::vector<Bytes> syndromes(200), rows, logicals;
    for (Bytes& s : syndromes) {
        Bytes error(100);
        for (auto& bit : error) bit = rng() % 20U == 0U;
        s = ldpc_test::syndrome_of(pcm, error);
    }
    decoder.batch_decode(syndromes, rows, nullptr, 4);
    expect(decoder.repair_invocations() > 20U, "the pipeline repaired too few shots");
    for (std::size_t shot = 0; shot < rows.size(); ++shot) {
        expect(ldpc_test::syndrome_of(pcm, rows[shot]) == syndromes[shot], "pipeline: H x != s");
        expect(decoder.decode(syndromes[shot]) == rows[shot], "pipeline: the batch differs from the single shot");
    }
    decoder.set_logical_observables(logical);
    decoder.batch_decode_logical(syndromes, logicals, nullptr, 4);
    for (std::size_t shot = 0; shot < rows.size(); ++shot)
        expect(logicals[shot] == ldpc_test::syndrome_of(logical, rows[shot]), "pipeline: a logical row is not its projection");
}

}  // namespace

int main() {
    solver_against_reference<float, OsdDecoder<float>>();
    solver_against_reference<double, OsdDecoder<double>>();
    solver_against_reference<float, LsdDecoder<float>>();
    solver_against_reference<double, LsdDecoder<double>>();
    exhaustive_is_minimal();
    a_trimmed_clone_equals_its_owner();
    a_nan_is_the_last_key();
    refusals();
    refinement_after_the_search<float, OsdDecoder<float>>();
    refinement_after_the_search<double, OsdDecoder<double>>();
    refinement_after_the_search<float, LsdDecoder<float>>();
    refinement_after_the_search<double, LsdDecoder<double>>();
    for (const int refinement : {0, 32}) {
        pipeline_batches<BpOsdHigherOrderDecoder<float>>(refinement);
        pipeline_batches<BpOsdHigherOrderDecoder<double>>(refinement);
        pipeline_batches<BpLsdHigherOrderDecoder<float>>(refinement);
        pipeline_batches<BpLsdHigherOrderDecoder<double>>(refinement);
    }
    std::printf("moved off order 0: OSD-E %lld, OSD-CS %lld, LSD-E %lld, LSD-CS %lld\n", improved[0][0], improved[0][1],
                improved[1][0], improved[1][1]);
    for (const auto& family : improved) for (const long long moved : family) expect(moved > 0, "a search never moved");
    expect(grown > 0 && moved_on > 0, "no cluster grew, or none after it went into another");
    std::printf("growth steps %lld, after a merge into another cluster %lld\n", grown, moved_on);
    return finish();
}
