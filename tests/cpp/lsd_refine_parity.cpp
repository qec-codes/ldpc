// lsd_refine_parity.cpp: the refinement of LSD-0 is the plain descent over the witnesses that the solver found.
//
// Per shot: a decoder without the refinement gives the first correction, the oracle in support/lsd_refine_reference.hpp
// descends from it over the witnesses that the refining decoder caught, and the two final corrections agree. Also held:
// each witness adds up to zero on every check, no correction becomes dearer, a full arena publishes the first
// correction, the gate counts the clusters at or above it, the growth picks the column that a scan picks, and the prior
// weights are those of the channel that a call names.

#include "ldpc/decoders/core/channel_llr.hpp"
#include "ldpc/decoders/lsd/lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_lsd_decoder.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/lsd_access.hpp"
#include "support/lsd_refine_reference.hpp"
#include "support/pcm_fixtures.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using ldpc::PCM, ldpc::lsd_detail::RefineConstants;
using ldpc::channel_detail::fixed_prior_weight, ldpc::channel_detail::fixed_prior_weights;
using ldpc_test::expect, ldpc_test::syndrome_of;
using Access = ldpc::lsd_detail::ClusterParallelAccess;
using Bytes = std::vector<std::uint8_t>;
using Rng = std::mt19937_64;
using Weights = std::vector<std::int64_t>;

constexpr std::int64_t kUnit = std::int64_t{1} << 20;  // the weight of one LLR
constexpr std::int64_t kNoGate = std::numeric_limits<std::int64_t>::min();

// The rank of a column under a shift, where a sum of two int would not fit.
constexpr int kMostColumns = std::numeric_limits<int>::max();
static_assert(ldpc::lsd_detail::cyclic_rank(kMostColumns - 1, kMostColumns, kMostColumns - 1) == kMostColumns - 2);
static_assert(ldpc::lsd_detail::cyclic_rank(1, kMostColumns, kMostColumns - 1) == 0);
static_assert(ldpc::lsd_detail::cyclic_rank(0, kMostColumns, kMostColumns - 1) == kMostColumns - 1);

ldpc_test::Tally tally;
double low_index_gate = 0.0;  // of the decoders below: as the library has it at 0, and negative for every shot

template <typename T>
ldpc::LsdDecoder<T> refining_decoder(const PCM& pcm, ldpc::LsdOptions<T> options, const RefineConstants& constants,
                                     const std::vector<double>& llrs) {
    options.lsd_refine = static_cast<decltype(options.lsd_refine)>(constants.witnesses);
    ldpc::LsdDecoder<T> out(pcm, options);
    if (low_index_gate < 0.0) Access::set_low_index_gate(out, low_index_gate);
    out.set_refine_priors(std::make_shared<const Weights>(fixed_prior_weights(llrs)), constants);
    return out;
}

// Columns of weight three. Half of them repeat an earlier one, as equivalent faults of a circuit do, so that growth
// meets dependent columns.
PCM code_with_copies(Rng& rng, int checks, int bits) {
    std::vector<std::vector<int>> rows(static_cast<std::size_t>(checks)), columns;
    for (int bit = 0; bit < bits; ++bit) {
        std::vector<int> column;
        if (bit > 0 && rng() % 2U == 0U) column = columns[rng() % columns.size()];
        while (column.size() < 3U) {
            const int check = static_cast<int>(rng() % rows.size());
            if (std::find(column.begin(), column.end(), check) == column.end()) column.push_back(check);
        }
        for (const int check : column) rows[static_cast<std::size_t>(check)].push_back(bit);
        columns.push_back(column);
    }
    return ldpc_test::pcm_from_rows(bits, rows);
}

std::int64_t weight_of(const Bytes& correction, const Weights& weights) {
    std::int64_t sum = 0;
    for (std::size_t bit = 0; bit < correction.size(); ++bit) sum += correction[bit] != 0U ? weights[bit] : 0;
    return sum;
}

// The witnesses of the last solve by cluster, in the order of their capture.
std::vector<ldpc_reference::Witnesses> caught_witnesses(const ldpc::lsd_detail::RefineState& state) {
    // The columns of all witnesses together may be more than an int counts.
    static_assert(std::is_same_v<decltype(state.run_end)::value_type, std::size_t>);
    std::map<int, ldpc_reference::Witnesses> by_cluster;
    std::size_t begin = 0;
    for (std::size_t run = 0; run < state.run_owner.size(); ++run) {
        const auto* const columns = state.run_bits.data();
        if (state.run_owner[run] >= 0) {
            by_cluster[state.run_owner[run]].emplace_back(columns + begin, columns + state.run_end[run]);
        }
        begin = state.run_end[run];
    }
    std::vector<ldpc_reference::Witnesses> out;
    for (auto& cluster : by_cluster) out.push_back(std::move(cluster.second));
    return out;
}

void check_against_descent(const std::string& name, const RefineConstants& constants) {
    Rng rng(77U + static_cast<unsigned>(constants.arena));
    for (int code = 0; code < 12; ++code) {
        const int checks = 30 + static_cast<int>(rng() % 30U), bits = 2 * checks;
        const PCM pcm = code_with_copies(rng, checks, bits);
        std::vector<double> llrs;
        for (int bit = 0; bit < bits; ++bit) {
            const double p = 0.01 + 0.2 * static_cast<double>(rng() % 1000U) / 1000.0;
            llrs.push_back(std::log((1.0 - p) / p));
        }
        const Weights weights = fixed_prior_weights(llrs);
        ldpc::LsdDecoder<double> plain(pcm);
        auto refining = refining_decoder<double>(pcm, {}, constants, llrs);
        plain.set_channel_llrs(llrs);
        refining.set_channel_llrs(llrs);
        refining.set_refine_priors(std::make_shared<const Weights>(weights), constants);
        std::vector<Bytes> syndromes, refined, batch;
        for (int shot = 0; shot < 60; ++shot) {
            Bytes error;
            for (int bit = 0; bit < bits; ++bit) error.push_back(rng() % 1000U < 170U ? 1U : 0U);
            const Bytes syndrome = syndrome_of(pcm, error);
            const Bytes first = plain.solve(syndrome, llrs);
            const Bytes final = refining.solve(syndrome, llrs);
            const auto& state = *refining.refine_state();
            expect(plain.last_satisfied() && refining.last_satisfied() && syndrome_of(pcm, final) == syndrome,
                   name + ": the syndrome of a correction");
            expect(weight_of(final, weights) <= weight_of(first, weights), name + ": a dearer correction");
            if (state.full) {
                expect(final == first, name + ": the correction of a full arena");
            } else {
                const auto clusters = caught_witnesses(state);
                for (const auto& witnesses : clusters) {
                    for (const auto& witness : witnesses) {
                        Bytes columns(static_cast<std::size_t>(bits), 0U);
                        for (const int bit : witness) columns[static_cast<std::size_t>(bit)] ^= 1U;
                        expect(syndrome_of(pcm, columns) == Bytes(static_cast<std::size_t>(checks), 0U),
                               name + ": the syndrome of a witness");
                    }
                }
                expect(final == ldpc_reference::refine_reference(first, clusters, weights), name + ": the descent");
            }
            tally(name + ", moved", final != first);
            tally(name + ", full", state.full);
            syndromes.push_back(syndrome);
            refined.push_back(final);
        }
        refining.batch_decode(syndromes, batch, 4);
        expect(batch == refined, name + ": a batch");
    }
}

// A cluster collects witnesses from the gate on: at the weight of the lightest cluster all do, and one step above it
// that one does not.
void check_gate() {
    Rng rng(0x6A7EU);
    const PCM pcm = code_with_copies(rng, 60, 120);
    std::vector<double> llrs;
    for (int bit = 0; bit < pcm.bit_count; ++bit) llrs.push_back(1.0 + static_cast<double>(rng() % 4096U) / 1024.0);
    const Weights weights = fixed_prior_weights(llrs);
    ldpc::LsdDecoder<double> plain(pcm);
    for (int shot = 0; shot < 24; ++shot) {
        Bytes error(llrs.size(), 0U);
        for (int left = 6; left > 0; --left) error[rng() % error.size()] ^= 1U;
        const Bytes syndrome = syndrome_of(pcm, error);
        const Bytes first = plain.solve(syndrome, llrs);
        Weights heavy;
        for (int id = 0; id < Access::live_clusters(plain); ++id) {
            const auto& cluster = Access::clusters(plain)[static_cast<std::size_t>(id)];
            std::int64_t weight = 0;
            for (const int bit : cluster.bits) {
                weight += first[static_cast<std::size_t>(bit)] != 0U ? weights[static_cast<std::size_t>(bit)] : 0;
            }
            if (cluster.active) heavy.push_back(weight);
        }
        if (heavy.empty()) continue;
        const std::int64_t lightest = *std::min_element(heavy.begin(), heavy.end());
        for (const std::int64_t gate : {kNoGate, lightest, lightest + 1}) {
            auto refining = refining_decoder<double>(pcm, {}, {gate, 6, 6, 1 << 20, 1}, llrs);
            refining.solve(syndrome, llrs);
            const auto collecting =
                std::count_if(heavy.begin(), heavy.end(), [&](auto weight) { return weight >= gate; });
            expect(refining.refine_state()->collecting == collecting, "the clusters at the gate");
            tally("clusters below the gate", heavy.size() - static_cast<std::size_t>(collecting));
        }
    }
}

// A sector's constants on blocks of four equal columns on two checks: each lit block catches as many witnesses as a
// cluster keeps, four fill the arena, and the fifth is one too many.
void check_arena_of_a_sector(int witnesses) {
    constexpr int kBlocks = 6, kCopies = 4;
    const PCM pcm = ldpc_test::pcm_where(2 * kBlocks, kBlocks * kCopies,
                                         [](int check, int bit) { return bit / kCopies == check / 2; });
    std::vector<double> llrs;
    for (int bit = 0; bit < pcm.bit_count; ++bit) llrs.push_back(40.0 + bit % kCopies);
    ldpc::LsdDecoder<double> plain(pcm);
    auto refining = refining_decoder<double>(pcm, {}, ldpc::lsd_detail::refine_sector_constants(witnesses), llrs);
    for (int lit = 1; lit <= kBlocks; ++lit) {
        Bytes syndrome(2 * kBlocks, 0U);
        std::fill_n(syndrome.begin(), 2 * lit, std::uint8_t{1});
        const Bytes first = plain.solve(syndrome, llrs), final = refining.solve(syndrome, llrs);
        const auto& state = *refining.refine_state();
        expect(state.collecting == lit && state.full == (lit > 4) &&
                   (lit > 4 ? final == first : state.captures == lit * witnesses),
               "the arena of a sector with " + std::to_string(lit) + " clusters");
    }
}

// Three ways to choose the next column of a cluster agree while the refinement admits it: a scan over its rows, the
// first stage's choice with one kept value a row, and the growth's with two.
template <typename T>
void check_choices() {
    Rng rng(1163);
    for (int code = 0; code < 24; ++code) {
        const int checks = 30 + static_cast<int>(rng() % 30U), bits = 2 * checks;
        const PCM pcm = ldpc_test::weight_three_pcm(checks, bits, static_cast<std::uint32_t>(rng()));
        const char* const kind = std::array{"distinct keys", "equal keys", "NaN keys"}[static_cast<unsigned>(code % 3)];
        std::vector<T> keys;
        for (int bit = 0; bit < bits; ++bit) {
            double key = 0.5 + static_cast<double>(rng() % 100000U) / 10000.0;
            if (code % 3 == 1) key = static_cast<double>(1U + rng() % 3U);
            if (code % 3 == 2 && rng() % 4U != 0U) key = std::numeric_limits<double>::quiet_NaN();
            keys.push_back(static_cast<T>(key));
        }
        if (code % 3 == 1) {
            constexpr T inf = std::numeric_limits<T>::infinity();
            std::copy_n(std::array{-T(0), T(0), -inf, inf}.begin(), 4, keys.begin());
        }
        ldpc::LsdOptions<T> options;
        options.candidate_tie_shift = code % 2 == 0 ? 0 : bits - 1;
        auto decoder =
            refining_decoder<T>(pcm, options, {kNoGate, 4, 4, 1 << 20, 1}, std::vector<double>(keys.size(), 1.0));
        for (int shot = 0; shot < 30; ++shot) {
            Bytes error(keys.size(), 0U);
            for (int left = 2 + shot % 5; left > 0; --left) error[rng() % error.size()] ^= 1U;
            const Bytes syndrome = syndrome_of(pcm, error);
            Access::solve(decoder, syndrome, keys);
            for (int id = 0; id < Access::live_clusters(decoder); ++id) {
                auto& cluster = Access::clusters(decoder)[static_cast<std::size_t>(id)];
                for (int round = 0; round < 6 && cluster.active && cluster.valid && !cluster.heap_active; ++round) {
                    const int grown = Access::refine_pick<T>(decoder, cluster);
                    const std::vector<int> rows = cluster.boundary_checks;  // the growth's order, which the others thin
                    const auto scanned = Access::bucket_pick<T>(decoder, cluster);
                    const int single = Access::single_pick<T>(decoder, cluster);
                    cluster.boundary_checks = rows;
                    expect(grown == single && scanned == (single < 0 ? std::vector<int>{} : std::vector{single}),
                           std::string("the next column, ") + kind);
                    if (single < 0) break;
                    tally(kind, code % 3 != 2 || std::isnan(keys[static_cast<std::size_t>(single)]));
                    Access::refine_admit<T>(decoder, id, single, ldpc::detail::SyndromeView(syndrome), keys);
                }
            }
        }
    }
}

// A chain of 400 columns whose two ways from check 99 to check 299 are the 200 inner columns and the 200 outer ones.
// LSD-0 finds the inner way, and the only witness, the whole chain, leads to the other: the weights decide.
void check_weights_of_a_call() {
    constexpr int kBits = 400;
    const PCM pcm =
        ldpc_test::pcm_where(kBits - 1, kBits, [](int check, int bit) { return bit == check || bit == check + 1; });
    const auto chain = [](double inner, double outer) {
        std::vector<double> out(kBits, outer);
        std::fill(out.begin() + 100, out.begin() + 300, inner);
        return out;
    };
    const std::vector<double> probs = chain(0.45, 0.3);
    Bytes syndrome(kBits - 1, 0U);
    syndrome[99] = syndrome[299] = 1U;
    ldpc::LsdOptions<double> options;
    options.lsd_refine = 256;

    // A channel update from the decoder's own LLRs, which BP writes over.
    ldpc::BpOptions<double> no_bp;
    no_bp.max_iterations = 0;
    ldpc::BpLsdDecoder<double> updated(pcm, std::vector<double>(kBits, 0.1), no_bp, options);
    updated.update_llrs(probs);
    updated.update_channel_probs(updated.channel_llrs());
    ldpc::BpLsdDecoder<double> fresh(pcm, probs, no_bp, options);
    Bytes inner(kBits, 0U);
    std::fill(inner.begin() + 100, inner.begin() + 300, std::uint8_t{1});
    expect(fresh.decode(syndrome) == inner && updated.decode(syndrome) == inner,
           "an update from the decoder's own LLRs");

    // A cluster takes as many columns as it may keep witnesses, and this witness takes the 200 outer ones.
    for (const int count : {199, 200}) {
        const auto constants = ldpc::lsd_detail::refine_pipeline_constants(count);
        auto refining = refining_decoder<double>(pcm, {}, constants, chain(0.8, 0.2));
        expect((refining.solve(syndrome, chain(0.2, 0.8)) == inner) == (count == 199), "the steps of the growth");
    }

    // A request with a channel of its own, to a decoder without one and to one with another.
    ldpc::LsdDecoder<double> without(pcm, options), other(pcm, options);
    other.set_channel_probs(chain(0.3, 0.45));
    const Bytes before = other.decode(syndrome);
    ldpc::DecodeRequest<double> request;
    request.syndrome = syndrome;
    request.channel = ldpc::BinarySymmetricChannel<double>{probs};
    expect(without.decode(request).output == inner && other.decode(request).output == inner,
           "the channel of a request");
    expect(other.decode(syndrome) == before, "the decoder's channel after a request");

    // Two columns of 41 or one of 60, and a batch whose workers refine as their decoder does at the call.
    ldpc::LsdDecoder<double> owner(PCM(2, 3, {0, 2, 4}, {0, 1, 0, 2}), options);
    owner.set_channel_llrs({60.0, 41.0, 41.0});
    for (const bool refines : {false, true, false}) {
        owner.set_refine(refines);
        std::vector<Bytes> rows;
        owner.batch_decode({{1, 1}, {1, 1}}, rows, 2);
        expect(rows[1] == owner.decode(Bytes{1, 1}) && (rows[1] == Bytes{1, 0, 0}) == refines, "a batch after set_refine");
    }
}

void check_fixed_point_weights() {
    expect(ldpc::lsd_detail::refine_pipeline_constants(8).gate == 40 * kUnit &&
               ldpc::lsd_detail::refine_sector_constants(8).gate == 30 * kUnit, "the gates that docs/repair.md gives");
    constexpr double inf = std::numeric_limits<double>::infinity();
    const double step = 1.0 / static_cast<double>(kUnit);
    const std::vector<double> llrs{0.0, 1.0, -2.5, 0.5 * step, -0.5 * step, 2048.0, 1e9, -1e9, inf, -inf, std::nan("")};
    const Weights expected{0, kUnit, -5 * kUnit / 2, 1, -1, 2048 * kUnit, 2048 * kUnit, -2048 * kUnit, 2048 * kUnit,
                           -2048 * kUnit, 2048 * kUnit};
    expect(fixed_prior_weights(llrs) == expected, "the weights of LLRs");
    const std::vector<float> probs{0.0F, 0.5F, 0.1F};
    const double p = static_cast<double>(probs[2]);
    expect(ldpc::channel_detail::fixed_prior_weights_from_probs<float>(probs) ==
               Weights{2048 * kUnit, 0, fixed_prior_weight(std::log((1.0 - p) / p))},
           "the weights of probabilities");
}

// This build has no trace, so a release build does not prove a correction at the end of its solve. A debug build does.
void check_closing_proof() {
    ldpc::LsdDecoder<float> decoder(PCM(2, 2, {0, 1, 2}, {0, 1}));
    const std::vector<float> llrs{1.0F, 2.0F};
    expect(decoder.solve({1, 0}, llrs) == Bytes{1, 0}, "the identity");
    bool refused = false;
    try {
        expect(Access::finish_mutated(decoder, {1, 0}, 1), "the clusters' own certificate");
    } catch (const std::exception&) {
        refused = true;
    }
#ifdef NDEBUG
    expect(!refused, "a release build proves a correction again");
#else
    expect(refused, "a debug build proves a correction");
#endif
}

}  // namespace

int main() {
    check_fixed_point_weights();
    check_weights_of_a_call();
    check_closing_proof();
    for (const double gate : {0.0, -1.0}) {
        low_index_gate = gate;
        check_choices<float>();
        check_choices<double>();
        check_against_descent("one column a step", {kNoGate, 6, 6, 1 << 20, 1});
        check_against_descent("four columns a step", {kNoGate, 6, 6, 1 << 20, 4});
        check_against_descent("one witness", {kNoGate, 6, 6, 1, 1});
        check_gate();
        check_arena_of_a_sector(1);
        check_arena_of_a_sector(3);
    }
    tally.expect_met({"one column a step, moved", "four columns a step, moved", "one witness, full",
                      "clusters below the gate", "distinct keys", "equal keys", "NaN keys"});
    expect(tally.of("one column a step, full") + tally.of("four columns a step, full") == 0U, "a large arena is full");
    tally.print();
    return ldpc_test::finish();
}
