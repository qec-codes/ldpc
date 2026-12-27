// int8_row_rounds.cpp: single rounds of the int8 row kernels, the plain decoder's (AVX-512, AVX2, NEON) and the
// ensemble's node lane, on the same cases. After each round every posterior code and every message must be right.
//
// Reference: bpsimd::layered_iteration_dense, the scalar round. Then the tiles of the node lane, at every width: each row
// in one tile, no shared column in a tile. Exit 77 without an int8 kernel.

#include "support/check.hpp"
#include "support/parity_support.hpp"

#include "ldpc/decoders/bp/cpu/simd/bp_simd_engine.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend_internal.hpp"
#include "ldpc/runtime/backend_registry.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace ldpc;
using namespace ldpc::ensemble_simd;
using ldpc_test::at, ldpc_test::expect, ldpc_test::SplitMix64;

namespace {

constexpr int kRounds = 4;

ldpc_test::Tally tally;

int draw(SplitMix64& rng, int count) { return static_cast<int>(rng.bounded(static_cast<std::size_t>(count))); }

// A graph, and the same one with its rows in the member's order; edge i of the second is edge `edge_of[i]` of the first.
struct Case {
    std::string label;
    int check_count = 0, bit_count = 0;
    std::vector<int> csr_ptr{0}, csr_ind, order, ordered_ptr{0}, ordered_ind, edge_of;
    std::vector<std::uint8_t> syndrome, ordered_syndrome;
    std::vector<std::int8_t> priors;
    std::int8_t offset_q = 0, mag_max = 127;
    std::int32_t norm_q15 = 0;
    int frac_bits = 1;
    bool transform = false, sticky = true;
};

// Rows of up to 48 edges without a pattern, or layers of short rows that share no column, some of them narrower than a
// register, in an order that keeps the layers.
Case make_case(SplitMix64& rng, int index, bool transform, bool sticky) {
    Case c;
    const bool layers = index % 2 == 0;
    std::vector<std::vector<int>> rows;
    if (layers) {
        const int width = 1 + draw(rng, index % 3 == 0 ? 8 : 40);
        c.bit_count = 6 * width;
        for (int row = 0; row < 4 * width; ++row) {
            const int degree = row % 11 == 0 ? 1 : row % 19 == 0 ? 0 : 6;
            rows.emplace_back();
            for (int slot = 0; slot < degree; ++slot) rows.back().push_back(row % width * 6 + slot);
        }
        for (int layer = 0; layer < 4; ++layer) {
            for (const int row : ldpc_test::shuffled(rng, width)) c.order.push_back(layer * width + row);
        }
    } else {
        c.bit_count = 64 + draw(rng, 96);
        const int degrees[] = {17, 16, 9, 4, 48, 47, 1, 2, 0};
        const int row_count = 20 + draw(rng, 24);
        for (int row = 0; row < row_count; ++row) {
            std::vector<int> columns = ldpc_test::shuffled(rng, c.bit_count);
            columns.resize(static_cast<std::size_t>(degrees[row % 9]));
            std::sort(columns.begin(), columns.end());
            rows.push_back(columns);
        }
        c.order = ldpc_test::shuffled(rng, static_cast<int>(rows.size()));
    }
    c.check_count = static_cast<int>(rows.size());
    for (const std::vector<int>& row : rows) {
        c.csr_ind.insert(c.csr_ind.end(), row.begin(), row.end());
        c.csr_ptr.push_back(static_cast<int>(c.csr_ind.size()));
        c.syndrome.push_back(index % 7 != 0 && draw(rng, 2) == 1 ? 1U : 0U);
    }
    for (const int row : c.order) {
        for (int edge = at(c.csr_ptr, row); edge < at(c.csr_ptr, row + 1); ++edge) {
            c.edge_of.push_back(edge);
            c.ordered_ind.push_back(at(c.csr_ind, edge));
        }
        c.ordered_ptr.push_back(static_cast<int>(c.ordered_ind.size()));
        c.ordered_syndrome.push_back(at(c.syndrome, row));
    }
    c.transform = transform;
    c.sticky = sticky;
    if (transform) {
        c.offset_q = static_cast<std::int8_t>(draw(rng, 4));
        c.norm_q15 = index % 4 == 0 ? 0 : 1 + draw(rng, 32767);
    }
    if (index >= 24) {
        c.mag_max = static_cast<std::int8_t>((1 << (1 + draw(rng, 7))) - 1);
        c.frac_bits = draw(rng, 7);
    }
    for (int bit = 0; bit < c.bit_count; ++bit) {
        // Both ends, zero and ties besides the codes between.
        const int codes[] = {c.mag_max, -c.mag_max, 0, 1, -1, draw(rng, 2 * c.mag_max + 1) - c.mag_max,
                             draw(rng, 2 * c.mag_max + 1) - c.mag_max};
        c.priors.push_back(static_cast<std::int8_t>(codes[draw(rng, 7)]));
    }
    c.label = "case " + std::to_string(index) + (transform ? " with a transform" : "") + (sticky ? "" : ", not sticky");
    return c;
}

// The codes and the messages after each round, the messages in the order of the ordered graph.
struct State {
    std::vector<std::int32_t> posteriors;
    std::vector<std::int8_t> messages;
};

std::vector<State> reference(const Case& c) {
    std::vector<std::int8_t> posteriors = c.priors, messages(c.ordered_ind.size(), 0);
    std::vector<State> states;
    const auto round = [&]<bool Transform, bool Sticky>() {
        bpsimd::layered_iteration_dense<std::int8_t, Transform, Sticky>(
            c.ordered_ptr.data(), c.ordered_ind.data(), c.check_count, c.ordered_syndrome.data(), posteriors.data(),
            messages.data(), c.offset_q, c.norm_q15, 1.0, c.mag_max, c.frac_bits);
    };
    for (int i = 0; i < kRounds; ++i) {
        if (c.transform && c.sticky) round.template operator()<true, true>();
        if (c.transform && !c.sticky) round.template operator()<true, false>();
        if (!c.transform && c.sticky) round.template operator()<false, true>();
        if (!c.transform && !c.sticky) round.template operator()<false, false>();
        states.push_back({{posteriors.begin(), posteriors.end()}, messages});
    }
    return states;
}

using DirectRound = void (*)(bpsimd::RoundArgsI8&);

std::vector<std::pair<std::string, DirectRound>> direct_rounds() {
    using runtime::CpuSimdBackend, runtime::process_simd_backend_allows;
    std::vector<std::pair<std::string, DirectRound>> rounds;
    [[maybe_unused]] const auto& cpu = runtime::cpu_simd_capabilities();
#if defined(LDPC_BP_SIMD_AVX512)
    if (cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl &&
        process_simd_backend_allows(CpuSimdBackend::Avx512)) {
        rounds.push_back({"AVX-512", [](bpsimd::RoundArgsI8& a) { bpsimd::layered_iteration_i8_avx512(a); }});
    }
#endif
#if defined(LDPC_BP_SIMD_AVX2)
    if (cpu.avx2 && process_simd_backend_allows(CpuSimdBackend::Avx2)) {
        rounds.push_back({"AVX2", [](bpsimd::RoundArgsI8& a) { bpsimd::layered_iteration_i8_avx2(a); }});
    }
#endif
#if defined(LDPC_BP_SIMD_NEON)
    if (process_simd_backend_allows(CpuSimdBackend::Neon)) {
        rounds.push_back({"NEON", [](bpsimd::RoundArgsI8& a) { bpsimd::layered_iteration_i8_neon(a); }});
    }
#endif
    return rounds;
}

void check_direct(const Case& c, const std::vector<State>& expected, const std::string& name, DirectRound round) {
    State state{{c.priors.begin(), c.priors.end()}, std::vector<std::int8_t>(c.ordered_ind.size(), 0)};
    std::vector<std::int32_t> row(48);
    bpsimd::RoundArgsI8 args;
    args.csr_ptr = c.ordered_ptr.data();
    args.csr_ind = c.ordered_ind.data();
    args.check_count = c.check_count;
    args.synd = c.ordered_syndrome.data();
    args.dl32 = state.posteriors.data();
    args.cb = state.messages.data();
    args.offset_q = c.offset_q;
    args.norm_q15 = c.norm_q15;
    args.norm_f = 1.0;
    args.mag_max = c.mag_max;
    args.frac_bits = c.frac_bits;
    args.post_max = 0;
    args.row_dl = row.data();
    args.transform = c.transform;
    args.sticky = c.sticky;
    for (int i = 0; i < kRounds; ++i) {
        round(args);
        const std::string where = c.label + ", " + name + ", round " + std::to_string(i);
        ldpc_test::same_values(state.posteriors, at(expected, i).posteriors, where + ", posteriors");
        ldpc_test::same_values(state.messages, at(expected, i).messages, where + ", messages");
    }
    tally("plain decoder's rounds");
}

void check_node_lane(const Case& c, const std::vector<State>& expected, bool avx2) {
    NodeLaneI8Graph graph;
    graph.check_count = c.check_count;
    graph.bit_count = c.bit_count;
    graph.edge_count = static_cast<int>(c.csr_ind.size());
    graph.member_count = 1;
    graph.csr_ptr = c.csr_ptr.data();
    graph.csr_ind = c.csr_ind.data();
    graph.member_orders = c.order.data();
    graph.member_order_stride = c.order.size();
    HorizontalNodeLaneScratchI8 scratch;
    const auto decision = node_lane_i8_prepare(graph, !avx2, scratch, avx2);
    const HorizontalBackendKind wide = node_lane_i8_backend() == runtime::CpuSimdBackend::Neon
                                           ? HorizontalBackendKind::Neon
                                           : HorizontalBackendKind::Avx512;
    expect(scratch.prepared() && scratch.backend() == (avx2 ? HorizontalBackendKind::Avx2 : wide), "the kernel chosen");
    tally(decision.adopt ? "graph for the node lane" : "graph that the gate declines");

    NodeLaneI8Transform transform;
    transform.offset_q = c.offset_q;
    transform.norm_q15 = c.norm_q15;
    transform.mag_max = c.mag_max;
    transform.degree_one_mag = bpsimd::LaneTraits<std::int8_t>::degree_one_mag(c.mag_max, c.frac_bits);
    transform.post_max = 0;
    transform.transform = c.transform;
    transform.sticky = c.sticky;
    std::vector<std::int32_t> posteriors(c.priors.begin(), c.priors.end());
    std::vector<std::int8_t> messages(c.csr_ind.size()), ordered(messages.size());
    node_lane_i8_begin_shot(scratch, 0, c.syndrome.data());
    for (int i = 0; i < kRounds; ++i) {
        node_lane_i8_round(scratch, 0, posteriors.data(), transform);
        scratch.export_messages(0, c.csr_ptr.data(), messages.data());
        for (std::size_t edge = 0; edge < ordered.size(); ++edge) ordered[edge] = at(messages, c.edge_of[edge]);
        const std::string where = c.label + (avx2 ? ", AVX2" : "") + " node lane, round " + std::to_string(i);
        ldpc_test::same_values(posteriors, at(expected, i).posteriors, where + ", posteriors");
        ldpc_test::same_values(ordered, at(expected, i).messages, where + ", messages");
    }
}

void check_tiles(const Case& c) {
    for (const int width : {4, 8, 16, 32}) {
        ensemble_simd::detail::NodeLaneLayout layout;
        ensemble_simd::detail::build_node_lane_layout(c.check_count, c.bit_count, c.csr_ptr.data(), c.csr_ind.data(),
                                                      c.order.data(), width, layout);
        std::vector<int> seen(static_cast<std::size_t>(c.check_count), 0);
        bool disjoint = true;
        for (int tile = 0; tile < layout.tile_count; ++tile) {
            std::set<int> columns;
            for (int lane = 0; lane < width; ++lane) {
                const int row = at(layout.tile_row, tile * width + lane);
                if (row < 0) continue;
                ++at(seen, row);
                for (int edge = at(c.csr_ptr, row); edge < at(c.csr_ptr, row + 1); ++edge) {
                    disjoint = columns.insert(at(c.csr_ind, edge)).second && disjoint;
                }
            }
        }
        const std::string where = c.label + ", tiles of " + std::to_string(width);
        expect(std::all_of(seen.begin(), seen.end(), [](int count) { return count == 1; }), where + ": each row once");
        expect(disjoint, where + ": no shared column");
        const auto lanes = ensemble_simd::detail::node_lane_layout_occupancy(layout);
        expect(lanes.live + lanes.padding + lanes.degree_tail == lanes.issued, where + ": the count of the lanes");
        int alone = 0;
        for (const int units : layout.wave_units) alone += (units + width - 1) / width;
        if (layout.tile_count < alone) tally("tile with rows of two waves");
    }
}

// The int8 gate asks for no mean width of the waves; 37 lanes for 20 edges are the most padding.
void check_gate() {
    HorizontalNodeLanePolicyInput input;
    input.compiled = input.runtime_available = input.enabled = true;
    input.shot_count = 1;
    input.member_count = 2;
    input.check_count = 100;
    input.vector_width = 16;
    input.shape.total_units = 200;
    input.shape.total_waves = 100;
    input.shape.total_edges = 1000;
    input.mean_wave_width_multiple = input.mean_wave_denominator = 0;
    input.padding_ceiling_numerator = kNodeLaneI8PaddingCeilingNumerator;
    input.padding_ceiling_denominator = kNodeLaneI8PaddingCeilingDenominator;
    input.shape.total_padded_lanes = 1850;
    expect(horizontal_node_lane_policy(input).adopt, "the most padding");
    input.shape.total_padded_lanes = 1851;
    const auto declined = horizontal_node_lane_policy(input);
    expect(!declined.adopt && std::string(declined.decline_reason) == kNodeLanePaddingReason, "one lane more");
}

// A row of one edge sends the largest message, 100, as far as the format has it.
template <typename T>
void check_degree_one() {
    const T most = std::numeric_limits<T>::max();
    for (int frac_bits = 0; frac_bits <= std::numeric_limits<T>::digits - 1; ++frac_bits) {
        for (const T mag_max : {most, static_cast<T>(most / 2), static_cast<T>(most / 16)}) {
            const T expected =
                bpsimd::quantize_llr<T>(bp::degree_one_min_sum_magnitude<double>(), frac_bits, mag_max);
            expect(bpsimd::LaneTraits<T>::degree_one_mag(mag_max, frac_bits) == expected, "a row of one edge");
        }
    }
}

}  // namespace

int main() {
    check_degree_one<std::int8_t>();
    check_degree_one<std::int16_t>();
    check_gate();
    const auto rounds = direct_rounds();
    const bool node_lane = node_lane_i8_available(), node_lane_avx2 = node_lane_i8_avx2_available();
    SplitMix64 rng(0x9e3779b97f4a7c15ULL);
    for (int index = 0; index < 72; ++index) {
        for (const bool transform : {false, true}) {
            for (const bool sticky : {false, true}) {
                const Case c = make_case(rng, index, transform, sticky);
                const std::vector<State> expected = reference(c);
                for (const auto& [name, round] : rounds) check_direct(c, expected, name, round);
                if (node_lane) check_node_lane(c, expected, false);
                if (node_lane_avx2) check_node_lane(c, expected, true);
                check_tiles(c);
            }
        }
    }
    tally.print();
    tally.expect_met({"tile with rows of two waves"});
    if (node_lane || node_lane_avx2) tally.expect_met({"graph for the node lane", "graph that the gate declines"});
    const int status = ldpc_test::finish();
    return status != 0 || !rounds.empty() || node_lane || node_lane_avx2 ? status : 77;
}
