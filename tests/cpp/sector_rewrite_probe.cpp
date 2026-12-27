// Exact graph rewrite gate: enumerate full solution sets, including wrong
// auxiliary assignments and inconsistent syndromes. Packed lane masks use
// the same algebra. Parent/compact decompositions keep the original physical
// objective, deterministic shifts and logical projection unchanged. A
// quantised multipass visit allocates nothing per shot once prepared.
#include "ldpc/decoders/sector/shared/sector_model.hpp"
#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/shared/sector_model.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "support/check.hpp"
#include "support/allocation_fault.hpp"

using ldpc_test::expect, ldpc_test::finish;

namespace allocation_gate {
bool enabled = false;
std::size_t count = 0;
}

void allocation_probe::admit(std::size_t, bool) {
    if (allocation_gate::enabled) ++allocation_gate::count;
}

namespace {
using ldpc::SectorGraph;
using ldpc::SectorRewriteOptions;
using ldpc::sector_detail::SectorRewritePlan;

SectorGraph graph_of(const std::vector<std::vector<int>>& rows, int columns) {
    SectorGraph g;
    g.rows = static_cast<int>(rows.size());
    g.columns = columns;
    g.csr_ptr.push_back(0);
    g.group_parent_ptr.assign(static_cast<std::size_t>(columns) + 1, 0);
    for (int r = 0; r < g.rows; ++r) {
        g.detector_of_row.push_back(r);
        g.csr_ind.insert(g.csr_ind.end(), rows[static_cast<std::size_t>(r)].begin(), rows[static_cast<std::size_t>(r)].end());
        g.csr_ptr.push_back(static_cast<int>(g.csr_ind.size()));
    }
    g.edge_count = static_cast<int>(g.csr_ind.size());
    return g;  // the plan only consumes the authoritative original CSR
}

template <typename Word>
std::vector<Word> multiply(const SectorGraph& g, const std::vector<Word>& bits) {
    std::vector<Word> out(static_cast<std::size_t>(g.rows), 0);
    for (int r = 0; r < g.rows; ++r) {
        for (int e = g.csr_ptr[static_cast<std::size_t>(r)]; e < g.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
            out[static_cast<std::size_t>(r)] ^= bits[static_cast<std::size_t>(g.csr_ind[static_cast<std::size_t>(e)])];
        }
    }
    return out;
}

std::vector<std::uint8_t> bits_of(unsigned value, int count) {
    std::vector<std::uint8_t> bits(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) bits[static_cast<std::size_t>(i)] = (value >> i) & 1U;
    return bits;
}

void verify_graph(const SectorGraph& g) {
    expect(g.csr_ptr.size() == static_cast<std::size_t>(g.rows) + 1 &&
            g.csc_ptr.size() == static_cast<std::size_t>(g.columns) + 1, "CSR/CSC dimensions");
    for (int c = 0; c < g.columns; ++c) {
        for (int k = g.csc_ptr[static_cast<std::size_t>(c)]; k < g.csc_ptr[static_cast<std::size_t>(c) + 1]; ++k) {
            const int e = g.csc_edge[static_cast<std::size_t>(k)];
            const int r = g.csc_row[static_cast<std::size_t>(k)];
            expect(e >= g.csr_ptr[static_cast<std::size_t>(r)] &&
                    e < g.csr_ptr[static_cast<std::size_t>(r) + 1] &&
                    g.csr_ind[static_cast<std::size_t>(e)] == c, "CSC addresses the same edge");
        }
    }
}

void exhaustive(const SectorGraph& g, const SectorRewriteOptions& options) {
    const SectorRewritePlan plan(g, options);
    expect(plan.candidate_work() <= options.candidate_budget, "bounded candidate work");
    const SectorGraph& h = plan.active() ? plan.graph() : g;
    if (plan.active()) {
        verify_graph(h);
        expect(h.edge_count <= g.edge_count - options.min_edge_saving *
                (plan.row_xor_count() + plan.biclique_count()), "every operation saves edges");
    }
    for (unsigned v = 0; v < (1U << g.columns); ++v) {
        const auto original_bits = bits_of(v, g.columns);
        const auto original_syndrome = multiply(g, original_bits);
        std::vector<std::uint8_t> extension(static_cast<std::size_t>(h.columns));
        plan.extend_bits(original_bits.data(), extension.data());
        for (unsigned s = 0; s < (1U << g.rows); ++s) {
            const auto syndrome = bits_of(s, g.rows);
            std::vector<std::uint8_t> transformed(static_cast<std::size_t>(h.rows));
            plan.transform_syndrome(syndrome.data(), transformed.data());
            int solutions = 0;
            for (unsigned a = 0; a < (1U << plan.auxiliary_count()); ++a) {
                auto augmented = original_bits;
                const auto aux = bits_of(a, plan.auxiliary_count());
                augmented.insert(augmented.end(), aux.begin(), aux.end());
                const bool satisfied = multiply(h, augmented) == transformed;
                solutions += satisfied;
                if (satisfied) expect(augmented == extension, "auxiliary extension is unique");
            }
            expect(solutions == static_cast<int>(original_syndrome == syndrome),
                    "full solution set equivalence, including inconsistent syndromes");
        }
    }
}

template <typename Word>
void packed(const SectorGraph& g, const SectorRewriteOptions& options) {
    const SectorRewritePlan plan(g, options);
    const SectorGraph& h = plan.active() ? plan.graph() : g;
    std::vector<Word> bits(static_cast<std::size_t>(g.columns));
    for (int c = 0; c < g.columns; ++c) bits[static_cast<std::size_t>(c)] = static_cast<Word>(0x93ba7821U * static_cast<unsigned>(c + 1));
    const auto source = multiply(g, bits);
    std::vector<Word> extended(static_cast<std::size_t>(h.columns));
    auto in_place = source;
    in_place.resize(static_cast<std::size_t>(h.rows), static_cast<Word>(~Word(0)));
    allocation_gate::count = 0;
    allocation_gate::enabled = true;
    plan.extend_bits(bits.data(), extended.data());
    plan.transform_syndrome(in_place.data(), in_place.data());
    allocation_gate::enabled = false;
    expect(allocation_gate::count == 0, "prepared transform allocates no memory");
    expect(multiply(h, extended) == in_place, "packed lane syndrome transform preserves every lane");
}

void test_plans() {
    const auto biclique = graph_of({{0, 1, 2}, {0, 1, 2}, {0, 1, 2}}, 3);
    SectorRewriteOptions options;
    options.max_bicliques = 8;
    const SectorRewritePlan rewritten(biclique, options);
    expect(rewritten.biclique_count() == 1 && rewritten.graph().edge_count == 7, "a 3x3 biclique's rewrite removes two edges");
    expect(rewritten.graph().group_parent_ptr[3] == rewritten.graph().group_parent_ptr[4], "auxiliary has no parents");
    expect(rewritten.graph().detector_of_row.back() == -1, "auxiliary check has zero syndrome");
    auto mutable_graph = biclique;
    const SectorRewritePlan snapshot(mutable_graph, options);
    mutable_graph.csr_ind.clear();
    mutable_graph.detector_of_row.clear();
    expect(snapshot.graph().csr_ind == rewritten.graph().csr_ind &&
            snapshot.graph().detector_of_row == rewritten.graph().detector_of_row,
            "prepared graph owns a snapshot of mutable source arrays");
    exhaustive(biclique, options);
    packed<std::uint16_t>(biclique, options);
    packed<std::uint32_t>(biclique, options);
    exhaustive(graph_of({{0, 1, 2, 3}, {0, 1, 2, 3}}, 4), options);
    expect(!SectorRewritePlan(graph_of({{0, 1}, {0, 1}}, 2), options).active(), "4-cycle edge increase is refused");
    const auto row_basis = graph_of({{0, 1, 2}, {0, 1}, {0, 1, 3}, {2, 3}}, 4);
    options.max_row_xors = 8;
    const SectorRewritePlan row(row_basis, options);
    expect(row.row_xor_count() >= 2, "multiple sequential row XORs reached");
    exhaustive(row_basis, options);
    packed<std::uint16_t>(row_basis, options);
    packed<std::uint32_t>(row_basis, options);
    const auto recursive = graph_of({{4, 5}, {2, 3, 4, 6}, {0, 1, 2, 3, 4, 5, 6},
        {0, 1, 2, 3, 4, 5, 7}, {2, 3, 5, 6, 7}, {2, 3, 4, 5, 6}, {0, 1, 2, 6, 7}, {3, 6}}, 8);
    options.max_row_xors = 0;
    options.candidate_budget = 100000;
    const SectorRewritePlan repeated(recursive, options);
    expect(repeated.biclique_count() >= 2 && std::any_of(repeated.auxiliary_ind().begin(),
            repeated.auxiliary_ind().end(), [&](int c) { return c >= recursive.columns; }),
            "a recursive rewrite uses a previous auxiliary");
    exhaustive(recursive, options);
    packed<std::uint32_t>(recursive, options);
    options.max_row_xors = 8;
    const SectorRewritePlan off(biclique, {});
    expect(!off.active() && off.graph().csr_ind.empty(), "default retains no duplicate inference graph");
    for (int budget : {0, 1, 2, 8, 31, 128}) {
        options.candidate_budget = budget;
        exhaustive(row_basis, options);
    }
    std::vector<int> wide(1024);
    for (int i = 0; i < 1024; ++i) wide[static_cast<std::size_t>(i)] = i;
    options.candidate_budget = 64;
    const SectorRewritePlan bounded(graph_of({wide, wide, wide}, 1024), options);
    expect(!bounded.active() && bounded.candidate_work() == 64, "wide intersections spend the discovery budget");
    std::mt19937 generator(95312);
    options.candidate_budget = 16384;
    for (int rep = 0; rep < 60; ++rep) {
        std::vector<std::vector<int>> rows(5);
        for (auto& r : rows) for (int c = 0; c < 5; ++c) if (generator() % 4 != 0) r.push_back(c);
        options.max_row_xors = rep % 3 == 0 ? 0 : 4;
        exhaustive(graph_of(rows, 5), options);
    }
    exhaustive(graph_of({}, 0), options);
    exhaustive(graph_of({{}, {}}, 0), options);
}

void test_models() {
    ldpc::SectorModelInput in;
    in.detector_count = 5;
    in.observable_count = 2;
    in.detector_sector = {0, 0, 0, 1, 1};
    in.probabilities = {.1, .2, .8, .3, 1., 0., .25};
    in.parent_det_ptr = {0, 4, 8, 12, 14, 15, 16, 16};
    in.parent_det_ind = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 4, 3, 4, 0, 2};
    in.parent_obs_ptr = {0, 1, 2, 3, 3, 4, 4, 6};
    in.parent_obs_ind = {0, 1, 0, 1, 0, 1};
    const ldpc::SectorModel compact(in);
    SectorRewriteOptions options;
    options.max_bicliques = 8;
    const ldpc::SectorModel parent(in, ldpc::SectorDecomposition::Parent, options);
    expect(compact.parent_count() == parent.parent_count() && compact.llr() == parent.llr(),
            "decomposition preserves physical priors");
    expect(compact.group_count() < parent.group_count(), "parent decomposition keeps repeated projections");
    expect(parent.rewrite_plan(0).biclique_count() == 1, "parent decomposition executes the local rewrite");
    for (unsigned v = 0; v < (1U << parent.parent_count()); ++v) {
        const auto bits = bits_of(v, parent.parent_count());
        std::vector<std::uint8_t> input(in.probabilities.size());
        parent.expand_to_input(bits.data(), input.data());
        std::vector<std::uint8_t> syndrome(static_cast<std::size_t>(in.detector_count), 0);
        std::vector<std::uint8_t> expected_logical(static_cast<std::size_t>(in.observable_count), 0);
        for (std::size_t j = 0; j < input.size(); ++j) {
            if (!input[j]) continue;
            for (int k = in.parent_det_ptr[j]; k < in.parent_det_ptr[j + 1]; ++k) syndrome[static_cast<std::size_t>(in.parent_det_ind[static_cast<std::size_t>(k)])] ^= 1U;
            for (int k = in.parent_obs_ptr[j]; k < in.parent_obs_ptr[j + 1]; ++k) expected_logical[static_cast<std::size_t>(in.parent_obs_ind[static_cast<std::size_t>(k)])] ^= 1U;
        }
        for (const auto* model : {&compact, &parent}) {
            expect(model->verify_syndrome(bits.data(), syndrome.data()), "original parent proof survives decomposition");
            std::vector<std::uint8_t> logical(2);
            model->project_logicals(bits.data(), logical.data());
            expect(logical == expected_logical, "original logical map survives rewrite");
            expect(model->configuration_cost(bits.data()) == compact.configuration_cost(bits.data()),
                    "auxiliaries carry no objective cost");
            auto shifted = syndrome;
            for (std::size_t d = 0; d < shifted.size(); ++d) shifted[d] ^= model->syndrome_shift()[d];
            for (int s = 0; s < 2; ++s) {
                const auto& g = model->sector(s);
                const auto& h = model->local_graph(s);
                std::vector<std::uint8_t> groups(static_cast<std::size_t>(g.columns), 0);
                for (std::size_t j = 0; j < bits.size(); ++j) {
                    const int a = model->group_of(s)[j];
                    if (a >= 0) groups[static_cast<std::size_t>(a)] ^= bits[j];
                }
                std::vector<std::uint8_t> extended(static_cast<std::size_t>(h.columns));
                model->rewrite_plan(s).extend_bits(groups.data(), extended.data());
                std::vector<std::uint8_t> target(static_cast<std::size_t>(h.rows));
                model->initialise_local_syndrome(s, shifted.data(), target.data());
                expect(multiply(h, extended) == target, "compiled sector syndrome includes deterministic shift and auxiliary checks");
            }
        }
    }
    auto mutable_input = in;
    const ldpc::SectorModel snapshot(mutable_input, ldpc::SectorDecomposition::Parent, options);
    mutable_input.probabilities.clear();
    mutable_input.parent_det_ptr.clear();
    mutable_input.parent_det_ind.clear();
    mutable_input.parent_obs_ptr.clear();
    mutable_input.parent_obs_ind.clear();
    mutable_input.detector_sector.clear();
    expect(snapshot.llr() == parent.llr() && snapshot.local_graph(0).csr_ind == parent.local_graph(0).csr_ind &&
            snapshot.obs_parent_ind() == parent.obs_parent_ind() && snapshot.syndrome_shift() == parent.syndrome_shift(),
            "compiled model owns priors, graph, logical mapping and deterministic offsets");
}
void test_quantized_retention() {
    ldpc::SectorModelInput input;
    input.detector_count=4; input.observable_count=0;
    input.detector_sector={0,0,1,1};
    input.probabilities={0.1,0.2,0.15,0.25};
    input.parent_det_ptr={0,2,4,6,8}; input.parent_det_ind={0,2,0,3,1,2,1,3};
    input.parent_obs_ptr={0,0,0,0,0};
    const auto model=std::make_shared<const ldpc::SectorModel>(input);
    const std::vector<std::uint8_t> target={1,0,1,0};
    for (auto precision : {ldpc::SerialEnsembleMessagePrecision::Int8,ldpc::SerialEnsembleMessagePrecision::Int16})
    for (auto axis : {ldpc::SectorAxis::Horizontal,ldpc::SectorAxis::Vertical}) {
        ldpc::SectorOptions<float> options;
        options.message_precision=precision; options.message_frac_bits=precision==ldpc::SerialEnsembleMessagePrecision::Int8?1:6;
        options.axis=axis; options.passes=6; options.iterations_per_sector=6;
        options.repair=ldpc::SectorRepair::None;
        ldpc::SectorDecoder<float> decoder(model,options);
        (void)decoder.decode(target);
        const auto before=allocation_gate::count;
        allocation_gate::enabled=true;
        for (int repetition=0;repetition<16;++repetition) (void)decoder.decode(target);
        allocation_gate::enabled=false;
        expect(allocation_gate::count==before,"quantised multipass local visits allocate no per-shot state after preparation");
    }
}
}  // namespace

int main() {
    test_plans();
    test_models();
    test_quantized_retention();
    return finish();
}
