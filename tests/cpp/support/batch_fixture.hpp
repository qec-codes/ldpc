// One case of a batch kernel, for the parity programs of every message format: the graph, the priors, the syndromes,
// the member orders and the stop rule. Below it the comparison of two outputs and the reference of a member team.

#ifndef LDPC_TESTS_CPP_SUPPORT_BATCH_FIXTURE_HPP
#define LDPC_TESTS_CPP_SUPPORT_BATCH_FIXTURE_HPP

#include "check.hpp"
#include "parity_support.hpp"

#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ldpc_test {

template <typename Message>
struct BatchFixture {
    std::string label;
    int check_count = 0;
    int bit_count = 0;
    int member_count = 1;
    int correction_limit = 1;
    int max_iterations = 1;
    int thread_count = 1;
    std::size_t shot_count = 1;
    // The entries of a row of `syndromes` and of `member_orders`; zero for rows of `check_count`.
    std::size_t syndrome_stride = 0;
    std::size_t member_order_stride = 0;
    std::uint32_t schedule_flags = ldpc::ensemble_simd::kScheduleFlagsPackedRefill;

    std::vector<int> csr_ptr;
    std::vector<int> csr_ind;
    std::vector<Message> channel_llrs;
    std::vector<std::uint8_t> syndromes;
    std::vector<int> member_orders;
    // Empty for the natural order, for which a decoder passes a null pointer.
    std::vector<int> processing_order;
    // Bit-packed syndromes of the caller; empty lets the backend pack.
    std::vector<std::uint8_t> syndromes_packed;
    std::size_t syndrome_packed_stride = 0;

    void set_rows(const std::vector<std::vector<int>>& rows) {
        check_count = static_cast<int>(rows.size());
        csr_ptr.assign(1, 0);
        csr_ind.clear();
        for (const std::vector<int>& row : rows) {
            csr_ind.insert(csr_ind.end(), row.begin(), row.end());
            csr_ptr.push_back(static_cast<int>(csr_ind.size()));
        }
    }

    // Reference: the packed syndromes, as numpy.packbits(bitorder='little') gives them, where a nonzero entry is a set
    // bit. The rows are a byte wider than needed. That byte and the bits above the last check are set, so a reader
    // without the mask sees no zero syndrome.
    void pack_syndromes() {
        const auto rows = static_cast<std::size_t>(check_count);
        const std::size_t stride = syndrome_stride != 0 ? syndrome_stride : rows;
        syndrome_packed_stride = (rows + 7U) / 8U + 1U;
        syndromes_packed.assign(shot_count * syndrome_packed_stride, 0xFFU);
        for (std::size_t shot = 0; shot < shot_count; ++shot) {
            for (std::size_t row = 0; row < rows; ++row) {
                if (syndromes[shot * stride + row] != 0U) continue;
                syndromes_packed[shot * syndrome_packed_stride + row / 8U] &=
                    static_cast<std::uint8_t>(~(1U << (row % 8U)));
            }
        }
    }

    // The view without the check rule's options, with the priors in the format of the call.
    ldpc::ensemble_simd::HorizontalBatchInput<Message> graph_input() const { return graph_input(channel_llrs); }
    template <typename Prior>
    ldpc::ensemble_simd::HorizontalBatchInput<Prior> graph_input(const std::vector<Prior>& priors) const {
        const auto data = [](const auto& values) { return values.empty() ? nullptr : values.data(); };
        const auto rows = static_cast<std::size_t>(check_count);
        ldpc::ensemble_simd::HorizontalBatchInput<Prior> result;
        result.check_count = check_count;
        result.bit_count = bit_count;
        result.edge_count = static_cast<int>(csr_ind.size());
        result.csr_ptr = csr_ptr.data();
        result.csr_ind = data(csr_ind);
        result.channel_llrs = data(priors);
        result.syndromes = data(syndromes);
        result.shot_count = shot_count;
        result.syndrome_stride = syndrome_stride != 0 ? syndrome_stride : rows;
        result.syndromes_packed = data(syndromes_packed);
        result.syndrome_packed_stride = syndrome_packed_stride;
        result.member_orders = data(member_orders);
        result.member_processing_order = data(processing_order);
        result.member_count = member_count;
        result.member_order_stride = member_order_stride != 0 ? member_order_stride : rows;
        result.correction_limit = correction_limit;
        result.max_iterations = max_iterations;
        result.collect_statistics = true;
        result.thread_count = thread_count;
        result.schedule_flags = schedule_flags;
        return result;
    }

    // Whether every route answers this shot by the zero-syndrome shortcut, which writes no posterior row.
    bool takes_zero_shortcut(std::size_t shot = 0) const {
        const std::size_t stride = syndrome_stride != 0 ? syndrome_stride : static_cast<std::size_t>(check_count);
        const std::uint8_t* const row = syndromes.data() + shot * stride;
        return std::none_of(row, row + check_count, [](std::uint8_t value) { return value != 0; }) &&
               std::none_of(channel_llrs.begin(), channel_llrs.end(), [](Message prior) { return prior < 0; });
    }

    // The members from the last to the first.
    void reverse_members() {
        processing_order.resize(static_cast<std::size_t>(member_count));
        for (int position = 0; position < member_count; ++position) {
            processing_order[static_cast<std::size_t>(position)] = member_count - 1 - position;
        }
    }
};

template <typename Real>
struct FloatBatchFixture : BatchFixture<Real> {
    Real offset = 0;
    Real normalization = 1;
    Real clamp = 0;

    ldpc::ensemble_simd::HorizontalBatchInput<Real> input() const { return input(this->channel_llrs); }
    template <typename Prior>
    ldpc::ensemble_simd::HorizontalBatchInput<Prior> input(const std::vector<Prior>& priors) const {
        auto result = this->graph_input(priors);
        result.min_sum_offset = static_cast<Prior>(offset);
        result.min_sum_normalization = static_cast<Prior>(normalization);
        result.min_sum_clamp = static_cast<Prior>(clamp);
        return result;
    }
};

struct Int16BatchFixture : BatchFixture<std::int16_t> {
    int frac_bits = 6;
    std::int16_t offset = 0;
    std::int16_t normalization_q15 = 0;
    std::int16_t clamp = 0;

    ldpc::ensemble_simd::HorizontalBatchInputI16 input() const {
        auto result = graph_input();
        result.min_sum_offset = offset;
        result.min_sum_clamp = clamp;
        result.fixed_point.normalization_q15 = normalization_q15;
        result.fixed_point.degree_one_magnitude = ldpc::ensemble_simd::fixed_point_degree_one_magnitude(frac_bits);
        return result;
    }
};

// Compares the rounds, the flags and the posterior bits of two outputs for every shot and member. The posterior rows of
// a shot for which `zero(shot)` holds are unspecified and left out. `seen` receives every posterior word compared.
template <typename Fixture, typename Message, typename Zero, typename Seen>
void compare_outputs(const Fixture& fixture, const std::string& arm,
                     const ldpc::ensemble_simd::HorizontalBatchOutput<Message>& actual,
                     const ldpc::ensemble_simd::HorizontalBatchOutput<Message>& expected, std::size_t shots,
                     Zero&& zero, Seen&& seen) {
    require(fixture,
            actual.iterations.size() == expected.iterations.size() &&
                actual.converged.size() == expected.converged.size() &&
                actual.posterior_llrs.size() == expected.posterior_llrs.size(),
            arm + ": published state has the wrong size");
    for (std::size_t shot = 0; shot < shots; ++shot) {
        const bool skipped = zero(shot);
        for (int member = 0; member < fixture.member_count; ++member) {
            const std::string where = " at shot " + std::to_string(shot) + " member " + std::to_string(member);
            const std::size_t state = expected.state_index(shot, member, fixture.member_count);
            require_equal(fixture, actual.iterations[state], expected.iterations[state], arm + " iterations" + where);
            require_equal(fixture, int{actual.converged[state]}, int{expected.converged[state]},
                          arm + " converged" + where);
            if (skipped) continue;
            const std::size_t first = state * static_cast<std::size_t>(fixture.bit_count);
            const Message* const left = actual.posterior_llrs.data() + first;
            const Message* const right = expected.posterior_llrs.data() + first;
            for (int bit = 0; bit < fixture.bit_count; ++bit) {
                if (std::memcmp(left + bit, right + bit, sizeof(Message)) != 0) {
                    std::ostringstream message;
                    message << arm << " posterior" << where << " bit " << bit << ": " << std::hexfloat << +left[bit]
                            << " instead of " << +right[bit];
                    fail(fixture, message.str());
                }
                seen(right[bit]);
            }
        }
    }
}

// A Q8 case whose replacement is not associative: in round five `new_c2b - old_c2b` overflows int16 while the old
// posterior cancels part of it, so a route that saturates twice decides bit 3 otherwise than the oracle.
inline Int16BatchFixture saturated_adddelta(const std::string& label) {
    Int16BatchFixture fixture;
    fixture.label = label;
    fixture.check_count = 4;
    fixture.bit_count = 5;
    fixture.max_iterations = 5;
    fixture.frac_bits = 8;
    fixture.csr_ptr = {0, 1, 6, 9, 11};
    fixture.csr_ind = {2, 0, 1, 2, 3, 4, 0, 2, 4, 2, 4};
    for (const double llr : {-14.57293870879527, -18.541006322355955, 9.826235685024724, 18.16747075120957,
                             -17.30700102738421}) {
        fixture.channel_llrs.push_back(ldpc::ensemble_simd::fixed_point_quantize(llr, fixture.frac_bits));
    }
    fixture.syndromes = {1, 1, 1, 1};
    fixture.member_orders = {0, 1, 2, 3};
    return fixture;
}

// Reference of a member team, from a scalar run `run(input, output)`: (a) every member without a cutoff, (b) the team's
// round, which is the K-th smallest or the budget, (c) every member up to that round. Round zero is a shot that the
// zero-syndrome shortcut answers, and the budget is run (a).
template <typename Input, typename Output, typename Run>
void round_barrier_reference(Input input, Output& reference, Run&& run) {
    const auto limit = static_cast<std::size_t>(input.correction_limit);
    input.correction_limit = input.member_count;
    run(input, reference);
    std::vector<int> rounds;
    for (std::size_t member = 0; member < reference.converged.size(); ++member) {
        if (reference.converged[member] != 0) rounds.push_back(reference.iterations[member]);
    }
    std::sort(rounds.begin(), rounds.end());
    const int team_round = rounds.size() >= limit ? rounds[limit - 1U] : input.max_iterations;
    if (team_round <= 0 || team_round >= input.max_iterations) return;
    input.max_iterations = team_round;
    reference = Output{};
    run(input, reference);
}

}  // namespace ldpc_test

#endif  // LDPC_TESTS_CPP_SUPPORT_BATCH_FIXTURE_HPP
