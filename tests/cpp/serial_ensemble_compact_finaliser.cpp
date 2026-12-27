// serial_ensemble_compact_finaliser.cpp: the compact result of a cross-shot call against the dense one, at float32,
// float64 and int16.
//
// The same call runs without a finaliser and with one, after the block of posteriors has been filled with a poison. For
// every nonzero shot: equal iterations and flags; packed hard rows that are exactly `posterior <= 0`; the same
// finiteness; members 0 and 1 keep their posterior if they ran to the end unconverged, in the shot's own slot
// (posterior_index); every other row keeps the poison. Snapshots at every round check the asynchronous cohort too.
//
// Then the ensemble's finaliser alone, on rows given by hand: the rows that the repair receives, the recovery from an
// exception, the failure aggregates and the integer score. These need no vector object.
//
// Exit 77 without a cross-shot object.

#include "support/check.hpp"
#include "support/parity_support.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/bp/shared/bp_fixed_point.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend.hpp"
#define LDPC_COMPACT_FINALISER_TESTING 1
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#undef LDPC_COMPACT_FINALISER_TESTING
#include "ldpc/decoders/pipelines/detail/ensemble_postprocess_driver.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sys/resource.h>
#endif

namespace {

using namespace ldpc::ensemble_simd;
using ldpc::ensemble_detail::MemberMask128;
using ldpc_test::at, ldpc_test::expect, ldpc_test::refusal, ldpc_test::expect_refusal, ldpc_test::same_bits;
using Bytes = std::vector<std::uint8_t>;
template <typename Scalar>
using Ensemble = ldpc::SerialScheduleEnsemble<Scalar>;
template <typename Scalar>
using Options = ldpc::SerialEnsembleOptions<Scalar>;
using Simd = ldpc::SerialEnsembleSimdMode;
using Precision = ldpc::SerialEnsembleMessagePrecision;
using Aggregate = ldpc::SerialEnsembleFailureAggregate;

// One nonzero shot as a route leaves it, for `finalise`. A dense shot has the posterior row of every member. A compact
// one has those of the first two and for every member the packed decisions and the finiteness.
template <typename Stored>
struct Retired {
    std::vector<Stored> rows;
    std::vector<int> iterations;
    Bytes converged, hard, finite;
    int workers = 1;
    std::uint64_t saturations = 0;
};

}  // namespace

namespace ldpc {

struct SerialEnsembleCompactFinaliserTestAccess {
    template <typename Scalar, typename Stored>
    static void finalise(Ensemble<Scalar>& decoder, const Bytes& syndrome, const Retired<Stored>& shot) {
        const bool compact = !shot.hard.empty();
        const Scalar* rows = nullptr;
        if constexpr (std::is_same_v<Stored, Scalar>) rows = shot.rows.data();
        else if (compact) rows = install_int16(decoder, shot.rows, std::min<std::size_t>(shot.converged.size(), 2U),
                                               shot.saturations, true);
        else rows = decoder.install_int16_dense_view(shot.rows.data());
        finalise_view(decoder, syndrome, rows, shot, ensemble_detail::PhysicalOutputMaterialisation::All);
    }

    template <typename Scalar, typename Stored>
    static void finalise_view(Ensemble<Scalar>& decoder, const Bytes& syndrome, const Scalar* rows,
                              const Retired<Stored>& shot, ensemble_detail::PhysicalOutputMaterialisation outputs) {
        const bool compact = !shot.hard.empty();
        decoder.finalise_dense_member_states(
            detail::SyndromeView(syndrome), rows, shot.iterations.data(), shot.converged.data(), outputs,
            ensemble_detail::ShotSyndromeState::Nonzero, shot.workers,
            compact ? shot.hard.data() : nullptr, compact ? shot.finite.data() : nullptr,
            shot.hard.size() / shot.converged.size());
    }

    // The logical row of a dense int16 shot.
    static Bytes project(Ensemble<float>& decoder, const Bytes& syndrome, const Retired<std::int16_t>& shot) {
        const float* const view = decoder.install_int16_dense_view(shot.rows.data());
        SerialScheduleEnsemble<float>::LogicalPublicationScope logical(decoder, true);
        finalise_view(decoder, syndrome, view, shot, ensemble_detail::PhysicalOutputMaterialisation::None);
        Bytes row(static_cast<std::size_t>(decoder.logical_pcm_.check_count));
        decoder.publish_selected_logical(static_cast<std::size_t>(decoder.last_selected_member()),
                                         detail::MutableRowView(row));
        return row;
    }

    // The rows of an int16 shot and their float32 copies, which are made on demand.
    static const float* install_int16(Ensemble<float>& decoder, const std::vector<std::int16_t>& rows,
                                      std::size_t stored, std::uint64_t saturations = 0, bool supplied = false) {
        return decoder.install_int16_dense_view(rows.data(), saturations, supplied, stored);
    }
    static void convert(Ensemble<float>& decoder, MemberMask128 mask) { decoder.materialise_dense_posteriors(mask); }
    static std::size_t converted_rows(const Ensemble<float>& decoder) {
        const auto& valid = decoder.dequantised_valid_;
        return valid.size() - static_cast<std::size_t>(std::count(valid.begin(), valid.end(), 0));
    }
    // Entries, their capacity, rows and their capacity.
    static std::array<std::size_t, 4> copies(const Ensemble<float>& decoder) {
        return {decoder.dequantised_posteriors_.size(), decoder.dequantised_posteriors_.capacity(),
                decoder.dequantised_valid_.size(), decoder.dequantised_valid_.capacity()};
    }

    template <typename Scalar>
    static const Bytes& output(const Ensemble<Scalar>& decoder) { return decoder.output_; }
    template <typename Scalar>
    static bool view_cleared(const Ensemble<Scalar>& decoder) {
        return !decoder.dense_view_active_ && !decoder.compact_dense_view_active_ &&
               decoder.dense_posterior_llrs_ == nullptr && decoder.dense_posterior_i16_ == nullptr &&
               decoder.dense_posterior_i8_ == nullptr;
    }
    // The norms that a team works out for the failure aggregate.
    static std::vector<double>& norms(Ensemble<float>& decoder) { return decoder.team_scores_.score; }
    static bool norms_ready(const Ensemble<float>& decoder) { return decoder.team_scores_.failed_l2_denominators_ready; }

    // The integer score of a member, over a view of float, int16, int8 or packed rows and over a scalar member's
    // published decisions.
    struct ScoreView {
        const std::int16_t* int16 = nullptr;
        const std::int8_t* int8 = nullptr;
        const std::uint8_t* packed = nullptr;
        std::size_t packed_stride = 0;
    };
    template <typename Scalar>
    static long long score(Ensemble<Scalar>& decoder, std::size_t member, const Scalar* rows, const ScoreView& view) {
        decoder.dense_view_active_ = true;
        decoder.dense_posterior_llrs_ = rows;
        decoder.dense_posterior_i16_ = view.int16;
        decoder.dense_posterior_i8_ = view.int8;
        decoder.dense_posterior_i8_stride_ = static_cast<std::size_t>(decoder.pcm_->bit_count);
        decoder.compact_dense_view_active_ = view.packed != nullptr;
        decoder.dense_hard_decisions_ = view.packed;
        decoder.dense_hard_row_stride_ = view.packed_stride;
        const long long value = decoder.prior_nll_sum_fixed(member);
        decoder.dense_view_active_ = decoder.compact_dense_view_active_ = false;
        decoder.dense_posterior_llrs_ = nullptr;
        decoder.dense_posterior_i16_ = nullptr;
        decoder.dense_posterior_i8_ = nullptr;
        decoder.dense_hard_decisions_ = nullptr;
        decoder.dense_hard_row_stride_ = 0;
        return value;
    }
    template <typename Scalar>
    static long long score_published(Ensemble<Scalar>& decoder, std::size_t member, const Bytes& decision) {
        decoder.member_decoders_[member]->decoding = decision;
        return decoder.prior_nll_sum_fixed(member);
    }
    template <typename Scalar>
    static std::vector<long long> set_bit_costs(const Ensemble<Scalar>& decoder) {
        std::vector<long long> costs;
        for (const Scalar llr : decoder.softplus_tables_->llrs) {
            costs.push_back(std::llround(std::ldexp(static_cast<double>(llr), decoder.softplus_tables_->scale)));
        }
        return costs;
    }

    // A batch's failed shots and for each the four rows of the hand-off: first two, SECS, final first two, all members.
    static const std::vector<std::size_t>& failed_shots(const Ensemble<float>& decoder) {
        return decoder.simd_failure_shots_;
    }
    static const auto& failed_rows(const Ensemble<float>& decoder) { return decoder.batch_aggregate_llrs_; }

    // `call` on the classified syndromes of a batch.
    template <typename Call>
    static auto on_batch(Ensemble<float>& decoder, const std::vector<Bytes>& syndromes, Call&& call) {
        const std::size_t checks = syndromes.front().size();
        Bytes block;
        for (const Bytes& row : syndromes) block.insert(block.end(), row.begin(), row.end());
        const detail::SyndromeRowsView view{block.data(), checks, syndromes.size(), checks};
        decoder.validate_and_classify_batch(view);
        return call(view);
    }
    // The int8 store's batch, member after member, as a repair drives it, which stages the failed rows. False when the
    // call takes another route.
    static bool int8_batch(Ensemble<float>& decoder, const std::vector<Bytes>& syndromes, int threads) {
        return on_batch(decoder, syndromes, [&](const auto& view) {
            if (!decoder.int8_batch_route(syndromes.size(), threads)) return false;
            const auto bits = static_cast<std::size_t>(decoder.pcm_->bit_count);
            Bytes out(syndromes.size() * bits);
            decoder.batch_decode_int8_member_major(
                view, detail::MutableRowsView{out.data(), bits, syndromes.size(), bits}, nullptr, nullptr, nullptr,
                threads, false, ensemble_detail::PhysicalOutputMaterialisation::ConvergedOnly, true, false);
            return true;
        });
    }
    static HorizontalAutoPolicyDecision auto_decision(Ensemble<float>& decoder, const std::vector<Bytes>& syndromes) {
        return on_batch(decoder, syndromes, [&](const auto& view) {
            return decoder.horizontal_auto_decision(view, 1, decoder.shot_class_);
        });
    }
};

}  // namespace ldpc

namespace {

using Access = ldpc::SerialEnsembleCompactFinaliserTestAccess;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

// `count` members on `checks` rows, all in the rows' order or each in the next permutation of it.
std::vector<ldpc::SerialEnsembleMember> make_members(std::size_t count, int checks, bool permuted = false) {
    std::vector<int> order(static_cast<std::size_t>(checks));
    std::iota(order.begin(), order.end(), 0);
    std::vector<ldpc::SerialEnsembleMember> members(count);
    for (auto& member : members) {
        member.axis = ldpc::SerialEnsembleAxis::HorizontalChecks;
        member.order = order;
        if (permuted) std::next_permutation(order.begin(), order.end());
    }
    return members;
}

// The last row is empty, so a syndrome with a one there has no solution and every member fails.
ldpc::PCM insoluble_pcm() { return ldpc_test::pcm_from_rows(4, {{0}, {1}, {2}, {}}); }

template <typename Scalar>
Options<Scalar> two_rounds() {
    Options<Scalar> options;
    options.bp.max_iterations = 2;
    options.correction_limit = 2;
    options.require_schedule_diversity = false;
    return options;
}

Options<float> two_int16_rounds(bool statistics) {
    Options<float> options = two_rounds<float>();
    options.collect_statistics = statistics;
    options.simd_mode = Simd::Force;
    options.message_precision = Precision::Int16;
    options.message_frac_bits = 6;
    return options;
}

template <typename Scalar>
Ensemble<Scalar> make_ensemble(const ldpc::PCM& pcm, const std::vector<ldpc::SerialEnsembleMember>& members,
                               const Options<Scalar>& options, double probability = 0.05) {
    return {pcm, std::vector<Scalar>(static_cast<std::size_t>(pcm.bit_count), static_cast<Scalar>(probability)),
            members, options};
}

// Every syndrome of three rows, eight times.
std::vector<Bytes> all_syndromes() {
    std::vector<Bytes> syndromes;
    for (unsigned shot = 0; shot < 64U; ++shot) {
        syndromes.push_back({static_cast<std::uint8_t>(shot & 1U), static_cast<std::uint8_t>((shot >> 1U) & 1U),
                             static_cast<std::uint8_t>((shot >> 2U) & 1U)});
    }
    return syndromes;
}

// ---------------------------------------------------------------------------
// The payload of a cross-shot call
// ---------------------------------------------------------------------------

template <typename Scalar>
struct CompactChecker final : HorizontalSpanFinaliser<Scalar> {
    using Output = HorizontalBatchOutput<Scalar>;
    const HorizontalBatchInput<Scalar>* input = nullptr;
    const Output* dense = nullptr;
    const std::vector<Output>* rounds = nullptr;  // the snapshot after each round
    Scalar poison{};
    bool async = false;
    std::atomic<const char*> fault{nullptr};  // the first one
    std::atomic<std::size_t> nonfinite{0}, positive_limits{0}, negative_limits{0}, converged{0}, failed{0}, zeros{0},
        slotted{0};

    bool compact_retirement_payload() const noexcept override { return true; }
    std::size_t compact_posterior_members(std::size_t member_count) const noexcept override {
        return std::min<std::size_t>(member_count, 2U);
    }
    void finalise_span(int, const std::size_t* shots, std::size_t count, const Output& output) noexcept override {
        for (std::size_t index = 0; index < count; ++index) check_shot(shots[index], output);
    }
    void finalise_zero_shot(int, std::size_t, const Output&) noexcept override { ++zeros; }

    void check(bool ok, const char* what) noexcept {
        const char* none = nullptr;
        if (!ok) fault.compare_exchange_strong(none, what);
    }

    // The round at which the shot has as many converged members as its limit asks for, and the members that count.
    int candidates(const Output& output, std::size_t shot, std::array<bool, 128>& candidate) const {
        std::vector<int> converged_at;
        for (int member = 0; member < input->member_count; ++member) {
            const std::size_t state = output.state_index(shot, member, input->member_count);
            if (output.converged[state] != 0U) converged_at.push_back(output.iterations[state]);
        }
        std::sort(converged_at.begin(), converged_at.end());
        const auto limit = static_cast<std::size_t>(input->correction_limit);
        const int cutoff = converged_at.size() >= limit ? converged_at[limit - 1U] : input->max_iterations;
        for (int member = 0; member < input->member_count; ++member) {
            const std::size_t state = output.state_index(shot, member, input->member_count);
            at(candidate, member) = output.converged[state] != 0U && output.iterations[state] <= cutoff;
        }
        return cutoff;
    }

    void check_shot(std::size_t shot, const Output& output) noexcept {
        const int members = input->member_count, bits = input->bit_count;
        const auto width = static_cast<std::size_t>(bits);
        const auto stored = static_cast<std::size_t>(std::min(members, 2));
        if (!output.compact_retirement || output.hard_row_stride != (width + 7U) / 8U ||
            output.posterior_member_count != stored ||
            output.posterior_llrs.size() != input->shot_count * stored * width ||
            output.kept_slot.size() != input->shot_count) {
            return check(false, "the extents of the payload");
        }
        // The shot's slot: claimed by its first kept row, final once its rows are written.
        const std::uint32_t slot = std::atomic_ref<std::uint32_t>(const_cast<std::uint32_t&>(output.kept_slot[shot]))
                                       .load(std::memory_order_acquire);
        if (slot == Output::kKeptSlotClaimed) return check(false, "a slot that is claimed and not final");
        std::array<bool, 128> compact_candidate{}, dense_candidate{};
        const int cutoff = candidates(output, shot, compact_candidate);
        check(cutoff == candidates(*dense, shot, dense_candidate), "the round of the last candidate");
        bool kept_any = false;
        for (int member = 0; member < members; ++member) {
            const auto m = static_cast<std::size_t>(member);
            const std::size_t state = output.state_index(shot, member, members);
            const int round = output.iterations[state];
            const bool converges = output.converged[state] != 0U;
            // An asynchronous cohort leaves the members that are no candidates at another round.
            check(compact_candidate[m] == dense_candidate[m] &&
                      ((async && !compact_candidate[m]) || (output.converged[state] == dense->converged[state] &&
                                                            round == dense->iterations[state])),
                  "rounds and flags");
            if (round < 1 || static_cast<std::size_t>(round) > rounds->size()) {
                check(false, "a round beyond the budget");
                continue;
            }
            // The snapshot does not come from the exporter under test.
            const Output& terminal = at(*rounds, round - 1);
            check(terminal.iterations[state] == round && terminal.converged[state] == output.converged[state],
                  "rounds and flags of the snapshot");
            const bool keeps = m < stored && !converges && round >= input->max_iterations;
            kept_any |= keeps;
            check(!keeps || slot != 0U, "a kept row without a slot");
            std::size_t row = 0;
            if (m < stored && slot != 0U) {
                row = output.posterior_index(shot, member, bits);
                check(row == ((slot - 1U) * stored + m) * width, "the place of a slot");
            }
            const std::size_t hard_row = output.hard_index(shot, member, members);
            const std::size_t dense_row = terminal.bit_index(shot, member, members, bits);
            bool finite = true;
            std::uint32_t limits = 0;
            for (std::size_t bit = 0; bit < width; ++bit) {
                const Scalar expected = terminal.posterior_llrs[dense_row + bit];
                const bool hard = ((output.hard_decisions[hard_row + bit / 8U] >> (bit % 8U)) & 1U) != 0U;
                check(hard == (expected <= Scalar{0}), "a packed decision");
                if constexpr (std::is_floating_point_v<Scalar>) {
                    finite &= std::isfinite(expected);
                } else {
                    positive_limits += expected == kFixedPointMagnitudeMax ? 1U : 0U;
                    negative_limits += expected == -kFixedPointMagnitudeMax ? 1U : 0U;
                    limits += std::abs(int{expected}) == kFixedPointMagnitudeMax ? 1U : 0U;
                }
                if (m < stored && slot != 0U) {
                    const Scalar value = output.posterior_llrs[row + bit], wanted = keeps ? expected : poison;
                    check(std::memcmp(&value, &wanted, sizeof(Scalar)) == 0,
                          keeps ? "a kept posterior" : "a row that no member keeps is written");
                }
            }
            check(output.posterior_finite[state] == (finite ? 1U : 0U), "the finiteness of a member");
            if constexpr (std::is_integral_v<Scalar>) {
                check(input->collect_statistics ? output.posterior_saturations.size() == dense->iterations.size() &&
                                                      output.posterior_saturations[state] == limits
                                                : output.posterior_saturations.empty(),
                      "the count of saturated words");
            }
            nonfinite += finite ? 0U : 1U;
            ++(converges ? converged : failed);
        }
        check(slot == 0U || kept_any, "a slot without a kept row");
        slotted += slot != 0U ? 1U : 0U;
    }
};

// A cell of the cross-shot call. `axis` is 0 for checks, 1 for bits and 2 for members of both. `infinite` gives one
// prior an infinite value.
struct Cell {
    const char* label;
    bool async;
    int members = 4;
    int axis = 0;
    bool refill = true;
    bool statistics = true;
    bool infinite = false;
};

// Whether the call took the asynchronous cohort.
template <typename Scalar>
bool check_payload(const Cell& cell) {
    constexpr bool kInteger = std::is_integral_v<Scalar>;
    constexpr int bits = 7;
    constexpr std::size_t shots = 67;
    // The empty fourth row of the large cells makes all members fail on half of the syndromes.
    const int members = cell.members, checks = members > 4 ? 4 : 3;
    ldpc::PCM pcm = ldpc_test::pcm_from_rows(bits, {{0, 2, 4, 6}, {1, 2, 5, 6}, {3, 4, 5, 6}});
    if (checks == 4) pcm = ldpc_test::pcm_from_rows(bits, {{0, 2, 4, 6}, {1, 2, 5, 6}, {3, 4, 5, 6}, {}});
    pcm.ensure_csc();
    std::vector<Scalar> channel;
    for (const double value : {2.0, 1.75, 2.5, 1.25, 2.25, 1.5, 2.75}) {
        const int limit = channel.size() % 2U == 0U ? kFixedPointMagnitudeMax : -kFixedPointMagnitudeMax;
        channel.push_back(kInteger ? static_cast<Scalar>(limit) : static_cast<Scalar>(value));
    }
    if (cell.infinite) channel[1] = std::numeric_limits<Scalar>::infinity();
    Bytes syndromes;
    for (std::size_t shot = 0; shot < shots; ++shot) {
        for (int row = 0; row < checks; ++row) syndromes.push_back(static_cast<std::uint8_t>((shot >> row) & 1U));
    }
    const int stride = cell.axis == 0 ? checks : bits;
    const int row_orders[4][3] = {{0, 1, 2}, {2, 1, 0}, {1, 2, 0}, {2, 0, 1}};
    std::vector<int> orders(static_cast<std::size_t>(members * stride), 0);
    Bytes axes;
    for (int member = 0; member < members; ++member) {
        const bool vertical = cell.axis == 1 || (cell.axis == 2 && member % 2 != 0);
        axes.push_back(vertical ? 1U : 0U);
        for (int unit = 0; unit < (vertical ? bits : checks); ++unit) {
            at(orders, member * stride + unit) = vertical   ? (unit + member) % bits
                                                 : unit < 3 ? row_orders[member % 4][unit]
                                                            : unit;
        }
    }

    HorizontalBatchInput<Scalar> input;
    input.check_count = checks;
    input.bit_count = bits;
    input.edge_count = pcm.edge_count;
    input.csr_ptr = pcm.csr_ptr.data();
    input.csr_ind = pcm.csr_ind.data();
    input.channel_llrs = channel.data();
    input.syndromes = syndromes.data();
    input.shot_count = shots;
    input.syndrome_stride = static_cast<std::size_t>(checks);
    input.member_orders = orders.data();
    input.member_count = members;
    input.member_order_stride = static_cast<std::size_t>(stride);
    input.correction_limit = 2;
    input.max_iterations = 2;
    input.collect_statistics = cell.statistics;
    if constexpr (kInteger) input.fixed_point.degree_one_magnitude = fixed_point_degree_one_magnitude(6);
    input.thread_count = 8;
    input.schedule_flags =
        (cell.refill ? kScheduleFlagsPackedRefill : 0U) | (cell.async ? kScheduleAsyncCohort : 0U);

    // Int16 has an entry of its own for vertical members and none for both axes.
    using VerticalScratch = std::conditional_t<kInteger, HorizontalBatchScratch<Scalar>, AnyAxisBatchScratch<Scalar>>;
    HorizontalBatchScratch<Scalar> horizontal_scratch;
    VerticalScratch vertical_scratch;
    const auto run = [&](const HorizontalBatchInput<Scalar>& call, HorizontalBatchOutput<Scalar>& output) {
        const auto vertical = [&](auto wide) {
            wide.horizontal = call;
            wide.csc_ptr = pcm.csc_ptr.data();
            wide.csc_ind = pcm.csc_ind.data();
            wide.csc_edge = pcm.csc_edge.data();
            wide.max_column_degree = checks;
            return wide;
        };
        if constexpr (kInteger) {
            if (cell.axis == 0) return run_horizontal_batch_prevalidated_force_i16(call, output, horizontal_scratch);
            return run_vertical_cross_shot_batch_i16(vertical(VerticalBatchInputI16{}), output, vertical_scratch);
        } else {
            if (cell.axis != 0) {
                auto wide = vertical(AnyAxisBatchInput<Scalar>{});
                wide.member_axes = axes.data();
                return run_any_axis_batch_prevalidated_force(wide, output, vertical_scratch);
            }
            if constexpr (std::is_same_v<Scalar, float>) {
                return run_horizontal_batch_prevalidated_force_f32(call, output, horizontal_scratch);
            } else {
                return run_horizontal_batch_prevalidated_force_f64(call, output, horizontal_scratch);
            }
        }
    };

    HorizontalBatchOutput<Scalar> dense, compact;
    run(input, dense);
    std::vector<HorizontalBatchOutput<Scalar>> rounds(2);
    auto snapshot = input;
    snapshot.schedule_flags &= ~kScheduleAsyncCohort;
    snapshot.correction_limit = members;
    for (HorizontalBatchOutput<Scalar>& output : rounds) {
        snapshot.max_iterations = &output == rounds.data() ? 1 : 2;
        run(snapshot, output);
    }

    CompactChecker<Scalar> checker;
    checker.input = &input;
    checker.dense = &dense;
    checker.rounds = &rounds;
    checker.poison = static_cast<Scalar>(12345.25);
    checker.async = cell.async;
    compact.resize(shots, members, bits, true, cell.statistics, 2);
    std::fill(compact.posterior_llrs.begin(), compact.posterior_llrs.end(), checker.poison);
    input.span_finaliser = &checker;
    horizontal_scratch = {};
    vertical_scratch = {};
    const HorizontalBatchReport report = run(input, compact);

    const std::string label = cell.label;
    expect(checker.fault == nullptr, label + ": " + (checker.fault != nullptr ? checker.fault.load() : ""));
    // The slots fill the front of the block, one for each shot that keeps a row.
    std::vector<std::uint32_t> slots;
    for (const std::uint32_t slot : compact.kept_slot) {
        if (slot != 0U) slots.push_back(slot);
    }
    std::sort(slots.begin(), slots.end());
    std::vector<std::uint32_t> front(compact.kept_slots_used);
    std::iota(front.begin(), front.end(), 1U);
    expect(slots == front && slots.size() == checker.slotted, label + ": the slots of the kept rows");
    expect(checker.nonfinite != 0U || !cell.infinite, label + ": no posterior is infinite");
    expect(checker.converged != 0U && checker.failed != 0U, label + ": members converge and fail");
    expect((checker.positive_limits != 0U && checker.negative_limits != 0U) || !kInteger, label + ": both limits");
    // A zero syndrome with a negative prior is an ordinary shot.
    const std::size_t patterns = std::size_t{1} << checks;
    expect(checker.zeros == (kInteger ? 0U : (shots + patterns - 1U) / patterns), label + ": zero shots");
    expect(cell.async || (compact.iterations == dense.iterations && compact.converged == dense.converged),
           label + ": rounds and flags of the call");
    return report.async_cohort_selected;
}

// The public batch against the scalar members, or for int16, which has no scalar mode, against the batch-one engine.
template <typename Scalar>
void check_public_batch(const std::string& label, bool int16 = false) {
    const ldpc::PCM pcm = ldpc_test::hamming_pcm();
    const auto syndromes = all_syndromes();
    Options<Scalar> options = two_rounds<Scalar>();
    options.collect_statistics = true;
    options.simd_mode = Simd::Force;
    if (int16) {
        options.message_precision = Precision::Int16;
        options.message_frac_bits = 6;
    }
    Ensemble<Scalar> batch = make_ensemble(pcm, make_members(4, 3, true), options);
    if (!int16) options.simd_mode = Simd::Off;
    Ensemble<Scalar> oracle = make_ensemble(pcm, make_members(4, 3, true), options);
    using Sums = std::array<std::uint64_t, 3>;
    using Result = std::tuple<std::vector<Bytes>, std::vector<int>, Bytes, std::vector<int>, Sums>;
    const auto add = [](Sums& sums, const auto& counters) {
        sums[0] += counters.bp_success_shots;
        sums[1] += counters.all_members_failed_shots;
        sums[2] += counters.saturated_member_posteriors;
    };
    const auto decode = [&](Ensemble<Scalar>& ensemble, bool single) {
        Result result;
        auto& [corrections, iterations, converged, selected, sums] = result;
        if (!single) ensemble.batch_decode(syndromes, corrections, &iterations, &converged, &selected, 8);
        for (std::size_t shot = 0; single && shot < syndromes.size(); ++shot) {
            corrections.push_back(ensemble.decode(syndromes[shot]));
            iterations.push_back(ensemble.last_iters());
            converged.push_back(ensemble.last_converged() ? 1U : 0U);
            selected.push_back(ensemble.last_selected_member());
            add(sums, ensemble.counters());
        }
        if (!single) add(sums, ensemble.counters());
        return result;
    };
    expect(decode(batch, false) == decode(oracle, int16), label + ": rows, rounds, flags, members and counters");
}

// ---------------------------------------------------------------------------
// The extents of a compact block
// ---------------------------------------------------------------------------

template <typename Scalar>
void check_storage() {
    HorizontalBatchOutput<Scalar> output;
    for (const int members : {1, 2, 32, 63, 64, 65, 127, 128}) {
        for (const std::size_t shots : {0U, 1U, 3U, 17U}) {
            const auto count = static_cast<std::size_t>(members), stored = std::min<std::size_t>(count, 2U);
            const std::string label = std::to_string(members) + " members, " + std::to_string(shots) + " shots";
            output.resize(shots, members, 9, true, true, 2);
            expect(output.posterior_member_count == stored && output.posterior_llrs.size() == shots * stored * 9U &&
                       output.iterations.size() == shots * count && output.converged.size() == shots * count &&
                       output.hard_decisions.size() == shots * count * 2U &&
                       output.posterior_finite.size() == shots * count,
                   label + ": compact extents");
            for (std::size_t row = 0; row < shots * stored; ++row) {
                expect(output.posterior_index(row / stored, static_cast<int>(row % stored), 9) == row * 9U,
                       label + ": the place of a row");
            }
            expect_refusal([&] { (void)output.posterior_index(shots, 0, 9); }, "extent", label);
            expect_refusal([&] { (void)output.posterior_index(0, static_cast<int>(stored), 9); }, "extent", label);
            const std::size_t compact_capacity = output.posterior_llrs.capacity();
            output.resize(shots, members, 9, false, true);
            const std::size_t capacity = output.posterior_llrs.capacity();
            expect(output.posterior_member_count == count && output.posterior_llrs.size() == shots * count * 9U &&
                       output.hard_decisions.empty() && capacity >= compact_capacity,
                   label + ": dense extents");
            output.resize(shots, members, 9, true, false, 2);
            expect(output.posterior_llrs.capacity() == capacity && output.posterior_saturations.empty(),
                   label + ": a used block keeps its capacity and drops its statistics");
        }
    }
    const auto most = std::numeric_limits<std::size_t>::max();
    expect_refusal([&] { output.resize(most, 2, 1, true); }, "state size overflow", "resize");
    expect_refusal([&] { output.resize(most / 2U, 2, 3, true); }, "bit size overflow", "resize");
    expect_refusal([&] { output.resize(most / 129U, 128, 16, true, false, 2); }, "hard-state size overflow", "resize");
}

// A block that grows is reserved and not filled: 64 MiB of posteriors, above glibc's largest mmap threshold, fault in
// no page until a row is written.
void check_growth_touches_no_page() {
#ifdef __linux__
    HorizontalBatchOutput<float> output;
    rusage before{}, after{};
    getrusage(RUSAGE_SELF, &before);
    output.resize(8192, 2, 1024, true, false, 2);
    getrusage(RUSAGE_SELF, &after);
    const long pages = static_cast<long>(output.posterior_llrs.size() * sizeof(float) / 4096U);
    expect(after.ru_minflt - before.ru_minflt <= pages / 16, "a block that grows touches its pages");
#endif
}

// ---------------------------------------------------------------------------
// The finaliser on rows given by hand
// ---------------------------------------------------------------------------

void check_scoring_team_guard() {
    Ensemble<float> decoder =
        make_ensemble(ldpc_test::hamming_pcm(), make_members(4, 3, true), two_rounds<float>());
    const Retired<float> shot{std::vector<float>(28, 1.0F), std::vector<int>(4, 1), Bytes(4, 1U), Bytes(4, 0U),
                              Bytes(4, 1U), 2};
    expect_refusal([&] { Access::finalise(decoder, {1, 0, 0}, shot); }, "compact serial-ensemble retirement does not support a scoring team", "two workers");
}

// A member whose posterior is infinite, which no input gives, is refused, and the owner then answers every syndrome as
// a new one does.
template <typename Scalar>
void check_infinite_member() {
    const ldpc::PCM pcm = ldpc_test::hamming_pcm();
    Ensemble<Scalar> decoder = make_ensemble(pcm, make_members(2, 3, true), two_rounds<Scalar>());
    Ensemble<Scalar> fresh = make_ensemble(pcm, make_members(2, 3, true), two_rounds<Scalar>());
    constexpr Scalar kInfinity = std::numeric_limits<Scalar>::infinity();
    Retired<Scalar> shot{std::vector<Scalar>(14, Scalar(1)), {2, 2}, {0U, 0U}, {}, {}};
    for (std::size_t bit = 0; bit < 7U; ++bit) shot.rows[bit] = bit % 2U != 0U ? -kInfinity : kInfinity;
    expect(refusal([&] { Access::finalise(decoder, {1, 0, 0}, shot); }) ==
               "serial ensemble member posterior norm is not finite",
           "an infinite member is refused by name");
    for (const Bytes& syndrome : all_syndromes()) {
        expect(decoder.decode(syndrome) == fresh.decode(syndrome) && decoder.last_iters() == fresh.last_iters() &&
                   decoder.last_converged() == fresh.last_converged(),
               "a refused member leaves something behind");
    }
}

// A shot without a solution. The dense owner has every row, the compact one two, so that a sanitizer sees a read of a
// later one.
template <typename Scalar, typename Stored = Scalar>
void check_failed_rows() {
    constexpr bool kInteger = std::is_integral_v<Stored>;
    const ldpc::PCM pcm = insoluble_pcm();
    const Bytes syndrome{1, 1, 1, 1};
    for (int cell = 0; cell < 10; ++cell) {
        const std::size_t count = std::array{1U, 2U, 32U, 64U, 128U}[static_cast<std::size_t>(cell / 2)];
        if (kInteger && count == 1U) continue;  // One int16 member runs in the integer lane, which has no such rows.
        Options<Scalar> options = two_rounds<Scalar>();
        options.correction_limit = 1;
        options.simd_mode = Simd::Force;  // One member has the ensemble's store only here.
        options.collect_statistics = cell % 2 == 0;
        if (kInteger) {
            options.message_precision = Precision::Int16;
            options.message_frac_bits = 6;
        }
        const std::string label = "failed rows of " + std::to_string(count) + " members, cell " + std::to_string(cell);
        Ensemble<Scalar> dense = make_ensemble(pcm, make_members(count, 4), options);
        Ensemble<Scalar> compact = make_ensemble(pcm, make_members(count, 4), options);
        Retired<Stored> all{{}, std::vector<int>(count, 2), Bytes(count, 0U), {}, {}};
        for (std::size_t word = 0; word < count * 4U; ++word) {
            const std::size_t member = word / 4U, bit = word % 4U;
            const int magnitude = !kInteger    ? static_cast<int>((member + 1U) * (bit + 1U))
                                  : member < 2U ? static_cast<int>((member + 1U) * 64U)
                                                : 32767;
            all.rows.push_back(static_cast<Stored>(bit % 2U == 0U ? magnitude : -magnitude));
            all.saturations += magnitude == 32767 ? 1U : 0U;
        }
        Retired<Stored> kept = all;
        kept.rows.resize(std::min<std::size_t>(count, 2U) * 4U);
        kept.hard.assign(count, 0x0AU);
        kept.finite.assign(count, 1U);
        const auto compare = [&](const char* call) {
            Access::finalise(dense, syndrome, all);
            Access::finalise(compact, syndrome, kept);
            expect(!dense.last_converged() && !compact.last_converged() &&
                       Access::output(dense) == Access::output(compact) &&
                       dense.last_iters() == compact.last_iters() && Access::view_cleared(compact) &&
                       dense.counters().saturated_member_posteriors == compact.counters().saturated_member_posteriors,
                   label + call + ": state");
            expect(same_bits(dense.last_aggregate_llrs(), compact.last_aggregate_llrs()),
                   label + call + ": the first two rows");
            if constexpr (kInteger) {
                expect(Access::converted_rows(compact) == kept.rows.size() / 4U, label + call + ": converted rows");
            }
        };
        compare(", first");
        compare(", second");
        if constexpr (!kInteger) {
            constexpr Scalar kNaN = std::numeric_limits<Scalar>::quiet_NaN();
            if (count > 2U) {  // A later member is no part of the aggregate.
                all.rows[8] = kNaN;
                kept.finite[2] = 0U;
                compare(", NaN in the third member");
            }
            const Scalar first = std::exchange(kept.rows[0], kNaN);
            expect_refusal([&] { Access::finalise(compact, syndrome, kept); }, "not finite", label);
            expect(Access::view_cleared(compact), label + ": the refusal keeps a view");
            kept.rows[0] = first;
            compare(", after the refusal");
        }
    }
}

// The only candidate is the last member, of whom no row is kept.
template <typename Scalar>
void check_high_selection() {
    const Bytes syndrome{1, 0, 0};
    for (const std::size_t count : {32U, 63U, 64U, 65U, 127U, 128U}) {
        const std::string label = "last of " + std::to_string(count) + " members";
        Options<Scalar> options = two_rounds<Scalar>();
        options.correction_limit = 1;
        Ensemble<Scalar> decoder = make_ensemble(ldpc_test::hamming_pcm(), make_members(count, 3), options);
        Retired<Scalar> shot{std::vector<Scalar>(14, Scalar(1)), std::vector<int>(count, 1), Bytes(count, 0U),
                             Bytes(count, 2U), Bytes(count, 1U)};
        shot.rows[1] = shot.rows[8] = Scalar(-1);
        shot.hard.back() = shot.converged.back() = 1U;  // Bit zero has the syndrome {1, 0, 0}.
        const auto finish = [&] { Access::finalise(decoder, syndrome, shot); };
        std::array<std::uint64_t, 2> mask{};
        mask[(count - 1U) / 64U] = std::uint64_t{1} << ((count - 1U) % 64U);
        finish();
        expect(decoder.last_converged() && decoder.last_selected_member() == static_cast<int>(count) - 1 &&
                   decoder.last_converged_member_mask_words() == mask &&
                   Access::output(decoder) == Bytes{1, 0, 0, 0, 0, 0, 0},
               label + ": selection");
        shot.finite.back() = 0U;
        expect_refusal(finish, "candidate posterior is not finite", label);
        expect(Access::view_cleared(decoder), label + ": the refusal keeps a view");
        shot.finite.back() = 1U;
        shot.hard.back() = 2U;
        expect_refusal(finish, "a converged ensemble member does not explain the syndrome", label);
        shot.hard.back() = 1U;
        finish();
        // The rows of a dense shot are read for their finiteness.
        Retired<Scalar> dense{std::vector<Scalar>(count * 7U, Scalar(1)), shot.iterations, shot.converged, {}, {}};
        dense.rows[(count - 1U) * 7U] = Scalar(-1);
        dense.rows[(count - 1U) * 7U + 1U] = std::numeric_limits<Scalar>::quiet_NaN();
        expect_refusal([&] { Access::finalise(decoder, syndrome, dense); }, "candidate posterior is not finite", label);
        shot.hard.assign(count, 2U);
        shot.converged.back() = 0U;
        shot.iterations.assign(count, 2);
        finish();
        expect(!decoder.last_converged() && decoder.last_aggregate_llrs().size() == 7U && Access::view_cleared(decoder),
               label + ": a failed shot after a refused one");
    }
}

// The float32 copies of int16 rows: two of a compact shot, all of a dense one, made only for the rows that are read. A
// change between both keeps the capacity.
void check_int16_copies() {
    const Bytes syndrome{1, 0, 0};
    for (const bool statistics : {false, true}) {
        Ensemble<float> decoder = make_ensemble(ldpc_test::hamming_pcm(), make_members(128, 3),
                                                two_int16_rounds(statistics));
        const std::vector<std::int16_t> rows(128U * 7U, 64);
        const std::uint64_t saturations = 213;  // of all members, as the call reports them
        const float* const view = Access::install_int16(decoder, rows, 2, saturations, true);
        const auto compact = Access::copies(decoder);
        expect(compact[0] == 14U && compact[2] == 2U && compact[1] < rows.size(), "copies of a compact shot");
        expect(decoder.counters().saturated_member_posteriors == (statistics ? saturations : 0U),
               "saturated words of all members");
        Access::convert(decoder, MemberMask128::all(2));
        expect(Access::converted_rows(decoder) == 2U && view[13] == 1.0F, "both rows of a compact shot are converted");
        expect_refusal([&] { Access::convert(decoder, MemberMask128::single(127)); }, "exceeds stored", "copies");
        expect_refusal([&] { Access::install_int16(decoder, rows, 3); }, "row count", "copies");
        if (statistics) {
            expect_refusal([&] { Access::install_int16(decoder, rows, 2); }, "saturation metadata", "copies");
        }
        const Retired<float> truncated{{}, std::vector<int>(128, 2), Bytes(128, 0U), {}, {}};
        expect_refusal([&] {
            Access::finalise_view(decoder, syndrome, view, truncated,
                                  ldpc::ensemble_detail::PhysicalOutputMaterialisation::All);
        }, "does not cover every member", "copies");
        expect(Access::view_cleared(decoder), "the refusal keeps a view");
        Access::install_int16(decoder, rows, 128);
        const auto dense = Access::copies(decoder);
        Access::convert(decoder, MemberMask128::single(127));
        expect(dense[0] == rows.size() && dense[2] == 128U && Access::converted_rows(decoder) == 1U,
               "copies of a dense shot");
        Access::install_int16(decoder, rows, 2, saturations, true);
        expect(Access::copies(decoder) == std::array<std::size_t, 4>{14U, dense[1], 2U, dense[3]} &&
                   Access::converted_rows(decoder) == 0U,
               "copies of a compact shot after a dense one");
    }
}

// ---------------------------------------------------------------------------
// The workers of the scoring
// ---------------------------------------------------------------------------
#ifdef _OPENMP

// Four members, decoded by one worker, by two and by one for each member. All publish the same.
template <typename Scalar>
struct Teams {
    std::string label;
    std::vector<Ensemble<Scalar>> decoders;

    Teams(std::string name, const Options<Scalar>& options) : label(std::move(name)) {
        for (int team = 0; team < 3; ++team) {
            decoders.push_back(make_ensemble(ldpc_test::hamming_pcm(), make_members(4, 3, true), options));
        }
    }
    template <typename Stored>
    void run(const std::string& step, Retired<Stored> shot) {
        for (std::size_t team = 0; team < 3U; ++team) {
            shot.workers = 1 << team;
            Access::finalise(decoders[team], {1, 0, 0}, shot);
        }
        const Ensemble<Scalar>& serial = decoders.front();
        const auto state = [](const Ensemble<Scalar>& decoder) {
            const auto& counters = decoder.counters();
            return std::tuple(Access::output(decoder), decoder.last_converged(), decoder.last_iters(),
                              decoder.last_selected_member(), decoder.last_candidate_count(),
                              decoder.last_converged_member_mask(), counters.bp_success_shots,
                              counters.all_members_failed_shots, counters.physical_output_rows_materialised);
        };
        for (const Ensemble<Scalar>& decoder : decoders) {
            expect(same_bits(decoder.last_aggregate_llrs(), serial.last_aggregate_llrs()) &&
                       same_bits(decoder.last_posterior_llrs(), serial.last_posterior_llrs()),
                   label + ", " + step + ": rows of a team");
            expect(state(decoder) == state(serial), label + ", " + step + ": state of a team");
        }
    }
};

// Workers share the norms of the failure aggregate alone, in a buffer that holds the scores after a success.
template <typename Scalar, typename Stored = Scalar>
void check_team_norms(const std::string& label) {
    Options<Scalar> options = two_rounds<Scalar>();
    if constexpr (std::is_integral_v<Stored>) options = two_int16_rounds(true);
    options.collect_statistics = true;
    Teams<Scalar> teams(label, options);
    Retired<Stored> shot{{}, std::vector<int>(4, 2), Bytes(4, 0U), {}, {}};
    for (int word = 0; word < 28; ++word) {
        const int member = word / 7, bit = word % 7;
        const double value = std::is_integral_v<Stored> ? 17 + 11 * member + 3 * bit
                                                        : (member + 1) * 0.375 + (bit + 1) * 0.0625;
        shot.rows.push_back(static_cast<Stored>((member + bit) % 2 != 0 ? -value : value));
    }
    teams.run("all failed", shot);
    Retired<Stored> success = shot;
    for (std::size_t bit : {1U, 3U, 5U}) success.rows[bit] = static_cast<Stored>(-success.rows[bit]);
    success.rows[0] = static_cast<Stored>(-success.rows[0]);  // Bit zero has the syndrome {1, 0, 0}.
    success.converged[0] = 1U;
    success.iterations[0] = 1;
    teams.run("success", success);
    if constexpr (!std::is_integral_v<Stored>) {
        Retired<Stored> infinite = shot;
        infinite.rows[7] = std::numeric_limits<Stored>::infinity();
        for (std::size_t team = 0; team < 3U; ++team) {
            infinite.workers = 1 << team;
            expect(refusal([&] { Access::finalise(teams.decoders[team], {1, 0, 0}, infinite); }) ==
                       "serial ensemble member posterior norm is not finite",
                   label + ": an infinite member is refused by name");
        }
    }
    teams.run("all failed again", shot);
}

// Member zero alone has the syndrome, so its row alone is converted.
void check_int16_candidate() {
    Teams<float> teams("an int16 candidate", two_int16_rounds(true));
    Retired<std::int16_t> shot{std::vector<std::int16_t>(28, 64), {1, 2, 2, 2}, {1U, 0U, 0U, 0U}, {}, {}};
    shot.rows[0] = -64;
    teams.run("one candidate", shot);
    for (const Ensemble<float>& decoder : teams.decoders) {
        expect(Access::converted_rows(decoder) == 1U, teams.label + ": converted rows");
    }
}

// The rows of four bits whose first two members aggregate to `expected` by hand; the later ones disagree. The norms
// worked out, the rows converted and the input of the repair.
void check_consumed_members() {
    const ldpc::PCM pcm = insoluble_pcm();
    const Bytes syndrome{1, 1, 1, 1};
    const std::vector<float> expected{0.5F, 0.0F, 0.0F, -0.5F};
    for (int cell = 0; cell < 12; ++cell) {
        const std::size_t count = cell % 2 == 0 ? 4U : 8U;
        const bool statistics = cell / 2 % 2 != 0;
        const int workers = std::array{1, 2, static_cast<int>(count)}[static_cast<std::size_t>(cell / 4)];
        const std::string label = "aggregate of " + std::to_string(count) + " members, cell " + std::to_string(cell);
        Ensemble<float> decoder =
            make_ensemble(pcm, make_members(count, 4, true), two_int16_rounds(statistics));
        Retired<std::int16_t> shot{std::vector<std::int16_t>(count * 4U, 1024), std::vector<int>(count, 2),
                                   Bytes(count, 0U), {}, {}, workers};
        const std::int16_t first_two[] = {64, -64, 64, -64, 128, 128, -128, -128};
        std::copy(std::begin(first_two), std::end(first_two), shot.rows.begin());
        const auto verify = [&](const std::string& call) {
            constexpr double kUntouched = -12345.0;
            std::vector<double>& norms = Access::norms(decoder);
            std::fill(norms.begin(), norms.end(), kUntouched);
            Access::finalise(decoder, syndrome, shot);
            expect(!decoder.last_converged() && !Access::norms_ready(decoder) &&
                       same_bits(decoder.last_aggregate_llrs(), expected),
                   label + call + ": the aggregate of the first two members");
            const bool all_converted = statistics && workers > 1;
            expect(Access::converted_rows(decoder) == (all_converted ? count : 2U), label + call + ": converted rows");
            for (std::size_t member = 0; member < count; ++member) {
                const bool consumed = workers > 1 && (statistics || member < 2U);
                const double norm = member == 0U ? 2.0 : member == 1U ? 4.0 : 32.0;
                expect(norms[member] == (consumed ? norm : kUntouched), label + call + ": norms");
            }
            // The failed shot is the third of the call and the second of its chunk.
            std::vector<int> iterations(3, -1), selected(3, -1);
            Bytes converged(3, 0U), used(3, 0U), failed(3, 0U);
            std::vector<float> staging(8, 123.0F), repair_input;
            std::vector<std::size_t> failure_shots;
            const auto solved = [&] { expect(false, label + call + ": published as solved"); };
            ldpc::detail::publish_stage_one_shot(decoder, 2, 1, 4, &iterations, &converged, &selected, &used, failed,
                                                 staging.data(), solved);
            ldpc::detail::compact_chunk_failures(1, 2, 4, failed, staging.data(), failure_shots, repair_input);
            expect(failure_shots == std::vector<std::size_t>{2} && repair_input == expected && iterations[2] == 2 &&
                       used[2] == 1U && converged[2] == 0U && selected[2] == -1,
                   label + call + ": the input of the repair");
        };
        verify(", first");
        verify(", second");
        Retired<float> infinite{{}, shot.iterations, shot.converged, {}, {}, workers};
        for (const std::int16_t code : shot.rows) infinite.rows.push_back(static_cast<float>(code) / 64.0F);
        infinite.rows[4] = std::numeric_limits<float>::infinity();
        expect(refusal([&] { Access::finalise(decoder, syndrome, infinite); }) ==
                   "serial ensemble member posterior norm is not finite",
               label + ": an infinite member is refused by name");
        expect(!Access::norms_ready(decoder), label + ": the refusal leaves the norms ready");
        verify(", after the refusal");
    }
}

// All four members have the syndrome {1, 0, 0}, members zero and two by two bits, the others by bit zero alone. The tie
// goes to member one.
void check_integer_score() {
    const ldpc::PCM observables = ldpc_test::pcm_from_rows(7, {{0, 6}, {1, 3}});
    Retired<std::int16_t> shot{std::vector<std::int16_t>(28, 64), std::vector<int>(4, 1), Bytes(4, 1U), {}, {}};
    for (const std::size_t first : {0U, 14U}) {
        shot.rows[first + 1U] = -64;
        shot.rows[first + 2U] = 0;  // A zero is a one of the correction.
        shot.rows[first + 7U] = 0;
    }
    for (const int workers : {1, 3, 4}) {
        Options<float> options = two_int16_rounds(true);
        options.correction_limit = 4;
        options.score_arithmetic = ldpc::SerialEnsembleScoreArithmetic::Integer;
        Ensemble<float> decoder = make_ensemble(ldpc_test::hamming_pcm(), make_members(4, 3, true), options);
        decoder.set_logical_observables(observables);
        shot.workers = workers;
        for (int call = 0; call < 2; ++call) {
            expect(Access::project(decoder, {1, 0, 0}, shot) == Bytes{1, 0} && decoder.last_selected_member() == 1 &&
                       decoder.last_candidate_count() == 4 && decoder.last_converged(),
                   "integer score: the member and its logical row");
            expect(Access::converted_rows(decoder) == 0U, "integer score: converted rows");
        }
    }
}

#endif  // _OPENMP

// The integer score visits only the set bits. Here against the sum over every bit, at widths around 8, 16 and 64 bits,
// with priors on both sides of one half, every density, and unusual codes: ones after the last bit, bytes other than 0
// and 1, -128 and -32768, both zeros, NaN, infinities, subnormals.
template <typename Scalar>
void check_sparse_score() {
    using Limits = std::numeric_limits<Scalar>;
    ldpc_test::SplitMix64 rng(0x9E3779B97F4A7C15ULL);
    const auto pick = [&rng](const auto& pool) { return pool[rng.bounded(pool.size())]; };
    for (const int width : {1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 200}) {
        const auto bits = static_cast<std::size_t>(width);
        std::vector<Scalar> probabilities;
        for (int bit = 0; bit < width; ++bit) {
            probabilities.push_back(static_cast<Scalar>(0.02 + 0.0009 * static_cast<double>(rng.bounded(1000))));
        }
        Ensemble<Scalar> decoder(ldpc_test::pcm_where(width, width, [](int row, int bit) { return row == bit; }),
                                 probabilities, make_members(3, width), two_rounds<Scalar>());
        const std::vector<long long> costs = Access::set_bit_costs(decoder);
        expect(costs.size() == bits, "the priors of the integer score");
        for (const std::size_t density : {0U, 3U, 30U, 70U, 100U}) {
            for (std::size_t member = 0; member < 3U; ++member) {
                // The rows of all members, of which only this one's have values that decide as the score expects.
                const std::size_t stride = (bits + 7U) / 8U;
                std::vector<Scalar> rows(3U * bits, Scalar(1));
                std::vector<std::int16_t> int16(3U * bits, 1);
                std::vector<std::int8_t> int8(3U * bits, 1);
                Bytes packed(3U * stride, 0U), published(bits, 0U);
                long long expected = 0;
                for (std::size_t bit = 0; bit < stride * 8U; ++bit) {
                    const bool one = bit >= bits || rng.bounded(100) < density;
                    if (one) packed[member * stride + bit / 8U] |= static_cast<std::uint8_t>(1U << (bit % 8U));
                    if (bit >= bits) continue;
                    const std::size_t word = member * bits + bit;
                    if (one) {
                        rows[word] = pick(std::array{-Scalar(0), Scalar(0), -Limits::infinity(), -Limits::denorm_min(),
                                                     Scalar(-1.5)});
                        int16[word] = pick(std::array<std::int16_t, 4>{-32768, -300, -1, 0});
                        int8[word] = pick(std::array<std::int8_t, 4>{-128, -77, -1, 0});
                        published[bit] = pick(std::array<std::uint8_t, 4>{1U, 2U, 0x80U, 0xFFU});
                        expected += costs[bit];
                    } else {
                        rows[word] = pick(std::array{Limits::quiet_NaN(), Limits::infinity(), Limits::denorm_min(),
                                                     Scalar(1.5)});
                        int16[word] = pick(std::array<std::int16_t, 3>{1, 9, 32767});
                        int8[word] = pick(std::array<std::int8_t, 3>{1, 5, 127});
                    }
                }
                const std::string label = "integer score at width " + std::to_string(width) + ", density " +
                                          std::to_string(density) + ", member " + std::to_string(member) + ": ";
                expect(Access::score(decoder, member, rows.data(), {}) == expected, label + "posteriors");
                expect(Access::score<Scalar>(decoder, member, nullptr, {.int16 = int16.data()}) == expected,
                       label + "int16");
                expect(Access::score<Scalar>(decoder, member, nullptr, {.int8 = int8.data()}) == expected,
                       label + "int8");
                const Access::ScoreView packed_view{.packed = packed.data(), .packed_stride = stride};
                expect(Access::score(decoder, member, rows.data(), packed_view) == expected, label + "packed");
                expect(Access::score_published(decoder, member, published) == expected, label + "published");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// failure_aggregate
// ---------------------------------------------------------------------------

// failure_aggregate = both: the further rows of a failed shot are the same from the scalar loop, the node lanes, the
// member team and the batch, at every store, on layered horizontal members, on vertical ones and, at float32, on both.
void check_further_rows(int bits, ldpc::LlrHistoryMode history) {
    constexpr int checks = 96;
    const auto width = static_cast<std::size_t>(bits);
    const ldpc::PCM pcm = ldpc_test::pcm_where(checks, bits, [](int row, int bit) {
        const int first = (bit * 7 + bit / 5) % checks;
        return row == first || row == (first + 11) % checks || row == (first + 22) % checks;
    });
    ldpc_test::SplitMix64 rng(0x5ec5);
    std::vector<Bytes> syndromes(80, Bytes(checks, 0U));
    for (std::size_t shot = 0; shot < syndromes.size(); ++shot) {
        if (shot % 5U == 2U) continue;  // The batch numbers its shots without the zero ones.
        for (std::uint8_t& value : syndromes[shot]) value = rng.bounded(3) == 0U ? 1U : 0U;
    }
    std::size_t compared = 0;
    for (int cell = 0; cell < 7; ++cell) {
        using Axis = ldpc::SerialEnsembleAxis;
        const auto precision = std::array{Precision::Float, Precision::Int16, Precision::Int8, Precision::Float}[
            static_cast<std::size_t>(cell / 2)];
        std::vector<Axis> axes(8, Axis::VerticalBits);
        if (cell == 6) axes[1] = axes[3] = axes[5] = axes[7] = Axis::HorizontalChecks;
        const auto members = cell % 2 == 0 && cell != 6 ? Ensemble<float>::generate_layered_members(pcm, 6, 5)
                                                        : Ensemble<float>::generate_members(pcm, 8, 5, axes);
        const std::string label = "further rows, " + std::to_string(bits) + " bits, cell " + std::to_string(cell);
        const auto make = [&](Simd simd, bool lanes, bool team) {
            Options<float> options;
            options.bp.max_iterations = 4;
            options.llr_history = history;
            options.failure_aggregate = Aggregate::Both;
            options.multi_row_repair = true;
            options.message_precision = precision;
            options.simd_mode = precision == Precision::Int16 ? Simd::Force : simd;
            if (!lanes) options.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Off;
            if (team) options.execution_policy = ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency;
            return make_ensemble(pcm, members, options, 0.06);
        };
        const Simd standard = Options<float>{}.simd_mode;
        auto scalar = make(standard, false, false);
        std::vector<Ensemble<float>> single;
        single.push_back(make(standard, true, false));
#ifdef _OPENMP
        single.push_back(make(standard, true, true));
#endif
        std::vector<std::vector<float>> expected(syndromes.size());
        std::size_t failed = 0;
        for (std::size_t shot = 0; shot < syndromes.size(); ++shot) {
            scalar.decode(syndromes[shot]);
            if (scalar.last_converged()) continue;
            ++failed;
            const auto rows = [](const Ensemble<float>& decoder) {
                const auto further = decoder.last_further_rows_llrs();
                return std::vector<float>(further.begin(), further.end());
            };
            expected[shot] = rows(scalar);
            for (Ensemble<float>& other : single) {
                other.decode(syndromes[shot]);
                expect(other.last_aggregate_llrs().size() == width &&
                           same_bits(other.last_aggregate_llrs(), scalar.last_aggregate_llrs()),
                       label + ": the first two rows of one shot");
                expect(same_bits(rows(other), expected[shot]), label + ": the further rows of one shot");
            }
        }
        compared += failed;
        // The int8 store decodes a batch member after member.
        auto batch = make(precision == Precision::Int8 ? Simd::Auto : Simd::Force, true, false);
        if (precision != Precision::Int8) {
            std::vector<Bytes> decoded;
            batch.batch_decode(syndromes, decoded, nullptr, nullptr, nullptr, 4);
        } else if (!Access::int8_batch(batch, syndromes, 4)) {
            std::cout << label << ": no int8 batch on this CPU\n";
            continue;
        }
        const auto& shots = Access::failed_shots(batch);
        const auto& block = Access::failed_rows(batch);
        expect(!shots.empty() && shots.size() == failed, label + ": the failed shots of the batch");
        for (std::size_t failure = 0; failure < shots.size(); ++failure) {
            const std::vector<float>& rows = expected[shots[failure]];
            expect(rows.size() == 3U * width &&
                       std::memcmp(block.data() + (4U * failure + 1U) * width, rows.data(),
                                   rows.size() * sizeof(float)) == 0,
                   label + ": the further rows of the batch");
        }
        std::cout << label << ": failed shots " << failed << ", backends "
                  << static_cast<int>(single[0].counters().selected_backend) << " and "
                  << static_cast<int>(batch.counters().selected_backend) << '\n';
    }
    expect(compared >= 100U, "too few failed shots");
}

// Auto prices `combined`, which keeps two posterior rows as `first_two` does, without a row of sums a shot: on shapes
// that the budget of a chunk limits, at most a sixteenth of the budget and one shot below `first_two`. `both` also
// stores the row of every member. A chunk that holds the whole call has the same price.
void check_price_of_sums() {
    struct Shape {
        int bits;
        std::size_t shots;
        bool statistics;
        std::size_t budget;  // zero: the call is one chunk
    };
    for (const auto& [bits, shots, statistics, budget] :
         {Shape{8192, 512, true, kThroughputChunkBytes}, Shape{32768, 512, false, kMaximumForcedChunkBytes},
          Shape{1024, 64, false, 0}}) {
        const int rows = bits / 32;  // short rows, on which Auto takes lanes with 128-bit registers too
        const ldpc::PCM pcm = ldpc_test::pcm_where(rows, bits, [&](int row, int bit) { return bit % rows == row; });
        const auto members = Ensemble<float>::generate_members(pcm, 61, 0x3C4B);
        std::vector<Bytes> syndromes(shots, Bytes(std::size_t(rows), 0U));
        for (Bytes& syndrome : syndromes) syndrome[0] = 1U;
        const auto price = [&](Aggregate aggregate) {
            Options<float> options;
            options.bp.max_iterations = 1;
            options.failure_aggregate = aggregate;
            options.multi_row_repair = true;
            options.llr_history = ldpc::LlrHistoryMode::Final;  // `combined` keeps no history.
            options.simd_mode = Simd::Auto;
            options.collect_statistics = statistics;
            if (budget == kMaximumForcedChunkBytes) {
                options.chunk_byte_budget = ldpc::SerialEnsembleChunkByteBudget::Default;
            }
            Ensemble<float> ensemble = make_ensemble(pcm, members, options);
            return Access::auto_decision(ensemble, syndromes);
        };
        const auto first_two = price(Aggregate::FirstTwo), combined = price(Aggregate::Combined);
        const std::string reason = first_two.fallback_reason;
        if (first_two.estimated_call_bytes == 0U && reason.find("L2") != std::string::npos) {
            std::cout << "no price without the size of a cache: " << reason << '\n';
            return;
        }
        const std::size_t most = first_two.estimated_call_bytes, bytes = combined.estimated_call_bytes;
        expect(most != 0U && bytes <= most && most - bytes <= budget / 8U,
               "the price of `combined` at " + std::to_string(bits) + " bits: " + std::to_string(bytes) + " and " +
                   std::to_string(most) + ", " + reason);
        expect(price(Aggregate::Both).estimated_call_bytes >= bytes,
               "the price of `both` at " + std::to_string(bits) + " bits");
    }
}

}  // namespace

int main() {
    check_scoring_team_guard();
    check_infinite_member<float>();
    check_infinite_member<double>();
    check_sparse_score<float>();
    check_sparse_score<double>();
    check_storage<float>();
    check_storage<double>();
    check_storage<std::int16_t>();
    check_growth_touches_no_page();
    check_high_selection<float>();
    check_high_selection<double>();
    bool async = false;
    try {
        check_further_rows(192, ldpc::LlrHistoryMode::RoundMinimum);
        check_further_rows(521, ldpc::LlrHistoryMode::RoundMinimum);  // uneven ranges of bits for the team
        check_further_rows(521, ldpc::LlrHistoryMode::Final);
        check_price_of_sums();
        check_failed_rows<float>();
        check_failed_rows<double>();
        check_failed_rows<float, std::int16_t>();
        check_int16_copies();
#ifdef _OPENMP
        check_team_norms<float>("float32 norms");
        check_team_norms<double>("float64 norms");
        check_team_norms<float, std::int16_t>("int16 norms");
        check_consumed_members();
        check_integer_score();
        check_int16_candidate();
#endif
        for (const bool cohort : {false, true}) {
            async |= check_payload<float>({"float32", cohort});
            async |= check_payload<double>({"float64", cohort});
            async |= check_payload<std::int16_t>({"int16", cohort});
        }
        async |= check_payload<float>({"float32, 128 members, cohort", true, 128});
        async |= check_payload<double>({"float64, 128 vertical members, cohort", true, 128, 1});
        async |= check_payload<std::int16_t>({"int16, 128 members, cohort", true, 128});
        check_payload<float>({"float32, 32 vertical members", false, 32, 1, false});
        check_payload<double>({"float64, 64 members of both axes, no statistics", false, 64, 2, false, false});
        check_payload<std::int16_t>({"int16, 128 vertical members, no statistics", false, 128, 1, false, false});
        check_payload<float>({"float32, infinite", false, 4, 0, true, true, true});
        check_payload<double>({"float64, infinite", false, 4, 0, true, true, true});
        check_payload<float>({"float32, infinite, cohort", true, 4, 0, true, true, true});
        check_payload<float>({"float32, infinite, 32 vertical members", false, 32, 1, false, true, true});
        check_payload<double>({"float64, infinite, 64 members of both axes", false, 64, 2, false, true, true});
        check_public_batch<float>("float32 batch");
        check_public_batch<double>("float64 batch");
        check_public_batch<float>("int16 batch", true);
    } catch (const std::exception& error) {
        if (!ldpc_test::is_unavailable_isa_refusal(error.what())) throw;
        const int failed = ldpc_test::finish();
        std::cout << "SKIP: " << error.what() << '\n';
        return failed != 0 ? failed : 77;
    }
    std::cout << "async_adopted=" << async << '\n';
    return ldpc_test::finish();
}
