// serial_ensemble_scalar.cpp
//
// The entries of serial_ensemble_backend.hpp in plain C++, for float, double
// and int16_t. It is the fallback on every host and the reference that the
// vector kernels must equal, precision by precision.
//
// It spells the serial min-sum arithmetic apart from the
// kernels on purpose. At int16_t every step goes through
// bp_fixed_point.hpp, whose functions are the saturating operations that the
// int16 kernels issue; at float and double they are the plain expressions.
//
// The symbols are explained in serial_ensemble_backend.hpp.

#include "serial_ensemble_backend_internal.hpp"

#include "../../bp/shared/bp_fixed_point.hpp"
#include "serial_ensemble_edge_i16.hpp"
#include "../../bp/shared/bp_numerics.hpp"
#include "../../bp/shared/bp_row_cache.hpp"
#include "../../../core/error.hpp"
#include "../serial_ensemble_team.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace ldpc::ensemble_simd {

template <typename Scalar>
void HorizontalBatchOutput<Scalar>::resize(size_t shot_count,
                                           int member_count,
                                           int bit_count,
                                           bool compact,
                                           bool collect_statistics,
                                           size_t compact_posterior_members) {
    if (member_count < 0 || bit_count < 0) {
        LDPC_THROW("horizontal SIMD output dimensions must be non-negative");
    }
    const size_t members = static_cast<size_t>(member_count);
    const size_t bits_per_state = static_cast<size_t>(bit_count);
    if (members != 0 &&
        shot_count > std::numeric_limits<size_t>::max() / members) {
        LDPC_THROW("horizontal SIMD output state size overflow");
    }
    const size_t states = shot_count * members;
    // A compact payload's rows may run past the members by the
    // final-posterior tail (ensemble_detail::kFinalPosteriorTailRows).
    const size_t posterior_members =
        compact && compact_posterior_members != 0
            ? ensemble_detail::compact_posterior_rows(members, compact_posterior_members)
            : members;
    // Hard/state planes retain the full member extent.
    if (posterior_members != 0 &&
        shot_count > std::numeric_limits<size_t>::max() / posterior_members) {
        LDPC_THROW("horizontal SIMD output state size overflow");
    }
    const size_t posterior_states = shot_count * posterior_members;
    if (bits_per_state != 0 &&
        posterior_states > std::numeric_limits<size_t>::max() / bits_per_state) {
        LDPC_THROW("horizontal SIMD output bit size overflow");
    }
    const size_t bits = posterior_states * bits_per_state;
    const size_t hard_stride = compact
        ? bits_per_state / size_t{8} +
              static_cast<size_t>(bits_per_state % size_t{8} != 0)
        : size_t{0};
    if (hard_stride != 0 &&
        states > std::numeric_limits<size_t>::max() / hard_stride) {
        LDPC_THROW("horizontal SIMD compact hard-state size overflow");
    }
    // A plane that grows is grown to exactly this extent, so the
    // retained block stays the chunk the call priced.
    // It is released before it grows: no producer of this call reads what an
    // earlier call left in it, so the old block is never held beside the new.
    const auto grow = [](auto& plane, size_t extent) {
        if (extent > plane.capacity()) {
            std::remove_reference_t<decltype(plane)>().swap(plane);
        }
        plane.reserve(extent);
        plane.resize(extent);
    };
    grow(posterior_llrs, bits);
    grow(iterations, states);
    grow(converged, states);
    compact_retirement = compact;
    posterior_member_count = posterior_members;
    hard_row_stride = hard_stride;
    // The kept slots belong to one call (HorizontalBatchOutput::kept_slot).
    if (compact) {
        grow(kept_slot, shot_count);
        std::fill(kept_slot.begin(), kept_slot.end(), 0U);
    } else {
        kept_slot.clear();
    }
    kept_slots_used = 0;
    if (compact) {
        grow(hard_decisions, states * hard_row_stride);
        grow(posterior_finite, states);
        if constexpr (std::is_same_v<Scalar, std::int16_t>) {
            if (collect_statistics) {
                grow(posterior_saturations, states);
            } else {
                posterior_saturations.clear();
            }
        } else {
            posterior_saturations.clear();
        }
    } else {
        hard_decisions.clear();
        posterior_finite.clear();
        posterior_saturations.clear();
    }
}

template <typename Scalar>
size_t HorizontalBatchOutput<Scalar>::posterior_index(size_t shot, int member,
                                                      int bit_count) const {
    if (member < 0 || static_cast<size_t>(member) >= posterior_member_count ||
        bit_count < 0) {
        LDPC_THROW("horizontal SIMD posterior row is outside its stored extent");
    }
    const size_t bits = static_cast<size_t>(bit_count);
    if (bits == 0) {
        return 0;
    }
    const size_t rows = posterior_llrs.size() / bits;
    if (posterior_member_count > rows ||
        shot >= rows / posterior_member_count) {
        LDPC_THROW("horizontal SIMD posterior shot is outside its stored extent");
    }
    // A compact payload's rows live in the shot's kept slot once its
    // first row was retained (kept_row_index); a shot with no retained
    // row has no slot, and its rows are unspecified wherever they point.
    if (!kept_slot.empty()) {
        const uint32_t slot =
            std::atomic_ref<uint32_t>(
                const_cast<uint32_t&>(kept_slot[shot]))
                .load(std::memory_order_acquire);
        if (slot != 0U && slot != kKeptSlotClaimed) {
            return ((static_cast<size_t>(slot) - 1U) *
                        posterior_member_count +
                    static_cast<size_t>(member)) *
                   bits;
        }
    }
    return (shot * posterior_member_count + static_cast<size_t>(member)) * bits;
}

template <typename Scalar>
size_t HorizontalBatchOutput<Scalar>::kept_row_index(size_t shot, int member,
                                                     int bit_count) {
    const size_t dense = posterior_index(shot, member, bit_count);
    if (kept_slot.empty() || bit_count == 0) {
        return dense;
    }
    std::atomic_ref<uint32_t> cell(kept_slot[shot]);
    uint32_t slot = cell.load(std::memory_order_acquire);
    if (slot == 0U) {
        uint32_t expected = 0U;
        if (cell.compare_exchange_strong(expected, kKeptSlotClaimed,
                                         std::memory_order_acq_rel)) {
            slot = std::atomic_ref<uint32_t>(kept_slots_used)
                       .fetch_add(1U, std::memory_order_relaxed) +
                   1U;
            cell.store(slot, std::memory_order_release);
        } else {
            slot = expected;
        }
    }
    while (slot == kKeptSlotClaimed) {
        slot = cell.load(std::memory_order_acquire);
    }
    return ((static_cast<size_t>(slot) - 1U) * posterior_member_count +
            static_cast<size_t>(member)) *
           static_cast<size_t>(bit_count);
}

template struct HorizontalBatchOutput<float>;
template struct HorizontalBatchOutput<double>;
template struct HorizontalBatchOutput<std::int16_t>;

namespace detail {

namespace {

// One member pass's published state, plus the running per-shot cutoff the
// member-major schedule carries across members.
struct ScalarShotState {
    std::vector<int> earliest_rounds;
    int cutoff_round = 0;

    void begin_shot(int correction_limit, int max_iterations) {
        earliest_rounds.clear();
        earliest_rounds.reserve(static_cast<size_t>(correction_limit));
        cutoff_round = max_iterations;
    }

    // The K-earliest-rounds rule, applied identically on both axes: once K
    // members have converged, the K-th earliest round is a monotone upper
    // bound on every later member's work.
    void admit(int round, int correction_limit) {
        admit_convergence_round(round, correction_limit, earliest_rounds);
        if (earliest_rounds.size() ==
            static_cast<size_t>(correction_limit)) {
            cutoff_round = earliest_rounds.back();
        }
    }
};

struct ScalarMemberResult {
    int iterations = 0;
    bool converged = false;
};

// One horizontal member's working state over one shot: the member's posterior
// and c2b arrays, and the min-sum arithmetic that advances them. Seeding and
// one complete round are separate entry points because two schedules drive
// this arithmetic: the member-major sequential pass below, which runs a
// member to its own convergence before the next member starts, and the
// member-parallel team, which advances the running members round by round on
// the member pace.
// The arithmetic is written once, here, so no schedule can drift from the
// oracle the integer lanes are held to.
template <typename Scalar>
class ScalarHorizontalMember {
public:
    ScalarHorizontalMember(const HorizontalBatchInput<Scalar>& input,
                           const uint8_t* syndrome,
                           const MemberSchedule& schedule,
                           bool default_transform,
                           Scalar* posterior,
                           Scalar* c2b,
                           std::int16_t* edge_row_cache = nullptr,
                           runtime::CpuSimdBackend edge_tier =
                               runtime::CpuSimdBackend::Scalar) noexcept
        : input_(input),
          syndrome_(syndrome),
          schedule_(schedule),
          default_transform_(default_transform),
          posterior_(posterior),
          c2b_(c2b),
          edge_row_cache_(edge_row_cache),
          edge_tier_(edge_tier) {}

    // Round zero's state: the channel prior in the posterior. The messages
    // start at +0, which the first round (`run_round(true)`) takes without
    // loading them; every row of the permutation writes its own slots, so
    // that round writes the whole array before the next one reads it.
    void seed() const {
        if (input_.bit_count != 0) {
            std::copy_n(input_.channel_llrs, input_.bit_count, posterior_);
        }
    }

    // One complete traversal of the member's own permutation, then the
    // complete-round convergence checkpoint. An int16 member with a row cache
    // (the member team hands one out only when a row fills a register) offers
    // every row to the edge-row object first and runs the two rows of a pair
    // one after the other, which share no bit; every other member runs the
    // plain loops. The loop is chosen once per round, so the narrow loops carry
    // no edge-row code, and LDPC_FLATTEN keeps each loop's row and edge steps
    // inline: a per-row edge-row check, or an outlined row or edge step,
    // slows the narrow int16 member. `initial` is the member's
    // first round since seed().
    LDPC_FLATTEN bool run_round(bool initial) const {
        return initial ? run_iteration<true>() : run_iteration<false>();
    }

private:
    template <bool Initial>
    bool run_iteration() const {
        if constexpr (std::is_same_v<Scalar, std::int16_t>) {
            if (edge_row_cache_ != nullptr) {
                const auto row_or_lanes = [this](int row) {
                    if (!run_row_lanes<Initial>(row)) {
                        run_row<Initial>(row);
                    }
                };
                for_each_scheduled_group(
                    schedule_,
                    [&](int first, int second) {
                        row_or_lanes(first);
                        row_or_lanes(second);
                    },
                    row_or_lanes);
                return syndrome_satisfied(input_, syndrome_, posterior_);
            }
        }
        for_each_scheduled_group(
            schedule_,
            [this](int first, int second) {
                run_row_pair<Initial>(first, second);
            },
            [this](int row) { run_row<Initial>(row); });
        return syndrome_satisfied(input_, syndrome_, posterior_);
    }

    // The edge's last check-to-bit message: +0, unloaded, in the first round.
    template <bool Initial>
    Scalar old_message(int edge) const {
        if constexpr (Initial) {
            (void)edge;
            return Scalar{0};
        } else {
            return c2b_[static_cast<size_t>(edge)];
        }
    }

    // One row's exclude-self min-sum state. Two of these are live at
    // once on the fused path; the arithmetic below is written once and
    // shared by both paths so the interleaved and linear schedules
    // cannot drift apart.
    struct RowAccumulator {
        Scalar min1 = message_minimum_sentinel<Scalar>();
        Scalar min2 = message_minimum_sentinel<Scalar>();
        int min1_edge = -1;
        bool parity = false;
        int start = 0;
        int end = 0;
    };

    RowAccumulator begin_row(int row) const {
        RowAccumulator accumulator;
        accumulator.start =
            input_.csr_ptr[static_cast<size_t>(row)];
        accumulator.end =
            input_.csr_ptr[static_cast<size_t>(row + 1)];
        return accumulator;
    }
    template <bool Initial>
    void scan_edge(RowAccumulator& accumulator, int edge) const {
        const int bit =
            input_.csr_ind[static_cast<size_t>(edge)];
        const Scalar message =
            message_difference<Scalar>(
                posterior_[static_cast<size_t>(bit)],
                old_message<Initial>(edge));
        const Scalar magnitude = message_magnitude<Scalar>(message);
        if (magnitude <= accumulator.min1) {
            accumulator.min2 = accumulator.min1;
            accumulator.min1 = magnitude;
            accumulator.min1_edge = edge;
        } else if (magnitude <= accumulator.min2) {
            accumulator.min2 = magnitude;
        }
        accumulator.parity ^= bp::negative_sign(message);
    }
    void fold_syndrome(RowAccumulator& accumulator, int row) const {
        if (syndrome_[static_cast<size_t>(row)] != 0) {
            accumulator.parity = !accumulator.parity;
        }
        if constexpr (std::is_floating_point_v<Scalar>) {
            // The row's minima clip at the message bound (bp_numerics.hpp);
            // an integer lane's format bounds them already.
            const Scalar bound = bp::message_bound<Scalar>(input_.check_count);
            accumulator.min1 = bp::clip_minimum(accumulator.min1, bound);
            accumulator.min2 = bp::clip_minimum(accumulator.min2, bound);
        }
    }
    template <bool Initial>
    void emit_edge(const RowAccumulator& accumulator, int edge) const {
        const int bit =
            input_.csr_ind[static_cast<size_t>(edge)];
        const Scalar old_c2b = old_message<Initial>(edge);
        Scalar magnitude = edge == accumulator.min1_edge
                              ? accumulator.min2
                              : accumulator.min1;
        if (accumulator.end - accumulator.start <= 1 &&
            edge == accumulator.min1_edge) {
            magnitude =
                message_degree_one_magnitude<Scalar>(input_.fixed_point);
        }
        if (!default_transform_) {
            magnitude =
                message_offset_and_normalization<Scalar>(
                    magnitude,
                    input_.min_sum_offset,
                    input_.min_sum_normalization,
                    input_.fixed_point);
        }
        // The scan's difference again: a row holds each column once, so no
        // edge before this one has changed its posterior.
        const Scalar incoming =
            message_difference<Scalar>(
                posterior_[static_cast<size_t>(bit)], old_c2b);
        if (accumulator.parity != bp::negative_sign(incoming)) {
            magnitude = -magnitude;
        }
        const Scalar new_c2b =
            input_.min_sum_clamp > Scalar{0}
                ? message_clamp<Scalar>(magnitude,
                                        input_.min_sum_clamp)
                : magnitude;
        c2b_[static_cast<size_t>(edge)] = new_c2b;
        posterior_[static_cast<size_t>(bit)] =
            message_advance<Scalar>(
                posterior_[static_cast<size_t>(bit)], incoming,
                old_c2b, new_c2b);
    }

    // The int16 edge-row object, on a row wide enough to fill a register:
    // byte-identical to the two loops below (serial_ensemble_edge_i16.hpp).
    // Only the member team hands this member a row cache, and only at int16.
    template <bool Initial>
    bool run_row_lanes(int row) const {
        if constexpr (std::is_same_v<Scalar, std::int16_t>) {
            if (edge_row_cache_ == nullptr) return false;
            const int start = input_.csr_ptr[static_cast<size_t>(row)];
            const int end = input_.csr_ptr[static_cast<size_t>(row + 1)];
            if (end - start < kEdgeRowI16Width) return false;
            EdgeRowI16 lanes;
            lanes.columns = input_.csr_ind + start;
            lanes.c2b = c2b_ + start;
            lanes.posterior = posterior_;
            lanes.row_cache = edge_row_cache_;
            lanes.degree = end - start;
            lanes.syndrome = syndrome_[static_cast<size_t>(row)] != 0;
            lanes.default_transform = default_transform_;
            lanes.offset = input_.min_sum_offset;
            lanes.normalization_q15 = input_.fixed_point.normalization_q15;
            lanes.clamp = input_.min_sum_clamp;
            lanes.initial = Initial;
            edge_row_i16(lanes, edge_tier_);
            return true;
        } else {
            (void)row;
            return false;
        }
    }

    template <bool Initial>
    void run_row(int row) const {
        RowAccumulator accumulator = begin_row(row);
        for (int edge = accumulator.start;
             edge < accumulator.end;
             ++edge) {
            scan_edge<Initial>(accumulator, edge);
        }
        fold_syndrome(accumulator, row);
        for (int edge = accumulator.start;
             edge < accumulator.end;
             ++edge) {
            emit_edge<Initial>(accumulator, edge);
        }
    }

    // The two rows of a plan step are adjacent in the member's order
    // and share no bit, so neither one's reads can observe the
    // other's writes and each row's own edge order is unchanged. The
    // interleave exists to give the machine two independent
    // min1/min2/parity dependency chains.
    template <bool Initial>
    void run_row_pair(int first, int second) const {
        RowAccumulator left = begin_row(first);
        RowAccumulator right = begin_row(second);
        const int left_degree = left.end - left.start;
        const int right_degree = right.end - right.start;
        // Interleave the common prefix with no per-step predicate,
        // then drain the shorter row's remainder: testing
        // `step < degree` inside the innermost loop puts a branch
        // on the very dependency path the interleave exists to
        // fill.
        const int common = std::min(left_degree, right_degree);
        for (int step = 0; step < common; ++step) {
            scan_edge<Initial>(left, left.start + step);
            scan_edge<Initial>(right, right.start + step);
        }
        for (int step = common; step < left_degree; ++step) {
            scan_edge<Initial>(left, left.start + step);
        }
        for (int step = common; step < right_degree; ++step) {
            scan_edge<Initial>(right, right.start + step);
        }
        fold_syndrome(left, first);
        fold_syndrome(right, second);
        for (int step = 0; step < common; ++step) {
            emit_edge<Initial>(left, left.start + step);
            emit_edge<Initial>(right, right.start + step);
        }
        for (int step = common; step < left_degree; ++step) {
            emit_edge<Initial>(left, left.start + step);
        }
        for (int step = common; step < right_degree; ++step) {
            emit_edge<Initial>(right, right.start + step);
        }
    }

    const HorizontalBatchInput<Scalar>& input_;
    const uint8_t* syndrome_;
    MemberSchedule schedule_;
    bool default_transform_;
    Scalar* posterior_;
    Scalar* c2b_;
    std::int16_t* edge_row_cache_;
    runtime::CpuSimdBackend edge_tier_;
};

// One horizontal member pass over one shot, member-major: seed, then iterate to
// this member's own convergence or to the running per-shot cutoff, whichever
// comes first. Written once and called by both scalar references, so the
// all-horizontal oracle and the any-axis oracle cannot drift apart on the axis
// they share.
template <typename Scalar>
ScalarMemberResult scalar_horizontal_member_pass(
    const HorizontalBatchInput<Scalar>& input,
    const uint8_t* syndrome,
    const MemberSchedule& schedule,
    bool default_transform,
    const ScalarShotState& state,
    std::vector<Scalar>& posterior,
    std::vector<Scalar>& c2b,
    std::int32_t* secs = nullptr,
    int secs_fraction = -1,
    Scalar* history = nullptr) {
    const ScalarHorizontalMember<Scalar> member(
        input, syndrome, schedule, default_transform, posterior.data(),
        c2b.data());
    member.seed();

    bool converged = false;
    int iterations = 0;
    for (int iteration = 0;
         iteration < state.cutoff_round;
         ++iteration) {
        const bool satisfied = member.run_round(iteration == 0);
        iterations = iteration + 1;
        if (satisfied) {
            converged = true;
            break;
        }
        // The SECS hook (HorizontalBatchOutput::secs_sums), this shot's row.
        if (secs && iterations == ensemble_detail::secs_round(input.max_iterations)) {
            ensemble_detail::secs_add_deficits(secs, posterior.data(), input.channel_llrs, posterior.size(), 1,
                                               secs_fraction);
        }
        // The round-minimum plane (HorizontalBatchOutput::history_rows).
        if (history != nullptr) {
            detail::fold_history_row(history, posterior.data(), posterior.size(),
                                     iterations == 1);
        }
    }

    return ScalarMemberResult{iterations, converged};
}

// One vertical member pass over one shot, on BpDecoder<float>'s
// serial-vertical bitwise min-sum schedule:
// begin_serial_vertical_bitwise_min_sum_shot() followed by
// run_serial_vertical_bitwise_min_sum_round(), with the same complete-round
// convergence checkpoint the horizontal pass uses.
//
// It keeps a summary of every row in place of BpDecoder's backward sweep; both
// give the same messages. The helpers it folds through
// (build_row_summary_min3, refresh_row_summary_minima_min3,
// update_row_summary_min3, message_from_summary, row_cache_abs, negative_sign)
// are the shared bp_row_cache.hpp code. The parking iteration has a chain of
// two guards:
//   guard 1, forward:  `posterior == incoming ? incoming : posterior`, parked
//                      in a temporary indexed by CSC position so every
//                      incident edge retains its stable position;
//   guard 2, backward: `parked + suffix == parked ? parked : parked + suffix`,
//                      whose baseline is the parked value and not the array's
//                      own content.
template <typename Scalar>
ScalarMemberResult scalar_vertical_member_pass(
    const AnyAxisBatchInput<Scalar>& input,
    const uint8_t* syndrome,
    const MemberSchedule& schedule,
    const ScalarShotState& state,
    std::vector<Scalar>& posterior,
    std::vector<Scalar>& b2c,
    std::vector<bp::RowSummary<Scalar>>& summaries,
    std::vector<Scalar>& parked,
    std::vector<Scalar>& column_message) {
    const HorizontalBatchInput<Scalar>& graph = input.horizontal;
    // The message bound a row-summary magnitude clips at (bp_numerics.hpp).
    const Scalar bound = bp::message_bound<Scalar>(graph.check_count);

    // Every bit-to-check message starts at its bit's channel prior.
    for (int edge = 0; edge < graph.edge_count; ++edge) {
        b2c[static_cast<size_t>(edge)] =
            graph.channel_llrs[static_cast<size_t>(
                graph.csr_ind[static_cast<size_t>(edge)])];
    }
    if (graph.bit_count != 0) {
        std::copy_n(graph.channel_llrs, graph.bit_count, posterior.begin());
    }
    // Every row's summary from the current
    // messages, with the row's syndrome bit seeding the sign parity. Edge ids
    // are shifted to global CSR ids so update/lookup compare against k.
    for (int row = 0; row < graph.check_count; ++row) {
        const int start = graph.csr_ptr[static_cast<size_t>(row)];
        const int degree =
            graph.csr_ptr[static_cast<size_t>(row + 1)] - start;
        bp::RowSummary<Scalar> summary = bp::build_row_summary_min3<Scalar>(
            b2c.data() + start, nullptr, degree,
            syndrome[static_cast<size_t>(row)] != 0U);
        if (summary.min1_edge >= 0) {
            summary.min1_edge += start;
        }
        if (summary.min2_edge >= 0) {
            summary.min2_edge += start;
        }
        if (summary.min3_edge >= 0) {
            summary.min3_edge += start;
        }
        summaries[static_cast<size_t>(row)] = summary;
    }

    bool converged = false;
    int iterations = 0;
    for (int iteration = 0; iteration < state.cutoff_round; ++iteration) {
        for (int position = 0; position < schedule.unit_count; ++position) {
            const int column =
                schedule.order[static_cast<size_t>(position)];
            const int start = input.csc_ptr[static_cast<size_t>(column)];
            const int end = input.csc_ptr[static_cast<size_t>(column + 1)];
            Scalar running =
                graph.channel_llrs[static_cast<size_t>(column)];
            for (int index = start; index < end; ++index) {
                const int row = input.csc_ind[static_cast<size_t>(index)];
                const int edge = input.csc_edge[static_cast<size_t>(index)];
                const Scalar incoming = b2c[static_cast<size_t>(edge)];
                const Scalar message = bp::message_from_summary<Scalar>(
                    summaries[static_cast<size_t>(row)], edge, incoming,
                    graph.min_sum_offset, graph.min_sum_normalization,
                    graph.min_sum_clamp, bound);
                column_message[static_cast<size_t>(index - start)] = message;
                parked[static_cast<size_t>(index - start)] =
                    (running == incoming) ? incoming : running;
                running += message;
            }
            posterior[static_cast<size_t>(column)] = running;
            Scalar suffix = Scalar{0};
            for (int index = end - 1; index >= start; --index) {
                const int row = input.csc_ind[static_cast<size_t>(index)];
                const int edge = input.csc_edge[static_cast<size_t>(index)];
                const Scalar guard_value =
                    parked[static_cast<size_t>(index - start)];
                const Scalar new_value = guard_value + suffix;
                // One edge of the row's summary.
                const Scalar stored_value =
                    (new_value == guard_value) ? guard_value : new_value;
                const Scalar old_value = b2c[static_cast<size_t>(edge)];
                bp::RowSummary<Scalar>& summary =
                    summaries[static_cast<size_t>(row)];
                const int row_start =
                    graph.csr_ptr[static_cast<size_t>(row)];
                const int row_degree =
                    graph.csr_ptr[static_cast<size_t>(row + 1)] - row_start;
                if (stored_value == old_value) {
                    // Numerically unchanged. A different bit pattern (only
                    // +/-0.0 can compare equal while differing) means the
                    // reference kernel moves the stored bits and refolds the
                    // magnitudes. The sign parity is provably unchanged (both
                    // zeros are `<= 0`), so only the minima are rescanned.
                    if (std::signbit(stored_value) !=
                        std::signbit(old_value)) {
                        b2c[static_cast<size_t>(edge)] = stored_value;
                        bp::refresh_row_summary_minima_min3<Scalar>(
                            summary, b2c.data() + row_start, row_degree,
                            row_start);
                    }
                } else {
                    b2c[static_cast<size_t>(edge)] = stored_value;
                    if (bp::update_row_summary_min3<Scalar>(
                            summary, edge, old_value, stored_value)) {
                        bp::refresh_row_summary_minima_min3<Scalar>(
                            summary, b2c.data() + row_start, row_degree,
                            row_start);
                    }
                }
                suffix += column_message[static_cast<size_t>(index - start)];
            }
        }

        iterations = iteration + 1;
        if (syndrome_satisfied(graph, syndrome, posterior.data())) {
            converged = true;
            break;
        }
    }
    return ScalarMemberResult{iterations, converged};
}

}  // namespace

template <typename Scalar>
HorizontalBatchReport run_horizontal_batch_scalar(
    const HorizontalBatchInput<Scalar>& source_input,
    HorizontalBatchOutput<Scalar>& output) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
    if (input.span_finaliser != nullptr) {
        // The reference has no worker partition to hand a span
        // to, and silently leaving a caller's shots unfinalised would
        // be a wrong answer. No production route can reach
        // this: the ensemble installs a finaliser only on the two force
        // entries, which refuse a scalar selection.
        LDPC_THROW(
            "the scalar serial-ensemble reference does not finalise spans");
    }
    if (std::is_floating_point_v<Scalar> &&
        (output.secs_sums != nullptr || output.secs_posteriors != nullptr)) {
        // The floating reference is raw-ABI only and takes no SECS terms (the
        // int16 oracle does): a row without its members' terms is refused.
        LDPC_THROW("the scalar serial-ensemble reference takes no SECS terms");
    }
    if (output.history_rows != nullptr &&
        (std::is_floating_point_v<Scalar> || input.shot_count != 1)) {
        // Planes are the int16 oracle's, at batch one, as its SECS terms are.
        LDPC_THROW(
            "the scalar serial-ensemble reference keeps round-minimum planes "
            "for one int16 shot only");
    }
    output.resize(input.shot_count, input.member_count, input.bit_count);

    HorizontalBatchReport report;
    report.selected_backend = HorizontalBackendKind::Scalar;
    report.selected_vector_width = 1;
    // Partition-dependent: the scalar oracle is round-major over one shot at a
    // time and partitions by nothing, so it reports one worker. Always
    // populated, like every backend, because the parity suite reads it
    // unconditionally.
    report.effective_workers = 1;

    std::vector<Scalar> posterior(
        static_cast<size_t>(input.bit_count));
    std::vector<Scalar> c2b(static_cast<size_t>(input.edge_count));
    ScalarShotState shot_state;

    const bool default_transform = horizontal_default_transform(input);

    for (size_t shot = 0; shot < input.shot_count; ++shot) {
        const uint8_t* syndrome =
            input.check_count == 0
                ? nullptr
                : input.syndromes + shot * input.syndrome_stride;
        const bool zero = shot_uses_zero_shortcut(input, shot);
        if (input.collect_statistics) {
            if (zero) {
                ++report.zero_syndrome_fastpath_shots;
            } else {
                ++report.scalar_fallback_shots;
            }
        }

        shot_state.begin_shot(input.correction_limit,
                              input.max_iterations);
        // Member processing order. `member_slot` walks positions;
        // `member` is always the member's true id, so every output index,
        // every member_orders row and every published counter is keyed by the
        // member itself and the visit order is invisible at the boundary.
        // nullptr is the identity order, compiled to the same loop.
        for (int member_slot = 0; member_slot < input.member_count;
             ++member_slot) {
            const int member =
                input.member_processing_order == nullptr
                    ? member_slot
                    : input.member_processing_order[
                          static_cast<size_t>(member_slot)];
            const size_t state =
                output.state_index(shot, member, input.member_count);
            const size_t bit_base =
                output.bit_index(shot, member, input.member_count,
                                 input.bit_count);

            if (zero) {
                // Zero-shot rule: a zero shot's M x N posterior rows are
                // not materialised. See HorizontalBatchOutputF32: the
                // finaliser answers zero shots algebraically and provably
                // never reads them, and the reference backend has to leave
                // exactly what the SIMD backends leave or raw parity would
                // compare an artefact of the reference against nothing.
                // With no posterior to publish, seeding the working buffers
                // is dead too; the next nonzero shot re-seeds both.
                output.iterations[state] = 0;
                output.converged[state] = 1;
                continue;
            }

            const MemberSchedule schedule =
                member_schedule(input, member);
            const ScalarMemberResult result =
                scalar_horizontal_member_pass<Scalar>(
                    input, syndrome, schedule, default_transform, shot_state,
                    posterior, c2b,
                    output.secs_sums ? output.secs_sums + shot * posterior.size() : nullptr,
                    output.secs_fraction,
                    output.history_rows != nullptr && member < 2
                        ? output.history_rows + static_cast<size_t>(member) * posterior.size()
                        : nullptr);
            const int iterations = result.iterations;
            const bool converged = result.converged;
            if (converged) {
                shot_state.admit(iterations, input.correction_limit);
            }
            std::copy(posterior.begin(), posterior.end(),
                      output.posterior_llrs.begin() +
                          static_cast<std::ptrdiff_t>(bit_base));
            output.iterations[state] = iterations;
            output.converged[state] = converged ? 1U : 0U;
        }
    }
    return report;
}


template <typename Scalar>
HorizontalBatchReport run_any_axis_batch_scalar(
    const AnyAxisBatchInput<Scalar>& source_input,
    HorizontalBatchOutput<Scalar>& output) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
    const HorizontalBatchInput<Scalar>& graph = input.horizontal;
    if (output.secs_sums != nullptr || output.secs_posteriors != nullptr)
        LDPC_THROW("the scalar serial-ensemble reference takes no SECS terms");
    output.resize(graph.shot_count, graph.member_count, graph.bit_count);

    HorizontalBatchReport report;
    report.selected_backend = HorizontalBackendKind::Scalar;
    report.selected_vector_width = 1;
    report.effective_workers = 1;

    std::vector<Scalar> posterior(static_cast<size_t>(graph.bit_count));
    std::vector<Scalar> messages(static_cast<size_t>(graph.edge_count));
    // The vertical pass keeps a live per-row summary and two per-column
    // temporaries; the horizontal pass keeps only its dense c2b array. Both
    // are sized once here, outside the shot loop, and both are fully
    // reinitialised at the start of every member pass.
    std::vector<bp::RowSummary<Scalar>> summaries(
        static_cast<size_t>(graph.check_count));
    std::vector<Scalar> parked(
        static_cast<size_t>(std::max(input.max_column_degree, 0)));
    std::vector<Scalar> column_message(
        static_cast<size_t>(std::max(input.max_column_degree, 0)));
    ScalarShotState shot_state;

    const bool default_transform =
        graph.min_sum_offset == Scalar{0} &&
        graph.min_sum_normalization == Scalar{1} &&
        graph.min_sum_clamp == Scalar{0};

    for (size_t shot = 0; shot < graph.shot_count; ++shot) {
        const uint8_t* syndrome =
            graph.check_count == 0
                ? nullptr
                : graph.syndromes + shot * graph.syndrome_stride;
        const bool zero = shot_uses_zero_shortcut(graph, shot);
        if (graph.collect_statistics) {
            if (zero) {
                ++report.zero_syndrome_fastpath_shots;
            } else {
                ++report.scalar_fallback_shots;
            }
        }

        shot_state.begin_shot(graph.correction_limit, graph.max_iterations);
        for (int member_slot = 0; member_slot < graph.member_count;
             ++member_slot) {
            const int member =
                graph.member_processing_order == nullptr
                    ? member_slot
                    : graph.member_processing_order[
                          static_cast<size_t>(member_slot)];
            const size_t state_index =
                output.state_index(shot, member, graph.member_count);
            const size_t bit_base = output.bit_index(
                shot, member, graph.member_count, graph.bit_count);

            if (zero) {
                // The same zero-shot rule the all-horizontal reference
                // follows: iterations 0, converged 1, posterior rows left
                // unspecified because the finaliser answers algebraically and
                // provably never reads them.
                output.iterations[state_index] = 0;
                output.converged[state_index] = 1;
                continue;
            }

            const MemberSchedule schedule =
                any_axis_member_schedule(input, member);
            const ScalarMemberResult result =
                any_axis_member_axis(input, member) ==
                        BatchMemberAxis::VerticalBits
                    ? scalar_vertical_member_pass(
                          input, syndrome, schedule, shot_state, posterior,
                          messages, summaries, parked, column_message)
                    : scalar_horizontal_member_pass<Scalar>(
                          graph, syndrome, schedule, default_transform,
                          shot_state, posterior, messages);
            if (result.converged) {
                shot_state.admit(result.iterations, graph.correction_limit);
            }

            std::copy(posterior.begin(), posterior.end(),
                      output.posterior_llrs.begin() +
                          static_cast<std::ptrdiff_t>(bit_base));
            output.iterations[state_index] = result.iterations;
            output.converged[state_index] = result.converged ? 1U : 0U;
        }
    }
    return report;
}

template HorizontalBatchReport run_any_axis_batch_scalar<float>(
    const AnyAxisBatchInputF32&, HorizontalBatchOutputF32&);
template HorizontalBatchReport run_any_axis_batch_scalar<double>(
    const AnyAxisBatchInputF64&, HorizontalBatchOutputF64&);

template HorizontalBatchReport run_horizontal_batch_scalar<float>(
    const HorizontalBatchInputF32&, HorizontalBatchOutputF32&);
template HorizontalBatchReport run_horizontal_batch_scalar<double>(
    const HorizontalBatchInputF64&, HorizontalBatchOutputF64&);
template HorizontalBatchReport run_horizontal_batch_scalar<std::int16_t>(
    const HorizontalBatchInputI16&, HorizontalBatchOutputI16&);

// The member-parallel int16 scalar team: see serial_ensemble_backend.hpp for
// the contract. The per-member arithmetic is ScalarHorizontalMember above, one
// definition shared with the oracle; everything here is schedule.
HorizontalBatchReport run_horizontal_batch_scalar_member_parallel_i16(
    const HorizontalBatchInputI16& source_input,
    HorizontalBatchOutputI16& output,
    HorizontalScalarMemberScratchI16& scratch) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
    if (input.shot_count != 1) {
        LDPC_THROW("the int16 scalar member team requires exactly one shot");
    }
    if (input.span_finaliser != nullptr) {
        // Same reason the oracle refuses one: there is no shot partition to
        // hand a span back to, and leaving a caller's shot
        // unfinalised is a wrong answer.
        LDPC_THROW("the int16 scalar member team does not finalise spans");
    }
    if (input.member_count <= 0) {
        LDPC_THROW("the int16 scalar member team requires a member set");
    }
    output.resize(1, input.member_count, input.bit_count);

    const int member_count = input.member_count;
#ifdef _OPENMP
    // Zero means one worker, exactly as it does on every sibling ABI.
    const int worker_count =
        std::min(input.thread_count <= 0 ? 1 : input.thread_count,
                 member_count);
#else
    // A build with no OpenMP has no team to give: one worker runs every
    // member on the member pace, which does not race at that width, and the
    // report says so.
    const int worker_count = 1;
#endif

    HorizontalBatchReport report;
    report.selected_backend = HorizontalBackendKind::Scalar;
    report.selected_vector_width = 1;
    // The resolved request, which is the answer for a shot that enters no
    // region at all (the zero syndrome below). Every shot that runs a round
    // overwrites it with the width the runtime actually granted, read from
    // inside the region: see granted_workers.
    report.effective_workers = worker_count;

    const uint8_t* const syndrome =
        input.check_count == 0 ? nullptr : input.syndromes;
    const bool zero = shot_uses_zero_shortcut(input, 0);
    if (input.collect_statistics) {
        if (zero) {
            ++report.zero_syndrome_fastpath_shots;
        } else {
            ++report.scalar_fallback_shots;
        }
    }

    if (zero) {
        // The oracle's zero-shot rule: iterations 0, converged 1,
        // posterior rows not materialised (the finaliser answers a zero shot
        // algebraically and provably never reads them).
        for (int member = 0; member < member_count; ++member) {
            output.iterations[
                output.state_index(0, member, member_count)] = 0;
            output.converged[
                output.state_index(0, member, member_count)] = 1U;
        }
        return report;
    }

    scratch.prepare(member_count, input.bit_count, input.edge_count,
                    worker_count);
    std::uint8_t* const member_converged = scratch.member_converged.data();
    int* const member_rounds = scratch.member_rounds.data();
    std::fill_n(member_converged, static_cast<size_t>(member_count),
                std::uint8_t{0});
    std::fill_n(member_rounds, static_cast<size_t>(member_count), 0);
    // Every slot: a wider earlier call that parked
    // an exception would otherwise leave that object alive and unreachable by
    // the rethrow loop below.
    for (auto& parked : scratch.worker_exceptions) {
        parked = nullptr;
    }

    const bool default_transform = horizontal_default_transform(input);
    const size_t bits = static_cast<size_t>(input.bit_count);
    const size_t edges = static_cast<size_t>(input.edge_count);
    const int max_iterations = input.max_iterations;
    // The member pace (ldpc::detail::MemberPace, no team barrier): a member
    // starts round i once every running member has finished round i - 1 and
    // stops once K members have proved by round i, so every member runs the
    // rounds of a complete-round team; under kScheduleArrival on a team of two
    // or more the members race and the first K proofs are the candidates.
    const bool arrival =
        (input.schedule_flags & kScheduleArrival) != 0U && worker_count > 1;
    ldpc::detail::MemberPace<ensemble_detail::MemberMask128::kCapacity> pace(
        member_count, input.correction_limit, arrival);

    // One member's view of the scratch, built the same way by the seed pass
    // and by every round so the two cannot describe different arrays. A
    // member's slab is `bits + 1` values (see the scratch).
    const size_t slab = bits + 1U;
    // The edge-row object's per-worker row caches: the widest row rounded
    // up to whole registers, plus 128 bytes so two workers' caches never
    // share a cache line.
    std::int16_t* edge_caches = nullptr;
    size_t edge_cache_stride = 0;
    const runtime::CpuSimdBackend edge_tier = edge_row_i16_tier(scratch.edge_lanes);
    if (edge_tier != runtime::CpuSimdBackend::Scalar) {
        int widest = 0;
        for (int row = 0; row < input.check_count; ++row) {
            widest = std::max(widest, input.csr_ptr[static_cast<size_t>(row) + 1U] -
                                          input.csr_ptr[static_cast<size_t>(row)]);
        }
        const int lanes = edge_row_i16_width(edge_tier);
        edge_cache_stride = static_cast<size_t>(
            (widest + lanes - 1) / lanes * lanes + 64);
        const size_t need = edge_cache_stride * static_cast<size_t>(worker_count);
        if (scratch.edge_row_cache.size() < need) scratch.edge_row_cache.resize(need);
        edge_caches = scratch.edge_row_cache.data();
        if (widest >= kEdgeRowI16Width) {
            report.selected_backend =
                edge_tier == runtime::CpuSimdBackend::Avx512 ? HorizontalBackendKind::Avx512
                : edge_tier == runtime::CpuSimdBackend::Avx2 ? HorizontalBackendKind::Avx2
                                                             : HorizontalBackendKind::Neon;
            report.selected_vector_width = edge_row_i16_width(edge_tier);
        }
    }
    const auto member_view = [&](int member, size_t worker) {
        const size_t id = static_cast<size_t>(member);
        return ScalarHorizontalMember<std::int16_t>(
            input, syndrome, member_schedule(input, member),
            default_transform, scratch.posterior.data() + id * slab,
            scratch.c2b.data() + id * edges,
            report.selected_backend == HorizontalBackendKind::Scalar
                ? nullptr
                : edge_caches + worker * edge_cache_stride,
            edge_tier);
    };
    // A member round can throw (a corrupt graph cache), and an exception
    // escaping an OpenMP structured block terminates the process, so each
    // worker parks its own and keeps reaching every collective construct.
    const auto seed_member = [&](size_t worker, int member) {
        try {
            member_view(member, worker).seed();
        } catch (...) {
            scratch.worker_exceptions[worker] = std::current_exception();
            pace.failed.store(true, std::memory_order_release);
        }
    };
    // One member's round `round` (one-based); whether it proved the member.
    const auto run_member_iteration = [&](size_t worker, int member, int round) {
        const size_t id = static_cast<size_t>(member);
        if (scratch.worker_exceptions[worker]) {
            return false;
        }
        bool proved = false;
        try {
            const bool satisfied =
                member_view(member, worker).run_round(round == 1);
            member_rounds[id] = round;
            if (satisfied) {
                member_converged[id] = 1U;
                proved = true;
            } else {
                if (output.secs_posteriors &&
                    round == ensemble_detail::secs_round(max_iterations)) {
                    ensemble_detail::secs_snapshot(
                        output.secs_posteriors + id * bits, scratch.posterior.data() + id * slab,
                        bits);
                }
                // The member's own worker: no other writer touches its plane.
                if (output.history_rows != nullptr && id < 2) {
                    detail::fold_history_row(output.history_rows + id * bits,
                                             scratch.posterior.data() + id * slab,
                                             bits, round == 1);
                }
            }
        } catch (...) {
            scratch.worker_exceptions[worker] = std::current_exception();
            pace.failed.store(true, std::memory_order_release);
        }
        return proved;
    };

    // The width the runtime granted. `num_threads` is a request: with
    // OMP_DYNAMIC on, or under an OMP_THREAD_LIMIT the request
    // exceeds, libgomp staffs the region more narrowly. The schedule is
    // correct either way (each worker takes its slice of the members by
    // the width that arrives, and every per-worker slot the runtime did not
    // staff keeps its identity value), but a report that published the
    // request would overstate the partition on exactly the runs where a reader
    // needs the truth. Written by worker zero and read after the join, which
    // is the region's own synchronisation point.
    int granted_workers = worker_count;
    // Each worker seeds and advances its own contiguous slice of members.
    const auto team_body = [&](int id, const ensemble_detail::TeamSync& team) {
        const auto worker = static_cast<size_t>(id);
        if (worker == 0) granted_workers = team.width;
        pace.join(team.width);
        std::array<int, ensemble_detail::MemberMask128::kCapacity> mine;
        int owned = 0;
        const auto [first, last] = team.slice(member_count, id);
        for (int member = first; member < last; ++member) {
            mine[static_cast<size_t>(owned++)] = member;
            seed_member(worker, member);
        }
        pace.run_members(mine.data(), owned, max_iterations,
                         [&](int member, int iteration) {
                             return run_member_iteration(worker, member, iteration + 1);
                         });

        // Each member's row goes to the dense block on the worker that ran it
        // (disjoint rows), so the copy is not a serial tail after the join.
        for (int k = 0; k < owned; ++k) {
            const int member = mine[static_cast<size_t>(k)];
            std::copy_n(scratch.posterior.data() + static_cast<size_t>(member) * slab, bits,
                        output.posterior_llrs.begin() +
                            static_cast<std::ptrdiff_t>(output.bit_index(
                                0, member, member_count, input.bit_count)));
        }
    };
    ensemble_detail::run_member_team(worker_count, worker_count, team_body);

    // The partition record is the partition that ran, published before the
    // rethrow so a shot that threw still says how wide the team was.
    report.effective_workers = granted_workers;

    for (int index = 0; index < worker_count; ++index) {
        if (scratch.worker_exceptions[static_cast<size_t>(index)]) {
            std::rethrow_exception(
                scratch.worker_exceptions[static_cast<size_t>(index)]);
        }
    }

    // The race's candidates, for the owner's finaliser.
    report.arrival_raced = pace.racing();
    for (int member = 0; report.arrival_raced && member < member_count;
         ++member) {
        if (pace.admitted[static_cast<size_t>(member)] != 0U) {
            report.arrival_admitted.set(static_cast<size_t>(member));
        }
    }

    // The member records and counters are serial and in member order, so they
    // are the same for every team size.
    for (int member = 0; member < member_count; ++member) {
        const size_t id = static_cast<size_t>(member);
        const size_t state = output.state_index(0, member, member_count);
        output.iterations[state] = member_rounds[id];
        output.converged[state] = member_converged[id];
        if (input.collect_statistics) {
            report.active_lane_iterations +=
                static_cast<std::uint64_t>(member_rounds[id]);
        }
    }
    return report;
}

// The parked-failure record's default constructor: declared in
// serial_ensemble_backend_internal.hpp, defined here so the wide zero-fill it
// compiles to belongs to a translation unit with no ISA flags.
AsyncCohortStreamRecord::AsyncCohortStreamRecord() = default;

}  // namespace detail
}  // namespace ldpc::ensemble_simd

// The one out-of-line copy of the parked-failure table's members, compiled with
// no ISA flags. Declared in serial_ensemble_backend_internal.hpp; this TU is
// the baseline home the cross-shot objects call into.
template class std::vector<
    ldpc::ensemble_simd::detail::AsyncCohortStreamRecord>;
