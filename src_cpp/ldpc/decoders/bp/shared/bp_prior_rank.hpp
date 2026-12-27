// bp_prior_rank.hpp
//
// Rounds the priors to integer codes without losing their order between
// identical columns. CPU and CUDA decoders with integer messages use it at
// configuration, always; the float precisions never do. The names are in
// namespace ensemble_simd.
//
// The problem: two columns with the same checks and slightly different priors
// can round to one code. The schedule then cannot tell the two bits apart.
// Their messages stay equal until a row cancels a pair of them to an exact
// zero, where the strict `posterior <= 0` rule sets a wrong bit, and on a
// degenerate graph one such event can cost the shot its convergence. Min-sum
// only copies, adds and subtracts codes, so no later step can restore the lost
// difference.
//
// The rule, for each group of identical columns:
//
// - Equal priors get equal codes, and unequal priors distinct codes in the same
//   order: the nearest such sequence in weighted squared error. A group whose
//   rounded codes are already distinct keeps them.
// - An exact zero prior keeps code zero, so that an auxiliary variable gains no
//   evidence. The other ranks of its group fit on their own side of it, and a
//   range that is too small for them is refused.
// - A nonzero prior never gets code zero or the opposite sign.
//
// Nothing else moves. Columns that differ in their checks keep their rounded
// codes, columns without a check are left out, and the float priors that the
// aggregation, the arbitration and the repair read stay as they are.

#ifndef LDPC_DECODERS_BP_SHARED_BP_PRIOR_RANK_HPP
#define LDPC_DECODERS_BP_SHARED_BP_PRIOR_RANK_HPP

#include "bp_fixed_point.hpp"
#include "../../../core/error.hpp"

#include <cassert>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

namespace ldpc::ensemble_simd {

// What one configuration's rank split did, for the statistics-gated counters.
// Pure observation: no decode reads any of it.
//
// The names used below:
//
// - column: the set of checks of one bit, in ascending row order; the canonical
//   PCM holds at most one edge for a (row, bit) pair.
// - group: a maximal set of bits whose columns are equal.
// - code: the stored integer, round(llr * 2^f).
// - x_j: the j-th distinct prior of the group in code units, llr * 2^f.
// - w_j: how many bits of the group carry that prior.
// - PAVA: pool-adjacent-violators, the O(k) weighted isotonic regression that
//   fits the codes.
// - rank split: unequal priors get unequal codes, in order.
// - adjusted: a bit whose final code differs from its nearest code.
struct PriorRankReport {
    // Groups of two or more identical columns that carry more than one
    // distinct float prior: the population the split can act on at all.
    uint64_t ranked_groups = 0;
    // Adjacent distinct-prior pairs inside those groups whose nearest codes
    // failed to separate them (equal, or out of order). The mechanism's own
    // observable.
    uint64_t rank_collisions = 0;
    // Groups whose codes actually moved, and bits whose final code differs
    // from its nearest code.
    uint64_t adjusted_groups = 0;
    uint64_t adjusted_bits = 0;
    // The largest distinct-prior count in any group of two or more identical
    // columns of positive degree (0 without one): the quantisation report's
    // structure input, read here so the report does not group twice.
    uint64_t max_group_distinct = 0;
};

namespace detail {

// Weighted L2 isotonic regression by pool-adjacent-violators, in place:
// `values` becomes the non-decreasing sequence minimising
// sum_j w_j (y_j - values_j)^2. O(k) amortised, one pass with a block stack.
inline void prior_rank_pava(std::span<double> values,
                            std::span<const double> weights,
                            std::vector<double>& block_value,
                            std::vector<double>& block_weight,
                            std::vector<size_t>& block_size) {
    block_value.clear();
    block_weight.clear();
    block_size.clear();
    for (size_t index = 0; index < values.size(); ++index) {
        double value = values[index];
        double weight = weights[index];
        size_t size = 1;
        // Merge backwards while the new block violates the order. The merged
        // block's value is the weighted mean, which is the L2 optimum for a
        // set of points forced equal.
        while (!block_value.empty() && block_value.back() >= value) {
            const double merged_weight = block_weight.back() + weight;
            value = (block_value.back() * block_weight.back() +
                     value * weight) /
                    merged_weight;
            weight = merged_weight;
            size += block_size.back();
            block_value.pop_back();
            block_weight.pop_back();
            block_size.pop_back();
        }
        block_value.push_back(value);
        block_weight.push_back(weight);
        block_size.push_back(size);
    }
    size_t cursor = 0;
    for (size_t block = 0; block < block_value.size(); ++block) {
        for (size_t step = 0; step < block_size[block]; ++step) {
            values[cursor++] = block_value[block];
        }
    }
}

// The group's target in the code scale, saturated exactly where the nearest-
// value quantiser saturates so a clipped prior cannot pull the isotonic fit
// outside the format. `mag_max` is the format's symmetric ceiling: 32767 for
// the ensemble's int16 message store, the lane's own bound for a
// BpSimdDecoder<T> (127 at int8 unless `quant_mag_bits` narrows it).
inline double prior_rank_target(double llr, int frac_bits,
                                double mag_max) noexcept {
    assert(!std::isnan(llr));  // the channel boundary refuses NaN
    if (!std::isfinite(llr)) {
        return llr > 0.0 ? mag_max : -mag_max;
    }
    const double scaled = std::ldexp(llr, frac_bits);
    if (scaled > mag_max) {
        return mag_max;
    }
    if (scaled < -mag_max) {
        return -mag_max;
    }
    return scaled;
}

// Nearest-value quantisation for an arbitrary code type and ceiling. At
// Code == int16_t with mag_max == kFixedPointMagnitudeMax this is
// fixed_point_quantize() value for value (both round-half-to-even through
// std::nearbyint, both saturate symmetrically) above half a step in magnitude.
// A nonzero prior of at most half a step takes code 1 or -1 with
// its own sign: code 0 is the strict `<= 0` rule's flipped bit, and only an
// exact zero prior keeps it.
template <typename Code>
inline Code prior_rank_nearest(double llr, int frac_bits,
                               Code mag_max) noexcept {
    assert(!std::isnan(llr));  // the channel boundary refuses NaN
    const double hi = static_cast<double>(mag_max);
    if (!std::isfinite(llr)) {
        return llr > 0.0 ? mag_max : static_cast<Code>(-mag_max);
    }
    const double scaled = std::nearbyint(std::ldexp(llr, frac_bits));
    if (scaled >= hi) return mag_max;
    if (scaled <= -hi) return static_cast<Code>(-mag_max);
    if (scaled == 0.0 && llr != 0.0) return llr > 0.0 ? Code{1} : Code{-1};
    return static_cast<Code>(scaled);
}

// The identical-column groups of a canonical CSR matrix: one ascending row
// list per bit, the bits sorted by (degree, row list, bit id), and the
// boundaries of the maximal runs of equal columns in that order. Group g is
// order[group_start[g], group_start[g + 1]). The rank-preserving quantiser
// below and the quantisation report (quantization_report.hpp) both read it,
// so the two can never disagree about what a group is.
struct IdenticalColumnGroups {
    std::vector<int> column_start;  // bit_count + 1 offsets into column_rows
    std::vector<int> column_rows;
    std::vector<int> order;
    std::vector<size_t> group_start;  // group count + 1 boundaries

    int degree(int bit) const noexcept {
        return column_start[static_cast<size_t>(bit) + 1U] -
               column_start[static_cast<size_t>(bit)];
    }
};

inline IdenticalColumnGroups identical_column_groups(
    int check_count,
    int bit_count,
    const std::vector<int>& csr_ptr,
    const std::vector<int>& csr_ind) {
    IdenticalColumnGroups groups;
    // ---- the column store: one ascending row list per bit -----------------
    //
    // Counting sort over the canonical CSR edges. Rows are visited in
    // ascending order, so each column's list comes out ascending with no sort
    // at all. PCM validation guarantees that a row names each bit at most
    // once.
    std::vector<int>& column_start = groups.column_start;
    column_start.assign(static_cast<size_t>(bit_count) + 1U, 0);
    for (int edge = 0; edge < static_cast<int>(csr_ind.size()); ++edge) {
        ++column_start[static_cast<size_t>(csr_ind[static_cast<size_t>(edge)]) +
                       1U];
    }
    for (int bit = 0; bit < bit_count; ++bit) {
        column_start[static_cast<size_t>(bit) + 1U] +=
            column_start[static_cast<size_t>(bit)];
    }
    std::vector<int>& column_rows = groups.column_rows;
    column_rows.assign(csr_ind.size(), 0);
    {
        std::vector<int> cursor(column_start.begin(), column_start.end() - 1);
        for (int row = 0; row < check_count; ++row) {
            const int start = csr_ptr[static_cast<size_t>(row)];
            const int end = csr_ptr[static_cast<size_t>(row) + 1U];
            for (int edge = start; edge < end; ++edge) {
                const int bit = csr_ind[static_cast<size_t>(edge)];
                column_rows[static_cast<size_t>(
                    cursor[static_cast<size_t>(bit)]++)] = row;
            }
        }
    }

    // ---- group the identical columns --------------------------------------
    const auto degree = [&](int bit) { return groups.degree(bit); };
    const auto column_less = [&](int lhs, int rhs) {
        const int lhs_degree = degree(lhs);
        const int rhs_degree = degree(rhs);
        if (lhs_degree != rhs_degree) {
            return lhs_degree < rhs_degree;
        }
        const int* lhs_rows =
            column_rows.data() + column_start[static_cast<size_t>(lhs)];
        const int* rhs_rows =
            column_rows.data() + column_start[static_cast<size_t>(rhs)];
        for (int step = 0; step < lhs_degree; ++step) {
            if (lhs_rows[step] != rhs_rows[step]) {
                return lhs_rows[step] < rhs_rows[step];
            }
        }
        // Equal columns: order by bit id so the grouping is canonical.
        return lhs < rhs;
    };
    std::vector<int>& order = groups.order;
    order.assign(static_cast<size_t>(bit_count), 0);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), column_less);

    const auto same_column = [&](int lhs, int rhs) {
        const int lhs_degree = degree(lhs);
        if (lhs_degree != degree(rhs)) {
            return false;
        }
        return std::equal(
            column_rows.begin() + column_start[static_cast<size_t>(lhs)],
            column_rows.begin() + column_start[static_cast<size_t>(lhs)] +
                lhs_degree,
            column_rows.begin() + column_start[static_cast<size_t>(rhs)]);
    };
    size_t start = 0;
    while (start < order.size()) {
        groups.group_start.push_back(start);
        size_t end = start + 1U;
        while (end < order.size() && same_column(order[start], order[end])) {
            ++end;
        }
        start = end;
    }
    groups.group_start.push_back(order.size());
    return groups;
}

}  // namespace detail

// Reusable storage for one prior row, prepared once for a grouped graph.
// Ties are ranges of the sorted member IDs, so a quantisation does not
// allocate a vector for each distinct value. The constructor entry below uses
// this same split; equal-prior ordering, PAVA and rounding remain one
// definition. Every per-distinct array keeps one spare slot for the
// sign-preserving refit's weightless zero anchor.
struct PriorRankScratch {
    std::vector<int> members;
    std::vector<size_t> tied_start;
    std::vector<double> targets, weights, fitted;
    std::vector<double> stack_value, stack_weight;
    std::vector<size_t> stack_size;
    std::vector<long long> assigned;
    size_t prepared_group_size = 0;

    PriorRankScratch() = default;
    PriorRankScratch(PriorRankScratch&&) noexcept = default;
    PriorRankScratch& operator=(PriorRankScratch&&) noexcept = default;
    PriorRankScratch(const PriorRankScratch&) = delete;
    PriorRankScratch& operator=(const PriorRankScratch&) = delete;

    void prepare(const detail::IdenticalColumnGroups& columns) {
        size_t largest = 0;
        for (size_t group = 0; group + 1U < columns.group_start.size(); ++group) {
            const size_t first = columns.group_start[group];
            const size_t count = columns.group_start[group + 1U] - first;
            if (count >= 2U && columns.degree(columns.order[first]) != 0) {
                largest = std::max(largest, count);
            }
        }
        members.reserve(largest);
        if (largest != 0U) tied_start.reserve(largest + 2U);
        targets.reserve(largest + 1U);
        weights.reserve(largest + 1U);
        fitted.reserve(largest + 1U);
        stack_value.reserve(largest + 1U);
        stack_weight.reserve(largest + 1U);
        stack_size.reserve(largest + 1U);
        assigned.reserve(largest + 1U);
        prepared_group_size = largest;
    }
};

namespace detail {

// Split already-nearest codes using a caller-owned immutable grouping and
// prepared workspace.
template <typename Code, typename Float>
inline PriorRankReport prior_rank_split_prepared(
    const IdenticalColumnGroups& columns,
    std::span<const Float> llrs,
    int frac_bits,
    Code mag_max,
    std::span<Code> codes,
    PriorRankScratch& scratch) {
    PriorRankReport report;
    const std::vector<int>& order = columns.order;
    const auto degree = [&](int bit) { return columns.degree(bit); };

    // ---- split the rank inside every group --------------------------------
    auto& members = scratch.members;
    auto& targets = scratch.targets;
    auto& weights = scratch.weights;
    auto& fitted = scratch.fitted;
    auto& tied_start = scratch.tied_start;
    auto& stack_value = scratch.stack_value;
    auto& stack_weight = scratch.stack_weight;
    auto& stack_size = scratch.stack_size;
    auto& assigned = scratch.assigned;
    for (size_t group = 0; group + 1U < columns.group_start.size(); ++group) {
        const size_t group_start = columns.group_start[group];
        const size_t group_end = columns.group_start[group + 1U];
        const size_t group_size = group_end - group_start;
        const bool skip = group_size < 2U || degree(order[group_start]) == 0;
        if (skip) {
            continue;
        }
        if (group_size > scratch.prepared_group_size) {
            LDPC_THROW("the prepared prior-rank scratch is smaller than its column group");
        }
        members.assign(order.begin() +
                           static_cast<std::ptrdiff_t>(group_start),
                       order.begin() + static_cast<std::ptrdiff_t>(group_end));
        std::sort(members.begin(), members.end(), [&](int lhs, int rhs) {
            const double lhs_llr = llrs[static_cast<size_t>(lhs)];
            const double rhs_llr = llrs[static_cast<size_t>(rhs)];
            if (lhs_llr != rhs_llr) {
                return lhs_llr < rhs_llr;
            }
            return lhs < rhs;
        });
        // Collapse to distinct priors: equal float priors stay equal, which
        // is the half of the rule that keeps a genuinely symmetric pair
        // symmetric.
        targets.clear();
        weights.clear();
        tied_start.clear();
        size_t zero_index = members.size();
        for (size_t index = 0; index < members.size(); ++index) {
            const double llr = llrs[static_cast<size_t>(members[index])];
            if (index == 0 ||
                llr != llrs[static_cast<size_t>(members[index - 1U])]) {
                if (llr == 0.0) zero_index = targets.size();
                targets.push_back(detail::prior_rank_target(
                    llr, frac_bits, static_cast<double>(mag_max)));
                weights.push_back(0.0);
                tied_start.push_back(index);
            }
            weights.back() += 1.0;
        }
        tied_start.push_back(members.size());
        size_t distinct = targets.size();
        report.max_group_distinct =
            std::max<uint64_t>(report.max_group_distinct, distinct);
        if (distinct < 2U) {
            continue;
        }
        ++report.ranked_groups;
        bool separated = true;
        for (size_t index = 1; index < distinct; ++index) {
            const Code previous =
                codes[static_cast<size_t>(members[tied_start[index - 1U]])];
            const Code current =
                codes[static_cast<size_t>(members[tied_start[index]])];
            if (current <= previous) {
                ++report.rank_collisions;
                separated = false;
            }
        }
        if (separated) {
            continue;
        }
        const long long low = -static_cast<long long>(mag_max);
        const long long high = static_cast<long long>(mag_max);
        for (;;) {
            if (static_cast<long long>(distinct) > high - low + 1) {
                LDPC_THROW(
                    "the integer message format cannot give every distinct "
                    "channel prior in one group of structurally identical "
                    "columns its own code; "
                    "use a wider integer lane or floating-point message "
                    "precision");
            }
            // The strict-increase constraint on integers is a plain non-decrease
            // constraint on q_j - j, so one PAVA on the de-staggered targets and
            // one monotone rounding solve it. Rounding a non-decreasing real
            // sequence to nearest integers cannot invert two of its entries, so
            // the staggered result is strictly increasing by construction.
            fitted.assign(distinct, 0.0);
            for (size_t index = 0; index < distinct; ++index) {
                fitted[index] = targets[index] - static_cast<double>(index);
            }
            if (zero_index < distinct) {
                if (zero_index > static_cast<size_t>(mag_max) ||
                    distinct - 1U - zero_index > static_cast<size_t>(mag_max)) {
                    LDPC_THROW(
                        "the integer message format cannot preserve an exact "
                        "zero and give every distinct channel prior in one "
                        "group of structurally identical columns its own "
                        "signed code; use a wider integer lane or "
                        "floating-point message precision");
                }
                // Fix q_zero = 0, hence (q_j - j)_zero = -zero_index. The
                // weighted least-squares fits on either side are independent;
                // bounding their isotonic values by that anchor gives the
                // constrained optimum without per-side copies or a penalty weight.
                auto values = std::span<double>(fitted);
                auto counts = std::span<const double>(weights);
                detail::prior_rank_pava(values.first(zero_index), counts.first(zero_index),
                                        stack_value, stack_weight, stack_size);
                detail::prior_rank_pava(values.subspan(zero_index + 1U),
                                        counts.subspan(zero_index + 1U),
                                        stack_value, stack_weight, stack_size);
                const double anchor = -static_cast<double>(zero_index);
                for (size_t index = 0; index < zero_index; ++index)
                    fitted[index] = std::min(fitted[index], anchor);
                fitted[zero_index] = anchor;
                for (size_t index = zero_index + 1U; index < distinct; ++index)
                    fitted[index] = std::max(fitted[index], anchor);
            } else {
                detail::prior_rank_pava(fitted, weights, stack_value, stack_weight,
                                        stack_size);
            }
            assigned.assign(distinct, 0);
            for (size_t index = 0; index < distinct; ++index) {
                assigned[index] =
                    static_cast<long long>(std::nearbyint(fitted[index])) +
                    static_cast<long long>(index);
            }
            // Pull the sequence inside the format's symmetric span. Both passes
            // preserve the strict order; a group that cannot fit at all is a
            // configuration this format cannot
            // represent, and is refused.
            for (size_t index = 0; index < distinct; ++index) {
                const long long floor_value = low + static_cast<long long>(index);
                if (index > 0) {
                    assigned[index] =
                        std::max(assigned[index], assigned[index - 1U] + 1);
                }
                assigned[index] = std::max(assigned[index], floor_value);
            }
            for (size_t step = distinct; step-- > 0;) {
                const long long ceiling_value =
                    high - static_cast<long long>(distinct - 1U - step);
                assigned[step] = std::min(assigned[step], ceiling_value);
                if (step + 1U < distinct) {
                    assigned[step] =
                        std::min(assigned[step], assigned[step + 1U] - 1);
                }
            }
            // A nonzero prior keeps its sign. Without an exact zero the fit
            // can land a prior on code 0 or across zero; the group is then
            // refitted around a weightless zero anchor at its sign boundary,
            // which is the exact-zero rule above with no bit on the anchor.
            if (zero_index < distinct) {
                break;
            }
            size_t split = 0;
            while (split < distinct && targets[split] < 0.0) {
                ++split;
            }
            bool crossed = false;
            for (size_t index = 0; index < distinct; ++index) {
                crossed |= index < split ? assigned[index] >= 0
                                         : assigned[index] <= 0;
            }
            if (!crossed) {
                break;
            }
            const auto at = static_cast<std::ptrdiff_t>(split);
            targets.insert(targets.begin() + at, 0.0);
            weights.insert(weights.begin() + at, 0.0);
            tied_start.insert(tied_start.begin() + at, tied_start[split]);
            zero_index = split;
            ++distinct;
        }
        bool group_moved = false;
        for (size_t index = 0; index < distinct; ++index) {
            const auto code = static_cast<Code>(assigned[index]);
            for (size_t at = tied_start[index]; at < tied_start[index + 1U]; ++at) {
                const int bit = members[at];
                if (codes[static_cast<size_t>(bit)] != code) {
                    codes[static_cast<size_t>(bit)] = code;
                    ++report.adjusted_bits;
                    group_moved = true;
                }
            }
        }
        if (group_moved) {
            ++report.adjusted_groups;
        }
    }
    return report;
}

}  // namespace detail

// Quantise `llrs` into `codes` (length `bit_count`) at `frac_bits`, splitting
// the rank of every identical-column group. `codes` is written in full; the
// caller's float table is read only.
//
// Determinism. The grouping is a lexicographic sort of the columns, so
// the same matrix and the same priors publish the same codes on
// every run, every build and every thread count.
//
// Engine-neutral. It reads a CSR matrix, a float prior table, a Q-format and
// a magnitude ceiling, and writes codes; it knows nothing about the ensemble,
// the schedule or the lane vocabulary. `Code` is the store's integer type
// (int16_t for the ensemble's message store; int8_t / int16_t for a
// BpSimdDecoder<T> fixed-point lane) and `mag_max` its symmetric ceiling.
template <typename Code>
inline PriorRankReport rank_preserving_quantize_priors(
    int check_count,
    int bit_count,
    const std::vector<int>& csr_ptr,
    const std::vector<int>& csr_ind,
    const std::vector<double>& llrs,
    int frac_bits,
    Code mag_max,
    std::vector<Code>& codes) {
    PriorRankReport report;
    codes.assign(static_cast<size_t>(bit_count), Code{0});
    for (int bit = 0; bit < bit_count; ++bit) {
        codes[static_cast<size_t>(bit)] = detail::prior_rank_nearest<Code>(
            llrs[static_cast<size_t>(bit)], frac_bits, mag_max);
    }
    if (bit_count <= 1 || check_count <= 0) {
        return report;
    }

    const detail::IdenticalColumnGroups columns =
        detail::identical_column_groups(check_count, bit_count, csr_ptr,
                                        csr_ind);
    PriorRankScratch scratch;
    scratch.prepare(columns);
    return detail::prior_rank_split_prepared(
        columns, std::span<const double>(llrs), frac_bits, mag_max,
        std::span<Code>(codes), scratch);
}

}  // namespace ldpc::ensemble_simd

#endif  // LDPC_DECODERS_BP_SHARED_BP_PRIOR_RANK_HPP
