// quantization_report.hpp
//
// States what integer codes did to the priors of a decoder: which were clipped,
// zeroed or merged, and by how much. CPU and CUDA decoders compute the report
// once, at configuration, from the codes they hold. No decode reads it, and
// what follows from it (the choice of `auto`, the warnings) is decided in
// Python, where QuantizationWarning is.
//
// - QuantizationInputs: the statistics of the graph and the priors that do not
//   depend on the fraction width. O(N + nnz), one sort, and the grouping of
//   identical columns of bp_prior_rank.hpp; a decoder that ran the
//   rank-preserving quantiser hands over its group count.
// - QuantizationReport: the format, what the codes did to the priors, the rank
//   record, the transform codes and the kind of route.
// - SectorQuantizationReport: one report for each local graph of a sector
//   decoder, and a combined view.
//
// A new integer decoder computes QuantizationInputs on the graph its integer
// state runs on, calls make_quantization_report with its codes, and sets the
// fields that only it knows (the rank record, the interface rule).

#ifndef LDPC_DECODERS_BP_SHARED_QUANTIZATION_REPORT_HPP
#define LDPC_DECODERS_BP_SHARED_QUANTIZATION_REPORT_HPP

#include "bp_prior_rank.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ldpc::quantization {

// Which recurrence the integer state runs, as far as its headroom need goes.
//   SectorLocal   a sector's local min-sum state (interface rule recorded)
//   BpInPlace     a serial schedule's in-place posterior store without freeze
//   BpFrozen      the int8 sticky posterior freeze (SHC/SVB, int8 store)
//   BpRecomputed  flooding recurrences: the posterior is rebuilt each round
//   Unmodelled    anything the Python policy has no measured cell for
enum class QuantizationRouteKind : std::uint8_t {
    SectorLocal,
    BpInPlace,
    BpFrozen,
    BpRecomputed,
    Unmodelled,
};

// The container's precision tag; total_bits in the format is the smallest signed
// format holding the ceiling (a narrowed magnitude in an int8 container, or the
// int32 lane's 2^24 ceiling).
enum class QuantizationPrecision : std::uint8_t { Int32, Int16, Int8 };

// The sector interface rule a SectorLocal state was built under.
enum class QuantizationInterface : std::uint8_t {
    None,
    MinSum,
    Exact,
};

struct QuantizationInputs {
    std::uint64_t prior_count = 0;
    std::uint64_t exact_zero = 0;
    // Distinct signed float values: equal priors are one value, as the
    // rank-preserving quantiser keeps them.
    std::uint64_t distinct_priors = 0;
    double max_abs = 0.0;
    double min_abs_nonzero = 0.0;  // 0 when every prior is zero
    int max_col_degree = 0;
    int max_row_degree = 0;
    std::vector<std::uint64_t> col_degree_histogram;  // index = column degree
    // The largest distinct-prior count in any group of two or more identical
    // columns of positive degree (the population the rank split acts on);
    // 0 when there is no such group.
    std::uint64_t max_group_distinct = 0;
    // max over columns v of |L_v| + sum over its checks c of the smallest
    // |L_u|, u in c, u != v: the min-sum first-iteration magnitude bound. A row
    // with no other column contributes nothing (its degree-one magnitude is a
    // transform code).
    double first_iteration_bound = 0.0;
};

struct QuantizationFormat {
    QuantizationPrecision precision = QuantizationPrecision::Int16;
    int total_bits = 16;
    int fractional_bits = 0;
    long long magnitude = 0;  // M
    long long posterior = 0;  // P; 0 means M
};

// The min-sum transform in codes. Zero means "absent" for the offset, the
// clamp and the family cap, and "identity" for the Q0.15 normalisation.
struct QuantizationTransform {
    long long offset = 0;
    long long clamp = 0;
    long long degree_one = 0;
    long long cap = 0;
    int normalization_q15 = 0;
};

// The counts are over the decoder's priors L, bit by bit, with f fraction bits:
//
// - step: 2^-f, in LLR. The magnitude ceiling is M codes and the posterior
//   ceiling P codes, so M * step and P * step in LLR.
// - clipped: the code is at +-M while |L| * 2^f > M. A prior that the decoder's
//   float clip left exactly at the ceiling is not clipped.
// - zeroed: a nonzero prior with code 0. zeroed_max_steps is the largest |L| *
//   2^f among them.
// - sign_flipped: a nonzero prior with a nonzero code of the opposite sign.
// - merged_priors: distinct priors that share a code with another distinct
//   prior.
// - max_abs_error: the largest |code * step - L| over the priors that are not
//   clipped. A code that a rank split placed inside the ceiling (|code| < M
//   while |L| * 2^f > M) is not clipped, so one group of identical columns with
//   several priors beyond the ceiling can dominate it.
struct QuantizationReport {
    QuantizationPrecision precision = QuantizationPrecision::Int16;
    int total_bits = 16;
    int fractional_bits = 0;  // the resolved count the owner runs
    long long magnitude_codes = 0;
    long long posterior_codes = 0;
    double step = 1.0;
    double ceiling = 0.0;
    double posterior_ceiling = 0.0;
    std::uint64_t clipped = 0;
    std::uint64_t zeroed = 0;
    double zeroed_max_steps = 0.0;
    std::uint64_t sign_flipped = 0;
    std::uint64_t exact_zero = 0;
    std::uint64_t distinct_codes = 0;
    std::uint64_t merged_priors = 0;
    double max_abs_error = 0.0;
    // Zero, with rank_preserving false, where the owner quantises by nearest
    // value (the sector's local state).
    bool rank_preserving = false;
    ensemble_simd::PriorRankReport rank;
    QuantizationTransform transform;
    QuantizationRouteKind route_kind = QuantizationRouteKind::Unmodelled;
    QuantizationInterface interface_rule = QuantizationInterface::None;
    bool wide_route = false;  // the sector's exact llr_cap > 60 route
    QuantizationInputs inputs;
};

struct SectorQuantizationReport {
    std::array<QuantizationReport, 2> sectors;
    // Both sectors' priors and codes as one population; structure maxima and
    // the degree histogram over both local graphs.
    QuantizationReport combined;
};

namespace detail {

inline std::uint64_t distinct_values(std::span<const double> values) {
    std::vector<double> sorted(values.begin(), values.end());
    std::sort(sorted.begin(), sorted.end());
    return static_cast<std::uint64_t>(
        std::unique(sorted.begin(), sorted.end()) - sorted.begin());
}

inline void fold_prior_magnitudes(QuantizationInputs& inputs,
                                  std::span<const double> llrs) {
    for (const double llr : llrs) {
        const double magnitude = std::fabs(llr);
        if (llr == 0.0) {
            ++inputs.exact_zero;
            continue;
        }
        inputs.max_abs = std::max(inputs.max_abs, magnitude);
        if (inputs.min_abs_nonzero == 0.0 || magnitude < inputs.min_abs_nonzero) {
            inputs.min_abs_nonzero = magnitude;
        }
    }
}

}  // namespace detail

// Count-independent inputs of one graph and its priors (`llrs` has one entry
// per column). The graph is canonical CSR: each row names a column at most
// once. `max_group_distinct`, when the caller already has it (the
// rank-preserving quantiser's record), spares the identical-column grouping.
inline QuantizationInputs make_quantization_inputs(
    int check_count,
    int bit_count,
    const std::vector<int>& csr_ptr,
    const std::vector<int>& csr_ind,
    std::span<const double> llrs,
    std::optional<std::uint64_t> max_group_distinct = std::nullopt) {
    QuantizationInputs inputs;
    inputs.prior_count = static_cast<std::uint64_t>(llrs.size());
    inputs.distinct_priors = detail::distinct_values(llrs);
    detail::fold_prior_magnitudes(inputs, llrs);

    std::vector<int> column_degree(static_cast<std::size_t>(bit_count), 0);
    for (const int bit : csr_ind) {
        ++column_degree[static_cast<std::size_t>(bit)];
    }
    for (const int degree : column_degree) {
        inputs.max_col_degree = std::max(inputs.max_col_degree, degree);
    }
    inputs.col_degree_histogram.assign(
        static_cast<std::size_t>(inputs.max_col_degree) + 1U, 0);
    for (const int degree : column_degree) {
        ++inputs.col_degree_histogram[static_cast<std::size_t>(degree)];
    }

    // The first-iteration bound: each row's two smallest magnitudes, then one
    // pass over the edges adding the smallest other magnitude to its column.
    std::vector<double> column_bounds(static_cast<std::size_t>(bit_count), 0.0);
    for (int bit = 0; bit < bit_count; ++bit) {
        column_bounds[static_cast<std::size_t>(bit)] =
            std::fabs(llrs[static_cast<std::size_t>(bit)]);
    }
    for (int row = 0; row < check_count; ++row) {
        const int start = csr_ptr[static_cast<std::size_t>(row)];
        const int end = csr_ptr[static_cast<std::size_t>(row) + 1U];
        inputs.max_row_degree = std::max(inputs.max_row_degree, end - start);
        if (end - start < 2) {
            continue;
        }
        double min1 = HUGE_VAL;
        double min2 = HUGE_VAL;
        int argmin = -1;
        for (int edge = start; edge < end; ++edge) {
            const int bit = csr_ind[static_cast<std::size_t>(edge)];
            const double magnitude =
                std::fabs(llrs[static_cast<std::size_t>(bit)]);
            if (magnitude < min1) {
                min2 = min1;
                min1 = magnitude;
                argmin = bit;
            } else if (magnitude < min2) {
                min2 = magnitude;
            }
        }
        for (int edge = start; edge < end; ++edge) {
            const int bit = csr_ind[static_cast<std::size_t>(edge)];
            column_bounds[static_cast<std::size_t>(bit)] += bit == argmin ? min2 : min1;
        }
    }
    for (const double bound : column_bounds) {
        inputs.first_iteration_bound = std::max(inputs.first_iteration_bound, bound);
    }

    if (max_group_distinct) {
        inputs.max_group_distinct = *max_group_distinct;
    } else if (bit_count > 1 && check_count > 0) {
        const ensemble_simd::detail::IdenticalColumnGroups groups =
            ensemble_simd::detail::identical_column_groups(
                check_count, bit_count, csr_ptr, csr_ind);
        std::vector<double> members;
        for (std::size_t group = 0; group + 1U < groups.group_start.size();
             ++group) {
            const std::size_t start = groups.group_start[group];
            const std::size_t end = groups.group_start[group + 1U];
            if (end - start < 2U || groups.degree(groups.order[start]) == 0) {
                continue;
            }
            members.clear();
            for (std::size_t index = start; index < end; ++index) {
                members.push_back(llrs[static_cast<std::size_t>(
                    groups.order[index])]);
            }
            inputs.max_group_distinct = std::max(
                inputs.max_group_distinct, detail::distinct_values(members));
        }
    }
    return inputs;
}

// The inputs of two graphs read as one population: counts and the histogram
// add, maxima and minima fold, and the distinct count is taken over
// `union_llrs` (both graphs' priors).
inline QuantizationInputs combine_quantization_inputs(
    const QuantizationInputs& lhs,
    const QuantizationInputs& rhs,
    std::span<const double> union_llrs) {
    QuantizationInputs inputs;
    inputs.prior_count = static_cast<std::uint64_t>(union_llrs.size());
    inputs.distinct_priors = detail::distinct_values(union_llrs);
    detail::fold_prior_magnitudes(inputs, union_llrs);
    inputs.max_col_degree = std::max(lhs.max_col_degree, rhs.max_col_degree);
    inputs.max_row_degree = std::max(lhs.max_row_degree, rhs.max_row_degree);
    inputs.col_degree_histogram.assign(
        static_cast<std::size_t>(inputs.max_col_degree) + 1U, 0);
    for (const QuantizationInputs* part : {&lhs, &rhs}) {
        for (std::size_t degree = 0;
             degree < part->col_degree_histogram.size(); ++degree) {
            inputs.col_degree_histogram[degree] +=
                part->col_degree_histogram[degree];
        }
    }
    inputs.max_group_distinct =
        std::max(lhs.max_group_distinct, rhs.max_group_distinct);
    inputs.first_iteration_bound =
        std::max(lhs.first_iteration_bound, rhs.first_iteration_bound);
    return inputs;
}

// The report of `codes`, which the owner derived from `llrs` (one per
// column, after the owner's float clip) in `format`. The rank record and the
// interface fields are the caller's: they default to "no rank split" and
// "no interface".
template <typename Code>
inline QuantizationReport make_quantization_report(
    const QuantizationInputs& inputs,
    std::span<const double> llrs,
    std::span<const Code> codes,
    const QuantizationFormat& format,
    QuantizationRouteKind kind,
    const QuantizationTransform& transform) {
    QuantizationReport report;
    report.precision = format.precision;
    report.total_bits = format.total_bits;
    report.fractional_bits = format.fractional_bits;
    report.magnitude_codes = format.magnitude;
    report.posterior_codes =
        format.posterior != 0 ? format.posterior : format.magnitude;
    report.step = std::ldexp(1.0, -format.fractional_bits);
    report.ceiling = static_cast<double>(report.magnitude_codes) * report.step;
    report.posterior_ceiling =
        static_cast<double>(report.posterior_codes) * report.step;
    report.transform = transform;
    report.route_kind = kind;
    report.inputs = inputs;

    const double magnitude = static_cast<double>(format.magnitude);
    std::vector<std::pair<long long, double>> code_prior;
    code_prior.reserve(llrs.size());
    for (std::size_t bit = 0; bit < llrs.size(); ++bit) {
        const double llr = llrs[bit];
        const long long code = static_cast<long long>(codes[bit]);
        const double scaled = std::ldexp(llr, format.fractional_bits);
        code_prior.emplace_back(code, llr);
        const bool clipped =
            std::llabs(code) == format.magnitude && std::fabs(scaled) > magnitude;
        if (clipped) {
            ++report.clipped;
        } else {
            report.max_abs_error = std::max(
                report.max_abs_error,
                std::fabs(static_cast<double>(code) * report.step - llr));
        }
        if (llr == 0.0) {
            ++report.exact_zero;
        } else if (code == 0) {
            ++report.zeroed;
            report.zeroed_max_steps =
                std::max(report.zeroed_max_steps, std::fabs(scaled));
        } else if ((code > 0) != (llr > 0.0)) {
            ++report.sign_flipped;
        }
    }

    // One sort by (code, prior): a code's run lists its distinct priors, and
    // a run with two or more marks every one of them as merged.
    std::sort(code_prior.begin(), code_prior.end());
    std::vector<double> merged;
    std::size_t run = 0;
    while (run < code_prior.size()) {
        std::size_t end = run + 1U;
        std::size_t distinct = 1;
        while (end < code_prior.size() &&
               code_prior[end].first == code_prior[run].first) {
            if (code_prior[end].second != code_prior[end - 1U].second) {
                ++distinct;
            }
            ++end;
        }
        ++report.distinct_codes;
        if (distinct > 1U) {
            for (std::size_t index = run; index < end; ++index) {
                merged.push_back(code_prior[index].second);
            }
        }
        run = end;
    }
    report.merged_priors = detail::distinct_values(merged);
    return report;
}

// The report of a BP-family integer store: the rank-preserving quantiser's
// codes on the canonical parent graph, with the quantiser's own rank record
// (whose max_group_distinct is the structure input, so nothing groups twice).
template <typename Code>
inline QuantizationReport make_rank_preserving_report(
    int check_count,
    const std::vector<int>& csr_ptr,
    const std::vector<int>& csr_ind,
    std::span<const double> priors,
    std::span<const Code> codes,
    const QuantizationFormat& format,
    QuantizationRouteKind kind,
    const QuantizationTransform& transform,
    const ensemble_simd::PriorRankReport& rank) {
    QuantizationReport report = make_quantization_report<Code>(
        make_quantization_inputs(check_count, static_cast<int>(priors.size()),
                                 csr_ptr, csr_ind, priors,
                                 rank.max_group_distinct),
        priors, codes, format, kind, transform);
    report.rank_preserving = true;
    report.rank = rank;
    return report;
}

}  // namespace ldpc::quantization

#endif  // LDPC_DECODERS_BP_SHARED_QUANTIZATION_REPORT_HPP
