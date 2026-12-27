// serial_ensemble_failure_aggregation.hpp
//
// What a shot that no member solves hands to its repair: which rows, how each
// combines the members' posteriors, and how many members it reads. The options,
// the finaliser and the SIMD storage share this one definition. It does not
// include the public options, so that baseline and vector units can both use
// it.
//
// To change which members are read is to change accuracy.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_FAILURE_AGGREGATION_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_FAILURE_AGGREGATION_HPP

#include <cstddef>

namespace ldpc {

// The rows a shot no member proved hands to its repair (`failure_aggregate`).
// Members count from configured ID 0 upwards. The rows are fixed:
//   the first-two row        the mean of members 0 and 1, each scaled to unit
//                            Euclidean norm (L2) first
//                            (`first_two_normalised`): their round-minimum
//                            planes under llr_history = 'round_minimum', else
//                            their final posteriors;
//   the SECS row             the soft ensemble-combining row over every member
//                            (ensemble_detail::secs_value,
//                            serial_ensemble_secs.hpp);
//   the final first-two row  the same mean over members 0 and 1's final
//                            posteriors, under either history;
//   the all-member row       the same mean over every member's final
//                            posterior, under either history
//                            (`all_members_normalised`).
// The first-two rows and the all-member row are one mean over a member count.
//   FirstTwo  the first-two row: one solve, the fastest.
//   Combined  the SECS row, one solve (`combined_secs`).
//   Both      (the default) the four rows in that order, keeping the
//             correction of lowest prior cost; a later row replaces the kept
//             one only where it is strictly cheaper (`best_of_four`). A row
//             bit-identical to an earlier row is not solved again (under
//             'final' the two first-two rows coincide): up to four solves a
//             failed shot, each counted. It needs a repair stage that solves
//             the further rows; elsewhere it runs as FirstTwo
//             (resolved_failure_aggregate).
// At M <= 2 every value is FirstTwo, with one solve.
//
// The L2 denominator is a `double` sum of squares over eight fixed lanes of
// ascending bits and one closing `std::sqrt` (`serial_ensemble_l2_denominator()`,
// which states the lane rule). The fixed evaluation order is what makes the
// strict `<= 0` hard bit reproducible. Posteriors are bounded by max(T)/4
// (bp_numerics.hpp), and a float64 row near that bound has squares, or a norm,
// beyond double: there the same lanes sum the squares of P/kL2OverflowScale,
// and the denominator is returned negated, -sqrt(that sum), so the one double a
// member carries also says that its terms are (P/kL2OverflowScale)/-d; the norm
// itself is never formed. Nonzero squares that sum below the normal range are
// summed again over P/kL2UnderflowScale and the root is scaled back, a positive
// norm, or, where that norm would be subnormal, returned negated, its terms
// (P/kL2UnderflowScale)/-d (the magnitude names the scale,
// l2_scaled_root_factor). A row whose squares sum to a normal finite value
// (every ordinary row) takes the plain sum unchanged. L2 is rank-equivalent to
// an RMS denominator up to a positive global scale in exact arithmetic, not
// byte-equivalent.
enum class SerialEnsembleFailureAggregate {
    FirstTwo,
    Combined,
    Both,
};

namespace ensemble_detail {
// Semantic identity of the first-two (stable-member) repair handoff, which
// every route without a further-row repair runs.
inline constexpr const char* kFailureAggregationPolicy = "first_two_normalised";
inline constexpr const char* failure_aggregate_name(
    SerialEnsembleFailureAggregate value) noexcept {
    return value == SerialEnsembleFailureAggregate::Combined ? "combined"
           : value == SerialEnsembleFailureAggregate::Both   ? "both"
                                                              : "first_two";
}
// What a configured value runs: Both only where a repair stage solves the
// further rows of a failed shot (`multi_row_repair`: a BP+LSD/OSD route above
// two members),
// FirstTwo elsewhere; every other value as is.
inline constexpr SerialEnsembleFailureAggregate resolved_failure_aggregate(
    SerialEnsembleFailureAggregate value, bool multi_row_repair) noexcept {
    return value == SerialEnsembleFailureAggregate::Both && !multi_row_repair
               ? SerialEnsembleFailureAggregate::FirstTwo
               : value;
}
// Whether a failed shot carries further rows its repair solves beside the
// published one (Both, passed here resolved, above two members): the SECS row,
// the final first-two row and the all-member row (the published row is then
// the first-two row).
inline constexpr bool has_further_failure_rows(
    std::size_t members, SerialEnsembleFailureAggregate value) noexcept {
    return value == SerialEnsembleFailureAggregate::Both && members > 2;
}
// The rows a failed shot hands to its repair, the published one first:
// [first-two | SECS | final first-two | all-member] where has_further_failure_rows,
// else one.
inline constexpr std::size_t failure_row_count(
    std::size_t members, SerialEnsembleFailureAggregate value) noexcept {
    return has_further_failure_rows(members, value) ? 4 : 1;
}
// The members the first-two mean averages: the first two, above two members.
inline constexpr std::size_t failed_aggregate_member_count(std::size_t members) noexcept {
    return members > 2 ? 2 : members;
}
// The members whose posteriors a failed shot's rows read (passed resolved):
// every member where the all-member row runs, else the first-two members.
inline constexpr std::size_t failure_posterior_member_count(
    std::size_t members, SerialEnsembleFailureAggregate value) noexcept {
    return has_further_failure_rows(members, value) ? members
                                              : failed_aggregate_member_count(members);
}
// The final-posterior tail of a compact cross-shot payload. Under
// llr_history = 'round_minimum' that payload keeps members 0 and 1's
// round-minimum planes in their own rows; where the final first-two and the
// all-member rows also read their final posteriors, those follow the members'
// rows, at rows M and M + 1.
inline constexpr std::size_t kFinalPosteriorTailRows = 2;
// The posterior rows a compact payload of `members` members stores when
// `requested` are asked for: at most the members, or the members and the
// final-posterior tail.
inline constexpr std::size_t compact_posterior_rows(std::size_t members,
                                                    std::size_t requested) noexcept {
    return requested >= members + kFinalPosteriorTailRows ? members + kFinalPosteriorTailRows
           : requested < members                          ? requested
                                                          : members;
}
}  // namespace ensemble_detail

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_FAILURE_AGGREGATION_HPP
