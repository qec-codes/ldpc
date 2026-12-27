// serial_ensemble_core_validation.hpp
//
// The rules of an ensemble's configuration that hold on every backend: the
// number of members, the failure aggregate, the score arithmetic, and the axes
// and orders of the members. The CPU validator (serial_ensemble_validation.hpp) and the
// constructor of the CUDA ensemble call them, so a wrong configuration gets the
// same message from both.
//
// - `Voice` holds what may differ between the backends: kMemberCap (128 on
//   both) and `refuse`, the exception type: std::runtime_error on the CPU,
//   std::invalid_argument on CUDA. Tests pin both.
// - The rules are separate functions because the order of refusal is part of
//   each backend's contract, and each puts rules of its own between these.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_CORE_VALIDATION_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_CORE_VALIDATION_HPP

#include "../../core/pcm.hpp"
#include "serial_ensemble_options.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ldpc {
namespace ensemble_core {

// The cohort: how many members there may be, how many corrections may be drawn
// from them, and the iteration budget and checkpoint policy the complete-round
// contract rests on.
template <class Voice, typename T>
void validate_cohort(const BpOptions<T>& bp,
                     const std::vector<SerialEnsembleMember>& members,
                     int correction_limit) {
    if (members.empty() || members.size() > Voice::kMemberCap) {
        Voice::refuse("serial ensemble: ensemble_size must be in [1, " +
                      std::to_string(Voice::kMemberCap) + "]");
    }
    if (correction_limit < 1 ||
        correction_limit > static_cast<int>(members.size())) {
        Voice::refuse("correction_limit must be in [1, ensemble_size]");
    }
    if (bp.max_iterations < 1) {
        Voice::refuse("serial ensemble max_iterations must be positive");
    }
    // INT_MAX is the asynchronous cohort's "cutoff unknown" sentinel
    // (`ensemble_simd::kAsyncCohortCutoffUnknown` on the CPU, the device
    // cohort's published member bound on CUDA), chosen because it is a value
    // no lane round can reach, which is exactly what an iteration budget of
    // INT_MAX would falsify: at the K = 1 correction limit the publication CAS
    // could not then tell a published cutoff of INT_MAX from an unestablished
    // one. The budget is unreachable in practice (more rounds than any decode
    // runs), so it is refused at the boundary, which saves
    // the hot path a second atomic word.
    if (bp.max_iterations == std::numeric_limits<int>::max()) {
        Voice::refuse("serial ensemble max_iterations must be below INT_MAX");
    }
    if (!bp.check_syndrome || bp.syndrome_check_interval != 1) {
        Voice::refuse(
            "serial ensemble requires full-iteration syndrome checkpoints");
    }
    if (bp.check_update != BpCheckUpdate::MinSum) {
        Voice::refuse("an ensemble takes min-sum only");
    }
}

// The failed-shot hand-off's enumeration.
template <class Voice>
void validate_failure_aggregate(SerialEnsembleFailureAggregate value) {
    switch (value) {
        case SerialEnsembleFailureAggregate::FirstTwo:
        case SerialEnsembleFailureAggregate::Combined:
        case SerialEnsembleFailureAggregate::Both:
            break;
        default:
            Voice::refuse("serial ensemble failure_aggregate must be "
                          "'first_two', 'combined' or 'both'");
    }
}

// The arithmetic the per-candidate prior-NLL score is summed in. Both rules
// score the same quantity, so this is an enumeration
// check and nothing more; the tables the `Integer` rule needs are built, and
// their own overflow bound enforced, by `serial_ensemble_options.hpp`.
template <class Voice>
void validate_score_arithmetic(SerialEnsembleScoreArithmetic arithmetic) {
    switch (arithmetic) {
        case SerialEnsembleScoreArithmetic::Double:
        case SerialEnsembleScoreArithmetic::Integer:
            break;
        default:
            Voice::refuse("serial ensemble has an invalid score arithmetic");
    }
}

// Every member's axis and order, member by member: a member is an update order,
// so the axis decides which dimension the order must span and the order must
// be a permutation of it. `pcm` supplies those two dimensions; nothing else
// about it is read, and this runs before any decoder storage exists on either
// backend, so a rejected configuration builds nothing.
//
// One marker table is reused across members. An epoch makes resetting it O(1),
// so validation is one left-to-right pass per permutation even when an axis is
// larger than a fixed bitmap block. Both order faults are decided by the
// position they occur at and the earliest position wins, so range is checked
// before the table is indexed at that same position.
template <class Voice>
void validate_members(const std::vector<SerialEnsembleMember>& members,
                      const PCM& pcm) {
    std::vector<std::uint32_t> seen_epoch;
    std::uint32_t epoch = 0;

    for (const auto& member : members) {
        if (member.axis != SerialEnsembleAxis::HorizontalChecks &&
            member.axis != SerialEnsembleAxis::VerticalBits) {
            Voice::refuse(
                "serial ensemble member has an invalid schedule axis");
        }
        const int dimension =
            member.axis == SerialEnsembleAxis::HorizontalChecks
                ? pcm.check_count
                : pcm.bit_count;
        if (static_cast<int>(member.order.size()) != dimension) {
            Voice::refuse(
                "serial ensemble member order has the wrong dimension");
        }
        const std::size_t dimension_size = static_cast<std::size_t>(dimension);
        if (seen_epoch.size() < dimension_size) {
            seen_epoch.resize(dimension_size, 0);
        }
        ++epoch;
        if (epoch == 0) {
            // Defensive wrap handling. The public member cap makes this
            // unreachable in practice, but keeping epoch zero reserved makes
            // the marker table correct independently of that cap.
            std::fill(seen_epoch.begin(), seen_epoch.end(), 0);
            epoch = 1;
        }

        for (const int value : member.order) {
            if (value < 0 || value >= dimension) {
                Voice::refuse(
                    "serial ensemble member order contains an out-of-range "
                    "index");
            }
            std::uint32_t& marker =
                seen_epoch[static_cast<std::size_t>(value)];
            if (marker == epoch) {
                Voice::refuse(
                    "serial ensemble member order contains a duplicate "
                    "index");
            }
            marker = epoch;
        }
    }
}

}  // namespace ensemble_core
}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_CORE_VALIDATION_HPP
