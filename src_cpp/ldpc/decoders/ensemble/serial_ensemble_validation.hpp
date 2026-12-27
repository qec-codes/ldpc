// serial_ensemble_validation.hpp
//
// The one check of an ensemble's configuration on the CPU.
// SerialScheduleEnsemble, EnsembleLsdDecoder and EnsembleOsdDecoder take the
// same options and members, so they must refuse the same configurations with
// the same message. When two options are wrong, the order of the checks decides
// which one the caller hears about: keep it.
//
// The rules shared with CUDA are in serial_ensemble_core_validation.hpp and are
// called at fixed places. Here are the CPU's own: the backend cap, layering,
// the min-sum constants, the execution policy, the remaining enums, and what
// each precision can run.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_VALIDATION_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_VALIDATION_HPP

#include "../../core/error.hpp"
#include "../../core/pcm.hpp"
#include "../../runtime/backend_registry.hpp"
#include "serial_ensemble_core_validation.hpp"
#include "serial_ensemble_options.hpp"
#include "serial_ensemble_capabilities.hpp"
#include "simd/serial_ensemble_backend.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ldpc {

// The CPU voice for the backend-neutral rules: the shipped 128-member cohort
// cap, and the repository's one error-reporting point, so every core rule
// raises exactly the exception the three CPU surfaces' suites pin.
struct SerialEnsembleCpuVoice {
    static constexpr std::size_t kMemberCap = ensemble_detail::MemberMask128::kCapacity;
    [[noreturn]] static void refuse(const std::string& message) {
        LDPC_THROW(message.c_str());
    }
};

// The scalar cap, as the int16 store reads it: the process's
// LDPC_SIMD_BACKEND=scalar (or off), or the decoder's own backend='scalar'.
// Either withholds every vector object, and the int16 store then
// decodes on its scalar oracle (kInt16ScalarOracleReason). Every
// other cap, and a build or CPU without the objects, keeps the refusals.
inline bool serial_ensemble_scalar_cap(bool forced,
                                       runtime::CpuSimdBackend cap) noexcept {
    return runtime::process_simd_backend_cap() ==
               runtime::CpuSimdBackend::Scalar ||
           (forced && cap == runtime::CpuSimdBackend::Scalar);
}

// A named `neon` cap on a CPU without NEON. Every vector cap admits only the
// objects its ISA covers (runtime::backend_cap_allows), so on x86 `neon`
// admits no cross-shot float object this CPU has: those routes treat it as
// the scalar cap, refusing `Force` in its words and leaving `Auto` on the
// scalar member route. The int16 store keeps its own reachability refusal,
// and its scalar oracle stays the scalar cap's alone.
inline bool serial_ensemble_neon_cap_without_neon(
    bool forced, runtime::CpuSimdBackend cap) noexcept {
    return forced && cap == runtime::CpuSimdBackend::Neon &&
           !runtime::cpu_simd_capabilities().neon;
}

// The forced float route's capability, asked at construction and again by
// every later cap change, before any prepared state is discarded. A scalar
// cap (serial_ensemble_scalar_cap: the process's or the decoder's own), a
// named `neon` cap on a CPU without NEON, or a named `avx2` cap in a build
// with no AVX2 object withholds every vector object exactly as a build or CPU
// without them does, so all are refused in the same words, per axis and
// precision. Integer
// stores retain their precision-specific reachability diagnostics.
template <typename T>
void validate_forced_float_simd_capability(
    SerialEnsembleMessagePrecision precision, SerialEnsembleSimdMode mode,
    bool has_vertical, bool forced, runtime::CpuSimdBackend cap) {
    if (precision != SerialEnsembleMessagePrecision::Float ||
        mode != SerialEnsembleSimdMode::Force) {
        return;
    }
    const bool scalar_capped =
        serial_ensemble_scalar_cap(forced, cap) ||
        serial_ensemble_neon_cap_without_neon(forced, cap) ||
        (forced && cap == runtime::CpuSimdBackend::Avx2 &&
         !ensemble_simd::serial_ensemble_avx2_objects_compiled());
    if (has_vertical) {
        // Both float precisions are served: the vertical objects carry a
        // float64 lane (AVX2 W4, AVX-512 W8) and a mixed float64 set has its
        // horizontal span adapter, so the one remaining question is capability
        // (the objects are compiled and probed together, so one answer covers
        // the lane).
        if (scalar_capped || !ensemble_simd::any_axis_vertical_compiled() ||
            !ensemble_simd::any_axis_vertical_runtime_available()) {
            LDPC_THROW(
                "forced serial-ensemble vertical SIMD is unavailable in this "
                "build or CPU");
        }
    } else if constexpr (std::is_same_v<T, double>) {
        // The f64 all-horizontal objects exist at AVX2 W4 and AVX-512 W8.
        // Either is a complete Force capability.
        if (scalar_capped || !ensemble_simd::horizontal_f64_available()) {
            LDPC_THROW(ensemble_simd::kHorizontalF64NoObjectReason);
        }
    } else if (scalar_capped ||
               ensemble_simd::horizontal_selected_backend_kind() ==
                   ensemble_simd::HorizontalBackendKind::Scalar) {
        // Likewise for f32: an AVX-512-only build is usable and must not be
        // rejected merely because its AVX2 object is absent.
        LDPC_THROW(
            "forced serial-ensemble SIMD is unavailable in this build or CPU");
    }
}

// The round-minimum history's reach (`llr_history`, default RoundMinimum).
// Members 0 and 1 hand their planes to the first-two failure row, so the
// option applies wherever that row is built. This names why it does not apply
// to a configuration, or returns nullptr where it does:
// failure_aggregate='combined' at more than two members has no first-two row.
// Every store keeps the planes (float, int16 and int8).
// The ensemble constructors store the effective value
// (serial_ensemble_effective_llr_history): the default resolves to Final where
// the option does not apply, so default construction never refuses, and the
// read-back reports what runs. An explicit RoundMinimum on such a
// configuration is refused by name at the language boundary, which alone
// knows the request was explicit.
template <typename T>
const char* serial_ensemble_round_minimum_inapplicable(
    const SerialEnsembleOptions<T>& options,
    const std::vector<SerialEnsembleMember>& members) {
    if (members.size() <= 2) {
        return nullptr;
    }
    const auto resolved = ensemble_detail::resolved_failure_aggregate(
        options.failure_aggregate,
        ensemble_detail::serial_ensemble_multi_row_repair(options,
                                                        members.size()));
    if (resolved == SerialEnsembleFailureAggregate::Combined) {
        return "llr_history='round_minimum' builds the first-two failure row; "
               "failure_aggregate='combined' has none: use 'first_two' or "
               "'both'";
    }
    return nullptr;
}

template <typename T>
LlrHistoryMode serial_ensemble_effective_llr_history(
    const SerialEnsembleOptions<T>& options,
    const std::vector<SerialEnsembleMember>& members) {
    return options.llr_history == LlrHistoryMode::RoundMinimum &&
                   serial_ensemble_round_minimum_inapplicable(options,
                                                              members) !=
                       nullptr
               ? LlrHistoryMode::Final
               : options.llr_history;
}

// Refuse every out-of-contract option and member list. `pcm` supplies the
// dimensions each member's permutation is checked against; nothing else about
// it is read.
template <typename T>
void validate_serial_ensemble_configuration(
    const SerialEnsembleOptions<T>& options,
    const std::vector<SerialEnsembleMember>& members,
    const PCM& pcm) {
    // The backend cap is process configuration. Reject
    // malformed values at every shipped ensemble constructor before any
    // route-specific noexcept capability query can observe its fail-closed
    // scalar sentinel.
    runtime::validate_process_simd_backend_cap();
    validate_colouring_spec(options.layered_colouring);
    ensemble_core::validate_cohort<SerialEnsembleCpuVoice>(
        options.bp, members, options.correction_limit);
    const auto precision_contract = ensemble_detail::precision_capabilities(options.message_precision);
    // The ensemble's layering is its member family, not the single-path BP
    // bundle's `layered` flag. A member is an update order and the layered
    // family is what draws a cohort of them (one layer partition, one layer
    // order per member); setting the BP bundle's flag underneath would install
    // a second, member-independent order and make the two disagree about what
    // this decoder visits. Refused by name:
    // nothing reads the option here.
    if (options.bp.layered || options.bp.layers.has_value()) {
        LDPC_THROW(
            "serial ensemble layering is member_family=Layered (with the "
            "optional layers= partition beside it), not the BP bundle's "
            "layered/layers fields; the members are the update orders");
    }
    (void)validated_min_sum_transforms(options.bp);
    switch (options.execution_policy) {
        case SerialEnsembleExecutionPolicy::ShotParallel:
            break;
        case SerialEnsembleExecutionPolicy::PathParallelLatency:
#ifndef _OPENMP
            LDPC_THROW(
                "PathParallelLatency requires a build with OpenMP support");
#else
            if (members.size() < ensemble_detail::kMemberTeamMinimum) {
                LDPC_THROW(
                    ensemble_detail::kPathMemberCountReason);
            }
            // `simd_mode = Force` is accepted with PathParallelLatency: at
            // Int16 the member team runs the int16 node-lane object's
            // member-parallel entry, or the batch-one int16 executor where that
            // declines; at a float precision Force keeps its one-shot meaning:
            // below the active-lane floor the shot runs the scalar members
            // and `auto_fallback_reason` says so, as Force under ShotParallel
            // does with a one-row call.
            break;
#endif
        case SerialEnsembleExecutionPolicy::AsyncMemberCohort:
            // The contract is on the enumerator. Only the two
            // conditions that make the policy meaningless are rejected here:
            // a build with no team to run, and a member set with no second
            // member to give a stream to. Every other refusal is a runtime
            // decline that runs the ShotParallel route and publishes its reason,
            // because whether the shape reaches the cross-shot backend at all
            // is a property of the call.
#ifndef _OPENMP
            LDPC_THROW(
                "AsyncMemberCohort requires a build with OpenMP support");
#else
            if (members.size() < ensemble_detail::kMemberTeamMinimum) {
                LDPC_THROW(
                    ensemble_detail::kAsyncMemberCountReason);
            }
            break;
#endif
        default:
            LDPC_THROW("serial ensemble has an invalid execution policy");
    }
    ensemble_core::validate_failure_aggregate<SerialEnsembleCpuVoice>(
        options.failure_aggregate);
    ensemble_core::validate_score_arithmetic<SerialEnsembleCpuVoice>(
        options.score_arithmetic);
    switch (options.simd_mode) {
        case SerialEnsembleSimdMode::Off:
        case SerialEnsembleSimdMode::Force:
        case SerialEnsembleSimdMode::Auto:
            break;
        default:
            LDPC_THROW("serial ensemble has an invalid SIMD mode");
    }
    switch (options.node_lane_mode) {
        case SerialEnsembleNodeLaneMode::Auto:
        case SerialEnsembleNodeLaneMode::Off:
            break;
        default:
            LDPC_THROW("serial ensemble has an invalid node-lane mode");
    }
    switch (options.chunk_byte_budget) {
        case SerialEnsembleChunkByteBudget::Default:
        case SerialEnsembleChunkByteBudget::Throughput:
            break;
        default:
            LDPC_THROW("serial ensemble has an invalid chunk byte budget");
    }
    switch (options.message_precision) {
        case SerialEnsembleMessagePrecision::Float:
        case SerialEnsembleMessagePrecision::Int16:
        case SerialEnsembleMessagePrecision::Int8:
            break;
        default:
            LDPC_THROW("serial ensemble has an invalid message precision");
    }
    // -----------------------------------------------------------------------
    // The round-minimum history of the first-two row (`llr_history`): the
    // constructors store its effective value (above), so a configuration it
    // does not reach arrives here as Final.
    // -----------------------------------------------------------------------
    if (options.llr_history != LlrHistoryMode::Final) {
        if (options.llr_history != LlrHistoryMode::RoundMinimum) {
            LDPC_THROW("serial ensemble has an invalid llr_history");
        }
        if (const char* reason =
                serial_ensemble_round_minimum_inapplicable(options, members)) {
            LDPC_THROW(reason);
        }
    }
    // Validated at every precision: a value that is
    // only read when a mode is on must still be refused when it is off, or a
    // configuration carries a fault that appears the day someone flips the
    // mode. The band is the configured store's: the int16 format's [5, 8]
    // everywhere but Int8, whose field is the int8 lane's fraction-bit count
    // with the direct family's [0, 6] band. An omitted count is checked as the
    // count it resolves to.
    const int message_frac_bits = resolved_message_frac_bits(options, members);
    if (options.message_precision == SerialEnsembleMessagePrecision::Int8) {
        if (message_frac_bits < 0 || message_frac_bits > ensemble_simd::kInt8MaxFracBits) {
            LDPC_THROW(
                "fractional_bits must be in [0, 6] for the int8 store, or "
                "the per-schedule default");
        }
    } else {
        ensemble_simd::validate_fixed_point_frac_bits(message_frac_bits);
        if (!options.sticky_posterior && !precision_contract.sticky_disable) {
            LDPC_THROW(
                ensemble_detail::kStickyDisableReason);
        }
    }
    if (options.message_precision == SerialEnsembleMessagePrecision::Int8) {
        // The int8 member store. Same discipline as the Int16 arm:
        // the request first, the machine second, one sentence per refusal.
        // The store runs no message clamp, so a
        // configured one is refused.
        if (options.bp.min_sum_clamp != static_cast<T>(0)) {
            LDPC_THROW("int8 message precision runs no min_sum_clamp; leave it at 0");
        }
        // `simd_mode=Force` names the store's cross-shot route (the
        // direct family's int8 inter-frame engine run member-major); whether
        // a vector object is reachable is a build/CPU/cap fact the store
        // itself refuses at preparation, in the capability voice
        // (require_int8_cross_shot_reachable), exactly as the int16 store's
        // Force is refused.
        // `AsyncMemberCohort` is accepted at this precision: the store's
        // member-major batch tasks already run every member concurrently,
        // and under the cohort they share one live per-shot cutoff (the
        // K-th convergence, published as it happens). The candidate set
        // and every published byte are
        // the ShotParallel route's; per-member iterations of non-candidates
        // are the carve-out telemetry they are at float.
        // Every simd_mode: the per-shot rounds and the member-major route
        // both test convergence at round boundaries only.
        if (options.convergence_check ==
            SerialEnsembleConvergenceCheck::EveryLayer) {
            throw std::invalid_argument(ensemble_detail::kIntegerLayerCheckpointReason);
        }
        bool horizontal = false;
        bool vertical = false;
        for (const auto& member : members) {
            switch (member.axis) {
                case SerialEnsembleAxis::HorizontalChecks:
                    horizontal = true;
                    break;
                case SerialEnsembleAxis::VerticalBits:
                    vertical = true;
                    break;
                default:
                    LDPC_THROW(
                        "members contains an invalid serial ensemble axis");
            }
        }
        if (!precision_contract.allows_mixed_axes() && horizontal && vertical) {
            // Both axes are served (row-permuted members and column-permuted
            // ones), one axis per store: the
            // store carries one Q-format and the direct family's format is
            // per schedule (Q6.1 horizontal, Q5.2 vertical), so a mixed set
            // would decode one axis at the other's grid. The Int16 arm's
            // sentence, for the same fact.
            LDPC_THROW(
                precision_contract.mixed_axes_reason);
        }
    }
    if (options.message_precision ==
        SerialEnsembleMessagePrecision::Int16) {
        // What the request says first, what the machine has second: the
        // same discipline the Force block below follows, and for the same
        // reason: a caller who asked for something this build does not offer
        // must be told the same sentence on every CPU.
        // Before the Force requirement and the generic Force step refusal:
        // on every simd_mode the integer store is the more specific cause.
        if (options.convergence_check ==
            SerialEnsembleConvergenceCheck::EveryLayer) {
            throw std::invalid_argument(ensemble_detail::kIntegerLayerCheckpointReason);
        }
        // Under a scalar cap the store decodes on its scalar oracle, whatever
        // the mode, and the requirement and the two object refusals below
        // lapse; every other configuration keeps them word for word.
        const bool scalar_oracle = serial_ensemble_scalar_cap(
            options.backend_forced, options.backend_cap);
        if (precision_contract.requires_force(scalar_oracle) &&
            options.simd_mode != SerialEnsembleSimdMode::Force) {
            // The int16 object is the cross-shot route; the one scalar
            // ensemble path in the message format is the oracle a scalar cap
            // selects, and Auto's adoption model is priced on float lane
            // costs. Refusing keeps the precision a
            // property of the configuration.
            LDPC_THROW(
                precision_contract.forced_simd_reason);
        }
        // `AsyncMemberCohort` is accepted at this precision. The int16 tile
        // runs the same cross-shot driver and the same shared cutoff table
        // as the float tile, and the cohort's argument is about the cutoff
        // (an order statistic of convergence rounds, resolved after the
        // join), not about the lane arithmetic: the candidate set and every
        // published byte are the ShotParallel route's, and the per-member
        // iterations of non-candidates are carve-out telemetry, as at float.
        // `node_lane_mode` is accepted at Int16: the batch-one node-as-lane
        // object has an int16 twin on f32 ensembles (same layout and tiles, a
        // precision-keyed adoption gate, saturating int16 arithmetic). Where
        // the twin does not exist (a build or CPU with no int16 node-lane object) or the
        // shape does not adopt, the route declines with its own sentence on
        // `node_lane_decline_reason` and the call runs the int16 route its
        // execution policy has (the integer member kernel at one worker under
        // `ShotParallel`, the integer member team under `PathParallelLatency`)
        // exactly as an f32 decline runs the f32 route of the same policy.
        // No call at Int16 ever decodes in another precision.
        // The vertical route is accepted where the required object exists. The
        // Force capability is the cross-shot object: AVX2 W16 or AVX-512BW
        // W32. The batch-one wave is an independent, optional acceleration;
        // when it is absent the maintained int16 scalar vertical iteration still
        // answers that call in the configured precision. Keying construction
        // on the wave would therefore reject an AVX2-only build even though
        // its mandatory Force route is present.
        //
        // A mixed set stays refused, and the sentence says which fact it
        // rests on. There is no executor that runs a horizontal and a vertical
        // member of one set in one integer call at batch one; the horizontal
        // routes take a check permutation per member and this one takes a bit
        // permutation, and nothing composes them. Refusing is what keeps one
        // axis from quietly deciding the other's kernel.
        size_t vertical_members = 0;
        for (const auto& member : members) {
            if (member.axis == SerialEnsembleAxis::VerticalBits) {
                ++vertical_members;
            } else if (member.axis != SerialEnsembleAxis::HorizontalChecks) {
                LDPC_THROW("members contains an invalid serial ensemble axis");
            }
        }
        const bool all_vertical =
            vertical_members != 0 && vertical_members == members.size();
        if (!precision_contract.allows_mixed_axes() && vertical_members != 0 && !all_vertical) {
            LDPC_THROW(
                precision_contract.mixed_axes_reason);
        }
        if (all_vertical && !scalar_oracle &&
            !ensemble_simd::vertical_cross_shot_i16_available()) {
            LDPC_THROW(
                "the int16 vertical serial-ensemble object is unavailable in "
                "this build or CPU: backend='scalar' runs the int16 message "
                "store on its scalar oracle; otherwise use a float precision.");
        }
        // The min-sum transform in the message format. Each of these raises
        // its own sentence when the requested value does not survive
        // quantisation: a silently-zero offset would decode as plain
        // min-sum while the configuration said otherwise.
        (void)ensemble_simd::fixed_point_quantize_offset(
            static_cast<double>(options.bp.min_sum_offset),
            message_frac_bits);
        (void)ensemble_simd::fixed_point_normalization_q15(
            static_cast<double>(options.bp.min_sum_normalization));
        (void)ensemble_simd::fixed_point_quantize_clamp(
            static_cast<double>(options.bp.min_sum_clamp),
            message_frac_bits);
        if (!all_vertical && !scalar_oracle &&
            !ensemble_simd::horizontal_i16_available()) {
            // The horizontal object's availability, asked of the sets that
            // need it. An all-vertical set never reaches a horizontal
            // cross-shot int16 tile and never reaches the int16 node-lane
            // kernel, so requiring their object would refuse a configuration
            // this build can serve.
            LDPC_THROW(
                "the int16 serial-ensemble object is unavailable in this "
                "build or CPU: backend='scalar' runs the int16 message store "
                "on its scalar oracle; otherwise use a float precision.");
        }
    }
    // -----------------------------------------------------------------------
    // The checkpoint policy
    // -----------------------------------------------------------------------
    switch (options.convergence_check) {
        case SerialEnsembleConvergenceCheck::RoundBoundary:
        case SerialEnsembleConvergenceCheck::EveryLayer:
            break;
        default:
            LDPC_THROW(
                "serial ensemble has an invalid convergence check policy");
    }
    if (options.simd_mode == SerialEnsembleSimdMode::Force &&
        options.convergence_check != SerialEnsembleConvergenceCheck::RoundBoundary) {
        // Force never silently falls back for a capability reason, and the
        // cross-shot kernels test at round boundaries only, so the
        // request is refused here.
        LDPC_THROW("forced serial-ensemble SIMD does not implement the "
                   "EveryLayer checkpoint policy");
    }
    if (options.simd_mode == SerialEnsembleSimdMode::Force) {
        // What the request says is asked first; what the machine has, second.
        // Only the first kind of refusal is a
        // property of the configuration: a caller who asked for something the
        // ensemble does not offer must be told the same sentence on every
        // build and every CPU. A host that also happens to lack the object
        // would otherwise answer a configuration question with its own
        // capability and hide the fault the caller can actually fix.
        //
        // Vertical and mixed float member sets are accepted through the
        // any-axis cross-shot route, which runs vertical members on a
        // separately compiled object: AVX2 W8 by default where it exists,
        // AVX-512 W16 where a call prices itself into it, and AVX-512 W16 as
        // the only choice in an AVX-512-only build. Int16 has its own
        // single-axis capability checks above; do not make the ensemble's
        // outer T select a floating-point object for that message format.
        bool has_vertical = false;
        for (const auto& member : members) {
            if (member.axis == SerialEnsembleAxis::VerticalBits) {
                has_vertical = true;
            } else if (member.axis !=
                       SerialEnsembleAxis::HorizontalChecks) {
                LDPC_THROW(
                    "forced serial-ensemble SIMD supports horizontal and "
                    "vertical members only");
            }
        }
        validate_forced_float_simd_capability<T>(
            options.message_precision, options.simd_mode, has_vertical,
            options.backend_forced, options.backend_cap);
    }

    ensemble_core::validate_members<SerialEnsembleCpuVoice>(members, pcm);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_VALIDATION_HPP
