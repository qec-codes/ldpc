// serial_ensemble_capabilities.hpp
//
// What each message precision of an ensemble can and cannot do, with the reasons as text. The validation and the Python
// metadata both read it.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_CAPABILITIES_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_CAPABILITIES_HPP

#include "serial_ensemble_options.hpp"
#include <cstddef>

namespace ldpc::ensemble_detail {

struct PrecisionCapabilities {
    const char* forced_simd_reason;
    const char* mixed_axes_reason;
    bool sticky_disable;

    constexpr bool requires_force() const { return forced_simd_reason[0] != '\0'; }
    // The scalar cap's exception to the requirement above. The one store that
    // requires Force, int16, has a scalar oracle (the integer kernels every
    // int16 vector object is gated against) and a scalar cap selects it
    // instead of a vector object, so the requirement lapses where the cap is
    // known: validation sees the process's LDPC_SIMD_BACKEND=scalar and the
    // options' backend_forced/backend_cap, and set_backend_request asks again
    // with its new cap. Python and native ensemble constructors pass backend=
    // into those options before validation, so backend='scalar' reaches the
    // oracle at Off, Auto and Force.
    constexpr bool requires_force(bool scalar_cap) const {
        return requires_force() && !scalar_cap;
    }
    constexpr bool allows_mixed_axes() const { return mixed_axes_reason[0] == '\0'; }
};

inline constexpr PrecisionCapabilities kFloatCapabilities{"", "", false};
inline constexpr PrecisionCapabilities kInt16Capabilities{
    "int16 message precision requires simd_mode=force",
    "int16 message precision supports a single-axis member set; this one mixes horizontal and vertical members",
    false};
inline constexpr PrecisionCapabilities kInt8Capabilities{
    "",
    "int8 message precision supports a single-axis member set; this one mixes horizontal and vertical members",
    true};
inline constexpr const char* kStickyDisableReason =
    "sticky_posterior is the int8 store's posterior freeze; no other message store implements it, so it cannot be switched off there";
// Both integer stores test convergence at round boundaries only, on every
// simd_mode: admitting EveryLayer there would decode as RoundBoundary. A value
// refusal (std::invalid_argument, ValueError in Python) on every path.
inline constexpr const char* kIntegerLayerCheckpointReason =
    "convergence_check=EveryLayer is not implemented on the int16/int8 member stores on the CPU: their rounds test convergence at round boundaries only, so the policy would decode as RoundBoundary; use convergence_check=RoundBoundary, or precision='f32' or 'f64'";
inline constexpr const char* kPathMemberCountReason =
    "PathParallelLatency requires multiple ensemble members";
inline constexpr const char* kAsyncMemberCountReason =
    "AsyncMemberCohort requires multiple ensemble members";
inline constexpr std::size_t kMemberTeamMinimum = 2;
// The route every int16 call takes under a scalar cap, named on
// counters.auto_fallback_reason and on explain(): horizontal shots on the
// member-major scalar reference, the member team on the integer member kernel,
// vertical members on the int16 scalar vertical iteration.
inline constexpr const char* kInt16ScalarOracleReason =
    "scalar cap: the int16 scalar oracle";

// This query is total; the semantic validator rejects unknown enum values
// before consuming a contract, without changing its error precedence.
constexpr PrecisionCapabilities precision_capabilities(SerialEnsembleMessagePrecision precision) {
    switch (precision) {
        case SerialEnsembleMessagePrecision::Int16: return kInt16Capabilities;
        case SerialEnsembleMessagePrecision::Int8: return kInt8Capabilities;
        default: return kFloatCapabilities;
    }
}

}  // namespace ldpc::ensemble_detail
#endif
