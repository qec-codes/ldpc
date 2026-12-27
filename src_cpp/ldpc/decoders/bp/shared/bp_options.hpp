// bp_options.hpp
//
// BpOptions<T>, the complete BP configuration as one value: schedule, check
// update, iterations, check interval and the message transforms. The CUDA
// decoders, the pipelines and the ensembles pass it around.
//
// The defaults here are the defaults of the package, and the bindings
// (src_python/decoders/*.inc) repeat them. The positional constructors of BpDecoder keep
// another schedule, SingleScanFlooding (bp_enums.hpp).
//
// Offset 0, normalisation 1 and clamp 0 switch a transform off. They apply in
// that order (finish_signed_message in bp_numerics.hpp), and
// validate_message_transform below gives the range that every route accepts.

#ifndef LDPC_DECODERS_BP_SHARED_BP_OPTIONS_HPP
#define LDPC_DECODERS_BP_SHARED_BP_OPTIONS_HPP

#include "bp_enums.hpp"
#include "../../../core/error.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace ldpc {

template <typename T>
struct BpOptions {
    // Maximum number of BP iterations allowed per shot. There is no
    // meaningful default budget, and callers must choose one, so the zero
    // default makes "forgot to set it" produce an obviously
    // broken decoder. Negative values are refused.
    int max_iterations = 0;
    // Whether to test convergence against the requested syndrome at all.
    // When false the decoder always runs the full iteration budget.
    bool check_syndrome = true;
    // Number of iterations between convergence checks (1 = every iteration).
    // Larger intervals trade later detection of convergence for fewer
    // parity scans per decode.
    int syndrome_check_interval = 1;
    // Optional offset/scale/clamp applied to outgoing min-sum messages
    // (offset min-sum / normalised min-sum corrections; see bp_enums.hpp).
    T min_sum_offset = static_cast<T>(0);
    T min_sum_normalization = static_cast<T>(1);
    T min_sum_clamp = static_cast<T>(0);
    // Optional offset/scale/clamp applied to outgoing product-sum messages.
    T product_sum_offset = static_cast<T>(0);
    T product_sum_normalization = static_cast<T>(1);
    T product_sum_clamp = static_cast<T>(0);
    // Global schedule and local check-node update rule (see bp_enums.hpp).
    BpSchedule schedule = kDefaultBpSchedule;
    BpCheckUpdate check_update = BpCheckUpdate::MinSum;
    // `layered` makes a serial schedule visit the units of a layer partition,
    // layer by layer (BpDecoder::layered()). `layers` is the caller's own
    // partition, a disjoint exact cover of the scheduled axis in the caller's
    // group order. An empty list covers nothing and is refused, as is `layers`
    // beside `layered == false`. Both are read once, at construction.
    bool layered = false;
    std::optional<std::vector<std::vector<int>>> layers;
};

// The message transform band, one rule for both check updates: offset and
// clamp finite and non-negative, normalisation finite in (0, 1]. A factor above
// one scales a check message past every input that formed it; the integer
// formats have no code for it and the float formats overflow on it. The
// defaults (0 / 1 / 0) pass unchanged; only a caller that supplies a transform
// can reach a rejection. `update` names the option family in the message.
template <typename T>
void validate_message_transform(const char* update, T offset, T normalization, T clamp) {
    const std::string name(update);
    if (!std::isfinite(static_cast<double>(offset)) || offset < static_cast<T>(0)) {
        LDPC_THROW(name + "_offset must be finite and non-negative");
    }
    if (!std::isfinite(static_cast<double>(normalization)) ||
        normalization <= static_cast<T>(0)) {
        LDPC_THROW(name + "_normalization must be finite and positive");
    }
    if (normalization > static_cast<T>(1)) {
        LDPC_THROW(name + "_normalization must not exceed 1");
    }
    if (!std::isfinite(static_cast<double>(clamp)) || clamp < static_cast<T>(0)) {
        LDPC_THROW(name + "_clamp must be finite and non-negative");
    }
}

// The min-sum band, checked once for every pipeline that takes this bundle. It
// lives here, beside the sentinels it enforces, because the two maintained
// repair pipelines are twins on their option surface and a caller who supplies
// the same transform to either is entitled to the same answer. The pipelines
// validate where they store the bundle, ahead of their inner BP, so a
// rejection precedes every buffer.
template <typename T>
BpOptions<T> validated_min_sum_transforms(BpOptions<T> options) {
    validate_message_transform("min_sum", options.min_sum_offset,
                               options.min_sum_normalization, options.min_sum_clamp);
    return options;
}

// The product-sum band: the same rule, read by the ProductSum and
// ProbabilityRatios updates.
template <typename T>
BpOptions<T> validated_product_sum_transforms(BpOptions<T> options) {
    validate_message_transform("product_sum", options.product_sum_offset,
                               options.product_sum_normalization, options.product_sum_clamp);
    return options;
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_SHARED_BP_OPTIONS_HPP
