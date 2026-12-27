// message_transforms.tpp
//
// One-line members of BpDecoder<T> that pass its configured offset,
// normalisation and clamp to the free functions of
// ../../shared/bp_numerics.hpp, so that a kernel writes
// apply_min_sum_clamp(mag). The conversions between probability, LLR, ratio and
// E, and the hard decisions, are here as static members too.
//
// The arithmetic lives in bp_numerics.hpp, which the CUDA code also uses. Do
// not add any here.

#ifndef LDPC_DECODERS_BP_CPU_SUPPORT_MESSAGE_TRANSFORMS_TPP
#define LDPC_DECODERS_BP_CPU_SUPPORT_MESSAGE_TRANSFORMS_TPP

namespace ldpc {

// ---------------------------------------------------------------------------
// Configured transform application (binds decoder state to shared numerics)
// ---------------------------------------------------------------------------

// Saturate an outgoing min-sum message to +/- min_sum_clamp. A configured
// clamp of zero disables the control entirely.
template <typename T>
T BpDecoder<T>::apply_min_sum_clamp(T value) const {
    return bp::clamp_magnitude<T>(value, min_sum_clamp);
}

// Assemble the final signed product-sum message from a non-negative magnitude
// and a sign decision, applying the configured offset, normalisation, and
// optional clamp in that order.
template <typename T>
T BpDecoder<T>::finish_product_sum_llr_message(T magnitude, bool negative) const {
    return bp::finish_signed_message<T>(magnitude,
                                        negative,
                                        product_sum_offset,
                                        product_sum_normalization,
                                        product_sum_clamp);
}

// Apply the configured product-sum transform to an already-signed LLR value.
// Used by the ratio-domain path after mapping a ratio into LLR space.
template <typename T>
T BpDecoder<T>::apply_product_sum_signed_transform(T value) const {
    const bool negative = llr_is_nonpositive(value);
    return finish_product_sum_llr_message(std::fabs(value), negative);
}

// True when any product-sum transform control deviates from its identity
// setting. The ratio-domain kernel uses this to skip the (comparatively
// expensive) log/exp round trip when no transform is configured.
template <typename T>
bool BpDecoder<T>::has_product_sum_transform() const {
    return product_sum_offset > static_cast<T>(0) ||
           product_sum_normalization != static_cast<T>(1) ||
           product_sum_clamp > static_cast<T>(0);
}

// Apply the configured product-sum transform to a ratio-domain message. The
// transform semantics are defined in the LLR domain, so the ratio is mapped
// through log, transformed, and mapped back. This keeps ratio-mode BP
// behaviourally identical to the LLR implementation for any transform
// configuration.
template <typename T>
T BpDecoder<T>::apply_product_sum_ratio_transform(T ratio) const {
    const T clamped_ratio = clamp_ratio(ratio);
    if (!has_product_sum_transform()) {
        return clamped_ratio;
    }
    return llr_to_ratio(apply_product_sum_signed_transform(std::log(clamped_ratio)));
}

// ---------------------------------------------------------------------------
// Constructor-time option sanitisers
// ---------------------------------------------------------------------------
// Public setters and constructors funnel raw user values through these: an
// interval below 1 and, under the update that reads them, a min-sum or
// product-sum transform outside the band CUDA BP enforces
// (validate_message_transform) are refused, and a stored clamp is in canonical
// form ("disabled" is exactly 0).

template <typename T>
int BpDecoder<T>::checked_interval(int interval) {
    if (interval < 1) {
        LDPC_THROW("syndrome_check_interval must be at least 1");
    }
    return interval;
}

template <typename T>
void BpDecoder<T>::check_min_sum(BpCheckUpdate update, T offset, T normalization, T clamp) {
    if (update != BpCheckUpdate::MinSum) {
        return;  // only the min-sum update reads these transforms
    }
    BpOptions<T> options;
    options.min_sum_offset = offset;
    options.min_sum_normalization = normalization;
    options.min_sum_clamp = clamp;
    validated_min_sum_transforms(std::move(options));
}

template <typename T>
void BpDecoder<T>::check_product_sum(BpCheckUpdate update, T offset, T normalization, T clamp) {
    if (update == BpCheckUpdate::MinSum) {
        return;  // only the product-sum updates read these transforms
    }
    validate_message_transform("product_sum", offset, normalization, clamp);
}

template <typename T>
T BpDecoder<T>::normalize_min_sum_clamp(T value) {
    return value > static_cast<T>(0) ? value : static_cast<T>(0);
}

template <typename T>
T BpDecoder<T>::normalize_product_sum_clamp(T value) {
    return value > static_cast<T>(0) ? value : static_cast<T>(0);
}

// ---------------------------------------------------------------------------
// Static forwarders into the shared numeric primitives
// ---------------------------------------------------------------------------
// See bp_numerics.hpp for the formulas and clamping policy. These exist only
// so kernel code can use short unqualified names; never add behaviour here.

template <typename T>
T BpDecoder<T>::prob1_to_ratio(T p) {
    return bp::prob1_to_ratio<T>(p);
}

template <typename T>
T BpDecoder<T>::llr_to_ratio(T llr) {
    return bp::llr_to_ratio<T>(llr);
}

template <typename T>
T BpDecoder<T>::ratio_to_E(T ratio) {
    return bp::ratio_to_E<T>(ratio);
}


template <typename T>
T BpDecoder<T>::E_to_ratio(T e_value) {
    return bp::E_to_ratio<T>(e_value);
}

template <typename T>
T BpDecoder<T>::clamp_ratio(T ratio) {
    return bp::clamp_ratio<T>(ratio);
}

template <typename T>
T BpDecoder<T>::clamp_tanh_arg(T value) {
    return bp::clamp_tanh_arg<T>(value);
}

template <typename T>
T BpDecoder<T>::product_sum_phi(T magnitude) {
    return bp::product_sum_phi<T>(magnitude);
}

template <typename T>
T BpDecoder<T>::product_sum_phi_inverse(T phi_value) {
    return bp::product_sum_phi_inverse<T>(phi_value);
}

template <typename T>
T BpDecoder<T>::clamp_value(T value, T lo, T hi) {
    return bp::clamp_value<T>(value, lo, hi);
}

template <typename T>
bool BpDecoder<T>::llr_is_nonpositive(T value) {
    return bp::llr_is_nonpositive<T>(value);
}

template <typename T>
uint8_t BpDecoder<T>::hard_decision_from_llr(T value) {
    return bp::hard_decision_from_llr<T>(value);
}

template <typename T>
uint8_t BpDecoder<T>::hard_decision_from_ratio(T ratio) {
    return bp::hard_decision_from_ratio<T>(ratio);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SUPPORT_MESSAGE_TRANSFORMS_TPP
