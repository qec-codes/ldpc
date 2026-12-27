// shared/sector_quantization.hpp
//
// How the CPU and CUDA sector decoders turn LLRs into int16 or int8 codes, for a sector's priors, posteriors and
// check-to-bit messages.
//
// The messages between the sectors run on these codes too, for int8 and, unless sector_int16_codes (sector_options.hpp)
// keeps them in LLRs, for int16 (sector_phi_table.hpp). The final repair always reads LLRs.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_QUANTIZATION_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_QUANTIZATION_HPP

#include "../../bp/shared/bp_fixed_point.hpp"
#include <cstdint>
#include <limits>
#include <type_traits>

namespace ldpc {

namespace sector_detail {
// The degree-one magnitude of the integer min-sum finish, spelled once. A row
// with one edge has no neighbour to minimise over, so its outgoing magnitude is
// the storage ceiling, and only the optional clamp and the family cap can
// reduce it: neither the offset nor the normalisation can touch an infinite
// sentinel. Both the scalar finish below and the SIMD lanes
// (`sector/simd/sector_kernels.inc`) read it from here.
template <typename Value>
LDPC_HOST_DEVICE constexpr Value min_sum_degree_one_magnitude(
    Value storage_cap, Value clamp, Value cap) noexcept {
    Value value = storage_cap;
    if (clamp > Value(0) && value > clamp) value = clamp;
    if (value > cap) value = cap;
    return value;
}
template <typename Code_>
struct Quantization {
    using Code = Code_;
    using Wide = std::int32_t;
    static_assert(std::is_same_v<Code, std::int16_t> || std::is_same_v<Code, std::int8_t>);
    static constexpr Wide magnitude_max = std::numeric_limits<Code>::max();
    int frac_bits = 6;
    // Prepared once from the shared Q-format primitive. Evidence traverses
    // every stored edge, so recomputing ldexp there would dominate short visits.
    double dequant_scale = 1.0 / 64.0;
    Code storage_cap = static_cast<Code>(magnitude_max); // the saturation bound
    Code cap = 1, offset = 0, clamp = 0;
    std::int16_t normalization_q15 = 0;

    LDPC_HOST_DEVICE Code saturate(Wide value) const noexcept {
        return static_cast<Code>(bp::clamp_value<Wide>(value, -static_cast<Wide>(storage_cap), static_cast<Wide>(storage_cap)));
    }
    // A transform magnitude (llr_cap, offset, clamp): code 0 reads as "none".
    LDPC_HOST_DEVICE Code quantize_magnitude(double value) const noexcept {
        return saturate(ensemble_simd::fixed_point_quantize(value, frac_bits));
    }
    // A prior: a nonzero prior of at most half a step takes the code of one step
    // with its own sign, as the BP integer priors do; only an exact zero keeps
    // code 0. The vector forms (sector_quantized_lanes_<isa>.hpp) agree.
    LDPC_HOST_DEVICE Code quantize(double value) const noexcept {
        const Code code = quantize_magnitude(value);
        return code == 0 && value != 0.0 ? static_cast<Code>(value > 0.0 ? 1 : -1) : code;
    }
    template <typename T = float>
    LDPC_HOST_DEVICE T dequantize(Code value) const noexcept {
        return static_cast<T>(value) * static_cast<T>(dequant_scale);
    }
    LDPC_HOST_DEVICE Code incoming(Code posterior, Code message) const noexcept {
        return saturate(static_cast<Wide>(posterior) - static_cast<Wide>(message));
    }
    LDPC_HOST_DEVICE Code update_posterior(Code posterior, Code message, Code old_message) const noexcept {
        return saturate(static_cast<Wide>(posterior) + static_cast<Wide>(message) - static_cast<Wide>(old_message));
    }
    // Warm installation starts from the quantised incoming prior and folds
    // messages in CSC order, saturating each stored addition. Evidence instead
    // sums individually dequantised messages, without this integer saturation.
    LDPC_HOST_DEVICE Code add_message(Code posterior, Code message) const noexcept {
        return saturate(static_cast<Wide>(posterior) + static_cast<Wide>(message));
    }
    LDPC_HOST_DEVICE Code finish_min_sum(Wide magnitude, bool negative, bool degree_one = false) const noexcept {
        if (degree_one) {
            const Wide sentinel = min_sum_degree_one_magnitude<Wide>(
                static_cast<Wide>(storage_cap), static_cast<Wide>(clamp),
                static_cast<Wide>(cap));
            return static_cast<Code>(negative ? -sentinel : sentinel);
        }
        Wide value = magnitude > offset ? magnitude - offset : 0;
        if (normalization_q15 != 0)
            value = ensemble_simd::fp_mulhrs(static_cast<std::int16_t>(value), normalization_q15);
        if (clamp > 0 && value > clamp) value = clamp;
        if (value > cap) value = cap;
        return static_cast<Code>(negative ? -value : value);
    }
};

template <typename Code>
inline Quantization<Code> make_quantization(int frac_bits, double cap, double offset,
                                            double normalization, double clamp) {
    Quantization<Code> q;
    q.frac_bits = frac_bits;
    q.dequant_scale = ensemble_simd::fixed_point_step(frac_bits);
    q.cap = q.quantize_magnitude(cap);
    q.offset = q.quantize_magnitude(offset);
    q.clamp = q.quantize_magnitude(clamp);
    q.normalization_q15 = ensemble_simd::fixed_point_normalization_q15(normalization);
    if (q.cap <= 0) LDPC_THROW("sector: llr_cap quantises to zero");
    if (offset > 0.0 && q.offset <= 0) LDPC_THROW("sector: min_sum_offset quantises to zero");
    if (clamp > 0.0 && q.clamp <= 0) LDPC_THROW("sector: min_sum_clamp quantises to zero");
    return q;
}
// The local-state quantisation an owner configured with `options` runs: its
// resolved count, family cap and transform. The quantisation report builds it
// here; the CPU workspaces build the same codes per path (prepare_sector_path_numerics,
// whose scalar-store entry equals this one), so the report's codes are the
// codes the scalar store holds.
template <typename Code, typename Options>
inline Quantization<Code> local_quantization(const Options& options) {
    return make_quantization<Code>(sector_message_frac_bits(options), options.llr_cap,
        options.min_sum_offset, options.min_sum_normalization, options.min_sum_clamp);
}
} // namespace sector_detail
} // namespace ldpc
#endif
