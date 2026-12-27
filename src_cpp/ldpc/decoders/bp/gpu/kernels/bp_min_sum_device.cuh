// gpu/kernels/bp_min_sum_device.cuh
//
// The min-sum arithmetic of a message format, shared by the device's vertical and flooding rounds: a float's own, or a
// code's in 32-bit registers, saturated where a round adds or stores it. Narrow: the plan's ceilings are read, else the
// code type's full range is the ceiling (kernels/bp_fixed_device.cuh).
//
// Extension rule: a rule of the arithmetic is written here once and named by what it does; a round holds none.

#pragma once
#include <type_traits>

#include "bp_device.cuh"
namespace ldpc::gpu {
#ifdef __CUDACC__
template <class Code, bool Narrow, class T>
struct BpMinSumArithmetic {
    static constexpr bool floating = std::is_floating_point_v<Code>;
    using Value = std::conditional_t<floating, Code, int>;
    const BpDevicePlan<T>& p;
    __device__ __forceinline__ Value prior(int c) const {
        if constexpr (floating) return bp_prior(p, c);
        else if constexpr (sizeof(Code) == 1) return p.quantized_prior_i8[c];
        else return p.quantized_prior[c];
    }
    __device__ __forceinline__ Value largest() const {
        if constexpr (floating) return std::numeric_limits<Code>::max();
        else return message_ceiling<Narrow, Code>(p);
    }
    // The message of a smallest magnitude, and of a row of a single edge.
    __device__ __forceinline__ Value message(Value magnitude, bool negative = false) const {
        if constexpr (floating)
            return bp::finish_signed_message(bp_clip_minimum(magnitude), negative, p.offset, p.normalization, p.clamp);
        else return fixed_message(p, magnitude, negative);
    }
    __device__ __forceinline__ Value single() const {
        if constexpr (floating) return bp::degree_one_min_sum_magnitude<Code>();
        else return p.degree_one_magnitude;
    }
    // A posterior's running sum.
    __device__ __forceinline__ Value add(Value sum, Value message) const {
        if constexpr (floating) return sum + message;
        else return fixed_saturate(sum + message, posterior_ceiling<Narrow, Code>(p));
    }
    // The vertical round's: an int8 sum that saturates stays where it is.
    __device__ __forceinline__ Value add_held(Value sum, Value message) const {
        if constexpr (sizeof(Code) == 1)
            if (const int cap = posterior_ceiling<Narrow, Code>(p); p.sticky_posterior && (sum >= cap || sum <= -cap))
                return sum;
        return add(sum, message);
    }
    // What a bit sends to a check, from the two parts of its sum or from the sum and the check's own message.
    __device__ __forceinline__ Value sent(Value sum, Value message) const {
        if constexpr (floating) return sum + message;
        else return fixed_saturate(sum + message, message_ceiling<Narrow, Code>(p));
    }
};
#endif
}  // namespace ldpc::gpu
