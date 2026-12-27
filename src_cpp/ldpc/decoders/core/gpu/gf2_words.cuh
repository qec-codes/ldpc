// gf2_words.cuh
//
// XOR of packed GF(2) words on the device, for the LSD bases and the OSD target
// rows.
//
// Each lane owns different words. The caller synchronises the group and keeps
// the source unchanged until the barrier that publishes the result.
#pragma once
#include <cstdint>
namespace ldpc::gpu {
template<bool CollectSupport = false>
__device__ __forceinline__ uint64_t xor_packed_words(uint64_t* target,
    const uint64_t* source, int words, int lane, int width) {
    uint64_t support = 0;
    for (int k = lane; k < words; k += width) {
        target[k] ^= source[k];
        if constexpr (CollectSupport) support |= target[k];
    }
    return support; // lane-local; callers combine it with exact integer OR
}
} // namespace ldpc::gpu
