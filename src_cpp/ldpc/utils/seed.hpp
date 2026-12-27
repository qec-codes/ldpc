// seed.hpp
//
// The state advance and the mixing function from which the seeds of schedules
// and paths are derived.
//
// The identity of a path must not depend on how shots are batched, so never
// derive random state from the order of workers or allocations.
#ifndef LDPC_UTILS_SEED_HPP
#define LDPC_UTILS_SEED_HPP

#include <cstdint>

namespace ldpc::utils {

// SplitMix64, a 64-bit mixing function: it maps each word to a different word.
inline std::uint64_t splitmix64_mix(std::uint64_t value) noexcept {
    value = (value ^ (value >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94D049BB133111EB);
    return value ^ (value >> 31);
}

inline std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    return splitmix64_mix(state += UINT64_C(0x9E3779B97F4A7C15));
}

}  // namespace ldpc::utils
#endif
