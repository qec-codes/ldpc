// device_facts.hpp
//
// The properties of a device that the CUDA planners read, as one snapshot. A planner takes it as an argument and never
// queries the runtime, so tests can plan for cards that the host does not have.
//
// The struct needs no CUDA header; the query that fills it exists only in CUDA units. Add a field only when a planner
// reads it.

#pragma once
#include <cstddef>

namespace ldpc::gpu {
struct DeviceFacts {
    int multiprocessors = 0;
    std::size_t total_bytes = 0;
    // No free-memory field: free memory changes between construction and a
    // growth, so every growth queries it afresh.
};
} // namespace ldpc::gpu

#ifdef __CUDACC__
#include "runtime.hpp"
namespace ldpc::gpu {
inline DeviceFacts query_device_facts(int device) {
    DeviceFacts facts;
    check(cudaDeviceGetAttribute(&facts.multiprocessors, cudaDevAttrMultiProcessorCount, device),
          "CUDA multiprocessor count");
    DeviceGuard guard(device);
    std::size_t free = 0;
    check(cudaMemGetInfo(&free, &facts.total_bytes), "CUDA device memory");
    return facts;
}
} // namespace ldpc::gpu
#endif
