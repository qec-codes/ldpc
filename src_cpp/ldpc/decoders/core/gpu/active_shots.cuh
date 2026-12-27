// active_shots.cuh
//
// Fills the device list of the shots that still need work (active_shots.hpp).
//
// Launch a consumer later on the same stream; it then never sees an entry that
// is only partly written.
#pragma once
#include <cuda_runtime.h>
namespace ldpc::gpu {
__device__ inline void append_active_shot(unsigned shot, unsigned* ids, unsigned* count) {
    ids[atomicAdd(count, 1U)] = shot;
}
} // namespace ldpc::gpu
