// repair_decoder.cuh
//
// The host code that the CUDA LSD and OSD decoders share. Each family includes
// it after it has defined its kernel policy.
#pragma once
#include "../channel_llr.hpp"
#include "repair_decoder.hpp"
#include "runtime.hpp"
#include "device_facts.hpp"
#include "repair_workspace.hpp"
#include "gf2_words.cuh"
#include "active_shots.cuh"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace ldpc::gpu {
struct RepairMatrix {
    int checks, bits, row_words, check_words;
    const uint64_t *rows;
    const int *row_ptr, *row_ind, *col_ptr, *col_ind;
    // OSD: one byte a check, whether its packed row is non-zero (duplicate
    // edges cancel), a property of H uploaded with `rows` (null for LSD).
    const uint8_t *row_nonzero;
};
template <class T, bool Local> struct RepairKernel;

// Compile-time synchronisation for the exact launch shape. The warp variant
// is selected only for one complete 32-lane block; every collective has the
// same uniform participation contract as the multi-warp block variant.
template <bool OneWarp> struct RepairSync {
    __device__ static void join() {
        if constexpr (OneWarp) __syncwarp(0xffffffffU);
        else __syncthreads();
    }
};

// A resident block owns one scratch slot and admits another independent shot
// only after all of its lanes finish the previous solve. Input/output indices
// remain original shot IDs; inactive masks never initialise solver state.
template <bool OneWarp = false> struct RepairAdmission {
    size_t shot;
    size_t count;
    unsigned *cursor;
    const unsigned* ids;
    size_t original_count;
    __device__ RepairAdmission(size_t first, size_t shots, unsigned* refill,
                              ActiveShots compact = {})
        : shot(first), count(compact.count ? *compact.count : shots),
          cursor(refill), ids(compact.ids), original_count(shots) {
        shot = first < count ? (ids ? ids[first] : first) : original_count;
    }
    __device__ void advance() {
        RepairSync<OneWarp>::join();
        if (!cursor) {
            shot = original_count;
            return;
        }
        __shared__ unsigned next;
        if (!threadIdx.x)
            next = gridDim.x + atomicAdd(cursor, 1U);
        RepairSync<OneWarp>::join();
        shot = next < count ? (ids ? ids[next] : next) : original_count;
    }
};

// Resolve the actual launch variant before capture. One hardware-resident
// wave bounds expensive per-solver scratch, independently of batch length.
template <class Kernel>
size_t repair_worker_limit(Kernel kernel, int threads, size_t shared_bytes,
                          const DeviceFacts& facts, size_t chunk_shots) {
    int blocks = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared_bytes),
          "CUDA repair resident blocks");
    if (blocks <= 0 || facts.multiprocessors <= 0)
        throw std::invalid_argument("CUDA repair launch has no resident worker capacity");
    return std::min(chunk_shots, checked_product(size_t(blocks), size_t(facts.multiprocessors)));
}
// A single shot has the device to itself: its solve runs at the widest block
// every given variant can launch (1,024, 512 or 256 threads), and never
// narrower than the configured width. Resolved once, before any capture.
template <class... Kernels>
int repair_one_shot_threads(int configured, size_t shared_bytes, Kernels... kernels) {
    for (const int threads : {1024, 512, 256}) {
        if (threads <= configured) break;
        bool launches = true;
        for (const auto kernel : {kernels...}) {
            // A width above the kernel's own limit is a refusal to try the
            // next, read from its attributes, so no refused call is made (and
            // no error is cleared that an earlier call left for its caller).
            cudaFuncAttributes attributes{};
            check(cudaFuncGetAttributes(&attributes, kernel), "CUDA repair kernel attributes");
            int blocks = 0;
            if (threads <= attributes.maxThreadsPerBlock)
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared_bytes),
                      "CUDA repair one-shot occupancy");
            launches &= blocks > 0;
        }
        if (launches) return threads;
    }
    return configured;
}
} // namespace ldpc::gpu
