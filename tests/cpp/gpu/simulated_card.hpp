// A card with a given number of bytes free, for the tests whose refusal, retry or re-admission needs device memory to
// run out: the real card is never filled. The library takes device memory through cudaMalloc alone and reads it through
// cudaMemGetInfo alone, so a test that links with --wrap of those and of cudaFree (cmake/cuda.cmake) decides both:
// while a Scope of `bytes` is open, a request that would take the bytes granted in it past `bytes` is refused, cudaFree
// gives a granted block's bytes back, and cudaMemGetInfo reports what the grants leave of `bytes`. The card's total is
// the real one, so the reserve the library takes of it is too. A refusal is the real allocator's own, of a request no
// card grants (twice this one's memory, which takes nothing), so that its status and the thread's last-error slot are
// what a full card leaves. One Scope at a time, one thread.
#ifndef LDPC_TESTS_CPP_GPU_SIMULATED_CARD_HPP
#define LDPC_TESTS_CPP_GPU_SIMULATED_CARD_HPP

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>

extern "C" cudaError_t __real_cudaMalloc(void**, size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __real_cudaMemGetInfo(size_t*, size_t*);

namespace simulated_card {

constexpr std::size_t kReal = std::numeric_limits<std::size_t>::max();  // no simulated card: the real device
inline std::size_t limit = kReal, used = 0, refusals = 0;
inline std::map<void*, std::size_t> blocks;

inline cudaError_t allocate(void** pointer, std::size_t bytes) {
    if (limit == kReal) return __real_cudaMalloc(pointer, bytes);
    if (bytes > limit - used) {
        ++refusals;
        std::size_t free = 0, total = 0;
        const auto status = __real_cudaMemGetInfo(&free, &total);
        return status == cudaSuccess ? __real_cudaMalloc(pointer, 2 * total) : status;
    }
    const auto status = __real_cudaMalloc(pointer, bytes);
    if (status == cudaSuccess) {
        used += bytes;
        blocks[*pointer] = bytes;
    }
    return status;
}
inline cudaError_t release(void* pointer) {
    if (const auto block = blocks.find(pointer); block != blocks.end()) {
        used -= block->second;
        blocks.erase(block);
    }
    return __real_cudaFree(pointer);
}
inline cudaError_t memory(std::size_t* free, std::size_t* total) {
    const auto status = __real_cudaMemGetInfo(free, total);
    if (limit != kReal && status == cudaSuccess) *free = limit - used;
    return status;
}

// The card left with `bytes` free. `used` counts the blocks of this scope only: what an owner took before it is not
// the scope's.
class Scope {
public:
    explicit Scope(std::size_t bytes) {
        if (limit != kReal) throw std::logic_error("simulated card: one scope at a time");
        limit = bytes;
        used = refusals = 0;
        blocks.clear();
    }
    ~Scope() {
        limit = kReal;
        blocks.clear();
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

}  // namespace simulated_card

#endif  // LDPC_TESTS_CPP_GPU_SIMULATED_CARD_HPP
