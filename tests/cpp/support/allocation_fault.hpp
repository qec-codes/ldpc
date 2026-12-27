// Calling-thread fault iterations for stand-alone tests. Each executable calls
// admission() from its allocation_probe::admit for requests in the iteration.
// Arm allows the first N requests and fails the next.

#ifndef LDPC_TESTS_CPP_SUPPORT_ALLOCATION_FAULT_HPP
#define LDPC_TESTS_CPP_SUPPORT_ALLOCATION_FAULT_HPP

#include <cstddef>
#include <new>

namespace allocation_fault {

thread_local long remaining = -1;
thread_local bool fired = false;
thread_local std::size_t allocations = 0;

struct Arm {
    explicit Arm(long first) {
        remaining = first;
        fired = false;
    }
    Arm(const Arm&) = delete;
    Arm& operator=(const Arm&) = delete;
    ~Arm() { remaining = -1; }
};

void admission() {
    ++allocations;
    if (remaining == 0) {
        fired = true;
        remaining = -1;
        throw std::bad_alloc();
    }
    if (remaining > 0) --remaining;
}

}  // namespace allocation_fault

#include "allocation_probe.hpp"

#if defined(__unix__) || defined(__APPLE__)
// Fault iterations include the over-aligned storage used by the SIMD lanes.
namespace allocation_probe {
void* allocate_aligned(std::size_t bytes, std::align_val_t alignment, bool throwing) {
    admit(bytes, throwing);
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(alignment), bytes ? bytes : 1) == 0) return p;
    throw std::bad_alloc();
}
}  // namespace allocation_probe

LDPC_NOINLINE void* operator new(std::size_t bytes, std::align_val_t alignment) {
    return allocation_probe::allocate_aligned(bytes, alignment, true);
}
LDPC_NOINLINE void* operator new[](std::size_t bytes, std::align_val_t alignment) {
    return ::operator new(bytes, alignment);
}
LDPC_NOINLINE void* operator new(std::size_t bytes, std::align_val_t alignment, const std::nothrow_t&) noexcept {
    try {
        return allocation_probe::allocate_aligned(bytes, alignment, false);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}
LDPC_NOINLINE void* operator new[](std::size_t bytes, std::align_val_t alignment, const std::nothrow_t& tag) noexcept {
    return ::operator new(bytes, alignment, tag);
}
LDPC_NOINLINE void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
#endif

#endif
