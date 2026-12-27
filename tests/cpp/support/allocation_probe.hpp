// Ordinary allocation hooks for stand-alone test executables. Include in
// one translation unit per executable and supply allocation_probe::admit
// to observe a request or throw std::bad_alloc before it reaches the heap.
// The nothrow forms share that heap even when a sanitiser supplies its own
// default nothrow new for temporary buffers such as std::stable_sort's.

#ifndef LDPC_TESTS_CPP_SUPPORT_ALLOCATION_PROBE_HPP
#define LDPC_TESTS_CPP_SUPPORT_ALLOCATION_PROBE_HPP

#include "ldpc/core/platform.hpp"

#include <cstddef>
#include <cstdlib>
#include <new>

namespace allocation_probe {

void admit(std::size_t bytes, bool throwing);

void* allocate(std::size_t bytes, bool throwing) {
    admit(bytes, throwing);
    if (void* value = std::malloc(bytes ? bytes : 1)) return value;
    throw std::bad_alloc();
}

}  // namespace allocation_probe

// Keep the replacement operators out of line so GCC checks the caller's
// actual new/delete pairs. Inlining just one side exposes a spurious free
// or malloc, and inlining both can hide a real mismatch.
LDPC_NOINLINE void* operator new(std::size_t bytes) { return allocation_probe::allocate(bytes, true); }
LDPC_NOINLINE void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
LDPC_NOINLINE void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept {
    try {
        return allocation_probe::allocate(bytes, false);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}
LDPC_NOINLINE void* operator new[](std::size_t bytes, const std::nothrow_t& tag) noexcept {
    return ::operator new(bytes, tag);
}

LDPC_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
LDPC_NOINLINE void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

#endif
