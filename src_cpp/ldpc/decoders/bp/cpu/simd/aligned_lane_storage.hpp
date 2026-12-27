// aligned_lane_storage.hpp
//
// AlignedVector<T>, a std::vector on cache lines of its own, and its allocator.
// All vector kernels keep their lanes in it, so that a whole register can be
// loaded and stored aligned at every width. A block starts and ends on a cache
// line, so the blocks of two workers never share one, however small they are.
//
// BP code includes it through node_lane_backend_internal.hpp. The ensemble's
// serial_ensemble_backend_internal.hpp includes it directly, at the place where
// it needs it. A wider register needs only a larger Alignment argument, which
// is checked at compile time.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_ALIGNED_LANE_STORAGE_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_ALIGNED_LANE_STORAGE_HPP

#include <cstddef>
#include <limits>
#include <new>
#include <vector>

namespace ldpc::ensemble_simd::detail {

// One cache line of the target, at least the widest register.
#if defined(__APPLE__) && defined(__aarch64__)
inline constexpr std::size_t kCacheLineBytes = 128;
#else
inline constexpr std::size_t kCacheLineBytes = 64;
#endif

template <typename T, std::size_t Alignment>
class AlignedAllocator {
public:
    using value_type = T;

    // C++17 aligned new/delete avoids platform allocator pairs. Validate the
    // template contract at compile time and pass the identical alignment to
    // both allocation and deallocation.
    static_assert(Alignment != 0 && (Alignment & (Alignment - 1)) == 0,
                  "allocator alignment must be a nonzero power of two");
    static_assert(Alignment >= alignof(T),
                  "allocator alignment must satisfy the value type");

    AlignedAllocator() noexcept = default;

    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t count) {
        if (count == 0) {
            return nullptr;
        }
#if defined(__APPLE__)
        // One more line, which stays unused: macOS places blocks of one size side by side, and two workers that write
        // neighbouring lines slow each other down.
        count += Alignment / sizeof(T);
#endif
        if (count > (std::numeric_limits<std::size_t>::max() - Alignment) / sizeof(T)) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(
            ::operator new((count * sizeof(T) + Alignment - 1) & ~(Alignment - 1), std::align_val_t{Alignment}));
    }

    void deallocate(T* ptr, std::size_t) noexcept {
        ::operator delete(ptr, std::align_val_t{Alignment});
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };
};

template <typename T,
          typename U,
          std::size_t Alignment>
bool operator==(const AlignedAllocator<T, Alignment>&,
                const AlignedAllocator<U, Alignment>&) noexcept {
    return true;
}

template <typename T,
          typename U,
          std::size_t Alignment>
bool operator!=(const AlignedAllocator<T, Alignment>&,
                const AlignedAllocator<U, Alignment>&) noexcept {
    return false;
}

// Lane-contiguous state, aligned for whole-vector loads and stores at every
// shipped width. One template, instantiated at `float` and at `double`: the
// f64 cross-shot route holds the same arrays with eight-byte lanes.
template <typename Scalar>
using AlignedVector = std::vector<Scalar, AlignedAllocator<Scalar, kCacheLineBytes>>;

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_DECODERS_BP_CPU_SIMD_ALIGNED_LANE_STORAGE_HPP
