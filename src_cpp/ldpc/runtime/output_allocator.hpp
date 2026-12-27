// output_allocator.hpp
//
// Allocates the output block that a decoder writes and a language binding then
// adopts, together with the deleter that must travel with it.
//
// The block is not initialised. Each returned array owns exactly one
// allocation, and releasing the array returns it to the system: there is no
// hidden cache for the process.

#ifndef LDPC_RUNTIME_OUTPUT_ALLOCATOR_HPP
#define LDPC_RUNTIME_OUTPUT_ALLOCATOR_HPP

#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <utility>

namespace ldpc::runtime {

class OutputAllocator {
public:
    [[nodiscard]] static void* allocate_bytes(std::size_t bytes) {
        // operator new(0) is permitted to return a null pointer.  The binding
        // must be able to hand even an empty array a stable capsule payload,
        // so every allocation owns at least one byte.
        return ::operator new(bytes == 0 ? std::size_t{1} : bytes);
    }

    static void release_bytes(void* pointer) noexcept {
        ::operator delete(pointer);
    }
};

template <typename Element>
struct OutputDeleter {
    void operator()(Element* pointer) const noexcept {
        OutputAllocator::release_bytes(static_cast<void*>(pointer));
    }
};

template <typename Element>
using OutputBuffer = std::unique_ptr<Element[], OutputDeleter<Element>>;

// Construct the receiving owner before releasing the unique owner. A capsule
// allocation failure must leave the allocation owned; a later array failure
// is then handled by the returned capsule. The factory is also the test seam.
template <typename Owner, typename Factory>
[[nodiscard]] inline auto transfer_output_ownership(Owner& storage,
                                                    Factory&& factory) {
    auto owner = std::forward<Factory>(factory)(storage.get());
    (void)storage.release();
    return owner;
}

template <typename Element>
[[nodiscard]] inline OutputBuffer<Element> allocate_output_buffer(
    std::size_t count) {
    if (count >
        std::numeric_limits<std::size_t>::max() / sizeof(Element)) {
        throw std::bad_array_new_length();
    }
    const std::size_t bytes = count * sizeof(Element);
    return OutputBuffer<Element>(static_cast<Element*>(
        OutputAllocator::allocate_bytes(bytes)));
}

}  // namespace ldpc::runtime

#endif  // LDPC_RUNTIME_OUTPUT_ALLOCATOR_HPP
