// retained_bytes.hpp
//
// Adds up the heap that an object keeps, in
// requested bytes, with saturating sums.
//
// Charge each allocated object once and each vector at its capacity. A record
// inside another object is part of that object, and a shared or
// borrowed view is not charged again. The count holds neither allocator
// metadata nor physical pages.

#ifndef LDPC_RUNTIME_MEMORY_RETAINED_BYTES_HPP
#define LDPC_RUNTIME_MEMORY_RETAINED_BYTES_HPP

#include <cstddef>
#include <limits>

namespace ldpc::runtime::memory {

class RetainedBytes {
public:
    explicit constexpr RetainedBytes(std::size_t initial = 0) noexcept
        : bytes_(initial) {}

    constexpr void add(std::size_t bytes) noexcept {
        const auto maximum = std::numeric_limits<std::size_t>::max();
        bytes_ = bytes > maximum - bytes_ ? maximum : bytes_ + bytes;
    }

    template <typename Vector>
    void vector(const Vector& values) noexcept {
        constexpr auto width = sizeof(typename Vector::value_type);
        const auto maximum = std::numeric_limits<std::size_t>::max();
        add(values.capacity() > maximum / width
            ? maximum : values.capacity() * width);
    }

    constexpr std::size_t bytes() const noexcept { return bytes_; }

private:
    std::size_t bytes_;
};

}  // namespace ldpc::runtime::memory
#endif  // LDPC_RUNTIME_MEMORY_RETAINED_BYTES_HPP
