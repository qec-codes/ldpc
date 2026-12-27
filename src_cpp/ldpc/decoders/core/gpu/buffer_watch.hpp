// buffer_watch.hpp
//
// Rolls back the device buffers of one owner when growing them fails. The owner
// proves that its list names each buffer once.
//
// The caller owns the storage. Watching allocates nothing and does not change
// the order in which buffers are reserved.
#pragma once
#include "runtime.hpp"
#include <span>

namespace ldpc::gpu {
class BufferWatch {
public:
    struct Entry {
        void* object;
        size_t retained;
        void (*release)(void*, size_t) noexcept;
    };
private:
    std::span<Entry> entries_;
    size_t size_ = 0;
public:
    explicit BufferWatch(std::span<Entry> storage) noexcept : entries_(storage) {}
    BufferWatch(const BufferWatch&) = delete;
    BufferWatch& operator=(const BufferWatch&) = delete;
    ~BufferWatch() { rollback(); }

    // The caller proves its inventory fits storage and each identity occurs
    // once. Observe before replacement; leased Buffers must stay alive/unmoved.
    template<class T> void watch_unique(Buffer<T>& buffer) {
        if (size_ == entries_.size())
            throw std::length_error("CUDA buffer watch capacity exceeded");
        entries_[size_++] = {&buffer, buffer.bytes(),
            [](void* p, size_t retained) noexcept {
                auto& value = *static_cast<Buffer<T>*>(p);
                if (value.bytes() > retained) value = Buffer<T>{};
            }};
    }
    size_t size() const noexcept { return size_; }
    void commit() noexcept { size_ = 0; }
    // Drain work and invalidate affected graphs before release. Replacements
    // cannot restore old allocations; the owner must reset readiness on failure.
    void rollback() noexcept {
        while (size_) {
            const auto& entry = entries_[--size_];
            entry.release(entry.object, entry.retained);
        }
    }
};
} // namespace ldpc::gpu
