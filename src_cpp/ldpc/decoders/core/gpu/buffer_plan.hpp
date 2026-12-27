// buffer_plan.hpp
//
// Collects the device buffers that several owners will need, so that a call can price them before it allocates.
//
// Each owner keeps its own kernel state and size formulas. An optional notice to the parent runs before a buffer grows.
// A request that needs no growth does not raise it.
#pragma once
#include "runtime.hpp"
#include "repair_workspace.hpp"
#include <vector>

namespace ldpc::gpu {
class BufferPlan {
    struct Entry {
        void* buffer;
        size_t count, bytes, retained;
        void (*reserve)(void*, size_t);
        void (*release)(void*) noexcept;
    };
    std::vector<Entry> entries_;
    DeviceGrowthPrice price_;
    size_t applied_ = 0;
    bool releasing_ = false;
public:
    BufferPlan() = default;
    // A releasing plan empties every buffer an owner's workspace visitor names
    // instead of pricing it: the release of exactly what the owner's prepare_device grows.
    explicit BufferPlan(bool releasing) noexcept : releasing_(releasing) {}
    BufferPlan(const BufferPlan&) = delete;
    BufferPlan& operator=(const BufferPlan&) = delete;
    ~BufferPlan() { rollback(); }

    template<class T> void operator()(Buffer<T>& buffer, size_t count) {
        if (releasing_) { buffer = Buffer<T>{}; return; }
        if (count <= buffer.capacity()) return;
        if (applied_) throw std::logic_error("cannot extend an applied CUDA buffer plan");
        const auto bytes = checked_product(count, sizeof(T));
        for (auto& entry : entries_) if (entry.buffer == &buffer) {
            if (count <= entry.count) return;
            entry.count = count; entry.bytes = bytes;
            price_ = {};
            for (const auto& item : entries_) price_.append(item.bytes, item.retained);
            return;
        }
        entries_.push_back({&buffer, count, bytes, buffer.bytes(),
            [](void* p, size_t n) { static_cast<Buffer<T>*>(p)->reserve(n); },
            [](void* p) noexcept { *static_cast<Buffer<T>*>(p) = Buffer<T>{}; }});
        price_.append(bytes, buffer.bytes());
    }
    size_t peak_bytes() const noexcept { return price_.peak; }
    size_t increment_bytes() const noexcept { return price_.increment; }
    // The growth as fresh 256-byte-aligned blocks: what carving it from an arena takes.
    size_t block_bytes() const noexcept {
        size_t total = 0;
        for (const auto& entry : entries_) total += (entry.bytes + 255) / 256 * 256;
        return total;
    }
    // The caller invalidates graphs before this, commits readiness only after
    // all nested/pinned preparation succeeds, then calls commit(). No decoding
    // may run while these buffer references are leased by the plan.
    void reserve() {
        while (applied_ < entries_.size()) {
            const auto& entry = entries_[applied_];
            entry.reserve(entry.buffer, entry.count);
            ++applied_;
        }
    }
    void commit() noexcept { applied_ = 0; entries_.clear(); }
    void rollback() noexcept {
        // A replacement cannot restore the old allocation. Release grown
        // scratch and let the invalidated owner reprepare on its next call.
        while (applied_) {
            const auto& entry = entries_[--applied_];
            entry.release(entry.buffer);
        }
    }
};

struct ReserveBuffers {
    using BeforeGrowth = void (*)(void*) noexcept;
    BeforeGrowth before_growth = nullptr;
    void* context = nullptr;
    template<class T> void operator()(Buffer<T>& buffer, size_t count) {
        if (count <= buffer.capacity()) return;
        // Notify once per reservation, including an allocation that throws.
        // Captured parent pointers must be invalid before any buffer can move.
        if (before_growth) {
            const auto notify = before_growth;
            before_growth = nullptr;
            notify(context);
        }
        buffer.reserve(count);
    }
};
} // namespace ldpc::gpu
