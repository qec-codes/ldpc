// allocation_audit.hpp
//
// A diagnostic scope that counts the device memory held by Buffer objects. It is not the total memory of the card:
// drivers, graphs and pinned host memory are not counted.
//
// Open it before an owner is constructed and close it after the owner is destroyed, on one host thread.
#pragma once
#include <array>
#include <cstddef>
#include <limits>
#include <new>
#include <stdexcept>

namespace ldpc::gpu {
class AllocationAudit;
inline thread_local AllocationAudit* active_allocation_audit = nullptr;

class AllocationAudit {
    struct Entry { void* pointer = nullptr; std::size_t bytes = 0; };
    // No host allocation inside a CUDA allocation callback. Exhaustion refuses
    // before allocating on device, so no observation is dropped.
    std::array<Entry, 4096> entries_{};
    std::size_t fail_at_;
public:
    std::size_t attempts = 0, allocations = 0, frees = 0;
    std::size_t live_bytes = 0, peak_bytes = 0, allocation_errors = 0, free_errors = 0;
    explicit AllocationAudit(std::size_t fail_at = std::numeric_limits<std::size_t>::max())
        : fail_at_(fail_at) {
        if (active_allocation_audit) throw std::logic_error("nested CUDA allocation audit");
        active_allocation_audit = this;
    }
    ~AllocationAudit() { active_allocation_audit = nullptr; }
    AllocationAudit(const AllocationAudit&) = delete;
    AllocationAudit& operator=(const AllocationAudit&) = delete;
    std::size_t request(std::size_t bytes) {
        if (attempts++ == fail_at_) throw std::bad_alloc();
        if (bytes > std::numeric_limits<std::size_t>::max() - live_bytes)
            throw std::length_error("CUDA allocation audit size overflow");
        for (std::size_t i = 0; i < entries_.size(); ++i)
            if (!entries_[i].bytes) { entries_[i].bytes = bytes; return i; }
        throw std::length_error("CUDA allocation audit live-entry capacity exhausted");
    }
    void allocated(std::size_t slot, void* pointer) noexcept {
        auto& entry = entries_[slot]; entry.pointer = pointer;
        live_bytes += entry.bytes;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;
        ++allocations;
    }
    void failed(std::size_t slot) noexcept {
        entries_[slot] = {}; ++allocation_errors;
    }
    void released(void* pointer, bool success) noexcept {
        if (!success) { ++free_errors; return; }
        for (auto& entry : entries_) if (entry.pointer == pointer) {
            live_bytes -= entry.bytes; entry = {}; ++frees; return;
        }
        // A scope around warm calls can see destruction of pre-existing storage.
        // Such storage was never included in this scope's live/peak payload.
    }
};
} // namespace ldpc::gpu
