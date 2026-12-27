// device_arena.hpp
//
// One region of device memory shared by owners that run strictly one after another on one stream and never read their
// scratch across calls. Each owner takes its scratch from the start of the region inside its own ArenaScope (the hooks
// are in runtime.hpp), so the region is as large as the largest owner needs.
//
// The region outlives its DeviceArena while any block of it is live, and is freed with the last one.

#pragma once
#include "runtime.hpp"
#include <algorithm>
#include <memory>

namespace ldpc::gpu {
class DeviceArena {
  ArenaRegion* region_ = nullptr;

public:
  DeviceArena() = default;
  ~DeviceArena() { release(); }
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;
  // At least `bytes`; a smaller region is released first (its owners released their blocks).
  void reserve(std::size_t bytes) {
    if (!bytes || (region_ && bytes <= region_->bytes)) return;
    release();
    void* base = nullptr;
    check(allocate_device_buffer(&base, bytes), "cudaMalloc");
    // Published once the registry holds it; a host failure before that frees
    // the unregistered block once.
    try {
      std::unique_ptr<ArenaRegion> region(new ArenaRegion{static_cast<std::byte*>(base), bytes});
      std::lock_guard lock(arena_detail::mutex());
      arena_detail::regions().push_back(region.get());
      region_ = region.release();
    } catch (...) {
      (void)free_device_buffer(base);
      throw;
    }
  }
  // Drops this owner's hold; the region goes now, or with its last live block.
  void release() noexcept {
    if (!region_) return;
    void* base = nullptr;
    {
      std::lock_guard lock(arena_detail::mutex());
      region_->held = false;
      if (!region_->live) {
        auto& regions = arena_detail::regions();
        regions.erase(std::find(regions.begin(), regions.end(), region_));
        base = region_->base;
        delete region_;
      }
    }
    region_ = nullptr;
    if (base) (void)free_device_buffer(base);
  }
  // A fresh scope carving from the region's start (without a region, allocations stay ordinary).
  ArenaScope scope() const noexcept { return {region_}; }
  std::size_t bytes() const noexcept { return region_ ? region_->bytes : 0; }
  std::byte* data() const noexcept { return region_ ? region_->base : nullptr; }
};
// Carves this thread's device allocations from `scope` until destroyed.
class ArenaCarve {
  ArenaScope* previous_;

public:
  explicit ArenaCarve(ArenaScope& scope) noexcept
      : previous_(std::exchange(active_arena_scope, scope.region ? &scope : nullptr)) {}
  ~ArenaCarve() { active_arena_scope = previous_; }
  ArenaCarve(const ArenaCarve&) = delete;
  ArenaCarve& operator=(const ArenaCarve&) = delete;
};
} // namespace ldpc::gpu
