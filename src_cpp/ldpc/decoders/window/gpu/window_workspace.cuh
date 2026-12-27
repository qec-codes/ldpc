// gpu/window_workspace.cuh
//
// The buffers of windows that run one after the other on one stream. The state
// of the inner decoders and the immutable plans stay with their own decoders.

#pragma once
#include "../../core/gpu/runtime.hpp"
#include <cstddef>

namespace ldpc::gpu::window_detail {
class InnerWorkspace {
  // Buffer's cudaMalloc base is aligned for SectorResult.
  Buffer<std::byte> storage_;
  std::size_t generation_ = 0;

public:
  void reserve(std::size_t bytes) {
    if (bytes <= storage_.capacity()) return;
    // Every adapter sees this generation, including an allocation that throws.
    ++generation_;
    storage_.reserve(bytes);
  }
  // Back to empty; every adapter sees the new generation and recaptures.
  void release() noexcept {
    ++generation_;
    storage_ = Buffer<std::byte>{};
  }
  std::byte* data() noexcept { return storage_.data(); }
  std::size_t bytes() const noexcept { return storage_.bytes(); }
  std::size_t generation() const noexcept { return generation_; }
};
} // namespace ldpc::gpu::window_detail
