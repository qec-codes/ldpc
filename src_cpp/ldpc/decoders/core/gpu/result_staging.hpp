// result_staging.hpp
//
// The pinned host memory that receives a chunk's results. Small results can be written there directly, through mapped
// memory.
#pragma once
#include "runtime.hpp"

namespace ldpc::gpu {
// Small results can be published directly into mapped, cached host staging.
// Unsupported devices/contexts retain the ordinary pinned DMA path.
class ResultStaging {
  uint8_t *host_ = nullptr, *device_ = nullptr;
  size_t capacity_ = 0;
  bool mapped_ = false;
public:
  explicit ResultStaging(bool allow_mapping = false) {
    if (!allow_mapping) return;
    int device = 0, capable = 0;
    unsigned flags = 0;
    check(cudaGetDevice(&device), "mapped result current device");
    check(cudaDeviceGetAttribute(&capable, cudaDevAttrCanMapHostMemory, device), "mapped result capability");
    check(cudaGetDeviceFlags(&flags), "mapped result context flags");
    mapped_ = capable && (flags & cudaDeviceMapHost);
  }
  ResultStaging(const ResultStaging &) = delete;
  ResultStaging &operator=(const ResultStaging &) = delete;
  ~ResultStaging() { if (host_) (void)cudaFreeHost(host_); }
  void reserve(size_t count) {
    if (count <= capacity_) return;
    uint8_t *fresh = nullptr, *alias = nullptr;
    check(cudaHostAlloc(reinterpret_cast<void **>(&fresh), count,
                        mapped_ ? cudaHostAllocMapped : cudaHostAllocDefault), "allocate mapped result");
    if (mapped_) {
      const auto status = cudaHostGetDevicePointer(reinterpret_cast<void **>(&alias), fresh, 0);
      if (status != cudaSuccess) { (void)cudaFreeHost(fresh); check(status, "map result pointer"); }
    }
    if (host_) (void)cudaFreeHost(host_);
    host_ = fresh; device_ = alias; capacity_ = count;
  }
  // Back to empty, keeping the mapping decision; the owner has joined every reader.
  void release() noexcept {
    if (host_) (void)cudaFreeHost(host_);
    host_ = device_ = nullptr; capacity_ = 0;
  }
  uint8_t *data() noexcept { return host_; }
  uint8_t *device_data(size_t count) noexcept { return count <= 4096 ? device_ : nullptr; }
  size_t bytes() const noexcept { return capacity_; }
};
} // namespace ldpc::gpu
