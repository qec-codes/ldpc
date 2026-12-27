// runtime.hpp
//
// RAII owners for the CUDA resources that every GPU decoder uses: device,
// stream, event, graph, device buffer and pinned buffer. It also has the checks
// of a CUDA status, of overlapping rows and of binary syndromes.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "allocation_audit.hpp"
namespace ldpc::gpu {
// Preserve the failing call's status across cleanup and subsequent CUDA calls.
// The per-thread last-error slot is mutable and cannot classify an exception.
class CudaError : public std::runtime_error {
  cudaError_t code_;
public:
  CudaError(cudaError_t code, const std::string& message)
      : std::runtime_error(message), code_(code) {}
  cudaError_t code() const noexcept { return code_; }
};
// A collected call whose numbers were not finite. Its rows were published but
// are invalid; the owner stays usable. Never a CudaError.
class NumericalError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};
// A shared device region (DeviceArena, device_arena.hpp) and the carving open on
// this thread. While a scope is open, allocate_device_buffer carves 256-byte
// aligned blocks from the scope's cursor, or falls back to cudaMalloc (counted)
// when a block does not fit; free_device_buffer of a carved block only drops the
// region's live count, and the last drop of a region its owner released frees it.
struct ArenaRegion {
  std::byte* base = nullptr;
  std::size_t bytes = 0, live = 0;
  bool held = true;
};
struct ArenaScope {
  ArenaRegion* region = nullptr;
  std::size_t cursor = 0, carved = 0, fallbacks = 0;
};
inline thread_local ArenaScope* active_arena_scope = nullptr;
namespace arena_detail {
// Never destroyed: owners released during process exit still look here.
inline std::mutex& mutex() { static auto* value = new std::mutex; return *value; }
inline std::vector<ArenaRegion*>& regions() { static auto* value = new std::vector<ArenaRegion*>; return *value; }
} // namespace arena_detail
inline cudaError_t allocate_device_buffer(void** pointer, std::size_t bytes) {
  if (auto* scope = active_arena_scope) {
    auto& region = *scope->region;
    const std::size_t offset = (scope->cursor + 255) / 256 * 256;
    if (offset < region.bytes && bytes <= region.bytes - offset) {
      std::lock_guard lock(arena_detail::mutex());
      *pointer = region.base + offset;
      scope->cursor = offset + bytes;
      scope->carved += bytes;
      ++region.live;
      return cudaSuccess;
    }
    ++scope->fallbacks;
  }
  auto* audit = active_allocation_audit;
  const auto slot = audit ? audit->request(bytes) : 0;
  const auto result = cudaMalloc(pointer, bytes);
  if (audit) {
    if (result == cudaSuccess) audit->allocated(slot, *pointer);
    else audit->failed(slot);
  }
  return result;
}
inline cudaError_t free_device_buffer(void* pointer) noexcept {
  {
    std::lock_guard lock(arena_detail::mutex());
    auto& regions = arena_detail::regions();
    const auto* byte = static_cast<const std::byte*>(pointer);
    for (auto it = regions.begin(); it != regions.end(); ++it) {
      auto* region = *it;
      if (byte < region->base || byte >= region->base + region->bytes) continue;
      if (--region->live || region->held) return cudaSuccess;
      pointer = region->base;  // the released region's last block: free the region
      regions.erase(it);
      delete region;
      break;
    }
  }
  const auto result = cudaFree(pointer);
  if (active_allocation_audit) active_allocation_audit->released(pointer, result == cudaSuccess);
  return result;
}
// The ways a build and a machine disagree, with the remedy named: there is no
// GPU; the driver is older than this build's runtime's major release (code
// runs on any driver of that major, PTX needs one at least as new as the
// runtime); the build carries no code for the GPU and the driver cannot
// compile its PTX; or it carries neither. The versions are CUDA versions as the
// runtime reports them (13040 = 13.4); a compute capability of 0 is one the
// call could not read.
inline std::string explain_version_error(cudaError_t error, int driver, int runtime, int major, int minor) {
  const auto version = [](int v) { return std::to_string(v / 1000) + "." + std::to_string(v % 1000 / 10); };
  const std::string arch = major ? std::to_string(major) + std::to_string(minor) : "<this GPU's NN>";
  switch (error) {
  case cudaErrorNoDevice:
    return " (backend=\"cuda\" needs an NVIDIA GPU; see nvidia-smi and CUDA_VISIBLE_DEVICES, or leave backend out)";
  case cudaErrorInsufficientDriver:
    return " (the driver supports CUDA " + version(driver) + ", this build's runtime is CUDA " + version(runtime) +
           "; install a driver for CUDA " + std::to_string(runtime / 1000) + ".0 or newer)";
  case cudaErrorUnsupportedPtxVersion:
    return " (this build has no code for compute capability " + arch + " and the driver, CUDA " + version(driver) +
           ", cannot compile its CUDA " + version(runtime) + " PTX; install a driver for CUDA " + version(runtime) +
           " or newer, or rebuild with -DCMAKE_CUDA_ARCHITECTURES=" + arch + "-real)";
  case cudaErrorNoKernelImageForDevice:
    return " (this build has neither code nor PTX for compute capability " + arch +
           "; rebuild with -DCMAKE_CUDA_ARCHITECTURES=" + arch + "-real)";
  default:
    return {};
  }
}
// Whether `bytes` of dynamic shared memory need a kernel's opt-in
// (cudaFuncAttributeMaxDynamicSharedMemorySize): above the dynamic ceiling its
// attributes report (48 KiB less its static storage until an opt-in raises it).
inline bool needs_dynamic_shared_optin(std::size_t bytes, const cudaFuncAttributes& attributes) noexcept {
  return bytes > static_cast<std::size_t>(attributes.maxDynamicSharedSizeBytes);
}
inline void check(cudaError_t error, const char *operation) {
  if (error == cudaSuccess) return;
  std::string message = std::string(operation) + ": " + cudaGetErrorString(error);
  if (error == cudaErrorInsufficientDriver || error == cudaErrorUnsupportedPtxVersion ||
      error == cudaErrorNoKernelImageForDevice || error == cudaErrorNoDevice) {
    int driver = 0, device = 0, major = 0, minor = 0;
    (void)cudaDriverGetVersion(&driver);
    if (cudaGetDevice(&device) == cudaSuccess) {
      (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
      (void)cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    }
    (void)cudaGetLastError();
    message += explain_version_error(error, driver, CUDART_VERSION, major, minor);
  }
  // The status thrown here is reported, so where the thread's last-error slot
  // still holds it (a refused allocation, stream or launch shape) it is
  // consumed, and the next launch check on this thread does not report it
  // again. A sticky error stays sticky whatever this slot holds.
  if (cudaPeekAtLastError() == error) (void)cudaGetLastError();
  throw CudaError(error, message);
}
// A refused allocation also leaves cudaErrorMemoryAllocation in the thread's
// last-error slot; a caller that recovers from it clears that status so the
// next launch check does not report it again. Any other status is kept.
inline void clear_refused_allocation() noexcept {
  if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
}
// Every public entry opens this guard before its first launch. The outermost
// one on a thread (owners call each other's entries, so guards nest) empties
// the last-error slot: whatever it holds was left by a call already reported
// or recovered, or by other code on the thread, never by this call, whose
// launches are each checked as they are made.
class DeviceGuard {
  static inline thread_local int depth_ = 0;
  int previous_ = -1;
  bool changed_ = false;

public:
  explicit DeviceGuard(int device) {
    if (depth_ == 0) (void)cudaGetLastError();
    check(cudaGetDevice(&previous_), "cudaGetDevice");
    if (previous_ != device) {
      check(cudaSetDevice(device), "cudaSetDevice");
      changed_ = true;
    }
    ++depth_;
  }
  ~DeviceGuard() {
    --depth_;
    if (changed_)
      (void)cudaSetDevice(previous_);
  }
  DeviceGuard(const DeviceGuard &) = delete;
  DeviceGuard &operator=(const DeviceGuard &) = delete;
};
// The oldest GPU this library builds for is compute capability 8.0 (cmake/cuda.cmake
// refuses older targets). Every leaf owner's preparation refuses an older device by
// name here, before its first launch could fail for want of a kernel image; the
// composed owners (pipelines, windows, streams) prepare such leaves.
inline void require_supported_device(int device) {
  int major = 0, minor = 0;
  check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "CUDA compute capability");
  if (major >= 8) return;
  check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "CUDA compute capability");
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, device), "CUDA device properties");
  throw std::runtime_error("CUDA device " + std::to_string(device) + " (" + properties.name +
                           ") has compute capability " + std::to_string(major) + "." + std::to_string(minor) +
                           ", below 8.0, the oldest GPU this build supports");
}
// Destructors cannot report a CUDA context failure. Operational calls continue
// to use DeviceGuard and check(); this guard is only for best-effort cleanup.
class NoThrowDeviceGuard {
  int previous_ = -1;
  bool changed_ = false;

public:
  explicit NoThrowDeviceGuard(int device) noexcept {
    if (cudaGetDevice(&previous_) == cudaSuccess && previous_ != device)
      changed_ = cudaSetDevice(device) == cudaSuccess;
  }
  ~NoThrowDeviceGuard() noexcept {
    if (changed_)
      (void)cudaSetDevice(previous_);
  }
  NoThrowDeviceGuard(const NoThrowDeviceGuard &) = delete;
  NoThrowDeviceGuard &operator=(const NoThrowDeviceGuard &) = delete;
};
class Stream {
  cudaStream_t stream_{};

public:
  Stream() {
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
          "cudaStreamCreate");
  }
  ~Stream() {
    if (stream_)
      (void)cudaStreamDestroy(stream_);
  }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
  operator cudaStream_t() const noexcept { return stream_; }
  void synchronize() const {
    check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
  }
};
// A recorded point in one stream's order, with the bounded transport's lease
// vocabulary: record() marks where the work reached, wait() orders
// another stream behind it, join() blocks the host until it is past, ready()
// asks without blocking. An owner that leases slots holds one of these per slot.
class Event {
  cudaEvent_t value_{};

public:
  Event() {
    check(cudaEventCreateWithFlags(&value_, cudaEventDisableTiming),
          "create CUDA event");
  }
  ~Event() {
    if (value_)
      (void)cudaEventDestroy(value_);
  }
  Event(const Event &) = delete;
  Event &operator=(const Event &) = delete;
  Event(Event &&other) noexcept : value_(std::exchange(other.value_, nullptr)) {}
  Event &operator=(Event &&other) noexcept {
    std::swap(value_, other.value_);
    return *this;
  }
  void record(cudaStream_t stream) {
    check(cudaEventRecord(value_, stream), "record CUDA event");
  }
  void wait(cudaStream_t stream) {
    check(cudaStreamWaitEvent(stream, value_, 0), "wait for CUDA event");
  }
  // An event never recorded is already past, so an unused slot's lease is free.
  void join() { check(cudaEventSynchronize(value_), "join CUDA event"); }
  bool ready() {
    const auto status = cudaEventQuery(value_);
    if (status == cudaErrorNotReady)
      return false;
    check(status, "query CUDA event");
    return true;
  }
};
// One captured CUDA graph and its executable. An owner keeps its cache keys,
// eviction and warm-up beside it; clear() and destruction release both handles.
struct CudaGraph {
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};

  CudaGraph() = default;
  ~CudaGraph() { clear(); }
  CudaGraph(const CudaGraph &) = delete;
  CudaGraph &operator=(const CudaGraph &) = delete;
  CudaGraph(CudaGraph &&other) noexcept
      : graph(std::exchange(other.graph, nullptr)),
        executable(std::exchange(other.executable, nullptr)) {}
  CudaGraph &operator=(CudaGraph &&other) noexcept {
    std::swap(graph, other.graph);
    std::swap(executable, other.executable);
    return *this;
  }
  void clear() noexcept {
    if (executable)
      (void)cudaGraphExecDestroy(executable);
    if (graph)
      (void)cudaGraphDestroy(graph);
    graph = nullptr;
    executable = nullptr;
  }
};
// Capture body()'s work on `stream` into `target` and instantiate it. A failure
// at any step ends the capture, destroys the partial graph, clears `target`
// and the thread's last error (the exception carries the failure; a later
// launch check must not report it again) and rethrows. The labels name the
// three steps in errors.
template <class Body>
void capture_graph(cudaStream_t stream, CudaGraph &target, Body &&body,
                   const char *begin, const char *end, const char *instantiate) {
  const auto refuse = [&](cudaError_t status, const char *step) {
    target.clear();
    (void)cudaGetLastError();
    check(status, step);
  };
  if (const auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal); status != cudaSuccess)
    refuse(status, begin);
  try {
    body();
    check(cudaStreamEndCapture(stream, &target.graph), end);
  } catch (...) {
    cudaGraph_t abandoned{};
    (void)cudaStreamEndCapture(stream, &abandoned);
    if (abandoned)
      (void)cudaGraphDestroy(abandoned);
    target.clear();
    (void)cudaGetLastError();
    throw;
  }
  if (const auto status = cudaGraphInstantiate(&target.executable, target.graph, 0); status != cudaSuccess)
    refuse(status, instantiate);
}
template <class T> class Buffer {
  T *pointer_{};
  std::size_t capacity_{};

public:
  Buffer() = default;
  ~Buffer() {
    if (pointer_)
      (void)free_device_buffer(pointer_);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  Buffer(Buffer &&other) noexcept
      : pointer_(std::exchange(other.pointer_, nullptr)),
        capacity_(std::exchange(other.capacity_, 0)) {}
  Buffer &operator=(Buffer &&other) noexcept {
    std::swap(pointer_, other.pointer_);
    std::swap(capacity_, other.capacity_);
    return *this;
  }
  void reserve(std::size_t count) {
    if (count <= capacity_)
      return;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::length_error("CUDA buffer size overflow");
    T *fresh{};
    check(allocate_device_buffer(reinterpret_cast<void **>(&fresh), count * sizeof(T)),
          "cudaMalloc");
    if (pointer_)
      (void)free_device_buffer(pointer_);
    pointer_ = fresh;
    capacity_ = count;
  }
  T *data() noexcept { return pointer_; }
  const T *data() const noexcept { return pointer_; }
  std::size_t capacity() const noexcept { return capacity_; }
  std::size_t bytes() const noexcept { return capacity_ * sizeof(T); }
  void upload(const T *source, std::size_t count, cudaStream_t stream) {
    reserve(count);
    if (count)
      check(cudaMemcpyAsync(pointer_, source, count * sizeof(T),
                            cudaMemcpyHostToDevice, stream),
            "cudaMemcpy H2D");
  }
  void download(T *target, std::size_t count, cudaStream_t stream) const {
    if (count > capacity_)
      throw std::length_error("CUDA buffer download exceeds capacity");
    if (count)
      check(cudaMemcpyAsync(target, pointer_, count * sizeof(T),
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpy D2H");
  }
};
// Bounded staging owned by a decoder; callers must join its stream before reuse.
template <class T> class PinnedBuffer {
  T *pointer_{};
  std::size_t capacity_{};
public:
  PinnedBuffer() = default;
  PinnedBuffer(const PinnedBuffer &) = delete;
  PinnedBuffer &operator=(const PinnedBuffer &) = delete;
  ~PinnedBuffer() { if (pointer_) (void)cudaFreeHost(pointer_); }
  void reserve(std::size_t count) {
    if (count <= capacity_) return;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::length_error("CUDA pinned buffer size overflow");
    T *fresh{};
    check(cudaMallocHost(reinterpret_cast<void **>(&fresh), count * sizeof(T)),
          "cudaMallocHost");
    if (pointer_) (void)cudaFreeHost(pointer_);
    pointer_ = fresh;
    capacity_ = count;
  }
  // Back to empty; the owner has joined every copy that may still read it.
  void release() noexcept {
    if (pointer_) (void)cudaFreeHost(pointer_);
    pointer_ = nullptr;
    capacity_ = 0;
  }
  T *data() noexcept { return pointer_; }
  std::size_t bytes() const noexcept { return capacity_ * sizeof(T); }
};
inline void reject_overlapping_rows(std::span<const std::uint8_t> source,
                                    std::span<std::uint8_t> target) {
  if (source.empty() || target.empty())
    return;
  const auto a = reinterpret_cast<std::uintptr_t>(source.data());
  const auto b = reinterpret_cast<std::uintptr_t>(target.data());
  if ((b >= a && b - a < source.size()) || (a >= b && a - b < target.size()))
    throw std::invalid_argument("syndrome and output buffers must not overlap");
}
// The same for two strided row blocks, `rows` rows of `width` bytes every
// `stride` bytes each: only the bytes the rows read and write count, so padding
// between rows is never an alias. Disjoint envelopes answer at once; otherwise
// each source row meets the first target row that ends after it starts.
inline void reject_overlapping_row_blocks(std::span<const std::uint8_t> source, std::size_t source_rows,
                                          std::size_t source_width, std::size_t source_stride,
                                          std::span<std::uint8_t> target, std::size_t target_rows,
                                          std::size_t target_width, std::size_t target_stride) {
  if (source.empty() || target.empty())
    return;
  const auto x = reinterpret_cast<std::uintptr_t>(source.data());
  const auto y = reinterpret_cast<std::uintptr_t>(target.data());
  if (!((y >= x && y - x < source.size()) || (x >= y && x - y < target.size())))
    return;
  for (std::size_t i = 0; i < source_rows; ++i) {
    const std::uintptr_t start = x + i * source_stride, end = start + source_width;
    const std::size_t j = start < y + target_width ? 0
        : target_stride ? (start - y - target_width) / target_stride + 1 : target_rows;
    if (j < target_rows && y + j * target_stride < end)
      throw std::invalid_argument("syndrome and output buffers must not overlap");
  }
}
// Whether every byte of a host row is zero, a word at a time (the zero-row replays).
inline bool all_zero_row(std::span<const std::uint8_t> row) noexcept {
  const std::uint8_t* at = row.data();
  std::size_t left = row.size();
  for (; left >= 8; at += 8, left -= 8) {
    std::uint64_t word;
    std::memcpy(&word, at, 8);
    if (word) return false;
  }
  while (left--) if (*at++) return false;
  return true;
}
// The binary-syndrome contract, in one place for every CUDA family.
// Written as an OR over the span: a byte above one is the
// only way to set a bit above bit zero in the accumulated OR, so one compare at
// the end decides the whole span and the loop retires a vector
// register per iteration. The message stays the caller's, so
// every family keeps its own wording.
inline void require_binary_syndrome(std::span<const std::uint8_t> values,
                                   const char *message) {
  std::uint8_t bits = 0;
  for (const std::uint8_t value : values)
    bits |= value;
  if (bits > 1)
    throw std::invalid_argument(message);
}
// The same contract fused into the copy that stages rows for upload, so the
// input is walked once: the OR rides on the copy and the throw follows it. A
// block binary by type (`binary_known`: a bool array, or rows a conversion
// already checked) is staged as its 0/1 truth values with no check, so no
// byte above one reaches the device either way.
inline void stage_binary_syndrome(std::span<const std::uint8_t> values,
                                  std::uint8_t *target, bool binary_known,
                                  const char *message) {
  if (binary_known) {
    for (std::size_t i = 0; i < values.size(); ++i)
      target[i] = values[i] != 0;
    return;
  }
  std::uint8_t bits = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    bits |= values[i];
    target[i] = values[i];
  }
  if (bits > 1)
    throw std::invalid_argument(message);
}
inline std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::length_error("CUDA shape overflow");
  return a * b;
}
} // namespace ldpc::gpu
