// chunk_stream.hpp
//
// Moves a batch between host and device in chunks, through a bounded number of
// staging slots.
//
// Scratch memory stays on one ordered stream. A slot is filled again only after
// its transfer and its publication on the host have both finished.
#pragma once
#include "runtime.hpp"
#include "buffer_plan.hpp"
#include "result_staging.hpp"
#include "../detail/flat_rows.hpp"
#include "../detail/packed_byte_codec.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <memory>

namespace ldpc::gpu {
// The rows of one host call, syndromes of `checks` bits and outputs of `width`. They hold a byte a bit, one row after
// the other, or, `packed`, eight bits a byte from the lowest bit up: then the syndromes begin `stride` bytes apart,
// their bits beyond the last check are ignored, and the unused bits of an output row are zero. A slot holds a byte a
// bit either way, so a packed row is converted once, between the caller's memory and the pinned slot.
struct HostBatch {
  std::span<const uint8_t> syndromes;
  std::span<uint8_t> output;
  size_t shots, checks, width;
  bool packed = false;
  size_t stride = checks;
  size_t bytes(size_t bits) const noexcept { return packed ? (bits + 7) / 8 : bits; }
  // Refuses, with `mismatch`, blocks of any other size, and an output that overlaps the syndromes.
  void require_shape(const char* mismatch) const {
    if (syndromes.size() != detail::checked_rows_extent(stride, shots, bytes(checks)) ||
        output.size() != checked_product(shots, bytes(width)))
      throw std::invalid_argument(mismatch);
    reject_overlapping_row_blocks(syndromes, shots, bytes(checks), stride, output, shots, bytes(width), bytes(width));
  }
  void stage(uint8_t* pinned, size_t first, size_t count) const {
    if (!checks) return;
    const uint8_t* rows = syndromes.data() + first * stride;
    if (!packed) std::memcpy(pinned, rows, count * checks);
    else for (size_t shot = 0; shot < count; ++shot)
      detail::expand_packed_row(rows + shot * stride, pinned + shot * checks, checks);
  }
  void publish(const uint8_t* rows, size_t first, size_t count) const {
    if (!width) return;
    uint8_t* target = output.data() + first * bytes(width);
    // A row of one bit is its own packed byte.
    if (!packed || width == 1) std::memcpy(target, rows, count * width);
    else for (size_t shot = 0; shot < count; ++shot)
      detail::pack_binary_row(rows + shot * width, target + shot * bytes(width), width);
  }
  // The first output row, a byte a bit: what an owner keeps of an all-zero shot.
  void keep(std::vector<uint8_t>& row) const {
    row.assign(output.begin(), output.end());
    if (!packed) return;
    row.resize(width);
    detail::expand_packed_row(output.data(), row.data(), width);
  }
};
class ChunkStream {
  struct Transfers {
    Stream upload, download;
    struct Events { Event ready, computed, done; } events[2];
  };
  std::unique_ptr<Transfers> transfers_;
  cudaStream_t compute_{};
  bool active_ = false, streaming_ = false;
  size_t submitted_ = 0, published_ = 0;
public:
  struct Job { size_t first = 0, count = 0, slot = 0; };
private:
  std::array<Job, 2> jobs_{};
  size_t depth() const noexcept { return streaming_ ? 2 : 1; }
  void require_active() const {
    if (!active_) throw std::logic_error("CUDA admission is not active");
  }
public:
  struct Slot {
    Buffer<uint8_t> input, result;
    PinnedBuffer<uint8_t> pinned_input;
    ResultStaging pinned_result;
    explicit Slot(bool mapped = false) : pinned_result(mapped) {}
    void download(size_t bytes, cudaStream_t stream) {
      if (!pinned_result.device_data(bytes))
        result.download(pinned_result.data(), bytes, stream);
    }
  };
  std::array<Slot, 2> slots;

  explicit ChunkStream(bool mapped_results = false)
      : slots{{Slot(mapped_results), Slot(mapped_results)}} {}

  ~ChunkStream() { if (active_) drain(compute_); }

  template<class Reserve>
  void visit_device_buffers(size_t input_bytes, size_t result_bytes, bool streaming, Reserve&& reserve) {
    if (active_) throw std::logic_error("cannot reserve during CUDA admission");
    for (size_t i = 0; i < (streaming ? 2U : 1U); ++i) {
      reserve(slots[i].input, input_bytes);
      reserve(slots[i].result, result_bytes);
    }
  }
  void reserve(size_t input_bytes, size_t result_bytes, bool streaming) {
    if (active_) throw std::logic_error("cannot reserve during CUDA admission");
    if (streaming && !transfers_) transfers_ = std::make_unique<Transfers>();
    visit_device_buffers(input_bytes, result_bytes, streaming, ReserveBuffers{});
    for (size_t i = 0; i < (streaming ? 2U : 1U); ++i) {
      auto& slot = slots[i];
      slot.pinned_input.reserve(input_bytes);
      slot.pinned_result.reserve(result_bytes);
    }
  }
  size_t device_bytes() const noexcept {
    size_t bytes = 0;
    for (const auto& slot : slots) bytes += slot.input.bytes() + slot.result.bytes();
    return bytes;
  }
  size_t pinned_bytes() const noexcept {
    size_t bytes = 0;
    for (const auto& slot : slots) bytes += slot.pinned_input.bytes() + slot.pinned_result.bytes();
    return bytes;
  }
  // Every slot's device and pinned storage back to empty, after drain() and outside a session;
  // the owner resets its transport readiness and recaptures graphs that named the slots.
  void release() noexcept {
    for (auto& slot : slots) {
      slot.input = Buffer<uint8_t>{};
      slot.result = Buffer<uint8_t>{};
      slot.pinned_input.release();
      slot.pinned_result.release();
    }
  }
  void drain(cudaStream_t compute) noexcept {
    if (transfers_) (void)cudaStreamSynchronize(transfers_->upload);
    (void)cudaStreamSynchronize(compute);
    if (transfers_) (void)cudaStreamSynchronize(transfers_->download);
  }

  // Begin only after the owner has reserved and warmed its complete cap.
  // The caller owns the compute stream for the lifetime of this session.
  void begin(cudaStream_t compute, bool streaming = true) {
    if (active_) throw std::logic_error("CUDA admission is already active");
    if (streaming && !transfers_)
      throw std::logic_error("CUDA admission transport was not reserved");
    compute_ = compute; streaming_ = streaming;
    submitted_ = published_ = 0; active_ = true;
  }
  size_t pending() const noexcept { return submitted_ - published_; }
  bool full() const noexcept { return pending() == depth(); }

  // Copies the complete input before returning. Execute is called now and is
  // never retained; no caller-owned input or callback survives this boundary.
  template<class Execute>
  void submit(std::span<const uint8_t> input, size_t first, size_t count,
              size_t result_bytes, Execute execute) {
    submit_prepared(input.size(), first, count, result_bytes,
        [&](std::span<uint8_t> destination, size_t, size_t) {
          if (!input.empty()) std::memcpy(destination.data(), input.data(), input.size());
        }, execute);
  }

  // A codec writes straight into the leased pinned slot. Preparation is
  // synchronous and receives only the addressed input bytes, so its borrowed
  // owner need not survive submit. The same queue/event rules cover raw and
  // packed callers, with no second staging block or allocation per chunk.
  template<class Prepare, class Execute>
  void submit_prepared(size_t input_bytes, size_t first, size_t count,
                       size_t result_bytes, Prepare prepare, Execute execute) {
    require_active();
    if (full()) throw std::runtime_error("CUDA admission queue is full; poll a result before pushing");
    const size_t index = submitted_ % depth();
    auto& slot = slots[index];
    if (input_bytes > slot.pinned_input.bytes() || result_bytes > slot.pinned_result.bytes())
      throw std::invalid_argument("CUDA admission exceeds reserved transport capacity");
    prepare(std::span<uint8_t>(slot.pinned_input.data(), input_bytes), first, count);
    try {
      if (streaming_) {
        auto& events = transfers_->events[index];
        slot.input.upload(slot.pinned_input.data(), input_bytes, transfers_->upload);
        events.ready.record(transfers_->upload);
        events.ready.wait(compute_);
        execute(index, count, true);
        if (!result_bytes || slot.pinned_result.device_data(result_bytes)) {
          // Mapped stores (and empty publication) complete on compute itself.
          // front() still joins this slot before host reads or slot reuse.
          events.done.record(compute_);
        } else {
          events.computed.record(compute_);
          events.computed.wait(transfers_->download);
          slot.download(result_bytes, transfers_->download);
          events.done.record(transfers_->download);
        }
      } else execute(index, count, false);
      jobs_[index] = {first, count, index};
      ++submitted_;
    } catch (...) {
      // A partial enqueue may already refer to this slot or owner scratch.
      drain(compute_);
      throw;
    }
  }

  // A ready front stays owned by the transport until acknowledge(). This
  // makes publication retryable if a host allocation or array adoption fails.
  const Job* front(bool wait) {
    require_active();
    if (!pending()) return nullptr;
    const size_t index = published_ % depth();
    if (streaming_) {
      if (wait) transfers_->events[index].done.join();
      else if (!transfers_->events[index].done.ready()) return nullptr;
    } else if (wait) check(cudaStreamSynchronize(compute_), "join CUDA chunk");
    else {
      const auto status = cudaStreamQuery(compute_);
      if (status == cudaErrorNotReady) return nullptr;
      check(status, "query CUDA chunk");
    }
    return &jobs_[index];
  }
  void acknowledge() noexcept { ++published_; }
  void end() {
    require_active();
    if (pending()) throw std::logic_error("CUDA admission still has pending results");
    active_ = false;
  }

  // execute(slot, count, streaming) either captures the whole ordinary
  // transfer/compute call, or only compute+pack into this slot. bytes(count)
  // describes its packed result; publish runs in original chunk order.
  template<class Bytes, class Execute, class Publish>
  void run(const HostBatch& batch, size_t chunk, bool streaming, cudaStream_t compute,
           Bytes bytes, Execute execute, Publish publish) {
    run_prepared(batch.shots, batch.checks, chunk, streaming, compute,
        [&](std::span<uint8_t> pinned, size_t first, size_t count) { batch.stage(pinned.data(), first, count); },
        bytes, execute, publish);
  }

  template<class Prepare, class Bytes, class Execute, class Publish>
  void run_prepared(size_t shots, size_t checks, size_t chunk, bool streaming,
                    cudaStream_t compute, Prepare prepare, Bytes bytes,
                    Execute execute, Publish publish) {
    if (!chunk) throw std::invalid_argument("CUDA chunk must be positive");
    begin(compute, streaming);
    auto finish = [&] {
      const auto job = *front(true);
      // Batch errors consume the failing result, then account later jobs.
      acknowledge();
      publish(slots[job.slot].pinned_result.data(), job.first, job.count);
    };
    try {
      for (size_t first = 0; first < shots;) {
        if (full()) finish();
        const size_t count = std::min(shots - first, chunk);
        submit_prepared(checked_product(count, checks), first, count, bytes(count), prepare, execute);
        first += count;
      }
      while (pending()) finish();
      end();
    } catch (...) {
      const auto error = std::current_exception();
      drain(compute);
      // Already submitted repairs have run. Publish their counters/results
      // before propagating the first failure, without submitting more work.
      while (pending()) {
        const size_t ordinal = published_;
        try { finish(); }
        catch (...) {
          if (published_ == ordinal) acknowledge();
        }
      }
      end();
      std::rethrow_exception(error);
    }
  }
};
} // namespace ldpc::gpu
