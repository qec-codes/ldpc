// gpu/window_decoder.hpp
//
// SlidingWindowDecoder, sliding windows on CUDA over inner BP, ensemble, repair or sector decoders. The kernels stay in
// window_decoder.cu; no CUDA type may appear here.

#pragma once
#include "../shared/stream_commit.hpp"
#include "../shared/window_plan.hpp"
#include "../../sector/shared/sector_model.hpp"
#include "../../pipelines/gpu/pipeline_decoder.hpp"
#include <memory>
#include <span>
#include <vector>

namespace ldpc { class SectorModel; }
namespace ldpc::gpu {
template <class T> class SectorDecoderT;
using SectorDecoder = SectorDecoderT<float>;
// A window's outer chunk as it was composed (diagnostic; zero until then): the largest chunk in
// [lo, hi] whose aggregate retained growth (distinct inners and outer buffers) fits the device
// allowance and any remaining named window budget. Growth is the price at chunk.
struct WindowChunkRecord {
  size_t lo = 0, hi = 0, budget = 0, chunk = 0, growth = 0;
};
template <class T> class SlidingWindowDecoder {
 public:
  // Engines follow plan.windows() and remain alive and unchanged through this
  // object's destruction. Calls on any borrowed engine must not overlap a
  // window call or one another: the engines share their call scratch. Every engine owns its original, cold window channel priors.
  // A zero outer cap inherits the inners' smallest configured chunk (the
  // window composes within it, composed_chunk_record()). A nonzero cap may only
  // reduce it; full-window physical delegation retains the inner owner's own
  // chunk policy.
  SlidingWindowDecoder(const WindowPlan &, std::vector<Pipeline<T> *> engines,
                       const PCM *logical = nullptr, size_t chunk_shots = 0);
  SlidingWindowDecoder(std::shared_ptr<const WindowPlan>,
                       std::vector<Pipeline<T> *> engines,
                       const PCM *logical = nullptr, size_t chunk_shots = 0);
  // Native sector trajectories use the same resident gather/commit owner.
  // The inner precision matches T. Validate the effective original-parent
  // matrix, including deterministic offsets, against every window slice.
  // `proof_model`: the enclosing whole model of proof = logical_sector
  // inners. The owner certifies the proof scope on it natively
  // (sector_detail::logical_sector_scope, against this window's own original
  // detector and observable matrices): the sector every inner must name and
  // that sector's original rows, the only rows the proof checks; such a window
  // publishes logical calls only.
  SlidingWindowDecoder(std::shared_ptr<const WindowPlan>,
                       std::vector<SectorDecoderT<T>*> engines,
                       const PCM *logical = nullptr, size_t chunk_shots = 0,
                       const SectorModel *proof_model = nullptr);
  ~SlidingWindowDecoder();
  SlidingWindowDecoder(const SlidingWindowDecoder &) = delete;
  SlidingWindowDecoder &operator=(const SlidingWindowDecoder &) = delete;
  // Joined borrowed input and caller-owned output, through the same flat
  // engine. Single-shot failures report through satisfied() unless requested
  // to raise; batch calls keep the raise-by-default contract.
  void decode(std::span<const uint8_t> syndrome, std::span<uint8_t> output,
              bool logical = false, bool raise_unsatisfied = false) {
    batch_decode_flat(syndrome, 1, output, logical, raise_unsatisfied);
  }
  void decode_batch(std::span<const uint8_t> syndromes, size_t shots,
                    std::span<uint8_t> output, bool logical = false,
                    bool raise_unsatisfied = true) {
    batch_decode_flat(syndromes, shots, output, logical, raise_unsatisfied);
  }
  void batch_decode_flat(std::span<const uint8_t> syndromes, size_t shots,
                         std::span<uint8_t> output, bool logical = false,
                         bool raise_unsatisfied = true) {
    batch_decode_host(syndromes, shots, output, logical, raise_unsatisfied, false, 0);
  }
  // The same call with eight bits a byte: `rows` holds a little-endian row of ceil(checks / 8) bytes every `stride`
  // bytes, and `output` takes rows of ceil(width / 8) bytes, one after the other. The bits of a syndrome beyond the
  // last check are ignored, the unused bits of an output row are zero.
  void batch_decode_packed(std::span<const uint8_t> rows, size_t stride, size_t shots, std::span<uint8_t> output,
                           bool logical = false, bool raise_unsatisfied = true) {
    batch_decode_host(rows, shots, output, logical, raise_unsatisfied, true, stride);
  }
  const std::vector<uint8_t> &satisfied() const noexcept;
  size_t device_workspace_bytes() const noexcept;
  size_t pinned_workspace_bytes() const noexcept;
  // Mutable device plus pinned staging owned here, excluding borrowed inners.
  size_t window_workspace_bytes() const noexcept;
  size_t graph_launches() const noexcept;
  size_t graph_captures() const noexcept;
  // The outer chunk a call runs: the composed (or halved) one within each sector inner's own now.
  size_t chunk_shots() const noexcept;
  const WindowChunkRecord& composed_chunk_record() const noexcept;
  // Sector windows: joined release of the outer buffers and transport, a closed live session's
  // storage and every distinct inner's mutable storage (SectorDecoderT::release_workspace), keeping
  // immutable uploads; the next call composes its chunk again against the memory free then.
  // Refuses while a live stream over any of these inners is open.
  void trim();
  // A finite live session borrows this owner's inners exclusively between
  // joined calls. One cohort fits the configured cap; no frame is truncated.
  // `publish_corrections` false withholds each commitment's physical
  // corrections (its columns, logical delta and proof stay); a
  // logical-sector window streams only so.
  void start_stream(size_t shots, bool publish_corrections = true);
  bool stream_publishes_corrections() const;
  // The inners' sentence a logical-sector window's physical calls refuse with; null when they publish.
  const char* physical_refusal() const noexcept;
  int stream_next_round() const;
  // The next round's original rows, a detached copy.
  std::vector<int> stream_next_rows() const;
  void stream_push_round(int round, std::span<const uint8_t> values);
  bool stream_decode_ready();
  const WindowStreamCommit& stream_pending() const;
  void stream_acknowledge();
  void stream_finish(std::span<uint8_t> logical, std::span<uint8_t> satisfied);
  void stream_close();
  size_t stream_shots() const;
  size_t stream_logical_count() const noexcept;
  size_t stream_workspace_bytes() const noexcept;
  size_t stream_row_capacity() const noexcept;
 private:
  void batch_decode_host(std::span<const uint8_t> syndromes, size_t shots, std::span<uint8_t> output, bool logical,
                         bool raise_unsatisfied, bool packed_rows, size_t stride);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
extern template class SlidingWindowDecoder<float>;
extern template class SlidingWindowDecoder<double>;
}  // namespace ldpc::gpu
