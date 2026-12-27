// gpu/window_inner.cuh
//
// DeviceInner, a CUDA window's view of an inner decoder. It borrows the decoder, and batches of windows and live
// streams share it.

#pragma once
#include "../../core/gpu/chunk_stream.hpp"
#include "../../core/gpu/runtime.hpp"
#include "window_workspace.cuh"
#include "../../pipelines/gpu/pipeline_decoder.hpp"
#include "../../sector/gpu/sector_decoder.hpp"
#include "../../sector/shared/physical_matrix_match.hpp"
#include <algorithm>
#include <type_traits>

namespace ldpc::gpu::window_detail {
// Every gather, commit and proof kernel of a window owner gives one
// CTA to a shot. At one shot that CTA is the whole launch, so it takes a wider
// block; a batch fills the device with shots at 128 threads a CTA. Widths stay
// multiples of 32, as the shared logical projection requires.
inline unsigned shot_threads(std::size_t shots) noexcept { return shots == 1 ? 512 : 128; }
template <class T> class DeviceInner {
  Pipeline<T> *pipeline_{};
  SectorDecoderT<T> *sector_{};
  PCM matrix_;
  PipelineOptions<T> options_;
  std::shared_ptr<InnerWorkspace> workspace_ = std::make_shared<InnerWorkspace>();
  std::vector<uint8_t> satisfied_;

public:
  explicit DeviceInner(Pipeline<T> *p) : pipeline_(p) {
    if (!p)
      throw std::invalid_argument("CUDA window inner decoder is null");
  }
  // A pipeline inner (null otherwise).
  Pipeline<T>* pipeline() const noexcept { return pipeline_; }
  // A sector inner (null otherwise).
  SectorDecoderT<T>* sector() const noexcept { return sector_; }
  // The inner's composition seams: the growth of its call scratch, priced as an arena's blocks, prepared (inside a
  // window arena's carving scope) and released back to empty.
  size_t growth_bytes(size_t shots) const {
    return pipeline_ ? pipeline_->growth_bytes(shots) : sector_->arena_bytes(shots);
  }
  void prepare_device(size_t shots) { pipeline_ ? pipeline_->prepare_device(shots) : sector_->prepare_device(shots); }
  void release_workspace() noexcept {
    if (pipeline_) return pipeline_->release_workspace();
    try { sector_->release_workspace(); } catch (...) {}  // a failed join: the device is lost and frees what it held
  }
  // The device counter this inner's decode_device calls add their repair solves
  // to (cumulative; null without one), and its published per-call value.
  const unsigned long long* repair_counter() {
    return pipeline_ ? pipeline_->device_repair_counter() : nullptr;
  }
  void publish_repair_count(unsigned long long cumulative) noexcept {
    if (pipeline_) pipeline_->publish_device_repair_count(cumulative);
  }
  // Attach only while preparing fresh adapters. The outer owner lends one
  // region to sequential inners; the actual borrowed decoder never owns it.
  void share_workspace(const std::shared_ptr<InnerWorkspace>& workspace) {
    if (!workspace || workspace_->bytes())
      throw std::logic_error("CUDA window workspace must bind before first use");
    workspace_ = workspace;
  }
  std::size_t required_workspace_bytes(std::size_t shots) const {
    return sector_ ? checked_product(shots, sizeof(SectorResult)) : 0;
  }
  void reserve_workspace(std::size_t shots) { workspace_->reserve(required_workspace_bytes(shots)); }
  DeviceInner(SectorDecoderT<T> *p, const PCM &matrix) : sector_(p), matrix_(matrix) {
    if (!p)
      throw std::invalid_argument("CUDA window inner decoder is null");
    const auto &model = p->model();
    if (matrix.check_count != model.detector_count() ||
        matrix.bit_count != model.input_parent_count())
      throw std::invalid_argument("CUDA sector matrix shape does not match its window");
    if (!ldpc::sector_detail::physical_matrix_matches(model, matrix))
      throw std::invalid_argument(
          "CUDA sector model does not match its window parent matrix");
    const auto &ex = p->execution();
    options_.gpu.device_id = ex.device_id;
    options_.gpu.chunk_shots = ex.chunk_shots;
    options_.gpu.use_cuda_graph = ex.use_cuda_graph;
    options_.gpu.stream_chunks = ex.stream_chunks;
  }
  const void *identity() const {
    return pipeline_ ? static_cast<const void *>(pipeline_)
                     : static_cast<const void *>(sector_);
  }
  const PipelineOptions<T> &options() const {
    return pipeline_ ? pipeline_->options() : options_;
  }
  const PCM &pcm() const { return pipeline_ ? pipeline_->pcm() : matrix_; }
  int check_count() const { return pcm().check_count; }
  int bit_count() const { return pcm().bit_count; }
  const int *device_error() const {
    return pipeline_ ? pipeline_->device_error()
                     : sector_ ? sector_->device_error() : nullptr;
  }
  size_t workspace_generation() const {
    return workspace_->generation() + (pipeline_ ? pipeline_->workspace_generation()
                                    : sector_->workspace_generation());
  }
  size_t decoder_workspace_bytes() const {
    return pipeline_ ? pipeline_->device_workspace_bytes()
                     : sector_->device_workspace_bytes();
  }
  size_t pinned_workspace_bytes() const {
    return pipeline_ ? pipeline_->pinned_workspace_bytes()
                     : sector_->pinned_workspace_bytes();
  }
  const std::vector<uint8_t> &satisfied() const {
    return pipeline_ ? pipeline_->satisfied() : satisfied_;
  }
  // A full window's physical call. The window has rejected every input byte above 1: no inner scans them again.
  void batch_decode(const HostBatch &batch) {
    if (pipeline_) {
      pipeline_->batch_decode_host(batch.syndromes, batch.shots, batch.output, false, false, true, batch.packed,
                                   batch.stride);
      return;
    }
    const size_t shots = batch.shots;
    satisfied_.resize(shots);
    sector_->batch_decode_host(batch.syndromes, shots, batch.output, false, true, batch.packed, batch.stride);
    for (size_t shot = 0; shot < shots; ++shot)
      satisfied_[shot] = sector_->results()[shot].valid;
  }
  // Repair-backed plain pipelines publish both exact proof outcomes. Error
  // packets reject the call before proof reuse. BP convergence and
  // sector proofs retain the outer original-H verification.
  // A sector owner under proof = logical_sector certifies its logical sector only: the window proves that sector's
  // rows and publishes logical calls only, refusing physical ones with the owner's sentence.
  const char* physical_refusal() const noexcept {
    return sector_ && sector_->options().proof == SectorProof::LogicalSector ? kLogicalSectorPhysicalRefusal
                                                                             : nullptr;
  }
  // The sector a logical-sector owner proves; -1 otherwise.
  int proof_sector() const noexcept { return sector_ ? sector_->proof_sector() : -1; }
  bool has_exact_repair_proof() const noexcept {
    return pipeline_ && pipeline_->options().repair != Repair::None;
  }
  const uint8_t* device_repair_satisfaction() const noexcept {
    return pipeline_->device_repair_satisfaction();
  }
  // count_repairs: add the call's repair solves to repair_counter().
  void decode_device(const uint8_t *input, uint8_t *output, size_t shots, void *stream,
                     bool count_repairs = false) {
    if (pipeline_) {
      // Final original-matrix window proof consumes the physical correction.
      pipeline_->decode_device(input, output, nullptr, shots, stream, count_repairs);
      return;
    }
    reserve_workspace(shots);
    // A logical-sector owner hands the window its candidates' parent bits (its witness); the window proves the
    // proof sector and publishes logical rows only (physical_refusal).
    sector_->decode_window_witness(input, output, reinterpret_cast<SectorResult*>(workspace_->data()), shots,
                                   stream);
    // Window commits prove the final original residual. They never consume
    // an intermediate local convergence flag, so no status-copy kernel is needed.
  }
  // A sector inner's call on result records the caller owns. An owner's adapters share one arena of records, so a
  // call that runs beside another inner's brings its own.
  void decode_ahead(const uint8_t *input, uint8_t *output, SectorResult *results, size_t shots, void *stream) {
    sector_->decode_window_witness(input, output, results, shots, stream);
  }
};
} // namespace ldpc::gpu::window_detail
