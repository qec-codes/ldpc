// pipeline_decoder_entries.inc
//
// Pipeline<T>'s member definitions: the constructor, the device and host batch
// entries, submission and collection, the configuration and execution
// records, and the read-backs of the last call.
//
// A fragment of pipeline_decoder.cu, included at its own site inside namespace ldpc::gpu, after Pipeline<T>::Impl; it is not a
// self-contained header.

template <class T>
Pipeline<T>::Pipeline(const PCM &p, const std::vector<T> &c,
                      const PipelineOptions<T> &o, const PCM *l,
                      const std::vector<T> *probabilities, const std::vector<double> *quantization_llrs,
                      const std::vector<double> *refine_probabilities) {
  // An omitted queue is planned from the chunk; an explicit one is validated.
  auto resolved = o;
  // An omitted chunk (0) is automatic: the owner's limit here, 65,535, a quarter of that where
  // a further-row hand-off quadruples the repair owner's chunk; the stage one's speed limit
  // narrows it below (its chunk composed at admission).
  const bool automatic = !o.gpu.chunk_shots;
  if (automatic) resolved.gpu.chunk_shots = 65535;
  const bool planned = o.repair_batch_shots == kRepairBatchFromPlan;
  // 'both' runs where a repair solves a failed shot's further rows (above two
  // members, per chunk or on a gathered queue) and is first_two elsewhere.
  resolved.failure_aggregate = ensemble_detail::resolved_failure_aggregate(
      o.failure_aggregate, !o.standalone && o.repair != Repair::None && o.members.size() > 2);
  const bool multiple_rows = ensemble_detail::has_further_failure_rows(o.members.size(), resolved.failure_aggregate);
  // The repair owner's fourfold chunk must stay within its own ceiling.
  const size_t rows = ensemble_detail::failure_row_count(o.members.size(), resolved.failure_aggregate);
  if (multiple_rows) {
    if (automatic) resolved.gpu.chunk_shots = 65535 / rows;
    else if (o.gpu.chunk_shots > 65535 / rows)
      throw std::invalid_argument("CUDA chunk_shots must be in [1,16383] for three or more members with a repair, "
                                  "which solves four rows for a failed shot");
  }
  if (planned)  // queue rows of failed shots from the chunk in shots (repair_batch.hpp)
    resolved.repair_batch_shots = o.standalone || o.repair == Repair::None
        ? 0 : RepairBatchPlan::planned_batch(resolved.gpu.chunk_shots);
  else if (o.repair_batch_shots) {
    // An explicit queue of four-row quadruples counts rows and holds whole quadruples: rounded up to a multiple
    // of four, so its ring (whole batches) is too and no quadruple straddles a flush, as on the planned queue;
    // at the ceiling, 65,532 (the largest multiple of four in range).
    if (multiple_rows && o.repair_batch_shots <= 65535)
      resolved.repair_batch_shots = std::min<size_t>((o.repair_batch_shots + rows - 1) / rows * rows,
                                                     65535 / rows * rows);
    if (resolved.repair_batch_shots > 65535)
      throw std::invalid_argument("repair_batch_shots must be in [0,65535]");
    if (o.standalone || o.repair == Repair::None)
      throw std::invalid_argument("repair_batch_shots requires a BP+LSD/OSD pipeline");
  }
  if (o.standalone || o.members.empty()) {
    if (!o.member_min_sum_normalizations.empty() || !o.member_min_sum_offsets.empty())
      throw std::invalid_argument("member numeric overrides require a CUDA ensemble");
    if (o.convergence_check != SerialEnsembleConvergenceCheck::RoundBoundary)
      throw std::invalid_argument("convergence_check requires a CUDA ensemble");
    // Without members either cutoff is inert, as one member ignores it.
    if (o.member_cutoff != GpuMemberCutoff::CompleteRound && o.member_cutoff != GpuMemberCutoff::Arrival)
      throw std::invalid_argument("unsupported CUDA member_cutoff");
    if (resolved.failure_aggregate != SerialEnsembleFailureAggregate::FirstTwo)
      throw std::invalid_argument("failure_aggregate requires a CUDA ensemble");
  } else {
    validate_ensemble_configuration<T>(o.members, o.bp, o.correction_limit,
        resolved.gpu, o.score_arithmetic,
        o.member_min_sum_normalizations, o.member_min_sum_offsets);
    // The one-member bypass never builds the ensemble owner; refuse its
    // policies here in the owner's words.
    validate_ensemble_policies(o.members, o.gpu, o.correction_limit,
                               o.convergence_check, o.failure_aggregate,
                               o.member_cutoff);
  }
  DeviceGuard guard(o.gpu.device_id);
  impl_ = std::make_unique<Impl>(p, c, resolved, l, probabilities, quantization_llrs, refine_probabilities,
                                 automatic && !o.standalone && o.members.size() > 1);
  impl_->deferred_batch = resolved.repair_batch_shots;
  impl_->deferred_planned = planned;
  impl_->automatic = automatic;
  if (automatic && !o.standalone) {
    // A cohort's speed limit: the largest power of two whose launch the whole cohort holds within
    // its plan's budget (above it the cohort refills), never below the floor; its plan is re-run there.
    auto& limit = impl_->options.gpu.chunk_shots;
    if (impl_->ensemble) limit = std::min(limit, impl_->ensemble->plan_whole_cohort(limit));
    if (!impl_->osd && !impl_->lsd && o.members.size() < 2) impl_->limit_stage_one_chunk();
    // A planned queue follows the limit as it would a named chunk (queue rows of failed shots, repair_batch.hpp).
    if (planned && impl_->deferred_batch) impl_->deferred_batch = RepairBatchPlan::planned_batch(limit);
  }
}
template <class T> Pipeline<T>::~Pipeline() {
  if (impl_) {
    NoThrowDeviceGuard guard(impl_->options.gpu.device_id);
    impl_.reset();
  }
}
template <class T>
void Pipeline<T>::decode_device(const uint8_t *syndromes, uint8_t *output,
                                uint8_t *satisfied, size_t shots, void *stream, bool count_repairs) {
  auto &p = *impl_;
  p.host_work_available = false;
  if (shots > p.options.gpu.chunk_shots)
    throw std::invalid_argument("device pipeline shots exceed chunk_shots");
  if (!shots) return;
  // A composing owner runs on its own stream over this owner's posteriors,
  // flags and repair scratch. An outstanding submission still holds all of
  // them, so the composition waits for the collect.
  DeviceGuard guard(p.options.gpu.device_id);
  p.reserve_device(shots);
  // A composing owner may prove its final correction independently. Retain
  // required repair status internally and omit the bare BP success copy.
  auto *status = satisfied ? satisfied
                          : (p.osd || p.lsd) ? p.satisfaction.data() : p.success.data();
  p.run_device(shots, false, syndromes, output, status, static_cast<cudaStream_t>(stream), nullptr, false, 0,
               nullptr, count_repairs && p.device_solves.capacity() ? p.device_solves.data() : nullptr);
}
template <class T>
const unsigned long long* Pipeline<T>::device_repair_counter() {
  auto& p = *impl_;
  if (!p.osd && !p.lsd) return nullptr;
  if (!p.device_solves.capacity()) {
    DeviceGuard guard(p.options.gpu.device_id);
    p.device_solves.reserve(1);
    check(cudaMemset(p.device_solves.data(), 0, sizeof(unsigned long long)), "clear repair count");
    p.solves_seen = 0;
  }
  return p.device_solves.data();
}
template <class T>
void Pipeline<T>::publish_device_repair_count(unsigned long long cumulative) noexcept {
  auto& p = *impl_;
  // The count only grows: a value at or below the last published (a call that ran no counted solve) is 0.
  p.invocations = cumulative > p.solves_seen ? size_t(cumulative - p.solves_seen) : 0;
  p.solves_seen = std::max(p.solves_seen, cumulative);
}
template <class T>
const uint8_t* Pipeline<T>::device_repair_satisfaction() const noexcept {
  return impl_->satisfaction.data();
}
template <class T> const PCM &Pipeline<T>::pcm() const noexcept {
  return impl_->pcm;
}
template <class T> const int *Pipeline<T>::device_error() const noexcept {
  return impl_->ensemble ? impl_->ensemble->device_error() : nullptr;
}
template <class T> size_t Pipeline<T>::workspace_generation() const noexcept {
  return impl_->workspace_generation;
}
template <class T> PipelineMemoryAdmission Pipeline<T>::memory_admission() const noexcept {
  const auto& p = *impl_;
  return {p.combined_queries, p.combined_free, p.combined_allowance, p.combined_peak};
}
template <class T> size_t Pipeline<T>::growth_bytes(size_t shots) {
  auto& p = *impl_;
  BufferPlan plan;
  p.visit_device_buffers(shots, true, plan);
  if (p.bp) p.bp->append_workspace(plan, shots);
  else if (p.ensemble) p.ensemble->append_workspace(plan, shots);
  if (p.osd) p.osd->append_workspace(plan, shots * p.queue_rows(), p.osd->worker_slot_limit());
  else if (p.lsd) p.lsd->append_workspace(plan, shots * p.queue_rows(), p.lsd->worker_slot_limit());
  return plan.block_bytes();
}
template <class T> void Pipeline<T>::prepare_device(size_t shots) {
  auto& p = *impl_;
  DeviceGuard guard(p.options.gpu.device_id);
  p.clear_graphs(); ++p.workspace_generation;
  // Recorded first: release_workspace must reach a growth that fails part-way.
  p.prepared_shots = std::max(p.prepared_shots, shots);
  p.reserve_device(shots);
  if (p.bp) p.bp->prepare_device(shots);
  else if (p.ensemble) p.ensemble->prepare_device(shots);
  if (p.osd) p.osd->prepare_device(shots * p.queue_rows());
  else if (p.lsd) p.lsd->prepare_device(shots * p.queue_rows());
}
template <class T> void Pipeline<T>::release_workspace() noexcept {
  auto& p = *impl_;
  NoThrowDeviceGuard guard(p.options.gpu.device_id);
  // The visitors that name what a prepare (or an ordinary call) grew, at the shots it grew for.
  BufferPlan release(true);
  // A named array, not a braced list in the range-for: CUDA 13.0's front end rewrites that list into a GNU
  // statement expression the host compiler rejects. The two counts are read once, before the loop.
  const size_t release_shots[] = {p.prepared_shots, p.device_capacity_shots};
  for (const size_t shots : release_shots) {
    if (!shots) continue;
    p.device_capacity_shots = 0;  // visit_device_buffers names its first block above this only
    p.visit_device_buffers(shots, true, release);
    if (p.bp) p.bp->append_workspace(release, shots);
    else if (p.ensemble) p.ensemble->append_workspace(release, shots);
  }
  if (p.osd) p.osd->release_workspace();
  else if (p.lsd) p.lsd->release_workspace();
  p.invalidate_preparation();
  p.prepared_shots = 0;
}
template <class T>
void Pipeline<T>::batch_decode_flat(std::span<const uint8_t> s, size_t shots,
                                    std::span<uint8_t> out, bool logical,
                                    bool raise_unsatisfied, bool binary_known) {
  batch_decode_host(s, shots, out, logical, raise_unsatisfied, binary_known);
}
template <class T>
void Pipeline<T>::batch_decode_device_into(DeviceByteView input, DeviceByteView out,
                                           size_t shots, bool logical, bool defer_validation,
                                           bool raise_unsatisfied) {
  auto& p = *impl_;
  if (shots > p.options.gpu.chunk_shots)
    throw std::invalid_argument("CUDA device batch shots exceed chunk_shots");
  if (logical && !p.logical_present)
    throw std::invalid_argument("logical_observables must be supplied at construction");
  const size_t width = logical ? size_t(p.logical_count) : size_t(p.pcm.bit_count);
  if (input.bytes != checked_product(shots, p.pcm.check_count) ||
      out.bytes != checked_product(shots, width))
    throw std::invalid_argument("CUDA device batch shape mismatch");
  reject_device_overlap(input, out);
  DeviceGuard guard(p.options.gpu.device_id);
  const CUcontext context = device_stream_context(p.stream);
  CUcontext current{};
  check_driver(device_borrow_driver().current(&current), "CUDA device array current context");
  if (!current) {
    check(cudaSetDevice(p.options.gpu.device_id), "initialise CUDA device array thread context");
    check_driver(device_borrow_driver().current(&current), "CUDA device array initialised context");
  }
  if (current != context)
    throw std::invalid_argument("CUDA device arrays require decoder context to be current");
  validate_device_view(input, p.options.gpu.device_id, context);
  validate_device_view(out, p.options.gpu.device_id, context);
  if (!shots) { p.prepare_publication(0); return; }
  // An automatic owner composes a resident batch as a host call of its kind and refuses one
  // above the chunk it can hold (a call publishing posteriors: 2,048).
  p.compose_automatic_chunk(shots, logical);
  if (p.automatic && shots > p.chunk())
    throw std::invalid_argument("CUDA device batch shots exceed chunk_shots");
  if (!p.resident) p.resident = std::make_unique<typename Impl::ResidentState>();
  auto& r = *p.resident;
  // Drain before any exception can release borrowed language objects. This also
  // covers partially enqueued stream waits, validation, warmup or capture.
  struct Drain {
    cudaStream_t stream; bool active = true;
    ~Drain() { if (active) (void)cudaStreamSynchronize(stream); }
  } drain{p.stream};
  wait_device_view(input, r.ready, p.stream);
  if (out.ready_stream != input.ready_stream) wait_device_view(out, r.ready, p.stream);
  if (input.bytes && !defer_validation) {
    r.host_invalid.reserve(sizeof(unsigned));
    auto* mapped = r.host_invalid.device_data(sizeof(unsigned));
    if (input.bytes <= 4096 && mapped) {
      // One CTA writes a complete result, avoiding a memset, global atomic and
      // four-byte DMA. The ordinary event join makes mapped stores host-visible.
      validate_small_device_binary<<<1, 256, 0, p.stream>>>(
          reinterpret_cast<const uint8_t*>(input.address), input.bytes,
          reinterpret_cast<unsigned*>(mapped));
    } else {
      r.invalid.reserve(1);
      check(cudaMemsetAsync(r.invalid.data(), 0, sizeof(unsigned), p.stream), "clear device syndrome check");
      const auto blocks = unsigned(std::min(size_t(65535), (input.bytes + 255) / 256));
      validate_device_binary<<<blocks, 256, 0, p.stream>>>(
          reinterpret_cast<const uint8_t*>(input.address), input.bytes, r.invalid.data());
      r.invalid.download(reinterpret_cast<unsigned*>(r.host_invalid.data()), 1, p.stream);
    }
    check(cudaGetLastError(), "validate device syndrome");
    r.completed.record(p.stream); r.completed.join();
    unsigned invalid = 0; std::memcpy(&invalid, r.host_invalid.data(), sizeof(invalid));
    if (invalid > 1)
      throw std::invalid_argument("syndrome entries must be binary");
  }
  p.reserve_device(shots);
  if (logical && p.output.bytes() < checked_product(shots, p.pcm.bit_count)) {
    ++p.workspace_generation; p.clear_graphs();
    p.output.reserve(checked_product(shots, p.pcm.bit_count));
  }
  const size_t posterior_bits = p.options.collect_posteriors ? p.pcm.bit_count : 0;
  // Deferred validation widens the grid so pack_result also ORs the input bytes.
  const size_t work = std::max({shots, checked_product(shots, posterior_bits),
                                defer_validation ? (input.bytes + 15) / 16 : 0});
  const auto blocks = unsigned(std::min(size_t(65535), (work + 255) / 256));
  const auto layout = result_layout<T>(shots, posterior_bits, 0, p.options.gpu.collect_statistics,
                                       defer_validation ? blocks : 0);
  if (r.host.bytes() < layout.bytes ||
      (!r.host.device_data(layout.bytes) && r.metadata.bytes() < layout.bytes)) {
    ++p.workspace_generation; p.clear_graphs();
    r.host.reserve(layout.bytes);
    if (!r.host.device_data(layout.bytes)) r.metadata.reserve(layout.bytes);
  }
  p.prepare_publication(shots);
  auto launch = [&] {
    auto* physical = logical ? p.output.data() : reinterpret_cast<uint8_t*>(out.address);
    p.run_device(shots, logical, reinterpret_cast<const uint8_t*>(input.address),
                 physical, p.satisfaction.data(), p.stream,
                 logical ? reinterpret_cast<uint8_t*>(out.address) : nullptr);
    auto* mapped = r.host.device_data(layout.bytes);
    auto pack = [&]<bool CaptureWork>() {
      pack_result<T, CaptureWork><<<blocks, 256, 0, p.stream>>>(mapped ? mapped : r.metadata.data(), layout,
          p.posterior.data(), nullptr, p.success.data(), p.satisfaction.data(),
          (p.osd || p.lsd) ? p.active.data() : nullptr,
          p.iterations.data(), p.selected.data(), p.ensemble ? p.ensemble->device_error() : nullptr,
          shots, posterior_bits, 0,
          p.ensemble ? p.ensemble->device_work_counters() : nullptr,
          defer_validation ? reinterpret_cast<const uint8_t*>(input.address) : nullptr, input.bytes);
    };
    if (p.options.gpu.collect_statistics) pack.template operator()<true>();
    else pack.template operator()<false>();
    check(cudaGetLastError(), "pack CUDA resident metadata");
    if (!mapped) r.metadata.download(r.host.data(), layout.bytes, p.stream);
  };
  typename Impl::ResidentState::Entry* cached = nullptr;
  for (auto& entry : r.entries)
    if (entry.graph.executable && entry.graph.shots == shots && entry.graph.logical == logical &&
        entry.input == input.address && entry.output == out.address &&
        entry.defer_validation == defer_validation) cached = &entry;
  if (!p.options.gpu.use_cuda_graph || shots > 1) launch();
  else if (cached) {
    check(cudaGraphLaunch(cached->graph.executable, p.stream), "launch CUDA resident graph");
    cached->graph.age = ++p.graph_age;
  } else {
    auto& entry = *std::min_element(std::begin(r.entries), std::end(r.entries),
        [](const auto& a, const auto& b) { return a.graph.age < b.graph.age; });
    entry.graph.clear();
    launch(); p.stream.synchronize();
    capture_graph(p.stream, entry.graph, launch, "capture CUDA resident graph",
                  "end CUDA resident capture", "instantiate CUDA resident graph");
    entry.graph.shots = shots; entry.graph.logical = logical; entry.graph.age = ++p.graph_age;
    entry.input = input.address; entry.output = out.address; entry.defer_validation = defer_validation;
    ++p.graph_capture_count;
  }
  r.completed.record(p.stream); r.completed.join();
  drain.active = false;
  bool failed = false, bad = false;
  if (defer_validation)
    for (size_t b = 0; b < blocks; ++b) bad |= r.host.data()[layout.check + b] != 0;
  // A nonbinary input outranks every error the call reports.
  try { p.publish_chunk(r.host.data(), 0, HostBatch{}, shots, failed); }
  catch (const std::runtime_error&) {
    if (bad) throw std::invalid_argument("syndrome entries must be binary");
    throw;
  }
  if (bad) throw std::invalid_argument("syndrome entries must be binary");
  if (failed && raise_unsatisfied && (p.osd || p.lsd) && !p.options.standalone)
    throw_unsatisfied(p.options.repair);
}
template <class T>
void Pipeline<T>::batch_decode_packed(std::span<const uint8_t> rows, size_t stride, size_t shots,
                                      std::span<uint8_t> output, bool logical, bool raise_unsatisfied) {
  batch_decode_host(rows, shots, output, logical, raise_unsatisfied, true, true, stride);
}
template <class T>
void Pipeline<T>::batch_decode_host(std::span<const uint8_t> s, size_t shots, std::span<uint8_t> out, bool logical,
                                    bool raise_unsatisfied, bool validated, bool packed, size_t stride) {
  auto &p = *impl_;
  DeviceGuard guard(p.options.gpu.device_id);
  if (p.host_work) p.host_work->fill(0);
  p.host_work_available = true;
  p.invocations = 0;
  p.reset_refine_counts();
  if (logical && !p.logical_present)
    throw std::invalid_argument(
        "logical_observables must be supplied at construction");
  const size_t width = logical ? p.logical_count : p.pcm.bit_count;
  const size_t checks = static_cast<size_t>(p.pcm.check_count);
  const HostBatch batch{s, out, shots, checks, width, packed, packed ? stride : checks};
  batch.require_shape("CUDA batch shape mismatch");
  const bool zero_shot = p.zero_shot(s, shots);
  if (zero_shot && p.zero_rows[logical].held) return p.replay_zero(p.zero_rows[logical], batch);
  // The binary check (unless `validated`) is the first chunk's staging copy below.
  // A host call that grows nothing leaves a composing owner's graphs valid:
  // every growth below, nested owners' included, advances the generation.
  p.prepare_publication(shots);
  bool failed = false;
  // Every stage is prepared for one chunk first; a device that cannot hold
  // chunk_shots steps the chunk down here.
  // Streaming and the deferred queue follow the chunk, so admit until it holds.
  // A planned queue the device cannot hold repairs per chunk instead.
  bool streaming = false, deferred = false;
  p.compose_automatic_chunk(shots, logical);
  p.admit_host_workspace(shots);
  do {
    for (size_t admitted = 0; admitted != p.chunk();) {
      admitted = p.chunk();
      streaming = p.options.gpu.stream_chunks && shots > admitted;
      deferred = p.deferred_batch && shots > admitted;
      p.admit_chunk(shots, streaming, !deferred);
    }
  } while (deferred && !p.begin_repair_batch(streaming, shots));
  p.keep_automatic_chunk(logical);
  const size_t posterior_bits = p.options.collect_posteriors ? p.pcm.bit_count : 0;
  size_t first = 0;
  auto flush = [&](bool final) {
    if (deferred) p.flush_repair_batch(final, logical, batch, failed);
  };
  try {
    p.io.run_prepared(shots, p.pcm.check_count, p.chunk(), streaming, p.stream,
        [&](std::span<uint8_t> destination, size_t base, size_t count) {
          // ChunkStream invokes execute synchronously after this preparation.
          first = base;
          if (destination.empty()) return;
          if (packed || (base && !validated)) return batch.stage(destination.data(), base, count);
          const auto rows = s.subspan(base * checks, destination.size());
          // The first chunk's staging carries the whole call's binary check, before
          // any chunk executes: the later rows are scanned, the first checked as copied.
          if (!validated) require_binary_syndrome(s.subspan(rows.size()), "syndrome entries must be binary");
          stage_binary_syndrome(rows, destination.data(), validated, "syndrome entries must be binary");
        },
        [&](size_t count) { return result_layout<T>(count, posterior_bits, width, p.options.gpu.collect_statistics).bytes; },
        [&](size_t slot, size_t count, bool streamed) { p.execute(count, logical, slot, streamed, deferred, first); },
        [&](const uint8_t* packet, size_t base, size_t count) {
          if (deferred) {
            const auto layout = result_layout<T>(count, posterior_bits, width, p.options.gpu.collect_statistics);
            auto& q = *p.repair_batch;
            // Queue rows: a four-row hand-off reserves 4 a failed shot whatever it solves.
            for (size_t i = 0; i < count; ++i) q.pending += packet[layout.active + i] ? p.queue_rows() : 0;
            q.peak_pending = std::max(q.peak_pending, q.pending);
          }
          // Count gathered rows before numerical-error publication. The transport
          // drains and publishes later accepted jobs before returning an error;
          // the outer catch then repairs the remaining valid rows exactly once.
          p.publish_chunk(packet, base, batch, count, failed, deferred);
          flush(false);
        });
  } catch (...) {
    const auto error = std::current_exception();
    try { flush(true); } catch (...) { p.io.drain(p.stream); }
    std::rethrow_exception(error);
  }
  try { flush(true); }
  catch (...) { p.io.drain(p.stream); throw; }
  if (failed && raise_unsatisfied && (p.osd || p.lsd) && !p.options.standalone)
    throw_unsatisfied(p.options.repair);
  if (zero_shot) p.keep_zero(p.zero_rows[logical], batch);
}
template <class T>
void Pipeline<T>::batch_decode_channels(std::span<const uint8_t> s, size_t shots, std::span<const T> llrs,
                                        std::span<uint8_t> out, bool logical, bool binary_known) {
  auto &p = *impl_;
  const size_t checks = p.pcm.check_count, bits = p.pcm.bit_count, width = logical ? p.logical_count : bits;
  if (llrs.size() != checked_product(shots, bits))
    throw std::invalid_argument("CUDA batch channel shape mismatch");
  HostBatch{s, out, shots, checks, width, false, checks}.require_shape("CUDA batch shape mismatch");
  // Each solve publishes a call of one shot, so the blocks of the whole call are held aside until the last.
  p.prepare_publication(shots);
  auto posterior = std::exchange(p.host_posterior, {});
  auto success = std::exchange(p.host_success, {}), satisfied = std::exchange(p.host_satisfied, {});
  auto iterations = std::exchange(p.host_iterations, {}), selected = std::exchange(p.host_selected, {});
  size_t invocations = 0;
  for (size_t shot = 0; shot < shots; ++shot) {
    set_standalone_channel(llrs.subspan(shot * bits, bits));
    decode(s.subspan(shot * checks, checks), out.subspan(shot * width, width), logical, binary_known);
    std::copy(p.host_posterior.begin(), p.host_posterior.end(), posterior.begin() + shot * p.host_posterior.size());
    success[shot] = p.host_success[0];
    satisfied[shot] = p.host_satisfied[0];
    iterations[shot] = p.host_iterations[0];
    selected[shot] = p.host_selected[0];
    invocations += p.invocations;
  }
  p.host_posterior.swap(posterior);
  p.host_success.swap(success);
  p.host_satisfied.swap(satisfied);
  p.host_iterations.swap(iterations);
  p.host_selected.swap(selected);
  p.invocations = invocations;
}
template <class T> void Pipeline<T>::warm(size_t shots, bool logical) {
  if (!shots) return;
  auto &p = *impl_;
  if (logical && !p.logical_present)
    throw std::invalid_argument(
        "logical_observables must be supplied at construction");
  // A zero syndrome, so the warm batch reaches every stage this shape's graph
  // has to hold without entering a repair only an unsatisfied shot reaches.
  // The scratch dies here; only the captured graphs outlive the call.
  const size_t width = logical ? size_t(p.logical_count) : size_t(p.pcm.bit_count);
  // A batch replays one graph per chunk shape. Off the
  // streamed route every chunk fills the same slot, so a full chunk and, where
  // the batch does not divide, its remainder are the whole key set: warm those
  // and stop. A gathered-repair batch keys its chunks apart from per-chunk
  // repair, so its warm must stay longer than one chunk: a second full chunk
  // stands in for a remainder it lacks. The streamed route alternates slots and
  // puts its remainder on whichever the chunk count lands on, so there the
  // whole batch is warmed.
  {
    DeviceGuard guard(p.options.gpu.device_id);
    p.compose_automatic_chunk(shots, logical);  // the chunk this batch will run at
  }
  const size_t chunk = p.chunk();
  const size_t remainder = shots % chunk ? shots % chunk : p.deferred_batch ? chunk : 0;
  const size_t warm_shots = !p.options.gpu.stream_chunks && shots > chunk ? chunk + remainder : shots;
  // The warm's zero rows and their outputs, priced before they exist.
  const size_t row_bytes = runtime::saturating_sum(size_t(p.pcm.check_count), width);
  runtime::require_host_growth("this CUDA warm-up's zero syndromes and outputs",
                               runtime::saturating_bytes(warm_shots, row_bytes), warm_shots, row_bytes);
  std::vector<uint8_t> syndromes(checked_product(warm_shots, p.pcm.check_count), 0);
  std::vector<uint8_t> corrections(checked_product(warm_shots, width), 0);
  p.plan_shots = shots;
  try {
    batch_decode_flat(syndromes, warm_shots, corrections, logical, false);
  } catch (...) {
    p.plan_shots = 0;
    throw;
  }
  p.plan_shots = 0;
  // The host blocks a call publishes into are sized by the batch, so a
  // shortened warm would leave the first real call to grow and
  // first-touch them. Size them for the batch that was asked for.
  p.prepare_publication(shots);
}
template <class T> int Pipeline<T>::bit_count() const noexcept {
  return impl_->pcm.bit_count;
}
template <class T> int Pipeline<T>::check_count() const noexcept {
  return impl_->pcm.check_count;
}
template <class T> int Pipeline<T>::logical_count() const noexcept {
  return impl_->logical_count;
}
template <class T> bool Pipeline<T>::has_logical_observables() const noexcept {
  return impl_->logical_present;
}
template <class T>
const PipelineOptions<T> &Pipeline<T>::options() const noexcept {
  return impl_->options;
}
template <class T> size_t Pipeline<T>::window_chunk_shots() const noexcept {
  const auto &p = *impl_;
  const size_t limit = p.options.gpu.chunk_shots;
  return p.automatic && !p.osd && !p.lsd && !p.ensemble ? std::min(limit, Impl::kFewestAlone) : limit;
}
template <class T>
const detail::ConfigurationRecord& Pipeline<T>::inference_record() const {
  const auto &p = *impl_;
  if (p.inference_stale) {
    // A runtime LLR override replaces the construction prior regardless of its
    // original spelling; preserve that provenance but name the current boundary.
    p.inference.array("channel_llrs", p.standalone_llrs);
    p.inference.set("current_channel_source", "runtime-llrs");
    p.inference_stale = false;
  }
  return p.inference;
}
template <class T>
std::optional<lsd_detail::RefineTotals> Pipeline<T>::refine_counts() const {
  const auto& p = *impl_;
  if (p.options.members.empty() || !p.lsd || p.options.lsd.lsd_refine <= 0 || !work_counters()) return std::nullopt;
  if (!p.refine_counted) return lsd_detail::RefineTotals{};  // one member: the direct bypass counts nothing
  DeviceGuard guard(p.options.gpu.device_id);
  return p.lsd->refine_counts(static_cast<cudaStream_t>(p.stream));
}
template <class T>
const WorkCounters* Pipeline<T>::work_counters() const noexcept {
  const auto& p = *impl_;
  return p.options.gpu.collect_statistics && p.host_work_available ? p.host_work.get() : nullptr;
}
template <class T>
PathCapacity Pipeline<T>::path_capacity(size_t shots, bool logical) const noexcept {
  const auto& p = *impl_;
  if (!p.ensemble)  // the direct BP owner's one task a shot at its launch width; a standalone repair has none
    return make_path_capacity(1, 1, 1, PathCapacityUnit::DeviceTasks,
                              p.bp ? p.bp->staging_info().launch_threads(std::max<size_t>(shots, 1),
                                                                         p.options.gpu.cooperative_threads) : 0);
  // A joined call runs at the admitted chunk (execution_record): its head chunk holds its largest launch.
  return p.ensemble->path_capacity(std::min(shots, p.automatic ? p.automatic_chunk(logical) : p.chunk()));
}
template <class T>
detail::ConfigurationRecord Pipeline<T>::execution_record(size_t shots, bool logical) const {
  const auto& p = *impl_;
  const auto& g = p.options.gpu;
  detail::ConfigurationRecord r;
  r.set("schema", "ldpc.cuda.pipeline.execution.v1");
  r.set("scope", "prepared-dispatch;not-measured-work");
  r.number("shots", shots); r.number("logical_output", logical);
  r.number("collect_posteriors", p.options.collect_posteriors);
  // The gathered batch in force (planned unless the caller named one) and the
  // chunk its one repair owner was constructed for (a queue released later
  // leaves that owner as it was). The staging fields price this call's queue.
  r.number("repair_batch_shots", p.deferred_batch);
  r.number("repair_batch_planned", p.deferred_planned);
  r.number("repair_owner_chunk_shots", (p.osd || p.lsd) ? std::max(g.chunk_shots * p.queue_rows(), p.options.repair_batch_shots) : 0);
  // A joined batch runs at the admitted chunk (chunk_shots unless the device
  // could not hold it, then halved until it could; automatic: this kind of call's).
  const size_t admitted = p.automatic ? p.automatic_chunk(logical) : p.chunk();
  const bool accumulated = p.deferred_batch && shots > admitted;
  r.number("host_repair_accumulation", accumulated);
  const auto repair_plan = accumulated ? RepairBatchPlan::make(p.call_batch(shots, admitted, p.deferred_batch),
      admitted * p.queue_rows(), g.stream_chunks ? 2 : 1, p.pcm.check_count, p.pcm.bit_count,
      p.logical_count, sizeof(T), g.use_cuda_graph,
      p.call_overlaps(shots, p.call_batch(shots, admitted, p.deferred_batch))) : RepairBatchPlan{};
  r.number("host_repair_queue_capacity_rows", repair_plan.rows);
  r.number("host_repair_staging_device_bytes", repair_plan.device_bytes);
  r.number("host_repair_staging_pinned_bytes", repair_plan.pinned_bytes);
  r.set("repair_accumulation_scope", "joined-host-batch-only;single-chunk-and-device-immediate");
#define LDPC_RECORD_GPU(field) r.number(#field, g.field)
  LDPC_RECORD_GPU(device_id); LDPC_RECORD_GPU(chunk_shots);
  LDPC_RECORD_GPU(cooperative_threads); LDPC_RECORD_GPU(use_cuda_graph);
  LDPC_RECORD_GPU(lsd_local_columns); LDPC_RECORD_GPU(lsd_local_rows); LDPC_RECORD_GPU(lsd_overflow_slots);
  LDPC_RECORD_GPU(collect_statistics);
  LDPC_RECORD_GPU(member_refill_slots);
  LDPC_RECORD_GPU(member_threads);
  LDPC_RECORD_GPU(stream_chunks); LDPC_RECORD_GPU(bp_staging);
  LDPC_RECORD_GPU(repair_device_headroom_bytes);
#undef LDPC_RECORD_GPU
  // The budget in force (an omitted one is the device's resolution), the
  // width a single-shot repair launches at, and the batch repair width.
  const auto repair_record = [&](const auto& solver) {
    r.number("repair_workspace_budget_bytes", solver.workspace_budget_bytes());
    r.number("repair_one_shot_threads", solver.one_shot_threads());
  };
  r.number("repair_threads", p.repair_threads);
  r.number("repair_wide_launch_shots", p.lsd ? p.lsd->wide_launch_shots() : 0);
  if (p.osd) repair_record(*p.osd);
  else if (p.lsd) repair_record(*p.lsd);
  else r.number("repair_workspace_budget_bytes", p.inert_repair_budget);
  r.number("admitted_chunk_shots", admitted);
  r.number("full_chunks", shots / admitted);
  r.number("tail_shots", shots % admitted);
  auto chunk = [&](const char* prefix, size_t count) {
    const std::string key(prefix);
    r.number(key + ".shots", count);
    // The LSD-0 kernels this chunk's repair can launch: at the rows it hands
    // the owner, or a gathered batch's flushes, full down to one failed shot.
    // Only an LSD owner records it, so every other record keeps its bytes.
    if (p.lsd && count)
      r.set(key + ".repair_kernel", accumulated ? p.lsd->kernel_variants(p.queue_rows(), repair_plan.batch)
                                                : p.lsd->kernel_variants(count * p.queue_rows(), count * p.queue_rows()));
    if (p.ensemble) {
      const auto info = p.ensemble->execution_info(count);
      r.set(key + ".route", gpu_ensemble_route_name(info.route));
      r.set(key + ".member_kernel", gpu_ensemble_member_kernel_name(info.member_kernel));
      r.number(key + ".blocks", info.blocks);
      r.number(key + ".workspace_slots", info.workspace_slots);
      r.set(key + ".workspace_slot_unit", info.workspace_slot_unit);
      r.number(key + ".threads_per_block", info.threads_per_block);
      r.number(key + ".threads_per_member", info.threads_per_member);
      r.number(key + ".finalizer_threads", info.finalizer_threads);
      r.number(key + ".launch_shots", info.launch_shots);
      // Only a SECS-row vertical-window refill's pricing enters the record, so every other record keeps its bytes.
      if (info.member_register_cap) r.number(key + ".member_register_cap", size_t(info.member_register_cap));
      if (info.secs_uncapped_resident) r.number(key + ".secs_uncapped_resident", size_t(info.secs_uncapped_resident));
      // Only an arrival launch enters the record, so a complete-round record carries no such key.
      if (std::string_view(info.member_cutoff) != "complete_round") r.set(key + ".member_cutoff", info.member_cutoff);
    } else {
      r.set(key + ".route", !count ? "empty" : p.bp ? "direct-bp" : "standalone-repair");
      if (p.bp) {
        const auto staging = p.bp->staging_info();
        const bool cluster = staging.clustered(count);
        r.number(key + ".blocks", count * std::size_t(staging.cluster_blocks(count)));
        r.number(key + ".threads_per_block", staging.launch_threads(count, g.cooperative_threads));
        r.set(key + ".staging", cluster ? "cluster" : staging.launch_mode(count));
        r.number(key + ".dynamic_shared_bytes", staging.launch_bytes(count));
      }
    }
  };
  if (p.ensemble) {
    // The ensemble's construction-time plan.
    const auto plan = p.ensemble->workspace_plan();
    r.number("ensemble_plan.budget_bytes", plan.budget_bytes);
    r.number("ensemble_plan.whole_shots", plan.whole_shots);
    r.number("ensemble_plan.refill_shots", plan.refill_shots);
    r.number("ensemble_plan.refill_slots", plan.refill_slots);
    r.number("ensemble_plan.shot_state_bytes", plan.shot_state_bytes);
    r.number("ensemble_plan.shot_io_bytes", plan.shot_io_bytes);
    r.number("ensemble_plan.member_slots", plan.member_slots);
  }
  chunk("head", std::min(shots, admitted));
  if (shots > admitted && shots % admitted) chunk("tail", shots % admitted);
  return r;
}
template <class T>
const std::vector<T> &Pipeline<T>::posteriors() const noexcept {
  return impl_->host_posterior;
}
template <class T>
const std::vector<uint8_t> &Pipeline<T>::converged() const noexcept {
  return impl_->host_success;
}
template <class T>
const std::vector<uint8_t> &Pipeline<T>::satisfied() const noexcept {
  return impl_->host_satisfied;
}
template <class T>
const std::vector<int> &Pipeline<T>::iterations() const noexcept {
  return impl_->host_iterations;
}
template <class T>
const std::vector<int> &Pipeline<T>::selected_members() const noexcept {
  return impl_->host_selected;
}
template <class T> void Pipeline<T>::capture_candidate_scores(size_t shots) {
  if (!impl_->ensemble)
    throw std::invalid_argument("candidate scores need an ensemble pipeline");
  impl_->ensemble->capture_candidate_scores(shots);
  impl_->capturing_scores = true;
}
template <class T>
const std::vector<long long> &Pipeline<T>::candidate_scores() const noexcept {
  static const std::vector<long long> none;
  return impl_->ensemble ? impl_->ensemble->candidate_scores() : none;
}
template <class T> size_t Pipeline<T>::repair_invocations() const noexcept {
  return impl_->invocations;
}
template <class T> size_t Pipeline<T>::graph_launches() const noexcept {
  // Cache age advances once per successful capture or
  // replay. Derive the readback here.
  return impl_->graph_age - impl_->graph_capture_count;
}
template <class T> size_t Pipeline<T>::graph_captures() const noexcept {
  return impl_->graph_capture_count;
}
template <class T> size_t Pipeline<T>::repair_batch_bytes() const noexcept {
  return impl_->repair_batch ? impl_->repair_batch->bytes() + impl_->repair_batch->pinned_bytes() : 0;
}
template <class T> size_t Pipeline<T>::repair_batch_flushes() const noexcept {
  return impl_->repair_batch ? impl_->repair_batch->flushes : 0;
}
template <class T> size_t Pipeline<T>::repair_batch_peak_acknowledged_pending() const noexcept {
  return impl_->repair_batch ? impl_->repair_batch->peak_pending : 0;
}
template <class T> size_t Pipeline<T>::cached_graph_count() const noexcept {
  const auto ordinary = std::count_if(impl_->graphs.begin(), impl_->graphs.end(),
                       [](const auto &entry) { return entry.executable != nullptr; });
  size_t resident = 0;
  if (impl_->resident) for (const auto& entry : impl_->resident->entries)
    resident += entry.graph.executable != nullptr;
  return ordinary + resident;
}
template <class T> size_t Pipeline<T>::pinned_workspace_bytes() const noexcept {
  return impl_->io.pinned_bytes() + (impl_->repair_batch ? impl_->repair_batch->pinned_bytes() : 0) + (impl_->resident
      ? impl_->resident->host.bytes() + impl_->resident->host_invalid.bytes() : 0);
}
template <class T>
void Pipeline<T>::set_standalone_channel(std::span<const T> llrs) {
  auto &p = *impl_;
  if (!p.options.standalone)
    throw std::invalid_argument(
        "per-shot solver LLRs require a standalone repair decoder");
  if (llrs.size() != size_t(p.pcm.bit_count))
    throw std::invalid_argument("channel_llrs length must match bit_count");
  for (T v : llrs)
    if (!std::isfinite(v))
      throw std::invalid_argument("channel_llrs must be finite");
  // The upload is ordered before every launch on the same stream. A device
  // that addresses pageable memory may read the owner-held source after the
  // call returns, so the previous upload is joined before the source is
  // overwritten; any joined call has already completed it.
  DeviceGuard guard(p.options.gpu.device_id);
  p.standalone_uploaded.join();
  p.standalone_llrs.assign(llrs.begin(), llrs.end());
  p.prior.upload(p.standalone_llrs.data(), p.standalone_llrs.size(), p.stream);
  p.standalone_uploaded.record(p.stream);
  p.inference_stale = true;
}
template <class T> size_t Pipeline<T>::repair_workspace_budget_bytes() const noexcept {
  const auto &p = *impl_;
  return p.osd ? p.osd->workspace_budget_bytes() : p.lsd ? p.lsd->workspace_budget_bytes()
                                                          : p.inert_repair_budget;
}
template <class T> size_t Pipeline<T>::device_workspace_bytes() const noexcept {
  const auto &p = *impl_;
  return p.io.device_bytes() + p.posterior.bytes() + p.history.bytes() + p.restored_llrs.bytes() +
         p.prior_residual.bytes() +
         p.output.bytes() + p.logical_output.bytes() + p.success.bytes() +
         p.satisfaction.bytes() + p.active.bytes() + p.stacked_llrs.bytes() + p.stacked_syndromes.bytes() + p.stacked_active.bytes() +
         p.stacked_output.bytes() + p.stacked_ok.bytes() +
         p.iterations.bytes() + p.selected.bytes() +
         (p.bp ? p.bp->device_workspace_bytes() : 0) +
         (p.ensemble ? p.ensemble->device_workspace_bytes() : 0) +
         (p.osd ? p.osd->device_workspace_bytes() : 0) +
         (p.lsd ? p.lsd->device_workspace_bytes() : 0) + p.refine_shots.bytes() +
         (p.repair_batch ? p.repair_batch->bytes() : 0) +
         (p.resident ? p.resident->metadata.bytes() + p.resident->invalid.bytes() : 0);
}
