// gpu/window_stream.inc
//
// Live streams over CUDA windows: rounds are pushed as they arrive, and each window decodes and commits when its last
// round is in. A fragment of window_decoder.cu, included after DeviceInner.
//
// - A stream keeps the residual of the rows in flight in a ring by rank, a proof flag that stays false once it fails,
//   and one publication. finish() answers from what was published and reads nothing from the device.
// - It uses the decoder's own templates and runs. A push scatters its round into the ring slots (L(t) + i) mod C. A
//   commitment is one graph (gather, inner decode, commit and publish) whose ring base is a kernel parameter set before
//   each launch.
// - The cache holds two graphs for each distinct template, inner decoder, output and proof. A miss runs the commitment
//   directly and then captures it without launching it.
// - Publish new staging sizes only after the memory has grown, so that a failed allocation leaves the last stream's
//   pinned buffers usable.

namespace ldpc::gpu {
namespace {
#if defined(LDPC_CUDA_WINDOW_LOOKUP_TEST)
// Counts graph entries inspected and joined device calls in the test owner
// only; finish also snapshots the device's sticky proof there, a commitment
// at window live_poison_window publishes an error, and the
// capture after window live_fail_capture_window's eager commitment fails.
size_t live_graph_lookup_work = 0;
size_t live_device_calls = 0;
std::vector<uint8_t> live_device_valid;
long live_poison_window = -1;
long live_fail_capture_window = -1;
#endif
// In-round row i of a round whose first rank is L lands in ring slot (L + i) mod C; `base` is L mod C.
__global__ void stream_scatter(const uint8_t* input, uint8_t* residual, int base, int count, int capacity) {
  const size_t shot = blockIdx.x;
  for (int r = threadIdx.x; r < count; r += blockDim.x) {
    const int slot = base + r;
    residual[shot * capacity + (slot >= capacity ? slot - capacity : slot)] = input[shot * count + r];
  }
}
__global__ void stream_gather(CompactTables t, int base) {
  const size_t shot = blockIdx.x;
  for (int i = threadIdx.x; i < t.rows; i += blockDim.x)
    t.target[shot * t.rows + i] = t.residual[shot * t.capacity + compact_slot(t, base, i)];
}
// Every commitment checks all local columns. The packet carries the requested
// columns, logical deltas, cumulative proof and the inner's numerical-error byte.
struct StreamPacket {
  const int* commit;
  int published;
  uint8_t* result;
  size_t shots;
};
__global__ void stream_commit(CompactTables t, StreamPacket p, int base) {
  const size_t shot = blockIdx.x;
  const size_t packed_width = size_t(p.published) + size_t(t.logical_count);
  for (int k = threadIdx.x; k < p.published; k += blockDim.x)
    p.result[shot * p.published + k] = t.local[shot * t.columns + p.commit[k]];
  // The logical delta goes straight into the packet; finish XORs the published deltas on the host.
  auto* logical = p.result + p.shots * p.published + shot * t.logical_count;
  for (int bit = threadIdx.x; bit < t.logical_count; bit += blockDim.x) logical[bit] = 0;
  bool invalid = commit_columns(t.local, t.columns, t.ptr, t.ind, t.affected_count, t.logical_ptr, t.logical_ind,
      t.logical_count, [&](int r) { t.residual[shot * t.capacity + compact_slot(t, base, t.affected[r])] ^= 1; },
      [&](int o) { logical[o] = 1; });
  __syncthreads();
  for (int r = threadIdx.x; r < t.proof_count; r += blockDim.x)
    invalid |= t.residual[shot * t.capacity + compact_slot(t, base, t.proof[r])] != 0;
  const bool good = !__syncthreads_or(invalid);
  if (!threadIdx.x) {
    t.valid[shot] &= good;
    p.result[p.shots * packed_width + shot] = t.valid[shot];
  }
  if (!shot && !threadIdx.x)
    p.result[p.shots * (packed_width + 1)] = t.inner_error && *t.inner_error;
}

template<class T> class WindowStreamState {
  const WindowPlan& plan_;
  const std::vector<CompactTemplate>& templates_;
  const std::vector<CompactVariant>& logical_variants_;
  const std::vector<CompactVariant>& proof_variants_;
  const std::vector<ExecRun>& runs_;
  const std::vector<DeviceInner<T>*>& inners_;
  Stream& stream_;
  const bool graphs_enabled_;
  const int logical_count_;
  const size_t ring_;
  // Two cached commitments per distinct (template, inner, logical and proof variant), the execution runs'
  // index into them, and the two outer nodes a launch updates.
  static constexpr size_t kCohorts = 2;
  struct Graph : CudaGraph {
    size_t shots = 0, generation = 0, age = 0;
    cudaGraphNode_t gather{}, commit{};
    void clear() noexcept { CudaGraph::clear(); shots = generation = age = 0; gather = commit = nullptr; }
  };
  std::vector<size_t> combo_of_run_;
  std::vector<Graph> graphs_;
  size_t age_ = 0;
  Buffer<uint8_t> residual_, target_, output_, input_, result_, valid_;
  PinnedBuffer<uint8_t> pinned_input_;
  // A commit packet that fits mapped staging is stored straight into the host
  // copy, with no transfer of its own.
  ResultStaging pinned_result_{true};
  // Two staging slots, each leased by its own event: a push joins only the copy
  // out of the slot it is about to rewrite, so it waits
  // on neither the scatter nor the work enqueued behind it.
  static constexpr size_t kStagingSlots = 2;
  std::array<Event, kStagingSlots> staged_;
  size_t staging_stride_ = 0;
  WindowStreamCommit pending_;
  // The XOR of every published logical delta of the session: the device's
  // running parity, held where finish reads it.
  std::vector<uint8_t> parity_;
  // The session's cursors: the window (and its execution run and offset in it) and the round (its round run
  // and index in it, and the rounds pushed).
  size_t capacity_ = 0, shots_ = 0, window_ = 0, run_ = 0, offset_ = 0, round_run_ = 0, round_j_ = 0, next_ = 0,
         rounds_ = 0, max_rows_ = 0, max_columns_ = 0, max_committed_ = 0, max_incoming_ = 0;
  bool active_ = false, failed_ = false, ready_ = false, publish_ = true;

  void clear_graphs() noexcept { for (auto& graph : graphs_) graph.clear(); }
  // The same device extents for a named window budget and for reservation. Pinned staging
  // follows the capacity of the input slab, including growth retained after a refused start.
  template<class Device, class Host>
  void visit_buffers(size_t shots, size_t packet, Device&& device, Host&& host) {
    device(residual_, checked_product(shots, ring_));
    device(target_, checked_product(shots, max_rows_));
    device(output_, checked_product(shots, max_columns_));
    device(input_, checked_product(shots, max_incoming_));
    host(pinned_input_, checked_product(input_.bytes(), kStagingSlots));
    device(result_, packet);
    host(pinned_result_, packet);
    device(valid_, shots);
  }
  void require_active() const {
    if (!active_) throw std::logic_error("CUDA window stream is closed");
    if (failed_) throw std::logic_error("CUDA window stream failed; close it before reuse");
  }
  template<class F> void device_call(F call) {
#if defined(LDPC_CUDA_WINDOW_LOOKUP_TEST)
    ++live_device_calls;
#endif
    try { call(); stream_.synchronize(); }
    catch (...) {
      failed_ = true;
      (void)cudaStreamSynchronize(stream_);
      throw;
    }
  }
  // The current window: its run, template, offset k in its plan run, begin, end and ring base.
  struct Window {
    const ExecRun& run;
    const WindowRun& plan_run;
    const WindowTemplate& host;
    const CompactTemplate& device;
    std::int64_t k;
    int begin, end, base;
  };
  Window window() const {
    const auto& run = runs_[run_];
    const auto& plan_run = plan_.runs()[run.plan_run];
    const auto& host = plan_.window_template(plan_run.template_id);
    const auto k = static_cast<std::int64_t>(run.first + offset_ - plan_run.first_window);
    const int begin = static_cast<int>(plan_run.begin_origin + k * plan_run.begin_step);
    const std::int64_t rank = plan_run.rank_origin + k * plan_run.rank_step;
    return {run, plan_run, host, templates_[plan_run.template_id], k, begin, begin + host.span,
            ring_ ? int(rank % std::int64_t(ring_)) : 0};
  }
  int round_id() const {
    const auto& rr = plan_.round_runs()[round_run_];
    return static_cast<int>(rr.first_round + std::int64_t(round_j_) * rr.round_step);
  }
  CompactTables tables(const Window& w) {
    const auto& logical = logical_variants_[w.run.logical];
    const auto& proof = proof_variants_[w.run.proof];
    return {w.device.ranks.data(), w.device.staged.data(), w.device.affected.data(), w.device.ptr.data(),
            w.device.ind.data(), proof.ind.data(), logical.ptr.data(), logical.ind.data(), w.device.rows,
            w.device.entering_count, w.device.affected_count, proof.count, w.device.columns, int(ring_),
            logical_count_, residual_.data(), target_.data(), valid_.data(), nullptr, output_.data(),
            inners_[w.run.owner]->device_error(), nullptr};
  }
  // One numerical-error byte follows all the per-shot results.
  size_t max_packet_bytes(size_t shots, bool publish) const {
    const size_t bytes = checked_product(shots, (publish ? max_committed_ : 0) + logical_count_ + 1);
    if (bytes == std::numeric_limits<size_t>::max()) throw std::length_error("CUDA live result overflow");
    return bytes + 1;
  }
  size_t packet_bytes() const {
    return pending_.corrections.size() + pending_.logical_delta.size() + shots_ + 1;
  }
  // The commitment's two outer kernels' argument blocks: what a launch passes and what a cached node takes.
  struct Arguments {
    CompactTables tables;
    StreamPacket packet;
    int base;
    std::array<void*, 2> gather;
    std::array<void*, 3> commit;
  };
  void arguments(const Window& w, Arguments& a) {
    auto* published = pinned_result_.device_data(packet_bytes());
    a.tables = tables(w);
    a.packet = {w.device.commit.data(), publish_ ? w.device.committed : 0,
                published ? published : result_.data(), shots_};
    a.base = w.base;
    a.gather = {&a.tables, &a.base};
    a.commit = {&a.tables, &a.packet, &a.base};
  }
  // Gather, the inner's decode and commit-publish; under capture, the two outer nodes are recorded.
  void compute(const Window& w, Arguments& a, Graph* capture) {
    const auto outer = [&](const void* kernel, void** args, cudaGraphNode_t* node) {
      check(cudaLaunchKernel(kernel, dim3(unsigned(shots_)), dim3(window_detail::shot_threads(shots_)), args, 0,
                             stream_), "commit live CUDA window");
      if (!capture) return;
      cudaStreamCaptureStatus status{};
      const cudaGraphNode_t* tail = nullptr;
      size_t count = 0;
      check(cudaStreamGetCaptureInfo(stream_, &status, nullptr, nullptr, &tail, nullptr, &count),
            "read live CUDA capture");
      if (count != 1) throw std::logic_error("live CUDA capture lost its kernel node");
      *node = tail[0];
    };
    outer(reinterpret_cast<const void*>(stream_gather), a.gather.data(), capture ? &capture->gather : nullptr);
    inners_[w.run.owner]->decode_device(target_.data(), output_.data(), shots_, stream_);
#if defined(LDPC_CUDA_WINDOW_LOOKUP_TEST)
    if (capture && live_fail_capture_window == long(window_))
      throw CudaError(cudaErrorMemoryAllocation, "end live CUDA capture: injected");
#endif
    outer(reinterpret_cast<const void*>(stream_commit), a.commit.data(), capture ? &capture->commit : nullptr);
  }
  void execute(const Window& w) {
    Arguments a;
    arguments(w, a);
    if (!graphs_enabled_) { compute(w, a, nullptr); return; }
    auto& inner = *inners_[w.run.owner];
    const size_t first = combo_of_run_[run_] * kCohorts;
    Graph* hit = nullptr;
    for (size_t i = first; i < first + kCohorts && !hit; ++i) {
#if defined(LDPC_CUDA_WINDOW_LOOKUP_TEST)
      ++live_graph_lookup_work;
#endif
      auto& graph = graphs_[i];
      if (graph.executable && graph.shots == shots_ && graph.generation == inner.workspace_generation()) hit = &graph;
    }
    if (hit) {
      const auto set = [&](cudaGraphNode_t node, const void* kernel, void** args) {
        cudaKernelNodeParams params{};
        params.func = const_cast<void*>(kernel);
        params.gridDim = dim3(unsigned(shots_));
        params.blockDim = dim3(window_detail::shot_threads(shots_));
        params.kernelParams = args;
        check(cudaGraphExecKernelNodeSetParams(hit->executable, node, &params), "set live CUDA window descriptor");
      };
      set(hit->gather, reinterpret_cast<const void*>(stream_gather), a.gather.data());
      set(hit->commit, reinterpret_cast<const void*>(stream_commit), a.commit.data());
      check(cudaGraphLaunch(hit->executable, stream_), "replay live CUDA window");
      hit->age = ++age_;
      ++launches;
      return;
    }
    // A miss commits once, eagerly, as the window's production execution; the capture executes nothing.
    compute(w, a, nullptr);
    stream_.synchronize();
    auto& entry = graphs_[first].age <= graphs_[first + 1].age ? graphs_[first] : graphs_[first + 1];
    entry.clear();
    capture_graph(stream_, entry, [&] { compute(w, a, &entry); }, "capture live CUDA window",
                  "end live CUDA capture", "instantiate live CUDA window");
    entry.shots = shots_;
    entry.generation = inner.workspace_generation();
    entry.age = ++age_;
    ++captures;
  }
public:
  size_t captures = 0, launches = 0;
  WindowStreamState(const WindowPlan& plan, const std::vector<CompactTemplate>& templates,
      const std::vector<CompactVariant>& logical_variants, const std::vector<CompactVariant>& proof_variants,
      const std::vector<ExecRun>& runs, const std::vector<DeviceInner<T>*>& inners, size_t ring, int logical_count,
      Stream& stream, bool graphs)
      : plan_(plan), templates_(templates), logical_variants_(logical_variants), proof_variants_(proof_variants),
        runs_(runs), inners_(inners), stream_(stream), graphs_enabled_(graphs), logical_count_(logical_count),
        ring_(ring) {
    for (const auto& tpl : templates) {
      max_rows_ = std::max(max_rows_, size_t(tpl.rows));
      max_columns_ = std::max(max_columns_, size_t(tpl.columns));
      max_committed_ = std::max(max_committed_, size_t(tpl.committed));
    }
    for (const auto& rr : plan.round_runs()) {
      max_incoming_ = std::max(max_incoming_, rr.rows);
      rounds_ += rr.count;
    }
    std::vector<std::array<size_t, 4>> combos;
    for (const auto& run : runs) {
      const std::array<size_t, 4> combo{plan.runs()[run.plan_run].template_id, run.owner, run.logical, run.proof};
      const auto found = std::find(combos.begin(), combos.end(), combo);
      combo_of_run_.push_back(size_t(found - combos.begin()));
      if (found == combos.end()) combos.push_back(combo);
    }
    graphs_.resize(combos.size() * kCohorts);
  }
  ~WindowStreamState() {
    (void)cudaStreamSynchronize(stream_);
    clear_graphs();
  }
  bool active() const noexcept { return active_; }
  bool publishes() const { require_active(); return publish_; }
  size_t growth_bytes(size_t shots, bool publish) {
    BufferPlan requests;
    visit_buffers(shots, max_packet_bytes(shots, publish), requests, [](auto&, size_t) {});
    return requests.increment_bytes();
  }
  void start(size_t shots, bool publish_corrections = true) {
    if (active_) throw std::logic_error("CUDA window stream is already active");
    const size_t packet = max_packet_bytes(shots, publish_corrections);
    if (shots > capacity_ || packet > pinned_result_.bytes()) {
      clear_graphs();
      for (auto* inner : inners_) inner->reserve_workspace(shots);
      visit_buffers(shots, packet, ReserveBuffers{}, [](auto& buffer, size_t bytes) { buffer.reserve(bytes); });
      // A failed growth can retain larger device buffers beside the old pinned
      // allocation. Publish their common staging geometry only after success.
      staging_stride_ = input_.bytes();
      capacity_ = std::max(capacity_, shots);
    }
    shots_ = shots; window_ = run_ = offset_ = round_run_ = round_j_ = next_ = 0;
    ready_ = failed_ = false; publish_ = publish_corrections;
    parity_.assign(checked_product(shots, logical_count_), 0);
    device_call([&] {
      check(cudaMemsetAsync(valid_.data(), 1, shots_, stream_), "initialize live proof");
    });
    active_ = true;
  }
  size_t shots() const { require_active(); return shots_; }
  int next_round() const { require_active(); return next_ == rounds_ ? -1 : round_id(); }
  std::vector<int> next_rows() const {
    require_active();
    std::vector<int> rows;
    if (next_ == rounds_) return rows;
    const auto& rr = plan_.round_runs()[round_run_];
    const auto j = static_cast<std::int64_t>(round_j_);
    rows.reserve(rr.rows);
    for (size_t i = 0; i < rr.rows; ++i) rows.push_back(static_cast<int>(rr.row_origin[i] + j * rr.row_step[i]));
    return rows;
  }
  void push(int round, std::span<const uint8_t> values) {
    require_active();
    if (ready_) throw std::logic_error("pop the pending CUDA window commitment first");
    if (next_ == rounds_ || round != round_id())
      throw std::invalid_argument("CUDA window stream requires the next detector round");
    if (window_ == plan_.window_count() || round >= window().end)
      throw std::logic_error("decode and pop the ready CUDA window before advancing rounds");
    const auto& rr = plan_.round_runs()[round_run_];
    if (values.size() != checked_product(shots_, rr.rows))
      throw std::invalid_argument("CUDA live round shape mismatch");
    require_binary_syndrome(values, "syndrome entries must be binary");
    const std::int64_t first = rr.rank_origin + std::int64_t(round_j_) * std::int64_t(rr.rows);
    const int base = ring_ ? int(first % std::int64_t(ring_)) : 0;
    const size_t slot = next_ % kStagingSlots;
    uint8_t* const staging = pinned_input_.data() + slot * staging_stride_;
    try {
      // The lease wait is a CUDA call, so it sits inside the block that marks
      // the session failed and drains the stream.
      staged_[slot].join();
      std::memcpy(staging, values.data(), values.size());
      input_.upload(staging, values.size(), stream_);
      stream_scatter<<<shots_, window_detail::shot_threads(shots_), 0, stream_>>>(input_.data(), residual_.data(),
          base, int(rr.rows), int(ring_));
      check(cudaGetLastError(), "scatter live detector round");
      staged_[slot].record(stream_);
    } catch (...) {
      failed_ = true;
      (void)cudaStreamSynchronize(stream_);
      throw;
    }
    ++next_;
    if (++round_j_ == rr.count) { ++round_run_; round_j_ = 0; }
  }
  bool decode_ready() {
    require_active();
    if (ready_) throw std::logic_error("pop the pending CUDA window commitment first");
    if (window_ == plan_.window_count()) return false;
    const auto w = window();
    if (next_ < rounds_ && round_id() < w.end) return false;
    const size_t committed = w.host.commit_local_columns.size();
    pending_.columns.resize(committed);
    for (size_t c = 0; c < committed; ++c) {
      const auto local = size_t(w.host.commit_local_columns[c]);
      pending_.columns[c] = static_cast<int>(w.plan_run.column_origin[local] + w.k * w.plan_run.column_step[local]);
    }
    pending_.corrections.resize(publish_ ? shots_ * committed : 0);
    pending_.logical_delta.resize(shots_ * logical_count_);
    pending_.satisfied.resize(shots_);
    const size_t bytes = packet_bytes();
    device_call([&] {
      execute(w);
      if (!pinned_result_.device_data(bytes)) result_.download(pinned_result_.data(), bytes, stream_);
    });
#if defined(LDPC_CUDA_WINDOW_LOOKUP_TEST)
    if (live_poison_window == long(window_)) pinned_result_.data()[bytes - 1] = 1;
#endif
    if (pinned_result_.data()[bytes - 1]) {
      failed_ = true;
      throw std::runtime_error("CUDA live window inner decoder produced non-finite posterior state");
    }
    const size_t corrections = pending_.corrections.size();
    if (corrections) std::memcpy(pending_.corrections.data(), pinned_result_.data(), corrections);
    if (!pending_.logical_delta.empty()) std::memcpy(pending_.logical_delta.data(),
        pinned_result_.data() + corrections, pending_.logical_delta.size());
    for (size_t bit = 0; bit < parity_.size(); ++bit) parity_[bit] ^= pending_.logical_delta[bit];
    std::memcpy(pending_.satisfied.data(), pinned_result_.data() + corrections + pending_.logical_delta.size(), shots_);
    pending_.window = window_; pending_.final = window_ + 1 == plan_.window_count();
    ready_ = true;
    return true;
  }
  const WindowStreamCommit& pending() const {
    require_active();
    if (!ready_) throw std::logic_error("no pending CUDA window commitment");
    return pending_;
  }
  void acknowledge() {
    (void)pending();
    ready_ = false;
    ++window_;
    if (++offset_ == runs_[run_].count) { ++run_; offset_ = 0; }
  }
  void finish(std::span<uint8_t> logical, std::span<uint8_t> satisfied) {
    require_active();
    if (next_ != rounds_ || window_ != plan_.window_count() || ready_)
      throw std::logic_error("CUDA window stream is incomplete; supply every round and pop every commitment");
    if (logical.size() != shots_ * logical_count_ || satisfied.size() != shots_)
      throw std::invalid_argument("CUDA live result shape mismatch");
    reject_overlapping_rows(logical, satisfied);
    // Every commitment has joined and published: the parity is the XOR of its
    // deltas and the last packet carries the cumulative proof.
    std::copy(parity_.begin(), parity_.end(), logical.begin());
    std::copy(pending_.satisfied.begin(), pending_.satisfied.end(), satisfied.begin());
#if defined(LDPC_CUDA_WINDOW_LOOKUP_TEST)
    live_device_valid.assign(satisfied.size(), 0);
    check(cudaMemcpy(live_device_valid.data(), valid_.data(), satisfied.size(), cudaMemcpyDeviceToHost),
          "test proof snapshot");
#endif
  }
  // Work-producing calls already join and report errors. Cleanup must not
  // leave a stale Python session capable of closing a later cohort.
  void close() noexcept { active_ = ready_ = false; (void)cudaStreamSynchronize(stream_); }
  // A closed session's mutable storage back to empty (the owner's trim()); the shared tables stay.
  void release() noexcept {
    clear_graphs();
    for (auto* buffer : {&residual_, &target_, &output_, &input_, &result_, &valid_})
      *buffer = Buffer<uint8_t>{};
    pinned_input_.release();
    pinned_result_.release();
    staging_stride_ = capacity_ = 0;
  }
  size_t row_capacity() const noexcept { return ring_; }
  size_t device_bytes() const noexcept {
    return residual_.bytes() + target_.bytes() + output_.bytes() + input_.bytes() + result_.bytes() +
        valid_.bytes();
  }
  size_t pinned_bytes() const noexcept { return pinned_input_.bytes() + pinned_result_.bytes(); }
};
} // namespace
} // namespace ldpc::gpu
