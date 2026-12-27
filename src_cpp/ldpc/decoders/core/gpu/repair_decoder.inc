// repair_decoder.inc
//
// The implementation of RepairDecoder (repair_decoder.hpp) for one family. Included once by each family's translation
// unit, after its kernel policy.
#include "logical_projection.cuh"
#include "buffer_plan.hpp"
#include "buffer_watch.hpp"
#include <algorithm>
#include <string_view>
namespace ldpc::gpu {
// One CTA a shot, a warp multiple wide: the shared sparse logical projection.
static __global__ void repair_project_kernel(const uint8_t *corrections, uint8_t *logicals,
                                             const int *ptr, const int *ind, int n, int k) {
    const size_t shot = blockIdx.x;
    project_hard_logicals(corrections + shot * n, logicals + shot * k, ptr, ind, k);
}

template <class T, bool Local> struct RepairDecoder<T, Local>::Impl {
    int device;
    // One construction-time snapshot. An omitted budget was resolved from it
    // (gpu_options holds the resolved bytes); growth then prices only part of
    // the memory free at that moment (repair_workspace.hpp).
    DeviceFacts facts;
    bool budget_from_device = false;
    GpuOptions gpu_options;
    Options options;
    PCM pcm, logical;
    bool logical_enabled = false, logical_only = false, satisfied = false;
    std::vector<T> channel;
    std::vector<uint8_t> output, logical_output;
    Stream stream;
    Buffer<uint64_t> rows, scratch_words;
    Buffer<int> rp, ri, cp, ci, scratch_ints, logical_ptr, logical_ind;
    // OSD: each packed row's word window (RepairKernel<T, false>::Plan).
    Buffer<int> row_window;
    Buffer<uint8_t> row_nonzero, syndromes, corrections, satisfaction, scratch_bytes, logical_corrections;
    Buffer<T> llrs;
    Buffer<unsigned> admission;
    // LSD's second stage: the fixed-point prior weights (set_refine_priors), immutable once uploaded, and its
    // counts when the owner keeps them (keep_refine_counts).
    Buffer<std::int64_t> refine_weights;
    Buffer<unsigned long long> refine_totals;
    // Only compact LSD owns these. The dense owner retains one
    // bounded pool for all overflow shots, independently of compact workers.
    std::unique_ptr<RepairDecoder<T, Local>> dense_fallback;
    Buffer<unsigned> arena_overflow;
    size_t arena_fixed_bytes = 0;
    size_t words_per_shot{}, ints_per_shot{}, bytes_per_shot{}, shared_bytes{};
    size_t worker_limit{};
    // A single shot's solve launches at this width (repair_one_shot_threads),
    // and so does a launch of at most wide_shots rows (fit_launch_to_count).
    int one_shot_threads{};
    size_t wide_shots = 0;
    RepairWorkspacePlan workspace_plan;
    [[no_unique_address]] typename RepairKernel<T, Local>::Plan kernel_plan;
    bool headroom_limited = false, pipeline_limited = false;
    size_t headroom_queries = 0, last_free_bytes = 0, last_growth_peak = 0;
    // A composing owner's growth notice (set_before_growth); null when none composes.
    ReserveBuffers::BeforeGrowth before_growth = nullptr;
    void* growth_context = nullptr;
    Impl(const PCM &input, Options opts, GpuOptions gpu_opts, const DeviceFacts& device_facts,
         bool from_device)
        : device(gpu_opts.device_id), facts(device_facts), budget_from_device(from_device),
          gpu_options(gpu_opts), options(opts),
          pcm(input.check_count, input.bit_count, input.csr_ptr, input.csr_ind),
          channel(input.bit_count, T(0)), output(input.bit_count) {
        pcm.ensure_csc();
        if constexpr (!Local) {
            const size_t width = (size_t(pcm.bit_count) + 63) / 64;
            std::vector<uint64_t> packed(checked_product(pcm.check_count, width), 0);
            for (int r = 0; r < pcm.check_count; ++r)
                for (int e = pcm.csr_ptr[r]; e < pcm.csr_ptr[r + 1]; ++e)
                    packed[size_t(r) * width + (pcm.csr_ind[e] >> 6)] ^= uint64_t(1)
                                                                         << (pcm.csr_ind[e] & 63);
            rows.upload(packed.data(), packed.size(), stream);
            std::vector<uint8_t> nonzero(size_t(pcm.check_count), 0);
            for (size_t r = 0; r < nonzero.size(); ++r)
                for (size_t k = 0; k < width && !nonzero[r]; ++k)
                    nonzero[r] = packed[r * width + k] != 0;
            row_nonzero.upload(nonzero.data(), nonzero.size(), stream);
            // [lo, hi) bounds a row's non-zero words; a zero row keeps (0, 0).
            std::vector<int> window(checked_product(nonzero.size(), 2), 0);
            for (size_t r = 0; r < nonzero.size(); ++r)
                for (size_t k = 0; k < width; ++k)
                    if (packed[r * width + k]) {
                        if (!window[2 * r + 1]) window[2 * r] = int(k);
                        window[2 * r + 1] = int(k) + 1;
                    }
            row_window.upload(window.data(), window.size(), stream);
            stream.synchronize();  // the three lists are local and their uploads asynchronous
            kernel_plan.row_window = row_window.data();
        }
        rp.upload(pcm.csr_ptr.data(), pcm.csr_ptr.size(), stream);
        ri.upload(pcm.csr_ind.data(), pcm.csr_ind.size(), stream);
        cp.upload(pcm.csc_ptr.data(), pcm.csc_ptr.size(), stream);
        ci.upload(pcm.csc_ind.data(), pcm.csc_ind.size(), stream);
        if constexpr (Local) if (gpu_options.lsd_local_columns) {
            size_t w = 0, i = 0, b = 0, shared = 0;
            auto fallback_options = gpu_options;
            fallback_options.lsd_local_columns = fallback_options.lsd_local_rows = 0;
            fallback_options.lsd_overflow_slots = 1;
            auto dense_matrix = matrix(fallback_options);
            typename RepairKernel<T, Local>::Plan fallback_plan;
            RepairKernel<T, Local>::sizes(dense_matrix, options,
                gpu_options.cooperative_threads, w, i, b, shared, fallback_plan);
            const auto slot = RepairWorkspacePlan::make(w, i, b, 1, 1,
                gpu_options.repair_workspace_budget_bytes).slot_bytes;
            const auto resident = RepairKernel<T, Local>::workers(gpu_options.cooperative_threads,
                shared, facts, gpu_options.chunk_shots, fallback_options, fallback_plan);
            const auto fallback_slots = std::min(gpu_options.lsd_overflow_slots, resident);
            const auto pool_bytes = checked_product(slot, fallback_slots);
            const auto cursor_bytes = gpu_options.chunk_shots > fallback_slots ? sizeof(unsigned) : 0;
            const auto queue_bytes = checked_product(gpu_options.chunk_shots + 2, sizeof(unsigned));
            if (queue_bytes > gpu_options.repair_workspace_budget_bytes ||
                cursor_bytes > gpu_options.repair_workspace_budget_bytes - queue_bytes ||
                pool_bytes > gpu_options.repair_workspace_budget_bytes - queue_bytes - cursor_bytes)
                throw std::invalid_argument("lsd_local_columns budget cannot fit the dense fallback and overflow queue");
            const auto fallback_bytes = pool_bytes + cursor_bytes;
            arena_fixed_bytes = fallback_bytes + queue_bytes;
            fallback_options.repair_workspace_budget_bytes = fallback_bytes;
            dense_fallback = std::make_unique<RepairDecoder<T, Local>>(pcm, options, fallback_options);
            if (dense_fallback->worker_slot_limit() != fallback_slots)
                throw std::logic_error("compact LSD overflow pool differs from its admitted cap");
        }
        plan_workers();
        stream.synchronize();
    }
    // The slot shape, worker limit and one-shot width of the kernel plan `proposal`, committed with it only once
    // the workspace admits a slot: a refused proposal leaves the owner on its previous plan.
    void plan_workers(typename RepairKernel<T, Local>::Plan proposal) {
        size_t words = 0, ints = 0, bytes = 0, shared = 0;
        RepairKernel<T, Local>::sizes(matrix(), options, gpu_options.cooperative_threads, words, ints, bytes, shared,
                                      proposal);
        const size_t limit = RepairKernel<T, Local>::workers(gpu_options.cooperative_threads,
            shared, facts, gpu_options.chunk_shots, gpu_options, proposal);
        const RepairWorkspacePlan workspace = RepairWorkspacePlan::make(words, ints, bytes, limit,
            gpu_options.chunk_shots, gpu_options.repair_workspace_budget_bytes - arena_fixed_bytes);
        const int one_shot = RepairKernel<T, Local>::one_shot_threads(
            gpu_options.cooperative_threads, shared, gpu_options, proposal);
        kernel_plan = proposal;
        words_per_shot = words, ints_per_shot = ints, bytes_per_shot = bytes, shared_bytes = shared;
        workspace_plan = workspace;
        worker_limit = workspace.slots;
        one_shot_threads = one_shot;
    }
    void plan_workers() { plan_workers(kernel_plan); }
    using Matrix = typename RepairKernel<T, Local>::Matrix;
    Matrix matrix(const GpuOptions& execution) {
        const RepairMatrix global{pcm.check_count, pcm.bit_count,
            int((size_t(pcm.bit_count) + 63) / 64), int((size_t(pcm.check_count) + 63) / 64), rows.data(),
            rp.data(), ri.data(), cp.data(), ci.data(), row_nonzero.data()};
        return RepairKernel<T, Local>::view(global, execution, arena_overflow.data());
    }
    Matrix matrix() { return matrix(gpu_options); }
    template<class Reserve> void visit_slots(size_t slots, size_t count, Reserve&& reserve) {
        reserve(scratch_words, checked_product(slots, words_per_shot));
        reserve(scratch_ints, checked_product(slots, ints_per_shot));
        reserve(scratch_bytes, checked_product(slots, bytes_per_shot));
        if (count > slots) reserve(admission, 1);
        if (dense_fallback) reserve(arena_overflow, count + 2);
    }
    void reserve_slots(size_t slots, size_t count) {
        visit_slots(slots, count, ReserveBuffers{before_growth, growth_context});
    }
    // Whether every block this growth adds carves from the arena scope open on
    // this thread (runtime.hpp: 256-byte aligned from its cursor). That storage
    // is already allocated, so it takes nothing from the memory free now; a
    // growth any block of which would fall back is priced as usual.
    bool carves(size_t slots, size_t count) {
        const auto* scope = active_arena_scope;
        if (!scope) return false;
        size_t cursor = scope->cursor;
        bool fits = true;
        visit_slots(slots, count, [&](auto& buffer, size_t wanted) {
            if (!fits || wanted <= buffer.capacity()) return;
            const size_t bytes = checked_product(wanted, sizeof(*buffer.data()));
            const size_t offset = (cursor + 255) / 256 * 256;
            fits = offset < scope->region->bytes && bytes <= scope->region->bytes - offset;
            cursor = offset + bytes;
        });
        return fits;
    }
    void reserve(size_t count) {
        size_t slots = std::min(count, worker_limit);
        if (!gpu_options.repair_device_headroom_bytes && !budget_from_device) {
            reserve_slots(slots, count);
            return;
        }
        // Make the bounded dense overflow owner live before pricing compact
        // workers. Its own admission protects the same floor; the subsequent
        // snapshot includes those allocations. Nothing is launched here.
        if (dense_fallback) dense_fallback->impl_->reserve(count);
        const size_t per_slot[3]{checked_product(words_per_shot, sizeof(uint64_t)),
                                checked_product(ints_per_shot, sizeof(int)), bytes_per_shot};
        const size_t retained[5]{scratch_words.bytes(), scratch_ints.bytes(),
                                scratch_bytes.bytes(), admission.bytes(), arena_overflow.bytes()};
        const auto queue_bytes = dense_fallback ? checked_product(count + 2, sizeof(unsigned)) : 0;
        // A growth carved whole from an open arena scope takes no free memory.
        const bool growth = RepairGrowthPlan::peak(per_slot, retained, slots, count, queue_bytes) != 0 &&
                            !carves(slots, count);
        RepairGrowthPlan plan{slots, 0, false};
        if (growth) {
            size_t total = 0;
            check(cudaMemGetInfo(&last_free_bytes, &total), "CUDA repair free-memory admission");
            ++headroom_queries;
            // A device budget takes only its allowance of what is free now; an
            // explicit headroom floor, when also given, still applies.
            size_t headroom = gpu_options.repair_device_headroom_bytes;
            if (budget_from_device)
                headroom = std::max(headroom, last_free_bytes - RepairGrowthPlan::device_allowance(
                    last_free_bytes, total));
            plan = gpu_options.repair_device_headroom_bytes
                ? RepairGrowthPlan::make(per_slot, retained, slots, count, last_free_bytes,
                                         headroom, queue_bytes)
                : RepairGrowthPlan::make(per_slot, retained, slots, count, last_free_bytes,
                                         headroom, queue_bytes,
                                         "CUDA repair workspace cannot fit one solver slot in free device memory");
            slots = plan.slots;
        }
        reserve_slots(slots, count);
        // Publish a smaller cap only after successful growth. Failed partial
        // growth can be retried; Buffer retains each successful replacement.
        if (plan.headroom_limited) {
            worker_limit = slots;
            headroom_limited = true;
        }
        if (growth) last_growth_peak = plan.peak_increment_bytes;
    }
    void validate_syndrome(const std::vector<uint8_t> &s) const {
        if (s.size() != size_t(pcm.check_count))
            throw std::invalid_argument("syndrome length must match check count");
        require_binary_syndrome(s, "syndrome entries must be binary");
    }
    void validate_llrs(const std::vector<T> &l) const {
        if (l.size() != size_t(pcm.bit_count))
            throw std::invalid_argument("LLR length must match bit count");
        channel_detail::validate_finite_llrs(l);
    }
    void project_device(size_t shots) {
        if (!logical_enabled)
            throw std::invalid_argument("logical observables are not configured");
        size_t count = checked_product(shots, logical.check_count);
        logical_corrections.reserve(count);
        if (count)
            repair_project_kernel<<<static_cast<unsigned>(shots), 128, 0, stream>>>(
                corrections.data(), logical_corrections.data(), logical_ptr.data(),
                logical_ind.data(), pcm.bit_count, logical.check_count);
        check(cudaPeekAtLastError(), "CUDA repair logical projection");
    }
};
template <class T, bool L>
void RepairDecoder<T, L>::append_workspace(BufferPlan& plan, size_t count, size_t slots) {
    auto& p = *impl_;
    if (count > p.gpu_options.chunk_shots)
        throw std::invalid_argument("prepared repair shots exceed chunk_shots");
    if (!count) return;
    if (p.dense_fallback) {
        p.dense_fallback->append_workspace(plan, count, p.dense_fallback->worker_slot_limit());
        if (count == 1) return;
    }
    p.visit_slots(std::min({count, slots, p.worker_limit}), count, plan);
}
template <class T, bool L>
void RepairDecoder<T, L>::watch_workspace(BufferWatch& watch) {
    auto& p = *impl_;
    watch.watch_unique(p.scratch_words);
    watch.watch_unique(p.scratch_ints);
    watch.watch_unique(p.scratch_bytes);
    // Dynamic admission may add a cursor absent at the original worker cap.
    watch.watch_unique(p.admission);
    watch.watch_unique(p.arena_overflow);
    if (p.dense_fallback) p.dense_fallback->watch_workspace(watch);
}
template <class T, bool L>
size_t RepairDecoder<T, L>::watch_entries() const noexcept {
    // watch_workspace's five buffers, and its dense fallback's.
    return 5 + (impl_->dense_fallback ? impl_->dense_fallback->watch_entries() : 0);
}
template <class T, bool L>
void RepairDecoder<T, L>::release_workspace() noexcept {
    auto& p = *impl_;
    // A count above zero slots walks the admission cursor too.
    p.visit_slots(0, 1, [](auto& buffer, size_t) { buffer = std::remove_reference_t<decltype(buffer)>{}; });
    if (p.dense_fallback) p.dense_fallback->release_workspace();
}
template <class T, bool L>
void RepairDecoder<T, L>::set_before_growth(void (*notify)(void*) noexcept, void* context) noexcept {
    impl_->before_growth = notify;
    impl_->growth_context = context;
    if (impl_->dense_fallback) impl_->dense_fallback->set_before_growth(notify, context);
}
template <class T, bool L>
void RepairDecoder<T, L>::restrict_workspace(size_t count, size_t slots) noexcept {
    auto& p = *impl_;
    if (count == 1 && p.dense_fallback) return;
    if (slots < std::min(count, p.worker_limit)) {
        p.worker_limit = slots;
        p.headroom_limited = p.pipeline_limited = true;
    }
}
template <class T, bool L>
void RepairDecoder<T, L>::set_refine_priors(std::vector<std::int64_t> weights, ::ldpc::lsd_detail::RefineConstants constants) {
    auto& p = *impl_;
    if constexpr (L) {
        if (p.options.lsd_refine <= 0) return;
        if (weights.size() != size_t(bit_count()) || constants.witnesses < 1 || constants.growth_steps < 0 ||
            constants.arena < 1 || constants.arena > 65535)
            throw std::invalid_argument("CUDA LSD: refinement priors match the bit count, witnesses >= 1, "
                                        "growth steps >= 0, arena rows in [1, 65535]");
        if (constants.bucket != 1)
            throw std::invalid_argument("CUDA LSD: the refinement's rounds admit one bit a cluster (bucket 1)");
        DeviceGuard guard(p.device);
        // Only the first priors or another arena size reshape the slot; a standalone owner's next channel
        // replaces the weights alone. The weights are uploaded into their own buffer and a reshaped slot is
        // admitted before anything is installed, so a failed upload or a refused arena leaves the owner on its
        // previous plan and priors, and a retry is admitted again.
        Buffer<std::int64_t> staged;
        staged.upload(weights.data(), weights.size(), p.stream);
        p.stream.synchronize();
        auto proposal = p.kernel_plan;
        auto& refine = proposal.refine;
        const bool reshape = !refine.weights || refine.arena != constants.arena;
        refine.weights = staged.data();
        refine.gate = constants.gate;
        refine.witnesses = constants.witnesses;
        refine.growth = constants.growth_steps;
        refine.arena = constants.arena;
        if (reshape) p.plan_workers(proposal);
        else p.kernel_plan = proposal;
        p.refine_weights = std::move(staged);
    } else {
        // OSD's refinement (osd_refine) takes the weights alone; its width is the option's.
        (void)constants;
        if (p.options.osd_refine <= 0) return;
        if (weights.size() != size_t(bit_count()))
            throw std::invalid_argument("CUDA OSD: refinement priors must hold one weight per column");
        DeviceGuard guard(p.device);
        p.refine_weights.upload(weights.data(), weights.size(), p.stream);
        p.kernel_plan.refine.weights = p.refine_weights.data();
        p.stream.synchronize();
    }
}
template <class T, bool L> void RepairDecoder<T, L>::keep_refine_counts(unsigned long long* shared) {
    auto& p = *impl_;
    if constexpr (L) {
        if (p.options.lsd_refine <= 0 || p.refine_totals.capacity()) return;
        if (shared) {
            p.kernel_plan.refine.counts = shared;
            return;
        }
        DeviceGuard guard(p.device);
        p.refine_totals.reserve(7);
        check(cudaMemsetAsync(p.refine_totals.data(), 0, 7 * sizeof(unsigned long long), p.stream),
              "reset CUDA LSD refinement counts");
        p.stream.synchronize();
        p.kernel_plan.refine.counts = p.refine_totals.data();
    } else {
        (void)p, (void)shared;
    }
}
template <class T, bool L> void RepairDecoder<T, L>::reset_refine_counts(void* stream) {
    auto& p = *impl_;
    if (!p.refine_totals.capacity()) return;
    DeviceGuard guard(p.device);
    check(cudaMemsetAsync(p.refine_totals.data(), 0, 7 * sizeof(unsigned long long),
                          reinterpret_cast<cudaStream_t>(stream)), "reset CUDA LSD refinement counts");
}
template <class T, bool L> void RepairDecoder<T, L>::set_refine_shots(unsigned* flags, int div, int mod) noexcept {
    if constexpr (L) {
        auto& refine = impl_->kernel_plan.refine;
        refine.shot_flags = flags;
        refine.shot_div = div > 0 ? div : 1;
        refine.shot_mod = mod > 0 ? mod : 0;
    } else {
        (void)flags, (void)div, (void)mod;
    }
}
template <class T, bool L> ::ldpc::lsd_detail::RefineTotals RepairDecoder<T, L>::refine_counts(void* stream) const {
    const auto& p = *impl_;
    ::ldpc::lsd_detail::RefineTotals totals;
    if (!p.refine_totals.capacity()) return totals;
    DeviceGuard guard(p.device);
    unsigned long long words[7]{};
    p.refine_totals.download(words, 7, reinterpret_cast<cudaStream_t>(stream));
    check(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)), "read CUDA LSD refinement counts");
    return ::ldpc::lsd_detail::RefineTotals::from_words(words);
}
template <class T, bool L>
void RepairDecoder<T, L>::prepare_device(size_t count) {
    auto& p = *impl_;
    DeviceGuard guard(p.device);
    if (count > p.gpu_options.chunk_shots)
        throw std::invalid_argument("prepared repair shots exceed chunk_shots");
    if (!count) return;
    if (count == 1 && p.dense_fallback) {
        p.dense_fallback->prepare_device(count);
        return;
    }
    // Headroom admission already prepares the dense pool before its snapshot.
    // The ordinary reserve fast path does not, so prepare it explicitly here.
    if (p.dense_fallback && !p.gpu_options.repair_device_headroom_bytes)
        p.dense_fallback->prepare_device(count);
    p.reserve(count);
}
template <class T, bool L>
bool RepairDecoder<T, L>::refine_fits(const PCM &pcm, const Options &options, const GpuOptions &execution) noexcept {
    if constexpr (L) return RepairKernel<T, L>::refine_fits(pcm, execution.cooperative_threads, options, execution);
    else return true;
}
template <class T, bool L>
RepairDecoder<T, L>::RepairDecoder(const PCM &p, Options o, GpuOptions g) {
    if (g.chunk_shots == 0 || g.chunk_shots > 65535)
        throw std::invalid_argument("CUDA chunk_shots must be in [1,65535]");
    if (g.cooperative_threads < 32 || g.cooperative_threads > 1024 || g.cooperative_threads % 32)
        throw std::invalid_argument(
            "CUDA cooperative_threads must be a warp multiple in [32,1024]");
    if constexpr (L) {
        if (o.lsd_order != 0)
            throw std::invalid_argument("CUDA LSD supports order 0 only");
        if (o.lsd_refine < 0 || o.lsd_refine > 1024)
            throw std::invalid_argument("LsdDecoder refinement must be in [0, 1024]");
        // The second stage runs on the ordinary kernel and, above 2,048 checks, on the wide and wider chain
        // kernels, by the rule sizes() plans the chain with (RepairKernel::refine_fits).
        if (o.lsd_refine > 0 && !RepairKernel<T, L>::refine_fits(p, g.cooperative_threads, o, g))
            throw std::invalid_argument(kLsdRefineRefusal);
        if (o.small_cluster_enum_max_bits != 0)
            throw std::invalid_argument("CUDA LSD does not support small_cluster_enum_max_bits");
        if (o.bits_per_step < 1)
            throw std::invalid_argument("bits_per_step must be positive");
    } else {
        if (o.osd_order != 0)
            throw std::invalid_argument("CUDA OSD supports order 0 only");
        if (o.osd_refine < 0 || o.osd_refine > 1024)
            throw std::invalid_argument("OsdDecoder refinement must be in [0, 1024]");
    }
    if (g.lsd_local_rows && (!g.lsd_local_columns || g.lsd_local_rows > size_t(p.check_count)))
        throw std::invalid_argument("lsd_local_rows requires local columns and a cap no larger than check count");
    if (!g.lsd_overflow_slots || g.lsd_overflow_slots > 65535 ||
        (g.lsd_overflow_slots != 1 && !g.lsd_local_columns))
        throw std::invalid_argument("lsd_overflow_slots must be in [1,65535] and requires compact LSD");
    if (g.lsd_local_columns) {
        if constexpr (!L) throw std::invalid_argument("lsd_local_columns requires LSD");
        else if (g.lsd_local_columns > size_t(p.bit_count))
            throw std::invalid_argument("lsd_local_columns must not exceed the matrix bit count");
    }
    DeviceGuard guard(g.device_id);
    require_supported_device(g.device_id);
    const auto facts = query_device_facts(g.device_id);
    const bool from_device = g.repair_workspace_budget_bytes == kRepairBudgetFromDevice;
    if (from_device) g.repair_workspace_budget_bytes = RepairWorkspacePlan::device_budget(facts);
    impl_ = std::make_unique<Impl>(p, o, g, facts, from_device);
}
template <class T, bool L> RepairDecoder<T, L>::~RepairDecoder() {
    if (impl_) {
        NoThrowDeviceGuard guard(impl_->device);
        impl_.reset();
    }
}
template <class T, bool L> void RepairDecoder<T, L>::fit_launch_to_count() noexcept {
    auto& p = *impl_;
    if (p.one_shot_threads > p.gpu_options.cooperative_threads)
        p.wide_shots = 4 * size_t(p.facts.multiprocessors);
}
template <class T, bool L> size_t RepairDecoder<T, L>::wide_launch_shots() const noexcept {
    return impl_->wide_shots;
}
template <class T, bool L> const char* RepairDecoder<T, L>::kernel_variant(size_t rows) const noexcept {
    if constexpr (L) {
        const auto& p = *impl_;
        // As solve_device: a compact owner's batch-one call runs its dense fallback.
        if (rows == 1 && p.dense_fallback) return p.dense_fallback->kernel_variant(rows);
        const bool wide = rows == 1 || rows <= p.wide_shots;
        return RepairKernel<T, L>::variant(p.pcm.check_count, p.pcm.bit_count, p.options,
            wide ? p.one_shot_threads : p.gpu_options.cooperative_threads, p.gpu_options, p.kernel_plan);
    } else {
        (void)rows;
        return nullptr;
    }
}
template <class T, bool L> std::string RepairDecoder<T, L>::kernel_variants(size_t lo, size_t hi) const {
    std::vector<std::string_view> names;
    if constexpr (L) {
        const auto& p = *impl_;
        const auto add = [&](std::string_view name) {
            if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
        };
        // One row count per launch shape solve_device takes in [lo, hi]: the
        // batch width above wide_shots, the one-shot width up to it, one row.
        for (const size_t rows : {hi, std::min(hi, p.wide_shots), std::max<size_t>(lo, 2), lo}) {
            if (!rows || rows < lo || rows > hi) continue;
            add(kernel_variant(rows));
            if (rows > 1 && p.dense_fallback) add(p.dense_fallback->kernel_variant(rows));
        }
    }
    std::string joined;
    for (const auto name : names) joined += (joined.empty() ? "" : "|") + std::string(name);
    return joined;
}
template <class T, bool L> RepairDecoder<T, L>::RepairDecoder(RepairDecoder &&) noexcept = default;
template <class T, bool L>
RepairDecoder<T, L> &RepairDecoder<T, L>::operator=(RepairDecoder &&other) noexcept {
    if (this != &other) {
        if (impl_) {
            NoThrowDeviceGuard guard(impl_->device);
            impl_.reset();
        }
        impl_ = std::move(other.impl_);
    }
    return *this;
}
template <class T, bool L> void RepairDecoder<T, L>::set_channel_llrs(const std::vector<T> &l) {
    impl_->validate_llrs(l);
    // A standalone LSD refines by its own channel (lsd_refine), as the CPU's does; the channel is installed once
    // its refinement is.
    if constexpr (L) {
        if (impl_->options.lsd_refine > 0)
            set_refine_priors(channel_detail::fixed_prior_weights(std::vector<double>(l.begin(), l.end())),
                              ::ldpc::lsd_detail::refine_pipeline_constants(impl_->options.lsd_refine));
    } else if (impl_->options.osd_refine > 0) {
        // So does a standalone OSD (osd_refine).
        set_refine_priors(channel_detail::fixed_prior_weights_from_llrs(std::span<const T>(l)), {});
    }
    impl_->channel = l;
}
template <class T, bool L> void RepairDecoder<T, L>::set_channel_probs(const std::vector<T> &p) {
    if (p.size() != size_t(bit_count()))
        throw std::invalid_argument("channel probability length must match bit count");
    channel_detail::validate_finite_channel_probabilities(p);
    std::vector<T> l(p.size());
    for (size_t i = 0; i < p.size(); ++i)
        l[i] = bsc_prob_to_llr(p[i]);
    if constexpr (L) {
        if (impl_->options.lsd_refine > 0)
            set_refine_priors(channel_detail::fixed_prior_weights_from_probs(std::span<const T>(p)),
                              ::ldpc::lsd_detail::refine_pipeline_constants(impl_->options.lsd_refine));
    } else if (impl_->options.osd_refine > 0) {
        set_refine_priors(channel_detail::fixed_prior_weights_from_probs(std::span<const T>(p)), {});
    }
    impl_->channel = std::move(l);
}
template <class T, bool L>
void RepairDecoder<T, L>::solve_device(const uint8_t *s, const T *l, uint8_t *out, uint8_t *ok,
                                       size_t count, size_t stride, void *opaque_stream,
                                       const uint8_t *active, ActiveShots compact, bool refine) {
    auto &p = *impl_;
    DeviceGuard guard(p.device);
    if constexpr (L) {
        if (p.options.lsd_refine > 0 && !p.kernel_plan.refine.weights)
            throw std::invalid_argument("CUDA LSD: refinement needs its owner's prior weights");
    } else if (p.options.osd_refine > 0 && !p.kernel_plan.refine.weights) {
        throw std::invalid_argument("CUDA OSD: refinement needs its owner's prior weights");
    }
    if (stride && stride != size_t(bit_count()))
        throw std::invalid_argument("device LLR stride must be zero or bit count");
    if (count == 0)
        return;
    if ((compact.ids || compact.count || compact.cursor) &&
        (!compact.ids || !compact.count || !compact.cursor || (p.dense_fallback && count > p.gpu_options.chunk_shots)))
        throw std::invalid_argument("compact repair requires count/cursor storage, and one chunk with an overflow pool");
    // A fresh batch-one call needs no compact arena or overflow queue. Its one
    // retained dense slot is already budgeted and avoids an extra kernel chain.
    if (count == 1 && p.dense_fallback) {
        p.dense_fallback->solve_device(s, l, out, ok, count, stride, opaque_stream, active, compact, refine);
        return;
    }
    p.reserve(std::min(count, p.gpu_options.chunk_shots));
    auto stream = reinterpret_cast<cudaStream_t>(opaque_stream);
    const bool wide = count == 1 || count <= p.wide_shots;
    const int threads = wide ? p.one_shot_threads : p.gpu_options.cooperative_threads;
    const size_t rows = compact ? count : p.gpu_options.chunk_shots;  // a list is one launch
    for (size_t start = 0; start < count; start += rows) {
        size_t chunk = std::min(count - start, rows);
        const size_t workers = std::min(chunk, p.worker_limit);
        auto *cursor = compact ? compact.cursor : chunk > workers ? p.admission.data() : nullptr;
        if (cursor) check(cudaMemsetAsync(cursor, 0, sizeof(unsigned), stream), "reset CUDA repair admission");
        if (p.dense_fallback)
            check(cudaMemsetAsync(p.arena_overflow.data(), 0, sizeof(unsigned), stream), "reset compact LSD overflow");
        // The refinement counts name each row by its place in this call (set_refine_shots).
        auto plan = p.kernel_plan;
        if (!refine) plan.refine = {};
        if constexpr (L) plan.refine.row_base = start;
        RepairKernel<T, L>::launch(p.matrix(), p.options, s + start * check_count(),
                                   l + start * stride, out + start * bit_count(), ok + start, chunk,
                                   stride, p.scratch_words.data(), p.scratch_ints.data(),
                                   p.scratch_bytes.data(), p.words_per_shot, p.ints_per_shot,
                                   p.bytes_per_shot, threads,
                                   p.shared_bytes, stream, active ? active + start : nullptr,
                                   workers, cursor, compact, p.gpu_options, plan);
        check(cudaPeekAtLastError(), "CUDA repair kernel launch");
        if (p.dense_fallback)
            p.dense_fallback->solve_device(s + start * check_count(), l + start * stride,
                out + start * bit_count(), ok + start, chunk, stride, opaque_stream,
                nullptr, {p.arena_overflow.data() + 2, p.arena_overflow.data(), p.arena_overflow.data() + 1}, refine);
    }
}
template <class T, bool L>
const std::vector<uint8_t> &RepairDecoder<T, L>::solve_host(const std::vector<uint8_t> &s,
                                                          const std::vector<T> &l, bool logical) {
    auto &p = *impl_;
    if (logical && !p.logical_enabled)
        throw std::invalid_argument("logical observables are not configured");
    p.validate_syndrome(s);
    // The stored channel (decode) was validated when it was set.
    if (&l != &p.channel) p.validate_llrs(l);
    DeviceGuard guard(p.device);
    p.syndromes.upload(s.data(), s.size(), p.stream);
    p.llrs.upload(l.data(), l.size(), p.stream);
    p.corrections.reserve(bit_count());
    p.satisfaction.reserve(1);
    solve_device(p.syndromes.data(), p.llrs.data(), p.corrections.data(), p.satisfaction.data(), 1,
                 0, static_cast<cudaStream_t>(p.stream));
    if (logical) {
        p.project_device(1);
        p.logical_output.resize(logical_observable_count());
    }
    auto &output = logical ? p.logical_output : p.output;
    auto &corrections = logical ? p.logical_corrections : p.corrections;
    uint8_t ok = 0;
    corrections.download(output.data(), output.size(), p.stream);
    p.satisfaction.download(&ok, 1, p.stream);
    p.stream.synchronize();
    p.satisfied = ok != 0;
    return output;
}
template <class T, bool L>
const std::vector<uint8_t> &RepairDecoder<T, L>::solve(const std::vector<uint8_t> &s,
                                                      const std::vector<T> &l) {
    return solve_host(s, l, false);
}
template <class T, bool L>
const std::vector<uint8_t> &RepairDecoder<T, L>::decode(const std::vector<uint8_t> &s) {
    return solve(s, impl_->channel);
}
template <class T, bool L>
const std::vector<uint8_t> &RepairDecoder<T, L>::solve_logical(const std::vector<uint8_t> &s,
                                                              const std::vector<T> &l) {
    return solve_host(s, l, true);
}
template <class T, bool L>
const std::vector<uint8_t> &RepairDecoder<T, L>::decode_logical(const std::vector<uint8_t> &s) {
    return solve_logical(s, impl_->channel);
}
template <class T, bool L>
void RepairDecoder<T, L>::set_logical_observables(const PCM &logical, bool only) {
    if (logical.bit_count != bit_count())
        throw std::invalid_argument("logical matrix bit count mismatch");
    auto &p = *impl_;
    PCM checked(logical.check_count, logical.bit_count, logical.csr_ptr, logical.csr_ind);
    // A matrix of no observables configures none, as on the CPU owners.
    if (checked.check_count == 0) {
        clear_logical_observables();
        return;
    }
    DeviceGuard guard(p.device);
    // Both buffers grow before either is overwritten, so a failed allocation leaves the installed offsets
    // with their own indices; nothing after the two reserves allocates.
    Buffer<int> grown_ptr, grown_ind;
    if (checked.csr_ptr.size() > p.logical_ptr.capacity()) grown_ptr.reserve(checked.csr_ptr.size());
    if (checked.csr_ind.size() > p.logical_ind.capacity()) grown_ind.reserve(checked.csr_ind.size());
    if (grown_ptr.capacity()) p.logical_ptr = std::move(grown_ptr);
    if (grown_ind.capacity()) p.logical_ind = std::move(grown_ind);
    p.logical_ptr.upload(checked.csr_ptr.data(), checked.csr_ptr.size(), p.stream);
    p.logical_ind.upload(checked.csr_ind.data(), checked.csr_ind.size(), p.stream);
    p.stream.synchronize();
    p.logical = std::move(checked);
    p.logical_enabled = true;
    p.logical_only = only;
}
template <class T, bool L> void RepairDecoder<T, L>::clear_logical_observables() {
    impl_->logical = PCM();
    impl_->logical_enabled = false;
    impl_->logical_only = false;
    impl_->logical_output.clear();
}
template <class T, bool L> bool RepairDecoder<T, L>::has_logical_observables() const noexcept {
    return impl_->logical_enabled;
}
template <class T, bool L> int RepairDecoder<T, L>::logical_observable_count() const noexcept {
    return impl_->logical_enabled ? impl_->logical.check_count : 0;
}
template <class T, bool L> bool RepairDecoder<T, L>::get_logical_only() const noexcept {
    return impl_->logical_only;
}
template <class T, bool L> void RepairDecoder<T, L>::set_logical_only(bool v) {
    impl_->logical_only = v;
}
template <class T, bool L> bool RepairDecoder<T, L>::last_satisfied() const noexcept {
    return impl_->satisfied;
}
template <class T, bool L> int RepairDecoder<T, L>::bit_count() const noexcept {
    return impl_->pcm.bit_count;
}
template <class T, bool L> int RepairDecoder<T, L>::check_count() const noexcept {
    return impl_->pcm.check_count;
}
template <class T, bool L> size_t RepairDecoder<T, L>::device_workspace_bytes() const noexcept {
    auto &p = *impl_;
    return p.scratch_words.capacity() * 8 + p.scratch_ints.capacity() * 4 +
           p.scratch_bytes.capacity() + p.admission.bytes() + p.arena_overflow.bytes() +
           (p.dense_fallback ? p.dense_fallback->device_workspace_bytes() : 0);
}
template <class T, bool L> size_t RepairDecoder<T, L>::device_immutable_bytes() const noexcept {
    const auto &p = *impl_;
    return p.rows.bytes() + p.row_nonzero.bytes() + p.row_window.bytes() + p.rp.bytes() + p.ri.bytes() + p.cp.bytes() + p.ci.bytes() +
        p.logical_ptr.bytes() + p.logical_ind.bytes() + p.refine_weights.bytes() +
        (p.dense_fallback ? p.dense_fallback->device_immutable_bytes() : 0);
}
template <class T, bool L> size_t RepairDecoder<T, L>::device_owned_bytes() const noexcept {
    const auto &p = *impl_;
    return device_immutable_bytes() + device_workspace_bytes() + p.syndromes.bytes() +
        p.corrections.bytes() + p.satisfaction.bytes() + p.logical_corrections.bytes() + p.llrs.bytes() +
        p.refine_totals.bytes();
}
template <class T, bool L> size_t RepairDecoder<T, L>::worker_slot_limit() const noexcept {
    return impl_->worker_limit;
}
template <class T, bool L> size_t RepairDecoder<T, L>::worker_slot_bytes() const noexcept {
    return impl_->workspace_plan.slot_bytes;
}
template <class T, bool L> const char* RepairDecoder<T, L>::worker_limit_reason() const noexcept {
    return impl_->pipeline_limited ? "pipeline_workspace" :
        impl_->headroom_limited ? "device_headroom" :
        impl_->workspace_plan.byte_limited ? "workspace_budget" : "occupancy_or_chunk";
}
template <class T, bool L> size_t RepairDecoder<T, L>::workspace_budget_bytes() const noexcept {
    return impl_->gpu_options.repair_workspace_budget_bytes;
}
template <class T, bool L> int RepairDecoder<T, L>::one_shot_threads() const noexcept {
    return impl_->one_shot_threads;
}
template <class T, bool L> size_t RepairDecoder<T, L>::headroom_query_count() const noexcept {
    return impl_->headroom_queries + (impl_->dense_fallback ? impl_->dense_fallback->headroom_query_count() : 0);
}
template <class T, bool L> size_t RepairDecoder<T, L>::last_admission_free_bytes() const noexcept {
    return impl_->headroom_queries || !impl_->dense_fallback ? impl_->last_free_bytes
        : impl_->dense_fallback->last_admission_free_bytes();
}
template <class T, bool L> size_t RepairDecoder<T, L>::last_growth_peak_bytes() const noexcept {
    return impl_->headroom_queries || !impl_->dense_fallback ? impl_->last_growth_peak
        : impl_->dense_fallback->last_growth_peak_bytes();
}
template <class T, bool L>
void RepairDecoder<T, L>::batch(const std::vector<std::vector<uint8_t>> &s,
                                std::vector<std::vector<uint8_t>> &out, bool logical) {
    auto &p = *impl_;
    if (&s == &out)
        throw std::invalid_argument("batch input and output must not alias");
    if (logical && !p.logical_enabled)
        throw std::invalid_argument("logical observables are not configured");
    for (const auto &row : s)
        p.validate_syndrome(row);
    DeviceGuard guard(p.device);
    out.assign(s.size(), std::vector<uint8_t>(logical ? logical_observable_count() : bit_count()));
    const size_t cap = std::min(s.size(), p.gpu_options.chunk_shots);
    std::vector<uint8_t> packed(checked_product(cap, check_count())),
        decoded(checked_product(cap, logical ? logical_observable_count() : bit_count()));
    p.llrs.upload(p.channel.data(), p.channel.size(), p.stream);
    p.corrections.reserve(checked_product(cap, bit_count()));
    p.satisfaction.reserve(cap);
    for (size_t start = 0; start < s.size(); start += p.gpu_options.chunk_shots) {
        size_t count = std::min(s.size() - start, cap);
        for (size_t j = 0; j < count; ++j)
            std::copy(s[start + j].begin(), s[start + j].end(), packed.begin() + j * check_count());
        p.syndromes.upload(packed.data(), count * check_count(), p.stream);
        solve_device(p.syndromes.data(), p.llrs.data(), p.corrections.data(), p.satisfaction.data(),
                     count, 0, static_cast<cudaStream_t>(p.stream));
        if (logical) {
            p.project_device(count);
            p.logical_corrections.download(decoded.data(), count * logical_observable_count(),
                                           p.stream);
        } else
            p.corrections.download(decoded.data(), count * bit_count(), p.stream);
        p.stream.synchronize();
        for (size_t j = 0; j < count; ++j) {
            size_t width = logical ? logical_observable_count() : bit_count();
            std::copy_n(decoded.begin() + j * width, width, out[start + j].begin());
        }
    }
    // Standalone CPU repair batches publish their correction rows even for
    // inconsistent targets; composed pipelines own the batch failure policy.
}
template <class T, bool L>
void RepairDecoder<T, L>::batch_decode(const std::vector<std::vector<uint8_t>> &s,
                                       std::vector<std::vector<uint8_t>> &out, int threads) {
    if (threads < 0)
        throw std::invalid_argument("num_threads must be nonnegative");
    batch(s, out, false);
}
template <class T, bool L>
void RepairDecoder<T, L>::batch_decode_logical(const std::vector<std::vector<uint8_t>> &s,
                                               std::vector<std::vector<uint8_t>> &out,
                                               int threads) {
    if (threads < 0)
        throw std::invalid_argument("num_threads must be nonnegative");
    batch(s, out, true);
}
} // namespace ldpc::gpu
