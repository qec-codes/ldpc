// thread_local_clone.tpp
//
// The worker clones of BpDecoder<T> for batches. A clone shares the parent's
// immutable graph and owns every mutable buffer. Buffer contents are not
// copied, because each schedule initialises them at the start of a decode, and
// the caches of the vertical schedule stay empty until a shot needs them.
//
// The pool grows to the number of workers and keeps idle clones.
// sync_thread_local_decoder() compares config_version and channel_version and
// copies the configuration or the priors into a clone only when they changed.

#ifndef LDPC_DECODERS_BP_CPU_SUPPORT_THREAD_LOCAL_CLONE_TPP
#define LDPC_DECODERS_BP_CPU_SUPPORT_THREAD_LOCAL_CLONE_TPP

namespace ldpc {

// Grow the clone pool to the shared PoolRule target and bring every retained
// clone up to date. A smaller call activates a prefix without destroying the
// tail. Graph construction is complete before this decoder exists.
template <typename T>
int BpDecoder<T>::prepare_tls_decoders(int thread_count, size_t shots) {
    tls_pool_.deactivate();
    const int target = tls_pool_.target(shots, thread_count);
    const int active = tls_pool_.activate(target, [&](int) {
        return std::make_unique<BpDecoder>(make_thread_local_clone_fast());
    });
    // Refresh the whole retained pool. A clone
    // that sat out several calls is therefore current before it can become
    // active again, while unchanged versions keep this loop cheap.
    for (int t = 0; t < tls_pool_.constructed(); ++t) {
        sync_thread_local_decoder(tls_pool_[static_cast<size_t>(t)]);
    }
    return active;
}

// Native flat batches retain their inter-frame arena beside the same decoder
// clone that owns maintained per-shot state. There is no second
// pool: an ineligible or nested call activates these exact slots through
// prepare_tls_decoders(), while an eligible flat call provisions the optional
// native tail before publishing the active prefix.
template <typename T>
int BpDecoder<T>::prepare_native_tls_decoders(int thread_count,
                                              size_t shots,
                                              size_t id_block,
                                              size_t workspace_bytes) {
    tls_pool_.deactivate();
    const int target = tls_pool_.target(shots, thread_count);

    for (int slot = 0; slot < tls_pool_.constructed(); ++slot) {
        sync_thread_local_decoder(tls_pool_[static_cast<size_t>(slot)]);
    }
    for (int slot = 0; slot < std::min(target, tls_pool_.constructed());
         ++slot) {
        auto& scratch =
            tls_pool_[static_cast<size_t>(slot)].native_batch_scratch_;
        if (scratch.ids.size() < id_block) {
            if (scratch.ids.capacity() <
                bp_detail::kNativeBatchScratchBlockCeiling) {
                scratch.ids.reserve(
                    bp_detail::kNativeBatchScratchBlockCeiling);
            }
            scratch.ids.resize(id_block);
        }
        if (scratch.exceptional.capacity() <
            bp_detail::kNativeBatchScratchBlockCeiling) {
            scratch.exceptional.reserve(
                bp_detail::kNativeBatchScratchBlockCeiling);
        }
        scratch.exceptional.resize(id_block);
        scratch.interframe.ensure(workspace_bytes);
    }

    return tls_pool_.activate(target, [&](int) {
        auto decoder =
            std::make_unique<BpDecoder>(make_thread_local_clone_fast());
        sync_thread_local_decoder(*decoder);
        auto& scratch = decoder->native_batch_scratch_;
        scratch.ids.reserve(bp_detail::kNativeBatchScratchBlockCeiling);
        scratch.ids.resize(id_block);
        scratch.exceptional.reserve(
            bp_detail::kNativeBatchScratchBlockCeiling);
        scratch.exceptional.resize(id_block);
        scratch.interframe.ensure(workspace_bytes);
        return decoder;
    });
}

template <typename T>
BpDecoder<T> BpDecoder<T>::make_thread_local_clone_fast() const {
    return BpDecoder(*this, CloneTag{});
}

// Push parent-side changes into a cached clone. Each block is guarded by its
// version counter so unchanged state is never copied; for a typical batch
// loop with stable configuration this whole function is two version-counter
// comparisons.
template <typename T>
void BpDecoder<T>::sync_thread_local_decoder(BpDecoder& dst) const {
    if (dst.last_config_version != config_version) {
        // Only copy mutable settings when they changed on the parent decoder,
        // keeping thread-local state reuse cheap for repeated batches.
        dst.max_iterations = max_iterations;
        dst.check_syndrome = check_syndrome;
        dst.syndrome_check_interval = syndrome_check_interval;
        dst.min_sum_offset = min_sum_offset;
        dst.min_sum_normalization = min_sum_normalization;
        dst.min_sum_clamp = min_sum_clamp;
        dst.product_sum_offset = product_sum_offset;
        dst.product_sum_normalization = product_sum_normalization;
        dst.product_sum_clamp = product_sum_clamp;
        dst.logical_pcm = logical_pcm;
        dst.logical_decoding.assign(static_cast<size_t>(logical_pcm.check_count), 0);
        dst.logical_enabled = logical_enabled;
        dst.logical_only = logical_only;
        // Configuration, so it travels with the block above; the clone's
        // prior-decision template is dropped below.
        dst.serial_step_checkpoints = serial_step_checkpoints;
        dst.serial_layer_checkpoints = serial_layer_checkpoints;
        dst.serial_layer_order_ = serial_layer_order_;
        dst.serial_layer_ends_ = serial_layer_ends_;
        dst.column_visit_ = column_visit_;
        dst.column_layer_visit_ = column_layer_visit_;
        // Re-binding the dispatch pointer is only needed when the schedule
        // or update rule actually moved.
        const bool execution_changed =
            dst.schedule != schedule || dst.check_update != check_update;
        // Logical projection and execution metadata are one immutable plan,
        // so every configuration refresh copies the executor even when the
        // schedule/update pair itself stayed put.
        dst.executor_ = executor_;
        dst.pcm = &dst.executor_.plan().pcm();
        if (execution_changed) {
            dst.schedule = schedule;
            dst.check_update = check_update;
            dst.bind_decode_func();
        }
        // Degree caches and the scratch sizing derived from them follow the
        // parent (rebuild_caches() bumps config_version precisely so this
        // block re-runs after a PCM-degree refresh).
        dst.row_degree = row_degree;
        dst.col_degree = col_degree;
        dst.max_row_degree = max_row_degree;
        dst.max_col_degree = max_col_degree;
        dst.horizontal_edge_simd_enabled_ = horizontal_edge_simd_enabled_;
        dst.horizontal_edge_rows_ = horizontal_edge_rows_;
        // The decoder's `backend=` cap is configuration and must travel with
        // it: a worker clone that lost the cap would enter a kernel the caller
        // capped away. The executor copied above already carries the resolved
        // kernel plan; these two are what the within-shot route levers read.
        dst.backend_cap_ = backend_cap_;
        dst.backend_forced_ = backend_forced_;
        dst.check_tanh_scratch.resize(static_cast<size_t>(dst.max_row_degree));
        dst.check_sign_scratch.resize(static_cast<size_t>(dst.max_row_degree));
        dst.check_prefix_prod_scratch.resize(static_cast<size_t>(dst.max_row_degree));
        dst.check_E_scratch.resize(static_cast<size_t>(dst.max_row_degree));
        dst.bit_prefix_prod_scratch.resize(static_cast<size_t>(dst.max_col_degree));
        dst.row_sign_scratch.resize(static_cast<size_t>(dst.max_row_degree));
        dst.size_horizontal_edge_buffers();
        // Vertical scalar caches are sized by their owning shot/visit entry.
        // Keep any warmed capacities, but a horizontal-only clone allocates
        // none merely because its configuration or channel was refreshed.
        // Serial update orders are configuration; copy them so a clone walks the
        // same permutation as the parent.
        dst.serial_bit_order_ = serial_bit_order_;
        dst.serial_check_order_ = serial_check_order_;
        dst.serial_bit_order_identity_ = serial_bit_order_identity_;
        dst.serial_check_order_identity_ = serial_check_order_identity_;
        // Derived from the two lines above and the shared PCM, so it
        // is copied: a clone must fuse exactly the steps
        // its parent fuses.
        dst.serial_check_pair_plan_ = serial_check_pair_plan_;
        // The layered configuration travels with the orders it produced: the
        // flag, the caller's own groups (so a later set_schedule() on the
        // clone reproduces the same partition on the other axis) and the
        // geometry the route policy prices. Copied: re-colouring per worker
        // would be the same answer at the colouring's cost.
        dst.layered_ = layered_;
        dst.layers_supplied_ = layers_supplied_;
        dst.layer_groups_ = layer_groups_;
        dst.layer_count_ = layer_count_;
        dst.median_layer_size_ = median_layer_size_;
        // The horizontal device's tiling is a function of the shared PCM and
        // the check order just copied, so it is the same tiling: share the
        // layout and the decision. The slot-major message slab is per-worker
        // and is sized on adoption only.
        dst.horizontal_wave_enabled_ = horizontal_wave_enabled_;
        dst.horizontal_wave_layout_ = horizontal_wave_layout_;
        dst.horizontal_wave_decision_ = horizontal_wave_decision_;
        dst.horizontal_wave_state_ = nullptr;
        if (horizontal_wave_decision_.adopt && horizontal_wave_layout_) {
            dst.horizontal_wave_state_ =
                std::make_unique<bp_simd::HorizontalWaveStateF32>();
            bp_simd::horizontal_wave_prepare_state_f32(
                *horizontal_wave_layout_, *dst.horizontal_wave_state_);
        }
        dst.invalidate_serial_step_prior();
        dst.last_config_version = config_version;
    }
    if (dst.last_channel_version != channel_version) {
        dst.channel_llrs = channel_llrs;
        dst.channel_ratios = channel_ratios;
        dst.channel_llr_shortcut_ = channel_llr_shortcut_;
        dst.channel_ratios_stale_ = channel_ratios_stale_;
        dst.invalidate_serial_step_prior();
        dst.last_channel_version = channel_version;
    }
}

// Clone constructor for a BP or ensemble worker.
// Copies configuration, shares the immutable graph owner, and allocates every
// mutable buffer without copying its contents. Decode always re-initialises its
// working state, so cloning buffer contents would be wasted work.
template <typename T>
BpDecoder<T>::BpDecoder(const BpDecoder& src, CloneTag)
    // Initialiser list matches declaration order in bp_decoder.hpp. The graph
    // allocation is shared with the parent and the convenience pointer is
    // rebound into that same immutable allocation.
    : max_iterations(src.max_iterations),
      iterations_run(0),
      last_syndrome_satisfied(false),
      check_syndrome(src.check_syndrome),
      syndrome_check_interval(src.syndrome_check_interval),
      min_sum_offset(src.min_sum_offset),
      min_sum_normalization(src.min_sum_normalization),
      min_sum_clamp(src.min_sum_clamp),
      product_sum_offset(src.product_sum_offset),
      product_sum_normalization(src.product_sum_normalization),
      product_sum_clamp(src.product_sum_clamp),
      schedule(src.schedule),
      check_update(src.check_update),
      decode_func(nullptr),
      executor_(src.executor_),
      pcm(&executor_.plan().pcm()) {
    // Size (don't copy) the per-shot working buffers.
    bit_to_check_msgs.resize(src.bit_to_check_msgs.size());
    decoding_llrs.resize(src.decoding_llrs.size());
    decoding_llrs_old.resize(src.decoding_llrs_old.size());
    decoding.resize(src.decoding.size());
    channel_llrs.resize(src.channel_llrs.size());
    channel_ratios.resize(src.channel_ratios.size());
    decoding_ratios.resize(src.decoding_ratios.size());
    decoding_ratios_old.resize(src.decoding_ratios_old.size());
    // The logical projection matrix is small, so a value copy is fine here.
    logical_pcm = src.logical_pcm;
    logical_decoding.assign(static_cast<size_t>(logical_pcm.check_count), 0);
    logical_enabled = src.logical_enabled;
    logical_only = src.logical_only;
    // The `backend=` cap, copied for the same reason every other
    // configuration field is: a clone must not enter a kernel its parent was
    // capped away from.
    backend_cap_ = src.backend_cap_;
    backend_forced_ = src.backend_forced_;
    // Configuration; the tracker's own buffers stay unallocated until a
    // checkpoint shot asks for them, exactly like vertical_partial_scratch.
    serial_step_checkpoints = src.serial_step_checkpoints;
    serial_layer_checkpoints = src.serial_layer_checkpoints;
    serial_layer_order_ = src.serial_layer_order_;
    serial_layer_ends_ = src.serial_layer_ends_;
    column_visit_ = src.column_visit_;
    column_layer_visit_ = src.column_layer_visit_;
    invalidate_serial_step_prior();
    // Nothing has been synchronised into this clone yet, so its first
    // sync_thread_local_decoder() copies both versioned blocks whatever the
    // source's counters read: a source that is itself a clone has counters at
    // zero, which a zero here would match, leaving zero channel priors.
    last_channel_version = ~uint64_t{0};
    last_config_version = ~uint64_t{0};

    // Degree caches and scratch sizing mirror the parent so kernels can run
    // immediately. Channel contents are synced lazily by
    // sync_thread_local_decoder() before the first batch use.
    row_degree = src.row_degree;
    col_degree = src.col_degree;
    max_row_degree = src.max_row_degree;
    max_col_degree = src.max_col_degree;
    horizontal_edge_simd_enabled_ = src.horizontal_edge_simd_enabled_;
    horizontal_edge_rows_ = src.horizontal_edge_rows_;
    check_tanh_scratch.resize(static_cast<size_t>(max_row_degree));
    check_sign_scratch.resize(static_cast<size_t>(max_row_degree));
    check_prefix_prod_scratch.resize(static_cast<size_t>(max_row_degree));
    check_E_scratch.resize(static_cast<size_t>(max_row_degree));
    bit_prefix_prod_scratch.resize(static_cast<size_t>(max_col_degree));
    row_sign_scratch.resize(static_cast<size_t>(max_row_degree));
    size_horizontal_edge_buffers();
    // The vertical running values, partial scratch and product-sum arrays stay empty
    // until this clone runs their owning shot/visit entry. They are scratch,
    // so a clone of a warmed vertical parent still need not copy them.
    // Serial update orders are configuration, so copy them: a clone
    // preserves the parent's explicit or layered permutation.
    serial_bit_order_ = src.serial_bit_order_;
    serial_check_order_ = src.serial_check_order_;
    serial_bit_order_identity_ = src.serial_bit_order_identity_;
    serial_check_order_identity_ = src.serial_check_order_identity_;
    // Derived state, copied for the same reason: re-deriving it would be a
    // second O(edge_count) pass per worker for an identical answer.
    serial_check_pair_plan_ = src.serial_check_pair_plan_;
    // The layered configuration, for the
    // reason above: copied.
    layered_ = src.layered_;
    layers_supplied_ = src.layers_supplied_;
    layer_groups_ = src.layer_groups_;
    layer_count_ = src.layer_count_;
    median_layer_size_ = src.median_layer_size_;
    // Same argument as in sync_thread_local_decoder: identical PCM, identical
    // check order, therefore identical tiling. Shared const; the per-worker
    // message arrays are this clone's own.
    horizontal_wave_enabled_ = src.horizontal_wave_enabled_;
    horizontal_wave_layout_ = src.horizontal_wave_layout_;
    horizontal_wave_decision_ = src.horizontal_wave_decision_;
    horizontal_wave_state_ = nullptr;
    if (src.horizontal_wave_decision_.adopt && horizontal_wave_layout_) {
        horizontal_wave_state_ =
            std::make_unique<bp_simd::HorizontalWaveStateF32>();
        bp_simd::horizontal_wave_prepare_state_f32(
            *horizontal_wave_layout_, *horizontal_wave_state_);
    }
    bind_decode_func();
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SUPPORT_THREAD_LOCAL_CLONE_TPP
