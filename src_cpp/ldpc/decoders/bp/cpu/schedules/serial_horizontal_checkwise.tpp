// serial_horizontal_checkwise.tpp
//
// The kernels of the serial-horizontal schedule, also called checkwise or layered. It visits the checks one at a time
// and adds each check's new messages to the posterior before it moves on, so that a later check of the same iteration
// already sees them. This converges in fewer iterations than flooding.
//
// The schedule reads only the CSR rows. There is no pass over the bits and no stored bit-to-check message; for edge k
// of column col,
//
//     b2c = decoding_llrs[col] - check_to_bit_msgs[k]
//     decoding_llrs[col] += new_c2b - check_to_bit_msgs[k];   check_to_bit_msgs[k] = new_c2b
//
// - The sign rule is the strict v <= 0 (bp::negative_sign), for messages and for hard decisions. The flooding kernels
//   use a tolerance band instead.
// - Min-sum clips the two minima of a row at the message bound (bp_numerics.hpp). That keeps the posterior within its
//   bound, so it has no clip of its own.
// - Min-sum takes a shorter path at the default transform (offset 0, normalisation 1, clamp 0), where the skipped steps
//   would change no bit.
// - Product-sum runs update_product_sum_row() of single_scan_flooding.tpp on each row.

#ifndef LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_HORIZONTAL_CHECKWISE_TPP
#define LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_HORIZONTAL_CHECKWISE_TPP

namespace ldpc {

// ---------------------------------------------------------------------------
// Shared message initialisation for the checkwise iteration
// ---------------------------------------------------------------------------
// The posterior starts at the channel prior. The check-to-bit messages start
// at +0 (the additive identity), so the first row each check processes sees
// pure channel evidence on its edges. Each shot's first iteration
// (`zero_based_iteration == 0`) takes each old message as +0
// without loading it and writes every slot it reads. Every iteration visits each
// row of serial_check_order_ once (a validated permutation) and each CSR slot
// belongs to one row, so the first iteration writes the whole array before the
// second reads it. The first checkpointed iteration also takes +0 and clears
// only unvisited slots via serial_step_clear_unvisited() if it stops early.
// There is no bit-to-check buffer to
// seed.
template <typename T>
void BpDecoder<T>::initialize_checkwise_messages() {
    std::copy(channel_llrs.begin(), channel_llrs.end(), decoding_llrs.begin());
}

// ---------------------------------------------------------------------------
// Top-level decode drivers (one per check-update rule)
// ---------------------------------------------------------------------------

// Serial-horizontal min-sum.
//
// Per row, two passes over its CSR edges:
//   Pass 1 reconstructs each incoming message b2c = posterior - c2b[k] and
//     records the two smallest |b2c| (min1/min2, exclude-self magnitudes) plus
//     the running sign parity (seeded with the syndrome bit, strict v <= 0).
//   Pass 2 emits each edge's new check-to-bit message (exclude-self magnitude
//     with the configured offset/normalisation/clamp, sign = parity with this
//     edge's own sign removed) and folds it into the posterior in place.
template <typename T>
void BpDecoder<T>::begin_serial_horizontal_checkwise_min_sum_shot() {
    initialize_checkwise_messages();
    iterations_run = 0;
    last_syndrome_satisfied = false;
}

// Checkpoint dispatch stays in the callers to keep the ordinary round
// free of checkpoint work. The checkpointed twin preserves per-edge
// arithmetic; the paired-round and serial-step suites guard both paths.
template <typename T>
bool BpDecoder<T>::run_serial_horizontal_checkwise_min_sum_round(
    detail::SyndromeView syndrome,
    int zero_based_iteration) {
    // Fast default-transform predicate. When
    // offset==0 && norm==1 && clamp==0, apply_offset_and_normalization and
    // apply_min_sum_clamp are exact IEEE-754 no-ops on the finite
    // non-negative magnitudes here (mag*1.0 == mag; clamp<=0 returns value
    // unchanged), so the outgoing magnitude is the raw exclude-self minimum.
    const bool default_transform = (min_sum_offset == static_cast<T>(0) &&
                                    min_sum_normalization == static_cast<T>(1) &&
                                    min_sum_clamp == static_cast<T>(0));

    // Hoist non-aliasing raw pointers (decoding_llrs / check_to_bit_msgs /
    // csr_ind are distinct allocations) so the compiler can keep min1/min2/
    // parity in registers across the in-place posterior writes.
    T* LDPC_RESTRICT dl = decoding_llrs.data();
    T* LDPC_RESTRICT cb = check_to_bit_msgs.data();
    const int* LDPC_RESTRICT ci = pcm->csr_ind.data();

    // One row's live exclude-self state.
    struct RowAccumulator {
        T min1 = std::numeric_limits<T>::max();
        T min2 = std::numeric_limits<T>::max();
        int min1_index = -1;
        bool parity = false;
        int start = 0;
        int end = 0;
    };

    const auto begin_row = [&](int r) {
        RowAccumulator acc;
        acc.start = pcm->csr_ptr[static_cast<size_t>(r)];
        acc.end = pcm->csr_ptr[static_cast<size_t>(r + 1)];
        return acc;
    };
    // This edge's last check-to-bit contribution: +0 without a load in the
    // shot's first round (initialize_checkwise_messages), the stored one
    // after it. `initial` is a compile-time tag, so neither round carries a
    // per-edge branch.
    const auto old_message = [&](int k, auto initial) -> T {
        if constexpr (decltype(initial)::value) {
            (void)k;
            return static_cast<T>(0);
        } else {
            return cb[k];
        }
    };
    // Pass 1: two smallest incoming magnitudes + sign parity. Each incoming
    // message is the current posterior minus this edge's last check-to-bit
    // contribution (extrinsic information).
    const auto scan_edge = [&](RowAccumulator& acc, int k, auto initial) {
        const int col = ci[k];
        const T msg = dl[col] - old_message(k, initial);
        const T abs_msg = std::fabs(msg);
        // min1 <= min2 is invariant. Reject values above min2 first so the
        // common case avoids the stronger comparison and dependent stores.
        if (abs_msg <= acc.min2) {
            if (abs_msg <= acc.min1) {
                acc.min2 = acc.min1;
                acc.min1 = abs_msg;
                acc.min1_index = k;
            } else {
                acc.min2 = abs_msg;
            }
        }
        acc.parity ^= bp::negative_sign(msg);
    };
    const auto fold_syndrome = [&](RowAccumulator& acc, int r) {
        if (syndrome[static_cast<size_t>(r)]) {
            acc.parity = !acc.parity;
        }
    };
    // Pass 2: emit each exclude-self message and fold it into the posterior in
    // place so later rows in this iteration see the update. The default-transform
    // branch is the strict fast path described in the file banner.
    // Every edge except the argmin emits min1. Split the row at the argmin so
    // the hot edge loop does not repeat that decision or the row-invariant
    // magnitude transform. The three runs retain canonical CSR order.
    const T bound = bp::message_bound<T>(pcm->check_count);
    const auto transform_magnitude = [&](T mag) {
        mag = bp::clip_minimum(mag, bound);
        if (!default_transform) {
            mag = bp::apply_offset_and_normalization<T>(
                mag, min_sum_offset, min_sum_normalization);
        }
        return mag;
    };
    const auto emit_run = [&](const RowAccumulator& acc,
                              int begin,
                              int end,
                              T magnitude,
                              auto initial) {
        for (int k = begin; k < end; ++k) {
            const int col = ci[k];
            const T old_c2b = old_message(k, initial);
            const T incoming = dl[col] - old_c2b;
            const T signed_magnitude =
                acc.parity != bp::negative_sign(incoming)
                    ? -magnitude
                    : magnitude;
            const T new_c2b = default_transform
                                  ? signed_magnitude
                                  : apply_min_sum_clamp(signed_magnitude);
            cb[k] = new_c2b;
            dl[col] += (new_c2b - old_c2b);
        }
    };

    const auto run_row = [&](int r, auto initial) {
        RowAccumulator acc = begin_row(r);
        for (int k = acc.start; k < acc.end; ++k) {
            scan_edge(acc, k, initial);
        }
        fold_syndrome(acc, r);
        const int argmin = acc.min1_index;
        if (argmin < acc.start || argmin >= acc.end) {
            // With no comparable magnitude (for example an all-NaN raw C++
            // input), min1 is emitted on every edge.
            emit_run(acc, acc.start, acc.end,
                     transform_magnitude(acc.min1), initial);
            return;
        }
        const T off_argmin = transform_magnitude(acc.min1);
        const T on_argmin = transform_magnitude(
            acc.end - acc.start <= 1
                ? bp::degree_one_min_sum_magnitude<T>()
                : acc.min2);
        emit_run(acc, acc.start, argmin, off_argmin, initial);
        emit_run(acc, argmin, argmin + 1, on_argmin, initial);
        emit_run(acc, argmin + 1, acc.end, off_argmin, initial);
    };
    // Walk rows in the configured check_order (identity by default); the
    // in-place posterior fold means a later row already sees this row's
    // update. The hard-decision scan below stays identity (order-free).
    if (zero_based_iteration == 0) {
        for (int r : serial_check_order_) {
            run_row(r, std::true_type{});
        }
    } else {
        for (int r : serial_check_order_) {
            run_row(r, std::false_type{});
        }
    }

    iterations_run = zero_based_iteration + 1;
    if (should_check_syndrome(zero_based_iteration)) {
        // Strict hard decision (v <= 0), not the tolerance-banded
        // hard_decision_from_llr used by the flooding kernels. The next BP
        // iteration consumes decoding_llrs, not decoding, so avoid this
        // full bit scan on iterations where convergence is not checked.
        if (horizontal_round_converged(syndrome)) {
            last_syndrome_satisfied = true;
            return true;
        }
    }
    return false;
}

// Edge-as-lane sibling. The ordinary round above remains
// character-for-character the scalar oracle: this sibling is selected by the
// maintained driver below and by the ensemble's member loops (every call shape
// whose members run their own rounds), exactly like the paired-row sibling is
// selected by its callers. Keeping it separate prevents
// a runtime-ISA branch from entering the maintained scalar inner loop.
template <typename T>
bool BpDecoder<T>::run_serial_horizontal_checkwise_min_sum_round_edge_simd(
    detail::SyndromeView syndrome, int zero_based_iteration) {
    if (!serial_horizontal_edge_simd_active()) {
        return serial_check_row_pairs_enabled()
                   ? run_serial_horizontal_checkwise_min_sum_round_paired(
                         syndrome, zero_based_iteration)
                   : run_serial_horizontal_checkwise_min_sum_round(
                         syndrome, zero_based_iteration);
    }
    run_serial_horizontal_checkwise_min_sum_rows_edge_simd(
        syndrome, serial_check_order_, zero_based_iteration == 0,
        check_tanh_scratch.data());
    return finish_serial_horizontal_checkwise_min_sum_round(
        syndrome, zero_based_iteration);
}

template <typename T>
bool BpDecoder<T>::finish_serial_horizontal_checkwise_min_sum_round(
    detail::SyndromeView syndrome, int zero_based_iteration) {
    iterations_run = zero_based_iteration + 1;
    if (should_check_syndrome(zero_based_iteration) &&
        horizontal_round_converged(syndrome)) {
        last_syndrome_satisfied = true;
        return true;
    }
    return false;
}

template <typename T>
void BpDecoder<T>::begin_serial_horizontal_checkwise_min_sum_shot_bits(
    int first, int last, bool round_state) {
    std::copy(channel_llrs.begin() + first, channel_llrs.begin() + last,
              decoding_llrs.begin() + first);
    if (round_state) {
        iterations_run = 0;
        last_syndrome_satisfied = false;
    }
}

template <typename T>
void BpDecoder<T>::fold_strict_hard_decision(int first, int last,
                                             std::uint8_t* parity) {
    const T* LDPC_RESTRICT llrs = decoding_llrs.data();
    uint8_t* LDPC_RESTRICT bits = decoding.data();
    for (int c = first; c < last; ++c) {
        bits[static_cast<size_t>(c)] =
            bp::negative_sign(llrs[static_cast<size_t>(c)])
                ? static_cast<uint8_t>(1)
                : static_cast<uint8_t>(0);
    }
    bp_detail::sparse_decision_rows_fold(
        pcm->csc_ptr.data(),
        pcm->csc_ind.empty() ? nullptr : pcm->csc_ind.data(), bits,
        static_cast<size_t>(first), static_cast<size_t>(last),
        static_cast<size_t>(pcm->check_count), parity);
}

template <typename T>
bool BpDecoder<T>::finish_serial_horizontal_checkwise_min_sum_round_folded(
    detail::SyndromeView syndrome, int zero_based_iteration,
    std::uint8_t* parities, int count, std::size_t stride) {
    iterations_run = zero_based_iteration + 1;
    const size_t checks = static_cast<size_t>(pcm->check_count);
    std::uint8_t* LDPC_RESTRICT whole = parities;
    for (int range = 1; range < count; ++range) {
        const std::uint8_t* LDPC_RESTRICT part =
            parities + static_cast<size_t>(range) * stride;
        for (size_t row = 0; row < checks; ++row) {
            whole[row] ^= part[row];
        }
    }
    if (checks != 0 && std::memcmp(whole, syndrome.data(), checks) != 0) {
        return false;
    }
    last_syndrome_satisfied = true;
    return true;
}

template <typename T>
void BpDecoder<T>::refresh_horizontal_edge_rows() {
    if (pcm == nullptr) return;
    if (!flooding_edge_simd_active() && !serial_horizontal_edge_simd_active()) {
        horizontal_edge_rows_.reset();
    } else if (!horizontal_edge_rows_) {
        horizontal_edge_rows_ = std::make_shared<const bp_simd::EdgeRows>(bp_simd::make_edge_rows(
            pcm->csr_ptr.data(), pcm->csr_ind.data(), pcm->check_count,
            bp_simd::horizontal_edge_vector_width_for<T>()));
    }
    size_horizontal_edge_buffers();
}

template <typename T>
void BpDecoder<T>::size_horizontal_edge_buffers() {
    if (!horizontal_edge_rows_) {
        check_to_bit_msgs.resize(static_cast<size_t>(pcm->edge_count));
        return;
    }
    check_to_bit_msgs.resize(horizontal_edge_rows_->columns.size());
    if (check_tanh_scratch.size() < static_cast<size_t>(horizontal_edge_rows_->widest)) {
        check_tanh_scratch.resize(static_cast<size_t>(horizontal_edge_rows_->widest));
    }
}

template <typename T>
bp_simd::EdgeRound<T> BpDecoder<T>::edge_round_request(detail::SyndromeView syndrome) {
    bp_simd::EdgeRound<T> round;
    round.rows = horizontal_edge_rows_.get();
    round.count = pcm->check_count;
    round.syndrome = syndrome.data();
    round.posterior = decoding_llrs.data();
    round.messages = check_to_bit_msgs.data();
    // Product-sum owns this scratch on its own schedules.
    round.scratch = check_tanh_scratch.data();
    round.default_transform = min_sum_offset == static_cast<T>(0) &&
                              min_sum_normalization == static_cast<T>(1) &&
                              min_sum_clamp == static_cast<T>(0);
    round.offset = min_sum_offset;
    round.normalization = min_sum_normalization;
    round.clamp = min_sum_clamp;
    round.message_bound = bp::message_bound<T>(pcm->check_count);
    return round;
}

// The edge round's rows. Each row of `rows` is one whole-row commit, so a span
// of pairwise column-disjoint rows (one commuting wave, or a thread's share of
// one) may run beside another such span on another thread.
template <typename T>
void BpDecoder<T>::run_serial_horizontal_checkwise_min_sum_rows_edge_simd(
    detail::SyndromeView syndrome, std::span<const int> rows,
    bool initial_round, T* posterior_scratch) {
    bp_simd::EdgeRound<T> round = edge_round_request(syndrome);
    round.order = rows.data();
    round.count = static_cast<int>(rows.size());
    round.scratch = posterior_scratch;
    round.initial_round = initial_round;
    bp_simd::horizontal_edge_round(round);
}

// ---------------------------------------------------------------------------
// Horizontal node-as-lane device: plan, shot start, round (simd/horizontal_wave.hpp)
// ---------------------------------------------------------------------------

// Build the node-lane layout and decide whether the device runs. The decode
// driver reads the saved decision (`serial_horizontal_wave_active()`) once a
// shot, so the layout, an O(edge_count) level pass and an O(edge_count) tiling,
// exists before a decode begins. Called exactly where the PCM, the check order, the schedule, the update
// rule, the checkpoint policy, the backend cap or the layer geometry can have
// changed.
//
// Two stages, in this order, and the first one is binding: the route table
// selects the node-lane family for this shape or it does not, and only where
// it has does the cost model run as a sub-rule on the real tiling.
// It can decline what the table admitted; it can never adopt what the table
// refused. This is the ensemble's own two-stage rule
// (serial_ensemble_route_policy.tpp),
// asked here for one order.
template <typename T>
void BpDecoder<T>::refresh_horizontal_wave_plan() {
    refresh_horizontal_edge_rows();
    horizontal_wave_layout_.reset();
    horizontal_wave_state_.reset();
    horizontal_wave_decision_ = bp_simd::HorizontalWaveDecision{};

    if constexpr (!std::is_same_v<T, float>) {
        // The kernels are f32 only; an f64 decoder keeps the maintained
        // edge-as-lane / paired / scalar round. The published reason is the
        // shape one because there is no precision-specific decline literal: a
        // reader of the reason should take "shape" to include the lane type.
        horizontal_wave_decision_.decline_reason =
            bp_simd::kHorizontalWaveShapeReason;
        return;
    } else {
        if (!horizontal_wave_enabled_) {
            horizontal_wave_decision_.decline_reason =
                bp_simd::kHorizontalWaveDisabledReason;
            return;
        }
        // The route is the serial-horizontal min-sum iteration only. The
        // product-sum sibling has no node-lane object at all.
        if (schedule != BpSchedule::SerialHorizontalCheckwise ||
            check_update != BpCheckUpdate::MinSum || pcm == nullptr ||
            pcm->check_count == 0 || pcm->bit_count == 0 ||
            pcm->edge_count == 0 || pcm->csr_ind.empty() ||
            serial_check_order_.size() !=
                static_cast<size_t>(pcm->check_count)) {
            horizontal_wave_decision_.decline_reason =
                bp_simd::kHorizontalWaveShapeReason;
            return;
        }
        // The kernel reports convergence at the round boundary and implements
        // no mid-iteration stop, so an opt-in
        // checkpoint policy declines here.
        if (serial_step_checkpoints) {
            horizontal_wave_decision_.decline_reason =
                bp_simd::kHorizontalWaveShapeReason;
            return;
        }
        // A free permutation has no layers to put in lanes. Its commuting
        // waves are the handful of accidentally-independent rows it happens to
        // leave, and the table's own median clause declines every one of them;
        // saying so by name here is cheaper and more legible than building a
        // tiling to be refused.
        if (!layered_) {
            horizontal_wave_decision_.decline_reason =
                bp_simd::kHorizontalWaveNotLayeredReason;
            return;
        }

        const bp_simd::HorizontalWaveRoute route = bp_simd::horizontal_wave_route(
            static_cast<size_t>(layer_count_), median_layer_size_, backend_cap_,
            backend_forced_);
        horizontal_wave_decision_.kernel = route.kernel;
        if (!route.family_selected || route.width <= 0) {
            // The selected kernel already accounts for both the process
            // cap and the decoder's request.
            const bool neon_unforced =
                route.kernel == runtime::SimdKernel::Neon_128 &&
                !(backend_forced_ &&
                  backend_cap_ == runtime::CpuSimdBackend::Neon) &&
                !runtime::simd_kernel_node_lane_adopts_unforced(route.kernel);
            horizontal_wave_decision_.decline_reason =
                neon_unforced ? bp_simd::kHorizontalWaveNeonMeasuredReason
                              : bp_simd::kHorizontalWaveFamilyReason;
            return;
        }

        // The gate is evaluated twice, by the same function,
        // on progressively more information.
        // The first evaluation knows the wave count (one O(edge_count) level
        // pass) and reports no padding, so it answers exactly "could the
        // mean-wave clause ever pass?". On an order whose waves are too small
        // the tiling and its arrays are never built at all.
        std::vector<int> row_levels;
        const int wave_count = bp_simd::horizontal_wave_count(
            *pcm, serial_check_order_.data(), row_levels);
        ensemble_simd::HorizontalNodeLaneShape screen;
        screen.total_waves = static_cast<size_t>(std::max(wave_count, 1));
        screen.total_padded_lanes = 0;
        screen.total_edges = static_cast<size_t>(pcm->edge_count);
        screen.total_units = static_cast<size_t>(pcm->check_count);
        screen.median_units = median_layer_size_;
        horizontal_wave_decision_ = bp_simd::horizontal_wave_policy(
            screen, route.width, route.kernel, true);
        if (!horizontal_wave_decision_.adopt) {
            return;
        }

        // Only admitted orders need buckets. Reuse the screen's levels so the
        // shared tiler does not repeat this order's dependence-level pass.
        axis_layering::WaveDecomposition waves;
        axis_layering::build_wave_decomposition_from_levels(
            serial_check_order_, row_levels, wave_count, waves);
        auto layout = bp_simd::build_horizontal_wave_layout(
            *pcm, std::move(waves), route.width);
        const ensemble_simd::HorizontalNodeLaneShape measured =
            bp_simd::horizontal_wave_shape(*layout, pcm->check_count,
                                           pcm->edge_count);
        horizontal_wave_decision_ = bp_simd::horizontal_wave_policy(
            measured, route.width, route.kernel, true);
        if (!horizontal_wave_decision_.adopt) {
            return;
        }
        horizontal_wave_layout_ = std::move(layout);
        horizontal_wave_state_ =
            std::make_unique<bp_simd::HorizontalWaveStateF32>();
        bp_simd::horizontal_wave_prepare_state_f32(
            *horizontal_wave_layout_, *horizontal_wave_state_);
    }
}

// The graph view the kernel reads. Assembled per call (three pointers and six
// scalars), so a channel or transform change cannot leave a
// stale view behind.
template <typename T>
bp_simd::HorizontalWaveGraphF32 BpDecoder<T>::horizontal_wave_graph() const {
    bp_simd::HorizontalWaveGraphF32 graph;
    if constexpr (std::is_same_v<T, float>) {
        graph.check_count = pcm->check_count;
        graph.bit_count = pcm->bit_count;
        graph.edge_count = pcm->edge_count;
        graph.csr_ptr = pcm->csr_ptr.data();
        graph.csr_ind = pcm->csr_ind.empty() ? nullptr : pcm->csr_ind.data();
        graph.channel_llrs = channel_llrs.data();
        graph.min_sum_offset = min_sum_offset;
        graph.min_sum_normalization = min_sum_normalization;
        graph.min_sum_clamp = min_sum_clamp;
    }
    return graph;
}

// `begin_serial_horizontal_checkwise_min_sum_shot()`'s starting state, in the
// device's own storage: the posterior from the channel prior and the per-tile
// syndrome lane masks. The c2b slab, like the maintained array, is left to
// the load-elided first round: see horizontal_wave.hpp.
template <typename T>
void BpDecoder<T>::begin_serial_horizontal_checkwise_min_sum_shot_wave(
    detail::SyndromeView syndrome) {
    if constexpr (std::is_same_v<T, float>) {
        bp_simd::horizontal_wave_begin_shot_f32(
            horizontal_wave_graph(), *horizontal_wave_layout_, syndrome.data(),
            *horizontal_wave_state_, decoding_llrs.data());
        iterations_run = 0;
        last_syndrome_satisfied = false;
    } else {
        (void)syndrome;
        LDPC_THROW("the horizontal node-lane device is f32 only");
    }
}

// One complete round, then the same round-boundary convergence checkpoint the
// maintained sibling takes: the strict `v <= 0` hard decision
// (bp::negative_sign), not the tolerance-banded rule the flooding kernels use.
template <typename T>
bool BpDecoder<T>::run_serial_horizontal_checkwise_min_sum_round_wave(
    detail::SyndromeView syndrome, int zero_based_iteration) {
    if constexpr (std::is_same_v<T, float>) {
        bp_simd::horizontal_wave_round_f32(
            horizontal_wave_graph(), *horizontal_wave_layout_,
            *horizontal_wave_state_, decoding_llrs.data(),
            horizontal_wave_decision_.kernel ==
                runtime::SimdKernel::Avx2_256);
        iterations_run = zero_based_iteration + 1;
        if (should_check_syndrome(zero_based_iteration) &&
            horizontal_round_converged(syndrome)) {
            last_syndrome_satisfied = true;
            return true;
        }
        return false;
    } else {
        (void)syndrome;
        (void)zero_based_iteration;
        LDPC_THROW("the horizontal node-lane device is f32 only");
    }
}

// The one sanctioned read of the check-to-bit messages. On a decoder whose
// node-lane device adopted, the CSR-edge-major array is not what the iteration
// wrote (the device owns a slot-major slab), so this materialises that slab
// into the cache and returns the cache. With ordered edges it puts each row
// back in CSR order in the same cache. Every other route returns
// check_to_bit_msgs directly.
//
// It is const and fills a mutable cache because the materialisation is a pure
// function of what the last round wrote: asking twice without decoding in
// between returns the same bytes, and a caller that does not ask pays nothing.
template <typename T>
const std::vector<T>& BpDecoder<T>::check_to_bit_messages() const {
    if (!serial_horizontal_wave_active()) {
        if (horizontal_edge_rows_) {
            // Give each message the place of its column in the CSR row.
            const T* const messages = check_to_bit_msgs.data();
            const int* const columns = horizontal_edge_rows_->columns.data();
            std::vector<T> by_column(static_cast<size_t>(pcm->bit_count));
            horizontal_wave_edge_major_.resize(static_cast<size_t>(pcm->edge_count));
            for (int row = 0; row < pcm->check_count; ++row) {
                const bp_simd::EdgeRow& edges = horizontal_edge_rows_->rows[static_cast<size_t>(row)];
                for (size_t k = edges.first; k < edges.first + static_cast<size_t>(edges.fours); ++k) {
                    by_column[static_cast<size_t>(columns[k])] = messages[k];
                }
                for (int k = pcm->csr_ptr[static_cast<size_t>(row)]; k < pcm->csr_ptr[static_cast<size_t>(row) + 1];
                     ++k) {
                    horizontal_wave_edge_major_[static_cast<size_t>(k)] =
                        by_column[static_cast<size_t>(pcm->csr_ind[static_cast<size_t>(k)])];
                }
            }
            return horizontal_wave_edge_major_;
        }
        return check_to_bit_msgs;
    }
    export_serial_horizontal_wave_messages(horizontal_wave_edge_major_);
    return horizontal_wave_edge_major_;
}

// The copying form, for a caller that wants its own buffer. Nothing in the
// schedule reads it (see horizontal_wave.hpp's ownership note).
template <typename T>
void BpDecoder<T>::export_serial_horizontal_wave_messages(
    std::vector<T>& out) const {
    out.assign(static_cast<size_t>(pcm->edge_count), static_cast<T>(0));
    if constexpr (std::is_same_v<T, float>) {
        if (horizontal_wave_layout_ && horizontal_wave_state_) {
            bp_simd::horizontal_wave_export_messages_f32(
                horizontal_wave_graph(), *horizontal_wave_layout_,
                *horizontal_wave_state_, out.data());
        }
    }
}

template <typename T>
template <bool kHistory>
std::vector<uint8_t>& BpDecoder<T>::decode_serial_horizontal_checkwise_min_sum(
    detail::SyndromeView syndrome) {
    if constexpr (kHistory) {
        reset_round_history();
    }
    const auto prepared = prepare_syndrome(syndrome);
    syndrome = prepared.view;
    if (!prepared.nonzero && allows_zero_syndrome_shortcut()) {
        publish_zero_syndrome_state();
        return decoding;
    }

    // Device dispatch, hoisted out of the round for the reason the checkpoint
    // dispatch is: the decision is configuration, so this is one predicted
    // branch per shot and the maintained rounds keep their exact bodies.
    if constexpr (std::is_same_v<T, float>) {
        if (serial_horizontal_wave_active()) {
            begin_serial_horizontal_checkwise_min_sum_shot_wave(syndrome);
            for (int iter = 0; iter < max_iterations; ++iter) {
                if (run_serial_horizontal_checkwise_min_sum_round_wave(
                        syndrome, iter)) {
                    return decoding;
                }
                if constexpr (kHistory) {
                    fold_round_history(decoding_llrs.data());
                }
            }
            publish_strict_hard_decision();
            last_syndrome_satisfied = false;
            return decoding;
        }
    }

    begin_serial_horizontal_checkwise_min_sum_shot();
    // Checkpoint and row-pair dispatch, hoisted out of the round; see the
    // vertical twin. EveryLayer takes the checkpointed iteration, which has no
    // fused form and needs none: its checkpoint is defined per wave of rows,
    // so a fused pair would have to publish a state that the unfused iteration
    // never occupies.
    if (serial_step_checkpoints && check_syndrome) [[unlikely]] {
        for (int iter = 0; iter < max_iterations; ++iter) {
            if (run_serial_horizontal_checkwise_min_sum_round_checkpointed(
                    syndrome, iter)) {
                return decoding;
            }
            if constexpr (kHistory) {
                fold_round_history(decoding_llrs.data());
            }
        }
    } else if (serial_horizontal_edge_simd_active()) {
        // Normal one-path BP, BP+LSD and BP+OSD enter through this maintained
        // driver (as does the ensemble's M=1 direct bypass). Prefer the same
        // edge-as-lane sibling the ensemble's member loops run when
        // at least one row is licensed and the object of this message type
        // (f32 or f64) is runnable; it falls through internally to the
        // paired or scalar round if not. This is an
        // output-neutral execution choice.
        for (int iter = 0; iter < max_iterations; ++iter) {
            if (run_serial_horizontal_checkwise_min_sum_round_edge_simd(
                    syndrome, iter)) {
                return decoding;
            }
            if constexpr (kHistory) {
                fold_round_history(decoding_llrs.data());
            }
        }
    } else if (serial_check_row_pairs_enabled()) {
        for (int iter = 0; iter < max_iterations; ++iter) {
            if (run_serial_horizontal_checkwise_min_sum_round_paired(
                    syndrome, iter)) {
                return decoding;
            }
            if constexpr (kHistory) {
                fold_round_history(decoding_llrs.data());
            }
        }
    } else {
        for (int iter = 0; iter < max_iterations; ++iter) {
            if (run_serial_horizontal_checkwise_min_sum_round(
                    syndrome, iter)) {
                return decoding;
            }
            if constexpr (kHistory) {
                fold_round_history(decoding_llrs.data());
            }
        }
    }
    if (!should_check_syndrome(max_iterations - 1) ||
        horizontal_round_defers_hard_row()) {
        publish_strict_hard_decision();
    }
    last_syndrome_satisfied = false;
    return decoding;
}

// Serial-horizontal product-sum: the iteration of the min-sum driver with
// update_product_sum_row() (single_scan_flooding.tpp) and the strict sign v <= 0.
// Each row takes its old messages back out of the posterior and folds the change
// of every message into it.
template <typename T>
template <bool kHistory>
std::vector<uint8_t>& BpDecoder<T>::decode_serial_horizontal_checkwise_product_sum(
    detail::SyndromeView syndrome) {
    if constexpr (kHistory) {
        reset_round_history();
    }
    const auto prepared = prepare_syndrome(syndrome);
    syndrome = prepared.view;
    if (!prepared.nonzero && allows_zero_syndrome_shortcut()) {
        publish_zero_syndrome_state();
        return decoding;
    }

    initialize_checkwise_messages();
    T* const posterior = decoding_llrs.data();
    bool decoding_published_current = false;

    for (int iter = 0; iter < max_iterations; ++iter) {
        decoding_published_current = false;
        // The first round reads every old message as +0 without loading it
        // (initialize_checkwise_messages).
        const bool initial = iter == 0;
        // Walk rows in the configured check_order (identity by default); the
        // in-place posterior fold means a later row already sees this row's
        // update. The hard-decision scan below stays identity (order-free).
        for (int r : serial_check_order_) {
            const int start = pcm->csr_ptr[static_cast<size_t>(r)];
            const int row_len = row_degree[static_cast<size_t>(r)];
            T* const row = check_tanh_scratch.data();
            for (int i = 0; i < row_len; ++i) {
                const size_t k = static_cast<size_t>(start + i);
                row[i] = posterior[pcm->csr_ind[k]] -
                         (initial ? static_cast<T>(0) : check_to_bit_msgs[k]);
            }
            update_product_sum_row<bp::negative_sign<T>>(
                row_len, syndrome[static_cast<size_t>(r)] != 0);
            for (int i = 0; i < row_len; ++i) {
                const size_t k = static_cast<size_t>(start + i);
                const T old_c2b = initial ? static_cast<T>(0) : check_to_bit_msgs[k];
                check_to_bit_msgs[k] = row[i];
                posterior[pcm->csr_ind[k]] += row[i] - old_c2b;
            }
        }

        iterations_run = iter + 1;
        if (should_check_syndrome(iter)) {
            // Strict hard decision (v <= 0) using the serial schedule policy.
            // The next BP iteration consumes decoding_llrs, not decoding, so
            // avoid this full bit scan on unchecked iterations.
            publish_strict_hard_decision();
            decoding_published_current = true;
            if (syndrome_satisfied(syndrome)) {
                last_syndrome_satisfied = true;
                return decoding;
            }
        }
        if constexpr (kHistory) {
            fold_round_history(decoding_llrs.data());
        }
    }

    if (!decoding_published_current) {
        publish_strict_hard_decision();
    }
    last_syndrome_satisfied = false;
    return decoding;
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_HORIZONTAL_CHECKWISE_TPP
