// serial_step_checkpoint_kernels.tpp
//
// The iterations of the EveryLayer policy, which test convergence inside an
// iteration, after each dependency wave. There is one for each axis. Both
// use the tracker of support/serial_step_checkpoint.tpp and walk the order
// sorted by waves. On the horizontal axis a wave's rows run through the edge
// object (../simd/horizontal_edge.hpp) where the decoder may enter it.
//
// bp_decoder.hpp must include this file last, and every branch to it is marked
// `[[unlikely]]`. These kernels never run in a default configuration, but a
// function placed in the middle of a hot translation unit moves every hot loop
// after it.

#ifndef LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_STEP_CHECKPOINT_KERNELS_TPP
#define LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_STEP_CHECKPOINT_KERNELS_TPP

namespace ldpc {

// The EveryLayer variant of the serial-vertical bitwise round.
//
// The columns run in the order sorted by waves, in the two sweeps of the
// default round, and the tracker is tested after each complete wave. A column's
// step ends with its posterior and its messages published, so the test sees a
// consistent state. Where it finds the syndrome satisfied, the iteration ends
// and the remaining columns keep the posterior of the iteration before.
template <typename T>
bool BpDecoder<T>::serial_vertical_bitwise_min_sum_checkpointed_round(
    detail::SyndromeView syndrome,
    int zero_based_iteration) {
    last_stop_was_mid_iteration = false;
    if (zero_based_iteration == 0) {
        // Seeds decoding_llrs from the channel priors: a column writes its
        // posterior only as the iteration reaches it, and the test reads every
        // column.
        begin_serial_step_checkpoints(syndrome);
    }
    struct Tracker {
        BpDecoder* decoder;
        const int* wave_end;
        int stop;
    } tracker{this, serial_layer_ends_.data(), 0};
    const bool satisfied = run_vertical_sweeps(
        syndrome,
        {[](void* context, int step, int column) {
             Tracker& t = *static_cast<Tracker*>(context);
             t.decoder->serial_step_publish_bit(column);
             if (step + 1 != *t.wave_end) {
                 return false;
             }
             ++t.wave_end;
             t.stop = step + 1;
             return t.decoder->serial_step_satisfied();
         },
         &tracker});
    iterations_run = zero_based_iteration + 1;
    if (satisfied) {
        last_syndrome_satisfied = true;
        // A stop on the last column is the round boundary's own.
        last_stop_was_mid_iteration = tracker.stop < pcm->bit_count;
    }
    // `decoding` is the strict sign of `decoding_llrs` for every bit, and the
    // last wave's test is the round boundary's.
    return satisfied;
}

// The EveryLayer variant of the serial-horizontal checkwise round.
//
// The per-edge arithmetic follows the default round, with a checkpoint after
// each complete wave. Every row runs completely: pass 1's scan, the syndrome
// fold, and pass 2's emit-and-fold.
template <typename T>
bool BpDecoder<T>::run_serial_horizontal_checkwise_min_sum_round_checkpointed(
    detail::SyndromeView syndrome,
    int zero_based_iteration) {
    last_stop_was_mid_iteration = false;
    if (zero_based_iteration == 0) {
        begin_serial_step_checkpoints(syndrome);
    }
    // Where the decoder may enter the edge object, the rows run there, one at a
    // time; otherwise the row loop below walks the wave-sorted
    // order. Both test at wave ends only.
    if (serial_horizontal_edge_simd_active()) {
        return run_serial_horizontal_checkwise_min_sum_round_checkpointed_edge(
            syndrome, zero_based_iteration);
    }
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

    // Keep the default round's per-edge arithmetic.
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
    // Pass 1: two smallest incoming magnitudes + sign parity. Each incoming
    // message is the current posterior minus this edge's last check-to-bit
    // contribution (extrinsic information).
    // The first round's old messages are +0 and their slots unwritten yet.
    const bool initial = zero_based_iteration == 0;
    const auto scan_edge = [&](RowAccumulator& acc, int k) {
        const int col = ci[k];
        const T msg = dl[col] - (initial ? static_cast<T>(0) : cb[k]);
        const T abs_msg = std::fabs(msg);
        if (abs_msg <= acc.min1) {
            acc.min2 = acc.min1;
            acc.min1 = abs_msg;
            acc.min1_index = k;
        } else if (abs_msg <= acc.min2) {
            acc.min2 = abs_msg;
        }
        acc.parity ^= bp::negative_sign(msg);
    };
    const auto fold_syndrome = [&](RowAccumulator& acc, int r) {
        if (syndrome[static_cast<size_t>(r)]) {
            acc.parity = !acc.parity;
        }
    };
    // The row's minima clip at the message bound (bp_numerics.hpp).
    const T bound = bp::message_bound<T>(pcm->check_count);
    const auto clip_minima = [&](RowAccumulator& acc) {
        acc.min1 = bp::clip_minimum(acc.min1, bound);
        acc.min2 = bp::clip_minimum(acc.min2, bound);
    };
    // Pass 2: emit each exclude-self message and fold it into the posterior in
    // place so later rows in this iteration see the update. The default-transform
    // branch is the strict fast path of serial_horizontal_checkwise.tpp's banner.
    const auto emit_edge = [&](const RowAccumulator& acc, int k) {
        const int col = ci[k];
        const T old_c2b = initial ? static_cast<T>(0) : cb[k];
        T mag = (k == acc.min1_index) ? acc.min2 : acc.min1;
        if (acc.end - acc.start <= 1 && k == acc.min1_index) {
            mag = bp::degree_one_min_sum_magnitude<T>();
        }
        if (!default_transform) {
            mag = bp::apply_offset_and_normalization<T>(
                mag, min_sum_offset, min_sum_normalization);
        }
        // Exclude-self sign: row parity with this edge's own sign (from its
        // current extrinsic message) removed.
        const T incoming = dl[col] - old_c2b;
        if (acc.parity != bp::negative_sign(incoming)) {
            mag = -mag;
        }
        const T new_c2b = default_transform ? mag : apply_min_sum_clamp(mag);
        cb[k] = new_c2b;
        dl[col] += (new_c2b - old_c2b);
    };

    // Applies one row and patches the tracker with the columns it moved.
    const auto run_row = [&](int r) {
        RowAccumulator acc = begin_row(r);
        for (int k = acc.start; k < acc.end; ++k) {
            scan_edge(acc, k);
        }
        fold_syndrome(acc, r);
        clip_minima(acc);
        for (int k = acc.start; k < acc.end; ++k) {
            emit_edge(acc, k);
        }
        // A CSR row lists each column at most once, so this visits every
        // posterior entry the row moved exactly once.
        for (int k = acc.start; k < acc.end; ++k) {
            serial_step_publish_bit(ci[k]);
        }
    };
    // Walk rows in the wave-sorted form of the configured check_order; the
    // in-place posterior fold
    // means a later row already sees this row's update. Position-indexed so the report can distinguish a genuine mid-iteration stop
    // from one on the final row, which observes exactly the state the
    // round-boundary policy would have tested.
    const std::vector<int>& order = serial_layer_order_;
    const int* wave_end = serial_layer_ends_.data();
    const size_t unit_count = order.size();
    for (size_t position = 0; position < unit_count; ++position) {
        run_row(order[position]);
        if (position + 1 != static_cast<size_t>(*wave_end)) {
            continue;
        }
        ++wave_end;
        if (serial_step_satisfied()) {
            iterations_run = zero_based_iteration + 1;
            last_syndrome_satisfied = true;
            last_stop_was_mid_iteration = (position + 1 < unit_count);
            if (zero_based_iteration == 0) {
                serial_step_clear_unvisited(order, position + 1);
            }
            return true;
        }
    }

    iterations_run = zero_based_iteration + 1;
    // The final row's checkpoint already observed the round-boundary state and
    // reported "not satisfied"; `decoding` is the strict sign of
    // `decoding_llrs` for every bit, so there is nothing left to publish.
    return false;
}

// The checkpointed round on the edge object. The rows of one wave share no
// column. Each reports the columns whose strict sign it moved, and these are
// patched into the tracker before the test at the wave's end.
template <typename T>
bool BpDecoder<T>::run_serial_horizontal_checkwise_min_sum_round_checkpointed_edge(
    detail::SyndromeView syndrome, int zero_based_iteration) {
    const std::vector<int>& order = serial_layer_order_;
    const int units = static_cast<int>(order.size());
    const int* wave_end = serial_layer_ends_.data();
    const bool initial = zero_based_iteration == 0;
    const bp_simd::EdgeRows& rows = *horizontal_edge_rows_;
    std::uint8_t* const moves = check_sign_scratch.data();
    bp_simd::EdgeRound<T> round = edge_round_request(syndrome);
    round.count = 1;
    round.initial_round = initial;
    round.sign_moves = moves;
    for (int begin = 0; begin < units;) {
        const int end = *wave_end++;
        for (int position = begin; position < end; ++position) {
            round.order = &order[static_cast<size_t>(position)];
            bp_simd::horizontal_edge_round(round);
            const bp_simd::EdgeRow& row = rows.rows[static_cast<size_t>(*round.order)];
            const int* columns = rows.columns.data() + row.first;
            for (int edge = 0, block = 0; edge < row.fours; edge += rows.lanes, ++block) {
                for (unsigned moved = moves[block]; moved != 0; moved &= moved - 1U) {
                    serial_step_flip_bit(columns[edge + std::countr_zero(moved)]);
                }
            }
        }
        if (serial_step_satisfied()) {
            iterations_run = zero_based_iteration + 1;
            last_syndrome_satisfied = true;
            last_stop_was_mid_iteration = end < units;
            if (initial) {
                serial_step_clear_unvisited(order, static_cast<size_t>(end));
            }
            return true;
        }
        begin = end;
    }
    iterations_run = zero_based_iteration + 1;
    return false;
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_STEP_CHECKPOINT_KERNELS_TPP
