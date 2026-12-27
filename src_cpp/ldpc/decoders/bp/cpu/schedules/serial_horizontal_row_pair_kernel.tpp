// serial_horizontal_row_pair_kernel.tpp
//
// The fused form of the serial-horizontal min-sum iteration: each pair of
// adjacent rows that share no bit runs as one interleaved step.
// ../bp_row_pair_plan.hpp decides at construction which steps fuse and whether
// the plan is used at all, and says why the bytes stay the same.
//
// It is a separate function on purpose. A fused body inside the default round
// would slow that round on every matrix that declines the plan, since the cold
// code shares the hot function's registers and uop cache. The callers therefore
// dispatch, and a declined plan pays one hoisted branch. The price is a second
// copy of the arithmetic of an edge, as in serial_step_checkpoint_kernels.tpp;
// tests/bp/test_serial_row_pair_kernel.py holds the copies together.

#ifndef LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_HORIZONTAL_ROW_PAIR_KERNEL_TPP
#define LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_HORIZONTAL_ROW_PAIR_KERNEL_TPP

namespace ldpc {

// Fused twin of run_serial_horizontal_checkwise_min_sum_round(). Reached only
// when serial_check_pair_plan_ is non-empty, which is also the only state in
// which it is correct: with no plan there is nothing to walk.
template <typename T>
bool BpDecoder<T>::run_serial_horizontal_checkwise_min_sum_round_paired(
    detail::SyndromeView syndrome,
    int zero_based_iteration) {
    // The setup preserves the default round's per-edge arithmetic.
    const bool default_transform = (min_sum_offset == static_cast<T>(0) &&
                                    min_sum_normalization == static_cast<T>(1) &&
                                    min_sum_clamp == static_cast<T>(0));

    T* LDPC_RESTRICT dl = decoding_llrs.data();
    T* LDPC_RESTRICT cb = check_to_bit_msgs.data();
    const int* LDPC_RESTRICT ci = pcm->csr_ind.data();

    // One row's live exclude-self state. Two of these are alive at once on a
    // fused step.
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
    // The default round's message read: +0 without a load in the shot's
    // first round, the stored message after it.
    const auto old_message = [&](int k, auto initial) -> T {
        if constexpr (decltype(initial)::value) {
            (void)k;
            return static_cast<T>(0);
        } else {
            return cb[k];
        }
    };
    const auto scan_edge = [&](RowAccumulator& acc, int k, auto initial) {
        const int col = ci[k];
        const T msg = dl[col] - old_message(k, initial);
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
    const auto emit_edge = [&](const RowAccumulator& acc, int k,
                               auto initial) {
        const int col = ci[k];
        const T old_c2b = old_message(k, initial);
        T mag = (k == acc.min1_index) ? acc.min2 : acc.min1;
        if (acc.end - acc.start <= 1 && k == acc.min1_index) {
            mag = bp::degree_one_min_sum_magnitude<T>();
        }
        if (!default_transform) {
            mag = bp::apply_offset_and_normalization<T>(
                mag, min_sum_offset, min_sum_normalization);
        }
        const T incoming = dl[col] - old_c2b;
        if (acc.parity != bp::negative_sign(incoming)) {
            mag = -mag;
        }
        const T new_c2b = default_transform ? mag : apply_min_sum_clamp(mag);
        cb[k] = new_c2b;
        dl[col] += (new_c2b - old_c2b);
    };

    const auto run_row = [&](int r, auto initial) {
        RowAccumulator acc = begin_row(r);
        for (int k = acc.start; k < acc.end; ++k) {
            scan_edge(acc, k, initial);
        }
        fold_syndrome(acc, r);
        clip_minima(acc);
        for (int k = acc.start; k < acc.end; ++k) {
            emit_edge(acc, k, initial);
        }
    };
    // The two rows of a plan step are adjacent in check_order() and share no
    // bit, so neither one's reads can observe the other's in-place posterior
    // fold and each row's own edge order is untouched. The interleave exists
    // only to give the machine two independent min1/min2/parity dependency
    // chains.
    const auto run_row_pair = [&](int first, int second, auto initial) {
        RowAccumulator left = begin_row(first);
        RowAccumulator right = begin_row(second);
        const int left_degree = left.end - left.start;
        const int right_degree = right.end - right.start;
        // Interleave the common prefix with no per-step predicate, then drain
        // the shorter row's remainder: testing `step < degree` inside the
        // innermost loop puts a branch on the very dependency path the
        // interleave exists to fill.
        const int common =
            left_degree < right_degree ? left_degree : right_degree;
        for (int step = 0; step < common; ++step) {
            scan_edge(left, left.start + step, initial);
            scan_edge(right, right.start + step, initial);
        }
        for (int step = common; step < left_degree; ++step) {
            scan_edge(left, left.start + step, initial);
        }
        for (int step = common; step < right_degree; ++step) {
            scan_edge(right, right.start + step, initial);
        }
        fold_syndrome(left, first);
        fold_syndrome(right, second);
        clip_minima(left);
        clip_minima(right);
        for (int step = 0; step < common; ++step) {
            emit_edge(left, left.start + step, initial);
            emit_edge(right, right.start + step, initial);
        }
        for (int step = common; step < left_degree; ++step) {
            emit_edge(left, left.start + step, initial);
        }
        for (int step = common; step < right_degree; ++step) {
            emit_edge(right, right.start + step, initial);
        }
    };

    // Walk the plan's steps. Concatenating them reproduces check_order()
    // exactly. The iteration retains the default order, fusing only the
    // marked adjacent pairs.
    const int* LDPC_RESTRICT plan = serial_check_pair_plan_.data();
    const size_t plan_size = serial_check_pair_plan_.size();
    const auto iteration = [&](auto initial) {
        for (size_t slot = 0; slot < plan_size; slot += 2) {
            const int second = plan[slot + 1];
            if (second == bp::kSerialRowPairNone) {
                run_row(plan[slot], initial);
            } else {
                run_row_pair(plan[slot], second, initial);
            }
        }
    };
    if (zero_based_iteration == 0) {
        iteration(std::true_type{});
    } else {
        iteration(std::false_type{});
    }

    iterations_run = zero_based_iteration + 1;
    if (should_check_syndrome(zero_based_iteration) &&
        horizontal_round_converged(syndrome)) {
        last_syndrome_satisfied = true;
        return true;
    }
    return false;
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_HORIZONTAL_ROW_PAIR_KERNEL_TPP
