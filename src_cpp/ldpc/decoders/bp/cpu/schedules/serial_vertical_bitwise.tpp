// serial_vertical_bitwise.tpp
//
// The kernels of the serial-vertical schedule, also called bitwise. It visits
// the bits one at a time and publishes each bit's messages before it moves on,
// so that a later bit of the same iteration already sees them. It needs the
// complete CSC view.
//
// - Min-sum runs the two sweeps of ../simd/vertical_sweeps.hpp. During a decode
//   bit_to_check_msgs holds one slot an edge in the order of the visit.
// - Product-sum keeps the running sum of phi(|b2c|) and the parity of the signs
//   of each row (Gallager's additive form), O(1) an edge. A bit takes two scans
//   over its edges, the second to add the messages of the edges that follow.
// - Hard decisions use the strict v <= 0 rule (bp::negative_sign). The flooding
//   kernels use a tolerance band instead.

#ifndef LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_VERTICAL_BITWISE_TPP
#define LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_VERTICAL_BITWISE_TPP

#include "../simd/vertical_sweeps.hpp"

namespace ldpc {

// Build the serial-vertical product-sum row accumulators from the initial
// bit-to-check messages, also remembering each edge's current phi/sign
// contribution so the hot path can remove old contributions without
// recomputing phi(old_b2c).
template <typename T>
void BpDecoder<T>::rebuild_vertical_product_sum_cache() {
    // These caches belong only to vertical product-sum. Do not allocate them
    // in an H or min-sum owner, or while constructing/synchronising a clone.
    // Complete all sizing before rebuilding any accumulator, so a retry after
    // allocation refusal always starts with a full cache rebuild.
    const size_t checks = static_cast<size_t>(pcm->check_count);
    const size_t edges = static_cast<size_t>(pcm->edge_count);
    if (vertical_product_phi_sums.size() != checks) {
        vertical_product_phi_sums.resize(checks);
    }
    if (vertical_product_sign_parity.size() != checks) {
        vertical_product_sign_parity.resize(checks);
    }
    if (vertical_product_edge_phi.size() != edges) {
        vertical_product_edge_phi.resize(edges);
    }
    if (vertical_product_edge_sign.size() != edges) {
        vertical_product_edge_sign.resize(edges);
    }
    // No pre-fill: the loop below assigns every row and edge element before
    // anything reads it.
    for (int r = 0; r < pcm->check_count; ++r) {
        T phi_sum = static_cast<T>(0);
        bool sign_parity = false;
        const int start = pcm->csr_ptr[static_cast<size_t>(r)];
        const int end = pcm->csr_ptr[static_cast<size_t>(r + 1)];
        for (int k = start; k < end; ++k) {
            const T msg = bit_to_check_msgs[static_cast<size_t>(k)];
            const T phi = product_sum_phi(std::fabs(msg));
            const uint8_t sign = static_cast<uint8_t>(bp::negative_sign(msg));
            phi_sum += phi;
            sign_parity ^= (sign != 0);
            vertical_product_edge_phi[static_cast<size_t>(k)] = phi;
            vertical_product_edge_sign[static_cast<size_t>(k)] = sign;
        }
        vertical_product_phi_sums[static_cast<size_t>(r)] = phi_sum;
        vertical_product_sign_parity[static_cast<size_t>(r)] =
            static_cast<uint8_t>(sign_parity);
    }
}

// ---------------------------------------------------------------------------
// Min-sum shot/round helpers and top-level decode driver
// ---------------------------------------------------------------------------

// The slots of a custom bit order. The natural order reads the matrix's own CSC.
template <typename T>
void BpDecoder<T>::refresh_column_visit() {
    column_visit_ = nullptr;
    if (schedule == BpSchedule::SerialVerticalBitwise && !serial_bit_order_identity_) {
        column_visit_ = std::make_shared<const bpsimd::ColumnVisitPlan>(
            serial_bit_order_, pcm->csc_ptr.data(), pcm->csc_ind.data());
    }
}

template <typename T>
bpsimd::ColumnVisit BpDecoder<T>::column_visit() const {
    const auto& plan = serial_step_checkpoints && check_syndrome ? column_layer_visit_ : column_visit_;
    if (plan != nullptr) {
        return plan->view(pcm->check_count);
    }
    return {nullptr, pcm->csc_ptr.data(), pcm->csc_ind.data(), pcm->bit_count, pcm->check_count};
}

template <typename T>
void BpDecoder<T>::begin_serial_vertical_bitwise_min_sum_shot() {
    // Sized here, so a decoder that never runs this schedule allocates neither.
    vertical_running_.resize(static_cast<size_t>(pcm->check_count));
    vertical_partial_scratch.resize(2 * static_cast<size_t>(max_col_degree));
    bpsimd::vertical_seed(column_visit(), channel_llrs.data(), bit_to_check_msgs.data());
    iterations_run = 0;
    last_syndrome_satisfied = false;
}

template <typename T>
bool BpDecoder<T>::run_vertical_sweeps(detail::SyndromeView syndrome, bpsimd::ColumnHook hook) {
    const bpsimd::VerticalState<T, bpsimd::OneLane<T>> state{
        column_visit(),
        pcm->csr_ptr.data(),
        channel_llrs.data(),
        syndrome.data(),
        bit_to_check_msgs.data(),
        decoding_llrs.data(),
        vertical_running_.data(),
        vertical_partial_scratch.data(),
        vertical_partial_scratch.data() + max_col_degree};
    const bpsimd::VerticalRule<T> rule(bp::message_bound<T>(pcm->check_count),
                                       bp::degree_one_min_sum_magnitude<T>(), min_sum_offset,
                                       min_sum_clamp, 0, static_cast<double>(min_sum_normalization));
    return bpsimd::vertical_iteration(state, rule, false, hook);
}

template <typename T>
bool BpDecoder<T>::run_serial_vertical_bitwise_min_sum_round(
    detail::SyndromeView syndrome,
    int zero_based_iteration) {
    run_vertical_sweeps(syndrome);
    iterations_run = zero_based_iteration + 1;
    if (should_check_syndrome(zero_based_iteration)) {
        // The strict rule (v <= 0); the next iteration reads neither
        // decoding_llrs nor decoding.
        publish_strict_hard_decision();
        if (syndrome_satisfied(syndrome)) {
            last_syndrome_satisfied = true;
            return true;
        }
    }
    return false;
}

template <typename T>
template <bool kHistory>
std::vector<uint8_t>& BpDecoder<T>::decode_serial_vertical_bitwise_min_sum(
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

    begin_serial_vertical_bitwise_min_sum_shot();
    // Checkpoint dispatch, hoisted out of the round.
    // The policy cannot change between rounds of one shot, so this costs one
    // predicted branch per shot and leaves the default loop untouched.
    if (serial_step_checkpoints && check_syndrome) [[unlikely]] {
        for (int iter = 0; iter < max_iterations; ++iter) {
            if (serial_vertical_bitwise_min_sum_checkpointed_round(
                    syndrome, iter)) {
                return decoding;
            }
            if constexpr (kHistory) {
                fold_round_history(decoding_llrs.data());
            }
        }
    } else {
        for (int iter = 0; iter < max_iterations; ++iter) {
            if (run_serial_vertical_bitwise_min_sum_round(syndrome, iter)) {
                return decoding;
            }
            if constexpr (kHistory) {
                fold_round_history(decoding_llrs.data());
            }
        }
    }
    if (!should_check_syndrome(max_iterations - 1)) {
        publish_strict_hard_decision();
    }
    last_syndrome_satisfied = false;
    return decoding;
}

template <typename T>
template <bool kHistory>
std::vector<uint8_t>& BpDecoder<T>::decode_serial_vertical_bitwise_product_sum(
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

    // Every bit tells its checks exactly its channel prior. The check-to-bit
    // messages are left as they are: a column emits each of its edges before
    // its backward scan reads them.
    for (size_t edge = 0; edge < bit_to_check_msgs.size(); ++edge) {
        bit_to_check_msgs[edge] = channel_llrs[static_cast<size_t>(pcm->csr_ind[edge])];
    }
    std::copy(channel_llrs.begin(), channel_llrs.end(), decoding_llrs.begin());
    rebuild_vertical_product_sum_cache();
    bool decoding_published_current = false;

    for (int iter = 0; iter < max_iterations; ++iter) {
        decoding_published_current = false;
        for (int c : serial_bit_order_) {
            const int start = pcm->csc_ptr[static_cast<size_t>(c)];
            const int end = pcm->csc_ptr[static_cast<size_t>(c + 1)];
            T posterior = channel_llrs[static_cast<size_t>(c)];
            for (int idx = start; idx < end; ++idx) {
                const int r = pcm->csc_ind[static_cast<size_t>(idx)];
                const int e = pcm->csc_edge[static_cast<size_t>(idx)];
                const size_t row = static_cast<size_t>(r);
                const size_t edge = static_cast<size_t>(e);

                const T old_phi = vertical_product_edge_phi[edge];
                const bool old_sign = vertical_product_edge_sign[edge] != 0;

                T phi_without_self = vertical_product_phi_sums[row] - old_phi;
                if (phi_without_self < static_cast<T>(0)) {
                    phi_without_self = static_cast<T>(0);
                }
                const bool sign_without_self =
                    (vertical_product_sign_parity[row] != 0) != old_sign;
                const bool negative =
                    sign_without_self != (syndrome[static_cast<size_t>(r)] != 0U);
                const T mag = product_sum_phi_inverse(phi_without_self);
                const T new_c2b = finish_product_sum_llr_message(mag, negative);

                const T partial_b2c = posterior;
                const T partial_phi = product_sum_phi(std::fabs(partial_b2c));
                const uint8_t partial_sign = static_cast<uint8_t>(bp::negative_sign(partial_b2c));
                vertical_product_phi_sums[row] = phi_without_self + partial_phi;
                vertical_product_sign_parity[row] =
                    static_cast<uint8_t>(sign_without_self != (partial_sign != 0));
                vertical_product_edge_phi[edge] = partial_phi;
                vertical_product_edge_sign[edge] = partial_sign;
                bit_to_check_msgs[edge] = partial_b2c;
                check_to_bit_msgs[edge] = new_c2b;
                posterior += new_c2b;
            }
            decoding_llrs[static_cast<size_t>(c)] = posterior;
            T suffix = static_cast<T>(0);
            for (int idx = end - 1; idx >= start; --idx) {
                const int r = pcm->csc_ind[static_cast<size_t>(idx)];
                const int e = pcm->csc_edge[static_cast<size_t>(idx)];
                const size_t row = static_cast<size_t>(r);
                const size_t edge = static_cast<size_t>(e);

                const T partial_phi = vertical_product_edge_phi[edge];
                const bool partial_sign = vertical_product_edge_sign[edge] != 0;
                T phi_without_self = vertical_product_phi_sums[row] - partial_phi;
                if (phi_without_self < static_cast<T>(0)) {
                    phi_without_self = static_cast<T>(0);
                }
                const bool sign_without_self =
                    (vertical_product_sign_parity[row] != 0) != partial_sign;
                const T final_b2c = bit_to_check_msgs[edge] + suffix;
                const T final_phi = product_sum_phi(std::fabs(final_b2c));
                const uint8_t final_sign = static_cast<uint8_t>(bp::negative_sign(final_b2c));
                vertical_product_phi_sums[row] = phi_without_self + final_phi;
                vertical_product_sign_parity[row] =
                    static_cast<uint8_t>(sign_without_self != (final_sign != 0));
                vertical_product_edge_phi[edge] = final_phi;
                vertical_product_edge_sign[edge] = final_sign;
                bit_to_check_msgs[edge] = final_b2c;
                suffix += check_to_bit_msgs[edge];
            }
        }

        iterations_run = iter + 1;
        if (should_check_syndrome(iter)) {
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

#endif  // LDPC_DECODERS_BP_CPU_SCHEDULES_SERIAL_VERTICAL_BITWISE_TPP
