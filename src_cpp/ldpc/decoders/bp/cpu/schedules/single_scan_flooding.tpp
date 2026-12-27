// single_scan_flooding.tpp
//
// The flooding iteration (every check sees the bits of the previous iteration)
// done in one scan of the CSR rows, without a pass over the bits. The min-sum
// and the product-sum kernel serve both flooding schedules: a pass over the
// bits adds up each column's messages onto its prior in row order, which is
// this scan's order term for term.
//
// Two posterior buffers change roles each iteration. The previous bit-to-check
// message of edge (r, v) is old_posterior[v] minus the stored check-to-bit
// message, and each new message is added to the next buffer, which starts at
// the priors.
//
// The hard decision is formed only where it is needed. Where every round is
// checked, min-sum probes the posterior and forms the decision when it stops;
// otherwise min-sum and product-sum form it on the rounds that check
// convergence and on the last. The ratio update forms it in the clamp pass that
// it runs every round.

#ifndef LDPC_DECODERS_BP_CPU_SCHEDULES_SINGLE_SCAN_FLOODING_TPP
#define LDPC_DECODERS_BP_CPU_SCHEDULES_SINGLE_SCAN_FLOODING_TPP

namespace ldpc {

// Flooding with the min-sum check update: the fused body below, on the flooding
// edge object where the decoder adopted it (flooding_edge_simd_active()).
template <typename T>
template <bool kHistory>
std::vector<uint8_t>& BpDecoder<T>::decode_single_scan_flooding_min_sum(
    detail::SyndromeView syndrome) {
    if (flooding_edge_simd_active()) {
        return decode_fused_flooding_min_sum<true, kHistory>(syndrome);
    }
    return decode_fused_flooding_min_sum<false, kHistory>(syndrome);
}

// The fused min-sum flooding body. EdgeRows runs each round's check scan on the
// flooding edge object (simd/horizontal_edge.hpp): the same rows in the
// same order with the edges of one row as the lanes, the same tolerance-banded
// sign, the transform formed once per row by the row method (the maintained
// transform order, the symmetric clamp before the sign), and each message
// added into the next posterior in row order, so every word it writes is the
// scalar iteration's.
// kHistory folds each completed, unconverged round's posterior (l_new, the
// buffer the round just built) into the round-minimum plane.
template <typename T>
template <bool EdgeRows, bool kHistory>
std::vector<uint8_t>& BpDecoder<T>::decode_fused_flooding_min_sum(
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

    // Start state: no check evidence yet, posterior = channel prior. The
    // first iteration's reconstructed messages are then exactly the channel
    // LLRs: its old messages are +0, taken without a load (`initial` below), and
    // its check scan writes every edge before the next iteration reads one.
    std::copy(channel_llrs.begin(), channel_llrs.end(), decoding_llrs.begin());

    // Two posterior buffers let the schedule read the previous iteration
    // while building the next one during the same check scan.
    T* l_primary = decoding_llrs.data();
    T* l_secondary = decoding_llrs_old.data();
    T* l_new = l_primary;
    T* l_old = l_secondary;

    // The per-iteration prior reset below, hoisted out of the loop so its
    // emptiness is established once. A matrix with no bits is an ordinary
    // shape here (PCM only requires non-negative dimensions) and a
    // nonzero syndrome over one is unsatisfiable but valid input, so the
    // schedule does run its whole budget with empty posterior buffers.
    // vector::data() on an empty vector is null, which memcpy may not be
    // handed even for a length of zero; there is nothing to reset, so skip it.
    const size_t prior_bytes = static_cast<size_t>(pcm->bit_count) * sizeof(T);
    [[maybe_unused]] bp_simd::EdgeRound<T> round;
    if constexpr (EdgeRows) {
        round = edge_round_request(syndrome);
    }
    const int scalar_rows = EdgeRows ? 0 : pcm->check_count;
    const T bound = bp::message_bound<T>(pcm->check_count);

    // The probe. Where every round is checked and the probe holds the rows, a
    // round tests its posterior itself (bp_detail::probe_fold_rows_match under
    // the tolerance rule: the boolean of hard_decision_from_llr then
    // syndrome_satisfied) and writes the hard row only when it stops (on a
    // pass, or at the loop's exit after a miss), so `decoding`
    // holds what every round writing it leaves. Otherwise (check_syndrome off,
    // a sparser cadence, more rows than kProbeFoldRowsMax) a checked round and
    // the last one write it and a checked one folds it.
    const bool probe_rounds = check_syndrome && syndrome_check_interval <= 1 &&
                              pcm->check_count <= bp_detail::kProbeFoldRowsMax;
    bool row_owed = false;
    // Restrict-qualified bases, as
    // publish_strict_hard_decision: the map vectorises.
    const auto publish_hard_row = [&](const T* LDPC_RESTRICT posterior) {
        uint8_t* LDPC_RESTRICT bits = decoding.data();
        const int bit_count = pcm->bit_count;
        for (int c = 0; c < bit_count; ++c) {
            bits[static_cast<size_t>(c)] = hard_decision_from_llr(posterior[c]);
        }
    };
    for (int iter = 0; iter < max_iterations; ++iter) {
        // Ping-pong: last iteration's "new" posterior becomes this
        // iteration's read-only "old"; the next posterior starts from the
        // channel priors and accumulates check messages as they are emitted.
        std::swap(l_old, l_new);
        if (prior_bytes != 0) {
            std::memcpy(l_new, channel_llrs.data(), prior_bytes);
        }
        const bool initial = iter == 0;

        if constexpr (EdgeRows) {
            round.posterior_in = l_old;
            round.posterior = l_new;
            round.initial_round = initial;
            bp_simd::flooding_edge_round(round);
        }
        for (int r = 0; r < scalar_rows; ++r) {
            const int start = pcm->csr_ptr[static_cast<size_t>(r)];
            const int end = pcm->csr_ptr[static_cast<size_t>(r + 1)];

            // One scan finds the two smallest incoming magnitudes and the
            // parity of the signs. Every edge answers min1, but the edge that
            // gave min1 answers min2: each excludes itself without a second
            // scan. A row with s_r = 1 wants odd parity, which flips the sign of
            // every message it sends.
            T min1 = std::numeric_limits<T>::max();
            T min2 = std::numeric_limits<T>::max();
            bool parity = false;
            int min1_index = -1;

            for (int k = start; k < end; ++k) {
                const int col = pcm->csr_ind[static_cast<size_t>(k)];
                // Recover the old bit-to-check message from the previous
                // posterior minus the last check-to-bit contribution.
                const T msg =
                    l_old[col] -
                    (initial ? static_cast<T>(0)
                             : check_to_bit_msgs[static_cast<size_t>(k)]);
                const T abs_msg = std::fabs(msg);
                if (abs_msg <= min1) {
                    min2 = min1;
                    min1 = abs_msg;
                    min1_index = k;
                } else if (abs_msg <= min2) {
                    min2 = abs_msg;
                }
                const uint8_t msg_sign = static_cast<uint8_t>(llr_is_nonpositive(msg));
                row_sign_scratch[static_cast<size_t>(k - start)] = msg_sign;
                parity ^= (msg_sign != 0);
            }
            if (syndrome[static_cast<size_t>(r)]) {
                parity = !parity;
            }
            // The row's minima clip at the message bound (bp_numerics.hpp),
            // which keeps every posterior within its bound with no clip of
            // its own.
            min1 = bp::clip_minimum(min1, bound);
            min2 = bp::clip_minimum(min2, bound);

            for (int k = start; k < end; ++k) {
                const int col = pcm->csr_ind[static_cast<size_t>(k)];
                // Exclude-self magnitude and sign.
                T raw_mag = (k == min1_index) ? min2 : min1;
                if (end - start <= 1 && k == min1_index) {
                    raw_mag = bp::degree_one_min_sum_magnitude<T>();
                }
                T mag = bp::apply_offset_and_normalization<T>(raw_mag,
                                                              min_sum_offset,
                                                              min_sum_normalization);
                const uint8_t msg_sign = row_sign_scratch[static_cast<size_t>(k - start)];
                if (parity != (msg_sign != 0)) {
                    mag = -mag;
                }
                mag = apply_min_sum_clamp(mag);
                check_to_bit_msgs[static_cast<size_t>(k)] = mag;
                // Accumulate the next posterior immediately, with
                // no separate bit-node scan.
                l_new[col] += mag;
            }
        }

        // The next round reads the posteriors only, so the hard decision is
        // formed where it is read (the probe above).
        bool converged = false;
        if (probe_rounds) {
            converged = bp_detail::probe_fold_rows_match<bp_detail::DecisionRule::Tolerance>(
                pcm->csr_ptr.data(), pcm->csr_ind.data(), pcm->check_count, pcm->bit_count,
                syndrome.data(), l_new, pcm->csc_ptr.data(),
                pcm->csc_ind.empty() ? nullptr : pcm->csc_ind.data(), nullptr);
            row_owed = !converged;
            if (converged) {
                publish_hard_row(l_new);
            }
        } else {
            const bool checked = should_check_syndrome(iter);
            if (checked || iter + 1 == max_iterations) {
                publish_hard_row(l_new);
            }
            converged = checked && syndrome_satisfied(syndrome);
        }
        iterations_run = iter + 1;
        if (converged) {
            // The freshest posterior may live in the secondary buffer, so
            // copy it into the public view before returning.
            publish_decoding_llrs(l_new);
            last_syndrome_satisfied = true;
            return decoding;
        }
        if constexpr (kHistory) {
            fold_round_history(l_new);
        }
    }

    if (row_owed) {
        publish_hard_row(l_new);
    }
    publish_decoding_llrs(l_new);
    last_syndrome_satisfied = false;
    return decoding;
}

// One check of product-sum BP. check_tanh_scratch holds the row's bit-to-check
// messages on entry and its check-to-bit messages on return; `parity` is the
// check's syndrome bit and `Negative` the schedule's sign test of a message.
//
// The forward pass caches tanh(|message| / 2), the signs and the prefix
// products. The backward pass keeps the suffix product, so the magnitude to edge
// i is 2 * atanh(prefix * suffix), without that edge, its argument clamped inside
// (-1, 1). A tanh of exactly 0 needs no case of its own.
//
// The caller gathers the messages before this call and stores them after it: the
// branches inside tanh and atanh are hard to predict, and a load beside them is
// often issued twice.
template <typename T>
template <bool (*Negative)(T)>
void BpDecoder<T>::update_product_sum_row(int row_len, bool parity) {
    T* const row = check_tanh_scratch.data();
    T* const prefixes = check_prefix_prod_scratch.data();
    uint8_t* const signs = check_sign_scratch.data();
    T prefix = static_cast<T>(1);
    for (int i = 0; i < row_len; ++i) {
        const bool negative = Negative(row[i]);
        signs[i] = static_cast<uint8_t>(negative);
        parity ^= negative;
        row[i] = std::tanh(std::fabs(row[i]) * static_cast<T>(0.5));
        prefixes[i] = prefix;
        prefix *= row[i];
    }
    T suffix = static_cast<T>(1);
    for (int i = row_len - 1; i >= 0; --i) {
        const T magnitude =
            static_cast<T>(2) * std::atanh(clamp_tanh_arg(prefixes[i] * suffix));
        suffix *= row[i];
        row[i] = finish_product_sum_llr_message(magnitude, parity != (signs[i] != 0));
    }
}

// Flooding with the exact product-sum check update. Shares the traversal and
// buffer exchange with the min-sum driver; only the check update changes.
template <typename T>
template <bool kHistory>
std::vector<uint8_t>& BpDecoder<T>::decode_single_scan_flooding_product_sum(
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

    // The first iteration's old messages are +0, taken without a load, as in
    // the min-sum body.
    std::copy(channel_llrs.begin(), channel_llrs.end(), decoding_llrs.begin());

    T* l_primary = decoding_llrs.data();
    T* l_secondary = decoding_llrs_old.data();
    T* l_new = l_primary;
    T* l_old = l_secondary;
    // Zero-bit matrices: see the min-sum body above (the reset is skipped
    // rather than handed two null pointers).
    const size_t prior_bytes = static_cast<size_t>(pcm->bit_count) * sizeof(T);
    for (int iter = 0; iter < max_iterations; ++iter) {
        std::swap(l_old, l_new);
        if (prior_bytes != 0) {
            std::memcpy(l_new, channel_llrs.data(), prior_bytes);
        }
        const bool initial = iter == 0;

        for (int r = 0; r < pcm->check_count; ++r) {
            const int start = pcm->csr_ptr[static_cast<size_t>(r)];
            const int row_len = row_degree[static_cast<size_t>(r)];
            T* const row = check_tanh_scratch.data();
            for (int i = 0; i < row_len; ++i) {
                const size_t k = static_cast<size_t>(start + i);
                row[i] = l_old[pcm->csr_ind[k]] -
                         (initial ? static_cast<T>(0) : check_to_bit_msgs[k]);
            }
            update_product_sum_row<llr_is_nonpositive>(
                row_len, syndrome[static_cast<size_t>(r)] != 0);
            for (int i = 0; i < row_len; ++i) {
                const size_t k = static_cast<size_t>(start + i);
                check_to_bit_msgs[k] = row[i];
                l_new[pcm->csr_ind[k]] += row[i];
            }
        }

        // As in the min-sum body: a checked round and the last one only.
        const bool checked = should_check_syndrome(iter);
        if (checked || iter + 1 == max_iterations) {
            for (int c = 0; c < pcm->bit_count; ++c) {
                decoding[static_cast<size_t>(c)] = hard_decision_from_llr(l_new[c]);
            }
        }
        iterations_run = iter + 1;
        if (checked && syndrome_satisfied(syndrome)) {
            publish_decoding_llrs(l_new);
            last_syndrome_satisfied = true;
            return decoding;
        }
        if constexpr (kHistory) {
            fold_round_history(l_new);
        }
    }

    publish_decoding_llrs(l_new);
    last_syndrome_satisfied = false;
    return decoding;
}

// Single-scan flooding with the product-sum check update in the probability-
// ratio domain. Mirrors the LLR implementation with multiplicative algebra:
// posteriors reset to the channel ratios, old messages are reconstructed by
// dividing the old posterior by the previous check-to-bit ratio, check
// updates run through the E domain (see flooding.tpp), and new posteriors
// accumulate by multiplication with re-clamping after every step.
template <typename T>
std::vector<uint8_t>& BpDecoder<T>::decode_single_scan_flooding_probability_ratios(
    detail::SyndromeView syndrome) {
    const auto prepared = prepare_syndrome(syndrome);
    syndrome = prepared.view;
    if (!prepared.nonzero && allows_zero_syndrome_shortcut()) {
        publish_zero_syndrome_state();
        return decoding;
    }

    // Multiplicative identities: check-to-bit ratios start at 1, taken without
    // a load in the first iteration; posteriors start at the channel ratios.
    std::copy(channel_ratios.begin(), channel_ratios.end(), decoding_ratios.begin());

    T* r_primary = decoding_ratios.data();
    T* r_secondary = decoding_ratios_old.data();
    T* r_new = r_primary;
    T* r_old = r_secondary;

    // Zero-bit matrices: see the min-sum body above (the reset is skipped
    // rather than handed two null pointers).
    const size_t prior_bytes = static_cast<size_t>(pcm->bit_count) * sizeof(T);

    for (int iter = 0; iter < max_iterations; ++iter) {
        std::swap(r_old, r_new);
        if (prior_bytes != 0) {
            std::memcpy(r_new, channel_ratios.data(), prior_bytes);
        }
        const bool initial = iter == 0;

        for (int row = 0; row < pcm->check_count; ++row) {
            const int start = pcm->csr_ptr[static_cast<size_t>(row)];
            const int row_len = row_degree[static_cast<size_t>(row)];
            T prefix = static_cast<T>(1.0);

            // Forward pass: reconstruct old messages (by division in this
            // domain), map to the E domain, cache prefix products.
            for (int i = 0; i < row_len; ++i) {
                const int k = start + i;
                const int col = pcm->csr_ind[static_cast<size_t>(k)];
                T msg_ratio =
                    clamp_ratio(r_old[col]) /
                    clamp_ratio(initial ? static_cast<T>(1.0)
                                        : check_to_bit_msgs[static_cast<size_t>(k)]);
                msg_ratio = clamp_ratio(msg_ratio);
                const T e_value = ratio_to_E(msg_ratio);
                check_E_scratch[static_cast<size_t>(i)] = e_value;
                check_prefix_prod_scratch[static_cast<size_t>(i)] = prefix;
                prefix *= e_value;
            }

            // Backward pass: exclude-self E products, syndrome sign flip,
            // map back to a ratio, emit, and fuse the posterior product.
            T suffix = static_cast<T>(1.0);
            for (int i = row_len - 1; i >= 0; --i) {
                const int k = start + i;
                const int col = pcm->csr_ind[static_cast<size_t>(k)];
                T e_excl = check_prefix_prod_scratch[static_cast<size_t>(i)] * suffix;
                if (syndrome[static_cast<size_t>(row)]) {
                    e_excl = -e_excl;
                }
                const T r_out = apply_product_sum_ratio_transform(E_to_ratio(e_excl));
                check_to_bit_msgs[static_cast<size_t>(k)] = r_out;
                // Multiplicative accumulation saturates much faster than the
                // additive LLR form, so re-clamp at every step.
                r_new[col] = clamp_ratio(r_new[col] * r_out);
                suffix *= check_E_scratch[static_cast<size_t>(i)];
            }
        }

        for (int c = 0; c < pcm->bit_count; ++c) {
            r_new[c] = clamp_ratio(r_new[c]);
            decoding[static_cast<size_t>(c)] = hard_decision_from_ratio(r_new[c]);
        }
        iterations_run = iter + 1;
        if (should_check_syndrome(iter) && syndrome_satisfied(syndrome)) {
            publish_decoding_ratios(r_new);
            last_syndrome_satisfied = true;
            return decoding;
        }
    }

    // The ping-pong may have left the final ratio posterior in the secondary
    // buffer. Publish both ratio and signed-LLR views for downstream decoders.
    publish_decoding_ratios(r_new);
    last_syndrome_satisfied = false;
    return decoding;
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SCHEDULES_SINGLE_SCAN_FLOODING_TPP
