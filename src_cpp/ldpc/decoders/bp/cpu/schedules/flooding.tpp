// flooding.tpp
//
// The kernels of the flooding schedule for the product-sum rule on probability
// ratios. An iteration is a pass over all checks (CSR rows), in which each check
// computes its outgoing ratios from the previous bit-to-check ratios, and then
// a pass over all bits (CSC columns), in which each bit multiplies its incoming
// ratios into the posterior and sends new ones. The check rule goes through
// E = (r-1)/(r+1), without tanh and atanh. The hard decision and the optional
// syndrome check follow.
//
// In min-sum and product-sum the two flooding schedules are one recurrence, bit
// for bit: both run the kernels of single_scan_flooding.tpp.

#ifndef LDPC_DECODERS_BP_CPU_SCHEDULES_FLOODING_TPP
#define LDPC_DECODERS_BP_CPU_SCHEDULES_FLOODING_TPP

namespace ldpc {

template <typename T>
std::vector<uint8_t>& BpDecoder<T>::decode_flooding_probability_ratios(
    detail::SyndromeView syndrome) {
    const auto prepared = prepare_syndrome(syndrome);
    syndrome = prepared.view;
    if (!prepared.nonzero && allows_zero_syndrome_shortcut()) {
        publish_zero_syndrome_state();
        return decoding;
    }

    initialize_flooding_probability_ratio_messages();

    for (int iter = 0; iter < max_iterations; ++iter) {
        // Every check message from the previous bit-to-check state, then every
        // bit from the completed pass, all in the ratio domain.
        for (int r = 0; r < pcm->check_count; ++r) {
            update_flooding_check_node_probability_ratios(r, syndrome);
        }
        for (int c = 0; c < pcm->bit_count; ++c) {
            update_flooding_bit_node_probability_ratios(c);
        }
        iterations_run = iter + 1;
        if (should_check_syndrome(iter) && syndrome_satisfied(syndrome)) {
            publish_decoding_ratios(decoding_ratios.data());
            last_syndrome_satisfied = true;
            return decoding;
        }
    }

    publish_decoding_ratios(decoding_ratios.data());
    last_syndrome_satisfied = false;
    return decoding;
}

// ---------------------------------------------------------------------------
// Message initialisation
// ---------------------------------------------------------------------------

// Ratio-domain start state: bit-to-check messages are seeded from the clamped
// channel ratios. The posterior view is also seeded so an immediate
// convergence check sees sane values. The check-to-bit ratios are left as
// they are: the check pass writes every one before the bit pass reads it.
template <typename T>
void BpDecoder<T>::initialize_flooding_probability_ratio_messages() {
    for (int r = 0; r < pcm->check_count; ++r) {
        for (int k = pcm->csr_ptr[static_cast<size_t>(r)];
             k < pcm->csr_ptr[static_cast<size_t>(r + 1)];
             ++k) {
            const int col = pcm->csr_ind[static_cast<size_t>(k)];
            bit_to_check_msgs[static_cast<size_t>(k)] = clamp_ratio(channel_ratios[static_cast<size_t>(col)]);
        }
    }
    for (int c = 0; c < pcm->bit_count; ++c) {
        decoding_ratios[static_cast<size_t>(c)] = clamp_ratio(channel_ratios[static_cast<size_t>(c)]);
    }
}

// ---------------------------------------------------------------------------
// Check-node kernels (one row each)
// ---------------------------------------------------------------------------

// Exact product-sum check update for row r, expressed in the ratio domain.
//
// The prefix and suffix products of the single-scan product-sum kernel, but
// each incoming ratio is mapped to its soft parity E = (ratio-1)/(ratio+1)
// (which equals tanh(llr/2), so multiplying E values is the tanh product rule)
// and the exclude-self product is mapped straight back to a ratio. The syndrome
// bit enters as a sign flip on E: negating E inverts the ratio, that is, flips
// which bit value the check argues for. Saturation is handled by
// clamp_ratio/clamp_E inside the conversion helpers.
template <typename T>
void BpDecoder<T>::update_flooding_check_node_probability_ratios(int r, detail::SyndromeView syndrome) {
    const int start = pcm->csr_ptr[static_cast<size_t>(r)];
    const int row_len = row_degree[static_cast<size_t>(r)];
    T prefix = static_cast<T>(1.0);

    for (int i = 0; i < row_len; ++i) {
        const int k = start + i;
        const T r_in = clamp_ratio(bit_to_check_msgs[static_cast<size_t>(k)]);
        const T e_value = ratio_to_E(r_in);
        check_E_scratch[static_cast<size_t>(i)] = e_value;
        check_prefix_prod_scratch[static_cast<size_t>(i)] = prefix;
        prefix *= e_value;
    }

    T suffix = static_cast<T>(1.0);
    for (int i = row_len - 1; i >= 0; --i) {
        const int k = start + i;
        T e_excl = check_prefix_prod_scratch[static_cast<size_t>(i)] * suffix;
        if (syndrome[static_cast<size_t>(r)]) {
            e_excl = -e_excl;
        }
        check_to_bit_msgs[static_cast<size_t>(k)] = apply_product_sum_ratio_transform(E_to_ratio(e_excl));
        suffix *= check_E_scratch[static_cast<size_t>(i)];
    }
}

// ---------------------------------------------------------------------------
// Bit-node kernels (one column each; CSC traversal)
// ---------------------------------------------------------------------------

// Ratio bit-node update for column c.
//
// Independent evidence combines by multiplication, and "exclude self" via
// division is numerically risky for saturated ratios. So the kernel uses the
// prefix/suffix product trick of the check updates: pass 1 caches prefix
// products of the incoming ratios, pass 2 walks backwards with a running suffix
// product, making each outgoing message channel * prefix_i * suffix_i (all
// incoming ratios except edge i's) without any division. Every prefix and
// suffix product is clamped (clamp_ratio), as the single-scan accumulation is,
// so the three-factor extrinsic stays finite and nonzero.
template <typename T>
void BpDecoder<T>::update_flooding_bit_node_probability_ratios(int c) {
    const int start = pcm->csc_ptr[static_cast<size_t>(c)];
    const int degree = col_degree[static_cast<size_t>(c)];
    T prefix = static_cast<T>(1.0);

    for (int i = 0; i < degree; ++i) {
        const int k = pcm->csc_edge[static_cast<size_t>(start + i)];
        const T r_in = clamp_ratio(check_to_bit_msgs[static_cast<size_t>(k)]);
        bit_prefix_prod_scratch[static_cast<size_t>(i)] = prefix;
        prefix = clamp_ratio(prefix * r_in);
    }

    // After pass 1, `prefix` is the full product, so the posterior needs no
    // separate accumulation pass.
    T posterior = clamp_ratio(channel_ratios[static_cast<size_t>(c)] * prefix);
    decoding_ratios[static_cast<size_t>(c)] = posterior;
    decoding[static_cast<size_t>(c)] = hard_decision_from_ratio(posterior);

    T suffix = static_cast<T>(1.0);
    for (int i = degree - 1; i >= 0; --i) {
        const int k = pcm->csc_edge[static_cast<size_t>(start + i)];
        const T extrinsic = clamp_ratio(channel_ratios[static_cast<size_t>(c)] *
                                        bit_prefix_prod_scratch[static_cast<size_t>(i)] *
                                        suffix);
        bit_to_check_msgs[static_cast<size_t>(k)] = extrinsic;
        suffix = clamp_ratio(suffix * clamp_ratio(check_to_bit_msgs[static_cast<size_t>(k)]));
    }
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SCHEDULES_FLOODING_TPP
