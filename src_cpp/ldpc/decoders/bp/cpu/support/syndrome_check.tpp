// syndrome_check.tpp
//
// The convergence tests of BpDecoder<T>, shared by all schedules.
// syndrome_satisfied() folds the nonzero decisions through the CSC and compares
// the parities with the syndrome (support/decision_parity.hpp); it costs O(bits
// + rows + edges of the set bits).
//
// An all-zero syndrome is answered before the first iteration, by
// publish_zero_syndrome_state().

#ifndef LDPC_DECODERS_BP_CPU_SUPPORT_SYNDROME_CHECK_TPP
#define LDPC_DECODERS_BP_CPU_SUPPORT_SYNDROME_CHECK_TPP

namespace ldpc {

// Full convergence test: the syndrome of the current hard decision, compared
// row by row against the requested one, through the sparse fold of the nonzero
// decisions (support/decision_parity.hpp). It is the same XOR over the same
// (row, column) pairs as the row scan and returns the row scan's boolean.
template <typename T>
bool BpDecoder<T>::syndrome_satisfied(detail::SyndromeView syndrome) const {
    const size_t check_count = static_cast<size_t>(pcm->check_count);
    // Sized at the first check, then reused: one byte per row.
    if (decision_row_parity_.size() != check_count) {
        decision_row_parity_.resize(check_count);
    }
    return bp_detail::sparse_decision_rows_match(
        pcm->csc_ptr.data(), pcm->csc_ind.empty() ? nullptr : pcm->csc_ind.data(),
        decoding.data(), static_cast<size_t>(pcm->bit_count), syndrome.data(),
        check_count, decision_row_parity_.data());
}

// A round may skip its hard row only where nothing can tell: every round is
// checked, so the row a stop leaves is the final posterior's. The step tracker
// maintains `decoding` itself, a sparser cadence leaves an earlier round's
// row, and more rows than the probe's scratch would turn the test into a
// gather.
template <typename T>
bool BpDecoder<T>::horizontal_round_defers_hard_row() const noexcept {
    return check_syndrome && syndrome_check_interval <= 1 &&
           !serial_step_checkpoints &&
           pcm->check_count <= bp_detail::kProbeFoldRowsMax;
}

// The same boolean as publish_strict_hard_decision() then syndrome_satisfied():
// a failing round usually stops in the probe's leading rows, having read a
// few posteriors and written nothing.
template <typename T>
bool BpDecoder<T>::horizontal_round_converged(detail::SyndromeView syndrome) {
    if (!horizontal_round_defers_hard_row()) {
        publish_strict_hard_decision();
        return syndrome_satisfied(syndrome);
    }
    if (!bp_detail::probe_fold_rows_match(
            pcm->csr_ptr.data(), pcm->csr_ind.data(), pcm->check_count,
            pcm->bit_count, syndrome.data(), decoding_llrs.data(),
            pcm->csc_ptr.data(),
            pcm->csc_ind.empty() ? nullptr : pcm->csc_ind.data(), nullptr)) {
        return false;
    }
    publish_strict_hard_decision();
    return true;
}

// The LLR half is the fact the channel setters cache (channel_llrs is
// private). Ratio schedules also have an independent probability-derived
// ratio channel, a public vector, so that half reads its current values;
// its neutral evidence is one.
template <typename T>
bool BpDecoder<T>::allows_zero_syndrome_shortcut() const noexcept {
    return channel_llr_shortcut_ &&
        (check_update != BpCheckUpdate::ProductSumProbabilityRatios ||
         bp::allows_zero_syndrome_shortcut(channel_ratios.data(), pcm->bit_count, T(1)));
}

// Publish the trivial answer for an all-zero syndrome: the zero correction,
// with posteriors equal to the channel priors (zero iterations of message
// passing have run, so the channel is all the information there is). Every
// schedule calls this before its iteration loop.
template <typename T>
void BpDecoder<T>::publish_zero_syndrome_state() {
    decoding.assign(static_cast<size_t>(pcm->bit_count), 0);
    std::copy(channel_llrs.begin(), channel_llrs.end(), decoding_llrs.begin());
    if (check_update == BpCheckUpdate::ProductSumProbabilityRatios) {  // no other rule reads them
        std::copy(channel_ratios.begin(), channel_ratios.end(), decoding_ratios.begin());
    }
    iterations_run = 0;
    last_syndrome_satisfied = true;
    // This shot ran no iterations and had no early checkpoint stop. The flag
    // is otherwise cleared only at checkpointed-round entry, which this path
    // skips, and the ensemble's post-join accounting reads it per member
    // (`serial_step_early_stops`). Every shot-start path leaves this false;
    // only a real mid-iteration stop sets it.
    last_stop_was_mid_iteration = false;
}

template <typename T>
void BpDecoder<T>::publish_zero_syndrome_status() noexcept {
    iterations_run = 0;
    last_syndrome_satisfied = true;
    last_stop_was_mid_iteration = false;
}

// Strict full-vector hard decision for the serial schedules.
//
// Sets decoding[c] = 1 when the posterior decoding_llrs[c] is bit=1 evidence
// under the strict rule bp::negative_sign(v) = (v <= 0), else 0, for every bit
// c. Strict-by-design: the serial kernels use this boundary (not
// the tolerance-banded hard_decision_from_llr the flooding kernels use) so the
// hard-decision policy stays aligned with the serial baseline. This scan
// visits every bit once in the natural order 0..bit_count-1, independently
// of the configured serial check or bit order. The product-sum checkwise
// kernel calls it on each checked iteration after its row scan. The min-sum kernel
// calls it through horizontal_round_converged().
template <typename T>
void BpDecoder<T>::publish_strict_hard_decision() {
    // The restrict-qualified bases make this elementwise map visible to the
    // vectoriser. The decoder owns disjoint LLR and output vectors.
    const int bit_count = pcm->bit_count;
    const T* LDPC_RESTRICT llrs = decoding_llrs.data();
    uint8_t* LDPC_RESTRICT bits = decoding.data();
    for (int c = 0; c < bit_count; ++c) {
        bits[static_cast<size_t>(c)] =
            bp::negative_sign(llrs[static_cast<size_t>(c)]) ? static_cast<uint8_t>(1)
                                                            : static_cast<uint8_t>(0);
    }
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SUPPORT_SYNDROME_CHECK_TPP
