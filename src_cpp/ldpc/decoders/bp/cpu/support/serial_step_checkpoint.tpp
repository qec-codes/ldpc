// serial_step_checkpoint.tpp
//
// The convergence tracker behind SerialEnsembleConvergenceCheck::EveryLayer, which tests convergence after each
// dependency wave of a serial min-sum iteration. A full test costs a scan of the bits and one of the edges, which is
// far too much after every wave. The tracker keeps the answer up to date while the iteration runs:
//
// - `decoding` equals the strict sign of `decoding_llrs` at every step boundary;
// - `step_row_mismatch[r]` is the parity of that decision over row r, XOR the syndrome bit of the row;
// - `step_unsatisfied_rows` counts the rows whose mismatch bit is set, so the shot is solved when it is 0.
//
// Only a bit whose sign moved costs any work.
//
// The sign rule is the strict v <= 0 of publish_strict_hard_decision(), never the tolerance band of the flooding
// kernels: the ensemble scores and publishes a member by its `decoding`.

#ifndef LDPC_DECODERS_BP_CPU_SUPPORT_SERIAL_STEP_CHECKPOINT_TPP
#define LDPC_DECODERS_BP_CPU_SUPPORT_SERIAL_STEP_CHECKPOINT_TPP

namespace ldpc {

// EveryLayer: enable or disable the tracker, tested at wave ends only. The
// parity patch borrows the immutable graph's complete CSC column->row map even
// though the checkwise message update itself is CSR-only. Switching policy
// drops the prior template so the next shot rebuilds it against the current
// channel.
template <typename T>
void BpDecoder<T>::set_serial_layer_checkpoints(bool enabled) {
    serial_layer_checkpoints = enabled;
    serial_step_checkpoints = enabled;
    refresh_serial_layer_checkpoint_plan();
    // Only the checkpointed rounds ever set this; clearing here is what keeps
    // a stale `true` from surviving an on -> off switch on a live decoder.
    last_stop_was_mid_iteration = false;
    invalidate_serial_step_prior();
    // The node lane reports convergence at the round boundary only, so the
    // checkpoint policy and it are mutually exclusive;
    // re-price on both edges of the switch.
    refresh_horizontal_wave_plan();
    ++config_version;
}

// The wave plan of the order the current schedule follows: the stable level
// sets of utils/axis_layering.hpp over CSR rows (checkwise) or CSC columns
// (bitwise), which is the decomposition the CUDA member loop uploads. Two
// units of one wave share no opposite entry, so running the order wave by
// wave changes no complete round's bytes; it fixes which intermediate states
// the test observes. Empty whenever the policy is off or the schedule is not
// one of the two serial ones.
template <typename T>
void BpDecoder<T>::refresh_serial_layer_checkpoint_plan() {
    serial_layer_order_.clear();
    serial_layer_ends_.clear();
    column_layer_visit_ = nullptr;
    if (!serial_layer_checkpoints) {
        return;
    }
    const bool horizontal = schedule == BpSchedule::SerialHorizontalCheckwise;
    if (!horizontal && schedule != BpSchedule::SerialVerticalBitwise) {
        return;
    }
    const std::vector<int>& order =
        horizontal ? serial_check_order_ : serial_bit_order_;
    axis_layering::WaveDecomposition waves;
    std::vector<int> unit_scratch;
    std::vector<int> opposite_scratch;
    axis_layering::build_wave_decomposition(
        horizontal ? pcm->csr_ptr.data() : pcm->csc_ptr.data(),
        horizontal ? pcm->csr_ind.data() : pcm->csc_ind.data(), order,
        horizontal ? pcm->check_count : pcm->bit_count,
        horizontal ? pcm->bit_count : pcm->check_count, waves, unit_scratch,
        opposite_scratch);
    serial_layer_order_ = std::move(waves.ordered);
    serial_layer_ends_.reserve(static_cast<size_t>(waves.wave_count));
    for (int wave = 1; wave <= waves.wave_count; ++wave) {
        serial_layer_ends_.push_back(
            waves.wave_begin[static_cast<size_t>(wave) + 1U]);
    }
    if (!horizontal) {
        column_layer_visit_ = std::make_shared<const bpsimd::ColumnVisitPlan>(
            serial_layer_order_, pcm->csc_ptr.data(), pcm->csc_ind.data());
    }
}

// Seed the tracker for one shot. Called by the two serial min-sum round
// drivers at their first round.
//
// The start state is seeded for every shot. A mid-iteration checkpoint reads posterior entries the current round has
// not written yet. The serial-vertical kernel does not clear `decoding_llrs` at shot start (it writes each column as
// the iteration reaches it), so those entries would otherwise hold the previous shot's posterior, and the answer would
// depend on how shots were partitioned across workers and batches. begin_serial_step_checkpoints() therefore publishes
// `decoding_llrs = channel_llrs` (which the checkwise kernel already does for its own reasons) and derives the decision
// from that. This makes the policy deterministic and independent of the thread count.
//
// The prior template does not depend on the shot. That start state is a function of the channel priors alone
// (identical on every shot and every ensemble member), so the prior decision vector and its row parities are built once
// per (PCM, channel) and copied per shot. Only the mismatch count depends on the syndrome, and that is an
// O(check_count) pass. The template is dropped through invalidate_serial_step_prior() wherever the channel or the
// derived caches move.
template <typename T>
void BpDecoder<T>::begin_serial_step_checkpoints(
    detail::SyndromeView syndrome) {
    const size_t bit_count = static_cast<size_t>(pcm->bit_count);
    const size_t check_count = static_cast<size_t>(pcm->check_count);
    if (!step_prior_valid ||
        step_prior_decision.size() != bit_count ||
        step_prior_parity.size() != check_count) {
        step_prior_decision.assign(bit_count, 0);
        for (size_t bit = 0; bit < bit_count; ++bit) {
            step_prior_decision[bit] =
                bp::negative_sign(channel_llrs[bit]) ? uint8_t{1}
                                                     : uint8_t{0};
        }
        step_prior_parity.assign(check_count, 0);
        for (int r = 0; r < pcm->check_count; ++r) {
            uint8_t parity = 0;
            for (int k = pcm->csr_ptr[static_cast<size_t>(r)];
                 k < pcm->csr_ptr[static_cast<size_t>(r + 1)];
                 ++k) {
                parity ^= step_prior_decision[static_cast<size_t>(
                    pcm->csr_ind[static_cast<size_t>(k)])];
            }
            step_prior_parity[static_cast<size_t>(r)] = parity;
        }
        step_prior_valid = true;
    }

    // Publish the start state the checkpoints are defined against. The
    // checkwise kernel has already done the posterior copy in
    // initialize_checkwise_messages(); the bitwise kernel has not, and this is
    // the line that makes its mid-iteration answers independent of shot history.
    std::copy(channel_llrs.begin(), channel_llrs.end(), decoding_llrs.begin());
    // The first iteration reads every old check-to-bit message as +0 and
    // writes each slot as its unit is reached. If it stops early,
    // serial_step_clear_unvisited clears the remaining slots so that
    // check_to_bit_messages() sees the cleared start state there.
    decoding.assign(step_prior_decision.begin(), step_prior_decision.end());
    step_row_mismatch.resize(check_count);

    int unsatisfied = 0;
    for (size_t r = 0; r < check_count; ++r) {
        const uint8_t mismatch =
            static_cast<uint8_t>(step_prior_parity[r] ^ (syndrome[r] != 0));
        step_row_mismatch[r] = mismatch;
        unsatisfied += mismatch;
    }
    step_unsatisfied_rows = unsatisfied;
}

// Clear the check-to-bit slots of the rows order[from..] when the first
// horizontal iteration stops early. O(their edges), on that stop only.
template <typename T>
void BpDecoder<T>::serial_step_clear_unvisited(const std::vector<int>& order,
                                               size_t from) {
    T* LDPC_RESTRICT cb = check_to_bit_msgs.data();
    for (size_t position = from; position < order.size(); ++position) {
        const size_t row = static_cast<size_t>(order[position]);
        if (horizontal_edge_rows_) {
            const bp_simd::EdgeRow& edges = horizontal_edge_rows_->rows[row];
            std::fill_n(cb + edges.first, edges.fours, static_cast<T>(0));
        } else {
            std::fill(cb + pcm->csr_ptr[row], cb + pcm->csr_ptr[row + 1], static_cast<T>(0));
        }
    }
}

// Re-read one posterior entry and patch the tracker if its strict sign moved.
// The column walk is over exactly the rows the serial-vertical iteration just
// touched for this column, so the CSC slice is already hot.
template <typename T>
LDPC_ALWAYS_INLINE void BpDecoder<T>::serial_step_publish_bit(int c) {
    const size_t bit = static_cast<size_t>(c);
    const uint8_t decided =
        bp::negative_sign(decoding_llrs[bit]) ? uint8_t{1} : uint8_t{0};
    if (decided != decoding[bit]) {
        serial_step_flip_bit(c);
    }
}

template <typename T>
LDPC_ALWAYS_INLINE void BpDecoder<T>::serial_step_flip_bit(int c) {
    const size_t bit = static_cast<size_t>(c);
    decoding[bit] ^= uint8_t{1};
    const int start = pcm->csc_ptr[bit];
    const int end = pcm->csc_ptr[bit + 1];
    for (int k = start; k < end; ++k) {
        const size_t row = static_cast<size_t>(
            pcm->csc_ind[static_cast<size_t>(k)]);
        const uint8_t mismatch =
            static_cast<uint8_t>(step_row_mismatch[row] ^ 1U);
        step_row_mismatch[row] = mismatch;
        step_unsatisfied_rows += mismatch ? 1 : -1;
    }
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SUPPORT_SERIAL_STEP_CHECKPOINT_TPP
