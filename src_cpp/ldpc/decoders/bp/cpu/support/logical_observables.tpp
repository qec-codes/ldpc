// logical_observables.tpp
//
// Logical observables of BpDecoder<T>. BP itself always works on the physical PCM and gives a physical correction in
// `decoding`. The caller may install a second matrix with the same columns, whose rows are observables; their parities
// over the correction are computed afterwards.
//
// logical_enabled says whether such a matrix is installed, and logical_only whether the output helpers return the
// prediction in place of the correction. Both are configuration: changing them raises config_version, so that the batch
// clones follow.

#ifndef LDPC_DECODERS_BP_CPU_SUPPORT_LOGICAL_OBSERVABLES_TPP
#define LDPC_DECODERS_BP_CPU_SUPPORT_LOGICAL_OBSERVABLES_TPP

namespace ldpc {

// Install a logical projection matrix. The matrix must address exactly the
// same bits as the decoding PCM; the row count (= number of observables) is
// free. Passing enable_logical_only = false installs the matrix without
// switching the default output mode.
template <typename T>
void BpDecoder<T>::set_logical_observables(const PCM& logical_pcm_, bool enable_logical_only) {
    // The public PCM fields remain mutable for C++ compatibility. Reconstruct
    // before reading the shape or publishing any state so malformed or
    // duplicate CSR mutations are rejected at this decoder snapshot boundary.
    PCM canonical(logical_pcm_.check_count, logical_pcm_.bit_count,
                  logical_pcm_.csr_ptr, logical_pcm_.csr_ind);
    if (canonical.bit_count != pcm->bit_count) {
        LDPC_THROW("logical observables bit_count does not match PCM bit_count");
    }
    if (canonical.check_count == 0) {
        clear_logical_observables();
        return;
    }
    // Build the immutable projection before mutating any public state. The
    // executor plan is the one semantic projection authority used by
    // maintained, native-direct and repair execution.
    // Any growth of the output row is allocated here too, so nothing below
    // can throw: a failed allocation leaves the old projection with its own
    // row. The row stays grow-only, as an assign keeps it.
    auto next_executor = executor_;
    next_executor.install_logical_projection(canonical);
    const auto rows = static_cast<size_t>(canonical.check_count);
    std::vector<uint8_t> grown;
    if (logical_decoding.capacity() < rows) grown.assign(rows, 0);
    executor_ = std::move(next_executor);
    pcm = &executor_.plan().pcm();
    logical_pcm = std::move(canonical);
    logical_enabled = true;
    if (grown.empty()) logical_decoding.assign(rows, 0); else logical_decoding.swap(grown);
    logical_only = enable_logical_only;
    ++config_version;
}

template <typename T>
void BpDecoder<T>::clear_logical_observables() {
    executor_.clear_logical_projection();
    pcm = &executor_.plan().pcm();
    logical_pcm = PCM();
    logical_decoding.clear();
    logical_enabled = false;
    logical_only = false;
    ++config_version;
}

template <typename T>
void BpDecoder<T>::set_logical_only(bool enabled) {
    logical_only = enabled;
    ++config_version;
}

// Project an arbitrary physical decoding through the installed matrix into a
// caller-owned buffer. This is the primitive every other logical helper
// funnels through.
template <typename T>
void BpDecoder<T>::compute_logicals_into(const std::vector<uint8_t>& decoding_in,
                                         std::vector<uint8_t>& logical_out) const {
    if (!logical_enabled) {
        LDPC_THROW("logical observables not set");
    }
    if (&decoding_in == &logical_out) {
        LDPC_THROW("logical input and output must not alias");
    }
    const auto* const projection = executor_.plan().logical_projection();
    if (projection == nullptr) {
        LDPC_THROW("logical observables not set");
    }
    logical_out.assign(static_cast<size_t>(projection->logical_count()), 0);
    project_logicals(*projection, decoding_in, logical_out);
}

// The flat-row twin: the destination is one row of an output block and is
// already the right size, so there is nothing to resize and nothing to alias.
template <typename T>
void BpDecoder<T>::compute_logicals_into(
    detail::SyndromeView decoding_in,
    detail::MutableRowView logical_out) const {
    if (!logical_enabled) {
        LDPC_THROW("logical observables not set");
    }
    const auto* const projection = executor_.plan().logical_projection();
    if (projection == nullptr) {
        LDPC_THROW("logical observables not set");
    }
    project_logicals(*projection, decoding_in, logical_out);
}

// Both twins publish through the plan's word representation when its shape
// selects one: the hard decision is packed into this decoder's scratch and
// projected as words. A CSR-shaped matrix reads the bytes directly.
template <typename T>
void BpDecoder<T>::project_logicals(
    const detail::PackedLogicalProjectionPlan& projection,
    detail::SyndromeView decoding_in,
    detail::MutableRowView logical_out) const {
    const auto* const words = executor_.plan().logical_word_projection();
    if (words == nullptr) {
        projection.project_unpacked(decoding_in, logical_out);
        return;
    }
    const size_t bytes = static_cast<size_t>(words->words()) * 8U;
    if (logical_pack_scratch_.size() < bytes) {
        logical_pack_scratch_.resize(bytes);
    }
    words->project_unpacked(decoding_in, logical_pack_scratch_, logical_out);
}

// Same projection, but into the decoder's internal logical_decoding buffer
// (returned by reference; valid until the next logical computation).
template <typename T>
std::vector<uint8_t>& BpDecoder<T>::compute_logicals(const std::vector<uint8_t>& decoding_in) {
    compute_logicals_into(decoding_in, logical_decoding);
    return logical_decoding;
}

// Decode, then project: returns the logical prediction for one syndrome.
//
// The installed-observables test is a preflight, ahead of the decode, because
// the family contract makes it one: a zero-row logical matrix means "not
// installed", and an unconfigured decoder must report
// that, and must report it without having
// run. Letting decode() go first would raise the geometry error for a
// wrong-width syndrome, and would run a full decode (advancing iterations_run
// and last_syndrome_satisfied) before raising for a right-width one. The
// batch and packed entry points already preflight
// on the calling thread (support/batch_decode.tpp); these two are the
// single-shot half of the same rule.
template <typename T>
std::vector<uint8_t>& BpDecoder<T>::decode_logical(
    const std::vector<uint8_t>& syndrome) {
    if (!logical_enabled) {
        LDPC_THROW("logical observables not set");
    }
    const auto prepared = prepare_syndrome(syndrome);
    if (!prepared.nonzero && allows_zero_syndrome_shortcut()) {  // no bit is flipped, so no observable is
        decode_prevalidated_zero_syndrome();
        logical_decoding.assign(static_cast<size_t>(logical_pcm.check_count), 0);
        return logical_decoding;
    }
    return compute_logicals(decode_prevalidated(prepared.view, prepared.nonzero));
}

// Value-semantics variant of decode_logical with optional iteration and
// convergence reporting (mirrors decode_into). Same preflight, same reasons.
template <typename T>
void BpDecoder<T>::decode_logical_into(const std::vector<uint8_t>& syndrome,
                                       std::vector<uint8_t>& logical_out,
                                       int* iters_out,
                                       bool* converged_out) {
    if (!logical_enabled) {
        LDPC_THROW("logical observables not set");
    }
    auto& dec = decode(syndrome);
    compute_logicals_into(dec, logical_out);
    if (iters_out) {
        *iters_out = iterations_run;
    }
    if (converged_out) {
        *converged_out = last_syndrome_satisfied;
    }
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SUPPORT_LOGICAL_OBSERVABLES_TPP
