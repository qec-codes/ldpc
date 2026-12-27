// serial_ensemble_selection.tpp
//
// How SerialScheduleEnsemble<T> picks the answer of a shot, in scalar reference
// code: the views of a member's posterior and correction, a candidate's score
// (the prior NLL on the original channel), and the aggregate of a shot that no
// member solves. Included only by serial_schedule_ensemble.hpp, whose symbols
// it uses.
//
// Two parts are fragments, each included at its own place:
// serial_ensemble_member_rounds.inc (the scalar rounds) and
// serial_ensemble_finalise.inc (the last step, which every executor uses).
//
// - The order of candidates, the cutoff after complete rounds, the ordered sums
//   in double and the tie to the lowest member decide the output bytes. Do not
//   vectorise or reorder those sums.
// - The int64 sum of the Integer score is exact, so prior_nll_sum_fixed() may
//   visit the set bits in any order.
//
// A new executor hands its member states to finalise_dense_member_states() and
// does not select for itself.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_SELECTION_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_SELECTION_TPP

namespace ldpc {

namespace ensemble_detail {
// The finaliser's raise, out of line: a check inside the per-shot finaliser
// keeps one call at its site, and the exception's construction lives in the
// cold text section. The message and the exception type are LDPC_THROW's.
[[noreturn]] LDPC_COLD inline void throw_runtime_error(const char* message) {
    throw std::runtime_error(message);
}
}  // namespace ensemble_detail

template <typename T>
syndrome_detail::PreparedRow SerialScheduleEnsemble<T>::prepare_syndrome(
    detail::SyndromeView syndrome) {
    if (prevalidated_row_.matches(syndrome)) return {syndrome, prevalidated_row_.nonzero()};
    return syndrome_detail::prepare_row(syndrome, pcm_->check_count);
}

template <typename T>
bool SerialScheduleEnsemble<T>::is_zero_syndrome(
    detail::SyndromeView syndrome) const noexcept {
    return std::all_of(syndrome.begin(), syndrome.end(),
                       [](uint8_t value) { return value == 0; });
}

// The two batch entries' first act, and both pipelines'. The classification
// rides the validation walk (syndrome_detail::validate_batch), so the rows are
// read once for both questions and every route below is handed the answer.
template <typename T>
syndrome_detail::PreparedRows<detail::SyndromeRowsView>
SerialScheduleEnsemble<T>::validate_and_classify_batch(
    detail::SyndromeRowsView syndromes) {
    const auto prepared = syndrome_detail::prepare_rows(
        syndromes, pcm_->check_count, shot_class_, &prevalidated_batch_);
    classification_input_scans_ = prepared.input_scanned ? prepared.shots : 0;
    return prepared;
}

template <typename T>
syndrome_detail::PreparedRows<detail::NestedSyndromeRowsView>
SerialScheduleEnsemble<T>::validate_and_classify_batch(
    const std::vector<std::vector<uint8_t>>& syndromes) {
    const auto prepared = syndrome_detail::prepare_rows(
        syndromes, pcm_->check_count, shot_class_);
    classification_input_scans_ = prepared.shots;
    return prepared;
}

// Everything below a validated boundary asks the question here. A caller that
// already knows the answer (the batch boundary, which classified every shot in
// its validation pass) simply hands it over; `Unknown` is the single-shot
// caller that walked one row to validate it and nothing more, and its walk is
// what the counter records.
template <typename T>
bool SerialScheduleEnsemble<T>::resolve_zero_syndrome(
    detail::SyndromeView syndrome,
    ensemble_detail::ShotSyndromeState state) noexcept {
    if (state != ensemble_detail::ShotSyndromeState::Unknown) {
        return state == ensemble_detail::ShotSyndromeState::Zero;
    }
    if (options_.collect_statistics) {
        ++counters_.zero_classification_shot_scans;
    }
    return is_zero_syndrome(syndrome);
}

// clear_output is the zero-syndrome fast path's requirement: that path
// publishes the algebraic all-zero correction without touching output_, so
// the fill is its write. Every other outcome rewrites all bit_count bytes or
// leaves output_ unread (output policy == None); a shot that
// throws mid-finalisation never publishes output_.
template <typename T>
void SerialScheduleEnsemble<T>::reset_last_state(bool clear_output) {
    last_converged_ = false;
    last_iterations_ = 0;
    last_selected_member_ = -1;
    last_selected_axis_ = members_.front().axis;
    last_candidate_count_ = 0;
    last_converged_member_mask_.clear();
    // The republished node-lane posterior is valid only for the
    // decode that produced it.
    node_lane_posterior_published_ = false;
    // The team's scores and the staged logical rows belong to the shot that
    // made them: a shot that raised between the team stage and the finaliser
    // must not hand them to the next.
    team_scores_.ready = false;
    team_scores_.failed_l2_denominators_ready = false;
    team_scores_.logical_ready = {};
    if (clear_output) {
        std::fill(output_.begin(), output_.end(), 0);
    }
    candidate_ids_.clear();
}

template <typename T>
const T* SerialScheduleEnsemble<T>::member_posterior_data(
    size_t member_id) const {
    if (dense_view_active_) {
        // The compact payload stores the rows compact_posterior_member_count()
        // names: the consumed members, or every member for the int16 store
        // and under requested diagnostics, then its final-posterior tail.
        if (compact_dense_view_active_ &&
            member_id >= compact_posterior_member_count()) {
            LDPC_THROW("compact serial-ensemble posterior row is not stored");
        }
        if (pcm_->bit_count == 0) {
            return dense_posterior_llrs_;
        }
        const size_t bits = static_cast<size_t>(pcm_->bit_count);
        const size_t base = member_id * bits;
        // The memo. Null on every float route, so the branch is two
        // already-hot loads there and the row is returned as stored.
        // Either integer source (the int16 store's block or the int8 store's)
        // converts through the one materialiser, which knows the step.
        if (dense_posterior_i16_ != nullptr || dense_posterior_i8_ != nullptr) {
            if (member_id >= dequantised_valid_.size()) {
                LDPC_THROW("integer serial-ensemble posterior row is not stored");
            }
            if (dequantised_valid_[member_id] == 0U) {
                materialise_dense_row(member_id);
            }
        }
        return dense_posterior_llrs_ + base;
    }
    return member_decoders_[member_id]->decoding_llrs.data();
}

template <typename T>
const T* SerialScheduleEnsemble<T>::failure_posterior_data(
    size_t member_id) const {
    const T* const posterior = member_posterior_data(member_id);
    // The aggregate rows read members 0 and 1's planes alone, however many
    // planes the object keeps (member_repair_rows keeps one per member).
    return member_id < 2U && member_id < history_.size() && first_two_history()
               ? history_handoff(history_[member_id], posterior)
               : posterior;
}

template <typename T>
const T* SerialScheduleEnsemble<T>::final_posterior_data(
    size_t member_id) const {
    // A compact payload keeps members 0 and 1's round-minimum planes in their
    // own rows and their final posteriors in its tail (compact_final_tail);
    // every other view holds the final posteriors in the members' rows.
    return member_id < 2U && compact_dense_view_active_ && compact_final_tail()
               ? member_posterior_data(members_.size() + member_id)
               : member_posterior_data(member_id);
}

// The boundary is installed here. See the declaration for why
// the conversion is a memo and why the tally is not.
template <typename T>
const T* SerialScheduleEnsemble<T>::install_int16_dense_view(
    const std::int16_t* rows,
    uint64_t supplied_saturation_count,
    bool saturation_count_supplied,
    size_t stored_member_count) {
    const size_t stored_members = stored_member_count == 0
        ? members_.size() : stored_member_count;
    // Every member's row, the rows a failed shot's hand-off reads, or the
    // compact payload's rows with its final-posterior tail.
    if (stored_members != members_.size() &&
        stored_members != ensemble_detail::failure_posterior_member_count(
                              members_.size(), resolved_failure_aggregate()) &&
        stored_members != compact_posterior_member_count()) {
        LDPC_THROW("invalid int16 serial-ensemble posterior row count");
    }
    if (options_.collect_statistics && stored_members != members_.size() &&
        !saturation_count_supplied) {
        LDPC_THROW("compact int16 posterior view requires all-member saturation metadata");
    }
    if (pcm_->bit_count == 0) {
        dense_posterior_i16_ = nullptr;
        dense_posterior_i8_ = nullptr;
        return nullptr;
    }
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    if (stored_members > std::numeric_limits<size_t>::max() / bits ||
        rows == nullptr) {
        LDPC_THROW("invalid int16 serial-ensemble posterior extent");
    }
    const size_t values = stored_members * bits;
    if (dequantised_posteriors_.size() != values) {
        dequantised_posteriors_.assign(values, static_cast<T>(0));
    }
    if (dequantised_valid_.size() != stored_members) {
        dequantised_valid_.assign(stored_members, 0U);
    } else {
        std::fill(dequantised_valid_.begin(), dequantised_valid_.end(), 0U);
    }
    if (options_.collect_statistics) {
        // Over the whole block, so the number is what the kernel published,
        // whatever a reader asks for: the memo must not make it depend
        // on which rows were read.
        counters_.saturated_member_posteriors +=
            saturation_count_supplied
                ? supplied_saturation_count
                : ensemble_simd::fixed_point_saturated_count(
                      rows, values, options_.backend_forced, options_.backend_cap);
    }
    dense_posterior_i8_ = nullptr;
    dense_posterior_i16_ = rows;
    return dequantised_posteriors_.data();
}

template <typename T>
void SerialScheduleEnsemble<T>::materialise_dense_posteriors(
    ensemble_detail::MemberMask128 member_mask) const {
    if ((dense_posterior_i16_ == nullptr && dense_posterior_i8_ == nullptr) ||
        pcm_->bit_count == 0) {
        return;
    }
    // A tail row (compact_final_tail) lies past the mask's capacity at 127
    // and 128 members; member_posterior_data() converts it row by row.
    const size_t stored_members = std::min(
        dequantised_valid_.size(), ensemble_detail::MemberMask128::kCapacity);
    if (!(member_mask &
          ~ensemble_detail::MemberMask128::all(stored_members)).empty()) {
        LDPC_THROW("integer serial-ensemble conversion exceeds stored posterior rows");
    }
    while (!member_mask.empty()) {
        const size_t member_id = member_mask.pop_first();
        if (dequantised_valid_[member_id] == 0U) {
            materialise_dense_row(member_id);
        }
    }
}

// One stored row's conversion, memoised in dequantised_valid_.
template <typename T>
void SerialScheduleEnsemble<T>::materialise_dense_row(size_t row) const {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    // The step is the source store's: the int16 format's configured width,
    // or the int8 store's resolved one. Both are exact powers of two.
    const T step = static_cast<T>(ensemble_simd::fixed_point_step(
        dense_posterior_i8_ != nullptr ? int8_frac_bits_
                                       : options_.message_frac_bits));
    const size_t base = row * bits;
    if (dense_posterior_i8_ != nullptr) {
        ensemble_simd::fixed_point_dequantise(
            dense_posterior_i8_ + row * dense_posterior_i8_stride_,
            dequantised_posteriors_.data() + base, bits, step,
            options_.backend_forced, options_.backend_cap);
    } else {
        ensemble_simd::fixed_point_dequantise(
            dense_posterior_i16_ + base,
            dequantised_posteriors_.data() + base, bits, step,
            options_.backend_forced, options_.backend_cap);
    }
    dequantised_valid_[row] = 1U;
}

// Resolve one member's hard-decision storage once. The alternative, asking
// member_posterior_data() inside the per-bit loop, costs two dependent loads
// (dense_view_active_ and pcm_->bit_count) per bit.
// Zero-syndrome shots never reach any of the callers: finalise_member_states
// answers them algebraically, so there is no zero-syndrome case to thread
// through here.
template <typename T>
typename SerialScheduleEnsemble<T>::MemberHardView
SerialScheduleEnsemble<T>::member_hard_view(size_t member_id) const {
    if (dense_view_active_) {
        if (compact_dense_view_active_) {
            const uint8_t* const packed =
                dense_hard_row_stride_ == 0
                    ? nullptr
                    : dense_hard_decisions_ +
                          member_id * dense_hard_row_stride_;
            return MemberHardView{
                nullptr, packed, nullptr};
        }
        return MemberHardView{nullptr, nullptr,
                              member_posterior_data(member_id)};
    }
    return MemberHardView{member_decoders_[member_id]->decoding.data(), nullptr,
                          nullptr};
}

// Publish one selected hard row without first materialising it in output_.
// Resolve the storage arm once, outside the bit loop: compact cross-shot rows
// are unpacked a byte at a time, scalar rows are one contiguous copy, and a
// dense posterior-only backend keeps the serial kernels' strict-sign rule.
template <typename T>
void SerialScheduleEnsemble<T>::unpack_member_hard(
    MemberHardView view,
    detail::MutableRowView physical_out) const {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    if (physical_out.size() != bits) {
        LDPC_THROW("selected physical output row has the wrong size");
    }
    if (view.published != nullptr) {
        std::copy_n(view.published, bits, physical_out.begin());
        return;
    }
    if (view.packed != nullptr) {
        detail::expand_packed_row(view.packed, physical_out.data(), bits);
        return;
    }
    for (size_t bit = 0; bit < bits; ++bit) {
        physical_out[bit] = static_cast<uint8_t>(
            bp::negative_sign(view.posterior[bit]) ? 1U : 0U);
    }
}

// Fold the selected member directly.
// Compact cross-shot state is
// already one little-endian packed bit row, so the setup-time adaptive plan
// selects CSR, sparse non-zero words, or the grouped-four dense traversal. A
// scalar published row (0/1 bytes) is packed into `pack_scratch` and takes
// the same plan when the plan is word-shaped; otherwise published and
// posterior sources retain their exact indexed CSR fold.
template <typename T>
void SerialScheduleEnsemble<T>::project_member_hard(
    MemberHardView view,
    detail::MutableRowView logical_out,
    std::span<uint8_t> pack_scratch) const {
    if (logical_out.size() !=
        static_cast<size_t>(logical_pcm_.check_count)) {
        LDPC_THROW("selected logical output row has the wrong size");
    }

    if (view.packed != nullptr && logical_projection_plan_) {
        logical_projection_plan_->project_bytes(view.packed, logical_out);
        return;
    }
    if (view.published != nullptr && !pack_scratch.empty() &&
        logical_projection_plan_) {
        logical_projection_plan_->project_unpacked(
            std::span<const uint8_t>(view.published,
                                     static_cast<size_t>(pcm_->bit_count)),
            pack_scratch, logical_out);
        return;
    }

    for (int logical = 0; logical < logical_pcm_.check_count; ++logical) {
        uint8_t parity = 0;
        const int begin =
            logical_pcm_.csr_ptr[static_cast<size_t>(logical)];
        const int end =
            logical_pcm_.csr_ptr[static_cast<size_t>(logical + 1)];
        if (view.published != nullptr) {
            for (int edge = begin; edge < end; ++edge) {
                const size_t bit = static_cast<size_t>(
                    logical_pcm_.csr_ind[static_cast<size_t>(edge)]);
                parity ^= view.published[bit] != 0U ? uint8_t{1}
                                                   : uint8_t{0};
            }
        } else if (view.packed != nullptr) {
            for (int edge = begin; edge < end; ++edge) {
                const size_t bit = static_cast<size_t>(
                    logical_pcm_.csr_ind[static_cast<size_t>(edge)]);
                parity ^= static_cast<uint8_t>(
                    (view.packed[bit >> 3U] >> (bit & 7U)) & uint8_t{1});
            }
        } else {
            for (int edge = begin; edge < end; ++edge) {
                const size_t bit = static_cast<size_t>(
                    logical_pcm_.csr_ind[static_cast<size_t>(edge)]);
                parity ^= static_cast<uint8_t>(
                    bp::negative_sign(view.posterior[bit]) ? 1U : 0U);
            }
        }
        logical_out[static_cast<size_t>(logical)] = parity;
    }
}

// Called only while a dense MemberHardView is installed.  This is the exact
// lifetime boundary that lets a compact retired row go straight to the
// caller: after this returns finalise_dense_member_states tears the view down.
template <typename T>
void SerialScheduleEnsemble<T>::publish_selected_output(
    bool zero_syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    const ensemble_detail::SelectedOutputPublication& publication) {
    if (!publication.active()) {
        return;
    }
    const bool selected_converged = last_converged_;
    if (publication.kind ==
        ensemble_detail::SelectedOutputKind::Physical) {
        const bool publish =
            selected_converged
                ? ensemble_detail::materialises_converged_output(output_policy)
                : ensemble_detail::materialises_failed_output(output_policy);
        if (!publish) {
            return;
        }
        if (publication.row.size() !=
            static_cast<size_t>(pcm_->bit_count)) {
            LDPC_THROW("selected physical output row has the wrong size");
        }
        if (zero_syndrome) {
            std::fill(publication.row.begin(), publication.row.end(), 0U);
        } else {
            const size_t selected =
                last_selected_member_ >= 0
                    ? static_cast<size_t>(last_selected_member_)
                    : size_t{0};
            unpack_member_hard(member_hard_view(selected), publication.row);
        }
        if (options_.collect_statistics) {
            ++counters_.physical_output_rows_materialised;
        }
        return;
    }
    if (!selected_converged &&
        !publication.publish_failed_logical_output) {
        return;
    }
    if (publication.row.size() !=
        static_cast<size_t>(logical_pcm_.check_count)) {
        LDPC_THROW("selected logical output row has the wrong size");
    }
    if (zero_syndrome) {
        std::fill(publication.row.begin(), publication.row.end(), 0U);
        return;
    }
    const size_t selected =
        last_selected_member_ >= 0
            ? static_cast<size_t>(last_selected_member_)
            : size_t{0};
    project_member_hard(member_hard_view(selected), publication.row);
}

// The dense integer stores have positive power-of-two steps. Read
// the strict signs of the codes directly, including the int8 store's
// row stride. A word-shaped int8 projection uses the packed plan.
template <typename T>
void SerialScheduleEnsemble<T>::project_logical_row(size_t member_id) {
    const size_t observables = static_cast<size_t>(logical_pcm_.check_count);
    const detail::MutableRowView row(team_scores_.logical.data() + member_id * observables, observables);
    const auto pack = logical_pack_row(member_id);
    const auto fold = [&](const auto* codes) {
        for (size_t logical = 0; logical < observables; ++logical) {
            uint8_t parity = 0;
            for (int edge = logical_pcm_.csr_ptr[logical];
                 edge < logical_pcm_.csr_ptr[logical + 1U]; ++edge) {
                const auto bit = static_cast<size_t>(logical_pcm_.csr_ind[static_cast<size_t>(edge)]);
                parity ^= codes[bit] <= 0 ? uint8_t{1} : uint8_t{0};
            }
            row[logical] = parity;
        }
    };
    if (dense_view_active_ && !compact_dense_view_active_) {
        if (dense_posterior_i8_ != nullptr) {
            const auto* codes = dense_posterior_i8_ + member_id * dense_posterior_i8_stride_;
            if (!pack.empty() && logical_projection_plan_) {
                ensemble_simd::pack_nonpositive(codes, static_cast<size_t>(pcm_->bit_count), pack.data(),
                                                options_.backend_forced, options_.backend_cap);
                logical_projection_plan_->project_bytes(pack.data(), row);
            } else {
                fold(codes);
            }
            return;
        }
        if (dense_posterior_i16_ != nullptr) {
            fold(dense_posterior_i16_ + member_id * static_cast<size_t>(pcm_->bit_count));
            return;
        }
    }
    project_member_hard(member_hard_view(member_id), row, pack);
}

// The published member's logical row. Every caller projects the selected
// member (member zero on an explicitly non-converged bare-BP row), so one fold
// of that member's hard decision is the whole of the work. It runs inside the
// finaliser because a dense view is torn down when the finaliser returns, and
// the row waits in the member's staging slot, where publish_selected_logical()
// copies it. A winner the member team staged in path stays ready for
// publication.
template <typename T>
void SerialScheduleEnsemble<T>::stage_selected_logical(size_t member_id) {
    const uint64_t member_bit = uint64_t{1} << (member_id % 64U);
    uint64_t& ready = team_scores_.logical_ready[member_id / 64U];
    if (team_scores_.logical.empty() || (ready & member_bit) != 0) {
        return;
    }
    project_logical_row(member_id);
#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
    ensemble_seam::record_logical_projection(member_id, false);
#endif
    ready |= member_bit;
}

template <typename T>
double SerialScheduleEnsemble<T>::prior_nll_sum(
    size_t member_id) const noexcept {
    const double* const hard1 = softplus_tables_->hard1.data();
    const double* const hard0 = softplus_tables_->hard0.data();
    const MemberHardView view = member_hard_view(member_id);
    double score = 0.0;
    for (int bit = 0; bit < pcm_->bit_count; ++bit) {
        const size_t index = static_cast<size_t>(bit);
        score += view.value(index) != 0 ? hard1[index] : hard0[index];
    }
    return score;
}

// The integer rule's sum, over the set bits only. The scale of
// build_softplus_tables() keeps every subset sum inside int64, so the sum is
// exact and the order of the bits cannot move it. Each storage
// arm forms its decisions a block at a time in baseline code and walks the
// set positions with countr_zero, so no per-bit arm dispatch or branch runs:
//   * compact packed rows: one little-endian 64-bit word per 64 bits, the
//     padding bits of the last byte masked off;
//   * an int8/int16 dense block: the source codes' `v <= 0`, sixty-four at
//     a time through four of the convergence test's nonpositive_mask16
//     (SSE2, the x86-64 baseline; its scalar predicate elsewhere). The dequantised
//     value is the code times a positive power of two, so its strict sign is
//     the code's, and the memo is neither read nor filled here;
//   * a floating dense posterior: the same helper on the posterior;
//   * a scalar member's published bytes: nonzero by SWAR, eight to a word,
//     eight words to a 64-bit mask.
template <typename T>
long long SerialScheduleEnsemble<T>::prior_nll_sum_fixed(
    size_t member_id) const noexcept {
    const SoftplusPriorTables& tables = *softplus_tables_;
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    long long score = 0;
    if (bits == 0) {
        return score;
    }
    const auto add_set = [&](size_t first, uint64_t set) noexcept {
        for (; set != 0; set &= set - 1U) {
            score += tables.cost(first + static_cast<size_t>(std::countr_zero(set)));
        }
    };
    // Four sixteen-decision masks make one 64-bit word, so a sparse row
    // costs one zero test per 64 values.
    const auto add_nonpositive = [&](const auto* values) noexcept {
        size_t bit = 0;
        for (; bit + 64U <= bits; bit += 64U) {
            const auto* const block = values + bit;
            add_set(bit,
                    uint64_t{bp_detail::nonpositive_mask16(block)} |
                        uint64_t{bp_detail::nonpositive_mask16(block + 16)} << 16U |
                        uint64_t{bp_detail::nonpositive_mask16(block + 32)} << 32U |
                        uint64_t{bp_detail::nonpositive_mask16(block + 48)} << 48U);
        }
        for (; bit + 16U <= bits; bit += 16U) {
            add_set(bit, bp_detail::nonpositive_mask16(values + bit));
        }
        for (; bit < bits; ++bit) {
            if (bp::negative_sign(values[bit])) {
                score += tables.cost(bit);
            }
        }
    };
    if (dense_view_active_ && !compact_dense_view_active_) {
        const size_t row = member_id * bits;
        if (dense_posterior_i8_ != nullptr) {
            add_nonpositive(dense_posterior_i8_ +
                            member_id * dense_posterior_i8_stride_);
            return score;
        }
        if (dense_posterior_i16_ != nullptr) {
            add_nonpositive(dense_posterior_i16_ + row);
            return score;
        }
    }
    const MemberHardView view = member_hard_view(member_id);
    if (view.published != nullptr) {
        size_t bit = 0;
        if constexpr (std::endian::native == std::endian::little) {
            constexpr uint64_t kLow7 = 0x7F7F7F7F7F7F7F7FULL;
            constexpr uint64_t kHigh = 0x8080808080808080ULL;
            // Byte k's high bit, set iff byte k is nonzero (no carry leaves
            // a byte), gathered to bit k of the top byte by the multiply.
            constexpr uint64_t kGather = 0x0102040810204080ULL;
            const auto nonzero8 = [&](size_t first) noexcept {
                uint64_t word = 0;
                std::memcpy(&word, view.published + first, sizeof(word));
                const uint64_t nonzero = (((word & kLow7) + kLow7) | word) & kHigh;
                return ((nonzero >> 7U) * kGather) >> 56U;
            };
            for (; bit + 64U <= bits; bit += 64U) {
                uint64_t set = 0;
                for (size_t byte = 0; byte < 8U; ++byte) {
                    set |= nonzero8(bit + 8U * byte) << (8U * byte);
                }
                add_set(bit, set);
            }
            for (; bit + 8U <= bits; bit += 8U) {
                add_set(bit, nonzero8(bit));
            }
        }
        for (; bit < bits; ++bit) {
            if (view.published[bit] != 0) {
                score += tables.cost(bit);
            }
        }
    } else if (view.packed != nullptr) {
        const size_t bytes = (bits + 7U) / 8U;
        size_t byte = 0;
        if constexpr (std::endian::native == std::endian::little) {
            for (; byte * 8U + 64U <= bits; byte += 8U) {
                uint64_t word = 0;
                std::memcpy(&word, view.packed + byte, sizeof(word));
                add_set(byte * 8U, word);
            }
        }
        for (; byte < bytes; byte += 8U) {
            const size_t count = std::min<size_t>(8U, bytes - byte);
            uint64_t word = 0;
            for (size_t k = 0; k < count; ++k) {
                word |= static_cast<uint64_t>(view.packed[byte + k]) << (8U * k);
            }
            const size_t live = bits - byte * 8U;
            if (live < 64U) {
                word &= (uint64_t{1} << live) - 1U;
            }
            add_set(byte * 8U, word);
        }
    } else {
        add_nonpositive(view.posterior);
    }
    return score;
}

template <typename T>
bool SerialScheduleEnsemble<T>::prior_cost_less(
    std::span<const uint8_t> a, std::span<const uint8_t> b) const {
    if (!softplus_tables_) {
        LDPC_THROW("serial ensemble prior-NLL tables were not built");
    }
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    if (options_.score_arithmetic == SerialEnsembleScoreArithmetic::Integer) {
        // The bits on which the two agree cancel exactly.
        long long difference = 0;
        for (size_t bit = 0; bit < bits; ++bit) {
            const bool set = a[bit] != 0;
            if (set == (b[bit] != 0)) continue;
            const long long cost = softplus_tables_->cost(bit);
            difference += set ? cost : -cost;
        }
        return difference < 0;
    }
    const double* const hard1 = softplus_tables_->hard1.data();
    const double* const hard0 = softplus_tables_->hard0.data();
    double cost_a = 0.0;
    double cost_b = 0.0;
    for (size_t bit = 0; bit < bits; ++bit) {
        cost_a += a[bit] != 0 ? hard1[bit] : hard0[bit];
        cost_b += b[bit] != 0 ? hard1[bit] : hard0[bit];
    }
    return cost_a < cost_b;
}

template <typename T>
double SerialScheduleEnsemble<T>::prior_nll(size_t member_id) const {
    // Full independent Bernoulli negative log-likelihood in the fixed
    // bit order; removing the common constant would change exact ties, so
    // the full stable softplus is evaluated (through the per-bit tables
    // build_softplus_tables() fills with that same expression).
    if (!softplus_tables_) {
        LDPC_THROW("serial ensemble prior-NLL tables were not built");
    }
    const double score = prior_nll_sum(member_id);
    // One check after the loop: the same check: every
    // table entry is non-negative and finite (`max(x, 0) + log1p(exp(-|x|))`
    // over validated finite llrs), so `score` is monotone non-decreasing,
    // never NaN, and +inf is absorbing: a partial sum is non-finite iff the
    // final sum is. The additions themselves are unchanged, so the value and
    // the exact-tie ordering are bit-identical.
    if (!std::isfinite(score)) {
        LDPC_THROW("serial ensemble prior-NLL score overflowed");
    }
    return score;
}

// The member team's share of the finaliser: every converged member's
// prior-NLL sum is prior_nll_sum() computed whole by one worker, so no result
// depends on the partition; the master applies prior_nll()'s overflow check to
// the candidates only, where the serial tail applies it. The workers score
// independent slices and meet only at the join; a worker keeps its exception
// in its slot until then. Statistics counters are not touched here (the master
// increments them after the join), so the stage adds no shared counter write.
template <typename T>
void SerialScheduleEnsemble<T>::score_team_members(
    size_t worker,
    const ensemble_detail::TeamSync& team) noexcept {
    const size_t member_count = members_.size();
    const int bit_count = pcm_->bit_count;

    // Each converged member's posterior-finite flag and prior-NLL sum, one
    // member per iteration.
    const auto [first_member, last_member] =
        team.slice(static_cast<int>(member_count), static_cast<int>(worker));
    for (int member = first_member; member < last_member; ++member) {
        const size_t member_id = static_cast<size_t>(member);
        if (member_converged_[member_id] == 0 ||
            worker_exceptions_[worker]) {
            continue;
        }
        try {
            if (!softplus_tables_) {
                LDPC_THROW("serial ensemble prior-NLL tables were not built");
            }
            // An integer code times its step is finite by construction.
            unsigned finite = 1;
            if (!dense_posterior_i16_ && !dense_posterior_i8_) {
                const T* posterior = member_posterior_data(member_id);
                for (int bit = 0; bit < bit_count; ++bit) {
                    finite &= static_cast<unsigned>(std::isfinite(posterior[static_cast<size_t>(bit)]));
                }
            }
            team_scores_.finite[member_id] = static_cast<uint8_t>(finite);
            // The finaliser reads exactly one of these two slots. The
            // all-failed L2 denominators reuse the floating score slot
            // on a path this loop never enters.
            if (options_.score_arithmetic ==
                SerialEnsembleScoreArithmetic::Integer) {
                team_scores_.score_fixed[member_id] =
                    prior_nll_sum_fixed(member_id);
            } else {
                team_scores_.score[member_id] = prior_nll_sum(member_id);
            }
            // The logical projection, in the parallel member path.
            // This member's own hard decision, projected by the worker that
            // owns the member (packed in the member's own scratch row where
            // the plan is word-shaped), into that member's staging row. The
            // selection is a reduction over the whole team and is not known
            // here, so the projection is per
            // path and the finaliser copies the
            // winner's row.
            // Only converged members are staged, which is exactly the set the
            // selection can choose from on a shot whose team ran (a failed
            // shot never enters this stage; the finaliser stages its row).
            if (logical_publication_requested_ &&
                !team_scores_.logical.empty()) {
                project_logical_row(member_id);
#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
                ensemble_seam::record_logical_projection(member_id, true);
#endif
                // One atomic OR per staged member: the mask is read only
                // after the team joins, and this is the whole of the
                // cross-worker communication the staging needs.
                std::atomic_ref<uint64_t>(
                    team_scores_.logical_ready[member_id / 64U])
                    .fetch_or(uint64_t{1} << (member_id % 64U),
                              std::memory_order_relaxed);
            }
#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
            // Seam only; see ensemble_seam in the header. Inside the
            // worksharing loop: the thread it captures is the
            // team member that did this store.
            // The seam's subject is placement (which member, by which
            // thread, how many times), so it records whichever slot the
            // configured rule just stored. The value is exact for `Double`;
            // under `Integer` it is the int64 score widened, which is all a
            // placement record needs.
            ensemble_seam::record_team_score_write(
                member_id,
                options_.score_arithmetic ==
                        SerialEnsembleScoreArithmetic::Integer
                    ? static_cast<double>(team_scores_.score_fixed[member_id])
                    : team_scores_.score[member_id]);
#endif
        } catch (...) {
            worker_exceptions_[worker] = std::current_exception();
        }
    }

    // The repair consumes these denominators only on an all-failed shot.
    // A proof on any worker saves the scan. With BP still running a worker
    // may miss a late proof and compute an unused denominator, but it reads
    // only its own finished rows. A dense worker converts its failed
    // rows before this stage. Each norm keeps its fixed order over bits.
    bool all_members_failed = true;
    for (size_t member = 0; member < member_count; ++member) {
        const bool proved = team.live_rounds
            ? team.live_rounds[member].load(std::memory_order_relaxed) != std::numeric_limits<int>::max()
            : member_converged_[member] != 0;
        if (proved) {
            all_members_failed = false;
            break;
        }
    }
    if (all_members_failed) {
        const size_t consumed_members = options_.collect_statistics
            ? member_count
            : ensemble_detail::failure_posterior_member_count(
                  member_count, resolved_failure_aggregate());
        const size_t member_lo = static_cast<size_t>(first_member);
        const size_t member_hi = std::min(consumed_members, static_cast<size_t>(last_member));
        for (size_t member = member_lo; member < member_hi; ++member) {
            team_scores_.score[member] = serial_ensemble_l2_denominator(
                failure_posterior_data(member), bit_count);
        }
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::compute_failed_aggregate() {
    // The L2-normalised mean of members 0 and 1 (the whole cohort at M <= 2).
    // It stops at two because averaging three or more partially-propagated
    // posteriors from different serial schedules can demote part of the true
    // error support in an order-0 solve's growth order;
    // tests/ensembles/test_failed_aggregate_member_cap.py holds the cap. The
    // SECS row is built from the sums: Both publishes the first-two row and
    // its further rows [SECS | final first-two | all-member], the last two
    // the same mean over members 0 and 1's and over every member's final
    // posterior; Combined publishes the SECS row alone.
    const size_t aggregated_members =
        ensemble_detail::failed_aggregate_member_count(members_.size());
    const bool further_rows = ensemble_detail::has_further_failure_rows(
        members_.size(), resolved_failure_aggregate());
    const size_t bits = aggregate_llrs_.size();
    if (further_rows) {
        further_rows_llrs_.resize(3U * bits);
    }
    const bool cached = std::exchange(team_scores_.failed_l2_denominators_ready, false);
    const bool secs = secs_active();
    const bool write_secs = secs && !secs_deferred_;
    const auto* const sums = std::exchange(secs_shot_sums_, nullptr);
    if (write_secs && !sums) secs_sums_.resize(bits);

    // Resolve every view on the caller. An integer row can materialise on
    // first access. A worker receives only immutable pointers and norms.
    struct Term {
        const T* row;
        double norm;
    };
    const auto term = [&](size_t member, const T* row) {
        const double norm = cached && row == failure_posterior_data(member)
            ? team_scores_.score[member]
            : serial_ensemble_l2_denominator(row, pcm_->bit_count);
        if (!std::isfinite(norm)) {
            LDPC_THROW("serial ensemble member posterior norm is not finite");
        }
        return Term{row, norm};
    };
    std::array<Term, 2> first;
    std::array<Term, ensemble_detail::MemberMask128::kCapacity> final;
    for (size_t m = 0; m < aggregated_members; ++m) {
        first[m] = term(m, failure_posterior_data(m));
    }
    if (further_rows) {
        for (size_t m = 0; m < members_.size(); ++m) {
            const T* row = final_posterior_data(m);
            final[m] = m < aggregated_members && row == first[m].row ? first[m] : term(m, row);
        }
    }

    // Each bit keeps its ascending-member sum. The final first-two row
    // is a prefix of the all-member sum, before division by the count.
    const auto build = [&](size_t begin, size_t end) {
        if (begin == end) return;
        if (write_secs) {
            if (!sums) secs_sum_snapshots(bits, begin, end);
            const auto* deficits = sums ? sums : secs_sums_.data();
            T* row = further_rows ? further_rows_llrs_.data() : aggregate_llrs_.data();
            for (size_t b = begin; b < end; ++b) {
                row[b] = ensemble_detail::secs_value(
                    channel_llrs_[b], deficits[b], static_cast<int>(members_.size()));
            }
        }
        if (secs && !further_rows) return;

        double* const acc = aggregate_accumulator_.data();
        const auto add = [&](Term t) {
            if (t.norm == 0.0) return;
            if (t.norm < 0.0) {
                const double factor = ensemble_detail::l2_scaled_root_factor(t.norm);
                for (size_t b = begin; b < end; ++b) {
                    acc[b] += static_cast<double>(t.row[b]) * factor / -t.norm;
                }
            } else {
                for (size_t b = begin; b < end; ++b) {
                    acc[b] += static_cast<double>(t.row[b]) / t.norm;
                }
            }
        };
        const auto publish = [&](size_t count, T* row) {
            const double inverse = 1.0 / static_cast<double>(count);
            for (size_t b = begin; b < end; ++b) {
                const double value = acc[b] * inverse;
                if (!std::isfinite(value)) {
                    LDPC_THROW("serial ensemble aggregate LLR is not finite");
                }
                const T published = static_cast<T>(value);
                if (!std::isfinite(static_cast<double>(published))) {
                    LDPC_THROW("serial ensemble aggregate LLR is not representable");
                }
                row[b] = published;
            }
        };
        std::fill(acc + begin, acc + end, 0.0);
        for (size_t m = 0; m < aggregated_members; ++m) add(first[m]);
        publish(aggregated_members, aggregate_llrs_.data());
        if (further_rows) {
            if (first[0].row != final[0].row || first[1].row != final[1].row) {
                std::fill(acc + begin, acc + end, 0.0);
                for (size_t m = 0; m < aggregated_members; ++m) add(final[m]);
            }
            publish(aggregated_members, further_rows_llrs_.data() + bits);
            for (size_t m = aggregated_members; m < members_.size(); ++m) add(final[m]);
            publish(members_.size(), further_rows_llrs_.data() + 2U * bits);
        }
    };
#ifdef _OPENMP
    // The scoring stage leaves a clean exception slot per worker. Each
    // worker owns the same bit range in every output and scratch row.
    const int width = member_team_granted_;
    if (cached && further_rows && width > 1 && bits >= 256 &&
        static_cast<size_t>(width) <= worker_exceptions_.size()) {
        const auto fill = [&](int worker, const ensemble_detail::TeamSync& team) {
            const auto [begin, end] = team.slice(pcm_->bit_count, worker);
            try {
                build(static_cast<size_t>(begin), static_cast<size_t>(end));
            } catch (...) {
                worker_exceptions_[static_cast<size_t>(worker)] = std::current_exception();
            }
        };
        ensemble_detail::run_member_team(width, width, fill, static_cast<size_t>(width) > members_.size());
        for (const auto& error : worker_exceptions_) {
            if (error) std::rethrow_exception(error);
        }
        return;
    }
#endif
    build(0, bits);
}

template <typename T>
void SerialScheduleEnsemble<T>::publish_zero_syndrome_members() {
    member_decoders_.front()->publish_zero_syndrome_state();
    member_converged_.front() = 1;
    for (size_t member_id = 1; member_id < member_decoders_.size();
         ++member_id) {
        member_decoders_[member_id]->publish_zero_syndrome_status();
        member_converged_[member_id] = 1;
    }
}

// The vertical axis's lane-occupancy publisher: the sum over the int16 members
// that adopted the wave.
template <typename T>
void SerialScheduleEnsemble<T>::publish_vertical_wave_occupancy(
    const ensemble_simd::NodeLaneOccupancy& occupancy,
    const char* decline_reason) {
    if (!options_.collect_statistics) {
        return;
    }
    counters_.vertical_wave_lanes_issued = occupancy.issued;
    counters_.vertical_wave_lanes_live = occupancy.live;
    counters_.vertical_wave_lanes_padding = occupancy.padding;
    counters_.vertical_wave_lanes_degree_tail = occupancy.degree_tail;
    counters_.vertical_wave_decline_reason = decline_reason;
}

template <typename T>
void SerialScheduleEnsemble<T>::publish_maintained_member_backend(
    bool horizontal_edge_ran) noexcept {
    if (!horizontal_edge_ran) {
        return;
    }
    // A reusable worker clone accumulates provenance across all rows assigned
    // to it. A later shot that reaches no vector object must not erase an
    // earlier witness from the same call.
    const ensemble_detail::BackendWitness candidate = maintained_member_witness();
    if (candidate.width <= counters_.selected_vector_width) {
        return;
    }
    counters_.selected_backend = candidate.backend;
    counters_.selected_vector_width = candidate.width;
}

template <typename T>
ensemble_detail::BackendWitness
SerialScheduleEnsemble<T>::maintained_member_witness() noexcept {
    // The edge object is the one this build carries for T: at f32 the AVX2
    // body at eight lanes on x86-64 or the NEON body at four on AArch64; at
    // f64 the AVX2 body at four lanes or the NEON one at two.
    ensemble_detail::BackendWitness witness;
    witness.backend = bp_simd::horizontal_edge_backend() ==
                              runtime::CpuSimdBackend::Neon
                          ? SerialEnsembleBackend::Neon
                          : SerialEnsembleBackend::Avx2;
    witness.width = bp_simd::horizontal_edge_vector_width_for<T>();
    return witness;
}

#include "serial_ensemble_member_rounds.inc"

#include "serial_ensemble_finalise.inc"

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_SELECTION_TPP
