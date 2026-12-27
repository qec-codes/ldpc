// serial_ensemble_finalise.inc
//
// The last step of a shot in SerialScheduleEnsemble<T>: finalise_member_states and finalise_dense_member_states, with
// the counts of wasted member rounds. Every executor, scalar or SIMD, selects its winner here and nowhere else.
//
// A fragment of serial_ensemble_selection.tpp, included inside namespace ldpc.

// The member-round waste sums. Sum this shot's executed member rounds and the
// part of them that fell strictly past the canonical cutoff, from the state
// the finaliser already holds. Called once per shot on the two paths that ran
// real rounds; the zero-syndrome path executed no rounds at all and would add
// zero to both sums.
template <typename T>
void SerialScheduleEnsemble<T>::accumulate_member_round_waste(
    int cutoff) noexcept {
    uint64_t total = 0;
    uint64_t post_cutoff = 0;
    for (size_t member_id = 0; member_id < members_.size(); ++member_id) {
        const int rounds = member_iterations_[member_id];
        if (rounds <= 0) {
            continue;
        }
        total += static_cast<uint64_t>(rounds);
        if (rounds > cutoff) {
            post_cutoff +=
                static_cast<uint64_t>(rounds - std::max(cutoff, 0));
        }
    }
    counters_.total_member_rounds += total;
    counters_.post_cutoff_member_rounds += post_cutoff;
}

template <typename T>
void SerialScheduleEnsemble<T>::finalise_member_states(
    [[maybe_unused]] detail::SyndromeView syndrome,
    bool zero_syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    bool stage_logical_row) {
    // Taken and cleared first, so a shot that throws below never hands the
    // admitted mask to the next one.
    const bool arrival_restrict = arrival_admitted_active_;
    arrival_admitted_active_ = false;
    // The first-two planes belong to this shot: cleared on the way out,
    // thrown or not, so a later shot whose route folds none reads its rows.
    const auto history_consumed = detail::ScopeExit(
        [this]() noexcept { reset_first_two_history(); });
    // The staged logical row is read only by a logical projection, and every
    // logical route decodes with PhysicalOutputMaterialisation::None; a call
    // that publishes the physical row (decode(): ConvergedOnly or All) does
    // not stage it, as an active flat-row publication already does not.
    const bool stage_logical =
        stage_logical_row &&
        (!ensemble_detail::materialises_converged_output(output_policy) ||
         logical_publication_requested_);
    ensemble_detail::MemberMask128 reported_mask;
    for (size_t member_id = 0; member_id < member_converged_.size();
         ++member_id) {
        if (member_converged_[member_id] != 0) {
            reported_mask.set(member_id);
        }
    }

    if (zero_syndrome) {
        const size_t count = members_.size();
        const auto valid_mask = ensemble_detail::MemberMask128::all(count);
        if (reported_mask != valid_mask) {
            ensemble_detail::throw_runtime_error(
                "zero-syndrome ensemble member did not publish convergence");
        }
        // Every member published the identical zero correction at iteration
        // zero. Its syndrome proof and NLL tie are algebraic, so avoid another
        // member/bit/check traversal and choose the lowest member ID directly.
        // The zero correction projects to the zero row, staged for member
        // zero, which every caller projects on this shot.
        if (stage_logical) {
            std::fill_n(team_scores_.logical.begin(),
                        static_cast<size_t>(logical_pcm_.check_count),
                        uint8_t{0});
            team_scores_.logical_ready[0] |= uint64_t{1};
        }
        last_converged_ = true;
        last_iterations_ = 0;
        last_selected_member_ = 0;
        last_selected_axis_ = members_.front().axis;
        last_candidate_count_ = valid_mask.count();
        last_converged_member_mask_ = valid_mask;
        if (options_.collect_statistics) {
            ++counters_.bp_success_shots;
        }
        return;
    }

#ifndef NDEBUG
    // Every member that reports convergence explains the syndrome. An
    // integer row is read as its codes: the check converts none.
    const bool dense = dense_view_active_ && !compact_dense_view_active_;
    for (size_t member = 0; member < members_.size(); ++member) {
        if (!reported_mask.test(member)) continue;
        const auto* const i16 = dense && dense_posterior_i16_
            ? dense_posterior_i16_ + member * static_cast<size_t>(pcm_->bit_count) : nullptr;
        const auto* const i8 = dense && dense_posterior_i8_
            ? dense_posterior_i8_ + member * dense_posterior_i8_stride_ : nullptr;
        const MemberHardView view = i16 || i8 ? MemberHardView{} : member_hard_view(member);
        for (size_t row = 0; row < static_cast<size_t>(pcm_->check_count); ++row) {
            unsigned parity = syndrome[row];
            for (int edge = pcm_->csr_ptr[row]; edge < pcm_->csr_ptr[row + 1U]; ++edge) {
                const auto bit = static_cast<size_t>(pcm_->csr_ind[static_cast<size_t>(edge)]);
                parity ^= i16 ? unsigned{i16[bit] <= 0} : i8 ? unsigned{i8[bit] <= 0} : view.value(bit);
            }
            if (parity != 0) {
                ensemble_detail::throw_runtime_error(
                    "a converged ensemble member does not explain the syndrome");
            }
        }
    }
#endif

    // A member team that ran score_team_members() published this shot's
    // candidate scores. They are consumed here: a shot that left them behind
    // would hand them to the next one.
    const bool team_scored = std::exchange(team_scores_.ready, false);
    auto proven_mask = reported_mask;
    // The arrival cutoff's candidates: the members whose proofs reached
    // the member team first (run_multi_member_path_parallel). The cutoff
    // below is then the K-th smallest of their rounds, so every admitted
    // member is a candidate.
    if (arrival_restrict) {
        proven_mask &= arrival_admitted_;
    }
    // Every other executor runs a shot's members in turn: its first K
    // arrivals are the first K proofs in (round, member id) order, whatever
    // order the executor ran them in, so every serial executor admits the
    // same members. A racing executor's admitted set already holds at most K.
    if (options_.arrival_cutoff) {
        proven_mask = ensemble_detail::first_arrivals(
            proven_mask, member_iterations_.data(), members_.size(),
            options_.correction_limit);
    }

    const int converged_count = proven_mask.count();
    if (converged_count == 0) {
        // A failing horizontal round publishes no hard row, and member zero's
        // is the one row of an unconverged member a failed shot reads.
        if (!dense_view_active_ &&
            members_[0].axis == SerialEnsembleAxis::HorizontalChecks) {
            member_decoders_[0]->publish_deferred_hard_row();
        }
        if (stage_logical) {
            // The bare-BP logical row of a failed shot projects member zero.
            stage_selected_logical(0);
        }
        compute_failed_aggregate();
        if (options_.member_repair_rows) {
            // Each member's own hand-off row, before the planes are released.
            const size_t bits = static_cast<size_t>(pcm_->bit_count);
            for (size_t member = 0; member < members_.size(); ++member) {
                const T* posterior = member_posterior_data(member);
                const T* row = member < history_.size() && first_two_history()
                                   ? history_handoff(history_[member], posterior)
                                   : posterior;
                std::copy(row, row + bits, member_repair_rows_.begin() +
                                               static_cast<std::ptrdiff_t>(member * bits));
            }
        }
        if (ensemble_detail::materialises_failed_output(output_policy)) {
            // BP-only callers receive member zero's explicitly non-converged
            // estimate, matching the base decoder convention. The composed
            // pipeline consumes aggregate_llrs_ instead and can skip this
            // output because LSD immediately overwrites the failed row.
            // One storage arm resolved for the whole row (a copy of a
            // member's published bytes on the scalar routes).
            unpack_member_hard(member_hard_view(0),
                               detail::MutableRowView(output_));
            if (options_.collect_statistics) {
                ++counters_.physical_output_rows_materialised;
            }
        }
        last_iterations_ = options_.bp.max_iterations;
        if (options_.collect_statistics) {
            ++counters_.all_members_failed_shots;
            // No member converged, so the canonical cutoff is the whole
            // budget and no round of any order could have been skipped.
            accumulate_member_round_waste(options_.bp.max_iterations);
        }
        return;
    }

    // The correction_limit-th smallest proven round, clamped to
    // max_iterations: the cutoff round
    // statistic in O(M) per shot.
    int cutoff = options_.bp.max_iterations;
    if (converged_count >= options_.correction_limit) {
        cutoff = members_.size() <= 64U
            ? ensemble_detail::select_cutoff_round(
                  proven_mask.low_word(), member_iterations_.data(),
                  members_.size(), options_.correction_limit,
                  options_.bp.max_iterations)
            : ensemble_detail::select_cutoff_round(
                  proven_mask, member_iterations_.data(), members_.size(),
                  options_.correction_limit, options_.bp.max_iterations);
    }

    for (size_t member_id = 0; member_id < members_.size(); ++member_id) {
        if (proven_mask.test(member_id) &&
            member_iterations_[member_id] <= cutoff) {
            candidate_ids_.push_back(static_cast<int>(member_id));
            last_converged_member_mask_.set(member_id);
        }
    }
#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
    // Seam only; see ensemble_seam in the header. Keyed by the shot's
    // syndrome, because a ShotParallel batch finalises on worker clones and
    // publishes no per-shot mask of its own.
    ensemble_seam::record_candidates(syndrome.data(), syndrome.size(),
                                     last_converged_member_mask_,
                                     candidate_ids_, cutoff);
#endif
    if (candidate_ids_.empty()) {
        ensemble_detail::throw_runtime_error(
            "serial ensemble cutoff discarded every proven candidate");
    }

    // Work after the canonical cutoff is semantically invisible. In
    // particular, a non-candidate member is permitted to overflow after the
    // round where K candidates were already available. Validate only eligible
    // posteriors here; the all-failed path validates the members its rows
    // read (failure_posterior_member_count: the first two, or every member
    // where the all-member row runs), and a member past them enters the SECS
    // row only through its clipped terms (a NaN term clips to -8).
    for (int candidate : candidate_ids_) {
        if (compact_dense_view_active_) {
            if (dense_posterior_finite_[static_cast<size_t>(candidate)] ==
                0U) {
                ensemble_detail::throw_runtime_error(
                    "serial ensemble candidate posterior is not finite");
            }
            continue;
        }
        if (team_scored) {
            if (team_scores_.finite[static_cast<size_t>(candidate)] == 0) {
                ensemble_detail::throw_runtime_error(
                    "serial ensemble candidate posterior is not finite");
            }
            continue;
        }
        if (dense_posterior_i8_ != nullptr || dense_posterior_i16_ != nullptr) {
            // An integer code times a power-of-two step: finite by
            // construction, so the row is neither scanned nor dequantised.
            continue;
        }
        const T* posterior =
            member_posterior_data(static_cast<size_t>(candidate));
        // Branch-free, so the leader's scan vectorises; any non-finite bit
        // throws the same exception.
        unsigned finite = 1;
        for (int bit = 0; bit < pcm_->bit_count; ++bit) {
            finite &= static_cast<unsigned>(
                std::isfinite(posterior[static_cast<size_t>(bit)]));
        }
        if (finite == 0) {
            ensemble_detail::throw_runtime_error(
                "serial ensemble candidate posterior is not finite");
        }
    }

    // The candidate's score: the team's stored sum under prior_nll()'s own
    // overflow check, or prior_nll() itself. Same double either way.
    const auto candidate_score = [&](int candidate) {
        if (!team_scored) {
            return prior_nll(static_cast<size_t>(candidate));
        }
        const double score =
            team_scores_.score[static_cast<size_t>(candidate)];
        if (!std::isfinite(score)) {
            ensemble_detail::throw_runtime_error(
                "serial ensemble prior-NLL score overflowed");
        }
        return score;
    };
    // The same argmin over the same candidates in the same ascending order;
    // only the arithmetic the two scores are compared in differs, and an
    // exact equality retains the lower ID under both.
    const auto candidate_score_fixed = [&](int candidate) {
        if (!softplus_tables_) {
            ensemble_detail::throw_runtime_error(
                "serial ensemble prior-NLL tables were not built");
        }
        return team_scored
            ? team_scores_.score_fixed[static_cast<size_t>(candidate)]
            : prior_nll_sum_fixed(static_cast<size_t>(candidate));
    };
    const auto lowest = [&](const auto& score_of) {
        int best = candidate_ids_.front();
        auto best_score = score_of(best);
        for (size_t index = 1; index < candidate_ids_.size(); ++index) {
            const int candidate = candidate_ids_[index];
            const auto score = score_of(candidate);
            // IDs are visited ascending, so exact equality retains the lower ID.
            if (score < best_score) {
                best = candidate;
                best_score = score;
            }
        }
        return best;
    };
    const int selected =
        options_.score_arithmetic == SerialEnsembleScoreArithmetic::Integer
            ? lowest(candidate_score_fixed)
            : lowest(candidate_score);
    if (stage_logical) {
        stage_selected_logical(static_cast<size_t>(selected));
    }
    if (ensemble_detail::materialises_converged_output(output_policy)) {
        // One storage arm resolved for the whole row: the member team's
        // winner is one copy of its published bytes.
        unpack_member_hard(member_hard_view(static_cast<size_t>(selected)),
                           detail::MutableRowView(output_));
        if (options_.collect_statistics) {
            ++counters_.physical_output_rows_materialised;
        }
    }
    last_converged_ = true;
    last_iterations_ = cutoff;
    last_selected_member_ = selected;
    last_selected_axis_ = members_[static_cast<size_t>(selected)].axis;
    last_candidate_count_ = static_cast<int>(candidate_ids_.size());
    if (options_.collect_statistics) {
        ++counters_.bp_success_shots;
        accumulate_member_round_waste(cutoff);
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::finalise_dense_member_states(
    detail::SyndromeView syndrome,
    const T* posterior_llrs,
    const int* iterations,
    const uint8_t* converged,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state,
    int score_workers,
    const uint8_t* compact_hard_decisions,
    const uint8_t* compact_posterior_finite,
    size_t compact_hard_row_stride,
    ensemble_detail::SelectedOutputPublication publication) {
    const bool zero = resolve_zero_syndrome(syndrome, state) &&
                      allow_zero_syndrome_shortcut_;
    const bool compact_dense_view = compact_posterior_finite != nullptr;
    const size_t packed_row_bytes =
        (static_cast<size_t>(pcm_->bit_count) + size_t{7}) / size_t{8};
    const size_t maximum_offset =
        static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    // Compact rows may be interleaved with other shots in the parent's
    // member-major plane. Validate the full addressable member extent before
    // installing the borrow; every row still contains packed_row_bytes.
    if (compact_dense_view &&
        (compact_hard_row_stride < packed_row_bytes ||
         (packed_row_bytes == 0 && compact_hard_row_stride != 0) ||
         (packed_row_bytes != 0 && compact_hard_decisions == nullptr) ||
         (members_.size() > 1U &&
          compact_hard_row_stride >
              (maximum_offset - packed_row_bytes) / (members_.size() - 1U)))) {
        LDPC_THROW("invalid compact serial-ensemble retirement payload");
    }
    if (compact_dense_view && score_workers > 1) {
        LDPC_THROW("compact serial-ensemble retirement does not support a scoring team");
    }
    // See run_multi_member: the clear serves the zero-syndrome path only.
    const bool publish_zero =
        zero && !publication.active() &&
        ensemble_detail::materialises_converged_output(output_policy);
    reset_last_state(publish_zero);
    if (publish_zero && options_.collect_statistics) {
        ++counters_.physical_output_rows_materialised;
    }
    // A finaliser clone's counters are not reduced into the parent: the owning
    // batch counts from the clones' `chunk_failed_shots_`.
    dense_view_active_ = true;
    dense_posterior_llrs_ = posterior_llrs;
    compact_dense_view_active_ = compact_dense_view;
    dense_hard_decisions_ = compact_hard_decisions;
    dense_posterior_finite_ = compact_posterior_finite;
    dense_hard_row_stride_ = compact_hard_row_stride;
    if (posterior_llrs == nullptr) {
        // A zero-syndrome shot installs no block; the memo must not be left
        // pointing at the previous shot's.
        dense_posterior_i16_ = nullptr;
        dense_posterior_i8_ = nullptr;
    }
    for (size_t member_id = 0; member_id < members_.size(); ++member_id) {
        member_iterations_[member_id] = iterations[member_id];
        member_converged_[member_id] = converged[member_id];
    }
    // The view ends with this shot, thrown or not.
    const auto release_view = detail::ScopeExit([this]() noexcept {
        dense_posterior_llrs_ = nullptr;
        dense_posterior_i16_ = nullptr;
        dense_posterior_i8_ = nullptr;
        dense_view_active_ = false;
        dense_hard_decisions_ = nullptr;
        dense_posterior_finite_ = nullptr;
        dense_hard_row_stride_ = 0;
        compact_dense_view_active_ = false;
    });
    // Truncated integer storage is legal only with the packed compact
    // payload. A dense scoring team can read every member and must refuse
    // the mismatch before opening a region or touching a missing row.
    if (!zero && !compact_dense_view &&
        (dense_posterior_i16_ != nullptr || dense_posterior_i8_ != nullptr) &&
        dequantised_valid_.size() != members_.size()) {
        LDPC_THROW("dense integer serial-ensemble view does not cover every member");
    }
#ifdef _OPENMP
    // The composed member-parallel route's finaliser: the node-lane team
    // has joined and published its dense block. The scoring takes the
    // same team width and the serial tail reads its scores
    // (score_team_members()). Zero shots are answered
    // algebraically; a caller inside a region gets the serial finaliser.
    // The team opens only with work to share: two or more rows to score
    // (the converged members) or to normalise (an all-failed L2 shot's
    // denominators): one row is the serial tail's own scan, the same calls
    // in the same order, without a fork and a join.
    ensemble_detail::MemberMask128 converged_mask;
    for (size_t member_id = 0; member_id < members_.size();
         ++member_id) {
        if (member_converged_[member_id] != 0) {
            converged_mask.set(member_id);
        }
    }
    const bool all_members_failed = converged_mask.empty();
    const size_t consumed_members =
        all_members_failed
            ? (options_.collect_statistics
                   ? members_.size()
                   : ensemble_detail::failure_posterior_member_count(
                         members_.size(), resolved_failure_aggregate()))
            : size_t{0};
    const bool shared_work = converged_mask.count() >= 2 ||
                             consumed_members >= 2;
    if (score_workers > 1 && !zero && shared_work &&
        omp_get_level() == 0) {
        // Each worker owns the same members for conversion, scoring
        // and norms. A successful integer shot scores and projects
        // straight from the codes under the integer rule. Other
        // single-reader scores convert on demand.
        const bool convert = (dense_posterior_i16_ || dense_posterior_i8_) &&
                             all_members_failed;
        const auto materialise_mask = ensemble_detail::MemberMask128::all(consumed_members);
        if (convert &&
            !(materialise_mask &
              ~ensemble_detail::MemberMask128::all(std::min(
                  dequantised_valid_.size(),
                  ensemble_detail::MemberMask128::kCapacity)))
                 .empty()) {
            LDPC_THROW("integer serial-ensemble conversion exceeds stored posterior rows");
        }
        const int conversion_members = static_cast<int>(members_.size());
        // Each worker needs only its own rows, and a conversion error
        // prevents publication at the join.
        std::atomic<bool> conversion_failed{false};
        worker_exceptions_.assign(
            static_cast<size_t>(score_workers), nullptr);
        const auto score_body = [&](int id, const ensemble_detail::TeamSync& team) {
            const size_t worker = static_cast<size_t>(id);
            if (convert) {
                const auto [first, last] = team.slice(conversion_members, id);
                using Mask = ensemble_detail::MemberMask128;
                try {
                    const auto owned = Mask::all(static_cast<size_t>(last)) &
                                       ~Mask::all(static_cast<size_t>(first));
                    materialise_dense_posteriors(materialise_mask & owned);
                } catch (...) {
                    worker_exceptions_[worker] = std::current_exception();
                    conversion_failed.store(true, std::memory_order_relaxed);
                }
            }
            if (!conversion_failed.load(std::memory_order_relaxed)) {
                score_team_members(worker, team);
            }
        };
        ensemble_detail::run_member_team(score_workers, score_workers, score_body);
        for (const auto& error : worker_exceptions_) {
            if (error) {
                std::rethrow_exception(error);
            }
        }
        team_scores_.ready = true;
        team_scores_.failed_l2_denominators_ready = all_members_failed;
    }
#else
    (void)score_workers;
#endif
    // An active flat-row publication owns the only selected-output write.
    // Suppress both decoder-owned staging rows and the staged logical row.
    finalise_member_states(
        syndrome, zero,
        publication.active()
            ? ensemble_detail::PhysicalOutputMaterialisation::None
            : output_policy,
        !publication.active());
    publish_selected_output(zero, output_policy, publication);
}
