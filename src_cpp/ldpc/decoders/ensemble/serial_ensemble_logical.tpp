// serial_ensemble_logical.tpp
//
// The observables of SerialScheduleEnsemble<T>: the packed projection of each
// member, the output of the selected one, decode_logical(), and the setters for
// the logical matrix, the logical-only output and the backend. Included only by
// serial_schedule_ensemble.hpp, whose symbols it uses.
//
// Every setter here must clear both worker pools: a clone made before the
// change would decode with the old configuration. A new setter follows the same
// pattern.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_LOGICAL_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_LOGICAL_TPP

namespace ldpc {

// The selected member's logical row, which this shot staged: a shot whose
// member team ran projected every converged member in the team
// (score_team_members()), any other had the published member projected by the
// finaliser (stage_selected_logical()).
template <typename T>
void SerialScheduleEnsemble<T>::publish_selected_logical(
    size_t member_id,
    detail::MutableRowView logical_out) const {
    const size_t observables = static_cast<size_t>(logical_pcm_.check_count);
    if (logical_out.size() != observables ||
        (team_scores_.logical_ready[member_id / 64U] >> (member_id % 64U) & 1U) == 0) {
        LDPC_THROW("the member's logical row is not staged or has another size");
    }
    const auto row = team_scores_.logical.begin() +
        static_cast<std::ptrdiff_t>(member_id * observables);
    std::copy(row, row + static_cast<std::ptrdiff_t>(observables),
              logical_out.begin());
}

template <typename T>
const std::vector<uint8_t>& SerialScheduleEnsemble<T>::decode_logical(
    const std::vector<uint8_t>& syndrome) {
    if (!logical_enabled_) {
        LDPC_THROW(kLogicalObservablesNotSetReason);
    }
    const auto prepared = prepare_syndrome(syndrome);
    const ensemble_detail::ShotSyndromeState state =
        prepared.nonzero
            ? ensemble_detail::ShotSyndromeState::Nonzero
            : ensemble_detail::ShotSyndromeState::Zero;
    // See decode(): same entry, same transition, same reason.
    release_priced_simd_scratch();
    return decode_logical_prevalidated(prepared.view, state);
}

template <typename T>
const std::vector<uint8_t>&
SerialScheduleEnsemble<T>::decode_logical_prevalidated(
    detail::SyndromeView syndrome,
    ensemble_detail::ShotSyndromeState state) {
    if (integer_lane_) {
        // The lane projects its own correction natively.
        return decode_integer_lane(syndrome, true, state);
    }
    // The call asks for logicals, so the member team may stage them in path.
    // Scoped: a throwing decode leaves nothing set behind, and
    // an ordinary physical `decode()` on this same decoder never enters here
    // and therefore never pays for a projection it would discard.
    const LogicalPublicationScope logical_scope(*this, true);
    const auto& correction = decode_prevalidated(
        syndrome, ensemble_detail::PhysicalOutputMaterialisation::None,
        state);
    // Read after the decode above, which clears the record on the way in.
    if (direct_decoder_) {
        return direct_decoder_->compute_logicals(correction);
    }
    // The selected member's row (member zero for the explicitly
    // non-converged bare-BP result), staged by this shot's finaliser or member
    // team.
    const size_t projected_member =
        last_selected_member_ >= 0
            ? static_cast<size_t>(last_selected_member_)
            : size_t{0};
    logical_output_.assign(static_cast<size_t>(logical_pcm_.check_count), 0);
    publish_selected_logical(projected_member,
                             detail::MutableRowView(logical_output_));
    return logical_output_;
}

template <typename T>
void SerialScheduleEnsemble<T>::set_logical_observables(
    const PCM& logical_pcm,
    bool enable_logical_only) {
    PCM canonical(logical_pcm.check_count, logical_pcm.bit_count,
                  logical_pcm.csr_ptr, logical_pcm.csr_ind);
    if (canonical.bit_count != pcm_->bit_count) {
        LDPC_THROW("logical observable bit_count does not match decoder");
    }
    if (canonical.check_count == 0) {
        clear_logical_observables();
        return;
    }
    // Prepare, then commit. Every allocation the new matrix needs, and the
    // delegate's own (strongly exception-safe) setter, run before this
    // ensemble installs anything, so a failure leaves the old configuration
    // whole; the commit below only moves and swaps. The staging rows (the
    // member team's in-path projection and the finaliser's selected row) are
    // M x logical_check_count bytes, and the packed-fold scratch one row of
    // plan words per member, allocated only where a multi-member finaliser
    // could use them: a one-member bypass has neither.
    const bool delegated = direct_decoder_ || integer_lane_;
    const auto observables = static_cast<size_t>(canonical.check_count);
    // Rows stay grow-only, as an assign keeps them: only growth allocates.
    std::vector<uint8_t> output;
    if (logical_output_.capacity() < observables) output.assign(observables, 0);
    const size_t staged = delegated ? 0 : members_.size() * observables;
    std::vector<uint8_t> staging;
    if (team_scores_.logical.capacity() < staged) staging.assign(staged, 0);
    std::shared_ptr<const detail::PackedLogicalProjectionPlan> projection;
    if (!delegated) {
        projection = std::make_shared<const detail::PackedLogicalProjectionPlan>(
            detail::PackedLogicalProjectionPlan::build(
                canonical, detail::PackedLogicalProjectionMode::Auto,
                /*sparse_columns=*/true));
    }
    const size_t packed = logical_pack_bytes(projection.get(), members_.size());
    std::vector<uint8_t> pack_scratch;
    if (logical_pack_scratch_.capacity() < packed) {
        pack_scratch.assign(packed, 0);
    }
    if (direct_decoder_) {
        direct_decoder_->set_logical_observables(canonical, enable_logical_only);
    }
    if (integer_lane_) {
        integer_lane_->visit([&](auto& lane) {
            lane.set_logical_observables(canonical, enable_logical_only);
        });
    }
    logical_pcm_ = std::move(canonical);
    logical_enabled_ = true;
    logical_only_ = enable_logical_only;
    if (output.empty()) logical_output_.assign(observables, 0); else logical_output_.swap(output);
    if (delegated) {
        std::vector<uint8_t>().swap(team_scores_.logical);
    } else if (staging.empty()) {
        team_scores_.logical.assign(staged, 0);
    } else {
        team_scores_.logical.swap(staging);
    }
    team_scores_.logical_ready = {};
    if (pack_scratch.empty()) {
        logical_pack_scratch_.assign(packed, 0);
    } else {
        logical_pack_scratch_.swap(pack_scratch);
    }
    logical_projection_plan_ = std::move(projection);
    // Multi-member projection is owned by the ensemble. Do not
    // replicate logical CSR state into every scalar BP member.
    tls_pool_.clear();
    finaliser_pool_.clear();
}

// The third member of the logical-mode setter family: like its siblings it
// forwards to `direct_decoder_` (whose setter bumps `config_version`) and
// drops the cached clones, so the one-member bypass and the built clones
// cannot disagree with the ensemble's mode.
template <typename T>
void SerialScheduleEnsemble<T>::set_logical_only(bool enabled) {
    if (logical_only_ == enabled) {
        return;
    }
    logical_only_ = enabled;
    if (direct_decoder_) {
        direct_decoder_->set_logical_only(enabled);
    }
    if (integer_lane_) {
        integer_lane_->visit(
            [&](auto& lane) { lane.set_logical_only(enabled); });
    }
    tls_pool_.clear();
    finaliser_pool_.clear();
}

// The `backend=` cap. It reaches every route this ensemble
// can enter, and it does so by being re-baked: the cross-shot
// eligibility and width answers read `options_` on each call,
// the node-lane decision is cached and is therefore dropped and
// re-resolved, and each member decoder receives the new cap
// in place for its within-shot levers. The cached clone pools
// are cleared, as they are for a logical-mode change.
template <typename T>
void SerialScheduleEnsemble<T>::set_backend_request(const char* request) {
    bool forced = false;
    runtime::CpuSimdBackend cap = runtime::CpuSimdBackend::Avx512;
    if (!runtime::parse_backend_request(request, forced, cap)) {
        LDPC_THROW(
            "backend must be one of: 'auto', 'scalar', 'neon', 'avx2', 'avx512'");
    }
    if (forced == options_.backend_forced && cap == options_.backend_cap) {
        return;
    }
    // A cap this route cannot honour is refused.
    //
    // `backend='scalar'` on the int16 message store selects its scalar oracle
    // (int16_scalar_oracle()): the integer kernels every int16 vector object
    // is gated against, in the store's own message format. It is a route, and
    // the answer stays at the configured precision. Leaving a
    // scalar cap is the other direction: a configuration the oracle admitted
    // without `Force` owes the store's Force requirement again, in the
    // validator's sentence.
    if (int16_messages() &&
        ensemble_detail::kInt16Capabilities.requires_force(
            serial_ensemble_scalar_cap(forced, cap)) &&
        options_.simd_mode != SerialEnsembleSimdMode::Force) {
        LDPC_THROW(ensemble_detail::kInt16Capabilities.forced_simd_reason);
    }
    // A cap naming an object this build never compiled (an AVX-512-only
    // build asked for backend='avx2') leaves the store no route at all, and
    // is refused before it is stored.
    require_int16_cross_shot_reachable(forced, cap);
    validate_forced_float_simd_capability<T>(
        options_.message_precision, options_.simd_mode,
        std::any_of(members_.begin(), members_.end(),
                    [](const SerialEnsembleMember& member) {
                        return member.axis ==
                               SerialEnsembleAxis::VerticalBits;
                    }),
        forced, cap);
    const bool previous_forced = options_.backend_forced;
    const runtime::CpuSimdBackend previous_cap = options_.backend_cap;
    options_.backend_forced = forced;
    options_.backend_cap = cap;
    // The int8 store's member kernel is a preparation-time decision, so it is
    // re-selected under the new cap: `backend='scalar'` on an already-prepared
    // store keeps the scalar iteration. It runs first, so
    // a cap that leaves a forced store no
    // route is refused with the cap and the kernels the store had.
    if (!int8_member_graphs_.empty()) {
        try {
            select_int8_member_backend();
        } catch (...) {
            options_.backend_forced = previous_forced;
            options_.backend_cap = previous_cap;
            select_int8_member_backend(/*keep_calibration=*/true);
            throw;
        }
    }
    node_lane_resolved_ = false;
    node_lane_decision_ = ensemble_simd::HorizontalNodeLanePolicyDecision{};
    node_lane_scratch_.reset();
    node_lane_output_.reset();
    node_lane_scratch_f64_.reset();
    node_lane_output_f64_.reset();
    node_lane_scratch_i16_.reset();
    node_lane_output_i16_.reset();
    node_lane_member_orders_.clear();
    node_lane_member_orders_.shrink_to_fit();
    // The vertical int16 route is re-prepared, because its wave
    // arm is adopted at preparation time (once, at
    // configuration). This setter runs after the
    // constructor has already prepared that route, so a cap that arrives here
    // and only cleared state would leave the decision the uncapped preparation
    // made: a decoder built with `backend='avx2'` would keep running the
    // AVX-512 vertical wave. Preparation is idempotent and
    // reads the graph, the orders and the transform, so re-running it under
    // the new cap re-decides every member's arm and nothing else.
    if (vertical_i16_scratch_) {
        this->prepare_vertical_int16();
    }
    // The node-lane decision is re-resolved here, under the new cap, for the
    // same reason construction resolves it: it is a pure function of the
    // graph, the member orders and the options, so this setter is where its
    // inputs last change. The decode path and the prepared route readback
    // then only ever read the cache, and neither prepares nor allocates.
    if (!direct_decoder_ && !integer_lane_) {
        node_lane_decision();
    }
    // Each member keeps everything else it was configured with; only the cap
    // moves. Rebuilding them instead would silently drop whatever a later
    // setter had installed on them.
    const char* const name = forced ? runtime::backend_name(cap) : "auto";
    if (direct_decoder_) {
        direct_decoder_->set_backend_request(name);
    }
    if (integer_lane_) {
        integer_lane_->visit(
            [&](auto& lane) { lane.set_backend_request(name); });
    }
    for (auto& member : member_decoders_) {
        if (member) {
            member->set_backend_request(name);
        }
    }
    // The layer split's configuration clauses read the members' edge object.
    member_split_shape_ = {};
    tls_pool_.clear();
    finaliser_pool_.clear();
}

template <typename T>
void SerialScheduleEnsemble<T>::clear_logical_observables() {
    logical_pcm_ = PCM();
    logical_projection_plan_.reset();
    logical_enabled_ = false;
    logical_only_ = false;
    logical_output_.clear();
    team_scores_.logical.clear();
    team_scores_.logical.shrink_to_fit();
    team_scores_.logical_ready = {};
    std::vector<uint8_t>().swap(logical_pack_scratch_);
    if (direct_decoder_) {
        direct_decoder_->clear_logical_observables();
    }
    if (integer_lane_) {
        integer_lane_->visit(
            [](auto& lane) { lane.clear_logical_observables(); });
    }
    tls_pool_.clear();
    finaliser_pool_.clear();
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_LOGICAL_TPP
