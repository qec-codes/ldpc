// serial_schedule_ensemble_state.inc
//
// The data members of SerialScheduleEnsemble<T>, in declaration order: the matrix and channel, the members and their
// decoders, the state of a shot and the scratch of the selection, the integer stores, the worker pools, and the records
// of a call.
//
// A fragment of serial_schedule_ensemble.hpp, included inside the class as its last members.

    // The layer plans of this ensemble's matrix, one per axis, built on first
    // use and shared const from there. Owner-scoped by construction: it lives
    // on the object that owns graph_storage_, so it can never outlive the
    // matrix it decomposes. Mutable so the const scoring paths may populate it.
    mutable axis_layering::AxisLayerPlanCache layer_plans_;

    detail::PcmGraphPtr graph_storage_;
    const PCM* pcm_ = nullptr;
    std::vector<T> channel_llrs_;
    bool allow_zero_syndrome_shortcut_ = true;
    // Counts the changes of channel_llrs_; a clone holds its source's count.
    uint64_t channel_version_ = 0;
    // Null on the one-member bypass, which never scores candidates. Built for
    // every object that owns a member set, one member included. Every clone
    // constructor must carry this over from its source;
    // prior_nll rejects a missing table.
    std::shared_ptr<SoftplusPriorTables> softplus_tables_;
    std::vector<SerialEnsembleMember> members_;
    SerialEnsembleOptions<T> options_;
    // Only one of direct_decoder_, integer_lane_ and member_decoders_ is
    // populated. An integer store holds one null slot per member
    // (build_member_decoders), so the size is still the member count.
    std::unique_ptr<BpDecoder<T>> direct_decoder_;
    std::vector<std::unique_ptr<BpDecoder<T>>> member_decoders_;
    // The one-member integer delegate
    // (serial_ensemble_integer_lane.hpp), its single-shot syndrome row, and
    // its last posterior at T, dequantised on first read after a decode.
    using IntegerLane = ensemble_detail::IntegerLane<BpSimdDecoder>;
    std::unique_ptr<IntegerLane> integer_lane_;
    // False for a repair pipeline's store.
    bool integer_lane_allowed_ = true;
    std::vector<uint8_t> integer_lane_syndrome_;
    std::vector<int> integer_lane_iterations_;
    mutable std::vector<T> integer_lane_llrs_;
    mutable bool integer_lane_llrs_current_ = false;
    // The lane's round-minimum plane row of its last single shot
    // (options_.llr_history = RoundMinimum; the int16 or the int8 lane's
    // codes) and whether that shot wrote it.
    std::vector<std::int16_t> integer_lane_plane_;
    std::vector<std::int8_t> integer_lane_plane8_;
    std::uint8_t integer_lane_plane_written_ = 0;

    std::vector<SerialScheduleFingerprint> fingerprints_;
    // Counts traces. `distinct_member_orders_` is the companion raw
    // descriptor count so the difference is visible.
    int effective_distinct_schedules_ = 0;
    int distinct_member_orders_ = 0;
    int explicit_duplicate_count_ = 0;

    std::vector<int> member_iterations_;
    std::vector<uint8_t> member_converged_;
    // The axis order of a cohort that mixes axes: its members with
    // the two axes spread evenly through the sequence, so every contiguous
    // block of it holds floor/ceil of each axis. The batch-one member team
    // deals it in contiguous blocks and the asynchronous member cohort cuts its
    // streams along it, so no worker carries only the costlier vertical
    // members. Empty for a single-axis cohort, which keeps member-id order
    // (sized by size_member_state()).
    std::vector<int> team_axis_order_;
    std::vector<int> candidate_ids_;
    // What a member team hands the serial finaliser tail (see
    // score_team_members()). `ready` is set only between a team stage and the
    // finaliser that consumes it; reset_last_state() clears it so a shot that
    // raised between the two cannot leave its scores behind.
    struct TeamScores {
        bool ready = false;
        // `score` is dual-use scratch. A successful shot stores
        // the converged members' prior-NLL sums. An all-failed L2 shot has no
        // candidate score to retain, so the resident member team stores its
        // independent exact member denominators in the same M doubles. The
        // ready bit belongs to one shot, is cleared by reset_last_state(), and
        // is consumed before compute_failed_aggregate() can throw.
        bool failed_l2_denominators_ready = false;
        std::vector<double> score;
        // The Integer rule's candidate scores, stored by the same worker in
        // the same loop. A separate vector because `score` is dual-use: an
        // all-failed L2 shot keeps its member denominators there.
        std::vector<long long> score_fixed;
        std::vector<uint8_t> finite;
        // The logical projection, done inside the team.
        //
        // A logical-only call publishes the selected member's correction
        // projected through the observable matrix. The selection is a reduction
        // over the whole team's scores, so it is not known until the team
        // joins; to project inside the parallel member path without a second
        // barrier, every converged member projects its own hard decision in the
        // worksharing loop that already scores it, and the finaliser copies the
        // winner's row.
        //
        // `logical` is [member][logical_pcm_.check_count]; `logical_ready` is
        // the bit set of members whose row this shot staged. The finaliser
        // stages the selected member's row the team did not
        // (stage_selected_logical(): a failed shot, a zero-syndrome shot, a
        // shot whose team never ran), into the same rows, which every worker
        // clone sizes too. A physical-output call on an observables-configured
        // decoder stages nothing. Both belong to one shot and are cleared by
        // reset_last_state().
        std::vector<uint8_t> logical;
        std::array<uint64_t, 2> logical_ready{};
    };
    TeamScores team_scores_;
    // The arrival cutoff's candidates for the shot the Float member team just
    // ran (`arrival_cutoff`): set after its join, consumed and cleared at the
    // top of finalise_member_states().
    ensemble_detail::MemberMask128 arrival_admitted_{};
    bool arrival_admitted_active_ = false;
    // The width the runtime granted the batch-one member team of the shot
    // run_path_parallel_shot() is running: every member team executor writes
    // it after its region (a thread limit, or a forked child's one-worker
    // regions, grants fewer threads than the call resolved); 0 where the shot
    // opened no team region. The call's path capacity record reads it.
    int member_team_granted_ = 0;
    // The layer-split member team's deal at one sub-thread width, built on the
    // first batch-one call at that width and retained (build_member_split()).
    // Team thread `w` runs member `w / width` as sub-thread `w % width`; its
    // rows in commuting wave `v` of that member's order are
    //   rows[ptr[i] .. ptr[i + 1]),  i = member_base[m] + v * width + t,
    // `scratch` holds each team thread's own pass-1 posterior cache,
    // `scratch_stride` values apart, and `parity` its folded row parities,
    // `parity_stride` bytes apart. Sub-thread `t` starts and closes the bits
    // [bits[t], bits[t + 1]). One barrier per member group
    // (core/detail/spin_wait.hpp).
    struct MemberSplit {
        int width = 0;
        std::vector<int> rows;
        std::vector<int> ptr;
        std::vector<int> member_base;
        std::vector<int> bits;
        std::vector<T> scratch;
        std::size_t scratch_stride = 0;
        std::vector<std::uint8_t> parity;
        std::size_t parity_stride = 0;
        std::unique_ptr<detail::SpinBarrier[]> barriers;
    };
    // Indexed by width; empty slots are widths no call has asked for.
    std::vector<std::unique_ptr<MemberSplit>> member_splits_;
    // The gate's configuration clauses (resolve_member_split_shape()): the
    // clause that declines the split, or none, and the widest split the
    // geometry and the edge-row team ceiling admit. Reset by
    // set_backend_request(), which can change the members' edge object.
    struct MemberSplitShape {
        bool resolved = false;
        const char* decline = "";
        int max_width = 0;
    };
    MemberSplitShape member_split_shape_;
    void resolve_member_split_shape();
    void build_member_split(int width);
    std::vector<double> aggregate_accumulator_;
    std::vector<T> aggregate_llrs_;
    std::vector<T> further_rows_llrs_;  // a resolved Both's [SECS | final first-two | all-member] rows
    // the first-two row's history (options_.llr_history = RoundMinimum):
    // [member 0 | member 1] planes of bit_count values, empty when off. A
    // route that runs members 0 and 1 resets both records at its shot start
    // and folds each completed, unconverged round of either into its own
    // plane (fold_first_two_history), the member's own thread on the team,
    // so no two writers share a plane. finalise_member_states() also clears
    // the records on its way out, so no plane outlives the shot that folded
    // it, whichever route finalises next.
    std::vector<T> history_rows_;
    // Two records, or one per member under options_.member_repair_rows.
    std::vector<LlrHistory<T>> history_;
    // options_.member_repair_rows: [member][bit] hand-off rows of the last
    // failed shot, copied at finalisation (member_repair_row()).
    std::vector<T> member_repair_rows_;
    bool first_two_history() const noexcept { return !history_rows_.empty(); }
    void reset_first_two_history() noexcept {
        if (!first_two_history()) {
            return;
        }
        const size_t bits = static_cast<size_t>(pcm_->bit_count);
        for (size_t member = 0; member < history_.size(); ++member) {
            history_[member].row = history_rows_.data() + member * bits;
            history_reset(history_[member], bits);
        }
    }
    void fold_first_two_history(size_t member, const T* posterior) noexcept {
        if (member < history_.size() && first_two_history()) {
            history_update(history_[member], posterior);
        }
    }
    // The int16 store's planes: [member 0 | member 1] int16 codes the
    // batch-one integer executors fold into (HorizontalBatchOutput::
    // history_rows), empty unless the option and the int16 store are both on.
    // After a call, adopt_int16_history() dequantises a member's codes into
    // its float plane (history_rows_, through the shared fixed-point entry the
    // posterior boundary uses: code x step, exact) and publishes the plane's
    // completed rounds, so failure_posterior_data() hands it over and every
    // member's posterior row stays the one the member published. The
    // cross-shot int16 tile hands its planes in the compact payload's kept
    // rows instead.
    std::vector<std::int16_t> history_codes_;
    // The int8 store's planes: [member 0 | member 1] int8 codes the
    // batch-one int8 executors fold after every round (int8_fold_history),
    // dequantised at the hand-off (adopt_int8_history) as the int8 posterior
    // boundary dequantises; empty unless the option and the int8 store are
    // both on.
    std::vector<std::int8_t> history_codes8_;
    void attach_int16_history(
        ensemble_simd::HorizontalBatchOutputI16& output) noexcept {
        reset_first_two_history();
        output.history_rows =
            history_codes_.empty() ? nullptr : history_codes_.data();
    }
    void adopt_int16_history(ensemble_simd::HorizontalBatchOutputI16& output) {
        if (output.history_rows == nullptr) {
            return;
        }
        output.history_rows = nullptr;
        const int members = static_cast<int>(members_.size());
        const size_t bits = static_cast<size_t>(pcm_->bit_count);
        const T step = static_cast<T>(
            ensemble_simd::fixed_point_step(options_.message_frac_bits));
        for (int member = 0; member < std::min(members, 2); ++member) {
            const size_t state = output.state_index(0, member, members);
            if (output.converged[state] != 0U || output.iterations[state] <= 0) {
                continue;
            }
            const size_t base = static_cast<size_t>(member) * bits;
            ensemble_simd::fixed_point_dequantise(
                history_codes_.data() + base, history_rows_.data() + base, bits,
                step, options_.backend_forced, options_.backend_cap);
            history_[static_cast<size_t>(member)].completed_rounds =
                output.iterations[state];
        }
    }
    // The SECS terms (ensemble_detail::secs_row). The batch-one
    // executors snapshot each member's round-s posterior into its row
    // (secs_snapshot_rows(); ensemble_detail::secs_snapshot) in the store's
    // own format: `secs_values_` (T) on a floating store, `secs_codes16_` /
    // `secs_codes8_` the int16 / int8 store's codes. Only a failed shot's
    // aggregate turns the rows into deficits (secs_sum_snapshots), so a shot
    // that converges never pays that arithmetic. A cross-shot finaliser
    // points `secs_shot_sums_` at its shot's summed row instead.
    // compute_failed_aggregate() turns either into the SECS row. `secs_sums_`
    // holds a batch-one shot's summed rows, and on the owner of a cross-shot
    // call the chunk's per-shot sums.
    std::vector<T> secs_values_;
    std::vector<std::int16_t> secs_codes16_;
    std::vector<std::int8_t> secs_codes8_;
    std::vector<std::int32_t> secs_sums_;
    const std::int32_t* secs_shot_sums_ = nullptr;
    bool secs_active() const noexcept {
        return ensemble_detail::secs_row(members_.size(), resolved_failure_aggregate());
    }
    // The SECS re-run of the cross-shot routes (f32/f64/int16 spans, any
    // axis, vertical int16, the asynchronous cohort). The pass adds no
    // round-s terms, so a shot that converges costs no sums row, no
    // bandwidth and no chunk price. Afterwards the chunk's failed shots (no
    // candidate) run every member again for secs_round() rounds through the
    // same backend, in groups of at most secs_rerun_group_shots(), whose
    // round-s terms fill a compact [group][bit] sums block; each failed
    // shot's SECS row is then written into its staged failure record.
    // Exact: a failed shot has no converged member at any round (under
    // K > 1 too: a shot with at least one converged member has a candidate
    // and is not failed), so no member retired before round s and its
    // round-s check found it unsatisfied, which is exactly what the re-run's
    // round s finds; every member's round-s state is a deterministic function
    // of the shot's syndrome and the member's graph, the same on every
    // executor, and the int32 deficit sums do not depend on the order.
    // The re-run's group bound: at most 256 shots, and no more than a group
    // whose rows fit a sixteenth of the chunk byte
    // budget. A per-call constant.
    size_t secs_rerun_group_shots() const noexcept;
    // What one re-run group holds, whatever the failure count: its compact
    // [group][bit] int32 sums (on the int8 store, its members' codes) and its
    // syndrome rows. Taken off the chunk byte budget (chunk_budget_bytes()),
    // so a chunk stays inside the budget when every shot fails.
    size_t secs_rerun_reservation_bytes() const noexcept;
    // The chunk byte budget the per-shot price divides: the option's budget
    // less the re-run's reservation.
    size_t chunk_budget_bytes() const noexcept;
    // Set on a finaliser clone only while a cross-shot pass under the re-run
    // finalises inside its backend call: compute_failed_aggregate() leaves
    // the SECS row for the re-run to write.
    bool secs_deferred_ = false;
    // The re-run group's syndrome rows (one group's, grow-only).
    std::vector<std::uint8_t> secs_rerun_syndromes_;
    // The int8 re-run's sums rows (one a worker) and its members' errors (one
    // a member), grow-only beside the syndrome rows.
    std::vector<std::int32_t> secs_rerun_sums_;
    std::vector<std::exception_ptr> secs_rerun_errors_;
    // The round whose end a member's terms are taken at.
    int secs_round() const noexcept {
        return ensemble_detail::secs_round(options_.bp.max_iterations);
    }
    // The members' snapshot rows in format S (T, or the integer store's
    // int16 / int8 codes), one row a member; null when SECS is off.
    template <typename S>
    S* secs_snapshot_rows() {
        secs_shot_sums_ = nullptr;
        if (!secs_active()) return nullptr;
        const size_t values = members_.size() * static_cast<size_t>(pcm_->bit_count);
        if constexpr (std::is_same_v<S, std::int8_t>) {
            secs_codes8_.resize(values);
            return secs_codes8_.data();
        } else if constexpr (std::is_same_v<S, std::int16_t>) {
            secs_codes16_.resize(values);
            return secs_codes16_.data();
        } else {
            static_assert(std::is_same_v<S, T>);
            secs_values_.resize(values);
            return secs_values_.data();
        }
    }
    // A failed batch-one shot's SECS sums: every member's deficits from its
    // snapshot, at the store's own scale (its prior codes and fractional bits
    // on an integer store). Integer sums do not depend on the order.
    void secs_sum_snapshots(size_t bits, size_t begin, size_t end) {
        auto* const sums = secs_sums_.data();
        std::fill(sums + begin, sums + end, 0);
        const auto add = [&](const auto& rows, const auto* prior, int fraction) {
            if (rows.size() != members_.size() * bits) {
                LDPC_THROW("serial ensemble secs row: no member terms were taken");
            }
            for (size_t member = 0; member < members_.size(); ++member) {
                ensemble_detail::secs_add_deficits(sums + begin, rows.data() + member * bits + begin,
                                                   prior + begin, end - begin, 1, fraction);
            }
        };
        if (int8_messages()) {
            add(secs_codes8_, channel_llrs_i8_.data(), int8_frac_bits_);
        } else if (int16_messages()) {
            add(secs_codes16_, channel_llrs_i16_.data(), options_.message_frac_bits);
        } else {
            add(secs_values_, channel_llrs_.data(), -1);
        }
    }
    // A batch-one SIMD route's SECS rows (its members' round-s snapshots), or
    // (`sums`: the scalar references, which add) the shot's cleared sums;
    // `codes`: the route's posteriors are int16 codes at message_frac_bits.
    template <class Output>
    void secs_attach(Output& output, bool codes = false, bool sums = false) {
        using Snapshot = std::remove_pointer_t<decltype(output.secs_posteriors)>;
        output.secs_fraction = codes ? options_.message_frac_bits : -1;
        output.secs_posteriors = sums ? nullptr : secs_snapshot_rows<Snapshot>();
        output.secs_sums = nullptr;
        if (sums && secs_active()) {
            secs_sums_.assign(static_cast<size_t>(pcm_->bit_count), 0);
            secs_shot_sums_ = output.secs_sums = secs_sums_.data();
        }
    }
    std::vector<uint8_t> output_;
    std::vector<uint8_t> logical_output_;
    // [member][8 x plan words]: the packed hard decision a published byte row
    // is projected from (project_member_hard), one row per member so the
    // member team's workers never share one. Sized with the staging rows,
    // and only where the observable plan is word-shaped (not CSR).
    std::vector<uint8_t> logical_pack_scratch_;

    // Non-owning member-major view used only while finalising one dense SIMD
    // shot. A zero-bit view legitimately has a null
    // pointer, so mode is stored separately.
    const T* dense_posterior_llrs_ = nullptr;
    bool dense_view_active_ = false;
    // Optional compact sibling of the dense view. The packed rows are the
    // SIMD comparison's hard decisions, one bit per code bit. Candidate
    // finiteness is carried separately because a successful member's dense
    // posterior row is not exported; failed members retain the
    // dense row for exact all-member aggregation.
    const uint8_t* dense_hard_decisions_ = nullptr;
    const uint8_t* dense_posterior_finite_ = nullptr;
    size_t dense_hard_row_stride_ = 0;
    bool compact_dense_view_active_ = false;

    PCM logical_pcm_;
    // Setup-time adaptive GF(2) projection plan used only by compact packed
    // hard rows.  It owns CSR, sparse-word or dense grouped-four state, is
    // immutable and shared by every TLS/finaliser clone; no worker multiplies
    // this configuration payload and no decode allocates projection scratch.
    std::shared_ptr<const detail::PackedLogicalProjectionPlan>
        logical_projection_plan_;
    bool logical_enabled_ = false;
    bool logical_only_ = false;

    bool last_converged_ = false;
    int last_iterations_ = 0;
    int last_selected_member_ = -1;
    SerialEnsembleAxis last_selected_axis_ =
        SerialEnsembleAxis::HorizontalChecks;
    int last_candidate_count_ = 0;
    ensemble_detail::MemberMask128 last_converged_member_mask_{};
    SerialEnsembleCounters counters_;
    bool accumulate_counters_ = false;
    // False on the worker clones of a multi-shot batch (the node-lane object
    // and the PathParallelLatency member team are batch-one devices). A clone
    // is reused across calls, so this flips between a batch of one and many:
    // read at use time.
    bool node_lane_allowed_ = true;

    // Grow-only, capped and prefix-activated (prepare_tls()). The cap is the
    // machine's worker budget (runtime::hardware_worker_budget()), frozen here
    // in a default member initialiser and never recomputed.
    runtime::WorkerPool<SerialScheduleEnsemble, detail::PoolRule> tls_pool_;
    std::vector<std::exception_ptr> worker_exceptions_;

    // Allocated lazily, by the cross-shot preparation (prepare_horizontal_simd)
    // and the vertical int16 route's.
    std::vector<int> horizontal_member_orders_;
    // R = 2 commuting-row pair plans of the orders above, handed to the
    // backend ABI beside them; empty on an any-axis member set, which has no
    // fused vertical body. Two ints per step
    // (decoders/bp/cpu/bp_row_pair_plan.hpp), one uniform stride, and empty
    // whenever no member has a single adjacent commuting pair, in which case
    // the ABI pointers stay null and every backend takes its ordinary row
    // loop, for the same bytes either way.
    std::vector<int> horizontal_member_pair_plan_;
    std::vector<int> horizontal_member_pair_steps_;
    size_t horizontal_member_pair_stride_ = 0;
    // Member visit order for the member-major backends (cross-shot, node
    // lane, vertical int16). Not an option: production leaves it empty, the
    // identity order, passed to the backend as nullptr. Only the C++ test seam
    // SerialEnsembleVisitOrderTestAccess fills it, so the route identity grid
    // can hold every published byte invariant under a reversed visit order.
    std::vector<int> horizontal_member_processing_order_;
    std::unique_ptr<ensemble_simd::HorizontalBatchScratch<T>> simd_scratch_;
    std::unique_ptr<ensemble_simd::HorizontalBatchOutput<T>> simd_output_;
    // The int16 message store's own state, allocated only when
    // `message_precision = Int16` is configured. A float-precision decoder
    // never looks at any of it: every vector below stays empty and every
    // owning pointer stays null, which is the
    // invariant to check.
    // `channel_llrs_i16_` is the quantised prior;
    // `fixed_point_plan_` carries the format and its Q0.15 normalisation
    // scale; the offset and clamp are the same controls in quantised steps.
    std::vector<std::int16_t> channel_llrs_i16_;
    ensemble_simd::FixedPointPlan fixed_point_plan_;
    std::int16_t quantised_min_sum_offset_ = 0;
    std::int16_t quantised_min_sum_clamp_ = 0;
    // The identical columns that the quantiser of either integer store ranks;
    // clones share them.
    std::shared_ptr<const ensemble_simd::detail::IdenticalColumnGroups> prior_columns_;
    // How many of the N channel priors clipped at the format's ceiling,
    // counted with the quantisation and republished into the counters of every
    // statistics-collecting call.
    uint64_t quantised_prior_saturations_ = 0;
    // What the rank-preserving quantiser did to the priors, republished
    // likewise.
    ensemble_simd::PriorRankReport prior_rank_report_;
    // See quantization_report(); empty until it is read.
    mutable std::optional<quantization::QuantizationReport> quantization_report_;
    std::unique_ptr<ensemble_simd::HorizontalBatchScratchI16> simd_scratch_i16_;
    std::unique_ptr<ensemble_simd::HorizontalBatchOutputI16> simd_output_i16_;
    // The integer member team's slabs: one posterior row and one c2b block per
    // member. Allocated on the first composed decode that declines the
    // node-lane geometry (a ShotParallel decoder never builds it) and
    // retained, so a steady latency decoder allocates exactly once.
    std::unique_ptr<ensemble_simd::HorizontalScalarMemberScratchI16>
        scalar_member_scratch_i16_;
    // The vertical integer route's own state: per-member wave layouts and
    // adoption decisions plus the two arms' working slabs, and the dense
    // [1][M][N] block both its executors publish into. Allocated only when
    // `vertical_int16_route()` holds, so a horizontal or float decoder keeps
    // two null pointers and never looks at either.
    std::unique_ptr<ensemble_simd::VerticalI16Scratch> vertical_i16_scratch_;
    ensemble_simd::VerticalWaveI16Shape vertical_i16_shape_;
    // The member-posterior boundary's staging buffer, one per finaliser
    // clone: a block of the ensemble's own type into which the int16 route
    // dequantises one shot's member rows before the shared float tail reads
    // them. Compact-only finalisers size it to [min(M,2)][N]; full dense and
    // int8 views keep [M][N]. A previous wider capacity is retained on shrink.
    //
    // The memo holds one validity byte per row. Each worker converts
    // the rows it owns for double scoring or the failure aggregate. Integer
    // scores and logical folds read the signs directly from the codes.
    //
    // `dense_posterior_i16_` is the source block the memo converts from, and
    // its lifetime is the dense view's: set by install_int16_dense_view() and
    // cleared with `dense_posterior_llrs_`. Null on every float route, which
    // is what makes the memo unreachable there.
    mutable std::vector<T> dequantised_posteriors_;
    mutable std::vector<uint8_t> dequantised_valid_;
    const std::int16_t* dense_posterior_i16_ = nullptr;
    // The int8 store's source block for the same memo; null on
    // every other route, exactly like its int16 sibling. Member m's row
    // starts at `dense_posterior_i8_ + m * dense_posterior_i8_stride_`.
    const std::int8_t* dense_posterior_i8_ = nullptr;
    size_t dense_posterior_i8_stride_ = 0;
    // The int8 member store's state. One row-permuted CSR per
    // member (row i of member m is original row order[i]; edge ids renumbered
    // member-privately, which the member-private message array makes
    // invisible), the quantised prior, the transform constants in the lane's
    // own terms, and the per-shot blocks the iteration works in: posteriors
    // (M x bits, the iteration's `dl`), messages (M x edges, its `cb`), the
    // permuted syndromes (M x checks), and the per-member iteration and
    // convergence records the dense finaliser reads.
    struct Int8MemberGraph {
        // A horizontal member: its row-permuted CSR (row i is original row
        // order[i]; edge ids renumbered member-privately).
        std::vector<int> csr_ptr;
        std::vector<int> csr_ind;
        // A vertical member: exactly the CSR and CSC of pcm[:, order];
        // rows canonical, column i is original column order[i], each row's
        // edges in ascending permuted column order (so the row-local edge
        // ids the K-slot tie-breaks read are the shipped lane's on the
        // permuted problem), the prior permuted with the columns. `csr_ptr`
        // above stays empty here (the row extents are the PCM's own);
        // `csr_ind` holds the permuted column ids. `view` is the EngineArgs
        // the direct family's exported vertical pieces read, pointing into
        // these arrays.
        std::vector<int> csc_ptr;
        std::vector<int> csc_ind;
        std::vector<std::int8_t> llr_q;
        bpsimd::EngineArgs<std::int8_t> view;
    };
    // The immutable part (the member graphs and the quantised prior, a
    // function of the matrix, the prior and the members) is built once by
    // the owner and shared, read-only, by every worker clone; the two spans
    // read it.
    struct Int8Geometry {
        std::vector<Int8MemberGraph> graphs;
        std::vector<std::int8_t> prior;
    };
    std::shared_ptr<Int8Geometry> int8_geometry_;
    std::span<const Int8MemberGraph> int8_member_graphs_;
    // The member set's axis (the validator admits one axis per store): true
    // when every member is a bit-permutation member.
    bool int8_vertical_ = false;
    std::span<const std::int8_t> channel_llrs_i8_;
    // A vertical member's workspace for the direct family's vertical pieces,
    // one per member and per object: its `dl` is the member's posterior in the
    // permuted numbering.
    std::vector<bpsimd::VerticalWorkspace<std::int8_t>> int8_vertical_workspaces_;
    std::vector<std::int8_t> int8_posteriors_;
    std::vector<std::int8_t> int8_messages_;
    std::vector<uint8_t> int8_syndromes_;
    std::vector<int> int8_iterations_;
    std::vector<uint8_t> int8_converged_;
    std::int8_t int8_offset_q_ = 0;
    int32_t int8_norm_q15_ = 0;
    double int8_norm_f_ = 1.0;
    std::int8_t int8_mag_max_ = 127;
    int int8_frac_bits_ = 1;
    // The vector member kernel. The direct int8 lane's width-16
    // AVX-512 or width-8 AVX2 per-round entry where that lane's own selection
    // admits it at this shape and under this decoder's cap, the scalar iteration
    // otherwise. On a vector kernel every member's posterior is int32-staged
    // in `int8_posteriors32_` (M x bits; neither ISA has an 8-bit gather) and
    // narrowed (exactly, every value is clamped within +-127) into the int8
    // block at the member-posterior boundary; `int8_row_dl_` is the per-member
    // pass-one row cache (M x `int8_row_words_` dwords, the widest row rounded
    // up to 16). Both are disjoint by member, so the member team needs no
    // synchronisation it did not already have.
    bpsimd::LayeredSingleShotBackend int8_member_backend_ =
        bpsimd::LayeredSingleShotBackend::Scalar;
    std::vector<int32_t> int8_posteriors32_;
    std::vector<int32_t> int8_row_dl_;
    size_t int8_row_words_ = 0;
    // The vector member kernel's reach tally, one plain slot per member at a
    // cache-line stride, added once per member-round: a member is updated by
    // one worker at a time, so the team writes no shared counter and no two
    // members share a line.
    static constexpr size_t kInt8RowsVectorizedStride = 8;
    std::vector<uint64_t> int8_rows_vectorized_;
    // The node lane, the widest useful int8 object at batch one. The direct
    // family's own kernel puts edges of one row in the lanes and takes its
    // scalar row body below sixteen edges; this object puts sixteen rows of one
    // commuting wave in the lanes instead, and has no row-degree floor at all.
    // Adopted once per member set at preparation, on the shared node-lane
    // policy at the int8 clause pair; on a decline `int8_node_lane_reason_` is
    // what node_lane_decline_reason publishes and the per-member iteration above
    // runs. The scratch is per member, like the posterior staging beside it, so
    // the member team needs no synchronisation it did not already have.
    std::unique_ptr<ensemble_simd::HorizontalNodeLaneScratchI8>
        int8_node_lane_scratch_;
    bool int8_node_lane_ = false;
    const char* int8_node_lane_reason_ =
        ensemble_simd::kNodeLaneInt8StoreReason;
    // What the calibration found. `measured` is false until it runs and stays
    // false where it cannot (another precision, a declined geometry, the lever
    // off); `noisy` records that the repetitions disagreed by more than the
    // threshold, which is the loaded-host guard and a decline. Both
    // timings are kept whichever route won, because the margin
    // is what a reader needs.
    //
    // A clone inherits it. A worker clone re-runs
    // `prepare_int8()` for its own per-shot blocks, and re-timing there would
    // pay the calibration once per worker and let two workers of one batch
    // disagree about the route: byte-identically, but with a witness that
    // varies inside one call. The parent measures once and the clones take
    // its answer.
    struct Int8NodeLaneCalibration {
        uint64_t lane_ns = 0;
        uint64_t iteration_ns = 0;
        bool measured = false;
        bool noisy = false;
    };
    Int8NodeLaneCalibration int8_node_lane_calibration_;
    // How many times this decoder ran the micro-benchmark.
    // The owner sums its clones' counts into the published
    // route witness, so a caller can read that the parent
    // measured once and the clones took its answer: a
    // batch on eight workers publishes one.
    uint64_t int8_node_lane_calibrations_ = 0;
    // How many one-time preparations this decoder has performed, ever. Every
    // site that builds a layout, a scratch block or a memo exactly once
    // increments it, so a caller can ask the question the preparation
    // contract is about (did this call prepare anything) by reading it
    // twice. A warm decoder's second decode must not move it.
    mutable uint64_t preparations_ = 0;
    // The cross-shot (throughput-family) route: the same
    // route plan's cross-shot band (the direct family's inter-frame int8
    // engine, W shots in the lanes) run member-major: one engine decode of
    // the whole chunk per member, into a member-major posterior block plus
    // per-shot iteration/convergence records, then the shared finaliser per
    // shot. Both axes, and each in its own numbering: a horizontal member
    // rides the layered engine on the canonical graph with `row_order` = the
    // member's order, and a vertical member rides the vertical engine on the
    // permuted graph it already owns, which is the shipped vertical lane on
    // `pcm[:, order]`. `Scalar` means no vector object is
    // reachable: not compiled or capped away.
    runtime::SimdKernel int8_cross_shot_kernel_ = runtime::SimdKernel::Scalar;
    int int8_cross_shot_width_ = 1;
    Int8PosteriorBlock int8_batch_posteriors_;         // [member][shot][bit]
    std::vector<int> int8_batch_iters_;                // [member][shot]
    std::vector<uint8_t> int8_batch_converged_;        // [member][shot]
    std::vector<int> int8_batch_ids_;                  // nonzero shots, chunk-relative
    Int8PosteriorBlock int8_secs_posteriors_;          // secs: [member][shot][bit] at round s
    std::vector<int> int8_secs_ids_;                   // secs: the chunk's failed shots
    // The cohort's live per-shot cutoff for the member tasks; idle otherwise.
    ensemble_simd::AsyncCohortCutoffTable int8_cohort_cutoff_;
    std::vector<std::int8_t> int8_shot_rows_;          // vertical: one shot's M x bits gather
    // The round-minimum history of the member tasks (options_.llr_history =
    // RoundMinimum): members 0 and 1's engine planes of one chunk
    // ([member][shot][bit], in the engine's numbering), their written flags
    // ([member][shot]), and this worker's engine lane tile (width x bits).
    std::vector<std::int8_t> int8_batch_history_;
    std::vector<uint8_t> int8_batch_history_written_;
    std::vector<std::int8_t> int8_history_lanes_;
    // The worker's engine workspace for the member tasks it runs: sized to
    // the call's width before the call's first member region, kept with the
    // clone (copies arrive empty).
    bpsimd::InterframeWorkspace int8_engine_workspace_;
    // Any-axis state, allocated only when the member set contains a vertical
    // member (an all-horizontal decoder never reaches the any-axis entry,
    // which keeps it byte- and counter-identical). `horizontal_member_orders_`
    // is shared with the all-H path but laid out at `any_axis_order_stride_`
    // = max(check_count, bit_count) when vertical members are present.
    std::vector<uint8_t> any_axis_member_axes_;
    size_t any_axis_order_stride_ = 0;
    // The any-axis worker team, at the ensemble's own lane: an f64 ensemble
    // owns an f64 team, because its kernels take the ensemble's lane type. The
    // integer lanes never construct it (`any_axis_simd_eligible()` is false
    // there), so the alias resolves to the float32 team for them and is never
    // used.
    using AnyAxisScratch = ensemble_simd::AnyAxisBatchScratch<
        std::conditional_t<std::is_same_v<T, double>, double, float>>;
    std::unique_ptr<AnyAxisScratch> any_axis_scratch_;

    // Batch-one node-lane decisions are resolved during owner preparation.
    // Worker confinement is checked before routing; each admitted layout has
    // the same immutable geometry as that decision.
    bool node_lane_resolved_ = false;
    ensemble_simd::HorizontalNodeLanePolicyDecision node_lane_decision_;
    // Exactly one pair is ever live, keyed by the lane type and the message
    // store. An f32 float-store decoder allocates the f32 pair; an f64
    // float-store decoder allocates the f64 pair (the width-8 twin); an
    // Int16 decoder allocates the int16 pair, whose kernel
    // decodes in the message format and whose dense block is dequantised at
    // the member-posterior boundary before the shared float tail reads it,
    // and the Int16 store's node lane exists on the f32 lane only, so an
    // Int16-on-f64 decoder declines the route with
    // ensemble_simd::kNodeLaneF64Reason. The adoption decision, the layouts
    // and the shape are the same for every pair (the tiler is
    // precision-independent), so `node_lane_decision_` is one field for
    // all three.
    std::unique_ptr<ensemble_simd::HorizontalNodeLaneScratchF32>
        node_lane_scratch_;
    std::unique_ptr<ensemble_simd::HorizontalBatchOutputF32>
        node_lane_output_;
    std::unique_ptr<ensemble_simd::HorizontalNodeLaneScratchF64>
        node_lane_scratch_f64_;
    std::unique_ptr<ensemble_simd::HorizontalBatchOutputF64>
        node_lane_output_f64_;
    std::unique_ptr<ensemble_simd::HorizontalNodeLaneScratchI16>
        node_lane_scratch_i16_;
    std::unique_ptr<ensemble_simd::HorizontalBatchOutputI16>
        node_lane_output_i16_;
    std::vector<int> node_lane_member_orders_;
    // The selected member's posterior, republished from the dense backend
    // block so last_posterior_llrs() stays correct on this path (the scalar
    // member decoders are not run and hold stale state). Sized once when the
    // policy adopts; the flag is cleared by reset_last_state on every decode.
    std::vector<T> node_lane_selected_posterior_;
    bool node_lane_posterior_published_ = false;
    // Grow-only, capped and prefix-activated; see prepare_simd_finalisers().
    runtime::WorkerPool<SerialScheduleEnsemble, detail::PoolRule>
        finaliser_pool_;
    // Tile-local failure record, written by the finaliser clone that owns the
    // span and read by the owning batch after the backend returns. Chunk-local
    // shot ids, ascending within a worker; worker ids are handed ascending
    // tile ranges, so concatenating the clones in id order is ascending shot
    // order and the pair below stays the stable one the pipelines consume.
    // Only failed rows are stored.
    std::vector<size_t> chunk_failed_shots_;
    std::vector<T> chunk_failed_aggregate_;
    std::vector<size_t> simd_failure_shots_;
    // [failure][handoff_width()]: the aggregate, then its further rows.
    // Grows without a fill: the chunk merge writes every row it adds, the
    // clones' rows copied by the team once their staging passes
    // kParallelStagingCopyBytes.
    std::vector<T, ensemble_detail::DefaultInitAllocator<T>> batch_aggregate_llrs_;
    static constexpr size_t kParallelStagingCopyBytes = size_t{1} << 20U;
    // The width the call's stream team opened: the widest
    // report.effective_workers of the cross-shot chunks this call has run, 0
    // before the first. The staging copy and a pipeline's repair stage open no
    // wider: the OpenMP runtime ends the threads a narrower team leaves over
    // and starts new ones for the next wider team.
    int stream_team_width_ = 0;
    // The failure stage (StageOneBatchAccess::with_failure_stage):
    // while set, a batch on the cross-shot or int8 member-major driver hands
    // it the failure pair at each flush, and a batch on any other route
    // decodes nothing and sets `failure_stage_declined_`.
    void (*failure_stage_)(void*) = nullptr;
    void* failure_stage_context_ = nullptr;
    bool failure_stage_declined_ = false;
    // The call's zero-syndrome classification, produced by the validation pass
    // of the entry in flight and consumed by the Force floor, the Auto policy,
    // the cross-shot compaction, the backends and the finaliser. Call-scoped
    // exactly as `counters_` and `simd_failure_shots_` are, and shared with
    // the pipelines for the same reason: one owner, one answer. Grow-only.
    syndrome_detail::ZeroSyndromeClassification shot_class_;
    // Cold input scratch follows the existing owner data. Copies start empty.
    // `prevalidated_row_` is an owner's borrow of one row it knows is binary
    // and has classified (FlatBatchAccess::with_prepared_row): a single-shot
    // entry then does not walk it.
    syndrome_detail::ValidatedBatchMarker prevalidated_batch_;
    syndrome_detail::ValidatedRowMarker prevalidated_row_;
    size_t classification_input_scans_ = 0;
