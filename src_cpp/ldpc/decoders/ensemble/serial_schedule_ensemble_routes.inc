// serial_schedule_ensemble_routes.inc
//
// The private route members of SerialScheduleEnsemble<T>: the questions it asks of the route policy about its own
// shape, the one entry of a call, validation and classification, and the routes for the integer stores, for many shots
// and for one shot on a team.
//
// A fragment of serial_schedule_ensemble.hpp, included inside the class.

    // -----------------------------------------------------------------------
    // The route policy, asked with this ensemble's real shape
    // -----------------------------------------------------------------------

    // Does this decoder's `backend=` cap admit an ISA? `auto` admits every
    // one and lets the route policy choose.
    bool backend_allows(runtime::CpuSimdBackend wanted) const noexcept {
        return !options_.backend_forced ||
               runtime::backend_cap_allows(options_.backend_cap, wanted);
    }

    // One ensemble call's shape, as facts. Every field the route table reads
    // is filled from what this cohort really is (the member count, the
    // compacted shot count, the message store, the axis the members visit and
    // the objective the execution policy names), so the answer is about this
    // call and not about a placeholder. `layer_geometry` is supplied by the one route that has
    // tiled its layers (the node lane); every other route leaves it at the
    // struct's "not layered" default, which is the truth for a free
    // permutation cohort.
    runtime::KernelRequest kernel_request(
        std::size_t shots, runtime::KernelSchedule schedule) const noexcept {
        runtime::KernelRequest request;
        request.precision = int16_messages()
                                ? runtime::KernelPrecision::I16
                            : std::is_same_v<T, double>
                                ? runtime::KernelPrecision::F64
                                : runtime::KernelPrecision::F32;
        request.schedule = schedule;
        request.objective =
            options_.execution_policy ==
                    SerialEnsembleExecutionPolicy::PathParallelLatency
                ? runtime::KernelObjective::Latency
                : runtime::KernelObjective::Throughput;
        request.shots = shots;
        request.members = members_.size();
        // The max check degree is left unstated (zero). The one row that reads
        // it is the direct route's packed-record bound, which is a fact about
        // that engine's record and not about a cross-shot ensemble tile;
        // stating a number here that no row is entitled to read would be worse
        // than saying nothing.
        request.max_check_degree = 0U;
        request.forced = options_.backend_forced;
        request.forced_backend = options_.backend_cap;
        return request;
    }

    // The compiled cross-shot shapes for this instance's message store, so the
    // policy is offered the objects that really exist for it. The narrow
    // object's presence is asked of the build:
    // `kHorizontalVectorWidthAvx2*` is a number that exists in every
    // build, including one that compiled no AVX2 object at all, and answering
    // from it would let an AVX-512-only build resolve a W16 kernel whose dispatch
    // falls through to the W32 object, past the decoder's own cap.
    runtime::SimdKernelAvailability cross_shot_availability(
        std::size_t widest_width, std::size_t narrow_width,
        bool vertical) const noexcept {
        runtime::SimdKernelAvailability built;
        built.avx2_256 = narrow_width > 1U &&
                         ensemble_simd::serial_ensemble_avx2_objects_compiled();
        built.avx512_512 = widest_width > narrow_width;
        // The 128-bit object of this store on this axis, where the build has
        // one; on x86 there is none and the flag stays false.
        built.neon_128 =
            narrow_width > 1U &&
            ensemble_simd::serial_ensemble_neon_cross_shot_compiled(
                int16_messages() ? sizeof(std::int16_t) : sizeof(T),
                vertical);
        return runtime::resolve_kernel_availability(built);
    }
    bool horizontal_simd_eligible() const noexcept;

    // No int16 object reachable under a cap is a construction refusal:
    // outside a scalar cap the int16 store has no scalar
    // route, so a cap that strips every compiled vector object leaves none.
    // A scalar cap selects the store's scalar oracle instead and is admitted.
    // Asked with the same request and the same availability the resolver
    // itself uses, so the stored plan can never hold an
    // answer dispatch cannot honour, even in a single-object
    // build (resolve W16, dispatch W32).
    void require_int16_cross_shot_reachable(
        bool forced, runtime::CpuSimdBackend cap) const {
        if (!int16_messages() || serial_ensemble_scalar_cap(forced, cap)) {
            return;
        }
        runtime::KernelRequest probe =
            kernel_request(2U, runtime::KernelSchedule::Horizontal);
        probe.forced = forced;
        probe.forced_backend = cap;
        std::size_t narrow = 0;
        std::size_t widest = 0;
        cross_shot_widths(false, narrow, widest);
        if (runtime::select_simd_kernel(
                probe, cross_shot_availability(widest, narrow, false))
                .kernel == runtime::SimdKernel::Scalar) {
            LDPC_THROW(
                "no int16 serial-ensemble vector object is reachable under "
                "this backend cap on this build/CPU/process: "
                "backend='scalar' runs the int16 message store on its "
                "scalar oracle; otherwise widen the cap or use a float "
                "precision.");
        }
    }

    // One cross-shot worker's hot lane state for a team asked for `requested`
    // workers by a call of `active_shots` active shots, as the team rule
    // (ensemble_simd::horizontal_resolve_available_threads()) reads it: the
    // store's widest horizontal width x its bytes x (N + E), the quantity the
    // width rule's cache half prices, while those shots feed the
    // sibling-widened team min(requested, OpenMP max)
    // (ensemble_simd::horizontal_sibling_work_fits()); zero otherwise, and for
    // the int8 store, which keeps one worker per physical core. The shot
    // count is the caller's, never a classification an earlier call left on
    // the object, so a priced call (explain()) and the call it prices size
    // one team. Every site that resolves a call's cross-shot team passes this
    // value (the driver through HorizontalBatchInput::worker_hot_bytes),
    // so all of them admit or refuse the SMT siblings together.
    size_t cross_shot_worker_hot_bytes(int requested,
                                       size_t active_shots) const noexcept {
        if (pcm_ == nullptr || int8_messages()) {
            return 0U;
        }
        size_t narrow = 0;
        size_t widest = 0;
        cross_shot_widths(false, narrow, widest);
#ifdef _OPENMP
        const int team = std::max(1, std::min(requested, omp_get_max_threads()));
#else
        const int team = 1;
        (void)requested;
#endif
        if (!ensemble_simd::horizontal_sibling_work_fits(
                active_shots, static_cast<size_t>(team), widest)) {
            return 0U;
        }
        const size_t store =
            int16_messages() ? sizeof(std::int16_t) : sizeof(T);
        // The round-minimum tile, where kept, is one more posterior.
        const size_t bits = static_cast<size_t>(pcm_->bit_count);
        return widest * store *
               (bits + pcm_->csr_ind.size() + (first_two_history() ? bits : 0));
    }

    // The two candidate lane counts for one route and one message store. A
    // lane holds a shot, so the count is a register width over the store's
    // size, which is why the int16 route's pair is twice the float32 one's
    // and halving it for binary64 is the same rule.
    void cross_shot_widths(bool vertical, size_t& narrow,
                           size_t& widest) const noexcept {
        if (int16_messages()) {
            narrow = vertical
                         ? ensemble_simd::
                               vertical_cross_shot_i16_narrow_vector_width()
                         : ensemble_simd::horizontal_narrow_vector_width(
                               sizeof(std::int16_t));
            widest = vertical
                         ? ensemble_simd::
                               vertical_cross_shot_i16_widest_vector_width()
                         : ensemble_simd::horizontal_widest_vector_width(
                               sizeof(std::int16_t));
            return;
        }
        // A lane is a shot, and a double is twice a float, so the same two
        // registers hold half as many of them: the any-axis objects are W8 /
        // W16 at float32 and W4 / W8 at float64. The capability
        // probes below answer at float32's widths because the objects are
        // compiled and probed together; the halving
        // is the lane's own arithmetic.
        constexpr size_t kVerticalLaneDivisor =
            std::is_same_v<T, double> ? 2 : 1;
        narrow = vertical ? ensemble_simd::any_axis_selected_vector_width() /
                                kVerticalLaneDivisor
                 : ensemble_simd::horizontal_narrow_vector_width(sizeof(T));
        widest = vertical ? ensemble_simd::any_axis_widest_vector_width() /
                                kVerticalLaneDivisor
                          : ensemble_simd::horizontal_widest_vector_width(
                                sizeof(T));
    }

    // The L3 occupancy a cache clause charges for a call of `workers`
    // planned workers: the team the route's executor runs, which the
    // threads the OpenMP runtime makes available, the process's hardware
    // budget and the route's frozen pool cap (the TLS pool on the int8 store,
    // the finaliser pool elsewhere) decide, bounded by the most CPUs of the set one L3 domain
    // holds (runtime::workers_per_l3_domain). Where the domains cannot be
    // read, the whole team is charged to the one reported L3, the
    // conservative bound. Only the L3 multipliers read it; the supply and
    // members clauses keep the call's workers. `active_shots` is the call's,
    // for the team rule's work half.
    size_t cache_worker_count(size_t workers,
                              size_t active_shots) const noexcept {
        if (workers <= 1U) {
            return 1U;
        }
        const int requested = static_cast<int>(
            std::min<size_t>(workers, std::numeric_limits<int>::max()));
        const int team = std::min(
            ensemble_simd::horizontal_resolve_available_threads(
                requested,
                cross_shot_worker_hot_bytes(requested, active_shots)),
            runtime::hardware_worker_budget());
        const int pooled = int8_messages()
                               ? tls_pool_.target(workers, team)
                               : finaliser_pool_.target(workers, team);
        return runtime::workers_per_l3_domain(
            static_cast<size_t>(std::max(pooled, 1)));
    }

    // One entry point, one final answer. The route policy is asked first with
    // this call's real shape, and the supply-and-cache rule runs
    // inside that answer as a sub-rule of the wide row: it is consulted only
    // where the policy has already admitted the wide object, and it can only
    // decline. No caller narrows after this returns: the kernel
    // this hands back is the kernel that runs, and every width, byte model and
    // provenance number downstream is derived from it.
    runtime::SimdKernel resolve_cross_shot_kernel(
        size_t shots, int threads,
        runtime::KernelSchedule schedule) const noexcept {
        const bool vertical = schedule == runtime::KernelSchedule::Vertical;
        size_t narrow = 0;
        size_t widest = 0;
        cross_shot_widths(vertical, narrow, widest);
        const runtime::SimdKernel admitted =
            runtime::select_simd_kernel(
                kernel_request(shots, schedule),
                cross_shot_availability(widest, narrow, vertical))
                .kernel;
        if (admitted != runtime::SimdKernel::Avx512_512) {
            return admitted;
        }
        if (widest <= narrow) {
            // No wider object exists for this store; the policy's answer is
            // already the only one and there is nothing to price.
            return runtime::SimdKernel::Avx2_256;
        }
        // The cost sub-rule prices a widening against a narrower alternative,
        // and the int16 route has none that keeps the precision: the message
        // store is the cross-shot object, which is why its thin-batch scalar
        // floor is disabled too (see horizontal_force_below_active_lane_floor).
        // Its supply and members clauses therefore do not apply to that store.
        // The cache clause does, on both axes, and past it the narrower
        // register runs the same work faster. A build that compiled no AVX2
        // object keeps the table's answer: its sole W32 object is the only
        // one to run.
        const size_t workers = static_cast<size_t>(std::max(
            1, std::min(threads,
                        static_cast<int>(std::min<size_t>(
                            shots, std::numeric_limits<int>::max())))));
        if (int16_messages()) {
            if (!ensemble_simd::serial_ensemble_avx2_objects_compiled()) {
                return runtime::SimdKernel::Avx512_512;
            }
            const size_t l2 =
                ensemble_simd::horizontal_reported_l2_cache_bytes();
            if (vertical) {
                // The vertical tile: every worker of one L3 domain
                // (cache_worker_count) holds its width-32 tile, and the
                // domain's L3 plus those workers' own L2s must hold them with
                // the shared graph. The tile is the
                // arrays the kernel touches per worker
                // (serial_ensemble_vertical_i16_kernel.inc, records
                // in simd/serial_ensemble_backend_internal.hpp):
                // W x 2 bytes x (N + E + 8C + 2D) of lanes (posterior,
                // messages, eight [check][lane] summary fields
                // and two [D][lane] column temporaries)
                // plus a 4-byte decision mask per bit at width 32
                // (decision_bits_wide),
                // two 4-byte syndrome masks per check and eight
                // 2-byte template fields per check. The shared
                // graph is the CSR columns, the CSC rows and edge ids and
                // both pointer arrays, 4 (3E + C + N + 2) bytes. An unreported
                // L3 keeps the table's answer.
                const size_t l3 =
                    ensemble_simd::horizontal_reported_l3_cache_bytes();
                if (l3 == 0 || pcm_ == nullptr) {
                    return runtime::SimdKernel::Avx512_512;
                }
                const size_t bits = static_cast<size_t>(pcm_->bit_count);
                const size_t edges = pcm_->csr_ind.size();
                const size_t checks = static_cast<size_t>(pcm_->check_count);
                const size_t tile =
                    widest * sizeof(std::int16_t) *
                        (bits + edges + 8U * checks +
                         2U * max_column_degree()) +
                    bits * sizeof(std::uint32_t) +
                    2U * checks * sizeof(std::uint32_t) +
                    8U * checks * sizeof(std::int16_t);
                const size_t shared = 4U * (3U * edges + checks + bits + 2U);
                const size_t domain = cache_worker_count(workers, shots);
                return domain * tile + shared <= l3 + domain * l2
                           ? runtime::SimdKernel::Avx512_512
                           : runtime::SimdKernel::Avx2_256;
            }
            // Horizontally the float routes' clause (widen_cache_fits): one
            // worker's W x 2 bytes x (N + E) within kWidenCacheL2Multiple
            // reported L2s, or the domain's workers' within half the L3.
            const size_t lane_values =
                pcm_ == nullptr ? 0U
                                : static_cast<size_t>(pcm_->bit_count) +
                                      pcm_->csr_ind.size();
            return l2 != 0 &&
                           ensemble_simd::widen_cache_fits(
                               widest * sizeof(std::int16_t) * lane_values, l2,
                               ensemble_simd::horizontal_reported_l3_cache_bytes(),
                               cache_worker_count(workers, shots))
                       ? runtime::SimdKernel::Avx512_512
                       : runtime::SimdKernel::Avx2_256;
        }
        const size_t bits =
            pcm_ == nullptr ? 0U : static_cast<size_t>(pcm_->bit_count);
        const size_t edges = pcm_ == nullptr ? 0U : pcm_->csr_ind.size();
        // The members clause prices one worker's member-major pass; the
        // asynchronous cohort runs its members as worker streams instead. It
        // stays off where the cohort declines a mixed set (M <= T) and the
        // shot partition runs it: that call, too, is faster at the
        // cohort's width.
        const bool member_clause =
            options_.execution_policy !=
            SerialEnsembleExecutionPolicy::AsyncMemberCohort;
        size_t priced = narrow;
        if (vertical) {
            ensemble_simd::AnyAxisWidthPolicyInput priced_input;
            priced_input.nonzero_shots = shots;
            priced_input.worker_count = workers;
            priced_input.bit_count = bits;
            priced_input.edge_count = edges;
            priced_input.check_count =
                pcm_ == nullptr ? 0U
                                : static_cast<size_t>(pcm_->check_count);
            priced_input.max_column_degree = max_column_degree();
            priced_input.narrow_width = narrow;
            priced_input.widest_width = widest;
            priced_input.reported_l2_bytes =
                ensemble_simd::horizontal_reported_l2_cache_bytes();
            priced_input.reported_l3_bytes =
                ensemble_simd::horizontal_reported_l3_cache_bytes();
            priced_input.cache_worker_count = cache_worker_count(workers, shots);
            // The store this call really holds; see AnyAxisWidthPolicyInput.
            priced_input.scalar_bytes = sizeof(T);
            priced_input.member_clause = member_clause;
            priced_input.member_count = members_.size();
            priced = ensemble_simd::any_axis_resolve_vector_width(
                priced_input);
        } else {
            // The process-selected width is a floor on this route: where
            // a process-wide lever has already widened the
            // default, the call-level rule can only agree with it.
            const size_t selected =
                std::is_same_v<T, double>
                    ? ensemble_simd::horizontal_selected_vector_width_f64()
                    : ensemble_simd::horizontal_selected_vector_width();
            if (selected > narrow) {
                return runtime::SimdKernel::Avx512_512;
            }
            ensemble_simd::HorizontalWidthPolicyInput priced_input;
            priced_input.nonzero_shots = shots;
            priced_input.worker_count = workers;
            priced_input.bit_count = bits;
            priced_input.edge_count = edges;
            priced_input.scalar_bytes = sizeof(T);
            priced_input.narrow_width = narrow;
            priced_input.widest_width = widest;
            priced_input.reported_l2_bytes =
                ensemble_simd::horizontal_reported_l2_cache_bytes();
            priced_input.reported_l3_bytes =
                ensemble_simd::horizontal_reported_l3_cache_bytes();
            priced_input.cache_worker_count = cache_worker_count(workers, shots);
            priced_input.member_clause = member_clause;
            priced_input.member_count = members_.size();
            priced_input.min_chunk_nonzero_shots =
                member_clause &&
                        members_.size() <= ensemble_simd::kWidenMaxMembers
                    ? min_chunk_active_shots(workers)
                    : 0U;
            priced = ensemble_simd::horizontal_resolve_vector_width(
                priced_input);
        }
        return priced >= widest ? runtime::SimdKernel::Avx512_512
                                : runtime::SimdKernel::Avx2_256;
    }

    // The fewest active shots any non-tail active chunk of the classified
    // call holds, at the chunk kHorizontalSpanTargetTiles sizes for `workers`
    // under this call's floor order and byte budget: the per-chunk refill
    // pool the width rule's members half reads. Zero when nothing is active.
    size_t min_chunk_active_shots(size_t workers) const noexcept;

    // The lane count of the kernel the one entry point above returned. A
    // width is a register width divided by the store's size, so this is a
    // derivation of that answer and never a second opinion about it.
    size_t width_of_kernel(runtime::SimdKernel kernel,
                           bool vertical) const noexcept {
        size_t narrow = 0;
        size_t widest = 0;
        cross_shot_widths(vertical, narrow, widest);
        return kernel == runtime::SimdKernel::Avx512_512 ? widest : narrow;
    }

    // Lanes per cross-shot tile for this call at this instance's
    // scalar type. A lane holds one shot, so an f64 register
    // holds half as many as the f32 one at the same ISA (AVX2
    // 4 vs 8, AVX-512 8 vs 16), and the widest register the
    // runtime offers is only worth using where the batch fills
    // its lanes and its doubled hot state still fits the cache:
    // ensemble_simd::horizontal_resolve_vector_width() is that rule.
    //
    // `shots` is the call's compacted shot count (the classification's
    // non-zero total, which is what really occupies lanes, since a zero
    // syndrome never reaches a tile) and `threads` the team the resolver
    // asked for, clamped here. Every site that
    // prices tiles or publishes provenance
    // therefore resolves the same number from the same two inputs: the priced
    // width, the executed width and the reported width are one number by
    // construction.
    size_t resolve_cross_shot_width(size_t shots,
                                    int threads) const noexcept {
        return width_of_kernel(
            resolve_cross_shot_kernel(shots, threads,
                                      runtime::KernelSchedule::Horizontal),
            false);
    }

    // Lanes per cross-shot tile for this call on the any-axis route: the twin
    // of resolve_cross_shot_width() above, reading the vertical axis's own
    // width rule. Shots are the lanes on this route too, and a vertical
    // member's per-shot state is already lane-major, so widening is a lane
    // count while keeping one schedule; the vertical member holds eight
    // [check][lane] summary fields and two [D][lane] column temporaries on top
    // of the posterior and messages the horizontal rule prices, so the cache
    // half is asked about those bytes.
    //
    // The same two inputs every other site resolves a width from, for the same
    // reason: the priced width, the executed width and the reported width are
    // one number by construction.
    size_t resolve_any_axis_width(size_t shots, int threads) const noexcept {
        return width_of_kernel(
            resolve_cross_shot_kernel(shots, threads,
                                      runtime::KernelSchedule::Vertical),
            true);
    }
    // The same screen for a float32 or float64 member
    // set that contains at least one VerticalBits member (all-vertical or
    // mixed). The two predicates are mutually exclusive by construction, and
    // `cross_shot_simd_eligible()` is their union: the condition every
    // cross-shot dispatch site actually wants.
    bool any_axis_simd_eligible() const noexcept;
    // D, the widest CSC column, at least one. Sizes the vertical kernel's two
    // per-column temporaries and is charged by the any-axis byte model.
    size_t max_column_degree() const noexcept {
        return static_cast<size_t>(std::max(1, graph_storage_->max_col_degree()));
    }
    bool cross_shot_simd_eligible() const noexcept {
        return horizontal_simd_eligible() || any_axis_simd_eligible();
    }
    // The one validation-and-classification pass of a batch call: every public
    // batch entry (this class's two and both pipelines') calls this
    // instead of syndrome_detail::validate_batch, so the classification the
    // routes below read always belongs to the call in flight and the rows are
    // walked exactly once. Both overloads leave the answer in
    // `shot_class_`.
    syndrome_detail::PreparedRows<detail::SyndromeRowsView>
    validate_and_classify_batch(detail::SyndromeRowsView syndromes);
    syndrome_detail::PreparedRows<detail::NestedSyndromeRowsView>
    validate_and_classify_batch(
        const std::vector<std::vector<uint8_t>>& syndromes);
    // The boundary pass's own contribution to the one-scan observable, at the
    // point each route finishes resetting `counters_`.
    void publish_classification_scans() noexcept {
        if (options_.collect_statistics) {
            counters_.zero_classification_shot_scans +=
                classification_input_scans_;
        }
    }
    // The one classification site below a validated boundary: resolves what
    // the caller knows into the bool the routes need, counting the walk when
    // it has to perform one. Every classification of a syndrome row on a
    // decode path goes through here or through the validation pass.
    size_t active_shot_count(
        const syndrome_detail::ZeroSyndromeClassification& classification) const noexcept {
        return allow_zero_syndrome_shortcut_ ? classification.nonzero_count
                                            : classification.shot_count;
    }
    // Price and verify a chunk using the same prior-qualified activity as
    // lane compaction. Literal classification remains unchanged for telemetry.
    size_t active_shot_count(
        const syndrome_detail::ZeroSyndromeClassification& classification,
        size_t first, size_t count) const noexcept {
        if (!allow_zero_syndrome_shortcut_) {
            return count;
        }
        size_t active = 0;
        for (size_t local = 0; local < count; ++local) {
            active += classification.shot_is_nonzero[first + local] != 0U;
        }
        return active;
    }
    bool resolve_zero_syndrome(
        detail::SyndromeView syndrome,
        ensemble_detail::ShotSyndromeState state) noexcept;
    // The per-shot answer as this call's routes pass it on.
    static ensemble_detail::ShotSyndromeState shot_state(
        const syndrome_detail::ZeroSyndromeClassification& classification,
        size_t shot) noexcept {
        return classification.is_zero(shot)
                   ? ensemble_detail::ShotSyndromeState::Zero
                   : ensemble_detail::ShotSyndromeState::Nonzero;
    }
    // Applicability floor. True when this call cannot reach
    // ensemble_simd::kForcedActiveLaneFloor active (nonzero-syndrome) lanes,
    // in which case Force runs the scalar ensemble backend and reports the
    // shots in scalar_fallback_shots. Reads the boundary classification's
    // count, so it costs nothing beyond the comparison.
    // Not static: the integer message stores answer it by their measured
    // per-shot crossover (integer_per_shot_crossover()), and the int16 store
    // answers true on its scalar oracle, so the floor is answered per
    // decoder and not per classification. Both repair pipelines call it
    // through their ensemble, so one definition covers every route.
    bool horizontal_force_below_active_lane_floor(
        const syndrome_detail::ZeroSyndromeClassification& classification,
        int workers) const noexcept;
    // Takes the call's classification: the span
    // ladder re-prices every rung, and a per-rung O(shots x checks) scan would
    // make the mirror's cost grow with the ladder.
    ensemble_simd::HorizontalAutoPolicyDecision
    horizontal_auto_decision(
        detail::SyndromeRowsView syndromes,
        int num_threads,
        const syndrome_detail::ZeroSyndromeClassification& classification)
        const;
    void prepare_horizontal_simd();
    // Prepare the cross-shot storage selected by this configuration.  The
    // vertical Int16 route owns a distinct CSC/bit-order ABI and must never
    // be sent through prepare_horizontal_simd(); Float horizontal/any-axis
    // routes retain their eager-Force/lazy-Auto preparation rule.
    void ensure_selected_cross_shot_simd_prepared();
    // The vertical integer route. True when the message store is Int16 and
    // every member walks the bit axis. Asked in one place, for the same reason
    // int16_messages() is: the route, the preparation, the batch dispatch and
    // the counters must not be able to disagree about which family this
    // decoder belongs to.
    //
    // A mixed member set is not this route. There is no executor
    // that runs a horizontal and a vertical member of one set in one integer
    // call at batch one, so the validator
    // refuses the configuration.
    bool vertical_int16_route() const noexcept {
        if (!int16_messages() || members_.empty()) {
            return false;
        }
        for (const auto& member : members_) {
            if (member.axis != SerialEnsembleAxis::VerticalBits) {
                return false;
            }
        }
        return true;
    }
    // The cross-shot shape of that route, when it is reachable. The route
    // above has two: the batch-one one (the int16 vertical wave kernel, or the
    // integer scalar iteration where it declines) and this one, whose lane is a
    // shot.
    //
    // Construction has already required this object's capability. A batch of
    // one has no shots to spread across lanes and stays on the batch-one
    // route, as does a graph with a check of more edges than a word counts:
    // the tile keeps the place of a row's least edge in a word.
    bool vertical_int16_cross_shot_route(size_t shots) const noexcept {
        return vertical_int16_route() && shots > 1 &&
               graph_storage_->max_row_degree() <= ensemble_simd::kFixedPointMagnitudeMax &&
               ensemble_simd::vertical_cross_shot_i16_available();
    }
    // The int8 member store never enters the float cross-shot tile, and this
    // is where the repair pipelines' batch drivers ask, after they have
    // asked `int8_batch_route()`, which is the store's own engine and serves
    // them too. Reaching this predicate therefore means that engine
    // was not reachable for this call: fewer active shots than the store's
    // per-shot crossover, `simd_mode=Off`, or no vector int8 object under this
    // build, cap and graph. The per-shot
    // loop that runs instead decodes in int8 exactly as the store's
    // single-shot route does, and the float tile is never entered, because
    // answering an int8 request through it would publish a float ensemble's
    // bytes under the caller's `precision='i8'`.
    bool pipeline_int8_per_shot_route() noexcept {
        if (!int8_messages()) {
            return false;
        }
        if (options_.simd_mode == SerialEnsembleSimdMode::Force &&
            options_.collect_statistics) {
            counters_.auto_fallback_reason =
                ensemble_simd::kInt8StorePipelineNoCrossShotReason;
        }
        return true;
    }
    // Builds everything the vertical integer route needs: the member orders
    // at the any-axis stride, the processing order, the quantised prior and
    // transform, the dense output block, and one per-member wave adoption
    // decision. Called instead of prepare_horizontal_simd() at construction,
    // and again on every worker clone: a clone decodes its own shots, so it
    // needs its own scratch.
    void prepare_vertical_int16();
    // The batch-one vertical integer input view, built once and read by both
    // vertical integer executors; the sibling of batch_one_int16_input().
    ensemble_simd::VerticalBatchInputI16 vertical_int16_input(
        detail::SyndromeView syndrome,
        ensemble_detail::ShotSyndromeState state,
        int thread_count) const;
    void run_single_shot_vertical_int16(
        detail::SyndromeView syndrome,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state);
    void run_member_team_vertical_int16(
        detail::SyndromeView syndrome,
        int num_threads,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state);
    void publish_vertical_int16_report(
        const ensemble_simd::HorizontalBatchReport& report);
    // Is this decoder configured for the int16 message store? Asked in one
    // place so the route, the pricing and the counters cannot disagree.
    bool int16_messages() const noexcept {
        return options_.message_precision ==
               SerialEnsembleMessagePrecision::Int16;
    }
    // The int16 scalar oracle: the int16 store under a scalar cap (the
    // process's or this decoder's; serial_ensemble_scalar_cap()). Every call
    // then runs the scalar kernels each int16 vector object is gated against
    // and publishes Scalar with kInt16ScalarOracleReason: horizontal shots run
    // the member-major reference (run_horizontal_batch_scalar_i16) through the
    // per-shot loop, the member team its integer member kernel, and vertical
    // members the scalar vertical iteration.
    // Read on every call, so a later backend= change takes effect at once.
    bool int16_scalar_oracle() const noexcept {
        return int16_messages() &&
               serial_ensemble_scalar_cap(options_.backend_forced,
                                          options_.backend_cap);
    }
    // Is this decoder configured for the int8 member store? The
    // same single place, for the same reason.
    bool int8_messages() const noexcept {
        return options_.message_precision ==
               SerialEnsembleMessagePrecision::Int8;
    }
    // A multi-shot Int16 Force request means the widest route-specific
    // cross-shot object this process can really execute: AVX-512BW width 32
    // when compiled/runtime-usable, otherwise the AVX2 width 16. In
    // a build that also compiles the AVX2 object, width 32 also needs its hot
    // lane state to pass the cache clause in resolve_cross_shot_kernel, which
    // counts the call's `threads` per L3 domain.
    // Batch one requests its narrow latency geometry (the horizontal W16 tile
    // or the vertical wave). In an AVX-512-only build the
    // dispatcher uses the sole W32 horizontal object; ordinary
    // dual-object builds remain W16 here.
    // The check reads the mode itself: a call that Auto admits keeps the
    // narrow width.
    // The int16 route asks the same one entry point, so a cap honoured on the
    // float routes is honoured here. Its two candidate widths differ (the store
    // is two bytes, so a register holds twice as many shots) and its `Force`
    // mode keeps only the cost sub-rule's cache clause, but which object it
    // may enter is the table's answer like everyone else's.
    size_t forced_int16_batch_vector_width(
        size_t batch_size, int threads) const noexcept {
        if (!int16_messages() ||
            options_.simd_mode != SerialEnsembleSimdMode::Force) {
            return ensemble_simd::horizontal_narrow_vector_width(
                sizeof(std::int16_t));
        }
        const bool vertical = vertical_int16_route();
        return width_of_kernel(
            resolve_cross_shot_kernel(
                batch_size, threads,
                vertical ? runtime::KernelSchedule::Vertical
                         : runtime::KernelSchedule::Horizontal),
            vertical);
    }
    // Quantises the channel prior and the min-sum transform into the message
    // format, once, and records the prior saturations. Called from
    // prepare_horizontal_simd(); a float-precision decoder does nothing here.
    void build_fixed_point_state();
    // The int16 sibling of a cross-shot input: every pointer, dimension,
    // schedule and policy field copied across, with the quantised prior and
    // the quantised transform substituted. One function so the two views
    // cannot describe different calls.
    ensemble_simd::HorizontalBatchInputI16 make_int16_input(
        const ensemble_simd::HorizontalBatchInput<T>& source) const;
    // Installs one shot's message-format block as this object's dense
    // posterior view and returns the staging pointer the view will read.
    // stored_member_count == 0 preserves the full [M][N] contract. A compact
    // finaliser passes its first-two row count and all-member saturation sum;
    // no other truncated extent is accepted.
    // Nothing is converted here: every row is marked unconverted and the
    // conversion happens at first touch. The saturation tally, when
    // statistics are on, is taken over the whole block right
    // here: it is a property of what the kernel published,
    // whatever a reader asks for.
    const T* install_int16_dense_view(
        const std::int16_t* rows,
        uint64_t supplied_saturation_count = 0,
        bool saturation_count_supplied = false,
        size_t stored_member_count = 0);
    // Convert only the unconverted rows in the caller's slice. The
    // team joins these writes before the selection reads shared rows.
    void materialise_dense_posteriors(ensemble_detail::MemberMask128 member_mask) const;
    void materialise_dense_row(size_t row) const;
    // The entry transition for priced cross-shot storage, called by every
    // public entry (this class's and both pipelines') after validation and
    // before any per-call state grows: a priced team is admitted for the call
    // that runs it, so a team left resident by an earlier call must be handed
    // back or the ceiling stops being an admission gate.
    void release_priced_simd_scratch() noexcept {
        if (simd_scratch_) {
            ensemble_simd::horizontal_release_priced_scratch(*simd_scratch_);
        }
        if (simd_scratch_i16_) {
            ensemble_simd::horizontal_release_priced_scratch(
                *simd_scratch_i16_);
        }
        call_memory_ = {};
        call_memory_read_ = false;
    }
    // A batch entry's form. A call repeating the last batch's shots and width
    // keeps the team: the same call priced that team and nothing of this one
    // grows beside it, so a window's repeated inner calls rebuild nothing. The
    // cross-shot driver still hands back a team its call does not run
    // (release_foreign_worker_storage()).
    void release_priced_simd_scratch(size_t shots, int threads) noexcept {
        const bool repeat = shots == priced_entry_shots_ && threads == priced_entry_threads_;
        priced_entry_shots_ = shots;
        priced_entry_threads_ = threads;
        if (repeat) {
            call_memory_ = {};
            call_memory_read_ = false;
        } else {
            release_priced_simd_scratch();
        }
    }
    size_t priced_entry_shots_ = 0;
    int priced_entry_threads_ = -1;
    // The call's memory reading (`chunk_byte_budget = Throughput`). Taken at
    // most once per call, outside every OpenMP region: by
    // prepare_call_memory() at the batch entry when the batch exceeds c0, the
    // chunk the 192 MiB budget prices, or by admit_chunk_growth(); every chunk
    // consumer (the executor, the Auto mirror at each rung, the width rule,
    // the int8 store) resolves its chunk from this one value through
    // resolve_chunk(). Unknown on every other call, which resolves to c0. A
    // probed call first releases a retained chunk block above
    // max(c0 x price, cap_bytes) (the retention bound).
    void prepare_call_memory(size_t batch, int num_threads) noexcept;
    // The growth admission for a call prepare_call_memory() did not read: the
    // cross-shot and int8 executors call it with their c0 before they size
    // the chunk. When the call's chunk, min(batch, c0), is more than the
    // retained block already holds (chunk_block_shots_), it reads the
    // allowance (the call's one reading) and publishes it only when its
    // cap cannot hold that chunk, so a reading can shrink a call's chunk and
    // never grows it; every other call resolves exactly as an unread one.
    void admit_chunk_growth(size_t c0, size_t batch, bool staging) noexcept;
    // `staging`: the route stages failed rows, so a probed chunk also prices
    // the worst case of every shot failing (chunk_staging_price()). A probed
    // call's chunk block peaks at max(R, D): R is retained_chunk_bytes() on
    // entry, D the call's demand (optional planes at the size they take if
    // used), and release_chunk_group_to_grow() releases the block before any
    // producer runs when keeping it would hold more. D exceeds the chunk's
    // priced block bytes only by the shot-id lists and the int16 saturation
    // counts. The staging is the priced rows plus a
    // carry below flush_bytes, in vectors that grow geometrically.
    ensemble_simd::CallChunkResolution resolve_chunk(
        size_t c0, size_t batch, size_t width, size_t threads,
        size_t limit = std::numeric_limits<size_t>::max(),
        bool staging = true) const noexcept {
        return ensemble_simd::resolve_call_chunk(
            ensemble_simd::chunk_sizing_detail::saturating_add(
                chunk_price(), staging ? chunk_staging_price() : 0U),
            c0, batch, width, threads,
            ensemble_simd::kChunkStateCeilingBytes, limit,
            [this]() noexcept { return call_memory_; });
    }
    // The worst-case failure staging one shot of a chunk adds: its hand-off
    // row and shot id held twice while a chunk's failures are merged (the
    // finaliser's or worker's own record, then the owner's pair).
    size_t chunk_staging_price() const noexcept {
        return 2U * (handoff_width() * sizeof(T) + 2U * sizeof(size_t));
    }
    // Releases the failure staging (the owner's pair and every clone's
    // record): the repair pipelines call it when their call returns.
    void release_failure_staging() noexcept;
    // F for the current call: the failure-staging flush bound.
    size_t call_flush_bytes() const noexcept {
        return ensemble_simd::chunk_flush_bytes(call_memory_.known,
                                                call_memory_.bytes);
    }
    // F for the scalar stage one of a `batch`-shot call, which stages at most
    // 2 min(batch x r, F) for a hand-off row of r bytes: a call that has not
    // read memory reads it here (the call's one reading) when that worst case
    // exceeds kMaximumForcedChunkBytes, so a staging block that could not fit
    // an address-space or cgroup limit is sized from it. Every other call
    // (a smaller batch, one shot, a call that already read) reads nothing.
    size_t scalar_staging_flush_bytes(size_t batch) noexcept;
    // The resident bytes one shot of the chunk costs on this store's route:
    // the span stream's price at the stored posterior rows (plus the SECS
    // sums), or the int8 member-major block's.
    size_t chunk_price() const noexcept;
    // The retained chunk block (the span stream's outputs, the SECS sums, the
    // int8 member-major block, its SECS rows, its shot-id lists and the SECS
    // re-run's scratch, capacities) and its release.
    size_t retained_chunk_bytes() const noexcept;
    void release_chunk_block() noexcept;
    // The group rule, before any producer of a call runs. One plane of the
    // block: its capacity and what this call may size it to (an optional
    // plane, such as the SECS rows, at the size it takes if the call uses it).
    struct ChunkPlaneDemand {
        size_t capacity_bytes = 0;
        size_t demand_bytes = 0;
    };
    template <typename Plane>
    static ChunkPlaneDemand chunk_plane(const Plane& plane, size_t extent) noexcept {
        using Value = typename Plane::value_type;
        return {plane.capacity() * sizeof(Value),
                ensemble_simd::chunk_sizing_detail::saturating_multiply(extent, sizeof(Value))};
    }
    // Every plane releases its own storage before it grows, so keeping the
    // block holds at most the sum over planes of max(capacity, demand). When
    // that exceeds max(R, D) (R the retained block, D this call's demand)
    // the whole block is released first, so the block peaks at max(R, D).
    void release_chunk_group_to_grow(std::initializer_list<ChunkPlaneDemand> planes) noexcept;
    // The most shots one chunk may hold before the asynchronous cohort's
    // shared state would leave its cache ceiling; unbounded when the cohort
    // is not requested or declines for a reason the chunk cannot change.
    size_t cohort_chunk_limit(int thread_count,
                              size_t call_active_shots) const noexcept;
    runtime::ChunkMemoryAllowance call_memory_{};
    // Whether this call has read memory (prepare_call_memory() or
    // admit_chunk_growth()), and the shots the retained chunk block holds:
    // set where an executor grows the block, cleared with it.
    bool call_memory_read_ = false;
    size_t chunk_block_shots_ = 0;
    // Evaluates the node-lane adoption policy once (building the layouts when
    // it adopts) and caches it; never throws out of the decode path (a
    // construction failure is a decline). A function of per-object constants
    // only: batch-one confinement is checked in run_multi_member_node_lane().
    const ensemble_simd::HorizontalNodeLanePolicyDecision&
    node_lane_decision();
    // Stable decline reason for the call that just declined: the call-shape
    // confinement first, then the cached policy decision. Empty when there is
    // nothing to report.
    const char* node_lane_call_decline_reason() const noexcept;
    // True when this single-shot decode ran on the node-lane backend (member
    // states written through the shared dense finaliser); false immediately
    // when the call-shape confinement forbids it. `path_parallel_threads`
    // selects the entry point: kNodeLaneSingleWorker runs the
    // member-sequential entry; >= 0 (the caller is the member team) runs
    // the member-parallel entry with that thread request, declining (false)
    // without OpenMP or inside an OpenMP region (the two conditions
    // run_multi_member_path_parallel rejects).
    static constexpr int kNodeLaneSingleWorker = -1;
    bool run_multi_member_node_lane(
        detail::SyndromeView syndrome,
        int path_parallel_threads,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state);
    // The fixed-point configuration counters, republished per call so a
    // caller that only reads the statistics of one decode still sees what the
    // quantiser did to its channel prior: how many structurally identical
    // column groups were ranked, how many of those collided under the plain
    // quantiser, how many were adjusted and how many bits moved, plus how many
    // priors clipped at the format's ceiling. They are properties of the
    // configuration and not of the call, which is exactly why every route that
    // can be the only route a caller takes has to publish them: the batch
    // route, the single-shot int16 executor, the int16 node-lane route and the
    // integer member team alike. Statistics-gated by the caller; a float decoder's values are all
    // zero because the quantiser never ran.
    void publish_fixed_point_configuration_counters() noexcept {
        counters_.quantised_prior_saturations = quantised_prior_saturations_;
        counters_.prior_rank_groups = prior_rank_report_.ranked_groups;
        counters_.prior_rank_collisions = prior_rank_report_.rank_collisions;
        counters_.prior_rank_groups_adjusted =
            prior_rank_report_.adjusted_groups;
        counters_.prior_rank_bits_adjusted = prior_rank_report_.adjusted_bits;
    }
    // The single-shot int16 route, taken when the node-lane gate does not
    // adopt: the integer member kernel at one worker (the scalar oracle under
    // a scalar cap) (the object every per-shot int16 call runs, on the same
    // input view) followed by the same dequantise-and-finalise tail every
    // int16 route crosses. It publishes on this object, so `output_` and the
    // `last_*` fields are the call's own. Never reached at a float precision,
    // where the scalar ensemble path decodes in the configured type already.
    void run_single_shot_int16(
        detail::SyndromeView syndrome,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state);
    // The batch-one integer member team, taken by the composed executor when
    // the node-lane gate does not adopt: at most min(M, budget) workers on the
    // member pace, the integer member kernel. Same
    // dequantise-and-finalise tail as every other int16 route. The float32
    // sibling is run_multi_member_path_parallel(); this one exists because the
    // scalar member decoders decode in `T` and an Int16 configuration must not
    // answer at a float precision.
    void run_member_team_int16(
        detail::SyndromeView syndrome,
        int num_threads,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state);
    // The one batch-of-one int16 input view, read by both integer batch-one
    // executors; they differ in `thread_count` and in nothing else.
    ensemble_simd::HorizontalBatchInput<T> batch_one_int16_input(
        detail::SyndromeView syndrome,
        ensemble_detail::ShotSyndromeState state,
        int thread_count) const;
    // The member-posterior boundary and the shared tail, for every batch-one
    // integer executor that publishes into `simd_output_i16_`.
    // `score_workers` is the width of the team that just joined, so the
    // scoring stage can reopen at it: the tile route passes 1
    // because it never had a team, the member team passes what the runtime
    // granted it. Output-neutral at every width.
    void publish_int16_selected_posterior(const std::int16_t* posteriors,
                                          bool zero_syndrome);
    void publish_int8_selected_posterior(bool zero_syndrome);
    void finalise_int16_dense_shot(
        detail::SyndromeView syndrome,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state,
        int score_workers);
    // The int8 member store. Construction-time state: the
    // rank-preserving quantised prior, the direct family's transform
    // constants, and one row-permuted copy of the matrix per member so the
    // unchanged direct-family scalar iteration walks the member's order by
    // walking its own canonical one.
    // `keep_calibration` is the clone path's flag: a clone rebuilds its own
    // permuted graphs but must not re-time the node-lane routes, because the
    // measurement is the parent's and re-running it here would pay it once
    // per worker and let two workers of one call disagree about the witness.
    void prepare_int8(bool keep_calibration = false);
    // One vertical member's view: the CSR/CSC of pcm[:, order] and
    // the permuted prior. (The member graph type is defined with the store's
    // state below.)
    struct Int8MemberGraph;
    void prepare_int8_vertical_member(Int8MemberGraph& graph,
                                      const std::vector<int>& order);
    // Seed every member for one shot: posteriors from the quantised prior,
    // messages to zero, the syndrome permuted into each member's row order
    // (a vertical member reads it in canonical row order and seeds from the
    // direct family's template).
    void int8_begin_shot(detail::SyndromeView syndrome);
    // One member's seed, on its own slices only (the member team seeds each
    // member on the worker that runs its rounds).
    void int8_begin_member_shot(size_t member_id, detail::SyndromeView syndrome);
    // One member's int32-staged posterior narrowed into its int8 row.
    void int8_narrow_member_posterior(size_t member_id) noexcept;
    // One member iteration on its permuted graph, then the direct
    // family's convergence test. Returns whether the member converged.
    bool int8_member_round(size_t member_id);
    // The SECS hook at the int8 store: a member's round-s codes in bit order
    // (its snapshot row), read where its kernel arm keeps the posterior
    // (finalise_int8_dense_shot).
    void int8_secs_snapshot(size_t member_id, std::int8_t* row) const;
    // The int8 store's round-minimum history (options_.llr_history =
    // RoundMinimum): member 0's or 1's completed round folded into its code
    // plane in bit order, read where int8_secs_snapshot reads (`first` copies);
    // the batch-one hand-off of a failed shot's planes; and the census of a
    // handed-over plane row's codes at the ceiling.
    void int8_fold_history(size_t member_id, bool first) noexcept;
    void adopt_int8_history();
    uint64_t int8_saturated_codes(const std::int8_t* row) const noexcept;
    // Which per-member kernel the store runs: the direct int8
    // lane's own batch-one selection at this shape, under the process bound
    // and this decoder's `backend=` cap (resolved once here, and again when
    // the cap changes). Sizes the int32-staged scratch the vector entries need.
    void select_int8_member_backend(bool keep_calibration = false);
    // The node lane's own adoption, asked once where the member kernel is
    // resolved: it needs that kernel's int32 staging and a horizontal member
    // set, so it is asked only after both are settled.
    void select_int8_node_lane();
    // Measured adoption at construction for the int8 node lane: time both
    // routes on one member of the caller's own matrix, before any decode, and
    // record what they cost. Decides nothing itself: the caller compares.
    void calibrate_int8_node_lane();
    // The executed route on the counters' witness (int8_prepared_witness():
    // the node lane's, or the member kernel's Avx512/16, Avx2/8, Neon/16 or
    // Scalar/1) (what a reader of `selected_backend` needs to know ran).
    void publish_int8_member_backend();
    // The int8 store's prepared single-shot witness, in the precedence the
    // publisher above applies it: the node lane, then the member kernel.
    // Shared by the publisher and the prepared route readback.
    ensemble_detail::BackendWitness int8_prepared_witness() const noexcept;
    // The cross-shot route. Does this batch take it: the int8
    // store, at least its per-shot crossover of active shots (shot_class_), a
    // reachable vector engine, `simd_mode` not Off.
    bool int8_batch_route(size_t shots, int workers) const noexcept;
    // The object this call's member-major batch runs: the configured kernel,
    // or the 256-bit one where its workers' lane state crowds the L3.
    runtime::SimdKernel int8_call_kernel(int num_threads,
                                         size_t shots) const noexcept;
    // `simd_mode=Force` on the int8 store names this route; refused in the
    // capability voice where the plan's cross-shot band is Scalar.
    void require_int8_cross_shot_reachable() const;
    // The member-major batch: per member one direct inter-frame decode of
    // the chunk's nonzero shots on the member's row order, then per shot the
    // same-round K admission the per-shot route applies to the records and
    // the shared finaliser on the worker clones.
    void batch_decode_int8_member_major(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_converged,
        std::vector<int>* out_selected_members,
        int num_threads,
        bool logical_output,
        // The repair pipelines' three extra arguments, all defaulted so the
        // bare class's call omits them. `output_policy` is
        // what a pipeline materialises (a failed row is overwritten by the
        // repair solve, so it need not be written twice);
        // `collect_failures` asks the driver to leave the compacted
        // `simd_failure_shots_` / `batch_aggregate_llrs_` pair the repair
        // stage consumes; `publish_failed_logical_output` keeps BP's logical
        // row off a shot the repair stage is about to answer.
        ensemble_detail::PhysicalOutputMaterialisation output_policy =
            ensemble_detail::PhysicalOutputMaterialisation::All,
        bool collect_failures = false,
        bool publish_failed_logical_output = true,
        // As on the cross-shot driver: the collected pair is repaired by
        // `repair_staged(context)` and cleared once it reaches the bound.
        void (*repair_staged)(void*) = nullptr,
        void* repair_context = nullptr);
    // One shot's finalisation from external member records (the batch block):
    // the dense view installed on `rows` (member m's row at
    // `rows + m * member_stride`), then the shared finaliser; the logical row
    // when asked.
    void finalise_int8_external_shot(
        detail::SyndromeView syndrome,
        const std::int8_t* rows,
        size_t member_stride,
        const int* iterations,
        const uint8_t* converged,
        ensemble_detail::ShotSyndromeState state,
        bool logical_output,
        ensemble_detail::PhysicalOutputMaterialisation output_policy =
            ensemble_detail::PhysicalOutputMaterialisation::All,
        bool publish_failed_logical_output = true);
    // The sequential single-worker route (ShotParallel), round-robin over the
    // members with the same-round K admission run_multi_member() applies.
    void run_single_shot_int8(
        detail::SyndromeView syndrome,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state);
    // The batch-one member team (PathParallelLatency) at int8, on the member
    // pace (detail::MemberPace, core/detail/spin_wait.hpp).
    void run_member_team_int8(
        detail::SyndromeView syndrome,
        int num_threads,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state);
    // The member-posterior boundary for the int8 store: the same lazy
    // dequantise memo the int16 store crosses, on an int8 source block whose
    // member m row starts at `rows + m * member_stride`.
    const T* install_int8_dense_view(const std::int8_t* rows,
                                     size_t member_stride);
    // `narrowed`: the member team has already narrowed every staged row.
    void finalise_int8_dense_shot(
        detail::SyndromeView syndrome,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state,
        int score_workers,
        bool narrowed);
    // Publishes the stable reason a call did not take the node-lane route on
    // SerialEnsembleCounters::node_lane_decline_reason. Statistics-gated, and
    // shared by the two single-shot routes that can decline it.
    void record_node_lane_decline_reason();
    // The call-shape reasons a cross-shot route owes the two within-shot
    // devices it did not use; see the definition.
    void publish_cross_shot_within_shot_declines();
    // The batch-one member-parallel route, composed: the node-lane team when
    // the gate admits the member set, the scalar member team otherwise. Every
    // PathParallelLatency caller (decode(), the batch entries, both pipelines)
    // goes through here, so the composition cannot be reachable through one
    // and silently absent from another.
    void run_path_parallel_shot(
        detail::SyndromeView syndrome,
        int num_threads,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state =
            ensemble_detail::ShotSyndromeState::Unknown);
    // Whether a call of `shots` rows runs the member team: every
    // PathParallelLatency call, and a configured AsyncMemberCohort's batch-one
    // delegate (one shot, outside any OpenMP region). One predicate for every
    // dispatch site, so the pipelines and the bare ensemble cannot disagree.
    bool member_team_serves(size_t shots) const noexcept;
    // Whether a batch call of `shots` rows runs on the member team: one row as
    // member_team_serves says, and a larger batch within the in-turn bound
    // stated at the definition (member_team_in_turn,
    // serial_ensemble_route_policy.tpp), each shot in turn.
    // The two batch dispatch sites ask this; a shot's shared repair keeps asking
    // member_team_serves (a shot run in turn is a batch-one shot).
    bool member_team_in_turn(size_t shots, int num_threads) const;
    // batch_decode_horizontal_simd()'s span_target_tiles sizes the chunks
    // through the shared ensemble_simd::horizontal_chunk_capacity(): Force uses
    // kHorizontalSpanTargetTiles, Auto the rung its decision adopted at, so
    // mirror and loop price the same chunk. floor_policy is threaded the same way: Force
    // passes WorkerFloor (it never declines, so it needs the
    // Force-only ceiling-bounded escape); Auto passes BudgetLast always (it
    // declines rather than overshoot; its thin-partition decline already
    // answers the starvation shape), and the mirror passes the same.
    //
    // The one body behind batch_decode() and batch_decode_logical():
    // `logical_output` selects the row width, the bypass entry point, the
    // PathParallelLatency projection, the SIMD dispatch flag and the per-shot
    // worker entry point (the entire difference between the two APIs).
    void batch_decode_impl(
        const std::vector<std::vector<uint8_t>>& syndromes,
        std::vector<std::vector<uint8_t>>& out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_converged,
        std::vector<int>* out_selected_members,
        int num_threads,
        bool logical_output,
        const PackedSyndromeRows* packed_syndromes = nullptr);
    // The one maintained M=1 flat-batch bypass, shared by the borrowed-flat
    // entry and the with-info nested adapter after its sole boundary flatten.
    // The caller has already run validate_and_classify_batch(); the child
    // consumes that classification and publishes whether a native executor
    // actually ran without adding a public BpDecoder witness.
    void batch_decode_m1_flat(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_converged,
        std::vector<int>* out_selected_members,
        int num_threads,
        bool logical_output,
        bool allow_native);
