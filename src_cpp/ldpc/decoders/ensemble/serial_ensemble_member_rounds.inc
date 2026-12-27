// serial_ensemble_member_rounds.inc
//
// The scalar rounds of SerialScheduleEnsemble<T>: the start of a shot, the members one after the other
// (run_multi_member), the members on a team (run_multi_member_path_parallel), and the collection of their states.
//
// A fragment of serial_ensemble_selection.tpp, included inside namespace ldpc.

// The per-shot prologue of the scalar and member-team routes. Only the
// algebraic zero-syndrome fast path needs the output cleared: it is converged
// without a candidate copy, so the fill is how it publishes its all-zero
// correction. Both other outcomes rewrite every output byte (or are skipped
// entirely by a composed BP+LSD caller that overwrites every failed result from
// aggregate_llrs_).
template <typename T>
inline bool SerialScheduleEnsemble<T>::begin_multi_member_shot(
    detail::SyndromeView syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    const bool zero = resolve_zero_syndrome(syndrome, state) &&
                      allow_zero_syndrome_shortcut_;
    const bool publish_zero =
        zero && ensemble_detail::materialises_converged_output(output_policy);
    reset_last_state(publish_zero);
    // Both executors that begin here run members 0 and 1 and fold them.
    reset_first_two_history();
    if (publish_zero && options_.collect_statistics) {
        ++counters_.physical_output_rows_materialised;
    }
    if (options_.collect_statistics) {
        if (zero) {
            ++counters_.zero_syndrome_fastpath_shots;
        } else {
            ++counters_.scalar_fallback_shots;
        }
    }
    return zero;
}

// After the members' rounds: each member's iterations and convergence, and,
// unless `skip_witnesses` (a zero shot, which runs no within-member object),
// whether the horizontal edge object ran, which is what it returns.
// The member team, whose members stop mid-iteration inside its region, also counts
// those stops here. Forced inline: the inliner's budget alone leaves a call in
// run_multi_member's scalar route.
template <typename T>
LDPC_ALWAYS_INLINE bool SerialScheduleEnsemble<T>::gather_member_states(
    bool skip_witnesses, bool count_mid_iteration_stops, int shot_rounds) {
    bool horizontal_edge_ran = false;
    for (size_t member_id = 0; member_id < member_decoders_.size();
         ++member_id) {
        const auto& decoder = *member_decoders_[member_id];
        if (!skip_witnesses &&
            members_[member_id].axis == SerialEnsembleAxis::HorizontalChecks) {
            horizontal_edge_ran =
                horizontal_edge_ran ||
                (decoder.last_iters() > 0 &&
                 decoder.serial_horizontal_edge_simd_active());
        }
        member_iterations_[member_id] = decoder.last_iters();
        member_converged_[member_id] =
            decoder.last_converged() ? 1U : 0U;
        // The flag is cleared at the start of every round and set only on
        // a mid-iteration convergence, so a member that did not converge cannot
        // contribute here. Counted after the join because the region's shared
        // state is limited to the fixed member-index arrays, and only within
        // the shot's rounds: the member team lets a member run past the
        // cutoff, and a stop there is work the shot never used.
        if (count_mid_iteration_stops && options_.collect_statistics &&
            decoder.last_stopped_mid_iteration() &&
            member_iterations_[member_id] <= shot_rounds) {
            ++counters_.serial_step_early_stops;
        }
    }
    return horizontal_edge_ran;
}

template <typename T>
void SerialScheduleEnsemble<T>::run_multi_member(
    detail::SyndromeView syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    const bool zero = begin_multi_member_shot(syndrome, output_policy, state);

    std::fill(member_converged_.begin(), member_converged_.end(), uint8_t{0});
    bool step_checkpoints = false;
    // Every member counts as begun on a zero shot (all publish at round 0).
    int shot_rounds = std::numeric_limits<int>::max();

    if (zero) {
        publish_zero_syndrome_members();
    } else {
        for (size_t member_id = 0;
             member_id < member_decoders_.size();
             ++member_id) {
            begin_member_shot(member_id);
        }

        // Checkpoint dispatch, hoisted out of both loops and out of the member
        // decoders' hot round functions.
        step_checkpoints = opt_in_scheduling_policy_requested();
        // The within-shot edge object serves every call shape that reaches
        // this loop: a batch-one shot whose node-lane attempt declined, a
        // worker clone decoding one row of a multi-shot batch, and a call
        // under NodeLaneMode::Off, which disables the node lane and nothing
        // else. The object is byte-identical to the maintained row, so the
        // call shape never changes a published byte. What admits it is, per
        // member, the decoder's own predicate
        // (serial_horizontal_edge_simd_active: the `backend=` cap, the
        // runtime ISA, eligible rows); `backend='scalar'` and
        // set_serial_horizontal_edge_simd_enabled(false) are the scalar
        // oracle levers. node_lane_allowed_ stays the node-lane confinement.
        int proven_count = 0;
        T* const secs = secs_snapshot_rows<T>();
        const size_t bits = channel_llrs_.size();
        shot_rounds = options_.bp.max_iterations;
        for (int iteration = 0;
             iteration < options_.bp.max_iterations;
             ++iteration) {
            // Complete every member's current round before applying K:
            // deterministic same-round admission with no invisible later
            // rounds. Visit order is ascending member ID, unconditionally,
            // but cannot affect which same-round candidates are admitted.
            for (size_t member_id = 0;
                 member_id < member_decoders_.size();
                 ++member_id) {
                if (member_converged_[member_id] != 0) {
                    continue;
                }
                auto& decoder = *member_decoders_[member_id];
                const bool horizontal =
                    members_[member_id].axis ==
                    SerialEnsembleAxis::HorizontalChecks;
                const bool converged =
                    step_checkpoints
                        ? (horizontal
                               ? decoder
                                     .run_serial_horizontal_checkwise_min_sum_round_checkpointed(
                                         syndrome, iteration)
                               : decoder
                                     .serial_vertical_bitwise_min_sum_checkpointed_round(
                                         syndrome, iteration))
                        : (horizontal
                               ? decoder
                                     .run_serial_horizontal_checkwise_min_sum_round_edge_simd(
                                         syndrome, iteration)
                               : decoder
                                     .run_serial_vertical_bitwise_min_sum_round(
                                         syndrome, iteration));
                if (!converged) {
                    if (secs && iteration + 1 == secs_round()) {
                        ensemble_detail::secs_snapshot(
                            secs + member_id * bits, decoder.decoding_llrs.data(), bits);
                    }
                    fold_first_two_history(member_id,
                                           decoder.decoding_llrs.data());
                    continue;
                }
                member_converged_[member_id] = 1;
                ++proven_count;
                if (options_.collect_statistics &&
                    decoder.last_stopped_mid_iteration()) {
                    ++counters_.serial_step_early_stops;
                }
            }
            if (proven_count >= options_.correction_limit) {
                shot_rounds = iteration + 1;
                break;
            }
        }
    }

    const bool horizontal_edge_ran =
        gather_member_states(zero, false, shot_rounds);
    finalise_member_states(syndrome, zero, output_policy);
    publish_maintained_member_backend(horizontal_edge_ran);
}

// The policy's two environment refusals, named once because two routes raise
// them: the scalar member team below, and (at `Int16`, whose fallback is a
// single-threaded executor that would otherwise answer where the policy
// refuses) run_path_parallel_shot(). A policy's own contract must not become
// a function of the message store.
namespace ensemble_detail {
inline constexpr const char kPathParallelNoOpenMpReason[] =
    "PathParallelLatency requires a build with OpenMP support";
inline constexpr const char kPathParallelOuterRegionReason[] =
    "PathParallelLatency cannot start at a non-zero OpenMP nesting level";
}  // namespace ensemble_detail

template <typename T>
void SerialScheduleEnsemble<T>::run_multi_member_path_parallel(
    detail::SyndromeView syndrome,
    int num_threads,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state,
    int split_width) {
#ifndef _OPENMP
    (void)syndrome;
    (void)num_threads;
    (void)output_policy;
    (void)state;
    (void)split_width;
    LDPC_THROW(ensemble_detail::kPathParallelNoOpenMpReason);
#else
    if (omp_get_level() > 0) {
        LDPC_THROW(ensemble_detail::kPathParallelOuterRegionReason);
    }

    const bool zero = begin_multi_member_shot(syndrome, output_policy, state);
    // The resolved team width, published where every other route publishes its
    // partition, and before the algebraic branch so the record is a
    // property of the call: the composed node-lane team
    // publishes its own width on a zero shot too. This is the only observable
    // of the batch-one default
    // `min(omp_get_max_threads(), hardware worker budget, M)`: a member team
    // fills no cross-shot partition record, so without it the cap could be
    // deleted and no suite would notice. Resolved inside the statistics gate,
    // so the algebraic fast path pays nothing for it by default. It is the
    // final answer only for a shot that enters no region: the algebraic
    // branch below; a shot that runs rounds republishes the width the runtime
    // granted after the join (see granted_workers).
    if (options_.collect_statistics) {
        const int published_width =
            split_width > 1
                ? static_cast<int>(member_decoders_.size()) * split_width
                : std::min(resolve_member_team_threads(num_threads),
                           static_cast<int>(member_decoders_.size()));
        counters_.effective_workers = published_width;
        counters_.effective_workers_min = published_width;
    }
    // The team's shape, a property of the call like the width above; a shot
    // that runs rounds republishes the shape its region ran after the join.
    counters_.member_split_width = split_width > 1 ? split_width : 1;
    std::fill(member_converged_.begin(), member_converged_.end(), uint8_t{0});

    if (zero) {
        // The algebraic shot runs no round and enters no team: member zero
        // publishes the prior once and the finaliser selects it, exactly as
        // the ShotParallel arm does. Nothing below is worth a region entry
        // for a shot the finaliser answers without reading a member round.
        publish_zero_syndrome_members();
        for (size_t member_id = 0; member_id < member_decoders_.size();
             ++member_id) {
            const auto& decoder = *member_decoders_[member_id];
            member_iterations_[member_id] = decoder.last_iters();
            member_converged_[member_id] =
                decoder.last_converged() ? 1U : 0U;
        }
        finalise_member_states(syndrome, zero, output_policy);
        return;
    }

    const int member_count = static_cast<int>(member_decoders_.size());
    // The layer split (member_split_width()): M groups of `split_width`
    // threads, group g running member g.
    const int thread_count =
        split_width > 1
            ? member_count * split_width
            : std::min(resolve_member_team_threads(num_threads),
                       member_count);
    // Checkpoint dispatch, hoisted out of the parallel region for the same
    // reason the ShotParallel loop hoists it.
    const bool step_checkpoints = opt_in_scheduling_policy_requested();
    // The member team is reached only after the batch-one node-lane attempt
    // declines. Each member thread composes this exact row kernel at every
    // team width, as run_multi_member() does on one thread: the object is
    // byte-identical to the maintained row, so the width decides only how many
    // members run it at once. As in run_multi_member(), NodeLaneMode::Off
    // disables only the node lane; the scalar oracle levers are
    // `backend='scalar'` and the member decoder's
    // set_serial_horizontal_edge_simd_enabled(false).
    T* const secs = secs_snapshot_rows<T>();

    // Member `id`'s round `iteration`; a member that does not converge files
    // its SECS terms at its row's round. Returns whether it converged.
    const auto advance_member = [&](size_t id, int iteration) {
        auto& decoder = *member_decoders_[id];
        const bool horizontal =
            members_[id].axis == SerialEnsembleAxis::HorizontalChecks;
        const bool converged =
            step_checkpoints
                ? (horizontal
                       ? decoder
                             .run_serial_horizontal_checkwise_min_sum_round_checkpointed(
                                 syndrome, iteration)
                       : decoder
                             .serial_vertical_bitwise_min_sum_checkpointed_round(
                                 syndrome, iteration))
                : (horizontal
                       ? decoder
                             .run_serial_horizontal_checkwise_min_sum_round_edge_simd(
                                 syndrome, iteration)
                       : decoder
                             .run_serial_vertical_bitwise_min_sum_round(
                                 syndrome, iteration));
        if (!converged && secs && iteration + 1 == secs_round()) {
            ensemble_detail::secs_snapshot(
                secs + id * channel_llrs_.size(), decoder.decoding_llrs.data(),
                channel_llrs_.size());
        }
        if (!converged) {
            // The member's own thread: no other writer touches its plane.
            fold_first_two_history(id, decoder.decoding_llrs.data());
        }
        return converged;
    };

    // Any cohort is dealt in contiguous blocks of slots, which a mixed-axis
    // cohort reads through its axis order (team_axis_order_), so each worker
    // holds both axes.
    const int* const axis_order =
        team_axis_order_.empty() ? nullptr : team_axis_order_.data();
    const auto dealt = [axis_order](int slot) {
        return axis_order != nullptr ? axis_order[slot] : slot;
    };

    // Completing the branch's no-terminate invariant: a member round can throw
    // (non-finite LLR, corrupt graph cache), and an exception that escapes an
    // OpenMP structured block terminates the process. Each worker parks its
    // own exception here and keeps reaching every collective construct in the
    // region, so the team joins normally and the caller sees the original
    // exception rethrown below. This mirrors the SIMD finalise loop.
    worker_exceptions_.assign(
        static_cast<size_t>(thread_count), nullptr);

    // No team barrier across members: the member pace
    // (detail::MemberPace, core/detail/spin_wait.hpp). Each member (or split
    // group) publishes its proven round, stops once K members have proved by
    // its round, and under the complete-round rule starts round i only once
    // every running member has finished round i - 1, so no round runs past
    // the canonical cutoff and the work counters are the round-major team's
    // (an all-member shot has no cutoff to pace to); under the arrival cutoff
    // a member of a racing team runs ahead, the first K proofs are the
    // candidates, and the rounds that ran past the canonical cutoff are
    // counted in `post_cutoff_member_rounds`. Either way the finaliser
    // recomputes the cutoff from the members' reported rounds and admits only
    // the members proven at or before it (finalise_member_states).
    //
    // The all-member shot (`correction_limit == member_count`). The K-th
    // smallest proven round, like the K-th arrival, needs every member
    // proven, so no cutoff can stop a member before its own first proof or
    // its budget. Each member therefore runs free of the cutoff votes, the
    // pace and the tickets, and only a parked exception stops it early; the
    // rounds it reports, and everything the finaliser derives from them, are
    // the ones either rule gives.
    const bool all_members = options_.correction_limit == member_count;
    // The arrival cutoff's gate. A team of one thread races nothing: it runs
    // the complete-round schedule and the finaliser admits the first K proofs in
    // (round, member id) order. The pace adds the width the runtime granted
    // (OMP_THREAD_LIMIT, OMP_DYNAMIC; MemberPace::racing()).
    detail::MemberPace<ensemble_detail::MemberMask128::kCapacity> pace(
        member_count, options_.correction_limit,
        options_.arrival_cutoff && !all_members && thread_count > 1);
    for (int member = 0; member < member_count; ++member) {
        pace.start(static_cast<size_t>(member), 0);
    }
    auto& proven_round = pace.proven_round;
    std::atomic<bool>& failed = pace.failed;
    auto& admitted = pace.admitted;
    const bool arrival = pace.arrival;
    const int correction_limit = pace.correction_limit;
    // A split group's per-round decision, written by its leader before the
    // group barrier and read by the group after it.
    std::array<std::uint8_t, ensemble_detail::MemberMask128::kCapacity>
        group_stop{};
    const auto publish_proof = [&pace](size_t member, int iteration) {
        pace.publish_proof(member, iteration);
    };
    const auto cutoff_reached = [&pace](int iteration) {
        return pace.cutoff_reached(iteration);
    };
    const auto finished = [&pace](size_t member, int rounds) {
        pace.finished(member, rounds);
    };
    const auto await_round = [&pace](int iteration) {
#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
        // Seam only; see ensemble_seam in the header.
        if (!pace.racing() && !pace.all_members) {
            ensemble_seam::record_member_team_pace();
        }
#endif
        return pace.await_round(iteration);
    };

    // The width the runtime granted. `num_threads` is a request: with
    // OMP_DYNAMIC on, or under an OMP_THREAD_LIMIT the request
    // exceeds, the region is staffed more narrowly. The schedule is correct
    // either way (the members are dealt over whatever team arrives, and the
    // exception slot of a worker that never came stays empty), but the
    // partition record must be the partition that ran. Written by worker zero
    // and read after the join.
    int granted_workers = thread_count;
    // Whether the layer split ran: only on the full team it was dealt for.
    bool split_ran = false;
    const auto team_body = [&](int member, const ensemble_detail::TeamSync& sync) {
        const size_t worker = static_cast<size_t>(member);
        const int width = sync.width;
#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
        // Seam only; see ensemble_seam in the header.
        ensemble_seam::team_member_slot() = member;
        struct SlotReset {
            ~SlotReset() { ensemble_seam::team_member_slot() = -1; }
        } slot_reset;
        ensemble_seam::record_team_thread_mask();
#endif
        if (worker == 0) {
            granted_workers = width;
        }
        // The width this team was granted, before any pace call: a team of
        // one thread races nothing (MemberPace::racing()).
        pace.join(width);
        const auto seed_member = [&](int member_id) {
            try {
                begin_member_shot(static_cast<size_t>(member_id));
            } catch (...) {
                worker_exceptions_[worker] = std::current_exception();
                failed.store(true, std::memory_order_release);
            }
        };
        // The layer split runs only on the full team it was dealt for: every
        // group barrier needs every thread of its group. A runtime that
        // staffed fewer (OMP_DYNAMIC, OMP_THREAD_LIMIT) runs the one thread a
        // member loop below, which divides over whatever team arrives. The
        // same answer in every worker, so the team takes one branch.
        const bool split =
            split_width > 1 && width == thread_count;
        if (worker == 0) {
            split_ran = split;
        }
        const size_t split_member = worker / static_cast<size_t>(
                                                 split ? split_width : 1);
        const bool split_leader =
            split && worker % static_cast<size_t>(split_width) == 0;
        // One member's round on its group: each thread runs its dealt rows of
        // every commuting wave in the member's order and meets the group after
        // each wave, so every row reads exactly the posteriors the one-thread
        // round would have shown it. On a round that checks, each thread then
        // decides and folds its own bit range and the group meets once more;
        // the leader closes the round (the folded syndrome test, the SECS row),
        // alone counts its member's convergence, and then publishes the round
        // it finished; the team has no round barrier.
        MemberSplit* const deal =
            split ? member_splits_[static_cast<size_t>(split_width)].get()
                  : nullptr;
        const int sub = static_cast<int>(
            worker % static_cast<size_t>(split ? split_width : 1));
        const auto run_split_member = [&](int iteration) {
            if (member_converged_[split_member] != 0) {
                return;
            }
            auto& decoder = *member_decoders_[split_member];
            detail::SpinBarrier& group =
                deal->barriers[split_member];
            T* const scratch =
                deal->scratch.data() + worker * deal->scratch_stride;
            const int first = deal->member_base[split_member];
            const int waves =
                (deal->member_base[split_member + 1] - first) / split_width;
            for (int wave = 0; wave < waves; ++wave) {
                const size_t run =
                    static_cast<size_t>(first + wave * split_width + sub);
                if (!worker_exceptions_[worker]) {
                    try {
                        decoder.run_serial_horizontal_checkwise_min_sum_rows_edge_simd(
                            syndrome,
                            std::span<const int>(
                                deal->rows.data() + deal->ptr[run],
                                static_cast<size_t>(deal->ptr[run + 1] -
                                                    deal->ptr[run])),
                            iteration == 0, scratch);
                    } catch (...) {
                        worker_exceptions_[worker] = std::current_exception();
                        failed.store(true, std::memory_order_release);
                    }
                }
                group.wait();
            }
            const bool check = decoder.should_check_syndrome(iteration);
            std::uint8_t* const parity =
                deal->parity.data() + worker * deal->parity_stride;
            if (check) {
                decoder.fold_strict_hard_decision(
                    deal->bits[static_cast<size_t>(sub)],
                    deal->bits[static_cast<size_t>(sub) + 1U], parity);
                group.wait();
            }
            if (!split_leader || worker_exceptions_[worker]) {
                return;
            }
            try {
                if (check ? decoder
                                .finish_serial_horizontal_checkwise_min_sum_round_folded(
                                    syndrome, iteration, parity, split_width,
                                    deal->parity_stride)
                          : decoder.finish_serial_horizontal_checkwise_min_sum_round(
                                syndrome, iteration)) {
                    member_converged_[split_member] = 1;
                    publish_proof(split_member, iteration);
                } else {
                    if (secs && iteration + 1 == secs_round()) {
                        ensemble_detail::secs_snapshot(
                            secs + split_member * channel_llrs_.size(),
                            decoder.decoding_llrs.data(), channel_llrs_.size());
                    }
                    // The leader closes the round, once for the group.
                    fold_first_two_history(split_member,
                                           decoder.decoding_llrs.data());
                }
            } catch (...) {
                worker_exceptions_[worker] = std::current_exception();
                failed.store(true, std::memory_order_release);
            }
        };
        if (split) {
            // Each thread of a split starts its own bit range
            // of the member, and the group meets before the first wave reads
            // the posterior. Each round opens with the group leader's stop
            // decision, which the group reads after the group barrier.
            member_decoders_[split_member]
                ->begin_serial_horizontal_checkwise_min_sum_shot_bits(
                    deal->bits[static_cast<size_t>(sub)],
                    deal->bits[static_cast<size_t>(sub) + 1U],
                    split_leader);
            for (int iteration = 0; iteration < options_.bp.max_iterations;
                 ++iteration) {
                if (split_leader) {
                    const bool stop = member_converged_[split_member] != 0 ||
                                      cutoff_reached(iteration) ||
                                      !await_round(iteration);
                    group_stop[split_member] = stop ? 1U : 0U;
                    if (stop) {
                        finished(split_member,
                                 std::numeric_limits<int>::max());
                    }
                }
                deal->barriers[split_member].wait();
                if (group_stop[split_member] != 0) {
                    break;
                }
                run_split_member(iteration);
                if (split_leader) {
                    finished(split_member,
                             member_converged_[split_member] != 0
                                 ? std::numeric_limits<int>::max()
                                 : iteration + 1);
                }
            }
            if (split_leader) {
                finished(split_member, std::numeric_limits<int>::max());
            }
        } else {
            // This worker's members, in the loops' deal
            // (contiguous blocks read through the axis order); each is begun
            // here, on the worker that runs its rounds.
            std::array<int, ensemble_detail::MemberMask128::kCapacity> mine;
            int owned = 0;
            const auto [first_slot, last_slot] = sync.slice(member_count, member);
            for (int slot = first_slot; slot < last_slot; ++slot) {
                mine[static_cast<size_t>(owned++)] = dealt(slot);
                seed_member(dealt(slot));
            }
            // Round-major over this worker's members, each tested before
            // every round it would run; the worker leaves when none is left.
            std::array<std::uint8_t, ensemble_detail::MemberMask128::kCapacity>
                done{};
            for (int iteration = 0;
                 iteration < options_.bp.max_iterations; ++iteration) {
                bool live = false;
                for (int k = 0; k < owned; ++k) {
                    const size_t id =
                        static_cast<size_t>(mine[static_cast<size_t>(k)]);
                    if (done[static_cast<size_t>(k)] != 0) {
                        continue;
                    }
                    if (member_converged_[id] != 0 ||
                        worker_exceptions_[worker] ||
                        cutoff_reached(iteration)) {
                        done[static_cast<size_t>(k)] = 1U;
                        finished(id, std::numeric_limits<int>::max());
                        continue;
                    }
                    live = true;
                    if (!await_round(iteration)) {
                        done[static_cast<size_t>(k)] = 1U;
                        finished(id, std::numeric_limits<int>::max());
                        continue;
                    }
                    try {
                        if (advance_member(id, iteration)) {
                            member_converged_[id] = 1;
                            publish_proof(id, iteration);
                            finished(id, std::numeric_limits<int>::max());
                        } else {
                            finished(id, iteration + 1);
                        }
                    } catch (...) {
                        worker_exceptions_[worker] = std::current_exception();
                        failed.store(true, std::memory_order_release);
                    }
                }
                if (!live) {
                    break;
                }
            }
            for (int k = 0; k < owned; ++k) {
                finished(static_cast<size_t>(mine[static_cast<size_t>(k)]),
                         std::numeric_limits<int>::max());
            }
        }
        // An unsplit, single-axis worker scores exactly the members it
        // stepped. Their rows are ready even while other workers finish BP.
        // A different deal reads across slices and needs the barrier.
        const bool own_members = !split && !axis_order;
        if (!own_members) {
            sync.barrier();
        }
        if (!failed.load(std::memory_order_acquire)) {
            score_team_members(worker, own_members
                ? ensemble_detail::TeamSync{width, sync.spin, proven_round.data()} : sync);
        }
    };
    ensemble_detail::run_member_team(thread_count, resolve_thread_count(num_threads),
                                     team_body, split_width > 1);
    // The partition record is the partition that ran, republished over the
    // resolved request and before the rethrow, so a shot that threw still says
    // how wide the team was.
    if (options_.collect_statistics) {
        counters_.effective_workers = granted_workers;
        counters_.effective_workers_min = granted_workers;
    }
    member_team_granted_ = granted_workers;
    counters_.member_split_width = split_ran ? split_width : 1;
    for (const auto& error : worker_exceptions_) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
    // The finaliser reads the team's scores...
    team_scores_.ready = true;
    // ...and, when the granted team raced, the members whose proofs arrived
    // first, to which it restricts its candidates.
    if (arrival && granted_workers > 1) {
        arrival_admitted_ = {};
        for (int member = 0; member < member_count; ++member) {
            if (admitted[static_cast<size_t>(member)] != 0) {
                arrival_admitted_.set(static_cast<size_t>(member));
            }
        }
        arrival_admitted_active_ = true;
    }

    // Only the mid-iteration work counter needs this cutoff. At K = M
    // every early stop counts, including when all members prove.
    int shot_rounds = options_.bp.max_iterations;
    if (options_.collect_statistics && step_checkpoints && !all_members) {
        // Under a racing arrival cutoff the candidates are the admitted
        // members, so the K-th smallest is taken over their rounds alone.
        std::array<int, ensemble_detail::MemberMask128::kCapacity> rounds;
        int proven = 0;
        for (int member = 0; member < member_count; ++member) {
            const int round = proven_round[static_cast<size_t>(member)].load(
                std::memory_order_acquire);
            if (round != std::numeric_limits<int>::max() &&
                (!pace.racing() || admitted[static_cast<size_t>(member)] != 0)) {
                rounds[static_cast<size_t>(proven++)] = round;
            }
        }
        if (proven >= correction_limit) {
            std::nth_element(rounds.begin(),
                             rounds.begin() + (correction_limit - 1),
                             rounds.begin() + proven);
            shot_rounds =
                rounds[static_cast<size_t>(correction_limit - 1)];
        }
    }
    // Publish the exact decoder-owned status after the joined region. Members
    // that did not converge report the number of complete rounds actually
    // executed; finalisation ignores those iterations once the canonical K
    // cutoff has been reached, while the all-failed case necessarily ran max.
    const bool horizontal_edge_ran =
        gather_member_states(false, true, shot_rounds);
    if (std::none_of(member_converged_.begin(), member_converged_.end(),
                     [](uint8_t value) { return value != 0; })) {
        // score_team_members() stored these values in the team's score
        // scratch. Publish readiness only after the region joined and every
        // parked exception was checked.
        team_scores_.failed_l2_denominators_ready = true;
    }
#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
    // Seam only; see ensemble_seam in the header. The last point at which the
    // team's stored scores can be replaced before the finaliser reads them,
    // which is what makes "the finaliser consumes this storage" testable.
    if (ensemble_seam::apply_team_score_poison(team_scores_.score) &&
        options_.score_arithmetic == SerialEnsembleScoreArithmetic::Integer &&
        softplus_tables_) {
        // Under the Integer rule the storage the finaliser reads is the
        // integer one, so the poison reaches it through the same quantisation
        // the scores were built with. llround is monotone, so the poison's
        // argmin (the only thing the seam asserts) is unchanged.
        for (size_t member = 0; member < team_scores_.score_fixed.size();
             ++member) {
            team_scores_.score_fixed[member] = std::llround(std::ldexp(
                team_scores_.score[member], softplus_tables_->scale));
        }
    }
#endif
    finalise_member_states(syndrome, zero, output_policy);
    publish_maintained_member_backend(horizontal_edge_ran);
#endif
}
