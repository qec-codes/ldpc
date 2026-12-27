// serial_ensemble_span_cutoffs.inc
//
// Where the span stream keeps the cutoff of a shot: in a record of one worker, when members run one after another, or
// in one table for a call, when every member of the asynchronous cohort has a stream of its own. A fragment of
// serial_ensemble_span_stream.hpp, included inside namespace ldpc::ensemble_simd::detail.
//
// - Both policies call the one admit_convergence_round(), so there is one rule for the K earliest rounds.
// - A policy is passed by value.
// - The first policy stays in an anonymous namespace, so that each unit for an instruction set keeps its own copy of
//   any function that is not inlined.

// The member-major policy: one worker's private, span-indexed record.
// Internal linkage keeps any out-of-line admission body local to its ISA TU
// while retaining the inlining opportunity.
namespace {
struct SpanCutoffPolicy {
    SpanCutoffState* state = nullptr;
    int correction_limit = 1;

    void begin_span(int span_size, int limit, int max_iterations) {
        correction_limit = limit;
        prepare_span_cutoff(*state, static_cast<size_t>(span_size), limit);
        reset_span_cutoff(*state, static_cast<size_t>(span_size),
                          max_iterations);
    }
    // A span-local index is the record's index here.
    int position(int span_index) const noexcept { return span_index; }
    void admit(int position, int round, int /*member*/) noexcept {
        int& count = state->earliest_counts[static_cast<size_t>(position)];
        admit_convergence_round(
            state->earliest_rounds.data() +
                static_cast<size_t>(position) *
                    static_cast<size_t>(correction_limit),
            count, correction_limit, round);
        if (count == correction_limit) {
            state->cutoff_round[static_cast<size_t>(position)] =
                state->earliest_rounds
                    [static_cast<size_t>(position) *
                         static_cast<size_t>(correction_limit) +
                     static_cast<size_t>(correction_limit - 1)];
            state->cutoff_known[static_cast<size_t>(position)] = 1;
        }
    }
    bool retired(int position, int lane_round) const noexcept {
        return state->cutoff_known[static_cast<size_t>(position)] != 0 &&
               lane_round >=
                   state->cutoff_round[static_cast<size_t>(position)];
    }
    // The arrival rule is the cohort's.
    bool skips_decided() const noexcept { return false; }
    // Progress witnesses, for the parked-exception record. Empty here, so the
    // member-major stream emits nothing for them.
    void note_skipped() const noexcept {}
    void note_member(int) const noexcept {}
    void note_round(int) const noexcept {}
    void note_bind(int, size_t, int) const noexcept {}
    void note_active(uint32_t) const noexcept {}
    void note_published(int) const noexcept {}
};
}  // namespace

// AsyncCohortProgress and AsyncCohortStreamRecord live in the internal header
// beside AsyncCohortCutoffState, because the residency model in the dispatch
// TU charges one record per stream and must see their size.

// The asynchronous member cohort: one table for the whole call, indexed by
// position in the compacted shot list, shared by every member's stream.
struct AsyncCohortCutoffPolicy {
    AsyncCohortCutoffState* state = nullptr;
    // This stream's offset into the compacted shot list. The correction
    // limit is the table's own (prepared per chunk with it).
    int base = 0;
    AsyncCohortProgress* progress = nullptr;
    // The arrival rule (kScheduleArrival): a convergence takes
    // a ticket, and a shot whose K-th ticket
    // is taken is skipped at bind.
    bool arrival = false;
    // The all-member chunk (`correction_limit == member_count`): a shot's
    // cutoff is proven, or its K-th ticket taken, only by its last member's
    // convergence, when no stream still holds the shot, so it can retire no
    // lane and decide no bind. The order statistic is not kept and the word
    // is never read; the arrival tickets are, because the post-join
    // admission reads them.
    bool all_members = false;

    // The table is prepared and reset once per chunk, outside the parallel
    // region: it is shared, and it allocates.
    void begin_span(int, int, int) const noexcept {}
    int position(int span_index) const noexcept { return base + span_index; }
    void admit(int position, int round, int member) noexcept {
        if (arrival) {
            async_cohort_arrive(*state, static_cast<size_t>(position), member);
            return;
        }
        if (all_members) {
            return;
        }
        // The one shared rule (async_cohort_admit): the K = 1 atomic-min CAS
        // or the guarded K-smallest insertion, publishing a non-increasing
        // sequence either way.
        async_cohort_admit(*state, static_cast<size_t>(position), round);
    }
    // A complete-round cutoff is a convergence round, at least 1, so only the
    // arrival rule's 0 can retire a shot before its first round.
    bool skips_decided() const noexcept { return arrival && !all_members; }
    // A shot skipped at bind is decided and its 0-round state is published,
    // so it counts as bound and published: a parked failure of this stream
    // cannot have touched it.
    void note_skipped() const noexcept {
        ++progress->bound;
        ++progress->published;
    }
    bool retired(int position, int lane_round) const noexcept {
        if (all_members) {
            return false;
        }
        // Unknown is a sentinel no lane round reaches, so an unproven shot
        // retires its lane at the stream's budget branch instead: the same
        // round, the same published count.
        return lane_round >= state->cutoff[static_cast<size_t>(position)].load(
                                 std::memory_order_acquire);
    }
    void note_member(int member) const noexcept {
        progress->member = member;
    }
    void note_round(int completed_round) const noexcept {
        progress->completed_round = completed_round;
    }
    void note_bind(int lane, size_t shot, int start_round) const noexcept {
        progress->lane_shot[static_cast<size_t>(lane)] = shot;
        progress->lane_start[static_cast<size_t>(lane)] = start_round;
        // Every bind is a shot this stream has actually started. A shot it
        // never bound counts too: that member ran no round on
        // it, so it could still have converged inside the cutoff and no
        // failure of this stream may be discarded.
        ++progress->bound;
    }
    void note_active(uint32_t active_bits) const noexcept {
        progress->active_bits = active_bits;
    }
    // Complete-round publication: called with the number of lanes whose
    // `(shot, member)` state just became complete (each refill boundary and
    // the pass's final export), so the count advances during the stream and
    // the driver can tell a failure that left everything visible from one
    // that stopped mid-span.
    void note_published(int lanes) const noexcept {
        progress->published += static_cast<size_t>(lanes);
    }
};
