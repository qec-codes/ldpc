// serial_ensemble_single_shot.tpp
//
// One shot of SerialScheduleEnsemble<T>: decode(), decode_prevalidated(), which
// chooses the route, and the horizontal int16 executors for one shot (one
// worker, a member team, and the scalar reference). Included only by
// serial_schedule_ensemble.hpp, whose symbols it uses.
//
// decode_prevalidated() is also what the scalar batch workers run for each
// shot, inside a parallel region. It must neither check its input nor release a
// resident team; the public entries do both.
//
// A new route for one shot is one more branch in decode_prevalidated(), decided
// in serial_ensemble_route_policy.tpp.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_SINGLE_SHOT_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_SINGLE_SHOT_TPP

#include "simd/serial_ensemble_edge_i16.hpp"

namespace ldpc {

namespace ensemble_detail {

// The integer stores' call-shape reason: a call of fewer active shots than the
// store's measured per-shot crossover (runtime/call_shape.hpp) runs each shot
// on the store's per-shot route. Published on
// the counters of the bare ensemble and both repair pipelines
// (publish_non_cross_shot_executor) and by the prepared route readback.
inline constexpr const char* kIntegerPerShotCrossoverReason =
    "the active shot count is below the integer message store's measured "
    "per-shot crossover; each shot runs the store's per-shot route";

// The int16 member kernel's row object, in one place for the executor and the
// prepared route readback. Under node_lane_mode Auto the members' rows of at
// least kEdgeRowI16Width edges run the int16 edge-row object; Off keeps the
// integer member kernel as the literal scalar control. The sixteen-lane AVX2
// object is the one an unnamed cap runs on x86, AVX-512 hosts included,
// because on Zen 5 it decodes a shot faster than the thirty-two-lane AVX-512
// object.
// The AVX-512 object runs where the decoder named `backend='avx512'`
// (`named_avx512`).
inline runtime::CpuSimdBackend int16_member_edge_lanes(
    SerialEnsembleNodeLaneMode mode, bool named_avx512, bool allows_avx2,
    bool allows_neon) noexcept {
    if (mode != SerialEnsembleNodeLaneMode::Auto) {
        return runtime::CpuSimdBackend::Scalar;
    }
    return named_avx512 ? runtime::CpuSimdBackend::Avx512
           : allows_avx2 ? runtime::CpuSimdBackend::Avx2
           : allows_neon ? runtime::CpuSimdBackend::Neon
                         : runtime::CpuSimdBackend::Scalar;
}

// The witness a nonzero shot on that kernel publishes: the edge-row object
// (AVX-512 w32, AVX2 w16, NEON w8) when this host has one and a row reaches its
// sixteen-edge licence, the scalar member kernel (w1) otherwise; the
// executor's own rule
// (run_horizontal_batch_scalar_member_parallel_i16). The rule is
// restated here; test_route_readback pins this readback
// to the executor's counters on a narrow-row and a wide-row graph.
inline BackendWitness int16_member_kernel_witness(
    runtime::CpuSimdBackend edge_lanes, const std::vector<int>& csr_ptr) {
    const runtime::CpuSimdBackend tier =
        ensemble_simd::edge_row_i16_tier(edge_lanes);
    int widest = 0;
    for (size_t row = 0; row + 1 < csr_ptr.size(); ++row) {
        widest = std::max(widest, csr_ptr[row + 1] - csr_ptr[row]);
    }
    if (tier == runtime::CpuSimdBackend::Scalar ||
        widest < ensemble_simd::kEdgeRowI16Width) {
        return {};
    }
    return {tier == runtime::CpuSimdBackend::Avx512 ? SerialEnsembleBackend::Avx512
            : tier == runtime::CpuSimdBackend::Avx2 ? SerialEnsembleBackend::Avx2
                                                    : SerialEnsembleBackend::Neon,
            ensemble_simd::edge_row_i16_width(tier)};
}

}  // namespace ensemble_detail

template <typename T>
const std::vector<uint8_t>& SerialScheduleEnsemble<T>::decode(
    const std::vector<uint8_t>& syndrome) {
    const auto prepared = prepare_syndrome(syndrome);
    const ensemble_detail::ShotSyndromeState state =
        prepared.nonzero
            ? ensemble_detail::ShotSyndromeState::Nonzero
            : ensemble_detail::ShotSyndromeState::Zero;
    // Validated, and nothing of this call is allocated yet: the point where a
    // team an earlier batch left resident goes back. A single shot has no
    // cross-shot lane parallelism and never runs one. The transition lives on
    // the public entries, not in decode_prevalidated(), which batch
    // workers call per shot from inside a parallel region.
    release_priced_simd_scratch();
    return decode_prevalidated(
        prepared.view, ensemble_detail::PhysicalOutputMaterialisation::All, state);
}

// Internal scalar-worker entry point. The public single-shot API validates
// immediately above, while batch APIs preflight the complete batch before
// allocating outputs. Keeping the validation-free body private keeps a
// partially checked input away from the members' rounds and the selection.
template <typename T>
const std::vector<uint8_t>& SerialScheduleEnsemble<T>::decode_prevalidated(
    detail::SyndromeView syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    if (integer_lane_) {
        // The one-member integer delegate answers the shot on its own lane.
        return decode_integer_lane(syndrome, false, state);
    }
    if (direct_decoder_) {
        // The wrapper or owning batch call already validated this exact row.
        // The maintained decoder answers a zero syndrome algebraically, at
        // iteration zero.
        //
        // The row is classified once: the caller walked this row to validate it
        // and says which side of the classification it is on, so the schedule
        // does not walk it again. `Unknown` (a caller that did not classify)
        // asks the schedule.
        const auto& correction =
            (allow_zero_syndrome_shortcut_ && state == ensemble_detail::ShotSyndromeState::Zero)
                ? direct_decoder_->decode_prevalidated_zero_syndrome()
                : state == ensemble_detail::ShotSyndromeState::Unknown
                      ? direct_decoder_->decode_view(syndrome)
                      : direct_decoder_->decode_prevalidated(
                            syndrome, state == ensemble_detail::ShotSyndromeState::Nonzero);
        if (!accumulate_counters_) {
            counters_.reset();
            if (options_.collect_statistics &&
                options_.simd_mode == SerialEnsembleSimdMode::Auto) {
                counters_.auto_fallback_reason =
                    ensemble_detail::kSingleShotAutoReason;
            }
        }
        last_converged_ = direct_decoder_->last_converged();
        last_iterations_ = direct_decoder_->last_iters();
        // The bypass owns a maintained decoder rather than an ensemble
        // kernel, but selected_backend still names the within-shot executor
        // that actually handled a non-zero route. Iteration zero is the
        // algebraic zero-syndrome fast path: no BP kernel ran, so its truthful
        // executor remains Scalar/W1. Without this publication on real BP
        // work, an adopted maintained edge/wave kernel would be
        // indistinguishable from a scalar decline.
        if (last_iterations_ != 0) {
            ensemble_detail::publish_maintained_single_shot_backend(
                counters_, *direct_decoder_, members_.front().axis);
        }
        last_selected_member_ = -1;
        last_selected_axis_ = members_.front().axis;
        last_candidate_count_ = 0;
        last_converged_member_mask_.clear();
        if (last_converged_) {
            last_selected_member_ = 0;
            last_candidate_count_ = 1;
            last_converged_member_mask_.set(0);
        }
        return correction;
    }
    if (!accumulate_counters_) {
        counters_.reset();
        if (options_.collect_statistics) {
            if (options_.simd_mode == SerialEnsembleSimdMode::Auto) {
                counters_.auto_fallback_reason =
                    ensemble_detail::kSingleShotAutoReason;
            } else if (options_.simd_mode ==
                           SerialEnsembleSimdMode::Force &&
                       !int16_messages() && !int8_messages()) {
                // Force does not reject a single-shot decode: it runs the
                // scalar members below the active-lane floor (the
                // sequential loop, or the member team when member_team_serves)
                // exactly as batch_decode() of one row does, and publishes
                // the same floor reason (one shot is one active lane at most,
                // below kForcedActiveLaneFloor unconditionally). `Force` still
                // rejects an unavailable backend at construction. Force with
                // one member reaches here like any other count: that object
                // owns a member set, and the floor (not the member count)
                // is what keeps a single shot scalar.
                //
                // The two integer stores are the exception, and say nothing
                // here: the shot runs the configured message store's own
                // single-shot object: at Int16 the node-lane object where the
                // gate adopts and the integer member kernel otherwise; at Int8
                // the int8 lane's single-shot object at full width. Publishing
                // the floor sentence on either would name a fallback that did
                // not happen.
                counters_.auto_fallback_reason =
                    ensemble_simd::kForcedActiveLaneFloorReason;
            }
        }
        // This call's own classification record: the entry that validated the
        // row classified it in the same walk, and the reset above owns the
        // record it belongs in. A row handed over without an answer is
        // classified by resolve_zero_syndrome() below, which records its own.
        if (options_.collect_statistics &&
            state != ensemble_detail::ShotSyndromeState::Unknown) {
            ++counters_.zero_classification_shot_scans;
        }
    }
    // Resolved once here, before the route is chosen, so the composed routes
    // below (node lane, then the member team or the sequential loop) all read
    // the same answer and only one of them can ever walk the row.
    const ensemble_detail::ShotSyndromeState resolved =
        state != ensemble_detail::ShotSyndromeState::Unknown
            ? state
            : (resolve_zero_syndrome(syndrome, state)
                   ? ensemble_detail::ShotSyndromeState::Zero
                   : ensemble_detail::ShotSyndromeState::Nonzero);
    // The member team is a different partition (and a different finaliser) from
    // the single-worker routes below it.
    const bool team_route = member_team_serves(1);
    std::optional<runtime::CallBudgetScope> budget_scope;
    if (team_route) budget_scope.emplace();
    if (team_route) {
        // `decode()` has no thread argument, so the request is zero
        // (OMP_NUM_THREADS) exactly as the scalar member team resolves it.
        // (A batch worker clone decoding its shot from inside the batch's
        // region never lands here under the cohort: the predicate is false
        // inside any region.)
        run_path_parallel_shot(
            syndrome, 0, output_policy, resolved);
    } else if (!run_multi_member_node_lane(
                   syndrome, kNodeLaneSingleWorker,
                   output_policy, resolved)) {
        // The node-lane route declined (the usual case: every
        // random-permutation member family fails the mean-wave clause). Record
        // why on the node-lane reason surface (never on
        // auto_fallback_reason, which keeps its cross-shot meaning
        // byte-for-byte), then run the route the configured message store
        // has: the scalar ensemble path at a float precision, the integer
        // member kernel at int16 (which is where the message store lives; the
        // scalar ensemble path decodes in `T`).
        record_node_lane_decline_reason();
        if (vertical_int16_route()) {
            run_single_shot_vertical_int16(
                syndrome, output_policy, resolved);
        } else if (int16_messages()) {
            run_single_shot_int16(
                syndrome, output_policy, resolved);
        } else if (int8_messages()) {
            run_single_shot_int8(syndrome, output_policy, resolved);
        } else {
            run_multi_member(syndrome, output_policy, resolved);
        }
    }
    return output_;
}

// The one batch-of-one int16 input view, built once and read by both integer
// batch-one executors: the integer member kernel and, under a scalar cap,
// the scalar oracle. They differ in the worker request and in nothing else,
// so the view is built
// here.
template <typename T>
ensemble_simd::HorizontalBatchInput<T>
SerialScheduleEnsemble<T>::batch_one_int16_input(
    detail::SyndromeView syndrome,
    ensemble_detail::ShotSyndromeState state,
    int thread_count) const {
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    ensemble_simd::HorizontalBatchInput<T> input;
    input.check_count = pcm_->check_count;
    input.bit_count = pcm_->bit_count;
    input.edge_count = static_cast<int>(pcm_->csr_ind.size());
    input.csr_ptr = pcm_->csr_ptr.data();
    input.csr_ind = pcm_->csr_ind.data();
    input.csc_ptr = pcm_->csc_ptr.data();
    input.csc_ind = pcm_->csc_ind.data();
    input.allow_zero_syndrome_shortcut = allow_zero_syndrome_shortcut_;
    input.channel_llrs = channel_llrs_.data();
    input.syndromes = syndrome.data();
    input.shot_count = 1;
    input.syndrome_stride = checks;
    // This call resolved the shot's class before choosing the
    // route, so the driver reads that answer.
    input.shot_is_nonzero = ensemble_detail::shot_state_flag(state);
    input.member_orders = horizontal_member_orders_.data();
    input.member_processing_order =
        horizontal_member_processing_order_.empty()
            ? nullptr
            : horizontal_member_processing_order_.data();
    input.member_count = static_cast<int>(members_.size());
    // The batch route's own stride, read from the same field, so the two views
    // cannot describe different calls. It equals `check_count` on an
    // all-horizontal member set, which is the only set this precision admits.
    input.member_order_stride = any_axis_order_stride_;
    if (!horizontal_member_pair_plan_.empty()) {
        input.member_pair_plan = horizontal_member_pair_plan_.data();
        input.member_pair_steps = horizontal_member_pair_steps_.data();
        input.member_pair_plan_stride = horizontal_member_pair_stride_;
    }
    input.correction_limit = options_.correction_limit;
    input.max_iterations = options_.bp.max_iterations;
    input.vector_width =
        ensemble_simd::horizontal_narrow_vector_width(sizeof(std::int16_t));
    input.collect_statistics = options_.collect_statistics;
    input.thread_count = thread_count;
    input.schedule_flags = ensemble_simd::kScheduleFlagsPackedRefill;
    // `member_cutoff='arrival'`: the member team races its members (the
    // single-worker executor ignores the flag).
    if (options_.arrival_cutoff) {
        input.schedule_flags |= ensemble_simd::kScheduleArrival;
    }
    return input;
}

// The single-shot int16 route: the integer member kernel at one worker. Every
// int16 shot the member team does not serve lands here: a ShotParallel
// decode(), a batch below the store's per-shot crossover (one call per shot,
// on the batch's worker clones), and an in-region AsyncMemberCohort call. It is the member team's own
// executor at a width of one: a single shot fills one
// of the tile's sixteen lanes. Both execute
// the int16 oracle's arithmetic, so the published answer is the tile's; the
// member-pace schedule changes only the raw rows of members past the cutoff
// and the executed-round telemetry.
//
// Under a scalar cap the shot runs the int16 scalar oracle: the member-major
// reference the tile is gated against, the same schedule and running cutoff,
// so every raw per-member word equals the capped batch route's.
template <typename T>
void SerialScheduleEnsemble<T>::run_single_shot_int16(
    detail::SyndromeView syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    if (!int16_scalar_oracle()) {
        run_member_team_int16(syndrome, 1, output_policy, state);
        return;
    }
    if (!simd_output_i16_) {
        // Unreachable through any configured route (every Int16
        // configuration prepares eagerly at construction, and a clone under a
        // scalar cap prepares too) and a wrong answer
        // if it ever were, so it raises.
        LDPC_THROW("the int16 batch-one output was not prepared");
    }
    const ensemble_simd::HorizontalBatchInputI16 int16_input =
        make_int16_input(batch_one_int16_input(syndrome, state, 1));
    secs_attach(*simd_output_i16_, true, true);
    attach_int16_history(*simd_output_i16_);
    const ensemble_simd::HorizontalBatchReport report =
        ensemble_simd::run_horizontal_batch_scalar_i16(int16_input,
                                                       *simd_output_i16_);
    if (options_.collect_statistics) {
        add_backend_work_counters(counters_, report);
        counters_.effective_workers = report.effective_workers;
        counters_.effective_workers_min = report.effective_workers;
        publish_fixed_point_configuration_counters();
        counters_.auto_fallback_reason =
            ensemble_detail::kInt16ScalarOracleReason;
    }
    counters_.selected_backend = SerialEnsembleBackend::Scalar;
    counters_.selected_vector_width = report.selected_vector_width;
    // The oracle is a one-worker executor: there is no joined team to reopen
    // the scoring stage at, so the finaliser runs serially.
    finalise_int16_dense_shot(syndrome, output_policy, state, 1);
}

// The member team at int16: the float32 member team's structure at this
// precision, at most min(M, budget) workers on the member pace
// and the integer member kernel, whose arithmetic is the oracle's own and
// therefore the tile's, round for round. At a request of one worker it is the
// single-shot route (run_single_shot_int16).
//
// The policy's environment refusals are raised by the executor's
// caller exactly as the float32 member team raises them, so a
// `PathParallelLatency` request never means a team at one precision and a
// single-threaded executor at another.
template <typename T>
void SerialScheduleEnsemble<T>::run_member_team_int16(
    detail::SyndromeView syndrome,
    int num_threads,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    if (!simd_output_i16_) {
        // Unreachable through any configured route: every Int16
        // configuration prepares eagerly at construction.
        LDPC_THROW("the int16 batch-one output was not prepared");
    }
    if (!scalar_member_scratch_i16_) {
        scalar_member_scratch_i16_ = std::make_unique<
            ensemble_simd::HorizontalScalarMemberScratchI16>();
    }
    scalar_member_scratch_i16_->edge_lanes =
        ensemble_detail::int16_member_edge_lanes(
            options_.node_lane_mode,
            options_.backend_forced &&
                options_.backend_cap == runtime::CpuSimdBackend::Avx512,
            backend_allows(runtime::CpuSimdBackend::Avx2),
            backend_allows(runtime::CpuSimdBackend::Neon));
    const int workers = std::max(
        1,
        std::min(resolve_member_team_threads(num_threads),
                 static_cast<int>(members_.size())));
    const ensemble_simd::HorizontalBatchInput<T> input =
        batch_one_int16_input(syndrome, state, workers);
    const ensemble_simd::HorizontalBatchInputI16 int16_input =
        make_int16_input(input);
    secs_attach(*simd_output_i16_, true);
    attach_int16_history(*simd_output_i16_);
    const ensemble_simd::HorizontalBatchReport report =
        ensemble_simd::run_horizontal_batch_scalar_member_parallel_i16(
            int16_input, *simd_output_i16_, *scalar_member_scratch_i16_);
    member_team_granted_ = report.effective_workers;
    if (options_.collect_statistics) {
        add_backend_work_counters(counters_, report);
        // The partition record, published where every other route publishes
        // its own, and on a zero shot too: the team's
        // width is a property of the call.
        counters_.effective_workers = report.effective_workers;
        counters_.effective_workers_min = report.effective_workers;
        publish_fixed_point_configuration_counters();
        if (int16_scalar_oracle()) {
            counters_.auto_fallback_reason =
                ensemble_detail::kInt16ScalarOracleReason;
        }
    }
    // The per-member kernel, named. `Avx512NodeLane` on this surface means the
    // team ran the node-lane twin per member; `Scalar` means it ran the integer
    // member kernel, and `Avx512`/`Avx2`/`Neon` that kernel with its wide rows
    // on the int16 edge-row object (width 32 / 16 / 8). All are member teams and all
    // publish `effective_workers`; the pair is what tells a reader which.
    //
    // On a batch worker the pair accumulates across the worker's shots under
    // the batch reduction's own rule: the widest member kernel the worker ran.
    // A zero shot runs no round and reports Scalar/W1, so publishing each
    // shot's report would make the witness depend on shot order (a zero row
    // after a nonzero one erasing the edge-row witness). A standalone call
    // publishes its own report, so decode() of a zero shot reads Scalar/W1.
    const SerialEnsembleBackend backend =
        serial_ensemble_plain_backend(report.selected_backend);
    if (accumulate_counters_) {
        adopt_wider_backend(counters_, backend,
                            report.selected_vector_width);
    } else {
        counters_.selected_backend = backend;
        counters_.selected_vector_width = report.selected_vector_width;
    }
    // Under the arrival cutoff, the members whose proofs arrived first, to
    // which the finaliser restricts its candidates.
    if (report.arrival_raced) {
        arrival_admitted_ = report.arrival_admitted;
        arrival_admitted_active_ = true;
    }
    // The width the team was granted, handed to the scoring stage
    // exactly as the composed node-lane route hands it its own, so the M dense
    // posteriors are scored by the team. The granted number:
    // `report.effective_workers` is what the runtime staffed.
    finalise_int16_dense_shot(syndrome, output_policy, state,
                              report.effective_workers);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_SINGLE_SHOT_TPP
