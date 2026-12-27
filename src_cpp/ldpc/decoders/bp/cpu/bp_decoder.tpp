// bp_decoder.tpp
//
// Construction, configuration and decode() of BpDecoder<T>: the setters of the
// schedule and check update (which choose the route and rebind the kernel), the
// conversion of priors to LLR and ratio buffers, the degree caches and scratch
// sizes, and the checks of the input.
//
// Nothing here runs inside an iteration. The caches of the vertical schedule
// are sized by the shot entries that use them.

#ifndef LDPC_DECODERS_BP_CPU_BP_DECODER_TPP
#define LDPC_DECODERS_BP_CPU_BP_DECODER_TPP

#include "../../core/channel_llr.hpp"

namespace ldpc {

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

// Probability-based convenience constructor: wraps the crossover
// probabilities in a ChannelInput view and delegates to the main constructor
// below (with the default syndrome check interval of 1).
template <typename T>
BpDecoder<T>::BpDecoder(const PCM& pcm_,
                        const std::vector<T>& bsc_crossover_p,
                        int max_iterations_,
                        bool check_syndrome_,
                        T min_sum_offset_,
                        T min_sum_normalization_,
                        T min_sum_clamp_,
                        T product_sum_offset_,
                        T product_sum_normalization_,
                        T product_sum_clamp_,
                        const std::vector<int>* bit_order,
                        const std::vector<int>* check_order,
                        BpSchedule schedule_,
                        BpCheckUpdate check_update_,
                        bool layered,
                        const std::vector<std::vector<int>>* layers)
    : BpDecoder(pcm_,
                ChannelInput::from_probabilities(bsc_crossover_p),
                max_iterations_,
                check_syndrome_,
                1,
                min_sum_offset_,
                min_sum_normalization_,
                min_sum_clamp_,
                product_sum_offset_,
                product_sum_normalization_,
                product_sum_clamp_,
                bit_order,
                check_order,
                schedule_,
                check_update_,
                layered,
                layers) {}

// Public value-semantics boundary: capture exactly once, then enter the shared
// immutable-graph constructor used by composed owners and ensemble members.
template <typename T>
BpDecoder<T>::BpDecoder(const PCM& pcm_,
                        ChannelInput channel_input,
                        int max_iterations_,
                        bool check_syndrome_,
                        int syndrome_check_interval_,
                        T min_sum_offset_,
                        T min_sum_normalization_,
                        T min_sum_clamp_,
                        T product_sum_offset_,
                        T product_sum_normalization_,
                        T product_sum_clamp_,
                        const std::vector<int>* bit_order,
                        const std::vector<int>* check_order,
                        BpSchedule schedule_,
                        BpCheckUpdate check_update_,
                        bool layered,
                        const std::vector<std::vector<int>>* layers)
    : BpDecoder(detail::capture_pcm_graph(pcm_),
                channel_input,
                max_iterations_,
                check_syndrome_,
                syndrome_check_interval_,
                min_sum_offset_,
                min_sum_normalization_,
                min_sum_clamp_,
                product_sum_offset_,
                product_sum_normalization_,
                product_sum_clamp_,
                bit_order,
                check_order,
                schedule_,
                check_update_,
                layered,
                layers) {}

// Main constructor. Validates the configuration, sizes common buffers,
// converts the channel input into both message domains, builds the degree
// caches and binds the schedule kernel. Schedule-owned scratch is sized at
// its shot entry and then retained for later calls.
template <typename T>
BpDecoder<T>::BpDecoder(detail::PcmGraphPtr graph,
                        ChannelInput channel_input,
                        int max_iterations_,
                        bool check_syndrome_,
                        int syndrome_check_interval_,
                        T min_sum_offset_,
                        T min_sum_normalization_,
                        T min_sum_clamp_,
                        T product_sum_offset_,
                        T product_sum_normalization_,
                        T product_sum_clamp_,
                        const std::vector<int>* bit_order,
                        const std::vector<int>* check_order,
                        BpSchedule schedule_,
                        BpCheckUpdate check_update_,
                        bool layered,
                        const std::vector<std::vector<int>>* layers)
    // Members are initialised in declaration order (the list below matches
    // bp_decoder.hpp). Capture validates and copies the caller's public graph
    // fields, builds the complete canonical CSC, and publishes only const
    // storage before any schedule or worker can observe it.
    : max_iterations(max_iterations_),
      iterations_run(0),
      last_syndrome_satisfied(false),
      check_syndrome(check_syndrome_),
      syndrome_check_interval(checked_interval(syndrome_check_interval_)),
      min_sum_offset(min_sum_offset_),
      min_sum_normalization(min_sum_normalization_),
      min_sum_clamp(normalize_min_sum_clamp(min_sum_clamp_)),
      product_sum_offset(product_sum_offset_),
      product_sum_normalization(product_sum_normalization_),
      product_sum_clamp(normalize_product_sum_clamp(product_sum_clamp_)),
      schedule(schedule_),
      check_update(check_update_),
      decode_func(nullptr),
      executor_(
          bp_detail::BpPlan(std::move(graph), schedule_, check_update_),
          bp_detail::BpExecutorRole::MaintainedScalar),
      pcm(&executor_.plan().pcm()) {
    // LDPC_SIMD_BACKEND is one process-wide cap, including the maintained
    // within-shot kernels. The noexcept capability probes fail closed so an
    // internal query can never enter an unsafe object; the owning public
    // constructor turns a malformed cap into the same explicit
    // diagnostic as the direct and ensemble families.
    runtime::validate_process_simd_backend_cap();
    if (max_iterations < 0) {
        LDPC_THROW("max_iterations must be non-negative");
    }
    check_min_sum(check_update, min_sum_offset, min_sum_normalization, min_sum_clamp_);
    check_product_sum(check_update, product_sum_offset, product_sum_normalization,
                      product_sum_clamp_);
    if (!is_supported_schedule(schedule)) {
        LDPC_THROW("unsupported BP schedule");
    }
    // The channel wrapper must carry exactly one input form; anything else is
    // a caller bug worth failing loudly on.
    if (channel_input.llrs && channel_input.probabilities) {
        LDPC_THROW("Only one channel input type allowed");
    }
    if (!channel_input.llrs && !channel_input.probabilities) {
        LDPC_THROW("Must provide channel probabilities or llrs");
    }
    // Allocate once and reuse these buffers across decode
    // calls and thread-local clones.
    bit_to_check_msgs.resize(static_cast<size_t>(pcm->edge_count));
    check_to_bit_msgs.resize(static_cast<size_t>(pcm->edge_count));
    decoding_llrs.resize(static_cast<size_t>(pcm->bit_count));
    decoding_llrs_old.resize(static_cast<size_t>(pcm->bit_count));
    decoding.resize(static_cast<size_t>(pcm->bit_count));
    channel_llrs.resize(static_cast<size_t>(pcm->bit_count));
    channel_ratios.resize(static_cast<size_t>(pcm->bit_count));
    decoding_ratios.resize(static_cast<size_t>(pcm->bit_count));
    decoding_ratios_old.resize(static_cast<size_t>(pcm->bit_count));

    // Both message domains are populated regardless of the current check
    // update, so switching update rules later never needs a channel reload.
    if (channel_input.probabilities) {
        set_channel_llrs_from_probs(*channel_input.probabilities);
        set_channel_ratios_from_probs(*channel_input.probabilities);
    } else {
        set_channel_llrs_from_llrs(*channel_input.llrs);
        set_channel_ratios_from_llrs(*channel_input.llrs);
    }

    // Serial update orders. Built in the constructor body (not the init list)
    // because identity and validation both need bit_count and check_count
    // from the already-initialised pcm pointer.
    build_serial_order(serial_bit_order_, bit_order, pcm->bit_count,
                       "bit_order");
    build_serial_order(serial_check_order_, check_order, pcm->check_count,
                       "check_order");
    refresh_serial_order_identity();
    // The layered order is an update order, so it is installed here, on top of
    // the order policy above and never beside it: a decoder has one order
    // per axis and two sources naming it would be two decoders. A caller that
    // asked for both is refused.
    if (!layered && layers != nullptr) {
        LDPC_THROW(
            "layers= is a layer partition and only a layered iteration has one; "
            "layered=False refuses it rather than accepting a list nothing "
            "would read");
    }
    if (layered) {
        if (bit_order != nullptr || check_order != nullptr) {
            LDPC_THROW(
                "layered=True installs the update order from the layer "
                "partition; a supplied bit_order/check_order names a second "
                "one. Pass one of the two, not both");
        }
        layered_ = true;
        if (layers != nullptr) {
            layers_supplied_ = true;
            layer_groups_ = *layers;
        }
        adopt_layered_plan(
            build_layered_plan(schedule),
            schedule == BpSchedule::SerialHorizontalCheckwise);
    }
    refresh_serial_check_pair_plan();

    // Cache degree-derived scratch sizes and bind the active schedule/update
    // entry point before the first decode call.
    rebuild_caches();
    bind_decode_func();
    executor_.validate_maintained_admission();
    // After rebuild_caches(): the wave gate reads max_row_degree, which that
    // call is what fills in.
    refresh_column_visit();
    refresh_horizontal_wave_plan();
    // Version counters start at 1 and only increment, so no source ever reads
    // ~0, the value a fresh clone starts its last_* counters at: every clone
    // performs one full synchronisation first (thread_local_clone.tpp).
    channel_version = 1;
    config_version = 1;
}

// ---------------------------------------------------------------------------
// Serial update-order helpers (one builder, one identity flag)
// ---------------------------------------------------------------------------

// Apply the order policy to a single stored order. A supplied (non-null)
// order is validated and copied; a null order becomes identity.
template <typename T>
void BpDecoder<T>::build_serial_order(std::vector<int>& order_out,
                                      const std::vector<int>* supplied,
                                      int n,
                                      const char* name) {
    bp::build_serial_order(order_out, supplied, n, name);
}

// Identity is configuration metadata; a decode borrows the stored permutation
// only when it changes traversal. No matrix or output is permuted.
template <typename T>
void BpDecoder<T>::refresh_serial_order_identity() noexcept {
    const auto identity = [](const std::vector<int>& order) {
        for (size_t step = 0; step < order.size(); ++step) {
            if (order[step] != static_cast<int>(step)) return false;
        }
        return true;
    };
    serial_bit_order_identity_ = identity(serial_bit_order_);
    serial_check_order_identity_ = identity(serial_check_order_);
}

// The layered update order, in the two halves the header describes.
//
// One source, two partitions. Both arrive through the shared layer plan
// (utils/axis_layer_plan.hpp): with no `layer_groups_` it is the canonical
// colouring of the update axis (DSATUR on the checks, WeightAscending on the
// bits: `single_path_colouring`), and with them it is the caller's own exact
// cover, and the plan validates that cover as it builds. Building the plan
// is therefore the whole of the validation, which is what lets the pure half
// stand in front of a mutation.
//
// The index space, once more where it is consumed: a group holds units of the
// scheduled axis (check rows for the horizontal iteration, bit columns for the
// vertical one).
template <typename T>
std::shared_ptr<const axis_layering::AxisLayerPlan>
BpDecoder<T>::build_layered_plan(BpSchedule requested) const {
    const bool horizontal =
        requested == BpSchedule::SerialHorizontalCheckwise;
    const bool vertical = requested == BpSchedule::SerialVerticalBitwise;
    if (!horizontal && !vertical) {
        LDPC_THROW(
            "layered=True needs a serial schedule to layer: a flooding iteration "
            "updates every node in one pass and has no order to partition. "
            "Use SerialHorizontalCheckwise or SerialVerticalBitwise");
    }
    // A supplied cover is a cover of one axis. On a non-square matrix the same
    // list can be a valid cover of the check rows and an invalid cover of the
    // bit columns, so this call is where an axis change is refused, before
    // the caller's decoder has moved. One decoder is one path, so the colouring
    // it asks for is the single-path one.
    return axis_layering::AxisLayerPlan::build(
        *pcm, horizontal, layers_supplied_ ? &layer_groups_ : nullptr,
        single_path_colouring({}, horizontal, layers_supplied_));
}

// The other axis is reset to identity. A layered decoder visits one axis; the
// other order is not consulted by its kernel, and leaving a stale layered
// permutation there would make `bit_order()` / `check_order()` report a
// partition this decoder is not running.
template <typename T>
void BpDecoder<T>::adopt_layered_plan(
    const std::shared_ptr<const axis_layering::AxisLayerPlan>& plan,
    bool horizontal) {
    std::vector<int>& target = horizontal ? serial_check_order_
                                          : serial_bit_order_;
    std::vector<int>& other = horizontal ? serial_bit_order_
                                         : serial_check_order_;
    target = plan->layered_identity_order();
    other.resize(static_cast<size_t>(horizontal ? pcm->bit_count
                                                : pcm->check_count));
    std::iota(other.begin(), other.end(), 0);
    refresh_serial_order_identity();
    layer_count_ = plan->layer_count();
    median_layer_size_ = plan->median_layer_size();
    // The route table is asked with the real geometry, once, here: the
    // answer is baked into the executor's stored plan and a
    // call is a band lookup with no policy work of its own.
    executor_.set_layer_geometry(true,
                                 static_cast<size_t>(layer_count_),
                                 median_layer_size_);
}

// R = 2 pair plan of the stored check order. Only the serial-horizontal
// checkwise iteration has a fused body to run, so no other schedule pays either the
// pass or the storage; the plan is dropped entirely when nothing commutes, so a
// matrix whose consecutive rows always share a bit keeps the plain loop and an
// empty vector.
template <typename T>
void BpDecoder<T>::refresh_serial_check_pair_plan() {
    if (schedule != BpSchedule::SerialHorizontalCheckwise ||
        pcm == nullptr || pcm->check_count == 0) {
        serial_check_pair_plan_.clear();
        serial_check_pair_plan_.shrink_to_fit();
        return;
    }
    std::vector<int> stamp_scratch;
    // The returned pair count is the ensemble's telemetry:
    // `serial_check_row_pairs_enabled()` reads the plan itself.
    bp::build_serial_row_pair_plan(
        pcm->csr_ptr.data(),
        pcm->csr_ind.empty() ? nullptr : pcm->csr_ind.data(),
        serial_check_order_,
        pcm->bit_count,
        stamp_scratch,
        serial_check_pair_plan_);
}

// ---------------------------------------------------------------------------
// Decode entry point
// ---------------------------------------------------------------------------

// Forward to the kernel bound by the dispatch table. The configuration
// branch (schedule x update) was resolved when the decoder was configured,
// so this is a single indirect call per decode.
// The shipped container entry point keeps its exact signature (the release
// consumer's `ExactConstSyndromeDecoder` concept pins the member-pointer type)
// and forwards to the row body. Nothing is copied: a vector converts to a
// view.
template <typename T>
std::vector<uint8_t>& BpDecoder<T>::decode(
    const std::vector<uint8_t>& syndrome) {
    return decode_view(syndrome);
}

template <typename T>
std::vector<uint8_t>& BpDecoder<T>::decode_view(
    detail::SyndromeView syndrome) {
    if (!decode_func) {
        bind_decode_func();
    }
#ifndef NDEBUG
    debug_validate_degree_cache();
#endif
    // The zero budget is the BP-disabled route: one predictable branch at the
    // shot boundary, which no row, edge, or iteration loop pays for.
    if (max_iterations == 0) {
        return decode_no_iterations(syndrome);
    }
    return executor_.run_maintained(*this, decode_func, syndrome);
}

// Publish the complete public hard/LLR handoff state for a zero budget. This
// is the maintained "BP disabled" route used by BP+OSD/LSD: the channel prior
// is the only available soft information, while a nonzero target has not
// converged. Keep the hard-decision rule aligned with the configured schedule
// so this entry point is also a faithful bare-BP result. Inactive
// ratio/message scratch is intentionally not refreshed for LLR-domain routes.
template <typename T>
std::vector<uint8_t>& BpDecoder<T>::decode_no_iterations(
    detail::SyndromeView syndrome) {
    const auto prepared = prepare_syndrome(syndrome);
    syndrome = prepared.view;
    if (!prepared.nonzero && allows_zero_syndrome_shortcut()) {
        publish_zero_syndrome_state();
        return decoding;
    }

    if (check_update ==
        BpCheckUpdate::ProductSumProbabilityRatios) {
        // Match the ratio-domain exit contract exactly: the public LLR is the
        // logarithm of the clamped ratio, which can intentionally differ from
        // an extreme caller-supplied channel LLR.
        publish_decoding_ratios(channel_ratios.data());
        for (int bit = 0; bit < pcm->bit_count; ++bit) {
            decoding[static_cast<size_t>(bit)] =
                hard_decision_from_ratio(
                    channel_ratios[static_cast<size_t>(bit)]);
        }
    } else {
        std::copy(
            channel_llrs.begin(), channel_llrs.end(),
            decoding_llrs.begin());
    }

    if (schedule == BpSchedule::SerialVerticalBitwise ||
        schedule == BpSchedule::SerialHorizontalCheckwise) {
        publish_strict_hard_decision();
    } else if (
        check_update != BpCheckUpdate::ProductSumProbabilityRatios) {
        for (int bit = 0; bit < pcm->bit_count; ++bit) {
            decoding[static_cast<size_t>(bit)] =
                hard_decision_from_llr(
                    channel_llrs[static_cast<size_t>(bit)]);
        }
    }

    iterations_run = 0;
    last_syndrome_satisfied = false;
    // The zero-budget route runs no round either, so it cannot have
    // stopped mid-iteration. (The all-zero-syndrome arm above already cleared the
    // flag through publish_zero_syndrome_state().)
    last_stop_was_mid_iteration = false;
    return decoding;
}

// Internal batch/ensemble entry point used only after an owning API has
// preflighted the complete input batch. Schedule drivers still call
// validate_syndrome(), but the exact current row is marked as already checked
// for the duration of this call. Restoring the previous marker on both return
// and throw keeps a failed decode from weakening later public validation.
template <typename T>
std::vector<uint8_t>& BpDecoder<T>::decode_prevalidated(
    detail::SyndromeView syndrome, bool nonzero) {
    const auto previous = prepared_row_marker_.snapshot();
    prepared_row_marker_.install(syndrome, nonzero);
    const detail::ScopeExit restore([&]() noexcept {
        prepared_row_marker_.restore(previous);
    });
    return decode_view(syndrome);
}

// The classified-zero twin of decode_prevalidated(). It performs decode_view()'s
// shot-boundary work in the same order (bind the dispatch entry, run the
// debug degree-cache assertion) and
// then publishes exactly what every
// schedule's own all-zero arm publishes. The two differences from letting the
// schedule run are that the row is not walked a second time and that the
// prevalidated marker is not needed, because no validation is reached.
template <typename T>
std::vector<uint8_t>& BpDecoder<T>::decode_prevalidated_zero_syndrome() {
    if (!decode_func) {
        bind_decode_func();
    }
#ifndef NDEBUG
    debug_validate_degree_cache();
#endif
    // Both arms decode_view() could reach, decode_no_iterations() and the
    // bound schedule, publish this and nothing else for an all-zero row.
    publish_zero_syndrome_state();
    return decoding;
}

// ---------------------------------------------------------------------------
// Configuration changes
// ---------------------------------------------------------------------------

// Rebuild row/column degree caches from the PCM and (re)size all
// degree-bounded scratch buffers. Runs at construction and on demand; the
// scratch buffers are sized to the *maximum* degree so one
// allocation serves every row/column for the lifetime of the decoder.
template <typename T>
void BpDecoder<T>::rebuild_caches() {
    horizontal_edge_rows_.reset();
    row_degree.assign(static_cast<size_t>(pcm->check_count), 0);
    col_degree.assign(static_cast<size_t>(pcm->bit_count), 0);
    max_row_degree = 0;
    max_col_degree = 0;
    for (int r = 0; r < pcm->check_count; ++r) {
        const int deg = pcm->csr_ptr[static_cast<size_t>(r + 1)] - pcm->csr_ptr[static_cast<size_t>(r)];
        row_degree[static_cast<size_t>(r)] = deg;
        if (deg > max_row_degree) {
            max_row_degree = deg;
        }
        // Column degrees are accumulated from
        // the canonical CSR walk.
        for (int k = pcm->csr_ptr[static_cast<size_t>(r)];
             k < pcm->csr_ptr[static_cast<size_t>(r + 1)];
             ++k) {
            const int col = pcm->csr_ind[static_cast<size_t>(k)];
            col_degree[static_cast<size_t>(col)]++;
        }
    }
    for (int c = 0; c < pcm->bit_count; ++c) {
        const int deg = col_degree[static_cast<size_t>(c)];
        if (deg > max_col_degree) {
            max_col_degree = deg;
        }
    }
    // Scratch buffers are sized once from the maximum row/column degrees so
    // the schedule kernels can reuse them without per-iteration allocations.
    check_tanh_scratch.resize(static_cast<size_t>(max_row_degree));
    check_sign_scratch.resize(static_cast<size_t>(max_row_degree));
    check_prefix_prod_scratch.resize(static_cast<size_t>(max_row_degree));
    check_E_scratch.resize(static_cast<size_t>(max_row_degree));
    bit_prefix_prod_scratch.resize(static_cast<size_t>(max_col_degree));
    row_sign_scratch.resize(static_cast<size_t>(max_row_degree));
    refresh_horizontal_edge_rows();
    // Vertical scalar caches stay lazy. The owning min-sum shot entry and
    // product-sum cache initialisers size them before use, so horizontal-only
    // decoders allocate none of them. Existing capacities survive a rebuild.
    // vertical_partial_scratch follows the same shot entry rule.
    // Structure moved, so the checkpoint tracker's prior-decision template is
    // stale.
    invalidate_serial_step_prior();
    ++config_version;
}

// ---------------------------------------------------------------------------
// Value-semantics decode wrappers
// ---------------------------------------------------------------------------

template <typename T>
void BpDecoder<T>::decode_into(const std::vector<uint8_t>& syndrome,
                               std::vector<uint8_t>& decoding_out,
                               int* iters_out) {
    auto& decoding_ref = decode(syndrome);
    decoding_out.assign(decoding_ref.begin(), decoding_ref.end());
    if (iters_out) {
        *iters_out = iterations_run;
    }
}

template <typename T>
void BpDecoder<T>::decode_into(const std::vector<uint8_t>& syndrome,
                               std::vector<uint8_t>& decoding_out,
                               int* iters_out,
                               bool* converged_out) {
    auto& decoding_ref = decode(syndrome);
    decoding_out.assign(decoding_ref.begin(), decoding_ref.end());
    if (iters_out) {
        *iters_out = iterations_run;
    }
    if (converged_out) {
        *converged_out = last_syndrome_satisfied;
    }
}

// ---------------------------------------------------------------------------
// Schedule and update selection
// ---------------------------------------------------------------------------

// Validate before mutate. Both setters must resolve the requested
// (schedule, check_update) pair before they assign anything, so that an
// unsupported pair is a pure rejection: nothing observable moves, and a caught
// exception leaves a decoder whose getters and bound kernel still describe the
// configuration it is decoding with.
template <typename T>
void BpDecoder<T>::set_schedule(BpSchedule s) {
    if (!is_supported_schedule(s)) {
        LDPC_THROW("unsupported BP schedule");
    }
    // Validate before mutate applies to the layered order too, and to all of
    // it. A layered decoder cannot move to a flooding schedule, and (the
    // case a bare enumerator check would miss) a caller-supplied cover of
    // one axis need not be a cover of the other on a non-square matrix.
    // Building the plan for the requested schedule checks both and touches
    // nothing; the plan built here is the one adopted below, so the check and
    // the commit cannot disagree about what was validated.
    std::shared_ptr<const axis_layering::AxisLayerPlan> layered_plan;
    if (layered_) {
        layered_plan = build_layered_plan(s);
    }
    const DecodeFunc resolved =
        resolve_decode_func(s, check_update, round_minimum_history_);
    const bp_detail::BpExecutor<T> next_executor =
        executor_.with_execution(s, check_update);
    next_executor.validate_maintained_admission();
    executor_ = next_executor;
    pcm = &executor_.plan().pcm();
    schedule = s;
    decode_func = resolved;
    // A layered decoder's order follows its axis. The layer partition is a
    // property of (matrix, axis), so moving the schedule to the other serial
    // axis means colouring the other axis. Every transition this cannot serve
    // was refused above, before anything moved; adopting cannot fail.
    if (layered_) {
        adopt_layered_plan(layered_plan,
                           s == BpSchedule::SerialHorizontalCheckwise);
    }
    // The fused body exists on the checkwise iteration only, so the plan follows
    // the schedule in and out; so does the EveryLayer wave plan, which follows
    // the axis the new schedule visits.
    refresh_serial_check_pair_plan();
    refresh_serial_layer_checkpoint_plan();
    refresh_column_visit();
    // The node-lane layout follows the schedule the same way: it exists only
    // on the serial-horizontal min-sum iteration.
    refresh_horizontal_wave_plan();
    ++config_version;
}

template <typename T>
void BpDecoder<T>::set_check_update(BpCheckUpdate update) {
    check_min_sum(update, min_sum_offset, min_sum_normalization, min_sum_clamp);
    check_product_sum(update, product_sum_offset, product_sum_normalization, product_sum_clamp);
    const DecodeFunc resolved =
        resolve_decode_func(schedule, update, round_minimum_history_);
    const bp_detail::BpExecutor<T> next_executor =
        executor_.with_execution(schedule, update);
    next_executor.validate_maintained_admission();
    executor_ = next_executor;
    pcm = &executor_.plan().pcm();
    check_update = update;
    decode_func = resolved;
    if (channel_ratios_stale_ && update == BpCheckUpdate::ProductSumProbabilityRatios) {
        follow_channel_llrs();
        ++channel_version;
    }
    // The node lane is a MinSum-only sibling. Refresh its cached
    // configuration-time decision on both transitions so the route witness
    // cannot remain true under ProductSum (or remain false after returning to
    // MinSum).
    refresh_horizontal_wave_plan();
    ++config_version;
}

// The round-minimum history plane. Resolved first, so a refused pair (the
// ratio-domain update) moves nothing; the plane is sized before the kernel is
// rebound, so a failed allocation leaves the decoder as it was. No config
// version moves: the flag is not part of the block clones synchronise, and an
// owner that keeps the plane sets it on each of its own clones.
template <typename T>
void BpDecoder<T>::set_round_minimum_history(bool enabled) {
    if (enabled == round_minimum_history_) {
        return;
    }
    const DecodeFunc resolved =
        resolve_decode_func(schedule, check_update, enabled);
    if (enabled) {
        round_minimum_llrs_.assign(static_cast<size_t>(pcm->bit_count),
                                   static_cast<T>(0));
    } else {
        std::vector<T>().swap(round_minimum_llrs_);
    }
    round_history_ = LlrHistory<T>{};
    round_minimum_history_ = enabled;
    decode_func = resolved;
}

// ---------------------------------------------------------------------------
// Channel-prior updates
// ---------------------------------------------------------------------------
// Both stored domains are always refreshed together (see the constructor
// note); the channel_version bump tells cached batch clones to re-copy.

template <typename T>
void BpDecoder<T>::update_channels(const std::vector<T>& channel_probs) {
    const std::vector<T>* source = &channel_probs;
    std::vector<T> alias_scratch;
    if (&channel_probs == &channel_llrs ||
        &channel_probs == &channel_ratios) {
        alias_scratch = channel_probs;
        source = &alias_scratch;
    }
    set_channel_llrs_from_probs(*source);
    set_channel_ratios_from_probs(*source);
    channel_ratios_stale_ = false;
    // The checkpoint tracker's prior hard decision follows the channel.
    invalidate_serial_step_prior();
    ++channel_version;
}

template <typename T>
template <typename Source>
void BpDecoder<T>::load_llrs(std::span<const Source> llrs) {
    channel_llr_shortcut_ =
        !channel_detail::load_bounded_llrs(llrs, std::span<T>(channel_llrs), bp::prior_bound<T>());
    if (llrs.size() < channel_llrs.size()) refresh_channel_facts();
    channel_ratios_stale_ = true;
    if (check_update == BpCheckUpdate::ProductSumProbabilityRatios) follow_channel_llrs();
    invalidate_serial_step_prior();
    ++channel_version;
}

template <typename T>
void BpDecoder<T>::follow_channel_llrs() {
    set_channel_ratios_from_llrs(channel_llrs);
    channel_ratios_stale_ = false;
}

template <typename T>
void BpDecoder<T>::copy_channel(const BpDecoder& peer) noexcept {
    assert(pcm->bit_count == peer.pcm->bit_count);
    std::copy(peer.channel_llrs.begin(), peer.channel_llrs.end(), channel_llrs.begin());
    if (!peer.channel_ratios_stale_) {
        std::copy(peer.channel_ratios.begin(), peer.channel_ratios.end(), channel_ratios.begin());
    }
    channel_llr_shortcut_ = peer.channel_llr_shortcut_;
    channel_ratios_stale_ = peer.channel_ratios_stale_;
    invalidate_serial_step_prior();
    ++channel_version;
}

// Convert crossover probabilities into channel LLRs:
// llr = log((1 - p) / p), with p clamped into [p_min, U] (U being the
// greatest value of T below one half whose prior clears the flooding
// hard-decision band, see decoders/core/channel_llr.hpp), so the prior stays
// finite and every schedule reads a clamped p as not flipped (probabilities
// above one half would flip the prior's sign).
template <typename T>
void BpDecoder<T>::set_channel_llrs_from_probs(const std::vector<T>& channel_probs) {
    if (!channel_detail::matches_bit_count(channel_probs.size(), pcm->bit_count)) {
        LDPC_THROW("channel_probs size does not match bit_count");
    }
    channel_detail::validate_finite_channel_probabilities(channel_probs);
    for (int i = 0; i < pcm->bit_count; ++i) {
        channel_llrs[static_cast<size_t>(i)] =
            channel_detail::bsc_prob_to_llr_prevalidated<T>(
                channel_probs[static_cast<size_t>(i)]);
    }
    refresh_channel_facts();
}

template <typename T>
void BpDecoder<T>::set_channel_llrs_from_llrs(const std::vector<T>& llrs) {
    if (!channel_detail::matches_bit_count(llrs.size(), pcm->bit_count)) {
        LDPC_THROW("channel_llrs size does not match bit_count");
    }
    channel_detail::validate_finite_llrs(llrs);
    // Caller-supplied finite LLRs load under the prior bound
    // (bp::saturate_priors, bp/shared/bp_numerics.hpp), which every round's
    // proof starts from; negative values may encode priors above one half.
    bp::saturate_priors(llrs.data(), channel_llrs.data(), pcm->bit_count);
    refresh_channel_facts();
}

// The batch path's channel question, answered here once per channel write:
// the zero-syndrome shortcut needs no LLR negative (its ratio-domain half
// stays a call-time read of the public channel_ratios). Every channel LLR is
// finite: validated priors load under the prior bound.
template <typename T>
void BpDecoder<T>::refresh_channel_facts() noexcept {
    assert(std::all_of(channel_llrs.begin(), channel_llrs.end(),
                       [](T value) { return std::isfinite(value); }));
    channel_llr_shortcut_ =
        bp::allows_zero_syndrome_shortcut(channel_llrs.data(), pcm->bit_count);
}

// Convert crossover probabilities into channel ratios:
// ratio = (1 - p) / p, with p clamped into [p_min, 1 - p_min]. Note the
// wider clamp than the LLR path: the ratio domain represents "likely
// flipped" priors naturally as ratios below one.
template <typename T>
void BpDecoder<T>::set_channel_ratios_from_probs(const std::vector<T>& channel_probs) {
    if (!channel_detail::matches_bit_count(channel_probs.size(), pcm->bit_count)) {
        LDPC_THROW("channel_probs size does not match bit_count");
    }
    constexpr T p_min = FloatTraits<T>::p_min();
    // The upper clamp, the sibling of the LLR clamp, must lie strictly below
    // one at each precision: `1 - p_min` rounds to exactly 1.0f in float32
    // (p_min is far below the float32 spacing at 1.0), so
    // channel_detail::clamp_bound_strictly_below supplies the bound; float64
    // is bit-identical.
    const T upper = channel_detail::clamp_bound_strictly_below(
        static_cast<T>(1.0));
    for (int i = 0; i < pcm->bit_count; ++i) {
        T p = channel_probs[static_cast<size_t>(i)];
        if (p < p_min) {
            p = p_min;
        }
        if (p > upper) {
            p = upper;
        }
        channel_ratios[static_cast<size_t>(i)] = prob1_to_ratio(p);
    }
}

template <typename T>
void BpDecoder<T>::set_channel_ratios_from_llrs(const std::vector<T>& llrs) {
    if (!channel_detail::matches_bit_count(llrs.size(), pcm->bit_count)) {
        LDPC_THROW("channel_llrs size does not match bit_count");
    }
    for (int i = 0; i < pcm->bit_count; ++i) {
        channel_ratios[static_cast<size_t>(i)] = llr_to_ratio(llrs[static_cast<size_t>(i)]);
    }
}

// ---------------------------------------------------------------------------
// Convergence-check pacing and posterior publication
// ---------------------------------------------------------------------------

// Decide whether iteration `iter` (zero-based) should test convergence.
// The final iteration always checks so last_syndrome_satisfied is accurate;
// otherwise checks happen every syndrome_check_interval iterations.
template <typename T>
bool BpDecoder<T>::should_check_syndrome(int iter) const {
    if (!check_syndrome) {
        return false;
    }
    if (iter == max_iterations - 1) {
        return true;
    }
    if (syndrome_check_interval <= 1) {
        return true;
    }
    return ((iter + 1) % syndrome_check_interval) == 0;
}

// Publish the currently active posterior buffer to the public view used by
// bindings, tests, and follow-on logical-observable helpers. Needed by the
// single-scan schedules, whose ping-pong buffers may finish a decode with
// the freshest posterior in decoding_llrs_old.
template <typename T>
void BpDecoder<T>::publish_decoding_llrs(const T* active_llrs) {
    if (active_llrs != decoding_llrs.data()) {
        std::copy(active_llrs, active_llrs + pcm->bit_count, decoding_llrs.begin());
    }
}

// Ratio-domain schedules keep their iterative state multiplicative. Publish
// both public posterior views once at the exit boundary so BP+OSD/BP+LSD
// receive the current signed soft information without adding logarithms to an
// iteration, row, or edge loop.
template <typename T>
void BpDecoder<T>::publish_decoding_ratios(const T* active_ratios) {
    if (active_ratios != decoding_ratios.data()) {
        std::copy(
            active_ratios, active_ratios + pcm->bit_count,
            decoding_ratios.begin());
    }
    for (int bit = 0; bit < pcm->bit_count; ++bit) {
        decoding_llrs[static_cast<size_t>(bit)] = std::log(
            clamp_ratio(decoding_ratios[static_cast<size_t>(bit)]));
    }
}

// ---------------------------------------------------------------------------
// Input validation
// ---------------------------------------------------------------------------

template <typename T>
void BpDecoder<T>::validate_syndrome(detail::SyndromeView syndrome) const {
    if (prepared_row_marker_.matches(syndrome)) {
        return;
    }
    syndrome_detail::validate(syndrome, pcm->check_count);
}

template <typename T>
syndrome_detail::PreparedRow BpDecoder<T>::prepare_syndrome(
    detail::SyndromeView syndrome) const {
    if (prepared_row_marker_.matches(syndrome)) {
        return {syndrome, prepared_row_marker_.nonzero()};
    }
    return syndrome_detail::prepare_row(
        syndrome, pcm->check_count);
}

template <typename T>
void BpDecoder<T>::validate_syndrome_batch(
    detail::SyndromeRowsView syndromes) const {
    // The flat twin of the nested preflight below.
    syndrome_detail::validate_batch(syndromes, pcm->check_count);
}

template <typename T>
void BpDecoder<T>::validate_syndrome_batch(const std::vector<std::vector<uint8_t>>& syndromes) const {
    syndrome_detail::validate_batch(syndromes, pcm->check_count);
}

// Resolve a user-facing thread-count request (<= 0 means "OpenMP default")
// into a concrete positive worker count. Without OpenMP the answer is
// always 1 and batch decode degrades gracefully to a serial loop.
template <typename T>
int BpDecoder<T>::resolve_thread_count(int num_threads) const {
    return batch_detail::resolve_thread_count<
        batch_detail::SerialThreadFallback::ForceSingle>(num_threads);
}

#ifndef NDEBUG
// Debug-only spot check (first few rows) that the cached degrees match the
// captured PCM, catching a path that skipped rebuild_caches().
template <typename T>
void BpDecoder<T>::debug_validate_degree_cache() const {
    const int rows = std::min(pcm->check_count, 4);
    for (int r = 0; r < rows; ++r) {
        const int deg = pcm->csr_ptr[static_cast<size_t>(r + 1)] - pcm->csr_ptr[static_cast<size_t>(r)];
        if (row_degree[static_cast<size_t>(r)] != deg) {
            LDPC_THROW("row_degree cache mismatch");
        }
    }
}
#endif

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_BP_DECODER_TPP
