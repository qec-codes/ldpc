// serial_schedule_ensemble.tpp
//
// The first unit of SerialScheduleEnsemble<T> (serial_schedule_ensemble.hpp,
// which also explains the symbols): the helpers that the route policy and the
// execution share, construction, the capture of the channel, the tables of the
// score, and the set of member decoders.
//
// These orders decide the output bytes, in all units: candidates are visited by
// ascending id; the prior NLL adds the original LLRs in bit order, in double;
// the L2 norms of failed members are computed in member and bit order before a
// fixed-order sum in double, one division by the number of members and one
// cast. Do not vectorise or reorder these scalar reference sums.
//
// The units, in the order in which serial_schedule_ensemble.hpp includes them.
// The order must not change:
//
//     serial_schedule_ensemble.tpp         shared helpers, construction
//     serial_ensemble_members.tpp          member orders and fingerprints
//     serial_ensemble_selection.tpp        score, selection, aggregate;
//                                          with serial_ensemble_member_rounds.inc
//                                          and serial_ensemble_finalise.inc
//     serial_ensemble_single_shot.tpp      decode() and the route of one shot
//     serial_ensemble_int8.tpp             the int8 members; with
//                                          serial_ensemble_int8_batch.inc
//     serial_ensemble_int16.tpp            the vertical int16 route
//     serial_ensemble_logical.tpp          observables and their setters
//     serial_ensemble_route_policy.tpp     which executor serves a call; with
//                                          serial_ensemble_chunk_memory.inc
//     serial_ensemble_float_executors.tpp  member teams and batch chunks
//     serial_ensemble_batch.tpp            the batch entries
//     serial_ensemble_integer_lane.tpp     one integer member
//
// A new member function goes into the unit of its concern. A new concern is a
// new unit at the end of the include list.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_SCHEDULE_ENSEMBLE_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_SCHEDULE_ENSEMBLE_TPP

#include "../bp/cpu/simd/vertical_wave_i16.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ldpc {

// The options enum -> per-chunk byte budget map, in one place: the Auto
// pricing mirror and the execution loop must pass the identical value or the
// mirror misprices.
inline size_t horizontal_chunk_budget_bytes(
    SerialEnsembleChunkByteBudget value) {
    switch (value) {
        case SerialEnsembleChunkByteBudget::Throughput:
            return ensemble_simd::kThroughputChunkBytes;
        case SerialEnsembleChunkByteBudget::Default:
        default:
            return ensemble_simd::kMaximumForcedChunkBytes;
    }
}

// The L2 denominator of the first-two row, in one place: the resident-team
// path and the serial tail that may recompute it must produce the identical
// double, and a second spelling is how they would stop doing so.
//
// Sum of squares in `double` over eight lanes (lane `k` takes the bits with
// `bit % 8 == k` in ascending order, the lanes are added in ascending lane
// order) and then one `std::sqrt`. Where finite posteriors' squares
// overflow double, the same lanes sum the squares of each LLR divided by
// ensemble_detail::kL2OverflowScale and the root comes back negated, never
// scaled back (the norm may lie beyond double): a consumer divides each LLR
// by the scale, then by -d. Where nonzero squares sum below the normal range,
// the same lanes sum the squares of each LLR divided by
// ensemble_detail::kL2UnderflowScale and the root is scaled back: a positive
// norm, so no nonzero row reads as the zero vector; where that norm would be
// subnormal, the root comes back negated instead, and the consumer divides
// each LLR by the scale its magnitude names (l2_scaled_root_factor), then by
// -d, so the row's terms stay unit-length. A row whose squares sum to
// a normal finite value takes the first sum unchanged, and a non-finite LLR
// still yields a non-finite value. Eight lanes: the
// worst-case relative error against the exactly-rounded
// norm is no larger than a single accumulator's, the lanes break the add
// dependency chain (vectorisable under -fno-fast-math), and both are far below
// the `float` granularity the aggregate is published at. The lane count is
// fixed, so the value is reproducible across thread counts, ISAs and chunk
// partitions, and the resident team and the serial tail call this one function.
// It and its lane sum are always inlined, and the rare underflow sum runs out of
// line in the cold section (serial_ensemble_l2_underflow_norm), so an ordinary
// row's norm is the same inlined loop at every call site.
template <typename Scalar>
LDPC_ALWAYS_INLINE double serial_ensemble_l2_sum_of_squares(const Scalar* llrs, size_t bits,
                                                            double scale) noexcept {
    constexpr size_t kLanes = 8;
    double lane[kLanes] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    size_t bit = 0;
    for (; bit + kLanes <= bits; bit += kLanes) {
        for (size_t k = 0; k < kLanes; ++k) {
            const double value = static_cast<double>(llrs[bit + k]) / scale;
            lane[k] += value * value;
        }
    }
    for (size_t k = 0; bit < bits; ++bit, ++k) {
        const double value = static_cast<double>(llrs[bit]) / scale;
        lane[k] += value * value;
    }
    double sum = 0.0;
    for (size_t k = 0; k < kLanes; ++k) {
        sum += lane[k];
    }
    return sum;
}
template <typename Scalar>
LDPC_COLD double serial_ensemble_l2_underflow_norm(const Scalar* llrs, size_t bits, double sum) noexcept {
    const double scaled = serial_ensemble_l2_sum_of_squares(llrs, bits, ensemble_detail::kL2UnderflowScale);
    if (!(scaled > 0.0)) return std::sqrt(sum);
    const double root = std::sqrt(scaled), norm = ensemble_detail::kL2UnderflowScale * root;
    return norm >= std::numeric_limits<double>::min() ? norm : -root;
}
template <typename Scalar>
LDPC_ALWAYS_INLINE double serial_ensemble_l2_denominator(const Scalar* llrs,
                                                         int bit_count) noexcept {
    const size_t bits = static_cast<size_t>(bit_count);
    const double sum = serial_ensemble_l2_sum_of_squares(llrs, bits, 1.0);
    if (std::isfinite(sum)) {
        if (sum < std::numeric_limits<double>::min()) return serial_ensemble_l2_underflow_norm(llrs, bits, sum);
        return std::sqrt(sum);
    }
    return -std::sqrt(serial_ensemble_l2_sum_of_squares(llrs, bits, ensemble_detail::kL2OverflowScale));
}

// The backend report's per-call work counters, summed into the ensemble's
// totals in one place for the cross-shot chunk loop and the batch-one
// node-lane routes alike (statistics-gated by the caller). The node-lane
// entry points never populate `refill_events` or `scalar_fallback_shots`, so
// adding them there adds zero.
inline void add_backend_work_counters(
    SerialEnsembleCounters& counters,
    const ensemble_simd::HorizontalBatchReport& report) {
    counters.adopted_shots += report.adopted_shots;
    counters.dense_tiles += report.dense_tiles;
    counters.tile_iterations += report.tile_iterations;
    counters.active_lane_iterations += report.active_lane_iterations;
    counters.refill_events += report.refill_events;
    counters.zero_syndrome_fastpath_shots +=
        report.zero_syndrome_fastpath_shots;
    counters.scalar_fallback_shots += report.scalar_fallback_shots;
}

template <typename T>
SerialScheduleEnsemble<T>::SerialScheduleEnsemble(
    const PCM& pcm,
    const std::vector<T>& channel_probs,
    std::vector<SerialEnsembleMember> members,
    SerialEnsembleOptions<T> options)
    : SerialScheduleEnsemble(
          pcm,
          ChannelInput::from_probabilities(channel_probs),
          std::move(members),
          options) {}

template <typename T>
SerialScheduleEnsemble<T>::SerialScheduleEnsemble(
    const PCM& pcm,
    ChannelInput channel,
    std::vector<SerialEnsembleMember> members,
    SerialEnsembleOptions<T> options)
    : SerialScheduleEnsemble(detail::capture_pcm_graph(pcm), channel,
                             std::move(members), options, true) {}

template <typename T>
SerialScheduleEnsemble<T>::SerialScheduleEnsemble(
    detail::PcmGraphPtr graph,
    ChannelInput channel,
    std::vector<SerialEnsembleMember> members,
    SerialEnsembleOptions<T> options)
    : SerialScheduleEnsemble(std::move(graph), channel, std::move(members),
                             options, false) {}

template <typename T>
SerialScheduleEnsemble<T>::SerialScheduleEnsemble(
    detail::PcmGraphPtr graph,
    ChannelInput channel,
    std::vector<SerialEnsembleMember> members,
    SerialEnsembleOptions<T> options,
    bool integer_lane_allowed)
    : graph_storage_(std::move(graph)),
      pcm_(graph_storage_ == nullptr ? nullptr : &graph_storage_->pcm()),
      members_(std::move(members)),
      options_(options) {
    options_.message_frac_bits = resolved_message_frac_bits(options_, members_);
    // The round-minimum history's effective value (serial_ensemble_validation
    // .hpp): the default resolves to Final where it does not reach.
    options_.llr_history =
        serial_ensemble_effective_llr_history(options_, members_);
    if (graph_storage_ == nullptr) {
        LDPC_THROW("serial ensemble requires an immutable PCM graph");
    }
    integer_lane_allowed_ = integer_lane_allowed;
    initialise(channel, serial_ensemble_one_member_bypass_applies<T>(
            options_, members_.size()));
}

template <typename T>
SerialScheduleEnsemble<T>::SerialScheduleEnsemble(
    const SerialScheduleEnsemble& src,
    CloneTag)
    : graph_storage_(src.graph_storage_),
      pcm_(&graph_storage_->pcm()),
      channel_llrs_(src.channel_llrs_),
      allow_zero_syndrome_shortcut_(src.allow_zero_syndrome_shortcut_),
      channel_version_(src.channel_version_),
      // Shared, so no clone can score against an older or an empty table.
      softplus_tables_(src.softplus_tables_),
      members_(src.members_),
      options_(src.options_),
      // Immutable once built; every clone aliases
      // the parent's decomposition.
      fingerprints_(src.fingerprints_),
      effective_distinct_schedules_(src.effective_distinct_schedules_),
      distinct_member_orders_(src.distinct_member_orders_),
      explicit_duplicate_count_(src.explicit_duplicate_count_),
      logical_pcm_(src.logical_pcm_),
      logical_projection_plan_(src.logical_projection_plan_),
      logical_enabled_(src.logical_enabled_),
      logical_only_(src.logical_only_) {
    // An integer store's codes, which build_fixed_point_state() then keeps.
    channel_llrs_i16_ = src.channel_llrs_i16_;
    prior_columns_ = src.prior_columns_;
    horizontal_member_processing_order_ =
        src.horizontal_member_processing_order_;
    if (serial_ensemble_one_member_bypass_applies<T>(
            options_, members_.size())) {
        direct_decoder_ = std::unique_ptr<BpDecoder<T>>(
            new BpDecoder<T>(
                *src.direct_decoder_,
                typename BpDecoder<T>::CloneTag{}));
        src.direct_decoder_->sync_thread_local_decoder(
            *direct_decoder_);
        arm_direct_history();
    } else if (src.integer_lane_) {
        // The lane is rebuilt from the same configuration: it owns
        // its batch worker pool, which a clone must not
        // share. The logical matrix is installed below.
        build_integer_lane();
    } else {
        member_decoders_.reserve(src.member_decoders_.size());
        for (const auto& source : src.member_decoders_) {
            if (!source) {  // an integer store's null slot
                member_decoders_.emplace_back();
                continue;
            }
            auto clone = std::unique_ptr<BpDecoder<T>>(
                new BpDecoder<T>(
                    *source,
                    typename BpDecoder<T>::CloneTag{}));
            source->sync_thread_local_decoder(*clone);
            member_decoders_.push_back(std::move(clone));
        }
        size_member_state();
        size_first_two_history();
        if (vertical_int16_route()) {
            // A multi-shot batch on the vertical integer route is B batch-one
            // decodes spread over clones, and a clone decodes its own shots.
            // Without this it would reach the executor with no layouts and no
            // output block. The matrix and its CSC view are the parent's and
            // are not rebuilt.
            prepare_vertical_int16();
        } else if (int16_messages()) {
            // A horizontal int16 batch below the store's per-shot crossover
            // (every batch under a scalar cap) is B batch-one decodes spread
            // over clones (the integer member kernel, or the scalar oracle
            // under the cap), so a clone needs the orders, the quantised
            // prior and the output block too.
            prepare_horizontal_simd();
        }
        if (int8_messages()) {
            // A clone decodes its own shots on the int8 store too, so it
            // needs its own per-shot blocks; the permuted graphs and the
            // quantised prior are the parent's, shared read-only.
            int8_geometry_ = src.int8_geometry_;
            //
            // The node lane's calibration is the parent's, and inheriting it
            // is what keeps a batch's workers on one route. Re-timing here
            // would pay the micro-benchmark once per worker and let two
            // workers of one call disagree about the witness: byte-
            // identically, since the routes are bit-identical, but a route
            // that varies within a call is not a route anyone can read.
            //
            // The flag is needed; the assignment alone does not suffice:
            // `prepare_int8()` ends in `select_int8_member_backend()`, which
            // clears the calibration before asking for the lane, so an
            // inherited answer assigned here and nothing else would be
            // thrown away and re-measured a line later. The flag is what
            // suppresses that clear, and `node_lane_calibrations` on the
            // route witness is what proves it: a batch on N workers
            // publishes one.
            int8_node_lane_calibration_ = src.int8_node_lane_calibration_;
            prepare_int8(/*keep_calibration=*/true);
        }
        // Float worker clones do not prepare node-lane layouts: their confinement
        // is checked before routing. Int8 clones prepare the layouts required by
        // their per-shot route.
    }
    if (!direct_decoder_ && !integer_lane_) {
        output_.assign(static_cast<size_t>(pcm_->bit_count), 0);
    }
    install_shared_observables();
}

template <typename T>
void SerialScheduleEnsemble<T>::install_shared_observables() {
    if (!logical_enabled_) return;
    // The logical PCM was copied and its immutable adaptive plan aliased in
    // the initializer. A clone needs its return row and, as it finalises
    // its own shots, the staging rows (stage_selected_logical());
    // rebuilding the plan here would multiply setup storage by the worker
    // count.
    logical_output_.assign(
        static_cast<size_t>(logical_pcm_.check_count), 0);
    if (!direct_decoder_ && !integer_lane_) {
        team_scores_.logical.assign(
            members_.size() *
                static_cast<size_t>(logical_pcm_.check_count),
            0);
        logical_pack_scratch_.assign(
            logical_pack_bytes(logical_projection_plan_.get(),
                               members_.size()),
            0);
    }
    if (direct_decoder_) {
        direct_decoder_->set_logical_observables(logical_pcm_,
                                                 logical_only_);
    }
    if (integer_lane_) {
        integer_lane_->visit([&](auto& lane) {
            lane.set_logical_observables(logical_pcm_, logical_only_);
        });
    }
}

// The channel is the only thing that differs from `src`: the matrix, members,
// options and every product of those three are shared or copied, and
// initialise() builds the rest as the public constructors do.
template <typename T>
SerialScheduleEnsemble<T>::SerialScheduleEnsemble(
    const SerialScheduleEnsemble& src,
    ChannelInput channel)
    : layer_plans_(src.layer_plans_),
      graph_storage_(src.graph_storage_),
      pcm_(&graph_storage_->pcm()),
      members_(src.members_),
      options_(src.options_),
      integer_lane_allowed_(src.integer_lane_allowed_),
      fingerprints_(src.fingerprints_),
      effective_distinct_schedules_(src.effective_distinct_schedules_),
      distinct_member_orders_(src.distinct_member_orders_),
      explicit_duplicate_count_(src.explicit_duplicate_count_),
      logical_pcm_(src.logical_pcm_),
      logical_projection_plan_(src.logical_projection_plan_),
      logical_enabled_(src.logical_enabled_),
      logical_only_(src.logical_only_) {
    initialise(channel, serial_ensemble_one_member_bypass_applies<T>(
            options_, members_.size()), &src);
    install_shared_observables();
}

// A member decoder holds nothing but its channel that `next` does not share.
// The channel is validated and in place in `next`, and no array changes its
// size, so nothing here throws.
template <typename T>
void SerialScheduleEnsemble<T>::hand_over_members(SerialScheduleEnsemble& next) noexcept {
    if (member_decoders_.empty() || !member_decoders_.front()) return;
    change_member_channels(next.channel_llrs_);
    next.member_decoders_ = std::move(member_decoders_);
}

template <typename T>
void SerialScheduleEnsemble<T>::change_member_channels(const std::vector<T>& llrs) noexcept {
    BpDecoder<T>& first = *member_decoders_.front();
    first.update_llrs(llrs);
    for (size_t member = 1; member < member_decoders_.size(); ++member) {
        member_decoders_[member]->copy_channel(first);
    }
}

// The executors read channel_llrs_ at each call. The clones, which a one-path
// decoder never makes, hold a copy that the next call that uses them renews.
template <typename T>
void SerialScheduleEnsemble<T>::spread_channel() {
    ++channel_version_;
    if (direct_decoder_) {
        direct_decoder_->update_llrs(channel_llrs_);
    } else {
        build_softplus_tables(channel_llrs_);
        // An integer store holds null slots.
        if (member_decoders_.front()) change_member_channels(channel_llrs_);
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::follow_channel(const SerialScheduleEnsemble& src) {
    if (channel_version_ == src.channel_version_) return;
    channel_version_ = src.channel_version_;
    std::copy(src.channel_llrs_.begin(), src.channel_llrs_.end(), channel_llrs_.begin());
    allow_zero_syndrome_shortcut_ = src.allow_zero_syndrome_shortcut_;
    for (const auto& member : member_decoders_) {
        if (member) member->copy_channel(*src.member_decoders_.front());
    }
    if (!channel_llrs_i16_.empty()) {  // a finaliser holds no codes
        std::copy(src.channel_llrs_i16_.begin(), src.channel_llrs_i16_.end(), channel_llrs_i16_.begin());
        if (vertical_i16_scratch_) vertical_i16_scratch_->priors_changed();
    }
}

template <typename T>
SerialScheduleEnsemble<T>::SerialScheduleEnsemble(
    const SerialScheduleEnsemble& src,
    FinaliseCloneTag)
    : pcm_(src.pcm_),
      channel_llrs_(src.channel_llrs_),
      allow_zero_syndrome_shortcut_(src.allow_zero_syndrome_shortcut_),
      channel_version_(src.channel_version_),
      // See the CloneTag constructor: a finaliser clone scores candidates, so
      // it must alias the parent's tables.
      softplus_tables_(src.softplus_tables_),
      options_(src.options_),
      logical_pcm_(src.logical_pcm_),
      logical_projection_plan_(src.logical_projection_plan_),
      logical_enabled_(src.logical_enabled_),
      logical_only_(src.logical_only_) {
    // Integer finalisation only reads the store's scale and saturation bound.
    // It never runs a member kernel, so it needs no prepared int8 graphs,
    // wave state or member decoders. Real decoding stays in CloneTag workers.
    int8_frac_bits_ = src.int8_frac_bits_;
    int8_mag_max_ = src.int8_mag_max_;
    // Dense finalisation reads only member count and axis. Do not replicate
    // permutations or report-only fingerprints into every SIMD worker.
    members_.resize(src.members_.size());
    for (size_t member_id = 0; member_id < members_.size(); ++member_id) {
        members_[member_id].axis = src.members_[member_id].axis;
    }
    size_member_state();
    output_.assign(static_cast<size_t>(pcm_->bit_count), 0);
    if (logical_enabled_) {
        logical_output_.assign(
            static_cast<size_t>(logical_pcm_.check_count), 0);
        team_scores_.logical.assign(
            members_.size() * static_cast<size_t>(logical_pcm_.check_count),
            0);
        logical_pack_scratch_.assign(
            logical_pack_bytes(logical_projection_plan_.get(), members_.size()),
            0);
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::initialise(ChannelInput channel,
                                            bool direct_bypass,
                                            const SerialScheduleEnsemble* src) {
    validate_options_and_members();
    capture_channel_llrs(channel);

    if (integer_lane_allowed_ &&
        serial_ensemble_integer_lane_applies<T>(options_, members_)) {
        // The integer twin of the bypass below: the direct integer lane,
        // and nothing ensemble-shaped beside it.
        build_integer_lane();
        effective_distinct_schedules_ = 1;
        distinct_member_orders_ = 1;
        return;
    }
    if (direct_bypass) {
        // The one-member bypass creates exactly one maintained decoder. It
        // aliases only this ensemble's immutable graph; no fingerprints,
        // candidate arrays, aggregate buffers, or SIMD scratch
        // are built.
        direct_decoder_ = make_member_decoder(0);
        arm_direct_history();
        effective_distinct_schedules_ = 1;
        distinct_member_orders_ = 1;
    } else {
        // Only candidate finalisation scores candidates, so the one-member
        // bypass builds no tables at all.
        build_softplus_tables(channel.llrs != nullptr ? *channel.llrs : channel_llrs_);
        // Every member aliases the stable, eagerly complete graph snapshot.
        if (src == nullptr || int16_messages() || int8_messages()) build_member_decoders();
        if (src == nullptr) build_fingerprints();
        if (options_.require_schedule_diversity &&
            effective_distinct_schedules_ !=
                static_cast<int>(members_.size())) {
            const std::string message =
                "require_schedule_diversity requires "
                "effective_distinct_schedules == ensemble_size "
                "(effective_distinct_schedules=" +
                std::to_string(effective_distinct_schedules_) +
                ", ensemble_size=" + std::to_string(members_.size()) + ")";
            LDPC_THROW(message.c_str());
        }

        size_member_state();
        size_first_two_history();
        if (vertical_int16_route()) {
            // The vertical integer route has its own cross-shot object and
            // batch-one wave/scalar state. Its input layout is distinct from
            // the float any-axis ABI, so it prepares through its own entry.
            prepare_vertical_int16();
        } else if (!int8_messages() &&
                   (options_.simd_mode == SerialEnsembleSimdMode::Force ||
                    int16_messages())) {
            // The int8 store is excluded for the reason the eligibility screen
            // gives: it has no float cross-shot object, so preparing the float
            // scratch for it would allocate a tile no route may enter. The
            // int16 store prepares at every mode: outside a scalar cap it is
            // Force by validation, and under one its scalar oracle reads the
            // same orders, quantised prior and output block.
            prepare_horizontal_simd();
        }
        if (int8_messages()) {
            // The int8 member store prepares eagerly at every mode: it has
            // no cross-shot object to price, so there is no Force gate to
            // hang the preparation on. The node lane is timed once for a
            // matrix and its members, whatever the channel.
            if (src != nullptr) {
                int8_node_lane_calibration_ = src->int8_node_lane_calibration_;
                int8_node_lane_calibrations_ = src->int8_node_lane_calibrations_;
            }
            prepare_int8(/*keep_calibration=*/src != nullptr);
        }
        // Everything whose inputs are the constructor's is decided here: the
        // widest column is a property of the graph, and the batch-one node
        // lane's layouts and adoption are a pure function of the graph, the
        // member orders and the options (the tiler is handed shot_count = 0 and
        // a null syndrome), so deciding them here keeps the first decode as
        // fast as the second.
        //
        // What stays lazy, and why, is the call-shaped work:
        // the cross-shot tile (`ensure_selected_cross_shot_simd_prepared`),
        // whose Auto pricing needs the shot and worker counts of the call
        // that will use it, and the worker clones (`prepare_tls`), whose
        // number is that call's thread request. Their content is
        // construction-shaped; their trigger is not, and preparing them
        // eagerly would allocate a tile no route may enter and clones no
        // batch may use.
        node_lane_decision();
    }
    if (!direct_bypass) {
        output_.assign(static_cast<size_t>(pcm_->bit_count), 0);
    }
}

// Candidates are scored against the channel as given, never the members'
// saturated working priors (capture_channel_llrs). The Double rule holds the
// costs of serial_ensemble_softplus_costs (serial_ensemble_options.hpp), whose
// logarithm both decisions of a bit share. The Integer rule reads the LLRs
// themselves, at the scale of that function's costs.
template <typename T>
void SerialScheduleEnsemble<T>::build_softplus_tables(const std::vector<T>& llrs) {
    if (!softplus_tables_) softplus_tables_ = std::make_shared<SoftplusPriorTables>();
    SoftplusPriorTables& tables = *softplus_tables_;
    const size_t bits = llrs.size();
    if (options_.score_arithmetic == SerialEnsembleScoreArithmetic::Integer) {
        tables.llrs.assign(llrs.begin(), llrs.end());
        const int count = static_cast<int>(bits);
        tables.scale = serial_ensemble_lane_score_scale(ensemble_detail::largest_magnitude<T>(llrs), count);
        if (tables.scale == -1) tables.scale = serial_ensemble_row_score_scale(llrs.data(), count);
        tables.unit = std::ldexp(1.0, tables.scale);
        return;
    }
    tables.hard1.resize(bits);
    tables.hard0.resize(bits);
    for (size_t bit = 0; bit < bits; ++bit) {
        const double llr = static_cast<double>(llrs[bit]);
        const double shared = std::log1p(std::exp(-std::abs(llr)));
        tables.hard1[bit] = std::max(llr, 0.0) + shared;
        tables.hard0[bit] = std::max(-llr, 0.0) + shared;
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::validate_options_and_members() const {
    // The whole rule set lives in serial_ensemble_validation.hpp so the two
    // repair pipelines refuse the same configurations, with the same text and
    // in the same order, on their M = 1 route. See that header.
    validate_serial_ensemble_configuration<T>(options_, members_, *pcm_);
    // A construction whose cap (explicit, or the process's) strips every
    // compiled int16 vector object has no route at all: refuse here, in the
    // same voice set_backend_request() uses for the same fact.
    require_int16_cross_shot_reachable(options_.backend_forced,
                                       options_.backend_cap);
}

template <typename T>
void SerialScheduleEnsemble<T>::capture_channel_llrs(ChannelInput channel) {
    if ((channel.llrs == nullptr) == (channel.probabilities == nullptr)) {
        LDPC_THROW("serial ensemble requires exactly one channel input");
    }
    const auto* source = channel.llrs ? channel.llrs : channel.probabilities;
    if (source->size() != static_cast<size_t>(pcm_->bit_count)) {
        LDPC_THROW("channel input size does not match bit_count");
    }
    if (channel.llrs) {
        channel_detail::validate_finite_llrs(*source);
        // Under the prior bound every member round starts from
        // (bp/shared/bp_numerics.hpp).
        channel_llrs_.resize(source->size());
        bp::saturate_priors(source->data(), channel_llrs_.data(),
                            static_cast<int>(source->size()));
    } else {
        channel_detail::validate_finite_channel_probabilities(*source);
        channel_llrs_.resize(source->size());
        for (size_t bit = 0; bit < source->size(); ++bit) {
            channel_llrs_[bit] =
                channel_detail::bsc_prob_to_llr_prevalidated<T>(
                    (*source)[bit]);
        }
    }
    allow_zero_syndrome_shortcut_ = bp::allows_zero_syndrome_shortcut(
        channel_llrs_.data(), pcm_->bit_count);
}

template <typename T>
std::unique_ptr<BpDecoder<T>>
SerialScheduleEnsemble<T>::make_member_decoder(
    size_t member_id) const {
    const SerialEnsembleMember& member = members_[member_id];
    const std::vector<int>* order = &member.order;

    const std::vector<int>* bit_order = nullptr;
    const std::vector<int>* check_order = nullptr;
    BpSchedule schedule = BpSchedule::SerialHorizontalCheckwise;
    if (member.axis == SerialEnsembleAxis::HorizontalChecks) {
        check_order = order;
    } else {
        bit_order = order;
        schedule = BpSchedule::SerialVerticalBitwise;
    }
    const auto& bp = options_.bp;
    auto decoder = std::unique_ptr<BpDecoder<T>>(new BpDecoder<T>(
        graph_storage_,
        ChannelInput::from_llrs(channel_llrs_),
        bp.max_iterations,
        true,
        1,
        bp.min_sum_offset,
        bp.min_sum_normalization,
        bp.min_sum_clamp,
        bp.product_sum_offset,
        bp.product_sum_normalization,
        bp.product_sum_clamp,
        bit_order,
        check_order,
        schedule,
        BpCheckUpdate::MinSum));
    if (options_.convergence_check ==
        SerialEnsembleConvergenceCheck::EveryLayer) {
        decoder->set_serial_layer_checkpoints(true);
    }
    // The ensemble's `backend=` cap travels to every member decoder, applied
    // at the same configuration moment for the same reason: a member's
    // within-shot routes are routes this ensemble entered, and a cap that
    // stopped at the cohort boundary would not be a cap.
    if (options_.backend_forced) {
        decoder->set_backend_request(
            runtime::backend_name(options_.backend_cap));
    }
    return decoder;
}

// The first-two row's planes (options_.llr_history), on an object whose
// routes run members 0 and 1: the owner and its worker clones. A finaliser
// clone folds nothing and keeps none.
template <typename T>
void SerialScheduleEnsemble<T>::size_first_two_history() {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const size_t planes = options_.member_repair_rows ? members_.size() : 2U;
    const size_t plane =
        options_.llr_history == LlrHistoryMode::RoundMinimum ? 2U * bits : 0U;
    history_rows_.assign(plane == 0U ? 0U : planes * bits, static_cast<T>(0));
    history_codes_.assign(int16_messages() ? plane : 0U, std::int16_t{0});
    history_codes8_.assign(int8_messages() ? plane : 0U, std::int8_t{0});
    history_.assign(planes, LlrHistory<T>{});
    member_repair_rows_.assign(options_.member_repair_rows ? members_.size() * bits : 0U,
                               static_cast<T>(0));
}

// The one-member bypass hands its maintained decoder's round-minimum plane
// as the failed-shot row (last_aggregate_llrs) under the same option.
template <typename T>
void SerialScheduleEnsemble<T>::arm_direct_history() {
    if (options_.llr_history == LlrHistoryMode::RoundMinimum) {
        direct_decoder_->set_round_minimum_history(true);
    }
}

// The per-member and per-bit state every multi-member route reads, sized for
// this member set; built by the constructor and again by a worker clone.
template <typename T>
void SerialScheduleEnsemble<T>::size_member_state() {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    member_iterations_.assign(members_.size(), 0);
    member_converged_.assign(members_.size(), 0);
    // The axis order: each axis's members spread evenly over the sequence
    // (a member of rank r among an axis's n members sits at (2r + 1) / 2n,
    // horizontal first on a tie), so every contiguous block of it holds
    // floor/ceil of each axis.
    team_axis_order_.clear();
    std::array<size_t, 2> axis_count{};
    for (const auto& member : members_) {
        ++axis_count[member.axis == SerialEnsembleAxis::VerticalBits ? 1U : 0U];
    }
    if (axis_count[0] != 0 && axis_count[1] != 0) {
        std::vector<std::pair<size_t, size_t>> rank(members_.size());
        std::array<size_t, 2> seen{};
        for (size_t m = 0; m < members_.size(); ++m) {
            const size_t axis =
                members_[m].axis == SerialEnsembleAxis::VerticalBits ? 1U : 0U;
            rank[m] = {axis, seen[axis]++};
            team_axis_order_.push_back(static_cast<int>(m));
        }
        std::stable_sort(
            team_axis_order_.begin(), team_axis_order_.end(),
            [&](int a, int b) {
                const auto [axis_a, rank_a] = rank[static_cast<size_t>(a)];
                const auto [axis_b, rank_b] = rank[static_cast<size_t>(b)];
                const size_t key_a = (2 * rank_a + 1) * axis_count[axis_b];
                const size_t key_b = (2 * rank_b + 1) * axis_count[axis_a];
                return key_a != key_b ? key_a < key_b : axis_a < axis_b;
            });
    }
    candidate_ids_.reserve(members_.size());
    team_scores_.score.assign(members_.size(), 0.0);
    if (options_.score_arithmetic == SerialEnsembleScoreArithmetic::Integer) {
        team_scores_.score_fixed.assign(members_.size(), 0);
    }
    team_scores_.finite.assign(members_.size(), 0);
    aggregate_accumulator_.assign(bits, 0.0);
    aggregate_llrs_.assign(bits, static_cast<T>(0));
}

template <typename T>
void SerialScheduleEnsemble<T>::build_member_decoders() {
    member_decoders_.clear();
    if (int16_messages() || int8_messages()) {
        // An integer store's executors keep their own member state and never
        // run a float member decoder: one null slot per member.
        member_decoders_.resize(members_.size());
        return;
    }
    member_decoders_.reserve(members_.size());
    for (size_t member_id = 0; member_id < members_.size(); ++member_id) {
        member_decoders_.emplace_back(make_member_decoder(member_id));
    }
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_SCHEDULE_ENSEMBLE_TPP
