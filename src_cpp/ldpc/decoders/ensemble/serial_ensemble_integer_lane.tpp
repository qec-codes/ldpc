// serial_ensemble_integer_lane.tpp
//
// The members of SerialScheduleEnsemble<T> that use the integer lane for one
// member (serial_ensemble_integer_lane.hpp): its construction, one shot, a flat
// batch and the read-back of the posterior. Included only by
// serial_schedule_ensemble.hpp, whose symbols it uses.
//
// - The ensemble checks the syndrome rows, once; the lane does not check again.
// - One shot publishes what every ensemble route publishes: iterations,
//   convergence, and member 0 as selected on success.
// - A batch publishes unsigned iterations, with convergence beside them.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INTEGER_LANE_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INTEGER_LANE_TPP

namespace ldpc {

template <typename T>
void SerialScheduleEnsemble<T>::build_integer_lane() {
    const ensemble_detail::IntegerLaneParameters lane =
        ensemble_detail::integer_lane_parameters(options_);
    const std::vector<double> channel =
        ensemble_detail::integer_lane_channel(channel_llrs_);
    const SerialEnsembleMember& member = members_.front();
    integer_lane_ = IntegerLane::build(lane.int8, [&](auto tag) {
        using L = decltype(tag);
        auto bp = std::make_unique<BpSimdDecoder<L>>(
            *pcm_, channel, true, lane.max_iterations, lane.frac_bits,
            lane.min_sum_offset, 1, 0, lane.min_sum_normalization,
            BpSchedule::SerialHorizontalCheckwise);
        ensemble_detail::configure_integer_lane(*bp, options_, member);
        ensemble_detail::apply_integer_lane_cap(*bp, options_);
        return bp;
    });
    integer_lane_->visit([&](const auto& bp) {
        // The store's read-backs, answered by the lane: its quantisation
        // report at the resolved count, and that count.
        if (const auto* report = bp.quantization_report()) {
            quantization_report_ = *report;
        }
        if (integer_lane_->int8()) {
            int8_frac_bits_ = bp.get_frac_bits();
        }
    });
    integer_lane_syndrome_.assign(static_cast<size_t>(pcm_->check_count), 0);
    integer_lane_iterations_.assign(1, 0);
    integer_lane_llrs_current_ = false;
    if (options_.llr_history == LlrHistoryMode::RoundMinimum) {
        if (lane.int8) {
            integer_lane_plane8_.assign(static_cast<size_t>(pcm_->bit_count), 0);
        } else {
            integer_lane_plane_.assign(static_cast<size_t>(pcm_->bit_count), 0);
        }
    }
}

template <typename T>
const std::vector<T>& SerialScheduleEnsemble<T>::integer_lane_posterior()
    const {
    if (!integer_lane_llrs_current_) {
        integer_lane_->visit([&](const auto& bp) {
            ensemble_detail::integer_lane_posterior(bp, integer_lane_llrs_);
            // A failed shot's row under the round-minimum history is its
            // plane, dequantised exactly as the posterior is.
            using L = typename std::decay_t<decltype(
                detail::BpSimdOwnerAccess::posterior_codes(bp))>::value_type;
            if (integer_lane_plane_written_ != 0U) {
                const std::vector<L>* plane = nullptr;
                if constexpr (std::is_same_v<L, std::int16_t>) {
                    plane = &integer_lane_plane_;
                } else {
                    plane = &integer_lane_plane8_;
                }
                for (size_t bit = 0; bit < plane->size(); ++bit) {
                    integer_lane_llrs_[bit] =
                        static_cast<T>(bp.dequantize((*plane)[bit]));
                }
            }
        });
        integer_lane_llrs_current_ = true;
    }
    return integer_lane_llrs_;
}

template <typename T>
const std::vector<uint8_t>& SerialScheduleEnsemble<T>::decode_integer_lane(
    detail::SyndromeView syndrome,
    bool logical, ensemble_detail::ShotSyndromeState state) {
    std::copy(syndrome.begin(), syndrome.end(),
              integer_lane_syndrome_.begin());
    const std::vector<uint8_t>* out = nullptr;
    integer_lane_->visit([&](auto& bp) {
        using L = typename std::decay_t<decltype(
                detail::BpSimdOwnerAccess::posterior_codes(bp))>::value_type;
        integer_lane_plane_written_ = 0;
        const auto run = [&]() {
            auto& plane = [&]() -> std::vector<L>& {
                if constexpr (std::is_same_v<L, std::int16_t>) {
                    return integer_lane_plane_;
                } else {
                    return integer_lane_plane8_;
                }
            }();
            if (!plane.empty()) {
                return &detail::BpSimdOwnerAccess::decode_with_plane(
                    bp, integer_lane_syndrome_, logical, plane.data(),
                    &integer_lane_plane_written_);
            }
            return logical ? &bp.decode_logical(integer_lane_syndrome_)
                           : &bp.decode(integer_lane_syndrome_);
        };
        out = state == ensemble_detail::ShotSyndromeState::Unknown ? run()
            : detail::FlatBatchAccess::with_prepared_row(
                bp, integer_lane_syndrome_,
                state == ensemble_detail::ShotSyndromeState::Nonzero, run);
        last_converged_ = bp.last_converged();
        last_iterations_ = bp.last_iters();
        if (!accumulate_counters_) {
            counters_ = {};
            if (options_.collect_statistics &&
                options_.simd_mode == SerialEnsembleSimdMode::Auto) {
                counters_.auto_fallback_reason =
                    ensemble_detail::kSingleShotAutoReason;
            }
        }
        // The within-shot object that ran; the zero-syndrome answer ran
        // none and stays Scalar/W1.
        if (last_iterations_ != 0) {
            ensemble_detail::publish_integer_lane_single_shot_backend(
                counters_, bp);
        }
    });
    integer_lane_llrs_current_ = false;
    integer_lane_iterations_[0] = last_iterations_;
    last_selected_member_ = last_converged_ ? 0 : -1;
    last_selected_axis_ = members_.front().axis;
    last_candidate_count_ = last_converged_ ? 1 : 0;
    last_converged_member_mask_ = ensemble_detail::MemberMask128::all(last_converged_ ? 1U : 0U);
    return *out;
}

template <typename T>
void SerialScheduleEnsemble<T>::batch_decode_integer_lane(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members,
    int num_threads,
    bool logical_output) {
    const size_t shots = syndromes.shots;
    std::vector<int> signed_iters(shots, 0);
    // The lane writes its rows at a stride of the row width; a caller block
    // with a wider stride is staged once and scattered.
    const bool staged = shots > 1 && out.stride != out.width;
    std::vector<uint8_t> staging;
    uint8_t* rows = out.data;
    if (staged) {
        staging.assign(shots * out.width, 0);
        rows = staging.data();
    }
    counters_ = {};
    integer_lane_->visit([&](auto& bp) {
        detail::FlatBatchAccess::with_classified(bp, syndromes, shot_class_, [&] {
            detail::BpSimdOwnerAccess::run_batch(
                bp, syndromes.data, syndromes.stride, shots, rows, out.width,
                signed_iters.data(), num_threads, logical_output);
        });
        ensemble_detail::publish_integer_lane_batch_backend(counters_, bp);
    });
    if (staged) {
        for (size_t shot = 0; shot < shots; ++shot) {
            std::copy_n(staging.data() + shot * out.width, out.width,
                        out.data + shot * out.stride);
        }
    }
    // The lane's signed convention (+rounds converged, -rounds not) as the
    // ensemble publishes it. A nonzero shot runs at least one round, so a
    // zero is the converged zero-syndrome answer.
    if (out_iters != nullptr) {
        out_iters->resize(shots);
    }
    if (out_converged != nullptr) {
        out_converged->resize(shots);
    }
    if (out_selected_members != nullptr) {
        out_selected_members->resize(shots);
    }
    for (size_t shot = 0; shot < shots; ++shot) {
        const int value = signed_iters[shot];
        const bool converged = value >= 0;
        if (out_iters != nullptr) {
            (*out_iters)[shot] = converged ? value : -value;
        }
        if (out_converged != nullptr) {
            (*out_converged)[shot] = converged ? 1U : 0U;
        }
        if (out_selected_members != nullptr) {
            (*out_selected_members)[shot] = converged ? 0 : -1;
        }
    }
    if (options_.collect_statistics &&
        options_.simd_mode == SerialEnsembleSimdMode::Auto) {
        counters_.auto_fallback_reason =
            shots == 0 ? "the batch is empty"
                       : ensemble_detail::kIntegerLaneReason;
    }
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INTEGER_LANE_TPP
