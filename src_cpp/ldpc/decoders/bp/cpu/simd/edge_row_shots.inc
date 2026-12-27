// edge_row_shots.inc
//
// Min-sum shots of the direct engine, one after the other, with the edges of a
// check row in the lanes (horizontal_edge.hpp), by flooding or in the
// serial-horizontal order. This is the part around the rows: the rounds, the
// convergence test and the output. A fragment of bp_simd_engine.hpp, included
// inside namespace ldpc::bpsimd.
//
// An int8 shot runs in int16 words, which hold every intermediate, with the
// int8 ceiling, and publishes int8 values. The outputs are those of
// flooding_scalar_impl.inc and layered_scalar_impl.inc.

template <typename T, bool kFlooding>
void edge_row_shots(const EngineArgs<T>& a, ScalarWorkspace<T>& ws) {
    using Word = EdgeRowWord<T>;
    constexpr bool kInteger = LaneTraits<T>::is_int;
    // The integer lanes have no tolerance band.
    constexpr auto kRule =
        kFlooding && !kInteger ? bp_detail::DecisionRule::Tolerance : bp_detail::DecisionRule::Strict;
    bp_simd::EdgeRows built;
    if (a.edge_rows == nullptr) {
        built = bp_simd::make_edge_rows(a.csr_ptr, a.csr_ind, a.check_count,
                                        bp_simd::horizontal_edge_vector_width_for<T>());
    }
    const bp_simd::EdgeRows& rows = a.edge_rows == nullptr ? built : *a.edge_rows;
    auto& edge = ws.edge;
    const auto grow = [](auto& values, std::size_t count) {
        if (values.size() < count) values.resize(count);
    };
    const std::size_t bits = static_cast<std::size_t>(a.bit_count);
    grow(edge.posterior, bits);
    if constexpr (kFlooding) grow(edge.previous, bits);
    grow(edge.messages, rows.columns.size());
    grow(edge.scratch, static_cast<std::size_t>(rows.widest));
    if (a.syndromes_packed) grow(ws.synd_expand, static_cast<std::size_t>(a.check_count));

    bp_simd::EdgeRound<Word> round;
    round.rows = &rows;
    round.order = kFlooding ? nullptr : a.row_order;
    round.count = a.check_count;
    round.messages = edge.messages.data();
    round.scratch = edge.scratch.data();
    round.default_transform = !engine_has_transform(a);
    round.offset = a.offset_q;
    if constexpr (kInteger) {
        round.mag_max = a.mag_max;
        // The serial round alone has a wider posterior and the sticky ceiling.
        round.post_max = kFlooding || a.posterior_mag_max == T(0) ? a.mag_max : a.posterior_mag_max;
        round.sticky = !kFlooding && std::is_same_v<T, std::int8_t> && a.sticky_posterior;
        round.norm_q15 = a.norm_q15;
        const T one_edge = LaneTraits<T>::degree_one_mag(a.mag_max, a.frac_bits);
        round.degree_one = scale_mag<T>(std::max(static_cast<T>(one_edge - a.offset_q), T(0)), a.norm_q15, a.norm_f);
    } else {
        round.normalization = static_cast<T>(a.norm_f);
        round.clamp = a.min_sum_clamp;
        round.message_bound = LaneTraits<T>::message_bound(a.check_count);
    }

    // The posterior in this lane type. An int8 value leaves its word unchanged.
    const auto publish = [&a](const Word* posterior, T* out) {
        for (int bit = 0; bit < a.bit_count; ++bit) out[bit] = static_cast<T>(posterior[bit]);
    };
    for (int s = 0; s < a.shot_count; ++s) {
        const int shot = a.shot_ids[s];
        round.syndrome = shot_syndrome_row(a, ws.synd_expand, shot);
        Word* posterior = edge.posterior.data();
        Word* previous = edge.previous.data();
        std::copy(a.llr_q, a.llr_q + a.bit_count, posterior);

        int rounds = 0;
        bool converged = false;
        T* const held = history_row(a, shot);
        while (rounds < a.max_iterations && !converged) {
            round.initial_round = rounds == 0;
            if constexpr (kFlooding) {
                std::swap(previous, posterior);
                std::copy(a.llr_q, a.llr_q + a.bit_count, posterior);
                round.posterior_in = previous;
                round.posterior = posterior;
                bp_simd::flooding_edge_round(round);
            } else {
                round.posterior = posterior;
                bp_simd::horizontal_edge_round(round);
            }
            ++rounds;
            if (held != nullptr) {
                if constexpr (std::is_same_v<T, Word>) {
                    history_fold_row(held, posterior, a.bit_count, rounds == 1);
                } else {
                    grow(ws.dl, bits);
                    publish(posterior, ws.dl.data());
                    history_fold_row(held, ws.dl.data(), a.bit_count, rounds == 1);
                }
            }
            const bool due = rounds == a.max_iterations || a.check_interval <= 1 || rounds % a.check_interval == 0;
            converged = a.check_syndrome && due &&
                        bp_detail::probe_fold_rows_match<kRule>(a.csr_ptr, a.csr_ind, a.check_count, a.bit_count,
                                                                round.syndrome, posterior, a.csc_ptr, a.csc_ind,
                                                                nullptr);
        }

        clear_exceptional(a, shot);
        publish_decisions(a, shot, converged,
                          [&](int bit) { return bp_detail::decides_one<kRule>(posterior[bit]); });
        publish_decode_status(a, shot, converged, rounds);
        history_retire(a, shot, converged, rounds);
        if (a.posteriors_out && !(a.posteriors_only_failed && converged)) {
            publish(posterior, a.posteriors_out + static_cast<std::size_t>(shot) * a.posterior_stride);
        }
    }
}
