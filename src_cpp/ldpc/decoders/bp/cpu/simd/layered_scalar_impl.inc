// layered_scalar_impl.inc
//
// Serial-horizontal min-sum of bp_simd_engine.hpp in scalar code, for every message type: one iteration
// (layered_iteration_dense) and the driver for one shot (layered_minsum_scalar_impl). It is the only scalar form of
// this update and defines the result that the vector kernels must reproduce. A fragment of bp_simd_engine.hpp, included
// inside namespace ldpc::bpsimd.
//
// A new saturation rule or a new form of the first round is a template parameter of layered_iteration_dense.

// One layered (serial-horizontal) min-sum iteration over dense per-edge
// messages. This is the single scalar implementation of the update rule.
// STICKY is the posterior saturation of int8: a posterior that has reached the
// ceiling keeps its value, where later rows would otherwise move it. The test
// reads the value before the update, so a prior at the ceiling never moves.
// The posterior alone stops: a row still sends its messages, and later rows
// still read that posterior. `min_sum_clamp` is EngineArgs::min_sum_clamp
// (float lanes; zero disables it) and is read only by the TRANSFORM
// instantiations, which the engine selects whenever a clamp is configured.
// INITIAL is a shot's first round: every old message is taken as 0 without
// loading `cb`, which the iteration writes in full (the scalar single-shot
// driver's and the int8 member store's).
template <typename T, bool TRANSFORM, bool STICKY = false, bool INITIAL = false>
inline void layered_iteration_dense(const int* csr_ptr, const int* csr_ind, int check_count,
                                const uint8_t* synd, T* dl, T* cb, T offset_q,
                                int32_t norm_q15, double norm_f, T mag_max,
                                int frac_bits, T post_max = T(0),
                                const int* row_order = nullptr,
                                T min_sum_clamp = T(0)) {
    // The posterior ceiling; zero means "the message ceiling", the
    // single-ceiling default. Messages, c2b and the two minima keep `mag_max`
    // in every case.
    const T pmax = post_max == T(0) ? mag_max : post_max;
    const T bound = LaneTraits<T>::message_bound(check_count);
    using W = typename LaneTraits<T>::Wide;
    for (int step = 0; step < check_count; ++step) {
        const int r = row_order != nullptr ? row_order[step] : step;
        const int start = csr_ptr[r];
        const int end = csr_ptr[r + 1];
        if (end - start == 1) {
            // Degree-1 row: the single edge's exclude-self magnitude is the
            // degree-one constant; sign = syndrome-seeded parity with the
            // edge's own sign removed, which reduces to sign(incoming) XOR
            // syndrome.
            const int k = start;
            const size_t col = static_cast<size_t>(csr_ind[k]);
            const T old = INITIAL ? T(0) : cb[static_cast<size_t>(k)];
            T g = LaneTraits<T>::degree_one_mag(mag_max, frac_bits);
            if constexpr (TRANSFORM) {
                if constexpr (LaneTraits<T>::is_int) {
                    g = std::max(static_cast<T>(g - offset_q), T(0));
                    g = scale_mag<T>(g, norm_q15, norm_f);
                } else {
                    // The row method's degree-one half: the stand-in (100
                    // LLR, which is degree_one_mag here), transformed in the
                    // direct order and clamped.
                    g = bp::min_sum_row_pair<T, true>(
                            T(0), T(0), 1, offset_q, static_cast<T>(norm_f),
                            min_sum_clamp)
                            .on_min1;
                }
            }
            if (synd[r] != 0) g = static_cast<T>(-g);
            cb[static_cast<size_t>(k)] = g;
            if constexpr (LaneTraits<T>::is_int) {
                // Freeze on the current value, tested before the update,
                // so a prior that quantises to the ceiling starts frozen.
                // `cb` above is written either way: the check-node side of
                // the schedule is untouched. Folds away when STICKY is off.
                const bool frozen =
                    STICKY && (dl[col] >= pmax ||
                               dl[col] <= static_cast<T>(-pmax));
                if (!frozen) {
                    dl[col] = sat_range<T>(static_cast<W>(dl[col]) +
                                               static_cast<W>(g) -
                                               static_cast<W>(old),
                                           pmax);
                }
            } else {
                dl[col] += (g - old);
            }
            continue;
        }
        T m1 = LaneTraits<T>::min_init(mag_max);
        T m2 = m1;
        bool parity = synd[r] != 0;
        for (int k = start; k < end; ++k) {
            T m;
            const T old = INITIAL ? T(0) : cb[static_cast<size_t>(k)];
            if constexpr (LaneTraits<T>::is_int) {
                m = sat_range<T>(static_cast<W>(dl[static_cast<size_t>(csr_ind[k])]) -
                                     static_cast<W>(old),
                                 mag_max);
            } else {
                m = dl[static_cast<size_t>(csr_ind[k])] - old;
            }
            const T av = LaneTraits<T>::magnitude(m);
            bp::value_row_fold<T>(m1, m2, av);
            parity ^= bp::negative_sign(m);
        }
        // Exclude-self constants, once per row (offset min-sum). The minima
        // clip at the message bound; the raw m1 still recognises the argmin
        // edge. Float lanes form them through the row method
        // (bp::min_sum_row_pair in the direct transform order, which also
        // applies the clamp); integer lanes scale with the rounding Q0.15
        // multiply.
        T c1 = LaneTraits<T>::clip_minimum(m2, bound);  // emitted on the min1 edge
        T c2 = LaneTraits<T>::clip_minimum(m1, bound);  // emitted elsewhere
        if constexpr (TRANSFORM) {
            if constexpr (LaneTraits<T>::is_int) {
                c1 = std::max(static_cast<T>(c1 - offset_q), T(0));
                c2 = std::max(static_cast<T>(c2 - offset_q), T(0));
                c1 = scale_mag<T>(c1, norm_q15, norm_f);
                c2 = scale_mag<T>(c2, norm_q15, norm_f);
            } else {
                const bp::MinSumRowPair<T> pair =
                    bp::min_sum_row_pair<T, true>(
                        c2, c1, end - start, offset_q,
                        static_cast<T>(norm_f), min_sum_clamp);
                c1 = pair.on_min1;
                c2 = pair.otherwise;
            }
        }
        for (int k = start; k < end; ++k) {
            const size_t col = static_cast<size_t>(csr_ind[k]);
            const T old = INITIAL ? T(0) : cb[static_cast<size_t>(k)];
            T inc;
            if constexpr (LaneTraits<T>::is_int) {
                inc = sat_range<T>(static_cast<W>(dl[col]) - static_cast<W>(old), mag_max);
            } else {
                inc = dl[col] - old;
            }
            const T av = LaneTraits<T>::magnitude(inc);
            // Value-select is identical to argmin-select: under ties m2 ==
            // m1, so every tied edge emits the same magnitude.
            T g = (av == m1) ? c1 : c2;
            if (parity != bp::negative_sign(inc)) g = static_cast<T>(-g);
            cb[static_cast<size_t>(k)] = g;
            if constexpr (LaneTraits<T>::is_int) {
                // Freeze on the current value, tested before the update,
                // so a prior that quantises to the ceiling starts frozen.
                // `cb` above is written either way: the check-node side of
                // the schedule is untouched. Folds away when STICKY is off.
                const bool frozen =
                    STICKY && (dl[col] >= pmax ||
                               dl[col] <= static_cast<T>(-pmax));
                if (!frozen) {
                    dl[col] = sat_range<T>(static_cast<W>(dl[col]) +
                                               static_cast<W>(g) -
                                               static_cast<W>(old),
                                           pmax);
                }
            } else {
                dl[col] += (g - old);
            }
        }
    }
}

template <typename T, bool TRANSFORM>
void layered_minsum_scalar_impl(const EngineArgs<T>& a, ScalarWorkspace<T>& ws) {
    ws.ensure(a.bit_count, a.check_count, a.edge_count, a.syndromes_packed);
    T* const dl = ws.dl.data();
    T* const cb = ws.cb.data();

    for (int s = 0; s < a.shot_count; ++s) {
        const int shot = a.shot_ids[s];
        const uint8_t* synd = shot_syndrome_row(a, ws.synd_expand, shot);
        std::copy(a.llr_q, a.llr_q + a.bit_count, dl);

        // The scalar layered iteration; see layered_iteration_dense above.
        // The posterior saturation is selected at compile time on the one
        // lane that offers it, so the iteration that runs
        // carries no disabled test. `initial`
        // is the shot's first round (INITIAL), which writes `cb` in full
        // without reading it, so no per-shot clear precedes it.
        const auto iteration = [&](auto initial) {
            constexpr bool kInitial = decltype(initial)::value;
            if constexpr (std::is_same_v<T, int8_t>) {
                if (a.sticky_posterior) {
                    layered_iteration_dense<T, TRANSFORM, true, kInitial>(
                        a.csr_ptr, a.csr_ind, a.check_count, synd, dl, cb,
                        a.offset_q, a.norm_q15, a.norm_f, a.mag_max,
                        a.frac_bits, a.posterior_mag_max, a.row_order,
                        a.min_sum_clamp);
                } else {
                    layered_iteration_dense<T, TRANSFORM, false, kInitial>(
                        a.csr_ptr, a.csr_ind, a.check_count, synd, dl, cb,
                        a.offset_q, a.norm_q15, a.norm_f, a.mag_max,
                        a.frac_bits, a.posterior_mag_max, a.row_order,
                        a.min_sum_clamp);
                }
            } else {
                layered_iteration_dense<T, TRANSFORM, false, kInitial>(
                    a.csr_ptr, a.csr_ind, a.check_count, synd, dl, cb,
                    a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
                    a.posterior_mag_max, a.row_order, a.min_sum_clamp);
            }
        };

        int result_iters = 0;
        bool converged = false;
        T* const held = history_row(a, shot);
        for (int iter = 0; iter < a.max_iterations; ++iter) {
            if (iter == 0) {
                iteration(std::true_type{});
            } else {
                iteration(std::false_type{});
            }
            result_iters = iter + 1;
            if (held != nullptr) {
                history_fold_row(held, dl, a.bit_count, iter == 0);
            }
            // check_syndrome=False: should_check_syndrome() is false on every
            // iteration, so the shot runs its whole budget unconverged.
            const bool check_now =
                a.check_syndrome &&
                ((a.check_interval <= 1) || ((iter + 1) % a.check_interval == 0) ||
                 (iter + 1 == a.max_iterations));
            if (check_now) {
                bool ok = true;
                for (int r = 0; r < a.check_count && ok; ++r) {
                    uint8_t p = 0;
                    for (int k = a.csr_ptr[r]; k < a.csr_ptr[r + 1]; ++k) {
                        p ^= static_cast<uint8_t>(dl[static_cast<size_t>(a.csr_ind[k])] <= T(0));
                    }
                    ok = (p == (synd[r] != 0 ? 1 : 0));
                }
                if (ok) {
                    converged = true;
                    break;
                }
            }
        }

        clear_exceptional(a, shot);
        publish_decisions(a, shot, converged, [&](int b) {
            return dl[static_cast<size_t>(b)] <= T(0);
        });
        publish_decode_status(a, shot, converged, result_iters);
        history_retire(a, shot, converged, result_iters);
        if (a.posteriors_out && !(a.posteriors_only_failed && converged)) {
            T* prow = a.posteriors_out + static_cast<size_t>(shot) * a.posterior_stride;
            std::copy(dl, dl + a.bit_count, prow);
        }
    }
}
