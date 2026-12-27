// flooding_scalar_impl.inc
//
// Flooding BP of bp_simd_engine.hpp in scalar code, for every message type.
// Both flooding schedules run it. The vector backends must reproduce it, so it
// defines the result. A fragment of bp_simd_engine.hpp, included inside
// namespace ldpc::bpsimd.
//
// The band around zero is bp::llr_zero_tolerance, as in
// BpDecoder. A new variant is a template parameter of
// the one implementation here.

// ---------------------------------------------------------------------------
// Fused flooding-family inter-frame engine (all shipped lane types)
// ---------------------------------------------------------------------------
// Both public flooding spellings use this streaming recurrence. The
// reference is BpDecoder<T>::decode_single_scan_flooding_min_sum: classic
// flooding's per-iteration behaviour (every check sees the previous
// iteration's bit state) implemented as one CSR row scan. Per iteration, the
// next posterior starts from the channel priors; each row reconstructs its incoming
// bit-to-check messages as old_posterior - previous_check_message, computes
// the two-minima min-sum update, and accumulates the new check messages
// directly into the next posterior in CSR row order (which is exactly the
// floating-point summation order of the scalar kernel, so float lanes are
// bit-exact per shot against it).
//
// The flooding family's numeric conventions differ from the serial ones and
// are reproduced here exactly:
//   * signs and hard decisions use the tolerance-banded rule
//     v <= 16 * epsilon (bp_numerics llr_is_nonpositive), not the serial
//     strict v <= 0 rule;
//   * offset/normalization follow apply_offset_and_normalization
//     (subtract-and-floor only when offset > 0, then an unconditional
//     multiply by the normalisation, exact for the 1.0 default);
//   * the optional min_sum_clamp saturates the signed message (0 disables);
//     it is applied to the row's two magnitudes before the sign, which is
//     the same value because the clamp is symmetric;
//   * check_syndrome=False runs every shot to its budget unconverged.
// Check-to-bit messages take only two magnitudes per row, so the vector
// backends store them in the same compressed row-pair + two-bits-per-edge
// form as the layered engine; the scalar reference below keeps a dense
// per-edge array and is the semantics-defining implementation.

template <typename T, bool TRANSFORM>
void single_scan_flooding_scalar_impl(const EngineArgs<T>& a, ScalarWorkspace<T>& ws) {
    using W = typename LaneTraits<T>::Wide;
    ws.ensure(a.bit_count, a.check_count, a.edge_count, a.syndromes_packed);
    // Tolerance-banded sign rule (the flooding family's convention). For
    // integer lanes epsilon is 0, so the band degenerates to the exact
    // v <= 0 rule: the natural fixed-point reading of the same law.
    const T tol = bp::llr_zero_tolerance<T>();
    T deg1_mag = LaneTraits<T>::degree_one_mag(a.mag_max, a.frac_bits);
    if constexpr (TRANSFORM && LaneTraits<T>::is_int) {
        deg1_mag = std::max(static_cast<T>(deg1_mag - a.offset_q), T(0));
        deg1_mag = scale_mag<T>(deg1_mag, a.norm_q15, a.norm_f);
    }
    const T bound = LaneTraits<T>::message_bound(a.check_count);
    T* const cb = ws.cb.data();
    uint8_t* const sign_scratch = ws.sign_scratch.data();

    for (int s = 0; s < a.shot_count; ++s) {
        const int shot = a.shot_ids[s];
        const uint8_t* synd = shot_syndrome_row(a, ws.synd_expand, shot);

        std::fill(cb, cb + a.edge_count, T(0));
        std::copy(a.llr_q, a.llr_q + a.bit_count, ws.dl.begin());
        T* l_new = ws.dl.data();
        T* l_old = ws.dl_b.data();

        int result_iters = 0;
        bool converged = false;
        T* const held = history_row(a, shot);
        for (int iter = 0; iter < a.max_iterations; ++iter) {
            std::swap(l_old, l_new);
            std::copy(a.llr_q, a.llr_q + a.bit_count, l_new);

            for (int r = 0; r < a.check_count; ++r) {
                const int start = a.csr_ptr[r];
                const int end = a.csr_ptr[r + 1];
                T min1 = LaneTraits<T>::min_init(a.mag_max);
                T min2 = min1;
                bool parity = false;
                int min1_index = -1;
                for (int k = start; k < end; ++k) {
                    const int col = a.csr_ind[k];
                    T msg;
                    if constexpr (LaneTraits<T>::is_int) {
                        msg = sat_range<T>(static_cast<W>(l_old[col]) -
                                               static_cast<W>(cb[static_cast<size_t>(k)]),
                                           a.mag_max);
                    } else {
                        msg = l_old[col] - cb[static_cast<size_t>(k)];
                    }
                    const T abs_msg = LaneTraits<T>::magnitude(msg);
                    if (abs_msg <= min1) {
                        min2 = min1;
                        min1 = abs_msg;
                        min1_index = k;
                    } else if (abs_msg <= min2) {
                        min2 = abs_msg;
                    }
                    const uint8_t msg_sign = static_cast<uint8_t>(msg <= tol);
                    sign_scratch[static_cast<size_t>(k)] = msg_sign;
                    parity ^= (msg_sign != 0);
                }
                if (synd[r] != 0) {
                    parity = !parity;
                }
                // Transform both emitted magnitudes once per row (pure
                // function of the two minima, so values are identical to a
                // per-edge transform). The minima clip at the message bound.
                // Float lanes form the pair through the row method
                // (bp::min_sum_row_pair, direct transform order, degree-one
                // stand-in and clamp included); the symmetric clamp commutes
                // with the sign applied below.
                T c1 = (end - start <= 1)
                           ? deg1_mag
                           : LaneTraits<T>::clip_minimum(min2, bound);  // on the min1 edge
                T c2 = LaneTraits<T>::clip_minimum(min1, bound);         // elsewhere
                if constexpr (TRANSFORM) {
                    if constexpr (LaneTraits<T>::is_int) {
                        if (end - start > 1) {
                            c1 = std::max(static_cast<T>(c1 - a.offset_q), T(0));
                            c1 = scale_mag<T>(c1, a.norm_q15, a.norm_f);
                        }
                        c2 = std::max(static_cast<T>(c2 - a.offset_q), T(0));
                        c2 = scale_mag<T>(c2, a.norm_q15, a.norm_f);
                    } else {
                        const bp::MinSumRowPair<T> pair =
                            bp::min_sum_row_pair<T, true>(
                                LaneTraits<T>::clip_minimum(min1, bound),
                                LaneTraits<T>::clip_minimum(min2, bound),
                                end - start, a.offset_q,
                                static_cast<T>(a.norm_f), a.min_sum_clamp);
                        c1 = pair.on_min1;
                        c2 = pair.otherwise;
                    }
                }
                for (int k = start; k < end; ++k) {
                    const int col = a.csr_ind[k];
                    T g = (k == min1_index) ? c1 : c2;
                    const uint8_t msg_sign = sign_scratch[static_cast<size_t>(k)];
                    if (parity != (msg_sign != 0)) {
                        g = static_cast<T>(-g);
                    }
                    cb[static_cast<size_t>(k)] = g;
                    if constexpr (LaneTraits<T>::is_int) {
                        l_new[col] = sat_range<T>(static_cast<W>(l_new[col]) +
                                                      static_cast<W>(g),
                                                  a.mag_max);
                    } else {
                        l_new[col] += g;
                    }
                }
            }

            result_iters = iter + 1;
            if (held != nullptr) {
                history_fold_row(held, l_new, a.bit_count, iter == 0);
            }
            const bool at_limit = (iter == a.max_iterations - 1);
            const bool due = at_limit || (a.check_interval <= 1) ||
                             (((iter + 1) % a.check_interval) == 0);
            if (a.check_syndrome && due) {
                bool ok = true;
                for (int r = 0; r < a.check_count && ok; ++r) {
                    uint8_t acc = 0;
                    for (int k = a.csr_ptr[r]; k < a.csr_ptr[r + 1]; ++k) {
                        acc ^= static_cast<uint8_t>(l_new[a.csr_ind[k]] <= tol);
                    }
                    ok = (acc == (synd[r] != 0 ? 1U : 0U));
                }
                if (ok) {
                    converged = true;
                    break;
                }
            }
        }

        clear_exceptional(a, shot);
        publish_decisions(a, shot, converged, [&](int b) {
            return l_new[b] <= tol;
        });
        publish_decode_status(a, shot, converged, result_iters);
        history_retire(a, shot, converged, result_iters);
        if (a.posteriors_out && !(a.posteriors_only_failed && converged)) {
            T* prow = a.posteriors_out + static_cast<size_t>(shot) * a.posterior_stride;
            std::copy(l_new, l_new + a.bit_count, prow);
        }
    }
}

template <typename T>
void single_scan_flooding_scalar(const EngineArgs<T>& a, ScalarWorkspace<T>* ws_in = nullptr) {
    ScalarWorkspace<T> local;
    ScalarWorkspace<T>& ws = ws_in ? *ws_in : local;
    if (engine_has_transform(a)) {
        single_scan_flooding_scalar_impl<T, true>(a, ws);
    } else {
        single_scan_flooding_scalar_impl<T, false>(a, ws);
    }
}
