// simd/sector_row_lanes.inc
//
// The kernels that spend a vector on one row of one shot. A single shot has no other shots to fill the lanes, so the
// single-shot tables put the edges of a row there: 4 with NEON, 8 with AVX2, 16 with AVX-512. In this order:
//
// - SectorRowLanesF32: the horizontal min-sum visit on float, over the shared vocabulary.
// - SectorRowLanesInt: the same on int16 and int8 codes, written by hand for each instruction set, and the installing
//   of integer priors with columns in the lanes.
// - SectorCodeLanesI8: the int8 min-sum messages between the sectors, with parents in the lanes. A group has a handful
//   of members, so a vector of one group would be mostly padding, while each parent's message is elementwise once its
//   group is reduced.
// - threshold_groups: the screen of the first checkpoint, one signed comparison a column.
//
// The bytes must equal those of SectorBody::horizontal_iteration at width 1. A visit without the buffers or byte
// targets runs that body.
//
// The AVX2, AVX-512 and NEON units include this file after sector_kernels.inc, inside the same anonymous namespace.

#ifndef LDPC_SECTOR_KERNELS_INC_LANES
#error "sector_row_lanes.inc follows sector_kernels.inc in its TU"
#endif

// Why the row lanes give the bytes of SectorBody::horizontal_iteration at width 1:
//
// - For each edge the arithmetic is the same expression, elementwise: q = P - R and P' = P + (msg - R), saturating on
//   integer codes.
// - The two minima are a reduction over a multiset, and the parity an XOR over the edges, so the order of the lanes
//   does not matter. A padding lane carries the format's maximum and no sign. Float magnitudes are finite and
//   sign-cleared, so they order as their int32 bits and share the integer merge.
// - An edge at the row minimum takes the second minimum. The float iteration tests |q| <= min1, which is |q| == min1 at
//   the minimum.
// - The transform is SectorBody::transform on the scalar minima. The float iteration applies the row's parity to the
//   two results once; a float negation flips the sign bit, zeros included.
// - A row names each column once, so pass two reads the posteriors that pass one gathered and its stores never
//   conflict.
//
// A path team's settled test is read at the same rows as in the body (every kSettledTestRows), so a stopped visit has
// covered the same rows. The local check is the body's own.
template <typename Lanes>
struct SectorRowLanesF32 {
    using Body = SectorBody<float, Lanes>;
    static_assert(Lanes::W == 1, "row lanes serve the width-1 tables");
    using V = ::ldpc::bpsimd::VLanes<float>;
    using v = typename V::v;
    static constexpr int kLanes = V::W;

#if defined(LDPC_SIMD_ISA_AVX512)
    static __mmask16 live(int left) {
        return left >= kLanes ? __mmask16(0xFFFF) : __mmask16((1U << left) - 1U);
    }
    // GCC's unoptimised gather macro hands the unsigned mask to a signed
    // builtin parameter; both carry the same 16 bits.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
    static v gather(const float* P, const int* columns, int left) {
        const __mmask16 m = live(left);
        return _mm512_mask_i32gather_ps(V::zero(), m, _mm512_maskz_loadu_epi32(m, columns), P, 4);
    }
#pragma GCC diagnostic pop
    static v load_messages(const float* p, int left) { return _mm512_maskz_loadu_ps(live(left), p); }
    static void store_messages(float* p, int left, v x) { _mm512_mask_storeu_ps(p, live(left), x); }
    // The strict sign rule (q <= 0) in the live lanes, one masked compare
    static unsigned nonpos_live(v q, int left) {
        return _mm512_mask_cmp_ps_mask(live(left), q, V::zero(), _CMP_LE_OQ);
    }
    // The two smallest of sixteen (min1, min2) pairs, as a butterfly on the
    // magnitudes' bits: the merge min(a1, b1), min(max(a1, b1), min(a2, b2))
    // is commutative and associative on a multiset.
    static void merge(v min1, v min2, float& m1, float& m2) {
        __m512i m1v = _mm512_castps_si512(min1), m2v = _mm512_castps_si512(min2);
        const auto step = [&](__m512i b1, __m512i b2) {
            const __m512i n2 = _mm512_min_epi32(_mm512_max_epi32(m1v, b1), _mm512_min_epi32(m2v, b2));
            m1v = _mm512_min_epi32(m1v, b1);
            m2v = n2;
        };
        step(_mm512_shuffle_i64x2(m1v, m1v, 0x4E), _mm512_shuffle_i64x2(m2v, m2v, 0x4E));
        step(_mm512_shuffle_i64x2(m1v, m1v, 0xB1), _mm512_shuffle_i64x2(m2v, m2v, 0xB1));
        step(_mm512_shuffle_epi32(m1v, _MM_PERM_BADC), _mm512_shuffle_epi32(m2v, _MM_PERM_BADC));
        step(_mm512_shuffle_epi32(m1v, _MM_PERM_CDAB), _mm512_shuffle_epi32(m2v, _MM_PERM_CDAB));
        m1 = std::bit_cast<float>(_mm_cvtsi128_si32(_mm512_castsi512_si128(m1v)));
        m2 = std::bit_cast<float>(_mm_cvtsi128_si32(_mm512_castsi512_si128(m2v)));
    }
#elif defined(LDPC_SIMD_ISA_AVX2)
    static __m256i lane_mask(int left) {
        return _mm256_cmpgt_epi32(_mm256_set1_epi32(left), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    }
    static __m256 live(int left) { return _mm256_castsi256_ps(lane_mask(left)); }
    static v gather(const float* P, const int* columns, int left) {
        const __m256i ci = _mm256_maskload_epi32(columns, lane_mask(left));
        return _mm256_mask_i32gather_ps(V::zero(), P, ci, live(left), 4);
    }
    static v load_messages(const float* p, int left) { return _mm256_maskload_ps(p, lane_mask(left)); }
    static void store_messages(float* p, int left, v x) { _mm256_maskstore_ps(p, lane_mask(left), x); }
    static unsigned nonpos_live(v q, int left) {
        return static_cast<unsigned>(V::nonpos(q)) &
               static_cast<unsigned>(_mm256_movemask_ps(live(left)));
    }
    static void merge(v min1, v min2, float& m1, float& m2) {
        __m256i m1v = _mm256_castps_si256(min1), m2v = _mm256_castps_si256(min2);
        const auto step = [&](__m256i b1, __m256i b2) {
            const __m256i n2 = _mm256_min_epi32(_mm256_max_epi32(m1v, b1), _mm256_min_epi32(m2v, b2));
            m1v = _mm256_min_epi32(m1v, b1);
            m2v = n2;
        };
        step(_mm256_permute2x128_si256(m1v, m1v, 0x01), _mm256_permute2x128_si256(m2v, m2v, 0x01));
        step(_mm256_shuffle_epi32(m1v, _MM_SHUFFLE(1, 0, 3, 2)), _mm256_shuffle_epi32(m2v, _MM_SHUFFLE(1, 0, 3, 2)));
        step(_mm256_shuffle_epi32(m1v, _MM_SHUFFLE(2, 3, 0, 1)), _mm256_shuffle_epi32(m2v, _MM_SHUFFLE(2, 3, 0, 1)));
        m1 = std::bit_cast<float>(_mm256_cvtsi256_si32(m1v));
        m2 = std::bit_cast<float>(_mm256_cvtsi256_si32(m2v));
    }
#elif defined(LDPC_SIMD_ISA_NEON)
    // No gather or masked access: lane loads and stores by index, a partial
    // block through a zeroed copy (its padding lanes read 0, as the masked
    // x86 loads give them).
    static int count(int left) { return left >= kLanes ? kLanes : left; }
    static uint32x4_t live(int left) {
        alignas(16) static const std::int32_t lane[4] = {0, 1, 2, 3};
        return vcltq_s32(vld1q_s32(lane), vdupq_n_s32(left));
    }
    static v gather(const float* P, const int* columns, int left) {
        if (left >= kLanes) {
            float32x4_t x = vld1q_dup_f32(P + columns[0]);
            x = vld1q_lane_f32(P + columns[1], x, 1);
            x = vld1q_lane_f32(P + columns[2], x, 2);
            return vld1q_lane_f32(P + columns[3], x, 3);
        }
        alignas(16) float t[4] = {};
        for (int l = 0; l < left; ++l) t[l] = P[columns[l]];
        return vld1q_f32(t);
    }
    static v load_messages(const float* p, int left) {
        if (left >= kLanes) return vld1q_f32(p);
        alignas(16) float t[4] = {};
        for (int l = 0; l < left; ++l) t[l] = p[l];
        return vld1q_f32(t);
    }
    static void store_messages(float* p, int left, v x) {
        if (left >= kLanes) {
            vst1q_f32(p, x);
            return;
        }
        alignas(16) float t[4];
        vst1q_f32(t, x);
        for (int l = 0; l < left; ++l) p[l] = t[l];
    }
    static unsigned nonpos_live(v q, int left) {
        return static_cast<unsigned>(V::nonpos(q)) & ((1U << count(left)) - 1U);
    }
    // The two smallest of four (min1, min2) pairs, the x86 butterfly on the magnitudes' bits.
    static void merge(v min1, v min2, float& m1, float& m2) {
        int32x4_t m1v = vreinterpretq_s32_f32(min1), m2v = vreinterpretq_s32_f32(min2);
        const auto step = [&](int32x4_t b1, int32x4_t b2) {
            const int32x4_t n2 = vminq_s32(vmaxq_s32(m1v, b1), vminq_s32(m2v, b2));
            m1v = vminq_s32(m1v, b1);
            m2v = n2;
        };
        step(vextq_s32(m1v, m1v, 2), vextq_s32(m2v, m2v, 2));
        step(vrev64q_s32(m1v), vrev64q_s32(m2v));
        m1 = std::bit_cast<float>(vgetq_lane_s32(m1v, 0));
        m2 = std::bit_cast<float>(vgetq_lane_s32(m2v, 0));
    }
#endif

    // False: the visit's settled test held inside the iteration (SectorBody::horizontal_iteration).
    static bool iteration(const LocalVisitArgs<float>& a) noexcept {
        const Geometry g = a.geo;
        float* const P = a.tile.posterior;
        float* const R = a.tile.messages;
        float* const stash = reinterpret_cast<float*>(a.tile.row_stash);
        const Transform<float> tf = a.tf;
        const float cap = tf.cap;
        const v big = V::bcast(std::numeric_limits<float>::max());
        const auto stop = a.stop;
        const void* const stop_context = a.stop_context;
        for (int idx = 0; idx < g.rows; ++idx) {
            if (stop && (idx & (kSettledTestRows - 1)) == kSettledTestRows - 1 && stop(stop_context)) return false;
            const int r = a.order ? a.order[idx] : idx;
            const int e0 = g.csr_ptr[r], e1 = g.csr_ptr[r + 1];
            if (e0 == e1) continue;
            v min1 = big, min2 = big;
            unsigned nonpos_bits = 0;
            for (EdgeCursor edge = e0; edge < e1; edge += kLanes) {
                const int base = static_cast<int>(edge);
                const int left = e1 - base;
                const v p = gather(P, g.csr_ind + base, left);
                V::store(stash + (base - e0), p);
                const v q = V::sub(p, load_messages(R + base, left), cap);
                const v ab = V::blend_p(live(left), big, V::abs(q));
                min2 = V::vmin(V::vmax(ab, min1), min2);
                min1 = V::vmin(ab, min1);
                nonpos_bits ^= nonpos_live(q, left);
            }
            const bool negated = ((a.tile.syndrome[r] & 1U) ^ (static_cast<unsigned>(std::popcount(nonpos_bits)) & 1U)) != 0;
            float m1 = 0.0F, m2 = 0.0F;
            merge(min1, min2, m1, m2);
            const bool single = e1 - e0 == 1;
            const float t1 = Body::transform(m1, tf, single), t2 = Body::transform(m2, tf, single);
            const v other = V::bcast(negated ? -t1 : t1), at_min = V::bcast(negated ? -t2 : t2);
            const v vm1 = V::bcast(m1);
            for (EdgeCursor edge = e0; edge < e1; edge += kLanes) {
                const int base = static_cast<int>(edge);
                const int left = e1 - base;
                const v p = V::load(stash + (base - e0));
                const v rv = load_messages(R + base, left);
                const v q = V::sub(p, rv, cap);
                // the exclude-self rule: an edge at the row minimum takes t2
                const v msg = V::negate_where_p(V::le_p(q, V::zero()), V::blend_p(V::le_p(V::abs(q), vm1), other, at_min));
                alignas(64) float staged[kLanes];
                V::store(staged, V::adddelta(p, msg, rv, cap));
                store_messages(R + base, left, msg);
                const int* const cols = g.csr_ind + base;
                const int count = left >= kLanes ? kLanes : left;
                for (int l = 0; l < count; ++l) P[cols[l]] = staged[l];
            }
        }
        return true;
    }

    // SectorBody::local_visit<false> at one lane; the body when no buffer was
    // prepared.
    static void visit(LocalVisitArgs<float>& a) noexcept {
        if (a.tile.row_stash == nullptr || a.tile.syndrome_bytes == nullptr) {
            Body::template local_visit<false>(a);
            return;
        }
        a.satisfied_mask = 0;
        a.iterations_executed = 0;
        a.active_lane_iterations = 0;
        if (!(a.active_mask & 1U)) return;
        for (int s = 0; next_iteration(s, a.iterations);) {
            a.active_lane_iterations += 1;
            if (!iteration(a)) {
                a.stopped = true;
                break;
            }
            a.iterations_executed = s;
            if (a.history) Body::fold_history(a, s == 1);
            if (s < a.iterations && a.stop && a.stop(a.stop_context)) {
                a.stopped = true;
                break;
            }
            if (a.check_interval > 0 && (s % a.check_interval) == 0) {
                if (Body::local_satisfied(a.geo, a.tile.posterior, a.tile.syndrome_bytes)) {
                    a.satisfied_mask = 1U;
                    break;
                }
            }
        }
    }
};

// The posterior is staged as int32 for the visit (Tile::posterior32, one entry a column), read by 32-bit gathers, and
// narrowed when the visit ends. An x86 int16 row with predecessor links (AVX-512, and the AVX2 word lanes) stages one
// more word for each CSR edge, reads each column's previous update there and gathers its last one after each iteration.
// The headroom for the prior and every capped message bounds both the difference and the updated posterior at the rail.
// Direct AVX-512 chunks store each live lane to its column. NEON has no gather or masked access: it loads and stores
// lanes by index and copies a partial block through a zeroed buffer.
//
// The iteration is written by hand for each instruction set.
template <typename Q, typename Lanes>
struct SectorRowLanesInt {
    using Body = SectorBody<Q, Lanes>;
    static_assert(Lanes::W == 1, "row lanes serve the width-1 integer tables");

#if defined(LDPC_SIMD_ISA_AVX512)
    static constexpr int kLanes = 16;
    static __m512i load_codes(const std::int16_t* p, __mmask16 m) {
        return _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(m, p));
    }
    static __m512i load_codes(const std::int8_t* p, __mmask16 m) {
        return _mm512_cvtepi8_epi32(_mm_maskz_loadu_epi8(m, p));
    }
    static void store_codes(std::int16_t* p, __mmask16 m, __m512i x) {
        _mm256_mask_storeu_epi16(p, m, _mm512_cvtepi32_epi16(x));
    }
    static void store_codes(std::int8_t* p, __mmask16 m, __m512i x) {
        _mm_mask_storeu_epi8(p, m, _mm512_cvtepi32_epi8(x));
    }
    // Min over the other fifteen lanes. Each shuffle exchanges disjoint halves of a group of
    // 2, 4, 8 or 16 lanes. Only the peer half enters 'other', so a tied minimum survives.
    static __m512i other_lanes(__m512i group) noexcept {
        __m512i other = _mm512_shuffle_epi32(group, _MM_PERM_CDAB);
        group = _mm512_min_epi32(group, other);
        const __m512i pair = _mm512_shuffle_epi32(group, _MM_PERM_BADC);
        other = _mm512_min_epi32(other, pair);
        group = _mm512_min_epi32(group, pair);
        const __m512i quad = _mm512_shuffle_i64x2(group, group, 0xB1);
        other = _mm512_min_epi32(other, quad);
        group = _mm512_min_epi32(group, quad);
        return _mm512_min_epi32(other, _mm512_shuffle_i64x2(group, group, 0x4E));
    }

    // Hold short rows in registers. For longer rows (Blocks = 0) row_stash holds the same differences.
    // A lane collects the two smallest magnitudes over its column of blocks. Each outgoing message
    // needs the smaller of the best other edge in that lane and the best edge in the other lanes.
    template <int Blocks, bool kForward>
    static void check_row(
            const LocalVisitArgs<Q>& a, std::int32_t* P, int r, int begin, int end) noexcept {
        const auto tf = a.tf;
        const __m512i zero = _mm512_setzero_si512();
        const __m512i hi = _mm512_set1_epi32(tf.storage_cap), lo = _mm512_set1_epi32(-tf.storage_cap);
        const int limit = tf.clamp > 0 ? std::min(tf.clamp, tf.cap) : tf.cap;
        const __m512i norm = _mm512_set1_epi16(tf.normalization_q15);
        const auto mask = [end](int b, int base) {
            if (Blocks && b + 1 < Blocks) return __mmask16(0xFFFF);
            const int n = end - base;
            return n >= kLanes ? __mmask16(0xFFFF) : __mmask16((1U << n) - 1U);
        };
        __m512i diff[static_cast<std::size_t>(Blocks ? Blocks : 1)];
        __m512i first = hi, second = hi, block_magnitudes[2];
        unsigned parity = a.tile.syndrome[r] & 1U;
        const int blocks = Blocks ? Blocks : 1 + (end - begin - 1) / kLanes;
        for (int b = 0; b < blocks; ++b) {
            const int base = begin + b * kLanes;
            const __mmask16 m = mask(b, base);
            // A linked row reads its words with plain loads (sector_group_lanes_avx512.inc's igather); a lane past
            // its end reads word 0, and no result uses it. GCC passes a gather's unsigned mask to a signed builtin.
            __m512i p;
            if constexpr (kForward) {
                p = quantized_detail::table_words(_mm256_maskz_loadu_epi16(m, a.posterior_links + base), P);
            } else {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
                p = _mm512_mask_i32gather_epi32(zero, m, _mm512_maskz_loadu_epi32(m, a.geo.csr_ind + base), P, 4);
#pragma GCC diagnostic pop
            }
            const __m512i d = _mm512_sub_epi32(p, load_codes(a.tile.messages + base, m));
            if constexpr (Blocks) diff[b] = d;
            else _mm512_storeu_si512(a.tile.row_stash + b * kLanes, d);
            // Saturation preserves the sign, including zero. Starting the minima at the storage rail
            // clips every input magnitude and leaves the widened difference intact for replacement.
            const __m512i ab = _mm512_mask_abs_epi32(hi, m, d);
            if constexpr (kForward && (Blocks == 1 || Blocks == 2)) {
                // With at most two blocks each lane has at most one
                // competing edge. A missing competitor contributes hi.
                if constexpr (Blocks == 2) block_magnitudes[b] = ab;
                first = b == 0 ? ab : _mm512_min_epi32(first, ab);
            } else {
                second = _mm512_min_epi32(second, _mm512_max_epi32(first, ab));
                first = _mm512_min_epi32(first, ab);
            }
            parity ^= static_cast<unsigned>(_mm512_mask_cmple_epi32_mask(m, d, zero));
        }
        const bool negative = (__builtin_popcount(parity) & 1) != 0;
        const __m512i others = other_lanes(first);
        for (int b = 0; b < blocks; ++b) {
            const int base = begin + b * kLanes;
            const __mmask16 m = mask(b, base);
            __m512i d;
            if constexpr (Blocks) d = diff[b];
            else d = _mm512_loadu_si512(a.tile.row_stash + b * kLanes);
            // Exclude this edge within its lane, then merge with the other lanes. At the rail
            // both lane minima coincide, so a magnitude above the rail needs no special case.
            __m512i msg;
            if constexpr (kForward && Blocks == 1) msg = others;
            else if constexpr (kForward && Blocks == 2) msg = _mm512_min_epi32(others, block_magnitudes[1 - b]);
            else {
                const __mmask16 minimum = _mm512_cmpeq_epi32_mask(_mm512_abs_epi32(d), first);
                msg = _mm512_min_epi32(others, _mm512_mask_blend_epi32(minimum, first, second));
            }
            if (Blocks == 1 && end - begin == 1) {
                msg = _mm512_set1_epi32(Body::transform(0, tf, true));
            } else {
                if (!kForward || tf.offset != 0)
                    msg = _mm512_max_epi32(_mm512_sub_epi32(msg, _mm512_set1_epi32(tf.offset)), zero);
                // SectorBody::transform on the row's magnitudes. The non-negative input fits in the
                // low half and the high half stays zero through the rounded Q15 multiplication.
                if (tf.normalization_q15) msg = _mm512_mulhrs_epi16(msg, norm);
                msg = _mm512_min_epi32(msg, _mm512_set1_epi32(limit));
            }
            const __mmask16 nonpos = _mm512_cmple_epi32_mask(d, zero);
            msg = _mm512_mask_sub_epi32(msg, negative ? __mmask16(~nonpos) : nonpos, zero, msg);
            const __m512i pn = kForward ? _mm512_add_epi32(d, msg)
                                        : _mm512_min_epi32(_mm512_max_epi32(_mm512_add_epi32(d, msg), lo), hi);
            store_codes(a.tile.messages + base, m, msg);
            if constexpr (kForward) {
                _mm512_mask_storeu_epi32(P + a.geo.columns + base, m, pn);
                continue;
            }
            alignas(64) std::int32_t staged[kLanes];
            _mm512_store_si512(staged, pn);
            const int* const cols = a.geo.csr_ind + base;
            if (end - base >= kLanes) {
                for (int l = 0; l < kLanes; ++l) P[cols[l]] = staged[l];
            } else {
                for (int l = 0; l < end - base; ++l) P[cols[l]] = staged[l];
            }
        }
    }

    template <bool kForward>
    static bool iteration_body(const LocalVisitArgs<Q>& a, std::int32_t* P) noexcept {
        const auto stop = a.stop;
        const void* const stop_context = a.stop_context;
        for (int idx = 0; idx < a.geo.rows; ++idx) {
            if (stop && (idx & (kSettledTestRows - 1)) == kSettledTestRows - 1 && stop(stop_context)) return false;
            const int r = a.order ? a.order[idx] : idx;
            const int begin = a.geo.csr_ptr[r], end = a.geo.csr_ptr[r + 1];
            const int n = end - begin;
            if (!n) continue;
            if (n <= kLanes) check_row<1, kForward>(a, P, r, begin, end);
            else if (n <= 2 * kLanes) check_row<2, kForward>(a, P, r, begin, end);
            else if (n <= 3 * kLanes) check_row<3, kForward>(a, P, r, begin, end);
            else check_row<0, kForward>(a, P, r, begin, end);
        }
        if constexpr (kForward) {
            const auto* const last = a.posterior_links + a.geo.edges;
            const int columns = a.geo.columns;
            int c = 0;
            for (; c + kLanes <= columns; c += kLanes)
                _mm512_storeu_si512(P + c, quantized_detail::table_words(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(last + c)), P));
            for (; c < columns; ++c) P[c] = P[last[c]];
        }
        return true;
    }
    static bool iteration(const LocalVisitArgs<Q>& a, std::int32_t* P) noexcept {
        if constexpr (std::is_same_v<Q, std::int16_t>) {
            if (a.posterior_links) return iteration_body<true>(a, P);
        }
        return iteration_body<false>(a, P);
    }
#elif defined(LDPC_SIMD_ISA_AVX2)
    static constexpr int kLanes = 8;
    // Eight codes at p, widened. A partial block reads in place (its padding
    // lanes are masked wherever they could matter) unless the read would pass
    // the end of the message array, `room` codes from p; then through a zeroed
    // copy of the `left` codes there are.
    static __m256i widen(const Q* p) {
        if constexpr (std::is_same_v<Q, std::int16_t>)
            return _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        else
            return _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    }
    static __m256i load_codes(const Q* p, int left, int room) {
        if (room < 16) {
            alignas(16) Q tmp[16] = {};
            for (int l = 0; l < left; ++l) tmp[l] = p[l];
            return widen(tmp);
        }
        return widen(p);
    }
    static void merge(__m256i m1v, __m256i m2v, int& m1, int& m2) {
        const auto step = [&](__m256i b1, __m256i b2) {
            const __m256i n2 = _mm256_min_epi32(_mm256_max_epi32(m1v, b1), _mm256_min_epi32(m2v, b2));
            m1v = _mm256_min_epi32(m1v, b1);
            m2v = n2;
        };
        step(_mm256_permute2x128_si256(m1v, m1v, 0x01), _mm256_permute2x128_si256(m2v, m2v, 0x01));
        step(_mm256_shuffle_epi32(m1v, _MM_SHUFFLE(1, 0, 3, 2)), _mm256_shuffle_epi32(m2v, _MM_SHUFFLE(1, 0, 3, 2)));
        step(_mm256_shuffle_epi32(m1v, _MM_SHUFFLE(2, 3, 0, 1)), _mm256_shuffle_epi32(m2v, _MM_SHUFFLE(2, 3, 0, 1)));
        m1 = _mm256_cvtsi256_si32(m1v);
        m2 = _mm256_cvtsi256_si32(m2v);
    }
    static __m256i lane_mask(int left) {
        return _mm256_cmpgt_epi32(_mm256_set1_epi32(left), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    }

    // False: the visit's settled test held inside the iteration (SectorBody::horizontal_iteration).
    static bool iteration(const LocalVisitArgs<Q>& a, std::int32_t* P) noexcept {
        const Geometry g = a.geo;
        Q* const R = a.tile.messages;
        std::int32_t* const stash = a.tile.row_stash;
        const Transform<Q> tf = a.tf;
        const int cap = tf.storage_cap;
        const auto stop = a.stop;
        const void* const stop_context = a.stop_context;
        const __m256i vcap = _mm256_set1_epi32(cap), ncap = _mm256_set1_epi32(-cap);
        const __m256i big = _mm256_set1_epi32(std::numeric_limits<Q>::max());
        const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi32(1);
        for (int idx = 0; idx < g.rows; ++idx) {
            if (stop && (idx & (kSettledTestRows - 1)) == kSettledTestRows - 1 && stop(stop_context)) return false;
            const int r = a.order ? a.order[idx] : idx;
            const int e0 = g.csr_ptr[r], e1 = g.csr_ptr[r + 1];
            if (e0 == e1) continue;
            __m256i m1v = big, m2v = big;
            unsigned nonpos_bits = 0;
            for (EdgeCursor edge = e0; edge < e1; edge += kLanes) {
                const int base = static_cast<int>(edge);
                const int left = e1 - base;
                if (left >= kLanes) {
                    // a full block: no padding lane to mask
                    const __m256i ci = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g.csr_ind + base));
                    const __m256i p = _mm256_i32gather_epi32(P, ci, 4);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(stash + (base - e0)), p);
                    const __m256i q = _mm256_min_epi32(_mm256_max_epi32(
                        _mm256_sub_epi32(p, load_codes(R + base, left, g.edges - base)), ncap), vcap);
                    const __m256i ab = _mm256_abs_epi32(q);
                    m2v = _mm256_min_epi32(_mm256_max_epi32(ab, m1v), m2v);
                    m1v = _mm256_min_epi32(ab, m1v);
                    nonpos_bits ^= static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(one, q))));
                    continue;
                }
                const __m256i m = lane_mask(left);
                const __m256i ci = _mm256_maskload_epi32(g.csr_ind + base, m);
                const __m256i p = _mm256_mask_i32gather_epi32(zero, P, ci, m, 4);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(stash + (base - e0)), p);
                const __m256i q = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_sub_epi32(p, load_codes(R + base, left, g.edges - base)), ncap), vcap);
                const __m256i ab = _mm256_blendv_epi8(big, _mm256_abs_epi32(q), m);
                m2v = _mm256_min_epi32(_mm256_max_epi32(ab, m1v), m2v);
                m1v = _mm256_min_epi32(ab, m1v);
                // q <= 0 is 1 > q; a padding lane is masked out
                nonpos_bits ^= static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(
                    _mm256_and_si256(_mm256_cmpgt_epi32(one, q), m))));
            }
            const unsigned parity = (a.tile.syndrome[r] & 1U) ^ (static_cast<unsigned>(__builtin_popcount(nonpos_bits)) & 1U);
            int m1 = 0, m2 = 0;
            merge(m1v, m2v, m1, m2);
            const bool single = e1 - e0 == 1;
            const __m256i t1 = _mm256_set1_epi32(Body::transform(m1, tf, single));
            const __m256i t2 = _mm256_set1_epi32(Body::transform(m2, tf, single));
            const __m256i vm1 = _mm256_set1_epi32(m1);
            const __m256i vpar = parity ? _mm256_set1_epi32(-1) : zero;
            for (EdgeCursor edge = e0; edge < e1; edge += kLanes) {
                const int base = static_cast<int>(edge);
                const int left = e1 - base;
                const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stash + (base - e0)));
                const __m256i rv = load_codes(R + base, left, g.edges - base);
                const __m256i q = _mm256_min_epi32(_mm256_max_epi32(_mm256_sub_epi32(p, rv), ncap), vcap);
                // the exclude-self rule: an edge at the row minimum takes t2
                __m256i msg = _mm256_blendv_epi8(t1, t2, _mm256_cmpeq_epi32(_mm256_abs_epi32(q), vm1));
                const __m256i neg = _mm256_xor_si256(vpar, _mm256_cmpgt_epi32(one, q));
                msg = _mm256_sub_epi32(_mm256_xor_si256(msg, neg), neg);
                const __m256i pn = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_sub_epi32(_mm256_add_epi32(p, msg), rv), ncap), vcap);
                alignas(32) std::int32_t sm[kLanes], sp[kLanes];
                _mm256_store_si256(reinterpret_cast<__m256i*>(sm), msg);
                _mm256_store_si256(reinterpret_cast<__m256i*>(sp), pn);
                const int* const cols = g.csr_ind + base;
                if (left >= kLanes) {
                    // a full block: the messages narrowed and stored at once (every message is within the
                    // code type), the posteriors scattered in lane order at a constant count
                    const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(msg), _mm256_extracti128_si256(msg, 1));
                    if constexpr (std::is_same_v<Q, std::int16_t>)
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(R + base), words);
                    else
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(R + base), _mm_packs_epi16(words, words));
                    for (int l = 0; l < kLanes; ++l) P[cols[l]] = sp[l];
                } else {
                    for (int l = 0; l < left; ++l) {
                        R[base + l] = static_cast<Q>(sm[l]);
                        P[cols[l]] = sp[l];
                    }
                }
            }
        }
        return true;
    }
    // ---- the int16 iteration in 16-bit lanes ----------------------------------
    // iteration() for an int16 sector under the pair iteration's admission (SectorDecoder::pair_iteration_admitted: the storage
    // cap 32767, no row naming a column twice, every stored message within C_max with 2 C_max <= 32767), in the
    // pair vocabulary's lanes (PairLanesI16) with sixteen edges of the row a register. Under that admission the
    // vocabulary's saturating subtract and add are the int32 lanes' clamps and `new - old` is exact in the lane
    // (horizontal_iteration_pairs' statement), so every message and posterior is iteration()'s:
    //   * the posterior stays staged as int32, so a scalar store forwards to the gather that reads it; a block's
    //     sixteen staged posteriors are two masked gathers packed to words (each lies within the code type);
    //   * the messages are read and written as the sixteen contiguous codes they are, a row's last block blended
    //     with the codes that follow it (they are rewritten unchanged; a block within sixteen codes of the array's
    //     end goes through a copy);
    //   * the two minima are the multiset's (a padding lane carries the format's maximum): per lane across the
    //     row's blocks, the halves merged by value, then the least of the eight lanes and the least of the rest
    //     (the least lane's second minimum against the other lanes' firsts) by two unsigned minimum searches;
    //     magnitudes are non-negative, so they order as unsigned words;
    //   * the transform is transform_pairs on the two minima, the pair iteration's.
    // A row's posteriors and incoming values are kept in the row stash between the two passes.
    static constexpr std::int32_t kLiveDwords[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                                     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    static constexpr std::int16_t kLiveWords[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    // Sixteen staged posteriors at the row's columns ci[0..n), as words in edge order; the lanes from n on are zero.
    static __m256i gather_words(const std::int32_t* P, const int* ci, int n) {
        const __m256i mlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kLiveDwords + 16 - n));
        const __m256i zero = _mm256_setzero_si256();
        const __m256i lo = _mm256_mask_i32gather_epi32(zero, P, _mm256_maskload_epi32(ci, mlo), mlo, 4);
        // (a block of eight edges or fewer has no second gather)
        if (n <= 8) return _mm256_zextsi128_si256(quantized_detail::pack_epi16(lo));
        const __m256i mhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kLiveDwords + 24 - n));
        const __m256i hi = _mm256_mask_i32gather_epi32(zero, P, _mm256_maskload_epi32(ci + 8, mhi), mhi, 4);
        return _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xD8);
    }
    // The first n of sixteen staged posteriors (words, sign-extended) stored at their columns; a row names a
    // column once, so the order of the stores is free.
    // (lane extracts from registers: a scalar reload of a just-stored vector waits on the store's forwarding)
    static void scatter_words(std::int32_t* P, const int* cols, __m256i pn, int n) {
        const __m256i lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(pn));
        const __m128i q0 = _mm256_castsi256_si128(lo), q1 = _mm256_extracti128_si256(lo, 1);
        if (n > 8) {
            const __m256i hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(pn, 1));
            const __m128i q2 = _mm256_castsi256_si128(hi), q3 = _mm256_extracti128_si256(hi, 1);
            switch (n) {
                case 16: P[cols[15]] = _mm_extract_epi32(q3, 3); [[fallthrough]];
                case 15: P[cols[14]] = _mm_extract_epi32(q3, 2); [[fallthrough]];
                case 14: P[cols[13]] = _mm_extract_epi32(q3, 1); [[fallthrough]];
                case 13: P[cols[12]] = _mm_cvtsi128_si32(q3); [[fallthrough]];
                case 12: P[cols[11]] = _mm_extract_epi32(q2, 3); [[fallthrough]];
                case 11: P[cols[10]] = _mm_extract_epi32(q2, 2); [[fallthrough]];
                case 10: P[cols[9]] = _mm_extract_epi32(q2, 1); [[fallthrough]];
                default: P[cols[8]] = _mm_cvtsi128_si32(q2);
            }
            n = 8;
        }
        switch (n) {
            case 8: P[cols[7]] = _mm_extract_epi32(q1, 3); [[fallthrough]];
            case 7: P[cols[6]] = _mm_extract_epi32(q1, 2); [[fallthrough]];
            case 6: P[cols[5]] = _mm_extract_epi32(q1, 1); [[fallthrough]];
            case 5: P[cols[4]] = _mm_cvtsi128_si32(q1); [[fallthrough]];
            case 4: P[cols[3]] = _mm_extract_epi32(q0, 3); [[fallthrough]];
            case 3: P[cols[2]] = _mm_extract_epi32(q0, 2); [[fallthrough]];
            case 2: P[cols[1]] = _mm_extract_epi32(q0, 1); [[fallthrough]];
            default: P[cols[0]] = _mm_cvtsi128_si32(q0);
        }
    }
    // The row's posteriors through its links (LocalVisitArgs::posterior_links), as words in edge order; a lane from n on
    // holds some other position's word (the seven zero links behind the array keep the read inside it).
    static __m256i linked_words(const std::int32_t* P, const std::uint16_t* at, int n) {
        const auto eight = [P](const std::uint16_t* p) {
            return _mm256_i32gather_epi32(P, _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 4);
        };
        const __m256i lo = eight(at);
        if (n <= 8) return _mm256_zextsi128_si256(quantized_detail::pack_epi16(lo));
        return _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, eight(at + 8)), 0xD8);
    }
    // The first n of sixteen updates (words, sign-extended) stored at the row's own positions; those behind keep theirs.
    static void store_updates(std::int32_t* own, __m256i pn, int n) {
        const auto eight = [own, n](int first, __m128i words) {
            auto* const at = reinterpret_cast<__m256i*>(own + first);
            __m256i x = _mm256_cvtepi16_epi32(words);
            if (n < first + 8)
                x = _mm256_blendv_epi8(_mm256_loadu_si256(at), x,
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kLiveDwords + 16 - (n - first))));
            _mm256_storeu_si256(at, x);
        };
        eight(0, _mm256_castsi256_si128(pn));
        if (n > 8) eight(8, _mm256_extracti128_si256(pn, 1));
    }
    // Sixteen codes at p: in place where the array holds sixteen from there (`room`), else the `n` there are.
    static __m256i load_words(const std::int16_t* p, int n, int room) {
        if (room >= 16) [[likely]] return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        alignas(32) std::int16_t tmp[16] = {};
        for (int l = 0; l < n; ++l) tmp[l] = p[l];
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
    }

    // Cold: the stored messages are unwritten and stand for zero (LocalVisitArgs::messages_zero); the order names
    // every row, so this iteration writes every message (a row's last block keeps the codes that follow it).
    // Forward: the sector has predecessor links, whose headroom makes each difference and each update exact.
    template <typename L, bool Cold, bool Forward>
    static bool iteration_words(const LocalVisitArgs<Q>& a, std::int32_t* P) noexcept {
        static_assert(std::is_same_v<Q, std::int16_t>, "the word lanes are the int16 table's");
        const Geometry g = a.geo;
        Q* const R = a.tile.messages;
        std::int32_t* const stash = a.tile.row_stash;
        const Transform<Q> tf = a.tf;
        const auto stop = a.stop;
        const void* const stop_context = a.stop_context;
        const __m256i big = _mm256_set1_epi16(std::numeric_limits<Q>::max());
        const __m128i lane8 = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
        const __m128i second_word = _mm_set1_epi16(0x0302);
        for (int idx = 0; idx < g.rows; ++idx) {
            if (stop && (idx & (kSettledTestRows - 1)) == kSettledTestRows - 1 && stop(stop_context)) return false;
            const int r = a.order ? a.order[idx] : idx;
            const int e0 = g.csr_ptr[r], e1 = g.csr_ptr[r + 1];
            if (e0 == e1) continue;
            __m256i min1 = big, min2 = big, nonpos = _mm256_setzero_si256();
            for (int base = e0; base < e1; base += 16) {
                const int left = e1 - base, n = left < 16 ? left : 16;
                const __m256i live = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kLiveWords + 16 - n));
                const __m256i p = Forward ? linked_words(P, a.posterior_links + base, n) : gather_words(P, g.csr_ind + base, n);
                const __m256i q = Cold ? p : L::sub(p, load_words(R + base, n, g.edges - base));
                if (!Forward) _mm256_storeu_si256(reinterpret_cast<__m256i*>(stash + (base - e0)), p);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(stash + (base - e0) + 8), q);
                const __m256i ab = _mm256_blendv_epi8(big, L::abs(q), live);
                min2 = L::vmin(L::vmax(ab, min1), min2);
                min1 = L::vmin(ab, min1);
                nonpos = L::pxor(nonpos, _mm256_and_si256(L::nonpos(q), live));
            }
            // the sixteen lanes' two minima, by value: the halves, then the eight lanes
            const __m128i a1 = _mm256_castsi256_si128(min1), b1 = _mm256_extracti128_si256(min1, 1);
            const __m128i firsts = _mm_min_epi16(a1, b1);
            const __m128i seconds = _mm_min_epi16(_mm_max_epi16(a1, b1),
                _mm_min_epi16(_mm256_castsi256_si128(min2), _mm256_extracti128_si256(min2, 1)));
            const __m128i least = _mm_minpos_epu16(firsts);  // word 0 the minimum, word 1 its lane
            const __m128i at = _mm_cmpeq_epi16(_mm_shuffle_epi8(least, second_word), lane8);
            const __m128i next = _mm_minpos_epu16(_mm_blendv_epi8(firsts, seconds, at));
            const bool single = e1 - e0 == 1;
            const __m256i vm1 = _mm256_broadcastw_epi16(least);
            const __m256i t1 = Body::template transform_pairs<L>(vm1, tf, single);
            const __m256i t2 = Body::template transform_pairs<L>(_mm256_broadcastw_epi16(next), tf, single);
            // (each nonpositive lane sets its word's two mask bits)
            const unsigned odd = (a.tile.syndrome[r] & 1U) ^
                ((static_cast<unsigned>(__builtin_popcount(static_cast<unsigned>(_mm256_movemask_epi8(nonpos)))) >> 1) & 1U);
            const __m256i row_parity = _mm256_set1_epi16(static_cast<std::int16_t>(-static_cast<int>(odd)));
            for (int base = e0; base < e1; base += 16) {
                const int left = e1 - base, n = left < 16 ? left : 16, room = g.edges - base;
                const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stash + (base - e0)));
                const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stash + (base - e0) + 8));
                // (a cold iteration reads the stored codes only to keep those that follow the row)
                const __m256i stored = (Cold && room < 16) ? _mm256_setzero_si256() : load_words(R + base, n, room);
                const __m256i old = Cold ? _mm256_setzero_si256() : stored;
                // the exclude-self rule: an edge at the row minimum takes t2
                const __m256i msg = L::negate(L::pxor(row_parity, L::nonpos(q)), L::blend(L::eq(L::abs(q), vm1), t1, t2));
                const __m256i pn = Forward ? _mm256_add_epi16(q, msg) : L::adddelta(p, msg, old);
                if (room >= 16) [[likely]] {
                    const __m256i live = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kLiveWords + 16 - n));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(R + base), _mm256_blendv_epi8(stored, msg, live));
                } else {
                    alignas(32) Q sm[16];
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sm), msg);
                    for (int l = 0; l < n; ++l) R[base + l] = sm[l];
                }
                if (Forward) store_updates(P + g.columns + base, pn, n);
                else scatter_words(P, g.csr_ind + base, pn, n);
            }
        }
        if (Forward) {
            const std::uint16_t* const last = a.posterior_links + g.edges;
            int c = 0;
            for (; c + kLanes <= g.columns; c += kLanes)
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(P + c), _mm256_i32gather_epi32(P,
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(last + c))), 4));
            for (; c < g.columns; ++c) P[c] = P[last[c]];
        }
        return true;
    }
#elif defined(LDPC_SIMD_ISA_NEON)
    static constexpr int kLanes = 4;
    // Four codes at p, widened; a partial block through a zeroed copy of the `left` codes there are.
    static int32x4_t load_codes(const Q* p, int left) {
        alignas(16) Q tmp[8] = {};
        const Q* src = p;
        if (left < kLanes) {
            for (int l = 0; l < left; ++l) tmp[l] = p[l];
            src = tmp;
        }
        if constexpr (std::is_same_v<Q, std::int16_t>) {
            return vmovl_s16(vld1_s16(src));
        } else {
            std::int32_t word;
            std::memcpy(&word, src, sizeof(word));
            return vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_s32(vdup_n_s32(word)))));
        }
    }
    static int32x4_t gather32(const std::int32_t* P, const int* columns, int left) {
        if (left >= kLanes) {
            int32x4_t x = vld1q_dup_s32(P + columns[0]);
            x = vld1q_lane_s32(P + columns[1], x, 1);
            x = vld1q_lane_s32(P + columns[2], x, 2);
            return vld1q_lane_s32(P + columns[3], x, 3);
        }
        alignas(16) std::int32_t t[4] = {};
        for (int l = 0; l < left; ++l) t[l] = P[columns[l]];
        return vld1q_s32(t);
    }
    static uint32x4_t lane_mask(int left) {
        alignas(16) static const std::int32_t lane[4] = {0, 1, 2, 3};
        return vcltq_s32(vld1q_s32(lane), vdupq_n_s32(left));
    }
    static void merge(int32x4_t m1v, int32x4_t m2v, int& m1, int& m2) {
        const auto step = [&](int32x4_t b1, int32x4_t b2) {
            const int32x4_t n2 = vminq_s32(vmaxq_s32(m1v, b1), vminq_s32(m2v, b2));
            m1v = vminq_s32(m1v, b1);
            m2v = n2;
        };
        step(vextq_s32(m1v, m1v, 2), vextq_s32(m2v, m2v, 2));
        step(vrev64q_s32(m1v), vrev64q_s32(m2v));
        m1 = vgetq_lane_s32(m1v, 0);
        m2 = vgetq_lane_s32(m2v, 0);
    }

    // False: the visit's settled test held inside the iteration (SectorBody::horizontal_iteration).
    static bool iteration(const LocalVisitArgs<Q>& a, std::int32_t* P) noexcept {
        const Geometry g = a.geo;
        Q* const R = a.tile.messages;
        std::int32_t* const stash = a.tile.row_stash;
        const Transform<Q> tf = a.tf;
        const int cap = tf.storage_cap;
        const auto stop = a.stop;
        const void* const stop_context = a.stop_context;
        const int32x4_t vcap = vdupq_n_s32(cap), ncap = vdupq_n_s32(-cap);
        const int32x4_t big = vdupq_n_s32(std::numeric_limits<Q>::max());
        const int32x4_t one = vdupq_n_s32(1);
        for (int idx = 0; idx < g.rows; ++idx) {
            if (stop && (idx & (kSettledTestRows - 1)) == kSettledTestRows - 1 && stop(stop_context)) return false;
            const int r = a.order ? a.order[idx] : idx;
            const int e0 = g.csr_ptr[r], e1 = g.csr_ptr[r + 1];
            if (e0 == e1) continue;
            int32x4_t m1v = big, m2v = big;
            uint32x4_t nonpos = vdupq_n_u32(0);
            for (EdgeCursor edge = e0; edge < e1; edge += kLanes) {
                const int base = static_cast<int>(edge);
                const int left = e1 - base;
                const uint32x4_t m = lane_mask(left);
                const int32x4_t p = gather32(P, g.csr_ind + base, left);
                vst1q_s32(stash + (base - e0), p);
                const int32x4_t q = vminq_s32(vmaxq_s32(vsubq_s32(p, load_codes(R + base, left)), ncap), vcap);
                const int32x4_t ab = vbslq_s32(m, vabsq_s32(q), big);
                m2v = vminq_s32(vmaxq_s32(ab, m1v), m2v);
                m1v = vminq_s32(ab, m1v);
                // q <= 0 is 1 > q; a padding lane is masked out
                nonpos = veorq_u32(nonpos, vandq_u32(vcgtq_s32(one, q), m));
            }
            // the parity of the lanes' xor-folded predicates: each set lane contributes one
            const unsigned count = static_cast<unsigned>(vaddvq_u32(vshrq_n_u32(nonpos, 31)));
            const unsigned parity = (a.tile.syndrome[r] & 1U) ^ (count & 1U);
            int m1 = 0, m2 = 0;
            merge(m1v, m2v, m1, m2);
            const bool single = e1 - e0 == 1;
            const int32x4_t t1 = vdupq_n_s32(Body::transform(m1, tf, single));
            const int32x4_t t2 = vdupq_n_s32(Body::transform(m2, tf, single));
            const int32x4_t vm1 = vdupq_n_s32(m1);
            const uint32x4_t vpar = vdupq_n_u32(parity ? 0xFFFFFFFFU : 0U);
            for (EdgeCursor edge = e0; edge < e1; edge += kLanes) {
                const int base = static_cast<int>(edge);
                const int left = e1 - base;
                const int32x4_t p = vld1q_s32(stash + (base - e0));
                const int32x4_t rv = load_codes(R + base, left);
                const int32x4_t q = vminq_s32(vmaxq_s32(vsubq_s32(p, rv), ncap), vcap);
                // the exclude-self rule: an edge at the row minimum takes t2
                int32x4_t msg = vbslq_s32(vceqq_s32(vabsq_s32(q), vm1), t2, t1);
                const int32x4_t neg = vreinterpretq_s32_u32(veorq_u32(vpar, vcgtq_s32(one, q)));
                msg = vsubq_s32(veorq_s32(msg, neg), neg);
                const int32x4_t pn = vminq_s32(vmaxq_s32(vsubq_s32(vaddq_s32(p, msg), rv), ncap), vcap);
                alignas(16) std::int32_t sm[kLanes], sp[kLanes];
                vst1q_s32(sm, msg);
                vst1q_s32(sp, pn);
                const int* const cols = g.csr_ind + base;
                const int count = left >= kLanes ? kLanes : left;
                for (int l = 0; l < count; ++l) {
                    R[base + l] = static_cast<Q>(sm[l]);
                    P[cols[l]] = sp[l];
                }
            }
        }
        return true;
    }

#endif

    // The quantised install at width 1 (SectorBody::install_quantized) from integer prior codes, the initial
    // codes or the code interface's: kLanes columns at a time. A cold install clears its message extent and copies
    // the prior; a warm one folds each lane's column codes onto its prior in that column's CSC order, saturating
    // at each addition as the body does. A lane whose code a dword read would overrun installs its column alone.
    // A certified prior delta runs across contiguous columns; float priors run the body.
    template <typename P>
    static void install_quantized(const QuantizedInstallArgs<Q, P>& a) noexcept {
        if (!a.initial_prior && !a.code_prior) {
            Body::template install_quantized<P>(a);
            return;
        }
        if (a.warm && a.previous_prior) {
            using Wide = QuantizedLanes<Q, ::ldpc::bpsimd::VLanes<std::int32_t>, ::ldpc::bpsimd::VLanes<float>>;
            const Q* prior = a.initial_prior ? a.initial_prior : a.code_prior;
            const Q cap = a.quantization->storage_cap;
            int c = 0;
            for (; c + kLanes <= a.columns; c += kLanes)
                Wide::store(a.posterior + c, Wide::adddelta(Wide::load(a.posterior + c), Wide::load(prior + c),
                                                          Wide::load(a.previous_prior + c), cap));
            for (; c < a.columns; ++c)
                Lanes::store(a.posterior + c, Lanes::adddelta(Lanes::load(a.posterior + c), Lanes::load(prior + c),
                                                           Lanes::load(a.previous_prior + c), cap));
            return;
        }
        const Q* prior = a.initial_prior ? a.initial_prior : a.code_prior;
        if (!a.warm) {
            if (a.edges > 0 && !a.defer_message_zero)
                std::memset(a.messages, 0, static_cast<std::size_t>(a.edges) * sizeof(Q));
            if (a.columns > 0) std::memcpy(a.posterior, prior, static_cast<std::size_t>(a.columns) * sizeof(Q));
            return;
        }
        if (a.edges <= 0) {
            Body::template install_quantized<P>(a);
            return;
        }
        const int cap = a.quantization->storage_cap;
        constexpr int kShift = 32 - 8 * static_cast<int>(sizeof(Q));
        const int last_safe = a.edges - static_cast<int>(4 / sizeof(Q));
        const auto scalar_column = [&](int c) {
            int value = prior[c];
            for (int k = a.csc_ptr[c]; k < a.csc_ptr[c + 1]; ++k) {
                value += a.messages[a.csc_edge[k]];
                value = value < -cap ? -cap : value > cap ? cap : value;
            }
            a.posterior[c] = static_cast<Q>(value);
        };
        for (int c0 = 0; c0 < a.columns; c0 += kLanes) {
            const int left = a.columns - c0;
#if defined(LDPC_SIMD_ISA_AVX512)
            const __mmask16 m = left >= kLanes ? __mmask16(0xFFFF) : __mmask16((1U << left) - 1U);
            const __m512i start = _mm512_maskz_loadu_epi32(m, a.csc_ptr + c0);
            const __m512i degree = _mm512_sub_epi32(_mm512_maskz_loadu_epi32(m, a.csc_ptr + c0 + 1), start);
            const int most = _mm512_mask_reduce_max_epi32(m, degree);
            const __m512i safe_edge = _mm512_set1_epi32(last_safe), vcap = _mm512_set1_epi32(cap), ncap = _mm512_set1_epi32(-cap);
            __m512i value = load_codes(prior + c0, m);
            __mmask16 alone = 0;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
            for (int k = 0; k < most; ++k) {
                const __mmask16 live = _mm512_mask_cmpgt_epi32_mask(m, degree, _mm512_set1_epi32(k));
                const __m512i edge = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), live,
                    _mm512_add_epi32(start, _mm512_set1_epi32(k)), a.csc_edge, 4);
                const __mmask16 safe = _mm512_mask_cmple_epi32_mask(live, edge, safe_edge);
                alone = static_cast<__mmask16>(alone | (live & ~safe));
                const __m512i word = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), safe, edge, a.messages,
                                                                 static_cast<int>(sizeof(Q)));
                const __m512i code = _mm512_srai_epi32(_mm512_slli_epi32(word, kShift), kShift);
                value = _mm512_mask_min_epi32(value, live, _mm512_max_epi32(_mm512_add_epi32(value, code), ncap), vcap);
            }
#pragma GCC diagnostic pop
            store_codes(a.posterior + c0, m, value);
            for (unsigned rest = alone; rest; rest &= rest - 1U) scalar_column(c0 + std::countr_zero(rest));
#elif defined(LDPC_SIMD_ISA_AVX2)
            const __m256i m = lane_mask(left);
            const __m256i start = _mm256_maskload_epi32(a.csc_ptr + c0, m);
            const __m256i degree = _mm256_and_si256(_mm256_sub_epi32(_mm256_maskload_epi32(a.csc_ptr + c0 + 1, m), start), m);
            alignas(32) std::int32_t d[kLanes], v0[kLanes] = {};
            _mm256_store_si256(reinterpret_cast<__m256i*>(d), degree);
            int most = 0;
            const int count = left >= kLanes ? kLanes : left;
            for (int l = 0; l < kLanes; ++l) most = d[l] > most ? d[l] : most;
            for (int l = 0; l < count; ++l) v0[l] = prior[c0 + l];
            const __m256i safe_edge = _mm256_set1_epi32(last_safe), vcap = _mm256_set1_epi32(cap), ncap = _mm256_set1_epi32(-cap);
            __m256i value = _mm256_load_si256(reinterpret_cast<const __m256i*>(v0)), alone = _mm256_setzero_si256();
            for (int k = 0; k < most; ++k) {
                const __m256i live = _mm256_cmpgt_epi32(degree, _mm256_set1_epi32(k));
                const __m256i edge = _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), a.csc_edge,
                    _mm256_add_epi32(start, _mm256_set1_epi32(k)), live, 4);
                const __m256i safe = _mm256_andnot_si256(_mm256_cmpgt_epi32(edge, safe_edge), live);
                alone = _mm256_or_si256(alone, _mm256_andnot_si256(safe, live));
                const __m256i word = _mm256_mask_i32gather_epi32(_mm256_setzero_si256(),
                    reinterpret_cast<const int*>(a.messages), edge, safe, static_cast<int>(sizeof(Q)));
                const __m256i code = _mm256_srai_epi32(_mm256_slli_epi32(word, kShift), kShift);
                const __m256i next = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(value, code), ncap), vcap);
                value = _mm256_blendv_epi8(value, next, live);
            }
            alignas(32) std::int32_t out[kLanes];
            _mm256_store_si256(reinterpret_cast<__m256i*>(out), value);
            for (int l = 0; l < count; ++l) a.posterior[c0 + l] = static_cast<Q>(out[l]);
            for (unsigned rest = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(alone))); rest; rest &= rest - 1U)
                scalar_column(c0 + std::countr_zero(rest));
#elif defined(LDPC_SIMD_ISA_NEON)
            // Each lane's code is read by its own load (no dword read can overrun), so no column runs alone.
            (void)last_safe;
            (void)scalar_column;
            const int count = left >= kLanes ? kLanes : left;
            alignas(16) std::int32_t start[kLanes] = {}, d[kLanes] = {}, v0[kLanes] = {};
            int most = 0;
            for (int l = 0; l < count; ++l) {
                start[l] = a.csc_ptr[c0 + l];
                d[l] = a.csc_ptr[c0 + l + 1] - start[l];
                v0[l] = prior[c0 + l];
                most = d[l] > most ? d[l] : most;
            }
            const int32x4_t degree = vld1q_s32(d), vcap = vdupq_n_s32(cap), ncap = vdupq_n_s32(-cap);
            int32x4_t value = vld1q_s32(v0);
            for (int k = 0; k < most; ++k) {
                const uint32x4_t live = vcgtq_s32(degree, vdupq_n_s32(k));
                alignas(16) std::int32_t code[kLanes] = {};
                for (int l = 0; l < count; ++l)
                    if (k < d[l]) code[l] = a.messages[a.csc_edge[start[l] + k]];
                const int32x4_t next = vminq_s32(vmaxq_s32(vaddq_s32(value, vld1q_s32(code)), ncap), vcap);
                value = vbslq_s32(live, next, value);
            }
            alignas(16) std::int32_t out[kLanes];
            vst1q_s32(out, value);
            for (int l = 0; l < count; ++l) a.posterior[c0 + l] = static_cast<Q>(out[l]);
#endif
        }
    }

    // SectorBody::local_visit<false> at one lane, on the staged
    // posterior; the body when no staging buffer was prepared.
    static void visit(LocalVisitArgs<Q>& a) noexcept {
        run(a, [](const LocalVisitArgs<Q>& x, std::int32_t* P) noexcept { return iteration(x, P); });
    }
#if defined(LDPC_SIMD_ISA_AVX2)
    // The same visit with the 16-bit lane iteration, which the decoder binds under the pair iteration's admission.
    static void visit_words(LocalVisitArgs<Q>& a) noexcept {
        run<true>(a, [](const LocalVisitArgs<Q>& x, std::int32_t* P) noexcept {
            if (x.posterior_links)
                return x.messages_zero ? iteration_words<PairLanesI16, true, true>(x, P)
                                       : iteration_words<PairLanesI16, false, true>(x, P);
            return x.messages_zero ? iteration_words<PairLanesI16, true, false>(x, P)
                                   : iteration_words<PairLanesI16, false, false>(x, P);
        });
    }
#endif

    // Words: the iteration reads unwritten messages as zero in its first iteration (LocalVisitArgs::messages_zero).
    template <bool Words = false, typename Iteration>
    static void run(LocalVisitArgs<Q>& a, Iteration iteration_rows) noexcept {
        if (a.messages_zero && (!Words || !(a.active_mask & 1U) || a.iterations < 1 || a.tile.posterior32 == nullptr ||
                                a.tile.row_stash == nullptr || a.tile.syndrome_bytes == nullptr)) {
            if (a.geo.edges) std::memset(a.tile.messages, 0, static_cast<std::size_t>(a.geo.edges) * sizeof(Q));
            a.messages_zero = false;
        }
        if (a.tile.posterior32 == nullptr || a.tile.row_stash == nullptr || a.tile.syndrome_bytes == nullptr) {
            Body::template local_visit<false>(a);
            return;
        }
        a.satisfied_mask = 0;
        a.iterations_executed = 0;
        a.active_lane_iterations = 0;
        if (!(a.active_mask & 1U)) return;
        const int columns = a.geo.columns;
        Q* const posterior = a.tile.posterior;
        std::int32_t* const P = a.tile.posterior32;
        for (int c = 0; c < columns; ++c) P[c] = posterior[c];
        a.history_on_posterior = false;
        for (int s = 0; next_iteration(s, a.iterations);) {
            if (a.history_on_posterior) {
                // the first iteration's plane (LocalVisitArgs::defer_history_copy), before this iteration changes P
                fold_staged_history(a.history, P, columns, true);
                a.history_on_posterior = false;
            }
            a.active_lane_iterations += 1;
            if (!iteration_rows(a, P)) {
                a.stopped = true;
                break;
            }
            a.messages_zero = false;  // the iteration wrote every message
            a.iterations_executed = s;
            if (a.history) {
                if (s == 1 && a.defer_history_copy) a.history_on_posterior = true;
                else fold_staged_history(a.history, P, columns, s == 1);
            }
            if (s < a.iterations && a.stop && a.stop(a.stop_context)) {
                a.stopped = true;
                break;
            }
            if (a.check_interval > 0 && (s % a.check_interval) == 0) {
                if (Body::local_satisfied(a.geo, P, a.tile.syndrome_bytes)) {
                    a.satisfied_mask = 1U;
                    break;
                }
            }
        }
        for (int c = 0; c < columns; ++c) posterior[c] = static_cast<Q>(P[c]);
    }
};

// The int8 interface over dense parents (the width-1 int8 tables of the
// AVX2, AVX-512 and NEON objects). Every message of the min-sum publications is
// elementwise per parent once its group's reduction is known, so a scalar
// pass over the groups writes each member's group word into the sector's
// per-parent word array (GroupArgs::group_word) and the messages are then
// formed over every parent of the model, eight, sixteen or four a vector, with the
// words, the exclusion tables, the cavities and the messages all contiguous.
// Only members are ever written to the word array, so a parent outside the
// sector reads 0 and writes 0, which its message already is (only this
// sector's publication ever writes it). Byte identity with the integer body
// at width 1: each message is the same int32 expression and every parent is
// written once. Without the word array the body runs.
template <typename Lanes>
struct SectorCodeLanesI8 {
    using Q = std::int8_t;
    using Body = SectorBody<Q, Lanes>;
    static_assert(Lanes::W == 1, "the dense publication serves the width-1 int8 tables");

#if defined(LDPC_SIMD_ISA_NEON)
    // Exactly four bytes are read and written per block (a d-register access would touch eight).
    template <typename Byte>
    static int32x4_t load_four(const Byte* p) noexcept {
        std::uint32_t word;
        std::memcpy(&word, p, sizeof(word));
        return vreinterpretq_s32_u32(vdupq_n_u32(word));
    }
    static int32x4_t load_bytes(const std::int8_t* p) noexcept {
        return vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(vreinterpretq_s8_s32(load_four(p))))));
    }
    template <typename Byte>
    static int32x4_t load_bytes_unsigned(const Byte* p) noexcept {
        return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(vreinterpretq_u8_s32(load_four(p)))))));
    }
    static void store_bytes(Q* p, int32x4_t x) noexcept {
        const int16x4_t words = vqmovn_s32(x);
        const int8x8_t bytes = vqmovn_s16(vcombine_s16(words, words));
        const std::int32_t word = vget_lane_s32(vreinterpret_s32_s8(bytes), 0);
        std::memcpy(p, &word, sizeof(word));
    }
#endif

    static Q initial_message(int e, int excl, unsigned excl_neg, int cap) noexcept {
        int mag = e < 0 ? -e : e;
        mag = mag < excl ? mag : excl;
        mag = mag < cap ? mag : cap;
        return static_cast<Q>(((e <= 0) != (excl_neg != 0U)) ? -mag : mag);
    }

    // Cycle 0: each member's word is its group's evidence; the message is
    // min(|E|, the exclusion, cap), negated when E <= 0 differs from the
    // exclusion's parity.
    static void extrinsic_initial(const GroupArgs<Q>& args) noexcept {
        const GroupArgs<Q> a = args;
        if (a.group_word == nullptr) {
            Body::minsum_extrinsic_initial(a);
            return;
        }
        std::int32_t* const word = a.group_word;
        for (int g = 0; g < a.columns; ++g) {
            const std::int32_t e = a.evidence[g];
            const int k0 = a.group_parent_ptr[g], k1 = a.group_parent_ptr[g + 1];
            for (int k = k0; k < k1; ++k) word[a.group_parent_ind[k]] = e;
        }
        const int cap = a.cap;
        int j = 0;
#if defined(LDPC_SIMD_ISA_AVX512)
        const __m512i vcap = _mm512_set1_epi32(cap), zero = _mm512_setzero_si512();
        for (; j < a.parents; j += 16) {
            const int left = a.parents - j;
            const __mmask16 m = left >= 16 ? __mmask16(0xFFFF) : __mmask16((1U << left) - 1U);
            const __m512i ev = _mm512_maskz_loadu_epi32(m, word + j);
            const __m512i excl = _mm512_cvtepi8_epi32(_mm_maskz_loadu_epi8(m, a.excl_mag + j));
            const __m128i neg8 = _mm_maskz_loadu_epi8(m, a.excl_neg + j);
            const __m512i mag = _mm512_min_epi32(_mm512_min_epi32(_mm512_abs_epi32(ev), excl), vcap);
            const __mmask16 neg = static_cast<__mmask16>(_mm512_cmple_epi32_mask(ev, zero) ^ _mm_test_epi8_mask(neg8, neg8));
            _mm_mask_storeu_epi8(a.out + j, m, _mm512_cvtepi32_epi8(_mm512_mask_sub_epi32(mag, neg, zero, mag)));
        }
#elif defined(LDPC_SIMD_ISA_AVX2)
        const __m256i vcap = _mm256_set1_epi32(cap), zero = _mm256_setzero_si256(), one = _mm256_set1_epi32(1);
        for (; j + 8 <= a.parents; j += 8) {
            const __m256i ev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(word + j));
            const __m256i excl = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a.excl_mag + j)));
            const __m256i nflag = _mm256_cmpgt_epi32(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a.excl_neg + j))), zero);
            const __m256i mag = _mm256_min_epi32(_mm256_min_epi32(_mm256_abs_epi32(ev), excl), vcap);
            // E <= 0 is 1 > E; the message is (mag ^ neg) - neg
            const __m256i neg = _mm256_xor_si256(_mm256_cmpgt_epi32(one, ev), nflag);
            const __m256i msg = _mm256_sub_epi32(_mm256_xor_si256(mag, neg), neg);
            const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(msg), _mm256_extracti128_si256(msg, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(a.out + j), _mm_packs_epi16(w, w));
        }
#elif defined(LDPC_SIMD_ISA_NEON)
        const int32x4_t vcap = vdupq_n_s32(cap), one = vdupq_n_s32(1);
        for (; j + 4 <= a.parents; j += 4) {
            const int32x4_t ev = vld1q_s32(word + j);
            const int32x4_t excl = load_bytes(a.excl_mag + j);
            const uint32x4_t nflag = vcgtq_s32(load_bytes_unsigned(a.excl_neg + j), vdupq_n_s32(0));
            const int32x4_t mag = vminq_s32(vminq_s32(vabsq_s32(ev), excl), vcap);
            // E <= 0 is 1 > E; the message is (mag ^ neg) - neg
            const int32x4_t neg = vreinterpretq_s32_u32(veorq_u32(vcgtq_s32(one, ev), nflag));
            store_bytes(a.out + j, vsubq_s32(veorq_s32(mag, neg), neg));
        }
#endif
        for (; j < a.parents; ++j) a.out[j] = initial_message(word[j], a.excl_mag[j], a.excl_neg[j], cap);
    }

    // The consuming visit's min-sum extrinsic: a scalar pass per group
    // reduces its members' cavities to one word (min(|E|, min1, cap),
    // min(|E|, min2, cap), min1 and the sign parity with E's, a byte each)
    // written to its members, and the parents then select per lane (the
    // second minimum where |m_j| equals the first, as the body's tie rule).
    // A parent outside the sector reads the word 0 and writes 0.
    // A stored cavity code t (see aggregate): |m| in bits 0-6, m <= 0 in bit 7.
    static Q message(unsigned t, std::int32_t w) noexcept {
        const int ab = static_cast<int>(t & 0x7FU);
        const int mag = ab == ((w >> 16) & 0xFF) ? (w >> 8) & 0xFF : w & 0xFF;
        return static_cast<Q>((((w >> 24) & 1) != static_cast<int>(t >> 7)) ? -mag : mag);
    }

    static void extrinsic(const GroupArgs<Q>& args) noexcept {
        const GroupArgs<Q> a = args;
        if (a.group_word == nullptr) {
            Body::minsum_extrinsic(a);
            return;
        }
        std::int32_t* const word = a.group_word;
        const int cap = a.cap;
        for (int g = 0; g < a.columns; ++g) {
            const int k0 = a.group_parent_ptr[g], k1 = a.group_parent_ptr[g + 1];
            int min1 = std::numeric_limits<Q>::max(), min2 = min1;
            unsigned parity = 0;
            for (int k = k0; k < k1; ++k) {
                const unsigned t = static_cast<std::uint8_t>(a.cavity[a.group_parent_ind[k]]);
                const int ab = static_cast<int>(t & 0x7FU);
                const int hi = ab > min1 ? ab : min1;
                min2 = hi < min2 ? hi : min2;
                min1 = ab < min1 ? ab : min1;
                parity ^= t;
            }
            parity >>= 7;
            const int e = a.evidence[g];
            const int eabs = e < 0 ? -e : e;
            int a1 = eabs < min1 ? eabs : min1, a2 = eabs < min2 ? eabs : min2;
            a1 = a1 < cap ? a1 : cap;
            a2 = a2 < cap ? a2 : cap;
            const unsigned sign = parity ^ (e <= 0 ? 1U : 0U);
            const auto w = static_cast<std::int32_t>(static_cast<unsigned>(a1) | (static_cast<unsigned>(a2) << 8) |
                                                     (static_cast<unsigned>(min1) << 16) | (sign << 24));
            for (int k = k0; k < k1; ++k) word[a.group_parent_ind[k]] = w;
        }
        int j = 0;
#if defined(LDPC_SIMD_ISA_AVX512)
        const __m512i zero = _mm512_setzero_si512(), lo = _mm512_set1_epi32(0xFF);
        for (; j < a.parents; j += 16) {
            const int left = a.parents - j;
            const __mmask16 mk = left >= 16 ? __mmask16(0xFFFF) : __mmask16((1U << left) - 1U);
            const __m512i w = _mm512_maskz_loadu_epi32(mk, word + j);
            const __m512i t = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(mk, a.cavity + j));
            const __mmask16 tie = _mm512_cmpeq_epi32_mask(_mm512_and_si512(t, _mm512_set1_epi32(0x7F)),
                                                          _mm512_and_si512(_mm512_srli_epi32(w, 16), lo));
            const __m512i mag = _mm512_mask_blend_epi32(tie, _mm512_and_si512(w, lo),
                                                        _mm512_and_si512(_mm512_srli_epi32(w, 8), lo));
            const __mmask16 neg = static_cast<__mmask16>(_mm512_test_epi32_mask(t, _mm512_set1_epi32(0x80)) ^
                                                         _mm512_test_epi32_mask(w, _mm512_set1_epi32(1 << 24)));
            _mm_mask_storeu_epi8(a.out + j, mk, _mm512_cvtepi32_epi8(_mm512_mask_sub_epi32(mag, neg, zero, mag)));
        }
#elif defined(LDPC_SIMD_ISA_AVX2)
        const __m256i lo = _mm256_set1_epi32(0xFF), low7 = _mm256_set1_epi32(0x7F);
        for (; j + 8 <= a.parents; j += 8) {
            const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(word + j));
            const __m256i t = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a.cavity + j)));
            const __m256i tie = _mm256_cmpeq_epi32(_mm256_and_si256(t, low7), _mm256_and_si256(_mm256_srli_epi32(w, 16), lo));
            const __m256i mag = _mm256_blendv_epi8(_mm256_and_si256(w, lo), _mm256_and_si256(_mm256_srli_epi32(w, 8), lo), tie);
            // (word sign bit) xor (the cavity's m <= 0 bit), as an all-ones mask
            const __m256i neg = _mm256_xor_si256(_mm256_cmpgt_epi32(t, low7),
                                                 _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_srli_epi32(w, 24)));
            const __m256i msg = _mm256_sub_epi32(_mm256_xor_si256(mag, neg), neg);
            const __m128i p = _mm_packs_epi32(_mm256_castsi256_si128(msg), _mm256_extracti128_si256(msg, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(a.out + j), _mm_packs_epi16(p, p));
        }
#elif defined(LDPC_SIMD_ISA_NEON)
        const int32x4_t lo = vdupq_n_s32(0xFF), low7 = vdupq_n_s32(0x7F);
        for (; j + 4 <= a.parents; j += 4) {
            const int32x4_t w = vld1q_s32(word + j);
            const int32x4_t t = load_bytes_unsigned(a.cavity + j);
            const uint32x4_t tie = vceqq_s32(vandq_s32(t, low7),
                                             vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(w), 16)), lo));
            const int32x4_t mag = vbslq_s32(tie,
                vandq_s32(vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(w), 8)), lo), vandq_s32(w, lo));
            // (word sign bit) xor (the cavity's m <= 0 bit), as an all-ones mask
            const int32x4_t neg = veorq_s32(vreinterpretq_s32_u32(vcgtq_s32(t, low7)),
                vnegq_s32(vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(w), 24))));
            store_bytes(a.out + j, vsubq_s32(veorq_s32(mag, neg), neg));
        }
#endif
        for (; j < a.parents; ++j) a.out[j] = message(static_cast<std::uint8_t>(a.cavity[j]), word[j]);
    }

    // The consuming visit's aggregate: every parent's cavity
    // m_j = clip(lambda_j + n_j, cap) in byte lanes over dense parents (a
    // saturating int8 add, then the clip: the true sum lies in [-254, 254] and
    // cap <= 127, so saturating first changes no clipped value; a parent
    // outside the sector writes a cavity nothing reads), stored as the code
    // |m_j| | (m_j <= 0) << 7, which is all this extrinsic reads of it; then
    // the group loop: alpha_a = the parity-signed min(min |m_j|, cap) and,
    // with `install`, the column's warm install.
    static void aggregate(const GroupArgs<Q>& args) noexcept {
        const GroupArgs<Q> a = args;
        if (a.parents <= 0 || a.group_word == nullptr) {
            Body::minsum_aggregate(a);
            return;
        }
        const int cap = a.cap;
        int j = 0;
#if defined(LDPC_SIMD_ISA_AVX512)
        const __m512i hi = _mm512_set1_epi8(static_cast<char>(cap)), lo = _mm512_set1_epi8(static_cast<char>(-cap));
        const __m512i sign = _mm512_set1_epi8(static_cast<char>(0x80));
        for (; j < a.parents; j += 64) {
            const int left = a.parents - j;
            const __mmask64 m = left >= 64 ? ~__mmask64(0) : (__mmask64(1) << left) - 1U;
            const __m512i x = _mm512_adds_epi8(_mm512_maskz_loadu_epi8(m, a.lambda + j), _mm512_maskz_loadu_epi8(m, a.other + j));
            const __m512i c = _mm512_min_epi8(_mm512_max_epi8(x, lo), hi);
            const __m512i mag = _mm512_abs_epi8(c);
            _mm512_mask_storeu_epi8(a.cavity + j, m, _mm512_mask_blend_epi8(_mm512_cmple_epi8_mask(c, _mm512_setzero_si512()),
                                                                             mag, _mm512_or_si512(mag, sign)));
        }
#elif defined(LDPC_SIMD_ISA_AVX2)
        const __m256i hi = _mm256_set1_epi8(static_cast<char>(cap)), lo = _mm256_set1_epi8(static_cast<char>(-cap));
        const __m256i one = _mm256_set1_epi8(1), sign = _mm256_set1_epi8(static_cast<char>(0x80));
        for (; j + 32 <= a.parents; j += 32) {
            const __m256i x = _mm256_adds_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.lambda + j)),
                                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.other + j)));
            const __m256i c = _mm256_min_epi8(_mm256_max_epi8(x, lo), hi);
            // m <= 0 is 1 > m
            const __m256i t = _mm256_or_si256(_mm256_abs_epi8(c), _mm256_and_si256(_mm256_cmpgt_epi8(one, c), sign));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(a.cavity + j), t);
        }
#elif defined(LDPC_SIMD_ISA_NEON)
        const int8x16_t hi = vdupq_n_s8(static_cast<std::int8_t>(cap)), lo = vdupq_n_s8(static_cast<std::int8_t>(-cap));
        const int8x16_t one = vdupq_n_s8(1);
        const uint8x16_t sign = vdupq_n_u8(0x80);
        for (; j + 16 <= a.parents; j += 16) {
            const int8x16_t x = vqaddq_s8(vld1q_s8(a.lambda + j), vld1q_s8(a.other + j));
            const int8x16_t c = vminq_s8(vmaxq_s8(x, lo), hi);
            // m <= 0 is 1 > m
            const uint8x16_t t = vorrq_u8(vreinterpretq_u8_s8(vabsq_s8(c)), vandq_u8(vcgtq_s8(one, c), sign));
            vst1q_s8(a.cavity + j, vreinterpretq_s8_u8(t));
        }
#endif
        for (; j < a.parents; ++j) {
            const int x = a.lambda[j] + a.other[j];
            const int c = x < -cap ? -cap : (x > cap ? cap : x);
            a.cavity[j] = static_cast<Q>(static_cast<std::uint8_t>((c < 0 ? -c : c) | (c <= 0 ? 0x80 : 0)));
        }
        InstallArgs<Q> ia{};
        if (a.install) ia = *a.install;
        const int storage_cap = ia.storage_cap;
        for (int g = 0; g < a.columns; ++g) {
            const int k0 = a.group_parent_ptr[g], k1 = a.group_parent_ptr[g + 1];
            int min1 = std::numeric_limits<Q>::max();
            unsigned parity = 0;
            for (int k = k0; k < k1; ++k) {
                const unsigned t = static_cast<std::uint8_t>(a.cavity[a.group_parent_ind[k]]);
                const int ab = static_cast<int>(t & 0x7FU);
                min1 = ab < min1 ? ab : min1;
                parity ^= t;
            }
            const int mag = min1 < cap ? min1 : cap;
            int value = (parity >> 7) ? -mag : mag;
            a.alpha[g] = static_cast<Q>(value);
            if (a.install) {
                const int e0 = ia.csc_ptr[g], e1 = ia.csc_ptr[g + 1];
                for (int k = e0; k < e1; ++k) {
                    const int x = value + ia.messages[ia.csc_edge[k]];
                    value = x < -storage_cap ? -storage_cap : (x > storage_cap ? storage_cap : x);
                }
                ia.posterior[g] = static_cast<Q>(value);
            }
        }
    }
};

// The groups whose evidence is strictly below the prepared limit, in ascending order.
template <typename Q>
int threshold_groups(const Q* evidence, const Q* limit, int columns, int* groups) noexcept {
    return list_positions(columns, groups, [&](int at, int n) noexcept { return below_word(evidence + at, limit + at, n); });
}
