// simd/sector_first_cycle.inc
//
// What one shot takes from the first cycle's evidence of both sectors (the exact rule on codes), in the int32 lanes `L`
// of the object. ../sector_decoder_rules.inc holds the rules.
//
// - first_threshold: the parents of negative belief after both initial visits (SectorDecoder::initial_threshold).
// - quiet_terms and quiet_priors: the two passes over a QuietExchange (SectorDecoder::quiet_aggregate).
//
// The AVX2, AVX-512 and NEON units include this file after sector_row_lanes.inc, inside the same anonymous namespace.

using QuietRecord = sector_detail::QuietExchange::Record;

// What the instruction sets write each in its own way:
// - codes_at: row[index[i]] in int32 lanes.
// - put_places: base + the place of each set bit of `bits`, one a lane, to `out`, and what else a register holds.
// - pick_codes: from[place[i]] of a screen of records, whose places are below QuietExchange::kScreen.
// - put_records: base + the place of each set bit of `bits` to `list` and the code there to `sent`, in whole registers.
// - quiet_lanes: the rows of the records list[0], list[1], ..., two lanes a record, each with sent[i].
template <typename L>
struct QuietLanes { typename L::v sent, excl, quiet, prior; };
using QuietLane = QuietLanes<::ldpc::bpsimd::VLanes<std::int32_t>>;
#if defined(LDPC_SIMD_ISA_AVX512)
template <typename Q>
LDPC_ALWAYS_INLINE __m512i codes_at(const Q* row, const int* index) noexcept {
    const auto eight = [&](const int* i) noexcept {
        __m128i x = _mm_cvtsi32_si128(row[i[0]]);
        x = _mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(x, row[i[1]], 1), row[i[2]], 2), row[i[3]], 3);
        x = _mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(x, row[i[4]], 4), row[i[5]], 5), row[i[6]], 6);
        return _mm_insert_epi16(x, row[i[7]], 7);
    };
    return _mm512_cvtepi16_epi32(_mm256_inserti128_si256(_mm256_castsi128_si256(eight(index)), eight(index + 8), 1));
}
LDPC_ALWAYS_INLINE void put_places(unsigned bits, int base, int* out) noexcept {
    const __m512i places = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    _mm512_storeu_si512(out, _mm512_maskz_compress_epi32(static_cast<__mmask16>(bits), _mm512_add_epi32(_mm512_set1_epi32(base), places)));
}
LDPC_ALWAYS_INLINE void pick_codes(const std::int16_t* from, const std::uint16_t* place, std::int16_t* to) noexcept {
    _mm512_store_si512(to, _mm512_permutexvar_epi16(_mm512_loadu_si512(place), _mm512_loadu_si512(from)));
}
LDPC_ALWAYS_INLINE void put_records(std::uint64_t bits, int base, const std::int16_t* code, std::int32_t* list, std::int32_t* sent) noexcept {
    for (int at = 0; at < 64; at += 16, bits >>= 16) {
        const auto some = static_cast<unsigned>(bits & 0xFFFFU);
        put_places(some, base + at, list);
        const __m512i wide = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(code + at)));
        _mm512_storeu_si512(sent, _mm512_maskz_compress_epi32(static_cast<__mmask16>(some), wide));
        list += std::popcount(some), sent += std::popcount(some);
    }
}
LDPC_ALWAYS_INLINE QuietLane quiet_lanes(const QuietRecord* record, const std::int32_t* list, const std::int32_t* sent) noexcept {
    const auto one = [&](int i) noexcept { return _mm256_load_si256(reinterpret_cast<const __m256i*>(record + list[i])); };
    const auto two = [&](int i) noexcept { return _mm512_inserti64x4(_mm512_castsi256_si512(one(i)), one(i + 1), 1); };
    const __m512i heads = _mm512_setr_epi64(0, 4, 8, 12, 2, 6, 10, 14), middles = _mm512_setr_epi64(1, 5, 9, 13, 1, 5, 9, 13);
    const __m512i a = two(0), b = two(2), c = two(4), d = two(6);
    const __m512i ab = _mm512_permutex2var_epi64(a, heads, b), cd = _mm512_permutex2var_epi64(c, heads, d);
    const __m512i wide = _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sent)));
    return {_mm512_or_si512(wide, _mm512_slli_epi64(wide, 32)), _mm512_shuffle_i64x2(ab, cd, 0x44),
            _mm512_shuffle_i64x2(_mm512_permutex2var_epi64(a, middles, b), _mm512_permutex2var_epi64(c, middles, d), 0x44),
            _mm512_srai_epi32(_mm512_shuffle_i64x2(ab, cd, 0xEE), 16)};
}
#else
template <typename Q>
LDPC_ALWAYS_INLINE auto codes_at(const Q* row, const int* index) noexcept {
#if defined(LDPC_SIMD_ISA_AVX2)
    return _mm256_setr_epi32(row[index[0]], row[index[1]], row[index[2]], row[index[3]], row[index[4]], row[index[5]], row[index[6]], row[index[7]]);
#else
    return int32x4_t{row[index[0]], row[index[1]], row[index[2]], row[index[3]]};
#endif
}
LDPC_ALWAYS_INLINE void put_places(unsigned bits, int base, int* out) noexcept {
    for (; bits; bits &= bits - 1U) *out++ = base + std::countr_zero(bits);
}
LDPC_ALWAYS_INLINE void put_records(std::uint64_t bits, int base, const std::int16_t* code, std::int32_t* list, std::int32_t* sent) noexcept {
    for (; bits; list += 4, sent += 4)
        for (int i = 0; i < 4; ++i, bits &= bits - 1U) {
            const int at = std::countr_zero(bits | std::uint64_t{1} << 63);
            list[i] = base + at, sent[i] = code[at];
        }
}
#if defined(LDPC_SIMD_ISA_AVX2)
LDPC_ALWAYS_INLINE void pick_codes(const std::int16_t* from, const std::uint16_t* place, std::int16_t* to) noexcept {
    const auto load = [](const auto* p) noexcept { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
    for (int i = 0; i < 32; i += 16) {
        // the bytes of code k stand at 2 k and 2 k + 1; a byte outside a quarter of the screen gets its top bit
        const __m256i at = _mm256_add_epi16(_mm256_mullo_epi16(load(place + i), _mm256_set1_epi16(0x0202)), _mm256_set1_epi16(0x0100));
        __m256i x = _mm256_setzero_si256();
        for (int q = 0; q < 4; ++q) {
            const __m256i quarter = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from + 8 * q)));
            const __m256i inside = _mm256_adds_epu8(_mm256_sub_epi8(at, _mm256_set1_epi8(static_cast<char>(16 * q))), _mm256_set1_epi8(0x70));
            x = _mm256_or_si256(x, _mm256_shuffle_epi8(quarter, inside));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(to + i), x);
    }
}
LDPC_ALWAYS_INLINE QuietLane quiet_lanes(const QuietRecord* record, const std::int32_t* list, const std::int32_t* sent) noexcept {
    const auto one = [&](int i) noexcept { return _mm256_load_si256(reinterpret_cast<const __m256i*>(record + list[i])); };
    const __m256i a = one(0), b = one(1), c = one(2), d = one(3);
    const __m256i ab = _mm256_unpacklo_epi64(a, b), cd = _mm256_unpacklo_epi64(c, d);
    const __m256i wide = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sent)));
    return {_mm256_or_si256(wide, _mm256_slli_epi64(wide, 32)), _mm256_permute2x128_si256(ab, cd, 0x20),
            _mm256_permute2x128_si256(_mm256_unpackhi_epi64(a, b), _mm256_unpackhi_epi64(c, d), 0x20),
            _mm256_srai_epi32(_mm256_permute2x128_si256(ab, cd, 0x31), 16)};
}
#else
LDPC_ALWAYS_INLINE void pick_codes(const std::int16_t* from, const std::uint16_t* place, std::int16_t* to) noexcept {
    const auto* const bytes = reinterpret_cast<const std::uint8_t*>(from);
    const uint8x16x4_t screen = {{vld1q_u8(bytes), vld1q_u8(bytes + 16), vld1q_u8(bytes + 32), vld1q_u8(bytes + 48)}};
    for (int i = 0; i < 32; i += 8) {  // the bytes of code k stand at 2 k and 2 k + 1
        const uint16x8_t at = vmlaq_n_u16(vdupq_n_u16(0x0100), vld1q_u16(place + i), 0x0202);
        vst1q_s16(to + i, vreinterpretq_s16_u8(vqtbl4q_u8(screen, vreinterpretq_u8_u16(at))));
    }
}
LDPC_ALWAYS_INLINE QuietLane quiet_lanes(const QuietRecord* record, const std::int32_t* list, const std::int32_t* sent) noexcept {
    const auto half = [&](int i, int h) noexcept {
        return vreinterpretq_s64_s32(vld1q_s32(reinterpret_cast<const std::int32_t*>(record + list[i]) + 4 * h));
    };
    const int64x2_t a = half(0, 0), b = half(1, 0);
    return {vcombine_s32(vld1_dup_s32(sent), vld1_dup_s32(sent + 1)), vreinterpretq_s32_s64(vzip1q_s64(a, b)),
            vreinterpretq_s32_s64(vzip2q_s64(a, b)), vshrq_n_s32(vreinterpretq_s32_s64(vzip1q_s64(half(0, 1), half(1, 1))), 16)};
}
#endif
#endif

// The beliefs of the first `n` members `member` with their groups `group`, `own` of them of sector 0 and the others of
// sector 1, after both initial visits: the parents whose belief is negative go to args.parents.
template <typename Q, typename L>
void first_beliefs(FirstThresholdArgs<Q>& args, const int* member, const int* group, int own, int n) noexcept {
    using V = typename L::v;
    constexpr int kRoom = 128 + L::W;
    const auto& code = *args.code;
    int parent[kRoom];
    alignas(64) std::int32_t prior[kRoom], sent[2][kRoom], excl[2][kRoom];
    for (int s = 0; s < 2; ++s) {
        const Q *const priors = code.initial_prior[s].data(), *const evidence = args.evidence[s], *const theirs = args.evidence[1 - s];
        const int *const ptr = args.group_parent_ptr[s], *const their_ptr = args.group_parent_ptr[1 - s];
        const int *const other = code.initial_other[s].data(), *const order = code.initial_order[s].data();
        const std::int32_t *const own_excl = code.excl_phi[s].data(), *const their_excl = code.excl_phi[1 - s].data();
        const int none = args.columns[1 - s];  // the group of a parent that the other sector does not see
        for (int i = s ? own : 0; i < (s ? n : own); ++i) {
            const int k = member[i], a = group[i], b = other[k], j = order[k], x = own_excl[j], y = their_excl[j];
            parent[i] = j, prior[i] = priors[k], sent[0][i] = evidence[a], sent[1][i] = theirs[b];
            // a member alone in its group has the exclusion -1 here
            excl[0][i] = ptr[a + 1] - ptr[a] == 1 ? -1 : x, excl[1][i] = their_ptr[b < none ? b + 1 : b] - their_ptr[b] == 1 ? -1 : y;
        }
    }
    for (int i = n; i % L::W != 0; ++i) prior[i] = 1, sent[0][i] = sent[1][i] = excl[0][i] = excl[1][i] = 0;
    const V zero = L::zero(), one = L::bcast(1);
    for (int i = 0; i < n; i += L::W) {
        V belief = L::load(prior + i);
        for (int t = 0; t < 2; ++t) {
            const V e = L::load(sent[t] + i), k = L::abs(e), x = L::load(excl[t] + i);
            const V sum = L::add(CodeTables<L>::phi(k, code.table), L::vmax(x, zero));
            const auto plain = L::lt_p(L::vmin(x, L::sub(k, one, 1 << 20)), zero);  // alone, or silent evidence
            const V message = L::blend_p(plain, CodeTables<L>::inv(sum, code.table, code.table.packed), k);
            belief = L::add(belief, L::negate_where_p(L::lt_p(e, zero), message));
        }
        for (unsigned fires = L::lt(belief, zero); fires; fires &= fires - 1U)
            args.parents[args.count++] = parent[i + std::countr_zero(fires)];
    }
}

// The members of the screened groups whose two bounds outweigh the prior come first and their beliefs after them, so that
// hardly a branch depends on the values of a shot.
template <typename Q, typename L>
void first_threshold(FirstThresholdArgs<Q>& args) noexcept {
    using V = typename L::v;
    using Io = NarrowIo<Q, L, ::ldpc::bpsimd::VLanes<float>>;
    constexpr int kMembers = 128;
    const auto& code = *args.code;
    const std::int32_t* const bound = code.message_bound.data();
    const V zero = L::zero(), exact = L::bcast(code.exact_bound);
    int member[kMembers + L::W], group[kMembers + L::W], n = 0, own = 0;
    for (int s = 0; s < 2; ++s) {
        const Q *const priors = code.initial_prior[s].data(), *const evidence = args.evidence[s], *const theirs = args.evidence[1 - s];
        const int *const ptr = args.group_parent_ptr[s], *const other = code.initial_other[s].data();
        const int groups = threshold_groups(evidence, code.half_prior_limit[s].data(), args.columns[s], args.groups);
        args.listed += groups;
        for (int i = 0, checked = 0; i < groups; ++i) {
            const int a = args.groups[i], end = ptr[a + 1];
            if (args.stop && ptr[a] - checked >= args.stop_members) {
                if ((args.cut = args.stop(args.stop_context))) return;
                checked = ptr[a];
            }
            const V mine = L::bcast(bound[-evidence[a]]), twice = L::add(mine, mine), name = L::bcast(a);
            for (int k = ptr[a]; k < end; k += L::W) {
                const V prior = Io::load(priors + k);
                V up = L::vmax(L::sub(zero, codes_at(theirs, other + k), code.table.C), zero);
                if (L::lt(up, exact) != L::kAll) {
                    alignas(64) std::int32_t row[L::W];
                    L::store(row, up);
                    for (std::int32_t& x : row) x = bound[x];
                    up = L::load(row);
                }
                unsigned keep = L::lt(prior, L::vmin(twice, L::add(mine, up)));
                if (s == 1) keep &= ~static_cast<unsigned>(L::lt(prior, L::add(up, up)));  // sector 0 takes these
                if (end - k < L::W) keep &= (1U << (end - k)) - 1U;
                put_places(keep, k, member + n);
                L::store(group + n, name);
                n += std::popcount(keep);
                if (n <= kMembers - L::W) continue;
                first_beliefs<Q, L>(args, member, group, s ? own : n, n);
                n = own = 0;
            }
        }
        if (s == 0) own = n;
    }
    first_beliefs<Q, L>(args, member, group, own, n);
}

// What the `n` records `list` change, whose evidence is `sent`.
template <typename L>
void quiet_block(QuietArgs& args, std::int32_t* list, std::int32_t* sent, int n) noexcept {
    using V = typename L::v;
    using Codes = CodeTables<L>;
    const auto& table = *args.table;
    const QuietRecord* const record = args.tables->record.data();
    const std::int32_t* const term = args.tables->term.data() + table.C;
    alignas(64) std::int32_t change[2 * QuietArgs::kBlock], cavity[2 * QuietArgs::kBlock];
    for (; 2 * n % L::W != 0; ++n) list[n] = args.tables->records, sent[n] = 0;  // the empty record
    for (int i = 0; i < n; ++i) sent[i] = term[sent[i]];
    const V zero = L::zero(), cap = L::bcast(table.C);
    V least = cap;
    for (int i = 0; i < n; i += L::W / 2) {
        const auto x = quiet_lanes(record, list + i, sent + i);
        const V size = Codes::inv(L::add(L::abs(x.sent), x.excl), table, false);
        const V m = L::vmin(L::add(x.prior, L::negate_where_p(L::lt_p(x.sent, zero), size)), cap);
        L::store(change + 2 * i, x.quiet);
        L::store(cavity + 2 * i, m);
        least = L::vmin(least, m);
    }
    // A loop for each of the two dependent table reads: more of them are under way at a time.
    for (int i = 0; i < 2 * n; i += L::W)
        L::store(change + i, L::add(L::load(change + i), Codes::phi(L::abs(L::load(cavity + i)), table)));
    auto* const total = reinterpret_cast<std::uint32_t*>(args.change);  // the places without a reader wrap round
    const auto each_reader = [&](const auto& reader) noexcept {
        for (int i = 0; i < n; ++i) {
            const int r = list[i];
            const auto first = static_cast<std::uint32_t>(change[2 * i]), second = static_cast<std::uint32_t>(change[2 * i + 1]);
            total[reader(r, 0)] += first, total[reader(r, 1)] += first, total[reader(r, 2)] += first, total[reader(r, 3)] += first;
            total[reader(r, 4)] += second, total[reader(r, 5)] += second;
        }
        if (!L::nonpos(least)) return;
        for (int i = 0; i < 2 * n; ++i)
            if (cavity[i] <= 0)
                for (int k = i % 2 * 4; k < 4 + i % 2 * 2; ++k)
                    quiet_mark(args, reader(list[i / 2], k), cavity[i] < 0, cavity[i] < 0 ? 0U : 2U);
    };
    const auto* const top = args.tables->reader_top.data();
    if (args.tables->reader_top.empty()) each_reader([&](int r, int k) noexcept { return record[r].reader(k); });
    else each_reader([&](int r, int k) noexcept { return record[r].reader(k) | top[r][static_cast<std::size_t>(k)] << 16; });
}

// The records whose evidence is out of their interval go to blocks.
template <typename L>
void quiet_terms(QuietArgs& args) noexcept {
    const auto& tables = *args.tables;
    constexpr int kScreen = sector_detail::QuietExchange::kScreen;
    alignas(64) std::int32_t list[QuietArgs::kBlock + 64 + 16], sent[QuietArgs::kBlock + 64 + 16];
    alignas(64) std::int16_t code[64];
    int n = 0;
    for (int from = args.first; from < args.last; from += 64) {
        for (int i = 0; i < 64; i += kScreen)
            pick_codes(args.evidence + tables.base[static_cast<std::size_t>((from + i) / kScreen)], tables.place.data() + from + i, code + i);
        const std::uint64_t out = below_word(code, tables.low.data() + from, 64) | below_word(tables.high.data() + from, code, 64);
        put_records(out, from, code, list + n, sent + n);
        for (n += std::popcount(out); n >= args.block; n -= args.block) {
            quiet_block<L>(args, list, sent, args.block);
            if (args.stop && (args.cut = args.stop(args.stop_context))) return;
            std::copy(list + args.block, list + n, list), std::copy(sent + args.block, sent + n, sent);
        }
    }
    quiet_block<L>(args, list, sent, n);
}

template <typename L>
void quiet_priors(QuietArgs& args) noexcept {
    using V = typename L::v;
    using Io = NarrowIo<std::int16_t, L, ::ldpc::bpsimd::VLanes<float>>;
    const V zero = L::zero(), top = L::bcast(args.top);
    int a = args.first;
    for (; a < args.last; a += L::W) {
        V sum = L::add(L::load(args.tables->sum.data() + a), L::load(args.change + a));
        L::store(args.change + a, zero);
        if (args.more) {
            sum = L::add(sum, L::load(args.more + a));
            L::store(args.more + a, zero);
        }
        const V prior = CodeTables<L>::inv(sum, *args.table, false);
        Io::store(args.alpha + a, prior);
        Io::store(args.limit + a, L::sub(zero, L::vmin(prior, top), args.top));
    }
    for (int k = args.last; k < a; ++k) args.alpha[k] = 0;  // the auxiliary columns of a rewritten graph lie there
}

// The entries of a single-shot table that read the first cycle.
template <typename Q>
void set_first_cycle(Kernels<Q>& table) noexcept {
    using L = ::ldpc::bpsimd::VLanes<std::int32_t>;
    table.code_threshold_groups = &threshold_groups<Q>;
    table.first_threshold = &first_threshold<Q, L>;
    if constexpr (std::is_same_v<Q, std::int16_t>) {
        table.quiet_terms = &quiet_terms<L>;
        table.quiet_priors = &quiet_priors<L>;
    }
}
