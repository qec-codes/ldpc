// simd/sector_quantized_lanes_avx2.hpp
//
// The AVX2 loads, stores, conversions and table reads of the sector decoder's integer lanes. sector_quantized_lanes.hpp
// includes this file and holds the scalar definition that each member must match.

#ifndef LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_AVX2_HPP
#define LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_AVX2_HPP
#include "sector_quantized_lanes.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace ldpc::sector_simd {
#if defined(LDPC_SIMD_ISA_AVX2)
namespace quantized_detail {
// Internal linkage: every ISA header names these helpers with the same
// parameters (only the vector return type differs, and a return type is not
// mangled), so external inline copies would be one COMDAT group across the
// ISA objects and an out-of-line call could reach another ISA's body.
namespace {
// nearest-even of x * scale saturated to +-cap; NaN -> -cap because maxps
// returns its second operand when either operand is NaN; a nonzero x that
// rounds to 0 takes +-1 by its sign (Quantization::quantize)
inline __m256i quantize_ps(const float* p, float scale, std::int32_t cap) {
    const __m256 c = _mm256_set1_ps(static_cast<float>(cap));
    const __m256 nc = _mm256_set1_ps(-static_cast<float>(cap));
    __m256 y = _mm256_mul_ps(_mm256_loadu_ps(p), _mm256_set1_ps(scale));
    y = _mm256_min_ps(_mm256_max_ps(y, nc), c);
    const __m256i code = _mm256_cvtps_epi32(y);
    const __m256i sign = _mm256_or_si256(_mm256_srai_epi32(_mm256_castps_si256(y), 31), _mm256_set1_epi32(1));
    const __m256i lost = _mm256_and_si256(_mm256_cmpeq_epi32(code, _mm256_setzero_si256()),
        _mm256_castps_si256(_mm256_cmp_ps(y, _mm256_setzero_ps(), _CMP_NEQ_OQ)));
    return _mm256_blendv_epi8(code, sign, lost);
}
inline __m256 dequantize_ps(__m256i x, float scale) {
    return _mm256_mul_ps(_mm256_cvtepi32_ps(x), _mm256_set1_ps(scale));
}
// eight int32 lanes -> eight int16 in order: the upper half is extracted
// (vextracti128) and the halves packed with one 128-bit vpackssdw, which
// costs one lane-crossing shuffle where the 256-bit pack needs a vpermq too
inline __m128i pack_epi16(__m256i x) {
    return _mm_packs_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
}
}  // namespace
}  // namespace quantized_detail

template <typename FloatLanes>
struct NarrowIo<std::int16_t, bpsimd::V256<std::int32_t>, FloatLanes> {
    using v = __m256i;
    static v load(const std::int16_t* p) {
        return _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    }
    static void store(std::int16_t* p, v x) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), quantized_detail::pack_epi16(x));
    }
    static v quantize(const float* p, const sector_detail::Quantization<std::int16_t>& q) {
        return quantized_detail::quantize_ps(p, static_cast<float>(1U << q.frac_bits), q.storage_cap);
    }
    static __m256 dequantize(v x, float scale) { return quantized_detail::dequantize_ps(x, scale); }

    // ---- whole kernels in 16-bit lanes (the int16 tile's eight shots are one xmm of codes) ----
    // The bodies of sector_kernels.inc call these where the vocabulary has them; each states why its 16-bit
    // arithmetic gives the int32 body's bytes.
    //
    // belief_hard: the lane bits of lambda + n_x + n_z < 0, two parents a register. The two saturating adds keep
    // the exact sum's sign: a first sum saturated at +32767 exceeds every |n_z|, one saturated at -32768 lies
    // below every -n_z, and a saturation of the second add keeps the sign of what it saturates.
    LDPC_ALWAYS_INLINE
    static void belief_negative(const std::int16_t* lambda, const std::int16_t* n_x, const std::int16_t* n_z,
                                int parents, std::uint16_t* out) {
        int j = 0;
        for (; j + 1 < parents; j += 2) {
            const std::size_t o = static_cast<std::size_t>(j) * 8U;
            const __m256i l = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(lambda[j])),
                                                      _mm_set1_epi16(lambda[j + 1]), 1);
            const __m256i b = _mm256_adds_epi16(
                _mm256_adds_epi16(l, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(n_x + o))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(n_z + o)));
            const __m256i negative = _mm256_srai_epi16(b, 15);
            const auto bits = static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_packs_epi16(negative, negative)));
            out[j] = static_cast<std::uint16_t>(bits & 0xFFU);
            out[j + 1] = static_cast<std::uint16_t>((bits >> 16) & 0xFFU);
        }
        if (j < parents) {
            const std::size_t o = static_cast<std::size_t>(j) * 8U;
            const __m128i b = _mm_adds_epi16(
                _mm_adds_epi16(_mm_set1_epi16(lambda[j]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(n_x + o))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(n_z + o)));
            const __m128i negative = _mm_srai_epi16(b, 15);
            out[j] = static_cast<std::uint16_t>(_mm_movemask_epi8(_mm_packs_epi16(negative, negative)) & 0xFF);
        }
    }
    // code_threshold_initial's lane bounds: out[g][l] = bound[max(-E, 0)], the negative lanes gathered and every
    // other lane bound[0] (no read).
    static void threshold_bounds(const std::int16_t* evidence, int groups, const std::int32_t* bound, std::int32_t* out) {
        const __m256i zero_bound = _mm256_set1_epi32(bound[0]);
        for (int g = 0; g < groups; ++g) {
            const std::size_t o = static_cast<std::size_t>(g) * 8U;
            const __m256i e = load(evidence + o);
            const __m256i negative = _mm256_srai_epi32(e, 31);
            const __m256i value = _mm256_mask_i32gather_epi32(zero_bound, bound, _mm256_and_si256(_mm256_sub_epi32(_mm256_setzero_si256(), e), negative), negative, 4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + o), value);
        }
    }
};

template <typename FloatLanes>
struct NarrowIo<std::int8_t, bpsimd::V256<std::int32_t>, FloatLanes> {
    using v = __m256i;
    static v load(const std::int8_t* p) {
        return _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    }
    static void store(std::int8_t* p, v x) {
        const __m128i words = quantized_detail::pack_epi16(x);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p), _mm_packs_epi16(words, words));
    }
    static v quantize(const float* p, const sector_detail::Quantization<std::int8_t>& q) {
        return quantized_detail::quantize_ps(p, static_cast<float>(1U << q.frac_bits), q.storage_cap);
    }
    static __m256 dequantize(v x, float scale) { return quantized_detail::dequantize_ps(x, scale); }
};

// floor(log2 x) of each positive lane (AVX2 has no vector leading-zero count).
inline __m256i floor_log2(__m256i x) {
    // The biased exponent of the lane as a float. `x & ~(x >> 1)` keeps x's leading one and no two adjacent ones,
    // so the conversion's rounding to 24 bits cannot carry into the next power of two: the exponent is that of
    // the leading one for every positive lane. (A zero lane gives -127; the callers read the bucket of such a
    // lane from s itself.)
    const __m256i y = _mm256_andnot_si256(_mm256_srli_epi32(x, 1), x);
    return _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(y)), 23), _mm256_set1_epi32(127));
}

// The i8 interface's Inv in eight lanes. The bucket is s itself below 8;
// otherwise, of x = min(s, 2^24), 8 (e - 2) plus the three bits below the
// leading one (e = floor(log2 x)), the scalar bucket(): with d = e - 3 that is
// (x >> d) + 8 d, since x >> d is 8 plus those bits. Every sum of a packed
// table lies below 2^24; a larger sum reads the bucket of 2^24, which holds
// code 0 with no step, as does every bucket above it (phi(s 2^-F) 2^f < 1/2
// there for f <= 3), and the step compare reads s itself. The bucket's base
// and step are gathered, as one step << 8 | base word when the table is packed
// (the step a logical shift, the word may exceed 2^31) and from inv_base and
// inv_step otherwise, and the step compared once. Phi keeps the scalar
// definition.
template <>
inline __m256i CodeTables<bpsimd::V256<std::int32_t>>::inv(__m256i s, const sector_detail::SectorPhiTable& t, bool packed) {
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i x = _mm256_min_epi32(s, _mm256_set1_epi32(1 << 24));
    const __m256i d = _mm256_sub_epi32(floor_log2(x), _mm256_set1_epi32(3));
    const __m256i b = _mm256_blendv_epi8(_mm256_add_epi32(_mm256_srlv_epi32(x, d), _mm256_slli_epi32(d, 3)), s,
                                         _mm256_cmpgt_epi32(_mm256_set1_epi32(8), s));
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
    __m256i word, step;
    if (packed) {
        word = _mm256_i32gather_epi32(reinterpret_cast<const int*>(t.inv_packed), b, 4);
        step = _mm256_srli_epi32(word, 8);
    } else {
        word = _mm256_i32gather_epi32(reinterpret_cast<const int*>(t.inv_base), b, 1);
        step = _mm256_i32gather_epi32(t.inv_step, b, 4);
    }
#pragma GCC diagnostic pop
    const __m256i base = _mm256_and_si256(word, _mm256_set1_epi32(0xFF));
    return _mm256_sub_epi32(_mm256_sub_epi32(base, one), _mm256_cmpgt_epi32(step, s));
}

// The int16 interface in eight lanes. Each table uses one gather.
// The inverse word holds the base times the bucket width plus the last
// sum at that base (SectorPhiTable16::inv_word).
template <>
inline __m256i CodeTables<bpsimd::V256<std::int32_t>>::phi(__m256i k, const sector_detail::SectorPhiTable16& t) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
    return _mm256_i32gather_epi32(reinterpret_cast<const int*>(t.phi.data()), k, 4);
#pragma GCC diagnostic pop
}
template <>
inline __m256i CodeTables<bpsimd::V256<std::int32_t>>::inv(__m256i s, const sector_detail::SectorPhiTable16& t, bool) {
    const int B = t.B;
    // d is the log of the bucket width. Below 2^B the index is s.
    const __m256i d = _mm256_max_epi32(_mm256_sub_epi32(floor_log2(s), _mm256_set1_epi32(B)), _mm256_setzero_si256());
    const __m256i b = _mm256_add_epi32(_mm256_srlv_epi32(s, d), _mm256_sll_epi32(d, _mm_cvtsi32_si128(B)));
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
    const __m256i word = _mm256_i32gather_epi32(reinterpret_cast<const int*>(t.inv_word.data()), b, 4);
#pragma GCC diagnostic pop
    return _mm256_srlv_epi32(_mm256_sub_epi32(word, s), d);
}

// The int16 interface's group bodies in 16-bit lanes (a tile's eight shots are one xmm of codes; the table reads
// stay in the int32 lanes).
struct PairLanesI16;
template <>
struct NarrowCodeBodies<std::int16_t, bpsimd::V256<std::int32_t>> {
    using Codes = CodeTables<bpsimd::V256<std::int32_t>>;
    // The 16-bit pair lanes for the bodies that only read a tile (the syndrome check): no admission is needed.
    using ReadPair = PairLanesI16;
    // code_aggregate's group: the cavities clip(lambda + other) of the members ind[k0..k1), their Phi and the
    // group's least cavity stored, and the group's alpha returned. The saturating 16-bit add clipped to +-cap
    // is the int32 sum's clip (cap <= 32767); the parity of the strict signs is the sign of the cavities' XOR,
    // and a zero cavity is a zero unsigned minimum of the magnitudes.
    template <typename Table>
    LDPC_ALWAYS_INLINE
    static __m256i aggregate(const int* ind, int k0, int k1, const std::int16_t* lambda, const std::int16_t* other,
                             std::int16_t cap, const Table& t, bool packed, std::int16_t* cavity,
                             std::int32_t* cavity_phi, std::int32_t* group_min) {
        const __m128i hi = _mm_set1_epi16(cap), lo = _mm_set1_epi16(static_cast<std::int16_t>(-cap));
        if (k1 - k0 == 1) {
            // A singleton's alpha is its cavity; code_extrinsic publishes a singleton's evidence and never reads
            // its Phi, so neither the table read nor the Phi store runs.
            const std::size_t o = static_cast<std::size_t>(ind[k0]) * 8U;
            __m128i one = _mm_adds_epi16(_mm_set1_epi16(lambda[ind[k0]]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(other + o)));
            one = _mm_min_epi16(_mm_max_epi16(one, lo), hi);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(cavity + o), one);
            const __m256i wide = _mm256_cvtepi16_epi32(one);
            if (group_min) _mm256_storeu_si256(reinterpret_cast<__m256i*>(group_min), wide);
            return wide;
        }
        __m256i sum = _mm256_setzero_si256();
        __m128i least = _mm_set1_epi16(32767), sign = _mm_setzero_si128();
        __m128i least_magnitude = _mm_set1_epi16(-1);
        for (int k = k0; k < k1; ++k) {
            const int j = ind[k];
            const std::size_t o = static_cast<std::size_t>(j) * 8U;
            __m128i m = _mm_adds_epi16(_mm_set1_epi16(lambda[j]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(other + o)));
            m = _mm_min_epi16(_mm_max_epi16(m, lo), hi);
            const __m128i magnitude = _mm_abs_epi16(m);
            const __m256i p = Codes::phi(_mm256_cvtepu16_epi32(magnitude), t);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(cavity + o), m);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cavity_phi + o), p);
            sum = _mm256_add_epi32(sum, p);
            least = _mm_min_epi16(least, m);
            sign = _mm_xor_si128(sign, m);
            least_magnitude = _mm_min_epu16(least_magnitude, magnitude);
        }
        if (group_min && k1 > k0)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(group_min), _mm256_cvtepi16_epi32(least));
        const __m256i negative = _mm256_srai_epi32(_mm256_cvtepi16_epi32(sign), 31);
        const __m256i zero = _mm256_cvtepi16_epi32(_mm_cmpeq_epi16(least_magnitude, _mm_setzero_si128()));
        const __m256i inverse = Codes::inv(sum, t, packed);
        return _mm256_andnot_si256(zero, _mm256_sub_epi32(_mm256_xor_si256(inverse, negative), negative));
    }
    // code_extrinsic_initial's group over the interface's runs of equal exclusions (BasicCodeInterface::
    // initial_run_ptr): a run's inverse Inv(Phi[|E|] + exclusion) per lane (the prepared Inv(exclusion) in every
    // lane where every lane's Phi is zero), packed to codes and given the evidence's sign, zero in a silent lane,
    // which is one psignw; that row and its negative are kept, and each member copies the row the interface named
    // (row 0 the zero row). The bytes are the member loop's: the same inverse per exclusion, the same three rows.
    static constexpr int kInitialRuns = 31;
    template <typename Table>
    LDPC_ALWAYS_INLINE
    static void initial_runs(const std::int16_t* evidence, const int* members, const std::int32_t* row_of, int count,
                             const std::int32_t* run_phi, const std::int32_t* run_inv, int runs, const Table& t,
                             bool packed, std::int16_t* out) {
        const __m128i ev = _mm_loadu_si128(reinterpret_cast<const __m128i*>(evidence));
        const __m256i ephi = Codes::phi(_mm256_cvtepu16_epi32(_mm_abs_epi16(ev)), t);
        alignas(16) __m128i rows[1 + 2 * kInitialRuns];
        rows[0] = _mm_setzero_si128();
        if (_mm256_testz_si256(ephi, ephi)) {
            for (int r = 0; r < runs; ++r) {
                const __m128i row = _mm_sign_epi16(_mm_set1_epi16(static_cast<std::int16_t>(run_inv[r])), ev);
                rows[1 + 2 * r] = row;
                rows[2 + 2 * r] = _mm_sub_epi16(_mm_setzero_si128(), row);
            }
        } else if (const __m128i magnitude = _mm_abs_epi16(ev),
                   most = _mm_set1_epi16(static_cast<std::int16_t>(~_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(magnitude, _mm_set1_epi16(-1)))))),
                   same = _mm_or_si128(_mm_cmpeq_epi16(magnitude, most), _mm_cmpeq_epi16(magnitude, _mm_setzero_si128()));
                   _mm_movemask_epi8(same) == 0xFFFF) {
            // Every lane with evidence holds one magnitude (a silent lane's row is zero whatever its inverse, the
            // psignw's): one scalar Inv a run, the table entry each such lane reads.
            const std::int32_t e = static_cast<std::int32_t>(t.phi[static_cast<std::uint16_t>(_mm_cvtsi128_si32(most))]);
            for (int r = 0; r < runs; ++r) {
                const __m128i row = _mm_sign_epi16(_mm_set1_epi16(static_cast<std::int16_t>(t.inv(e + run_phi[r]))), ev);
                rows[1 + 2 * r] = row;
                rows[2 + 2 * r] = _mm_sub_epi16(_mm_setzero_si128(), row);
            }
        } else {
            for (int r = 0; r < runs; ++r) {
                const __m256i inverse = Codes::inv(_mm256_add_epi32(ephi, _mm256_set1_epi32(run_phi[r])), t, packed);
                const __m128i row = _mm_sign_epi16(quantized_detail::pack_epi16(inverse), ev);
                rows[1 + 2 * r] = row;
                rows[2 + 2 * r] = _mm_sub_epi16(_mm_setzero_si128(), row);
            }
        }
        for (int k = 0; k < count; ++k)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(members[k]) * 8U),
                             rows[row_of[k]]);
    }
    // code_threshold_initial whole (ThresholdArgs<int16>, taken as a template so this header needs no kernel
    // declaration), the same marks in the same order:
    //   * a group's lane bounds bound[max(-E, 0)] are kept as codes (each is at most the cap code), sixteen bytes
    //     a group at the head of the sector's scratch, then one zero row; every group's row is first bound[0], and
    //     only the groups with a negative lane, listed behind the rows without a branch, are gathered;
    //   * a listed group's members are tested in 16-bit lanes: lambda < limit + theirs is theirs > lambda - limit
    //     with a saturating difference (limit and theirs are non-negative, so a difference below the type's
    //     minimum saturates to it and stays below every `theirs`), a parent with no group in the other sector
    //     reading that sector's zero row by an index minimum (-1 is the largest unsigned index); the members'
    //     outcomes are folded into a word, so only a hit takes a branch.
    // False, nothing done: a sector of fewer than two groups, whose scratch ([columns][8] int32) does not hold the
    // rows, the zero row and the list.
    template <typename Args>
    LDPC_ALWAYS_INLINE
    static bool threshold_initial(Args& a) {
        if (a.columns[0] < 2 || a.columns[1] < 2) return false;
        const __m128i zero_bound = _mm_set1_epi16(static_cast<std::int16_t>(a.bound[0]));
        const __m256i zero_bound32 = _mm256_set1_epi32(a.bound[0]);
        int* negatives[2];
        int negative_count[2];
        for (int s = 0; s < 2; ++s) {
            const int columns = a.columns[s];
            const std::int16_t* evidence = a.evidence[s];
            __m128i* rows = reinterpret_cast<__m128i*>(a.scratch[s]);
            int* list = a.scratch[s] + (static_cast<std::size_t>(columns) + 1U) * 4U;
            _mm_storeu_si128(rows + columns, _mm_setzero_si128());
            int count = 0;
            for (int g = 0; g < columns; ++g) {
                const __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i*>(evidence + static_cast<std::size_t>(g) * 8U));
                _mm_storeu_si128(rows + g, zero_bound);
                list[count] = g;
                count += (_mm_movemask_epi8(e) & 0xAAAA) != 0;  // a word's sign is its high byte's
            }
            for (int i = 0; i < count; ++i) {
                const int g = list[i];
                const __m256i e = _mm256_cvtepi16_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(evidence + static_cast<std::size_t>(g) * 8U)));
                const __m256i negative = _mm256_srai_epi32(e, 31);
                const __m256i value = _mm256_mask_i32gather_epi32(
                    zero_bound32, a.bound, _mm256_and_si256(_mm256_sub_epi32(_mm256_setzero_si256(), e), negative), negative, 4);
                _mm_storeu_si128(rows + g, quantized_detail::pack_epi16(value));
            }
            negatives[s] = list;
            negative_count[s] = count;
        }
        const auto mark = [&](int s, int g) {
            if (a.marked[s][g]) return;
            a.marked[s][g] = 1U;
            a.list[s][a.count[s]++] = g;
        };
        for (int s = 0; s < 2; ++s) {
            const int* ptr = a.group_parent_ptr[s];
            const int* ind = a.group_parent_ind[s];
            const int* other = a.other_group[s];
            const std::int16_t* evidence = a.evidence[s];
            const __m128i* mine = reinterpret_cast<const __m128i*>(a.scratch[s]);
            const __m128i* theirs = reinterpret_cast<const __m128i*>(a.scratch[1 - s]);
            const unsigned none = static_cast<unsigned>(a.columns[1 - s]);  // the other sector's zero row
            const std::int16_t* lambda = a.lambda;
            for (int i = 0; i < negative_count[s]; ++i) {
                const int g = negatives[s][i];
                const __m128i negative = _mm_srai_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(evidence + static_cast<std::size_t>(g) * 8U)), 15);
                const __m128i limit = _mm_loadu_si128(mine + g);
                for (int k = ptr[g], end = ptr[g + 1]; k < end;) {
                    const int chunk = end - k < 64 ? end - k : 64;
                    std::uint64_t hits = 0;
                    for (int m = 0; m < chunk; ++m) {
                        const int j = ind[k + m];
                        const unsigned row = std::min(static_cast<unsigned>(other[j]), none);
                        const __m128i d = _mm_subs_epi16(_mm_set1_epi16(lambda[j]), limit);
                        const __m128i hit = _mm_and_si128(_mm_cmpgt_epi16(_mm_loadu_si128(theirs + row), d), negative);
                        hits |= static_cast<std::uint64_t>(_mm_movemask_epi8(hit) != 0) << m;
                    }
                    for (; hits; hits &= hits - 1U) {
                        const int b = other[ind[k + std::countr_zero(hits)]];
                        mark(s, g);
                        if (b >= 0) mark(1 - s, b);
                    }
                    k += chunk;
                }
            }
        }
        return true;
    }
    // export_codes from the posterior: clip(posterior - prior, cap), the prior per lane or one code a column. The
    // saturating 16-bit difference clipped to +-cap is the int32 difference's clip.
    LDPC_ALWAYS_INLINE
    static void evidence(const std::int16_t* posterior, const std::int16_t* prior, bool prior_lanes, int columns,
                         std::int16_t cap, std::int16_t* out) {
        const __m128i hi = _mm_set1_epi16(cap), lo = _mm_set1_epi16(static_cast<std::int16_t>(-cap));
        for (int c = 0; c < columns; ++c) {
            const std::size_t o = static_cast<std::size_t>(c) * 8U;
            const __m128i p = prior_lanes ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(prior + o)) : _mm_set1_epi16(prior[c]);
            const __m128i e = _mm_subs_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(posterior + o)), p);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + o), _mm_min_epi16(_mm_max_epi16(e, lo), hi));
        }
    }
    // export_hard: one 0/1 byte per lane, posterior <= 0, two columns a register.
    static void hard(const std::int16_t* posterior, int columns, std::uint8_t* out) {
        const __m128i one = _mm_set1_epi16(1), bit = _mm_set1_epi8(1);
        int c = 0;
        for (; c + 1 < columns; c += 2) {
            const std::size_t o = static_cast<std::size_t>(c) * 8U;
            const __m128i a = _mm_cmpgt_epi16(one, _mm_loadu_si128(reinterpret_cast<const __m128i*>(posterior + o)));
            const __m128i b = _mm_cmpgt_epi16(one, _mm_loadu_si128(reinterpret_cast<const __m128i*>(posterior + o + 8U)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + o), _mm_and_si128(_mm_packs_epi16(a, b), bit));
        }
        if (c < columns) {
            const std::size_t o = static_cast<std::size_t>(c) * 8U;
            const __m128i a = _mm_cmpgt_epi16(one, _mm_loadu_si128(reinterpret_cast<const __m128i*>(posterior + o)));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + o), _mm_and_si128(_mm_packs_epi16(a, a), bit));
        }
    }
};

// The vocabulary of the int16 tile's pair iteration (sector_kernels.inc, horizontal_iteration_pairs): sixteen int16 lanes
// in a ymm, the 8-lane tile's shots for edge e in the low half and for edge e + 1 in the high half; predicates are
// compare vectors. Exact under the admission the decoder takes before it binds that body (every stored code
// within +-32767, every stored message within C_max with 2 C_max <= 32767): the saturating subtract and add, with
// -32768 repaired to -32767, are the int32 lanes' clamps to +-32767, and new - old fits the lane.
struct PairLanesI16 {
    using v = __m256i;
    static v load(const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    static v pair(const std::int16_t* lo, const std::int16_t* hi) {
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lo))),
                                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi)), 1);
    }
    // the low half from p, every high lane `high`
    static v low(const std::int16_t* p, std::int16_t high) {
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
                                       _mm_set1_epi16(high), 1);
    }
    static v twice(const std::int16_t* p) {
        return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    }
    static void store(std::int16_t* p, v x) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), x); }
    static void store_low(std::int16_t* p, v x) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_castsi256_si128(x));
    }
    static void store_pair(std::int16_t* lo, std::int16_t* hi, v x) {
        store_low(lo, x);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(hi), _mm256_extracti128_si256(x, 1));
    }
    static v bcast(std::int16_t x) { return _mm256_set1_epi16(x); }
    static v zero() { return _mm256_setzero_si256(); }
    static v sub(v a, v b) { return _mm256_max_epi16(_mm256_subs_epi16(a, b), bcast(-32767)); }
    // The saturated difference before its repair: -32768 where `sub` gives -32767, the same value otherwise. Its
    // sign and zero are those of `sub`; its magnitude reads 32768 as an unsigned word where sub's is 32767, which
    // the unsigned minima below, seeded at 32767, treat as 32767.
    static v sub_raw(v a, v b) { return _mm256_subs_epi16(a, b); }
    static v vminu(v a, v b) { return _mm256_min_epu16(a, b); }
    static v vmaxu(v a, v b) { return _mm256_max_epu16(a, b); }
    static v pand(v a, v b) { return _mm256_and_si256(a, b); }
    // a where b is positive, -a where b is negative (zero where b is zero)
    static v sign(v a, v b) { return _mm256_sign_epi16(a, b); }
    static bool any_zero(v a) {
        const __m256i zero = _mm256_cmpeq_epi16(a, _mm256_setzero_si256());
        return _mm256_testz_si256(zero, zero) == 0;
    }
    static v adddelta(v a, v g, v o) {
        return _mm256_max_epi16(_mm256_adds_epi16(a, _mm256_sub_epi16(g, o)), bcast(-32767));
    }
    static v abs(v a) { return _mm256_abs_epi16(a); }
    static v vmin(v a, v b) { return _mm256_min_epi16(a, b); }
    static v vmax(v a, v b) { return _mm256_max_epi16(a, b); }
    static v scale(v a, std::int16_t q15) { return _mm256_mulhrs_epi16(a, bcast(q15)); }
    static v nonpos(v a) { return _mm256_cmpgt_epi16(bcast(1), a); }
    static v eq(v a, v b) { return _mm256_cmpeq_epi16(a, b); }
    static v pxor(v a, v b) { return _mm256_xor_si256(a, b); }
    static v blend(v p, v a, v b) { return _mm256_blendv_epi8(a, b, p); }
    static v negate(v p, v a) { return _mm256_sign_epi16(a, _mm256_or_si256(p, bcast(1))); }
    // a lane mask (bit l = shot l) in both halves; in the low half only
    static v lanes(std::uint32_t bits) {
        const __m256i b = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);
        return _mm256_cmpeq_epi16(_mm256_and_si256(bcast(static_cast<std::int16_t>(bits)), b), b);
    }
    static v low_only(v x) { return _mm256_zextsi128_si256(_mm256_castsi256_si128(x)); }
    // the halves' two minima merged by value: min1 = min(a1, b1) low, min2 = min(max(a1, b1), a2, b2) high
    static v minima(v min1, v min2) {
        const __m128i a1 = _mm256_castsi256_si128(min1), b1 = _mm256_extracti128_si256(min1, 1);
        const __m128i m2 = _mm_min_epi16(_mm_max_epi16(a1, b1),
                                         _mm_min_epi16(_mm256_castsi256_si128(min2), _mm256_extracti128_si256(min2, 1)));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_min_epi16(a1, b1)), m2, 1);
    }
    static v low_both(v x) { return _mm256_permute2x128_si256(x, x, 0x00); }
    static v high_both(v x) { return _mm256_permute2x128_si256(x, x, 0x11); }
    // the halves' parities merged, in both halves
    static v parity(v p) { return low_both(_mm256_xor_si256(p, high_both(p))); }
    // the halves' parities merged, as lane bits (bit l = shot l)
    static std::uint32_t parity_bits(v p) {
        const __m128i x = _mm_xor_si128(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        return static_cast<std::uint32_t>(_mm_movemask_epi8(_mm_packs_epi16(x, x))) & 0xFFU;
    }
};
#endif  // LDPC_SIMD_ISA_AVX2
}  // namespace ldpc::sector_simd

#endif  // LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_AVX2_HPP
