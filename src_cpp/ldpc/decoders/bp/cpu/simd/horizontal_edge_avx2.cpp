// horizontal_edge_avx2.cpp
//
// The AVX2 lanes of horizontal_edge.hpp: eight float32, four float64 or sixteen
// int16 edges of a check row at once. The row itself is in
// horizontal_edge_rows.inc. A host with AVX-512 runs them too.
//
// This unit is compiled without contraction, so that no `a + (b - c)` is fused.

#include "horizontal_edge_internal.hpp"

#include "../../shared/bp_numerics.hpp"
#include "bp_simd_engine.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace ldpc {
namespace bp_simd {
namespace detail {
namespace {

// std::min(left, right) is `(right < left) ? right : left`, and MINPS returns
// its second operand on an equal or unordered comparison, so the operands
// change places here and in the lanes below. std::max likewise.
struct F32Lanes {
    using Value = float;
    using Vector = __m256;
    using Mask = __m256;
    static constexpr int kWidth = 8;

    explicit F32Lanes(const EdgeRound<float>&) noexcept {}
    static constexpr float greatest() noexcept { return std::numeric_limits<float>::max(); }

    static Vector set(float value) noexcept { return _mm256_set1_ps(value); }
    static Vector load(const float* from) noexcept { return _mm256_loadu_ps(from); }
    static void store(float* to, Vector value) noexcept { _mm256_storeu_ps(to, value); }
    static Vector subtract(Vector left, Vector right) noexcept { return _mm256_sub_ps(left, right); }
    static Vector add(Vector left, Vector right) noexcept { return _mm256_add_ps(left, right); }
    static Vector replace(Vector before, Vector old, Vector, Vector message) noexcept {
        return add(before, subtract(message, old));
    }
    static Vector magnitude(Vector value) noexcept { return _mm256_andnot_ps(_mm256_set1_ps(-0.0F), value); }

    static Mask none() noexcept { return _mm256_setzero_ps(); }
    static Mask all(bool value) noexcept { return _mm256_castsi256_ps(_mm256_set1_epi32(value ? -1 : 0)); }
    static Mask first_lanes(int count) noexcept {
        return _mm256_castsi256_ps(
            _mm256_cmpgt_epi32(_mm256_set1_epi32(count), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
    }
    template <bool kFlooding>
    static Vector zero_band() noexcept { return set(kFlooding ? bp::llr_zero_tolerance<float>() : 0.0F); }
    static Mask not_positive(Vector value, Vector band) noexcept { return _mm256_cmp_ps(value, band, _CMP_LE_OQ); }
    static Mask equal(Vector left, Vector right) noexcept { return _mm256_cmp_ps(left, right, _CMP_EQ_OQ); }
    static Mask both(Mask left, Mask right) noexcept { return _mm256_and_ps(left, right); }
    static Mask differ(Mask left, Mask right) noexcept { return _mm256_xor_ps(left, right); }
    static unsigned bits(Mask mask) noexcept { return static_cast<unsigned>(_mm256_movemask_ps(mask)); }
    static bool odd_count(Mask mask) noexcept { return (__builtin_popcount(bits(mask)) & 1) != 0; }
    static Vector select(Mask mask, Vector yes, Vector no) noexcept { return _mm256_blendv_ps(no, yes, mask); }
    static Vector negate_where(Vector value, Mask mask) noexcept {
        return _mm256_xor_ps(value, _mm256_and_ps(mask, _mm256_set1_ps(-0.0F)));
    }

    template <bool>
    static void fold_minima(Vector magnitude, Vector& least, Vector& second) noexcept {
        second = _mm256_min_ps(_mm256_max_ps(least, magnitude), second);
        least = _mm256_min_ps(magnitude, least);
    }
    // Two halves (a1 <= a2) and (b1 <= b2) merge to min(a1, b1) and
    // min(max(a1, b1), min(a2, b2)), from eight lanes to one.
    static void two_minima(Vector least, Vector second, float& min1, float& min2) noexcept {
        __m128 a1 = _mm256_castps256_ps128(least), b1 = _mm256_extractf128_ps(least, 1);
        __m128 a2 = _mm256_castps256_ps128(second), b2 = _mm256_extractf128_ps(second, 1);
        const auto merge = [&]() noexcept {
            a2 = _mm_min_ps(_mm_max_ps(b1, a1), _mm_min_ps(b2, a2));
            a1 = _mm_min_ps(b1, a1);
        };
        merge();
        b1 = _mm_movehl_ps(a1, a1);
        b2 = _mm_movehl_ps(a2, a2);
        merge();
        b1 = _mm_movehdup_ps(a1);
        b2 = _mm_movehdup_ps(a2);
        merge();
        min1 = _mm_cvtss_f32(a1);
        min2 = _mm_cvtss_f32(a2);
    }

    // Single columns are read lane by lane, which is at least as fast as
    // vgatherdps, and written lane by lane, as AVX2 has no scatter.
    template <Columns kind>
    static Vector read(const float* values, const int* columns) noexcept {
        const auto half = [values](const int* at) noexcept {
            if constexpr (kind == Columns::Singles) {
                __m128 lanes = _mm_load_ss(values + at[0]);
                lanes = _mm_insert_ps(lanes, _mm_load_ss(values + at[1]), 0x10);
                lanes = _mm_insert_ps(lanes, _mm_load_ss(values + at[2]), 0x20);
                return _mm_insert_ps(lanes, _mm_load_ss(values + at[3]), 0x30);
            } else if constexpr (kind == Columns::Pairs) {
                // _mm_load_sd would read the two floats as a double, against
                // the aliasing rule.
                const __m128 low = _mm_castsi128_ps(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(values + at[0])));
                return _mm_loadh_pi(low, reinterpret_cast<const __m64*>(values + at[2]));
            } else {
                return _mm_loadu_ps(values + at[0]);
            }
        };
        return _mm256_insertf128_ps(_mm256_castps128_ps256(half(columns)), half(columns + 4), 1);
    }
    template <Columns kind>
    static void write(float* values, const int* columns, Vector updated) noexcept {
        if constexpr (kind == Columns::Singles) {
            alignas(32) float lanes[kWidth];
            _mm256_store_ps(lanes, updated);
            values[columns[0]] = lanes[0];
            values[columns[1]] = lanes[1];
            values[columns[2]] = lanes[2];
            values[columns[3]] = lanes[3];
            values[columns[4]] = lanes[4];
            values[columns[5]] = lanes[5];
            values[columns[6]] = lanes[6];
            values[columns[7]] = lanes[7];
        } else {
            const auto half = [values](const int* at, __m128 lanes) noexcept {
                if constexpr (kind == Columns::Pairs) {
                    _mm_storel_pi(reinterpret_cast<__m64*>(values + at[0]), lanes);
                    _mm_storeh_pi(reinterpret_cast<__m64*>(values + at[2]), lanes);
                } else {
                    _mm_storeu_ps(values + at[0], lanes);
                }
            };
            half(columns, _mm256_castps256_ps128(updated));
            half(columns + 4, _mm256_extractf128_ps(updated, 1));
        }
    }
};

struct F64Lanes {
    using Value = double;
    using Vector = __m256d;
    using Mask = __m256d;
    static constexpr int kWidth = 4;

    explicit F64Lanes(const EdgeRound<double>&) noexcept {}
    static constexpr double greatest() noexcept { return std::numeric_limits<double>::max(); }

    static Vector set(double value) noexcept { return _mm256_set1_pd(value); }
    static Vector load(const double* from) noexcept { return _mm256_loadu_pd(from); }
    static void store(double* to, Vector value) noexcept { _mm256_storeu_pd(to, value); }
    static Vector subtract(Vector left, Vector right) noexcept { return _mm256_sub_pd(left, right); }
    static Vector add(Vector left, Vector right) noexcept { return _mm256_add_pd(left, right); }
    static Vector replace(Vector before, Vector old, Vector, Vector message) noexcept {
        return add(before, subtract(message, old));
    }
    static Vector magnitude(Vector value) noexcept { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), value); }

    static Mask none() noexcept { return _mm256_setzero_pd(); }
    static Mask all(bool value) noexcept { return _mm256_castsi256_pd(_mm256_set1_epi32(value ? -1 : 0)); }
    static Mask first_lanes(int count) noexcept {
        return _mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_set1_epi64x(count), _mm256_setr_epi64x(0, 1, 2, 3)));
    }
    template <bool kFlooding>
    static Vector zero_band() noexcept { return set(kFlooding ? bp::llr_zero_tolerance<double>() : 0.0); }
    static Mask not_positive(Vector value, Vector band) noexcept { return _mm256_cmp_pd(value, band, _CMP_LE_OQ); }
    static Mask equal(Vector left, Vector right) noexcept { return _mm256_cmp_pd(left, right, _CMP_EQ_OQ); }
    static Mask both(Mask left, Mask right) noexcept { return _mm256_and_pd(left, right); }
    static Mask differ(Mask left, Mask right) noexcept { return _mm256_xor_pd(left, right); }
    static unsigned bits(Mask mask) noexcept { return static_cast<unsigned>(_mm256_movemask_pd(mask)); }
    static bool odd_count(Mask mask) noexcept { return (__builtin_popcount(bits(mask)) & 1) != 0; }
    static Vector select(Mask mask, Vector yes, Vector no) noexcept { return _mm256_blendv_pd(no, yes, mask); }
    static Vector negate_where(Vector value, Mask mask) noexcept {
        return _mm256_xor_pd(value, _mm256_and_pd(mask, _mm256_set1_pd(-0.0)));
    }

    template <bool>
    static void fold_minima(Vector magnitude, Vector& least, Vector& second) noexcept {
        second = _mm256_min_pd(_mm256_max_pd(least, magnitude), second);
        least = _mm256_min_pd(magnitude, least);
    }
    static void two_minima(Vector least, Vector second, double& min1, double& min2) noexcept {
        __m128d a1 = _mm256_castpd256_pd128(least), b1 = _mm256_extractf128_pd(least, 1);
        __m128d a2 = _mm256_castpd256_pd128(second), b2 = _mm256_extractf128_pd(second, 1);
        const auto merge = [&]() noexcept {
            a2 = _mm_min_pd(_mm_max_pd(b1, a1), _mm_min_pd(b2, a2));
            a1 = _mm_min_pd(b1, a1);
        };
        merge();
        b1 = _mm_unpackhi_pd(a1, a1);
        b2 = _mm_unpackhi_pd(a2, a2);
        merge();
        min1 = _mm_cvtsd_f64(a1);
        min2 = _mm_cvtsd_f64(a2);
    }

    template <Columns kind>
    static Vector read(const double* values, const int* columns) noexcept {
        if constexpr (kind == Columns::Singles) {
            const __m128d low = _mm_loadh_pd(_mm_load_sd(values + columns[0]), values + columns[1]);
            const __m128d high = _mm_loadh_pd(_mm_load_sd(values + columns[2]), values + columns[3]);
            return _mm256_insertf128_pd(_mm256_castpd128_pd256(low), high, 1);
        } else if constexpr (kind == Columns::Pairs) {
            return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(values + columns[0])),
                                        _mm_loadu_pd(values + columns[2]), 1);
        } else {
            return _mm256_loadu_pd(values + columns[0]);
        }
    }
    template <Columns kind>
    static void write(double* values, const int* columns, Vector updated) noexcept {
        if constexpr (kind == Columns::Fours) {
            _mm256_storeu_pd(values + columns[0], updated);
        } else {
            const __m128d low = _mm256_castpd256_pd128(updated);
            const __m128d high = _mm256_extractf128_pd(updated, 1);
            if constexpr (kind == Columns::Pairs) {
                _mm_storeu_pd(values + columns[0], low);
                _mm_storeu_pd(values + columns[2], high);
            } else {
                _mm_storel_pd(values + columns[0], low);
                _mm_storeh_pd(values + columns[1], low);
                _mm_storel_pd(values + columns[2], high);
                _mm_storeh_pd(values + columns[3], high);
            }
        }
    }
};

// Magnitudes are unsigned, so that the magnitude of -32768, which a saturating
// difference may give, is 32768.
template <bool kWide = false, bool kSticky = false>
struct I16Lanes {
    using Value = std::int16_t;
    using Vector = __m256i;
    using Mask = __m256i;
    static constexpr int kWidth = 16;

    explicit I16Lanes(const EdgeRound<std::int16_t>& round) noexcept
        : high_(_mm256_set1_epi16(round.post_max)),
          low_(_mm256_set1_epi16(static_cast<short>(-round.post_max))),
          greatest_(round.mag_max) {}
    std::int16_t greatest() const noexcept { return greatest_; }

    static Vector set(std::int16_t value) noexcept { return _mm256_set1_epi16(value); }
    static Vector load(const std::int16_t* from) noexcept {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from));
    }
    static void store(std::int16_t* to, Vector value) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(to), value);
    }
    static Vector subtract(Vector left, Vector right) noexcept { return _mm256_subs_epi16(left, right); }
    // A posterior plus a message, at its ceiling.
    Vector add(Vector left, Vector right) const noexcept {
        return _mm256_max_epi16(_mm256_min_epi16(_mm256_adds_epi16(left, right), high_), low_);
    }
    // sat(before - old + message), where `incoming` is sat(before - old). What
    // that saturation cut off joins the message. When both have one sign and
    // their sum saturates, the posterior does too. A sticky posterior at its
    // ceiling stays there.
    Vector replace(Vector before, Vector old, Vector incoming, Vector message) const noexcept {
        if constexpr (kWide) {
            const Vector cut = _mm256_sub_epi16(_mm256_sub_epi16(before, old), incoming);
            message = _mm256_adds_epi16(message, cut);
        }
        const Vector updated = add(incoming, message);
        if constexpr (kSticky) {
            return select(_mm256_cmpgt_epi16(high_, magnitude(before)), updated, before);
        }
        return updated;
    }
    static Vector magnitude(Vector value) noexcept { return _mm256_abs_epi16(value); }

    static Mask none() noexcept { return _mm256_setzero_si256(); }
    static Mask all(bool value) noexcept { return _mm256_set1_epi16(static_cast<short>(value ? -1 : 0)); }
    static Mask first_lanes(int count) noexcept {
        return _mm256_cmpgt_epi16(_mm256_set1_epi16(static_cast<short>(count)),
                                  _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    }
    // The least positive value, as only a greater-than compare exists.
    template <bool>
    static Vector zero_band() noexcept { return set(1); }
    static Mask not_positive(Vector value, Vector band) noexcept { return _mm256_cmpgt_epi16(band, value); }
    static Mask equal(Vector left, Vector right) noexcept { return _mm256_cmpeq_epi16(left, right); }
    static Mask both(Mask left, Mask right) noexcept { return _mm256_and_si256(left, right); }
    static Mask differ(Mask left, Mask right) noexcept { return _mm256_xor_si256(left, right); }
    // A lane sets two bits of the byte mask.
    static bool odd_count(Mask mask) noexcept {
        return (__builtin_popcount(static_cast<unsigned>(_mm256_movemask_epi8(mask))) & 2) != 0;
    }
    static Vector select(Mask mask, Vector yes, Vector no) noexcept { return _mm256_blendv_epi8(no, yes, mask); }
    // x ^ -1 - (-1) is -x, and x ^ 0 - 0 is x.
    static Vector negate_where(Vector value, Mask mask) noexcept {
        return _mm256_sub_epi16(_mm256_xor_si256(value, mask), mask);
    }

    template <bool>
    static void fold_minima(Vector magnitude, Vector& least, Vector& second) noexcept {
        second = _mm256_min_epu16(second, _mm256_max_epu16(magnitude, least));
        least = _mm256_min_epu16(least, magnitude);
    }
    static void two_minima(Vector least, Vector second, std::int16_t& min1, std::int16_t& min2) noexcept {
        __m128i a1 = _mm256_castsi256_si128(least), b1 = _mm256_extracti128_si256(least, 1);
        __m128i a2 = _mm256_castsi256_si128(second), b2 = _mm256_extracti128_si256(second, 1);
        const auto merge = [&]() noexcept {
            a2 = _mm_min_epi16(_mm_max_epi16(a1, b1), _mm_min_epi16(a2, b2));
            a1 = _mm_min_epi16(a1, b1);
        };
        merge();
        b1 = _mm_unpackhi_epi64(a1, a1);
        b2 = _mm_unpackhi_epi64(a2, a2);
        merge();
        b1 = _mm_srli_epi64(a1, 32);
        b2 = _mm_srli_epi64(a2, 32);
        merge();
        b1 = _mm_srli_epi32(a1, 16);
        b2 = _mm_srli_epi32(a2, 16);
        merge();
        min1 = static_cast<std::int16_t>(_mm_cvtsi128_si32(a1));
        min2 = static_cast<std::int16_t>(_mm_cvtsi128_si32(a2));
    }

    template <Columns kind>
    static Vector read(const std::int16_t* values, const int* columns) noexcept {
        const auto half = [values](const int* at) noexcept {
            const auto pair = [values](int column) noexcept {
                int lanes;
                std::memcpy(&lanes, values + column, sizeof(lanes));
                return lanes;
            };
            if constexpr (kind == Columns::Singles) {
                __m128i lanes = _mm_cvtsi32_si128(static_cast<std::uint16_t>(values[at[0]]));
                lanes = _mm_insert_epi16(lanes, values[at[1]], 1);
                lanes = _mm_insert_epi16(lanes, values[at[2]], 2);
                lanes = _mm_insert_epi16(lanes, values[at[3]], 3);
                lanes = _mm_insert_epi16(lanes, values[at[4]], 4);
                lanes = _mm_insert_epi16(lanes, values[at[5]], 5);
                lanes = _mm_insert_epi16(lanes, values[at[6]], 6);
                return _mm_insert_epi16(lanes, values[at[7]], 7);
            } else if constexpr (kind == Columns::Pairs) {
                __m128i lanes = _mm_cvtsi32_si128(pair(at[0]));
                lanes = _mm_insert_epi32(lanes, pair(at[2]), 1);
                lanes = _mm_insert_epi32(lanes, pair(at[4]), 2);
                return _mm_insert_epi32(lanes, pair(at[6]), 3);
            } else {
                const __m128i low = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(values + at[0]));
                return _mm_castps_si128(
                    _mm_loadh_pi(_mm_castsi128_ps(low), reinterpret_cast<const __m64*>(values + at[4])));
            }
        };
        return _mm256_inserti128_si256(_mm256_castsi128_si256(half(columns)), half(columns + 8), 1);
    }
    template <Columns kind>
    static void write(std::int16_t* values, const int* columns, Vector updated) noexcept {
        if constexpr (kind == Columns::Singles) {
            alignas(32) std::int16_t lanes[kWidth];
            store(lanes, updated);
            for (int lane = 0; lane < kWidth; ++lane) values[columns[lane]] = lanes[lane];
        } else {
            const auto half = [values](const int* at, __m128i lanes) noexcept {
                if constexpr (kind == Columns::Pairs) {
                    const auto pair = [values](int column, int both) noexcept {
                        std::memcpy(values + column, &both, sizeof(both));
                    };
                    pair(at[0], _mm_cvtsi128_si32(lanes));
                    pair(at[2], _mm_extract_epi32(lanes, 1));
                    pair(at[4], _mm_extract_epi32(lanes, 2));
                    pair(at[6], _mm_extract_epi32(lanes, 3));
                } else {
                    _mm_storel_pi(reinterpret_cast<__m64*>(values + at[0]), _mm_castsi128_ps(lanes));
                    _mm_storeh_pi(reinterpret_cast<__m64*>(values + at[4]), _mm_castsi128_ps(lanes));
                }
            };
            half(columns, _mm256_castsi256_si128(updated));
            half(columns + 8, _mm256_extracti128_si256(updated, 1));
        }
    }

private:
    Vector high_;
    Vector low_;
    std::int16_t greatest_;
};

#include "horizontal_edge_rows.inc"

}  // namespace

void horizontal_edge_round_avx2(const EdgeRound<float>& round) noexcept { run_serial_rows<F32Lanes>(round); }
void horizontal_edge_round_avx2(const EdgeRound<double>& round) noexcept { run_serial_rows<F64Lanes>(round); }
void flooding_edge_round_avx2(const EdgeRound<float>& round) noexcept { run_flooding_rows<F32Lanes>(round); }
void flooding_edge_round_avx2(const EdgeRound<double>& round) noexcept { run_flooding_rows<F64Lanes>(round); }
void horizontal_edge_round_avx2(const EdgeRound<std::int16_t>& round) noexcept { run_serial_int_rows<I16Lanes>(round); }
void flooding_edge_round_avx2(const EdgeRound<std::int16_t>& round) noexcept { run_flooding_rows<I16Lanes<>>(round); }

}  // namespace detail
}  // namespace bp_simd
}  // namespace ldpc
