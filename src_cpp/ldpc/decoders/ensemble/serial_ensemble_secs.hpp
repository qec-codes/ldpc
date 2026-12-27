// serial_ensemble_secs.hpp
//
// The SECS row, the combined row that an ensemble can hand to a repair when every member fails. One definition serves
// both backends and every executor: a member's term and its deficit, the two ways the CPU executors keep deficits, and
// the value of the row.
//
// - The per-instruction-set units include this file, so it uses no std:: containers, and every function is `static`:
//   the units must never share one compiled copy.
// - A new executor takes the deficits of the members that have not converged at the end of round secs_round(budget):
//   from the rows that secs_snapshot keeps for one shot, or through secs_add_deficits over many. Its finaliser hands
//   their sums to secs_value().
// - An integer member takes its deficits from its codes (secs_code_term), on both backends.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_SECS_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_SECS_HPP

#include "../../core/platform.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace ldpc::ensemble_detail {

// The SECS row (Krieg, Bezner, ten Brink, arXiv 2608.09563), one definition for
// both backends:
//   row[b] = L_ch[b] + (1.5 / M) * sum_m clip(P_m(s)[b] - L_ch[b], +-8),
// P_m(s) member m's posterior at the end of its own round
// s = min(kSecsRound, its budget). Each term is rounded to the 2^-8 grid
// (secs_term; an integer member's from its codes, secs_code_term) and the terms
// sum exactly in int32, so the row is independent of member order and
// threads. On a failed shot no member converges, so every member contributes.
// What is kept is each term's deficit from the +8 clip, 2048 - term in
// [0, 4096] (secs_deficit), summed into D: most round-s extrinsics saturate at
// +8, so most deficits are zero and add nothing (no red on the GPU). The row
// is formed from M * 2048 - D, the same int32 as the term sum (secs_value).
// `static`: these are compiled into the per-ISA translation units too, which
// must not share one COMDAT copy.
inline constexpr int kSecsRound = 2;
LDPC_HOST_DEVICE static inline int secs_round(int budget) noexcept {
    return budget < kSecsRound ? budget : kSecsRound;
}
template <typename T>
LDPC_HOST_DEVICE static inline int secs_term(T extrinsic) noexcept {
#ifdef __CUDA_ARCH__
    // fmax/fmin send a NaN to the -8 bound; the scaling by 256 is exact.
    return static_cast<int>(std::rint(std::fmin(std::fmax(extrinsic, T(-8)), T(8)) * T(256)));
#else
    // The same value with no float comparison (which -ftrapping-math keeps a
    // branch) and no libm call: clip on the totally ordered integer key of the
    // bits (a NaN goes to -8, as fmax/fmin send it), then round by the
    // 1.5 * 2^mantissa add. (An integer difference is exact in double.)
    if constexpr (!std::is_floating_point_v<T>) {
        return secs_term(double(extrinsic));
    } else {
        using Bits = std::conditional_t<sizeof(T) == 4, std::int32_t, std::int64_t>;
        constexpr Bits magnitude = std::numeric_limits<Bits>::max();
        const auto key = [](T v) {
            const Bits b = std::bit_cast<Bits>(v);
            return b ^ ((b >> (8 * sizeof(T) - 1)) & magnitude);
        };
        const Bits low = key(T(-8)), high = key(T(8)), infinity = key(std::numeric_limits<T>::infinity());
        Bits k = key(extrinsic);
        k = k > infinity ? low : k;
        k = k < low ? low : k > high ? high : k;
        const T clipped = std::bit_cast<T>(k ^ ((k >> (8 * sizeof(T) - 1)) & magnitude));
        constexpr T round = T(1.5) * T(Bits(1) << (std::numeric_limits<T>::digits - 1));
        return static_cast<int>((clipped * T(256) + round) - round);
    }
#endif
}
// An integer member's term: its posterior code minus its prior code at
// `fraction` fractional bits, clipped at 8 and moved to the 2^-8 grid (exact up
// to eight fractional bits, rounded half up above).
LDPC_HOST_DEVICE static inline int secs_code_term(int extrinsic, int fraction) noexcept {
    const int bound = 8 << fraction;
    const int c = extrinsic < -bound ? -bound : extrinsic > bound ? bound : extrinsic;
    return fraction <= 8 ? c * (1 << (8 - fraction))
                         : (c + (1 << (fraction - 9))) >> (fraction - 8);
}
inline constexpr int kSecsSaturated = 8 * 256;
LDPC_HOST_DEVICE static inline int secs_deficit(int term) noexcept { return kSecsSaturated - term; }
// The CPU executors' hook. A member's deficit at bit b from its posterior
// (`fraction` < 0) or, in an integer store, its codes at `fraction` fractional
// bits beside the store's prior codes (the store's own LLR scale, as CUDA's).
template <typename V, typename P>
static inline int secs_lane_deficit(V value, P prior, int fraction) noexcept {
    return secs_deficit(fraction < 0 ? secs_term(value - prior)
                                     : secs_code_term(int(value) - int(prior), fraction));
}
// The batch-one snapshot. A batch-one route keeps one row a member, overwritten
// at its round s with its posterior in the store's own format (the float or
// double value, or the integer store's codes, narrowed exactly from a wider
// staging row: every staged posterior lies inside the lane's +-mag_max). Only
// the failed-shot aggregate reads the rows: it turns them into deficits once,
// so a shot that converges never pays the deficit
// arithmetic. A failed shot's members all reach round s, so the rows it reads
// are that shot's, with no clearing and no shared writes between a team's
// threads.
template <typename S, typename V>
static inline void secs_snapshot(S* row, const V* posterior, std::size_t bits) noexcept {
    for (std::size_t b = 0; b < bits; ++b) row[b] = static_cast<S>(posterior[b]);
}
// The cross-shot routes add a lane's deficits (`stride` apart in its tile)
// into the shot's int32 sums, cleared per chunk; plain adds, for a shot whose
// members share a worker (the asynchronous cohort adds atomically instead).
template <typename V, typename P>
static inline void secs_add_deficits(std::int32_t* sums, const V* posterior, const P* prior,
                                     std::size_t bits, std::size_t stride, int fraction = -1) noexcept {
    if (fraction < 0)
        for (std::size_t b = 0; b < bits; ++b) sums[b] += secs_deficit(secs_term(posterior[b * stride] - prior[b]));
    else
        for (std::size_t b = 0; b < bits; ++b)
            sums[b] += secs_deficit(secs_code_term(int(posterior[b * stride]) - int(prior[b]), fraction));
}
// The row from a shot's deficit sum D over its `members` members.
template <typename T>
LDPC_HOST_DEVICE static inline T secs_value(T channel, int deficits, int members) noexcept {
    const double scale = 1.5 / (256.0 * members);
    const int sum = members * kSecsSaturated - deficits;
#ifdef __CUDA_ARCH__
    return static_cast<T>(__dadd_rn(double(channel), __dmul_rn(double(sum), scale)));
#else
    return static_cast<T>(double(channel) + double(sum) * scale);
#endif
}
}  // namespace ldpc::ensemble_detail

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_SECS_HPP
