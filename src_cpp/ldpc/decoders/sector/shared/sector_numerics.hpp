// shared/sector_numerics.hpp
//
// Three functions that the CPU and CUDA sector decoders share: phi(x) = -log
// tanh(x/2), in a form that keeps its precision in float; the exact combination
// of two LLRs under parity (boxplus); and the inverse L2 norm that weights a
// path in the row repair. No dependencies.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_NUMERICS_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_NUMERICS_HPP

#include "../../../core/platform.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ldpc {
namespace sector_detail {

// phi(x) = -log tanh(x/2) = log1p(e^-x) - log1p(-e^-x), its own inverse. The
// tanh form is exact where tanh is small; above x = 1 the exp form keeps the
// full precision of a tiny phi (tanhf saturates to 1 from x ~ 17, which would
// turn every message above that magnitude into an infinite one), so a
// message at the cap 30 still carries phi ~ 1.9e-13 and two capped messages
// combine to ~29.3, not to the cap. phi(0) = +inf; phi(+inf) = 0.
template <typename T>
LDPC_HOST_DEVICE inline T phi_of(T magnitude) noexcept {
    constexpr T infinity = std::numeric_limits<T>::infinity();
    constexpr T epsilon = std::numeric_limits<T>::epsilon();
    if (!(magnitude > T(0))) return infinity;
    // Halving a subnormal can underflow. Here tanh(x/2) differs from x/2
    // below representable relative precision, so keep the logarithm finite.
    if (magnitude < epsilon) {
        return T(0.693147180559945309417232121458176568L) - std::log(magnitude);
    }
    if (magnitude < T(1)) {
        const T t = std::tanh(magnitude * T(0.5));
        if (t >= T(1)) return T(0);
        return -std::log(t);
    }
    const T e = std::exp(-magnitude);
    return std::log1p(e) - std::log1p(-e);
}

// Exact binary-parity LLR combination (boxplus). Positive infinity is the
// identity; negative infinity reverses the other sign. Compose phi on finite
// magnitudes: the usual min + log1p - log1p expression cancels to zero for
// two tiny inputs even while their product is representable.
template <typename T>
inline T soft_xor(T a, T b) noexcept {
    if (a == T(0) || b == T(0)) return T(0);
    if (std::isinf(a)) return std::signbit(a) ? -b : b;
    if (std::isinf(b)) return std::signbit(b) ? -a : a;
    const T x = std::fabs(a), y = std::fabs(b);
    // The strong-message identity avoids phi underflow (e.g. 1000, 1000),
    // while the weak branch avoids cancellation between two log1p terms.
    const T magnitude = std::min(x, y) >= T(1)
        ? std::min(x, y) + std::log1p(std::exp(-(x + y))) -
              std::log1p(std::exp(-std::fabs(x - y)))
        : phi_of(phi_of(x) + phi_of(y));
    return (a < T(0)) != (b < T(0)) ? -magnitude : magnitude;
}

// The inverse L2 norm of one path's row of `columns` values, read by
// `value(c)`, from their double sum of squares in column order, `sum`. A
// positive finite sum takes 1 / sqrt(sum). A sum that overflows, or that
// underflows to zero beside a nonzero entry, is recomputed on the row scaled
// by its largest magnitude, so one large entry never zeroes the others; an
// all-zero row, or one with a NaN entry, keeps 1 (the row as it reads). A row
// whose largest magnitude is so small that the inverse overflows returns
// +infinity: its caller normalises it by tiny_row_inverse instead.
template <class Value>
LDPC_HOST_DEVICE inline double l2_inverse(double sum, int columns, Value&& value) {
    if (sum > 0.0 && sum <= std::numeric_limits<double>::max()) return 1.0 / std::sqrt(sum);
    if (sum != sum) return 1.0;
    double largest = 0.0;
    for (int c = 0; c < columns; ++c) largest = std::fmax(largest, std::fabs(static_cast<double>(value(c))));
    if (!(largest > 0.0)) return 1.0;
    double scaled = 0.0;
    for (int c = 0; c < columns; ++c) {
        const double v = static_cast<double>(value(c)) / largest;
        scaled += v * v;
    }
    return 1.0 / largest / std::sqrt(scaled);
}

// A row l2_inverse returns +infinity for has only subnormal entries, so the
// row times kTinyRowScale, a power of two, is exact and normal: its entry c
// normalises to value(c) * kTinyRowScale * tiny_row_inverse(columns, value),
// the inverse norm of that scaled row, its squares summed in column order.
inline constexpr double kTinyRowScale = 0x1p600;
template <class Value>
LDPC_HOST_DEVICE inline double tiny_row_inverse(int columns, Value&& value) {
    double sum = 0.0;
    for (int c = 0; c < columns; ++c) {
        const double v = static_cast<double>(value(c)) * kTinyRowScale;
        sum += v * v;
    }
    return 1.0 / std::sqrt(sum);
}

}  // namespace sector_detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_NUMERICS_HPP
