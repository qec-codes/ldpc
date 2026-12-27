// sector_interface.hpp
//
// What one group of a sector tells the parents (error mechanisms) it is made
// of, by the exact parity rule: from the evidence for the group, one message
// for each parent, which leaves the parent's own belief out. SectorDecoder runs
// it one shot at a time in double precision (SectorExactMath::Double).
// SectorExactMath::Lane runs the same rule in float over the lanes of a kernel
// (SectorBody::exact_extrinsic in simd/sector_kernels.inc).
//
// Prefix and suffix sums give every message in O(group size). Never divide a
// product by one factor or subtract a large term from a rounded sum: both lose
// the small terms.
//
// The inputs are the [parent][lane] rows of the decoder's workspace, already
// checked. The caller owns the scratch, and nothing is allocated here.

#ifndef LDPC_DECODERS_SECTOR_SECTOR_INTERFACE_HPP
#define LDPC_DECODERS_SECTOR_SECTOR_INTERFACE_HPP

#include "shared/sector_numerics.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ldpc::sector_detail {

// Wider caps exceed the normal-range SIMD phi approximation, and eventually
// underflow even a cached double phi. A construction-bound fallback uses
// boxplus reductions directly, retaining finite strong-message information.
template <typename T>
inline void parity_extrinsic_boxplus(int degree, const int* parents, const T* cavity,
                                     int width, int lane, T evidence, T cap,
                                     double* prefix, T* output) noexcept {
    const auto offset = [width, lane](int parent) noexcept {
        return static_cast<std::size_t>(parent) * static_cast<std::size_t>(width) +
               static_cast<std::size_t>(lane);
    };
    // The expressions of the general path below, without its scratch.
    // Keep soft_xor's zero-sign and infinity handling even for singleton factors.
    if (degree == 1 || degree == 2) {
        const double identity = std::numeric_limits<double>::infinity();
        const double ev = static_cast<double>(std::clamp(evidence, -cap, cap));
        const auto put = [&](int index, double value) noexcept {
            output[offset(parents[index])] = static_cast<T>(std::clamp(value,
                -static_cast<double>(cap), static_cast<double>(cap)));
        };
        if (degree == 1) put(0, soft_xor(identity, ev));
        else {
            put(1, soft_xor(soft_xor(identity, static_cast<double>(cavity[offset(parents[0])])), ev));
            put(0, soft_xor(identity, soft_xor(static_cast<double>(cavity[offset(parents[1])]), ev)));
        }
        return;
    }
    prefix[0] = std::numeric_limits<double>::infinity();
    for (int i = 0; i < degree; ++i) {
        prefix[i + 1] = soft_xor(prefix[i], static_cast<double>(cavity[offset(parents[i])]));
    }
    double suffix = static_cast<double>(std::clamp(evidence, -cap, cap));
    for (int i = degree; i-- > 0;) {
        const std::size_t o = offset(parents[i]);
        output[o] = static_cast<T>(std::clamp(soft_xor(prefix[i], suffix),
                                             -static_cast<double>(cap), static_cast<double>(cap)));
        suffix = soft_xor(static_cast<double>(cavity[o]), suffix);
    }
}

template <typename T>
inline void parity_extrinsic(int degree, const int* parents, const T* cavity,
                             const double* cavity_phi, int width, int lane,
                             T evidence, T cap, std::uint8_t parent_parity,
                             int zero_count, int zero_parent, double* prefix,
                             T* output) noexcept {
    const auto offset = [width, lane](int parent) noexcept {
        return static_cast<std::size_t>(parent) * static_cast<std::size_t>(width) +
               static_cast<std::size_t>(lane);
    };
    const T ev = std::clamp(evidence, -cap, cap);
    if (ev == T(0)) {
        for (int i = 0; i < degree; ++i) output[offset(parents[i])] = T(0);
        return;
    }
    if (degree == 2) {
        const std::size_t first = offset(parents[0]), second = offset(parents[1]);
        const double ev_phi = phi_of<double>(std::fabs(static_cast<double>(ev)));
        const double first_phi = cavity[first] == T(0) ? 0.0 : cavity_phi[first];
        const double second_phi = cavity[second] == T(0) ? 0.0 : cavity_phi[second];
        const std::uint8_t parity = static_cast<std::uint8_t>(parent_parity ^ (ev < T(0) ? 1U : 0U));
        const auto put = [&](int index, std::size_t o, double rest) noexcept {
            if (zero_count - (parents[index] == zero_parent ? 1 : 0)) output[o] = T(0);
            else {
                const T magnitude = std::min(static_cast<T>(phi_of<double>(rest)), cap);
                output[o] = ((parity != 0) != (cavity[o] < T(0))) ? -magnitude : magnitude;
            }
        };
        // Prefix is left-associated; suffix starts at evidence and walks back.
        put(1, second, (0.0 + first_phi) + ev_phi);
        put(0, first, 0.0 + (ev_phi + second_phi));
        return;
    }
    prefix[0] = 0.0;
    for (int i = 0; i < degree; ++i) {
        const std::size_t o = offset(parents[i]);
        prefix[i + 1] = prefix[i] + (cavity[o] == T(0) ? 0.0 : cavity_phi[o]);
    }
    double suffix = phi_of<double>(std::fabs(static_cast<double>(ev)));
    const std::uint8_t parity = static_cast<std::uint8_t>(parent_parity ^ (ev < T(0) ? 1U : 0U));
    for (int i = degree; i-- > 0;) {
        const int parent = parents[i];
        const std::size_t o = offset(parent);
        const double rest = prefix[i] + suffix;
        if (cavity[o] != T(0)) suffix += cavity_phi[o];
        if (zero_count - (parent == zero_parent ? 1 : 0)) {
            output[o] = T(0);
            continue;
        }
        const T magnitude = std::min(static_cast<T>(phi_of<double>(rest)), cap);
        const bool negative = (parity != 0) != (cavity[o] < T(0));
        output[o] = negative ? -magnitude : magnitude;
    }
}

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SECTOR_INTERFACE_HPP
