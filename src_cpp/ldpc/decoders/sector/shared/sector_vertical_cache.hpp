// shared/sector_vertical_cache.hpp
//
// VerticalRowSummary, the packed row summary of the sector decoder's vertical schedule, and its update. The rule is the
// value rule of bp/shared/bp_row_value_cache.hpp: replace_vertical_incoming calls bp::value_row_replace.
//
// - Equal magnitudes count separately in the two minima.
// - When a minimum moves, the summary becomes invalid. The caller rebuilds it from the final posteriors and messages,
//   after the independent columns have joined.
// - Never insert an unchanged magnitude as if it came from another edge.

#pragma once
#include "../../../core/platform.hpp"
#include "../../bp/shared/bp_row_value_cache.hpp"
#include <cstdint>
#include <limits>
#include <type_traits>
namespace ldpc::sector_detail {
template <typename Wide> struct VerticalRowSummary {
    Wide low, second;
    unsigned parity;
};
// Storage only: incoming magnitudes are bounded by the symmetric Code cap.
// The unused unsigned maximum represents the missing-neighbour INT_MAX.
// Dirty state stays separate; neither messages nor the arithmetic are packed.
template <typename Code> struct VerticalCacheCodec {
    static_assert(std::is_same_v<Code, std::int8_t> || std::is_same_v<Code, std::int16_t>);
    using Record = std::conditional_t<sizeof(Code) == 1, std::uint32_t, std::uint64_t>;
    using Summary = VerticalRowSummary<int>;
    static constexpr unsigned bits = 8 * sizeof(Code);
    static constexpr Record mask = (Record{1} << bits) - 1;
    LDPC_HOST_DEVICE static Record encode(int value) {
        return value == std::numeric_limits<int>::max() ? mask : Record(value);
    }
    LDPC_HOST_DEVICE static int decode(Record value) {
        value &= mask;
        return value == mask ? std::numeric_limits<int>::max() : int(value);
    }
    LDPC_HOST_DEVICE static Record pack(Summary value) {
        return encode(value.low) | (encode(value.second) << bits) |
            (Record(value.parity) << (2 * bits));
    }
    LDPC_HOST_DEVICE static Summary unpack(Record value) {
        return {decode(value), decode(value >> bits), unsigned((value >> (2 * bits)) & 1)};
    }
};
template <> struct VerticalCacheCodec<float> {
    using Record = VerticalRowSummary<float>;
    LDPC_HOST_DEVICE static Record pack(Record value) { return value; }
    LDPC_HOST_DEVICE static Record unpack(Record value) { return value; }
};
template <> struct VerticalCacheCodec<double> {
    using Summary = VerticalRowSummary<double>;
    // A by-value cache load can include the parity's entire eight-byte word.
    // Give the summary's tail padding a value. The minima, parity
    // and 24-byte cache stride are unchanged.
    struct Record { double low, second; std::uint64_t parity; };
    static_assert(sizeof(Record) == 24 && alignof(Record) == alignof(double));
    LDPC_HOST_DEVICE static Record pack(Summary value) {
        return {value.low, value.second, std::uint64_t(value.parity)};
    }
    LDPC_HOST_DEVICE static Summary unpack(Record value) {
        return {value.low, value.second, unsigned(value.parity)};
    }
};
template <typename Wide>
LDPC_HOST_DEVICE bool replace_vertical_incoming(VerticalRowSummary<Wide>& row,
        Wide old_magnitude, unsigned old_negative, Wide new_magnitude, unsigned new_negative) {
    // false: the old magnitude was a minimum and moved (rebuild the row);
    // true: the summary took the change in O(1).
    return bp::value_row_replace<Wide, unsigned>(row.low, row.second, row.parity,
        old_magnitude, old_negative, new_magnitude, new_negative);
}
} // namespace ldpc::sector_detail
