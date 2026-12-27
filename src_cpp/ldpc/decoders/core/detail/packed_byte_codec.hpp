// packed_byte_codec.hpp
//
// Converts rows between one byte a bit and packed bits, on the host. The CPU bindings and the pinned staging of CUDA
// inputs share it, so keep every such conversion here.
//
// The eight-byte copies keep the order of the bits without assuming alignment or byte order.

#pragma once
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "../../../core/platform.hpp"

namespace ldpc::detail {
inline constexpr auto packed_byte_expansion = [] {
    std::array<std::array<uint8_t, 8>, 256> table{};
    for (size_t value = 0; value < table.size(); ++value)
        for (size_t bit = 0; bit < 8; ++bit)
            table[value][bit] = uint8_t((value >> bit) & 1U);
    return table;
}();

// The destination must be separate. A zero-width row addresses nothing. No byte order or alignment is assumed.
inline void expand_packed_row(const uint8_t* input,
    uint8_t* LDPC_RESTRICT destination, size_t bits) {
    if (!bits) return;
    const size_t bytes = bits / 8;
    for (size_t byte = 0; byte < bytes; ++byte)
        std::memcpy(destination + byte * 8, packed_byte_expansion[input[byte]].data(), 8);
    if (bits % 8)
        std::memcpy(destination + bytes * 8, packed_byte_expansion[input[bytes]].data(), bits % 8);
}

// Read each whole group once at word width, including mapped CUDA result
// staging. A partial tail takes the byte loop: copying fewer than eight bytes
// into the word stores them one at a time, and the word's load then waits for
// those stores, which costs a short row several times the loop. Input bytes are
// the engine's binary 0/1 outputs. memcpy keeps unaligned rows legal; the loop
// also retains the byte order on big endian. Internal precondition: bits <= 8.
inline uint8_t pack_binary_byte(const uint8_t* input, size_t bits) {
    if (std::endian::native == std::endian::little && bits == 8) {
        uint64_t word = 0;
        std::memcpy(&word, input, bits);
        return uint8_t(((word & UINT64_C(0x0101010101010101)) *
                        UINT64_C(0x0102040810204080)) >> 56);
    } else {
        uint8_t value = 0;
        for (size_t bit = 0; bit < bits; ++bit) value |= uint8_t(input[bit] << bit);
        return value;
    }
}

inline void pack_binary_row(const uint8_t* input,
    uint8_t* LDPC_RESTRICT destination, size_t bits) {
    if (!bits) return;
    const size_t bytes = bits / 8;
    for (size_t byte = 0; byte < bytes; ++byte)
        destination[byte] = pack_binary_byte(input + byte * 8, 8);
    if (bits % 8) destination[bytes] = pack_binary_byte(input + bytes * 8, bits % 8);
}
} // namespace ldpc::detail
