// csr_syndrome.hpp: H * x (mod 2) of a CSR matrix, for the tests.
#ifndef LDPC_TESTS_CPP_SUPPORT_CSR_SYNDROME_HPP
#define LDPC_TESTS_CPP_SUPPORT_CSR_SYNDROME_HPP
#include "ldpc/core/pcm.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ldpc_test {

// Reads the rows alone, none of the matrix's caches. Visit every CSR entry so duplicate columns in a row cancel in pairs.
inline std::vector<std::uint8_t> syndrome_of(const ldpc::PCM& pcm, std::span<const std::uint8_t> bits) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(pcm.check_count), 0U);
    for (std::size_t r = 0; r < out.size(); ++r) {
        for (int k = pcm.csr_ptr[r]; k < pcm.csr_ptr[r + 1]; ++k) {
            const int bit = pcm.csr_ind[static_cast<std::size_t>(k)];
            out[r] ^= bits[static_cast<std::size_t>(bit)];
        }
    }
    return out;
}

// The same for each of the shots of `bits`, `pcm.bit_count` bytes a shot, one after another.
inline std::vector<std::uint8_t> syndromes_of(const ldpc::PCM& pcm, std::span<const std::uint8_t> bits) {
    const auto width = static_cast<std::size_t>(pcm.bit_count);
    std::vector<std::uint8_t> out;
    for (std::size_t begin = 0; begin < bits.size(); begin += width) {
        const auto row = syndrome_of(pcm, bits.subspan(begin, width));
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

// For probes that interpret each input byte modulo two.
inline std::vector<std::uint8_t> low_bit_syndrome(const ldpc::PCM& pcm, std::span<const std::uint8_t> bits) {
    auto out = syndrome_of(pcm, bits);
    for (auto& value : out) value &= 1U;
    return out;
}

}  // namespace ldpc_test

#endif
