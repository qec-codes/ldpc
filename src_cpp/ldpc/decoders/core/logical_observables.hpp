// logical_observables.hpp
//
// Decoder-agnostic primitive for mapping a physical bit correction onto logical
// observables. compute_logical_observables_into does one CSR scan of logical_pcm:
// row r of the output is the parity (XOR) of the decoded bits selected by row r,
// answering "does this correction flip logical observable r?". Shared by all
// decoder families; each family applies it through its own wiring (e.g.
// decoders/bp/cpu/support/logical_observables.tpp for BpDecoder<T>).

#ifndef LDPC_DECODERS_CORE_LOGICAL_OBSERVABLES_HPP
#define LDPC_DECODERS_CORE_LOGICAL_OBSERVABLES_HPP

#include "../../core/error.hpp"
#include "../../core/pcm.hpp"
#include "detail/flat_rows.hpp"

#include <cstdint>

namespace ldpc {

// The refusal of a logical entry on a decoder built without observables.
inline constexpr const char* kLogicalObservablesNotSetReason =
    "logical observables not set";

// Project `decoding_in` (one byte per physical bit; only bit 0 of each byte
// is read) through `logical_pcm` into `logical_out`, a row that is already one
// byte per logical observable: one row of a flat output block has no `assign`
// and must not have one.
inline void compute_logical_observables_into(
    const PCM& logical_pcm,
    detail::SyndromeView decoding_in,
    detail::MutableRowView logical_out) {
    if (static_cast<int>(decoding_in.size()) != logical_pcm.bit_count) {
        LDPC_THROW("decoding size does not match logical observables bit_count");
    }
    if (static_cast<int>(logical_out.size()) != logical_pcm.check_count) {
        LDPC_THROW("logical output row does not match observable count");
    }
    // Each logical row is another parity check over the decoded bits.
    for (int r = 0; r < logical_pcm.check_count; ++r) {
        uint8_t acc = 0;
        for (int k = logical_pcm.csr_ptr[static_cast<size_t>(r)];
             k < logical_pcm.csr_ptr[static_cast<size_t>(r + 1)];
             ++k) {
            const int col = logical_pcm.csr_ind[static_cast<size_t>(k)];
            // `& 1U` promotes the byte to `unsigned int`, so the compound
            // assignment narrows back to `uint8_t` implicitly (-Wconversion).
            // Mask and convert in the byte's own width instead; the value is
            // the same bit either way.
            acc ^= static_cast<uint8_t>(
                decoding_in[static_cast<size_t>(col)] & uint8_t{1});
        }
        logical_out[static_cast<size_t>(r)] = acc;
    }
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_LOGICAL_OBSERVABLES_HPP
