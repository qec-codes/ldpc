// decode_result.hpp
//
// Common decode output shape matching DecodeRequest. output holds the decoder's
// primary answer (physical correction or logical prediction); converged indicates
// the decoder's own syndrome proof, including whether a direct solve found
// the syndrome in H's column space; iterations is non-zero
// only for iterative decoders; logicals holds the optional logical-observable
// projection when computed separately from output.

#ifndef LDPC_DECODERS_CORE_DECODE_RESULT_HPP
#define LDPC_DECODERS_CORE_DECODE_RESULT_HPP

#include <cstdint>
#include <vector>

namespace ldpc {

struct DecodeResult {
    // Either the physical correction or the decoder's selected primary
    // output (see field conventions in the file banner).
    std::vector<uint8_t> output;
    // Optional logical-observable prediction derived from the output.
    std::vector<uint8_t> logicals;
    // Whether the decoder believes it satisfied the requested syndrome.
    bool converged = false;
    // Indicates whether `logicals` is populated.
    bool has_logicals = false;
    // Iteration count for iterative decoders (0 for non-iterative families).
    int iterations = 0;
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_DECODE_RESULT_HPP
