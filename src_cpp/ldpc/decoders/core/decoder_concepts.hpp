// decoder_concepts.hpp
//
// C++20 concepts formalising the decoder contracts for generic composition
// layers. SyndromeDecoder<Decoder, T> requires that Decoder accepts
// DecodeRequest<T> and returns DecodeResult, allowing ensemble fan-out and
// pipeline stages to constrain their template parameters without inheriting from
// any base class. Add new concepts (BatchDecoder, SoftOutputDecoder, etc.) here
// only when a composition layer actually needs them, so contracts stay in sync
// with real usage.

#ifndef LDPC_DECODERS_CORE_DECODER_CONCEPTS_HPP
#define LDPC_DECODERS_CORE_DECODER_CONCEPTS_HPP

#include "decode_request.hpp"
#include "decode_result.hpp"

#include <concepts>

namespace ldpc {

// A decoder family can participate in shared wrappers if it accepts the
// common request shape and returns the common result type.
template <typename Decoder, typename T>
concept SyndromeDecoder = requires(Decoder decoder, const DecodeRequest<T>& request) {
    { decoder.decode(request) } -> std::same_as<DecodeResult>;
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_DECODER_CONCEPTS_HPP
