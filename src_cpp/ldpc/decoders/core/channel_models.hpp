// channel_models.hpp
//
// The channel of a DecodeRequest. BinarySymmetricChannel holds a flip
// probability for each bit, LlrChannel log-likelihood ratios of the caller.
// Both own their values. To add a model, define a struct, append it to
// ChannelModel and give every reader of a request its case.

#ifndef LDPC_DECODERS_CORE_CHANNEL_MODELS_HPP
#define LDPC_DECODERS_CORE_CHANNEL_MODELS_HPP

#include <variant>
#include <vector>

namespace ldpc {

template <typename T>
struct BinarySymmetricChannel {
    // Probability that each bit was flipped before syndrome extraction
    // (one entry per parity-check-matrix column).
    std::vector<T> probabilities;
};

template <typename T>
struct LlrChannel {
    // Log-likelihood ratio supplied directly by the caller or front-end
    // (llr = log(P(bit=0)/P(bit=1)); one entry per column).
    std::vector<T> llrs;
};

// The channel models that a decode request may carry.
template <typename T>
using ChannelModel = std::variant<BinarySymmetricChannel<T>, LlrChannel<T>>;

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_CHANNEL_MODELS_HPP
