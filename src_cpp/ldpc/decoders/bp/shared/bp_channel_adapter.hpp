// bp_channel_adapter.hpp
//
// BpChannelInput<T>, a view of the priors that a BP constructor takes: a
// pointer to error probabilities or a pointer to LLRs, exactly one of them set.
//
// The view owns nothing. The decoder copies the values in its constructor, so
// the array must live only until that call returns.

#ifndef LDPC_DECODERS_BP_SHARED_BP_CHANNEL_ADAPTER_HPP
#define LDPC_DECODERS_BP_SHARED_BP_CHANNEL_ADAPTER_HPP

#include <vector>

namespace ldpc {

template <typename T>
struct BpChannelInput {
    // Exactly one of these pointers is expected to be non-null; the decoder
    // constructor rejects both-set and neither-set. Non-owning: see the
    // lifetime rule at the top of this file.
    const std::vector<T>* probabilities = nullptr;
    const std::vector<T>* llrs = nullptr;

    // Construct a BP input view from binary-symmetric crossover
    // probabilities (one P(bit flipped) entry per PCM column).
    static BpChannelInput from_probabilities(const std::vector<T>& probs) {
        return BpChannelInput{&probs, nullptr};
    }

    // Construct a BP input view from ready-made log-likelihood ratios
    // (llr = log(P(bit=0)/P(bit=1)); one entry per PCM column).
    static BpChannelInput from_llrs(const std::vector<T>& llrs_ref) {
        return BpChannelInput{nullptr, &llrs_ref};
    }
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_SHARED_BP_CHANNEL_ADAPTER_HPP
