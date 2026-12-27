// channel.hpp
//
// The host side of the integer channel input, shared by the native CUDA decoders and the Python bindings.
#pragma once
#include "../channel_llr.hpp"
#include <cmath>
#include <stdexcept>
#include <vector>
namespace ldpc::gpu {
// Matches the direct CPU fixed-point master channel before rank quantisation:
// original double distinctions, and a probability through the one clamped
// prior contract (channel_llr.hpp) evaluated in double.
template <class T>
std::vector<double> integer_master_channel(const std::vector<T>& values, bool probabilities) {
    std::vector<double> result;
    result.reserve(values.size());
    for (double value : values) {
        if (probabilities)
            value = bsc_prob_to_llr<double>(value);
        if (!std::isfinite(value))
            throw std::invalid_argument("channel requires finite LLR values");
        result.push_back(value);
    }
    return result;
}
} // namespace ldpc::gpu
