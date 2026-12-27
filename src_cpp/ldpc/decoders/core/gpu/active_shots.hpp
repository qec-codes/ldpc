// active_shots.hpp
//
// A borrowed device list of the shots that still need work, for any repair
// algorithm.
//
// An entry names the row of the original input and output; only the order of
// the list is compacted. The producer publishes each shot once and finishes on
// the consumer's stream before the consumer is launched.
#pragma once
#include <cstdint>
namespace ldpc::gpu {
struct ActiveShots {
    const unsigned* ids = nullptr;
    const unsigned* count = nullptr;
    // A compact queue owns its cursor alongside the list, outside solver
    // scratch admission. It is reset before every launch/replay.
    unsigned* cursor = nullptr;
    explicit operator bool() const noexcept { return ids != nullptr; }
};
} // namespace ldpc::gpu
