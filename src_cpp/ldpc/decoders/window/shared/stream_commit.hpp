// shared/stream_commit.hpp
//
// WindowStreamCommit, what a stream returns when a window commits: the columns,
// their corrections, the change of the observables, whether each shot is still
// satisfied, and `final` on the last one. The CPU and CUDA streams share it.
//
// The values are copies and stay valid after the next commit. Extend the record
// together with both streams and the bindings.

#ifndef LDPC_DECODERS_WINDOW_SHARED_STREAM_COMMIT_HPP
#define LDPC_DECODERS_WINDOW_SHARED_STREAM_COMMIT_HPP
#include <cstddef>
#include <cstdint>
#include <vector>
namespace ldpc {
// One window's commitment of a live session over a finite plan.
struct WindowStreamCommit {
    std::size_t window = 0;
    std::vector<int> columns;
    std::vector<std::uint8_t> corrections, logical_delta, satisfied;
    bool final = false;
};

} // namespace ldpc

#endif  // LDPC_DECODERS_WINDOW_SHARED_STREAM_COMMIT_HPP
