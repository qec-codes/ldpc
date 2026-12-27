// flat_batch_boundary.hpp
//
// run_nested_batch() turns a nested batch (one vector a shot) into the flat
// block that a cross-shot SIMD engine reads, and copies the flat result back.
// The serial-schedule ensemble and its two repair pipelines use it.
//
// Engines that address one row at a time (BpDecoder, BpOsdDecoder,
// BpLsdDecoder) take the nested rows directly through make_nested_syndrome_rows
// and allocate_nested_rows (flat_rows.hpp), without a copy.

#ifndef LDPC_DECODERS_CORE_DETAIL_FLAT_BATCH_BOUNDARY_HPP
#define LDPC_DECODERS_CORE_DETAIL_FLAT_BATCH_BOUNDARY_HPP

#include "flat_rows.hpp"
#include "scope_exit.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ldpc {
namespace detail {

// The order of the steps is the contract:
//
// 1. The caller's rows are allocated and zeroed first, because they are what
//    the caller sees when a shot raises.
// 2. The flat output is sized and zeroed before the guard below can publish it,
//    also when the engine raises before it writes.
// 3. The input is flattened once.
// 4. The scatter is armed as a scope guard before the engine runs, so every
//    exit publishes the block. An engine that raises zeroes the block on unwind
//    (ZeroRowsOnUnwind), and one that raises earlier leaves the zeros of step
//    2. A batch that raises therefore publishes zeros, never the bytes of an
//    earlier, larger call.
//
// `run(flat_syndromes, flat_out)` is the engine. It receives an output block
// that is already sized and zeroed, because the scatter guard below can
// publish it on any exit path; an engine that raises zeroes it on unwind,
// which is the zero the flat caller (who reaches the engine without passing
// here) depends on.
template <typename Run>
void run_nested_batch(const std::vector<std::vector<uint8_t>>& syndromes,
                      std::vector<std::vector<uint8_t>>& out,
                      size_t input_width,
                      size_t output_width,
                      OwnedRows& input_storage,
                      OwnedRows& output_storage,
                      Run&& run) {
    const size_t shots = syndromes.size();
    out.assign(shots, std::vector<uint8_t>(output_width, 0U));
    const MutableRowsView flat_out =
        output_storage.reset(shots, output_width, true);
    const SyndromeRowsView flat_syndromes =
        flatten_rows(syndromes, input_width, input_storage);
    const ScopeExit scatter_guard([flat_out, &out]() noexcept {
        scatter_rows(flat_out.read(), out);
    });
    run(flat_syndromes, flat_out);
}

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_DETAIL_FLAT_BATCH_BOUNDARY_HPP
