// repair_batch.hpp
//
// The host-only sizes of the queue of failed shots that CUDA LSD and OSD share.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ldpc::gpu {
struct RepairBatchPlan {
    std::size_t batch = 0, rows = 0, device_bytes = 0, pinned_bytes = 0;
    bool overlap = false;

    static std::size_t add(std::size_t a, std::size_t b) {
        if (b > std::numeric_limits<std::size_t>::max() - a)
            throw std::overflow_error("CUDA repair batch size overflow");
        return a + b;
    }
    static std::size_t multiply(std::size_t a, std::size_t b) {
        if (b && a > std::numeric_limits<std::size_t>::max() / b)
            throw std::overflow_error("CUDA repair batch size overflow");
        return a * b;
    }
    // The batch a pipeline plans when its caller names none, in queue rows of
    // failed shots, from the chunk in shots: twice the chunk, and never fewer
    // than 4,096, before one shared solve. A shot that fails hands one row, or
    // four under a resolved 'both' above two members, so the batch gathers the
    // failed rows of several chunks at ordinary failure rates. One repair launch
    // pays its slowest solve once, where immediate repair pays it once a chunk.
    // Zero (immediate repair) where twice the chunk exceeds the 65,535-row
    // ceiling.
    static std::size_t planned_batch(std::size_t chunk) {
        return chunk > 65535 / 2 ? 0 : std::max<std::size_t>(4096, 2 * chunk);
    }
    static RepairBatchPlan make(std::size_t batch, std::size_t chunk,
                                std::size_t depth, std::size_t checks,
                                std::size_t bits, std::size_t logicals,
                                std::size_t scalar_bytes, bool graph = false,
                                bool overlap = true) {
        if (!batch || batch > 65535 || !chunk || chunk > 65535 || (depth != 1 && depth != 2))
            throw std::invalid_argument("invalid CUDA repair batch geometry");
        // Published pending rows are below batch after each flush. With
        // overlap, one launched, uncollected flush holds batch more while
        // later chunks gather; a call of at most batch shots needs no such
        // row, as its only full flush launches once every shot is published.
        // Transport can already have depth complete BP chunks queued on the
        // compute stream. Round to whole repair batches so every full flush
        // and the final partial flush are contiguous, including after ring wrap.
        const auto need = add(multiply(overlap ? 2 : 1, batch), multiply(depth, chunk));
        const auto rows = multiply(add(need, batch - 1) / batch, batch);
        const auto row_bytes = add(add(sizeof(std::uint64_t), checks),
            multiply(bits, scalar_bytes));
        const auto result_bytes = multiply(batch, add(add(bits, logicals), 1));
        // Graph replay reads each transport slot's current original-shot base.
        // Its pinned source stays leased until that slot's result joins.
        const auto base_bytes = graph ? multiply(depth, sizeof(std::uint64_t)) : 0;
        const auto device_bytes = add(add(add(multiply(rows, row_bytes), sizeof(std::uint64_t)),
            result_bytes), base_bytes);
        const auto pinned_bytes = add(multiply(batch, add(add(sizeof(std::uint64_t),
            bits > logicals ? bits : logicals), 1)), base_bytes);
        (void)add(device_bytes, pinned_bytes);
        return {batch, rows, device_bytes, pinned_bytes, overlap};
    }
};
} // namespace ldpc::gpu
