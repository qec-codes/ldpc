// gpu/kernels/bp_vertical_device.cuh
//
// The vertical min-sum round on the device, one for every message format. The message of a check to a bit is the
// smallest magnitude of the row's other bits, with the parity of their signs. A round visits a row's bits in the order
// of their waves, so the other bits fall into two parts:
//
// - those the round has renewed already: one running minimum a row, joined as the bits are (bp_vertical_round);
// - those it has still to visit: one minimum an edge, over the row's later edges, which a walk of the waves backwards
//   leaves behind before the round (bp_vertical_suffixes).
//
// A message is the join of the two, so no round looks for a row's minima or scans a row.
//
// - A cell is a magnitude with the strict sign (value <= 0) in its top bit. bp_cell_join takes the smaller magnitude
//   and the product of the signs. Each edge has one cell: the round reads its suffix there and leaves its new message.
// - The cells lie in the order of the waves, so both walks read and write device memory in sequence, and what they
//   read out of sequence, a word pair a row, is small enough for shared memory. Keep it so: a cell of its own sector
//   an edge costs several times the arithmetic.
// - A row also keeps the parity of the round's strict hard decisions against the target. A bit's decision is final when
//   the round has visited it, so the convergence check reads one word a row.
// - The first round's suffixes are the priors' own, the same for every shot (BpDevicePlan::wave_first).

#pragma once
#include "bp_min_sum_device.cuh"
namespace ldpc::gpu {
template <class Code>
using BpCell = std::conditional_t<sizeof(Code) == 1, std::uint8_t,
               std::conditional_t<sizeof(Code) == 2, std::uint16_t,
               std::conditional_t<sizeof(Code) == 4, std::uint32_t, std::uint64_t>>>;
template <class Cell>
inline constexpr Cell bp_cell_sign = Cell(Cell(1) << (8 * sizeof(Cell) - 1));
template <class Cell>
LDPC_HOST_DEVICE constexpr Cell bp_cell_join(Cell a, Cell b) {
    constexpr Cell sign = bp_cell_sign<Cell>;
    const Cell x = a & Cell(~sign), y = b & Cell(~sign);
    return Cell((x < y ? x : y) | ((a ^ b) & sign));
}
template <class Code>
LDPC_HOST_DEVICE constexpr BpCell<Code> bp_cell(Code value) {
    using Cell = BpCell<Code>;
    constexpr Cell sign = bp_cell_sign<Cell>;
    if constexpr (std::is_floating_point_v<Code>)
        return Cell((std::bit_cast<Cell>(value) & Cell(~sign)) | (value <= Code(0) ? sign : Cell(0)));
    else
        return Cell((value < 0 ? -int(value) : int(value)) | (value <= 0 ? sign : Cell(0)));
}
// The join of no edge: no edge of a row is larger.
template <class Code>
inline constexpr BpCell<Code> bp_cell_none = bp_cell(std::numeric_limits<Code>::max());
// A row's state in a round, one load.
template <class Cell>
struct alignas(2 * sizeof(Cell)) BpVerticalRow {
    Cell renewed, odd;
};
constexpr std::size_t bp_vertical_row_bytes(int message_bits, std::size_t real_bytes) {
    return 2 * (message_bits ? std::size_t(message_bits) / 8 : real_bytes);
}
#ifdef __CUDACC__
// The rows at the start of a round: the target's sign, its parity, and nothing renewed. A row of a single edge starts
// from that edge's message instead.
template <class Code, class T>
__device__ __forceinline__ void bp_vertical_open(const BpDevicePlan<T>& p, BpVerticalRow<BpCell<Code>>* rows,
                                                 const unsigned char* syndrome, int lane, int width) {
    using Cell = BpCell<Code>;
    const BpMinSumArithmetic<Code, true, T> of{p};
    for (int r = lane; r < p.m; r += width) {
        const bool odd = syndrome[r] != 0;
        const Cell none = p.csr_ptr[r + 1] - p.csr_ptr[r] == 1 ? bp_cell(Code(of.single())) : bp_cell_none<Code>;
        rows[r] = {Cell(none ^ (odd ? bp_cell_sign<Cell> : Cell(0))), Cell(odd)};
    }
}
// Between two rounds: the waves backwards, each cell's message giving way to the join of its row's later ones. A wave's
// edges lie in different rows. The caller joins the round before and opens the rows after.
template <class Code, class T>
__device__ void bp_vertical_suffixes(const BpDevicePlan<T>& p, BpCell<Code>* cells, BpVerticalRow<BpCell<Code>>* rows,
                                     int lane, int width) {
    using Cell = BpCell<Code>;
    for (int r = lane; r < p.m; r += width) rows[r].renewed = bp_cell_none<Code>;
    bp_barrier(width);
    for (int w = p.waves; w > 0; --w) {
        const int end = p.wave_ptr[p.wave_begin[w + 1]];
        for (int k = p.wave_ptr[p.wave_begin[w]] + lane; k < end; k += width) {
            const int r = p.wave_rows[k];
            const Cell message = cells[k], later = rows[r].renewed;
            cells[k] = later;
            rows[r].renewed = bp_cell_join(later, message);
        }
        bp_barrier(width);
    }
}
// The model's first suffixes (BpDevicePlan::wave_first), written to `cells`.
template <class Code, class T>
__device__ void bp_vertical_prepare(const BpDevicePlan<T>& p, BpCell<Code>* cells, BpVerticalRow<BpCell<Code>>* rows,
                                    int lane, int width) {
    const BpMinSumArithmetic<Code, true, T> of{p};
    for (int j = lane; j < p.n; j += width)
        for (int k = p.wave_ptr[j]; k < p.wave_ptr[j + 1]; ++k) cells[k] = bp_cell(Code(of.prior(p.order[j])));
    bp_barrier(width);
    bp_vertical_suffixes<Code>(p, cells, rows, lane, width);
}
// The bit at place j of the order. Its new message to a check is its prior and the messages of its other checks, summed
// as prefix and suffix in the column's order. The edges stay in registers from the walk down to the walk up, at most
// kBpColumnWindow of them at once: a longer column goes in runs from its last edge, each run's prefixes summed again
// from the first edge, whose cells and rows the walk up has not reached.
template <class Code, bool Narrow, class T>
__device__ __forceinline__ void bp_vertical_bit(const BpDevicePlan<T>& p, const BpCell<Code>* suffixes,
                                                BpCell<Code>* cells, BpVerticalRow<BpCell<Code>>* rows, Code* posterior,
                                                int j) {
    using Cell = BpCell<Code>;
    const BpMinSumArithmetic<Code, Narrow, T> of{p};
    using Value = typename BpMinSumArithmetic<Code, Narrow, T>::Value;
    const int c = p.order[j], start = p.wave_ptr[j], end = p.wave_ptr[j + 1];
    const auto incoming = [&](int k, int r) {
        const Cell cell = bp_cell_join(rows[r].renewed, suffixes[k]), magnitude = cell & Cell(~bp_cell_sign<Cell>);
        if constexpr (std::is_floating_point_v<Code>)
            return of.message(std::bit_cast<Code>(magnitude), magnitude != cell);
        else return of.message(int(magnitude), magnitude != cell);
    };
    Value before[kBpColumnWindow], message[kBpColumnWindow], later = 0;
    Cell odd = 0;
    int top = end;
    do {
        const int low = max(start, top - kBpColumnWindow);
        Value sum = of.prior(c);
#pragma unroll 1  // fewer registers, so more blocks of a multiprocessor
        for (int k = start; k < low; ++k) sum = of.add_held(sum, incoming(k, p.wave_rows[k]));
#pragma unroll
        for (int i = 0; i < kBpColumnWindow; ++i)
            if (low + i < top) {
                before[i] = sum;
                message[i] = incoming(low + i, p.wave_rows[low + i]);
                sum = of.add_held(sum, message[i]);
            }
        if (top == end) {
            posterior[c] = Code(sum);
            odd = sum <= Value(0);
        }
#pragma unroll
        for (int i = kBpColumnWindow - 1; i >= 0; --i)
            if (low + i < top) {
                const Cell sent = bp_cell(Code(of.sent(before[i], later)));
                cells[low + i] = sent;
                auto& state = rows[p.wave_rows[low + i]];
                state = {bp_cell_join(state.renewed, sent), Cell(state.odd ^ odd)};
                later = of.add(later, message[i]);
            }
        top = low;
    } while (top > start);
}
// One round. first: the call's first, whose suffixes are the model's.
template <class Code, bool Narrow, class T>
__device__ void bp_vertical_round(const BpDevicePlan<T>& p, BpCell<Code>* cells, BpVerticalRow<BpCell<Code>>* rows,
                                  Code* posterior, int lane, int width, bool first) {
    const auto* const suffixes = first ? static_cast<const BpCell<Code>*>(p.wave_first) : cells;
    for (int w = 1; w <= p.waves; ++w) {
        for (int j = p.wave_begin[w] + lane; j < p.wave_begin[w + 1]; j += width)
            bp_vertical_bit<Code, Narrow>(p, suffixes, cells, rows, posterior, j);
        bp_barrier(width);
    }
}
// Whether a check this lane reads is unsatisfied by the round's hard decisions.
template <class Cell>
__device__ __forceinline__ bool bp_vertical_mismatch(const BpVerticalRow<Cell>* rows, int m, int lane, int width) {
    bool mismatch = false;
    for (int r = lane; r < m; r += width) mismatch |= rows[r].odd != 0;
    return mismatch;
}
#endif
}  // namespace ldpc::gpu
