// bp_row_pair_plan.hpp
//
// Decides which two rows of a serial-horizontal iteration may run as one fused
// step. A pair is two checks that are next to each other in the member's serial
// order and share no bit.
//
// Fusing changes no output bit, so a kernel is free to decline it. The scalar
// kernel (schedules/serial_horizontal_row_pair_kernel.tpp), which the member
// clones and the batch-one teams run, and the scalar cross-shot reference use
// the plan. The AVX2 and AVX-512 cross-shot kernels do not: their lanes already
// hold eight or sixteen shots, which mostly fills the dependency chain that the
// interleaving is for. The parity suites compare a fused scalar oracle with an
// unfused vector kernel directly.
//
// This is the only place that forms pairs. Plain integers and no instruction
// set, so that every kernel walks the same plan.

#ifndef LDPC_DECODERS_BP_CPU_BP_ROW_PAIR_PLAN_HPP
#define LDPC_DECODERS_BP_CPU_BP_ROW_PAIR_PLAN_HPP

#include <cstddef>
#include <vector>

namespace ldpc {
namespace bp {

// Why a fused pair (a, b) leaves the same bytes. Write cols(r) for the columns
// that row r lists and edges(r) for its CSR slots. The round touches, for a row
// r, only `decoding_llrs[cols(r)]` and `check_to_bit_msgs[edges(r)]` (pass 1
// reads both, pass 2 reads and writes both), the row's own min1/min2/parity
// accumulator and its own syndrome bit.
//
// - edges(a) and edges(b) are disjoint, because a and b are different rows of
//   one CSR and a permutation never repeats a row.
// - cols(a) and cols(b) are disjoint, because that is the pairing predicate.
//
// So neither row reads or overwrites what the other writes. The fused step
// interleaves the edges of the two rows and keeps each row's own edges in
// ascending CSR order in both passes, so every floating-point operation has the
// same operands in the same sequence, including the `magnitude <= min1` tie
// (the latest edge wins), the strict `v <= 0` sign rule and the in-place
// `posterior += new - old`.
//
// Why only adjacent rows. Fusing a with a later row would move that row in
// front of every row between them, and those need not commute with it. With
// adjacent rows the plan is a detail of execution: the declared order, its
// fingerprint and the member's identity stay as they are.
//
// Two ints per executed step: `plan[2 * s]` is the step's first row and
// `plan[2 * s + 1]` is its second row, or -1 when the step is a lone row.
inline constexpr int kSerialRowPairNone = -1;

// The two gates. A fused step costs a fixed amount more than a lone row (a second accumulator, six loop preambles
// instead of two, one data-dependent branch in the plan walk) and gains instruction-level parallelism on the
// 2 * min(degree) edges the rows scan together. So a pair needs at least kMinFusedRowDegree edges in both rows, and
// a plan is adopted only when the given fraction of its steps fuse. A declined plan keeps the plain loop and pays one
// hoisted branch a shot, which is why blunt thresholds are enough; member 0 of a generated ensemble, which walks the
// identity order, usually declines while its siblings fuse.
inline constexpr int kMinFusedRowDegree = 32;
inline constexpr int kAdoptedPairFractionNumerator = 3;
inline constexpr int kAdoptedPairFractionDenominator = 4;

// Greedy adjacent-pair pass over `order`, once for each (matrix, order) at construction: O(edge_count) time and one int
// a bit of scratch, with no conflict graph and no H*H^T. The incidence view is canonical (a column at most once a
// row), and a column that the two candidate rows share is a conflict, which the stamp scan rejects.
//
// `row_ptr` / `row_ind` is the scheduled axis's canonical incidence view (CSR
// for the horizontal checkwise iteration) and `opposite_count` sizes the stamp
// scratch (bit_count there). Every unit must name an opposite element at most
// once. `stamp_scratch` is caller-owned so a whole member
// set is planned with one allocation.
//
// Fills `plan_out` with the encoding above and returns the number of fused
// pairs. A return of 0 (either because nothing commutes or because too little
// of the iteration fuses to pay for the branch) leaves
// `plan_out` empty and means the caller must keep its plain row-at-a-time
// loop.
inline int build_serial_row_pair_plan(const int* row_ptr,
                                      const int* row_ind,
                                      const std::vector<int>& order,
                                      int opposite_count,
                                      std::vector<int>& stamp_scratch,
                                      std::vector<int>& plan_out) {
    plan_out.clear();
    const std::size_t unit_count = order.size();
    if (unit_count == 0 || row_ptr == nullptr) {
        return 0;
    }
    plan_out.reserve(unit_count * 2U);
    // -1 can never equal a token, and tokens ascend with `position`, so the
    // stamp array is cleared exactly once for the whole pass.
    stamp_scratch.assign(static_cast<std::size_t>(opposite_count), -1);

    int pair_count = 0;
    std::size_t position = 0;
    while (position < unit_count) {
        const int first = order[position];
        if (position + 1U >= unit_count) {
            plan_out.push_back(first);
            plan_out.push_back(kSerialRowPairNone);
            break;
        }
        const int second = order[position + 1U];
        const int token = static_cast<int>(position);
        const int first_begin = row_ptr[static_cast<std::size_t>(first)];
        const int first_end = row_ptr[static_cast<std::size_t>(first) + 1U];
        const int second_begin = row_ptr[static_cast<std::size_t>(second)];
        const int second_end = row_ptr[static_cast<std::size_t>(second) + 1U];
        // Degree gate first: it is O(1) and it also skips the O(degree) stamp
        // scan for the pairs it rejects.
        bool conflicts = (first_end - first_begin) < kMinFusedRowDegree ||
                         (second_end - second_begin) < kMinFusedRowDegree;
        if (!conflicts) {
            for (int slot = first_begin; slot < first_end; ++slot) {
                stamp_scratch[static_cast<std::size_t>(row_ind[slot])] = token;
            }
            for (int slot = second_begin; slot < second_end; ++slot) {
                if (stamp_scratch[static_cast<std::size_t>(row_ind[slot])] ==
                    token) {
                    conflicts = true;
                    break;
                }
            }
        }
        if (conflicts) {
            plan_out.push_back(first);
            plan_out.push_back(kSerialRowPairNone);
            position += 1U;
            continue;
        }
        plan_out.push_back(first);
        plan_out.push_back(second);
        position += 2U;
        ++pair_count;
    }
    // Homogeneity gate. `plan_out` holds two ints per step, so its size is
    // twice the step count.
    const std::size_t step_count = plan_out.size() / 2U;
    if (static_cast<std::size_t>(pair_count) *
            static_cast<std::size_t>(kAdoptedPairFractionDenominator) <
        step_count *
            static_cast<std::size_t>(kAdoptedPairFractionNumerator)) {
        plan_out.clear();
        plan_out.shrink_to_fit();
        return 0;
    }
    return pair_count;
}

}  // namespace bp
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_BP_ROW_PAIR_PLAN_HPP
