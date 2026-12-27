// serial_ensemble_span_stream.hpp
//
// The span stream: how a worker sends its shots through the lanes of a vector
// kernel, one member after another, and refills a lane when its shot is done.
// Every kernel over many shots uses this one source, for each width and scalar
// type. A traits object supplies what depends on the instruction set: the fill
// of the prior, the round bodies, the convergence test, the syndrome masks
// and the export.
//
// 1. The shots of a span wait in packing order and are taken first in, first
//    out. Never reorder them when seeding; a test compares the schedule
//    exactly.
// 2. After every complete round, each lane whose shot has finished (converged,
//    reached its cutoff or its max_iterations) takes the next waiting shot, in
//    ascending lane order. A lane that finds none leaves the active set.
// 3. The pass of a member ends when every lane is empty. Rounds run while lanes
//    empty are counted in tile_iterations.
// 4. The packing order balances the work.
//
// What is easy to break:
//
// - Rounds count from the start of a lane: `lane_round = global_round -
//   lane_start_round + 1` is the shot's own round. The published iterations,
//   max_iterations, the cutoff and admit_convergence_round all use it.
// - The cutoff of a shot is loaded into the lane, never reset there: it carries
//   what the earlier members found. Reset it only at the start of a span. A
//   reset on refill would give wrong results for correction_limit > 1.
// - Export a finished lane before the next prior overwrites it, and only those
//   lanes. All others are exported at the end of the pass.
// - There are three round bodies, chosen by C2bSource. Initial: every lane is
//   in its first round, and no message is loaded. Plain, the common one: no
//   lane is. Fresh: some lanes are, and a blend gives them +0.
// - Under the arrival rule (kScheduleArrival, the cohort only) a convergence
//   takes its shot's next ticket, and the K-th sets the shot's word to 0. A
//   later member skips the decided shot when it would bind it, with 0 rounds,
//   counted as bound and published. A member that proves the shot too late is
//   demoted after the join, before a finaliser reads any state.
//
// The symbols are explained in serial_ensemble_backend.hpp; kWidth is the
// number of shots a register holds (2, 4, 8, 16 or 32).

#ifndef LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_SPAN_STREAM_HPP
#define LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_SPAN_STREAM_HPP

#include "serial_ensemble_backend_internal.hpp"

#include "../../../core/error.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <exception>
#include <limits>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc::ensemble_simd::detail {

// The low `lane_count` bits without ever shifting by the width of the word.
// Width 32 is a live int16 cross-shot shape; `(1U << 32)` is undefined even
// though the result it intends is simply the whole word.
//
// `static`, by this header's own ISA linkage rule below: a bare `constexpr`
// function is implicitly inline with external linkage, so the copies this
// header contributes to differently-`-m`-flagged translation units would be
// one COMDAT symbol the linker folds arbitrarily.
[[nodiscard]] static constexpr uint32_t low_lane_bits(int lane_count) noexcept {
    return lane_count >= 32
               ? std::numeric_limits<uint32_t>::max()
               : (lane_count <= 0
                      ? uint32_t{0}
                      : (uint32_t{1} <<
                         static_cast<unsigned>(lane_count)) -
                            1U);
}

template <int kWidth>
using SpanDecisionBits =
    std::conditional_t<(kWidth <= 16), std::uint16_t, std::uint32_t>;

template <int kWidth, typename Scalar>
[[nodiscard]] static SpanDecisionBits<kWidth>* span_decision_bits(
    WorkerScratch<Scalar>& scratch) noexcept {
    if constexpr (kWidth <= 16) {
        return scratch.decision_bits.data();
    } else {
        static_assert(kWidth <= 32, "lane masks are uint32_t");
        return scratch.decision_bits_wide.data();
    }
}

template <int kWidth, typename Scalar>
[[nodiscard]] static const SpanDecisionBits<kWidth>* span_decision_bits(
    const WorkerScratch<Scalar>& scratch) noexcept {
    if constexpr (kWidth <= 16) {
        return scratch.decision_bits.data();
    } else {
        static_assert(kWidth <= 32, "lane masks are uint32_t");
        return scratch.decision_bits_wide.data();
    }
}

// The intrinsic-free half of the per-width traits: the syndrome-mask save and
// rewrite, the lane-list export and the begin_span seed scan are scalar
// bookkeeping in which width enters only as the lane stride, so they live here
// once; each traits object keeps a one-line forwarder.

// Reinstate the span's seed masks, which begin_span() captured for the whole
// span before any lane retired.
template <typename Scalar>
[[maybe_unused]] static void span_restore_syndrome_bits(
    const HorizontalBatchInput<Scalar>& input,
    WorkerScratch<Scalar>& scratch) {
    std::copy(scratch.syndrome_lane_seed.begin(),
              scratch.syndrome_lane_seed.begin() +
                  static_cast<std::ptrdiff_t>(input.check_count),
              scratch.syndrome_lane_bits.begin());
}

// Rewrite only the named lanes' syndrome bits, leaving every other lane's bit
// as it stands: a refilled lane brings a new shot's syndrome with it, and the
// lanes that did not move must keep theirs.
template <typename Scalar>
[[maybe_unused]] static void span_write_syndrome_bits(
    const HorizontalBatchInput<Scalar>& input,
    WorkerScratch<Scalar>& scratch,
    const size_t* lane_shot,
    uint32_t write_bits) {
    // Lane-major and branch-free: a boundary names one or two lanes, and a
    // lane's bits are one shot's syndrome read front to back, so each named
    // lane is one pass over the checks that the compiler vectorises; no
    // per-row lane loop and no branch on a syndrome bit, which is data the
    // predictor cannot learn. Locals first: the loop stores to
    // scratch.syndrome_lane_bits and a `const uint8_t*` may alias anything,
    // so the two are restrict-qualified (they are distinct arrays). This runs
    // once per refill boundary over every check.
    const size_t check_count = static_cast<size_t>(input.check_count);
    uint32_t* const __restrict lane_bits = scratch.syndrome_lane_bits.data();
    const std::uint8_t* const packed_rows = scratch.packed_syndromes.rows;

    if (packed_rows != nullptr) {
        const size_t packed_stride = scratch.packed_syndromes.stride;
        for (uint32_t remaining = write_bits; remaining != 0;
             remaining &= remaining - 1U) {
            const int lane = std::countr_zero(remaining);
            const uint32_t lane_bit = uint32_t{1} << static_cast<unsigned>(lane);
            const std::uint8_t* const __restrict shot_row =
                packed_rows + lane_shot[static_cast<size_t>(lane)] * packed_stride;
            for (size_t row = 0; row < check_count; ++row) {
                const uint32_t set =
                    (static_cast<uint32_t>(shot_row[row >> 3U]) >>
                     (static_cast<unsigned>(row) & 7U)) &
                    1U;
                lane_bits[row] = (lane_bits[row] & ~lane_bit) |
                                 (set << static_cast<unsigned>(lane));
            }
        }
        return;
    }

    const std::uint8_t* const syndromes = input.syndromes;
    const size_t syndrome_stride = input.syndrome_stride;
    for (uint32_t remaining = write_bits; remaining != 0;
         remaining &= remaining - 1U) {
        const int lane = std::countr_zero(remaining);
        const uint32_t lane_bit = uint32_t{1} << static_cast<unsigned>(lane);
        const std::uint8_t* const __restrict shot_row =
            syndromes + lane_shot[static_cast<size_t>(lane)] * syndrome_stride;
        for (size_t row = 0; row < check_count; ++row) {
            lane_bits[row] = (lane_bits[row] & ~lane_bit) |
                             (shot_row[row] != 0 ? lane_bit : uint32_t{0});
        }
    }
}

// The span's requested-syndrome seed: lane l of this span carries span_shots[l]
// for the whole span, so the mask each row starts every member pass from is a
// span constant and is captured once here.
template <int kWidth, typename Scalar>
static void span_seed_syndrome_bits(const HorizontalBatchInput<Scalar>& input,
                                    WorkerScratch<Scalar>& scratch,
                                    const size_t* span_shots,
                                    int span_size) {
    // Same hoist-and-split discipline as span_write_syndrome_bits().
    const int check_count = input.check_count;
    const int occupied = std::min(kWidth, span_size);
    uint32_t* const lane_seed = scratch.syndrome_lane_seed.data();
    const std::uint8_t* const packed_rows = scratch.packed_syndromes.rows;

    if (packed_rows != nullptr) {
        const size_t packed_stride = scratch.packed_syndromes.stride;
        for (int row = 0; row < check_count; ++row) {
            const size_t byte = static_cast<size_t>(row) >> 3U;
            const unsigned shift = static_cast<unsigned>(row) & 7U;
            uint32_t requested = 0;
            for (int lane = 0; lane < occupied; ++lane) {
                const size_t shot = span_shots[static_cast<size_t>(lane)];
                if (((packed_rows[shot * packed_stride + byte] >> shift) &
                     1U) != 0U) {
                    requested |= uint32_t{1} << static_cast<unsigned>(lane);
                }
            }
            lane_seed[static_cast<size_t>(row)] = requested;
        }
        return;
    }

    const std::uint8_t* const syndromes = input.syndromes;
    const size_t syndrome_stride = input.syndrome_stride;
    for (int row = 0; row < check_count; ++row) {
        uint32_t requested = 0;
        for (int lane = 0; lane < occupied; ++lane) {
            if (syndromes[span_shots[static_cast<size_t>(lane)] *
                              syndrome_stride +
                          static_cast<size_t>(row)] != 0) {
                requested |= uint32_t{1} << static_cast<unsigned>(lane);
            }
        }
        lane_seed[static_cast<size_t>(row)] = requested;
    }
}

// The integer half of the per-bit lane-bitmask convergence test (the per-ISA
// half is `build_decision_bits()`, one hard-decision lane mask per bit). Row
// parity is XOR over the canonical CSR edges, the requested syndrome seeds
// the accumulator, and a disagreeing row clears the lanes it disagrees on.
// Byte-exact by construction: `posterior <= 0` is a pure function of the bit,
// so hoisting it out of the edge loop changes no decision (the ordered `<= 0`
// admits both signed zeros); the `satisfied == 0` early exit is unchanged.
// `[[maybe_unused]] static` is the ISA linkage discipline: intrinsic-free
// and compiled into both per-ISA TUs under different `-m` flags, so it must
// not be one COMDAT symbol folded arbitrarily across them.
template <typename Scalar, typename DecisionBits>
[[maybe_unused]] static uint32_t span_convergence_fold(
    const HorizontalBatchInput<Scalar>& input,
    const DecisionBits* decision_bits,
    const uint32_t* syndrome_bits,
    uint32_t active_bits) {
    const int* const csr_ptr = input.csr_ptr;
    const int* const csr_ind = input.csr_ind;
    uint32_t satisfied = active_bits;
    for (int row = 0; row < input.check_count; ++row) {
        uint32_t mismatch = syndrome_bits[static_cast<size_t>(row)];
        const int end = csr_ptr[static_cast<size_t>(row + 1)];
        for (int edge = csr_ptr[static_cast<size_t>(row)]; edge < end;
             ++edge) {
            mismatch ^= static_cast<uint32_t>(
                decision_bits[static_cast<size_t>(
                    csr_ind[static_cast<size_t>(edge)])]);
        }
        satisfied &= ~mismatch;
        if (satisfied == 0) {
            return 0;
        }
    }
    return satisfied & active_bits;
}

// The incremental form of the same test. span_convergence_fold() re-derives
// every row's parity from every edge on every round, yet between two rounds
// only a handful of hard decisions flip. This record keeps each row's parity
// lane mask (the XOR of its columns' decision masks) across the rounds of one
// member pass, and the decision masks it was derived from: the first test of
// a pass builds it from the CSR, every later one compares the new decision
// masks with the kept ones (sixteen bits a step), folds only the bits whose
// mask changed (down their column) and then ORs `parity ^ syndrome` over the
// rows. The answer is the fold's answer
// bit for bit (`active & ~OR_row(mismatch)`, which is what the early-exit
// loop computes) for every lane, whatever the inactive lanes hold, because
// the parity invariant is kept for all lanes and they are masked at the end.
// The syndrome masks are read at test time, so a refill boundary's rewrite
// needs no hook here.
//
// Internal linkage, as SpanCutoffPolicy below: the record's implicit members
// are compiled into differently-flagged ISA units and must not be one COMDAT
// symbol. Its vectors are over element types isa_neutral_std.hpp shields, and
// the helpers use only non-template vector members and plain loops.
namespace {
// The longest column the fixed-degree lists below are built for.
constexpr int kSpanParityFixedDegreeMax = 8;

struct SpanParityState {
    std::vector<int> column_ptr;
    std::vector<int> column_row;
    // One slot past the rows: the sink a padded column list names, written
    // and never read.
    std::vector<uint32_t> parity;
    // The decision masks `parity` is the fold of.
    std::vector<uint16_t> previous;
    // The fixed-degree column lists, for a test that folds its changed bits
    // with no data-dependent loop: `fixed_degree` rows a bit, a shorter
    // column padded with the sink row (index check_count). `fixed_degree` is
    // the longest column, or zero when that is above
    // kSpanParityFixedDegreeMax and only the variable lists exist.
    std::vector<int> fixed_rows;
    int fixed_degree = 0;
    // The bits whose mask changed: scratch of one test, a few slots past the
    // bit count so an unconditional write needs no bound.
    std::vector<int> changed;
    // False until the first test of a member pass has rebuilt `parity`.
    bool valid = false;
};
}  // namespace

// The column lists (built once per traits object) and the record's storage.
template <typename Scalar>
[[maybe_unused]] static void span_parity_prepare(
    const HorizontalBatchInput<Scalar>& input, SpanParityState& state) {
    const size_t bits = static_cast<size_t>(input.bit_count);
    const size_t rows = static_cast<size_t>(input.check_count);
    if (state.column_ptr.size() == bits + 1U &&
        state.parity.size() == rows + 1U) {
        return;
    }
    const int* const csr_ptr = input.csr_ptr;
    const int* const csr_ind = input.csr_ind;
    const size_t edges = rows == 0 ? 0 : static_cast<size_t>(csr_ptr[rows]);
    state.column_ptr.assign(bits + 1U, 0);
    state.column_row.resize(edges);
    state.parity.resize(rows + 1U);
    state.previous.resize(bits);
    state.changed.resize(bits + 64U);
    for (size_t edge = 0; edge < edges; ++edge) {
        ++state.column_ptr[static_cast<size_t>(csr_ind[edge]) + 1U];
    }
    for (size_t bit = 0; bit < bits; ++bit) {
        state.column_ptr[bit + 1U] += state.column_ptr[bit];
    }
    // Fill each column through its own start, which the fill advances to the
    // next column's start; shifting the starts back down restores them.
    for (size_t row = 0; row < rows; ++row) {
        for (int edge = csr_ptr[row]; edge < csr_ptr[row + 1U]; ++edge) {
            const size_t bit = static_cast<size_t>(csr_ind[static_cast<size_t>(edge)]);
            state.column_row[static_cast<size_t>(state.column_ptr[bit]++)] =
                static_cast<int>(row);
        }
    }
    for (size_t bit = bits; bit > 0; --bit) {
        state.column_ptr[bit] = state.column_ptr[bit - 1U];
    }
    state.column_ptr[0] = 0;
    // The fixed-degree lists, when no column is too long for them.
    int longest = 0;
    for (size_t bit = 0; bit < bits; ++bit) {
        const int degree = state.column_ptr[bit + 1U] - state.column_ptr[bit];
        longest = degree > longest ? degree : longest;
    }
    state.fixed_degree = longest <= kSpanParityFixedDegreeMax ? longest : 0;
    state.fixed_rows.assign(
        bits * static_cast<size_t>(state.fixed_degree), static_cast<int>(rows));
    for (size_t bit = 0; state.fixed_degree != 0 && bit < bits; ++bit) {
        int* const list =
            state.fixed_rows.data() + bit * static_cast<size_t>(state.fixed_degree);
        const int begin = state.column_ptr[bit];
        const int degree = state.column_ptr[bit + 1U] - begin;
        for (int slot = 0; slot < degree; ++slot) {
            list[slot] = state.column_row[static_cast<size_t>(begin + slot)];
        }
    }
}

// The schedule-ordered CSR of one member pass. The member visits its rows in
// `schedule.order`, so the c2b store is laid out by schedule position (a
// row's edges are its contiguous slots, each row following the one before it
// in the order), and a round streams c2b sequentially. `ptr[position]` is the
// position's first edge slot, `row_of[position]` the check it visits, `ind`
// the columns in slot order; the dense AVX2 round reads the same columns from
// `input.csr_ind`, by check. The layout is private to the member pass (c2b is
// re-seeded at every begin_member) and every edge's arithmetic is unchanged.
template <typename Scalar>
[[maybe_unused]] static void span_build_schedule_csr(
    const HorizontalBatchInput<Scalar>& input,
    const MemberSchedule& schedule,
    std::vector<int>& ptr,
    std::vector<int>& row_of,
    std::vector<int>& ind) {
    const int rows = input.check_count;
    ptr.resize(static_cast<size_t>(rows) + 1U);
    row_of.resize(static_cast<size_t>(rows));
    ind.resize(static_cast<size_t>(
        rows == 0 ? 0 : input.csr_ptr[static_cast<size_t>(rows)]));
    int cursor = 0;
    for (int position = 0; position < rows; ++position) {
        const int row = schedule.order[static_cast<size_t>(position)];
        const int begin = input.csr_ptr[static_cast<size_t>(row)];
        const int stop = input.csr_ptr[static_cast<size_t>(row) + 1U];
        ptr[static_cast<size_t>(position)] = cursor;
        row_of[static_cast<size_t>(position)] = row;
        for (int edge = begin; edge < stop; ++edge) {
            ind[static_cast<size_t>(cursor++)] =
                input.csr_ind[static_cast<size_t>(edge)];
        }
    }
    ptr[static_cast<size_t>(rows)] = cursor;
}

// The first test of a member pass: every row's parity from the CSR.
template <typename Scalar>
[[maybe_unused]] static void span_parity_rebuild(
    const HorizontalBatchInput<Scalar>& input,
    SpanParityState& state,
    const uint16_t* decision_bits) {
    const int* const csr_ptr = input.csr_ptr;
    const int* const csr_ind = input.csr_ind;
    uint32_t* const parity = state.parity.data();
    const int check_count = input.check_count;
    for (int row = 0; row < check_count; ++row) {
        uint32_t accumulator = 0;
        const int end = csr_ptr[static_cast<size_t>(row + 1)];
        for (int edge = csr_ptr[static_cast<size_t>(row)]; edge < end; ++edge) {
            accumulator ^= static_cast<uint32_t>(
                decision_bits[static_cast<size_t>(csr_ind[static_cast<size_t>(edge)])]);
        }
        parity[static_cast<size_t>(row)] = accumulator;
    }
    uint16_t* const previous = state.previous.data();
    const size_t bits = static_cast<size_t>(input.bit_count);
    for (size_t bit = 0; bit < bits; ++bit) {
        previous[bit] = decision_bits[bit];
    }
    state.valid = true;
}

// Fold the bits whose decision mask changed since the last test, then the
// test.
[[maybe_unused]] static uint32_t span_parity_test(SpanParityState& state,
                                                  const uint16_t* decision_bits,
                                                  int bit_count,
                                                  const uint32_t* syndrome_bits,
                                                  int check_count,
                                                  uint32_t active_bits) {
    uint32_t* const parity = state.parity.data();
    const int* const column_ptr = state.column_ptr.data();
    const int* const column_row = state.column_row.data();
    uint16_t* const previous = state.previous.data();
    const size_t bits = static_cast<size_t>(bit_count);
    const auto fold_bit = [&](size_t bit) {
        const uint32_t flip = static_cast<uint32_t>(decision_bits[bit]) ^
                              static_cast<uint32_t>(previous[bit]);
        if (flip == 0U) {
            return;
        }
        previous[bit] = decision_bits[bit];
        const int end = column_ptr[bit + 1U];
        for (int slot = column_ptr[bit]; slot < end; ++slot) {
            parity[static_cast<size_t>(column_row[static_cast<size_t>(slot)])] ^= flip;
        }
    };
    constexpr size_t kStep = 16;
    size_t base = 0;
    for (; base + kStep <= bits; base += kStep) {
        uint32_t any = 0;
        for (size_t offset = 0; offset < kStep; ++offset) {
            any |= static_cast<uint32_t>(decision_bits[base + offset]) ^
                   static_cast<uint32_t>(previous[base + offset]);
        }
        if (any == 0U) {
            continue;
        }
        for (size_t offset = 0; offset < kStep; ++offset) {
            fold_bit(base + offset);
        }
    }
    for (; base < bits; ++base) {
        fold_bit(base);
    }
    uint32_t mismatch = 0;
    for (int row = 0; row < check_count; ++row) {
        mismatch |= parity[static_cast<size_t>(row)] ^
                    syndrome_bits[static_cast<size_t>(row)];
    }
    return active_bits & ~mismatch;
}

#if defined(__AVX2__)
// The incremental parity test (span_parity_test(), the same answer) with the
// two data-dependent loops taken out. Which decision masks changed is data the
// branch predictor cannot learn, and the shared form branches on it three
// times: a block of sixteen bits, a bit, and a column of a length that varies.
// Here
//   * thirty-two masks a step are compared in two registers and the outcome
//     is one bit a mask (PACKSSWB keeps its halves apart, hence the permute);
//   * up to four changed bits of a step are appended to a list with no
//     branch (the write is unconditional and the cursor moves by the test's
//     outcome); a step with more, which is rare, appends the rest in a loop;
//   * the list is folded through the fixed-degree column lists
//     (SpanParityState::fixed_rows), whose padding names the sink slot, so
//     the fold of a bit is a loop of one length for every bit.
// A matrix with a column longer than those lists allow keeps the variable
// column walk. For the AVX2 objects (width 4, 8 and 16: uint16 decision
// masks); `static`, the ISA linkage discipline of this header.
[[maybe_unused]] static uint32_t span_parity_test_avx2(
    SpanParityState& state,
    const uint16_t* decision_bits,
    int bit_count,
    const uint32_t* syndrome_bits,
    int check_count,
    uint32_t active_bits) {
    uint32_t* const parity = state.parity.data();
    uint16_t* const previous = state.previous.data();
    int* const changed = state.changed.data();
    const size_t bits = static_cast<size_t>(bit_count);
    size_t count = 0;
    size_t base = 0;
    for (; base + 32 <= bits; base += 32) {
        const __m256i same_low = _mm256_cmpeq_epi16(
            _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(decision_bits + base)),
            _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(previous + base)));
        const __m256i same_high = _mm256_cmpeq_epi16(
            _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(decision_bits + base + 16)),
            _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(previous + base + 16)));
        uint32_t differ = ~static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_permute4x64_epi64(_mm256_packs_epi16(same_low, same_high),
                                     0xD8)));
        for (int step = 0; step < 4; ++step) {
            // The guard bit makes the count 32 for an empty word: an index
            // one step past this one, written and not kept.
            changed[count] = static_cast<int>(base) +
                             __builtin_ctzll(static_cast<uint64_t>(differ) |
                                             (uint64_t{1} << 32U));
            count += differ != 0U ? 1U : 0U;
            differ &= differ - 1U;
        }
        while (differ != 0U) {
            changed[count++] =
                static_cast<int>(base) + __builtin_ctz(differ);
            differ &= differ - 1U;
        }
    }
    for (; base < bits; ++base) {
        changed[count] = static_cast<int>(base);
        count += decision_bits[base] != previous[base] ? 1U : 0U;
    }
    const size_t degree = static_cast<size_t>(state.fixed_degree);
    if (degree != 0) {
        const int* const fixed_rows = state.fixed_rows.data();
        for (size_t index = 0; index < count; ++index) {
            const size_t bit = static_cast<size_t>(changed[index]);
            const uint32_t flip = static_cast<uint32_t>(decision_bits[bit]) ^
                                  static_cast<uint32_t>(previous[bit]);
            previous[bit] = decision_bits[bit];
            const int* const rows = fixed_rows + bit * degree;
            for (size_t slot = 0; slot < degree; ++slot) {
                parity[static_cast<size_t>(rows[slot])] ^= flip;
            }
        }
    } else {
        const int* const column_ptr = state.column_ptr.data();
        const int* const column_row = state.column_row.data();
        for (size_t index = 0; index < count; ++index) {
            const size_t bit = static_cast<size_t>(changed[index]);
            const uint32_t flip = static_cast<uint32_t>(decision_bits[bit]) ^
                                  static_cast<uint32_t>(previous[bit]);
            previous[bit] = decision_bits[bit];
            const int end = column_ptr[bit + 1U];
            for (int slot = column_ptr[bit]; slot < end; ++slot) {
                parity[static_cast<size_t>(column_row[static_cast<size_t>(slot)])] ^= flip;
            }
        }
    }
    uint32_t mismatch = 0;
    for (int row = 0; row < check_count; ++row) {
        mismatch |= parity[static_cast<size_t>(row)] ^
                    syndrome_bits[static_cast<size_t>(row)];
    }
    return active_bits & ~mismatch;
}
#endif  // __AVX2__

// One FNV-1a fold of a 32-bit word, for the debug-build frozen-lane
// witnesses. `[[maybe_unused]] static`: ISA linkage discipline, as above.
[[maybe_unused]] static uint64_t span_fold_fnv1a_u32(uint64_t hash,
                                                     uint32_t bits) {
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
        hash ^= static_cast<uint64_t>((bits >> shift) & 0xffU);
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

#ifndef NDEBUG
// The debug-build witness that the inactive lanes of a horizontal cross-shot
// tile keep their bit pattern: one fold over the raw image of every lane from
// `lane_count` up, of the posterior and of the check-to-bit messages. A double
// folds both halves, low first, so a changed sign bit or NaN payload in either
// half is caught. `static`: ISA linkage discipline, as above.
template <typename Scalar, int Width>
[[maybe_unused]] static uint64_t span_frozen_lane_checksum(
    const WorkerScratch<Scalar>& scratch, int bit_count, int edge_count, int lane_count) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    const auto fold_lane_tail = [&hash, lane_count](const Scalar* base, int count) {
        for (int index = 0; index < count; ++index) {
            for (int lane = lane_count; lane < Width; ++lane) {
                const Scalar value = base[static_cast<size_t>(index) * Width + static_cast<size_t>(lane)];
                if constexpr (sizeof(Scalar) == sizeof(uint64_t)) {
                    const auto bits = std::bit_cast<uint64_t>(value);
                    hash = span_fold_fnv1a_u32(hash, static_cast<uint32_t>(bits));
                    hash = span_fold_fnv1a_u32(hash, static_cast<uint32_t>(bits >> 32U));
                } else {
                    hash = span_fold_fnv1a_u32(hash, std::bit_cast<uint32_t>(value));
                }
            }
        }
    };
    fold_lane_tail(scratch.posterior.data(), bit_count);
    fold_lane_tail(scratch.c2b.data(), edge_count);
    return hash;
}
#endif

// The lanes named by `lane_bits`, in ascending index, into `lanes`; returns
// how many. The exports below walk this list, so a boundary that retires
// several lanes reads each bit's lane vector once for all of them.
[[maybe_unused]] static int span_lane_list(uint32_t lane_bits,
                                           int* lanes) noexcept {
    int count = 0;
    for (; lane_bits != 0; lane_bits &= lane_bits - 1U) {
        lanes[count++] = std::countr_zero(lane_bits);
    }
    return count;
}

// The SECS hook of a cross-shot lane: its member's deficits at round s, read in
// place from the lane-contiguous tile, into its shot's sums
// (HorizontalBatchOutput::secs_sums). Member-major, a shot's members run on one
// worker and the adds are plain. Under the asynchronous cohort they run on
// different streams, so each non-zero deficit is added atomically; integer
// addition does not depend on the order, so the sums are the same.
template <int kWidth, typename Input, typename Scalar>
static void span_secs_lane(const Input& input, HorizontalBatchOutput<Scalar>& output,
                           const WorkerScratch<Scalar>& scratch, int lane, size_t shot) {
    const size_t bits = static_cast<size_t>(input.bit_count);
    std::int32_t* const sums = output.secs_sums + shot * bits;
    const Scalar* const posterior = scratch.posterior.data() + static_cast<size_t>(lane);
    if ((input.schedule_flags & kScheduleAsyncCohort) == 0) {
        ensemble_detail::secs_add_deficits(sums, posterior, input.channel_llrs, bits, kWidth,
                                           output.secs_fraction);
        return;
    }
    for (size_t bit = 0; bit < bits; ++bit) {
        const int deficit = ensemble_detail::secs_lane_deficit(
            posterior[bit * kWidth], input.channel_llrs[bit], output.secs_fraction);
        if (deficit != 0)
            std::atomic_ref<std::int32_t>(sums[bit]).fetch_add(deficit, std::memory_order_relaxed);
    }
}

// The round-minimum fold of one completed round of member 0 or 1
// (kScheduleRoundMinimumHistory) into the worker's [bit][lane] history tile:
// the rule core/llr_history.hpp states. A lane's first round (`fresh_bits`)
// copies, every later round keeps `P < h ? P : h`, and the held value wins a
// tie and an unordered pair. It is spelled out here because this header's
// helpers are `static` (ISA linkage) and that one is not. A full tile (every
// lane bound at member start, so every lane's plane holds a copy) folds as
// one contiguous loop, which lowers to vminps/vminpd with the posterior as
// the first operand (MINPS/MINPD return their second operand unless the
// first is strictly smaller, the same rule) and then copies the lanes this
// round seeded; a lane retired since still holds the posterior its plane
// already took, so the loop leaves it unchanged. A partial tile walks its
// active lanes only: a never-bound lane holds tail poison or nothing, and
// its plane is neither written nor read.
template <int kWidth, typename Scalar>
static void span_history_round(const Scalar* posterior,
                               Scalar* history,
                               size_t bit_count,
                               uint32_t active_bits,
                               uint32_t fresh_bits,
                               bool full_tile) noexcept {
    constexpr size_t kLanes = static_cast<size_t>(kWidth);
    if (full_tile) {
        const size_t count = bit_count * kLanes;
        if (fresh_bits == low_lane_bits(kWidth)) {
            std::copy_n(posterior, count, history);
            return;
        }
        for (size_t index = 0; index < count; ++index) {
            const Scalar value = posterior[index];
            history[index] = value < history[index] ? value : history[index];
        }
        active_bits = fresh_bits;
    }
    for (uint32_t rest = active_bits; rest != 0; rest &= rest - 1U) {
        const size_t lane = static_cast<size_t>(std::countr_zero(rest));
        const bool first = ((fresh_bits >> lane) & 1U) != 0U;
        for (size_t bit = 0; bit < bit_count; ++bit) {
            const Scalar value = posterior[bit * kLanes + lane];
            Scalar& held = history[bit * kLanes + lane];
            held = first || value < held ? value : held;
        }
    }
}

// The compact export of the lanes named by `lane_bits`: a refill boundary's
// retiring lanes, or every occupied lane at pass end, in one pass over the
// bits however many lanes are named. The SIMD comparison already rebuilt one
// decision lane mask per bit, so a hard row is extraction of
// the vector result, and a bit no named lane
// decided costs one test. Finiteness (the exponent field, an integer test that
// reads the tail lanes' poison without raising a floating-point flag) and the
// int16 saturation count accumulate per lane in bit order over every lane of
// the tile, a fixed trip count; only the named lanes are read back. A failed
// lane's retained row comes from the same lane-contiguous loads as the dense
// exporter, and each packed row is owned by exactly one (shot, member) writer
// under both member-major and async partitions. A row is retained only for a
// lane that ran max_iterations without converging: a lane the shot's cutoff
// retired earlier belongs to a shot with K candidates, whose aggregate is never
// formed.
template <int kWidth, typename Scalar>
static void span_export_compact_lanes(
    const HorizontalBatchInput<Scalar>& input,
    HorizontalBatchOutput<Scalar>& output,
    const WorkerScratch<Scalar>& scratch,
    const size_t* lane_shot,
    uint32_t lane_bits,
    int member_id) {
    constexpr size_t kLanes = static_cast<size_t>(kWidth);
    const size_t bit_count = static_cast<size_t>(input.bit_count);
    // Indexed by lane; the kept posterior rows by their position in the list.
    size_t state[kLanes] = {};
    uint8_t* hard_row[kLanes] = {};
    size_t keep_lane[kLanes];
    size_t keep_base[kLanes];
    size_t keep_count = 0;
    for (uint32_t rest = lane_bits; rest != 0; rest &= rest - 1U) {
        const size_t lane = static_cast<size_t>(std::countr_zero(rest));
        const size_t shot = lane_shot[lane];
        state[lane] = output.state_index(shot, member_id, input.member_count);
        hard_row[lane] = output.hard_row_stride == 0
                             ? nullptr
                             : output.hard_decisions.data() +
                                   output.hard_index(shot, member_id,
                                                     input.member_count);
        if (hard_row[lane] != nullptr) {
            std::fill(hard_row[lane], hard_row[lane] + output.hard_row_stride,
                      uint8_t{0});
        }
        if (static_cast<size_t>(member_id) < output.posterior_member_count &&
            output.converged[state[lane]] == 0U &&
            output.iterations[state[lane]] >= input.max_iterations) {
            keep_lane[keep_count] = lane;
            keep_base[keep_count] =
                output.kept_row_index(shot, member_id, input.bit_count);
            ++keep_count;
        }
    }
    if (output.hard_row_stride != 0) {
        const auto* const decisions = span_decision_bits<kWidth>(scratch);
        // Hard decisions are sparse: skip a block of 16 bits none of whose
        // masks names an exported lane with one OR-reduction.
        constexpr size_t kBlock = 16;
        size_t vector_end = 0;
#if defined(__AVX2__) && !defined(__AVX512F__)
        // AVX2, at most eight lanes: 32 bits a step. The masks' low bytes
        // (every lane bit) packed in bit order are one vector; a step no
        // named lane decided is skipped with one test, and a named lane's
        // 32 hard bits are that vector shifted so the lane's bit is each
        // byte's top bit, then VPMOVMSKB: the row's next four bytes.
        if constexpr (kWidth <= 8) {
            vector_end = bit_count & ~size_t{31};
            const __m256i low_bytes = _mm256_set1_epi16(0x00ff);
            const __m256i named =
                _mm256_set1_epi8(static_cast<char>(lane_bits & 0xffU));
            __m128i shift[kLanes];
            for (uint32_t rest = lane_bits; rest != 0; rest &= rest - 1U) {
                const int lane = std::countr_zero(rest);
                shift[static_cast<size_t>(lane)] = _mm_cvtsi32_si128(7 - lane);
            }
            for (size_t base = 0; base < vector_end; base += 32) {
                const __m256i words_a = _mm256_and_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                        decisions + base)),
                    low_bytes);
                const __m256i words_b = _mm256_and_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                        decisions + base + 16)),
                    low_bytes);
                const __m256i masks = _mm256_permute4x64_epi64(
                    _mm256_packus_epi16(words_a, words_b), 0xD8);
                if (_mm256_testz_si256(masks, named)) {
                    continue;
                }
                for (uint32_t rest = lane_bits; rest != 0; rest &= rest - 1U) {
                    const size_t lane =
                        static_cast<size_t>(std::countr_zero(rest));
                    const uint32_t row_bits = static_cast<uint32_t>(
                        _mm256_movemask_epi8(
                            _mm256_sll_epi16(masks, shift[lane])));
                    // The row was cleared above and this step owns its four
                    // bytes: a plain store.
                    __builtin_memcpy(hard_row[lane] + (base >> 3U), &row_bits,
                                     sizeof(row_bits));
                }
            }
        }
#endif
        for (size_t base = vector_end; base < bit_count; base += kBlock) {
            const size_t stop = base + kBlock < bit_count ? base + kBlock : bit_count;
            if (stop - base == kBlock) {
                uint32_t any = 0;
                for (size_t j = 0; j < kBlock; ++j) {
                    any |= static_cast<uint32_t>(decisions[base + j]);
                }
                if ((any & lane_bits) == 0U) {
                    continue;
                }
            }
            for (size_t bit = base; bit < stop; ++bit) {
                for (uint32_t set = static_cast<uint32_t>(decisions[bit]) & lane_bits;
                     set != 0; set &= set - 1U) {
                    hard_row[static_cast<size_t>(std::countr_zero(set))]
                            [bit >> 3U] |= static_cast<uint8_t>(
                        uint8_t{1} << static_cast<unsigned>(bit & 7U));
                }
            }
        }
    }
    const Scalar* const posterior = scratch.posterior.data();
    // Floating point: whether any bit's posterior is not finite. int16: how
    // many bits sit at the format's magnitude ceiling.
    uint32_t flagged[kLanes] = {};
    if constexpr (std::is_floating_point_v<Scalar>) {
        // Every bound lane runs at least one round before it is exported, and
        // the export follows the convergence test of the round its lanes retired
        // in, so the last decision pass read exactly this posterior. A zero-round
        // budget exports before any round: the tile is scanned.
        if (scratch.lane_nonfinite_valid && input.max_iterations > 0) {
            // The decision pass's own reading of this posterior.
            for (size_t lane = 0; lane < kLanes; ++lane) {
                flagged[lane] = (scratch.lane_nonfinite >> lane) & 1U;
            }
        } else {
            using Word = std::conditional_t<sizeof(Scalar) == sizeof(uint32_t),
                                            uint32_t, uint64_t>;
            constexpr Word kExponent = static_cast<Word>(
                sizeof(Scalar) == sizeof(uint32_t) ? 0x7f800000ULL
                                                   : 0x7ff0000000000000ULL);
            for (size_t bit = 0; bit < bit_count; ++bit) {
                const Scalar* const row = posterior + bit * kLanes;
                for (size_t lane = 0; lane < kLanes; ++lane) {
                    flagged[lane] |=
                        (std::bit_cast<Word>(row[lane]) & kExponent) == kExponent
                            ? 1U
                            : 0U;
                }
            }
        }
    } else if (!output.posterior_saturations.empty()) {
        for (size_t bit = 0; bit < bit_count; ++bit) {
            const Scalar* const row = posterior + bit * kLanes;
            for (size_t lane = 0; lane < kLanes; ++lane) {
                flagged[lane] +=
                    row[lane] == static_cast<Scalar>(kFixedPointMagnitudeMax) ||
                            row[lane] == static_cast<Scalar>(
                                             -kFixedPointMagnitudeMax)
                        ? 1U
                        : 0U;
            }
        }
    }
    // Under kScheduleRoundMinimumHistory a kept row of member 0 or 1 is its
    // round-minimum plane: the row the first-two row reads. Where the payload
    // runs past the members (ensemble_detail::kFinalPosteriorTailRows), the
    // member's final posterior is kept too, at row member_count + member_id,
    // for the final first-two and all-member rows. Finiteness above stays the
    // posterior's.
    const bool plane =
        (input.schedule_flags & kScheduleRoundMinimumHistory) != 0U &&
        member_id < 2;
    const Scalar* const kept = plane ? scratch.history.data() : posterior;
    // The kept rows in one bit-major pass: each bit's row of
    // the tile is read once for every kept lane.
    const auto keep = [&](const Scalar* tile, const size_t* base) {
        Scalar* out[kLanes];
        for (size_t index = 0; index < keep_count; ++index) {
            out[index] = output.posterior_llrs.data() + base[index];
        }
        for (size_t bit = 0; bit < bit_count; ++bit) {
            const Scalar* const row = tile + bit * kLanes;
            for (size_t index = 0; index < keep_count; ++index) {
                out[index][bit] = row[keep_lane[index]];
            }
        }
    };
    if (keep_count != 0) {
        keep(kept, keep_base);
        if (plane && output.posterior_member_count >=
                         static_cast<size_t>(input.member_count) +
                             ensemble_detail::kFinalPosteriorTailRows) {
            size_t tail_base[kLanes];
            for (size_t index = 0; index < keep_count; ++index) {
                tail_base[index] = output.posterior_index(
                    lane_shot[keep_lane[index]], input.member_count + member_id,
                    input.bit_count);
            }
            keep(posterior, tail_base);
        }
    }
    for (uint32_t rest = lane_bits; rest != 0; rest &= rest - 1U) {
        const size_t lane = static_cast<size_t>(std::countr_zero(rest));
        if constexpr (std::is_floating_point_v<Scalar>) {
            output.posterior_finite[state[lane]] = flagged[lane] == 0U ? 1U : 0U;
        } else {
            output.posterior_finite[state[lane]] = 1U;
        }
        if (!output.posterior_saturations.empty()) {
            output.posterior_saturations[state[lane]] =
                std::is_floating_point_v<Scalar> ? 0U : flagged[lane];
        }
    }
}

// Verification-only per-round trajectory trace. LDPC_ENSEMBLE_SPAN_TRACE is
// never defined by the library build; only
// tests/cpp/serial_ensemble_async_cohort.cpp defines it, for its own
// instantiations, to compare the executor's per-(shot, member) round
// trajectory against the member-major route's round for round (the production ABI
// publishes terminal state only). Undefined, every hook compiles away;
// defined, the driver emits one event per active lane per complete round.
// The sink is thread_local (streams run concurrently); a traits factory
// installs one per worker inside the team.
#ifdef LDPC_ENSEMBLE_SPAN_TRACE
struct SpanRoundTraceEvent {
    int member = 0;
    size_t shot = 0;
    int lane_round = 0;
    float state = 0.0F;
};

inline std::vector<SpanRoundTraceEvent>*& span_round_trace_sink() {
    static thread_local std::vector<SpanRoundTraceEvent>* sink = nullptr;
    return sink;
}

// Only traits objects that opt in are traced, so a trace build can still
// instantiate this template with the ordinary and synthetic traits.
template <typename Traits>
concept SpanTraceableTraits = requires(const Traits& traits, int lane) {
    { traits.trace_lane_state(lane) } -> std::convertible_to<float>;
};
#endif

// The hook itself. An empty inline body when the macro is undefined (no
// sink, no branch, no state) and a `if constexpr` opt-in when it is defined.
template <typename Traits>
inline void span_round_trace([[maybe_unused]] const Traits& traits,
                             [[maybe_unused]] int member,
                             [[maybe_unused]] size_t shot,
                             [[maybe_unused]] int lane_round,
                             [[maybe_unused]] int lane) {
#ifdef LDPC_ENSEMBLE_SPAN_TRACE
    if constexpr (SpanTraceableTraits<Traits>) {
        if (span_round_trace_sink() != nullptr) {
            span_round_trace_sink()->push_back(SpanRoundTraceEvent{
                member, shot, lane_round, traits.trace_lane_state(lane)});
        }
    }
#endif
}

#include "serial_ensemble_span_cutoffs.inc"

// One worker's span: `span_size` compacted shots in packing order, streamed
// through `Traits::kWidth` lanes for every member in turn. `refill == false`
// is the Packed tile schedule when the caller hands it one tile at a time
// (no re-seeding; a lane binds to one shot for the whole pass; every lane
// exports at pass end through the vectorised loop).
//
// The traits object must provide:
//   static constexpr int kWidth
//   void begin_member(int member, uint32_t occupied_bits)
//        fill every lane with the shared prior (tail handling is the TU's)
//   void restore_syndrome_bits()
//        reinstate the packed syndrome masks for the span's head binding
//   void write_syndrome_bits(const size_t* lane_shot, uint32_t write_bits)
//        O(check_count) rewrite of the named lanes' bits
//   void run_round(uint32_t active_bits, uint32_t fresh_bits, C2bSource)
//   uint32_t convergence_bits(uint32_t active_bits)
//   void seed_posterior(uint32_t fresh_bits)
//        one vectorised pass: blend the prior into the fresh lanes only
//   void secs_lane(int lane, size_t shot)   [span_secs_lane]
//   void export_lanes(const size_t* lane_shot, uint32_t lane_bits, int member)
//        the named lanes' rows, one pass over the bits for all of them
//   void verify_retained_lanes(uint32_t occupied_bits)   [debug only]
//
// `member_slot_begin`/`member_slot_end` bound the member passes this call
// runs, in member_processing_order slots (the whole range member-major;
// exactly one slot for the asynchronous cohort). `cutoff` is the policy that
// owns the K-smallest state (SpanCutoffPolicy / AsyncCohortCutoffPolicy).
// `history`, non-null under kScheduleRoundMinimumHistory, is the worker's
// scratch: members 0 and 1 fold every completed round into its history tile
// (span_history_round()).
template <typename Traits, typename Cutoff>
void run_span_stream(const HorizontalBatchInput<typename Traits::Scalar>& input,
                     HorizontalBatchOutput<typename Traits::Scalar>& output,
                     Traits& traits,
                     const size_t* span_shots,
                     int span_size,
                     bool refill,
                     Cutoff cutoff,
                     int member_slot_begin,
                     int member_slot_end,
                     TileMetrics* metrics,
                     WorkerScratch<typename Traits::Scalar>* history = nullptr) {
    constexpr int kWidth = Traits::kWidth;
    if (span_size <= 0) {
        return;
    }
    const int occupied = std::min(kWidth, span_size);
    // A lane outside this set is never occupied for the whole span: lanes are
    // seeded in ascending index from the head of the queue, so a lane that
    // takes no shot at member start can take none later either. It keeps what
    // the seeding left in it for the entire span, as a tail lane does.
    static_assert(Traits::kWidth > 0 && Traits::kWidth <= 32,
                  "lane masks are uint32_t");
    const uint32_t occupied_bits = low_lane_bits(occupied);
    const int max_iterations = input.max_iterations;

    cutoff.begin_span(span_size, input.correction_limit, max_iterations);

    // Lane bookkeeping. `lane_position` indexes the span (and therefore the
    // cutoff arrays); `lane_shot` is the global shot id the traits need.
    int lane_position[static_cast<size_t>(kWidth)];
    size_t lane_shot[static_cast<size_t>(kWidth)];
    int lane_start_round[static_cast<size_t>(kWidth)];

    for (int member_slot = member_slot_begin;
         member_slot < member_slot_end;
         ++member_slot) {
        // `member` is always the member's true id, so every output index
        // and every published counter is keyed by the member itself and the
        // visit order stays invisible at the boundary.
        const int member =
            input.member_processing_order == nullptr
                ? member_slot
                : input.member_processing_order[
                      static_cast<size_t>(member_slot)];

        // Under the arrival rule a shot whose K-th ticket was taken is
        // decided: a member that reaches it later skips it at bind and
        // publishes 0 rounds, so the bound lanes stay a prefix of `occupied`.
        const auto next_live = [&](int index) {
            while (cutoff.skips_decided() && index < span_size &&
                   cutoff.retired(cutoff.position(index), 0)) {
                const size_t state = output.state_index(
                    span_shots[index], member, input.member_count);
                output.iterations[state] = 0;
                output.converged[state] = 0;
                cutoff.note_skipped();
                ++index;
            }
            return index;
        };

        cutoff.note_member(member);
        traits.begin_member(member, occupied_bits);
        traits.restore_syndrome_bits();

        int queue = 0;
        int bound = 0;
        uint32_t rebound = 0;
        for (; bound < occupied; ++bound) {
            queue = next_live(queue);
            if (queue == span_size) {
                break;
            }
            const int lane = bound;
            if (queue != lane) {
                rebound |= uint32_t{1} << static_cast<unsigned>(lane);
            }
            lane_position[lane] = cutoff.position(queue);
            lane_shot[lane] = span_shots[queue++];
            cutoff.note_bind(lane, lane_shot[lane], 0);
            lane_start_round[lane] = 0;
            const size_t state = output.state_index(
                lane_shot[lane], member, input.member_count);
            output.iterations[state] = 0;
            output.converged[state] = 0;
        }
        for (int lane = bound; lane < kWidth; ++lane) {
            lane_position[lane] = -1;
            lane_shot[lane] = 0;
            lane_start_round[lane] = 0;
        }
        if (rebound != 0) {
            // A lane bound off the span head takes its shot's syndrome
            // through the refill protocol.
            traits.seed_posterior(rebound);
            traits.write_syndrome_bits(lane_shot, rebound);
        }
        uint32_t active_bits = low_lane_bits(bound);

        int global_round = 0;
        // Round zero seeds every bound lane at once, and no lane has
        // written c2b yet, so it takes the
        // load-elided body.
        C2bSource source = C2bSource::Initial;
        uint32_t fresh_bits = active_bits;
        while (max_iterations > 0 && active_bits != 0) {
            cutoff.note_active(active_bits);
            if (metrics != nullptr) {
                ++metrics->tile_iterations;
                metrics->active_lane_iterations +=
                    static_cast<uint64_t>(std::popcount(active_bits));
            }
            traits.run_round(active_bits, fresh_bits, source);
            // The round-minimum fold of members 0 and 1. On a full tile that
            // is not a first round the kernel's convergence test folds it with
            // the posterior already in its registers, the lanes this round
            // seeded taking the posterior (fused_history, fused_fresh). A
            // partial tile, a first round, or a kernel that left the hand-off
            // set folds here.
            const bool fold = history != nullptr && member < 2;
            const bool fused = fold && bound == kWidth &&
                               fresh_bits != low_lane_bits(kWidth);
            if (fused) {
                history->fused_history = history->history.data();
                history->fused_fresh = fresh_bits;
            }
            const uint32_t satisfied = traits.convergence_bits(active_bits);
            if (fold && !(fused && history->fused_history == nullptr)) {
                history->fused_history = nullptr;
                span_history_round<kWidth>(
                    history->posterior.data(), history->history.data(),
                    static_cast<size_t>(input.bit_count), active_bits,
                    fresh_bits, bound == kWidth);
            }

            const int completed_round = global_round + 1;
            uint32_t retiring = 0;
            for (int lane = 0; lane < occupied; ++lane) {
                const uint32_t lane_bit =
                    uint32_t{1} << static_cast<unsigned>(lane);
                if ((active_bits & lane_bit) == 0) {
                    continue;
                }
                const int position = lane_position[lane];
                const int lane_round =
                    completed_round - lane_start_round[lane];
                const size_t state = output.state_index(
                    lane_shot[lane], member, input.member_count);
                // The complete round this lane has just finished, before any
                // retirement decision: the point the prefix claim is about.
                span_round_trace(traits, member, lane_shot[lane], lane_round,
                                 lane);
                if (output.secs_sums != nullptr && (satisfied & lane_bit) == 0 &&
                    lane_round == ensemble_detail::secs_round(max_iterations))
                    traits.secs_lane(lane, lane_shot[lane]);
                if ((satisfied & lane_bit) != 0) {
                    // Written once, at deactivation: a
                    // lane's reported count
                    // is the round it stopped in either way.
                    output.iterations[state] = lane_round;
                    output.converged[state] = 1;
                    cutoff.admit(position, lane_round, member);
                    retiring |= lane_bit;
                } else if (cutoff.retired(position, lane_round)) {
                    output.iterations[state] = lane_round;
                    retiring |= lane_bit;
                } else if (lane_round >= max_iterations) {
                    // The per-lane loop bound. A lane that exhausts its budget
                    // reports it and stops; the rest of the stream keeps
                    // running.
                    output.iterations[state] = lane_round;
                    retiring |= lane_bit;
                }
            }
            active_bits &= ~retiring;
            ++global_round;
            cutoff.note_round(global_round);
            source = C2bSource::Plain;
            fresh_bits = 0;

            if (retiring == 0 || !refill || queue >= span_size) {
                continue;
            }
            // ---- boundary event -------------------------------------------
            uint32_t seeding = 0;
            int seed_index[static_cast<size_t>(kWidth)];
            for (int lane = 0; lane < occupied; ++lane) {
                const uint32_t lane_bit =
                    uint32_t{1} << static_cast<unsigned>(lane);
                if ((retiring & lane_bit) == 0) {
                    continue;
                }
                queue = next_live(queue);
                if (queue == span_size) {
                    break;
                }
                seeding |= lane_bit;
                seed_index[lane] = queue++;
            }
            if (seeding == 0) {
                continue;
            }
            // (1) Export first, only the lanes about to be overwritten, in
            //     one burst over the bits.
            traits.export_lanes(lane_shot, seeding, member);
            // Those lanes' `(shot, member)` states are now complete: the
            // iteration count and the convergence flag were written at
            // retirement above and the posterior row has just been exported.
            cutoff.note_published(std::popcount(seeding));
            // (2) The retiring shots' cutoff state needs no store: it was
            //     written straight into the span-indexed arrays above, which
            //     is the strongest form of "carried across re-seeds".
            // (3) Bind the incoming shots, ascending lane index, FIFO queue.
            for (int lane = 0; lane < occupied; ++lane) {
                const uint32_t lane_bit =
                    uint32_t{1} << static_cast<unsigned>(lane);
                if ((seeding & lane_bit) == 0) {
                    continue;
                }
                const int span_index = seed_index[lane];
                lane_position[lane] = cutoff.position(span_index);
                lane_shot[lane] = span_shots[span_index];
                cutoff.note_bind(lane, lane_shot[lane], global_round);
                lane_start_round[lane] = global_round;
                const size_t state = output.state_index(
                    lane_shot[lane], member, input.member_count);
                output.iterations[state] = 0;
                output.converged[state] = 0;
            }
            // Vectorised once per boundary: ~3N vector ops
            // however many lanes seed here, and it preserves every non-fresh
            // lane bit-exactly by construction.
            traits.seed_posterior(seeding);
            // (4) O(check_count) scalar rewrite of the seeded lanes' bits.
            traits.write_syndrome_bits(lane_shot, seeding);
            // (5) Cutoff state is loaded by indexing.
            active_bits |= seeding;
            // A boundary that reseeds every lane of a full tile leaves no lane
            // with c2b to keep: each would read the blended +0, which is the
            // Initial body's synthetic c2b, so the load-elided body runs.
            source = seeding == active_bits &&
                             active_bits == low_lane_bits(kWidth)
                         ? C2bSource::Initial
                         : C2bSource::Fresh;
            fresh_bits = seeding;
            if (metrics != nullptr) {
                metrics->refill_events +=
                    static_cast<uint64_t>(std::popcount(seeding));
            }
        }

        // Every lane still holds an un-exported shot: the one it retired with
        // and was never re-seeded out of. One vectorised pass over the
        // per-lane shot ids.
        traits.export_lanes(lane_shot, low_lane_bits(bound), member);
        cutoff.note_published(bound);
#ifndef NDEBUG
        traits.verify_retained_lanes(occupied_bits);
#endif
    }
}

// The cross-shot driver, written once: preflight, stable compaction, the
// zero-syndrome fast path, worker-count resolution, per-worker scratch
// sizing, the explicit `tile_count * worker / threads` partition, the
// parallel-launch forms and the metric reduction. The drivers decide the
// schedule, and the AVX2 and AVX-512 objects must decide it identically or
// the raw parity suite's equalities are meaningless.

// The workers this call could run before the tile clamp: the requested count
// bounded by what the runtime will give a team. The rule itself lives in
// ensemble_simd::horizontal_resolve_available_threads() (the cohort decision
// needs it before the compaction, the ordinary partition after, and the caller
// before the call at all), so all three read one implementation.
[[maybe_unused]] static int resolve_available_threads(
    int requested, size_t worker_hot_bytes) noexcept {
    return horizontal_resolve_available_threads(requested, worker_hot_bytes);
}

// The driver itself: a template instantiated per translation
// unit, because each TU is compiled with its
// own `-m` flags and every traits entry point is inlined into this body, so
// both objects get the same schedule from the same source with their own
// codegen.
//
// Traits supplies, on top of the span-stream contract above:
//   static constexpr int kWidth
//   static constexpr HorizontalBackendKind kBackend
// and `make_traits(WorkerScratch<Scalar>&, bool default_transform) -> Traits`
// is the TU's factory (the one ISA-shaped step: its splat constants are intrinsic
// types).
//
// The trailing hooks exist for the any-axis route and are inert on every
// all-horizontal call: `prepare_extra` (called once outside the parallel
// region after the shared team is sized, so axis-specific per-worker state is
// allocated where an exception may propagate; its third argument is the
// exact-fit flag, true under a priced gate); `vertical_members` /
// `max_column_degree` (the vertical axis for the cohort's residency model).
// The seven-argument overload below forwards the inert values.
template <typename Traits, typename MakeTraits, typename PrepareExtra>
HorizontalBatchReport run_horizontal_batch_cross_shot(
    const HorizontalBatchInput<typename Traits::Scalar>& input,
    HorizontalBatchOutput<typename Traits::Scalar>& output,
    std::vector<WorkerScratch<typename Traits::Scalar>>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff,
    MakeTraits&& make_traits,
    bool vertical_members,
    size_t max_column_degree,
    PrepareExtra&& prepare_extra) {
    constexpr int kWidth = Traits::kWidth;
    if (static_cast<size_t>(input.bit_count) >
            std::numeric_limits<size_t>::max() /
                static_cast<size_t>(kWidth) ||
        static_cast<size_t>(input.edge_count) >
            std::numeric_limits<size_t>::max() /
                static_cast<size_t>(kWidth)) {
        LDPC_THROW("horizontal SIMD tile size overflow");
    }
    // Resolved before anything is allocated: the refill bit says how the
    // cutoff record is sized.
    const bool refill = (input.schedule_flags & kScheduleRefill) != 0;
    // The asynchronous member cohort is decided before anything is compacted
    // or allocated (a property of team and member set alone; a call that
    // compacts nothing must still report the executor it selected).
    const int available_threads =
        resolve_available_threads(input.thread_count, input.worker_hot_bytes);
    const bool async_requested =
        (input.schedule_flags & kScheduleAsyncCohort) != 0;
    const bool async_shape_eligible =
        async_requested && input.member_count > 1 &&
        available_threads > 1;
    // The residency gate, priced at the widest partition this call can resolve
    // to (stream count before the tile clamp, the whole batch as the compacted
    // upper bound), so a cohort admitted here is admitted at the partition
    // actually run.
    HorizontalAsyncCohortDecision async_decision;
    if (async_shape_eligible) {
        HorizontalAsyncCohortShape shape;
        shape.bit_count = static_cast<size_t>(input.bit_count);
        shape.check_count = static_cast<size_t>(input.check_count);
        shape.edge_count = static_cast<size_t>(input.edge_count);
        shape.member_count = static_cast<size_t>(input.member_count);
        shape.correction_limit =
            static_cast<size_t>(input.correction_limit);
        shape.vector_width = static_cast<size_t>(kWidth);
        // The worker record and every lane array use the traits object's
        // message scalar, so the executed driver's residency mirror prices the
        // precision the caller-side gate did.
        shape.scalar_bytes = sizeof(typename Traits::Scalar);
        shape.stream_count = static_cast<size_t>(available_threads);
        // The member-major team at the same call; `stream_count <= thread_count`
        // holds by construction here, but it is handed in so the model
        // can see a partition that broke the invariant.
        shape.thread_count = static_cast<size_t>(available_threads);
        // Priced at the whole chunk on both counts: the compaction has not run
        // yet (the executor read-back must be answerable on a call that
        // compacts nothing), and the compacted subset is never larger, so this
        // is an upper bound on what executes.
        shape.shot_count = input.shot_count;
        shape.chunk_shots = input.shot_count;
        shape.vertical_members = vertical_members;
        shape.max_column_degree = max_column_degree;
        shape.arrival = (input.schedule_flags & kScheduleArrival) != 0;
        shape.history_plane =
            (input.schedule_flags & kScheduleRoundMinimumHistory) != 0;
        async_decision = horizontal_async_cohort_decision(shape);
    }
    const bool async_cohort = async_shape_eligible && async_decision.adopt;
    // Tile-local finalisation is the member-major partition's: only there does
    // one worker own every member of a shot (contract (2) on
    // HorizontalSpanFinaliser).
    HorizontalSpanFinaliser<typename Traits::Scalar>* const finaliser =
        input.span_finaliser;
    const bool tile_local = finaliser != nullptr && !async_cohort;
    // The round-minimum planes reach a reader only through the compact
    // payload's kept rows. A floating lane keeps physical LLRs; the int16
    // lane keeps codes, whose dequantisation (code x step) is monotone, so
    // the minimum of the codes is the code of the minimum.
    const bool history =
        (input.schedule_flags & kScheduleRoundMinimumHistory) != 0U;
    if (history &&
        (!(std::is_floating_point_v<typename Traits::Scalar> ||
           std::is_same_v<typename Traits::Scalar, std::int16_t>) ||
         finaliser == nullptr || !finaliser->compact_retirement_payload())) {
        LDPC_THROW(
            "kScheduleRoundMinimumHistory needs a floating or int16 lane and "
            "an in-engine finaliser that takes the compact retirement payload");
    }
    const AsyncFirstTouchPlan first_touch =
        async_cohort ? build_async_first_touch_plan(input, kWidth)
                     : AsyncFirstTouchPlan{};
    release_foreign_worker_storage(worker_scratch, first_touch,
                                   static_cast<size_t>(available_threads));

    HorizontalBatchReport report;
    report.selected_backend = Traits::kBackend;
    report.selected_vector_width = kWidth;
    report.async_cohort_selected = async_cohort;
    if (async_requested && !async_cohort) {
        // Declined: this call runs the
        // member-major partition and says which gate refused the cohort.
        report.fallback_reason =
            async_shape_eligible ? async_decision.decline_reason
                                 : kAsyncCohortThreadFloorReason;
    }

    // Stable compaction: nonzero shot IDs keep their original relative order,
    // which is also the pending-queue order the span stream consumes. The
    // zero shots' maintained state is published by
    // grow_output_and_publish_zero_shots() below, after the storage transition
    // that call's output growth is ordered against.
    nonzero_shots.clear();
    nonzero_shots.reserve(input.shot_count);
    // Adopt the caller's packed rows if it supplied any. An empty view means
    // the byte path, including syndrome_is_zero()'s early exit at the first
    // nonzero check, which is why this driver never packs on the caller's behalf.
    // See resolve_packed_syndromes().
    const PackedSyndromeView packed = resolve_packed_syndromes(input);
    const bool have_packed = packed.rows != nullptr;
    // The compaction reads the caller's classification when it has one: the
    // ensemble classified every shot in its validation pass and this is the
    // same answer, so re-deriving it here would be the second walk of the same
    // bytes that the one-scan rule forbids. The two self-classifying forms
    // below are what a caller without a classification gets.
    if (input.allow_zero_syndrome_shortcut <= 0) {
        for (size_t shot = 0; shot < input.shot_count; ++shot)
            nonzero_shots.push_back(shot);
    } else if (input.shot_is_nonzero != nullptr) {
        for (size_t shot = 0; shot < input.shot_count; ++shot) {
            if (input.shot_is_nonzero[shot] != 0U) {
                nonzero_shots.push_back(shot);
            }
        }
    } else if (have_packed) {
        for (size_t shot = 0; shot < input.shot_count; ++shot) {
            if (!packed.is_zero(shot)) {
                nonzero_shots.push_back(shot);
            }
        }
    } else {
        for (size_t shot = 0; shot < input.shot_count; ++shot) {
            if (!syndrome_is_zero(input, shot)) {
                nonzero_shots.push_back(shot);
            }
        }
    }

    if (input.collect_statistics) {
        report.zero_syndrome_fastpath_shots = static_cast<uint64_t>(
            input.shot_count - nonzero_shots.size());
        report.adopted_shots =
            static_cast<uint64_t>(nonzero_shots.size());
    }
    // This call's output growth and the zero shots' maintained state, in one
    // place so every early return orders them the same way: after the storage
    // transition, never before it. The compaction above is ascending, so the
    // shots it did not take are exactly the gaps in it: walked here,
    // which keeps the zero test at one evaluation per shot.
    const auto grow_output_and_publish_zero_shots = [&]() {
        const bool compact =
            finaliser != nullptr &&
            finaliser->compact_retirement_payload();
        output.resize(input.shot_count, input.member_count, input.bit_count,
                      compact, input.collect_statistics,
                      compact ? finaliser->compact_posterior_members(
                                    static_cast<size_t>(input.member_count))
                              : 0);
        size_t next_nonzero = 0;
        for (size_t shot = 0; shot < input.shot_count; ++shot) {
            if (next_nonzero < nonzero_shots.size() &&
                nonzero_shots[next_nonzero] == shot) {
                ++next_nonzero;
                continue;
            }
            // Zero-shot rule: a zero shot's M x N posterior rows are not
            // materialised. See HorizontalBatchOutputF32: the finaliser
            // answers zero shots algebraically and provably never reads them.
            for (int member = 0; member < input.member_count; ++member) {
                const size_t state =
                    output.state_index(shot, member, input.member_count);
                output.iterations[state] = 0;
                output.converged[state] = 1;
            }
        }
    };
    const size_t tile_count =
        (nonzero_shots.size() + static_cast<size_t>(kWidth) - 1U) /
        static_cast<size_t>(kWidth);
    if (input.collect_statistics) {
        report.dense_tiles = static_cast<uint64_t>(tile_count);
    }
    // Zero shots, partitioned across the same team as the spans. The
    // compaction is ascending, so a worker's contiguous shot range needs one
    // binary search to find where the nonzero cursor stands and then walks its
    // range once; the shots it does not find in the list are exactly the ones
    // the compaction skipped. Nothing runs at all when nothing was skipped.
    const auto finalise_zero_share = [&](int worker_id, int workers) {
        if (finaliser == nullptr ||
            nonzero_shots.size() == input.shot_count) {
            return;
        }
        const size_t begin = input.shot_count *
                             static_cast<size_t>(worker_id) /
                             static_cast<size_t>(workers);
        const size_t end = input.shot_count *
                           static_cast<size_t>(worker_id + 1) /
                           static_cast<size_t>(workers);
        size_t cursor = static_cast<size_t>(
            std::lower_bound(nonzero_shots.begin(), nonzero_shots.end(),
                             begin) -
            nonzero_shots.begin());
        for (size_t shot = begin; shot < end; ++shot) {
            if (cursor < nonzero_shots.size() &&
                nonzero_shots[cursor] == shot) {
                ++cursor;
                continue;
            }
            finaliser->finalise_zero_shot(worker_id, shot, output);
        }
    };
    if (tile_count == 0) {
        // Nothing is executed and nothing is priced on this call, so a
        // retained team is pure resident weight: released before the output
        // rows grow, not left behind an early return.
        release_priced_worker_storage(worker_scratch);
        report.effective_workers = 1;
        // No executor ran. `selected_execution_policy` names the executor that
        // ran, so an empty or all-zero batch reads back the default however
        // the gate above answered: there is no team, no stream and no member
        // round on this path. The decline reason above still stands.
        report.async_cohort_selected = false;
        report.async_cohort_streams = 0;
        grow_output_and_publish_zero_shots();
        // An all-zero chunk still has to be finalised, and there is no span
        // team to fold it into, so it gets a team of its own: bounded by the
        // same worker budget the caller sized its clone pool with.
        if (finaliser != nullptr && input.shot_count != 0) {
            const int zero_workers = std::max(
                1, std::min(available_threads,
                            static_cast<int>(std::min<size_t>(
                                input.shot_count,
                                static_cast<size_t>(
                                    std::numeric_limits<int>::max())))));
#if defined(_OPENMP) && !defined(LDPC_TSAN_STD_THREADS)
            const bool spread_clause =
                runtime::TeamCorePlacement::spreads(zero_workers);
            const runtime::TeamCorePlacement cores(
                zero_workers, input.thread_count,
                spread_clause || omp_get_proc_bind() == omp_proc_bind_spread);
            const runtime::LeaderPlaceGuard leader(
                cores.active() ? 1 : zero_workers, spread_clause);
#endif
            const auto zero_team = [&]() {
#if defined(_OPENMP) && !defined(LDPC_TSAN_STD_THREADS)
                const runtime::TeamCorePlacement::Pin pin(
                    cores, omp_get_thread_num());
#pragma omp for schedule(static)
#endif
            for (int worker_id = 0; worker_id < zero_workers; ++worker_id) {
                finalise_zero_share(worker_id, zero_workers);
            }
            };
#if defined(_OPENMP) && !defined(LDPC_TSAN_STD_THREADS)
            if (spread_clause) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(zero_workers)) proc_bind(spread)
                zero_team();
            } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(zero_workers))
                zero_team();
            }
#else
            zero_team();
#endif
        }
        return report;
    }

    const int clamped_tiles = static_cast<int>(std::min(
        tile_count, static_cast<size_t>(std::numeric_limits<int>::max())));
    int thread_count = std::min(available_threads, clamped_tiles);
    // The cohort's own partition: the (member, tile) units, member-major, cut
    // into one contiguous range per worker of the team, so every member owns
    // at least one stream and no worker idles. Written once, in the shared
    // helper the ensemble's gate prices with.
    if (async_cohort) {
        thread_count = static_cast<int>(horizontal_async_cohort_streams(
            static_cast<size_t>(available_threads),
            static_cast<size_t>(input.member_count), tile_count));
        report.async_cohort_streams = thread_count;
    }
    // The post-min-chain worker count, always published, so the parity suite's
    // schedule simulator keys off what the
    // backend actually did.
    report.effective_workers = thread_count;
    // The worker team is grown, bound and sized by
    // prepare_worker_scratch_team() below, never here (ISA linkage
    // discipline): every allocation this call needs is sized once in the
    // baseline-ISA TU (an inline `resize` here would make each per-ISA TU emit
    // its own COMDAT copy of the vector-growth bodies, one with ymm, one with
    // zmm, same mangled name), outside the parallel region (no exception may
    // cross an OpenMP boundary). It is also the second half of the entry
    // transition, which is why it precedes the output growth.
    prepare_worker_scratch_team(input, worker_scratch, packed, thread_count,
                                kWidth, nonzero_shots.size(), tile_count,
                                refill, async_cohort,
                                // The cohort publishes into the shared table
                                // below and never touches the per-worker
                                // record.
                                async_cohort ? size_t{1} : size_t{0});
    // The arrival rule rides on the cohort's shared table: a member-major
    // tile runs a shot's members one after another, so the bit is inert there.
    const bool arrival =
        async_cohort && (input.schedule_flags & kScheduleArrival) != 0;
    if (async_cohort) {
        // The shared K-smallest table: prepared and reset once, here, outside
        // the parallel region (it allocates, and it is the one piece of state
        // every stream of every member writes to).
        prepare_async_cohort_cutoff(async_cutoff, nonzero_shots.size(),
                                    input.correction_limit, arrival);
        reset_async_cohort_cutoff(async_cutoff, nonzero_shots.size());
    }
    // Axis-specific per-worker state is part of the same team transition, so
    // it is grown here after the shared team is sized and before this call's
    // own output rows grow. Inert (a no-op lambda) on every all-horizontal
    // call.
    prepare_extra(thread_count, kWidth, async_cohort);
    // The team is transitioned; now this call may grow its own output.
    grow_output_and_publish_zero_shots();
    // Metrics are indexed by worker: under refill a worker
    // streams its whole span through one lane group, so there is no per-tile
    // round count to record. Only the sum is ever read.
    reset_tile_metrics(tile_metrics, thread_count, input.collect_statistics);

    const bool default_transform = horizontal_default_transform(input);

    // One parked record per piece; only the cohort fills them (a member-major
    // worker's body cannot throw, and wrapping it would change that route's
    // generated code). A parked failure must survive the join
    // deterministically: thrown out of an OpenMP structured
    // block it would end the process.
    // One record per piece: at T >= M a range straddles at most one member
    // boundary. At T < M it can also hold complete members: the two partial
    // ends plus ceil(M/T) full members bound that range. Unused slots stay
    // trivially covered, and a stopped stream retains every unstarted piece's
    // nonzero owned_shots witness for exception suppression below.
    // `resize` on an empty table value-initialises each record in place;
    // `assign(n, Record{})` would copy a prototype, and the copy of a record
    // this size is what gcc widens to zmm inside the fill helpers of an
    // ISA-flagged object. Same records, no shared fill instantiation.
    // The owner caps the CPU cohort at 128 members. Keep the bound checked here
    // as well: no partition may truncate pieces.
    constexpr size_t kMaximumPiecesPerStream =
        2U + ensemble_detail::MemberMask128::kCapacity;
    const size_t kPiecesPerStream =
        async_cohort
            ? horizontal_async_cohort_pieces_per_stream(
                  static_cast<size_t>(thread_count),
                  static_cast<size_t>(input.member_count))
            : 2U;
    if (kPiecesPerStream > kMaximumPiecesPerStream ||
        static_cast<size_t>(thread_count) >
            std::numeric_limits<size_t>::max() / kPiecesPerStream) {
        LDPC_THROW("internal: asynchronous cohort piece table exceeds its bound");
    }
    std::vector<AsyncCohortStreamRecord> parked;
    if (async_cohort) {
        parked.resize(static_cast<size_t>(thread_count) * kPiecesPerStream);
    }
    // Set by the first stream that parks. Other streams finish the span they
    // are in (abandoning it mid-round would leave a member state the
    // finaliser reads half written) and start no further one.
    std::atomic<bool> stream_failed{false};

    // Eventual-owner first touch: under the cohort the per-worker bodies were
    // reserved (not sized) above, so each stream value-initialises its own
    // inside the team; no allocation inside the region (the resize walks a
    // block the worker owns). A locality statement only; no NUMA claim.

    const auto run_worker = [&](int worker_id) {
        // The partition. Member-major: the member-major partition gives a
        // worker one tile range and every member over it; the cohort cuts the
        // (member, tile) units, member-major, into one contiguous range per
        // stream, so each piece is one member over a tile range. A stream may
        // own complete members and partial members at its ends. Each piece is the
        // sole writer of its (member, shot) states; a stream is the sole
        // writer of its worker scratch and its slice of the output either way.
        struct Piece {
            // Every used entry is aggregate-assigned below. Leaving unused
            // entries uninitialised avoids clearing the full block on the
            // ordinary member-major route, which uses only pieces[0].
            int first_member;
            int last_member;  // exclusive
            size_t begin;     // tiles
            size_t end;       // tiles, exclusive
        };
        Piece pieces[kMaximumPiecesPerStream];
        size_t piece_count = 0;
        if (async_cohort) {
            const size_t members = static_cast<size_t>(input.member_count);
            const size_t units = tile_count * members;
            const size_t lo = units * static_cast<size_t>(worker_id) /
                              static_cast<size_t>(thread_count);
            const size_t hi = units * static_cast<size_t>(worker_id + 1) /
                              static_cast<size_t>(thread_count);
            size_t unit = lo;
            for (; unit < hi && piece_count < kPiecesPerStream;
                 ++piece_count) {
                const size_t member = unit / tile_count;
                const size_t member_end =
                    std::min(hi, (member + 1) * tile_count);
                pieces[piece_count] = {static_cast<int>(member),
                                       static_cast<int>(member + 1),
                                       unit - member * tile_count,
                                       member_end - member * tile_count};
                unit = member_end;
            }
            assert(unit == hi && "the cohort piece table covers its whole range");
        } else {
            pieces[0] = {0, input.member_count,
                         tile_count * static_cast<size_t>(worker_id) /
                             static_cast<size_t>(thread_count),
                         tile_count * static_cast<size_t>(worker_id + 1) /
                             static_cast<size_t>(thread_count)};
            piece_count = pieces[0].end > pieces[0].begin ? 1 : 0;
        }
        if (piece_count == 0) {
            // No tiles, but the zero share is partitioned over the whole shot
            // range and does not depend on owning one.
            if (tile_local) {
                finalise_zero_share(worker_id, thread_count);
            }
            return;
        }
        if (async_cohort) {
            // Record the whole partition before any piece can fail. A later
            // piece may never start after an earlier one parks an exception;
            // it must retain nonzero ownership so the joined coverage check
            // cannot mistake its untouched progress for a completed stream.
            for (size_t index = 0; index < piece_count; ++index) {
                AsyncCohortStreamRecord& record =
                    parked[static_cast<size_t>(worker_id) * kPiecesPerStream +
                           index];
                const Piece& piece = pieces[index];
                record.owned_shots =
                    std::min(nonzero_shots.size(),
                             piece.end * static_cast<size_t>(kWidth)) -
                    piece.begin * static_cast<size_t>(kWidth);
            }
        }
        WorkerScratch<typename Traits::Scalar>& scratch =
            worker_scratch[static_cast<size_t>(worker_id)];
        TileMetrics* const metrics =
            input.collect_statistics
                ? &tile_metrics[static_cast<size_t>(worker_id)]
                : nullptr;

        Traits traits = make_traits(scratch, default_transform);

        const auto stream = [&](const Piece& piece,
                                AsyncCohortStreamRecord* record,
                                size_t shot_begin, size_t shot_end) {
            const int span_size =
                static_cast<int>(shot_end - shot_begin);
            const size_t* span_shots = nonzero_shots.data() + shot_begin;
            const uint32_t occupied_bits =
                low_lane_bits(std::min(kWidth, span_size));
            traits.begin_span(span_shots, span_size, occupied_bits);
            if (async_cohort) {
                // One member, the call's shared table, and this piece's
                // progress witness. The stream body, the lane refill rule and
                // every published byte are the member-major route's.
                AsyncCohortCutoffPolicy policy;
                policy.state = &async_cutoff;
                policy.base = static_cast<int>(shot_begin);
                policy.progress = &record->progress;
                policy.arrival = arrival;
                policy.all_members =
                    input.correction_limit == input.member_count;
                run_span_stream(input, output, traits, span_shots, span_size,
                                refill, policy, piece.first_member,
                                piece.last_member, metrics,
                                history ? &scratch : nullptr);
                return;
            }
            SpanCutoffPolicy policy;
            policy.state = &scratch.cutoff;
            policy.correction_limit = input.correction_limit;
            run_span_stream(input, output, traits, span_shots, span_size,
                            refill, policy, 0, input.member_count, metrics,
                            history ? &scratch : nullptr);
        };

        // One stream, then its finalisation, by the same worker while the
        // rows it just wrote are still its own. The tile is the stream: the
        // worker's whole span under refill, one lane group under the Packed
        // schedule. `tile_local` is false on every raw-ABI call and under the
        // cohort.
        const auto stream_tile = [&](const Piece& piece,
                                     AsyncCohortStreamRecord* record,
                                     size_t shot_begin, size_t shot_end) {
            stream(piece, record, shot_begin, shot_end);
            if (tile_local && shot_end > shot_begin) {
                finaliser->finalise_span(worker_id,
                                         nonzero_shots.data() + shot_begin,
                                         shot_end - shot_begin, output);
            }
        };

        const auto run_piece = [&](const Piece& piece,
                                   AsyncCohortStreamRecord* record) {
            if (refill) {
                // One stream over the piece's whole span: this is the material
                // refill needs (see kHorizontalSpanTargetTiles).
                stream_tile(piece, record,
                            piece.begin * static_cast<size_t>(kWidth),
                            std::min(nonzero_shots.size(),
                                     piece.end * static_cast<size_t>(kWidth)));
            } else {
                // Tile at a time, no re-seeding: the Packed schedule.
                for (size_t tile_index = piece.begin; tile_index < piece.end;
                     ++tile_index) {
                    if (record != nullptr &&
                        stream_failed.load(std::memory_order_acquire)) {
                        // Start no new span once a failure is parked; the span
                        // already running is always finished.
                        return;
                    }
                    stream_tile(piece, record,
                                tile_index * static_cast<size_t>(kWidth),
                                std::min(nonzero_shots.size(),
                                         (tile_index + 1) *
                                             static_cast<size_t>(kWidth)));
                }
            }
        };

        if (!async_cohort) {
            run_piece(pieces[0], nullptr);
            if (tile_local) {
                finalise_zero_share(worker_id, thread_count);
            }
            return;
        }
        for (size_t index = 0; index < piece_count; ++index) {
            AsyncCohortStreamRecord* const record =
                &parked[static_cast<size_t>(worker_id) * kPiecesPerStream +
                        index];
            const Piece& piece = pieces[index];
            if (index != 0 && refill &&
                stream_failed.load(std::memory_order_acquire)) {
                // A second piece is a new span, and none starts once a
                // failure is parked (the tile loop applies the same rule per
                // tile); the first span of every stream always runs, so the
                // parked-failure choice below is repeatable where each failing
                // member is the first of its stream. A piece never started leaves its record's `bound` at zero
                // against a nonzero `owned_shots`: its member ran no round on
                // those shots, so no failure may be discarded.
                return;
            }
            try {
                if (index == 0) {
                    async_first_touch_worker(scratch, first_touch);
                }
                run_piece(piece, record);
            } catch (...) {
                record->error = std::current_exception();
                stream_failed.store(true, std::memory_order_release);
                return;
            }
        }
    };

    // Nothing leaves the team by throwing: an exception crossing a parallel
    // region terminates the process. The cohort parks its stream failures in
    // `parked`; everything else a worker raises, the member-major stream first
    // among them, lands in that worker's slot and the lowest failing worker is
    // rethrown after the join. Worker ranges are a fixed function of the
    // batch, so that is the lowest failing shot range. The finaliser teams
    // need no slot: their hooks are `noexcept` by contract.
    std::vector<std::exception_ptr> team_errors(static_cast<size_t>(thread_count));
    const auto guarded_worker = [&](int worker_id) {
        try {
            run_worker(worker_id);
        } catch (...) {
            team_errors[static_cast<size_t>(worker_id)] = std::current_exception();
        }
    };

    // One explicit worker-indexed partition (`tile_count * worker / threads`)
    // on every execution path, so tile_iterations is a deterministic function
    // of (batch, chunking, effective worker count) the parity suite's schedule
    // simulator can reproduce.
#if defined(LDPC_TSAN_STD_THREADS)
    // Verification-only build: uninstrumented libgomp hides its join semantics
    // from ThreadSanitizer, so the identical worker body runs through
    // std::thread, whose joins TSan recognises. Never defined in production.
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(thread_count));
    for (int worker_id = 0; worker_id < thread_count; ++worker_id) {
        threads.emplace_back([&, worker_id] { guarded_worker(worker_id); });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
#elif defined(_OPENMP)
    {
        // A team narrower than its request (the physical-core cap, the tile
        // clamp, the cohort's stream count) runs one thread a physical core
        // under active binding (runtime::TeamCorePlacement), whatever
        // OMP_PLACES lists; this team and the two finaliser teams around it
        // alike. Scoped to the team, so the finalisation pass places its own.
        // Each of the three opens with a proc_bind(spread) clause where the
        // places pair SMT siblings and the team fits on distinct cores
        // (runtime::TeamCorePlacement::spreads), and with the bind-var
        // elsewhere, so it is spread exactly when one of the two says so.
        const bool spread_clause =
            runtime::TeamCorePlacement::spreads(thread_count);
        const runtime::TeamCorePlacement cores(
            thread_count, input.thread_count,
            spread_clause || omp_get_proc_bind() == omp_proc_bind_spread);
        const runtime::LeaderPlaceGuard leader(cores.active() ? 1
                                                              : thread_count,
                                               spread_clause);
        const auto stream_team = [&]() {
            const runtime::TeamCorePlacement::Pin pin(cores,
                                                      omp_get_thread_num());
#pragma omp for schedule(static)
            for (int worker_id = 0; worker_id < thread_count; ++worker_id) {
                guarded_worker(worker_id);
            }
        };
        if (spread_clause) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(thread_count)) proc_bind(spread)
            stream_team();
        } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(thread_count))
            stream_team();
        }
    }
#else
    for (int worker_id = 0; worker_id < thread_count; ++worker_id) {
        guarded_worker(worker_id);
    }
#endif
    for (const std::exception_ptr& error : team_errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }

    // The parked failures, resolved after the join. The
    // round-major scalar oracle stops every member at the shot's canonical
    // cutoff, so a failure it could not have reached must not surface here.
    // Invisible (a property of the finaliser): on a shot whose cutoff is
    // proven, a member that completed a round strictly beyond it without
    // converging is not a candidate and its posterior is never read. Visible
    // and rethrown: a shot the stream never bound, a lane at or below the
    // proven cutoff, a shot on an unproven cutoff, a retired lane whose export
    // had not run. Publication is counted as it happens
    // (AsyncCohortCutoffPolicy::note_published), so this speaks about the
    // state actually made visible. The deterministically first record is
    // rethrown: lowest member id, then lowest active shot (worker ids are a
    // scheduling artefact, never the tie-break).
    if (async_cohort) {
        const auto shot_position = [&](size_t shot) noexcept -> size_t {
            const auto found = std::lower_bound(
                nonzero_shots.begin(), nonzero_shots.end(), shot);
            if (found == nonzero_shots.end() || *found != shot) {
                return nonzero_shots.size();
            }
            return static_cast<size_t>(found - nonzero_shots.begin());
        };
        // The last complete round this lane finished, in the lane's own
        // numbering; the failing round is one past it.
        const auto lane_complete_round =
            [](const AsyncCohortProgress& progress, int lane) noexcept {
                return progress.completed_round -
                       progress.lane_start[static_cast<size_t>(lane)];
            };
        const auto lane_invisible =
            [&](const AsyncCohortProgress& progress, int lane) noexcept {
                const size_t position = shot_position(
                    progress.lane_shot[static_cast<size_t>(lane)]);
                if (position >= nonzero_shots.size()) {
                    return false;
                }
                // Proven reads off the packed word itself: it holds the
                // sentinel until the K-th convergence is admitted and a
                // published cutoff afterwards, at every correction limit.
                // Under the arrival rule that cutoff is 0: the shot's
                // candidates are its K ticket holders, so every failure on a
                // decided shot is beyond it.
                const int cutoff = async_cutoff.cutoff[position].load(
                    std::memory_order_acquire);
                if (cutoff == kAsyncCohortCutoffUnknown) {
                    return false;
                }
                return lane_complete_round(progress, lane) + 1 > cutoff;
            };
        const auto stream_covered =
            [&](const AsyncCohortStreamRecord& record) noexcept {
                // A shot the stream never bound counts too: that member never
                // ran a round on it, so it could still have
                // converged inside the cutoff, and no failure of that stream
                // can be discarded.
                if (record.progress.bound != record.owned_shots) {
                    return false;
                }
                size_t covered = record.progress.published;
                if (record.error) {
                    for (int lane = 0; lane < kWidth; ++lane) {
                        const uint32_t lane_bit =
                            uint32_t{1} << static_cast<unsigned>(lane);
                        if ((record.progress.active_bits & lane_bit) == 0) {
                            continue;
                        }
                        if (!lane_invisible(record.progress, lane)) {
                            return false;
                        }
                        ++covered;
                    }
                }
                return covered == record.owned_shots;
            };
        bool every_stream_covered = true;
        for (const AsyncCohortStreamRecord& record : parked) {
            every_stream_covered =
                every_stream_covered && stream_covered(record);
        }
        const AsyncCohortStreamRecord* chosen = nullptr;
        size_t chosen_shot = std::numeric_limits<size_t>::max();
        for (const AsyncCohortStreamRecord& record : parked) {
            if (!record.error) {
                continue;
            }
            size_t first_shot = std::numeric_limits<size_t>::max();
            for (int lane = 0; lane < kWidth; ++lane) {
                const uint32_t lane_bit =
                    uint32_t{1} << static_cast<unsigned>(lane);
                if ((record.progress.active_bits & lane_bit) != 0) {
                    first_shot = std::min(
                        first_shot,
                        record.progress.lane_shot[static_cast<size_t>(lane)]);
                }
            }
            if (every_stream_covered) {
                continue;
            }
            if (chosen == nullptr ||
                record.progress.member < chosen->progress.member ||
                (record.progress.member == chosen->progress.member &&
                 first_shot < chosen_shot)) {
                chosen = &record;
                chosen_shot = first_shot;
            }
        }
        if (chosen != nullptr) {
            std::rethrow_exception(chosen->error);
        }
        // A discarded failure must still leave a well-formed state: each
        // covered lane is written as what it provably is (a non-converged
        // member that completed a round at or beyond the final cutoff), so the
        // one-sided invariant holds here too. Its posterior row, though, was
        // never written (the lane threw before its export), so the row there
        // is the previous call's. The selection never reads it: a
        // non-converged member on a shot that has candidates.
        for (const AsyncCohortStreamRecord& record : parked) {
            if (!record.error) {
                continue;
            }
            if (record.progress.member < 0 ||
                record.progress.member >= input.member_count) {
                LDPC_THROW("suppressed cohort failure has an invalid member ID");
            }
            for (int lane = 0; lane < kWidth; ++lane) {
                const uint32_t lane_bit =
                    uint32_t{1} << static_cast<unsigned>(lane);
                if ((record.progress.active_bits & lane_bit) == 0) {
                    continue;
                }
                const size_t shot =
                    record.progress.lane_shot[static_cast<size_t>(lane)];
                const size_t state = output.state_index(
                    shot, record.progress.member, input.member_count);
                output.iterations[state] =
                    lane_complete_round(record.progress, lane);
                output.converged[state] = 0;
            }
        }
    }

    // The arrival rule's demotion, after the join and before any state is
    // read. A member that proved after its shot's K-th ticket kept a truthful
    // state in the stream (its row satisfies the syndrome); it is reported
    // here as not converged, as the int8 route reports a member proven past
    // the cutoff. The converged members are then
    // exactly the admitted ones, and the finaliser's own cutoff (the K-th
    // smallest of their rounds) makes every one of them a candidate. A shot
    // nobody proved took no ticket and is untouched.
    const auto demote_arrivals = [&](size_t begin, size_t end) {
        for (size_t position = begin; position < end; ++position) {
            const size_t shot = nonzero_shots[position];
            uint64_t admitted[2];
            async_cohort_admitted_words(async_cutoff, position, admitted);
            for (int member = 0; member < input.member_count; ++member) {
                const size_t state =
                    output.state_index(shot, member, input.member_count);
                if (((admitted[member / 64] >>
                      (static_cast<unsigned>(member) % 64U)) &
                     1U) == 0) {
                    output.converged[state] = 0;
                }
            }
        }
    };
    if (arrival && finaliser == nullptr) {
        demote_arrivals(0, nonzero_shots.size());
    }

    // The cohort's finalisation pass. Its partition gives no worker a
    // complete shot, so the finaliser cannot run inside the stream team; it
    // runs here instead, over the same compacted list, in one static partition
    // whose worker ids index the caller's clone pool exactly as the streams'
    // did. Ascending compacted order within a worker and ascending worker ids,
    // so the caller's stable-order rule holds here too. Each worker demotes
    // its own range first under the arrival rule.
    if (finaliser != nullptr && !tile_local) {
        const int final_workers = std::max(1, thread_count);
#if defined(_OPENMP) && !defined(LDPC_TSAN_STD_THREADS)
        const bool spread_clause =
            runtime::TeamCorePlacement::spreads(final_workers);
        const runtime::TeamCorePlacement cores(
            final_workers, input.thread_count,
            spread_clause || omp_get_proc_bind() == omp_proc_bind_spread);
        const runtime::LeaderPlaceGuard leader(
            cores.active() ? 1 : final_workers, spread_clause);
#endif
        const auto final_team = [&]() {
#if defined(_OPENMP) && !defined(LDPC_TSAN_STD_THREADS)
            const runtime::TeamCorePlacement::Pin pin(cores,
                                                      omp_get_thread_num());
#pragma omp for schedule(static)
#endif
        for (int worker_id = 0; worker_id < final_workers; ++worker_id) {
            const size_t begin = nonzero_shots.size() *
                                 static_cast<size_t>(worker_id) /
                                 static_cast<size_t>(final_workers);
            const size_t end = nonzero_shots.size() *
                               static_cast<size_t>(worker_id + 1) /
                               static_cast<size_t>(final_workers);
            if (arrival) {
                demote_arrivals(begin, end);
            }
            if (end > begin) {
                finaliser->finalise_span(worker_id,
                                         nonzero_shots.data() + begin,
                                         end - begin, output);
            }
            finalise_zero_share(worker_id, final_workers);
        }
        };
#if defined(_OPENMP) && !defined(LDPC_TSAN_STD_THREADS)
        if (spread_clause) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(final_workers)) proc_bind(spread)
            final_team();
        } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(final_workers))
            final_team();
        }
#else
        final_team();
#endif
    }

    if (input.collect_statistics) {
        for (const TileMetrics& metrics : tile_metrics) {
            report.tile_iterations += metrics.tile_iterations;
            report.active_lane_iterations +=
                metrics.active_lane_iterations;
            report.refill_events += metrics.refill_events;
        }
    }
    return report;
}

// The seven-argument form every all-horizontal object calls.
template <typename Traits, typename MakeTraits>
HorizontalBatchReport run_horizontal_batch_cross_shot(
    const HorizontalBatchInput<typename Traits::Scalar>& input,
    HorizontalBatchOutput<typename Traits::Scalar>& output,
    std::vector<WorkerScratch<typename Traits::Scalar>>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff,
    MakeTraits&& make_traits) {
    return run_horizontal_batch_cross_shot<Traits>(
        input, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        std::forward<MakeTraits>(make_traits), false, size_t{0},
        [](int, int, bool) {});
}

// The non-finite lanes of a posterior vector, as a lane bitmask: the lanes
// whose exponent field is all ones. An integer test on the bits, so it raises
// no floating-point flag. A floating kernel's build_decision_bits() ORs it
// over the bits into WorkerScratch::lane_nonfinite, so the compact export
// reads the tile's finiteness without re-reading the tile. `static`: these
// are compiled into the per-ISA units, which must not share a COMDAT copy.
#if defined(__AVX512F__)
[[maybe_unused]] static inline uint32_t span_nonfinite_lanes(__m512 value) noexcept {
    const __m512i exponent = _mm512_set1_epi32(0x7f800000);
    return _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(value), exponent), exponent);
}
[[maybe_unused]] static inline uint32_t span_nonfinite_lanes(__m512d value) noexcept {
    const __m512i exponent = _mm512_set1_epi64(0x7ff0000000000000LL);
    return _mm512_cmpeq_epi64_mask(_mm512_and_si512(_mm512_castpd_si512(value), exponent), exponent);
}
#endif
#if defined(__AVX2__)
[[maybe_unused]] static inline uint32_t span_nonfinite_lanes(__m256 value) noexcept {
    const __m256i exponent = _mm256_set1_epi32(0x7f800000);
    return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(
        _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(value), exponent), exponent))));
}
[[maybe_unused]] static inline uint32_t span_nonfinite_lanes(__m256d value) noexcept {
    const __m256i exponent = _mm256_set1_epi64x(0x7ff0000000000000LL);
    return static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(
        _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(value), exponent), exponent))));
}
#endif
#if defined(__ARM_NEON)
[[maybe_unused]] static inline uint32_t span_nonfinite_lanes(float32x4_t value) noexcept {
    const uint32x4_t exponent = vdupq_n_u32(0x7f800000U);
    uint32_t lanes[4];
    vst1q_u32(lanes, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(value), exponent), exponent));
    return (lanes[0] & 1U) | (lanes[1] & 2U) | (lanes[2] & 4U) | (lanes[3] & 8U);
}
#if defined(__aarch64__)
[[maybe_unused]] static inline uint32_t span_nonfinite_lanes(float64x2_t value) noexcept {
    const uint64x2_t exponent = vdupq_n_u64(0x7ff0000000000000ULL);
    uint64_t lanes[2];
    vst1q_u64(lanes, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(value), exponent), exponent));
    return static_cast<uint32_t>((lanes[0] & 1U) | (lanes[1] & 2U));
}
#endif
#endif

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_SPAN_STREAM_HPP
