// gpu/osd_decoder.cu
//
// OSD-0 on CUDA. One block solves one shot: the choice of pivots is serial and deterministic, and the threads share the
// words of each row operation. The decisions and the correction are those of a full elimination over all words, but
// rows are copied and read only where needed:
//
// - A row position holds a view: the untouched row of H, or a private copy made by the row's first XOR. A swap
//   exchanges views.
// - It also holds a word window [lo, hi) outside of which the row is zero. An XOR widens the target's window by the
//   pivot's.
// - Every read must stay inside a window. A private row is never cleared between shots, so words outside its window
//   hold old data.

#include <cassert>

#include "../../core/gpu/repair_decoder.cuh"
#include "../../lsd/shared/lsd_key_order.hpp"
#include "osd_decoder.hpp"
namespace ldpc::gpu {
// The refinement after OSD-0 (OsdOptions::osd_refine): the fixed-point prior
// weights, one a column, and its width; the host sets both.
struct OsdRefine {
    const int64_t *weights = nullptr;
    int width = 0;
    // The reservoir's places: the power of two at or above 4 x width.
    int capacity = 0;
};
template <class T, bool OneWarp, bool Refine = false>
__device__ void osd0_solve(RepairMatrix h, const int *windows, const uint8_t *syndromes, const T *llrs,
                            uint8_t *output, uint8_t *satisfied, size_t stride, uint64_t *words,
                            int *ints, uint8_t *bytes, size_t wp, size_t ip, size_t bp,
                            const uint8_t *active, bool staged_matrix, bool staged_llrs,
                            bool staged_control, size_t shot, size_t slot, OsdRefine refine = {}) {
    if (active && !active[shot])
        return;
    const int tid = threadIdx.x, m = h.checks, n = h.bits, w = h.row_words;
    extern __shared__ uint64_t local_words[];
    auto a = staged_matrix ? local_words : words + slot * wp;
    auto solution = a + size_t(m) * w;
    auto pivots = ints + slot * ip;
    // A position's view is the label of the pristine row it holds, or that
    // label's complement once the row is the slot's private copy; its window
    // is the pair of word bounds stored after the views.
    auto view = ints + slot * ip + m;
    auto window = view + m;
    auto s = bytes + slot * bp;
    auto nonzero = s + m;
    const auto target = syndromes + shot * m;
    auto local_llrs =
        reinterpret_cast<T *>(local_words + (staged_matrix ? (size_t(m) + 1) * w : 0));
    if (staged_control) {
        auto control =
            reinterpret_cast<uint8_t *>(local_llrs) + (staged_llrs ? size_t(n) * sizeof(T) : 0);
        pivots = reinterpret_cast<int *>(control);
        s = control + size_t(m) * sizeof(int);
        nonzero = s + m;
    }
    const auto l = staged_llrs ? local_llrs : llrs + shot * stride;
    auto out = output + shot * n;
    __shared__ int found, col, rank, spread, remaining;
    __shared__ int warp_best[32];
    // The target's weight first, one warp sum each (an integer count,
    // order-free). Without the refinement a zero target's answer is fixed
    // (no pivot, a zero correction, satisfied), so it reads no matrix, LLR or
    // row flag; the refinement starts from that empty elimination, since a
    // witness may lower the zero correction's prior weight.
    int ones = 0;
    for (int i = tid; i < m; i += blockDim.x)
        ones += target[i];
    ones = __reduce_add_sync(0xffffffffU, ones);
    if ((tid & 31) == 0)
        warp_best[tid >> 5] = ones;
    // The entries past the block's warps are written too: the column
    // reduction may load a lane's entry before it tests the lane.
    if (tid < 32 && tid >= int(blockDim.x >> 5))
        warp_best[tid] = -1;
    RepairSync<OneWarp>::join();
    int weight = 0;
    for (unsigned warp = 0; warp < blockDim.x / 32; ++warp)
        weight += warp_best[warp];
    if (!Refine && !weight) {
        for (int i = tid; i < n; i += blockDim.x)
            out[i] = 0;
        if (tid == 0)
            satisfied[shot] = 1;
        // Every lane has read the warp sums before the next shot rewrites them.
        RepairSync<OneWarp>::join();
        return;
    }
    // A matrix staged in shared memory starts with every row private.
    if (staged_matrix)
        for (size_t i = tid; i < size_t(m) * w; i += blockDim.x)
            a[i] = h.rows[i];
    for (int i = tid; i < w; i += blockDim.x)
        solution[i] = 0;
    // The rows start as H's: their nonzero flags and windows are H's, uploaded once.
    for (int i = tid; i < m; i += blockDim.x) {
        s[i] = target[i];
        nonzero[i] = h.row_nonzero[i];
        view[i] = staged_matrix ? ~i : i;
        window[2 * i] = windows[2 * i];
        window[2 * i + 1] = windows[2 * i + 1];
    }
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = 0;
        if (staged_llrs)
            local_llrs[i] = llrs[shot * stride + i];
    }
    if (tid == 0) {
        found = -1;
        col = -1;
        spread = 0;
        rank = 0;
        remaining = weight;
    }
    RepairSync<OneWarp>::join();
    // Every lane counts the pivot rows itself, and keeps the last pivot's
    // target list and window until those rows' views and windows are written.
    int top = 0, late = 0, late_lo = 0, late_hi = 0;
    const int *late_rows = pivots;
    while (true) {
        // The last pivot's target rows take their views and windows beside
        // the row search, which reads neither.
        for (int hit = tid; hit < late; hit += blockDim.x) {
            const int r = late_rows[hit];
            view[r] = view[r] < 0 ? view[r] : ~view[r];
            window[2 * r] = min(window[2 * r], late_lo);
            window[2 * r + 1] = max(window[2 * r + 1], late_hi);
        }
        late = 0;
        // [0,m) are syndrome-one rows; [m,2m) are the second pass.
        // This integer minimum preserves both serial search passes exactly.
        unsigned row_key = ~0U;
        if (remaining)
            for (int r = top + tid; r < m; r += blockDim.x)
                if (nonzero[r])
                    row_key = min(row_key, unsigned(r) + (s[r] ? 0U : unsigned(m)));
        row_key = __reduce_min_sync(0xffffffffU, row_key);
        if ((tid & 31) == 0 && row_key != ~0U)
            atomicMin(reinterpret_cast<unsigned *>(&found), row_key);
        RepairSync<OneWarp>::join();
        if (found < 0) {
            if (tid == 0)
                satisfied[shot] = remaining == 0;
            break;
        }
        const int chosen = int(unsigned(found) % unsigned(m));
        // Enumerate the selected row's packed support across lanes, then
        // reduce (signed LLR, column), each column with its LLR beside it. No
        // floating-point arithmetic is reordered: the exact minimum and index
        // tie-break are associative. A window narrower than the block splits
        // each word into equal pieces, so a dense row's bits reach more lanes.
        int best = -1;
        T best_llr = 0;
        const int held = view[chosen];
        const uint64_t *candidate_row = held < 0 ? a + size_t(~held) * w : h.rows + size_t(held) * w;
        const int scan_lo = window[2 * chosen], scan_words = window[2 * chosen + 1] - scan_lo;
        int split = 0;
        while (split < 6 && (scan_words << split) < int(blockDim.x))
            ++split;
        const int piece_bits = 64 >> split;
        for (int piece = tid; piece < (scan_words << split); piece += blockDim.x) {
            const int k = scan_lo + (piece >> split), shift = (piece & ((1 << split) - 1)) * piece_bits;
            uint64_t support = candidate_row[k] >> shift;
            if (split)
                support &= (1ULL << piece_bits) - 1;
            while (support) {
                const int bit = k * 64 + shift + __ffsll(support) - 1;
                const T llr = l[bit];
                support &= support - 1;
                if (best < 0 || llr < best_llr || (llr == best_llr && bit < best)) {
                    best = bit;
                    best_llr = llr;
                }
            }
        }
        for (int delta = 16; delta; delta /= 2) {
            const int other = __shfl_down_sync(0xffffffffU, best, delta);
            const T other_llr = __shfl_down_sync(0xffffffffU, best_llr, delta);
            if ((tid & 31) + delta < 32 && other >= 0 &&
                (best < 0 || other_llr < best_llr || (other_llr == best_llr && other < best))) {
                best = other;
                best_llr = other_llr;
            }
        }
        if ((tid & 31) == 0)
            warp_best[tid >> 5] = best;
        RepairSync<OneWarp>::join();
        // The first warp reduces the warps' columns the same way, one a lane.
        if (tid < 32) {
            int choice = tid < int(blockDim.x >> 5) ? warp_best[tid] : -1;
            T choice_llr = choice < 0 ? T(0) : l[choice];
            for (int delta = 16; delta; delta /= 2) {
                const int other = __shfl_down_sync(0xffffffffU, choice, delta);
                const T other_llr = __shfl_down_sync(0xffffffffU, choice_llr, delta);
                if (tid + delta < 32 && other >= 0 &&
                    (choice < 0 || other_llr < choice_llr || (other_llr == choice_llr && other < choice))) {
                    choice = other;
                    choice_llr = other_llr;
                }
            }
            if (tid == 0) {
                col = choice;
                // A row an XOR emptied still carries its flag: it has no
                // column, and the search passes it from here on.
                if (col < 0)
                    nonzero[chosen] = 0;
                // The swap: the two positions exchange views, windows and flags.
                else if (chosen != top) {
                    const int moved = view[top], lo = window[2 * top], hi = window[2 * top + 1];
                    view[top] = view[chosen];
                    window[2 * top] = window[2 * chosen];
                    window[2 * top + 1] = window[2 * chosen + 1];
                    view[chosen] = moved;
                    window[2 * chosen] = lo;
                    window[2 * chosen + 1] = hi;
                    auto tmp = s[top];
                    s[top] = s[chosen];
                    s[chosen] = tmp;
                    auto support = nonzero[top];
                    nonzero[top] = nonzero[chosen];
                    nonzero[chosen] = support;
                }
                found = -1;
                spread = 0;
            }
        }
        RepairSync<OneWarp>::join();
        if (col < 0)
            continue;
        const int pivot_view = view[top], plo = window[2 * top], phi = window[2 * top + 1];
        const uint64_t *pivot =
            pivot_view < 0 ? a + size_t(~pivot_view) * w : h.rows + size_t(pivot_view) * w;
        // List the rows that hold the column (in the pivot array's unused
        // tail) and update their working syndrome, then spread their words
        // over the block's lanes: the pivot's window, and on a first touch
        // the rest of the row's own, copied. Their views and windows
        // are written beside the next row search. A target row keeps its
        // nonzero flag; the search finds out if the XOR emptied it.
        auto targets = pivots + top + 1;
        for (int r = top + 1 + tid; r < m; r += blockDim.x) {
            if ((col >> 6) < window[2 * r] || (col >> 6) >= window[2 * r + 1])
                continue;
            const int label = view[r] < 0 ? ~view[r] : view[r];
            const uint64_t *source = view[r] < 0 ? a + size_t(label) * w : h.rows + size_t(label) * w;
            if ((source[col >> 6] >> (col & 63)) & 1ULL) {
                targets[atomicAdd(&spread, 1)] = r;
                if (s[top]) {
                    atomicAdd(&remaining, s[r] ? -1 : 1);
                    s[r] ^= 1;
                }
            }
        }
        RepairSync<OneWarp>::join();
        // The block's warps are dealt over the target rows, so the rows move
        // together: `share` warps a row while the rows are fewer than the
        // warps, else a warp a row, as many rows a pass as there are warps.
        const int hits = spread, warps = blockDim.x >> 5, mine = tid >> 5;
        for (int first = 0; first < hits; first += warps) {
            const int here = min(hits - first, warps), share = warps / here;
            if (mine / share >= here)
                continue;
            const int r = targets[first + mine / share], lo = window[2 * r], hi = window[2 * r + 1];
            const bool pristine = view[r] >= 0;
            const int label = pristine ? view[r] : ~view[r];
            auto row = a + size_t(label) * w;
            const uint64_t *source = pristine ? h.rows + size_t(label) * w : row;
            const int end = pristine ? max(hi, phi) : phi;
            for (int k = (pristine ? min(lo, plo) : plo) + (mine % share) * 32 + (tid & 31); k < end; k += share * 32)
                row[k] = (k >= lo && k < hi ? source[k] : 0) ^ (k >= plo && k < phi ? pivot[k] : 0);
        }
        late = hits;
        late_rows = targets;
        late_lo = plo;
        late_hi = phi;
        if (tid == 0) {
            pivots[top] = col;
            if (s[top])
                atomicAdd(&remaining, -1);
        }
        RepairSync<OneWarp>::join();
        ++top;
    }
    if (tid < 32)
        for (int r = top - 1; r >= 0; --r) {
            uint64_t parity = 0;
            const int held = view[r];
            const uint64_t *row = held < 0 ? a + size_t(~held) * w : h.rows + size_t(held) * w;
            for (int k = window[2 * r] + tid; k < window[2 * r + 1]; k += 32)
                parity ^= row[k] & solution[k];
            for (int delta = 16; delta; delta /= 2)
                parity ^= __shfl_down_sync(0xffffffffU, parity, delta);
            // All solution reads precede lane zero's write; the second
            // barrier publishes that write before the next dependent row.
            __syncwarp();
            if (tid == 0 && (s[r] ^ (__popcll(parity) & 1)))
                solution[pivots[r] >> 6] |= 1ULL << (pivots[r] & 63);
            __syncwarp();
        }
    RepairSync<OneWarp>::join();
    if constexpr (Refine) {
        // The refinement after OSD-0, the CPU decoder's rule:
        // a satisfied solve takes the lowest (signed LLR, column) free columns,
        // closes them in that order by continuing the elimination, reads each
        // closed column and its back-substituted pivot bits as a nullspace
        // witness, and toggles witnesses while one lowers the prior weight.
        // Every order and sum is an integer's, so the lanes' division of the
        // work cannot move a decision.
        __shared__ unsigned long long total, threshold_key;
        __shared__ int threshold_col, need, take, target, closed_count, changed_count, hit_count;
        const int reach = refine.width, capacity = refine.capacity;
        auto mark = words + slot * wp + (size_t(m) + 1) * w;       // w words: the pivot columns
        auto images = mark + w;                                    // the reservoir's keys
        auto deltas = reinterpret_cast<long long *>(images + capacity);
        auto witness = images + capacity + reach;                  // reach rows of w words
        auto reservoir = ints + slot * ip + 4 * size_t(m);         // the reservoir's columns, beside their keys
        auto closed = reservoir + capacity;                        // the closed columns, in closing order
        auto span = closed + reach;                                // each witness's word window
        auto place_of = span + 2 * size_t(reach);                  // a pristine row's position
        auto changed = place_of + m;                               // the un-eliminated rows an XOR has written
        auto hits = changed + m;                                   // a pivot's XOR targets
        const auto hist = reinterpret_cast<unsigned *>(warp_best);
        if (remaining == 0) {
            if (tid == 0)
                changed_count = 0;
            for (int k = tid; k < w; k += blockDim.x)
                mark[k] = 0;
#ifndef NDEBUG
            // The closure reads each pivot column off the reservoir's order,
            // which is the CPU's pivot rule on a finite row: the rows every
            // route hands over.
            for (int c = tid; c < n; c += blockDim.x)
                assert(isfinite(l[c]));
#endif
            RepairSync<OneWarp>::join();
            if (tid == 0) {
                take = min(4 * reach, n - top);
                need = take;
                threshold_key = 0;
                threshold_col = 0;
                for (int nibble = 0; nibble < 16; ++nibble)
                    hist[nibble] = 0;
            }
            for (int p = tid; p < top; p += blockDim.x)
                atomicOr(reinterpret_cast<unsigned long long *>(mark) + (pivots[p] >> 6),
                         1ULL << (pivots[p] & 63));
            // Where each row of H sits, and the rows below the pivots that
            // an XOR has written: only they can hold a column their pristine
            // image lacks.
            for (int r = tid; r < m; r += blockDim.x) {
                const int held = view[r];
                place_of[held < 0 ? ~held : held] = r;
                if (held < 0 && r >= top)
                    changed[atomicAdd(&changed_count, 1)] = ~held;
            }
            RepairSync<OneWarp>::join();
            // The reservoir: the `take` lowest (key_bits, column) images among
            // the free columns, by a radix select a nibble a pass, key first.
            // After pass p the threshold holds the selected image's leading
            // nibbles and `need` counts the images to take that share them.
            constexpr int key_nibbles = 2 * int(sizeof(::ldpc::lsd_detail::KeyBits<T>));
            int column_nibbles = 1;
            while (column_nibbles < 8 && (n - 1) >> (4 * column_nibbles))
                ++column_nibbles;
            for (int pass = 0; take > 0 && pass < key_nibbles + column_nibbles; ++pass) {
                const bool by_key = pass < key_nibbles;
                const int place = by_key ? 4 * (key_nibbles - 1 - pass)
                                         : 4 * (column_nibbles - 1 - (pass - key_nibbles));
                for (int c = tid; c < n; c += blockDim.x) {
                    if ((mark[c >> 6] >> (c & 63)) & 1ULL)
                        continue;
                    const uint64_t key = ::ldpc::lsd_detail::key_bits(l[c]);
                    // The nibbles above `place` equal the threshold's (a shift
                    // by the whole width is none: the first pass of each part).
                    if (by_key ? (pass > 0 && (key >> (place + 4)) != (threshold_key >> (place + 4)))
                               : (key != threshold_key ||
                                  (pass > key_nibbles && (c >> (place + 4)) != (threshold_col >> (place + 4)))))
                        continue;
                    atomicAdd(hist + ((by_key ? key >> place : uint64_t(c) >> place) & 15), 1U);
                }
                RepairSync<OneWarp>::join();
                if (tid == 0) {
                    int nibble = 0;
                    while (nibble < 15 && hist[nibble] < unsigned(need))
                        need -= int(hist[nibble++]);
                    if (by_key)
                        threshold_key |= uint64_t(nibble) << place;
                    else
                        threshold_col |= nibble << place;
                    for (nibble = 0; nibble < 16; ++nibble)
                        hist[nibble] = 0;
                }
                RepairSync<OneWarp>::join();
            }
            // Gather the images at or below the threshold and sort them
            // ascending in a bitonic network, a barrier a stage. A float key
            // and its column are one word; a double key compares its column on
            // a tie. The places past `take` hold the greatest image.
            int places = 1;
            while (places < take)
                places <<= 1;
            if (tid == 0)
                need = 0;
            for (int i = max(take, 0) + tid; i < places; i += blockDim.x) {
                images[i] = ~0ULL;
                reservoir[i] = 0x7fffffff;
            }
            RepairSync<OneWarp>::join();
            if (take > 0)
                for (int c = tid; c < n; c += blockDim.x) {
                    if ((mark[c >> 6] >> (c & 63)) & 1ULL)
                        continue;
                    const uint64_t key = ::ldpc::lsd_detail::key_bits(l[c]);
                    if (key > threshold_key || (key == threshold_key && c > threshold_col))
                        continue;
                    const int place = atomicAdd(&need, 1);
                    if (place < take) {
                        images[place] = sizeof(T) == 4 ? (key << 32) | unsigned(c) : key;
                        reservoir[place] = c;
                    }
                }
            RepairSync<OneWarp>::join();
            for (int block = 2; block <= places; block <<= 1)
                for (int stride = block >> 1; stride > 0; stride >>= 1) {
                    for (int i = tid; i < places; i += blockDim.x) {
                        const int other = stride == (block >> 1) ? i ^ (block - 1) : i ^ stride;
                        if (other < i)
                            continue;
                        const uint64_t low = images[i], high = images[other];
                        if (low > high || (sizeof(T) != 4 && low == high && reservoir[i] > reservoir[other])) {
                            images[i] = high;
                            images[other] = low;
                            const int c = reservoir[i];
                            reservoir[i] = reservoir[other];
                            reservoir[other] = c;
                        }
                    }
                    RepairSync<OneWarp>::join();
                }
            // The closure: each reservoir column in turn. While an un-eliminated
            // row holds the column, the lowest such row becomes the next pivot
            // row, on its own lowest signed LLR column; a column no row holds
            // is closed and free. That pivot column is the reservoir column
            // itself: an un-eliminated row holds no pivot column and no closed
            // column, and every other free column below this one in the order
            // came earlier in the reservoir, so the column is the row's
            // lowest. One pass therefore serves a column: the rows that hold
            // it are the pivot row (the lowest) and the rows the pivot is
            // XORed into (the others).
            // A row can hold a column only if its pristine image does (the
            // column's rows in H) or an XOR has written it (`changed`), so the
            // pass reads those rows alone. The first warp runs the closure:
            // its lanes share each decision through a warp reduction, and the
            // block's other warps wait at one barrier.
            if (tid == 0)
                hit_count = 0;
            RepairSync<OneWarp>::join();
            if (tid < 32) {
                // The closure counts on from order 0's pivots, which every
                // lane holds; the first lane publishes the new count.
                int listed_changed = changed_count, closing = 0;
                for (int at = 0; at < take && closing < reach; ++at) {
                    const int column = reservoir[at];
                    unsigned row_key = ~0U;
                    {
                        const int first = h.col_ptr[column], listed = h.col_ptr[column + 1] - first;
                        for (int e = tid; e < listed + listed_changed; e += 32) {
                            // A pristine row is reached through H's list and a
                            // written row through `changed`, each row once.
                            const int label = e < listed ? h.col_ind[first + e] : changed[e - listed];
                            const int r = place_of[label];
                            const bool pristine = view[r] >= 0;
                            if (r < top || pristine != (e < listed) || (column >> 6) < window[2 * r] ||
                                (column >> 6) >= window[2 * r + 1])
                                continue;
                            const uint64_t *row = pristine ? h.rows + size_t(label) * w : a + size_t(label) * w;
                            if ((row[column >> 6] >> (column & 63)) & 1ULL) {
                                hits[atomicAdd(&hit_count, 1)] = label;
                                row_key = min(row_key, unsigned(r));
                            }
                        }
                    }
                    row_key = __reduce_min_sync(0xffffffffU, row_key);
                    if (row_key == ~0U) {
                        if (tid == 0)
                            closed[closing] = column;
                        ++closing;
                        continue;
                    }
                    const int holder = int(row_key);
                    if (tid == 0 && holder != top) {
                        const int moved = view[top], lo = window[2 * top], hi = window[2 * top + 1];
                        view[top] = view[holder];
                        window[2 * top] = window[2 * holder];
                        window[2 * top + 1] = window[2 * holder + 1];
                        view[holder] = moved;
                        window[2 * holder] = lo;
                        window[2 * holder + 1] = hi;
                        place_of[view[top] < 0 ? ~view[top] : view[top]] = top;
                        place_of[moved < 0 ? ~moved : moved] = holder;
                    }
                    __syncwarp();
                    const int pivot_view = view[top], plo = window[2 * top], phi = window[2 * top + 1];
                    const uint64_t *pivot =
                        pivot_view < 0 ? a + size_t(~pivot_view) * w : h.rows + size_t(pivot_view) * w;
                    // Each other holder takes the pivot, its words spread over
                    // the warp's lanes: the pivot's window, and on a first
                    // touch the rest of the row's own, copied.
                    const int hit_total = hit_count;
                    for (int hit = 0; hit < hit_total; ++hit) {
                        const int label = hits[hit], r = place_of[label];
                        if (r == top)
                            continue;
                        const int lo = window[2 * r], hi = window[2 * r + 1];
                        const bool pristine = view[r] >= 0;
                        auto row = a + size_t(label) * w;
                        const uint64_t *source = pristine ? h.rows + size_t(label) * w : row;
                        for (int k = (pristine ? min(lo, plo) : plo) + tid; k < (pristine ? max(hi, phi) : phi); k += 32)
                            row[k] = (k >= lo && k < hi ? source[k] : 0) ^ (k >= plo && k < phi ? pivot[k] : 0);
                    }
                    __syncwarp();
                    for (int hit = tid; hit < hit_total; hit += 32) {
                        const int label = hits[hit], r = place_of[label];
                        if (r == top)
                            continue;
                        if (view[r] >= 0)
                            changed[atomicAdd(&changed_count, 1)] = label;
                        view[r] = ~label;
                        window[2 * r] = min(window[2 * r], plo);
                        window[2 * r + 1] = max(window[2 * r + 1], phi);
                    }
                    // Every new pivot row carries working syndrome 0 and the
                    // rows above it are not touched: the order-0 solution stands.
                    if (tid == 0) {
                        pivots[top] = column;
                        hit_count = 0;
                    }
                    __syncwarp();
                    ++top;
                    listed_changed = changed_count;
                }
                if (tid == 0) {
                    rank = top;
                    closed_count = closing;
                }
            }
            RepairSync<OneWarp>::join();
            // The witnesses: a closed column and its back-substituted pivot
            // bits, one lane a witness. A witness is read inside its word
            // window, which a new bit widens with zero words.
            for (int i = tid; i < closed_count; i += blockDim.x) {
                auto v = witness + size_t(i) * w;
                int lo = closed[i] >> 6, hi = lo + 1;
                v[lo] = 1ULL << (closed[i] & 63);
                for (int p = rank - 1; p >= 0; --p) {
                    const int from = max(lo, window[2 * p]), to = min(hi, window[2 * p + 1]);
                    if (from >= to)
                        continue;
                    const int held = view[p];
                    const uint64_t *row = held < 0 ? a + size_t(~held) * w : h.rows + size_t(held) * w;
                    uint64_t parity = 0;
                    for (int k = from; k < to; ++k)
                        parity ^= row[k] & v[k];
                    if (__popcll(parity) & 1) {
                        const int word = pivots[p] >> 6;
                        while (lo > word)
                            v[--lo] = 0;
                        while (hi <= word)
                            v[hi++] = 0;
                        v[word] |= 1ULL << (pivots[p] & 63);
                    }
                }
                span[2 * i] = lo;
                span[2 * i + 1] = hi;
            }
            RepairSync<OneWarp>::join();
            // The descent: toggle the witness with the most negative weight
            // change, the lowest index on a tie, while that change is at least
            // one unit down; at most 2 x witnesses + 2 moves.
            for (int move = 0; move < 2 * closed_count + 2; ++move) {
                if (tid == 0) {
                    total = static_cast<unsigned long long>(-1LL);
                    target = closed_count;
                }
                RepairSync<OneWarp>::join();
                for (int i = tid; i < closed_count; i += blockDim.x) {
                    const uint64_t *v = witness + size_t(i) * w;
                    long long delta = 0;
                    for (int k = span[2 * i]; k < span[2 * i + 1]; ++k)
                        for (uint64_t bits = v[k]; bits; bits &= bits - 1) {
                            const int bit = __ffsll(bits) - 1;
                            const long long weight = refine.weights[k * 64 + bit];
                            delta += (solution[k] >> bit) & 1ULL ? -weight : weight;
                        }
                    deltas[i] = delta;
                    if (delta < 0)
                        atomicMin(reinterpret_cast<long long *>(&total), delta);
                }
                RepairSync<OneWarp>::join();
                for (int i = tid; i < closed_count; i += blockDim.x)
                    if (deltas[i] == static_cast<long long>(total)) {
                        atomicMin(&target, i);
                        break;
                    }
                RepairSync<OneWarp>::join();
                if (target >= closed_count)
                    break;
                for (int k = span[2 * target] + tid; k < span[2 * target + 1]; k += blockDim.x)
                    solution[k] ^= witness[size_t(target) * w + k];
                RepairSync<OneWarp>::join();
            }
        }
    }
    for (int b = tid; b < n; b += blockDim.x)
        out[b] = (solution[b >> 6] >> (b & 63)) & 1;
}
template <class T, bool OneWarp = false>
__global__ void osd0_kernel(RepairMatrix h, const int *windows, const uint8_t *syndromes, const T *llrs,
    uint8_t *output, uint8_t *satisfied, size_t stride, uint64_t *words, int *ints,
    uint8_t *bytes, size_t wp, size_t ip, size_t bp, const uint8_t *active,
    bool staged_matrix, bool staged_llrs, bool staged_control, size_t shots, unsigned *cursor, ActiveShots compact) {
    RepairAdmission<OneWarp> work{blockIdx.x, shots, cursor, compact};
    for (; work.shot < shots; work.advance())
        osd0_solve<T,OneWarp>(h, windows, syndromes, llrs, output, satisfied, stride, words, ints, bytes,
                   wp, ip, bp, active, staged_matrix, staged_llrs, staged_control,
                   work.shot, blockIdx.x);
}
// OSD-0 followed by the refinement: its own entry, so a decoder without the
// keyword launches the order-0 kernel alone. The launch bound keeps its
// registers within a 1,024-thread block.
template <class T, bool OneWarp = false>
__global__ __launch_bounds__(OneWarp ? 32 : 1024) void osd0_refine_kernel(RepairMatrix h, const int *windows, const uint8_t *syndromes, const T *llrs,
    uint8_t *output, uint8_t *satisfied, size_t stride, uint64_t *words, int *ints,
    uint8_t *bytes, size_t wp, size_t ip, size_t bp, const uint8_t *active,
    bool staged_matrix, bool staged_llrs, bool staged_control, size_t shots, unsigned *cursor, ActiveShots compact,
    OsdRefine refine) {
    RepairAdmission<OneWarp> work{blockIdx.x, shots, cursor, compact};
    for (; work.shot < shots; work.advance())
        osd0_solve<T,OneWarp,true>(h, windows, syndromes, llrs, output, satisfied, stride, words, ints, bytes,
                   wp, ip, bp, active, staged_matrix, staged_llrs, staged_control,
                   work.shot, blockIdx.x, refine);
}
template <class T> struct RepairKernel<T, false> {
    using Matrix = RepairMatrix;
    // The pristine rows' word windows [lo, hi), two ints a check, uploaded with H,
    // and the refinement's inputs (width 0: OSD-0 alone).
    struct Plan { const int *row_window = nullptr; OsdRefine refine{}; };
    static Matrix view(RepairMatrix h, const GpuOptions&, unsigned*) { return h; }
    static auto kernel(int threads) {
        return threads == 32 ? osd0_kernel<T, true> : osd0_kernel<T, false>;
    }
    static auto refine_kernel(int threads) {
        return threads == 32 ? osd0_refine_kernel<T, true> : osd0_refine_kernel<T, false>;
    }
    // The refining kernel's own shared variables take this much more of a block's shared memory.
    static constexpr size_t kRefineShared = 256;
    static void sizes(RepairMatrix h, OsdOptions<T> options, int, size_t &w, size_t &i, size_t &b,
                      size_t &shared, Plan& plan) {
        w = checked_product(size_t(h.checks) + 1, h.row_words);
        // Pivots, then each position's view and its two window bounds.
        i = checked_product(h.checks, 4);
        b = checked_product(h.checks, 2);
        const size_t reach = size_t(options.osd_refine);
        plan.refine.width = options.osd_refine;
        // The refinement: the pivot marks, the reservoir's keys and columns,
        // per witness a weight change, a row of words, its column and its
        // word window, and per check its position and a place on the lists
        // of written rows and of a pivot's XOR targets.
        if (reach) {
            plan.refine.capacity = 4;
            while (size_t(plan.refine.capacity) < 4 * reach)
                plan.refine.capacity *= 2;
            w += h.row_words + size_t(plan.refine.capacity) + reach + checked_product(reach, h.row_words);
            i += size_t(plan.refine.capacity) + 3 * reach + checked_product(h.checks, 3);
        }
        int device = 0, limit = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
              "CUDA shared-memory limit");
        const size_t fixed = 256 + (reach ? kRefineShared : 0);
        const size_t budget = size_t(limit) > fixed ? size_t(limit) - fixed : 0;
        const size_t prior = checked_product(h.bits, sizeof(T));
        const size_t control = checked_product(h.checks, sizeof(int) + 2 * sizeof(uint8_t));
        const size_t full =
            checked_product(checked_product(size_t(h.checks) + 1, h.row_words), sizeof(uint64_t)) + prior + control;
        shared = full <= budget ? full
                                : (prior + control <= 48 * 1024 - fixed
                                       ? prior + control
                                       : (control <= 48 * 1024 - fixed ? control : 0));
        // Set the device-wide kernel limit to its hardware
        // maximum: independent decoder construction cannot
        // invalidate the launch budget of an already configured large one.
        // Both variants: a one-shot solve launches the multi-warp one.
        if (shared > 48 * 1024 - fixed) {
            if (reach)
                for (const auto fn : {refine_kernel(32), refine_kernel(256)})
                    check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(budget)),
                          "CUDA OSD shared-memory opt-in");
            else
                for (const auto fn : {kernel(32), kernel(256)})
                    check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(budget)),
                          "CUDA OSD shared-memory opt-in");
        }
    }
    static size_t workers(int threads, size_t shared, const DeviceFacts& facts, size_t chunk, const GpuOptions&, const Plan& plan) {
        return plan.refine.width ? repair_worker_limit(refine_kernel(threads), threads, shared, facts, chunk)
                                 : repair_worker_limit(kernel(threads), threads, shared, facts, chunk);
    }
    static int one_shot_threads(int configured, size_t shared, const GpuOptions&, const Plan& plan) {
        return plan.refine.width ? repair_one_shot_threads(configured, shared, refine_kernel(256))
                                 : repair_one_shot_threads(configured, shared, kernel(256));
    }
    static void launch(RepairMatrix h, OsdOptions<T>, const uint8_t *s, const T *l, uint8_t *out,
                       uint8_t *ok, size_t shots, size_t stride, uint64_t *w, int *i, uint8_t *b,
                       size_t wp, size_t ip, size_t bp, int threads, size_t shared,
                       cudaStream_t stream, const uint8_t *active, size_t workers, unsigned *cursor, ActiveShots compact, const GpuOptions&, const Plan& plan) {
        const size_t prior = checked_product(h.bits, sizeof(T));
        const size_t control = checked_product(h.checks, sizeof(int) + 2 * sizeof(uint8_t));
        const size_t full =
            checked_product(size_t(h.checks) + 1, h.row_words) * sizeof(uint64_t) + prior + control;
        const bool matrix = shared >= full && full > 0;
        const auto launch = [&]<bool OneWarp>() {
            if (plan.refine.width)
                osd0_refine_kernel<T,OneWarp><<<static_cast<unsigned>(workers), threads, shared, stream>>>(
                    h, plan.row_window, s, l, out, ok, stride, w, i, b, wp, ip, bp, active, matrix,
                    shared >= prior + control && shared > 0, shared >= control && control > 0, shots, cursor, compact,
                    plan.refine);
            else
                osd0_kernel<T,OneWarp><<<static_cast<unsigned>(workers), threads, shared, stream>>>(
                    h, plan.row_window, s, l, out, ok, stride, w, i, b, wp, ip, bp, active, matrix,
                    shared >= prior + control && shared > 0, shared >= control && control > 0, shots, cursor, compact);
        };
        if (threads == 32) launch.template operator()<true>();
        else launch.template operator()<false>();
    }
};
} // namespace ldpc::gpu
#include "../../core/gpu/repair_decoder.inc"
template class ldpc::gpu::RepairDecoder<float, false>;
template class ldpc::gpu::RepairDecoder<double, false>;
