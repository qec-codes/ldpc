// lsd_device_primitives.inc
//
// The device primitives of the CUDA LSD-0 solve, in the unit's anonymous
// namespace: cluster ownership, GF(2) column insertion and residual reduction
// (one thread, warp lanes and slots), the candidate keys and their sorts, the
// batched admissions, ordered compaction and the frontier scans.
//
// A fragment of lsd_decoder.cu, included at its own site inside namespace ldpc::gpu, after LsdMatrix; it is not a
// self-contained header.

namespace {
// Ownership is redirected at a merge, avoiding a full bit/check rewrite.
// Candidate selection only reads this forest between mutation barriers.
__device__ int owner(int id, const int *parent) {
    while (id >= 0 && parent[id] != id)
        id = parent[id];
    return id;
}
__device__ int highest(const uint64_t *v, int words) {
    for (int w = words - 1; w >= 0; --w)
        if (v[w])
            return w * 64 + 63 - __clzll(v[w]);
    return -1;
}
// Existing generators have no check bits above their pivot. Consequently
// repeatedly choosing the highest present residual pivot gives exactly the
// CPU's descending reduction, without scanning every absent check position.
__device__ int highest_present(const uint64_t *v, const uint64_t *present, int words) {
    for (int w = words - 1; w >= 0; --w) {
        const uint64_t candidates = v[w] & present[w];
        if (candidates)
            return w * 64 + 63 - __clzll(candidates);
    }
    return -1;
}
// Compact row admission order need not be global row order. Select the
// highest original check among set local coordinates to preserve every pivot.
template <bool Mapped>
__device__ int highest_check(LsdMatrix h, const uint64_t* v, const uint64_t* present = nullptr) {
    if constexpr (!Mapped) {
        return present ? highest_present(v, present, h.check_words) : highest(v, h.check_words);
    } else {
        int best = -1, global = -1;
        for (int w = 0; w < h.check_words; ++w) {
            uint64_t bits = v[w] & (present ? present[w] : ~uint64_t(0));
            while (bits) {
                const int local = w * 64 + __ffsll(bits) - 1;
                const int row = h.local_to_global[local];
                if (row > global) { global = row; best = local; }
                bits &= bits - 1;
            }
        }
        return best;
    }
}
// These collectives are called by the whole shot block. A single control
// lane resolves the next global pivot; independent packed words XOR in
// parallel. Every dependency is joined before another pivot can be read.
//
// Coefficient labels. With `pivot_column` (dense checks <= bits), a generator's
// coefficient half is indexed by pivot check: only a column
// that becomes a fresh pivot ever carries a coefficient, and each defines
// exactly one pivot, so labelling it by that pivot is a bijection (inverted
// by pivot_column at publication) and every correction is unchanged. The
// half is then ceil(m/64) words. The self bit is known only
// once the pivot is, so it joins the row as the row is stored; the half is
// linear, so this equals setting it first. Tall dense matrices retain original
// bit labels; compact columns keep their admission coordinates.
template <bool OneWarp, bool Mapped = false>
__device__ bool insert_column(LsdMatrix h, int bit, uint64_t *basis, uint64_t *present,
                              uint64_t *temp, int coefficient_bit = -1, int *pivot_column = nullptr) {
    const int width = h.check_words + h.row_words, tid = threadIdx.x;
    if (coefficient_bit < 0) coefficient_bit = bit;
    __shared__ int pivot, fresh;
    for (int k = tid; k < width; k += blockDim.x)
        temp[k] = 0;
    RepairSync<OneWarp>::join();
    if (tid == 0) {
        for (int e = h.col_ptr[bit]; e < h.col_ptr[bit + 1]; ++e) {
            int r = h.col_ind[e];
            if constexpr (Mapped) r = h.global_to_local[r];
            temp[r >> 6] ^= 1ULL << (r & 63);
        }
        if (!pivot_column)
            temp[h.check_words + (coefficient_bit >> 6)] = 1ULL << (coefficient_bit & 63);
    }
    RepairSync<OneWarp>::join();
    while (true) {
        if (tid == 0) {
            pivot = highest_check<Mapped>(h, temp);
            fresh = pivot >= 0 && !((present[pivot >> 6] >> (pivot & 63)) & 1ULL);
        }
        RepairSync<OneWarp>::join();
        // Snapshot control before the XOR barrier. Reading shared `fresh`
        // after that barrier would race the control lane publishing the next
        // pivot when another warp is still deciding whether to loop.
        const int this_pivot = pivot;
        const bool this_fresh = fresh != 0;
        if (this_pivot < 0)
            return false;
        auto row = basis + size_t(this_pivot) * width;
        if (this_fresh) {
            const int self = pivot_column ? h.check_words + (this_pivot >> 6) : -1;
            for (int k = tid; k < width; k += blockDim.x)
                row[k] = temp[k] ^ (k == self ? 1ULL << (this_pivot & 63) : 0ULL);
            // The basis row and its availability bit have one publication
            // barrier below. No reader uses either before the whole group
            // joins, and only the control lane owns this mask word.
            if (tid == 0) {
                present[this_pivot >> 6] |= 1ULL << (this_pivot & 63);
                if (pivot_column) pivot_column[this_pivot] = bit;
            }
        } else {
            xor_packed_words(temp, row, width, tid, int(blockDim.x));
        }
        RepairSync<OneWarp>::join();
        if (this_fresh)
            return true;
    }
}
// A retained residual includes both the unsatisfied checks and the coefficient
// combination already eliminated. Immutable echelon generators make reduction
// linear: merging disjoint clusters XORs their rows before further reduction.
template <bool OneWarp, bool Mapped = false>
__device__ bool reduce_residual(LsdMatrix h, const uint64_t *basis,
                                const uint64_t *present, uint64_t *temp) {
    const int width = h.check_words + h.row_words, tid = threadIdx.x;
    __shared__ int pivot, valid;
    while (true) {
        if (tid == 0) {
            pivot = highest_check<Mapped>(h, temp, present);
        }
        RepairSync<OneWarp>::join();
        if (pivot < 0)
            break;
        xor_packed_words(temp, basis + size_t(pivot) * width, width, tid, int(blockDim.x));
        RepairSync<OneWarp>::join();
    }
    if (tid == 0)
        valid = highest(temp, h.check_words) < 0;
    RepairSync<OneWarp>::join();
    return valid;
}
// The same pivot chains on one warp, for pivot-labelled rows of at most 64
// words (m <= 2,048): lane l holds check word l and coefficient word l in
// registers, the next pivot is one ballot and one shuffle, and each step XORs
// one coalesced basis row. Pivots, XORs and their order are the block
// chain's, so every row is the same, with no block join and no round trip
// through `temp`. Called by the 32 lanes of one warp; the result is uniform.
__device__ __forceinline__ int warp_highest(uint64_t word, bool live) {
    const unsigned words = __ballot_sync(0xffffffffU, live && word != 0);
    if (!words) return -1;
    const int top = 31 - __clz(words);
    return top * 64 + 63 - __clzll(__shfl_sync(0xffffffffU, word, top));
}
// With Capture, a dependent column leaves its coefficient half, in pivot labels, in the one `witness` row (the
// second stage's arena row; null keeps nothing). Without it the pack is empty: the order-0 signature.
template <bool Capture = false, class... Witness>
__device__ bool insert_column_lanes(const LsdMatrix &h, int bit, uint64_t *basis, uint64_t *present,
                                    int *pivot_column, Witness... witness) {
    const int cw = h.check_words, width = 2 * cw, lane = threadIdx.x & 31;
    const bool live = lane < cw;
    uint64_t c = 0, k = 0;
    const uint64_t pres = live ? present[lane] : 0;
    for (int e = h.col_ptr[bit]; e < h.col_ptr[bit + 1]; ++e) {
        const int r = h.col_ind[e];
        if ((r >> 6) == lane) c ^= 1ULL << (r & 63);
    }
    while (true) {
        const int pivot = warp_highest(c, live);
        const bool is_present = pivot >= 0 &&
            ((__shfl_sync(0xffffffffU, pres, pivot >> 6) >> (pivot & 63)) & 1ULL);
        if constexpr (Capture) {
            if (pivot < 0) {
                uint64_t* const row = (witness, ...);
                if (row && live) row[lane] = k;
                return false;
            }
        } else {
            if (pivot < 0)
                return false;
        }
        auto row = basis + size_t(pivot) * width;
        if (!is_present) {
            if (live) {
                row[lane] = c;
                row[cw + lane] = k ^ (lane == (pivot >> 6) ? 1ULL << (pivot & 63) : 0ULL);
                if (lane == (pivot >> 6)) present[lane] = pres | 1ULL << (pivot & 63);
            }
            if (lane == 0) pivot_column[pivot] = bit;
            return true;
        }
        if (live) {
            c ^= row[lane];
            k ^= row[cw + lane];
        }
    }
}
__device__ bool reduce_residual_lanes(const LsdMatrix &h, const uint64_t *basis, const uint64_t *present,
                                      uint64_t *residual) {
    const int cw = h.check_words, width = 2 * cw, lane = threadIdx.x & 31;
    const bool live = lane < cw;
    uint64_t c = live ? residual[lane] : 0, k = live ? residual[cw + lane] : 0;
    const uint64_t pres = live ? present[lane] : 0;
    while (true) {
        const int pivot = warp_highest(c & pres, live);
        if (pivot < 0) break;
        if (live) {
            const auto row = basis + size_t(pivot) * width;
            c ^= row[lane];
            k ^= row[cw + lane];
        }
    }
    if (live) {
        residual[lane] = c;
        residual[cw + lane] = k;
    }
    return __ballot_sync(0xffffffffU, live && c != 0) == 0;
}
// The wide kernels' warp chain: the same chains for pivot-labelled rows of up
// to 32 K words a half (kChainWords: m <= 8,192; kWiderChainWords: m <= 22,528),
// lane l holding words l, l + 32, ... in K register slots; the next pivot is a
// ballot a slot and one shuffle. Slots are indexed only by unrolled constants (a
// runtime index would move a row to local memory). The one-slot functions above
// stay as they are.
constexpr int kChainWords = 4;
template <int K>
__device__ __forceinline__ int warp_highest_slots(const uint64_t (&word)[K], const bool (&live)[K]) {
#pragma unroll
    for (int j = K - 1; j >= 0; --j) {
        const unsigned words = __ballot_sync(0xffffffffU, live[j] && word[j] != 0);
        if (!words) continue;
        const int top = 31 - __clz(words);
        return (32 * j + top) * 64 + 63 - __clzll(__shfl_sync(0xffffffffU, word[j], top));
    }
    return -1;
}
// Word w of a lane-held row, on every lane.
template <int K>
__device__ __forceinline__ uint64_t warp_word(const uint64_t (&v)[K], int w) {
    uint64_t x = 0;
#pragma unroll
    for (int j = 0; j < K; ++j)
        x |= (uint64_t(0) - uint64_t(j == (w >> 5))) & __shfl_sync(0xffffffffU, v[j], w & 31);
    return x;
}
// With Capture, as insert_column_lanes: a dependent column leaves its coefficient half in the one `witness` row.
template <int K, bool Capture = false, class... Witness>
__device__ bool insert_column_slots(const LsdMatrix &h, int bit, uint64_t *basis, uint64_t *present,
                                    int *pivot_column, Witness... witness) {
    const int cw = h.check_words, width = 2 * cw, lane = threadIdx.x & 31;
    bool live[K];
    uint64_t c[K], k[K], pres[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        live[j] = 32 * j + lane < cw;
        c[j] = k[j] = 0;
        pres[j] = live[j] ? present[32 * j + lane] : 0;
    }
    for (int e = h.col_ptr[bit]; e < h.col_ptr[bit + 1]; ++e) {
        const int r = h.col_ind[e];
#pragma unroll
        for (int j = 0; j < K; ++j)
            if ((r >> 6) == 32 * j + lane) c[j] ^= 1ULL << (r & 63);
    }
    while (true) {
        const int pivot = warp_highest_slots<K>(c, live);
        const bool is_present = pivot >= 0 && ((warp_word<K>(pres, pivot >> 6) >> (pivot & 63)) & 1ULL);
        if constexpr (Capture) {
            if (pivot < 0) {
                uint64_t* const row = (witness, ...);
#pragma unroll
                for (int j = 0; j < K; ++j)
                    if (row && live[j]) row[32 * j + lane] = k[j];
                return false;
            }
        } else {
            if (pivot < 0)
                return false;
        }
        auto row = basis + size_t(pivot) * width;
        if (!is_present) {
#pragma unroll
            for (int j = 0; j < K; ++j)
                if (live[j]) {
                    const int w = 32 * j + lane;
                    row[w] = c[j];
                    row[cw + w] = k[j] ^ (w == (pivot >> 6) ? 1ULL << (pivot & 63) : 0ULL);
                    if (w == (pivot >> 6)) present[w] = pres[j] | 1ULL << (pivot & 63);
                }
            if (lane == 0) pivot_column[pivot] = bit;
            return true;
        }
#pragma unroll
        for (int j = 0; j < K; ++j)
            if (live[j]) {
                c[j] ^= row[32 * j + lane];
                k[j] ^= row[cw + 32 * j + lane];
            }
    }
}
template <int K>
__device__ bool reduce_residual_slots(const LsdMatrix &h, const uint64_t *basis, const uint64_t *present,
                                      uint64_t *residual) {
    const int cw = h.check_words, width = 2 * cw, lane = threadIdx.x & 31;
    bool live[K], nonzero = false;
    uint64_t c[K], k[K], pres[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        live[j] = 32 * j + lane < cw;
        c[j] = live[j] ? residual[32 * j + lane] : 0;
        k[j] = live[j] ? residual[cw + 32 * j + lane] : 0;
        pres[j] = live[j] ? present[32 * j + lane] : 0;
    }
    while (true) {
        uint64_t masked[K];
#pragma unroll
        for (int j = 0; j < K; ++j) masked[j] = c[j] & pres[j];
        const int pivot = warp_highest_slots<K>(masked, live);
        if (pivot < 0) break;
        const auto row = basis + size_t(pivot) * width;
#pragma unroll
        for (int j = 0; j < K; ++j)
            if (live[j]) {
                c[j] ^= row[32 * j + lane];
                k[j] ^= row[cw + 32 * j + lane];
            }
    }
#pragma unroll
    for (int j = 0; j < K; ++j)
        if (live[j]) {
            residual[32 * j + lane] = c[j];
            residual[cw + 32 * j + lane] = k[j];
            nonzero |= c[j] != 0;
        }
    return __ballot_sync(0xffffffffU, nonzero) == 0;
}
// Exhausted-frontier fallback rebuilds the complete target exactly once.
template <bool OneWarp>
__device__ bool reduce_cluster(LsdMatrix h, int cluster, const int *check_owner,
                               const int *parent, const uint8_t *syndrome, const uint64_t *basis,
                               const uint64_t *present, uint64_t *temp) {
    const int width = h.check_words + h.row_words, tid = threadIdx.x;
    for (int k = tid; k < width; k += blockDim.x)
        temp[k] = 0;
    RepairSync<OneWarp>::join();
    for (int r = tid; r < h.checks; r += blockDim.x)
        if (syndrome[r] && (cluster < 0 || owner(check_owner[r], parent) == cluster))
            atomicOr(reinterpret_cast<unsigned long long *>(temp + (r >> 6)), 1ULL << (r & 63));
    RepairSync<OneWarp>::join();
    return reduce_residual<OneWarp>(h, basis, present, temp);
}
using lsd_detail::cheaper;

// Certified waves (lsd0_solve) cache each owned row's four cheapest eligible
// bits as sorted key images (lsd/shared/lsd_key_order.hpp) in slot memory,
// four words a row, sort candidates in certified_words() more slot words, and
// admit up to kCertified bits a wave, from a solve's first round.
constexpr int kRowCache = 4, kCertified = 32, kCertifiedSort = 2048;
// The sort words: a power of two (the bitonic network's) holding a key per row
// (the first sort, the per-cluster minima) and kCertified batch rows of 2 cw
// words; kCertifiedSort while m <= 2,048.
__host__ __device__ constexpr size_t certified_words(int m, int cw) {
    const size_t rows = size_t(2) * kCertified * size_t(cw);
    const size_t need = size_t(m) > rows ? size_t(m) : rows;
    size_t words = kCertifiedSort;
    while (words < need) words <<= 1;
    return words;
}
constexpr uint64_t kKeyNone = ~uint64_t(0), kKeyUnscanned = ~uint64_t(0) - 1, kKeyListed = ~uint64_t(0) - 2;
__device__ __forceinline__ uint64_t bit_key(int bit, const float* l, int n, int shift) {
    const int rank = ::ldpc::lsd_detail::cyclic_rank(bit, n, shift);
    return ::ldpc::lsd_detail::key_image(l[bit], uint32_t(rank));
}
__device__ __forceinline__ int key_bit(uint64_t key, int n, int shift) {
    return lsd_detail::cyclic_bit(int(uint32_t(key)), n, shift);
}
__device__ __forceinline__ void order2(uint64_t& a, uint64_t& b) {
    const uint64_t low = min(a, b);
    b = max(a, b);
    a = low;
}
// The four cheapest eligible bits of an owned row, for the calling warp. A
// bit of an owned row is eligible exactly when it is unowned: an admission
// claims or merges every check of its bit, so an owned bit and its checks
// share one root. Each lane keeps a sorted four; five butterfly rounds merge
// them with a fixed network (the smallest four of two sorted fours are the
// elementwise minima against the reversed other, a bitonic four, then
// sorted), so every lane ends with the row's four, kKeyNone past its end.
__device__ __forceinline__ void cheapest_four(const LsdMatrix& h, int row, const int* bit_owner, const float* l,
                                              int shift, uint64_t& t0, uint64_t& t1, uint64_t& t2, uint64_t& t3) {
    t0 = t1 = t2 = t3 = kKeyNone;
    const int end = h.row_ptr[row + 1];
    int e = h.row_ptr[row] + int(threadIdx.x & 31), bit = e < end ? h.row_ind[e] : -1;
    while (bit >= 0) {
        // The next index is in flight while this bit's owner and key load.
        e += 32;
        const int next = e < end ? h.row_ind[e] : -1;
        if (bit_owner[bit] < 0) {
            const uint64_t v = bit_key(bit, l, h.bits, shift);
            if (v < t3) {
                t3 = v;
                order2(t2, t3);
                order2(t1, t2);
                order2(t0, t1);
            }
        }
        bit = next;
    }
    for (int delta = 16; delta; delta >>= 1) {
        const uint64_t o0 = __shfl_xor_sync(0xffffffffU, t0, delta), o1 = __shfl_xor_sync(0xffffffffU, t1, delta);
        const uint64_t o2 = __shfl_xor_sync(0xffffffffU, t2, delta), o3 = __shfl_xor_sync(0xffffffffU, t3, delta);
        t0 = min(t0, o3);
        t1 = min(t1, o2);
        t2 = min(t2, o1);
        t3 = min(t3, o0);
        order2(t0, t2);
        order2(t1, t3);
        order2(t0, t1);
        order2(t2, t3);
    }
}
// Whether an owned row's cache does not hold its four cheapest unowned bits: it was never scanned, or one of them joined.
__device__ __forceinline__ bool row_stale(const uint64_t* cached, const int* bit_owner, int n, int shift) {
    bool stale = cached[0] == kKeyUnscanned;
    for (int t = 0; t < kRowCache && !stale && cached[t] != kKeyNone; ++t)
        stale = bit_owner[key_bit(cached[t], n, shift)] >= 0;
    return stale;
}
// Fills a row's cache, for the calling warp.
__device__ __forceinline__ void cache_row(const LsdMatrix& h, int row, const int* bit_owner, const float* l, int shift,
                                          uint64_t* key_cache) {
    uint64_t t0, t1, t2, t3;
    cheapest_four(h, row, bit_owner, l, shift, t0, t1, t2, t3);
    if ((threadIdx.x & 31) == 0) {
        uint64_t* cached = key_cache + size_t(row) * kRowCache;
        cached[0] = t0;
        cached[1] = t1;
        cached[2] = t2;
        cached[3] = t3;
    }
}
// Sorts keys[0, count) ascending, padding to a power of two of at least 32 with kKeyNone (count <= the buffer's power
// of two): a bitonic network over the block. The stages that compare keys 32 or more apart go through memory, one
// compare-exchange a pair; the rest of a merge stays within runs of 32 keys, each in the registers of a warp's lanes.
template <bool OneWarp>
__device__ void bitonic_sort(uint64_t* keys, int count) {
    int size = 32;
    while (size < count) size <<= 1;
    const int tid = int(threadIdx.x);
    for (int i = count + tid; i < size; i += int(blockDim.x)) keys[i] = kKeyNone;
    RepairSync<OneWarp>::join();
    for (int k = 32; k <= size; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int p = tid; p < size / 2; p += int(blockDim.x)) {
                const int low = ((p & ~(j - 1)) << 1) | (p & (j - 1)), high = low + j;
                const uint64_t a = keys[low], b = keys[high];
                if ((a > b) == ((low & k) == 0)) {
                    keys[low] = b;
                    keys[high] = a;
                }
            }
            RepairSync<OneWarp>::join();
        }
        for (int p = tid; p < size; p += int(blockDim.x)) {
            uint64_t key = keys[p];
            // The first pass sorts the runs themselves.
            for (int run = k == 32 ? 2 : k; run <= k; run <<= 1)
                for (int j = min(run >> 1, 16); j; j >>= 1) {
                    const uint64_t other = __shfl_xor_sync(0xffffffffU, key, j);
                    key = ((p & j) == 0) == ((p & run) == 0) ? min(key, other) : max(key, other);
                }
            keys[p] = key;
        }
        RepairSync<OneWarp>::join();
    }
}
// The first `cap` distinct keys of sorted keys[0, count), written in order by
// the calling warp; returns how many (uniform).
__device__ int distinct_prefix(const uint64_t* keys, int count, uint64_t* out, int cap) {
    const int lane = int(threadIdx.x & 31);
    int written = 0;
    for (int base = 0; base < count && written < cap; base += 32) {
        const int i = base + lane;
        const bool distinct = i < count && (i == 0 || keys[i] != keys[i - 1]);
        const unsigned mask = __ballot_sync(0xffffffffU, distinct);
        const int at = written + __popc(mask & ((1U << lane) - 1));
        if (distinct && at < cap) out[at] = keys[i];
        written += __popc(mask);
    }
    return min(written, cap);
}

// Both certified batches end here, after the join that follows admission:
// publish the admitted columns (generator rows, masks, labels, ownership) and
// return their count (uniform).
template <bool OneWarp>
__device__ __forceinline__ int publish_admitted(const LsdMatrix& h, int A, const uint64_t* keys, int admitted,
                                                int shift, uint64_t* basis, uint64_t* present, int* pivot_column,
                                                int* check_owner, int* bit_owner, const uint64_t* scratch,
                                                const int* batch_pivot) {
    const int width = 2 * h.check_words, n = h.bits, tid = int(threadIdx.x), lane = tid & 31;
    const int warps = int(blockDim.x) / 32;
    for (int i = tid / 32; i < admitted; i += warps) {
        const int c = key_bit(keys[i], n, shift), p = batch_pivot[i];
        if (p >= 0)
            for (int w = lane; w < width; w += 32) basis[size_t(p) * width + w] = scratch[size_t(i) * width + w];
        // Two columns of the batch may share an unowned check.
        for (int e = h.col_ptr[c] + lane; e < h.col_ptr[c + 1]; e += 32)
            atomicCAS(check_owner + h.col_ind[e], -1, A);
        if (lane == 0) {
            bit_owner[c] = A;
            if (p >= 0) {
                pivot_column[p] = c;
                atomicOr(reinterpret_cast<unsigned long long*>(present + (p >> 6)), 1ULL << (p & 63));
            }
        }
    }
    RepairSync<OneWarp>::join();
    return admitted;
}

// A certified wave's merge-free prefix t_0 .. t_{count-1} joins cluster A as
// one batch, with the one-bit sequence's rows. Each column's pivot chain first
// runs against the generators present before the batch, a warp a column in
// parallel (no such row is written until the batch ends, and a chain XORs the
// same rows in the same order whatever runs beside it); one warp then finishes
// the chains in canonical order against the batch's own new generators and the
// old ones, so every generator is the row the sequential inserts write. A's
// residual is reduced once against the final rows: its reduced form is unique,
// so it equals insert-by-insert reduction. Validity only turns on at a fresh
// pivot and stays on, so only when the final residual is zero is the first
// valid insert located, insert by insert, and the admissions after it dropped.
// `scratch` holds kCertified rows of 2 cw words (the certified sort's slot
// words); `batch_pivot` (shared) gets each admitted column's pivot, -1 for a
// dependent column, for the caller's history. Called by the whole block;
// returns the admissions made (uniform).
template <bool OneWarp>
__device__ int batched_admission(const LsdMatrix& h, int A, const uint64_t* keys, int count, int shift,
                                 uint64_t* basis, uint64_t* present, uint64_t* residuals, int* pivot_column,
                                 int* check_owner, int* bit_owner, int* sizes, int* valid, uint64_t* scratch,
                                 int* batch_pivot) {
    const int cw = h.check_words, width = 2 * cw, n = h.bits, tid = int(threadIdx.x), lane = tid & 31;
    const int warps = int(blockDim.x) / 32;
    const bool live = lane < cw;
    __shared__ int batch_admitted;
    const uint64_t pres = live ? present[lane] : 0;
    for (int i = tid / 32; i < count; i += warps) {
        const int c = key_bit(keys[i], n, shift);
        uint64_t v = 0, k = 0;
        for (int e = h.col_ptr[c]; e < h.col_ptr[c + 1]; ++e) {
            const int r = h.col_ind[e];
            if ((r >> 6) == lane) v ^= 1ULL << (r & 63);
        }
        while (true) {
            const int pivot = warp_highest(v, live);
            if (pivot < 0 || !((__shfl_sync(0xffffffffU, pres, pivot >> 6) >> (pivot & 63)) & 1ULL)) break;
            if (live) {
                const auto row = basis + size_t(pivot) * width;
                v ^= row[lane];
                k ^= row[cw + lane];
            }
        }
        if (live) {
            scratch[size_t(i) * width + lane] = v;
            scratch[size_t(i) * width + cw + lane] = k;
        }
    }
    RepairSync<OneWarp>::join();
    if (tid < 32) {
        // Lane l holds word l of the batch's new pivot mask and column l's pivot.
        uint64_t fresh = 0;
        int mine = -1;
        const auto row_of = [&](int pivot) -> const uint64_t* {
            if ((__shfl_sync(0xffffffffU, pres, pivot >> 6) >> (pivot & 63)) & 1ULL)
                return basis + size_t(pivot) * width;
            return scratch + size_t(__ffs(__ballot_sync(0xffffffffU, mine == pivot)) - 1) * width;
        };
        const auto pivot_bit = [&](int pivot) {
            return (((__shfl_sync(0xffffffffU, pres, pivot >> 6) | __shfl_sync(0xffffffffU, fresh, pivot >> 6))
                     >> (pivot & 63)) & 1ULL) != 0;
        };
        for (int i = 0; i < count; ++i) {
            uint64_t v = live ? scratch[size_t(i) * width + lane] : 0, k = live ? scratch[size_t(i) * width + cw + lane] : 0;
            int pivot = warp_highest(v, live);
            while (pivot >= 0 && pivot_bit(pivot)) {
                const uint64_t* row = row_of(pivot);
                if (live) {
                    v ^= row[lane];
                    k ^= row[cw + lane];
                }
                pivot = warp_highest(v, live);
            }
            if (pivot >= 0) {
                if (lane == (pivot >> 6)) {
                    k ^= 1ULL << (pivot & 63);
                    fresh |= 1ULL << (pivot & 63);
                }
                if (live) {
                    scratch[size_t(i) * width + lane] = v;
                    scratch[size_t(i) * width + cw + lane] = k;
                }
            }
            if (lane == i) mine = pivot;
            __syncwarp();
        }
        // A's residual against the final rows; zero means some insert made A valid.
        uint64_t* residual = residuals + size_t(A) * width;
        uint64_t r = live ? residual[lane] : 0, rk = live ? residual[cw + lane] : 0;
        const auto reduce = [&](uint64_t mask_fresh) {
            while (true) {
                const uint64_t mask = pres | mask_fresh;
                const int pivot = warp_highest(r & mask, live);
                if (pivot < 0) break;
                const uint64_t* row = row_of(pivot);
                if (live) {
                    r ^= row[lane];
                    rk ^= row[cw + lane];
                }
            }
        };
        reduce(fresh);
        int admitted = count;
        bool now_valid = __ballot_sync(0xffffffffU, live && r != 0) == 0;
        if (now_valid) {
            // Insert by insert, as the one-bit sequence reduces, up to the first
            // insert after which the residual is zero (the row in memory is
            // still the one before the batch).
            r = live ? residual[lane] : 0;
            rk = live ? residual[cw + lane] : 0;
            uint64_t upto = 0;
            for (int i = 0; i < count; ++i) {
                const int p = __shfl_sync(0xffffffffU, mine, i);
                if (p < 0) continue;
                if (lane == (p >> 6)) upto |= 1ULL << (p & 63);
                reduce(upto);
                if (__ballot_sync(0xffffffffU, live && r != 0) == 0) {
                    admitted = i + 1;
                    break;
                }
            }
        }
        if (live) {
            residual[lane] = r;
            residual[cw + lane] = rk;
        }
        if (lane < count) batch_pivot[lane] = lane < admitted ? mine : -2;
        __syncwarp();
        if (lane == 0) {
            batch_admitted = admitted;
            valid[A] = now_valid;
            sizes[A] += admitted;
        }
    }
    RepairSync<OneWarp>::join();
    return publish_admitted<OneWarp>(h, A, keys, batch_admitted, shift, basis, present, pivot_column,
                                     check_owner, bit_owner, scratch, batch_pivot);
}

// The wide kernel's certified batch: batched_admission with rows lane-held in
// the K slots of insert_column_slots.
template <bool OneWarp, int K>
__device__ int batched_admission_slots(const LsdMatrix& h, int A, const uint64_t* keys, int count, int shift,
                                 uint64_t* basis, uint64_t* present, uint64_t* residuals, int* pivot_column,
                                 int* check_owner, int* bit_owner, int* sizes, int* valid, uint64_t* scratch,
                                 int* batch_pivot) {
    const int cw = h.check_words, width = 2 * cw, n = h.bits, tid = int(threadIdx.x), lane = tid & 31;
    const int warps = int(blockDim.x) / 32;
    bool live[K];
#pragma unroll
    for (int j = 0; j < K; ++j) live[j] = 32 * j + lane < cw;
    __shared__ int batch_admitted;
    uint64_t pres[K];
#pragma unroll
    for (int j = 0; j < K; ++j) pres[j] = live[j] ? present[32 * j + lane] : 0;
    for (int i = tid / 32; i < count; i += warps) {
        const int c = key_bit(keys[i], n, shift);
        uint64_t v[K], k[K];
#pragma unroll
        for (int j = 0; j < K; ++j) v[j] = k[j] = 0;
        for (int e = h.col_ptr[c]; e < h.col_ptr[c + 1]; ++e) {
            const int r = h.col_ind[e];
#pragma unroll
            for (int j = 0; j < K; ++j)
                if ((r >> 6) == 32 * j + lane) v[j] ^= 1ULL << (r & 63);
        }
        while (true) {
            const int pivot = warp_highest_slots<K>(v, live);
            if (pivot < 0 || !((warp_word<K>(pres, pivot >> 6) >> (pivot & 63)) & 1ULL)) break;
#pragma unroll
            for (int j = 0; j < K; ++j)
                if (live[j]) {
                    const auto row = basis + size_t(pivot) * width;
                    v[j] ^= row[32 * j + lane];
                    k[j] ^= row[cw + 32 * j + lane];
                }
        }
#pragma unroll
        for (int j = 0; j < K; ++j)
            if (live[j]) {
                scratch[size_t(i) * width + 32 * j + lane] = v[j];
                scratch[size_t(i) * width + cw + 32 * j + lane] = k[j];
            }
    }
    RepairSync<OneWarp>::join();
    if (tid < 32) {
        // Lane l holds its slots of the batch's new pivot mask and column l's pivot.
        uint64_t fresh[K];
#pragma unroll
        for (int j = 0; j < K; ++j) fresh[j] = 0;
        int mine = -1;
        const auto row_of = [&](int pivot) -> const uint64_t* {
            if ((warp_word<K>(pres, pivot >> 6) >> (pivot & 63)) & 1ULL)
                return basis + size_t(pivot) * width;
            return scratch + size_t(__ffs(__ballot_sync(0xffffffffU, mine == pivot)) - 1) * width;
        };
        const auto pivot_bit = [&](int pivot) {
            return (((warp_word<K>(pres, pivot >> 6) | warp_word<K>(fresh, pivot >> 6))
                     >> (pivot & 63)) & 1ULL) != 0;
        };
        for (int i = 0; i < count; ++i) {
            uint64_t v[K], k[K];
#pragma unroll
            for (int j = 0; j < K; ++j) {
                v[j] = live[j] ? scratch[size_t(i) * width + 32 * j + lane] : 0;
                k[j] = live[j] ? scratch[size_t(i) * width + cw + 32 * j + lane] : 0;
            }
            int pivot = warp_highest_slots<K>(v, live);
            while (pivot >= 0 && pivot_bit(pivot)) {
                const uint64_t* row = row_of(pivot);
#pragma unroll
                for (int j = 0; j < K; ++j)
                    if (live[j]) {
                        v[j] ^= row[32 * j + lane];
                        k[j] ^= row[cw + 32 * j + lane];
                    }
                pivot = warp_highest_slots<K>(v, live);
            }
            if (pivot >= 0) {
#pragma unroll
                for (int j = 0; j < K; ++j)
                    if (32 * j + lane == (pivot >> 6)) {
                        k[j] ^= 1ULL << (pivot & 63);
                        fresh[j] |= 1ULL << (pivot & 63);
                    }
#pragma unroll
                for (int j = 0; j < K; ++j)
                    if (live[j]) {
                        scratch[size_t(i) * width + 32 * j + lane] = v[j];
                        scratch[size_t(i) * width + cw + 32 * j + lane] = k[j];
                    }
            }
            if (lane == i) mine = pivot;
            __syncwarp();
        }
        // A's residual against the final rows; zero means some insert made A valid.
        uint64_t* residual = residuals + size_t(A) * width;
        uint64_t r[K], rk[K];
#pragma unroll
        for (int j = 0; j < K; ++j) {
            r[j] = live[j] ? residual[32 * j + lane] : 0;
            rk[j] = live[j] ? residual[cw + 32 * j + lane] : 0;
        }
        const auto reduce = [&](const uint64_t (&mask_fresh)[K]) {
            while (true) {
                uint64_t masked[K];
#pragma unroll
                for (int j = 0; j < K; ++j) masked[j] = r[j] & (pres[j] | mask_fresh[j]);
                const int pivot = warp_highest_slots<K>(masked, live);
                if (pivot < 0) break;
                const uint64_t* row = row_of(pivot);
#pragma unroll
                for (int j = 0; j < K; ++j)
                    if (live[j]) {
                        r[j] ^= row[32 * j + lane];
                        rk[j] ^= row[cw + 32 * j + lane];
                    }
            }
        };
        const auto zero = [&]() {
            bool nonzero = false;
#pragma unroll
            for (int j = 0; j < K; ++j) nonzero |= live[j] && r[j] != 0;
            return __ballot_sync(0xffffffffU, nonzero) == 0;
        };
        reduce(fresh);
        int admitted = count;
        bool now_valid = zero();
        if (now_valid) {
            // Insert by insert, as the one-bit sequence reduces, up to the first
            // insert after which the residual is zero (the row in memory is
            // still the one before the batch).
            uint64_t upto[K];
#pragma unroll
            for (int j = 0; j < K; ++j) {
                r[j] = live[j] ? residual[32 * j + lane] : 0;
                rk[j] = live[j] ? residual[cw + 32 * j + lane] : 0;
                upto[j] = 0;
            }
            for (int i = 0; i < count; ++i) {
                const int p = __shfl_sync(0xffffffffU, mine, i);
                if (p < 0) continue;
#pragma unroll
                for (int j = 0; j < K; ++j)
                    if (32 * j + lane == (p >> 6)) upto[j] |= 1ULL << (p & 63);
                reduce(upto);
                if (zero()) {
                    admitted = i + 1;
                    break;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < K; ++j)
            if (live[j]) {
                residual[32 * j + lane] = r[j];
                residual[cw + 32 * j + lane] = rk[j];
            }
        if (lane < count) batch_pivot[lane] = lane < admitted ? mine : -2;
        __syncwarp();
        if (lane == 0) {
            batch_admitted = admitted;
            valid[A] = now_valid;
            sizes[A] += admitted;
        }
    }
    RepairSync<OneWarp>::join();
    return publish_admitted<OneWarp>(h, A, keys, batch_admitted, shift, basis, present, pivot_column,
                                     check_owner, bit_owner, scratch, batch_pivot);
}

// Ordered compaction over the whole block: every id < count whose predicate
// holds is emitted with its rank among them, in ascending id order. Each
// thread takes a contiguous run of ids; a warp scan and a prefix of warp
// totals place the runs, so two joins cover any count. The final join
// publishes every emitted write. Returns the number of ids (uniform).
template <bool OneWarp, class Predicate, class Emit>
__device__ int ordered_compaction(int count, Predicate predicate, Emit emit) {
    __shared__ int warp_total[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
    const int per = (count + int(blockDim.x) - 1) / int(blockDim.x);
    const int first = min(count, tid * per), last = min(count, first + per);
    int local = 0;
    for (int id = first; id < last; ++id)
        local += predicate(id) ? 1 : 0;
    int inclusive = local;
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffU, inclusive, offset);
        if (lane >= offset) inclusive += other;
    }
    if (lane == 31) warp_total[warp] = inclusive;
    RepairSync<OneWarp>::join();
    // Lane w holds warp w's total: one load and a warp scan place every run.
    const int mine = lane < warps ? warp_total[lane] : 0;
    int prefix = mine;
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffU, prefix, offset);
        if (lane >= offset) prefix += other;
    }
    int rank = inclusive - local + __shfl_sync(0xffffffffU, prefix - mine, warp);
    const int total = __shfl_sync(0xffffffffU, prefix, 31);
    for (int id = first; id < last; ++id)
        if (predicate(id)) emit(id, rank++);
    RepairSync<OneWarp>::join();
    return total;
}

// Largest live cluster wins; the lower ID breaks equal-size ties. This
// associative integer reduction only chooses the canonical merge destination.
template <bool OneWarp>
__device__ int largest_merge(int clusters, const int *merge, const int *live, const int *sizes) {
    __shared__ int warp_best[32], winner;
    const int tid = threadIdx.x, lane = tid & 31;
    int best = -1;
    for (int c = tid; c < clusters; c += blockDim.x)
        if (merge[c] && live[c] &&
            (best < 0 || sizes[c] > sizes[best] || (sizes[c] == sizes[best] && c < best)))
            best = c;
    for (int offset = 16; offset; offset >>= 1) {
        const int other = __shfl_down_sync(0xffffffffU, best, offset);
        if (other >= 0 && (best < 0 || sizes[other] > sizes[best] ||
                          (sizes[other] == sizes[best] && other < best))) best = other;
    }
    if (!lane) warp_best[tid / 32] = best;
    RepairSync<OneWarp>::join();
    if (tid < 32) {
        best = tid < blockDim.x / 32 ? warp_best[tid] : -1;
        for (int offset = 16; offset; offset >>= 1) {
            const int other = __shfl_down_sync(0xffffffffU, best, offset);
            if (other >= 0 && (best < 0 || sizes[other] > sizes[best] ||
                              (sizes[other] == sizes[best] && other < best))) best = other;
        }
        if (!tid) winner = best;
    }
    RepairSync<OneWarp>::join();
    return winner;
}

// Spend the block on one frozen frontier. Late rounds commonly have one
// large cluster, so assigning one thread per cluster leaves almost the whole
// GPU idle while that thread scans every edge. The preceding row-cache join
// publishes canonical check owners. Rows are disjoint lane work;
// the associative (key, cyclic rank) reduction preserves the exact minimum.
template <class T, bool OneWarp>
__device__ int best_frontier(LsdMatrix h, int cluster, const int *check_owner,
                             const int *row_best, const T *llrs, int shift) {
    __shared__ int warp_best[32], winner;
    const int tid = threadIdx.x;
    int best = -1;
    for (int row = tid; row < h.checks; row += blockDim.x) {
        if (check_owner[row] == cluster) {
            const int bit = row_best[row];
            if (bit >= 0 && (best < 0 || cheaper(bit, best, llrs, h.bits, shift)))
                best = bit;
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        int other = __shfl_down_sync(0xffffffffU, best, delta);
        if ((tid & 31) + delta < 32 && other >= 0 &&
            (best < 0 || cheaper(other, best, llrs, h.bits, shift)))
            best = other;
    }
    if ((tid & 31) == 0)
        warp_best[tid >> 5] = best;
    RepairSync<OneWarp>::join();
    if (tid == 0) {
        winner = -1;
        for (unsigned warp = 0; warp < blockDim.x / 32; ++warp) {
            int bit = warp_best[warp];
            if (bit >= 0 && (winner < 0 || cheaper(bit, winner, llrs, h.bits, shift)))
                winner = bit;
        }
    }
    RepairSync<OneWarp>::join();
    return winner;
}

// Independent frozen clusters share a block without any ownership mutation.
// Warp-local reductions use the same total key order as the block path.
template <class T>
__device__ int best_frontier_warp(LsdMatrix h, int cluster, const int *check_owner,
                                  const int *row_best, const T *llrs, int shift) {
    const int lane = threadIdx.x & 31;
    int best = -1;
    for (int row = lane; row < h.checks; row += 32) {
        if (check_owner[row] == cluster) {
            const int bit = row_best[row];
            if (bit >= 0 && (best < 0 || cheaper(bit, best, llrs, h.bits, shift)))
                best = bit;
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        int other = __shfl_down_sync(0xffffffffU, best, delta);
        if (lane + delta < 32 && other >= 0 &&
            (best < 0 || cheaper(other, best, llrs, h.bits, shift)))
            best = other;
    }
    return __shfl_sync(0xffffffffU, best, 0);
}

// A warp reads one frozen frontier in sorted (key, cyclic rank) order.
// Ballot prefixes assign disjoint output slots without atomics; truncation
// retains the exact first cap candidates.
__device__ int sorted_frontier_warp(LsdMatrix h, int cluster, const int *check_owner,
                                     const int *bit_owner, const int *parent,
                                     const int *order, int *selected, int cap) {
    const int lane = threadIdx.x & 31;
    int count = 0;
    for (unsigned first = 0; first < unsigned(h.bits) && count < cap; first += 32) {
        const unsigned index = first + unsigned(lane);
        const int bit = index < unsigned(h.bits) ? order[index] : -1;
        bool eligible = false;
        if (bit >= 0 && owner(bit_owner[bit], parent) != cluster)
            for (int e = h.col_ptr[bit]; e < h.col_ptr[bit + 1]; ++e)
                if (owner(check_owner[h.col_ind[e]], parent) == cluster) {
                    eligible = true;
                    break;
                }
        const unsigned candidates = __ballot_sync(0xffffffffU, eligible);
        const int offset = __popc(candidates & ((1U << lane) - 1));
        if (eligible && offset < cap - count)
            selected[count + offset] = bit;
        count += min(__popc(candidates), cap - count);
    }
    return count;
}

// Preserve the one exact LSD comparator; the merge owns only index movement.
template <class T, bool OneWarp, bool Radix = false>
__device__ void sort_bits(int *&order, int *&scratch, int n, const T *llrs, int shift) {
    const auto less = [&](int a, int b) { return cheaper(a, b, llrs, n, shift); };
    if constexpr (Radix) lsd_detail::radix_runs<T, 128>(order, n, llrs, shift);
    lsd_detail::cooperative_merge<RepairSync<OneWarp>>(order, scratch, n, less, Radix ? 512 : 1);
}
} // namespace
