// gpu/lsd_decoder.cu
//
// LSD-0 on CUDA. One block solves one shot, and its threads work on the
// clusters together. The candidates of a round are read before any cluster
// changes, and the clusters change in ascending order, which gives the CPU's
// result.
//
// The device functions of a solve are in lsd_device_primitives.inc, included at
// its own site.

#include "../../core/gpu/repair_decoder.cuh"
#include "lsd_decoder.hpp"
#include "cooperative_merge.cuh"
#include "key_order.cuh"
#include "radix_runs.cuh"
namespace ldpc::gpu {
// The compact-coordinate and overflow view belongs to
// LSD. Maps are attached per worker slot.
struct LsdMatrix : RepairMatrix {
    int local_columns = 0, local_rows = 0;
    unsigned* arena_overflow_ids = nullptr;
    unsigned* arena_overflow_count = nullptr;
    int* global_to_local = nullptr;
    int* local_to_global = nullptr;
};
#include "lsd_device_primitives.inc"

// One frozen cluster A's certified prefix, for a certified wave (lsd0_solve):
// while no merge happens A's frontier only loses admitted bits and gains the
// bits an admission exposes (rows A newly owns, and bits a row's admitted
// cached bits uncover), so the one-bit wave's pick i rounds later is A's i-th
// cheapest frontier bit t_i exactly when no exposure of t_0 .. t_{i-1} is
// cheaper. Candidates: the first kCertified distinct cached keys of A's rows;
// the kCertified-th distinct row minimum bounds them, so gathering every cached
// key at or below it and sorting gives exactly that prefix, and a row's
// uncached eligible bits are dearer than its fourth cached one, so an admitted
// row minimum's scan finds any of them that could cut in (the sort words hold
// a key per row, certified_words()). A lane per check of a candidate then finds
// the cheapest bit that the candidate's admission exposes, from the rows of its
// checks (A's rows lose it, unowned rows join A), leaving out candidates and keys
// dearer than the last candidate; a check of another cluster makes it merging. A
// row answers from its cache, which an unowned row gets when a candidate first
// reaches it; where all four cached bits are candidates, the bits it hides are
// dearer than the fourth, so a warp walks the row for that candidate alone. The cut:
// t_j follows only while it is cheaper than every exposure so far and no
// earlier candidate merged. The sort runs in slot memory after the row cache
// (static shared memory would cap the batch kernel's resident blocks). Called by
// the whole block; `keys` gets the candidates, and the three results are
// uniform: the candidates, the cut (a merging last candidate included) and the
// merge-free prefix (a lone candidate, whose merges no scan flags, is not in it).
template <bool OneWarp, int K>
__device__ void certify_prefix(const LsdMatrix& h, int A, const int* check_owner, const int* bit_owner,
                               uint64_t* key_cache, const float* l, int shift, uint64_t* cert_sort,
                               uint64_t* cert_keys, int& found_out, int& cut_out, int& lean_out) {
    __shared__ uint64_t cert_exposure[kCertified];
    __shared__ int cert_merges[kCertified], cert_count, cert_hidden, cert_nc, cert_j, cert_lean;
    const int m = h.checks, n = h.bits, tid = int(threadIdx.x), lane = tid & 31, warps = int(blockDim.x) / 32;
    const int capacity = K == 1 ? kCertifiedSort : int(certified_words(m, h.check_words));
    if (tid == 0) cert_count = 0;
    RepairSync<OneWarp>::join();
    for (int row = tid; row < m; row += blockDim.x)
        if (check_owner[row] == A) {
            const uint64_t first = key_cache[size_t(row) * kRowCache];
            if (first != kKeyNone) cert_sort[atomicAdd(&cert_count, 1)] = first;
        }
    RepairSync<OneWarp>::join();
    int count = cert_count;
    bitonic_sort<OneWarp>(cert_sort, count);
    if (tid < 32) {
        const int found = distinct_prefix(cert_sort, count, cert_keys, kCertified);
        if (lane == 0) cert_nc = found;
    }
    RepairSync<OneWarp>::join();
    if (cert_nc >= 2) {
        const uint64_t bound = cert_keys[cert_nc - 1];
        if (tid == 0) cert_count = 0;
        RepairSync<OneWarp>::join();
        for (int row = tid; row < m; row += blockDim.x)
            if (check_owner[row] == A)
                for (int t = 0; t < kRowCache; ++t) {
                    const uint64_t key = key_cache[size_t(row) * kRowCache + t];
                    if (key > bound) break;
                    const int at = atomicAdd(&cert_count, 1);
                    if (at < capacity) cert_sort[at] = key;
                }
        RepairSync<OneWarp>::join();
        count = cert_count;
        // An overflow keeps the row-minimum prefix, which is exact too.
        if (count <= capacity) {
            bitonic_sort<OneWarp>(cert_sort, count);
            if (tid < 32) {
                const int found = distinct_prefix(cert_sort, count, cert_keys, kCertified);
                if (lane == 0) cert_nc = found;
            }
        }
        RepairSync<OneWarp>::join();
    }
    const int candidates = cert_nc;
    if (candidates >= 2) {
        const uint64_t last = cert_keys[candidates - 1];
        const auto candidate = [&](uint64_t key) {
            int low = 0, high = candidates;
            while (low < high) {
                const int mid = (low + high) >> 1;
                if (cert_keys[mid] < key) low = mid + 1;
                else high = mid;
            }
            return low < candidates && cert_keys[low] == key;
        };
        // Candidate c of lane tid, whose checks take every `apart`-th lane from tid on.
        const int apart = int(blockDim.x) / candidates, own = tid % candidates;
        const bool reads = tid < apart * candidates;
        const int c = key_bit(cert_keys[own], n, shift), stop = reads ? h.col_ptr[c + 1] : 0;
        const int start = reads ? h.col_ptr[c] + tid / candidates : 0;
        if (tid < candidates) {
            cert_exposure[tid] = kKeyNone;
            cert_merges[tid] = 0;
        }
        if (tid == 0) cert_count = cert_hidden = 0;
        RepairSync<OneWarp>::join();
        // The unowned rows that no candidate reached before, listed once each and scanned.
        for (int e = start; e < stop; e += apart) {
            const int r = h.col_ind[e], root = check_owner[r];
            auto* first = reinterpret_cast<unsigned long long*>(key_cache + size_t(r) * kRowCache);
            if (root >= 0 && root != A) atomicExch(cert_merges + own, 1);
            if (root < 0 && *first == kKeyUnscanned && atomicExch(first, kKeyListed) == kKeyUnscanned)
                cert_sort[atomicAdd(&cert_count, 1)] = uint64_t(r);
        }
        RepairSync<OneWarp>::join();
        for (int k = tid / 32; k < cert_count; k += warps) cache_row(h, int(cert_sort[k]), bit_owner, l, shift, key_cache);
        RepairSync<OneWarp>::join();
        uint64_t exposed = kKeyNone;
        for (int e = start; e < stop; e += apart) {
            const int r = h.col_ind[e], root = check_owner[r];
            if (root >= 0 && root != A) continue;
            const uint64_t* cached = key_cache + size_t(r) * kRowCache;
            int t = 0;
            while (t < kRowCache && cached[t] <= last && candidate(cached[t])) ++t;
            if (t < kRowCache) exposed = min(exposed, cached[t]);
            else if (cached[kRowCache - 1] == cert_keys[own])
                cert_sort[atomicAdd(&cert_hidden, 1)] = uint64_t(own) << 32 | uint32_t(r);
        }
        auto* exposure = reinterpret_cast<unsigned long long*>(cert_exposure);
        if (exposed < last) atomicMin(exposure + own, static_cast<unsigned long long>(exposed));
        RepairSync<OneWarp>::join();
        for (int k = tid / 32; k < cert_hidden; k += warps) {
            const int row = int(uint32_t(cert_sort[k])), end = h.row_ptr[row + 1];
            uint64_t hidden = kKeyNone;
            int e = h.row_ptr[row] + lane, b = e < end ? h.row_ind[e] : -1;
            while (b >= 0) {
                e += 32;
                const int next = e < end ? h.row_ind[e] : -1;
                if (bit_owner[b] < 0) {
                    const uint64_t key = bit_key(b, l, n, shift);
                    if (key < last && key < hidden && !candidate(key)) hidden = key;
                }
                b = next;
            }
            for (int delta = 16; delta; delta >>= 1)
                hidden = min(hidden, __shfl_xor_sync(0xffffffffU, hidden, delta));
            if (lane == 0) atomicMin(exposure + (cert_sort[k] >> 32), static_cast<unsigned long long>(hidden));
        }
        RepairSync<OneWarp>::join();
    }
    if (tid == 0) {
        int j = candidates ? 1 : 0;
        uint64_t run = candidates >= 2 ? cert_exposure[0] : kKeyNone;
        while (j < candidates && !cert_merges[j - 1] && cert_keys[j] < run) {
            run = min(run, cert_exposure[j]);
            ++j;
        }
        cert_j = j;
        cert_lean = candidates < 2 ? 0 : cert_merges[j - 1] ? j - 1 : j;
    }
    RepairSync<OneWarp>::join();
    found_out = candidates;
    cut_out = cert_j;
    lean_out = cert_lean;
}

// The second stage (lsd_refine), fixed at construction (RepairDecoder::set_refine_priors): the decoder's
// fixed-point prior weights, the gate in the same units, the witnesses a cluster keeps, the growth steps a
// collecting cluster may spend and the solve's arena rows. Only the refine kernels read it. `counts`, when an
// owner keeps them, sums the lsd_refine_* counts in lsd_detail::RefineTotals order over its solves: solves with a
// collecting cluster and the shots with one, second-stage admissions, captured witnesses, descent moves, and the
// solves and shots whose arena filled. Row r of a launch belongs to shot ((row_base + r) / shot_div) % shot_mod
// (shot_mod 0: no modulus), and `shot_flags` (one word a shot, zeroed by the owner) counts each shot once; without
// it every row is its own shot.
struct LsdRefine {
    const int64_t* weights = nullptr;
    int64_t gate = 0;
    int witnesses = 0, growth = 0, arena = 0;
    unsigned long long* counts = nullptr;
    unsigned* shot_flags = nullptr;
    size_t row_base = 0;
    int shot_div = 1, shot_mod = 0;
};
// A refine slot's stage state follows its order-0 words and precedes its pivot map's ints: per pivot its
// weight, per cluster its order-0 weight (then its best move key), `arena` rows of check_words coefficient
// words in pivot labels; per witness its own column, root and toggle, per cluster its gate verdict, witness
// count, growth steps and descent moves.
__host__ __device__ constexpr size_t refine_words(int m, int cw, int arena) {
    return size_t(2) * size_t(m) + size_t(arena) * size_t(cw);
}
__host__ __device__ constexpr size_t refine_ints(int m, int arena) {
    return size_t(3) * size_t(arena) + size_t(4) * size_t(m) + 2;
}
struct RefineState {
    int64_t *pivot_weight = nullptr, *cluster_weight = nullptr;
    uint64_t* arena = nullptr;
    int *self = nullptr, *root = nullptr, *toggled = nullptr, *gated = nullptr, *witness_count = nullptr,
        *steps = nullptr, *moves = nullptr;
    // The witnesses captured, and whether the arena overflowed (the solve then publishes order 0).
    int *count = nullptr, *full = nullptr;
    RefineState() = default;
    __device__ RefineState(const LsdMatrix& h, const LsdRefine& refine, uint64_t* slot_words_end, int* map_begin) {
        const int m = h.checks, k = refine.arena;
        pivot_weight = reinterpret_cast<int64_t*>(slot_words_end - refine_words(m, h.check_words, k));
        cluster_weight = pivot_weight + m;
        arena = reinterpret_cast<uint64_t*>(cluster_weight + m);
        self = map_begin - refine_ints(m, k);
        root = self + k;
        toggled = root + k;
        gated = toggled + k;
        witness_count = gated + m;
        steps = witness_count + m;
        moves = steps + m;
        count = moves + m;
        full = count + 1;
    }
};
// A join that also tells every lane whether any lane's predicate held.
template <bool OneWarp> __device__ __forceinline__ bool join_any(bool predicate) {
    if constexpr (OneWarp) {
        __syncwarp(0xffffffffU);
        return __any_sync(0xffffffffU, predicate);
    } else {
        return __syncthreads_or(predicate);
    }
}
// The gate, at the normal growth exit (every live cluster valid): each present pivot's weight, then each live
// root's order-0 weight (its residual's coefficient half through the pivot map) as an exact integer sum,
// whose order does not matter; a root at or above the gate passes. Called by the whole block; returns how
// many roots pass (uniform).
template <bool OneWarp>
__device__ int refine_gate(const LsdMatrix& h, const LsdRefine& refine, const RefineState& st, const uint64_t* residuals,
                           const uint64_t* present, const int* pivot_column, const int* check_owner, const int* parent,
                           const int* live, int clusters) {
    const int m = h.checks, cw = h.check_words, width = 2 * cw, tid = int(threadIdx.x);
    for (int id = tid; id < clusters; id += blockDim.x) st.cluster_weight[id] = 0;
    for (int p = tid; p < m; p += blockDim.x)
        if ((present[p >> 6] >> (p & 63)) & 1ULL) st.pivot_weight[p] = refine.weights[pivot_column[p]];
    RepairSync<OneWarp>::join();
    for (int p = tid; p < m; p += blockDim.x)
        if ((present[p >> 6] >> (p & 63)) & 1ULL) {
            const int id = owner(check_owner[p], parent);
            if ((residuals[size_t(id) * width + cw + (p >> 6)] >> (p & 63)) & 1ULL)
                atomicAdd(reinterpret_cast<unsigned long long*>(st.cluster_weight + id),
                          static_cast<unsigned long long>(st.pivot_weight[p]));
        }
    RepairSync<OneWarp>::join();
    bool any = false;
    for (int id = tid; id < clusters; id += blockDim.x) {
        st.gated[id] = live[id] && st.cluster_weight[id] >= refine.gate;
        st.witness_count[id] = st.steps[id] = st.moves[id] = 0;
        any |= st.gated[id] != 0;
    }
    return join_any<OneWarp>(any);
}
// The descent over the arena's `count` witnesses. Each present pivot's weight is read again first: the second
// stage's rounds added pivots after the gate. A witness belongs to the live root of its capturing cluster
// and takes part where that root passed the gate. One step: a warp a witness takes its change, the toggle of
// its own column plus, over its pivots, the toggle of each against the root's coefficient row, from the pivot
// weights; each root keeps its least (change, index) below zero; that witness's warp toggles it and XORs its
// words into the row. Roots are independent and step together; each stops when no change is negative, or at
// 2c + 2 moves for its c witnesses. Called by the whole block.
constexpr uint64_t kNoMove = ~uint64_t(0);
// A change sums at most m + 1 terms (a witness's own column and its pivots) of at most 2^31 units: with one lane
// slot (m <= 2,048) it stays below 2^43 in magnitude, with up to fifteen (m <= 30,720) below 2^46. Biased, it packs
// above a 16-bit index.
template <int K> constexpr int64_t kMoveBias = int64_t(1) << (K == 1 ? 43 : 46);
template <bool OneWarp, int K = 1>
__device__ void refine_descent(const LsdMatrix& h, const LsdRefine& refine, const RefineState& st, uint64_t* residuals,
                               const uint64_t* present, const int* pivot_column, const int* parent, int clusters,
                               int count) {
    static_assert(K <= 15, "a move key holds a change of at most 2^15 terms");
    const int cw = h.check_words, width = 2 * cw, tid = int(threadIdx.x), lane = tid & 31, warps = int(blockDim.x) / 32;
    auto* best = reinterpret_cast<unsigned long long*>(st.cluster_weight);
    for (int id = tid; id < clusters; id += blockDim.x) st.witness_count[id] = 0;
    for (int p = tid; p < h.checks; p += blockDim.x)
        if ((present[p >> 6] >> (p & 63)) & 1ULL) st.pivot_weight[p] = refine.weights[pivot_column[p]];
    RepairSync<OneWarp>::join();
    // A dead witness (its root is -1) stays out.
    for (int i = tid; i < count; i += blockDim.x) {
        const int id = st.root[i] >= 0 ? owner(st.root[i], parent) : -1;
        st.root[i] = id >= 0 && st.gated[id] ? id : -1;
        if (st.root[i] >= 0) atomicAdd(st.witness_count + id, 1);
    }
    RepairSync<OneWarp>::join();
    // The lanes that a row of at most 16 words leaves idle take their part of each word's bits.
    int spread = 1;
    while (2 * spread * cw <= 32) spread *= 2;
    const uint64_t part = lane < spread * cw || cw > 32 ? (~0ULL / ((1ULL << spread) - 1)) << (lane / cw) : 0;
    while (true) {
        // A step's best moves start from none; the winners below only read them.
        for (int id = tid; id < clusters; id += blockDim.x) best[id] = kNoMove;
        RepairSync<OneWarp>::join();
        for (int i = tid / 32; i < count; i += warps) {
            const int id = st.root[i];
            if (id < 0 || st.moves[id] >= 2 * st.witness_count[id] + 2) continue;
            const uint64_t* row = residuals + size_t(id) * width + cw;
            const uint64_t* half = st.arena + size_t(i) * cw;
            int64_t change = 0;
            for (int w = lane % cw; w < cw; w += 32) {
                const uint64_t x = row[w];
                for (uint64_t bits = half[w] & part; bits; bits &= bits - 1) {
                    const int b = __ffsll(bits) - 1;
                    const int64_t weight = st.pivot_weight[w * 64 + b];
                    change += ((x >> b) & 1ULL) ? -weight : weight;
                }
            }
            for (int delta = 16; delta; delta >>= 1) change += __shfl_xor_sync(0xffffffffU, change, delta);
            if (lane == 0) {
                const int64_t own = refine.weights[st.self[i]];
                change += st.toggled[i] ? -own : own;
                if (change < 0)
                    atomicMin(best + id, (static_cast<unsigned long long>(change + kMoveBias<K>) << 16) | unsigned(i));
            }
        }
        RepairSync<OneWarp>::join();
        bool moved = false;
        for (int i = tid / 32; i < count; i += warps) {
            const int id = st.root[i];
            if (id < 0) continue;
            const unsigned long long key = best[id];
            if (key == kNoMove || int(key & 0xffffU) != i) continue;
            uint64_t* row = residuals + size_t(id) * width + cw;
            const uint64_t* half = st.arena + size_t(i) * cw;
            for (int w = lane; w < cw; w += 32) row[w] ^= half[w];
            if (lane == 0) {
                st.toggled[i] ^= 1;
                ++st.moves[id];
                if (refine.counts) atomicAdd(refine.counts + 4, 1ULL);
            }
            moved = true;
        }
        if (!join_any<OneWarp>(moved)) break;
    }
}

// The second stage's certified batch (lsd_refine; the refine instances): `count` columns that `sides` collecting
// clusters admit, in the order of the one-bit rounds, each a merge-free pick of its cluster; with more than one side
// a key's high word is the side (interleave_prefixes). The clusters are valid and stay valid, so no residual is
// reduced. A warp a column runs its pivot chain against the generators present before the batch. One warp then goes
// through the columns in order: a side that holds its witnesses admits no more; a chain that stopped at a pivot the
// batch has made since goes on; a column with a pivot is a generator, one without a witness, and the witness that
// finds the arena full ends the batch and abandons the stage. (The caller has cut each side at its remaining growth
// steps.) A warp a column publishes: a generator's row, or a witness's coefficient half as the row the one-bit
// insert captures, in the order of admission, with its column and root. `scratch` and `batch_pivot` are
// batched_admission's (-2: not admitted). Called by the whole block; returns the admissions made (uniform).
template <bool OneWarp, int K>
__device__ int batched_refine_admission(const LsdMatrix& h, const int* clusters, int sides, const uint64_t* keys,
                                        int count, int shift, uint64_t* basis, uint64_t* present, int* pivot_column,
                                        int* check_owner, int* bit_owner, int* sizes, uint64_t* scratch,
                                        int* batch_pivot, const LsdRefine& refine, const RefineState& stage) {
    const int cw = h.check_words, width = 2 * cw, n = h.bits, tid = int(threadIdx.x), lane = tid & 31;
    const int warps = int(blockDim.x) / 32, at = *stage.count;
    const auto side_of = [&](int i) { return sides > 1 ? int(keys[i] >> 32) : 0; };
    bool live[K];
#pragma unroll
    for (int j = 0; j < K; ++j) live[j] = 32 * j + lane < cw;
    __shared__ int refine_admitted, refine_full;
    __shared__ unsigned refine_captured;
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
        int pivot;
        while (true) {
            pivot = warp_highest_slots<K>(v, live);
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
        if (lane == 0) batch_pivot[i] = pivot;
    }
    RepairSync<OneWarp>::join();
    if (tid < 32) {
        // Lane l holds its slots of the batch's new pivot mask, and column l: its pivot, and the columns of its side.
        uint64_t fresh[K];
#pragma unroll
        for (int j = 0; j < K; ++j) fresh[j] = 0;
        const auto in = [&](const uint64_t (&mask)[K], int pivot) {
            return ((warp_word<K>(mask, pivot >> 6) >> (pivot & 63)) & 1ULL) != 0;
        };
        int own = lane < count ? batch_pivot[lane] : -2;
        for (unsigned rest = __ballot_sync(0xffffffffU, own >= 0); rest; rest &= rest - 1) {
            const int i = __ffs(rest) - 1;
            int pivot = __shfl_sync(0xffffffffU, own, i);
            if (in(fresh, pivot)) {
                uint64_t v[K], k[K];
#pragma unroll
                for (int j = 0; j < K; ++j) {
                    v[j] = live[j] ? scratch[size_t(i) * width + 32 * j + lane] : 0;
                    k[j] = live[j] ? scratch[size_t(i) * width + cw + 32 * j + lane] : 0;
                }
                do {
                    const uint64_t* row = in(pres, pivot) ? basis + size_t(pivot) * width
                        : scratch + size_t(__ffs(__ballot_sync(0xffffffffU, lane < i && own == pivot)) - 1) * width;
#pragma unroll
                    for (int j = 0; j < K; ++j)
                        if (live[j]) {
                            v[j] ^= row[32 * j + lane];
                            k[j] ^= row[cw + 32 * j + lane];
                        }
                    pivot = warp_highest_slots<K>(v, live);
                } while (pivot >= 0 && (in(pres, pivot) || in(fresh, pivot)));
#pragma unroll
                for (int j = 0; j < K; ++j)
                    if (live[j]) {
                        scratch[size_t(i) * width + 32 * j + lane] = v[j];
                        scratch[size_t(i) * width + cw + 32 * j + lane] = k[j];
                    }
                if (lane == i) own = pivot;
            }
#pragma unroll
            for (int j = 0; j < K; ++j)
                if (pivot >= 0 && 32 * j + lane == (pivot >> 6)) {
                    scratch[size_t(i) * width + cw + 32 * j + lane] ^= 1ULL << (pivot & 63);
                    fresh[j] |= 1ULL << (pivot & 63);
                }
            __syncwarp();
        }
        const int side = lane < count ? side_of(lane) : -1, cluster = lane < count ? clusters[side] : -1;
        const unsigned peers = sides > 1 ? __match_any_sync(0xffffffffU, side) : 0xffffffffU, before = (1U << lane) - 1U;
        const unsigned witnesses = __ballot_sync(0xffffffffU, own == -1);
        bool joins = lane < count && stage.witness_count[cluster] + __popc(witnesses & peers & before) < refine.witnesses;
        const int filled = at + __popc(witnesses & __ballot_sync(0xffffffffU, joins) & before);
        joins = joins && filled <= refine.arena;
        const unsigned admitted = __ballot_sync(0xffffffffU, joins);
        const unsigned captured = __ballot_sync(0xffffffffU, joins && own == -1 && filled < refine.arena);
        const bool full = __any_sync(0xffffffffU, joins && own == -1 && filled == refine.arena);
        if (lane < count) batch_pivot[lane] = joins ? own : -2;
        if (lane < count && lane == __ffs(peers) - 1) {
            sizes[cluster] += __popc(admitted & peers);
            stage.steps[cluster] += __popc(admitted & peers);
            stage.witness_count[cluster] += __popc(captured & peers);
        }
        if (lane == 0) {
            refine_admitted = __popc(admitted);
            refine_captured = captured;
            refine_full = full;
            if (refine.counts) atomicAdd(refine.counts + 2, static_cast<unsigned long long>(__popc(admitted)));
        }
    }
    RepairSync<OneWarp>::join();
    const int admitted = refine_admitted;
    for (int i = tid / 32; i < count; i += warps) {
        const int c = key_bit(keys[i], n, shift), p = batch_pivot[i], cluster = clusters[side_of(i)];
        if (p < -1) continue;
        const uint64_t* from = scratch + size_t(i) * width;
        if (p >= 0) {
            for (int w = lane; w < width; w += 32) basis[size_t(p) * width + w] = from[w];
        } else if ((refine_captured >> i) & 1U) {
            const int row = at + __popc(refine_captured & ((1U << i) - 1U));
            for (int w = lane; w < cw; w += 32) stage.arena[size_t(row) * cw + w] = from[cw + w];
            if (lane == 0) {
                stage.self[row] = c;
                stage.root[row] = cluster;
                stage.toggled[row] = 0;
            }
        }
        // Two columns of the batch may share an unowned check.
        for (int e = h.col_ptr[c] + lane; e < h.col_ptr[c + 1]; e += 32)
            atomicCAS(check_owner + h.col_ind[e], -1, cluster);
        if (lane == 0) {
            bit_owner[c] = cluster;
            if (p >= 0) {
                pivot_column[p] = c;
                atomicOr(reinterpret_cast<unsigned long long*>(present + (p >> 6)), 1ULL << (p & 63));
            }
        }
    }
    RepairSync<OneWarp>::join();
    if (tid == 0) {
        *stage.count = at + __popc(refine_captured);
        if (refine_full) *stage.full = 1;
    }
    RepairSync<OneWarp>::join();
    return admitted;
}

// The certified wave of 2 to kSides collecting clusters. The merge-free prefix of each (certify_prefix) is what it
// admits in the one-bit rounds to come whatever the others admit, as long as no two of them claim the same check. So
// they go on together by the fewest rounds that any is certain of (one that ends its growth steps in its prefix, or
// has no frontier, holds none back), and by no round that claims a check another cluster claims too. `keys` gets the
// picks as those rounds admit them, clusters ascending within a round, the side in the high word and the pick's rank
// in the low; `picks` holds kCertified ints, `claims` one a check, zero outside this function, and `takes` one a
// cluster. Called by the whole block; returns the picks (uniform; 0: the next round is a one-bit round).
constexpr int kSides = 4;
template <bool OneWarp, int K>
__device__ int interleave_prefixes(const LsdMatrix& h, const int* clusters, int sides, const int* check_owner,
                                   const int* bit_owner, uint64_t* key_cache, const float* l, int shift, uint64_t* sort,
                                   uint64_t* keys, int* picks, int* claims, int* takes, const LsdRefine& refine,
                                   const RefineState& stage) {
    __shared__ int side_rounds;
    const int tid = int(threadIdx.x), lane = tid & 31, warps = int(blockDim.x) / 32, share = kCertified / sides;
    int rounds = min(share, (refine.arena - *stage.count) / sides);
    for (int s = 0; s < sides && rounds; ++s) {
        const int id = clusters[s], budget = refine.growth - stage.steps[id];
        int found, cut, lean;
        certify_prefix<OneWarp, K>(h, id, check_owner, bit_owner, key_cache, l, shift, sort, keys, found, cut, lean);
        if (found && lean < budget) rounds = min(rounds, lean);
        if (tid == 0) takes[id] = min(lean, budget);
        if (tid < min(min(lean, budget), share)) picks[s * share + tid] = int(uint32_t(keys[tid]));
        RepairSync<OneWarp>::join();
    }
    if (tid == 0) side_rounds = rounds;
    RepairSync<OneWarp>::join();
    // A warp a pick, a lane an unowned check of its column.
    const auto each_claim = [&](const auto& visit) {
        for (int p = tid / 32; p < sides * share; p += warps) {
            const int s = p / share, i = p % share;
            if (i >= min(rounds, takes[clusters[s]])) continue;
            const int c = lsd_detail::cyclic_bit(picks[p], h.bits, shift);
            for (int e = h.col_ptr[c] + lane; e < h.col_ptr[c + 1]; e += 32)
                if (check_owner[h.col_ind[e]] < 0) visit(claims + h.col_ind[e], s, i);
        }
        RepairSync<OneWarp>::join();
    };
    each_claim([](int* claim, int s, int) { atomicOr(claim, 1 << s); });
    each_claim([&](int* claim, int, int i) { if (*claim & (*claim - 1)) atomicMin(&side_rounds, i); });
    each_claim([](int* claim, int, int) { *claim = 0; });
    rounds = side_rounds;
    int total = 0;
    for (int s = 0; s < sides; ++s) total += min(rounds, takes[clusters[s]]);
    for (int p = tid; p < sides * share; p += int(blockDim.x)) {
        const int s = p / share, i = p % share;
        if (i >= min(rounds, takes[clusters[s]])) continue;
        int place = 0;
        for (int o = 0; o < sides; ++o) {
            const int take = min(rounds, takes[clusters[o]]);
            place += min(take, i) + (o < s && take > i);
        }
        keys[place] = uint64_t(s) << 32 | uint32_t(picks[p]);
    }
    RepairSync<OneWarp>::join();
    if (tid < sides) takes[clusters[tid]] = min(rounds, takes[clusters[tid]]);
    RepairSync<OneWarp>::join();
    return total;
}

__device__ __forceinline__ LsdRefine refine_of() { return {}; }
__device__ __forceinline__ LsdRefine refine_of(const LsdRefine& refine) { return refine; }
// The refine instances pass their LsdRefine as one trailing argument; the order-0 instances pass none, so their
// signature and every statement they compile are the order-0 solve's own.
template <class T, bool OneWarp = false, bool CompactColumns = false, bool CompactRows = false, bool Radix = false, bool PerClusterPublication = false, int K = 1, bool Refine = false, class... Stage>
__device__ void lsd0_solve(LsdMatrix h, LsdOptions<T> options, const uint8_t *syndromes,
                            const T *llrs, uint8_t *output, uint8_t *satisfied, size_t shots,
                            size_t stride, uint64_t *words, int *ints, uint8_t *bytes, size_t wp,
                            size_t ip, size_t bp, const uint8_t *mask, bool shared_state, size_t shot, size_t slot,
                            const Stage&... stage_args) {
    if (shot >= shots || (mask && !mask[shot]))
        return;
    [[maybe_unused]] const LsdRefine refine = refine_of(stage_args...);
    const int tid = threadIdx.x, m = h.checks, n = h.bits, width = h.check_words + h.row_words;
    const int bucket_cap = min(options.bits_per_step, n);
    auto basis = words + slot * wp;
    const int packed_rows = CompactRows ? h.local_rows : m;
    auto residuals = basis + size_t(packed_rows) * width;
    // Order/sort/frontier storage is always global. Control, one temporary
    // row and its live-pivot mask have exactly one home for this variant.
    auto order = ints + slot * ip;
    // A global bit maps to the coefficient assigned at its first admission.
    // Ownership and global pivot ordering remain in their original coordinates.
    auto column_ids = CompactColumns ? order + ip - n : nullptr;
    // Dense checks <= bits label coefficients by pivot check (insert_column):
    // m trailing ints map each pivot to its column. Tall matrices keep the
    // smaller original-bit coefficient half and need neither map nor cache.
    const bool pivot_labels = !CompactColumns && m <= n;
    int *pivot_column = pivot_labels ? order + ip - m : nullptr;
    // The warp chain holds rows in K lane slots (K > 1 on the wide kernel).
    const bool warp_chain = pivot_labels && h.check_words <= 32 * K;
    // Certified waves need float keys (a 64-bit image), dense rows, one-bit
    // LLR growth and the warp pivot chain; sizes() gives exactly those slots
    // the row cache, whose keys also give every cluster minimum on that route.
    // Double keys keep the one-bit wave and the comparator minima.
    constexpr bool Certified = std::is_same_v<T, float> && !CompactColumns && !CompactRows && !Radix;
    const bool certified_route = Certified && options.bits_per_step == 1 && warp_chain;
    if constexpr (CompactRows) {
        h.global_to_local = column_ids - m;
        h.local_to_global = h.global_to_local - h.local_rows;
    }
    auto order_scratch = order + n;
    auto selected = order_scratch + n;
    extern __shared__ uint64_t local_words[];
    auto check_owner = shared_state ? reinterpret_cast<int *>(local_words)
                                    : selected + size_t(m) * bucket_cap;
    auto bit_owner = check_owner + m;
    auto sizes = bit_owner + n;
    auto live = sizes + m;
    auto valid = live + m;
    auto merge = valid + m;
    auto counts = merge + m;
    auto parent = counts + m;
    auto row_best = parent + m;
    const size_t state_words = ((size_t(8) * m + n) * sizeof(int) + 7) / 8;
    T *local_llrs = shared_state ? reinterpret_cast<T *>(local_words + state_words) : nullptr;
    auto temp = shared_state ? local_words + state_words + (size_t(n) * sizeof(T) + 7) / 8
                             : residuals + size_t(packed_rows) * width;
    auto present = temp + width;
    // The certified route's row cache follows the slot's rows (and its global
    // temporary row and pivot mask when those are not in shared memory).
    [[maybe_unused]] uint64_t* key_cache = shared_state ? residuals + size_t(packed_rows) * width : present + h.check_words;
    auto frozen = bytes + slot * bp;
    auto syndrome = syndromes + shot * m;
    const T *l = shared_state ? local_llrs : llrs + shot * stride;
    auto out = output + shot * n;
    // The second stage's slot state (refine instances only): after the slot's words, before the pivot map.
    [[maybe_unused]] RefineState stage;
    if constexpr (Refine) stage = RefineState(h, refine, words + slot * wp + wp, order + ip - m);
    __shared__ int clusters, phase, active_clusters, admitted_columns, admitted_rows, row_overflow, stale_count;
    __shared__ int current_cluster, base_cluster, admit_bit, prior_cluster, perform, fresh_column, absorbed;
    __shared__ bool progress;
    __shared__ bool fallback, ok;
    for (int r = tid; r < m; r += blockDim.x) {
        check_owner[r] = -1;
        if constexpr (CompactRows) h.global_to_local[r] = -1;
        sizes[r] = 0;
        live[r] = valid[r] = 0;
        parent[r] = r;
        row_best[r] = certified_route ? 0 : -2;
        if constexpr (Certified)
            if (certified_route) key_cache[size_t(r) * kRowCache] = kKeyUnscanned;
    }
    for (int k = tid; k < h.check_words; k += blockDim.x)
        present[k] = 0;
    for (int b = tid; b < n; b += blockDim.x) {
        bit_owner[b] = -1;
        if constexpr (CompactColumns) column_ids[b] = -1;
        if (shared_state)
            local_llrs[b] = llrs[shot * stride + b];
        order[b] = b;
        out[b] = 0;
    }
    RepairSync<OneWarp>::join();
    // Seeds take ascending cluster IDs in check order, as on
    // the CPU, placed by an ordered compaction.
    const int seeded = ordered_compaction<OneWarp>(
        m, [&](int r) { return syndrome[r] != 0; },
        [&](int r, int id) { check_owner[r] = id; live[id] = 1; });
    if (tid == 0) {
        if constexpr (Refine) *stage.count = *stage.full = 0;
        clusters = seeded;
        admitted_columns = 0;
        admitted_rows = seeded;
        fallback = false;
        ok = true;
    }
    RepairSync<OneWarp>::join();
    if (!clusters) {
        if (tid == 0) {
            satisfied[shot] = 1;
        }
        return;
    }
    if constexpr (CompactRows) {
        if (clusters > h.local_rows) {
            if (tid == 0) append_active_shot(unsigned(shot), h.arena_overflow_ids, h.arena_overflow_count);
            return;
        }
    }
    // A nonzero target has no solution with zero columns. In particular,
    // selected[] has zero capacity here and cannot stage a stale-row list.
    if (!n) {
        if (tid == 0) {
            satisfied[shot] = 0;
        }
        return;
    }
    // Only seeded cluster rows are ever read during this shot. Reinitialise
    // that active prefix, including its coefficient half.
    // Empty targets need no residual storage.
    for (size_t k = tid; k < size_t(clusters) * width; k += blockDim.x)
        residuals[k] = 0;
    RepairSync<OneWarp>::join();
    for (int r = tid; r < m; r += blockDim.x)
        if (syndrome[r]) {
            const int local = CompactRows ? check_owner[r] : r;
            if constexpr (CompactRows) {
                h.global_to_local[r] = local;
                h.local_to_global[local] = r;
            }
            residuals[size_t(check_owner[r]) * width + (local >> 6)] = 1ULL << (local & 63);
        }
    RepairSync<OneWarp>::join();
    int shift = n ? options.candidate_tie_shift % n : 0;
    if (shift < 0)
        shift += n;
    bool sorted = options.bits_per_step > 1;
    if (sorted)
        sort_bits<T, OneWarp, Radix>(order, order_scratch, n, l, shift);
    // The refine instances' second stage: once every live cluster is valid, the gated clusters grow on by
    // rounds of this loop (the collecting ones frozen, up to kSides of them on certified waves, nothing falling
    // back).
    [[maybe_unused]] bool second = false;
    while (true) {
        if (tid == 0)
            stale_count = 0;
        // Every candidate reader observes one frozen ownership snapshot.
        for (int id = tid; id < clusters; id += blockDim.x) {
            if constexpr (Refine)
                frozen[id] = live[id] && (second ? stage.gated[id] && stage.witness_count[id] < refine.witnesses &&
                                                       stage.steps[id] < refine.growth && !*stage.full
                                                 : !valid[id]);
            else
                frozen[id] = live[id] && !valid[id];
            counts[id] = 0;
        }
        RepairSync<OneWarp>::join();
        // The frozen clusters in ascending ID, by ordered compaction.
        const int frozen_count = ordered_compaction<OneWarp>(
            clusters, [&](int id) { return frozen[id] != 0; },
            [&](int id, int slot) { merge[slot] = id; });
        if (!frozen_count) {
            // Every live cluster is valid (or, second, none collects). The gate opens the second stage once.
            if constexpr (Refine)
                if (!second && refine_gate<OneWarp>(h, refine, stage, residuals, present, pivot_column, check_owner,
                                                    parent, live, clusters)) {
                    second = true;
                    continue;
                }
            break;
        }
        // A certified wave's candidates (its admission reads them in order).
        bool certified = false;
        [[maybe_unused]] const uint64_t* certified_keys = nullptr;
        [[maybe_unused]] int* certified_pivots = nullptr;
        [[maybe_unused]] int certified_lean = 0;
        if (options.bits_per_step == 1) {
            // An owned row's cluster only grows or merges. Its eligible bit
            // set therefore only shrinks: a cached minimum stays exact until
            // that bit joins the row's cluster. -2 marks an unscanned row;
            // -1 remains an exhausted frontier for every later wave. The
            // certified route caches a row's four cheapest eligible bits and
            // rescans it once any of them joins (the four are then still the
            // cheapest of what remains, and every uncached eligible bit is
            // dearer than the fourth).
            for (int row = tid; row < m; row += blockDim.x) {
                const int id = owner(check_owner[row], parent);
                // One writer per row; no other row-cache thread reads this
                // array before the join. frozen[] used only live/valid state.
                // Growth still resolves historical owners through parent[].
                check_owner[row] = id;
                if (id < 0 || !frozen[id])
                    continue;
                bool stale = false;
                if (certified_route) {
                    if constexpr (Certified) stale = row_stale(key_cache + size_t(row) * kRowCache, bit_owner, n, shift);
                } else {
                    const int best = row_best[row];
                    stale = best == -2 || (best >= 0 && owner(bit_owner[best], parent) == id);
                }
                if (stale) {
                    // selected[] is dead until the minima below: list the row.
                    selected[atomicAdd(&stale_count, 1)] = row;
                }
            }
            RepairSync<OneWarp>::join();
            // A warp rescans each stale row: its lanes stride the row's bits,
            // and the (key, cyclic rank) order is total, so the reduced
            // minimum is the one a single thread's scan finds.
            for (int k = tid / 32; k < stale_count; k += blockDim.x / 32) {
                const int row = selected[k], id = check_owner[row], lane = tid & 31;
                if (certified_route) {
                    if constexpr (Certified) cache_row(h, row, bit_owner, l, shift, key_cache);
                    continue;
                }
                int best = -1;
                for (int e = h.row_ptr[row] + lane; e < h.row_ptr[row + 1]; e += 32) {
                    const int bit = h.row_ind[e];
                    if (owner(bit_owner[bit], parent) != id &&
                        (best < 0 || cheaper(bit, best, l, n, shift)))
                        best = bit;
                }
                for (int delta = 16; delta; delta /= 2) {
                    const int other = __shfl_down_sync(0xffffffffU, best, delta);
                    if (lane + delta < 32 && other >= 0 &&
                        (best < 0 || cheaper(other, best, l, n, shift)))
                        best = other;
                }
                if (lane == 0) row_best[row] = best;
            }
            RepairSync<OneWarp>::join();
            if constexpr (Certified)
                if (certified_route && (frozen_count == 1 || (second && frozen_count <= kSides && n >= kCertified))) {
                    // A certified wave (certify_prefix): the frozen cluster's
                    // certified prefix; its merge-free part joins as one batch
                    // and a merging last candidate after it, through the round
                    // admission. A few collecting clusters go on side by side.
                    __shared__ uint64_t cert_keys[kCertified];
                    __shared__ int cert_pivots[kCertified];
                    certified = true;
                    if (frozen_count == 1) {
                        int found, cut;
                        certify_prefix<OneWarp, K>(h, merge[0], check_owner, bit_owner, key_cache, l, shift,
                                                key_cache + size_t(m) * kRowCache, cert_keys, found, cut, certified_lean);
                        // The second stage's wave is cut at the cluster's remaining growth steps.
                        if constexpr (Refine)
                            if (second) {
                                const int budget = refine.growth - stage.steps[merge[0]];
                                cut = min(cut, budget);
                                certified_lean = min(certified_lean, budget);
                            }
                        if (tid == 0) counts[merge[0]] = cut;  // zero: no candidate (the dead end below)
                        RepairSync<OneWarp>::join();
                    } else if constexpr (Refine) {
                        certified_lean = interleave_prefixes<OneWarp, K>(h, merge, frozen_count, check_owner, bit_owner,
                            key_cache, l, shift, key_cache + size_t(m) * kRowCache, cert_keys, order_scratch, row_best,
                            counts, refine, stage);
                        certified = certified_lean > 0;
                    }
                    certified_keys = cert_keys;
                    certified_pivots = cert_pivots;
                }
            const int warps = blockDim.x / 32;
            if (certified) {
                // The certified wave chose this wave's candidates above.
            } else if (certified_route) {
                if constexpr (Certified) {
                    // Every frozen cluster's minimum in one pass over the rows:
                    // each owned row's first cached key, reduced per cluster by
                    // an integer atomicMin (order-free, so exactly the (key,
                    // rank) minimum), in the certified sort's slot words.
                    auto* minima = reinterpret_cast<unsigned long long*>(key_cache + size_t(m) * kRowCache);
                    for (int slot = tid; slot < frozen_count; slot += blockDim.x) minima[merge[slot]] = kKeyNone;
                    RepairSync<OneWarp>::join();
                    for (int row = tid; row < m; row += blockDim.x) {
                        const int id = check_owner[row];
                        if (id >= 0 && frozen[id]) {
                            const unsigned long long first = key_cache[size_t(row) * kRowCache];
                            if (first != kKeyNone) atomicMin(minima + id, first);
                        }
                    }
                    RepairSync<OneWarp>::join();
                    for (int slot = tid; slot < frozen_count; slot += blockDim.x) {
                        const int id = merge[slot];
                        if (minima[id] != kKeyNone) {
                            selected[size_t(id) * bucket_cap] = key_bit(minima[id], n, shift);
                            counts[id] = 1;
                        }
                    }
                }
            } else if (warps > 1 && frozen_count >= warps) {
                for (int slot = tid / 32; slot < frozen_count; slot += warps) {
                    const int id = merge[slot];
                    const int best = best_frontier_warp(h, id, check_owner, row_best, l, shift);
                    if ((tid & 31) == 0 && best >= 0) {
                        selected[size_t(id) * bucket_cap] = best;
                        counts[id] = 1;
                    }
                }
            } else {
                for (int slot = 0; slot < frozen_count; ++slot) {
                    const int id = merge[slot];
                    int best = best_frontier<T, OneWarp>(h, id, check_owner, row_best, l, shift);
                    if (tid == 0 && best >= 0) {
                        selected[size_t(id) * bucket_cap] = best;
                        counts[id] = 1;
                    }
                    RepairSync<OneWarp>::join();
                }
            }
        } else {
            for (int id = tid / 32; id < clusters; id += blockDim.x / 32) {
                if (!frozen[id])
                    continue;
                const int count = sorted_frontier_warp(h, id, check_owner, bit_owner, parent,
                    order, selected + size_t(id) * bucket_cap, bucket_cap);
                if ((tid & 31) == 0)
                    counts[id] = count;
            }
        }
        RepairSync<OneWarp>::join();
        if (tid == 0) {
            bool any = false;
            for (int slot = 0; slot < frozen_count; ++slot) any |= counts[merge[slot]] > 0;
            // A second-stage round whose collecting clusters have no frontier ends the stage.
            phase = any ? 1 : second ? 0 : 2;
            if (phase == 2)
                fallback = true;
        }
        RepairSync<OneWarp>::join();
        if (phase != 1)
            break;
        // Candidate admission and dependent pivots retain their canonical
        // sequence. Independent ownership claims and merge bookkeeping use
        // the block, with a join before every dependent state observation.
        if (tid == 0)
            progress = false;
        RepairSync<OneWarp>::join();
        if (warp_chain) {
            // Rows of at most 64 K words: one warp applies every admission of
            // the round, in the same canonical order, while the block waits
            // once. An admission touches the admitting cluster, the bit's
            // prior owner and the owners of the checks it claims, so its cost
            // is the column's degree, never the seed count: the largest of
            // them (then the lower ID) survives, a CAS on each absorbed root's
            // parent both dedupes it and redirects it, and its residual row
            // XORs into the survivor's word by word. frozen[] is dead until
            // the next snapshot.
            [[maybe_unused]] int batched = 0;
            if constexpr (Certified)
                if (certified && certified_lean > 0) {
                    if (second) {
                        if constexpr (Refine)
                            batched = batched_refine_admission<OneWarp, K>(h, merge, frozen_count, certified_keys,
                                certified_lean, shift, basis, present, pivot_column, check_owner, bit_owner, sizes,
                                key_cache + size_t(m) * kRowCache, certified_pivots, refine, stage);
                    } else if constexpr (K == 1)
                        batched = batched_admission<OneWarp>(h, merge[0], certified_keys, certified_lean, shift, basis,
                            present, residuals, pivot_column, check_owner, bit_owner, sizes, valid,
                            key_cache + size_t(m) * kRowCache, certified_pivots);
                    else
                        batched = batched_admission_slots<OneWarp, K>(h, merge[0], certified_keys, certified_lean,
                            shift, basis, present, residuals, pivot_column, check_owner, bit_owner, sizes, valid,
                            key_cache + size_t(m) * kRowCache, certified_pivots);
                }
            if (tid < 32) {
                const int lane = tid;
                const auto larger = [&](int a, int b) {
                    return a < 0 ? b : b < 0 ? a
                        : (sizes[a] > sizes[b] || (sizes[a] == sizes[b] && a < b)) ? a : b;
                };
                bool made = batched > 0;
                for (int slot = 0; slot < frozen_count; ++slot) {
                    const int initial = merge[slot];
                    int current = initial;
                    // A cluster absorbed earlier this round admits nothing.
                    for (int j = certified ? certified_lean : 0; j < counts[initial] && live[current]; ++j) {
                        // A second-stage cluster admits while it collects: gated, holding fewer than its witnesses.
                        if constexpr (Refine)
                            if (second && (*stage.full || !stage.gated[current] ||
                                           stage.witness_count[current] >= refine.witnesses))
                                break;
                        // A certified wave's merging last candidate runs through
                        // this same admission after its batch; validity skips it.
                        const int bit = certified ? key_bit(certified_keys[j], n, shift)
                                                  : selected[size_t(initial) * bucket_cap + j];
                        const int prior = owner(bit_owner[bit], parent);
                        if constexpr (Refine) {
                            if (prior == current || (valid[current] && !second))
                                continue;
                        } else {
                            if (prior == current || valid[current])
                                continue;
                        }
                        const bool fresh = prior < 0;
                        made = true;
                        if constexpr (Refine)
                            if (second && lane == 0) {
                                ++stage.steps[initial];
                                if (refine.counts) atomicAdd(refine.counts + 2, 1ULL);
                            }
                        __syncwarp();
                        if (lane == 0) {
                            if (fresh) {
                                bit_owner[bit] = current;
                                ++sizes[current];
                            }
                        }
                        __syncwarp();
                        const int begin = h.col_ptr[bit], end = fresh ? h.col_ptr[bit + 1] : begin;
                        int best = larger(current, fresh ? -1 : prior);
                        for (int e = begin + lane; e < end; e += 32) {
                            const int r = h.col_ind[e], previous = check_owner[r];
                            // Canonical CSC rows have one writer; new zero-target
                            // checks carry no residual bit.
                            if (previous < 0) check_owner[r] = current;
                            best = larger(best, owner(previous, parent));
                        }
                        for (int delta = 16; delta; delta /= 2)
                            best = larger(best, __shfl_down_sync(0xffffffffU, best, delta));
                        const int base = __shfl_sync(0xffffffffU, best, 0);
                        __syncwarp();
                        uint64_t *residual = residuals + size_t(base) * width;
                        bool absorbed_any = false;
                        for (int e0 = begin - 32; e0 < end; e0 += 32) {
                            // First pass: the admitting cluster and the prior owner.
                            int c = -1;
                            if (e0 < begin) c = lane == 0 ? current : lane == 1 && !fresh ? prior : -1;
                            else if (e0 + lane < end) c = owner(check_owner[h.col_ind[e0 + lane]], parent);
                            const bool won = c >= 0 && c != base && atomicCAS(parent + c, c, base) == c;
                            if (won) {
                                atomicAdd(sizes + base, sizes[c]);
                                live[c] = valid[c] = 0;
                                // A collecting survivor holds what both held; a quiet one holds nothing.
                                if constexpr (Refine)
                                    if (second && stage.gated[base])
                                        atomicAdd(stage.witness_count + base, stage.witness_count[c]);
                            }
                            for (unsigned winners = __ballot_sync(0xffffffffU, won); winners;
                                 winners &= winners - 1) {
                                const int absorbed = __shfl_sync(0xffffffffU, c, __ffs(winners) - 1);
                                const uint64_t *source = residuals + size_t(absorbed) * width;
                                for (int k = lane; k < width; k += 32) residual[k] ^= source[k];
                                absorbed_any = true;
                            }
                            __syncwarp();
                        }
                        current = base;
                        bool fresh_pivot;
                        if constexpr (Refine) {
                            // A quiet survivor's root holds no witness: the absorbed ones die.
                            if (second && absorbed_any && !stage.gated[base])
                                for (int i = lane; i < *stage.count; i += 32)
                                    if (stage.root[i] >= 0 && owner(stage.root[i], parent) == base) stage.root[i] = -1;
                            // A collecting root keeps the coefficient half of a dependent column it admits, its
                            // own column and itself; the capture after the arena's last row abandons the stage.
                            const bool capture = second && fresh && stage.gated[base] &&
                                                 stage.witness_count[base] < refine.witnesses;
                            const int at = *stage.count;
                            __syncwarp();
                            if constexpr (K == 1)
                                fresh_pivot = fresh && insert_column_lanes<true>(h, bit, basis, present, pivot_column,
                                    capture && at < refine.arena ? stage.arena + size_t(at) * h.check_words : nullptr);
                            else
                                fresh_pivot = fresh && insert_column_slots<K, true>(h, bit, basis, present, pivot_column,
                                    capture && at < refine.arena ? stage.arena + size_t(at) * h.check_words : nullptr);
                            if (capture && fresh && !fresh_pivot && lane == 0) {
                                if (at == refine.arena) {
                                    *stage.full = 1;
                                } else {
                                    stage.self[at] = bit;
                                    stage.root[at] = base;
                                    stage.toggled[at] = 0;
                                    *stage.count = at + 1;
                                    ++stage.witness_count[base];
                                }
                            }
                        } else if constexpr (K == 1)
                            fresh_pivot = fresh && insert_column_lanes(h, bit, basis, present, pivot_column);
                        else
                            fresh_pivot = fresh && insert_column_slots<K>(h, bit, basis, present, pivot_column);
                        __syncwarp();
                        // A dependent column that absorbed no cluster changes
                        // neither the basis nor the residual (the CPU's rule).
                        if (fresh_pivot || absorbed_any) {
                            bool satisfied_cluster;
                            if constexpr (K == 1)
                                satisfied_cluster = reduce_residual_lanes(h, basis, present, residual);
                            else
                                satisfied_cluster = reduce_residual_slots<K>(h, basis, present, residual);
                            if (lane == 0) valid[base] = satisfied_cluster;
                        }
                        __syncwarp();
                    }
                }
                if (lane == 0) progress = made;
            }
            RepairSync<OneWarp>::join();
        } else
        for (int initial = 0; initial < clusters; ++initial) {
            if (!frozen[initial])
                continue;
            if (tid == 0)
                current_cluster = initial;
            RepairSync<OneWarp>::join();
            for (int j = 0; j < counts[initial]; ++j) {
                if (tid == 0) {
                    perform = 0;
                    const int id = current_cluster;
                    if (id >= 0 && live[id]) {
                        const int bit = selected[size_t(initial) * bucket_cap + j];
                        const int prior = owner(bit_owner[bit], parent);
                        if (prior != id && !valid[id]) {
                            admit_bit = bit;
                            prior_cluster = prior;
                            fresh_column = prior < 0;
                            if (fresh_column) {
                                bit_owner[bit] = id;
                                ++sizes[id];
                            }
                            perform = 1;
                            progress = true;
                        }
                    } else
                        current_cluster = -1;
                }
                RepairSync<OneWarp>::join();
                if (perform) {
                    for (int c = tid; c < clusters; c += blockDim.x) merge[c] = 0;
                    RepairSync<OneWarp>::join();
                    if (!tid) {
                        merge[current_cluster] = 1;
                        if (!fresh_column) merge[prior_cluster] = 1;
                        absorbed = 0;
                    }
                    if (fresh_column)
                        for (int e = h.col_ptr[admit_bit] + tid; e < h.col_ptr[admit_bit + 1]; e += blockDim.x) {
                            const int r = h.col_ind[e];
                            // The owner's canonical PCM gives each CSC row one
                            // writer. Different rows can share a merge root.
                            // New zero-target checks carry no residual bit.
                            const int previous = check_owner[r];
                            if (previous < 0) check_owner[r] = current_cluster;
                            const int other = owner(previous, parent);
                            if (other >= 0 && other != current_cluster) atomicExch(merge + other, 1);
                        }
                    RepairSync<OneWarp>::join();
                    const int base = largest_merge<OneWarp>(clusters, merge, live, sizes);
                    for (int c = tid; c < clusters; c += blockDim.x)
                        if (c != base && merge[c] && live[c]) {
                            merge[c] = 2;
                            parent[c] = base;
                            atomicAdd(sizes + base, sizes[c]);
                            live[c] = valid[c] = 0;
                            atomicExch(&absorbed, 1);
                        }
                    if (!tid) {
                        base_cluster = base;
                        current_cluster = base;
                    }
                    RepairSync<OneWarp>::join();
                    uint64_t *residual = residuals + size_t(base_cluster) * width;
                    // One writer per packed word, canonical ascending merge
                    // order, and immutable absorbed rows until the join.
                    for (int k = tid; k < width; k += blockDim.x)
                        for (int c = 0; c < clusters; ++c)
                            if (merge[c] == 2)
                                residual[k] ^= residuals[size_t(c) * width + k];
                    RepairSync<OneWarp>::join();
                    bool fresh_pivot = false;
                    if (fresh_column) {
                        if constexpr (CompactColumns) {
                            // Check capacity uniformly before addressing packed coefficients.
                            // A restart consumes the untouched target and priors, never this
                            // partially mutated cluster state.
                            const bool full = admitted_columns == h.local_columns;
                            RepairSync<OneWarp>::join();
                            if (full) {
                                if (tid == 0) append_active_shot(unsigned(shot), h.arena_overflow_ids, h.arena_overflow_count);
                                return;
                            }
                            if (tid == 0) column_ids[admit_bit] = admitted_columns++;
                            RepairSync<OneWarp>::join();
                        }
                        if constexpr (CompactRows) {
                            if (tid == 0) {
                                row_overflow = 0;
                                for (int e = h.col_ptr[admit_bit]; e < h.col_ptr[admit_bit + 1]; ++e) {
                                    const int row = h.col_ind[e];
                                    if (h.global_to_local[row] < 0) {
                                        if (admitted_rows == h.local_rows) { row_overflow = 1; break; }
                                        h.global_to_local[row] = admitted_rows;
                                        h.local_to_global[admitted_rows++] = row;
                                    }
                                }
                            }
                            RepairSync<OneWarp>::join();
                            if (row_overflow) {
                                if (tid == 0) append_active_shot(unsigned(shot), h.arena_overflow_ids, h.arena_overflow_count);
                                return;
                            }
                        }
                        fresh_pivot = insert_column<OneWarp, CompactRows>(h, admit_bit, basis, present, temp,
                            CompactColumns ? column_ids[admit_bit] : admit_bit, pivot_column);
                    }
                    // A dependent column that absorbed no cluster changes
                    // neither the basis nor the residual, which is already
                    // reduced, and the admitting cluster stays invalid (the
                    // CPU's rule): skip the reduction.
                    if (fresh_pivot || absorbed) {
                        const bool satisfied_cluster =
                            reduce_residual<OneWarp, CompactRows>(h, basis, present, residual);
                        if (tid == 0)
                            valid[base_cluster] = satisfied_cluster;
                    }
                }
                RepairSync<OneWarp>::join();
            }
        }
        if constexpr (Refine) {
            // A second-stage round that admits nothing ends the stage, never in the fallback.
            if (tid == 0 && !progress) {
                fallback = !second;
                phase = second ? 0 : 2;
            }
            RepairSync<OneWarp>::join();
            if (phase == 2 || (second && phase == 0))
                break;
        } else {
        if (tid == 0 && !progress) {
            fallback = true;
            phase = 2;
        }
        RepairSync<OneWarp>::join();
        if (phase == 2)
            break;
        }
    }
    // Join every growth-loop phase reader before finalisation reuses phase.
    RepairSync<OneWarp>::join();
    if constexpr (CompactColumns) {
        // The exhausted-frontier global solve may admit every column. Delegate
        // that exact algorithm to the one bounded dense slot as well.
        if (fallback) {
            if (tid == 0) append_active_shot(unsigned(shot), h.arena_overflow_ids, h.arena_overflow_count);
            return;
        }
    }
    // The second stage's descent over the witnesses its rounds captured; a full arena publishes order 0.
    [[maybe_unused]] bool refined = false;
    if constexpr (Refine)
        if (second && !fallback) {
            if (tid == 0 && refine.counts) {
                const unsigned flags = 1U | (*stage.full ? 2U : 0U);
                unsigned fresh = flags;
                if (refine.shot_flags) {
                    const size_t row = (refine.row_base + shot) / size_t(refine.shot_div);
                    fresh &= ~atomicOr(refine.shot_flags + (refine.shot_mod ? row % size_t(refine.shot_mod) : row), flags);
                }
                atomicAdd(refine.counts, 1ULL);
                atomicAdd(refine.counts + 1, (fresh & 1U) ? 1ULL : 0ULL);
                atomicAdd(refine.counts + 3, static_cast<unsigned long long>(*stage.count));
                if (flags & 2U) {
                    atomicAdd(refine.counts + 5, 1ULL);
                    atomicAdd(refine.counts + 6, (fresh & 2U) ? 1ULL : 0ULL);
                }
            }
            if (!*stage.full) {
                refine_descent<OneWarp, K>(h, refine, stage, residuals, present, pivot_column, parent, clusters,
                                           *stage.count);
                refined = true;
            }
        }
    if (fallback && !sorted)
        sort_bits<T, OneWarp, Radix>(order, order_scratch, n, l, shift);
    if (fallback) {
        for (int k = tid; k < h.check_words; k += blockDim.x)
            present[k] = 0;
        RepairSync<OneWarp>::join();
        int rank = 0;
        for (int j = 0; j < n; ++j)
            if (insert_column<OneWarp>(h, order[j], basis, present, temp, order[j], pivot_column) && ++rank >= m)
                break;
        bool result = reduce_cluster<OneWarp>(h, -1, check_owner, parent, syndrome, basis, present, temp);
        if (tid == 0)
            ok = result;
        if (result) {
            // Only present pivots have a map entry in this rebuilt basis.
            // Free columns stay zero, as in the global column-basis oracle.
            if (pivot_labels) {
                for (int p = tid; p < m; p += blockDim.x)
                    if ((present[p >> 6] >> (p & 63)) & 1ULL)
                        out[pivot_column[p]] = (temp[h.check_words + (p >> 6)] >> (p & 63)) & 1;
            } else {
                for (int bit = tid; bit < n; bit += blockDim.x)
                    out[bit] = (temp[h.check_words + (bit >> 6)] >> (bit & 63)) & 1;
            }
        }
    } else if constexpr (PerClusterPublication) {
        if (tid == 0) {
            active_clusters = 0;
            phase = 1;
            for (int id = 0; id < clusters; ++id)
                if (live[id])
                    merge[active_clusters++] = id;
        }
        RepairSync<OneWarp>::join();
        const int warps = blockDim.x / 32;
        if (warps > 1 && active_clusters > 1) {
            const int lane = tid & 31, warp = tid / 32;
            for (int slot = warp; slot < active_clusters; slot += warps) {
                const int id = merge[slot];
                const uint64_t *residual = residuals + size_t(id) * width;
                const bool result = highest(residual, h.check_words) < 0;
                if (lane == 0 && !result)
                    atomicExch(&phase, 0);
                // Ownership partitions output bytes. Retain XOR composition;
                // no other live cluster writes a byte selected by this guard.
                // A pivot's cluster owns the check and its one fresh column.
                if (pivot_labels) {
                    for (int p = lane; p < m; p += 32)
                        if (((present[p >> 6] >> (p & 63)) & 1ULL) && owner(check_owner[p], parent) == id)
                            out[pivot_column[p]] ^= (residual[h.check_words + (p >> 6)] >> (p & 63)) & 1;
                } else {
                    for (int b = lane; b < n; b += 32)
                        if (owner(bit_owner[b], parent) == id) {
                            const int column = CompactColumns ? column_ids[b] : b;
                            if (column >= 0)
                                out[b] ^= (residual[h.check_words + (column >> 6)] >> (column & 63)) & 1;
                        }
                }
                __syncwarp();
            }
            RepairSync<OneWarp>::join();
            if (tid == 0)
                ok = phase != 0;
        } else {
            for (int slot = 0; slot < active_clusters; ++slot) {
                const int id = merge[slot];
                const uint64_t *residual = residuals + size_t(id) * width;
                bool result = highest(residual, h.check_words) < 0;
                if (tid == 0)
                    ok = ok && result;
                if (pivot_labels) {
                    for (int p = tid; p < m; p += blockDim.x)
                        if (((present[p >> 6] >> (p & 63)) & 1ULL) && owner(check_owner[p], parent) == id)
                            out[pivot_column[p]] ^= (residual[h.check_words + (p >> 6)] >> (p & 63)) & 1;
                } else {
                    for (int b = tid; b < n; b += blockDim.x)
                        if (owner(bit_owner[b], parent) == id) {
                            const int column = CompactColumns ? column_ids[b] : b;
                            if (column >= 0)
                                out[b] ^= (residual[h.check_words + (column >> 6)] >> (column & 63)) & 1;
                        }
                }
                RepairSync<OneWarp>::join();
            }
        }
    } else {
        // A growth exit that is not fallback has no live invalid roots.
        // Every residual mutation publishes its exact reduction result before
        // the next frozen snapshot, so the final residual check is already
        // satisfied.
        // Growth has joined: each owned bit has one live root and therefore
        // one contributing residual. Its XOR into the initialised zero byte
        // is one assignment; unowned bits stay zero. Compact columns retain
        // their admission-coordinate map. Pivot labels publish each fresh
        // column once from its pivot's cluster; every other bit stays zero.
        if (pivot_labels) {
            for (int p = tid; p < m; p += blockDim.x)
                if ((present[p >> 6] >> (p & 63)) & 1ULL) {
                    const uint64_t *residual = residuals + size_t(owner(check_owner[p], parent)) * width;
                    out[pivot_column[p]] = (residual[h.check_words + (p >> 6)] >> (p & 63)) & 1;
                }
            // A toggled witness's own column belongs to no pivot.
            if constexpr (Refine)
                if (refined)
                    for (int i = tid; i < *stage.count; i += blockDim.x)
                        if (stage.root[i] >= 0 && stage.toggled[i]) out[stage.self[i]] = 1;
        } else
        for (int b = tid; b < n; b += blockDim.x) {
            const int id = owner(bit_owner[b], parent);
            if (id >= 0) {
                const int column = CompactColumns ? column_ids[b] : b;
                if (column >= 0) {
                    const uint64_t *residual = residuals + size_t(id) * width;
                    out[b] = (residual[h.check_words + (column >> 6)] >> (column & 63)) & 1;
                }
            }
        }
    }
    RepairSync<OneWarp>::join();
    // Every exit's verdict is exact (each live cluster's reduced residual, or
    // the global basis solve), so release publishes it as the CPU does. Debug
    // builds re-prove the published row against the original H, one
    // whole-block proof; concurrent failed rows only perform an idempotent
    // atomic write to the shared flag, never race on the published byte.
#ifndef NDEBUG
    if (tid == 0)
        phase = ok ? 1 : 0;
    RepairSync<OneWarp>::join();
    if (ok)
        for (int r = tid; r < m; r += blockDim.x) {
            uint8_t parity = 0;
            for (int e = h.row_ptr[r]; e < h.row_ptr[r + 1]; ++e)
                parity ^= out[h.row_ind[e]];
            if (parity != syndrome[r])
                atomicExch(&phase, 0);
        }
    RepairSync<OneWarp>::join();
    if (tid == 0) {
        satisfied[shot] = phase != 0;
    }
#else
    if (tid == 0)
        satisfied[shot] = ok;
#endif
}

template <class T, bool Refill, bool OneWarp = false, bool CompactColumns = false, bool CompactRows = false, bool Radix = false>
__global__ __launch_bounds__(OneWarp ? 32 : Radix ? 128 : 1024, OneWarp ? 16 : Radix ? 8 : 1) void lsd0_kernel(LsdMatrix h, LsdOptions<T> options, const uint8_t *syndromes,
    const T *llrs, uint8_t *output, uint8_t *satisfied, size_t shots, size_t stride,
    uint64_t *words, int *ints, uint8_t *bytes, size_t wp, size_t ip, size_t bp,
    const uint8_t *mask, bool shared_state, unsigned *cursor, ActiveShots compact) {
    // Queued dense merges publish per cluster to preserve their resource
    // footprint; other variants publish once after growth joins.
    constexpr bool per_cluster_publication = Refill && !CompactColumns && !Radix;
    if constexpr (Refill) {
        RepairAdmission<OneWarp> work{blockIdx.x, shots, cursor, compact};
        for (; work.shot < shots; work.advance())
            lsd0_solve<T, OneWarp, CompactColumns, CompactRows, Radix, per_cluster_publication>(h, options, syndromes, llrs, output, satisfied, shots, stride,
                       words, ints, bytes, wp, ip, bp, mask, shared_state, work.shot, blockIdx.x);
    } else {
        lsd0_solve<T, OneWarp, CompactColumns, CompactRows, Radix, per_cluster_publication>(h, options, syndromes, llrs, output, satisfied, shots, stride,
                   words, ints, bytes, wp, ip, bp, mask, shared_state, blockIdx.x, blockIdx.x);
    }
}
// Dense pivot-labelled matrices of 2,049 to 8,192 checks (Plan::chain kChainWords):
// the same solve, its warp chain holding rows in kChainWords lane slots.
template <class T, bool Refill>
__global__ __launch_bounds__(1024, 1) void lsd0_wide_kernel(LsdMatrix h, LsdOptions<T> options, const uint8_t *syndromes,
    const T *llrs, uint8_t *output, uint8_t *satisfied, size_t shots, size_t stride,
    uint64_t *words, int *ints, uint8_t *bytes, size_t wp, size_t ip, size_t bp,
    const uint8_t *mask, bool shared_state, unsigned *cursor, ActiveShots compact) {
    RepairAdmission<> work{blockIdx.x, shots, Refill ? cursor : nullptr, Refill ? compact : ActiveShots{}};
    for (; work.shot < shots; work.advance())
        lsd0_solve<T, false, false, false, false, Refill, kChainWords>(h, options, syndromes, llrs, output,
            satisfied, shots, stride, words, ints, bytes, wp, ip, bp, mask, shared_state, work.shot, blockIdx.x);
}
// Dense pivot-labelled matrices of 8,193 to 22,528 checks (Plan::chain
// kWiderChainWords): the same solve with kWiderChainWords lane slots, on blocks
// of at most 512 threads, whose 128 registers a thread hold them (the 64 of a
// 1,024-thread block spill kilobytes).
constexpr int kWiderChainWords = 11;
template <class T, bool Refill>
__global__ __launch_bounds__(512, 1) void lsd0_wider_kernel(LsdMatrix h, LsdOptions<T> options, const uint8_t *syndromes,
    const T *llrs, uint8_t *output, uint8_t *satisfied, size_t shots, size_t stride,
    uint64_t *words, int *ints, uint8_t *bytes, size_t wp, size_t ip, size_t bp,
    const uint8_t *mask, bool shared_state, unsigned *cursor, ActiveShots compact) {
    RepairAdmission<> work{blockIdx.x, shots, Refill ? cursor : nullptr, Refill ? compact : ActiveShots{}};
    for (; work.shot < shots; work.advance())
        lsd0_solve<T, false, false, false, false, Refill, kWiderChainWords>(h, options, syndromes, llrs, output,
            satisfied, shots, stride, words, ints, bytes, wp, ip, bp, mask, shared_state, work.shot, blockIdx.x);
}
// The second stage (lsd_refine) on the ordinary dense kernel: the same solve with its refine phase; the
// order-0 kernels above keep their instructions.
template <class T, bool Refill, bool OneWarp>
__global__ __launch_bounds__(OneWarp ? 32 : 1024, OneWarp ? 16 : 1) void lsd0_refine_kernel(LsdMatrix h, LsdOptions<T> options,
    const uint8_t *syndromes, const T *llrs, uint8_t *output, uint8_t *satisfied, size_t shots, size_t stride,
    uint64_t *words, int *ints, uint8_t *bytes, size_t wp, size_t ip, size_t bp,
    const uint8_t *mask, bool shared_state, unsigned *cursor, ActiveShots compact, LsdRefine refine) {
    RepairAdmission<OneWarp> work{blockIdx.x, shots, Refill ? cursor : nullptr, Refill ? compact : ActiveShots{}};
    for (; work.shot < shots; work.advance())
        lsd0_solve<T, OneWarp, false, false, false, false, 1, true>(h, options, syndromes, llrs, output, satisfied,
            shots, stride, words, ints, bytes, wp, ip, bp, mask, shared_state, work.shot, blockIdx.x, refine);
}
// The second stage on dense pivot-labelled matrices of 2,049 to 8,192 checks: the refine solve, its warp chain
// holding rows in kChainWords lane slots.
template <class T, bool Refill>
__global__ __launch_bounds__(1024, 1) void lsd0_wide_refine_kernel(LsdMatrix h, LsdOptions<T> options,
    const uint8_t *syndromes, const T *llrs, uint8_t *output, uint8_t *satisfied, size_t shots, size_t stride,
    uint64_t *words, int *ints, uint8_t *bytes, size_t wp, size_t ip, size_t bp,
    const uint8_t *mask, bool shared_state, unsigned *cursor, ActiveShots compact, LsdRefine refine) {
    RepairAdmission<> work{blockIdx.x, shots, Refill ? cursor : nullptr, Refill ? compact : ActiveShots{}};
    for (; work.shot < shots; work.advance())
        lsd0_solve<T, false, false, false, false, false, kChainWords, true>(h, options, syndromes, llrs, output,
            satisfied, shots, stride, words, ints, bytes, wp, ip, bp, mask, shared_state, work.shot, blockIdx.x, refine);
}
// The second stage on dense pivot-labelled matrices of 8,193 to 22,528 checks: the refine solve with
// kWiderChainWords lane slots, on blocks of at most 512 threads, as lsd0_wider_kernel.
template <class T, bool Refill>
__global__ __launch_bounds__(512, 1) void lsd0_wider_refine_kernel(LsdMatrix h, LsdOptions<T> options,
    const uint8_t *syndromes, const T *llrs, uint8_t *output, uint8_t *satisfied, size_t shots, size_t stride,
    uint64_t *words, int *ints, uint8_t *bytes, size_t wp, size_t ip, size_t bp,
    const uint8_t *mask, bool shared_state, unsigned *cursor, ActiveShots compact, LsdRefine refine) {
    RepairAdmission<> work{blockIdx.x, shots, Refill ? cursor : nullptr, Refill ? compact : ActiveShots{}};
    for (; work.shot < shots; work.advance())
        lsd0_solve<T, false, false, false, false, false, kWiderChainWords, true>(h, options, syndromes, llrs, output,
            satisfied, shots, stride, words, ints, bytes, wp, ip, bp, mask, shared_state, work.shot, blockIdx.x, refine);
}
template <class T> struct RepairKernel<T, true> {
    using Matrix = LsdMatrix;
    static Matrix view(RepairMatrix global, const GpuOptions& execution, unsigned* queue) {
        Matrix h;
        static_cast<RepairMatrix&>(h) = global;
        h.local_columns = int(execution.lsd_local_columns);
        h.local_rows = int(execution.lsd_local_rows);
        // Pivot labels shrink dense checks <= bits; tall matrices retain the
        // original-bit width inherited from the shared repair matrix.
        if (h.local_columns)
            h.row_words = int((size_t(h.local_columns) + 63) / 64);
        else if (h.checks <= h.bits)
            h.row_words = h.check_words;
        if (h.local_rows) h.check_words = int((size_t(h.local_rows) + 63) / 64);
        h.arena_overflow_ids = queue ? queue + 2 : nullptr;
        h.arena_overflow_count = queue;
        return h;
    }
    // Host-only decision, frozen by sizes() and retained by the common owner.
    // No shape/resource query is repeated in worker admission or graph capture.
    // `chain` is the lane slots of the wide kernel planned (0: none).
    // `refine` is the second stage set by set_refine_priors (null weights: order 0).
    struct Plan { bool radix = false; int chain = 0; LsdRefine refine{}; };
    // The lane slots of the chain kernel a matrix of `check_words` words runs at `threads`: 0 (none: the ordinary
    // kernel's one-slot chain, or the block chain beyond the chain kernels' bounds), kChainWords (lsd0_wide) or
    // kWiderChainWords (lsd0_wider, at most 512 threads). Dense pivot-labelled rows only.
    static int chain_slots(bool pivot_labels, int check_words, int threads) noexcept {
        return !pivot_labels || check_words <= 32 ? 0
            : check_words <= 32 * kChainWords ? kChainWords
            : check_words <= 32 * kWiderChainWords && threads <= 512 ? kWiderChainWords : 0;
    }
    // Whether the second stage (lsd_refine) can run on `pcm` at `threads`: on the ordinary kernel's one-slot chain or
    // on a chain kernel, the rule sizes() plans by. A 32-thread launch selects no chain kernel, and the block chain
    // has no refine instance.
    static bool refine_fits(const PCM& pcm, int threads, const LsdOptions<T>& options, const GpuOptions& execution) noexcept {
        const bool pivot_labels = !execution.lsd_local_columns && pcm.check_count <= pcm.bit_count;
        const int words = int((size_t(pcm.check_count) + 63) / 64);
        return options.bits_per_step == 1 && pivot_labels &&
               (words <= 32 || (threads != 32 && chain_slots(pivot_labels, words, threads) != 0));
    }
    template <bool Refill>
    static auto kernel(int threads, bool compact_columns = false, bool compact_rows = false,
                       bool use_radix = false, int chain = 0) {
        if (use_radix)
            return lsd0_kernel<T, Refill, false, false, false, true>;
        if (chain && threads != 32)
            return chain == kChainWords ? lsd0_wide_kernel<T, Refill> : lsd0_wider_kernel<T, Refill>;
        if (compact_rows)
            return threads == 32 ? lsd0_kernel<T, Refill, true, true, true>
                                : lsd0_kernel<T, Refill, false, true, true>;
        if (compact_columns)
            return threads == 32 ? lsd0_kernel<T, Refill, true, true>
                                : lsd0_kernel<T, Refill, false, true>;
        return threads == 32 ? lsd0_kernel<T, Refill, true, false>
                             : lsd0_kernel<T, Refill, false, false>;
    }
    // The refine instance: the wide one for a planned kChainWords chain, the wider one for a kWiderChainWords chain
    // (the owner refuses the second stage on a chain at 32 threads, refine_fits).
    template <bool Refill>
    static auto refine_kernel(int threads, int chain) {
        if (chain == kWiderChainWords) return lsd0_wider_refine_kernel<T, Refill>;
        if (chain) return lsd0_wide_refine_kernel<T, Refill>;
        return threads == 32 ? lsd0_refine_kernel<T, Refill, true> : lsd0_refine_kernel<T, Refill, false>;
    }
    // The variant kernel() selects at this width, as the execution record
    // names it; "+certified" where lsd0_solve's certified route is on, "+refine" with the second stage.
    static const char* variant(int checks, int bits, const LsdOptions<T>& options, int threads,
                               const GpuOptions& execution, const Plan& plan) noexcept {
        if (plan.radix) return "radix";
        const bool wide = plan.chain && threads != 32;
        const bool certified = std::is_same_v<T, float> && !execution.lsd_local_columns &&
            !execution.lsd_local_rows && options.bits_per_step == 1 && checks <= bits && (checks + 63) / 64 <= 32 * (wide ? plan.chain : 1);
        if (wide && plan.chain == kWiderChainWords && plan.refine.weights)
            return certified ? "lsd0-wider+certified+refine" : "lsd0-wider+refine";
        if (wide && plan.chain == kWiderChainWords) return certified ? "lsd0-wider+certified" : "lsd0-wider";
        if (wide && plan.refine.weights) return certified ? "lsd0-wide+certified+refine" : "lsd0-wide+refine";
        if (wide) return certified ? "lsd0-wide+certified" : "lsd0-wide";
        if (plan.refine.weights && threads == 32) return certified ? "one-warp+certified+refine" : "one-warp+refine";
        if (plan.refine.weights) return certified ? "lsd0+certified+refine" : "lsd0+refine";
        if (threads == 32) return certified ? "one-warp+certified" : "one-warp";
        return certified ? "lsd0+certified" : "lsd0";
    }
    static void sizes(LsdMatrix h, LsdOptions<T> options, int threads, size_t &w, size_t &i, size_t &b,
                      size_t &shared, Plan& plan) {
        const bool pivot_labels = !h.local_columns && h.checks <= h.bits;
        const size_t cap = std::min(options.bits_per_step, h.bits);
        const size_t width = size_t(h.check_words) + h.row_words;
        const size_t state_ints = checked_product(h.checks, 8) + size_t(h.bits);
        const size_t state_bytes = checked_product(state_ints, sizeof(int));
        const size_t prior_bytes = checked_product(h.bits, sizeof(T));
        const size_t temporary_words = width + h.check_words;
        const size_t required =
            ((state_bytes + 7) / 8) * 8 + ((prior_bytes + 7) / 8) * 8 +
            checked_product(temporary_words, sizeof(uint64_t));
        // Dense pivot-labelled rows of 33 to 32 * kChainWords words run the wide
        // kernel; up to 32 * kWiderChainWords words, the wider one, whose blocks
        // hold at most 512 threads (a wider configured width keeps lsd0).
        plan.chain = chain_slots(pivot_labels, h.check_words, threads);
        const auto shared_budget = [&](bool radix) {
            size_t budget = 48 * 1024;
            // Price every variant the owner may select.
            const auto price = [&](auto fn) {
                cudaFuncAttributes attributes{};
                check(cudaFuncGetAttributes(&attributes, fn), "CUDA LSD prepared resources");
                const size_t available = attributes.sharedSizeBytes < 48 * 1024
                    ? 48 * 1024 - attributes.sharedSizeBytes : 0;
                budget = std::min({budget, available, size_t(attributes.maxDynamicSharedSizeBytes)});
            };
            // The order-0 variants are named first, so their instances keep their place in the module.
            if (!plan.refine.weights) {
                price(kernel<false>(threads, h.local_columns != 0, h.local_rows != 0, radix, plan.chain));
                price(kernel<true>(threads, h.local_columns != 0, h.local_rows != 0, radix, plan.chain));
            } else {
                price(refine_kernel<false>(threads, plan.chain));
                price(refine_kernel<true>(threads, plan.chain));
            }
            return budget;
        };
        const size_t incumbent = shared_budget(false);
        size_t budget = incumbent;
        plan.radix = false;
        // The first bounded candidate needs at least one complete tile. Leave
        // tiny sorts, one-bit frontiers and compact kernels untouched.
        if (threads == 128 && !h.local_columns && h.bits >= 512 && options.bits_per_step > 1 &&
            required <= incumbent) {
            const size_t candidate = shared_budget(true);
            if (required <= candidate) {
                plan.radix = true;
                budget = candidate;
            }
        }
        // Radix is only a shared-state route; global-state solvers keep merge.
        shared = required <= budget ? required : 0;
        w = checked_product(size_t(h.local_rows ? h.local_rows : h.checks) * 2, width) + (shared ? 0 : temporary_words);
        // Four keys per row and one bounded sort/batch region. Match the
        // certified trajectory's precision, shape and growth admission.
        if (std::is_same_v<T, float> && h.checks > 0 && pivot_labels && !h.local_rows &&
            options.bits_per_step == 1 &&
            h.check_words <= 32 * std::max(kChainWords, plan.chain))
            w += checked_product(h.checks, kRowCache) + certified_words(h.checks, h.check_words);
        i = checked_product(h.bits, h.local_columns ? 3 : 2) + checked_product(h.checks, cap) + (shared ? 0 : state_ints);
        if (h.local_rows) i += size_t(h.checks) + size_t(h.local_rows);
        if (pivot_labels) i += size_t(h.checks); // pivot -> original column
        // The second stage's slot state (refine_words, refine_ints).
        if (plan.refine.weights) {
            w += refine_words(h.checks, h.check_words, plan.refine.arena);
            i += refine_ints(h.checks, plan.refine.arena);
        }
        b = h.checks;
    }
    static size_t workers(int threads, size_t shared, const DeviceFacts& facts, size_t chunk, const GpuOptions& execution, const Plan& plan) {
        if (!plan.refine.weights) {
            const auto queued = repair_worker_limit(kernel<true>(threads, execution.lsd_local_columns != 0, execution.lsd_local_rows != 0, plan.radix, plan.chain), threads, shared, facts, chunk);
            (void)repair_worker_limit(kernel<false>(threads, execution.lsd_local_columns != 0, execution.lsd_local_rows != 0, plan.radix, plan.chain), threads, shared, facts, chunk);
            return queued;
        }
        const auto queued = repair_worker_limit(refine_kernel<true>(threads, plan.chain), threads, shared, facts, chunk);
        (void)repair_worker_limit(refine_kernel<false>(threads, plan.chain), threads, shared, facts, chunk);
        return queued;
    }
    // Every variant a single shot can launch (a compact work list selects the
    // queued loop); the radix route is a 128-thread tile sort and keeps the
    // configured width.
    static int one_shot_threads(int configured, size_t shared, const GpuOptions& execution, const Plan& plan) {
        if (plan.radix) return configured;
        const bool columns = execution.lsd_local_columns != 0, rows = execution.lsd_local_rows != 0;
        if (!plan.refine.weights)
            return repair_one_shot_threads(configured, shared, kernel<false>(256, columns, rows, false, plan.chain),
                                           kernel<true>(256, columns, rows, false, plan.chain));
        return repair_one_shot_threads(configured, shared, refine_kernel<false>(256, plan.chain),
                                       refine_kernel<true>(256, plan.chain));
    }
    static void launch(LsdMatrix h, LsdOptions<T> options, const uint8_t *s, const T *l,
                       uint8_t *out, uint8_t *ok, size_t shots, size_t stride, uint64_t *w, int *i,
                       uint8_t *b, size_t wp, size_t ip, size_t bp, int threads,
                       size_t shared_bytes, cudaStream_t stream, const uint8_t *active,
                       size_t workers, unsigned *cursor, ActiveShots compact, const GpuOptions& execution, const Plan& plan) {
        const bool staged = shared_bytes > 0;
        if (!plan.refine.weights) {
            if (cursor)
                kernel<true>(threads, execution.lsd_local_columns != 0, execution.lsd_local_rows != 0, plan.radix, plan.chain)
                    <<<static_cast<unsigned>(workers), threads, shared_bytes, stream>>>(
                    h, options, s, l, out, ok, shots, stride, w, i, b, wp, ip, bp, active, staged, cursor, compact);
            else
                kernel<false>(threads, execution.lsd_local_columns != 0, execution.lsd_local_rows != 0, plan.radix, plan.chain)
                    <<<static_cast<unsigned>(workers), threads, shared_bytes, stream>>>(
                    h, options, s, l, out, ok, shots, stride, w, i, b, wp, ip, bp, active, staged, nullptr, ActiveShots{});
            return;
        }
        (cursor ? refine_kernel<true>(threads, plan.chain) : refine_kernel<false>(threads, plan.chain))
            <<<static_cast<unsigned>(workers), threads, shared_bytes, stream>>>(
            h, options, s, l, out, ok, shots, stride, w, i, b, wp, ip, bp, active, staged, cursor,
            cursor ? compact : ActiveShots{}, plan.refine);
    }
};
} // namespace ldpc::gpu
#include "../../core/gpu/repair_decoder.inc"
template class ldpc::gpu::RepairDecoder<float, true>;
template class ldpc::gpu::RepairDecoder<double, true>;
