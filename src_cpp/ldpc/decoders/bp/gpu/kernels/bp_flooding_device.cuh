// gpu/kernels/bp_flooding_device.cuh
//
// Flooding min-sum on the device: one shot (bp_flooding_shot) for both flooding schedules and every message format.
//
// - A check is cut into parts of at most 32 edges. A shot keeps its posteriors and a record a part (BpFloodingRow),
//   nothing an edge: a check sends two values, the second one to the edge that holds its smallest magnitude, and a bit
//   of the record gives the sign.
// - bp_flooding_sums adds up each bit's posterior from the records of its checks.
// - bp_flooding_checks reads the posteriors back: what a bit sends to a check is its posterior less the message it had
//   from there. The same walk gives the parity of the hard decisions, which is the convergence check, and the next
//   records.
// - The first round's records are the priors' own, the same for every shot but for the signs of its target.
// - The checks are numbered by falling degree, the bits by falling degree and then by their first two checks. Lists are
//   stored 32 at a time, the k-th entries side by side (BpFloodingLists). So the 32 lanes of a warp, which take
//   neighbouring numbers, walk lists of about one length and read each step of them as one 128-byte line.
// - An integer format's codes are held as floating values: every sum and ceiling of theirs is exact.

#pragma once
#include <algorithm>
#include <bit>
#include <numeric>
#include <vector>

#include "../../../../core/pcm.hpp"
#include "bp_history.cuh"
#include "bp_min_sum_device.cuh"
namespace ldpc::gpu {
inline constexpr int kBpFloodingPart = 32;  // edges, a sign bit each
// The messages to a part's edges: `other` at place `least` and `message` at the others, negative where bit 31 - place
// of `signs` is set. The alignment makes a record of floats one load.
template <class T>
struct alignas(sizeof(T) < 8 ? 16 : 8) BpFloodingRow {
    T message, other;
    int least;
    unsigned signs;
};
struct BpFloodingPart {
    int first, degree, check;  // its bits are bits[first + 32 k]; the caller's number of its check
};
struct BpFloodingSlice {
    int first, depth;  // of 32 bits: the edges of bit c are edges[first + c % 32 + 32 k]
};
template <class T>
struct BpFloodingPlan {
    int parts{};
    // The checks of several parts come first: how many, their parts, and where the parts of each begin.
    int joined{}, joined_parts{};
    const int* begins{};
    const BpFloodingPart* part{};
    const int* bits{};
    // An edge is 32 part + place. A list shorter than its slice ends on part `parts`, whose messages are zero.
    const BpFloodingSlice* slices{};
    const unsigned* edges{};
    const int* places{};  // the number here of each of the caller's bits
    const T* prior{};
    const BpFloodingRow<T>* first{};
    T message_ceiling{}, posterior_ceiling{};  // of an integer format
};
// What the shared memory of a block holds of its shot's state, parts + 1 records and then the posteriors in the
// numbering here; device memory holds the rest.
enum class BpFloodingHeld { Nothing, Records, Whole };
// What a launch's shots write; `rows` and `sums` are read only where shared memory does not hold them.
template <class T>
struct BpFloodingShots {
    BpFloodingRow<T>* rows{};
    T* sums{};
    T* posterior{};
    unsigned char* hard{};
    // The round minimum of the posteriors (bp_history.cuh) of a shot that fails, or null; the rounds fold it in
    // `folded`, in the numbering here.
    T *history{}, *folded{};
};
// The numbering and the lists of a matrix, made once by the owner.
struct BpFloodingLists {
    std::vector<int> begins{0}, bits, places;
    std::vector<BpFloodingPart> part;
    std::vector<BpFloodingSlice> slices;
    std::vector<unsigned> edges;
    int joined = 0, joined_parts = 0;
    explicit BpFloodingLists(const PCM& h) : places(std::size_t(h.bit_count)) {
        const auto count = [](const std::vector<int>& ptr, int i) { return ptr[i + 1] - ptr[i]; };
        // The numbers of `walk` by rising key and else as they come.
        const auto sorted = [](const std::vector<int>& walk, auto&& key) {
            std::vector<int> at(1), order(walk.size());
            for (const int i : walk) {
                const auto k = std::size_t(key(i));
                if (at.size() < k + 2) at.resize(k + 2);
                ++at[k + 1];
            }
            std::partial_sum(at.begin(), at.end(), at.begin());
            for (const int i : walk) order[std::size_t(at[std::size_t(key(i))]++)] = i;
            return order;
        };
        struct Next { int part, place; };
        std::vector<int> checks(std::size_t(h.check_count)), order(places.size());
        std::vector<Next> next(checks.size());  // of each check: where its next bit goes
        std::iota(checks.begin(), checks.end(), 0);
        for (const int r : sorted(checks, [&](int r) { return h.edge_count - count(h.csr_ptr, r); })) {
            const int degree = count(h.csr_ptr, r);
            const int cuts = std::max(1, (degree + kBpFloodingPart - 1) / kBpFloodingPart);
            next[std::size_t(r)] = {int(part.size()), 0};
            for (int k = 0; k < cuts; ++k) part.push_back({0, degree / cuts + (k < degree % cuts), r});
            begins.push_back(int(part.size()));
            if (cuts > 1) ++joined, joined_parts = int(part.size());
        }
        for (std::size_t s = 0; s < part.size(); s += 32) {
            int depth = 0;
            for (std::size_t k = s; k < std::min(s + 32, part.size()); ++k) {
                part[k].first = int(bits.size() + (k - s));
                depth = std::max(depth, part[k].degree);
            }
            bits.resize(bits.size() + std::size_t(32) * depth);
        }
        std::iota(order.begin(), order.end(), 0);
        for (const int k : {1, 0})
            order = sorted(order, [&](int c) {
                return count(h.csc_ptr, c) > k ? next[std::size_t(h.csc_ind[h.csc_ptr[c] + k])].part : 0;
            });
        order = sorted(order, [&](int c) { return h.edge_count - count(h.csc_ptr, c); });
        // A bit adds its messages in the caller's order of its checks; a check lists its bits by their numbers here.
        for (std::size_t c = 0; c < order.size(); ++c) {
            if (c % 32 == 0) {
                slices.push_back({int(edges.size()), count(h.csc_ptr, order[c])});
                edges.resize(edges.size() + std::size_t(32) * slices.back().depth,
                             unsigned(kBpFloodingPart * part.size()));
            }
            places[std::size_t(order[c])] = int(c);
            std::size_t at = std::size_t(slices.back().first) + c % 32;
            for (int k = h.csc_ptr[order[c]]; k < h.csc_ptr[order[c] + 1]; ++k, at += 32) {
                Next& to = next[std::size_t(h.csc_ind[k])];
                if (to.place == part[to.part].degree) ++to.part, to.place = 0;
                bits[std::size_t(part[to.part].first + 32 * to.place)] = int(c);
                edges[at] = unsigned(kBpFloodingPart * to.part + to.place++);
            }
        }
    }
};
#ifdef __CUDACC__
// The value with its sign turned where the top bit is set.
__device__ __forceinline__ float bp_flooding_turned(float value, unsigned top) {
    return __uint_as_float(__float_as_uint(value) ^ (top & 0x80000000u));
}
__device__ __forceinline__ double bp_flooding_turned(double value, unsigned top) {
    return __hiloint2double(__double2hiint(value) ^ int(top & 0x80000000u), __double2loint(value));
}
// Top bit set where a sum decides for a flipped bit (bp::llr_is_nonpositive); the other bits hold nothing.
template <class T>
__device__ __forceinline__ unsigned bp_flooding_set(T sum) {
    using Bits = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
    constexpr T next = std::bit_cast<T>(std::bit_cast<Bits>(bp::llr_zero_tolerance<T>()) + 1);
    if constexpr (sizeof(T) == 8) return unsigned(__double2hiint(sum - next));
    else return __float_as_uint(sum - next);
}
template <class T>
__device__ __forceinline__ T bp_flooding_message(const BpFloodingRow<T>& row, int place) {
    return bp_flooding_turned(place == row.least ? row.other : row.message, row.signs << place);
}
template <bool Codes, class T>
__device__ __forceinline__ T bp_flooding_held(T value, [[maybe_unused]] const T& ceiling) {
    if constexpr (Codes) return fmax(fmin(value, ceiling), -ceiling);
    else return value;
}
// The posteriors of a round, and with a history their minimum over the rounds so far.
// Few: the lanes of a launch of few shots are too few to hide the time memory takes, so each reads several entries of a
// list, and then all that they name, before it uses the first (`together`). Past the end of its list it reads an entry
// that counts for nothing; Clustered, where that is a read of device memory, it passes over it.
template <bool Codes, bool Few, bool Clustered, class T>
__device__ __forceinline__ void bp_flooding_sums(const BpDevicePlan<T>& p, const BpFloodingPlan<T>& q,
                                                 const BpFloodingShots<T>& out, std::size_t shot, int round,
                                                 const BpFloodingRow<T>* rows, T* sums, int lane, int width) {
    for (int c = lane; c < p.n; c += width) {
        T sum = q.prior[c];
        const BpFloodingSlice slice = q.slices[c / 32];
        const unsigned* at = q.edges + slice.first + c % 32;
        constexpr int together = Few ? 4 : 1;
#pragma unroll 1
        for (int left = slice.depth; left > 0; left -= together, at += 32 * together) {
            unsigned edge[together];
            BpFloodingRow<T> row[together];
#pragma unroll
            for (int i = 0; i < together; ++i) edge[i] = i < left ? at[32 * i] : unsigned(kBpFloodingPart * q.parts);
#pragma unroll
            for (int i = 0; i < together; ++i)
                if (!Clustered || i < left) row[i] = rows[edge[i] / kBpFloodingPart];
#pragma unroll
            for (int i = 0; i < together; ++i)
                if (!Clustered || i < left)
                    sum = bp_flooding_held<Codes>(sum + bp_flooding_message(row[i], int(edge[i] % kBpFloodingPart)),
                                                  q.posterior_ceiling);
        }
        sums[c] = sum;
        if (out.history) {
            T& least = out.folded[shot * p.n + c];
            least = round ? history_min(least, sum) : sum;
        }
    }
}
// Whether a check this lane ends is unsatisfied by the posteriors. `last`: no round follows, and the records of whole
// checks stay as they are. First: the records of the priors themselves (no posterior and no target is read).
// A lane walks a part. Few: a shot may have more lanes than parts, and 2 to 32 neighbouring lanes share one.
template <bool Codes, bool Few, bool Clustered, bool First, class T>
__device__ __forceinline__ bool bp_flooding_checks(const BpDevicePlan<T>& p, const BpFloodingPlan<T>& q,
                                                   BpFloodingRow<T>* rows, const T* sums, const unsigned char* target,
                                                   int lane, int width, bool last) {
    const BpMinSumArithmetic<std::conditional_t<Codes, std::int16_t, T>, true, T> of{p};
    using Value = typename decltype(of)::Value;
    const T largest = Codes ? q.message_ceiling : std::numeric_limits<T>::max();
    bool mismatch = false;
    // The two messages of a check from its two smallest magnitudes. `odd` holds the parity of the signs sent in bit 0,
    // `unsatisfied` that of the hard decisions in bit 31.
    const auto finish = [&](BpFloodingRow<T>& row, int check, bool single, T min1, T min2, unsigned odd,
                            unsigned unsatisfied) {
        const bool flip = !First && target[check];
        mismatch |= bool(unsatisfied >> 31) != flip;
        const bool negative = bool(odd & 1) != flip;
        row.message = T(of.message(Value(min1), negative));
        row.other = T(of.message(single ? of.single() : Value(min2), negative));
    };
    int lanes = 1;
    if constexpr (Few)
        while (lanes < 32 && 2LL * lanes * q.parts <= width) lanes *= 2;
    const int offset = Few ? lane % lanes : 0;
    for (int s = Few ? lane / lanes : lane; s < q.parts; s += Few ? width / lanes : width) {
        const BpFloodingPart part = q.part[s];
        const int* bit = q.bits + part.first + 32 * offset;
        BpFloodingRow<T> row{};
        if constexpr (!First) row = rows[s];
        T min1 = largest, min2 = largest;
        int least = -1;
        unsigned sent = 0, unsatisfied = 0;
        constexpr int together = Clustered ? 8 : Few ? 4 : 1;
#pragma unroll 1
        for (int k = offset; k < part.degree; k += together * lanes, bit += 32 * together * lanes) {
            int at[together];
            T sum[together];
#pragma unroll
            for (int i = 0; i < together; ++i) at[i] = k + i * lanes < part.degree ? bit[32 * i * lanes] : 0;
#pragma unroll
            for (int i = 0; i < together; ++i)
                if (!Clustered || k + i * lanes < part.degree) sum[i] = First ? q.prior[at[i]] : sums[at[i]];
#pragma unroll
            for (int i = 0; i < together; ++i) {
                const int place = k + i * lanes;
                if (place >= part.degree) break;
                T value = sum[i];
                if constexpr (!First) {
                    unsatisfied ^= bp_flooding_set(value);
                    value -= bp_flooding_message(row, place);
                }
                value = bp_flooding_held<Codes>(value, q.message_ceiling);
                const T magnitude = fabs(value);
                if constexpr (Few) sent |= (bp_flooding_set(value) & 0x80000000u) >> place;
                else sent = __funnelshift_l(bp_flooding_set(value), sent, 1);
                least = magnitude <= min1 ? place : least;
                min2 = fmin(min2, fmax(min1, magnitude));
                min1 = fmin(min1, magnitude);
            }
        }
        if constexpr (Few) {
            const unsigned group = ~0u >> (32 - lanes) << (lane % 32 - offset);
            for (int half = lanes / 2; half; half /= 2) {
                const T one = __shfl_xor_sync(group, min1, half), two = __shfl_xor_sync(group, min2, half);
                const int place = __shfl_xor_sync(group, least, half);
                least = one < min1 || (one == min1 && place > least) ? place : least;
                min2 = fmin(fmin(min2, two), fmax(min1, one));
                min1 = fmin(min1, one);
                sent |= __shfl_xor_sync(group, sent, half);
                unsatisfied ^= __shfl_xor_sync(group, unsatisfied, half);
            }
        } else sent <<= -part.degree & 31;
        if (s < q.joined_parts) row = {min1, min2, int(unsigned(least) | (unsatisfied & 0x80000000u)), sent};
        else {
            finish(row, part.check, part.degree == 1, min1, min2, unsigned(__popc(sent)), unsatisfied);
            if (last) continue;
            row.least = least;
            row.signs = sent;
        }
        if (offset == 0) rows[s] = row;
    }
    if (!q.joined) return mismatch;
    // A check of several parts: they hold the magnitudes, and the parity of the hard decisions beside `least`.
    bp_barrier(width);
    for (int r = lane; r < q.joined; r += width) {
        const int begin = q.begins[r], end = q.begins[r + 1];
        T min1 = largest, min2 = largest;
        int holder = begin, least = 0;
        unsigned odd = 0, unsatisfied = 0;
#pragma unroll 4
        for (int s = begin; s < end; ++s) {
            const auto row = rows[s];
            if (row.message <= min1) holder = s, least = row.least & 31;
            min2 = fmin(fmin(min2, row.other), fmax(min1, row.message));
            min1 = fmin(min1, row.message);
            odd ^= unsigned(__popc(row.signs));
            unsatisfied ^= unsigned(row.least);
        }
        BpFloodingRow<T> row;
        finish(row, q.part[begin].check, false, min1, min2, odd, unsatisfied);
        if (last) continue;
#pragma unroll 1
        for (int s = begin; s < end; ++s) {
            rows[s].message = row.message;
            rows[s].other = row.other;
            rows[s].least = s == holder ? least : -1;
        }
    }
    return mismatch;
}
// The priors in the numbering here and the first round's records, by one block for good.
template <bool Codes, class T>
__device__ __forceinline__ void bp_flooding_prepare(const BpDevicePlan<T>& p, const BpFloodingPlan<T>& q, T* prior,
                                                    BpFloodingRow<T>* first, int lane, int width) {
    for (int c = lane; c < p.n; c += width)
        prior[q.places[c]] = !Codes ? bp_prior(p, c)
                                    : T(p.message_bits == 8 ? p.quantized_prior_i8[c] : p.quantized_prior[c]);
    if (lane == 0) first[q.parts] = {};
    bp_barrier(width);
    bp_flooding_checks<Codes, false, false, true, T>(p, q, first, nullptr, nullptr, lane, width, false);
}
// One shot, from its target to its posterior, hard decisions, rounds and flag.
template <bool Codes, BpFloodingHeld Held, bool Few, bool Clustered, class T>
__device__ __forceinline__ void bp_flooding_shot(const BpDevicePlan<T>& p, const BpFloodingPlan<T>& q,
                                                 const BpFloodingShots<T>& out, const unsigned char* targets,
                                                 int* iterations, unsigned char* converged) {
    extern __shared__ __align__(16) unsigned char hot_state[];
    int rank, blocks;
    bp_cluster_shape<Clustered>(rank, blocks);
    const std::size_t shot = blockIdx.x / blocks;
    const int lane = rank * int(blockDim.x) + int(threadIdx.x), width = blocks * int(blockDim.x);
    const auto* const target = targets + shot * p.m;
    auto* rows = reinterpret_cast<BpFloodingRow<T>*>(hot_state);
    T* sums = reinterpret_cast<T*>(rows + q.parts + 1);
    if constexpr (Held == BpFloodingHeld::Nothing) rows = out.rows + shot * (q.parts + 1);
    if constexpr (Held != BpFloodingHeld::Whole) sums = out.sums + shot * p.n;
    for (int s = lane; s <= q.parts; s += width) {
        auto row = q.first[s];
        if (s < q.parts && target[q.part[s].check]) row.message = -row.message, row.other = -row.other;
        rows[s] = row;
    }
    // Every block of a cluster reads the whole target, so all take one route.
    bool nonzero = false;
    for (int r = threadIdx.x; r < p.m; r += blockDim.x) nonzero |= target[r] != 0;
    const bool zero = !__syncthreads_or(nonzero) && p.allow_zero_syndrome_shortcut, runs = !zero && p.budget > 0;
    bool proved = zero;
    int round = 0;
    if (runs) {
        if (Clustered) bp_barrier(width);
        while (!proved && round < p.budget) {
            bp_flooding_sums<Codes, Few, Clustered>(p, q, out, shot, round, rows, sums, lane, width);
            bp_barrier(width);
            const bool last = ++round == p.budget, tested = p.check_syndrome && (round % p.interval == 0 || last);
            if (last && !tested) break;
            const bool mismatch =
                bp_flooding_checks<Codes, Few, Clustered, false>(p, q, rows, sums, target, lane, width, last);
            if (tested) proved = !bp_shot_any<Clustered>(mismatch);
            else bp_barrier(width);
        }
    }
    if (lane == 0) {
        iterations[shot] = round;
        converged[shot] = proved;
    }
    T* const posterior = out.posterior + shot * p.n;
    unsigned char* const hard = out.hard + shot * p.n;
#pragma unroll (Few ? 4 : 1)
    for (int c = lane; c < p.n; c += width) {
        const int place = q.places[c];
        const T sum = (runs ? sums : q.prior)[place];
        if (out.history && runs && !proved)
            out.history[shot * p.n + c] = out.folded[shot * p.n + place] * p.dequant_step;
        hard[c] = !zero && bp_flooding_set(sum) >> 31;
        posterior[c] = sum * p.dequant_step;
    }
    bp_shot_leave<Clustered>();
}
#endif
}  // namespace ldpc::gpu
