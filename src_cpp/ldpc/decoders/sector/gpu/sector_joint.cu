// gpu/sector_joint.cu
//
// The kernels of the joint repair (sector_joint.cuh has the steps and the records). A listed kernel works on one entry
// with a whole block: with few entries a launch lasts as long as its longest one. Block b takes the entries b, b + blocks
// and so on; the loops, whose lengths differ most, take the next one that is left.
#include "sector_joint.cuh"
#include <cuda/atomic>

namespace ldpc::gpu {
namespace {
using namespace sector_kernels;
using sector_detail::kJointImpossible;
constexpr int kJointThreads = 256;
using JointGroup = SectorTaskGroup<kJointThreads>;
// A word that the block of its slot changes while the blocks of later slots read it.
template <class T> using SlotWord = cuda::atomic_ref<T, cuda::thread_scope_device>;
constexpr auto kRelaxed = cuda::memory_order_relaxed;

// The XOR over the group's lanes, on every lane.
template <class Group> __device__ std::uint64_t xor_all(std::uint64_t value) {
    for (int offset = 16; offset; offset >>= 1) value ^= __shfl_xor_sync(warp_mask, value, offset);
    if constexpr (Group::width > 32) {
        __shared__ std::uint64_t part[Group::width / 32];
        if (!(Group::rank() & 31)) part[Group::rank() >> 5] = value;
        Group::sync();
        value = 0;
        for (const std::uint64_t one : part) value ^= one;
        Group::sync();
    }
    return value;
}
// f(i) for this lane's share of the set bits i of a row, whose words are loaded eight at a time.
template <class Group, class F> __device__ __forceinline__ void each_bit(const unsigned *row, int words, F &&f) {
    constexpr int ahead = 8;
    for (int first = Group::rank(); first < words; first += ahead * Group::width) {
        unsigned set[ahead];
#pragma unroll
        for (int k = 0; k < ahead; ++k) set[k] = first + k * Group::width < words ? row[first + k * Group::width] : 0U;
#pragma unroll
        for (int k = 0; k < ahead; ++k)
            for (; set[k]; set[k] &= set[k] - 1) f(32 * (first + k * Group::width) + __ffs(set[k]) - 1);
    }
}
__device__ __forceinline__ bool bit_of(const unsigned *row, int i) { return row[i >> 5] >> (i & 31) & 1U; }
// A parent's group in a sector, or -1.
template <class Real> __device__ __forceinline__ int group_of(const Graph<Real> &g, int parent) {
    const int item = g.group_terms[parent].item;
    return (item < 0 ? -item : item) - 1;
}
// The class of a correction: the word of what its parents commit.
template <class Group, class Real> __device__ std::uint64_t class_word(const Plan<Real> &p, const unsigned *row) {
    const std::uint64_t *const words = p.commit_words();
    std::uint64_t word = 0;
    each_bit<Group>(row, int(row_words(p.parents)), [&](int j) { word ^= words[j]; });
    return xor_all<Group>(word);
}
template <class Real> __device__ unsigned *parent_row(const Plan<Real> &p, unsigned *rows, std::size_t slot) {
    return rows + slot * row_words(p.parents);
}
template <class Group> __device__ void clear_row(unsigned *row, int words) {
    for (int w = Group::rank(); w < words; w += Group::width) row[w] = 0;
}

// Lists a shot of which no two votes settled the paths and whose ends, the records that hold a correction, are of more
// than one class: `proofs`, whether a shot with a proof takes part. A shot without a proof and without an end is listed
// for its first stages. A record that is proved and holds nothing belongs to a path that a settled shot spares
// (hold_paths, count_votes).
template <class Real, int Threads> __global__ void open_shots(JointLaunch<Real> j, bool proofs) {
    using Group = SectorTaskGroup<Threads>;
    const auto &p = j.plan;
    const std::size_t shot = blockIdx.x, slot = shot * p.paths;
    const SectorResult *const records = j.storage.results + slot;
    int ends = 0;
    bool proved = false, spared = false;
    for (int k = 0; k < p.paths; ++k) {
        const bool valid = records[k].valid, own = records[k].proved;
        ends += valid;
        proved |= own && valid;
        spared |= own && !valid;
    }
    if (spared || ends == 1 || (proved && (!proofs || !ends))) return;
    bool split = !ends;
    std::uint64_t common = 0;
    for (int k = 0, seen = 0; k < p.paths && !split; ++k) {
        if (!records[k].valid) continue;
        const std::uint64_t word = class_word<Group>(p, parent_row(p, j.storage.best, slot + k));
        split = seen++ && word != common;
        common = word;
    }
    if (!split || (proved && j.votes && voted_paths(p, j.storage, shot, j.votes, p.paths)) || threadIdx.x) return;
    j.work.shots[atomicAdd(j.work.opened, 1U)] = unsigned(shot);
    j.results[shot].opened = ends > 0;
    if (j.packed_error) atomicAdd(j.packed_error, kJointOpened);
}

// What a row flips of the observables. Returns its cost on thread 0.
template <class Real> __device__ double flip_and_price(const Plan<Real> &p, const unsigned *row, std::uint8_t *flips) {
    project_hard_logicals(BitRow{row}, flips, p.obs_ptr, p.obs_ind, p.observables, p.logical_shift);
    return threadIdx.x < 32 ? row_cost(p, row, int(threadIdx.x)) : 0.0;
}
// The record of a shot's new answer.
__device__ void record(SectorResult &result, double cost, int path, int cycle, bool sector_only) {
    result.cost = cost;
    result.path = path;
    result.checkpoint = cycle;
    result.route = SectorRoute::SectorRepair;
    result.valid = true;
    result.sector_only = sector_only;
}

// The candidate behind (price, at) in the order of price, then number; INT_MAX: there is none. Every warp finds the same.
template <class Stands>
__device__ void next_candidate(const JointCandidate *candidates, int count, Stands &&stands, double &price, int &at) {
    double best = INFINITY;
    int where = INT_MAX;
    for (int c = int(threadIdx.x & 31); c < count; c += 32) {
        if (!stands(c)) continue;
        const double own = candidates[c].price;
        if ((own > price || (own == price && c > at)) && own < best) best = own, where = c;
    }
    for (int offset = 16; offset; offset >>= 1) {
        const double other = __shfl_xor_sync(warp_mask, best, offset);
        const int its = __shfl_xor_sync(warp_mask, where, offset);
        if (other < best || (other == best && its < where)) best = other, where = its;
    }
    price = best, at = where;
}

// A shot's candidates are its ends and, without a proof, its first stages. Each one's groups in the logical sector stand
// as bits in the slot's threshold row (an end) or lift row (a first stage) until the launch ends. The price is the group
// price (aggregate_price) in a shot without a proof and the priors' cost of the groups in one with a proof. A shot
// without a proof takes its first start for its answer, which stands where no start leads to a correction.
template <class Real> __global__ void take_shot_starts(JointLaunch<Real> j, std::size_t at_pool, std::size_t call_shot) {
    constexpr int kTerms = 256;
    __shared__ unsigned any_of[kJointThreads];
    __shared__ int groups[kTerms], many, taken[kJointStarts];
    __shared__ double terms[kTerms];
    __shared__ bool left;
    const auto &p = j.plan;
    const auto &g = p.sector[p.proof_sector];
    const int id = JointGroup::rank(), lane = id & 31, warp = id >> 5, warps = kJointThreads / 32;
    const int words = int(row_words(g.original_columns));
    const std::uint64_t *const commits = p.commit_words();
    if (id < kTerms) groups[id] = 0;  // the compiler reads up to three beyond the last, here and in `taken`
    if (id < kJointStarts) taken[id] = 0;
    for (std::size_t opened = blockIdx.x; opened < *j.work.opened; opened += gridDim.x) {
        const std::size_t shot = j.work.shots[opened], slot = shot * p.paths, entry = at_pool + opened;
        const SectorResult *const records = j.storage.results + slot;
        const std::uint8_t *const first_ok = j.solver[p.proof_sector].ok + j.first_bank + slot;
        bool proved = false, ends = false;
        int saved = 0;
        for (int k = 0; k < p.paths; ++k) {
            proved |= records[k].proved && records[k].valid;
            ends |= records[k].valid;
            saved += p.soft_index[k] >= 0 && j.storage.stage0_saved[slot + k];
        }
        const int count = proved ? p.paths : 2 * p.paths;
        const auto stands = [&](int c) { return c < p.paths ? bool(records[c].valid) : first_ok[c - p.paths] != 0; };
        const auto row = [&](int c) {
            return c < p.paths ? parent_row(p, j.storage.threshold, slot + c) : parent_row(p, j.storage.lift, slot + c - p.paths);
        };
        JointCandidate *const candidates = j.work.candidates + 2 * slot;
        for (int c = 0; c < count; ++c) clear_row<JointGroup>(row(c), words);
        JointGroup::sync();
        for (int c = warp; c < count; c += warps) {  // a warp a candidate
            using Warp = SectorTaskGroup<32>;
            if (!stands(c)) continue;
            std::uint64_t word = 0;
            if (c < p.paths)
                each_bit<Warp>(parent_row(p, j.storage.best, slot + c), int(row_words(p.parents)), [&](int parent) {
                    word ^= commits[parent];
                    if (const int a = group_of(g, parent); a >= 0) flip_parent(row(c), a);
                });
            else {
                const auto *const u = j.solver[p.proof_sector].output + (j.first_bank + slot + c - p.paths) * g.columns;
                for (int a = lane; a < g.original_columns; a += 32)
                    if (u[a] & 1U) {
                        word ^= commits[p.proof_lift[a] >> 1];
                        flip_parent(row(c), a);
                    }
            }
            word = xor_all<Warp>(word);
            if (lane == 0) candidates[c] = {0.0, word};
        }
        JointGroup::sync();
        // The groups that some candidate sets, ascending, kTerms at a time: a warp prices one, then a thread a candidate adds
        // the terms of its own in that order.
        for (int base = 0; base < words; base += JointGroup::width) {
            unsigned set = 0;
            if (base + id < words)
                for (int c = 0; c < count; ++c) set |= row(c)[base + id];
            any_of[id] = set;
            if (!JointGroup::any(set != 0)) continue;
            for (int word = 0;;) {
                if (id == 0) {
                    many = 0;
                    while (word < JointGroup::width && many < kTerms) {
                        if (!any_of[word]) { ++word; continue; }
                        groups[many++] = 32 * (base + word) + __ffs(any_of[word]) - 1;
                        any_of[word] &= any_of[word] - 1;
                    }
                    left = word < JointGroup::width;
                }
                JointGroup::sync();
                for (int i = warp; i < many; i += warps) {
                    const double term = proved ? double(g.alpha0[groups[i]])
                                               : aggregate_price(p, j.storage, shot, g, saved, groups[i]);
                    if (lane == 0) terms[i] = term;
                }
                JointGroup::sync();
                for (int c = id; c < count; c += JointGroup::width) {
                    if (!stands(c)) continue;
                    double price = candidates[c].price;
                    for (int i = 0; i < many; ++i)
                        if (bit_of(row(c), groups[i])) price += terms[i];
                    candidates[c].price = price;
                }
                const bool more = left;
                JointGroup::sync();
                if (!more) break;
            }
        }
        int starts = 0, at = -1;
        for (double price = -INFINITY; starts < kJointStarts;) {
            next_candidate(candidates, count, stands, price, at);
            if (at == INT_MAX) break;
            const std::uint64_t word = candidates[at].word;
            int same_class = 0;
            bool known = false;  // equal solutions have equal prices
            for (int i = 0; i < starts; ++i) {
                const JointCandidate &other = candidates[taken[i]];
                if (other.word != word) continue;
                ++same_class;
                if (other.price != price) continue;
                bool apart = false;
                for (int w = id; w < words; w += JointGroup::width) apart |= row(at)[w] != row(taken[i])[w];
                known |= !JointGroup::any(apart);
            }
            if (known || same_class == kJointClassStarts) continue;
            JointGroup::sync();
            if (id == 0) taken[starts] = at;
            JointGroup::sync();
            ++starts;
        }
        std::uint64_t whole = 0;
        const SectorResult &answer = j.results[shot];
        const bool stands_whole = proved && answer.valid && !answer.sector_only;
        if (stands_whole)
            each_bit<JointGroup>(parent_row(p, j.storage.best, slot + answer.path), int(row_words(p.parents)),
                                 [&](int parent) { whole += std::uint64_t(j.tables.price[parent]); });
        whole = JointGroup::sum(whole);
        const auto path_of = [&](int c) { return c < p.paths ? c : c - p.paths; };
        const auto cycle_of = [&](int c) { return c < p.paths ? p.last_checkpoint[c] : 0; };
        // A shot without an end has no classes to compare.
        const int goes_on = ends ? starts : 0;
        const unsigned first = JointGroup::broadcast(id == 0 && goes_on ? atomicAdd(j.pool.started, unsigned(goes_on)) : 0U);
        for (int k = id; k < goes_on * words; k += JointGroup::width)
            j.pool.rows[std::size_t(first) * words + k] = row(taken[k / words])[k % words];
        for (int d = id; goes_on && d < p.detectors; d += JointGroup::width)
            j.pool.syndromes[entry * p.detectors + d] = j.input[shot * p.detectors + d];
        const std::size_t to = j.answers.call ? entry : shot;
        SectorResult &result = j.answers.results[to];
        std::uint8_t *const output = j.answers.output + to * p.observables;
        for (int o = id; j.answers.call && o < p.observables; o += JointGroup::width)
            output[o] = j.output[shot * p.observables + o];
        if (id == 0) {
            for (int i = 0; i < goes_on; ++i)
                j.pool.starts[first + i] = {kJointImpossible, unsigned(entry), 0U, path_of(taken[i]), cycle_of(taken[i])};
            j.pool.shots[entry] = {stands_whole ? std::int64_t(whole) : kJointImpossible, 0.0, first, goes_on, -1, 0};
            if (j.answers.call) {
                j.answers.call[entry] = call_shot + shot;
                result = answer;
            }
        }
        if (!proved && starts) {
            // The canonical lift of the first start, in a row whose end has been read.
            unsigned *const lift = parent_row(p, j.storage.best, slot);
            JointGroup::sync();
            clear_row<JointGroup>(lift, int(row_words(p.parents)));
            JointGroup::sync();
            each_bit<JointGroup>(row(taken[0]), words, [&](int a) { flip_parent(lift, p.proof_lift[a] >> 1); });
            JointGroup::sync();
            const double cost = flip_and_price(p, lift, output);
            if (id == 0) record(result, cost, path_of(taken[0]), cycle_of(taken[0]), true);
        }
        JointGroup::sync();
    }
}

template <class Real> __device__ const unsigned *start_row(const JointLaunch<Real> &j, std::size_t start) {
    return j.pool.rows + start * row_words(j.plan.sector[j.plan.proof_sector].original_columns);
}
// A start as a trajectory that has ended its visit of the logical sector with the start's groups as its certified row.
template <class Real> __global__ void place_starts(JointLaunch<Real> j, std::size_t first, std::size_t slots) {
    const auto &p = j.plan;
    const int s = p.proof_sector, id = JointGroup::rank();
    const auto &g = p.sector[s];
    const std::size_t started = *j.pool.started;
    for (std::size_t slot = blockIdx.x; slot < slots && first + slot < started; slot += gridDim.x) {
        const unsigned *const row = start_row(j, first + slot);
        std::uint8_t *const hard = j.segments.hard[s] + slot * g.columns;
        for (int a = id; a < g.columns; a += JointGroup::width) hard[a] = a < g.original_columns && bit_of(row, a);
        const std::uint8_t *const syndrome = j.pool.syndromes + std::size_t(j.pool.starts[first + slot].shot) * p.detectors;
        for (int t = 0; t < 2; ++t)
            prepare_local_target<JointGroup>(p, p.sector[t], syndrome, j.storage.local_target[t] + slot * p.sector[t].rows);
        if (id == 0) {
            j.segments.flags[slot] = SegmentState::Initialized | (SegmentState::Known0 | SegmentState::Satisfied0) << s;
            j.segments.cursor[slot] = 0;
        }
    }
}

// The order-0 solve of the pass in sector t where BP left its checks unsatisfied. The other sector's pass is the first.
template <class Real> __global__ void prepare_pass_repair(JointLaunch<Real> j, int t, std::size_t first, std::size_t slots) {
    const auto &p = j.plan;
    const auto &g = p.sector[t];
    const auto &io = j.solver[t];
    const std::size_t started = *j.pool.started;
    for (std::size_t slot = blockIdx.x; slot < slots && first + slot < started; slot += gridDim.x) {
        const JointStart &start = j.pool.starts[first + slot];
        const unsigned flags = j.segments.flags[slot];
        const bool behind = t != p.proof_sector || (start.passes == slot && (flags & SegmentState::Satisfied0 << (1 - t)));
        if (!behind || (flags & SegmentState::Satisfied0 << t)) continue;
        const Real *const read = slot * g.columns + (j.storage.history[t] ? j.storage.history[t]
                                                                          : static_cast<const Real *>(j.storage.posterior[t]));
        for (int c = int(threadIdx.x); c < g.columns; c += int(blockDim.x))
            io.llrs[slot * g.columns + c] = bp::sanitize_handoff_llr(read[c]);
        if (threadIdx.x) continue;
        io.active[slot] = 1;
        atomicAdd(&j.pool.shots[start.shot].repairs, 1);
    }
}

// The first slot of the start's shot in this round of slots: the shot's starts are side by side.
template <class Real> __device__ std::size_t first_slot(const JointLaunch<Real> &j, const JointStart &start, std::size_t first) {
    const std::size_t at = j.pool.shots[start.shot].first;
    return at > first ? at - first : 0;
}
// Starts of a shot that the first pass gives the same solution of the other sector have the same second pass: the first
// one's stands for all.
template <class Real> __global__ void share_passes(JointLaunch<Real> j, std::size_t first, std::size_t slots) {
    const auto &p = j.plan;
    const int other = 1 - p.proof_sector, id = JointGroup::rank();
    const auto &g = p.sector[other];
    const std::size_t started = *j.pool.started;
    const auto met = [&](std::size_t slot) -> const std::uint8_t * {
        const unsigned flags = SlotWord<unsigned>(j.segments.flags[slot]).load(kRelaxed);
        if (flags & SegmentState::Satisfied0 << other) return j.segments.hard[other] + slot * g.columns;
        return j.solver[other].active[slot] && j.solver[other].ok[slot] ? j.solver[other].output + slot * g.columns : nullptr;
    };
    for (std::size_t slot = blockIdx.x; slot < slots && first + slot < started; slot += gridDim.x) {
        JointStart &start = j.pool.starts[first + slot];
        const std::uint8_t *const mine = met(slot);
        std::size_t same = mine ? first_slot(j, start, first) : slot;
        for (; same < slot; ++same) {
            const std::uint8_t *const its = met(same);
            bool apart = !its;
            for (int a = id; !apart && a < g.original_columns; a += JointGroup::width) apart = (mine[a] ^ its[a]) & 1U;
            if (!JointGroup::any(apart)) break;
        }
        if (id == 0) {
            start.passes = unsigned(same);
            if (same != slot) SlotWord<unsigned>(j.segments.flags[slot]).fetch_or(SegmentState::Done, kRelaxed);
        }
        JointGroup::sync();
    }
}

// The groups of one sector that a solution sets: a row of bits, or a byte a group.
struct JointSolution {
    const unsigned *bits{};
    const std::uint8_t *bytes{};
    __device__ __forceinline__ bool operator[](int a) const { return bits ? bit_of(bits, a) : bytes[a] & 1U; }
};
// What a block of the join shares. A start with more groups or pairs than it has room for leads to no correction.
struct JointJoinBlock {
    static constexpr int kGroups = 1024, kPairs = 1024;
    static constexpr int kOwnPairs = (kPairs + JointGroup::width - 1) / JointGroup::width;  // of a lane
    enum State : std::uint8_t { Open, First, Taken, Out };
    int group[2][kGroups], groups[2], pairs;
    int member[2][kPairs], fault[kPairs];  // a pair's group in each sector, and the fault that sets both
    std::int64_t saved[kPairs];
    std::uint8_t state[kPairs];
};
template <class Real> struct JointJoin {
    const JointLaunch<Real> &j;
    JointJoinBlock &m;
    const int id = JointGroup::rank();

    __device__ void collect(int t, const JointSolution &solution) {
        constexpr int ahead = 8;
        const int columns = j.plan.sector[t].original_columns;
        if (id == 0) m.groups[t] = 0;
        JointGroup::sync();
        for (int first = id; first < columns; first += ahead * JointGroup::width) {
            bool set[ahead];
#pragma unroll
            for (int k = 0; k < ahead; ++k) {
                const int a = first + k * JointGroup::width;
                set[k] = solution[min(a, columns - 1)] && a < columns;
            }
#pragma unroll
            for (int k = 0; k < ahead; ++k) {
                if (!set[k]) continue;
                const int at = atomicAdd(&m.groups[t], 1);
                if (at < JointJoinBlock::kGroups) m.group[t][at] = first + k * JointGroup::width;
            }
        }
        JointGroup::sync();
    }
    // Pair a before pair b: what it saves, then the lower groups, then the lower fault.
    __device__ bool before(int a, int b) const {
        if (m.saved[a] != m.saved[b]) return m.saved[a] > m.saved[b];
        if (m.member[0][a] != m.member[0][b]) return m.member[0][a] < m.member[0][b];
        return m.member[1][a] != m.member[1][b] ? m.member[1][a] < m.member[1][b] : m.fault[a] < m.fault[b];
    }
    // The greedy pairing of the two collected solutions and its price. A pair that comes before every open pair with one
    // of its groups is one that the greedy walk takes, whatever it took before: a round takes all of these at once.
    __device__ std::int64_t pair(const JointSolution &second) {
        const auto &p = j.plan;
        const bool room = m.groups[0] <= JointJoinBlock::kGroups && m.groups[1] <= JointJoinBlock::kGroups;
        if (id == 0) m.pairs = 0;
        JointGroup::sync();  // the next collect() writes the counts anew
        if (!room) return kJointImpossible;
        std::int64_t price = 0;
        for (int t = 0; t < 2; ++t)
            for (int i = id; i < m.groups[t]; i += JointGroup::width) price += j.tables.single[t][m.group[t][i]].price;
        const auto &g = p.sector[0];
        for (int i = id; i < m.groups[0]; i += JointGroup::width) {
            const int a = m.group[0][i];
            for (int k = g.groups[a]; k < g.groups[a + 1]; ++k) {
                const int fault = g.parents[k], b = group_of(p.sector[1], fault);
                if (b < 0 || !second[b]) continue;
                const std::int64_t saved = j.tables.single[0][a].price + j.tables.single[1][b].price - j.tables.price[fault];
                if (saved <= 0) continue;
                const int at = atomicAdd(&m.pairs, 1);
                if (at >= JointJoinBlock::kPairs) continue;
                m.member[0][at] = a, m.member[1][at] = b, m.fault[at] = fault, m.saved[at] = saved;
                m.state[at] = JointJoinBlock::Open;
            }
        }
        JointGroup::sync();
        const int pairs = m.pairs;
        if (pairs > JointJoinBlock::kPairs) return kJointImpossible;
        const auto meet = [&](int a, int b) { return m.member[0][a] == m.member[0][b] || m.member[1][a] == m.member[1][b]; };
        for (bool open = pairs > 0; open;) {
            // What a lane finds of its own pairs, which it writes once every lane has read the states.
            bool first[JointJoinBlock::kOwnPairs] = {}, out[JointJoinBlock::kOwnPairs] = {};
            for (int a = id, k = 0; a < pairs; a += JointGroup::width, ++k) {
                first[k] = m.state[a] == JointJoinBlock::Open;
                for (int b = 0; b < pairs && first[k]; ++b)
                    first[k] = b == a || m.state[b] != JointJoinBlock::Open || !meet(a, b) || before(a, b);
            }
            JointGroup::sync();
            for (int a = id, k = 0; a < pairs; a += JointGroup::width, ++k)
                if (first[k]) m.state[a] = JointJoinBlock::First, price -= m.saved[a];
            JointGroup::sync();
            open = false;
            for (int a = id, k = 0; a < pairs; a += JointGroup::width, ++k) {
                if (m.state[a] != JointJoinBlock::Open) continue;
                for (int b = 0; b < pairs && !out[k]; ++b) out[k] = m.state[b] == JointJoinBlock::First && meet(a, b);
                open |= !out[k];
            }
            JointGroup::sync();
            for (int a = id, k = 0; a < pairs; a += JointGroup::width, ++k)
                if (first[k] || out[k]) m.state[a] = first[k] ? JointJoinBlock::Taken : JointJoinBlock::Out;
            open = JointGroup::any(open);
        }
        return JointGroup::broadcast(std::int64_t(JointGroup::sum(std::uint64_t(price))));
    }
    // The pairing's faults as a row of parents.
    __device__ void write(unsigned *row) const {
        clear_row<JointGroup>(row, int(row_words(j.plan.parents)));
        JointGroup::sync();
        for (int a = id; a < m.pairs; a += JointGroup::width)
            if (m.state[a] == JointJoinBlock::Taken) flip_parent(row, m.fault[a]);
        for (int t = 0; t < 2; ++t)
            for (int i = id; i < m.groups[t]; i += JointGroup::width) {
                bool paired = false;
                for (int a = 0; a < m.pairs && !paired; ++a)
                    paired = m.state[a] == JointJoinBlock::Taken && m.member[t][a] == m.group[t][i];
                if (!paired) flip_parent(row, j.tables.single[t][m.group[t][i]].fault);
            }
        JointGroup::sync();
    }
};
// The cheaper of the corrections that the first pass gives with the start and with the second pass, the first on a tie:
// its price goes into the start, its faults into the slot's row of `best`.
template <class Real> __global__ void join_starts(JointLaunch<Real> j, std::size_t first, std::size_t slots) {
    __shared__ JointJoinBlock block;
    const auto &p = j.plan;
    const int s = p.proof_sector, other = 1 - s;
    const std::size_t started = *j.pool.started;
    JointJoin<Real> join{j, block};
    for (std::size_t slot = blockIdx.x; slot < slots && first + slot < started; slot += gridDim.x) {
        JointStart &start = j.pool.starts[first + slot];
        const std::size_t from = start.passes, columns = p.sector[s].columns;
        const unsigned flags = j.segments.flags[from];
        if (!(flags & SegmentState::Satisfied0 << other)) continue;
        unsigned *const row = parent_row(p, j.storage.best, slot);
        JointSolution solution[2];
        solution[other].bytes = j.segments.hard[other] + from * p.sector[other].columns;
        solution[s].bits = start_row(j, first + slot);
        join.collect(other, solution[other]);
        join.collect(s, solution[s]);
        std::int64_t price = min(join.pair(solution[1]), kJointImpossible);
        if (price < kJointImpossible) join.write(row);
        const bool certified = flags & SegmentState::Satisfied0 << s;
        if (certified || (j.solver[s].active[from] && j.solver[s].ok[from])) {
            solution[s] = {nullptr, (certified ? j.segments.hard[s] : j.solver[s].output) + from * columns};
            join.collect(s, solution[s]);
            const std::int64_t second = join.pair(solution[1]);
            if (second < price) {
                price = second;
                join.write(row);
            }
        }
        if (JointGroup::rank() == 0) start.price = price;
    }
}

// Of the equal corrections of a shot the first one goes on.
template <class Real> __global__ void share_loops(JointLaunch<Real> j, std::size_t first, std::size_t slots) {
    const auto &p = j.plan;
    const int id = JointGroup::rank(), words = int(row_words(p.parents));
    const std::size_t started = *j.pool.started;
    for (std::size_t slot = blockIdx.x; slot < slots && first + slot < started; slot += gridDim.x) {
        JointStart &start = j.pool.starts[first + slot];
        const std::int64_t price = start.price;
        if (price >= kJointImpossible) continue;
        std::size_t same = first_slot(j, start, first);
        for (; same < slot; ++same) {
            // An earlier one that ends here is equal to one before it.
            bool apart = id == 0 && SlotWord<std::int64_t>(j.pool.starts[first + same].price).load(kRelaxed) != price;
            if (JointGroup::any(apart)) continue;
            const unsigned *const mine = parent_row(p, j.storage.best, slot), *const its = parent_row(p, j.storage.best, same);
            for (int w = id; w < words; w += JointGroup::width) apart |= mine[w] != its[w];
            if (!JointGroup::any(apart)) break;
        }
        if (id == 0 && same != slot) SlotWord<std::int64_t>(start.price).store(kJointImpossible, kRelaxed);
        JointGroup::sync();
    }
}

#include "kernels/sector_joint_loops.inc"

template <class Real, class Mask>
__global__ __launch_bounds__(kJointThreads) void loop_starts(JointLaunch<Real> j, std::size_t first, std::size_t slots) {
    __shared__ JointLoopBlock block;
    __shared__ int was[kLoopFaults], number;
    const auto &p = j.plan;
    const int id = int(threadIdx.x);
    const std::size_t started = *j.pool.started;
    const JointLoopReader read{j.tables};
    for (;;) {
        const std::size_t slot = JointGroup::broadcast(id == 0 ? atomicAdd(j.pool.searched, 1U) : 0U);
        if (slot >= slots || first + slot >= started) break;
        JointStart &start = j.pool.starts[first + slot];
        if (start.price >= kJointImpossible) continue;
        unsigned *const row = parent_row(p, j.storage.best, slot);
        JointGroup::sync();
        if (id == 0) number = 0;
        if (id < kLoopFaults) was[id] = 0;  // the compiler reads one beyond the last
        JointGroup::sync();
        each_bit<JointGroup>(row, int(row_words(p.parents)), [&](int fault) {
            const int at = atomicAdd(&number, 1);
            if (at < kLoopFaults) was[at] = fault;
        });
        JointGroup::sync();
        const int faults = number;
        if (!faults || faults > kLoopFaults) continue;
        for (int k = id; k < kLoopFaults * kLoopWords; k += kJointThreads) block.near[k / kLoopWords][k % kLoopWords] = 0;
        if (id < faults) {
            int place = 0;  // ascending
            for (int k = 0; k < faults; ++k) place += was[k] < was[id];
            block.fault[place] = was[id];
        }
        if (id < kLoopWords)
            block.live[id] = block.fresh[id] = faults >= 32 * (id + 1) ? ~0U
                                               : faults <= 32 * id     ? 0U : (1U << (faults & 31)) - 1U;
        JointGroup::sync();
        if (id == 0) {
            block.slots = faults;
            block.saved = 0;
            block.found = block.looked = 0;
            // The cheapest of the faults that flip the same, unless it stands there already.
            for (int k = 0; j.tables.twins && k < faults; ++k) {
                const int fault = block.fault[k], twin = read.find(j.tables.loops.key[fault]);
                bool swap = twin >= 0 && twin != fault && read.closed({fault, twin});
                for (int i = 0; swap && i < faults; ++i) swap = block.fault[i] != twin;
                if (swap) block.saved += j.tables.price[fault] - j.tables.price[twin], block.fault[k] = twin;
            }
        }
        JointGroup::sync();
        if (id < faults) {
            block.key[id] = j.tables.loops.key[block.fault[id]];
            block.price[id] = j.tables.price[block.fault[id]];
        }
        JointLoopSearch<Mask>{read, block}.run();
        if (id < faults) {
            flip_parent(row, was[id]);
            if (block.fault[id] >= 0) flip_parent(row, block.fault[id]);
        }
        if (id == 0) start.price -= block.saved;
        JointGroup::sync();
    }
}

// The first of a shot's cheapest starts, where it is cheaper than the answer that stands, takes that answer's place after
// the last starts. A correction that the loops left alone for its length wins only where all others are dearer still, and
// there a price says little: the shot keeps its answer.
template <class Real>
__global__ void choose_answers(JointLaunch<Real> j, std::size_t first, std::size_t slots, bool last) {
    const auto &p = j.plan;
    const int id = int(threadIdx.x), words = int(row_words(p.parents));
    const std::size_t pooled = j.pooled ? j.pooled : *j.work.opened;
    for (std::size_t entry = blockIdx.x; entry < pooled; entry += gridDim.x) {
        JointShot &shot = j.pool.shots[entry];
        std::uint8_t *const flips = j.pool.flips + entry * p.observables;
        const std::size_t to = j.answers.call ? entry : j.work.shots[entry];
        std::uint8_t *const output = j.answers.output + to * p.observables;
        std::int64_t least = shot.price;
        std::size_t best = 0;
        bool found = false;
        for (std::size_t at = shot.first; at < std::size_t(shot.first) + shot.count; ++at) {
            if (at < first || at >= first + slots) continue;
            const std::int64_t price = j.pool.starts[at].price;
            if (price < kJointImpossible && price < least) least = price, best = at, found = true;
        }
        JointGroup::sync();
        if (found) {
            const unsigned *const row = parent_row(p, j.storage.best, best - first);
            std::uint64_t faults = 0;
            for (int w = id; w < words; w += JointGroup::width) faults += __popc(row[w]);
            faults = JointGroup::sum(faults);
            const double cost = flip_and_price(p, row, flips);
            if (id == 0) {
                shot.price = least;
                shot.cost = cost;
                shot.start = faults > std::uint64_t(sector_detail::kMostLoopFaults) ? -1 : int(best);
            }
            JointGroup::sync();
        }
        if (!last) continue;
        const int taken = shot.start;
        for (int o = id; taken >= 0 && o < p.observables; o += JointGroup::width) output[o] = flips[o];
        if (id == 0) {
            SectorResult &result = j.answers.results[to];
            if (taken >= 0) record(result, shot.cost, j.pool.starts[taken].path, j.pool.starts[taken].cycle, false);
            result.repairs += shot.repairs;
            if (!entry && j.answers.error) *j.answers.error = (j.answers.call ? 0 : *j.answers.error) | *j.error;
        }
        JointGroup::sync();
    }
}
} // namespace

template <class Real> void JointLaunch<Real>::open(bool proofs, unsigned threads, cudaStream_t stream) const {
    if (threads == 32) open_shots<Real, 32><<<unsigned(shots), 32, 0, stream>>>(*this, proofs);
    else open_shots<Real, 128><<<unsigned(shots), 128, 0, stream>>>(*this, proofs);
}
template <class Real>
void JointLaunch<Real>::take_starts(std::size_t at, std::size_t call_shot, unsigned blocks, cudaStream_t stream) const {
    take_shot_starts<Real><<<blocks, kJointThreads, 0, stream>>>(*this, at, call_shot);
}
template <class Real>
void JointLaunch<Real>::place(std::size_t first, std::size_t slots, unsigned blocks, cudaStream_t stream) const {
    place_starts<Real><<<blocks, kJointThreads, 0, stream>>>(*this, first, slots);
}
template <class Real>
void JointLaunch<Real>::prepare_pass(int sector, std::size_t first, std::size_t slots, unsigned blocks,
                                     cudaStream_t stream) const {
    prepare_pass_repair<Real><<<blocks, kJointThreads, 0, stream>>>(*this, sector, first, slots);
}
template <class Real>
void JointLaunch<Real>::share(std::size_t first, std::size_t slots, unsigned blocks, cudaStream_t stream) const {
    share_passes<Real><<<blocks, kJointThreads, 0, stream>>>(*this, first, slots);
}
template <class Real>
void JointLaunch<Real>::join(std::size_t first, std::size_t slots, unsigned blocks, cudaStream_t stream) const {
    join_starts<Real><<<blocks, kJointThreads, 0, stream>>>(*this, first, slots);
    share_loops<Real><<<blocks, kJointThreads, 0, stream>>>(*this, first, slots);
}
template <class Real>
void JointLaunch<Real>::loops(std::size_t first, std::size_t slots, unsigned blocks, cudaStream_t stream) const {
    if (tables.loops.most_checks <= 16) loop_starts<Real, unsigned><<<blocks, kJointThreads, 0, stream>>>(*this, first, slots);
    else loop_starts<Real, unsigned long long><<<blocks, kJointThreads, 0, stream>>>(*this, first, slots);
}
template <class Real>
void JointLaunch<Real>::choose(std::size_t first, std::size_t slots, bool last, unsigned blocks, cudaStream_t stream) const {
    choose_answers<Real><<<blocks, kJointThreads, 0, stream>>>(*this, first, slots, last);
}
template struct JointLaunch<float>;
template struct JointLaunch<double>;
} // namespace ldpc::gpu
