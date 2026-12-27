// kernels/sector_joint_loops.inc
//
// The search of the joint repair's loops on the device: a block a correction. shared/sector_joint_loops.hpp has the rule
// and simd/sector_joint_search.inc the processor's search, which takes the same loops.
//
// How a block works. A pass goes through the sets of faults that may leave: a warp takes 32 pairs of near faults at a
// time from a common counter, spreads their third faults over its lanes, a lane a set, and spreads the entering faults
// that are left to try over them again (spread), so that lanes with much and with little to do share the work. Loops that
// save go into one list a block. After the best one is taken only the sets that hold a new fault are searched, and the
// other loops of the list stay.
//
// Included by sector_joint.cu, inside its anonymous namespace.

constexpr int kLoopFaults = sector_detail::kMostLoopFaults, kLoopWords = kLoopFaults / 32, kNoFault = INT_MAX;
constexpr int kListedLoops = 256;  // a full list costs a second search, no loop

// A loop by its faults, both lists ascending; one entering fault alone leaves the second -1, two leaving ones the third
// kNoFault. No tie is between two leaving faults and the same two with a third: the third alone would flip nothing.
struct JointLoopFound {
    std::int64_t saving;
    int enter[2], leave[3], zero;  // `zero` fills the last word: a copy reads it
};
// An entering fault to try: its place in the checks' lists of faults (kAlone: one fault that flips all that the set does),
// and the slots of the set that leaves, a byte each.
struct JointLoopTry {
    static constexpr unsigned kAlone = ~0U, kNone = 255;
    unsigned at, set;
};
// What a block shares. A slot is a place of the correction; the slot of a fault that left without another in its place
// stays empty.
struct JointLoopBlock {
    static constexpr int kWarps = kJointThreads / 32;
    std::uint64_t key[kLoopFaults];
    std::int64_t price[kLoopFaults], saved;
    int fault[kLoopFaults], slots;
    unsigned near[kLoopFaults][kLoopWords];  // which slots hold a fault near this one's
    unsigned live[kLoopWords];               // the slots in use
    unsigned added[kLoopWords];              // those that the last loop filled (all before the first)
    unsigned fresh[kLoopWords];              // those whose sets a pass searches
    JointLoopFound list[kListedLoops], best[kWarps];
    unsigned sets[kWarps][64];
    JointLoopTry tries[kWarps][64];
    int found, pairs, looked, gone[3];
    bool more;
};

__device__ __forceinline__ bool loop_before(const JointLoopFound &a, const JointLoopFound &b) {
    if (a.saving != b.saving) return a.saving > b.saving;
#pragma unroll
    for (int k = 0; k < 2; ++k)
        if (a.enter[k] != b.enter[k]) return a.enter[k] < b.enter[k];
#pragma unroll
    for (int k = 0; k < 3; ++k)
        if (a.leave[k] != b.leave[k]) return a.leave[k] < b.leave[k];
    return false;
}
__device__ __forceinline__ bool has_slot(const unsigned (&slots)[kLoopWords], int slot) {
    return slots[slot >> 5] >> (slot & 31) & 1U;
}

// The tables with the few lookups that the search needs.
struct JointLoopReader {
    JointTables t;
    // Whether some fault sets both checks.
    __device__ __forceinline__ bool beside(int x, int y) const {
        const auto &check = t.loops.check[x];
        const int word = (y >> 6) - check.first, words = int(t.loops.check[x + 1].beside - check.beside);
        return x == y || (word >= 0 && word < words && (t.loops.beside[check.beside + word] >> (y & 63) & 1U));
    }
    // The faults of check x that also set y, a check beside it, as bits in the order of x's list.
    __device__ __forceinline__ const unsigned *shared(int x, int y) const {
        const auto &check = t.loops.check[x];
        const std::size_t word = check.beside + ((y >> 6) - check.first);
        const int rank = int(t.loops.before[word]) + __popcll(t.loops.beside[word] & ((1ULL << (y & 63)) - 1ULL));
        return reinterpret_cast<const unsigned *>(t.loops.row + check.row + std::size_t(rank) * check.row_words);
    }
    // The cheapest fault that flips `key`, or -1.
    __device__ __forceinline__ int find(std::uint64_t key) const {
        const std::uint64_t word = t.loops.filter[key >> t.loops.filter_shift];
        if (!(word >> (key & 63) & word >> (key >> 6 & 63) & 1U)) return -1;
        for (std::size_t at = key >> t.loops.slot_shift;; at = (at + 1) & t.loops.slot_mask) {
            const int f = t.loops.slot[at];
            if (f < 0 || t.loops.key[f] == key) return f;
        }
    }
    __device__ bool near(int a, int b) const {
        for (int i = t.loops.fault_ptr[a]; i < t.loops.fault_ptr[a + 1]; ++i)
            for (int k = t.loops.fault_ptr[b]; k < t.loops.fault_ptr[b + 1]; ++k)
                if (beside(t.loops.fault_check[i], t.loops.fault_check[k])) return true;
        return false;
    }
    // Calls take(check) for each check that an odd number of `faults` sets (-1: no fault), ascending, until it returns
    // false. Whether it never did.
    template <int N, class Take> __device__ __forceinline__ bool each_open(const int (&faults)[N], Take &&take) const {
        int at[N], end[N], next[N];
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const int f = faults[k];
            at[k] = f < 0 ? 0 : t.loops.fault_ptr[f];
            end[k] = f < 0 ? 0 : t.loops.fault_ptr[f + 1];
            next[k] = at[k] < end[k] ? t.loops.fault_check[at[k]] : INT_MAX;
        }
        for (;;) {
            int check = next[0];
#pragma unroll
            for (int k = 1; k < N; ++k) check = min(check, next[k]);
            if (check == INT_MAX) return true;
            int odd = 0;
#pragma unroll
            for (int k = 0; k < N; ++k)
                if (next[k] == check) {
                    odd ^= 1;
                    ++at[k];
                    next[k] = at[k] < end[k] ? t.loops.fault_check[at[k]] : INT_MAX;
                }
            if (odd && !take(check)) return false;
        }
    }
    // Whether `faults` leave no check open. Two keys may be equal by chance, so a fault found by its key counts only then.
    template <int N> __device__ __forceinline__ bool closed(const int (&faults)[N]) const {
        return each_open(faults, [](int) { return false; });
    }
};

// The place of set bit number n of v.
__device__ __forceinline__ int nth_bit(unsigned v, int n) {
    int at = 0;
#pragma unroll
    for (int half = 16; half; half >>= 1) {
        const int low = __popc(v & ((1U << half) - 1U));
        if (n >= low) n -= low, v >>= half, at += half;
    }
    return at;
}
// Deals up to 32 set bits of the lanes' words out to the lanes: lane t gets number t, counted in the order of the lanes,
// as its owner and its place there (owner -1: there are fewer). Bits dealt out leave `bits`. Returns their number.
__device__ __forceinline__ int spread(unsigned &bits, int lane, int &owner, int &place) {
    const int own = __popc(bits);
    int upto = own;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int below = __shfl_up_sync(warp_mask, upto, offset);
        if (lane >= offset) upto += below;
    }
    const int total = __shfl_sync(warp_mask, upto, 31), first = upto - own;
    // The first lane whose sum is above t, by halving.
    int from = 0;
#pragma unroll
    for (int step = 16; step; step >>= 1)
        if (__shfl_sync(warp_mask, upto, from + step - 1) <= lane) from += step;
    owner = lane < total ? from : -1;
    from &= 31;
    const unsigned word = __shfl_sync(warp_mask, bits, from);
    const int start = __shfl_sync(warp_mask, first, from);
    place = owner >= 0 ? nth_bit(word, lane - start) : -1;
    for (int k = min(max(32 - first, 0), own); k > 0; --k) bits &= bits - 1;
    return min(total, 32);
}

// One thread's part of the search. `Mask` has a bit for each check that a set leaves open: two entering faults set at
// most twice the checks of one, so a set with more is no loop.
template <class Mask> struct JointLoopSearch {
    static constexpr int kOpen = 8 * int(sizeof(Mask));
    const JointLoopReader &read;
    JointLoopBlock &m;
    const int id = int(threadIdx.x), lane = id & 31, warp = id >> 5;
    unsigned *const sets = m.sets[warp];
    JointLoopTry *const tries = m.tries[warp];
    int waiting = 0;            // of `tries`
    JointLoopFound spare{};     // the best of this lane's loops that found the list full

    __device__ static __forceinline__ int count(Mask v) { return sizeof(Mask) == 8 ? __popcll(v) : __popc(unsigned(v)); }
    __device__ static __forceinline__ int first(Mask v) { return (sizeof(Mask) == 8 ? __ffsll(v) : __ffs(int(v))) - 1; }

    __device__ bool inside(int f) const {
        if (f < 0) return false;
        for (int s = 0; s < m.slots; ++s)
            if (m.fault[s] == f) return true;
        return false;
    }
    // Tries the first `number` waiting faults, a lane each: the other entering fault is the one that sets what is then
    // still open.
    __device__ void look(int number) {
        const JointLoopTry mine = lane < number ? tries[lane] : JointLoopTry{0, 0};
        if (lane >= number) return;
        const int slot[3] = {int(mine.set & 255U), int(mine.set >> 8 & 255U), int(mine.set >> 16 & 255U)};
        const bool three = slot[2] != int(JointLoopTry::kNone);
        std::uint64_t key = m.key[slot[0]] ^ m.key[slot[1]];
        if (three) key ^= m.key[slot[2]];
        int f = -1;
        if (mine.at != JointLoopTry::kAlone) {
            f = read.t.loops.check_fault[mine.at];
            key ^= read.t.loops.key[f];
        }
        const int g = read.find(key);
        if (g < 0 || (f >= 0 && read.t.twins && read.find(read.t.loops.key[f]) != f)) return;
        JointLoopFound x{m.price[slot[0]] + m.price[slot[1]] + (three ? m.price[slot[2]] : 0) - read.t.price[g] -
                             (f >= 0 ? read.t.price[f] : 0),
                         {f < 0 ? g : min(f, g), f < 0 ? -1 : max(f, g)},
                         {m.fault[slot[0]], m.fault[slot[1]], three ? m.fault[slot[2]] : kNoFault}};
        if (x.saving <= 0) return;
#pragma unroll
        for (int k = 0; k < 3; ++k)
            if (x.leave[k] == f || x.leave[k] == g) return;
        if (!read.closed({f, g, x.leave[0], x.leave[1], three ? x.leave[2] : -1})) return;
        const auto order = [&](int a, int b) {
            const int low = min(x.leave[a], x.leave[b]), high = max(x.leave[a], x.leave[b]);
            x.leave[a] = low, x.leave[b] = high;
        };
        order(0, 1), order(1, 2), order(0, 1);
        const int at = atomicAdd(&m.found, 1);
        if (at < kListedLoops) m.list[at] = x;
        else if (loop_before(x, spare) && !inside(x.enter[0]) && !inside(x.enter[1])) spare = x;
    }
    // Adds `more` faults to the waiting ones and tries 32 of them where there are as many.
    __device__ __forceinline__ void add_tries(int more) {
        __syncwarp();
        waiting += more;
        if (waiting < 32) return;
        look(32);
        waiting -= 32;
        __syncwarp();
        if (lane < waiting) tries[lane] = tries[32 + lane];
        __syncwarp();
    }
    // The checks that this lane's set leaves open and what they say of the entering faults: up to three lists, each of the
    // faults of the check open[from[l]] that also set every check of need[l] and none of skip[l].
    struct Lists {
        int number = 0, from[3] = {};
        Mask need[3] = {}, skip[3] = {};
    };
    __device__ bool open_checks(unsigned set, int (&open)[kOpen], Lists &lists) const {
        const auto &t = read.t.loops;
        const auto fault = [&](unsigned slot) { return slot == JointLoopTry::kNone ? -1 : m.fault[slot]; };
        int many = 0;
        read.each_open({fault(set & 255U), fault(set >> 8 & 255U), fault(set >> 16 & 255U)}, [&](int check) {
            if (many < kOpen) open[many] = check;
            ++many;
            return true;
        });
        if (!many || many > 2 * t.most_checks || many > kOpen) return false;
        const Mask all = many == kOpen ? ~Mask(0) : (Mask(1) << many) - 1;
        // The open checks that no fault sets together with open[k].
        const auto apart = [&](int k) {
            Mask far = 0;
            for (int i = 0; i < many; ++i) far |= Mask(!read.beside(open[k], open[i])) << i;
            return far;
        };
        Mask far = 0;
        int x = 0;
        while (x < many && !(far = apart(x))) ++x;
        if (far) {
            // One entering fault sets open[x], the other one open[y] and all that goes apart from x.
            const int y = first(far);
            const Mask other = apart(y), both = all & ~far & ~other;
            if (far & other) return false;
            const int at_x = count(other), at_y = count(far);
            const auto faults = [&](int k) { return t.check_ptr[open[k] + 1] - t.check_ptr[open[k]]; };
            if (at_x > 1 || at_y > 1 || !both) {
                const bool take_x = at_x > at_y || (at_x == at_y && faults(x) < faults(y));
                lists.number = 1;
                lists.from[0] = take_x ? x : y;
                lists.need[0] = (take_x ? other : far) & ~(Mask(1) << lists.from[0]);
            } else {
                // A third check goes with either.
                lists.number = 2;
                lists.from[0] = x, lists.from[1] = y;
                lists.need[0] = lists.need[1] = both & (~both + 1);
            }
        } else if (many >= 3) {
            // Of any three open checks one entering fault sets two.
            lists.number = 3;
            lists.from[2] = 1;
            lists.need[0] = 2, lists.need[1] = lists.need[2] = 4;
            lists.skip[1] = 2, lists.skip[2] = 1;
        } else {
            lists.number = 1;
        }
        return true;
    }
    // Tries every loop of the first `number` sets, a lane each.
    __device__ void leave(unsigned set) {
        const auto &t = read.t.loops;
        int open[kOpen];
        Lists lists;
        const bool good = set != ~0U && open_checks(set, open, lists);
        int owner, place;
        // One fault may set them all.
        unsigned alone = good;
        const int singles = spread(alone, lane, owner, place);
        const unsigned theirs = __shfl_sync(warp_mask, set, owner & 31);
        if (owner >= 0) tries[waiting + lane] = {JointLoopTry::kAlone, theirs};
        add_tries(singles);
        for (int l = 0; __any_sync(warp_mask, l < lists.number); ++l) {
            const bool on = l < lists.number;
            const int check = on ? open[lists.from[l]] : 0, begin = t.check_ptr[check];
            const int size = on ? t.check_ptr[check + 1] - begin : 0;
            for (int base = 0; __any_sync(warp_mask, base < size); base += 32) {
                unsigned bits = 0;
                if (base < size) {
                    bits = size - base >= 32 ? ~0U : (1U << (size - base)) - 1U;
                    const auto with = [&](Mask one) { return read.shared(check, open[first(one)])[base >> 5]; };
                    for (Mask rest = lists.need[l]; rest && bits; rest &= rest - 1) bits &= with(rest);
                    for (Mask rest = lists.skip[l]; rest && bits; rest &= rest - 1) bits &= ~with(rest);
                }
                while (__any_sync(warp_mask, bits != 0)) {
                    const int dealt = spread(bits, lane, owner, place);
                    const unsigned from = __shfl_sync(warp_mask, unsigned(begin + base), owner & 31);
                    const unsigned whose = __shfl_sync(warp_mask, set, owner & 31);
                    if (owner >= 0) tries[waiting + lane] = {from + unsigned(place), whose};
                    add_tries(dealt);
                }
            }
        }
    }
    // The third slots of the sets that begin with the near slots i and j, each set of three from one pair only: from the
    // one in the middle, and where all are near each other from the lowest. The last word stands for the set of two.
    __device__ __forceinline__ void thirds(int i, int j, unsigned (&mask)[kLoopWords + 1], int &looked) const {
        const bool fresh = has_slot(m.fresh, i) || has_slot(m.fresh, j), added = has_slot(m.added, i) || has_slot(m.added, j);
#pragma unroll
        for (int w = 0; w < kLoopWords; ++w) {
            unsigned bits = m.near[i][w];
            if (j < i) bits &= ~m.near[j][w];
            if (w < j >> 5) bits = 0;
            else if (w == j >> 5) bits &= ~1U << (j & 31);
            looked += __popc(added ? bits : bits & m.added[w]);
            mask[w] = fresh ? bits : bits & m.fresh[w];
        }
        mask[kLoopWords] = i < j && fresh;
    }
    // Lists the loops of every set that holds a fresh slot. Returns this lane's share of the sets of three with an added one.
    __device__ int search() {
        const int slots = m.slots;
        unsigned mask[kLoopWords + 1] = {};
        int i = 0, j = 0, word = kLoopWords + 1, have = 0, looked = 0;
        spare = {};
        waiting = 0;
        for (bool pairs = true;;) {
            while (have < 32) {
                while (word <= kLoopWords && !__any_sync(warp_mask, mask[word] != 0)) ++word;
                if (word > kLoopWords) {
                    if (!pairs) break;
                    const int first = __shfl_sync(warp_mask, lane ? 0 : atomicAdd(&m.pairs, 32), 0) + lane;
                    pairs = __any_sync(warp_mask, first < slots * slots);
                    i = first / slots, j = first % slots, word = 0;
#pragma unroll
                    for (int w = 0; w <= kLoopWords; ++w) mask[w] = 0;
                    if (first < slots * slots && has_slot(m.near[i], j)) thirds(i, j, mask, looked);
                    continue;
                }
                int owner, place;
                const int dealt = spread(mask[word], lane, owner, place);
                const unsigned pair = __shfl_sync(warp_mask, unsigned(i | j << 8), owner & 31);
                const unsigned third = word == kLoopWords ? JointLoopTry::kNone : unsigned(word * 32 + place);
                if (owner >= 0) sets[have + lane] = pair | third << 16;
                __syncwarp();
                have += dealt;
            }
            if (!have) break;
            const int now = min(have, 32);
            const unsigned set = lane < now ? sets[lane] : ~0U;
            have -= now;
            __syncwarp();
            if (lane < have) sets[lane] = sets[32 + lane];
            __syncwarp();
            leave(set);
        }
        look(waiting);
        return looked;
    }
    // The first loop, in the order of the rule, whose entering faults are free: thread 0 returns it.
    __device__ JointLoopFound best_loop() {
        JointLoopFound best = spare;
        for (int k = id; k < min(m.found, kListedLoops); k += kJointThreads) {
            const JointLoopFound x = m.list[k];
            if (loop_before(x, best) && !inside(x.enter[0]) && !inside(x.enter[1])) best = x;
        }
        for (int offset = 16; offset; offset >>= 1) {
            JointLoopFound x{};
            x.saving = __shfl_xor_sync(warp_mask, best.saving, offset);
#pragma unroll
            for (int k = 0; k < 2; ++k) x.enter[k] = __shfl_xor_sync(warp_mask, best.enter[k], offset);
#pragma unroll
            for (int k = 0; k < 3; ++k) x.leave[k] = __shfl_xor_sync(warp_mask, best.leave[k], offset);
            if (loop_before(x, best)) best = x;
        }
        if (lane == 0) m.best[warp] = best;
        __syncthreads();
        if (id == 0)
            for (int w = 1; w < JointLoopBlock::kWarps; ++w)
                if (loop_before(m.best[w], best)) best = m.best[w];
        return best;
    }
    // Thread 0 puts a loop's entering faults in the slots of its leaving ones.
    __device__ void exchange(const JointLoopFound &loop) {
        m.saved += loop.saving;
        int put = 0;
        for (int w = 0; w < kLoopWords; ++w) m.fresh[w] = 0;
        for (int s = 0; s < m.slots; ++s) {
            const int f = m.fault[s];
            if (f < 0 || (f != loop.leave[0] && f != loop.leave[1] && f != loop.leave[2])) continue;
            const int in = put < 2 ? loop.enter[put] : -1;
            ++put;
            m.fault[s] = in;
            if (in < 0) {
                m.live[s >> 5] &= ~(1U << (s & 31));
                continue;
            }
            m.key[s] = read.t.loops.key[in];
            m.price[s] = read.t.price[in];
            m.fresh[s >> 5] |= 1U << (s & 31);
        }
        for (int k = 0; k < 3; ++k) m.gone[k] = loop.leave[k];
    }
    // Which slots are near: every pair with a fresh one anew.
    __device__ void mark_near() {
        const int slots = m.slots;
        for (int k = id; k < slots * kLoopWords; k += kJointThreads) {
            const int s = k / kLoopWords, w = k % kLoopWords;
            m.near[s][w] = has_slot(m.live, s) && !has_slot(m.fresh, s) ? m.near[s][w] & m.live[w] & ~m.fresh[w] : 0U;
        }
        __syncthreads();
        for (int row = 0, at = id; row < slots - 1; at += kJointThreads) {
            while (row < slots - 1 && at >= slots - 1 - row) at -= slots - 1 - row, ++row;
            if (row >= slots - 1) break;
            const int a = row, b = row + 1 + at;
            if (!has_slot(m.live, a) || !has_slot(m.live, b) || !(has_slot(m.fresh, a) || has_slot(m.fresh, b))) continue;
            if (!read.near(m.fault[a], m.fault[b])) continue;
            atomicOr(&m.near[a][b >> 5], 1U << (b & 31));
            atomicOr(&m.near[b][a >> 5], 1U << (a & 31));
        }
        __syncthreads();
    }
    // Takes the loops out of the correction in m.fault.
    __device__ void run() {
        for (bool again = false;;) {
            mark_near();
            for (int w = id; w < kLoopWords; w += kJointThreads) {
                m.added[w] = m.fresh[w];
                if (again) m.fresh[w] = m.live[w];
            }
            if (id == 0) m.pairs = 0;
            __syncthreads();
            const int looked = search();
            if (looked) atomicAdd(&m.looked, looked);
            __syncthreads();
            const JointLoopFound best = best_loop();
            again = m.found > kListedLoops;
            __syncthreads();
            if (id == 0) {
                m.more = best.saving > 0 && m.looked <= sector_detail::kMostLoopSets;
                if (m.more) exchange(best);
            }
            __syncthreads();
            if (!m.more) return;
            // The loops that lose a leaving fault are over.
            for (int k = id; k < min(m.found, kListedLoops); k += kJointThreads)
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        if (m.list[k].leave[a] == m.gone[b] && m.gone[b] != kNoFault) m.list[k].saving = 0;
            __syncthreads();
            if (id == 0) {
                int kept = 0;
                for (int k = 0; !again && k < m.found; ++k)
                    if (m.list[k].saving > 0) m.list[kept++] = m.list[k];
                m.found = kept;
            }
            __syncthreads();
        }
    }
};
