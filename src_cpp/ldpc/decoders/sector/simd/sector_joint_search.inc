// simd/sector_joint_search.inc
//
// The search of the loops that make a correction cheaper (shared/sector_joint_loops.hpp has the rule): one text in
// plain loops over rows of 64-bit words. The baseline unit (on Arm it has NEON) and the AVX2 unit include it, each in
// its own anonymous namespace inside ldpc::sector_simd; it calls nothing outside the unit.
//
// How the search stays short. The faults that leave open some checks. If two of these lie in no common fault, one
// entering fault must set the first and the other the second, and every other open check must lie beside one of them:
// this alone, a test on bit sets of the correction's checks, drops most sets before their open checks are formed.
// Then the entering fault on the more constrained side is read off bit rows, a row for each pair of checks that some
// fault sets together, and the other one is looked up by what is still open. No set is looked at twice in a shot: after
// a loop is taken, and in the shot's next correction, only the sets that no search has seen are tried, and the loops
// found stay in the list.

// A set of faults by their slots.
struct JointSlots : ::ldpc::sector_detail::JointSlotBits {
    LDPC_ALWAYS_INLINE JointSlots() noexcept : JointSlotBits{0U, 0U} {}
    LDPC_ALWAYS_INLINE JointSlots(JointSlotBits bits) noexcept : JointSlotBits(bits) {}
    LDPC_ALWAYS_INLINE JointSlots(std::uint64_t first, std::uint64_t second) noexcept : JointSlotBits{first, second} {}
    LDPC_ALWAYS_INLINE bool has(int slot) const noexcept { return (slot < 64 ? low : high) >> (slot & 63) & 1U; }
    LDPC_ALWAYS_INLINE void set(int slot) noexcept { (slot < 64 ? low : high) |= std::uint64_t{1} << (slot & 63); }
    LDPC_ALWAYS_INLINE void drop(int slot) noexcept { (slot < 64 ? low : high) &= ~(std::uint64_t{1} << (slot & 63)); }
    LDPC_ALWAYS_INLINE bool empty() const noexcept { return (low | high) == 0U; }
    LDPC_ALWAYS_INLINE int size() const noexcept { return std::popcount(low) + std::popcount(high); }
    LDPC_ALWAYS_INLINE int pop() noexcept {
        std::uint64_t& word = low ? low : high;
        const int slot = std::countr_zero(word) + (low ? 0 : 64);
        word &= word - 1U;
        return slot;
    }
    LDPC_ALWAYS_INLINE static JointSlots above(int slot) noexcept {
        return slot < 63 ? JointSlots{~std::uint64_t{0} << (slot + 1), ~std::uint64_t{0}}
                         : JointSlots{0U, slot < 127 ? ~std::uint64_t{0} << (slot - 63) : 0U};
    }
    friend LDPC_ALWAYS_INLINE JointSlots operator&(JointSlots a, JointSlots b) noexcept { return {a.low & b.low, a.high & b.high}; }
    friend LDPC_ALWAYS_INLINE JointSlots operator|(JointSlots a, JointSlots b) noexcept { return {a.low | b.low, a.high | b.high}; }
    friend LDPC_ALWAYS_INLINE JointSlots operator~(JointSlots a) noexcept { return {~a.low, ~a.high}; }
};

class JointLoopSearch {
    using Slots = JointSlots;
    using Loop = ::ldpc::sector_detail::JointLoop;
    using Word = std::uint64_t;
    static constexpr int kSlots = ::ldpc::sector_detail::kMostLoopFaults;

public:
    static std::int64_t improve(const ::ldpc::sector_detail::JointLoopTables& tables, const ::ldpc::sector_detail::JointLoopSpace& space,
                                int* faults, int& count, bool same_shot) noexcept {
        JointLoopSearch search(tables, space);
        return search.run(faults, count, same_shot);
    }

private:
    JointLoopSearch(const ::ldpc::sector_detail::JointLoopTables& tables, const ::ldpc::sector_detail::JointLoopSpace& space) noexcept
        : t(tables), s(space), m(*space.shot) {}

    std::int64_t run(int* faults, int& count, bool same_shot) noexcept {
        if (!same_shot) {
            forget_checks();
            m.held = Slots{};
            m.slots = m.searched = 0, m.loops = 0;
        }
        if (count < 1 || count > kSlots) return 0;
        std::int64_t saved = 0, looked = 0;
        int others[kSlots], many = 0;  // the faults that the shot has not met
        for (int k = 0; k < count; ++k) {
            // The cheapest of the faults that flip the same, unless it stands there already.
            const int twin = cheapest(faults[k]);
            bool swap = twin != faults[k] && closed({twin, faults[k]});
            for (int i = 0; swap && i < count; ++i) swap = faults[i] != twin;
            if (swap) saved += price_of(faults[k]) - price_of(twin), faults[k] = twin;
            if (const int slot = slot_of(faults[k]); slot >= 0) live_.set(slot);
            else others[many++] = faults[k];
        }
        make_room(many);
        for (int k = 0; k < many; ++k) live_.set(take_in(others[k]));
        Slots fresh = live_;
        for (bool again = false;;) {
            looked += search(live_, fresh);
            if (again) search(live_ & ~fresh, live_ & ~fresh);
            const Loop* const best = first_loop();
            const Loop taken = best ? *best : Loop{};
            again = dropped_;
            note_search();
            if (!best || looked > ::ldpc::sector_detail::kMostLoopSets) break;
            saved += taken.saving;
            for (const std::int8_t slot : taken.leaving)
                if (slot >= 0) live_.drop(slot);
            fresh = {};
            for (const int f : {taken.first, taken.second}) {
                if (f < 0) continue;
                int slot = slot_of(f);
                if (slot < 0) make_room(1), slot = take_in(f);
                live_.set(slot);
                fresh.set(slot);
            }
        }
        count = 0;
        for (Slots left = live_; !left.empty();) {
            const int f = m.fault[left.pop()];
            int at = count++;
            for (; at > 0 && faults[at - 1] > f; --at) faults[at] = faults[at - 1];
            faults[at] = f;
        }
        return saved;
    }

    // The slot of a fault that the shot has met, or -1.
    LDPC_ALWAYS_INLINE int slot_of(int f) const noexcept {
        int slot = -1;
        for (int base = 0; base < m.slots; base += 16)
            for (int k = base; k < base + 16; ++k) slot = m.fault[k] == f ? k : slot;
        return slot;
    }
    // Every set of the correction has been looked at. Where the list was too short for the loops, no search counts.
    void note_search() noexcept {
        if (dropped_) {
            for (int k = 0; k < m.slots; ++k) m.searches[k] = 0U;
            m.loops = 0;
            dropped_ = false;
            return;
        }
        const int now = m.searched++ % 64;
        m.live[now] = live_;
        for (int base = 0; base < m.slots; base += 16) {
            const Word live = (base < 64 ? live_.low : live_.high) >> (base & 63);
            for (int k = 0; k < 16; ++k) m.searches[base + k] = (m.searches[base + k] & ~(Word{1} << now)) | (live >> k & 1U) << now;
        }
    }
    // Makes slots and numbers free for `many` faults. Faults outside the correction go, and their loops with them.
    void make_room(int many) noexcept {
        const Slots held = m.held;
        const bool no_numbers = m.checks + many * t.most_checks > s.room && s.room < t.checks;
        Slots left = held & ~live_, gone;
        for (int most = no_numbers ? kSlots : held.size() + many - kSlots; most > 0 && !left.empty(); --most) gone.set(left.pop());
        if (!gone.empty()) {
            m.held = held & ~gone;
            for (auto& live : m.live) live = Slots(live) & ~gone;
            for (Slots k = gone; !k.empty();) m.fault[k.pop()] = -1;
            std::size_t kept = 0;
            for (std::size_t k = 0; k < m.loops; ++k) {
                const Loop loop = s.loops[k];
                const bool loses_third = loop.leaving[2] >= 0 && gone.has(loop.leaving[2]);
                if (!gone.has(loop.leaving[0]) && !gone.has(loop.leaving[1]) && !loses_third) s.loops[kept++] = loop;
            }
            m.loops = kept;
        }
        if (!no_numbers) return;
        // Numbers the checks of the held faults anew. Which faults are near does not change.
        forget_checks();
        for (Slots k = m.held; !k.empty();) set_checks(k.pop());
    }
    // Gives a fault a slot.
    int take_in(int f) noexcept {
        const int slot = (~Slots(m.held)).pop();
        if (slot >= m.slots)
            for (const int end = m.slots + 16; m.slots < end; ++m.slots) m.fault[m.slots] = -1;
        m.fault[slot] = f;
        m.price[slot] = price_of(f);
        m.key[slot] = t.key[f];
        m.searches[slot] = 0U;
        set_checks(slot);
        mark_near(slot);
        Slots held = m.held;
        held.set(slot);
        m.held = held;
        return slot;
    }

    LDPC_ALWAYS_INLINE std::int64_t price_of(int f) const noexcept { return ::ldpc::sector_detail::whole_price(t.llr[f]); }

    // False for most keys that no fault has.
    LDPC_ALWAYS_INLINE Word may_be(Word key) const noexcept {
        const Word word = t.filter[key >> t.filter_shift];
        return word >> (key & 63U) & word >> (key >> 6 & 63U) & 1U;
    }
    // The fault with this key, or -1.
    LDPC_ALWAYS_INLINE int look_up(Word key) const noexcept {
        for (std::size_t at = key >> t.slot_shift;; at = (at + 1U) & t.slot_mask)
            if (const int f = t.slot[at]; f < 0 || t.key[f] == key) return f;
    }
    LDPC_ALWAYS_INLINE int find(Word key) const noexcept { return may_be(key) ? look_up(key) : -1; }
    // The cheapest of the faults that flip what `f` flips, the lowest on a tie.
    int cheapest(int f) const noexcept {
        if (!t.twin) return f;
        int best = find(t.key[f]);
        if (best < 0) return f;
        for (int g = t.twin[best]; g >= 0; g = t.twin[g]) {
            const std::int64_t price = price_of(g), least = price_of(best);
            if (price < least || (price == least && g < best)) best = g;
        }
        return best;
    }
    // Whether the faults (-1: none) leave no check open. Two keys can be equal by chance, so what is found by its key
    // counts only then.
    template <std::size_t N>
    LDPC_NOINLINE bool closed(const int (&faults)[N]) const noexcept {
        int at[N], end[N], many = 0;
        for (const int f : faults)
            if (f >= 0) at[many] = t.fault_ptr[f], end[many++] = t.fault_ptr[f + 1];
        for (;;) {
            int lowest = t.checks, odd = 0;
            for (int k = 0; k < many; ++k)
                if (at[k] < end[k] && t.fault_check[at[k]] < lowest) lowest = t.fault_check[at[k]];
            if (lowest == t.checks) return true;
            for (int k = 0; k < many; ++k)
                if (at[k] < end[k] && t.fault_check[at[k]] == lowest) ++at[k], odd ^= 1;
            if (odd) return false;
        }
    }
    // The faults of check `c` that also set `d`, which must be a check beside it.
    LDPC_ALWAYS_INLINE const Word* shared(int c, int d) const noexcept {
        const auto& at = t.check[c];
        const std::size_t word = at.beside + static_cast<std::size_t>(d / 64 - at.first);
        assert(d / 64 >= at.first && word < t.check[c + 1].beside && (t.beside[word] >> (d % 64) & 1U));
        const int rank = static_cast<int>(t.before[word]) + std::popcount(t.beside[word] & ((Word{1} << (d % 64)) - 1U));
        return t.row + at.row + static_cast<std::size_t>(rank * at.row_words);
    }

    LDPC_ALWAYS_INLINE Word* beside_of(int number) const noexcept { return s.beside + static_cast<std::size_t>(number) * s.stride; }
    LDPC_ALWAYS_INLINE Word& sets(int slot, int word) const noexcept { return s.sets[word * kSlots + slot]; }
    LDPC_ALWAYS_INLINE int words() const noexcept { return (m.checks + 63) / 64; }

    // The number of a check, given at its first meeting.
    int number(int c) noexcept {
        if (s.place[c]) return s.place[c] - 1;
        const int n = m.checks++;
        s.place[c] = n + 1;
        s.check[n] = c;
        s.met[c / 64] |= Word{1} << (c % 64);
        Word* const mine = beside_of(n);
        for (std::size_t w = 0; w < s.stride; ++w) mine[w] = 0U;
        mine[n / 64] = Word{1} << (n % 64);
        const auto& at = t.check[c];
        const int many = static_cast<int>(t.check[c + 1].beside - at.beside);
        for (int w = 0; w < many; ++w)
            for (Word bits = t.beside[at.beside + static_cast<std::size_t>(w)] & s.met[at.first + w]; bits; bits &= bits - 1U) {
                const int other = s.place[(at.first + w) * 64 + std::countr_zero(bits)] - 1;
                mine[other / 64] |= Word{1} << (other % 64);
                beside_of(other)[n / 64] |= Word{1} << (n % 64);
            }
        return n;
    }
    void forget_checks() noexcept {
        for (int n = 0; n < m.checks; ++n) s.place[s.check[n]] = 0, s.met[s.check[n] / 64] = 0U;
        m.checks = 0;
    }
    void set_checks(int slot) noexcept {
        const int f = m.fault[slot];
        for (int w = 0; w < static_cast<int>(s.stride); ++w) sets(slot, w) = 0U;
        for (int e = t.fault_ptr[f]; e < t.fault_ptr[f + 1]; ++e) {
            const int n = number(t.fault_check[e]);
            sets(slot, n / 64) |= Word{1} << (n % 64);
        }
    }
    // Which of the held faults are near the new one in `slot`, both ways.
    void mark_near(int slot) noexcept {
        Word* const reach = s.work;
        const int many = words();
        for (int w = 0; w < many; ++w) reach[w] = 0U;
        for (int w = 0; w < many; ++w)
            for (Word bits = sets(slot, w); bits; bits &= bits - 1U) {
                const Word* const beside = beside_of(w * 64 + std::countr_zero(bits));
                for (int k = 0; k < many; ++k) reach[k] |= beside[k];
            }
        const Slots near = touching(reach, many) & m.held;
        m.near[slot] = near;
        const Word bit = Word{1} << (slot & 63);
        for (int base = 0; base < m.slots; base += 16) {
            const Word yes = (base < 64 ? near.low : near.high) >> (base & 63);
            for (int k = 0; k < 16; ++k) {
                Word& row = slot < 64 ? m.near[base + k].low : m.near[base + k].high;
                row = (row & ~bit) | ((Word{0} - (yes >> k & 1U)) & bit);
            }
        }
    }
    // The slots, held or not, whose fault sets a check of `some`, sixteen slots a step, a word of the checks at a time.
    LDPC_ALWAYS_INLINE Slots touching(const Word* some, int many) const noexcept {
        Slots found{};
        for (int base = 0; base < m.slots; base += 16) {
            Word hit[16] = {};
            for (int w = 0; w < many; ++w) {
                const Word* const from = s.sets + w * kSlots + base;
                const Word yes = some[w];
                for (int k = 0; k < 16; ++k) hit[k] |= from[k] & yes;
            }
            alignas(16) std::uint8_t flag[16];
            for (int k = 0; k < 16; ++k) flag[k] = static_cast<std::uint8_t>(hit[k] != 0U);
            Word half[2];
            std::memcpy(half, flag, 16);
            // Eight bytes of 0 or 1 as eight bits.
            const auto bits = [](Word bytes) noexcept { return (bytes * UINT64_C(0x0102040810204080)) >> 56; };
            (base < 64 ? found.low : found.high) |= (bits(half[0]) | bits(half[1]) << 8) << (base & 63);
        }
        return found;
    }

    // What leaves: up to three slots, what they flip together and their price.
    struct Leaving {
        Word key;
        std::int64_t price;
        std::int8_t slots[3];
        int faults[3];  // -1: none
    };

    // Lists every saving loop whose leaving faults lie in `among` and hold one of `fresh`; returns the sets of three.
    std::int64_t search(Slots among, Slots fresh) noexcept {
        switch (words()) {
            case 1: return search_in<1>(among, fresh);
            case 2: return search_in<2>(among, fresh);
            case 3: return search_in<3>(among, fresh);
            case 4: return search_in<4>(among, fresh);
            case 5: return search_in<5>(among, fresh);
            case 6: return search_in<6>(among, fresh);
            case 7: return search_in<7>(among, fresh);
            case 8: return search_in<8>(among, fresh);
            default: return search_in<0>(among, fresh);
        }
    }
    // A row of bits by number has W words, or, for W = 0, as many as the checks met need.
    template <int W>
    LDPC_NOINLINE std::int64_t search_in(Slots among, Slots fresh) noexcept {
        const int many = W ? W : words();
        std::int64_t looked = 0;
        Word local[7][W ? W : 1];
        const auto buffer = [&](int k) noexcept { return W ? local[k] : s.work + static_cast<std::size_t>(k) * s.stride; };
        Word* const two = buffer(0);
        Word* const three = buffer(1);
        Word* const side[2] = {buffer(2), buffer(3)};
        Word* const apart[2] = {buffer(4), buffer(5)};
        Word* const last = buffer(6);  // of a side, not yet compared
        // Each set once: from its first fresh fault i, and, where both others are near i, from the lower of them.
        while (!fresh.empty()) {
            const int i = fresh.pop();
            among.drop(i);
            const Slots near_i = among & m.near[i];
            for (Slots second = near_i; !second.empty();) {
                const int j = second.pop();
                Slots third = (near_i & Slots::above(j)) | (among & m.near[j] & ~near_i);
                looked += third.size();
                // The searches that had both in the correction have seen the two, and with every third that they had.
                const Word seen = m.searches[i] & m.searches[j];
                for (Word left = seen; left && !third.empty(); left &= left - 1U) third = third & ~Slots(m.live[std::countr_zero(left)]);
                if (seen && third.empty()) continue;
                const Leaving out{m.key[i] ^ m.key[j], m.price[i] + m.price[j],
                                  {static_cast<std::int8_t>(i), static_cast<std::int8_t>(j), -1}, {m.fault[i], m.fault[j], -1}};
                for (int w = 0; w < many; ++w) two[w] = sets(i, w) ^ sets(j, w);
                const Pair pair = apart_in(two, many);
                if (pair.y < 0) {
                    if (!seen) leave<W>(two, pair, many, out);
                } else {
                    // x lies in one leaving fault and y in the other. What goes apart from a check of one side must be in
                    // the other side, and as each side lies in one of the two faults, the sides never clash.
                    const Word* const by_x = beside_of(pair.x);
                    const Word* const by_y = beside_of(pair.y);
                    for (int w = 0; w < many; ++w) {
                        side[0][w] = apart[1][w] = 0U;
                        apart[0][w] = ~by_x[w];
                        side[1][w] = last[w] = two[w] & ~by_x[w];
                    }
                    side[0][pair.x / 64] = Word{1} << (pair.x % 64);
                    for (int q = 1;; q ^= 1) {
                        for (int w = 0; w < many; ++w)
                            for (Word bits = last[w]; bits; bits &= bits - 1U) {
                                const Word* const by = beside_of(w * 64 + std::countr_zero(bits));
                                for (int k = 0; k < many; ++k) apart[q][k] |= ~by[k];
                            }
                        Word more = 0;
                        for (int w = 0; w < many; ++w) {
                            last[w] = two[w] & apart[q][w] & ~side[1 - q][w];
                            side[1 - q][w] |= last[w];
                            more |= last[w];
                        }
                        if (!more) break;
                    }
                    if (!seen) enter_split(two, side[0], side[1], many, out);
                    if (third.empty()) continue;
                    // A third fault that closes no check of the sides must open none that goes apart from both. One that
                    // leaves x and y open must open none that goes apart from the two. Without a branch: which one
                    // passes no processor foretells.
                    for (int w = 0; w < many; ++w) {
                        apart[0][w] &= apart[1][w];
                        apart[1][w] = ~(by_x[w] | by_y[w]);
                        side[0][w] |= side[1][w];
                    }
                    Slots kept;
                    while (!third.empty()) {
                        const int k = third.pop();
                        Word off = 0, away = 0, closes = 0;
                        for (int w = 0; w < many; ++w) {
                            const Word bits = sets(k, w);
                            off |= bits & apart[0][w];
                            away |= bits & apart[1][w];
                            closes |= bits & side[0][w];
                        }
                        const Word ends = (sets(k, pair.x / 64) >> (pair.x % 64) | sets(k, pair.y / 64) >> (pair.y % 64)) & 1U;
                        const Word closing = static_cast<Word>(closes != 0U) & static_cast<Word>(away == 0U);
                        const Word yes = static_cast<Word>(off == 0U) | closing | ends;
                        (k < 64 ? kept.low : kept.high) |= yes << (k & 63);
                    }
                    third = kept;
                }
                while (!third.empty()) {
                    const int k = third.pop();
                    for (int w = 0; w < many; ++w) three[w] = two[w] ^ sets(k, w);
                    leave<W>(three, apart_in(three, many), many,
                             {out.key ^ m.key[k], out.price + m.price[k], {out.slots[0], out.slots[1], static_cast<std::int8_t>(k)},
                              {out.faults[0], out.faults[1], m.fault[k]}});
                }
            }
        }
        return looked;
    }

    // Two open checks that no fault sets together, by their numbers; y -1: there are none; x -1 as well: nothing is open.
    struct Pair {
        int x = -1, y = -1;
    };
    LDPC_ALWAYS_INLINE Pair apart_in(const Word* open, int many) const noexcept {
        Pair pair;
        for (int w = 0; w < many; ++w)
            for (Word bits = open[w]; bits; bits &= bits - 1U) {
                pair.x = w * 64 + std::countr_zero(bits);
                const Word* const by_x = beside_of(pair.x);
                for (int k = w; k < many; ++k)
                    if (const Word left = open[k] & ~by_x[k]) return {pair.x, k * 64 + std::countr_zero(left)};
            }
        return pair;
    }

    static LDPC_ALWAYS_INLINE int first_of(const Word* bits, int many) noexcept {
        for (int w = 0; w < many; ++w)
            if (bits[w]) return w * 64 + std::countr_zero(bits[w]);
        return -1;
    }

    // The test on the open checks, before any table is read. Two checks that no fault sets together are set by
    // different entering faults: what goes apart from x is in `two`, what goes apart from a check of one side is in
    // the other. A check in both ends the matter; else any two checks of one side lie in some fault.
    template <int W>
    LDPC_ALWAYS_INLINE void leave(const Word* open, Pair pair, int many, const Leaving& out) noexcept {
        if (pair.x < 0) return;
        if (pair.y < 0) return enter_clump(open, many, out);
        Word local[4][W ? W : 1];
        const auto buffer = [&](int k) noexcept { return W ? local[k] : s.work + static_cast<std::size_t>(7 + k) * s.stride; };
        Word* one = buffer(0);
        Word* two = buffer(1);
        Word* const last = buffer(2);  // of `two`, not yet compared
        Word* const next = buffer(3);
        const Word* const by_x = beside_of(pair.x);
        for (int w = 0; w < many; ++w) one[w] = 0U, two[w] = last[w] = open[w] & ~by_x[w];
        for (;;) {
            for (int w = 0; w < many; ++w) next[w] = 0U;
            for (int w = 0; w < many; ++w)
                for (Word bits = last[w]; bits; bits &= bits - 1U) {
                    const Word* const by = beside_of(w * 64 + std::countr_zero(bits));
                    for (int k = 0; k < many; ++k) next[k] |= open[k] & ~by[k];
                }
            Word clash = 0, more = 0;
            for (int w = 0; w < many; ++w) {
                clash |= next[w] & two[w];
                last[w] = next[w] & ~one[w];
                more |= last[w];
                one[w] |= next[w];
            }
            if (clash) return;
            if (!more) break;
            Word* const other = one;
            one = two;
            two = other;
        }
        enter_split(open, one, two, many, out);
    }

    // One entering fault sets every check of `one`, the other one every check of `two`; the side that must set more is
    // read off the rows. Neither set is empty.
    LDPC_NOINLINE void enter_split(const Word* open, const Word* one, const Word* two, int many, const Leaving& out) noexcept {
        int many_one = 0, many_two = 0, both = -1;
        for (int w = 0; w < many; ++w) {
            many_one += std::popcount(one[w]);
            many_two += std::popcount(two[w]);
            if (const Word rest = open[w] & ~(one[w] | two[w]); rest && both < 0) both = w * 64 + std::countr_zero(rest);
        }
        if (many_one > 1 || many_two > 1) return enter_with(many_one >= many_two ? one : two, many, out);
        const int c = s.check[first_of(one, many)], d = s.check[first_of(two, many)];
        if (both >= 0) {
            // A third check goes with either.
            const int e = s.check[both];
            enter_row(c, shared(c, e), out);
            enter_row(d, shared(d, e), out);
        } else {
            enter_any(t.check_ptr[c + 1] - t.check_ptr[c] <= t.check_ptr[d + 1] - t.check_ptr[d] ? c : d, out);
        }
    }

    // Every two open checks lie in some fault. Of any three, one entering fault sets two.
    LDPC_NOINLINE void enter_clump(const Word* open, int many, const Leaving& out) noexcept {
        // The three with the fewest faults.
        int c[4], size[4], open_checks = 0;
        for (int w = 0; w < many; ++w)
            for (Word bits = open[w]; bits; bits &= bits - 1U) {
                const int d = s.check[w * 64 + std::countr_zero(bits)], faults = t.check_ptr[d + 1] - t.check_ptr[d];
                int at = open_checks;
                for (; at > 0 && size[at - 1] > faults; --at) c[at] = c[at - 1], size[at] = size[at - 1];
                c[at] = d, size[at] = faults;
                if (open_checks < 3) ++open_checks;
            }
        if (const int f = find(out.key); f >= 0) offer(f, -1, out);
        if (open_checks < 3) return enter_any(c[0], out);
        const Word* const with_1 = shared(c[0], c[1]);
        const Word* const with_2 = shared(c[0], c[2]);
        enter_row(c[0], with_1, out);
        for (int w = 0; w < t.check[c[0]].row_words; ++w) s.row[w] = with_2[w] & ~with_1[w];
        enter_row(c[0], s.row, out);
        const Word* const one_two = shared(c[1], c[2]);
        const Word* const one_zero = shared(c[1], c[0]);
        for (int w = 0; w < t.check[c[1]].row_words; ++w) s.row[w] = one_two[w] & ~one_zero[w];
        enter_row(c[1], s.row, out);
    }

    // One entering fault sets every check of `with`, two or more.
    void enter_with(const Word* with, int many, const Leaving& out) noexcept {
        const int first = first_of(with, many), c = s.check[first], row_words = t.check[c].row_words;
        const Word* row = nullptr;
        for (int w = first / 64; w < many; ++w)
            for (Word bits = with[w]; bits; bits &= bits - 1U) {
                const int other = w * 64 + std::countr_zero(bits);
                if (other == first) continue;
                const Word* const next = shared(c, s.check[other]);
                if (row) {
                    for (int k = 0; k < row_words; ++k) s.row[k] = row[k] & next[k];
                    row = s.row;
                } else {
                    row = next;
                }
            }
        enter_row(c, row, out);
    }
    // The faults of check `c` on a row's bits enter, each with the one that sets what is then still open, unless one of
    // the two leaves. The filter's bits are read for the whole list first, without a branch.
    void enter_row(int c, const Word* row, const Leaving& out) noexcept {
        const int* const faults = t.check_fault + t.check_ptr[c];
        const Word* const keys = t.key;
        const Word* const filter = t.filter;
        const int shift = t.filter_shift;
        int* const kept = s.list;
        int left = 0;
        for (int w = 0; w < t.check[c].row_words; ++w)
            for (Word bits = row[w]; bits; bits &= bits - 1U) {
                const int f = faults[w * 64 + std::countr_zero(bits)];
                const Word key = out.key ^ keys[f], word = filter[key >> shift];
                kept[left] = f;
                left += static_cast<int>(word >> (key & 63U) & word >> (key >> 6 & 63U) & 1U) & static_cast<int>(stays(f, out));
            }
        for (int k = 0; k < left; ++k)
            if (int g = look_up(out.key ^ t.key[kept[k]]); g >= 0 && stays(g = cheapest(g), out)) offer(kept[k], g, out);
    }
    void enter_any(int c, const Leaving& out) noexcept {
        const int* const faults = t.check_fault + t.check_ptr[c];
        const Word* const keys = t.key;
        const Word* const filter = t.filter;
        const int shift = t.filter_shift;
        int* const kept = s.list;
        int left = 0;
        for (int k = 0, many = t.check_ptr[c + 1] - t.check_ptr[c]; k < many; ++k) {
            const int f = faults[k];
            const Word key = out.key ^ keys[f], word = filter[key >> shift];
            kept[left] = f;
            left += static_cast<int>(word >> (key & 63U) & word >> (key >> 6 & 63U) & 1U) & static_cast<int>(stays(f, out));
        }
        for (int k = 0; k < left; ++k)
            if (int g = look_up(out.key ^ t.key[kept[k]]); g >= 0 && stays(g = cheapest(g), out)) offer(kept[k], g, out);
    }
    static LDPC_ALWAYS_INLINE bool stays(int f, const Leaving& out) noexcept {
        return (f != out.faults[0]) & (f != out.faults[1]) & (f != out.faults[2]);
    }

    // A loop: listed if it saves and is closed. Its entering faults may be in the correction now and free later.
    // `g`, where there is one, is the cheapest of its kind.
    LDPC_NOINLINE void offer(int f, int g, const Leaving& out) noexcept {
        if (t.twin) {
            // Of the faults that flip the same only the cheapest enters.
            if (g < 0)
                f = cheapest(f);
            else if (cheapest(f) != f)
                return;
        }
        const std::int64_t saving = out.price - price_of(f) - (g >= 0 ? price_of(g) : 0);
        if (saving <= 0 || !closed({f, g, out.faults[0], out.faults[1], out.faults[2]})) return;
        if (m.loops == s.most_loops) {
            // Only the first of a full list is needed now.
            const Loop* const first = first_loop();
            if (first) s.loops[0] = *first;
            m.loops = first ? 1U : 0U;
            dropped_ = true;
        }
        s.loops[m.loops++] = {saving, g < 0 || f < g ? f : g, g < 0 ? -1 : f < g ? g : f, {out.slots[0], out.slots[1], out.slots[2]}};
    }

    // The first loop, in the order of the rule, that none of its entering faults bars: null when there is none.
    const Loop* first_loop() const noexcept {
        const auto inside = [&](int f) noexcept {
            const int slot = slot_of(f);
            return slot >= 0 && live_.has(slot);
        };
        const Loop* best = nullptr;
        for (std::size_t k = 0; k < m.loops; ++k) {
            const Loop& loop = s.loops[k];
            if (!live_.has(loop.leaving[0]) || !live_.has(loop.leaving[1])) continue;
            if (loop.leaving[2] >= 0 && !live_.has(loop.leaving[2])) continue;
            if (best && !comes_before(loop, *best)) continue;
            if (!inside(loop.first) && (loop.second < 0 || !inside(loop.second))) best = &loop;
        }
        return best;
    }
    LDPC_ALWAYS_INLINE bool comes_before(const Loop& a, const Loop& b) const noexcept {
        if (a.saving != b.saving) return a.saving > b.saving;
        if (a.first != b.first) return a.first < b.first;
        if (a.second != b.second) return a.second < b.second;
        int mine[3], other[3];
        leaving(a, mine);
        leaving(b, other);
        for (int k = 0; k < 3; ++k)
            if (mine[k] != other[k]) return mine[k] < other[k];
        return false;
    }
    // The leaving faults, ascending, and -1 in the place of a third that is not there.
    void leaving(const Loop& loop, int* faults) const noexcept {
        for (int k = 0; k < 3; ++k) {
            const int f = loop.leaving[k] < 0 ? -1 : m.fault[loop.leaving[k]];
            int at = k;
            for (; f >= 0 && at > 0 && faults[at - 1] > f; --at) faults[at] = faults[at - 1];
            faults[at] = f;
        }
    }

    const ::ldpc::sector_detail::JointLoopTables& t;
    const ::ldpc::sector_detail::JointLoopSpace& s;
    ::ldpc::sector_detail::JointLoopShot& m;
    bool dropped_ = false;  // the list was too short: the next pass searches everything
    Slots live_;            // the slots of the correction's faults
};
