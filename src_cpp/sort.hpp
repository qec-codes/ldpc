#ifndef SORT_H
#define SORT_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace ldpc::sort {
    struct str {
        double value;
        int index;
    };

#if defined(__GLIBC__) && !defined(__UCLIBC__)
    constexpr bool QSORT_IS_STABLE = true;
#else
    constexpr bool QSORT_IS_STABLE = false;
#endif
    constexpr int STABLE_QSORT_MAX_SIZE = 1 << 22;
    constexpr int SMALL_SORT_SIZE = 128;

// Factorial function:
// http://www.rosettacode.org/wiki/Factorial#C
    unsigned long long
    ncr(int n, int k) {
        if (k > n) {
            return 0;
        }
        unsigned long long r = 1;
        for (unsigned long long d = 1; d <= k; ++d) {
            r *= n--;
            r /= d;
        }
        return r;
    }

//https://stackoverflow.com/a/36714204
//Modified slighty to sort indices in ascending order.



    int cmp(const void *a, const void *b) {
        auto *a1 = (struct str *) a;
        auto *a2 = (struct str *) b;
        if ((*a1).value > (*a2).value) {
            return 1;
        }
        if ((*a1).value < (*a2).value) {
            return -1;
        }
        return 0;
    }


    /**
     * The column order produced by qsort with cmp: the indices 0..N-1 sorted by soft_decisions,
     * with ties left in whatever order the platform's qsort leaves them.
     */
    void soft_decision_col_qsort(std::vector<double> &soft_decisions, std::vector<int> &cols, int N) {
        struct str *objects;
        objects = new str[N];
        for (int i = 0; i < N; i++) {
            objects[i].value = soft_decisions[i];
            objects[i].index = i;
        }
        //sort objects array according to value using qsort
        qsort(objects, N, sizeof(objects[0]), cmp);
        for (int i = 0; i < N; i++)
            cols[i] = objects[i].index;

        delete[] objects;

    }

    /**
     * An order-preserving 64-bit image of a double that is not NaN: a < b if and only if
     * order_key(a) < order_key(b), and a == b if and only if order_key(a) == order_key(b).
     * -0.0 is mapped to +0.0 first, since the two compare equal.
     */
    inline uint64_t order_key(double value) {
        if (value == 0.0) value = 0.0;
        uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits >> 63) ? ~bits : bits | (uint64_t(1) << 63);
    }

    struct keyed_index {
        uint64_t key;
        int index;
    };

    /**
     * Whether two of the N values compare equal or one is NaN, the cases in which the order of qsort
     * with cmp is not unique. Uses linear probing in a hash table of at least 2N slots of keys; no key
     * is 0 (that would be the image of a NaN), so 0 marks an empty slot.
     */
    inline bool has_ties_or_nan(const std::vector<double> &soft_decisions, int N) {
        static thread_local std::vector<uint64_t> table;
        int bits = 1;
        while ((size_t(1) << bits) < 2 * size_t(N)) bits++;
        table.assign(size_t(1) << bits, 0);
        size_t mask = table.size() - 1;
        for (int i = 0; i < N; i++) {
            if (std::isnan(soft_decisions[i])) return true;
            uint64_t key = order_key(soft_decisions[i]);
            size_t slot = (key * 0x9E3779B97F4A7C15ull) >> (64 - bits);
            while (table[slot] != 0) {
                if (table[slot] == key) return true;
                slot = (slot + 1) & mask;
            }
            table[slot] = key;
        }
        return false;
    }

    /**
     * Sorts items, given in index order, by (key, index). Up to SMALL_SORT_SIZE items use std::sort;
     * more use a stable LSD radix sort on the key, eight passes of eight bits, skipping the passes in which
     * every key has the same byte. Each pass is stable, so equal keys stay in index order.
     */
    inline void sort_keyed_indices(std::vector<keyed_index> &items) {
        int N = static_cast<int>(items.size());
        if (N <= SMALL_SORT_SIZE) {
            std::sort(items.begin(), items.end(), [](const keyed_index &a, const keyed_index &b) {
                return a.key < b.key || (a.key == b.key && a.index < b.index);
            });
            return;
        }
        static thread_local std::vector<keyed_index> buffer;
        static thread_local std::vector<int> counts;
        buffer.resize(N);
        counts.assign(8 * 256, 0);
        for (const auto &item: items) {
            for (int pass = 0; pass < 8; pass++) counts[256 * pass + ((item.key >> (8 * pass)) & 255)]++;
        }
        keyed_index *from = items.data(), *to = buffer.data();
        for (int pass = 0; pass < 8; pass++) {
            int *count = counts.data() + 256 * pass;
            int shift = 8 * pass;
            if (count[(from[0].key >> shift) & 255] == N) continue;
            int offset = 0;
            for (int b = 0; b < 256; b++) {
                int c = count[b];
                count[b] = offset;
                offset += c;
            }
            for (int i = 0; i < N; i++) to[count[(from[i].key >> shift) & 255]++] = from[i];
            std::swap(from, to);
        }
        if (from != items.data()) items.swap(buffer);
    }

    /**
     * Sorts the indices 0..N-1 by (soft_decisions[i], i) lexicographically into cols. Returns false,
     * leaving cols unchanged, if a value is NaN, where cmp is not a consistent order.
     */
    inline bool sort_by_value_then_index(const std::vector<double> &soft_decisions, std::vector<int> &cols, int N) {
        static thread_local std::vector<keyed_index> items;
        items.resize(N);
        for (int i = 0; i < N; i++) {
            if (std::isnan(soft_decisions[i])) return false;
            items[i] = {order_key(soft_decisions[i]), i};
        }
        sort_keyed_indices(items);
        for (int i = 0; i < N; i++) cols[i] = items[i].index;
        return true;
    }

    /**
     * Sorts the column indices 0..N-1 by soft_decisions into cols, giving exactly the order of
     * soft_decision_col_qsort on this platform, which decides the pivots and tie-breaking of OSD.
     *
     * Without NaN and without ties, the sorted order is unique, so sorting by (value, index) gives it.
     * With ties, qsort's order among equal values is implementation-defined. glibc's qsort is a stable
     * merge sort (msort.c), so it keeps ties in index order, as sorting by (value, index) does. It falls
     * back to an unstable in-place sort only if malloc fails and, before glibc 2.39, also if the 16N-byte
     * buffer exceeds a quarter of physical memory (_SC_PHYS_PAGES / 4); with N <= STABLE_QSORT_MAX_SIZE
     * that buffer is at most 64 MiB, so this needs less than 256 MiB of RAM. The introsort that replaced
     * the merge sort on glibc master in October 2023 (commit 03bf8357e8, "stdlib: Remove use of mergesort
     * on qsort (BZ 21719)") was reverted before any release, in January 2024 (commit 709fbd3ec3, "stdlib:
     * Reinstate stable mergesort implementation on qsort"), so glibc 2.39 and later again use the merge
     * sort, with heapsort as the fallback if malloc fails.
     *
     * Other C libraries (macOS, MSVC, musl, uClibc) have unstable qsorts, so there qsort is still called
     * whenever two values are equal. A hash check finds those ties before sorting: almost every shot on
     * circuit-level matrices has some, and the check costs about 2% of qsort there, against 15% or more
     * for sorting first and then finding them.
     */
    void soft_decision_col_sort(std::vector<double> &soft_decisions, std::vector<int> &cols, int N) {
        if (N > 0 && ((QSORT_IS_STABLE && N <= STABLE_QSORT_MAX_SIZE) || !has_ties_or_nan(soft_decisions, N)) &&
            sort_by_value_then_index(soft_decisions, cols, N))
            return;
        soft_decision_col_qsort(soft_decisions, cols, N);
    }


//https://stackoverflow.com/a/36714204
//Integer sort version Modified slighty to sort indices in ascending order.

} //end namespace ldpc::sort


#endif