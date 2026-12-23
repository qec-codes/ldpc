#ifndef LDPC_OSD_EXACT_H
#define LDPC_OSD_EXACT_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ldpc::osd {

    namespace bits {
        using Word = uint64_t;

        inline int words_for(int bit_count) { return (bit_count + 63) / 64; }

        inline int lowest_bit(Word x) {
#if defined(_MSC_VER)
            unsigned long index;
            _BitScanForward64(&index, x);
            return static_cast<int>(index);
#else
            return __builtin_ctzll(x);
#endif
        }

        inline int highest_bit(Word x) {
#if defined(_MSC_VER)
            unsigned long index;
            _BitScanReverse64(&index, x);
            return static_cast<int>(index);
#else
            return 63 - __builtin_clzll(x);
#endif
        }

        inline int popcount(Word x) {
#if defined(_MSC_VER)
            return static_cast<int>(__popcnt64(x));
#else
            return __builtin_popcountll(x);
#endif
        }

        inline bool test(const Word *v, int i) { return (v[i >> 6] >> (i & 63)) & 1; }

        inline void flip(Word *v, int i) { v[i >> 6] ^= Word{1} << (i & 63); }

        inline void xor_into(Word *dst, const Word *src, int words) {
            for (int w = 0; w < words; w++) dst[w] ^= src[w];
        }

        inline bool is_zero(const Word *v, int words) {
            for (int w = 0; w < words; w++)
                if (v[w]) return false;
            return true;
        }

        /** Calls visit(i) for every set bit i of v, in increasing order. */
        template<typename F>
        inline void for_each_bit(const Word *v, int words, F visit) {
            for (int w = 0; w < words; w++) {
                for (Word x = v[w]; x; x &= x - 1) visit(64 * w + lowest_bit(x));
            }
        }
    } // namespace bits

    /**
     * Exact fast paths for OsdDecoder: the same decodings as its sparse LU, computed on bit-packed
     * vectors.
     *
     * Elimination inserts the columns of H one at a time, in the soft-decision order, into a fully
     * reduced echelon basis of its column space: the basis vector with leading row r is zero on every
     * other leading row, so a column is reduced by the basis vectors of the leading rows it meets
     * only. Insertion stops once the rank of H is reached; later columns are non-pivots without being
     * reduced (OSD-0 and the exhaustive sweep stop earlier, once they have all they use). Each basis
     * vector carries its expression in pivots ("pivot space": bit p stands for the p-th pivot), so the solution supported on the pivots for a syndrome, and the pivots that
     * reproduce a non-pivot column, are sums of these expressions over the leading rows the syndrome
     * or the column meets.
     *
     * The pivots are the greedy independent set in the soft-decision order, which is the set the
     * sparse row reduction finds, and given that set the OSD-0 solution and every candidate of the
     * search are unique. So they agree with those of the LU, however they are computed.
     *
     * The weights are reproduced exactly, too: candidates are first screened with approximate
     * weights and rigorous bounds on their rounding errors, and every candidate that can reach the
     * minimum is then weighed as OsdDecoder does (log(1/p) summed in increasing column order). The
     * first candidate attaining the minimum wins, as in the sequential scan.
     */
    class ExactOsd {
    public:
        using Word = bits::Word;
        static constexpr int MAX_EXHAUSTIVE_BITS = 24;

        /**
         * Upper bound on the memory of the elimination state, which holds three m x m bit matrices (the
         * basis, the expressions in pivots and the holders of rows), so grows as 3 m^2 / 8 bytes. Larger
         * matrices are left to the sparse LU path of OsdDecoder, whose results are the same.
         */
        size_t max_state_bytes = size_t(1) << 30;

        static size_t state_bytes(int m) {
            return 3 * static_cast<size_t>(std::max(m, 0)) * static_cast<size_t>(bits::words_for(std::max(m, 1))) *
                   sizeof(Word);
        }

        /**
         * Caches the column structure of the matrix and its rank (rebuilt on structure changes). Returns
         * whether the fast paths can be used, that is whether the elimination state of the matrix fits in
         * max_state_bytes; if not, nothing is allocated (and a previous state is released).
         */
        template<typename SPARSE>
        bool prepare(SPARSE &pcm) {
            if (state_bytes(pcm.m) > this->max_state_bytes) {
                this->release();
                return false;
            }
            if (this->built && this->version == pcm.structure_edits) return true;
            this->built = true;
            this->version = pcm.structure_edits;
            this->m = pcm.m;
            this->n = pcm.n;
            this->words = bits::words_for(std::max(this->m, 1));
            this->col_begin.assign(this->n + 1, 0);
            this->col_rows.clear();
            for (int c = 0; c < this->n; c++) {
                for (auto &e: pcm.iterate_column(c)) this->col_rows.push_back(e.row_index);
                this->col_begin[c + 1] = static_cast<int>(this->col_rows.size());
            }
            this->basis.assign(static_cast<size_t>(this->m) * this->words, 0);
            this->comb.assign(static_cast<size_t>(this->m) * this->words, 0);
            this->has_leading.assign(this->m, 0);
            this->mask_words = bits::words_for(this->words);
            this->nonzero_words.assign(static_cast<size_t>(this->m) * this->mask_words, 0);
            this->touched.assign(this->mask_words, 0);
            this->reduced.assign(this->words, 0);
            this->holders.assign(static_cast<size_t>(this->m) * this->words, 0);
            this->holders_stamp.assign(this->m, 0);
            this->stamp = 0;
            this->vec.assign(this->words, 0);
            this->reduced_syndrome.assign(this->words, 0);
            this->solution.assign(this->words, 0);
            this->scratch.assign(this->words, 0);
            std::vector<int> natural(this->n);
            std::iota(natural.begin(), natural.end(), 0);
            this->rank = -1;
            this->eliminate(natural, nullptr, -1);
            this->rank = static_cast<int>(this->pivots.size());
            return true;
        }

        /** Frees the cached structure and elimination state. */
        void release() {
            if (!this->built) return;
            this->built = false;
            for (auto *v: {&this->basis, &this->comb, &this->holders, &this->nonzero_words, &this->dependencies}) {
                v->clear();
                v->shrink_to_fit();
            }
            this->col_rows.clear();
            this->col_rows.shrink_to_fit();
        }

        /** The rank of the matrix of the last prepare(). */
        int matrix_rank() const { return this->rank; }

        /**
         * OSD-0 (OsdDecoder with osd_order 0, which uses RowReduce::fast_solve). Returns false, leaving
         * `out` untouched, if the syndrome has no solution.
         */
        bool osd0(const std::vector<int> &order, const std::vector<uint8_t> &syndrome, std::vector<uint8_t> &out) {
            if (!this->eliminate(order, &syndrome, 0)) return false;
            out.assign(this->n, 0);
            bits::for_each_bit(this->solution.data(), this->words, [&](int p) { out[this->pivots[p]] = 1; });
            return true;
        }

        enum class Sweep {
            NONE,        // OSD-0 only
            COMBINATION, // all single non-pivot flips, then pairs among the first `order` non-pivots
            EXHAUSTIVE   // all nonempty subsets of the first `order` non-pivots, by increasing binary value
        };

        /**
         * OSD with a search over non-pivot flips (OsdDecoder with osd_order > 0). `weights` are log(1/p),
         * finite and nonnegative. Returns false, leaving the outputs untouched, if the syndrome has no
         * solution, the number of non-pivot columns (n - rank of H) is not `expected_non_pivots`, or an
         * exhaustive search would need more than 2^MAX_EXHAUSTIVE_BITS subsets.
         */
        bool search(const std::vector<int> &order, const std::vector<uint8_t> &syndrome,
                    const std::vector<double> &weights, Sweep sweep, int osd_order, int expected_non_pivots,
                    std::vector<uint8_t> &osd0_out, std::vector<uint8_t> &osdw_out) {
            const int k = this->n - this->rank; // the number of non-pivots
            if (k != expected_non_pivots) return false;
            if (sweep == Sweep::EXHAUSTIVE && std::min(osd_order, k) > MAX_EXHAUSTIVE_BITS) return false;
            // The combination sweep flips every non-pivot, so it needs the full elimination. The
            // exhaustive sweep flips only the first min(osd_order, k) non-pivots, and OSD-0 none, so
            // elimination stops once the syndrome is solved and these non-pivots have been met. The
            // dependencies of these non-pivots are the same as with the full basis: a non-pivot lies in
            // the span of the pivots before it, which are independent, so its expression in pivots is
            // unique; and the basis is fully reduced, so the basis vectors of the leading rows it meets
            // add up to it at any later stage of the elimination, too.
            const int needed_non_pivots = sweep == Sweep::COMBINATION ? -1
                                          : sweep == Sweep::EXHAUSTIVE ? std::max(0, std::min(osd_order, k))
                                                                       : 0;
            if (!this->eliminate(order, &syndrome, needed_non_pivots)) return false;
            const int W = this->words;

            // weight of OSD-0, exactly as OsdDecoder computes it, and the change of the approximate
            // weight when a pivot is flipped
            this->support.clear();
            bits::for_each_bit(this->solution.data(), W, [&](int p) { this->support.push_back(this->pivots[p]); });
            const double weight0 = exact_weight(this->support, weights);
            this->delta.resize(this->pivots.size());
            for (size_t p = 0; p < this->pivots.size(); p++) {
                const double w = weights[this->pivots[p]];
                this->delta[p] = bits::test(this->solution.data(), static_cast<int>(p)) ? -w : w;
            }
            // rounding error bound per unit of total magnitude: both the approximate and the exact
            // weight are sums of at most n + 2 terms of magnitude at most `magnitude`
            const double unit = std::numeric_limits<double>::epsilon() / 2;
            const double error_per_magnitude = 2.5 * (this->n + 4) * unit;

            // approximate weight and error bound of every candidate, in the order of the sweep
            this->candidates.clear();
            auto bounds = [&](const Word *pivot_flips, double free_weight, Candidate &c) {
                double approx = weight0 + free_weight, magnitude = weight0 + free_weight;
                bits::for_each_bit(pivot_flips, W, [&](int p) {
                    approx += this->delta[p];
                    magnitude += weights[this->pivots[p]];
                });
                c.approx = approx;
                c.error = error_per_magnitude * magnitude;
            };

            if (sweep == Sweep::COMBINATION) {
                const int pair_limit = std::min(osd_order, k);
                this->dependencies.assign(static_cast<size_t>(pair_limit) * W, 0);
                // Cheap lower bound for single flips: the pivots of OSD-0 that a candidate clears lower its
                // weight, every other pivot it flips raises it by at least the smallest pivot weight. A
                // candidate whose bound exceeds the smallest upper bound so far (with a margin for the
                // rounding of the bound and of its exact weight) cannot attain the minimum; it is not
                // weighed further.
                double min_pivot_weight = std::numeric_limits<double>::infinity(), max_pivot_weight = 0;
                for (int column: this->pivots) {
                    min_pivot_weight = std::min(min_pivot_weight, weights[column]);
                    max_pivot_weight = std::max(max_pivot_weight, weights[column]);
                }
                double running_upper = weight0;
                const Word *osd0_pivots = this->solution.data();
                for (int i = 0; i < k; i++) {
                    Word *dep = i < pair_limit ? &this->dependencies[static_cast<size_t>(i) * W] : this->scratch.data();
                    this->dependency(this->non_pivots[i], dep);
                    const double free_weight = weights[this->non_pivots[i]];
                    int flips = 0, cleared = 0;
                    double cleared_weight = 0;
                    for (int w = 0; w < W; w++) {
                        flips += bits::popcount(dep[w]);
                        for (Word x = dep[w] & osd0_pivots[w]; x; x &= x - 1) {
                            cleared++;
                            cleared_weight += weights[this->pivots[64 * w + bits::lowest_bit(x)]];
                        }
                    }
                    const double lower = weight0 + free_weight - cleared_weight + (flips - cleared) * min_pivot_weight;
                    const double margin = error_per_magnitude * (weight0 + free_weight + flips * max_pivot_weight);
                    Candidate c{std::numeric_limits<double>::infinity(), 0, i, -1};
                    if (!(lower - margin > running_upper)) {
                        bounds(dep, free_weight, c);
                        running_upper = std::min(running_upper, c.approx + c.error);
                    }
                    this->candidates.push_back(c);
                }
                // pairs reaching past the last non-pivot repeat an earlier candidate (or OSD-0), which never
                // replaces the minimum
                for (int i = 0; i < pair_limit; i++) {
                    for (int j = i + 1; j < pair_limit; j++) {
                        std::copy_n(&this->dependencies[static_cast<size_t>(i) * W], W, this->scratch.data());
                        bits::xor_into(this->scratch.data(), &this->dependencies[static_cast<size_t>(j) * W], W);
                        Candidate c{0, 0, i, j};
                        bounds(this->scratch.data(), weights[this->non_pivots[i]] + weights[this->non_pivots[j]], c);
                        this->candidates.push_back(c);
                    }
                }
            } else if (sweep == Sweep::EXHAUSTIVE) {
                // subsets with bits at or past the last non-pivot repeat an earlier subset (or OSD-0), which
                // never replaces the minimum
                const int bits_used = std::min(osd_order, k);
                this->dependencies.assign(static_cast<size_t>(bits_used) * W, 0);
                for (int i = 0; i < bits_used; i++)
                    this->dependency(this->non_pivots[i], &this->dependencies[static_cast<size_t>(i) * W]);
                const int subsets = 1 << bits_used;
                this->candidates.assign(subsets > 0 ? subsets - 1 : 0, Candidate{0, 0, 0, -1});
                // Gray code walk: `scratch` holds the pivot flips of the current subset
                std::fill(this->scratch.begin(), this->scratch.end(), 0);
                int subset = 0;
                for (int t = 1; t < subsets; t++) {
                    const int flipped = bits::lowest_bit(static_cast<Word>(t));
                    subset ^= 1 << flipped;
                    bits::xor_into(this->scratch.data(), &this->dependencies[static_cast<size_t>(flipped) * W], W);
                    double free_weight = 0.0;
                    for (int i = 0; i < bits_used; i++)
                        if ((subset >> i) & 1) free_weight += weights[this->non_pivots[i]];
                    Candidate &c = this->candidates[subset - 1]; // stored by subset value: the order of the sweep
                    c.a = subset;
                    bounds(this->scratch.data(), free_weight, c);
                }
            }

            // a candidate can attain the minimum only if its lower bound is at most the smallest upper bound
            double upper = weight0;
            for (const Candidate &c: this->candidates) upper = std::min(upper, c.approx + c.error);

            double best = weight0;
            int best_index = -1;
            for (size_t index = 0; index < this->candidates.size(); index++) {
                const Candidate &c = this->candidates[index];
                if (!(c.approx - c.error <= upper)) continue;
                this->candidate_support(c, sweep);
                const double weight = exact_weight(this->support, weights);
                if (weight < best) {
                    best = weight;
                    best_index = static_cast<int>(index);
                }
            }

            osd0_out.assign(this->n, 0);
            bits::for_each_bit(this->solution.data(), W, [&](int p) { osd0_out[this->pivots[p]] = 1; });
            osdw_out.assign(this->n, 0);
            if (best_index < 0) {
                osdw_out = osd0_out;
            } else {
                this->candidate_support(this->candidates[best_index], sweep);
                for (int c: this->support) osdw_out[c] = 1;
            }
            return true;
        }

    private:
        struct Candidate {
            double approx, error;
            int a, b; // combination sweep: non-pivot indices (b = -1 for singles); exhaustive: the subset in a
        };

        // structure of H
        bool built = false;
        uint64_t version = 0;
        int m = 0, n = 0, words = 1, rank = -1;
        std::vector<int> col_begin, col_rows;

        // elimination state: basis vectors and their expressions in pivots, indexed by leading row
        std::vector<Word> basis, comb;
        std::vector<uint8_t> has_leading;
        // the nonzero words of each basis vector (bit w stands for word w), mask_words per vector
        int mask_words = 1;
        std::vector<Word> nonzero_words;
        // the holders of a row without leading row: the basis vectors (bit r stands for the one with
        // leading row r) that have it; valid in the elimination numbered holders_stamp[row] only
        std::vector<Word> holders;
        std::vector<uint64_t> holders_stamp;
        uint64_t stamp = 0;
        // the column being inserted, zero outside the words in `touched`
        std::vector<Word> reduced, touched;
        std::vector<int> used_rows, vec_words;
        std::vector<int> pivots, non_pivots;
        std::vector<Word> vec, reduced_syndrome, solution, scratch, dependencies;

        // search state
        std::vector<double> delta;
        std::vector<Candidate> candidates;
        std::vector<int> support;

        static double exact_weight(std::vector<int> &columns, const std::vector<double> &weights) {
            std::sort(columns.begin(), columns.end());
            double weight = 0;
            for (int c: columns) weight += weights[c];
            return weight;
        }

        /** The pivots that reproduce `column` (which must lie in the span of the pivots). */
        void dependency(int column, Word *out) const {
            std::fill_n(out, this->words, 0);
            for (int k = this->col_begin[column]; k < this->col_begin[column + 1]; k++) {
                const int row = this->col_rows[k];
                if (this->has_leading[row])
                    bits::xor_into(out, &this->comb[static_cast<size_t>(row) * this->words], this->words);
            }
        }

        /** The columns of the candidate `c`, unsorted, in `support`. */
        void candidate_support(const Candidate &c, Sweep sweep) {
            const int W = this->words;
            std::copy_n(this->solution.data(), W, this->vec.data());
            this->support.clear();
            auto flip_non_pivot = [&](int i) {
                if (sweep == Sweep::COMBINATION && i >= static_cast<int>(this->dependencies.size()) / W) {
                    this->dependency(this->non_pivots[i], this->scratch.data());
                    bits::xor_into(this->vec.data(), this->scratch.data(), W);
                } else {
                    bits::xor_into(this->vec.data(), &this->dependencies[static_cast<size_t>(i) * W], W);
                }
                this->support.push_back(this->non_pivots[i]);
            };
            if (sweep == Sweep::COMBINATION) {
                flip_non_pivot(c.a);
                if (c.b >= 0) flip_non_pivot(c.b);
            } else {
                for (int i = 0; (c.a >> i) != 0; i++)
                    if ((c.a >> i) & 1) flip_non_pivot(i);
            }
            bits::for_each_bit(this->vec.data(), W, [&](int p) { this->support.push_back(this->pivots[p]); });
        }

        /**
         * Inserts the column into the basis. Returns whether it became a pivot (with pivot index
         * `new_pivot`); its leading row is then in `last_leading`.
         *
         * The basis vectors of sparse matrices are sparse, and so are the changes to them, so the work
         * goes by nonzero words and set bits, not by rows of the basis: a column is reduced by the
         * nonzero words of the basis vectors it meets, and a new basis vector is added to the basis
         * vectors that have its leading row, which the holders of that row list.
         */
        bool insert(int column, int new_pivot) {
            const int W = this->words, M = this->mask_words;
            bits::for_each_bit(this->touched.data(), M, [&](int w) { this->reduced[w] = 0; });
            std::fill_n(this->touched.data(), M, 0);
            this->used_rows.clear();
            for (int k = this->col_begin[column]; k < this->col_begin[column + 1]; k++) {
                const int row = this->col_rows[k];
                bits::flip(this->reduced.data(), row);
                this->touched[row >> 12] |= Word{1} << ((row >> 6) & 63);
                if (this->has_leading[row]) this->used_rows.push_back(row);
            }
            // the basis is fully reduced, so clearing the leading rows the column meets leaves a vector
            // that is zero on every leading row
            for (int row: this->used_rows) {
                const Word *v = &this->basis[static_cast<size_t>(row) * W];
                const Word *nonzero = &this->nonzero_words[static_cast<size_t>(row) * M];
                bits::for_each_bit(nonzero, M, [&](int w) { this->reduced[w] ^= v[w]; });
                for (int i = 0; i < M; i++) this->touched[i] |= nonzero[i];
            }
            int lane = -1; // the last nonzero word
            for (int i = M - 1; i >= 0 && lane < 0; i--) {
                for (Word x = this->touched[i]; x && lane < 0; x ^= Word{1} << bits::highest_bit(x)) {
                    const int w = 64 * i + bits::highest_bit(x);
                    if (this->reduced[w]) lane = w;
                }
            }
            if (lane < 0) return false;

            const int leading = 64 * lane + bits::highest_bit(this->reduced[lane]);
            // the expressions in pivots have no bits past the new pivot
            const int comb_words = bits::words_for(new_pivot + 1);
            Word *combination = &this->comb[static_cast<size_t>(leading) * W];
            std::fill_n(combination, W, 0);
            for (int row: this->used_rows)
                bits::xor_into(combination, &this->comb[static_cast<size_t>(row) * W], comb_words);
            bits::flip(combination, new_pivot);
            Word *v = &this->basis[static_cast<size_t>(leading) * W];
            std::copy_n(this->reduced.data(), W, v);
            Word *nonzero = &this->nonzero_words[static_cast<size_t>(leading) * M];
            std::fill_n(nonzero, M, 0);
            this->vec_words.clear();
            bits::for_each_bit(this->touched.data(), M, [&](int w) {
                if (!v[w]) return;
                bits::flip(nonzero, w);
                this->vec_words.push_back(w);
            });
            // keep the basis fully reduced: clear the new leading row from the basis vectors that have it,
            // its holders, by adding the new vector to them (only those with a higher leading row can
            // have it, so the holders start at word `lane`)
            const Word *cleared = this->holders_of(leading);
            for (int block = lane; block < W; block++) {
                for (Word x = cleared[block]; x; x &= x - 1) {
                    const int other = 64 * block + bits::lowest_bit(x);
                    Word *other_vector = &this->basis[static_cast<size_t>(other) * W];
                    Word *other_nonzero = &this->nonzero_words[static_cast<size_t>(other) * M];
                    for (int w: this->vec_words) {
                        other_vector[w] ^= v[w];
                        if (bits::test(other_nonzero, w) != (other_vector[w] != 0)) bits::flip(other_nonzero, w);
                    }
                    bits::xor_into(&this->comb[static_cast<size_t>(other) * W], combination, comb_words);
                }
            }
            // so the vectors cleared flip every other row of the new vector, which the new vector holds
            for (int w: this->vec_words) {
                for (Word x = v[w]; x; x &= x - 1) {
                    const int row = 64 * w + bits::lowest_bit(x);
                    if (row == leading) continue;
                    Word *h = this->holders_of(row);
                    bits::xor_into(h + lane, cleared + lane, W - lane);
                    bits::flip(h, leading);
                }
            }
            // no basis vector gets a leading row again: the holders of `leading` are no longer kept
            this->has_leading[leading] = 1;
            this->last_leading = leading;
            return true;
        }

        int last_leading = -1;

        /** The holders of `row`, a row without leading row (cleared at its first use in an elimination). */
        Word *holders_of(int row) {
            Word *h = &this->holders[static_cast<size_t>(row) * this->words];
            if (this->holders_stamp[row] != this->stamp) {
                this->holders_stamp[row] = this->stamp;
                std::fill_n(h, this->words, 0);
            }
            return h;
        }

        /**
         * Splits the columns, in `order`, into pivots and non-pivots. With a syndrome, also computes its
         * solution on the pivots (`solution`, in pivot space) and returns whether it exists. With
         * `stop_non_pivots` >= 0, elimination stops as soon as the syndrome lies in the span of the
         * pivots found so far (the solution is then already complete) and `stop_non_pivots` non-pivots
         * have been met: `pivots` and `non_pivots` are then the leading parts of the full split.
         */
        bool eliminate(const std::vector<int> &order, const std::vector<uint8_t> *syndrome, int stop_non_pivots) {
            const int W = this->words;
            std::fill(this->has_leading.begin(), this->has_leading.end(), 0);
            this->stamp++;
            this->pivots.clear();
            this->non_pivots.clear();
            std::fill(this->solution.begin(), this->solution.end(), 0);
            std::fill(this->reduced_syndrome.begin(), this->reduced_syndrome.end(), 0);
            bool solved = true;
            if (syndrome) {
                for (int r = 0; r < this->m; r++)
                    if ((*syndrome)[r]) bits::flip(this->reduced_syndrome.data(), r);
                solved = bits::is_zero(this->reduced_syndrome.data(), W);
            }
            // no more pivots once the rank of H is reached (before it is known: min(m, n))
            const int max_pivots = this->rank >= 0 ? this->rank : std::min(this->m, this->n);
            const bool stops = stop_non_pivots >= 0;
            for (int column: order) {
                if (stops && solved && static_cast<int>(this->non_pivots.size()) >= stop_non_pivots) break;
                if (static_cast<int>(this->pivots.size()) == max_pivots) {
                    // the reduced syndrome can no longer change
                    if (stops && !solved) break;
                    this->non_pivots.push_back(column);
                    continue;
                }
                const int new_pivot = static_cast<int>(this->pivots.size());
                if (!this->insert(column, new_pivot)) {
                    this->non_pivots.push_back(column);
                    continue;
                }
                this->pivots.push_back(column);
                if (syndrome && bits::test(this->reduced_syndrome.data(), this->last_leading)) {
                    // the new basis vector is zero on the earlier leading rows, so the reduced syndrome stays
                    // zero on all leading rows
                    bits::xor_into(this->reduced_syndrome.data(), &this->basis[static_cast<size_t>(this->last_leading) * W], W);
                    bits::xor_into(this->solution.data(), &this->comb[static_cast<size_t>(this->last_leading) * W], W);
                    solved = bits::is_zero(this->reduced_syndrome.data(), W);
                }
            }
            return bits::is_zero(this->reduced_syndrome.data(), W);
        }
    };

} // namespace ldpc::osd

#endif
