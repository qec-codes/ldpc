// sector_model.hpp
//
// SectorModel, the immutable model that the sector-passing decoders share: one
// undecomposed detector error model whose detectors are split into two sectors.
// It holds the two sector matrices, the links between them and everything else
// about the problem that does not depend on a shot.
//
// - The model is compiled once and every decoder and worker only reads it. A
//   decoder that takes other priors writes them into a copy of its own
//   (update_llrs). Only lane_words and lane_bytes use vector instructions, SSE2
//   where it is there.
// - A mechanism that touches both sectors stays one mechanism with a projection
//   in each. It is never dropped or split into two independent ones.
// - The rewrites of a sector matrix (sector_rewrite_plan.hpp) change only the
//   graph that BP runs on. The links, the lift and the proof always use the
//   original groups.
// - The constructor checks what it compiled (verify_identities()) and
//   throws on an inconsistent model.
//
// The mathematics and the terms are above SectorModel. LiftPlan, before it,
// turns a choice of groups in both sectors into a correction. What follows from
// the priors is computed in sector_priors.cpp.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_MODEL_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_MODEL_HPP

#include "../../../core/error.hpp"
#include "../../../core/platform.hpp"
#include "../../../utils/seed.hpp"
#include "sector_rewrite_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <utility>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace ldpc {

namespace sector_detail {

inline constexpr bool csr_end_matches(int end, std::size_t entries) noexcept {
    return end >= 0 && static_cast<std::size_t>(end) == entries;
}

// Exact feasibility lift over the parent/group incidence graph.
//
// Vertices are projection groups (X groups first, then Z groups) plus one
// free boundary vertex; every stochastic parent is an edge between its (at
// most two) group endpoints, with a missing endpoint attached to the free
// boundary. Given local group bits u and a seed parent vector h, the lift
// solves A f = u by flipping tree edges in reverse BFS order; non-tree edges
// keep their seed value. A component with no boundary endpoint whose root
// keeps residual 1 proves that no f exists (A f = u has no solution). This
// is a feasibility lift: the caller scores the result and
// competes it against other proven candidates. `lift` runs one lane on bytes;
// `lift_lanes` runs up to 16 lanes (shots or paths) on lane words, bit l of
// every word being lane l's byte, in one traversal of the same forest.
class LiftPlan {
public:
    struct Endpoints {
        int a = -1;
        int b = -1;
    };

    LiftPlan() = default;
    // `cost` (one entry per parent, or empty) is what grow() reads.
    LiftPlan(int groups, const std::vector<Endpoints>& endpoints, const std::vector<double>& cost = {})
        : groups_(groups), endpoints_(endpoints) {
        if (groups < 0 || groups >= std::numeric_limits<int>::max() - 1) {
            LDPC_THROW("sector lift: group count out of range");
        }
        const int boundary = groups_;
        std::vector<int> degree(static_cast<std::size_t>(groups_) + 1, 0);
        for (const Endpoints& e : endpoints_) {
            if (e.a < -1 || e.b < -1 || e.a >= boundary || e.b >= boundary ||
                (e.a == e.b && e.a >= 0)) {
                LDPC_THROW("sector lift: invalid projection endpoints");
            }
            if (e.a < 0 && e.b < 0) {
                continue;
            }
            ++degree[static_cast<std::size_t>(e.a < 0 ? boundary : e.a)];
            ++degree[static_cast<std::size_t>(e.b < 0 ? boundary : e.b)];
        }
        // CSR adjacency (vertex -> (neighbour, edge)) without per-vertex
        // vectors, so the plan is one contiguous immutable block.
        adj_ptr_.assign(static_cast<std::size_t>(groups_) + 2, 0);
        for (int v = 0; v <= groups_; ++v) {
            adj_ptr_[static_cast<std::size_t>(v) + 1] =
                adj_ptr_[static_cast<std::size_t>(v)] +
                degree[static_cast<std::size_t>(v)];
        }
        adj_vertex_.assign(static_cast<std::size_t>(adj_ptr_.back()), -1);
        adj_edge_.assign(static_cast<std::size_t>(adj_ptr_.back()), -1);
        std::vector<int> fill(adj_ptr_.begin(), adj_ptr_.end() - 1);
        for (std::size_t j = 0; j < endpoints_.size(); ++j) {
            Endpoints e = endpoints_[j];
            if (e.a < 0 && e.b < 0) {
                continue;
            }
            if (e.a < 0) e.a = boundary;
            if (e.b < 0) e.b = boundary;
            adj_vertex_[static_cast<std::size_t>(fill[static_cast<std::size_t>(e.a)])] = e.b;
            adj_edge_[static_cast<std::size_t>(fill[static_cast<std::size_t>(e.a)]++)] =
                static_cast<int>(j);
            adj_vertex_[static_cast<std::size_t>(fill[static_cast<std::size_t>(e.b)])] = e.a;
            adj_edge_[static_cast<std::size_t>(fill[static_cast<std::size_t>(e.b)]++)] =
                static_cast<int>(j);
        }
        grow(cost);
    }

    // The forest under the magnitudes of `cost` (one entry per parent, or empty: parent ids), written in place. A
    // vertex takes the cheapest of the edges from its BFS parent (ties by parent id), so of parallel parents (one pair
    // of endpoints) the tree holds the cheapest, and the vertices that one vertex finds follow in the order of those
    // edges. The last ones found, which no other vertex waits for, keep the order in which they were found.
    void grow(const std::vector<double>& cost);

    int groups() const noexcept { return groups_; }
    int parents() const noexcept { return static_cast<int>(endpoints_.size()); }
    int closed_components() const noexcept { return closed_components_; }
    // Immutable execution schedule shared with native device owners. The
    // forest and its canonical order remain compiled exactly once here.
    std::span<const Endpoints> endpoints() const noexcept { return endpoints_; }
    std::span<const int> tree_parents() const noexcept { return parent_; }
    std::span<const int> tree_edges() const noexcept { return parent_edge_; }
    std::span<const int> tree_order() const noexcept { return order_; }
    // Bottom-up heights of the existing forest; this never selects new edges.
    // Execution owners may bucket equal heights without retaining shot scratch.
    std::vector<int> tree_heights() const {
        std::vector<int> height(scratch_size(), 0);
        for (std::size_t k = order_.size(); k-- > 0;) {
            const int v = order_[k], parent = parent_[static_cast<std::size_t>(v)];
            if (parent >= 0)
                height[static_cast<std::size_t>(parent)] = std::max(
                    height[static_cast<std::size_t>(parent)], height[static_cast<std::size_t>(v)] + 1);
        }
        return height;
    }
    std::size_t scratch_size() const noexcept {
        return static_cast<std::size_t>(groups_) + 1;
    }

    // `local_bits` has `groups()` entries, `seed` / `output` have `parents()`
    // entries, `residual` has `scratch_size()` entries. Returns false when
    // A f = u has no solution; `output` is then unspecified. Every single-lane
    // candidate runs this, so the code starts on a cache line
    // (LDPC_ALIGN_FUNCTION): two copies, the seed's nonzero bytes (a zero
    // word of eight is skipped whole), the tree vertices, the closed roots.
    LDPC_ALIGN_FUNCTION(64)
    bool lift(const std::uint8_t* local_bits, const std::uint8_t* seed,
              std::uint8_t* output, std::uint8_t* residual) const noexcept {
        const std::size_t n = endpoints_.size();
        if (groups_) std::memcpy(residual, local_bits, static_cast<std::size_t>(groups_));
        residual[static_cast<std::size_t>(groups_)] = 0;
        if (n) std::memcpy(output, seed, n);
        const auto seeded = [&](std::size_t j) {
            if (endpoints_[j].a >= 0) residual[static_cast<std::size_t>(endpoints_[j].a)] ^= 1U;
            if (endpoints_[j].b >= 0) residual[static_cast<std::size_t>(endpoints_[j].b)] ^= 1U;
        };
        std::size_t j = 0;
        for (; j + 8 <= n; j += 8) {
            std::uint64_t word;
            std::memcpy(&word, seed + j, sizeof(word));
            if (!word) continue;
            for (std::size_t i = j; i < j + 8; ++i)
                if (seed[i]) seeded(i);
        }
        for (; j < n; ++j)
            if (seed[j]) seeded(j);
        // A vertex's residual is never read after it runs (its children ran
        // before it), so it is left as it is.
        for (const int v : steps_) {
            const std::size_t vi = static_cast<std::size_t>(v);
            if (residual[vi]) {
                output[static_cast<std::size_t>(parent_edge_[vi])] ^= 1U;
                residual[static_cast<std::size_t>(parent_[vi])] ^= 1U;
            }
        }
        for (const int root : closed_roots_)
            if (residual[static_cast<std::size_t>(root)]) return false;
        return true;
    }

    // `lift` over lane words: `local_words` has `groups()` words, `seed` /
    // `output` `parents()` words, `residual` `scratch_size()` words. Returns the
    // lanes with no solution (a closed root keeping residual 1 in that lane);
    // their `output` bits are unspecified, and every other lane's bits equal
    // `lift`'s bytes for that lane's local bits and seed. The XORs are per bit,
    // so one traversal serves every lane and no lane reads another.
    LDPC_ALIGN_FUNCTION(64)
    std::uint16_t lift_lanes(const std::uint16_t* local_words, const std::uint16_t* seed,
                             std::uint16_t* output, std::uint16_t* residual) const noexcept {
        for (int g = 0; g < groups_; ++g) {
            residual[static_cast<std::size_t>(g)] = local_words[static_cast<std::size_t>(g)];
        }
        residual[static_cast<std::size_t>(groups_)] = 0;
        // The seed words are mostly zero: they are copied whole and read four a 64-bit word, a zero word skipped
        // (the XORs are order-free, so the residuals are those of the word-by-word pass).
        const std::size_t n = endpoints_.size();
        if (n) std::memcpy(output, seed, n * sizeof(std::uint16_t));
        const auto seeded = [&](std::size_t j) {
            const std::uint16_t bits = seed[j];
            if (bits) {
                // a missing endpoint is the free boundary, whose residual is never read
                const Endpoints e = endpoints_[j];
                residual[static_cast<std::size_t>(e.a < 0 ? groups_ : e.a)] ^= bits;
                residual[static_cast<std::size_t>(e.b < 0 ? groups_ : e.b)] ^= bits;
            }
        };
        std::size_t j = 0;
        for (; j + 4 <= n; j += 4) {
            std::uint64_t quad;
            std::memcpy(&quad, seed + j, sizeof(quad));
            if (quad == 0) continue;
            seeded(j); seeded(j + 1); seeded(j + 2); seeded(j + 3);
        }
        for (; j < n; ++j) seeded(j);
        std::uint16_t infeasible = 0;
        for (std::size_t k = order_.size(); k-- > 0;) {
            const int v = order_[k];
            if (v == groups_) {
                continue;  // free boundary: no constraint
            }
            const std::size_t vi = static_cast<std::size_t>(v);
            const std::uint16_t bits = residual[vi];
            // Most residual words are zero, and a zero word moves nothing (neither XOR below, nor a root's OR):
            // skipped, so its two read-modify-writes do not sit in the store-forwarding chain of the tree walk.
            if (bits == 0) continue;
            if (parent_[vi] < 0) {
                infeasible = static_cast<std::uint16_t>(infeasible | bits);
            } else {
                output[static_cast<std::size_t>(parent_edge_[vi])] ^= bits;
                residual[static_cast<std::size_t>(parent_[vi])] ^= bits;
            }
        }
        return infeasible;
    }

private:
    int groups_ = 0;
    int closed_components_ = 0;
    std::vector<Endpoints> endpoints_;
    std::vector<int> adj_ptr_, adj_vertex_, adj_edge_;
    std::vector<int> parent_, parent_edge_, order_;
    std::vector<int> steps_, closed_roots_;
};

// One lane word of `lift_lanes` from `width` (at most 16) consecutive 0/1
// lane bytes: bit l is bit 0 of byte l. On little-endian hosts eight bytes
// pack per multiply (bit 0 of byte i lands in bit 56 + i).
inline std::uint16_t lane_word(const std::uint8_t* bytes, int width) noexcept {
    std::uint32_t word = 0;
    int l = 0;
    if constexpr (std::endian::native == std::endian::little) {
        for (; l + 8 <= width; l += 8) {
            std::uint64_t x;
            std::memcpy(&x, bytes + l, sizeof(x));
            word |= static_cast<std::uint32_t>(((x & 0x0101010101010101ULL) * 0x0102040810204080ULL) >> 56) << l;
        }
    }
    for (; l < width; ++l) word |= static_cast<std::uint32_t>(bytes[l] & 1U) << l;
    return static_cast<std::uint16_t>(word);
}

// `count` lane words from consecutive rows of `width` 0/1 lane bytes (lane_word of each row). At eight lanes on
// x86 two rows are one 16-byte load: bit 0 of each byte moved to its top bit and read as a byte mask.
inline void lane_words(const std::uint8_t* bytes, int count, int width, std::uint16_t* words) noexcept {
    int a = 0;
#if defined(__SSE2__)
    if (width == 8) {
        for (; a + 1 < count; a += 2) {
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes + static_cast<std::size_t>(a) * 8U));
            const unsigned m = static_cast<unsigned>(_mm_movemask_epi8(_mm_slli_epi16(x, 7)));
            words[a] = static_cast<std::uint16_t>(m & 0xFFU);
            words[a + 1] = static_cast<std::uint16_t>(m >> 8);
        }
    } else if (width == 16) {
        // sixteen lanes (the AVX-512 tile): a row is the whole load, and its byte mask the word
        for (; a < count; ++a) {
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes + static_cast<std::size_t>(a) * 16U));
            words[a] = static_cast<std::uint16_t>(_mm_movemask_epi8(_mm_slli_epi16(x, 7)));
        }
    }
#endif
    for (; a < count; ++a)
        words[a] = lane_word(bytes + static_cast<std::size_t>(a) * static_cast<std::size_t>(width), width);
}

// The inverse for one lane: byte j is bit `lane` of words[j]. SSE2 shifts that bit
// down in 16-bit lanes; the other body masks it.
inline void lane_bytes(const std::uint16_t* words, std::size_t n, int lane, std::uint8_t* bytes) noexcept {
#if defined(__SSE2__)
    {
        // sixteen words a step: the lane's bit shifted to bit 0, masked, and the words packed to bytes
        const __m128i count = _mm_cvtsi32_si128(lane), one = _mm_set1_epi16(1);
        std::size_t j = 0;
        for (; j + 16 <= n; j += 16) {
            const __m128i lo = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(words + j)), count), one);
            const __m128i hi = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(words + j + 8)), count), one);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(bytes + j), _mm_packus_epi16(lo, hi));
        }
        for (; j < n; ++j) bytes[j] = static_cast<std::uint8_t>((words[j] >> lane) & 1U);
        return;
    }
#endif
    // Lane 0 is the low bit itself, which vectorises without the mask.
    if (lane == 0) {
        for (std::size_t j = 0; j < n; ++j) bytes[j] = static_cast<std::uint8_t>(words[j] & 1U);
        return;
    }
    const std::uint16_t bit = static_cast<std::uint16_t>(1U << lane);
    for (std::size_t j = 0; j < n; ++j) bytes[j] = static_cast<std::uint8_t>((words[j] & bit) != 0);
}

}  // namespace sector_detail

// The raw model handed to the compiler. Detector / observable targets are
// arbitrary (duplicates fold modulo two); probabilities are in [0, 1].
struct SectorModelInput {
    int detector_count = 0;
    int observable_count = 0;
    std::vector<std::uint8_t> detector_sector;  // 0 = X-check sector, 1 = Z-check sector
    std::vector<int> parent_det_ptr;
    std::vector<int> parent_det_ind;
    std::vector<int> parent_obs_ptr;
    std::vector<int> parent_obs_ind;
    std::vector<double> probabilities;
    // A window's: the sector its enclosing model's observables factor
    // through, which the window's own truncated rows cannot show; -2 when
    // they split over both sectors (a named logical_support then refuses as
    // on the enclosing model). -1 infers.
    int logical_sector = -1;
};

// A parent is one mechanism of the detector error model, f its bit. The
// detectors are split into the sectors 0 (X) and 1 (Z), and every parent
// projects its detectors onto each. A group is the set of parents with the same
// non-empty projection in a sector, and u its parity. The model is
//
//     P(f, u_X, u_Z | s) ~ prod_j P_j(f_j)
//                         prod_(s,a) [u_{s,a} = XOR_{j in G_{s,a}} f_j]
//                         prod_s     [Hbar_s u_s = s_s]
//
// where G_{s,a} is group a of sector s, and Hbar_s, the matrix of the sector,
// has one column a group. With A_s the incidence of parents and groups, H_s =
// Hbar_s A_s exactly. A parent is in at most one group a sector, so N parents
// have at most 2N links, whatever their number of detectors. With
// SectorDecomposition::Parent every parent is a group of its own.
//
// What is compiled:
//
// - the parents, with repeated targets folded modulo two; those of probability
//   0 or 1 become fixed shifts of the syndrome and the observables;
// - Hbar_s by rows and by columns, the parents of each group and the group of
//   each parent;
// - the parents of each detector and observable, for the proof against the
//   original syndrome and for the logical output;
// - the lifts from groups to parents, and the bound that unique_optimum() needs
//   to certify a correction without a search.
class SectorModel {
public:
    struct Census {
        int input_parents = 0;
        int stochastic_parents = 0;
        int fixed_one_parents = 0;
        int fixed_zero_parents = 0;
        int detector_silent_parents = 0;
        int mixed_parents = 0;
        int x_only_parents = 0;
        int z_only_parents = 0;
        int interface_incidences = 0;
        int negative_llr_parents = 0;
        int lift_closed_components = 0;
        int full_nnz = 0;
        int multi_parent_groups = 0;
        int max_group_size = 0;
    };

    explicit SectorModel(const SectorModelInput& in,
                         SectorDecomposition decomposition = SectorDecomposition::Compact,
                         const SectorRewriteOptions& rewrites = {})
        : decomposition_(decomposition) {
        if (decomposition != SectorDecomposition::Compact && decomposition != SectorDecomposition::Parent) {
            LDPC_THROW("sector model: unknown decomposition");
        }
        compile(in);
        for (int s = 0; s < 2; ++s) {
            rewrites_[s] = sector_detail::SectorRewritePlan(sectors_[s], rewrites);
        }
        prepare_near();
        prepare_priors();
    }

    // The model of `from`'s parents with other probabilities, one for each input parent: equal to compiling those parents
    // anew. The parents at 0 and those at 1 have to be the same as in `from` (keeps_fixed_parents), because all that is
    // copied rests on them. The llrs and what follows from them are computed.
    SectorModel(const SectorModel& from, std::span<const double> probabilities) : SectorModel(from) {
        if (!keeps_fixed_parents(probabilities)) LDPC_THROW("sector model: the probabilities change the fixed parents");
        for (std::size_t j = 0; j < llr_.size(); ++j)
            llr_[j] = prior_llr(probabilities[static_cast<std::size_t>(original_index_[j])]);
        prepare_priors();
    }

    // Other priors in place, without a check: `llrs` holds log((1 - p) / p) for each input parent. As many are read as
    // both sides hold, NaN and every value beyond +-kLlrBound as the bound, and a value below `least` as `least`. A
    // parent at probability 0 or 1 stays there.
    static constexpr double kLlrBound = 690.0;
    template <typename Real>
    void update_llrs(std::span<const Real> llrs, double least = -kLlrBound);
    // Whether `probabilities`, one for each input parent, are 0 and 1 where this model's parents are at 0 and at 1, and
    // lie between them for every other parent.
    bool keeps_fixed_parents(std::span<const double> probabilities) const noexcept {
        if (probabilities.size() != fixed_bits_.size()) return false;
        std::size_t k = 0;  // original_index_ ascends
        for (std::size_t j = 0; j < probabilities.size(); ++j) {
            const double p = probabilities[j];
            if (k < original_index_.size() && static_cast<std::size_t>(original_index_[k]) == j) {
                if (!(p > 0.0 && p < 1.0)) return false;
                ++k;
            } else if (p != (fixed_bits_[j] ? 1.0 : 0.0)) {
                return false;
            }
        }
        return true;
    }

private:
    // log1p(-p) - log(p): negative for p > 1/2, never clamped.
    static double prior_llr(double p) noexcept { return std::log1p(-p) - std::log(p); }
    // Everything that follows from the llrs, written in place.
    void prepare_priors();
    // Per detector the detectors above it that share a parent with it, one bit each, and for each the parents on both.
    void prepare_near();

public:
    int detector_count() const noexcept { return detector_count_; }
    // The largest model, by detector count, on which a decoder arms the unique-optimum exit (SectorDecoder::
    // unique_exit_). One check a shot costs more on a large model than the shots it certifies return.
    static constexpr int kUniqueExitMaxDetectors = 252;
    // Whether the check is cheap enough to save one path alone, as it does beside commit_votes: few parents join two detectors.
    bool optimum_check_is_light() const noexcept { return near_parent_ind_.size() <= 128U * near_.size(); }
    static constexpr std::size_t kNearWords = (kUniqueExitMaxDetectors + 63) / 64;
    // The part of its detectors a shot fires on average under the priors, those above one half taken as their
    // complements: a detector fires with probability (1 - prod_j (1 - 2 p_j)) / 2 over its parents j, and 1 - 2 p =
    // tanh(lambda / 2). Each call computes it.
    double fired_fraction() const;
    int observable_count() const noexcept { return observable_count_; }
    int input_parent_count() const noexcept { return input_parents_; }
    int parent_count() const noexcept { return static_cast<int>(llr_.size()); }
    int group_count() const noexcept { return sectors_[0].columns + sectors_[1].columns; }

    const std::vector<double>& llr() const noexcept { return llr_; }
    const std::vector<int>& original_index() const noexcept { return original_index_; }
    const std::vector<std::uint8_t>& fixed_bits() const noexcept { return fixed_bits_; }
    const std::vector<std::uint8_t>& syndrome_shift() const noexcept { return syndrome_shift_; }
    const std::vector<std::uint8_t>& logical_shift() const noexcept { return logical_shift_; }
    const std::vector<std::uint8_t>& detector_sector() const noexcept { return detector_sector_; }
    // Each detector's row in its sector.
    const std::vector<int>& row_of_detector() const noexcept { return row_of_detector_; }
    const SectorGraph& sector(int s) const noexcept { return sectors_[static_cast<std::size_t>(s)]; }
    SectorDecomposition decomposition() const noexcept { return decomposition_; }
    int logical_sector() const noexcept { return logical_sector_; }
    const SectorGraph& local_graph(int s) const noexcept {
        return rewrites_[s].active() ? rewrites_[s].graph() : sectors_[s];
    }
    const sector_detail::SectorRewritePlan& rewrite_plan(int s) const noexcept { return rewrites_[s]; }
    // Gather the original shifted detector syndrome before the exact basis
    // transform. Word may be one bit per byte or a packed lane mask.
    template <typename Word>
    void initialise_local_syndrome(int s, const Word* detector_masks, Word* local_masks) const noexcept {
        const SectorGraph& g = sectors_[s];
        for (int r = 0; r < g.rows; ++r) local_masks[r] = detector_masks[g.detector_of_row[static_cast<std::size_t>(r)]];
        rewrites_[s].transform_syndrome(local_masks, local_masks);
    }
    // parent -> group in sector s, or -1 when the parent has no support there.
    const std::vector<int>& group_of(int s) const noexcept { return group_of_[static_cast<std::size_t>(s)]; }
    const std::vector<int>& det_parent_ptr() const noexcept { return det_parent_ptr_; }
    const std::vector<int>& det_parent_ind() const noexcept { return det_parent_ind_; }
    const std::vector<int>& obs_parent_ptr() const noexcept { return obs_parent_ptr_; }
    const std::vector<int>& obs_parent_ind() const noexcept { return obs_parent_ind_; }
    // The full detectors x parents matrix as a parent -> detector CSR
    // (the column view the full-matrix fallback needs and the candidate
    // proof scatters the nonzero parents' lane masks through).
    const std::vector<int>& parent_det_ptr() const noexcept { return parent_det_ptr_; }
    const std::vector<int>& parent_det_ind() const noexcept { return parent_det_ind_; }
    const std::vector<int>& parent_obs_ptr() const noexcept { return parent_obs_ptr_; }
    const std::vector<int>& parent_obs_ind() const noexcept { return parent_obs_ind_; }
    const sector_detail::LiftPlan& lift() const noexcept { return lift_; }
    const Census& census() const noexcept { return census_; }
    // Whether unique_optimum can certify a correction at all: every prior is below one half.
    bool certifies_optimum() const noexcept { return optimum_cost_bound_ > 0.0; }
    bool any_negative_llr() const noexcept { return census_.negative_llr_parents != 0; }

    // Original-syndrome proof: H f XOR shift == s over the stochastic parents.
    bool verify_syndrome(const std::uint8_t* f, const std::uint8_t* s) const noexcept {
        for (int d = 0; d < detector_count_; ++d) {
            std::uint8_t acc = syndrome_shift_[static_cast<std::size_t>(d)];
            for (int p = det_parent_ptr_[static_cast<std::size_t>(d)];
                 p < det_parent_ptr_[static_cast<std::size_t>(d) + 1]; ++p) {
                acc ^= f[static_cast<std::size_t>(det_parent_ind_[static_cast<std::size_t>(p)])];
            }
            if ((acc & 1U) != (s[static_cast<std::size_t>(d)] & 1U)) {
                return false;
            }
        }
        return true;
    }

    // Logical projection of a stochastic parent vector, including the fixed
    // logical offset of the deterministic parents.
    void project_logicals(const std::uint8_t* f, std::uint8_t* out) const noexcept {
        for (int o = 0; o < observable_count_; ++o) {
            std::uint8_t acc = logical_shift_[static_cast<std::size_t>(o)];
            for (int p = obs_parent_ptr_[static_cast<std::size_t>(o)];
                 p < obs_parent_ptr_[static_cast<std::size_t>(o) + 1]; ++p) {
                acc ^= f[static_cast<std::size_t>(obs_parent_ind_[static_cast<std::size_t>(p)])];
            }
            out[static_cast<std::size_t>(o)] = acc & 1U;
        }
    }

    // Expand a stochastic parent vector into the input parent index space,
    // with the deterministic parents at their fixed values.
    void expand_to_input(const std::uint8_t* f, std::uint8_t* out) const noexcept {
        for (int j = 0; j < input_parents_; ++j) {
            out[static_cast<std::size_t>(j)] = fixed_bits_[static_cast<std::size_t>(j)];
        }
        for (std::size_t k = 0; k < original_index_.size(); ++k) {
            out[static_cast<std::size_t>(original_index_[k])] = f[k];
        }
    }

    // The canonical minimum-weight lift f of the set groups u of sector s, as the parents whose flips give it from
    // zero: f0 = [lambda < 0] with, in each group whose f0 parity differs from u_a, the group's cheapest member
    // flipped. Groups are disjoint and non-empty, so A_s f = u_s always holds; when Hbar_s u_s = s_s, H_s f = s_s,
    // and when the observables factor through sector s, L f = Lbar u_s.
    template <typename Flip>
    void canonical_lift(int s, std::span<const int> groups, const Flip& flip) const {
        for (std::size_t j = 0; any_negative_llr() && j < canonical_f0_.size(); ++j)
            if (canonical_f0_[j]) flip(static_cast<int>(j));
        for (std::size_t a = 0; any_negative_llr() && a < canonical_parity_[s].size(); ++a)
            if (canonical_parity_[s][a]) flip(canonical_member_[s][a]);
        for (const int a : groups) flip(canonical_member_[s][static_cast<std::size_t>(a)]);
    }
    // The lift's tables, for a device copy: per sector-s group its f0 parity and cheapest member.
    const std::vector<std::uint8_t>& canonical_parity(int s) const noexcept { return canonical_parity_[s]; }
    const std::vector<int>& canonical_member(int s) const noexcept { return canonical_member_[s]; }

    // Configuration cost J(f) = sum_j lambda_j f_j in a fixed ascending-parent
    // order in double. Differs from the physical NLL by a common constant. A
    // zero word of eight bytes adds nothing and is skipped whole.
    double configuration_cost(const std::uint8_t* f) const noexcept {
        double cost = 0.0;
        const std::size_t n = llr_.size();
        std::size_t j = 0;
        for (; j + 8 <= n; j += 8) {
            std::uint64_t word;
            std::memcpy(&word, f + j, sizeof(word));
            if (!word) continue;
            for (std::size_t i = j; i < j + 8; ++i)
                if (f[i]) cost += llr_[i];
        }
        for (; j < n; ++j)
            if (f[j]) cost += llr_[j];
        return cost;
    }

    // The unique-optimum certificate: whether f, a correction of the shifted syndrome `shifted` whose
    // configuration_cost is `cost`, is provably the one correction of least configuration_cost, every other one
    // scoring strictly more in that double sum. With E the parents of f and F the fired detectors it needs
    //   1. every fired detector on exactly one parent of E, and every parent of E on a fired detector;
    //   2. a split y >= 0 of each E parent's cost over its fired detectors (equally, or else in proportion to
    //      each detector's cheapest other parent) under which every other parent touching F sums to at most
    //      (1 - kOptimumMargin) times its own cost.
    // By weak duality of the covering relaxation every correction x costs at least sum(y) = J(E), and beyond it
    // at least the margin share of its parents outside E, of which a correction other than E has one (1 leaves
    // each E parent a fired detector no other E parent covers). `cost` below optimum_cost_bound_ makes that
    // margin outweigh the rounding of y and of both fixed-order sums, so no tie or rounding can rank another
    // correction first. When a prior is at or above one half the bound is zero and the gate's sign test refuses
    // every correction, the negative-cost ones included: nothing certifies.
    // `parents` lists E and `fired` F, both ascending; `y` is caller scratch of detector_count() entries. No search and
    // no pass over all detectors or parents: 1 from E's parents, then per split 2 at each fired detector for its cheapest
    // other parent, which settles every parent on one fired detector, and last the parents on two or more, found through
    // the tables of the detectors near a fired one. A model of more than kUniqueExitMaxDetectors detectors has none of
    // these tables and certifies nothing.
    bool unique_optimum(const std::uint8_t* shifted, double cost, std::span<const int> parents,
                        std::span<const int> fired, double* y) const noexcept {
        // A partition holds no more parents than fired detectors.
        if (!(0.0 <= cost && cost < optimum_cost_bound_) || parents.size() > fired.size() ||
            detector_count_ > kUniqueExitMaxDetectors)
            return false;
        const auto at = [](const std::vector<int>& v, int i) { return v[static_cast<std::size_t>(i)]; };
        const auto lit = [&](int d) { return (shifted[d] & 1U) != 0U; };
        // The cheapest parent on d other than j, or infinity for none: the first or the second of d's two
        // cheapest (other_parent_ is the first's index), the same double as the minimum over d's other parents.
        const auto cheapest_other = [&](int d, int j) {
            const auto i = 2 * static_cast<std::size_t>(d);
            return j != other_parent_[static_cast<std::size_t>(d)] ? other_cost_[i] : other_cost_[i + 1];
        };
        // 1. y counts E's parents on each fired detector.
        for (const int d : fired) y[d] = 0.0;
        for (const int j : parents) {
            bool touches = false;
            for (int t = at(parent_det_ptr_, j); t < at(parent_det_ptr_, j + 1); ++t) {
                const int e = at(parent_det_ind_, t);
                if (lit(e)) {
                    y[e] += 1.0;
                    touches = true;
                }
            }
            if (!touches) return false;
        }
        std::array<std::uint64_t, kNearWords> lit_words{};
        for (const int d : fired) {
            if (y[d] != 1.0) return false;
            lit_words[static_cast<std::size_t>(d / 64)] |= std::uint64_t{1} << (d % 64);
        }
        for (int split = 0; split < 2; ++split) {
            // 2, first at each fired detector against its cheapest other parent, which E does not hold: that
            // parent's sum adds y[e] to non-negative terms, so it can only be larger.
            bool holds = true;
            for (const int j : parents) {
                int k = 0;
                double total = 0.0;
                for (int t = at(parent_det_ptr_, j); t < at(parent_det_ptr_, j + 1); ++t) {
                    const int e = at(parent_det_ind_, t);
                    if (!lit(e)) continue;
                    ++k;
                    if (split) {
                        const double c = cheapest_other(e, j);
                        total += std::isfinite(c) ? c : llr_[static_cast<std::size_t>(j)];
                    }
                }
                const double c = llr_[static_cast<std::size_t>(j)];
                for (int t = at(parent_det_ptr_, j); t < at(parent_det_ptr_, j + 1) && holds; ++t) {
                    const int e = at(parent_det_ind_, t);
                    if (!lit(e)) continue;
                    const double other = cheapest_other(e, j);
                    y[e] = split ? c * (std::isfinite(other) ? other : c) / total : c / k;
                    holds = !std::isfinite(other) || y[e] <= other * (1.0 - kOptimumMargin);
                }
                if (!holds) break;
            }
            // Another parent on one fired detector costs no less than the cheapest one there. The rest are on two or more.
            const auto below = [&](int n) {
                for (int p = at(near_parent_ptr_, n); p < at(near_parent_ptr_, n + 1); ++p) {
                    const int q = at(near_parent_ind_, p);
                    double sum = 0.0;
                    for (int t = at(parent_det_ptr_, q); t < at(parent_det_ptr_, q + 1); ++t) {
                        const int e = at(parent_det_ind_, t);
                        if (lit(e)) sum += y[e];
                    }
                    if (!(sum <= llr_[static_cast<std::size_t>(q)] * (1.0 - kOptimumMargin)) &&
                        !std::binary_search(parents.begin(), parents.end(), q))
                        return false;
                }
                return true;
            };
            for (std::size_t i = 0; i < fired.size() && holds; ++i) {
                const auto& near = near_[static_cast<std::size_t>(fired[i])];
                int n = at(near_ptr_, fired[i]);  // the entry of the word's lowest detector
                for (std::size_t w = 0; w < kNearWords && holds; n += std::popcount(near[w++]))
                    for (std::uint64_t both = near[w] & lit_words[w]; both && holds; both &= both - 1U)
                        holds = below(n + std::popcount(near[w] & ((both & (~both + 1U)) - 1U)));
            }
            if (holds) return true;
        }
        return false;
    }

private:
    // The certificate's relative margin (unique_optimum).
    static constexpr double kOptimumMargin = 0x1p-20;

    void compile(const SectorModelInput& in);
    void verify_identities() const;

    int detector_count_ = 0;
    int observable_count_ = 0;
    int input_parents_ = 0;
    std::vector<std::uint8_t> detector_sector_;
    std::vector<int> row_of_detector_;
    std::vector<double> llr_;
    std::vector<int> original_index_;
    std::vector<std::uint8_t> fixed_bits_;
    std::vector<std::uint8_t> syndrome_shift_;
    std::vector<std::uint8_t> logical_shift_;
    std::vector<int> parent_det_ptr_, parent_det_ind_;
    std::vector<int> parent_obs_ptr_, parent_obs_ind_;
    std::vector<int> det_parent_ptr_, det_parent_ind_;
    std::vector<int> obs_parent_ptr_, obs_parent_ind_;
    SectorGraph sectors_[2];
    SectorDecomposition decomposition_ = SectorDecomposition::Compact;
    int logical_sector_ = -1;
    sector_detail::SectorRewritePlan rewrites_[2];
    std::vector<int> group_of_[2];
    sector_detail::LiftPlan lift_;
    std::vector<std::uint8_t> canonical_f0_, canonical_parity_[2];
    std::vector<int> canonical_member_[2];
    double optimum_cost_bound_ = 0.0;
    std::vector<double> other_cost_;  // unique_optimum: two a detector (prepare_priors)
    std::vector<int> other_parent_;
    // unique_optimum (prepare_near): [detector] the bits of the near ones and the first one's entry in the lists.
    std::vector<std::array<std::uint64_t, kNearWords>> near_;
    std::vector<int> near_ptr_, near_parent_ptr_, near_parent_ind_;
    Census census_;
};

inline void SectorModel::compile(const SectorModelInput& in) {
    if (in.detector_count < 0 || in.observable_count < 0) {
        LDPC_THROW("sector model: negative dimension");
    }
    detector_count_ = in.detector_count;
    observable_count_ = in.observable_count;
    if (in.logical_sector < -2 || in.logical_sector > 1) LDPC_THROW("sector model: logical_sector must be -2, -1, 0 or 1");
    logical_sector_ = in.logical_sector;
    if (in.detector_sector.size() != static_cast<std::size_t>(detector_count_)) {
        LDPC_THROW("sector model: detector_sector must label every detector");
    }
    for (std::uint8_t label : in.detector_sector) {
        if (label > 1U) {
            LDPC_THROW("sector model: detector_sector labels must be 0 (X) or 1 (Z)");
        }
    }
    detector_sector_ = in.detector_sector;
    const std::size_t n_in = in.probabilities.size();
    if (n_in > static_cast<std::size_t>(std::numeric_limits<int>::max() / 4)) {
        LDPC_THROW("sector model: too many parents");
    }
    input_parents_ = static_cast<int>(n_in);
    if (in.parent_det_ptr.size() != n_in + 1 || in.parent_obs_ptr.size() != n_in + 1 ||
        in.parent_det_ptr.front() != 0 || in.parent_obs_ptr.front() != 0 ||
        !sector_detail::csr_end_matches(in.parent_det_ptr.back(), in.parent_det_ind.size()) ||
        !sector_detail::csr_end_matches(in.parent_obs_ptr.back(), in.parent_obs_ind.size())) {
        LDPC_THROW("sector model: parent CSR pointers are malformed");
    }
    for (std::size_t j = 0; j < n_in; ++j) {
        if (in.parent_det_ptr[j + 1] < in.parent_det_ptr[j] ||
            in.parent_obs_ptr[j + 1] < in.parent_obs_ptr[j]) {
            LDPC_THROW("sector model: parent CSR pointers must be non-decreasing");
        }
    }

    // 1. Canonical XOR-reduced parent records and deterministic parents.
    fixed_bits_.assign(n_in, 0U);
    syndrome_shift_.assign(static_cast<std::size_t>(detector_count_), 0U);
    logical_shift_.assign(static_cast<std::size_t>(observable_count_), 0U);
    std::vector<std::vector<int>> dets(n_in), obs(n_in);
    std::vector<std::uint8_t> det_mark(static_cast<std::size_t>(detector_count_), 0U);
    std::vector<std::uint8_t> obs_mark(static_cast<std::size_t>(observable_count_), 0U);
    census_ = Census{};
    census_.input_parents = input_parents_;
    for (std::size_t j = 0; j < n_in; ++j) {
        const double p = in.probabilities[j];
        if (!std::isfinite(p) || p < 0.0 || p > 1.0) {
            LDPC_THROW("sector model: probability outside [0, 1]");
        }
        for (int k = in.parent_det_ptr[j]; k < in.parent_det_ptr[j + 1]; ++k) {
            const int d = in.parent_det_ind[static_cast<std::size_t>(k)];
            if (d < 0 || d >= detector_count_) {
                LDPC_THROW("sector model: detector target out of range");
            }
            det_mark[static_cast<std::size_t>(d)] ^= 1U;
        }
        for (int k = in.parent_det_ptr[j]; k < in.parent_det_ptr[j + 1]; ++k) {
            const int d = in.parent_det_ind[static_cast<std::size_t>(k)];
            if (det_mark[static_cast<std::size_t>(d)]) {
                dets[j].push_back(d);
                det_mark[static_cast<std::size_t>(d)] = 0U;
            }
        }
        std::sort(dets[j].begin(), dets[j].end());
        for (int k = in.parent_obs_ptr[j]; k < in.parent_obs_ptr[j + 1]; ++k) {
            const int o = in.parent_obs_ind[static_cast<std::size_t>(k)];
            if (o < 0 || o >= observable_count_) {
                LDPC_THROW("sector model: observable target out of range");
            }
            obs_mark[static_cast<std::size_t>(o)] ^= 1U;
        }
        for (int k = in.parent_obs_ptr[j]; k < in.parent_obs_ptr[j + 1]; ++k) {
            const int o = in.parent_obs_ind[static_cast<std::size_t>(k)];
            if (obs_mark[static_cast<std::size_t>(o)]) {
                obs[j].push_back(o);
                obs_mark[static_cast<std::size_t>(o)] = 0U;
            }
        }
        std::sort(obs[j].begin(), obs[j].end());
        if (p == 1.0) {
            fixed_bits_[j] = 1U;
            ++census_.fixed_one_parents;
            for (int d : dets[j]) syndrome_shift_[static_cast<std::size_t>(d)] ^= 1U;
            for (int o : obs[j]) logical_shift_[static_cast<std::size_t>(o)] ^= 1U;
        } else if (p == 0.0) {
            ++census_.fixed_zero_parents;
        } else {
            original_index_.push_back(static_cast<int>(j));
            llr_.push_back(prior_llr(p));
        }
    }
    const int n = parent_count();
    census_.stochastic_parents = n;

    // 2. Stochastic parent CSRs (parent -> detector / observable) and the
    //    transposes used by the proof and the projection.
    parent_det_ptr_.assign(static_cast<std::size_t>(n) + 1, 0);
    parent_obs_ptr_.assign(static_cast<std::size_t>(n) + 1, 0);
    for (int j = 0; j < n; ++j) {
        const std::size_t src = static_cast<std::size_t>(original_index_[static_cast<std::size_t>(j)]);
        parent_det_ptr_[static_cast<std::size_t>(j) + 1] =
            parent_det_ptr_[static_cast<std::size_t>(j)] + static_cast<int>(dets[src].size());
        parent_obs_ptr_[static_cast<std::size_t>(j) + 1] =
            parent_obs_ptr_[static_cast<std::size_t>(j)] + static_cast<int>(obs[src].size());
    }
    parent_det_ind_.reserve(static_cast<std::size_t>(parent_det_ptr_.back()));
    parent_obs_ind_.reserve(static_cast<std::size_t>(parent_obs_ptr_.back()));
    for (int j = 0; j < n; ++j) {
        const std::size_t src = static_cast<std::size_t>(original_index_[static_cast<std::size_t>(j)]);
        parent_det_ind_.insert(parent_det_ind_.end(), dets[src].begin(), dets[src].end());
        parent_obs_ind_.insert(parent_obs_ind_.end(), obs[src].begin(), obs[src].end());
    }
    census_.full_nnz = static_cast<int>(parent_det_ind_.size());
    {
        det_parent_ptr_.assign(static_cast<std::size_t>(detector_count_) + 1, 0);
        for (int d : parent_det_ind_) ++det_parent_ptr_[static_cast<std::size_t>(d) + 1];
        for (int d = 0; d < detector_count_; ++d) {
            det_parent_ptr_[static_cast<std::size_t>(d) + 1] += det_parent_ptr_[static_cast<std::size_t>(d)];
        }
        det_parent_ind_.assign(parent_det_ind_.size(), 0);
        std::vector<int> fill(det_parent_ptr_.begin(), det_parent_ptr_.end() - 1);
        for (int j = 0; j < n; ++j) {
            for (int k = parent_det_ptr_[static_cast<std::size_t>(j)]; k < parent_det_ptr_[static_cast<std::size_t>(j) + 1]; ++k) {
                const int d = parent_det_ind_[static_cast<std::size_t>(k)];
                det_parent_ind_[static_cast<std::size_t>(fill[static_cast<std::size_t>(d)]++)] = j;
            }
        }
        obs_parent_ptr_.assign(static_cast<std::size_t>(observable_count_) + 1, 0);
        for (int o : parent_obs_ind_) ++obs_parent_ptr_[static_cast<std::size_t>(o) + 1];
        for (int o = 0; o < observable_count_; ++o) {
            obs_parent_ptr_[static_cast<std::size_t>(o) + 1] += obs_parent_ptr_[static_cast<std::size_t>(o)];
        }
        obs_parent_ind_.assign(parent_obs_ind_.size(), 0);
        std::vector<int> ofill(obs_parent_ptr_.begin(), obs_parent_ptr_.end() - 1);
        for (int j = 0; j < n; ++j) {
            for (int k = parent_obs_ptr_[static_cast<std::size_t>(j)]; k < parent_obs_ptr_[static_cast<std::size_t>(j) + 1]; ++k) {
                const int o = parent_obs_ind_[static_cast<std::size_t>(k)];
                obs_parent_ind_[static_cast<std::size_t>(ofill[static_cast<std::size_t>(o)]++)] = j;
            }
        }
    }

    // 3. Sector rows and projection groups.
    row_of_detector_.assign(static_cast<std::size_t>(detector_count_), -1);
    for (int s = 0; s < 2; ++s) {
        SectorGraph& g = sectors_[static_cast<std::size_t>(s)];
        g = SectorGraph{};
        for (int d = 0; d < detector_count_; ++d) {
            if (detector_sector_[static_cast<std::size_t>(d)] == s) {
                row_of_detector_[static_cast<std::size_t>(d)] = g.rows++;
                g.detector_of_row.push_back(d);
            }
        }
        // Compact groups equal projections. The parent decomposition keeps
        // one singleton group per non-empty projection, using the same
        // interface/lift and the same deterministic signature order.
        std::map<std::vector<int>, std::vector<int>> by_signature;
        std::vector<int> signature;
        group_of_[static_cast<std::size_t>(s)].assign(static_cast<std::size_t>(n), -1);
        for (int j = 0; j < n; ++j) {
            signature.clear();
            for (int k = parent_det_ptr_[static_cast<std::size_t>(j)]; k < parent_det_ptr_[static_cast<std::size_t>(j) + 1]; ++k) {
                const int d = parent_det_ind_[static_cast<std::size_t>(k)];
                if (detector_sector_[static_cast<std::size_t>(d)] == s) {
                    signature.push_back(row_of_detector_[static_cast<std::size_t>(d)]);
                }
            }
            if (!signature.empty()) {
                by_signature[signature].push_back(j);
            }
        }
        if (decomposition_ == SectorDecomposition::Compact) {
            g.columns = static_cast<int>(by_signature.size());
        } else {
            for (const auto& [sig, members] : by_signature) {
                (void)sig;
                g.columns += static_cast<int>(members.size());
            }
        }
        g.csr_ptr.assign(static_cast<std::size_t>(g.rows) + 1, 0);
        g.group_parent_ptr.assign(static_cast<std::size_t>(g.columns) + 1, 0);
        std::vector<std::vector<int>> row_cols(static_cast<std::size_t>(g.rows));
        int a = 0;
        for (const auto& [sig, members] : by_signature) {
            if (decomposition_ == SectorDecomposition::Parent) {
                for (int j : members) {
                    for (int r : sig) row_cols[static_cast<std::size_t>(r)].push_back(a);
                    group_of_[static_cast<std::size_t>(s)][static_cast<std::size_t>(j)] = a;
                    g.group_parent_ptr[static_cast<std::size_t>(a) + 1] =
                        g.group_parent_ptr[static_cast<std::size_t>(a)] + 1;
                    g.group_parent_ind.push_back(j);
                    ++g.singleton_groups;
                    ++a;
                }
                census_.max_group_size = std::max(census_.max_group_size, 1);
                continue;
            }
            for (int r : sig) row_cols[static_cast<std::size_t>(r)].push_back(a);
            for (int j : members) group_of_[static_cast<std::size_t>(s)][static_cast<std::size_t>(j)] = a;
            g.group_parent_ptr[static_cast<std::size_t>(a) + 1] =
                g.group_parent_ptr[static_cast<std::size_t>(a)] + static_cast<int>(members.size());
            g.group_parent_ind.insert(g.group_parent_ind.end(), members.begin(), members.end());
            if (members.size() == 1) ++g.singleton_groups;
            else ++census_.multi_parent_groups;
            census_.max_group_size = std::max(census_.max_group_size, static_cast<int>(members.size()));
            ++a;
        }
        for (int r = 0; r < g.rows; ++r) {
            g.csr_ptr[static_cast<std::size_t>(r) + 1] =
                g.csr_ptr[static_cast<std::size_t>(r)] + static_cast<int>(row_cols[static_cast<std::size_t>(r)].size());
            g.csr_ind.insert(g.csr_ind.end(), row_cols[static_cast<std::size_t>(r)].begin(), row_cols[static_cast<std::size_t>(r)].end());
            g.max_row_degree = std::max(g.max_row_degree, static_cast<int>(row_cols[static_cast<std::size_t>(r)].size()));
        }
        g.edge_count = static_cast<int>(g.csr_ind.size());
        // CSC with the CSR edge index, for the vertical iteration and the E export.
        g.csc_ptr.assign(static_cast<std::size_t>(g.columns) + 1, 0);
        for (int c : g.csr_ind) ++g.csc_ptr[static_cast<std::size_t>(c) + 1];
        for (int c = 0; c < g.columns; ++c) {
            g.csc_ptr[static_cast<std::size_t>(c) + 1] += g.csc_ptr[static_cast<std::size_t>(c)];
            g.max_col_degree = std::max(g.max_col_degree,
                                        g.csc_ptr[static_cast<std::size_t>(c) + 1] - g.csc_ptr[static_cast<std::size_t>(c)]);
        }
        g.csc_row.assign(g.csr_ind.size(), 0);
        g.csc_edge.assign(g.csr_ind.size(), 0);
        std::vector<int> cfill(g.csc_ptr.begin(), g.csc_ptr.end() - 1);
        for (int r = 0; r < g.rows; ++r) {
            for (int e = g.csr_ptr[static_cast<std::size_t>(r)]; e < g.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
                const int c = g.csr_ind[static_cast<std::size_t>(e)];
                const std::size_t slot = static_cast<std::size_t>(cfill[static_cast<std::size_t>(c)]++);
                g.csc_row[slot] = r;
                g.csc_edge[slot] = e;
            }
        }
    }

    // 4. Census of the interface and the lift forest.
    std::vector<sector_detail::LiftPlan::Endpoints> endpoints(static_cast<std::size_t>(n));
    const int gx = sectors_[0].columns;
    for (int j = 0; j < n; ++j) {
        const int a = group_of_[0][static_cast<std::size_t>(j)];
        const int b = group_of_[1][static_cast<std::size_t>(j)];
        endpoints[static_cast<std::size_t>(j)].a = a;
        endpoints[static_cast<std::size_t>(j)].b = b < 0 ? -1 : gx + b;
        if (a >= 0 && b >= 0) ++census_.mixed_parents;
        else if (a >= 0) ++census_.x_only_parents;
        else if (b >= 0) ++census_.z_only_parents;
        else ++census_.detector_silent_parents;
        census_.interface_incidences += (a >= 0) + (b >= 0);
    }
    lift_ = sector_detail::LiftPlan(sectors_[0].columns + sectors_[1].columns, endpoints);
    census_.lift_closed_components = lift_.closed_components();

    verify_identities();
}

inline void SectorModel::verify_identities() const {
    // H_s = Hbar_s A_s, checked (a) column by column: every parent's
    // projected support in sector s must be exactly the rows of its group's
    // column, and each column entry the CSR entry of its row and group, with
    // as many CSR as CSC entries, an O(nnz) walk that proves the identity for
    // every parent vector by linearity; and, in debug builds, (b) on 256
    // deterministic random parent vectors, where the projected local syndrome
    // must equal the sector's slice of the original syndrome H f. A
    // failure is a compiler defect, so it throws.
    const int n = parent_count();
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = sectors_[static_cast<std::size_t>(s)];
        if (g.csr_ptr[static_cast<std::size_t>(g.rows)] != g.csc_ptr[static_cast<std::size_t>(g.columns)])
            LDPC_THROW("sector model: CSR and CSC entry counts differ");
        std::vector<std::uint8_t> mark(static_cast<std::size_t>(g.rows), 0U);
        for (int j = 0; j < n; ++j) {
            const int a = group_of_[static_cast<std::size_t>(s)][static_cast<std::size_t>(j)];
            int projected = 0;
            for (int k = parent_det_ptr_[static_cast<std::size_t>(j)]; k < parent_det_ptr_[static_cast<std::size_t>(j) + 1]; ++k) {
                const int d = parent_det_ind_[static_cast<std::size_t>(k)];
                if (detector_sector_[static_cast<std::size_t>(d)] == s) {
                    mark[static_cast<std::size_t>(row_of_detector_[static_cast<std::size_t>(d)])] = 1U;
                    ++projected;
                }
            }
            if (a < 0) {
                if (projected != 0) LDPC_THROW("sector model: parent with support lost its group");
                continue;
            }
            const int degree = g.csc_ptr[static_cast<std::size_t>(a) + 1] - g.csc_ptr[static_cast<std::size_t>(a)];
            if (degree != projected) LDPC_THROW("sector model: group column degree mismatch");
            for (int k = g.csc_ptr[static_cast<std::size_t>(a)]; k < g.csc_ptr[static_cast<std::size_t>(a) + 1]; ++k) {
                const int r = g.csc_row[static_cast<std::size_t>(k)];
                if (!mark[static_cast<std::size_t>(r)]) LDPC_THROW("sector model: group column row mismatch");
                const int e = g.csc_edge[static_cast<std::size_t>(k)];
                if (e < g.csr_ptr[static_cast<std::size_t>(r)] || e >= g.csr_ptr[static_cast<std::size_t>(r) + 1] ||
                    g.csr_ind[static_cast<std::size_t>(e)] != a) {
                    LDPC_THROW("sector model: CSC edge index mismatch");
                }
                mark[static_cast<std::size_t>(r)] = 0U;
            }
        }
    }
#ifndef NDEBUG
    std::vector<std::uint8_t> f(static_cast<std::size_t>(n), 0U);
    std::vector<std::uint8_t> full(static_cast<std::size_t>(detector_count_), 0U);
    std::vector<std::uint8_t> u[2] = {
        std::vector<std::uint8_t>(static_cast<std::size_t>(sectors_[0].columns), 0U),
        std::vector<std::uint8_t>(static_cast<std::size_t>(sectors_[1].columns), 0U)};
    std::uint64_t state = 0x5EC74D0DE1AA0001ULL;
    for (int rep = 0; rep < 256; ++rep) {
        for (int j = 0; j < n; ++j) {
            f[static_cast<std::size_t>(j)] = static_cast<std::uint8_t>(utils::splitmix64(state) & 1U);
        }
        std::fill(full.begin(), full.end(), 0U);
        for (int j = 0; j < n; ++j) {
            if (!f[static_cast<std::size_t>(j)]) continue;
            for (int k = parent_det_ptr_[static_cast<std::size_t>(j)]; k < parent_det_ptr_[static_cast<std::size_t>(j) + 1]; ++k) {
                full[static_cast<std::size_t>(parent_det_ind_[static_cast<std::size_t>(k)])] ^= 1U;
            }
        }
        for (int s = 0; s < 2; ++s) {
            const SectorGraph& g = sectors_[static_cast<std::size_t>(s)];
            std::fill(u[s].begin(), u[s].end(), 0U);
            for (int j = 0; j < n; ++j) {
                const int a = group_of_[static_cast<std::size_t>(s)][static_cast<std::size_t>(j)];
                if (a >= 0 && f[static_cast<std::size_t>(j)]) u[s][static_cast<std::size_t>(a)] ^= 1U;
            }
            for (int r = 0; r < g.rows; ++r) {
                std::uint8_t acc = 0U;
                for (int e = g.csr_ptr[static_cast<std::size_t>(r)]; e < g.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
                    acc ^= u[s][static_cast<std::size_t>(g.csr_ind[static_cast<std::size_t>(e)])];
                }
                if (acc != full[static_cast<std::size_t>(g.detector_of_row[static_cast<std::size_t>(r)])]) {
                    LDPC_THROW("sector model: projection identity H_s = Hbar_s A_s failed");
                }
            }
        }
    }
#endif
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_MODEL_HPP
