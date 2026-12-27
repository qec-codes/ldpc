// lsd_access.hpp: the friend of LsdDecoder<T> through which the lsd_* programs reach its team, its gates and what it
// keeps between solves. A syndrome has one byte a check and an LLR vector one value a column; the values need not be
// finite, because the pipelines hand on BP's posteriors.

#ifndef LDPC_TESTS_CPP_SUPPORT_LSD_ACCESS_HPP
#define LDPC_TESTS_CPP_SUPPORT_LSD_ACCESS_HPP

#include "ldpc/decoders/lsd/lsd_decoder.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace ldpc::lsd_detail {

struct ClusterParallelAccess {
    using Bytes = std::vector<std::uint8_t>;

    // One shot with at most `budget` workers, or with the route that knows no team.
    static constexpr int kAlone = -1;
    template <typename T>
    static const Bytes& solve(LsdDecoder<T>& decoder, const Bytes& syndrome, const std::vector<T>& llrs,
                              int budget = kAlone) {
        return budget != kAlone ? decoder.solve_prevalidated_parallel(syndrome, llrs, budget)
                          : decoder.solve_prevalidated(syndrome, llrs);
    }
    template <typename T>
    static const Bytes& solve_logical(LsdDecoder<T>& decoder, const Bytes& syndrome, const std::vector<T>& llrs,
                                      int budget = kAlone) {
        return budget != kAlone ? decoder.solve_logical_prevalidated_parallel(syndrome, llrs, budget)
                          : decoder.solve_logical_prevalidated(syndrome, llrs);
    }

    // The gates, in the library's units. At zero every round with two clusters goes to the team and every heap is
    // split. A negative low-key gate marks the low keys of every shot.
    static void open_team_gates(auto& decoder) {
        decoder.set_cluster_parallel_gate(0.0);
        decoder.shard_gate_ = 0.0;
        decoder.heap_promote_rows_ = 16;
    }
    static void set_heap_promote_rows(auto& decoder, std::size_t rows) { decoder.heap_promote_rows_ = rows; }
    static void set_low_index_gate(auto& decoder, double gate) { decoder.low_index_gate_ = gate; }

    // What the last solve did.
    static const Bytes& correction(const auto& decoder) { return decoder.decoding_; }
    static const auto& packed_correction(const auto& decoder) { return decoder.correction_words_; }
    static const ParallelSolveStats& stats(const auto& decoder) { return decoder.parallel_stats(); }
    static bool budget_granted(const auto& decoder) { return decoder.last_parallel_budget_granted(); }
    static bool team_opened(const auto& decoder) { return decoder.last_parallel_team_opened(); }
    static int worker_width(const auto& decoder) { return decoder.last_parallel_worker_width(); }
    static int resolve_workers(const auto& decoder, int budget) { return decoder.resolve_parallel_workers(budget); }
    template <typename T>
    static constexpr int unspecified_budget(const LsdDecoder<T>&) { return LsdDecoder<T>::kUnspecifiedThreadBudget; }

    // The end of a solve. `certify` proves `correction`, or solves over all columns, and publishes what is proved.
    // `finish_mutated` flips one bit before the end.
    template <typename T>
    static bool certify(LsdDecoder<T>& decoder, const Bytes& syndrome, const std::vector<T>& llrs,
                        const Bytes& correction, bool all_columns) {
        decoder.clear_correction();
        for (std::size_t bit = 0; bit < correction.size(); ++bit)
            if (correction[bit] != 0U) decoder.toggle_correction(static_cast<int>(bit));
        const bool proved = all_columns ? decoder.run_global_fallback(syndrome, llrs)
                                        : decoder.correction_satisfies(syndrome);
        return decoder.finish_solve(syndrome, proved);
    }
    static bool finish_mutated(auto& decoder, const Bytes& syndrome, int bit) {
        decoder.toggle_correction(bit);
        return decoder.finish_solve(syndrome, true);
    }

    // The clusters of the last solve, and one choice of the next column by each of the three ways to make it.
    static int live_clusters(const auto& decoder) { return decoder.live_clusters_; }
    static std::vector<Cluster>& clusters(auto& decoder) { return decoder.clusters_; }
    template <typename T>
    static int single_pick(LsdDecoder<T>& decoder, Cluster& cluster) {
        return decoder.find_best_candidate(cluster);
    }
    template <typename T>  // the refinement's, which keeps the best images side by side
    static int refine_pick(LsdDecoder<T>& decoder, Cluster& cluster) {
        return decoder.template find_best_candidate<true>(cluster);
    }
    template <typename T>
    static std::vector<int> bucket_pick(LsdDecoder<T>& decoder, Cluster& cluster) {
        std::vector<int> out;
        decoder.collect_candidate_bucket(cluster, out, decoder.scratch_);
        return out;
    }
    template <typename T>  // one admission of the refinement into a valid cluster
    static bool refine_admit(LsdDecoder<T>& decoder, int cluster, int bit, ldpc::detail::SyndromeView syndrome,
                             std::span<const T> llrs) {
        decoder.refine_->growing = true;
        const bool admitted = decoder.apply_growth_step(cluster, bit, syndrome, llrs);
        decoder.refine_->growing = false;
        return admitted;
    }

    // What a decoder keeps between solves.
    static auto& candidate_spares(auto& decoder) { return decoder.candidate_spares_; }
    static void grow_candidates(auto& decoder, std::vector<CandidateEntry>& heap, std::size_t need) {
        grow_from_spares(heap, need, decoder.candidate_spares_);
    }
    static void trim(auto& decoder) { decoder.trim_transient_retention(); }
    static void reset_cluster(auto& decoder, int id) {
        decoder.reset_cluster(decoder.clusters_[static_cast<std::size_t>(id)], id);
    }
    template <typename T>
    static bool seed(LsdDecoder<T>& decoder, const Bytes& syndrome, const std::vector<T>& llrs) {
        return decoder.seed_wavefront(syndrome, llrs);
    }
    static std::size_t retained_bytes(const auto& decoder) { return decoder.retained_bytes(); }
    static std::size_t retained_ceiling(const auto& decoder) { return decoder.retained_byte_ceiling(); }
    static std::size_t bounded_ceiling(const auto& decoder) { return decoder.bounded_retained_byte_ceiling(); }
    static std::size_t releasable_bytes(const auto& decoder) { return decoder.releasable_bytes(); }
    static std::size_t logical_capacity(const auto& decoder) { return decoder.logical_decoding_.capacity(); }

    // The words of the reduced columns that the last solve recorded.
    static std::size_t recorded_words(const auto& decoder) { return decoder.basis_pool_.used; }

    // Bounds a worker's decoder at the library's caps, or at `caps`.
    static void bound(auto& decoder, const RetentionCaps* caps = nullptr) {
        decoder.bound_retention();
        if (caps != nullptr) decoder.retention_caps_ = *caps;
    }
    // The capacity of each bounded family, over the clusters, the spares and the solver of all columns.
    static RetentionCaps held(const auto& decoder) {
        RetentionCaps out;
        for (const Cluster& cluster : decoder.clusters_) {
            out.bits += cluster.bits.capacity();
            out.checks += cluster.checks.capacity();
            out.boundary += cluster.boundary_checks.capacity();
            out.descriptors += cluster.solver.basis_capacity();
        }
        for (const auto& spare : decoder.bits_spares_) out.bits += spare.capacity();
        for (const auto& spare : decoder.checks_spares_) out.checks += spare.capacity();
        for (const auto& spare : decoder.boundary_spares_) out.boundary += spare.capacity();
        for (const auto& spare : decoder.basis_spares_) out.descriptors += spare.capacity();
        out.descriptors += decoder.fallback_solver_.basis_capacity();
        out.bytes = decoder.releasable_bytes();
        return out;
    }
    // Whether each solver holds exactly its four word buffers and its descriptors: the terms that the ceiling prices
    // exactly.
    static bool holds_exact_words(const auto& decoder) {
        const auto checks = static_cast<std::size_t>(decoder.data_->check_count);
        const auto bits = static_cast<std::size_t>(decoder.data_->bit_count);
        const std::size_t words = std::max<std::size_t>(1U, (checks + 63U) / 64U) +
                                  std::max<std::size_t>(1U, (bits + 63U) / 64U);
        const std::size_t buffers = (checks + 2U * words) * sizeof(std::uint64_t);
        const auto exact = [&](const Gf2ColumnEchelonSolver& solver, std::size_t own) {
            return solver.retained_bytes() == own + solver.basis_capacity() * sizeof(Gf2BasisVector);
        };
        const Gf2ColumnEchelonSolver& whole = decoder.fallback_solver_;
        return std::all_of(decoder.clusters_.begin(), decoder.clusters_.end(),
                           [&](const Cluster& cluster) { return exact(cluster.solver, buffers); }) &&
               (exact(whole, buffers) || exact(whole, 0U));
    }
    // Whether retained_bytes() counts each buffer: each grows alone, by a known number of bytes.
    static bool counts_every_buffer(auto& decoder) {
        decoder.clusters_.resize(1);
        const auto counts = [&](auto& buffer) {
            using Entry = typename std::remove_reference_t<decltype(buffer)>::value_type;
            const std::size_t capacity = buffer.capacity(), before = decoder.retained_bytes();
            buffer.reserve(capacity + 17U);
            const std::size_t after = decoder.retained_bytes();
            buffer.clear();
            return after == before + (buffer.capacity() - capacity) * sizeof(Entry) &&
                   decoder.retained_bytes() == after;
        };
        return counts(decoder.fallback_bits_) & counts(decoder.merge_ids_) & counts(decoder.shard_results_) &
               counts(decoder.enum_stamp_) & counts(decoder.enum_pos_) & counts(decoder.enum_replay_) &
               counts(decoder.frozen_ids_) & counts(decoder.round_ids_) & counts(decoder.round_merged_) &
               counts(decoder.low_rows_) & counts(decoder.scratch_.entries) & counts(decoder.scratch_.popped) &
               counts(decoder.selected_buckets_) & counts(decoder.candidate_spares_) & counts(decoder.basis_spares_) &
               counts(decoder.bits_spares_) & counts(decoder.checks_spares_) & counts(decoder.boundary_spares_) &
               counts(decoder.clusters_.front().defects);
    }
};

}  // namespace ldpc::lsd_detail

#endif  // LDPC_TESTS_CPP_SUPPORT_LSD_ACCESS_HPP
