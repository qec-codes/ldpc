// lsd_decoder.tpp
//
// Definitions of LsdDecoder<T> (lsd_decoder.hpp). Two parts are fragments, each
// included at its own place: lsd_frontier.inc (the bookkeeping of a shot and
// the candidate bits) and lsd_decoder_entries.inc (construction, the channel
// setters and the public entries).
//
// - In a round, the candidates of all unsolved clusters are read before any
//   cluster changes. The changes and merges then run one after the other.
// - A shot may take two thresholds from a sample of its LLRs (sample_low_key).
//   Row scans then look at a row's cheapest marked bits first, and the heaps of
//   single bits queue the marked ones first.
//   This changes the work alone.
// - Seeding releases the bases that are no longer needed before it takes new
//   ones. After an exception the bases made so far can still be recovered.
// - A merge releases a large frontier of the losing cluster and keeps a small
//   one.

#ifndef LDPC_DECODERS_LSD_LSD_DECODER_TPP
#define LDPC_DECODERS_LSD_LSD_DECODER_TPP

#include "../core/detail/smt_worker_rule.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <numeric>
#include <variant>

namespace ldpc {

#include "lsd_frontier.inc"

template <typename T>
void LsdDecoder<T>::reset_cluster(lsd_detail::Cluster& cluster, int id) {
    cluster.id = id;
    cluster.active = true;
    cluster.valid = false;
    cluster.bits.clear();
    cluster.checks.clear();
    cluster.boundary_checks.clear();
    // Solve-exit trimming bounds the aggregate capacity, including inactive
    // slots. Reuse the admitted buffer without changing its selection state.
    cluster.candidates.clear();
    cluster.heap_clean = 0;
    cluster.heap_active = false;
    cluster.spilled = false;
    // Shards are released.
    cluster.shards.clear();
    cluster.shard_clean.clear();
    cluster.enum_mode = enum_x_ > 0;
    cluster.defects.clear();
    cluster.enum_solution = 0;
    // configure() also rebinds the solver to this decoder's basis pool.
    cluster.solver.configure(data_->check_count, data_->bit_count,
                             data_->col_ptr.data(),
                             data_->col_ind.data(), &basis_pool_, &basis_spares_);
    reserve_cluster(cluster);
}

template <typename T>
bool LsdDecoder<T>::apply_growth_step(int cluster_id,
                                      int chosen_bit,
                                      detail::SyndromeView syndrome,
                                      std::span<const T> llrs) {
    auto& cluster = clusters_[static_cast<size_t>(cluster_id)];
    if (!cluster.active || chosen_bit < 0 || (cluster.valid && !(refine_ && refine_->growing))) {
        return false;
    }
    const int prior_owner = bit_owner(chosen_bit);
    if (prior_owner == cluster_id) {
        return false;
    }

    merge_ids_.clear();
    merge_ids_.push_back(cluster_id);
    bool inserted_here = false;
    if (prior_owner >= 0) {
        merge_ids_.push_back(prior_owner);
    } else {
        if (cluster.bits.size() == cluster.bits.capacity()) {
            grow_from_spares(cluster.bits, cluster.bits.size() + 1U, bits_spares_);
        }
        cluster.bits.push_back(chosen_bit);
        inserted_here = true;
        growth_keys_[static_cast<size_t>(chosen_bit)] = lsd_detail::kOwnedKey<T>;
        for (int edge = data_->col_ptr[static_cast<size_t>(chosen_bit)];
             edge < data_->col_ptr[static_cast<size_t>(chosen_bit + 1)];
             ++edge) {
            const int check = data_->col_ind[static_cast<size_t>(edge)];
            const int owner = check_owner(check);
            if (owner >= 0 && owner != cluster_id) {
                merge_ids_.push_back(owner);
                continue;
            }
            if (owner < 0) {
                adopt_check(check, cluster_id);
                add_check_to_cluster(cluster, check, true, &syndrome);
            } else if (in_boundary_[static_cast<size_t>(check)] == 0U) {
                // A scan prunes a check only once this cluster owns every bit
                // of it, and ownership never reverts. Reaching a pruned check
                // through a bit the cluster does not own therefore violates
                // the growth invariant, which is checked in every build.
                LDPC_THROW(
                    "LsdDecoder growth invariant violated: a pruned boundary "
                    "check was re-listed");
            }
        }
    }

    std::sort(merge_ids_.begin(), merge_ids_.end());
    merge_ids_.erase(std::unique(merge_ids_.begin(), merge_ids_.end()), merge_ids_.end());
    merge_ids_.erase(std::remove_if(merge_ids_.begin(), merge_ids_.end(), [&](int id) {
                        return id < 0 || id >= live_clusters_ ||
                               !clusters_[static_cast<size_t>(id)].active;
                    }),
                    merge_ids_.end());
    if (merge_ids_.empty()) {
        return false;
    }
    if (merge_ids_.size() == 1) {
        if (enum_x_ > 0 && cluster.enum_mode) {
            if (static_cast<int>(cluster.bits.size()) <= enum_x_ &&
                cluster.checks.size() <= 64) {
                cluster.valid = enum_validate(cluster, llrs);
                LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceValid, cluster.id,
                                    cluster.valid ? 1 : 0,
                                    cluster.solver.basis_size());
                return true;
            }
            // Outgrew the window: replay every member column (chosen_bit
            // included; it is already in cluster.bits) into the incremental
            // solver once, then continue on the default path forever after.
            promote_enum_to_solver(cluster);
            cluster.valid = cluster.solver.reduce();
            LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceValid, cluster.id,
                                cluster.valid ? 1 : 0,
                                cluster.solver.basis_size());
            return true;
        }
        if (inserted_here) {
            const bool fresh_pivot = admit_column(cluster, cluster_id, chosen_bit);
            LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceAdmit, cluster.id, chosen_bit,
                                fresh_pivot ? 1 : 0, cluster.solver.basis_size(),
                                fresh_pivot ? cluster.solver.pivot_at(
                                                   cluster.solver.basis_size() - 1)
                                            : -1);
            if (!fresh_pivot) {
                return true;
            }
        }
        cluster.valid = cluster.solver.reduce();
        LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceValid, cluster.id,
                            cluster.valid ? 1 : 0, cluster.solver.basis_size());
        return true;
    }

    int base_id = merge_ids_.front();
    size_t best_size = clusters_[static_cast<size_t>(base_id)].bits.size();
    for (int id : merge_ids_) {
        const size_t size = clusters_[static_cast<size_t>(id)].bits.size();
        if (size > best_size || (size == best_size && id < base_id)) {
            base_id = id;
            best_size = size;
        }
    }
    auto& base = clusters_[static_cast<size_t>(base_id)];
    // The survivor's validity is about to be decided again: the next round's
    // snapshot looks at it whether or not it was frozen in this one.
    round_merged_.push_back(base_id);
    // Small-cluster enumeration bookkeeping across a merge. An enumerating
    // participant has fed no columns to its solver, so unless the union stays
    // enumerable its bits have to be replayed into the survivor's basis;
    // enum_replay_ collects exactly those, and never a column already in one.
    bool merged_all_enum = base.enum_mode;
    bool any_enum = base.enum_mode;
    if (enum_x_ > 0) {
        enum_replay_.clear();
        if (base.enum_mode) {
            enum_replay_.insert(enum_replay_.end(), base.bits.begin(),
                                base.bits.end());
        }
    }
    for (int id : merge_ids_) {
        if (id == base_id) {
            continue;
        }
        auto& other = clusters_[static_cast<size_t>(id)];
        if (!other.active) {
            continue;
        }
        if (enum_x_ > 0) {
            merged_all_enum = merged_all_enum && other.enum_mode;
            any_enum = any_enum || other.enum_mode;
            if (other.enum_mode) {
                enum_replay_.insert(enum_replay_.end(), other.bits.begin(),
                                    other.bits.end());
            }
            base.defects.insert(base.defects.end(), other.defects.begin(),
                                other.defects.end());
        }
        // Room for the union once a list, so the appends below never reallocate.
        grow_from_spares(base.bits, base.bits.size() + other.bits.size(), bits_spares_);
        grow_from_spares(base.checks, base.checks.size() + other.checks.size(), checks_spares_);
        grow_from_spares(base.boundary_checks,
                         base.boundary_checks.size() + other.boundary_checks.size(),
                         boundary_spares_);
        base.bits.insert(base.bits.end(), other.bits.begin(), other.bits.end());
        // Each check's slot is already live this epoch, so only the owner
        // field changes; the boundary list is exactly the subset of
        // other.checks whose in_boundary_ flag is set, so appending it
        // directly cannot duplicate.
        for (int check : other.checks) {
            set_check_owner(check, base_id);
            base.checks.push_back(check);
        }
        for (int check : other.boundary_checks) {
            base.boundary_checks.push_back(check);
        }
        // Candidate bookkeeping across the merge. A scan-mode base needs no
        // state (its selection rescans), so an absorbed heap is simply
        // dropped; it will re-promote later if it grows past the threshold. A
        // heap-mode base must end up with the union's complete candidate set:
        // splice an absorbed heap, or scan-populate an absorbed scan-mode
        // cluster's boundary. Entries whose bit lands inside the union go
        // stale and fall off at pop time.
        // Append only: the receiving structure's clean prefixes are
        // undisturbed and the spliced tails are repaired at the next
        // selection. Which structure receives them is a property of the
        // base, so it is decided once, outside the entries: an unsharded
        // base splices in bulk, and only a
        // sharded one walks the entries, to put each in the shard its bit
        // belongs to (the same rule its own pushes follow, so the union
        // stays partitioned by bit).
        auto release_candidates = [this](lsd_detail::Cluster& cluster) {
            // This owner has lost its frontier. Keep the same small warm
            // buffer allowed by solve-exit cleanup, and park a larger
            // copied heap as a candidate spare, where the next heap to
            // outgrow its buffer takes it. The receiving heap and its
            // clean prefix are unchanged.
            park_as_spare(cluster.candidates, kCandidateRetainCapacity, candidate_spares_);
            cluster.shards.clear();
            cluster.shard_clean.clear();
        };
        auto splice_into_base = [&](const std::vector<lsd_detail::CandidateEntry>& from) {
            if (from.empty()) {
                return;
            }
            if (!base.sharded()) {
                grow_from_spares(base.candidates, base.candidates.size() + from.size(),
                                 candidate_spares_);
                base.candidates.insert(base.candidates.end(), from.begin(),
                                       from.end());
                return;
            }
            const size_t width = base.shards.size();
            std::vector<lsd_detail::CandidateEntry>* const shard_base =
                base.shards.data();
            for (const lsd_detail::CandidateEntry& entry : from) {
                shard_base[static_cast<size_t>(entry.bit) % width]
                    .push_back(entry);
            }
        };
        if (base.heap_active) {
            if (other.heap_active) {
                splice_into_base(other.candidates);
                for (const std::vector<lsd_detail::CandidateEntry>& shard :
                     other.shards) {
                    splice_into_base(shard);
                }
                // A survivor that queues whole rows takes in full the rows a
                // loser on the low-key queue queued the marked candidates of.
                // (A survivor on that queue keeps deferring: the loser's rows
                // are in its boundary list, and an unmarked top spills it.)
                if (base.spilled && !other.spilled) {
                    for (int check : other.boundary_checks) {
                        push_row_candidates(base, check);
                    }
                }
            } else {
                for (int check : other.boundary_checks) {
                    push_row_candidates(base, check);
                }
            }
        }
        // A scan-mode donor can still own a large cleared buffer from
        // an earlier shot. Release that history after boundary emission,
        // as well as the heap donor's now-copied candidate payload.
        release_candidates(other);
        other.heap_active = false;
        // Disjointness invariant, and why this caller is insensitive to the
        // one merge subtlety the shared solver has to handle. A check belongs
        // to exactly one cluster, so `base` and `other` hold generators
        // supported on disjoint check sets: chosen_bit's column, the only
        // one whose support can span both, is admitted below, after every
        // absorb. Generators on disjoint coordinates are independent, so no
        // incoming generator can reduce to zero against the receiving basis
        // and be retired here: absorb() folds the unreduced defects, not the
        // absorbed coefficients, for the shared core (where the two can
        // differ, and where tests/cpp/lsd_retention.cpp discriminates them);
        // for LSD the two are the same. Anything
        // else that merges these solvers has to redo this argument on its own
        // merge structure.
        base.solver.absorb(other.solver);
        if (refine_ && refine_->growing) refine_merge(base_id, id);
        LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceMerge, base_id, id,
                            base.solver.basis_size());
#ifdef LDPC_LSD_TRACE
        trace_push_pivots(base.solver);
#endif
        other.active = false;
        other.valid = false;
        // The absorbed lists are copied into the base: their storage parks.
        park_as_spare(other.bits, kListKeep, bits_spares_);
        park_as_spare(other.checks, kListKeep, checks_spares_);
        park_as_spare(other.boundary_checks, kListKeep, boundary_spares_);
    }
    if (enum_x_ > 0 && any_enum) {
        // The chosen bit's holding cluster pushed it onto its own bits list,
        // so enum_replay_ already covers it, unless that holder was in
        // solver mode, in which case its column is in no basis either and the
        // default tail below would have been the one to add it.
        if (inserted_here) {
            if (!clusters_[static_cast<size_t>(cluster_id)].enum_mode) {
                enum_replay_.push_back(chosen_bit);
            }
        }
        if (merged_all_enum && static_cast<int>(base.bits.size()) <= enum_x_ &&
            base.checks.size() <= 64) {
            base.valid = enum_validate(base, llrs);
            LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceValid, base_id,
                                base.valid ? 1 : 0, base.solver.basis_size());
            return true;
        }
        base.enum_mode = false;
        for (int bit : enum_replay_) {
            base.solver.add_column(bit, bit);
        }
        base.valid = base.solver.reduce();
        LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceValid, base_id,
                            base.valid ? 1 : 0, base.solver.basis_size());
        return true;
    }
    if (inserted_here) {
        const bool fresh_pivot = admit_column(base, base_id, chosen_bit);
        LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceAdmit, base_id, chosen_bit,
                            fresh_pivot ? 1 : 0, base.solver.basis_size(),
                            fresh_pivot
                                ? base.solver.pivot_at(base.solver.basis_size() - 1)
                                : -1);
        static_cast<void>(fresh_pivot);
    }
    base.valid = base.solver.reduce();
    LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceValid, base_id, base.valid ? 1 : 0,
                        base.solver.basis_size());
    return true;
}

template <typename T>
bool LsdDecoder<T>::apply_candidate_bucket(int cluster_id,
                                           const std::vector<int>& selected_bits,
                                           detail::SyndromeView syndrome,
                                           std::span<const T> llrs) {
    int current_cluster_id = cluster_id;
    bool made_progress = false;
    for (int bit : selected_bits) {
        if (current_cluster_id < 0 || current_cluster_id >= live_clusters_ ||
            !clusters_[static_cast<size_t>(current_cluster_id)].active) {
            break;
        }
        if (bit_owner(bit) == current_cluster_id) {
            continue;
        }
        if (!apply_growth_step(current_cluster_id, bit, syndrome, llrs)) {
            continue;
        }
        made_progress = true;
        const int owner = bit_owner(bit);
        if (owner >= 0 && owner < live_clusters_ &&
            clusters_[static_cast<size_t>(owner)].active) {
            current_cluster_id = owner;
        }
    }
    return made_progress;
}

// Small-cluster enumeration. Reached only when small_cluster_enum_max_bits is
// nonzero and this cluster still fits its window; every other decoder never
// calls it.
//
// The cluster's own checks are relabelled 0..c-1 (c <= 64, the caller
// guarantees it), so each member column and the defect syndrome become single
// 64-bit words: the cluster-local coordinate idea in its degenerate, cheapest
// form. A Gaussian elimination with coefficient tracking (at most 30 columns,
// one word each) decides validity exactly as the incremental solver would:
// same span question, over the same column map, which is this decoder's one
// canonical CSC and is therefore authoritative for its GF(2) arithmetic (the
// PCM refuses a repeated (check, bit) coordinate outright, so there is no
// second, duplicate-cancelling map to disagree with). On validity the solution
// coset (particular solution XOR the nullspace span) is walked for its minimum
// total signed-LLR member, so a small cluster emits a
// per-cluster maximum-likelihood correction. That walk is
// capped: past 16 nullspace generators the
// particular solution is kept, which is still valid, just not provably
// minimal (an option whose cost is bounded is one a caller can turn on).
template <typename T>
bool LsdDecoder<T>::enum_validate(lsd_detail::Cluster& cluster,
                                  std::span<const T> llrs) {
    const int check_count = static_cast<int>(cluster.checks.size());
    const int bit_count = static_cast<int>(cluster.bits.size());
    ++enum_epoch_;
    if (enum_epoch_ == 0U) {  // epoch wrap: invalidate every stamp
        std::fill(enum_stamp_.begin(), enum_stamp_.end(), 0U);
        enum_epoch_ = 1U;
    }
    for (int index = 0; index < check_count; ++index) {
        const int check = cluster.checks[static_cast<size_t>(index)];
        enum_stamp_[static_cast<size_t>(check)] = enum_epoch_;
        enum_pos_[static_cast<size_t>(check)] = index;
    }
    uint64_t syndrome_word = 0ULL;
    for (int defect : cluster.defects) {
        syndrome_word ^= 1ULL << enum_pos_[static_cast<size_t>(defect)];
    }

    // Elimination over single-word columns. Dependent columns' coefficient
    // words are exactly the nullspace generators.
    uint64_t basis_rows[64];
    uint64_t basis_coeff[64];
    int pivot_of[64];
    int basis_size = 0;
    uint64_t null_masks[30];
    int null_count = 0;
    for (int j = 0; j < bit_count; ++j) {
        const int bit = cluster.bits[static_cast<size_t>(j)];
        uint64_t row = 0ULL;
        for (int edge = data_->col_ptr[static_cast<size_t>(bit)];
             edge < data_->col_ptr[static_cast<size_t>(bit + 1)];
             ++edge) {
            const int check = data_->col_ind[static_cast<size_t>(edge)];
            if (enum_stamp_[static_cast<size_t>(check)] == enum_epoch_) {
                row ^= 1ULL << enum_pos_[static_cast<size_t>(check)];
            }
        }
        uint64_t coeff = 1ULL << j;
        while (row != 0ULL) {
            const int pivot = 63 - std::countl_zero(row);
            int hit = -1;
            for (int b = 0; b < basis_size; ++b) {
                if (pivot_of[b] == pivot) {
                    hit = b;
                    break;
                }
            }
            if (hit < 0) {
                basis_rows[basis_size] = row;
                basis_coeff[basis_size] = coeff;
                pivot_of[basis_size] = pivot;
                ++basis_size;
                row = 0ULL;
                coeff = 0ULL;
                break;
            }
            row ^= basis_rows[hit];
            coeff ^= basis_coeff[hit];
        }
        if (coeff != 0ULL) {
            null_masks[null_count++] = coeff;
        }
    }

    // Reduce the defect syndrome against the basis. A leftover bit means the
    // cluster's syndrome is outside its column span, exactly the verdict
    // solver.reduce() returns.
    uint64_t residual = syndrome_word;
    uint64_t particular = 0ULL;
    while (residual != 0ULL) {
        const int pivot = 63 - std::countl_zero(residual);
        int hit = -1;
        for (int b = 0; b < basis_size; ++b) {
            if (pivot_of[b] == pivot) {
                hit = b;
                break;
            }
        }
        if (hit < 0) {
            return false;
        }
        residual ^= basis_rows[hit];
        particular ^= basis_coeff[hit];
    }

    // The minimum total-LLR member of {particular XOR span(null)}, walked in
    // Gray order so each step flips one generator.
    const auto solution_cost = [&](uint64_t mask) {
        double cost = 0.0;
        uint64_t remaining = mask;
        while (remaining != 0ULL) {
            const int j = std::countr_zero(remaining);
            remaining &= remaining - 1ULL;
            cost += static_cast<double>(
                llrs[static_cast<size_t>(cluster.bits[static_cast<size_t>(j)])]);
        }
        return cost;
    };
    uint64_t best_mask = particular;
    if (null_count > 0 && null_count <= 16) {
        double best_cost = solution_cost(particular);
        uint64_t gray_state = particular;
        for (uint64_t combo = 1; combo < (1ULL << null_count); ++combo) {
            gray_state ^= null_masks[std::countr_zero(combo)];
            const double cost = solution_cost(gray_state);
            if (cost < best_cost) {
                best_cost = cost;
                best_mask = gray_state;
            }
        }
    }
    cluster.enum_solution = best_mask;
    return true;
}

// Leave enumeration: feed every member column into the incremental solver
// once. The solver already holds this cluster's defects (add_check_to_cluster
// never stopped giving them to it), so only the columns are replayed.
template <typename T>
void LsdDecoder<T>::promote_enum_to_solver(lsd_detail::Cluster& cluster) {
    cluster.enum_mode = false;
    for (int bit : cluster.bits) {
        cluster.solver.add_column(bit, bit);
    }
}

template <typename T>
void LsdDecoder<T>::scatter_cluster_solution(const lsd_detail::Cluster& cluster) {
#ifdef LDPC_LSD_TRACE
    {
        // The trace records the bits this cluster is about to contribute,
        // read from whichever structure holds them: the enumeration's subset
        // mask when the cluster is still enumerating, the solver's coefficient
        // vector otherwise. A default decoder never takes the first branch, so
        // a default trace matches order-0 without enumeration.
        const bool from_enum = enum_x_ > 0 && cluster.enum_mode;
        const auto contributes = [&](size_t index, int bit) {
            return from_enum
                       ? ((cluster.enum_solution >> index) & 1ULL) != 0ULL
                       : gf2_get_bit(cluster.solver.solution_coeff().data(), bit);
        };
        long long count = 0;
        for (size_t index = 0; index < cluster.bits.size(); ++index) {
            if (contributes(index, cluster.bits[index])) {
                ++count;
            }
        }
        trace_push({lsd_detail::kTraceSolution, cluster.id, count});
        for (size_t index = 0; index < cluster.bits.size(); ++index) {
            if (contributes(index, cluster.bits[index])) {
                trace_push({cluster.bits[index]});
            }
        }
    }
#endif
    if (enum_x_ > 0 && cluster.enum_mode) {
        // The enumeration's answer is a subset
        // mask over cluster.bits.
        for (size_t index = 0; index < cluster.bits.size(); ++index) {
            if (((cluster.enum_solution >> index) & 1ULL) != 0ULL) {
                toggle_correction(cluster.bits[index]);
            }
        }
        return;
    }
    for (int bit : cluster.bits) {
        if (gf2_get_bit(cluster.solver.solution_coeff().data(), bit)) {
            toggle_correction(bit);
        }
    }
}

template <typename T>
bool LsdDecoder<T>::correction_satisfies(detail::SyndromeView syndrome) const {
    const uint64_t* const words = correction_words_.data();
    for (int bit = 0; bit < data_->bit_count; ++bit) {
        if ((decoding_[static_cast<size_t>(bit)] != 0U) != gf2_get_bit(words, bit)) return false;
    }
    for (int check = 0; check < data_->check_count; ++check) {
        bool odd = (syndrome[static_cast<size_t>(check)] & 1U) != 0U;
        for (int edge = data_->row_ptr[static_cast<size_t>(check)]; edge < data_->row_ptr[static_cast<size_t>(check + 1)]; ++edge) {
            odd ^= gf2_get_bit(words, data_->row_ind[static_cast<size_t>(edge)]);
        }
        if (odd) return false;
    }
    return true;
}

template <typename T>
bool LsdDecoder<T>::run_global_fallback(detail::SyndromeView syndrome,
                                        std::span<const T> llrs) {
    // The whole-matrix fallback runs on a decoder-member solver: it is
    // rare but reachable from several sites, and this
    // keeps it off the allocator.
    fallback_solver_.configure(data_->check_count, data_->bit_count,
                               data_->col_ptr.data(),
                               data_->col_ind.data(), &basis_pool_);
    fallback_bits_.clear();
    fallback_bits_.reserve(static_cast<size_t>(data_->check_count));
    for (int check = 0; check < data_->check_count; ++check) {
        if ((syndrome[static_cast<size_t>(check)] & 1U) != 0U) {
            fallback_solver_.add_defect(check);
        }
    }
    std::vector<int>& order = fallback_order_;
    order.resize(static_cast<size_t>(data_->bit_count));
    std::iota(order.begin(), order.end(), 0);
    // Rank-then-index tie-break matching find_best_candidate. The sort stays
    // strict and total: rank is a bijection of the column index, so equal
    // ranks imply equal columns and the trailing index compare keeps the
    // comparator shape identical to the other live sites, satisfying
    // std::sort's strict-weak-ordering requirement.
    std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
        const T lhs_key = llrs[static_cast<size_t>(lhs)];
        const T rhs_key = llrs[static_cast<size_t>(rhs)];
        if (lsd_detail::key_cheaper(lhs_key, rhs_key)) {
            return true;
        }
        if (lsd_detail::key_cheaper(rhs_key, lhs_key)) {
            return false;
        }
        const int lhs_rank = tie_rank(lhs);
        const int rhs_rank = tie_rank(rhs);
        if (lhs_rank != rhs_rank) {
            return lhs_rank < rhs_rank;
        }
        return lhs < rhs;
    });
    for (int bit : order) {
        if (fallback_solver_.add_column(bit, bit)) {
            fallback_bits_.push_back(bit);
            if (fallback_solver_.basis_size() >= data_->check_count) {
                break;
            }
        }
    }
    if (!fallback_solver_.reduce()) {
        LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceFallback,
                            fallback_solver_.basis_size(), -1);
        return false;
    }
    clear_correction();
    const std::vector<uint64_t>& solution = fallback_solver_.solution_coeff();
#ifdef LDPC_LSD_TRACE
    {
        long long count = 0;
        for (int bit : fallback_bits_) {
            if (gf2_get_bit(solution.data(), bit)) {
                ++count;
            }
        }
        trace_push({lsd_detail::kTraceFallback, fallback_solver_.basis_size(), count});
        for (int bit : fallback_bits_) {
            if (gf2_get_bit(solution.data(), bit)) {
                trace_push({bit});
            }
        }
    }
#endif
    for (int bit : fallback_bits_) {
        if (gf2_get_bit(solution.data(), bit)) {
            toggle_correction(bit);
        }
    }
    // reduce() certified the full-matrix residual. Every stored generator's
    // coefficients name only its fresh origin and earlier fresh origins;
    // dependent insertions discard their temporary vector without mutating
    // that basis. fallback_bits_ contains those unique origins, so this
    // scatter preserves the complete solution and H*x equals the target.
    // The trace records the certified solve as nothing left to repair (-1).
    LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceRepair, -1);
    return true;
}

// The seeding half of a wavefront: one cluster per unsatisfied check, sized
// selection slots, and the shot's selection shape. Returns false when the
// syndrome is clean, in which case the all-zero correction is the answer and
// there is no round loop to run.
template <typename T>
bool LsdDecoder<T>::seed_wavefront(detail::SyndromeView syndrome,
                                   std::span<const T> llrs) {
    clear_correction();
    begin_shot(llrs);
    low_queue_tried_ = false;
    low_scan_ = false;
    low_queue_ = false;
    parallel_stats_ = lsd_detail::ParallelSolveStats{};
    if (refine_) refine_->clear_solve();
    // clusters_ is a pool that is never shrunk between shots: reuse existing
    // Cluster storage for ids already backed by clusters_, and only grow the
    // pool beyond its current size.
    live_clusters_ = 0;
    for (int check = 0; check < data_->check_count; ++check) {
        if ((syndrome[static_cast<size_t>(check)] & 1U) == 0U) {
            continue;
        }
        const int id = live_clusters_;
        if (id == static_cast<int>(clusters_.size())) {
            clusters_.emplace_back();
        }
        reset_cluster(clusters_[static_cast<size_t>(id)], id);
        ++live_clusters_;
        adopt_check(check, id);
        add_check_to_cluster(clusters_[static_cast<size_t>(id)], check, true, &syndrome);
    }
    // A merge loser parks into room reserved here, one spare a slot at most (a
    // no-op once the slots stop growing).
    candidate_spares_.reserve(clusters_.size());
    basis_spares_.reserve(clusters_.size());
    bits_spares_.reserve(clusters_.size());
    checks_spares_.reserve(clusters_.size());
    boundary_spares_.reserve(clusters_.size());
    if (live_clusters_ == 0) {
        return false;
    }
    const size_t live = static_cast<size_t>(live_clusters_);
    if (selected_bits_.size() < live) {
        selected_bits_.resize(live, -1);
    }
    if (selected_buckets_.size() < live) {
        selected_buckets_.resize(live);
    }
    if (frozen_ids_.capacity() < live) {
        frozen_ids_.reserve(live);
    }
    if (round_ids_.capacity() < live) {
        round_ids_.reserve(live);
    }
    if (round_merged_.capacity() < live) {
        round_merged_.reserve(live);
    }
    round_merged_.clear();
    bucket_mode_ = options_.bits_per_step > 1;
    // A bucket selection walks its rows whole: only the single-bit scan and
    // the single-bit heaps read the thresholds.
    if (!bucket_mode_ && low_scan_pays()) {
        low_scan_ = sample_low_key(llrs, kLowKeysPerDefect, low_tau_);
        if (low_scan_) {
            mark_low_rows(llrs);
        }
    }
#ifdef LDPC_LSD_TRACE
    trace_round_ = 0;
#endif
    return true;
}

// One serial round boundary, and the only place a wavefront round mutates
// anything shared between clusters.
//
// With `apply_previous` it closes the round that just chose: it emits that
// round's selection trace and then applies the selections in ascending cluster
// id through apply_growth_step / apply_candidate_bucket, so every
// merge, every ownership write and every GF(2) basis mutation happens here, in
// one order whatever team selected. Then it opens the next
// round: reset the selection slots, run the scan-to-heap promotions (the only
// selection-side writer of the shared queued stamps, which is exactly why they
// are hoisted out of the workers; two clusters can queue the same bit), and
// freeze the invalid-cluster snapshot the selection phase will work on.
//
// Hoisting the promotions changes nothing: a promotion writes only its own
// cluster's boundary/heap plus the shared queued stamps, and no selection
// routine writes those stamps at all, so promoting every frozen cluster before
// any of them selects leaves the candidate multiset that promoting and
// selecting one cluster at a time leaves.
template <typename T>
lsd_detail::RoundPhase LsdDecoder<T>::wavefront_step(
    detail::SyndromeView syndrome,
    std::span<const T> llrs,
    bool apply_previous) {
    const size_t live = static_cast<size_t>(live_clusters_);
    const size_t promote_boundary =
        options_.bits_per_step > kBucketScanMaxStep ? size_t{0}
        : bucket_mode_ ? kHeapPromoteBoundary : heap_promote_rows_;
    if (apply_previous) {
#ifdef LDPC_LSD_TRACE
        for (int id : frozen_ids_) {
            const size_t slot = static_cast<size_t>(id);
            if (bucket_mode_) {
                trace_push({lsd_detail::kTraceBucket, trace_round_,
                            clusters_[slot].id,
                            static_cast<long long>(selected_buckets_[slot].size())});
                trace_push_bits(selected_buckets_[slot]);
            } else {
                trace_push({lsd_detail::kTraceSelect, trace_round_,
                            clusters_[slot].id, selected_bits_[slot]});
            }
        }
#endif
        bool any_candidate = false;
        for (int id : frozen_ids_) {
            const size_t slot = static_cast<size_t>(id);
            any_candidate = any_candidate ||
                            (bucket_mode_ ? !selected_buckets_[slot].empty()
                                          : selected_bits_[slot] >= 0);
        }
        if (!any_candidate) {
            return lsd_detail::RoundPhase::Fallback;
        }
        bool made_progress = false;
        for (int id : frozen_ids_) {
            const size_t slot = static_cast<size_t>(id);
            if (bucket_mode_) {
                made_progress = apply_candidate_bucket(
                                    id, selected_buckets_[slot], syndrome, llrs) ||
                                made_progress;
            } else if (selected_bits_[slot] >= 0) {
                made_progress = apply_growth_step(id, selected_bits_[slot],
                                                  syndrome, llrs) ||
                                made_progress;
            }
        }
        if (!made_progress) {
            return lsd_detail::RoundPhase::Fallback;
        }
    }
#ifdef LDPC_LSD_TRACE
    ++trace_round_;
#endif
    // The next snapshot. The first round looks at every seeded cluster. After
    // an applied round, a cluster can be active and invalid only if it was
    // frozen in that round or survived one of its merges (nothing else
    // writes a validity, and an absorbed cluster never returns), so once
    // those two lists are short beside the seeded slots the walk takes them,
    // merged in ascending order, in place of every slot.
    const bool every_slot =
        !apply_previous || 2U * (frozen_ids_.size() + round_merged_.size()) >= live;
    round_ids_.clear();
    if (!every_slot) {
        std::sort(round_merged_.begin(), round_merged_.end());
        round_merged_.erase(std::unique(round_merged_.begin(), round_merged_.end()),
                            round_merged_.end());
        std::set_union(frozen_ids_.begin(), frozen_ids_.end(), round_merged_.begin(),
                       round_merged_.end(), std::back_inserter(round_ids_));
    }
    round_merged_.clear();
    frozen_ids_.clear();
    const size_t walked = every_slot ? live : round_ids_.size();
    for (size_t at = 0; at < walked; ++at) {
        const size_t index = every_slot ? at : static_cast<size_t>(round_ids_[at]);
        auto& cluster = clusters_[index];
        selected_bits_[index] = -1;
        selected_buckets_[index].clear();
        if (!cluster.active || cluster.valid) {
            continue;
        }
        // Hybrid selection: a cluster rescans until its boundary is wide
        // enough that rescanning costs more than queueing, then promotes to
        // its heap. Either structure returns the identical (key, rank, bit)-
        // minimum or bucket, so the switch point cannot change any decoding:
        // only how much work finding it costs. The single-bit scan and the
        // insertion bucket scan (bits_per_step up to kBucketScanMaxStep) are
        // linear passes, so small clusters keep them; a wider bucket promotes
        // at the first selection.
        if (!cluster.heap_active &&
            cluster.boundary_checks.size() > promote_boundary) {
            promote_cluster_to_heap(cluster, llrs);
        }
        frozen_ids_.push_back(static_cast<int>(index));
    }
    if (frozen_ids_.empty()) {
        return lsd_detail::RoundPhase::Done;
    }
#ifndef NDEBUG
    // Diagnostic-build tallies (ParallelSolveStats); nothing reads them to
    // decide anything, so a release build does not keep them.
    ++parallel_stats_.rounds;
    parallel_stats_.max_frozen = std::max<long long>(
        parallel_stats_.max_frozen, static_cast<long long>(frozen_ids_.size()));
#endif
    // Which of the frozen clusters, if any, the team should split between it.
    // A serial solve never has a team, so shard_width_ is zero there and this
    // returns immediately.
    choose_shard_target();
    return lsd_detail::RoundPhase::Select;
}

// One frozen cluster's selection. Reads the shared immutable graph and the
// shared growth_keys_; writes this cluster's own boundary list,
// its own candidate heap, its own selection slot and the caller's scratch, and
// nothing else. The one shared array it writes is in_boundary_, and only at
// indices of checks this cluster owns: ownership is exclusive and a
// boundary list is a subset of its cluster's owned checks, so two frozen
// clusters' writes land on disjoint bytes.
template <typename T>
void LsdDecoder<T>::select_for_cluster(int cluster_id, lsd_detail::SelectionScratch& scratch) {
#ifdef LDPC_LSD_TRACE
    lsd_detail::trace_maybe_fault();
#endif
    const size_t slot = static_cast<size_t>(cluster_id);
    auto& cluster = clusters_[slot];
    const bool use_heap = cluster.heap_active;
    if (bucket_mode_) {
        if (use_heap) {
            heap_collect_bucket(cluster, selected_buckets_[slot], scratch);
        } else {
            collect_candidate_bucket(cluster, selected_buckets_[slot], scratch);
        }
    } else {
        selected_bits_[slot] =
            use_heap ? heap_best_candidate(cluster) : find_best_candidate(cluster);
    }
}

template <typename T>
bool LsdDecoder<T>::finish_wavefront(detail::SyndromeView syndrome,
                                     std::span<const T> llrs) {
    // XOR every valid cluster's exact order-0 correction into the shot, or hand
    // the shot to the whole-matrix fallback where a cluster is not valid. A valid
    // cluster's solution reproduces the syndrome on the cluster's checks, every
    // check of its columns is among them, no two clusters share a check, and an
    // unowned check is satisfied; so the composition satisfies H*x = s. The
    // refinement toggles only columns whose checks cancel.
    const size_t live = static_cast<size_t>(live_clusters_);
    for (size_t index = 0; index < live; ++index) {
        const auto& cluster = clusters_[index];
        if (!cluster.active) {
            continue;
        }
        if (!cluster.valid) {
            return run_global_fallback(syndrome, llrs);
        }
        scatter_cluster_solution(cluster);
    }
    if (options_.lsd_refine > 0 && refines_) {
        // An owner that takes the keyword hands its priors over at
        // construction; one that does not is refused there, so this is an
        // internal invariant made loud.
        if (!refine_) LDPC_THROW("LsdDecoder refinement needs the owner's prior weights");
        refine_after_order0(syndrome, llrs);
    }
    LDPC_LSD_TRACE_PUSH(lsd_detail::kTraceRepair, -1);
    return true;
}

// The second stage, on the order-0
// correction finish_wavefront has just scattered: every live cluster is valid
// and its order-0 solution is in decoding_. Everything it sums is int64 over
// the fixed-point priors, so the gate, every change and every tie are exact.
template <typename T>
void LsdDecoder<T>::refine_after_order0(detail::SyndromeView syndrome,
                                        std::span<const T> llrs) {
    if (!refine_gate()) return;
    refine_grow(syndrome, llrs);
    // A solve whose arena filled publishes its order-0 correction, as scattered.
    if (!refine_->full) refine_descend();
}

// The gate, taken once: the prior weight of each live cluster's solution in
// decoding_, order 0's or a higher order's, against the owner's gate. False
// when no cluster passes it.
template <typename T>
bool LsdDecoder<T>::refine_gate() {
    lsd_detail::RefineState& state = *refine_;
    const std::int64_t* const weight = state.weights->data();
    const size_t live = static_cast<size_t>(live_clusters_);
    state.gated.assign(live, 0U);
    state.held.assign(live, 0);
    state.grown.assign(live, 0);
    for (size_t index = 0; index < live; ++index) {
        const lsd_detail::Cluster& cluster = clusters_[index];
        if (!cluster.active) continue;
        std::int64_t sum = 0;
        for (const int bit : cluster.bits)
            if ((decoding_[static_cast<size_t>(bit)] & 1U) != 0U) sum += weight[static_cast<size_t>(bit)];
        if (sum >= state.constants.gate) {
            state.gated[index] = 1U;
            ++state.collecting;
        }
    }
    return state.collecting > 0;
}

// The descent, a gated cluster at a time in ascending slot order, over its
// live witnesses in arena order: toggle the witness with the most negative
// change (the lowest arena index on a tie) while that change is at least
// one unit, at most 2 x count + 2 times. Each witness's columns XOR to
// zero over every check, so H x = s holds after every toggle.
template <typename T>
void LsdDecoder<T>::refine_descend() {
    lsd_detail::RefineState& state = *refine_;
    const std::int64_t* const weight = state.weights->data();
    const size_t live = static_cast<size_t>(live_clusters_);
    const uint8_t* const bytes = decoding_.data();
    const int captured = static_cast<int>(state.run_end.size());
    for (size_t index = 0; index < live; ++index) {
        if (state.gated[index] == 0U || state.held[index] == 0 || !clusters_[index].active) continue;
        const int owner = static_cast<int>(index);
        const int bound = 2 * state.held[index] + 2;
        for (int move = 0; move < bound; ++move) {
            int best = -1;
            std::int64_t best_delta = -1;
            for (int witness = 0; witness < captured; ++witness) {
                if (state.run_owner[static_cast<size_t>(witness)] != owner) continue;
                const size_t begin = witness == 0 ? 0 : state.run_end[static_cast<size_t>(witness) - 1];
                std::int64_t delta = 0;
                for (size_t at = begin; at < state.run_end[static_cast<size_t>(witness)]; ++at) {
                    const size_t bit = static_cast<size_t>(state.run_bits[at]);
                    delta += (bytes[bit] & 1U) != 0U ? -weight[bit] : weight[bit];
                }
                if (delta < best_delta || (best < 0 && delta <= best_delta)) {
                    best = witness;
                    best_delta = delta;
                }
            }
            if (best < 0) break;
            const size_t begin = best == 0 ? 0 : state.run_end[static_cast<size_t>(best) - 1];
            for (size_t at = begin; at < state.run_end[static_cast<size_t>(best)]; ++at)
                toggle_correction(state.run_bits[at]);
            ++state.moves;
        }
    }
}

// Ordinary LSD-0 rounds over the collecting clusters: a cluster that passed
// the gate, is live and valid, holds fewer than its witnesses and has admitted
// fewer than its steps. One frozen snapshot a round: each collecting cluster
// selects its min(bucket, steps left) lowest-key frontier bits (the solve's own
// LLRs, key_cheaper, tie rank): a one-bit bucket through LSD-0's single pick and
// its kept row minima, a wider one through the bucket scan or the heap, then
// the buckets are admitted in ascending cluster id through the ordinary bucket
// admission: a bit the cluster came to own is skipped, after a merge the rest
// of the bucket goes on under the surviving root, and a bucket stops when its
// root holds its witnesses or is quiet. A cluster absorbed earlier in the round
// admits nothing. The phase ends at the first round that admits nothing, when
// no cluster collects, or when the arena fills. Order 0's scattered bytes are
// not touched.
template <typename T>
void LsdDecoder<T>::refine_grow(detail::SyndromeView syndrome, std::span<const T> llrs) {
    lsd_detail::RefineState& state = *refine_;
    const lsd_detail::RefineConstants& constants = state.constants;
    // Sized once; the stamps, not a fill, retire earlier shots' runner-ups.
    if (state.row_next.size() != static_cast<size_t>(data_->check_count))
        state.row_next.assign(static_cast<size_t>(data_->check_count), lsd_detail::RowNext{});
    const size_t slots = static_cast<size_t>(live_clusters_);
    if (row_minima_.size() < slots) row_minima_.resize(slots);
    for (size_t slot = 0; slot < slots; ++slot) row_minima_[slot].clear();
    state.growing = true;
    const detail::ScopeExit stop([&state]() noexcept {
        state.growing = false;
        state.bucket_limit = 0;
    });
    const auto collecting = [&](int id) {
        const size_t slot = static_cast<size_t>(id);
        return id >= 0 && id < live_clusters_ && state.gated[slot] != 0U && clusters_[slot].active &&
               state.held[slot] < constants.witnesses;
    };
    while (!state.full) {
        state.round.clear();
        for (int id = 0; id < live_clusters_; ++id) {
            const size_t slot = static_cast<size_t>(id);
            if (!collecting(id) || !clusters_[slot].valid || state.grown[slot] >= constants.growth_steps) continue;
            state.round.push_back(id);
        }
        if (state.round.empty()) break;
        // The snapshot: every collecting cluster's bucket before any admission.
        for (const int id : state.round) {
            const size_t slot = static_cast<size_t>(id);
            lsd_detail::Cluster& cluster = clusters_[slot];
            state.bucket_limit = std::max(1, std::min(constants.bucket, constants.growth_steps - state.grown[slot]));
            if (cluster.sharded()) {
                // A split left by an earlier team folds back: the same multiset in one heap.
                for (const std::vector<lsd_detail::CandidateEntry>& shard : cluster.shards)
                    cluster.candidates.insert(cluster.candidates.end(), shard.begin(), shard.end());
                cluster.shards.clear();
                cluster.shard_clean.clear();
                cluster.heap_clean = 0;
            }
            if (!cluster.heap_active && state.bucket_limit > kBucketScanMaxStep) promote_cluster_to_heap(cluster, llrs);
            if (cluster.heap_active && state.bucket_limit == 1) {
                // One bit a round: peek the lazy heap directly, spilling deferred
                // rows only when the marked top is exhausted.
                selected_buckets_[slot].clear();
                const int bit = heap_best_candidate(cluster);
                if (bit >= 0) selected_buckets_[slot].push_back(bit);
            } else if (cluster.heap_active) {
                heap_collect_bucket(cluster, selected_buckets_[slot], scratch_);
            } else if (state.bucket_limit == 1) {
                // One bit a round: LSD-0's single pick, whose row minima
                // survive between picks, returns the same minimum without
                // rescanning every boundary row each round.
                selected_buckets_[slot].clear();
                const int bit = find_best_candidate<true>(cluster);
                if (bit >= 0) selected_buckets_[slot].push_back(bit);
            } else {
                collect_candidate_bucket(cluster, selected_buckets_[slot], scratch_);
            }
        }
        state.bucket_limit = 0;
        bool admitted = false;
        for (const int id : state.round) {
            const size_t slot = static_cast<size_t>(id);
            int current = id;
            for (const int bit : selected_buckets_[slot]) {
                if (state.full || !collecting(current)) break;
                if (bit_owner(bit) == current) continue;
                if (!apply_growth_step(current, bit, syndrome, llrs)) continue;
                ++state.grown[slot];
                ++state.admissions;
                admitted = true;
                const int owner = bit_owner(bit);
                if (owner >= 0 && owner < live_clusters_ && clusters_[static_cast<size_t>(owner)].active)
                    current = owner;
            }
            selected_buckets_[slot].clear();
        }
        // A round that admits no column ends the collection.
        if (!admitted) break;
    }
}

// One admitted column into a cluster's basis. Inside the refinement's growth a
// collecting cluster captures the witness a dependent column leaves; outside
// it, and for every other cluster, this is the plain insertion.
template <typename T>
bool LsdDecoder<T>::admit_column(lsd_detail::Cluster& cluster, int cluster_id, int bit) {
    lsd_detail::RefineState* const capture =
        refine_ && refine_->growing && refine_->gated[static_cast<size_t>(cluster_id)] != 0U &&
                refine_->held[static_cast<size_t>(cluster_id)] < refine_->constants.witnesses
            ? refine_.get() : nullptr;
    if (capture == nullptr) return cluster.solver.add_column(bit, bit);
    const size_t run_begin = capture->run_bits.size();
    const bool fresh_pivot = cluster.solver.add_column(bit, bit, &capture->run_bits);
    if (!fresh_pivot) {
        if (capture->captures == capture->constants.arena) {
            // The capture that would be number arena + 1: the solve keeps its
            // order-0 correction.
            capture->run_bits.resize(run_begin);
            capture->full = true;
        } else {
            ++capture->captures;
            capture->run_end.push_back(capture->run_bits.size());
            capture->run_owner.push_back(cluster_id);
            ++capture->held[static_cast<size_t>(cluster_id)];
        }
    }
    return fresh_pivot;
}

template <typename T>
void LsdDecoder<T>::refine_merge(int base_id, int absorbed_id) noexcept {
    lsd_detail::RefineState& state = *refine_;
    const size_t base = static_cast<size_t>(base_id);
    const size_t absorbed = static_cast<size_t>(absorbed_id);
    const int owner = state.gated[base] != 0U ? base_id : -1;
    for (int& run_owner : state.run_owner)
        if (run_owner == absorbed_id) run_owner = owner;
    if (owner >= 0) state.held[base] += state.held[absorbed];
    state.held[absorbed] = 0;
}

template <typename T>
void LsdDecoder<T>::set_refine_priors(std::shared_ptr<const std::vector<std::int64_t>> weights,
                                      lsd_detail::RefineConstants constants) {
    if (options_.lsd_refine == 0) return;
    if (!weights || !channel_detail::matches_bit_count(weights->size(), data_->bit_count))
        LDPC_THROW("LsdDecoder refinement priors must hold one weight per column");
    if (!refine_) refine_ = std::make_unique<lsd_detail::RefineState>();
    refine_->weights = std::move(weights);
    refine_->constants = constants;
    ++config_version_;
}

template <typename T>
bool LsdDecoder<T>::run_wavefront(detail::SyndromeView syndrome,
                                  std::span<const T> llrs) {
    low_queue_allowed_ = true;
    if (!seed_wavefront(syndrome, llrs)) {
        return true;
    }
    bool apply_previous = false;
    while (true) {
        const lsd_detail::RoundPhase phase =
            wavefront_step(syndrome, llrs, apply_previous);
        if (phase == lsd_detail::RoundPhase::Done) {
            break;
        }
        if (phase != lsd_detail::RoundPhase::Select) {
            return run_global_fallback(syndrome, llrs);
        }
        for (int id : frozen_ids_) {
            select_for_cluster(id, scratch_);
        }
        apply_previous = true;
    }
    return finish_wavefront(syndrome, llrs);
}

// One-pass summary for the team-admission gate. A boundary scan really visits its
// estimated candidate population, while an ordinary lazy heap only cleans and
// peeks its top. Heap occupancy therefore contributes to the baseline total
// but can justify a team only when one heap is large enough to be sharded.
template <typename T>
lsd_detail::ParallelRoundWork
LsdDecoder<T>::frozen_work_estimate() const noexcept {
    lsd_detail::ParallelRoundWork work;
    work.clusters = frozen_ids_.size();
    for (int id : frozen_ids_) {
        const lsd_detail::Cluster& cluster = clusters_[static_cast<size_t>(id)];
        const double cluster_estimate = cluster_work(cluster);
        work.total += cluster_estimate;
        if (cluster.heap_active) {
            work.has_heap = true;
            work.largest_heap = std::max(work.largest_heap, cluster_estimate);
        } else {
            work.scan += cluster_estimate;
        }
    }
    return work;
}

template <typename T>
int LsdDecoder<T>::resolve_parallel_workers(int thread_budget) const noexcept {
#ifdef _OPENMP
    if (thread_budget == 1) {
        return 1;
    }
    // The ensemble pipelines call the solve from inside their own parallel
    // regions. This decoder never opens a nested team: below such a call the
    // machine's parallelism is already spent and the serial solve is the whole
    // of the right answer.
    if (omp_get_level() > 0) {
        return 1;
    }
    // The wavefront runs at most one worker per physical core, within the
    // process's affinity, usable places and CPU quota. An explicit request
    // can exceed OMP_NUM_THREADS, as it can on the caller's member team.
    const int machine = detail::path_thread_capacity();
    if (thread_budget > 1) {
        return std::min(thread_budget, machine);
    }
    const int width = std::min(omp_get_max_threads(), machine);
    return width > 1 ? width : 1;
#else
    static_cast<void>(thread_budget);
    return 1;
#endif
}

template <typename T>
void LsdDecoder<T>::prepare_worker_slots(int workers) {
    if (static_cast<int>(worker_slots_.size()) < workers) {
        worker_slots_.resize(static_cast<size_t>(workers));
    }
    for (lsd_detail::WorkerSlot& slot : worker_slots_) {
        slot.level_seen = 0;
    }
}

// The cluster-parallel wavefront. Same seeding, same round step, same closing
// half, same fallbacks: the only difference is who runs select_for_cluster.
//
// Rounds run serially until one of them freezes a snapshot worth a team; then
// one team is opened and kept for the rest of the solve, with the serial round
// step inside it as an `omp single`. The workers choose, each into its own
// cluster's slot and its own scratch; the single applies, merges, mutates and
// freezes. Worker exceptions are parked under a lock, turn the round loop into
// an Abort at the next single, and are rethrown after the team has joined,
// never across the team's boundary. The team is the calling thread's
// persistent team where detail::calling_thread_team serves (the single is then
// member 0 between two barriers) and an OpenMP region elsewhere.
template <typename T>
bool LsdDecoder<T>::run_wavefront_parallel(detail::SyndromeView syndrome,
                                           std::span<const T> llrs,
                                           int workers, int thread_budget) {
#ifndef _OPENMP
    static_cast<void>(workers);
    static_cast<void>(thread_budget);
    return run_wavefront(syndrome, llrs);
#else
    // Seed first, then witness. seed_wavefront() clears stats, so workers must
    // be recorded after it and before any return, including the clean-syndrome
    // early return.
    //
    // A team's selections may not queue (two clusters can queue one bit), so
    // this solve's heaps queue whole rows; its row scans keep the marks.
    low_queue_allowed_ = false;
    const bool seeded = seed_wavefront(syndrome, llrs);
    parallel_stats_.workers = workers;
    if (!seeded) {
        return true;
    }
    lsd_detail::RoundPhase phase = lsd_detail::RoundPhase::Done;
    bool apply_previous = false;
    while (true) {
        phase = wavefront_step(syndrome, llrs, apply_previous);
        if (phase != lsd_detail::RoundPhase::Select) {
            break;
        }
        apply_previous = true;
        if (frozen_ids_.size() >= kMinParallelClusters) {
            const lsd_detail::ParallelRoundWork work = frozen_work_estimate();
            if (lsd_detail::parallel_round_admissible(
                    work, kMinParallelClusters, cluster_parallel_gate_,
                    shard_gate_, !bucket_mode_)) {
                break;
            }
        }
        for (int id : frozen_ids_) {
            select_for_cluster(id, scratch_);
        }
    }
    if (phase == lsd_detail::RoundPhase::Select) {
        // The width is the budget: the
        // snapshot that crosses the gate is the widest the frozen population
        // will be, and it contracts from there, so most rounds hold fewer
        // clusters than there are cores. The dominant cluster's
        // shards keep the width busy after that, and
        // shard_width_ is fixed here, once, for the whole solve; contracting to
        // the opening round's cluster count would split the giant cluster
        // fewer ways for every round that follows and hand back cores the
        // caller had already paid for.
        const int team = workers;
        prepare_worker_slots(team);
        // The shard count is the team's width, and the snapshot that opened
        // the team was frozen before that width was
        // known, so it is chosen again here.
        shard_width_ = team;
        shard_results_.resize(static_cast<size_t>(team));
        choose_shard_target();
        parallel_stats_.team_opened = true;
        phase_ = lsd_detail::RoundPhase::Select;
        worker_error_ = nullptr;
        // The leader keeps its own OpenMP place while the team runs (see
        // runtime::LeaderPlaceGuard): its serial round step must not share a
        // core with a bound worker spinning at the next worksharing barrier.
        // The team runs one thread a core under active binding: spread where
        // the places pair SMT siblings and it fits on distinct cores
        // (runtime::TeamCorePlacement::spreads, no syscall) (the batch-one
        // member teams ask the same question, so a pipeline call's regions of
        // one width share their places) with the bind-var elsewhere, and,
        // narrower than the budget it resolved from (the physical cores capped
        // it), under runtime::TeamCorePlacement for what the places leave. The
        // body is one lambda entered by either construct.
        const int requested =
            thread_budget > 1 ? thread_budget : omp_get_max_threads();
        const bool spread_clause = runtime::TeamCorePlacement::spreads(team);
        // The persistent team (detail::calling_thread_team): where it serves,
        // the solve runs on the calling thread's persistent team, the one a
        // batch-one member team that ran this shot just left, so its workers
        // are warm and no region wakes a sleeping OpenMP team at every round's
        // barrier (libomp's passive default on Apple silicon); under an OpenMP
        // binding or OMP_WAIT_POLICY=active the region runs it, as the caller
        // asked. The body is the
        // region's: tasks claimed dynamically (here from one counter), the
        // round step on member 0 between two barriers in place of the single.
        detail::PersistentTeam* const persistent =
            spread_clause ? nullptr
                          : detail::calling_thread_team(team, true);
        const runtime::TeamCorePlacement cores(
            team, persistent != nullptr ? team : requested,
            spread_clause || omp_get_proc_bind() == omp_proc_bind_spread);
        const runtime::LeaderPlaceGuard leader(cores.active() ? 1 : team,
                                               spread_clause);
        // One round's task cursor and the persistent team's barrier; the
        // OpenMP region uses its own worksharing and barriers instead.
        std::atomic<int> next_task{0};
        detail::SpinBarrier round_barrier;
        round_barrier.count = team;
        std::mutex park;
        const auto run_task = [&](int index, int shards, int target,
                                  lsd_detail::WorkerSlot& slot) {
            try {
                if (index < shards) {
                    select_heap_shard(target, index);
                } else {
                    const int id =
                        frozen_ids_[static_cast<size_t>(index - shards)];
                    if (id != target) {
                        select_for_cluster(id, slot.scratch);
                    }
                }
            } catch (...) {
                const std::lock_guard<std::mutex> hold(park);
                if (!worker_error_) {
                    worker_error_ = std::current_exception();
                }
            }
        };
        // The round step, on one thread between the selections and the next
        // round (see the single below).
        const auto round_step = [&](int width) {
            ++parallel_stats_.parallel_rounds;
            parallel_stats_.team_size = width;
            if (worker_error_) {
                phase_ = lsd_detail::RoundPhase::Abort;
            } else {
                try {
                    // The sharded cluster's tops become its selection
                    // before anything is applied.
                    reduce_shard_selection();
                    phase_ = wavefront_step(syndrome, llrs, true);
                } catch (...) {
                    worker_error_ = std::current_exception();
                    phase_ = lsd_detail::RoundPhase::Abort;
                }
            }
        };
        const auto team_body = [&](int member, int width, bool own_team) {
            const runtime::TeamCorePlacement::Pin pin(cores, member);
            lsd_detail::WorkerSlot& slot =
                worker_slots_[static_cast<size_t>(member)];
            // A persistent worker runs at OpenMP level 0 inside one team job.
            const int level = std::max(omp_get_level(), detail::team_job_depth());
            if (level > slot.level_seen) {
                slot.level_seen = level;
            }
            while (true) {
                const int frozen = static_cast<int>(frozen_ids_.size());
                // One index space, two kinds of task. The dominant cluster's
                // shards come first, so a dynamic schedule starts the long
                // pieces before the short ones; the remaining frozen clusters
                // follow, with the dominant one skipped because its shards
                // already covered it.
                const int target = shard_target_;
                const int shards = target >= 0 ? shard_width_ : 0;
                const int tasks = frozen + shards;
                if (own_team) {
                    // The barrier after the claims publishes every worker's
                    // selection and parked exception to the round step on
                    // member 0, which resets the cursor; the second barrier
                    // publishes phase_ and the next snapshot to every worker.
                    for (int index = next_task.fetch_add(1, std::memory_order_relaxed);
                         index < tasks;
                         index = next_task.fetch_add(1, std::memory_order_relaxed)) {
                        run_task(index, shards, target, slot);
                    }
                    round_barrier.wait();
                    if (member == 0) {
                        next_task.store(0, std::memory_order_relaxed);
                        round_step(width);
                    }
                    round_barrier.wait();
                } else {
#pragma omp for schedule(dynamic, 1)
                    for (int index = 0; index < tasks; ++index) {
                        run_task(index, shards, target, slot);
                    }
                    // The omp-for's implicit barrier has published every
                    // worker's selection and every parked exception before the
                    // single below reads them; the single's own barrier
                    // publishes phase_ and the next frozen snapshot before any
                    // worker reads them, and the next omp-for's barrier keeps
                    // that read ahead of the following single's write. No other
                    // synchronisation is needed, and none may be removed.
#pragma omp single
                    round_step(width);
                }
                if (phase_ != lsd_detail::RoundPhase::Select) {
                    break;
                }
            }
        };
        if (persistent != nullptr) {
            persistent->run(
                team,
                [&](int member, int width) { team_body(member, width, true); },
                detail::TeamJob::EveryMember);
        } else if (spread_clause) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(team)) proc_bind(spread)
            team_body(omp_get_thread_num(), omp_get_num_threads(), false);
        } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(team))
            team_body(omp_get_thread_num(), omp_get_num_threads(), false);
        }
        phase = phase_;
        // The team is gone; nothing after the join may take the shard route.
        shard_width_ = 0;
        shard_target_ = -1;
        for (const lsd_detail::WorkerSlot& slot : worker_slots_) {
            parallel_stats_.max_nesting_level =
                std::max(parallel_stats_.max_nesting_level, slot.level_seen);
        }
    }
    if (worker_error_) {
        std::exception_ptr parked = worker_error_;
        worker_error_ = nullptr;
        std::rethrow_exception(parked);
    }
    if (phase == lsd_detail::RoundPhase::Fallback) {
        return run_global_fallback(syndrome, llrs);
    }
    return finish_wavefront(syndrome, llrs);
#endif
}

// Caller-supplied LLRs of `shots` rows: their number, then every value finite.
template <typename T>
void LsdDecoder<T>::check_soft_input(std::span<const T> llrs, std::size_t shots) const {
    if (llrs.size() != shots * static_cast<std::size_t>(data_->bit_count)) {
        LDPC_THROW("llr size does not match bit_count");
    }
    if (!channel_detail::all_finite(llrs)) {
        LDPC_THROW("LsdDecoder requires finite LLR values");
    }
}

// Private prevalidated primitive. Syndrome shape/binary validation belongs to
// the owning batch or pipeline preflight. Soft-input shape/finite validation
// likewise belongs to the public solve/request boundary or to construction of
// the trusted BP/ensemble handoff. A successful wavefront certifies the
// correction.
template <typename T>
bool LsdDecoder<T>::run_solve_prevalidated(
    detail::SyndromeView syndrome,
    std::span<const T> llrs) {
    if (!channel_detail::matches_bit_count(llrs.size(), data_->bit_count)) {
        LDPC_THROW("llr size does not match bit_count");
    }
    // Note, no finiteness check here. Unlike public solve(), this entry
    // point takes BP's posteriors unvalidated. Every BP posterior is finite
    // (bounded priors and minima, alpha <= 1), so a non-finite one is
    // containment no input reaches. Every growth-key comparison in this
    // decoder goes through lsd_detail::key_cheaper, a total order over NaN as
    // well, which keeps the selection deterministic, structure-independent and
    // within the heap and sort algorithms' contract.
    const auto trim = detail::ScopeExit(
        [this]() noexcept { trim_transient_retention(); });
    return finish_solve(syndrome, run_wavefront(syndrome, llrs));
}

// `satisfied` is a certificate for the correction. Every true wavefront exit
// either observed an all-zero masked syndrome after clearing the correction,
// composed the solutions of clusters that are all valid (small-cluster
// enumeration included; see finish_wavefront), or scattered the exact
// full-matrix fallback solution over its fresh-origin columns. A failed solve
// publishes no bit.
template <typename T>
bool LsdDecoder<T>::finish_solve([[maybe_unused]] detail::SyndromeView syndrome,
                                 bool satisfied) {
#if !defined(NDEBUG) || defined(LDPC_LSD_TRACE)
    if (satisfied && !correction_satisfies(syndrome)) LDPC_THROW("LsdDecoder composed a correction that misses the syndrome");
#endif
    if (!satisfied) clear_correction();
    last_satisfied_ = satisfied;
    return satisfied;
}

// The private cluster-parallel entry. Prevalidated on exactly the terms of
// run_solve_prevalidated above (shape checked, finiteness not),
// plus a thread budget: the solve spends at most that many workers and is free
// to spend none. It falls back to the serial solve when the budget is one,
// when OpenMP is absent, when it is already inside a parallel region, or when
// no round of this shot reaches the work gate, and the answer is the same
// answer in every one of those cases, because it is the same decoder.
template <typename T>
bool LsdDecoder<T>::run_solve_prevalidated_parallel(
    detail::SyndromeView syndrome,
    std::span<const T> llrs,
    int thread_budget) {
    if (!channel_detail::matches_bit_count(llrs.size(), data_->bit_count)) {
        LDPC_THROW("llr size does not match bit_count");
    }
    const auto trim = detail::ScopeExit(
        [this]() noexcept { trim_transient_retention(); });
    const runtime::CallBudgetScope budget_scope;
    const int workers = resolve_parallel_workers(thread_budget);
    return finish_solve(syndrome, workers <= 1 ? run_wavefront(syndrome, llrs)
                                               : run_wavefront_parallel(syndrome, llrs, workers, thread_budget));
}

template <typename T>
void LsdDecoder<T>::trim_transient_retention() noexcept {
    size_t remaining = detail::retained_ceiling_mul(
        static_cast<size_t>(data_->check_count), kCandidateRetainCapacity);
    // Preserve the small buffers first, then park the larger heaps as
    // candidate spares and spend the unused allowance on the spares: this
    // exit's in slot order, then the earlier ones. Count inactive slots too:
    // their capacities survive a shot with fewer defects. No cleanup path
    // allocates: the spares never outnumber the slots and room for that many
    // is reserved here, failing which a large heap is released.
    try {
        candidate_spares_.reserve(clusters_.size());
    } catch (...) {
    }
    for (lsd_detail::Cluster& cluster : clusters_) {
        const size_t capacity = cluster.candidates.capacity();
        if (capacity <= kCandidateRetainCapacity) {
            if (capacity <= remaining) {
                remaining -= capacity;
            } else {
                std::vector<lsd_detail::CandidateEntry>().swap(cluster.candidates);
                cluster.heap_clean = 0;
            }
        }
    }
    const size_t earlier = candidate_spares_.size();
    for (lsd_detail::Cluster& cluster : clusters_) {
        if (cluster.candidates.capacity() > kCandidateRetainCapacity) {
            cluster.candidates.clear();
            if (candidate_spares_.size() < candidate_spares_.capacity()) {
                candidate_spares_.push_back(std::move(cluster.candidates));
                cluster.candidates = std::vector<lsd_detail::CandidateEntry>();
            } else {
                std::vector<lsd_detail::CandidateEntry>().swap(cluster.candidates);
            }
            cluster.heap_clean = 0;
        }
        std::vector<std::vector<lsd_detail::CandidateEntry>> empty_shards;
        cluster.shards.swap(empty_shards);
        std::vector<size_t> empty_clean;
        cluster.shard_clean.swap(empty_clean);
    }
    std::rotate(candidate_spares_.begin(),
                candidate_spares_.begin() + static_cast<std::ptrdiff_t>(earlier),
                candidate_spares_.end());
    for (std::vector<lsd_detail::CandidateEntry>& spare : candidate_spares_) {
        if (spare.capacity() <= remaining) {
            remaining -= spare.capacity();
        } else {
            std::vector<lsd_detail::CandidateEntry>().swap(spare);
        }
    }
    candidate_spares_.erase(
        std::remove_if(candidate_spares_.begin(), candidate_spares_.end(),
                       [](const std::vector<lsd_detail::CandidateEntry>& spare) noexcept {
                           return spare.capacity() == 0U;
                       }),
        candidate_spares_.end());
    for (std::vector<int>& bucket : selected_buckets_) {
        if (bucket.capacity() > kCandidateRetainCapacity) {
            std::vector<int> empty;
            bucket.swap(empty);
        }
    }
    const size_t scratch_cap = std::max(
        kCandidateRetainCapacity,
        detail::retained_ceiling_add(
            static_cast<size_t>(data_->bit_count),
            static_cast<size_t>(data_->check_count)));
    const auto trim_candidates = [scratch_cap](
                                     std::vector<lsd_detail::CandidateEntry>&
                                         values) noexcept {
        if (values.capacity() > scratch_cap) {
            std::vector<lsd_detail::CandidateEntry> empty;
            values.swap(empty);
        }
    };
    trim_candidates(scratch_.entries);
    trim_candidates(scratch_.popped);
    for (lsd_detail::WorkerSlot& worker : worker_slots_) {
        trim_candidates(worker.scratch.entries);
        trim_candidates(worker.scratch.popped);
    }
    if (retention_caps_.bounded()) trim_to_retention_caps();
}

// Bounded retention's exit step. Each family is summed over every
// materialised slot (inactive ones too: their capacities outlive a smaller
// shot) and its spares; over its cap, the spares go first, then the slot
// buffers above the reserve a slot keeps from the last slot down, and only a
// cap below the slots' reserves (a verification override) reaches the third
// pass. The byte allowance follows (below). Released buffers are swapped with empty ones and destroyed, so the
// step frees and never allocates; a released slot regrows at its next
// reset_cluster as a new slot does. A slot's lists and basis are dead once its
// solve has exited (the correction, its proof and the logical row are already
// published), so no decision reads what this releases.
template <typename T>
void LsdDecoder<T>::trim_to_retention_caps() noexcept {
    // One pass sums every family and the bytes the allowance holds; an exit
    // within every cap (every ordinary one) ends here.
    size_t bits = 0, checks = 0, boundary = 0, descriptors = fallback_solver_.basis_capacity();
    size_t held = gf2_retained_bytes(basis_pool_) + fallback_solver_.basis_retained_bytes();
    for (const lsd_detail::Cluster& cluster : clusters_) {
        bits += cluster.bits.capacity();
        checks += cluster.checks.capacity();
        boundary += cluster.boundary_checks.capacity();
        descriptors += cluster.solver.basis_capacity();
        held += slot_bytes(cluster);
    }
    const auto spare_total = [](const auto& spares) noexcept {
        size_t total = 0;
        for (const auto& spare : spares) total += spare.capacity();
        return total;
    };
    const size_t bits_spare = spare_total(bits_spares_), checks_spare = spare_total(checks_spares_);
    const size_t boundary_spare = spare_total(boundary_spares_), basis_spare = spare_total(basis_spares_);
    bits += bits_spare;
    checks += checks_spare;
    boundary += boundary_spare;
    descriptors += basis_spare;
    held += (bits_spare + checks_spare + boundary_spare) * sizeof(int) + basis_spare * sizeof(Gf2BasisVector) +
            spare_total(candidate_spares_) * sizeof(lsd_detail::CandidateEntry);
    if (refine_) held += refine_->retained_bytes();
    held += minima_bytes();
    if (bits <= retention_caps_.bits && checks <= retention_caps_.checks &&
        boundary <= retention_caps_.boundary && descriptors <= retention_caps_.descriptors &&
        held <= retention_caps_.bytes)
        return;
    const auto trim_lists = [this, &held](std::vector<int> lsd_detail::Cluster::*member,
                                          std::vector<std::vector<int>>& spares, size_t total, size_t cap) noexcept {
        while (total > cap && !spares.empty()) {
            total -= spares.back().capacity();
            held -= spares.back().capacity() * sizeof(int);
            spares.pop_back();
        }
        for (size_t floor : {kListKeep, size_t{0}}) {
            for (size_t id = clusters_.size(); id-- > 0 && total > cap;) {
                std::vector<int>& list = clusters_[id].*member;
                if (list.capacity() > floor) {
                    total -= list.capacity();
                    held -= list.capacity() * sizeof(int);
                    std::vector<int>().swap(list);
                }
            }
        }
    };
    if (bits > retention_caps_.bits)
        trim_lists(&lsd_detail::Cluster::bits, bits_spares_, bits, retention_caps_.bits);
    if (checks > retention_caps_.checks)
        trim_lists(&lsd_detail::Cluster::checks, checks_spares_, checks, retention_caps_.checks);
    if (boundary > retention_caps_.boundary)
        trim_lists(&lsd_detail::Cluster::boundary_checks, boundary_spares_, boundary, retention_caps_.boundary);
    // Basis descriptors: the slots' solvers, the fallback solver and the
    // spares.
    const size_t cap = retention_caps_.descriptors;
    while (descriptors > cap && !basis_spares_.empty()) {
        descriptors -= basis_spares_.back().capacity();
        held -= basis_spares_.back().capacity() * sizeof(Gf2BasisVector);
        basis_spares_.pop_back();
    }
    for (size_t floor : {kListKeep, size_t{0}}) {
        for (size_t id = clusters_.size(); id-- > 0 && descriptors > cap;) {
            Gf2ColumnEchelonSolver& solver = clusters_[id].solver;
            if (solver.basis_capacity() > floor) {
                descriptors -= solver.basis_capacity();
                held -= solver.basis_retained_bytes();
                solver.discard_basis();
            }
        }
        if (descriptors > cap && fallback_solver_.basis_capacity() > floor) {
            descriptors -= fallback_solver_.basis_capacity();
            held -= fallback_solver_.basis_retained_bytes();
            fallback_solver_.discard_basis();
        }
    }
    // The byte allowance: over it, the spares, the row minima and the basis
    // pool go, then the fallback solver's basis, then whole slots from the last
    // down (slots are seeded in ascending defect order, so the low prefix is
    // the one every shot reuses), and last the refinement's arena, which its
    // next solve sizes again. Each release frees and nothing allocates: the
    // slots' vector keeps the capacity it reserved at construction.
    if (held <= retention_caps_.bytes) return;
    const auto release_all = [&held](auto& spares, size_t element) noexcept {
        for (const auto& spare : spares) held -= spare.capacity() * element;
        spares.clear();
    };
    release_all(candidate_spares_, sizeof(lsd_detail::CandidateEntry));
    release_all(bits_spares_, sizeof(int));
    release_all(checks_spares_, sizeof(int));
    release_all(boundary_spares_, sizeof(int));
    release_all(basis_spares_, sizeof(Gf2BasisVector));
    held -= minima_bytes();
    std::vector<lsd_detail::RowMinima<T>>().swap(row_minima_);
    held -= gf2_retained_bytes(basis_pool_);
    basis_pool_ = Gf2BasisPool();
    held -= fallback_solver_.basis_retained_bytes();
    fallback_solver_.discard_basis();
    while (held > retention_caps_.bytes && !clusters_.empty()) {
        held -= slot_bytes(clusters_.back());
        clusters_.pop_back();
    }
    live_clusters_ = std::min(live_clusters_, static_cast<int>(clusters_.size()));
    if (held > retention_caps_.bytes && refine_) {
        lsd_detail::RefineState& state = *refine_;
        std::vector<int>().swap(state.run_bits);
        std::vector<size_t>().swap(state.run_end);
        std::vector<int>().swap(state.run_owner);
        std::vector<uint8_t>().swap(state.gated);
        std::vector<int>().swap(state.held);
        std::vector<int>().swap(state.grown);
        std::vector<int>().swap(state.round);
        std::vector<lsd_detail::RowNext>().swap(state.row_next);
    }
}

template <typename T>
size_t LsdDecoder<T>::slot_bytes(const lsd_detail::Cluster& cluster) noexcept {
    size_t bytes = gf2_retained_bytes(cluster.bits) + gf2_retained_bytes(cluster.checks) +
                   gf2_retained_bytes(cluster.boundary_checks) + gf2_retained_bytes(cluster.defects) +
                   gf2_retained_bytes(cluster.candidates) + gf2_retained_bytes(cluster.shard_clean) +
                   cluster.shards.capacity() * sizeof(std::vector<lsd_detail::CandidateEntry>) +
                   cluster.solver.retained_bytes();
    for (const auto& shard : cluster.shards) bytes += gf2_retained_bytes(shard);
    return bytes;
}

template <typename T>
size_t LsdDecoder<T>::releasable_bytes() const noexcept {
    size_t bytes = gf2_retained_bytes(basis_pool_) + fallback_solver_.basis_retained_bytes();
    for (const auto& spare : candidate_spares_) bytes += gf2_retained_bytes(spare);
    for (const auto* spares : {&bits_spares_, &checks_spares_, &boundary_spares_})
        for (const auto& spare : *spares) bytes += gf2_retained_bytes(spare);
    for (const auto& spare : basis_spares_) bytes += gf2_retained_bytes(spare);
    if (refine_) bytes += refine_->retained_bytes();
    bytes += minima_bytes();
    for (const lsd_detail::Cluster& cluster : clusters_) bytes += slot_bytes(cluster);
    return bytes;
}

#include "lsd_decoder_entries.inc"

}  // namespace ldpc

#endif  // LDPC_DECODERS_LSD_LSD_DECODER_TPP
