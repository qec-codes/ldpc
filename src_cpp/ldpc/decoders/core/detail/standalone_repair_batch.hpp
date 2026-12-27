// standalone_repair_batch.hpp
//
// The batch code that OsdDecoder and LsdDecoder share: the engine, the flat and
// the nested entry, the installation of logical observables and the logical
// rows of a DecodeRequest.
//
// A family befriends StandaloneRepairBatch and keeps its own solve, its
// configuration refresh and prepare_tls(), which returns the number of workers
// it activated. This code reads the family's channel, logical state and pool by
// the same member names, so a new family needs the same members and the same
// contract.

#ifndef LDPC_DECODERS_CORE_DETAIL_STANDALONE_REPAIR_BATCH_HPP
#define LDPC_DECODERS_CORE_DETAIL_STANDALONE_REPAIR_BATCH_HPP

#include "../../../core/error.hpp"
#include "../../../core/pcm.hpp"
#include "../batch_types.hpp"
#include "../decode_request.hpp"
#include "../decode_result.hpp"
#include "../logical_projection_plan.hpp"
#include "batch_shot_failure.hpp"
#include "flat_rows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ldpc {
namespace detail {

struct StandaloneRepairBatch {
    // Installs a logical matrix; one with no rows clears. Everything the new
    // matrix needs is allocated before anything is installed, so a failed
    // allocation leaves the old configuration whole. The row stays grow-only
    // (retained capacity), as an assign keeps it. The pool is released.
    template <class Owner>
    static void set_logical_observables(Owner& owner, const PCM& logical_pcm,
                                        bool enable_logical_only) {
        const PCM canonical(logical_pcm.check_count, logical_pcm.bit_count,
                            logical_pcm.csr_ptr, logical_pcm.csr_ind);
        if (canonical.bit_count != owner.bit_count()) {
            LDPC_THROW("logical_pcm bit_count does not match decoder bit_count");
        }
        if (canonical.check_count == 0) {
            owner.clear_logical_observables();
            return;
        }
        auto projection = std::make_shared<const PackedLogicalProjectionPlan>(
            PackedLogicalProjectionPlan::build(canonical));
        const auto rows = static_cast<std::size_t>(canonical.check_count);
        std::vector<std::uint8_t> grown;
        if (owner.logical_decoding_.capacity() < rows) grown.assign(rows, 0U);
        owner.num_logicals_ = canonical.check_count;
        owner.logical_projection_plan_ = std::move(projection);
        if (grown.empty()) owner.logical_decoding_.assign(rows, 0U); else owner.logical_decoding_.swap(grown);
        owner.logical_enabled_ = true;
        owner.logical_only_ = enable_logical_only;
        ++owner.config_version_;
        owner.tls_pool_.clear();
    }

    // A DecodeRequest's logical rows, projected from the solve's packed
    // correction when logical observables are set.
    template <class Owner>
    static void project_request(const Owner& owner, const std::uint64_t* words,
                                DecodeResult& result) {
        if (!owner.logical_enabled_) return;
        result.logicals.assign(static_cast<std::size_t>(owner.num_logicals_), 0U);
        owner.logical_projection_plan_->project_words(words, result.logicals);
        result.has_logicals = true;
    }

    // It addresses one row at a time, so a flat block and nested rows are the
    // same to it. Each row was checked by its entry, and the solve is the
    // prevalidated one. It zeroes nothing: the solve writes every byte of its
    // row (a test build checks that through poison_rows_for_overwrite_check()).
    // Rows that a raising batch never reached were zeroed by whoever allocated
    // them. Shots are scheduled statically, and the exception of the lowest
    // failing shot is rethrown.
    //
    // The engine, one body for both shapes. `satisfied`, when given, takes the
    // solve's own last_satisfied() a shot; `llrs`, when not empty, holds a row
    // of LLRs for each shot in place of the owner's channel.
    template <class Owner, typename InRows, typename OutRows, typename T>
    static void run_rows(Owner& owner, InRows syndromes, OutRows out,
                         int num_threads, bool want_logical,
                         std::uint8_t* satisfied, std::span<const T> llrs) {
        const std::size_t batch_size = syndromes.shots;
        const auto bits = static_cast<std::size_t>(owner.bit_count());
        poison_rows_for_overwrite_check(out);
        owner.last_batch_team_narrowing_ = {};
        if (batch_size == 0) {
            // Nothing to run: activate nothing and retain everything, which
            // is the pool rule's own answer for an empty call.
            owner.tls_pool_.deactivate();
            return;
        }
        // The activated count: the parallel region indexes the pool, and the
        // pool's target already clamps to the shots.
        const int pooled_threads = owner.prepare_tls(
            batch_detail::resolve_thread_count<
                batch_detail::SerialThreadFallback::ForceSingle>(num_threads),
            batch_size);
        const int thread_count = std::max(1, pooled_threads);
        BatchShotFailure failure;
        batch_detail::run_static_shots(
            static_cast<int>(batch_size), thread_count, [&](int shot, int thread) {
                run_contained(failure, shot, [&]() {
                    Owner& worker = pooled_threads == 0
                                        ? owner
                                        : owner.tls_pool_[static_cast<std::size_t>(thread)];
                    const SyndromeView syndrome =
                        syndromes.row(static_cast<std::size_t>(shot));
                    const std::span<const T> soft =
                        llrs.empty() ? std::span<const T>(worker.channel_llrs_)
                                     : llrs.subspan(static_cast<std::size_t>(shot) * bits, bits);
                    const std::vector<std::uint8_t>& decoded =
                        want_logical ? worker.solve_logical_prevalidated(syndrome, soft)
                                     : worker.solve_prevalidated(syndrome, soft);
                    const MutableRowView row = out.row(static_cast<std::size_t>(shot));
                    std::copy(decoded.begin(), decoded.end(), row.begin());
                    if (satisfied != nullptr) {
                        satisfied[static_cast<std::size_t>(shot)] =
                            worker.last_satisfied() ? std::uint8_t{1} : std::uint8_t{0};
                    }
                });
            });
        failure.rethrow_if_failed();
    }

    // The caller owns `out`, so a call is refused before anything is written,
    // in this order: a logical call without logical observables, the rows, the
    // LLRs, the shape of `out`. If the call raises later, `out` is zeroed.
    //
    // The flat entry. `binary_validated` says every byte is 0 or 1 already
    // (the binding checked it, a bool block, or expanded packed bits); the
    // row walk then reduces to its shape checks.
    template <class Owner, typename T>
    static void flat(Owner& owner, SyndromeRowsView syndromes, MutableRowsView out,
                     int num_threads, bool logical_output, bool binary_validated,
                     std::uint8_t* satisfied, std::span<const T> llrs) {
        if (logical_output && !owner.logical_enabled_) {
            LDPC_THROW("logical observables not set");
        }
        if (binary_validated) {
            syndrome_detail::validate_batch_shape(syndromes, owner.check_count());
        } else {
            syndrome_detail::validate_batch(syndromes, owner.check_count());
        }
        if (!llrs.empty()) owner.check_soft_input(llrs, syndromes.shots);
        const std::size_t width = static_cast<std::size_t>(
            logical_output ? owner.num_logicals_ : owner.bit_count());
        if (out.shots != syndromes.shots || out.width != width) {
            LDPC_THROW("flat batch output block does not match the call shape");
        }
        const ZeroRowsOnUnwind zero_if_raised(out);
        run_rows(owner, syndromes, out, num_threads, logical_output, satisfied, llrs);
    }

    // Refused in this order, before anything is resized: an output that is the
    // input, a logical call without logical observables, the rows. The rows are
    // allocated zeroed before the engine runs.
    //
    // The nested entries, on the direct row path: the engine reads and writes
    // the caller's own rows.
    template <class Owner>
    static void nested(Owner& owner,
                       const std::vector<std::vector<std::uint8_t>>& syndromes,
                       std::vector<std::vector<std::uint8_t>>& out, int num_threads,
                       bool logical) {
        batch_detail::reject_outer_alias(syndromes, out);
        if (logical && !owner.logical_enabled_) {
            LDPC_THROW("logical observables not set");
        }
        syndrome_detail::validate_batch(syndromes, owner.check_count());
        run_rows(owner,
                 make_nested_syndrome_rows(syndromes,
                                           static_cast<std::size_t>(owner.check_count())),
                 allocate_nested_rows(out, syndromes.size(),
                                      static_cast<std::size_t>(logical ? owner.num_logicals_
                                                                       : owner.bit_count())),
                 num_threads, logical, nullptr, std::span(std::as_const(owner.channel_llrs_)).first(0));
    }
};

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_DETAIL_STANDALONE_REPAIR_BATCH_HPP
