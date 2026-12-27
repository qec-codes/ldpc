// osd_decoder.hpp
//
// OsdDecoder<T>, ordered-statistics decoding of order 0 (OSD-0) on the CPU. Given a parity-check matrix H, a syndrome s
// and one LLR for each bit (positive favours no error, as in BpDecoder<T>::decoding_llrs), it returns a correction x
// with H x = s whenever one exists.
//
// The rule is SyndromeRowPriority: no sort. Each unsatisfied row in turn takes its supporting column of lowest signed
// LLR as pivot and is eliminated forward. The elimination stops when the syndrome is cleared; back-substitution follows
// with every free bit at 0, and H x = s is verified. The elimination is Gf2RowEchelonSolver (core/gf2_solver.hpp), the
// word operations are in core/gf2_dense.hpp and the batch loop is in core/detail/standalone_repair_batch.hpp.
//
// - With osd_refine > 0, a greedy descent over that many witnesses follows a satisfying solve. Its scratch is one
//   pointer, null while osd_refine is 0.
// - The matrix is packed and indexed once, at construction, and shared by all worker clones.
//
// The definitions are in osd_decoder.tpp, included at the bottom.

#ifndef LDPC_DECODERS_OSD_OSD_DECODER_HPP
#define LDPC_DECODERS_OSD_OSD_DECODER_HPP

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../core/error.hpp"
#include "../../core/pcm.hpp"
#include "../../core/platform.hpp"
#include "../../runtime/backend_registry.hpp"
#include "../core/batch_types.hpp"
#include "../core/channel_llr.hpp"
#include "../core/decode_request.hpp"
#include "../core/decode_result.hpp"
#include "../core/decoder_concepts.hpp"
#include "../core/detail/flat_rows.hpp"
#include "../core/detail/pool_rule.hpp"
#include "../core/detail/standalone_repair_batch.hpp"
#include "../core/gf2_dense.hpp"
#include "../core/gf2_solver.hpp"
#include "../core/logical_projection_plan.hpp"
#include "../../runtime/worker_pool.hpp"
#include "../lsd/shared/lsd_key_order.hpp"
#include "osd_options.hpp"

namespace ldpc {

namespace detail { struct WindowMatrixAccess; struct HigherOrderAccess; }
// Test-only friend
// (tests/cpp/osd_solver_parity.cpp): reads the refinement's closed
// columns and witnesses, and calls the prevalidated solve.
struct OsdRefineTestAccess;

namespace detail {
template <class Family>
class MaintainedPipelineCore;
template <typename T>
struct BpOsdFamily;
template <typename T>
class OsdSolverAdapter;
template <class Solver>
class Order0Policy;
}  // namespace detail

template <typename T>
class OsdDecoder {
    friend struct detail::WindowMatrixAccess;
    friend struct detail::HigherOrderAccess;  // higher_order/higher_order_decoder.hpp: refines after the search
    friend struct OsdRefineTestAccess;
public:
    // Clone tag for lock-free batch worker clones (see osd_decoder.tpp).
    struct CloneTag {};

    explicit OsdDecoder(const PCM& pcm, OsdOptions<T> options = {});
    OsdDecoder(const OsdDecoder& src, CloneTag);

    // Channel priors for standalone decode(syndrome) (constant across shots).
    void set_channel_probs(const std::vector<T>& channel_probs);
    void set_channel_llrs(const std::vector<T>& llrs);
    // As BpDecoder::update_llrs(), with the greatest finite value for a bound.
    void update_llrs(std::span<const float> llrs) { load_llrs(llrs); }
    void update_llrs(std::span<const double> llrs) { load_llrs(llrs); }
    // The refinement's fixed-point prior weights (osd_refine > 0;
    // channel_detail::fixed_prior_weights, one per column), handed over by the
    // owner whenever its channel changes. Ignored while osd_refine is 0.
    void set_osd_refine_priors(std::shared_ptr<const std::vector<std::int64_t>> weights);
    int osd_refine_witnesses() const noexcept { return options_.osd_refine; }

    // OSD-0 on externally-supplied soft input (e.g. BP posteriors). Returns the
    // internal correction buffer (valid until the next call).
    const std::vector<uint8_t>& solve(const std::vector<uint8_t>& syndrome,
                                      const std::vector<T>& llrs);
    // OSD-0 using the stored channel priors.
    const std::vector<uint8_t>& decode(const std::vector<uint8_t>& syndrome);

    // Generic concept entry point (SyndromeDecoder).
    DecodeResult decode(const DecodeRequest<T>& request);

    // Logical-observable projection API.
    void set_logical_observables(const PCM& logical_pcm, bool enable_logical_only = true) {
        detail::StandaloneRepairBatch::set_logical_observables(*this, logical_pcm, enable_logical_only);
    }
    void clear_logical_observables();
    bool has_logical_observables() const noexcept { return logical_enabled_; }
    int logical_observable_count() const noexcept { return logical_enabled_ ? num_logicals_ : 0; }
    bool get_logical_only() const noexcept { return logical_only_; }
    // Unlike BpOsd/BpLsd's twin setters, this one neither bumps a config
    // version nor releases the batch pool: the standalone decoder serves the
    // logical rows from owner state.
    void set_logical_only(bool enabled) { logical_only_ = enabled; }
    const std::vector<uint8_t>& solve_logical(const std::vector<uint8_t>& syndrome,
                                              const std::vector<T>& llrs);
    const std::vector<uint8_t>& decode_logical(
        const std::vector<uint8_t>& syndrome);

    // Batch decode entry points (core/detail/standalone_repair_batch.hpp).
    void batch_decode(const std::vector<std::vector<uint8_t>>& syndromes,
                      std::vector<std::vector<uint8_t>>& out_decodings,
                      int num_threads = 0) {
        detail::StandaloneRepairBatch::nested(*this, syndromes, out_decodings, num_threads, false);
    }
    void batch_decode_logical(const std::vector<std::vector<uint8_t>>& syndromes,
                              std::vector<std::vector<uint8_t>>& out_logicals,
                              int num_threads = 0) {
        detail::StandaloneRepairBatch::nested(*this, syndromes, out_logicals, num_threads, true);
    }
#ifdef LDPC_OSD_TRACE
    // Install (or clear, with nullptr) the elimination's verification trace
    // sink. Compiled only for tests/cpp/osd_solver_parity.cpp; no option,
    // build type or public setting defines LDPC_OSD_TRACE.
    void set_trace_sink(std::vector<long long>* sink) {
        row_solver_.set_trace_sink(sink);
    }
#endif

    bool last_satisfied() const noexcept { return last_satisfied_; }
    int bit_count() const noexcept { return bit_count_; }
    int check_count() const noexcept { return check_count_; }

    // ---- The batch worker pool -------------------------------------------
    // Diagnostics for the grow-only worker pool this decoder's batch APIs run
    // on (`decoders/core/detail/pool_rule.hpp`, the rule the ensemble classes
    // use): a cap frozen from the machine's worker budget at
    // construction, a per-call target of `min(cap, resolved_threads, shots)`,
    // grow-only construction and an activation prefix. A smaller call
    // therefore reports the same pool size as the larger one before it
    // (that is the retention contract), while
    // `batch_worker_active_workers()` follows the last call that reached the
    // pool, and the residual clamp the cap buys is that a request for more
    // workers than the machine has cores runs on `cap` of them rather than
    // oversubscribing. Only a configuration change releases the pool.
    //
    // "reached the pool" is the exact boundary, and it is narrower
    // than "the last call". Public batch validation runs before
    // any pool work, so a call rejected by the preflight (a
    // wrong-width row, an unusable argument) leaves the previous
    // call's active count standing: it never asked the pool for
    // anything, so there was nothing for the pool to record.
    // Every failure mode from the preparation onwards does clear
    // it (see prepare_tls), so the count always names workers
    // that ran, in the last call that reached the pool.
    int batch_worker_pool_size() const noexcept {
        return tls_pool_.constructed();
    }
    int batch_worker_active_workers() const noexcept {
        return tls_pool_.active();
    }
    uint64_t batch_worker_pool_growth_count() const noexcept {
        return tls_pool_.growth_events();
    }
    int batch_worker_pool_cap() const noexcept { return tls_pool_.cap(); }
    // The configured clone-pool byte budget, as
    // given: 0 is the scaled default.
    size_t repair_pool_budget_bytes() const noexcept {
        return options_.repair_pool_budget_bytes;
    }
    // The sentence the last admission declined by when its retained-memory
    // budget priced fewer clones than the call asked for; empty when it did
    // not. `repair_pool_budget_bytes` is what a caller changes to move it.
    const char* batch_worker_budget_decline_reason() const noexcept {
        return batch_worker_budget_decline_reason_;
    }
    // The narrowing record of the last batch (runtime::TeamNarrowing): set
    // when the pool's byte budget admitted fewer workers than the call asked
    // for (zero clones: the owner alone), empty otherwise and before any batch.
    const runtime::TeamNarrowing& last_batch_team_narrowing() const noexcept {
        return last_batch_team_narrowing_;
    }
    // Read by the BP+OSD pipeline, which prices its own pool against this
    // solver's configured budget.
    const OsdOptions<T>& options() const noexcept { return options_; }

private:
    // The BP+OSD-0 body calls the prevalidated solves.
    friend class detail::MaintainedPipelineCore<detail::BpOsdFamily<T>>;
    // The direct inter-frame pipelines reach these entries only through their
    // private double-precision policy in pipelines/order0_policy.hpp.
    friend class detail::Order0Policy<OsdDecoder<double>>;
    // The serial-ensemble+OSD-0 pipeline reaches this decoder only through the
    // narrow adapter in pipelines/detail/ensemble_postprocess_driver.hpp. It is
    // a friend rather than a public-`solve` caller because that entry point
    // revalidates a syndrome the pipeline has already validated, once per
    // failed shot. The entry it calls (`solve_prevalidated`) takes a row that
    // is finite by construction, the ensemble's publication check, and
    // re-checks the values in a debug build only (`run_solve_prevalidated`).
    // Sector composition prices its one shared terminal pool with this solver's
    // complete retained-byte ceiling through the same adapter
    // (`retained_byte_ceiling()`), without a rival estimate.
    friend class detail::OsdSolverAdapter<T>;

    // The byte-row retirement, and it is not `logical_only`, nor
    // public.
    // `logical_only` says which entry point publishes what; it does not
    // promise that `solve()` is never called, and
    // tests/cpp/osd_solver_parity.cpp pins exactly that: a logical-only
    // decoder whose `solve()` still refills the byte buffer exactly. This flag
    // is the stronger, separate promise that no caller of this instance will
    // ask for bytes, so the elimination can stop staging the full-length
    // correction row altogether, and a byte
    // request that arrives anyway is refused
    // by the row solver.
    //
    // That refusal is why the setter lives behind the adapter friendship above:
    // a public setter would let any C++ caller build an ordinary OsdDecoder
    // whose ordinary `solve()` throws. The
    // ensemble repair adapter is the one caller that can keep the promise
    // (its pipeline restores the row before a physical call of a logical-only
    // owner), so it is the one caller that may make it.
    void set_retires_byte_row(bool enabled) {
        if (retires_byte_row_ == enabled) {
            return;
        }
        // The row solver sizes its staging before this flag commits, so a
        // failed allocation leaves the decoder on its previous contract and a
        // retry runs again.
        row_solver_.configure(row_index_, !enabled);
        retires_byte_row_ = enabled;
        ++config_version_;
        tls_pool_.clear();
    }

    // The prevalidated seam (the twin of LsdDecoder's; see the comment there).
    // `run_solve` is the syndrome contract (`syndrome_detail::validate`:
    // length and binary entries) followed by `run_solve_prevalidated`, with
    // nothing between them, so the public entries keep their behaviour and
    // their cost while a caller that has already validated this exact shot
    // (the BP+OSD pipeline and the ensemble's OSD-0 adapter, both of which
    // validate the whole batch once) does not repeat it per shot. The
    // finiteness scan of caller-supplied soft input runs in `run_solve`; the
    // prevalidated core trusts a hand-off posterior, finite by construction,
    // and re-checks it in a debug build only. The prevalidated
    // entries take borrowed spans because a batch caller lends one syndrome
    // row and one compact aggregate-LLR row;
    // vectors convert implicitly, so owner callers pass vectors. The solve
    // is synchronous and retains neither view.
    //
    // Core solve. Delegates the elimination to row_solver_, which fills its own
    // packed solution() always and its expanded decoding() bytes only when
    // want_bytes. Returns whether H*x = s was satisfied.
    bool run_solve(const std::vector<uint8_t>& syndrome, const std::vector<T>& llrs,
                   bool want_bytes);
    void check_soft_input(std::span<const T> llrs, std::size_t shots = 1) const;
    bool run_solve_prevalidated(detail::SyndromeView syndrome,
                                std::span<const T> llrs,
                                bool want_bytes);
    const std::vector<uint8_t>& solve_prevalidated(
        detail::SyndromeView syndrome,
        std::span<const T> llrs);
    const std::vector<uint8_t>& solve_logical_prevalidated(
        detail::SyndromeView syndrome,
        std::span<const T> llrs);
    void size_scratch();
    // The grow-only heap this clone still holds, for the pipelines' retention
    // diagnostic: the elimination's copy-on-write row slots, views and
    // per-row bookkeeping, plus this decoder's own scratch. The shared
    // immutable state (`packed_pcm_`, `row_index_`,
    // `logical_projection_plan_`) is not counted: one copy serves every
    // clone, so the pool's owner reports it once.
    size_t retained_bytes() const noexcept {
        return row_solver_.retained_bytes() +
               gf2_retained_bytes(channel_llrs_) +
               gf2_retained_bytes(request_llrs_scratch_) +
               gf2_retained_bytes(logical_decoding_) +
               (refine_ ? sizeof(RefineScratch) + refine_->retained_bytes() : 0U);
    }
    // Complete post-solve heap ceiling for one clone. Order-0 OSD sizes every
    // elimination buffer in Gf2RowEchelonSolver::configure() and never grows
    // one in solve(). Price twice the construction-time capacities so vector
    // allocation rounding/geometric capacity cannot cross the advertised
    // bound in a freshly constructed clone. Logical shape changes invalidate
    // the worker pool before any clone is refreshed.
    size_t retained_byte_ceiling() const noexcept {
        return detail::retained_ceiling_mul(2U, retained_bytes());
    }
    // Sizes the pool under the shared pool rule and returns the count it
    // activated, which is what the batch loop must use as its worker count:
    // the parallel region indexes the pool.
    int prepare_tls(int thread_count, size_t shots);

    // The flat batch entry point. Private, like every other flat entry in this
    // tree: the language binding reaches it through detail::FlatBatchAccess,
    // so the shipped nested signatures gain no flat overload. Its contract is
    // the standalone families' one (core/detail/standalone_repair_batch.hpp);
    // `satisfied` takes the solve's own `last_satisfied()` (the solve's
    // working syndrome cleared), the flag the binding publishes as the shot's
    // proof.
    void batch_decode_flat(detail::SyndromeRowsView syndromes,
                           detail::MutableRowsView out,
                           int num_threads,
                           bool logical_output,
                           bool binary_validated = false,
                           std::uint8_t* satisfied = nullptr,
                           std::span<const T> llrs = {}) {
        detail::StandaloneRepairBatch::flat(*this, syndromes, out, num_threads, logical_output,
                                            binary_validated, satisfied, llrs);
    }
    friend struct detail::FlatBatchAccess;
    friend struct detail::StandaloneRepairBatch;

    // This class is order 0; ../higher_order/ holds the higher orders.
    static void validate_options(const OsdOptions<T>& options);

    int check_count_;
    int bit_count_;
    int words_;
    OsdOptions<T> options_;

    // Read-only, shared across clones.
    std::shared_ptr<const std::vector<uint64_t>> packed_pcm_;
    // The elimination's immutable view of packed_pcm_ (the pristine column ->
    // row incidence and the per-row support windows), which owns a handle to
    // the words it describes. Built once per decoder and shared, so a pool of
    // T clones pays for one index.
    std::shared_ptr<const Gf2RowMatrixIndex> row_index_;
    std::shared_ptr<const detail::PackedLogicalProjectionPlan>
        logical_projection_plan_;

    // Channel priors for standalone decode.
    std::vector<T> channel_llrs_;
    template <typename Source>
    void load_llrs(std::span<const Source> llrs) {
        channel_detail::load_bounded_llrs(llrs, std::span<T>(channel_llrs_), std::numeric_limits<T>::max());
        weigh_channel_llrs();
        ++config_version_;
    }
    // The refinement's prior weights of channel_llrs_, where one runs.
    void weigh_channel_llrs();
    // Per-shot BSC -> LLR conversion storage for DecodeRequest. Kept separate
    // so a request cannot overwrite the configured standalone channel.
    std::vector<T> request_llrs_scratch_;

    // Logical config.
    int num_logicals_ = 0;
    bool logical_enabled_ = false;
    bool logical_only_ = false;
    bool retires_byte_row_ = false;
    // Re-sizes the row solver's one-byte-per-bit staging to the current
    // publication contract. Configuration-time only: it resets the
    // elimination's scratch, which no shot may see move.
    void refresh_row_solver_staging() {
        row_solver_.configure(row_index_, !retires_byte_row_);
    }

    // Per-shot mutable scratch (per-clone; never shared). The elimination's own
    // scratch (copy-on-write row slots and views, working syndrome, pivots,
    // packed solution and expanded correction bytes)
    // lives inside row_solver_.
    Gf2RowEchelonSolver row_solver_;
    std::vector<uint8_t> logical_decoding_;
    bool last_satisfied_ = false;

    // Batch clone pool.
    runtime::WorkerPool<OsdDecoder, detail::PoolRule> tls_pool_;
    uint64_t config_version_ = 0;
    uint64_t last_config_version_ = 0;
    // Written by every prepare_tls; a static string or the empty string, so a
    // clone copies a pointer and owns nothing.
    const char* batch_worker_budget_decline_reason_ = "";
    runtime::TeamNarrowing last_batch_team_narrowing_{};
    // The refinement after OSD-0 (osd_refine > 0). Its scratch is one RefineScratch behind refine_, created and
    // sized once in size_scratch() and counted in retained_bytes(). With
    // osd_refine 0 refine_ stays null: the decoder holds one null pointer for
    // the refinement and no scratch. A clone builds its own in size_scratch(),
    // so no two decoders share one.
    std::shared_ptr<const std::vector<std::int64_t>> refine_weights_;
    // A column's place in the reservoir's order as integers: key_bits (the
    // key_cheaper order: NaN last, signed zeros tied), then the column. One
    // word for a float key, a pair for a double key.
    using RefineImage = std::conditional_t<sizeof(T) == 4, std::uint64_t,
                                           std::pair<lsd_detail::KeyBits<T>, int>>;
    struct RefineScratch {
        std::vector<uint8_t> mark;        // per column: a pivot (selection), then on the restore list (descent)
        std::vector<RefineImage> heap;    // the reservoir while it is selected: a short list, a heap or every column
        std::vector<RefineImage> sorted;  // the radix sort's second buffer
        std::vector<int> cand;            // the reservoir, ascending (signed LLR, column)
        std::vector<int> closed;          // the closed free columns, in closing order: the witnesses
        std::vector<int> bits;            // each witness's columns, concatenated
        std::vector<size_t> end;          // each witness's end in bits
        std::vector<uint64_t> basis;      // the closure's basis vectors, in joining order
        std::vector<uint64_t> column;     // the column being reduced, as one vector
        std::vector<uint64_t> held;       // the checks some basis vector holds
        std::vector<int32_t> basis_col;   // each basis vector's column of H
        std::vector<int32_t> pivot_of;    // per check: the basis vector pivoting on it, or -1
        size_t retained_bytes() const noexcept {
            return gf2_retained_bytes(mark) + gf2_retained_bytes(heap) + gf2_retained_bytes(sorted) +
                   gf2_retained_bytes(cand) + gf2_retained_bytes(closed) + gf2_retained_bytes(bits) +
                   gf2_retained_bytes(end) + gf2_retained_bytes(basis) + gf2_retained_bytes(column) +
                   gf2_retained_bytes(held) + gf2_retained_bytes(basis_col) + gf2_retained_bytes(pivot_of);
        }
    };
    std::unique_ptr<RefineScratch> refine_;  // null while osd_refine is 0
    // A reservoir of 4W >= bit_count / kRefineFullSelectRatio columns
    // is taken by one partition of every column's image instead of the
    // bounded heap, whose replacements cost more once the reservoir is
    // that large. Both keep the same columns in the same order.
    static constexpr size_t kRefineFullSelectRatio = 64;
    // The reservoir's short list (refine_select_candidates): the columns at or
    // before a threshold key, put in order by a stable radix sort of their key
    // bits. The threshold is an order statistic of kRefineSampleRoots x
    // sqrt(columns) evenly spaced keys of the row: the reservoir's expected
    // share of the sample, the pivots counted in, plus kRefineSpread standard
    // deviations of that count and kRefineSlack. The list holds at most
    // kRefineRoom times the reservoir and the pivots (refine_list_room) and is
    // taken when one and a half times its expected length fits; the pass over
    // the row reads kRefineBlock keys at once (refine_reach_mask).
    static constexpr size_t kRefineSampleRoots = 2;
    static constexpr size_t kRefineSpread = 4;
    static constexpr size_t kRefineSlack = 4;
    static constexpr size_t kRefineRoom = 4;
    static constexpr size_t kRefineBlock = 32;
    size_t refine_list_room(size_t cap) const noexcept {
        const size_t pivots = static_cast<size_t>(std::min(check_count_, bit_count_));
        return std::min(static_cast<size_t>(bit_count_), kRefineRoom * (cap + pivots));
    }
    // The keys of one block that are not above `tau` (at or before it, or
    // NaN) one bit a key. A compare a vector of keys into bytes, then eight
    // bytes a multiply into eight bits; kept out of its caller so the loop
    // stays the vector one.
    LDPC_NOINLINE static std::uint32_t refine_reach_mask(const T* key, T tau) noexcept {
        std::uint8_t reach[kRefineBlock];
        for (size_t at = 0; at < kRefineBlock; ++at) reach[at] = !(key[at] > tau) ? 1U : 0U;
        std::uint32_t mask = 0U;
        if constexpr (std::endian::native == std::endian::little) {
            for (size_t part = 0; part < kRefineBlock / 8; ++part) {
                std::uint64_t bytes;
                std::memcpy(&bytes, reach + 8 * part, 8);
                mask |= static_cast<std::uint32_t>((bytes * 0x0102040810204080ULL) >> 56) << (8 * part);
            }
        } else {
            for (size_t at = 0; at < kRefineBlock; ++at) mask |= static_cast<std::uint32_t>(reach[at]) << at;
        }
        return mask;
    }
    // The closure's basis over the checks (refine_close_checks). A vector is
    // refine_check_words() words of checks, then refine_coef_words() words
    // naming the basis vectors' columns it sums; the basis holds at most
    // min(checks, bits) vectors, so its bytes follow the matrix shape alone.
    size_t refine_check_words() const noexcept { return (static_cast<size_t>(check_count_) + 63U) >> 6; }
    size_t refine_coef_words() const noexcept {
        return (static_cast<size_t>(std::min(check_count_, bit_count_)) >> 6) + 1U;
    }
    bool refine_select_candidates(const T* key, size_t cap, size_t marked);
    void refine_close_checks();
    void refine_after_order0(detail::SyndromeView syndrome, std::span<const T> llrs, bool want_bytes);
};

}  // namespace ldpc

#include "osd_decoder.tpp"

namespace ldpc {
static_assert(SyndromeDecoder<OsdDecoder<float>, float>,
              "OsdDecoder<float> must satisfy SyndromeDecoder");
static_assert(SyndromeDecoder<OsdDecoder<double>, double>,
              "OsdDecoder<double> must satisfy SyndromeDecoder");
}  // namespace ldpc

#endif  // LDPC_DECODERS_OSD_OSD_DECODER_HPP
