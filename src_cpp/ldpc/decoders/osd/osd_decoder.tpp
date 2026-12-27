// osd_decoder.tpp
//
// Definitions of OsdDecoder<T> (osd_decoder.hpp). The matrix is packed and
// indexed once, at construction, into shared constants that all worker clones
// read; row_solver_ copies only the rows that a shot changes.
//
// The elimination is in core/gf2_solver.hpp, the word operations in
// core/gf2_dense.hpp and the batch loop in
// core/detail/standalone_repair_batch.hpp. Extend them there.

#ifndef LDPC_DECODERS_OSD_OSD_DECODER_TPP
#define LDPC_DECODERS_OSD_OSD_DECODER_TPP

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <utility>
#include <variant>

namespace ldpc {

// This class is order 0; ../higher_order/ holds the higher orders. The check is
// here so that every constructor and clone shares it.
template <typename T>
void OsdDecoder<T>::validate_options(const OsdOptions<T>& options) {
    validate_osd_options(options);
}

template <typename T>
void OsdDecoder<T>::size_scratch() {
    // Sizing the elimination up front keeps
    // every allocation on the constructing thread: a batch worker clone is
    // built before the OpenMP region, so no shot inside one ever allocates.
    row_solver_.configure(row_index_, !retires_byte_row_);
    request_llrs_scratch_.assign(
        static_cast<size_t>(bit_count_), static_cast<T>(0));
    if (options_.osd_refine > 0) {
        // The refinement's bounds: a 4W reservoir, W witnesses, each witness
        // its column plus at most min(checks, bits) pivots, at most W closed
        // columns plus every pivot newly on the restore list, and a basis of
        // at most min(checks, bits) vectors over the checks.
        const size_t w = static_cast<size_t>(options_.osd_refine);
        const size_t pivots = static_cast<size_t>(std::min(check_count_, bit_count_));
        refine_ = std::make_unique<RefineScratch>();
        RefineScratch& r = *refine_;
        r.mark.assign(static_cast<size_t>(bit_count_), 0U);
        // A full selection holds every column, a short list its room
        // (refine_select_candidates).
        r.heap.reserve(4 * w * kRefineFullSelectRatio >= static_cast<size_t>(bit_count_)
                                 ? static_cast<size_t>(bit_count_) : std::max(4 * w, refine_list_room(4 * w)));
        r.sorted.reserve(refine_list_room(4 * w));
        r.cand.reserve(4 * w);
        r.closed.reserve(w);
        r.end.reserve(w);
        r.bits.reserve(w * (pivots + 1));
        row_solver_.reserve_refinement(w + pivots);
        const size_t vector_words = refine_check_words() + refine_coef_words();
        r.basis.assign(pivots * vector_words, 0ULL);
        r.column.assign(vector_words, 0ULL);
        r.held.assign(refine_check_words(), 0ULL);
        r.basis_col.assign(pivots, 0);
        r.pivot_of.assign(static_cast<size_t>(check_count_), -1);
    }
}

template <typename T>
OsdDecoder<T>::OsdDecoder(const PCM& pcm, OsdOptions<T> options)
    : check_count_(0),
      bit_count_(0),
      words_(0),
      options_(options) {
    runtime::validate_process_simd_backend_cap();
    validate_options(options_);
    const PCM graph(pcm.check_count, pcm.bit_count,
                    pcm.csr_ptr, pcm.csr_ind);
    check_count_ = graph.check_count;
    bit_count_ = graph.bit_count;
    words_ = gf2_words(graph.bit_count);
    auto packed = std::make_shared<std::vector<uint64_t>>(
        static_cast<size_t>(check_count_) * static_cast<size_t>(words_), 0ULL);
    gf2_pack_csr(graph, packed->data(), words_);
    packed_pcm_ = packed;
    row_index_ = gf2_build_row_matrix_index(packed_pcm_, check_count_, bit_count_);
    channel_llrs_.assign(static_cast<size_t>(bit_count_), static_cast<T>(0));
    size_scratch();
}

template <typename T>
void OsdDecoder<T>::set_channel_probs(const std::vector<T>& channel_probs) {
    if (!channel_detail::matches_bit_count(channel_probs.size(), bit_count_)) {
        LDPC_THROW("channel_probs size does not match bit_count");
    }
    channel_detail::validate_finite_channel_probabilities(channel_probs);
    // The refinement's weights first: a failed allocation then changes nothing.
    std::shared_ptr<const std::vector<std::int64_t>> weights;
    if (options_.osd_refine > 0)
        weights = std::make_shared<const std::vector<std::int64_t>>(
            channel_detail::fixed_prior_weights_from_probs<T>(channel_probs));
    for (int i = 0; i < bit_count_; ++i) {
        channel_llrs_[static_cast<size_t>(i)] =
            channel_detail::bsc_prob_to_llr_prevalidated<T>(
                channel_probs[static_cast<size_t>(i)]);
    }
    if (weights) set_osd_refine_priors(std::move(weights));
    ++config_version_;
}

template <typename T>
void OsdDecoder<T>::weigh_channel_llrs() {
    if (options_.osd_refine > 0)
        set_osd_refine_priors(std::make_shared<const std::vector<std::int64_t>>(
            channel_detail::fixed_prior_weights_from_llrs<T>(channel_llrs_)));
}

template <typename T>
void OsdDecoder<T>::set_channel_llrs(const std::vector<T>& llrs) {
    if (!channel_detail::matches_bit_count(llrs.size(), bit_count_)) {
        LDPC_THROW("channel_llrs size does not match bit_count");
    }
    channel_detail::validate_finite_llrs(llrs);
    std::shared_ptr<const std::vector<std::int64_t>> weights;
    if (options_.osd_refine > 0)
        weights = std::make_shared<const std::vector<std::int64_t>>(
            channel_detail::fixed_prior_weights_from_llrs<T>(llrs));
    std::copy(llrs.begin(), llrs.end(), channel_llrs_.begin());
    if (weights) set_osd_refine_priors(std::move(weights));
    ++config_version_;
}

template <typename T>
bool OsdDecoder<T>::run_solve(const std::vector<uint8_t>& syndrome,
                              const std::vector<T>& llrs, bool want_bytes) {
    syndrome_detail::validate(syndrome, check_count_);
    if (llrs.data() != channel_llrs_.data()) {
        check_soft_input(std::span<const T>(llrs));
    }
    return run_solve_prevalidated(syndrome, llrs, want_bytes);
}

// Caller-supplied soft input of `shots` rows: its length, then every value
// finite. The configured channel was validated when it was stored.
template <typename T>
void OsdDecoder<T>::check_soft_input(std::span<const T> llrs, std::size_t shots) const {
    if (llrs.size() != shots * static_cast<std::size_t>(bit_count_)) {
        LDPC_THROW("llr size does not match bit_count");
    }
    if (!channel_detail::all_finite(llrs)) {
        LDPC_THROW("OSD soft input (a BP posterior or channel LLR values) must be finite");
    }
}

// Private prevalidated primitive. The owning batch or pipeline has already
// validated this exact syndrome: length and binary entries, which is what
// syndrome_detail::validate above checks. Its soft input is the configured
// channel or a hand-off posterior, finite by construction: a BP posterior
// under the bounded message rule (bp/shared/bp_numerics.hpp), an ensemble row
// under its publication check. A debug build re-checks the values.
template <typename T>
bool OsdDecoder<T>::run_solve_prevalidated(
    detail::SyndromeView syndrome,
    std::span<const T> llrs,
    bool want_bytes) {
    if (!channel_detail::matches_bit_count(llrs.size(), bit_count_)) {
        LDPC_THROW("llr size does not match bit_count");
    }
#ifndef NDEBUG
    if (llrs.data() != channel_llrs_.data()) {
        check_soft_input(llrs);
    }
#endif
    // The elimination itself (per-shot row restore, pivot-column selection,
    // forward elimination with row swaps, working-syndrome maintenance and
    // bit-packed back-substitution) lives in Gf2RowEchelonSolver
    // (decoders/core/gf2_solver.hpp); see that class for the algorithm and for
    // why its lazy rows and candidate enumeration cannot change a decision.
    last_satisfied_ = row_solver_.solve(syndrome, llrs.data(), want_bytes);
    if (options_.osd_refine > 0 && last_satisfied_) {
        // An owner that takes the keyword hands its priors over with its
        // channel; one that does not refuses the keyword, so this is an
        // internal invariant made loud.
        if (!refine_weights_) LDPC_THROW("OsdDecoder refinement needs the owner's prior weights");
        refine_after_order0(syndrome, llrs, want_bytes);
    }
    return last_satisfied_;
}

template <typename T>
const std::vector<uint8_t>& OsdDecoder<T>::solve(const std::vector<uint8_t>& syndrome,
                                                 const std::vector<T>& llrs) {
    run_solve(syndrome, llrs, true);
    return row_solver_.decoding();
}

template <typename T>
const std::vector<uint8_t>& OsdDecoder<T>::solve_prevalidated(
    detail::SyndromeView syndrome,
    std::span<const T> llrs) {
    run_solve_prevalidated(syndrome, llrs, true);
    return row_solver_.decoding();
}

template <typename T>
const std::vector<uint8_t>& OsdDecoder<T>::decode(
    const std::vector<uint8_t>& syndrome) {
    run_solve(syndrome, channel_llrs_, true);
    return row_solver_.decoding();
}

template <typename T>
void OsdDecoder<T>::clear_logical_observables() {
    logical_enabled_ = false;
    logical_only_ = false;
    num_logicals_ = 0;
    logical_projection_plan_.reset();
    logical_decoding_.clear();
    // Nothing left to publish logically, so the staging promise lapses with
    // the observables that justified it.
    retires_byte_row_ = false;
    refresh_row_solver_staging();
    ++config_version_;
    tls_pool_.clear();
}

template <typename T>
const std::vector<uint8_t>& OsdDecoder<T>::solve_logical(const std::vector<uint8_t>& syndrome,
                                                         const std::vector<T>& llrs) {
    if (!logical_enabled_) {
        LDPC_THROW("logical observables not set");
    }
    run_solve(syndrome, llrs, false);  // no byte expansion
    logical_projection_plan_->project_words(row_solver_.solution().data(),
                                            logical_decoding_);
    return logical_decoding_;
}

template <typename T>
const std::vector<uint8_t>& OsdDecoder<T>::solve_logical_prevalidated(
    detail::SyndromeView syndrome,
    std::span<const T> llrs) {
    if (!logical_enabled_) {
        LDPC_THROW("logical observables not set");
    }
    run_solve_prevalidated(syndrome, llrs, false);  // no byte expansion
    logical_projection_plan_->project_words(row_solver_.solution().data(),
                                            logical_decoding_);
    return logical_decoding_;
}

template <typename T>
const std::vector<uint8_t>& OsdDecoder<T>::decode_logical(
    const std::vector<uint8_t>& syndrome) {
    return solve_logical(syndrome, channel_llrs_);
}

template <typename T>
OsdDecoder<T>::OsdDecoder(const OsdDecoder& src, CloneTag)
    : check_count_(src.check_count_),
      bit_count_(src.bit_count_),
      words_(src.words_),
      options_(src.options_),
      packed_pcm_(src.packed_pcm_),       // shared read-only
      row_index_(src.row_index_),         // shared read-only
      logical_projection_plan_(src.logical_projection_plan_),
      channel_llrs_(src.channel_llrs_),
      num_logicals_(src.num_logicals_),
      logical_enabled_(src.logical_enabled_),
      logical_only_(src.logical_only_),
      // Carried before size_scratch(): it is what decides whether this clone
      // allocates the full-length correction row at all.
      retires_byte_row_(src.retires_byte_row_),
      refine_weights_(src.refine_weights_) {
    size_scratch();
    if (logical_enabled_) {
        logical_decoding_.assign(static_cast<size_t>(num_logicals_), 0U);
    }
}

// The pool rule (decoders/core/detail/pool_rule.hpp), the same one the
// ensemble classes run on: the pool only ever appends, up to a cap frozen from
// the machine's worker budget, and each call activates its own prefix.
//
// The logical-configuration refresh runs over the whole retained pool: a clone
// appended by this call is cloned from `*this` and is already current, while a
// clone retained from an earlier call may not be.
template <typename T>
int OsdDecoder<T>::prepare_tls(int thread_count, size_t shots) {
    // The diagnostic describes the last attempted call. The runtime owner's
    // `activate()` clears the active prefix before its reserve or first slot
    // build, so a throw inside it already leaves `active() == 0`; the retained
    // configuration refresh above it can throw too, so the prefix is cleared
    // here first and no failure mode leaves the previous call's count visible
    // on `batch_worker_active_workers()`. Retained clones and the grow-only invariant are untouched:
    // `deactivate()` moves the active prefix and nothing else.
    tls_pool_.deactivate();
    if (last_config_version_ != config_version_) {
        for (int slot = 0; slot < tls_pool_.constructed(); ++slot) {
            auto& clone = tls_pool_[static_cast<size_t>(slot)];
            clone.logical_projection_plan_ = logical_projection_plan_;
            clone.num_logicals_ = num_logicals_;
            clone.logical_enabled_ = logical_enabled_;
            const bool staging_moved =
                clone.retires_byte_row_ != retires_byte_row_;
            clone.logical_only_ = logical_only_;
            if (staging_moved) {
                // The retained clone holds the other publication contract; its
                // elimination staging has to follow, or a logical-only pool
                // would keep the physical rows the byte-row retirement
                // removes. Sized before the clone's flag commits, as in
                // set_retires_byte_row.
                clone.row_solver_.configure(clone.row_index_,
                                            !retires_byte_row_);
            }
            clone.retires_byte_row_ = retires_byte_row_;
            clone.logical_decoding_.assign(static_cast<size_t>(num_logicals_), 0U);
            clone.channel_llrs_ = channel_llrs_;
            clone.refine_weights_ = refine_weights_;
        }
        last_config_version_ = config_version_;
    }
    const int target = tls_pool_.target(shots, thread_count);
    const size_t slot = retained_byte_ceiling();
    size_t budget = 0;
    const int admitted = tls_pool_.activate_with_resolved_budget(
        target, options_.repair_pool_budget_bytes, slot, [&](int) {
            return std::make_unique<OsdDecoder>(*this, CloneTag{});
        }, &budget);
    batch_worker_budget_decline_reason_ =
        admitted < target ? runtime::kExpensiveWorkerPoolBudgetDeclineReason
                          : "";
    last_batch_team_narrowing_ = runtime::team_narrowing(
        target, std::max(admitted, 1), decltype(tls_pool_)::complete_slot_byte_ceiling(slot), budget);
    return admitted;
}

template <typename T>
DecodeResult OsdDecoder<T>::decode(const DecodeRequest<T>& request) {
    if (!request.channel.has_value()) {
        LDPC_THROW("OsdDecoder requires a channel model (no soft input)");
    }
    // The channel first (its length and finite values, checked once by the
    // resolution), then the syndrome; the core does not scan the LLRs again.
    const auto& llrs = channel_detail::resolve_request_llrs(
        *request.channel, bit_count_, request_llrs_scratch_);
    const bool logical_only =
        request.logical_only && logical_enabled_;
    syndrome_detail::validate(request.syndrome, check_count_);
    // The refinement scores a request by the request's own channel: its
    // weights stand in for this call alone, and the owner's are back after it.
    std::shared_ptr<const std::vector<std::int64_t>> owner_weights;
    struct RestoreWeights {
        std::shared_ptr<const std::vector<std::int64_t>>& slot;
        std::shared_ptr<const std::vector<std::int64_t>>& saved;
        bool armed = false;
        ~RestoreWeights() { if (armed) slot = std::move(saved); }
    } restore{refine_weights_, owner_weights};
    if (options_.osd_refine > 0) {
        const auto* bsc = std::get_if<BinarySymmetricChannel<T>>(&*request.channel);
        auto request_weights = std::make_shared<const std::vector<std::int64_t>>(
            bsc ? channel_detail::fixed_prior_weights_from_probs<T>(bsc->probabilities)
                : channel_detail::fixed_prior_weights_from_llrs<T>(llrs));
        owner_weights = std::move(refine_weights_);
        refine_weights_ = std::move(request_weights);
        restore.armed = true;
    }
    const bool satisfied =
        run_solve_prevalidated(request.syndrome, llrs, !logical_only);

    DecodeResult result;
    result.converged = satisfied;
    if (!logical_only) result.output = row_solver_.decoding();
    detail::StandaloneRepairBatch::project_request(*this, row_solver_.solution().data(), result);
    return result;
}

// ---------------------------------------------------------------------------
// The refinement after OSD-0 (osd_refine = W > 0): a greedy local descent over W witnesses, run on every solve whose
// OSD-0 correction satisfies its syndrome. The solver's elimination stopped
// at the fast exit; the stage takes a reservoir of the 4W lowest (signed LLR,
// column) non-pivot columns and closes them in that order over the checks
// (refine_close_checks), skipping any that became a pivot, until W are closed
// and still free. Each closed column plus the pivot columns that sum to it is
// a nullspace witness. The descent then toggles the witness with the most
// negative prior-weight change (the lowest witness index on a tie) while that
// change is at least one unit down, at most 2 x witnesses + 2 times. Every
// sum is int64 over the fixed-point priors. A row with a NaN key on a
// non-pivot column is not refined.
// Invariants: H x = s holds (a toggle adds a nullspace vector), the weight
// never rises, and with no move the bytes are OSD-0's. A debug build checks
// all three.
// ---------------------------------------------------------------------------
template <typename T>
void OsdDecoder<T>::set_osd_refine_priors(std::shared_ptr<const std::vector<std::int64_t>> weights) {
    if (options_.osd_refine == 0) return;
    if (!weights || !channel_detail::matches_bit_count(weights->size(), bit_count_))
        LDPC_THROW("OsdDecoder refinement priors must hold one weight per column");
    refine_weights_ = std::move(weights);
    ++config_version_;
}

// The `cap` lowest (key, column) columns whose mark is 0, ascending, into
// the scratch's cand; `marked` is the number of marked columns, the pivots. False,
// with nothing selected, when an unmarked column's key is NaN.
template <typename T>
bool OsdDecoder<T>::refine_select_candidates(const T* key, size_t cap, size_t marked) {
    RefineScratch& r = *refine_;
    auto& heap = r.heap;
    heap.clear();
    // (key, column) as one integer image (RefineImage): exactly key_cheaper's
    // order with the column as tie-break, so the order is total on the
    // posteriors a pipeline hands over unvalidated.
    const auto image_of = [](T k, int col) -> RefineImage {
        if constexpr (sizeof(T) == 4) {
            return (static_cast<std::uint64_t>(lsd_detail::key_bits(k)) << 32) | static_cast<std::uint32_t>(col);
        } else {
            return {lsd_detail::key_bits(k), col};
        }
    };
    const auto key_of = [](const RefineImage& item) -> lsd_detail::KeyBits<T> {
        if constexpr (sizeof(T) == 4) {
            return static_cast<std::uint32_t>(item >> 32);
        } else {
            return item.first;
        }
    };
    const auto column_of = [](const RefineImage& item) -> int {
        if constexpr (sizeof(T) == 4) {
            return static_cast<int>(item & 0xffffffffULL);
        } else {
            return item.second;
        }
    };
    // `heap` in ascending key bits, items of one key in the order they stand:
    // a radix sort a byte at a time, lowest byte first, no compare and no
    // data-dependent branch. A byte every item shares moves nothing.
    const auto sort_by_key = [&]() {
        constexpr size_t kDigits = sizeof(lsd_detail::KeyBits<T>);
        const size_t count = heap.size();
        if (count < 2) return;
        std::uint32_t bucket[kDigits][256] = {};
        for (const RefineImage& item : heap) {
            const lsd_detail::KeyBits<T> k = key_of(item);
            for (size_t d = 0; d < kDigits; ++d) ++bucket[d][(k >> (8 * d)) & 0xffU];
        }
        r.sorted.resize(count);
        RefineImage* from = heap.data();
        RefineImage* to = r.sorted.data();
        for (size_t d = 0; d < kDigits; ++d) {
            if (bucket[d][(key_of(from[0]) >> (8 * d)) & 0xffU] == count) continue;
            std::uint32_t at = 0;
            for (std::uint32_t& slot : bucket[d]) {
                const std::uint32_t held = slot;
                slot = at;
                at += held;
            }
            for (size_t i = 0; i < count; ++i) to[bucket[d][(key_of(from[i]) >> (8 * d)) & 0xffU]++] = from[i];
            std::swap(from, to);
        }
        if (from != heap.data()) std::copy(from, from + count, heap.data());
    };
    const size_t bits = static_cast<size_t>(bit_count_);
    // The short list. tau is the order statistic of evenly spaced keys of the
    // row at the rank the reservoir needs: its `cap` and the pivots, which sit
    // among the lowest keys and are not offered, as their expected count in
    // the sample plus kRefineSpread standard deviations and kRefineSlack. One
    // pass lists the unmarked columns with a key at or before tau, a block of
    // keys a mask (refine_reach_mask). tau is an ordered key, so
    // `key <= tau` is key_cheaper's order with both zeros tied, and every
    // column left out comes after every column listed: with at least `cap`
    // listed, the reservoir is the `cap` lowest of the list, which the radix
    // sort puts in (key, column) order because the pass lists columns
    // ascending. A list that comes short or outgrows its room is discarded, and
    // every column is offered without threshold filtering; so is a row whose
    // list is not expected to fit one and a half times over.
    bool listed = false;
    const size_t room = refine_list_room(cap);
    const size_t samples = kRefineSampleRoots * static_cast<size_t>(std::sqrt(static_cast<double>(bits)));
    const size_t expect = samples == 0 ? 0 : ((cap + marked) * samples + bits - 1) / bits;
    const size_t rank =
        expect + kRefineSpread * static_cast<size_t>(std::sqrt(static_cast<double>(expect))) + kRefineSlack;
    if (rank < samples && samples <= room && 3 * rank * bits <= 2 * room * samples) {
        const std::uint64_t step = (static_cast<std::uint64_t>(bits) << 32) / samples;  // columns a sample, 32.32
        for (size_t at = 0; at < samples; ++at) {
            const size_t col = static_cast<size_t>((at * step) >> 32);
            heap.push_back(image_of(key[col], static_cast<int>(col)));
        }
        sort_by_key();
        const T tau = key[static_cast<size_t>(column_of(heap[rank]))];
        heap.clear();
        if (!std::isnan(tau)) {
            bool full = false;
            bool unordered = false;
            const auto offer = [&](size_t col) {  // a column whose key is not above tau
                if (r.mark[col] != 0U) return;
                if (std::isnan(key[col])) {
                    unordered = true;
                } else if (heap.size() < room) {
                    heap.push_back(image_of(key[col], static_cast<int>(col)));
                } else {
                    full = true;
                }
            };
            size_t col = 0;
            for (; col + kRefineBlock <= bits && !full; col += kRefineBlock)
                for (std::uint32_t reach = refine_reach_mask(key + col, tau); reach != 0U; reach &= reach - 1U)
                    offer(col + static_cast<size_t>(std::countr_zero(reach)));
            for (; col < bits && !full; ++col)
                if (!(key[col] > tau)) offer(col);
            if (unordered) {
                heap.clear();
                return false;
            }
            if (!full && heap.size() >= cap) {
                sort_by_key();
                heap.resize(cap);
                listed = true;
            } else {
                heap.clear();
            }
        }
    }
    if (listed) {
        // the reservoir stands in `heap`
    } else if (cap * kRefineFullSelectRatio >= static_cast<size_t>(bit_count_)) {
        // A reservoir of at least 1/kRefineFullSelectRatio of the columns:
        // every image is taken, and ordered outright when the list's room
        // holds them all, else cut by one partition, which costs less than the
        // heap's replacements. The images are distinct, so every form keeps
        // the same `cap` lowest in the same order.
        for (int col = 0; col < bit_count_; ++col) {
            if (r.mark[static_cast<size_t>(col)] != 0U) continue;
            if (std::isnan(key[col])) {
                heap.clear();
                return false;
            }
            heap.push_back(image_of(key[col], col));
        }
        if (heap.size() <= room) {
            sort_by_key();  // the columns stand ascending
            if (heap.size() > cap) heap.resize(cap);
        } else {
            std::nth_element(heap.begin(), heap.begin() + static_cast<std::ptrdiff_t>(cap), heap.end());
            heap.resize(cap);
            std::sort(heap.begin(), heap.end());
        }
    } else {
        // A max-heap of the `cap` lowest: a column at or above the worst kept
        // image costs one compare.
        for (int col = 0; col < bit_count_; ++col) {
            if (r.mark[static_cast<size_t>(col)] != 0U) continue;
            if (std::isnan(key[col])) {
                heap.clear();
                return false;
            }
            const RefineImage item = image_of(key[col], col);
            if (heap.size() < cap) {
                heap.push_back(item);
                std::push_heap(heap.begin(), heap.end());
            } else if (item < heap.front()) {
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = item;
                std::push_heap(heap.begin(), heap.end());
            }
        }
        std::sort_heap(heap.begin(), heap.end());
    }
    r.cand.clear();
    for (const RefineImage& item : heap) r.cand.push_back(column_of(item));
    return true;
}

// The closure over the checks. Were the row echelon continued past the fast
// exit, a row the closure reached would pivot on the reservoir column that
// reached it: on ordered keys every column before it in the reservoir is a
// pivot or closed, and so zero on the row. The pivot columns are therefore
// order 0's and then each reservoir column, in order, that the pivot columns
// before it do not span; a spanned column is closed and still free, and its
// witness is that dependency, which is unique because pivot columns are
// independent. Neither depends on the rows an echelon picks, so the basis is
// kept over the checks: each vector is a pivot column plus earlier basis
// vectors, holds its own pivot check and no other vector's, and names the
// columns it sums. A column of H then reduces by one XOR for each pivot check
// it holds; what is left joins the basis, and when nothing is left the
// columns summed are the witness. The row solver is not written.
template <typename T>
void OsdDecoder<T>::refine_close_checks() {
    RefineScratch& r = *refine_;
    const Gf2RowEchelonSolver& s = row_solver_;
    const int w_count = options_.osd_refine;
    const int rank0 = s.rank();
    const size_t check_words = refine_check_words();
    const size_t vector_words = check_words + refine_coef_words();
    const int32_t* const csc_ptr = row_index_->csc_ptr.data();
    const int32_t* const csc_ind = row_index_->csc_ind.data();
    uint64_t* const basis = r.basis.data();
    uint64_t* const column = r.column.data();
    uint64_t* const held = r.held.data();
    int32_t* const basis_col = r.basis_col.data();
    int32_t* const pivot_of = r.pivot_of.data();
    std::fill(pivot_of, pivot_of + check_count_, -1);
    std::fill(held, held + check_words, 0ULL);
    int rank = 0;
    // The words in use while `rank` vectors stand: the checks, then one
    // coefficient bit for each vector and for the column itself.
    const auto live_words = [&]() -> size_t { return check_words + (static_cast<size_t>(rank) >> 6) + 1U; };
    // Column `col` of H reduced against the basis, into `column`. A basis
    // vector holds no pivot check but its own, so the pivot checks to clear
    // are the ones H's column holds, each by its vector. True when checks are
    // left.
    const auto reduce = [&](int col) -> bool {
        const size_t live = live_words();
        std::fill(column, column + live, 0ULL);
        for (int k = csc_ptr[static_cast<size_t>(col)]; k < csc_ptr[static_cast<size_t>(col) + 1]; ++k) {
            const int check = csc_ind[static_cast<size_t>(k)];
            column[static_cast<size_t>(check) >> 6] ^= 1ULL << (check & 63);
            const int b = pivot_of[static_cast<size_t>(check)];
            if (b < 0) continue;
            const uint64_t* const vector = basis + static_cast<size_t>(b) * vector_words;
            for (size_t w = 0; w < live; ++w) column[w] ^= vector[w];
        }
        uint64_t left = 0ULL;
        for (size_t w = 0; w < check_words; ++w) left |= column[w];
        return left != 0ULL;
    };
    // `column` joins the basis for column `col` of H. Its pivot is a check no
    // vector holds when it has one, which leaves nothing to clear, and its
    // lowest check otherwise, cleared from every vector that holds it.
    const auto join = [&](int col) {
        assert(static_cast<size_t>(rank) < r.basis_col.size());  // independent columns: at most min(checks, bits)
        const size_t live = live_words();
        column[check_words + (static_cast<size_t>(rank) >> 6)] |= 1ULL << (rank & 63);
        int pivot = -1;
        for (size_t w = 0; w < check_words && pivot < 0; ++w)
            if (const uint64_t fresh = column[w] & ~held[w]; fresh != 0ULL)
                pivot = static_cast<int>(w * 64) + std::countr_zero(fresh);
        if (pivot < 0) {
            for (size_t w = 0; pivot < 0; ++w)
                if (column[w] != 0ULL) pivot = static_cast<int>(w * 64) + std::countr_zero(column[w]);
            const size_t pivot_word = static_cast<size_t>(pivot) >> 6;
            const uint64_t pivot_bit = 1ULL << (pivot & 63);
            for (int b = 0; b < rank; ++b) {
                uint64_t* const vector = basis + static_cast<size_t>(b) * vector_words;
                if ((vector[pivot_word] & pivot_bit) == 0ULL) continue;
                for (size_t w = 0; w < live; ++w) vector[w] ^= column[w];
            }
        }
        uint64_t* const vector = basis + static_cast<size_t>(rank) * vector_words;
        std::copy(column, column + live, vector);
        std::fill(vector + live, vector + vector_words, 0ULL);
        for (size_t w = 0; w < check_words; ++w) held[w] |= column[w];
        pivot_of[static_cast<size_t>(pivot)] = rank;
        basis_col[static_cast<size_t>(rank)] = col;
        ++rank;
    };
    for (int p = 0; p < rank0; ++p) {
        const int col = s.pivot_at_position(p);
        r.mark[static_cast<size_t>(col)] = 0U;
        const bool independent = reduce(col);
        assert(independent);  // order 0's pivot columns
        if (independent) join(col);
    }
    r.closed.clear();
    r.bits.clear();
    r.end.clear();
    for (const int f : r.cand) {
        if (reduce(f)) {  // became a pivot
            join(f);
            continue;
        }
        // The witness: the closed column plus the basis columns that sum to it.
        r.closed.push_back(f);
        r.bits.push_back(f);
        const uint64_t* const coef = column + check_words;
        for (size_t w = 0; w * 64 < static_cast<size_t>(rank); ++w)
            for (uint64_t bits = coef[w]; bits != 0ULL; bits &= bits - 1ULL)
                r.bits.push_back(basis_col[w * 64 + static_cast<size_t>(std::countr_zero(bits))]);
        r.end.push_back(r.bits.size());
#ifndef NDEBUG
        // Every witness is zero over every check.
        std::vector<uint8_t> parity(static_cast<size_t>(check_count_), 0U);
        for (size_t i = r.end.size() > 1 ? r.end[r.end.size() - 2] : 0U;
             i < r.bits.size(); ++i) {
            const int b = r.bits[i];
            for (int k = csc_ptr[static_cast<size_t>(b)]; k < csc_ptr[static_cast<size_t>(b) + 1]; ++k)
                parity[static_cast<size_t>(csc_ind[static_cast<size_t>(k)])] ^= 1U;
        }
        for (const uint8_t v : parity) assert(v == 0U);
#endif
        if (static_cast<int>(r.closed.size()) == w_count) break;
    }
}

template <typename T>
void OsdDecoder<T>::refine_after_order0([[maybe_unused]] detail::SyndromeView syndrome, std::span<const T> llrs,
                                        bool want_bytes) {
    RefineScratch& r = *refine_;
    Gf2RowEchelonSolver& s = row_solver_;
    const std::int64_t* const weight = refine_weights_->data();
    const uint64_t* const x = s.solution().data();
    const auto bit_of = [](const uint64_t* v, int b) -> bool { return ((v[b >> 6] >> (b & 63)) & 1ULL) != 0ULL; };
    const int w_count = options_.osd_refine;
    const int rank0 = s.rank();
#ifndef NDEBUG
    std::int64_t w0 = 0;
    for (const int32_t col : s.solution_columns())
        if (bit_of(x, col)) w0 += weight[col];
#endif
    // The closure: the reservoir at the fast exit, closed in order until W
    // columns are closed and still free.
    for (int p = 0; p < rank0; ++p) r.mark[static_cast<size_t>(s.pivot_at_position(p))] = 1U;
    if (!refine_select_candidates(llrs.data(), 4 * static_cast<size_t>(w_count), static_cast<size_t>(rank0))) {
        // A NaN key on a non-pivot column leaves the correction at order 0:
        // the closure's rule is stated on ordered keys. No route hands one
        // over (the public solves refuse a non-finite key, a hand-off row is
        // finite by construction, and a debug build re-checks it before the
        // solve).
        for (int p = 0; p < rank0; ++p) r.mark[static_cast<size_t>(s.pivot_at_position(p))] = 0U;
        return;
    }
    refine_close_checks();
    // The descent (lsd_refine's rule). Columns already on the solver's
    // written-column restore list are marked so a toggle lists each column once.
    const int count = static_cast<int>(r.end.size());
    const int bound = 2 * count + 2;
    bool listed_marked = false;
    for (int move = 0; move < bound; ++move) {
        int best = -1;
        std::int64_t best_delta = -1;
        for (int i = 0; i < count; ++i) {
            const size_t b0 = i == 0 ? 0 : r.end[static_cast<size_t>(i) - 1];
            std::int64_t delta = 0;
            for (size_t at = b0; at < r.end[static_cast<size_t>(i)]; ++at) {
                const int b = r.bits[at];
                delta += bit_of(x, b) ? -weight[b] : weight[b];
            }
            if (delta < best_delta || (best < 0 && delta <= best_delta)) {
                best = i;
                best_delta = delta;
            }
        }
        if (best < 0) break;
        if (!listed_marked) {
            for (const int32_t col : s.solution_columns()) r.mark[static_cast<size_t>(col)] = 1U;
            listed_marked = true;
        }
        const size_t b0 = best == 0 ? 0 : r.end[static_cast<size_t>(best) - 1];
        for (size_t at = b0; at < r.end[static_cast<size_t>(best)]; ++at) {
            const int b = r.bits[at];
            s.toggle_solution_column(b, want_bytes, r.mark[static_cast<size_t>(b)] != 0U);
            r.mark[static_cast<size_t>(b)] = 1U;
        }
    }
    if (listed_marked)
        for (const int32_t col : s.solution_columns()) r.mark[static_cast<size_t>(col)] = 0U;
#ifndef NDEBUG
    {
        // H x = s, and the weight never above order 0's.
        std::vector<uint8_t> parity(static_cast<size_t>(check_count_), 0U);
        std::int64_t wx = 0;
        for (int w = 0; w < words_; ++w) {
            for (uint64_t bits = x[w]; bits != 0ULL; bits &= bits - 1ULL) {
                const int b = w * 64 + std::countr_zero(bits);
                wx += weight[b];
                for (int k = row_index_->csc_ptr[static_cast<size_t>(b)]; k < row_index_->csc_ptr[static_cast<size_t>(b) + 1]; ++k)
                    parity[static_cast<size_t>(row_index_->csc_ind[static_cast<size_t>(k)])] ^= 1U;
            }
        }
        for (int c = 0; c < check_count_; ++c)
            assert((parity[static_cast<size_t>(c)] & 1U) == (syndrome[static_cast<size_t>(c)] & 1U));
        assert(wx <= w0);
    }
#endif
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_OSD_OSD_DECODER_TPP
