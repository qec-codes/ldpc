// window_inner.hpp
//
// Adapters that let WindowDecoder call the CPU decoders as inner decoders. An
// adapter borrows its decoder, which must outlive it, and changes none of its
// options. There is no Python call, no copy into nested rows and no second pool
// of workers.
//
// A repair adapter asks for a row also where the repair fails, and it does not
// catch exceptions. WindowDecoder proves the committed correction against the
// original matrix, unless the flags of a full window's inner decoder are that
// proof (WindowInner::proves).
//
// Add an overload for another decoder only if it returns physical corrections
// on flat input.

#ifndef LDPC_DECODERS_WINDOW_WINDOW_INNER_HPP
#define LDPC_DECODERS_WINDOW_WINDOW_INNER_HPP

#include "window_decoder.hpp"
#include "../bp/cpu/bp_decoder.hpp"
#include "../bp/cpu/simd/bp_simd_decoder.hpp"
#include "../ensemble/serial_schedule_ensemble.hpp"
#include "../lsd/lsd_decoder.hpp"
#include "../osd/osd_decoder.hpp"
#include "../pipelines/bp_lsd_decoder.hpp"
#include "../pipelines/bp_osd_decoder.hpp"
#include "../pipelines/detail/direct_simd_batch_access.hpp"
#include "../pipelines/ensemble_lsd_decoder.hpp"
#include "../pipelines/ensemble_osd_decoder.hpp"
#include "../sector/sector_decoder.hpp"
#include "../core/detail/scope_exit.hpp"
#include "../sector/shared/physical_matrix_match.hpp"

namespace ldpc {
namespace detail {

// Configuration-only inspection seam. No additional graph copy is retained,
// and ordinary decoders gain no public matrix accessor for this composition.
struct WindowMatrixAccess {
    static bool same_pcm(const PCM& actual, const PCM& expected) {
        return actual.check_count == expected.check_count &&
               actual.bit_count == expected.bit_count &&
               actual.csr_ptr == expected.csr_ptr && actual.csr_ind == expected.csr_ind;
    }
    template <typename D>
    static bool matches(const D& decoder, const PCM& expected) {
        return same_pcm(decoder.immutable_pcm(), expected);
    }
    template <typename T>
    static bool matches(const BpSimdLsdDecoder<T>& decoder, const PCM& expected) {
        return same_pcm(decoder.bp().immutable_pcm(), expected);
    }
    template <typename T>
    static bool matches(const BpSimdOsdDecoder<T>& decoder, const PCM& expected) {
        return same_pcm(decoder.bp().immutable_pcm(), expected);
    }
    template <typename T>
    static bool matches(const OsdDecoder<T>& decoder, const PCM& expected) {
        if (decoder.check_count_ != expected.check_count ||
            decoder.bit_count_ != expected.bit_count) return false;
        std::vector<uint64_t> row(static_cast<std::size_t>(decoder.words_));
        for (int r = 0; r < expected.check_count; ++r) {
            std::fill(row.begin(), row.end(), uint64_t{0});
            for (int e = expected.csr_ptr[static_cast<std::size_t>(r)]; e < expected.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
                gf2_toggle_bit(row.data(), expected.csr_ind[static_cast<std::size_t>(e)]);
            }
            const auto offset = static_cast<std::size_t>(r) * row.size();
            if (!std::equal(row.begin(), row.end(),
                            decoder.packed_pcm_->begin() + static_cast<std::ptrdiff_t>(offset))) return false;
        }
        return true;
    }
    template <typename T>
    static bool matches(const LsdDecoder<T>& decoder, const PCM& expected) {
        const auto& actual = *decoder.data_;
        return actual.check_count == expected.check_count &&
               actual.bit_count == expected.bit_count &&
               actual.row_ptr == expected.csr_ptr && actual.row_ind == expected.csr_ind;
    }
    template <typename T>
    static bool matches(const SectorDecoder<T>& decoder, const PCM& expected) {
        return sector_detail::physical_matrix_matches(decoder.model(), expected);
    }
    template <typename T>
    static bool matches(const BpOsdDecoder<T>& decoder, const PCM& expected) {
        return same_pcm(*decoder.pcm_, expected);
    }
    template <typename T>
    static bool matches(const BpLsdDecoder<T>& decoder, const PCM& expected) {
        return same_pcm(*decoder.pcm_, expected);
    }
    template <typename T>
    static bool matches(const SerialScheduleEnsemble<T>& decoder, const PCM& expected) {
        return same_pcm(*decoder.pcm_, expected);
    }
    template <typename T>
    static bool matches(const EnsembleOsdDecoder<T>& decoder, const PCM& expected) {
        return same_pcm(*decoder.pcm_, expected);
    }
    template <typename T>
    static bool matches(const EnsembleLsdDecoder<T>& decoder, const PCM& expected) {
        return same_pcm(*decoder.pcm_, expected);
    }

    // WindowInner::proves: the decoder's per-row flag is exactly whether the
    // correction it publishes satisfies the syndrome, and with `logical` set
    // it also projects onto that matrix itself. BP's convergence flag is that
    // proof only while its syndrome check is on and max_iterations > 0; the
    // repair pipelines' satisfaction rows always are.
    template <typename D>
    static bool proves(const D&, const PCM*) { return false; }
    template <typename T>
    static bool proves(const BpDecoder<T>& decoder, const PCM* logical) {
        return decoder.check_syndrome && decoder.max_iterations > 0 &&
               projects_onto(decoder, logical);
    }
    template <typename T>
    static bool proves(const BpLsdDecoder<T>& decoder, const PCM* logical) {
        return projects_onto(decoder.bp_, logical);
    }
    template <typename T>
    static bool proves(const BpOsdDecoder<T>& decoder, const PCM* logical) {
        return projects_onto(decoder.bp_, logical);
    }
    template <typename T>
    static bool proves(const BpSimdLsdDecoder<T>& decoder, const PCM* logical) {
        return projects_onto(decoder.bp(), logical);
    }
    template <typename T>
    static bool proves(const BpSimdOsdDecoder<T>& decoder, const PCM* logical) {
        return projects_onto(decoder.bp(), logical);
    }
    template <typename T>
    static bool proves(const EnsembleLsdDecoder<T>& decoder, const PCM* logical) {
        return !logical || (decoder.logical_enabled_ && same_pcm(decoder.logical_pcm_, *logical));
    }
    template <typename T>
    static bool proves(const EnsembleOsdDecoder<T>& decoder, const PCM* logical) {
        return !logical || (decoder.logical_enabled_ && same_pcm(decoder.logical_pcm_, *logical));
    }
    // A sector inner with proof='logical_sector' on a logical call: its row flag is its logical-sector proof and it projects
    // onto the window's logical map itself, so a full window delegates to it. Every other sector inner declines
    // (the window proves its physical rows).
    template <typename T>
    static bool proves(const SectorDecoder<T>& decoder, const PCM* logical) {
        return logical && decoder.pass_plan().proof_sector() >= 0 &&
               sector_detail::logical_matrix_matches(decoder.model(), *logical);
    }

private:
    template <typename T>
    static bool projects_onto(const BpDecoder<T>& bp, const PCM* logical) {
        return !logical || (bp.logical_enabled && same_pcm(bp.logical_pcm, *logical));
    }
    // An integer lane keeps its matrix as the projection's CSR arrays; a plan in
    // another form reads empty here and falls to the window's own proof.
    template <typename T>
    static bool projects_onto(const BpSimdDecoder<T>& bp, const PCM* logical) {
        if (!logical) return true;
        const auto* plan = bp.executor_.plan().logical_projection();
        return plan && plan->logical_count() == logical->check_count &&
               plan->bit_count() == logical->bit_count &&
               plan->csr_ptr_storage() == logical->csr_ptr &&
               plan->csr_ind_storage() == logical->csr_ind;
    }
};
// A window's physical call on a sector inner: the chosen candidates' parent bits. Under proof = logical_sector they
// certify the proof sector only, so the window owner proves that sector and publishes logical rows only. Every call
// a window or stream makes on a sector inner goes through here. One carrying one shot at one worker arms the inner's
// unique-optimum exit on its local model, as a direct call does (SectorDecoder::unique_exit_): the row it returns is
// the one running every path returns, so every commitment is unchanged.
struct SectorWindowAccess {
    template <typename T>
    static void decode(SectorDecoder<T>& decoder, SyndromeRowsView syndromes, MutableRowsView corrections,
                       int threads) {
        decoder.batch_decode_rows(syndromes, corrections, nullptr, threads, false, true);
    }
    template <typename T>
    static const std::vector<int>* support(SectorDecoder<T>& decoder, SyndromeView syndrome, int threads) {
        return decoder.window_support(syndrome, threads);
    }
    // The window's proven logical call (window_detail::decode_proven): the public logical batch on the window's
    // own disjoint blocks.
    template <typename T>
    static void decode_logical(SectorDecoder<T>& decoder, SyndromeRowsView syndromes, MutableRowsView output,
                               std::uint8_t* routes, int threads) {
        decoder.batch_decode_rows(syndromes, output, routes, threads, true, false);
    }
};
} // namespace detail

namespace window_detail {

template <typename T>
void decode_inner(BpSimdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                  detail::MutableRowsView corrections, int threads) {
    if (syndromes.checks != static_cast<std::size_t>(decoder.get_check_count()) ||
        corrections.width != static_cast<std::size_t>(decoder.get_bit_count()) ||
        syndromes.shots != corrections.shots) {
        LDPC_THROW("window: direct BP inner shape mismatch");
    }
    // This maintained public flat boundary has tight row strides. Window
    // staging and NumPy output already satisfy it without repacking. Refuse
    // padded C++ blocks instead of misreading a later input row or padding.
    if (syndromes.shots > 1 &&
        (syndromes.stride != syndromes.checks || corrections.stride != corrections.width)) {
        LDPC_THROW("window: direct BP inner requires tightly packed rows");
    }
    decoder.batch_decode_flat(syndromes.data, syndromes.shots, corrections.data,
                              nullptr, threads);
}

// Direct repair uses the flat driver and per-row satisfaction seam. The outer
// window supplies the original-matrix proof, or takes the rows in `satisfied`
// on its proven call; the C++ nested batches still throw.
template <typename Decoder>
void decode_direct_repair(Decoder& decoder, detail::SyndromeRowsView syndromes,
                          detail::MutableRowsView corrections, int threads,
                          std::uint64_t* repair_invocations = nullptr,
                          bool logical = false, std::uint8_t* satisfied = nullptr) {
    const auto width = logical ? decoder.logical_observable_count() : decoder.bit_count();
    if (syndromes.checks != static_cast<std::size_t>(decoder.check_count()) ||
        corrections.width != static_cast<std::size_t>(width) ||
        syndromes.shots != corrections.shots) {
        LDPC_THROW("window: direct repair inner shape mismatch");
    }
    if (syndromes.shots > 1 &&
        (syndromes.stride != syndromes.checks || corrections.stride != corrections.width)) {
        LDPC_THROW("window: direct repair inner requires tightly packed rows");
    }
    detail::DirectSimdBatchAccess::decode(decoder, syndromes.data, syndromes.checks, false, syndromes.shots,
        corrections.data, nullptr, threads, logical, satisfied, repair_invocations);
}

template <typename T>
void decode_inner(BpDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                  detail::MutableRowsView corrections, int threads) {
    detail::FlatBatchAccess::decode(decoder, syndromes, corrections, nullptr,
                                    threads, false);
}

// Every row a window hands its inner is binary: the window checked its input
// (or took a bool block as binary by type) and derives each local row from it
// by gathers and XORs. The standalone solvers take it as such.
template <typename T>
void decode_inner(OsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                  detail::MutableRowsView corrections, int threads) {
    detail::FlatBatchAccess::decode(decoder, syndromes, corrections, threads, false, true);
}

template <typename T>
void decode_inner(LsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                  detail::MutableRowsView corrections, int threads) {
    detail::FlatBatchAccess::decode(decoder, syndromes, corrections, threads, false, true);
}

template <typename T>
void decode_inner(SerialScheduleEnsemble<T>& decoder,
                  detail::SyndromeRowsView syndromes,
                  detail::MutableRowsView corrections, int threads) {
    detail::FlatBatchAccess::decode(decoder, syndromes, corrections, nullptr,
                                    nullptr, nullptr, threads, false);
}

template <typename T>
void decode_inner(EnsembleLsdDecoder<T>& decoder,
                  detail::SyndromeRowsView syndromes,
                  detail::MutableRowsView corrections, int threads) {
    detail::FlatBatchAccess::decode(decoder, syndromes, corrections, nullptr,
                                    nullptr, nullptr, nullptr, threads, false, nullptr,
                                    detail::BatchSatisfaction{nullptr, true});
}

template <typename T>
void decode_inner(EnsembleOsdDecoder<T>& decoder,
                  detail::SyndromeRowsView syndromes,
                  detail::MutableRowsView corrections, int threads) {
    detail::FlatBatchAccess::decode(decoder, syndromes, corrections, nullptr,
                                    nullptr, nullptr, nullptr, threads, false, nullptr,
                                    detail::BatchSatisfaction{nullptr, true});
}

template <typename T>
void decode_inner(SectorDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                  detail::MutableRowsView corrections, int threads) {
    detail::SectorWindowAccess::decode(decoder, syndromes, corrections, threads);
}

// Read only counters the family publishes unconditionally. Sector repair and
// full fallback select their solver independently.
template <typename Decoder>
WindowRepairInvocations repair_invocations(const Decoder& decoder) noexcept {
    WindowRepairInvocations counts;
    if constexpr (requires { decoder.lsd_invocations(); })
        counts.lsd_invocations = decoder.lsd_invocations();
    if constexpr (requires { decoder.osd_invocations(); })
        counts.osd_invocations = decoder.osd_invocations();
    return counts;
}

template <typename T>
WindowRepairInvocations repair_invocations(const SectorDecoder<T>& decoder) noexcept {
    WindowRepairInvocations counts;
    const auto& options = decoder.options();
    const auto& native = decoder.counters();
    if (options.repair == SectorRepair::SectorLsd) counts.lsd_invocations += native.sector_repairs;
    if (options.repair == SectorRepair::SectorOsd) counts.osd_invocations += native.sector_repairs;
    if (options.fallback == SectorFallback::FullLsd) counts.lsd_invocations += native.full_fallbacks;
    if (options.fallback == SectorFallback::FullOsd) counts.osd_invocations += native.full_fallbacks;
    return counts;
}

template <typename Decoder>
void decode_counted_inner(Decoder& decoder, detail::SyndromeRowsView syndromes,
                         detail::MutableRowsView corrections, int threads,
                         WindowRepairInvocations& counts) {
    try {
        decode_inner(decoder, syndromes, corrections, threads);
    } catch (...) {
        counts = repair_invocations(decoder);
        throw;
    }
    counts = repair_invocations(decoder);
}

// The maintained BP+LSD-0 / BP+OSD-0 pipelines admit their native cross-shot
// batch only with the call's zero-syndrome classification, which their own
// validating entry produces. The adapter hands the counted entry the
// classification the window prepared for the call or, where it prepared none,
// its own walk's (the window has already refused non-binary rows, so that
// walk cannot raise on a value): the same classification a direct public
// batch carries, and with it the same route (cross-shot engine, or the
// call-shape rule's per-shot object for a sub-width claim).
// `satisfied` set: the proven call (WindowInner::proves), publishing physical
// or logical rows and the pipeline's own satisfaction rows.
template <typename T>
void decode_counted_inner(BpLsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                         detail::MutableRowsView corrections, int threads,
                         WindowRepairInvocations& counts,
                         const syndrome_detail::ZeroSyndromeClassification& classification,
                         std::uint8_t* satisfied = nullptr, bool logical = false) {
    detail::FlatBatchAccess::decode_counted(decoder, syndromes, corrections, nullptr,
        threads, logical, &counts.lsd_invocations, true, &classification,
        detail::BatchSatisfaction{satisfied, true});
}

template <typename T>
void decode_counted_inner(BpOsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                         detail::MutableRowsView corrections, int threads,
                         WindowRepairInvocations& counts,
                         const syndrome_detail::ZeroSyndromeClassification& classification,
                         std::uint8_t* satisfied = nullptr, bool logical = false) {
    detail::FlatBatchAccess::decode_counted(decoder, syndromes, corrections, nullptr,
        threads, logical, &counts.osd_invocations, true, &classification,
        detail::BatchSatisfaction{satisfied, true});
}

// The proven call of the families without a batch classification: BP
// publishes its convergence rows (`converged`, grow-only) and the ensemble
// pipelines their satisfaction rows. Unreachable for the rest.
template <typename Decoder>
void decode_proven(Decoder&, detail::SyndromeRowsView, detail::MutableRowsView,
                   std::uint8_t*, int, bool, std::vector<std::uint8_t>&) {
    LDPC_THROW("window: this inner has no proven call");
}

template <typename T>
void decode_proven(BpDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                   detail::MutableRowsView output, std::uint8_t* satisfied,
                   int threads, bool logical, std::vector<std::uint8_t>& converged) {
    detail::FlatBatchAccess::decode(decoder, syndromes, output, nullptr, threads, logical,
                                    &converged);
    std::copy(converged.begin(), converged.end(), satisfied);
}

template <typename T>
void decode_proven(EnsembleLsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                   detail::MutableRowsView output, std::uint8_t* satisfied,
                   int threads, bool logical, std::vector<std::uint8_t>&) {
    detail::FlatBatchAccess::decode(decoder, syndromes, output, nullptr,
                                    nullptr, nullptr, nullptr, threads, logical, nullptr,
                                    detail::BatchSatisfaction{satisfied, true});
}

template <typename T>
void decode_proven(EnsembleOsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                   detail::MutableRowsView output, std::uint8_t* satisfied,
                   int threads, bool logical, std::vector<std::uint8_t>&) {
    detail::FlatBatchAccess::decode(decoder, syndromes, output, nullptr,
                                    nullptr, nullptr, nullptr, threads, logical, nullptr,
                                    detail::BatchSatisfaction{satisfied, true});
}

// The logical call of a sector inner with proof='logical_sector' (WindowMatrixAccess::proves admits no other): the routes it
// publishes, a row proved unless Unresolved.
template <typename T>
void decode_proven(SectorDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                   detail::MutableRowsView output, std::uint8_t* satisfied,
                   int threads, bool logical, std::vector<std::uint8_t>&) {
    if (!logical) LDPC_THROW("window: a logical-sector inner proves logical calls only");
    detail::SectorWindowAccess::decode_logical(decoder, syndromes, output, satisfied, threads);
    for (std::size_t shot = 0; shot < syndromes.shots; ++shot)
        satisfied[shot] = static_cast<std::uint8_t>(satisfied[shot] != static_cast<std::uint8_t>(SectorRoute::Unresolved));
}

template <typename Decoder>
inline constexpr bool kClassifiesWindowBatch = false;
template <typename T>
inline constexpr bool kClassifiesWindowBatch<BpLsdDecoder<T>> = true;
template <typename T>
inline constexpr bool kClassifiesWindowBatch<BpOsdDecoder<T>> = true;
// The sector decoder, whose logical-sector proof the window scopes (BorrowedWindowInner::physical_refusal).
template <typename Decoder>
inline constexpr bool kSectorWindowInner = false;
template <typename T>
inline constexpr bool kSectorWindowInner<SectorDecoder<T>> = true;

template <typename T>
void decode_counted_inner(BpSimdLsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                         detail::MutableRowsView corrections, int threads,
                         WindowRepairInvocations& counts) {
    decode_direct_repair(decoder, syndromes, corrections, threads, &counts.lsd_invocations);
}

template <typename T>
void decode_counted_inner(BpSimdOsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                         detail::MutableRowsView corrections, int threads,
                         WindowRepairInvocations& counts) {
    decode_direct_repair(decoder, syndromes, corrections, threads, &counts.osd_invocations);
}

// The direct integer lanes' rows are the repair's own proof, as the maintained
// pipelines' are; their solve count comes back through the call.
template <typename T>
void decode_proven_counted(BpSimdLsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                           detail::MutableRowsView output, std::uint8_t* satisfied, int threads,
                           bool logical, WindowRepairInvocations& counts) {
    decode_direct_repair(decoder, syndromes, output, threads, &counts.lsd_invocations, logical, satisfied);
}

template <typename T>
void decode_proven_counted(BpSimdOsdDecoder<T>& decoder, detail::SyndromeRowsView syndromes,
                           detail::MutableRowsView output, std::uint8_t* satisfied, int threads,
                           bool logical, WindowRepairInvocations& counts) {
    decode_direct_repair(decoder, syndromes, output, threads, &counts.osd_invocations, logical, satisfied);
}

template <typename Decoder>
class BorrowedWindowInner final : public WindowInner {
public:
    explicit BorrowedWindowInner(Decoder& decoder) noexcept : decoder_(decoder) {}
    void validate_pcm(const PCM& expected) const override {
        if (!detail::WindowMatrixAccess::matches(decoder_, expected)) {
            LDPC_THROW("window: prepared inner requires its exact correction matrix and column order");
        }
    }
    void batch_decode(detail::SyndromeRowsView syndromes,
                      detail::MutableRowsView corrections, int threads) override {
        counts_ = {};
        const auto release = release_call_rows();
        const auto* classification = prevalidated_batch_.classification(syndromes);
        const auto run = [&]() {
            if constexpr (kClassifiesWindowBatch<Decoder>) {
                decode_counted_inner(decoder_, syndromes, corrections, threads, counts_,
                                     classify(syndromes, classification));
            } else {
                decode_counted_inner(decoder_, syndromes, corrections, threads, counts_);
            }
        };
        if (classification != nullptr) {
            detail::FlatBatchAccess::with_classified(decoder_, syndromes, *classification, run);
        } else {
            // Window rows are binary (decode_inner above): a decoder that
            // classifies its input does so without checking it again.
            detail::FlatBatchAccess::with_binary_rows(decoder_, syndromes, true, run);
        }
    }
    const std::vector<int>* decode_support([[maybe_unused]] detail::SyndromeView syndrome,
                                           [[maybe_unused]] int threads) override {
        if constexpr (kSectorWindowInner<Decoder>) {
            const std::vector<int>* support = nullptr;
            try {
                support = detail::SectorWindowAccess::support(decoder_, syndrome, threads);
            } catch (...) {
                counts_ = repair_invocations(decoder_);
                throw;
            }
            if (support) counts_ = repair_invocations(decoder_);
            return support;
        } else {
            return nullptr;
        }
    }
    bool proves(const PCM* logical) const override {
        return detail::WindowMatrixAccess::proves(decoder_, logical);
    }
    const char* physical_refusal() const noexcept override {
        if constexpr (kSectorWindowInner<Decoder>) {
            if (decoder_.pass_plan().proof_sector() >= 0) return sector_detail::kLogicalSectorPhysicalRefusal;
        }
        return nullptr;
    }
    int proof_sector() const noexcept override {
        if constexpr (kSectorWindowInner<Decoder>) return decoder_.pass_plan().proof_sector();
        return -1;
    }
    void batch_decode_proven(detail::SyndromeRowsView syndromes,
                             detail::MutableRowsView output,
                             std::uint8_t* satisfied, int threads, bool logical) override {
        counts_ = {};
        const auto release = release_call_rows();
        const auto* classification = prevalidated_batch_.classification(syndromes);
        if constexpr (kClassifiesWindowBatch<Decoder>) {
            decode_counted_inner(decoder_, syndromes, output, threads, counts_,
                                 classify(syndromes, classification),
                                 satisfied, logical);
        } else {
            // The window's classification reaches a decoder that reads one
            // (as on the ordinary call above), so its entry does not walk
            // the rows a second time.
            constexpr bool counted = requires {
                decode_proven_counted(decoder_, syndromes, output, satisfied, threads, logical, counts_);
            };
            const auto run = [&]() {
                if constexpr (counted) {
                    decode_proven_counted(decoder_, syndromes, output, satisfied, threads,
                                          logical, counts_);
                } else {
                    decode_proven(decoder_, syndromes, output, satisfied, threads,
                                  logical, converged_);
                }
            };
            try {
                if (classification != nullptr) {
                    detail::FlatBatchAccess::with_classified(decoder_, syndromes,
                                                             *classification, run);
                } else {
                    run();
                }
            } catch (...) {
                if constexpr (!counted) counts_ = repair_invocations(decoder_);
                throw;
            }
            if constexpr (!counted) counts_ = repair_invocations(decoder_);
        }
    }
    WindowRepairInvocations last_repair_invocations() const noexcept override { return counts_; }
    std::size_t workspace_bytes() const noexcept override {
        return classification_.shot_is_nonzero.capacity() + converged_.capacity();
    }
private:
    // The per-shot rows below belong to one call and are released with it,
    // so retained bytes never scale with the shot count.
    auto release_call_rows() noexcept {
        return detail::ScopeExit([this]() noexcept {
            classification_ = {};
            std::vector<std::uint8_t>().swap(converged_);
        });
    }
    // The window's prepared classification when it made one, else one walk
    // over binary window rows that only classifies them.
    const syndrome_detail::ZeroSyndromeClassification& classify(
        detail::SyndromeRowsView syndromes,
        const syndrome_detail::ZeroSyndromeClassification* prepared) {
        if (prepared != nullptr) return *prepared;
        syndrome_detail::validate_batch(syndromes, decoder_.check_count(), &classification_,
                                        true);
        return classification_;
    }
    Decoder& decoder_;
    WindowRepairInvocations counts_;
    // Zero-syndrome classification of a batch the window did not prepare
    // (maintained repair pipelines only; empty for every other family).
    syndrome_detail::ZeroSyndromeClassification classification_;
    // Convergence rows of BP's proven call (empty otherwise).
    std::vector<std::uint8_t> converged_;
};

}  // namespace window_detail

template <typename Decoder>
std::unique_ptr<WindowInner> make_window_inner(Decoder& decoder) {
    return std::make_unique<window_detail::BorrowedWindowInner<Decoder>>(decoder);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_WINDOW_WINDOW_INNER_HPP
