// window_decoder.hpp
//
// WindowDecoder, sliding windows on the CPU. It decodes the windows of a plan in order with inner decoders that the
// caller has built (window_inner.hpp), commits each window's columns and updates the syndrome that remains.
// Its stream methods do the same round by round.
//
// - Only committed columns change the remaining syndrome, through the low bit of each correction byte. A byte that is
//   not 0 or 1 fails the shot's proof.
// - Each selected row is checked once, when it retires, into a flag that stays false once it fails. finish publishes
//   the flags and the logical parity.
// - The posteriors of the overlap are never used as fresh evidence; each window starts from the physical priors.
// - The inner decoders are borrowed and must outlive this object, which serves one caller at a time. They are called
//   once for each window and batch, so vectors, members and workers stay theirs.
// - For partial windows the scratch depends on the active rows, the largest window and the chunk of shots, never on the
//   number of rounds or the batch.

#ifndef LDPC_DECODERS_WINDOW_WINDOW_DECODER_HPP
#define LDPC_DECODERS_WINDOW_WINDOW_DECODER_HPP

#include "../core/detail/canonical_syndrome.hpp"
#include "../core/batch_types.hpp"
#include "../core/detail/flat_rows.hpp"
#include "../core/detail/packed_byte_codec.hpp"
#include "../core/detail/smt_worker_rule.hpp"
#include "shared/stream_commit.hpp"
#include "shared/window_live_cursor.hpp"
#include "shared/window_plan.hpp"
#include "../sector/shared/physical_matrix_match.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace ldpc {

// Repair-stage solves attempted during a call, including a solve that raises.
// Standalone solver inners have no repair stage and leave these counts zero.
struct WindowRepairInvocations {
    std::uint64_t lsd_invocations = 0;
    std::uint64_t osd_invocations = 0;
    void accumulate(const WindowRepairInvocations& other) noexcept {
        lsd_invocations += other.lsd_invocations;
        osd_invocations += other.osd_invocations;
    }
};

class WindowInner {
public:
    virtual ~WindowInner() = default;
    // Built-in borrowed adapters check their prepared correction basis here.
    // Custom C++ adapters retain the explicit caller-owned matrix contract;
    // override this hook when the adapter can inspect its prepared graph.
    virtual void validate_pcm(const PCM&) const {}
    // Mutable transform staging owned by an adapter, excluding its borrowed decoder.
    virtual std::size_t workspace_bytes() const noexcept { return 0; }
    virtual WindowRepairInvocations last_repair_invocations() const noexcept { return {}; }
    // A successful return initialises every correction byte, including an
    // unconverged shot's best effort. Exceptions propagate to the caller.
    virtual void batch_decode(detail::SyndromeRowsView syndromes,
                              detail::MutableRowsView corrections,
                              int num_threads) = 0;
    // One shot's correction as its set local columns, ascending, held until the next call, for a syndrome that is
    // binary by construction. Null, with nothing decoded, where the inner answers rows only.
    virtual const std::vector<int>* decode_support(detail::SyndromeView /*syndrome*/, int /*threads*/) { return nullptr; }
    // A full window's call. An inner whose decoder flags each row exactly
    // when its correction satisfies the row's syndrome (the physical
    // correction it publishes, or, with `logical` set, the one it projects
    // onto that logical matrix itself) says so here, and then answers the
    // whole call with those flags: the window skips its proof, gather and
    // commit. The default declines, and the window proves physical output
    // and commits logical output itself.
    virtual bool proves(const PCM* /*logical*/) const { return false; }
    // An inner whose rows certify only its logical sector (a sector inner under proof = logical_sector) returns its
    // decoder's sentence: the window then proves that sector's rows only and publishes logical calls only.
    virtual const char* physical_refusal() const noexcept { return nullptr; }
    // The sector a logical-sector inner proves (its pass plan's proof sector); -1 otherwise.
    virtual int proof_sector() const noexcept { return -1; }
    virtual void batch_decode_proven(detail::SyndromeRowsView /*syndromes*/,
                                     detail::MutableRowsView /*output*/,
                                     std::uint8_t* /*satisfied*/, int /*threads*/,
                                     bool /*logical*/) {
        LDPC_THROW("window: this inner has no proven call");
    }
    // One publication rule for every window's inner call.
    // `binary`: every byte of `syndromes` is 0 or 1 by construction (rows the
    // caller checked or derived by XOR from checked rows), so an inner that
    // validates its input skips the value scan.
    void batch_decode_counted(detail::SyndromeRowsView syndromes,
                              detail::MutableRowsView corrections, int threads,
                              WindowRepairInvocations& total,
                              const syndrome_detail::ZeroSyndromeClassification* classification = nullptr,
                              bool binary = false) {
        counted(total, syndromes, classification, binary,
                [&] { batch_decode(syndromes, corrections, threads); });
    }
    const std::vector<int>* decode_support_counted(detail::SyndromeView syndrome, int threads,
                                                   WindowRepairInvocations& total) {
        const std::vector<int>* support = nullptr;
        try {
            support = decode_support(syndrome, threads);
        } catch (...) {
            total.accumulate(last_repair_invocations());
            throw;
        }
        if (support) total.accumulate(last_repair_invocations());
        return support;
    }
    void batch_decode_proven_counted(detail::SyndromeRowsView syndromes,
                                     detail::MutableRowsView output,
                                     std::uint8_t* satisfied, int threads, bool logical,
                                     WindowRepairInvocations& total,
                                     const syndrome_detail::ZeroSyndromeClassification* classification = nullptr) {
        counted(total, syndromes, classification, false, [&] {
            batch_decode_proven(syndromes, output, satisfied, threads, logical);
        });
    }

private:
    // A window-classified batch is installed as prevalidated for the call, so
    // an inner that classifies its own input reuses the window's zero flags;
    // a block known binary without flags is installed as binary only.
    template <typename Call>
    void counted(WindowRepairInvocations& total, detail::SyndromeRowsView syndromes,
                 const syndrome_detail::ZeroSyndromeClassification* classification,
                 bool binary, Call&& call) {
        const auto saved = prevalidated_batch_.snapshot();
        if (classification != nullptr) prevalidated_batch_.install(syndromes, *classification);
        else if (binary) prevalidated_batch_.install_binary(syndromes);
        else prevalidated_batch_.restore({});
        detail::ScopeExit restore([this, saved]() noexcept { prevalidated_batch_.restore(saved); });
        try {
            call();
        } catch (...) {
            total.accumulate(last_repair_invocations());
            throw;
        }
        total.accumulate(last_repair_invocations());
    }
protected:
    syndrome_detail::ValidatedBatchMarker prevalidated_batch_;
};

struct WindowCounters : WindowRepairInvocations {
    int threads = 0;  // the width the call's regions and inner calls ran at
    std::uint64_t shots = 0;
    std::uint64_t window_calls = 0;
    std::uint64_t failed_windows = 0;  // shot/windows failing retirement or binary output
    std::uint64_t unresolved = 0;
    bool full_window_bypass = false;

    // One more call's work, at the same width.
    void add(const WindowCounters& more) {
        accumulate(more);
        shots += more.shots;
        window_calls += more.window_calls;
        failed_windows += more.failed_windows;
        unresolved += more.unresolved;
        full_window_bypass |= more.full_window_bypass;
    }
};

// A shot's residual holds the rows of the current window, of both sectors, in rank order (round, then row id). The rows
// that retire are its prefix and the rows that enter its suffix, so one set of maps (Shape) serves every window of a
// template at any horizon. The plan commits each column in exactly one window (asserted at construction), so the
// physical row of a shot is zeroed once, and each window writes and XORs only its committed bits that are set, skipping
// zero words.
//
// A window that covers every round has two shorter paths. A logical call commits set bytes only and uses the final
// residual as its check. If the inner decoder proves the call itself (WindowInner::proves), its flags are published
// instead: no proof pass on a physical call, no gather or commit on a logical one.
class WindowDecoder {
public:
    // `proof_model`: the enclosing whole model of inners that certify one logical sector only
    // (WindowInner::physical_refusal). The owner certifies the proof scope on it natively
    // (sector_detail::logical_sector_scope, against this window's own original detector and observable matrices):
    // the sector its observables factor through, which every inner must name, and that sector's original rows,
    // the only rows the window's proof checks; such a window publishes logical calls only.
    WindowDecoder(std::shared_ptr<const WindowPlan> plan,
                  std::vector<std::unique_ptr<WindowInner>> inners,
                  std::size_t batch_chunk_size = 1024,
                  const PCM* logical_observables = nullptr,
                  const SectorModel* proof_model = nullptr)
        : plan_(std::move(plan)), inners_(std::move(inners)),
          batch_chunk_size_(batch_chunk_size) {
        if (!plan_) LDPC_THROW("window: plan is null");
        const std::size_t windows = plan_->window_count();
        if (inners_.size() != windows) {
            LDPC_THROW("window: one inner decoder is required per window");
        }
        for (std::size_t i = 0; i < inners_.size(); ++i) {
            if (!inners_[i]) LDPC_THROW("window: inner decoder is null");
            inners_[i]->validate_pcm(plan_->window_template(plan_->run_of(i).template_id).pcm);
        }
        if (batch_chunk_size_ == 0 ||
            batch_chunk_size_ > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            LDPC_THROW("window: batch_chunk_size must be in [1, INT_MAX]");
        }
        if (logical_observables) {
            if (logical_observables->bit_count != plan_->bit_count()) {
                LDPC_THROW("window: logical matrix column count does not match the plan");
            }
            logical_ = PCM(logical_observables->check_count,
                           logical_observables->bit_count,
                           logical_observables->csr_ptr,
                           logical_observables->csr_ind);
            // Reuse the canonical CSC construction for original-column commits.
            logical_.ensure_csc();
            has_logical_ = true;
        }
        for (std::size_t id = 0; id < plan_->template_count(); ++id) shapes_.emplace_back(plan_->window_template(id));
        for (const Shape& shape : shapes_) {
            max_rows_ = std::max(max_rows_, shape.rows);
            max_columns_ = std::max(max_columns_, shape.columns);
            max_committed_ = std::max(max_committed_, shape.committed);
        }
        for (const WindowRun& run : plan_->runs()) runs_.emplace_back(run, plan_->window_template(run.template_id));
        std::vector<std::uint8_t> committed(static_cast<std::size_t>(plan_->bit_count()), 0);
        for (std::size_t w = 0; w < windows; ++w) {
            const Window at = window(w);
            for (const auto& [begin, end] : at.shape.commit_runs)
                for (int local = begin; local < end; ++local)
                    if (committed[static_cast<std::size_t>(at.column(static_cast<std::size_t>(local)))]++)
                        LDPC_THROW("window: the plan commits a column in more than one window");
        }
        if (std::find(committed.begin(), committed.end(), std::uint8_t{0}) != committed.end()) {
            LDPC_THROW("window: the plan commits some column in no window");
        }
        physical_refusal_ = inners_.front()->physical_refusal();
        for (const auto& inner : inners_)
            if ((inner->physical_refusal() != nullptr) != (physical_refusal_ != nullptr) ||
                inner->proof_sector() != inners_.front()->proof_sector())
                LDPC_THROW("window: every inner must certify the same proof (all syndrome or all one logical sector)");
        if (physical_refusal_ && !proof_model)
            LDPC_THROW("window: logical-sector inners need the enclosing model that certifies their proof sector");
        if (!physical_refusal_ && proof_model)
            LDPC_THROW("window: a proof model applies to logical-sector inners only");
        if (physical_refusal_ && !has_logical_)
            LDPC_THROW("window: logical-sector inners need logical observables");
        std::vector<std::uint8_t> proof_rows;
        if (proof_model) {
            sector_detail::LogicalSectorScope scope =
                sector_detail::logical_sector_scope(*proof_model, plan_->materialise_pcm(), &logical_);
            if (scope.sector != inners_.front()->proof_sector())
                LDPC_THROW("window: the inners' proof sector is not the one the enclosing model certifies");
            proof_rows = std::move(scope.rows);
            if (std::none_of(proof_rows.begin(), proof_rows.end(), [](std::uint8_t kept) { return kept != 0; }))
                LDPC_THROW("window: the certified proof sector has no row");
        }
        // Each window's retiring rows selected by the original proof scope; windows with one selection share it.
        std::map<std::vector<std::uint8_t>, std::size_t> selections;
        proof_of_window_.reserve(windows);
        for (std::size_t w = 0; w < windows; ++w) {
            const Window at = window(w);
            std::vector<std::uint8_t> mask(at.shape.retiring, 1);
            const auto& retiring = plan_->window_template(at.run.plan.template_id).retire_local_rows;
            for (std::size_t i = 0; !proof_rows.empty() && i < retiring.size(); ++i) {
                const auto local = static_cast<std::size_t>(retiring[i]);
                mask[at.shape.place(local)] =
                    static_cast<std::uint8_t>(proof_rows[static_cast<std::size_t>(at.row(local))] != 0);
            }
            const auto [found, added] = selections.try_emplace(std::move(mask), proofs_.size());
            if (added) proofs_.emplace_back(found->first);
            proof_of_window_.push_back(found->second);
        }
    }

    // `binary_known` says every input byte is 0 or 1 by construction (a NumPy
    // bool block): the walk then only classifies a bypass's zero rows, and
    // reads nothing for any other route.
    // `packed`: both blocks hold a bit a value, little-endian, at strides in bytes, and `checks` and `width` still count
    // bits. Each window reads its rows' bits as they enter and writes the bits it commits.
    void batch_decode(detail::SyndromeRowsView syndromes,
                      detail::MutableRowsView output,
                      std::uint8_t* satisfied, int num_threads,
                      bool logical_output = false, bool binary_known = false, bool packed = false) {
        if (live_.active) LDPC_THROW("window: close the live stream before a batch call");
        counters_ = {};
        if (num_threads < 0) LDPC_THROW("window: num_threads must be non-negative");
        if (physical_refusal_ && !logical_output) LDPC_THROW(physical_refusal_);
        num_threads = call_width(num_threads);
        counters_.threads = num_threads;
        if (logical_output && !has_logical_) {
            LDPC_THROW("window: logical observables are not configured");
        }
        const std::size_t checks = static_cast<std::size_t>(plan_->check_count());
        const std::size_t bits = static_cast<std::size_t>(plan_->bit_count());
        const std::size_t width = logical_output ?
            static_cast<std::size_t>(logical_.check_count) : bits;
        const auto row_bytes = [packed](std::size_t values) { return packed ? (values + 7) / 8 : values; };
        const auto input_bytes = detail::make_syndrome_rows(syndromes.data, syndromes.stride, syndromes.shots,
                                                            row_bytes(syndromes.checks));
        const auto output_bytes = detail::make_mutable_rows(output.data, output.stride, output.shots,
                                                            row_bytes(output.width));
        // A syndrome of the wrong width is the caller's input (ValueError); the output's shape is the binding's.
        if (syndromes.checks != checks) LDPC_REFUSE_SYNDROME("window: input batch shape does not match the plan");
        if (output.width != width || output.shots != syndromes.shots)
            LDPC_THROW("window: output batch shape does not match the plan");
        syndrome_detail::reject_output_overlap(input_bytes, output_bytes,
                                               "window: input and output buffers must not alias");
        // A full window answered by its inner's own call: the proven call
        // (WindowInner::proves) or the physical delegation.
        const bool proven_bypass = plan_->full_window() && satisfied != nullptr &&
            inners_.front()->proves(logical_output ? &logical_ : nullptr);
        const bool bypass = proven_bypass || (plan_->full_window() && !logical_output);
        if (bypass && packed) return decode_unpacked_chunks(syndromes, output, satisfied, num_threads, logical_output);
        // One walk validates every byte and, for a bypass, classifies the
        // zero rows the inner call is handed with it; every other route keeps
        // no per-shot flags. The size refusal still follows the binary one.
        // A binary block is walked only to classify a bypass's rows.
        const bool classify = bypass &&
            syndromes.shots <= static_cast<std::size_t>(std::numeric_limits<int>::max());
        auto& classification = input_classification_;
        const detail::ScopeExit release_classification(
            [&]() noexcept { classification.release(); });
        if (classify) {
            classification.reset(syndromes.shots);
            for (std::size_t shot = 0; shot < syndromes.shots; ++shot) {
                const detail::SyndromeView row = syndromes.row(shot);
                const bool nonzero = binary_known
                    ? syndrome_detail::walk_row<false>(row.data(), row.size())
                    : syndrome_detail::walk_row<true>(row.data(), row.size());
                if (nonzero) classification.mark_nonzero(shot);
            }
        } else if (!binary_known && !packed) {
            for (std::size_t shot = 0; shot < syndromes.shots; ++shot) {
                window_detail::LiveCursor::check_binary(syndromes.row(shot));
            }
        }
        if (syndromes.shots > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            LDPC_THROW("batch size exceeds the supported integer range");
        }
        counters_.shots = syndromes.shots;
        if (syndromes.shots == 0) return;
        if (proven_bypass) {
            // The inner's own call, whose flags are this window's proof
            // (WindowInner::proves): no proof pass, gather or commit.
            counters_.full_window_bypass = true;
            ++counters_.window_calls;
            inners_.front()->batch_decode_proven_counted(
                syndromes, output, satisfied, num_threads, logical_output, counters_,
                &classification);
            const auto failures = static_cast<std::uint64_t>(
                std::count(satisfied, satisfied + syndromes.shots, std::uint8_t{0}));
            counters_.unresolved += failures;
            counters_.failed_windows += failures;
            return;
        }
        if (bypass) {
            // Preserve the original inner call shape, order and numerical
            // options. No gather, slice, channel rewrite or chunking occurs.
            counters_.full_window_bypass = true;
            ++counters_.window_calls;
            inners_.front()->batch_decode_counted(syndromes, output, num_threads, counters_,
                                                  &classification);
            // The proof runs on the same team rule as the partial route's
            // staging; the failure count is order-free, so it stays exact.
            const int requested = batch_detail::resolve_thread_count<
                batch_detail::SerialThreadFallback::ForceSingle>(num_threads);
            std::atomic<std::uint64_t> failures{0};
            const PCM& pcm = plan_->window_template(0).pcm;  // the one window's matrix is the original
            for (std::size_t base = 0; base < syndromes.shots; base += batch_chunk_size_) {
                const std::size_t count = std::min(batch_chunk_size_, syndromes.shots - base);
                batch_detail::run_static_shots(static_cast<int>(count),
                    count >= 256 ? std::min(requested, static_cast<int>(count)) : 1,
                    [&](int shot, int) {
                        const std::size_t index = base + static_cast<std::size_t>(shot);
                        const bool valid = proves(pcm, syndromes.row(index), output.row(index));
                        if (satisfied) satisfied[index] = static_cast<std::uint8_t>(valid);
                        if (!valid) failures.fetch_add(1, std::memory_order_relaxed);
                    });
            }
            counters_.unresolved += failures.load();
            counters_.failed_windows += failures.load();
            return;
        }
        const int requested_workers = batch_detail::resolve_thread_count<
            batch_detail::SerialThreadFallback::ForceSingle>(num_threads);
        const std::size_t capacity = std::min(call_chunk(requested_workers), syndromes.shots);
        const auto row_capacity = max_rows_;
        grow(residual_, capacity, row_capacity);
        grow(local_syndromes_, capacity, max_rows_);
        grow(local_corrections_, capacity, max_columns_);
        grow(failed_, capacity, 1);
        grow(binary_valid_, capacity, 1);
        grow(proof_valid_, capacity, 1);
        // A full window reaches here only for logical output (bypass above).
        const bool full_logical = plan_->full_window() && logical_output;
        // Value v of an output row is bit v & place of byte v >> shift.
        const std::size_t shift = packed ? 3 : 0, place = packed ? 7 : 0;
        for (std::size_t base = 0; base < syndromes.shots;) {
            const std::size_t count = std::min(capacity, syndromes.shots - base);
            // Tiny batches keep staging serial; the inner decoder may still
            // use a member team for a one-shot latency request.
            const int workers = count >= 256 ?
                std::min(requested_workers, static_cast<int>(count)) : 1;
            const auto residual = detail::make_mutable_rows(
                residual_.data(), row_capacity, count, row_capacity);
            const auto destination = detail::make_mutable_rows(
                output.data && width != 0 ? output.data + base * output.stride : nullptr,
                output.stride, count, output_bytes.width);
            const Window first = window(0);
            const auto first_s = detail::make_mutable_rows(
                local_syndromes_.data(), first.shape.rows, count, first.shape.rows);
            batch_detail::run_static_shots(static_cast<int>(count), workers,
                [&](int shot, int) {
                    const auto index = static_cast<std::size_t>(shot);
                    const auto input = input_bytes.row(base + index);
                    load_entering(input, residual.row(index), first, packed);
                    binary_valid_[index] = proof_valid_[index] = 1;
                    gather_rows(residual.row(index), first_s.row(index), first.shape);
                    // Zeroed once: each window writes its set committed bits
                    // (physical) or XORs their logical columns into it.
                    auto target = destination.row(index);
                    std::fill(target.begin(), target.end(), std::uint8_t{0});
                });
            for (std::size_t w = 0; w < plan_->window_count(); ++w) {
                const Window at = window(w);
                const bool last = w + 1 == plan_->window_count();
                const Window next = last ? at : window(w + 1);
                const auto local_s = detail::make_mutable_rows(
                    local_syndromes_.data(), at.shape.rows, count, at.shape.rows);
                const auto local_c = detail::make_mutable_rows(
                    local_corrections_.data(), at.shape.columns, count, at.shape.columns);
                const auto next_s = last ? detail::MutableRowsView{} : detail::make_mutable_rows(
                    local_syndromes_.data(), next.shape.rows, count, next.shape.rows);
                ++counters_.window_calls;
                const auto* const support = decode_window(w, local_s.read(), local_c, num_threads);
                batch_detail::run_static_shots(static_cast<int>(count), workers,
                    [&](int shot, int) {
                        const auto index = static_cast<std::size_t>(shot);
                        auto target = destination.row(index);
                        auto remaining = residual.row(index);
                        const auto correction = local_c.row(index);
                        // Every selected row contributes once, at retirement.
                        // Keep that proof separate from malformed-byte validity
                        // and from this window's failed_windows verdict.
                        const auto finish = [this, index, satisfied, base] {
                            const bool valid = binary_valid_[index] != 0 && proof_valid_[index] != 0;
                            binary_valid_[index] = static_cast<std::uint8_t>(valid);
                            if (satisfied) satisfied[base + index] = static_cast<std::uint8_t>(valid);
                        };
                        const bool binary = commit(at, support, correction, remaining, [&](std::size_t, std::size_t col) {
                            if (logical_output) {
                                for (int edge = logical_.csc_ptr[col]; edge < logical_.csc_ptr[col + 1]; ++edge) {
                                    const auto o = static_cast<std::size_t>(logical_.csc_ind[static_cast<std::size_t>(edge)]);
                                    target[o >> shift] ^= static_cast<std::uint8_t>(1U << (o & place));
                                }
                            } else target[col >> shift] |= static_cast<std::uint8_t>(1U << (col & place));
                        });
                        binary_valid_[index] &= static_cast<std::uint8_t>(binary);
                        if (full_logical) {
                            proof_valid_[index] = static_cast<std::uint8_t>(proved_zero(remaining, proof(w)));
                            finish();
                            return;
                        }
                        const bool retired = retired_zero(remaining, proof(w));
                        proof_valid_[index] &= static_cast<std::uint8_t>(retired);
                        failed_[index] = static_cast<std::uint8_t>(!binary || !retired);
                        // The inner has returned, so its targets are dead.
                        // Each shot's complete commit precedes its next gather;
                        // disjoint next-shot rows make this safe under OpenMP.
                        if (last) return finish();
                        retire(remaining, at.shape);
                        load_entering(input_bytes.row(base + index), remaining, next, packed);
                        gather_rows(remaining, next_s.row(index), next.shape);
                    });
                if (full_logical) continue;
                for (std::size_t shot = 0; shot < count; ++shot) {
                    counters_.failed_windows += failed_[shot];
                }
            }
            for (std::size_t shot = 0; shot < count; ++shot) {
                const std::uint64_t unproved = binary_valid_[shot] == 0;
                counters_.unresolved += unproved;
                if (full_logical) counters_.failed_windows += unproved;
            }
            base += count;
        }
    }

    // The live session: one fixed cohort of shots fed round by round through a
    // finite plan, on the CUDA session's surface. A window decodes once every
    // round it reads is in, on the same gather, inner call and commit a batch
    // runs, so a session publishes the finite window's bytes. Every committed
    // detector edge is loaded before commitment, and retirement proves each
    // selected row once before the carried rows move into its places. A batch
    // call waits for stream_close; an inner that raises leaves the session
    // retryable, because nothing commits before the inner returns.
    // `publish_corrections` false withholds every commitment's physical corrections (the commitment keeps its
    // columns, logical delta and proof); a logical-sector window, whose corrections certify the proof sector only,
    // streams only so.
    void start_stream(std::size_t shots, int num_threads = 0, bool publish_corrections = true) {
        live_.refuse_open();
        if (physical_refusal_ && publish_corrections)
            LDPC_THROW("window: a logical-sector window streams with publish_corrections=False: its commitments' "
                       "physical corrections certify the proof sector only");
        if (num_threads < 0) LDPC_THROW("window: num_threads must be non-negative");
        if (shots == 0) LDPC_THROW("window stream needs at least one shot");
        const int width = call_width(num_threads);
        if (shots > call_chunk(width))
            LDPC_THROW("window stream cohort exceeds the resolved chunk");
#ifdef LDPC_WINDOW_TEST_WORK
        const auto previous_residual = residual_.size();
#endif
        grow(residual_, shots, max_rows_);
#ifdef LDPC_WINDOW_TEST_WORK
        LDPC_WINDOW_TEST_WORK(setup_zero_bytes, residual_.size() - previous_residual);
#endif
        grow(local_syndromes_, shots, max_rows_);
        grow(local_corrections_, shots, max_columns_);
        grow(failed_, shots, 1);
        grow(binary_valid_, shots, 1);
        grow(proof_valid_, shots, 1);
        std::fill_n(binary_valid_.begin(), shots, std::uint8_t{1});
        std::fill_n(proof_valid_.begin(), shots, std::uint8_t{1});
        const auto logical_count = static_cast<std::size_t>(logical_.check_count);
        live_logical_.assign(detail::checked_rows_extent(logical_count, shots, logical_count), 0);
        // One pending packet, fully reserved before any commitment can occur.
        live_pending_.columns.reserve(max_committed_);
        if (publish_corrections)
            live_pending_.corrections.reserve(detail::checked_rows_extent(max_committed_, shots, max_committed_));
        live_pending_.logical_delta.reserve(live_logical_.size());
        live_pending_.satisfied.reserve(shots);
        counters_ = {};
        counters_.threads = live_threads_ = width;
        counters_.shots = live_shots_ = shots;
        live_publish_ = publish_corrections;
        live_.begin(*plan_);
    }
    bool stream_publishes_corrections() const { live_.require(); return live_publish_; }
    std::size_t stream_shots() const { live_.require(); return live_shots_; }
    int stream_next_round() const { return live_.next_round(); }
    const std::vector<int>& stream_next_rows() const { return live_.next_rows(); }
    void stream_push_round(int round, std::span<const std::uint8_t> values) {
        live_.require_unready();
        const bool decoded = live_.window == plan_->window_count();
        live_.check_push(round, decoded ? 0 : window(live_.window).end());
        const std::size_t width = live_.next_rows().size();
        if (values.size() != live_shots_ * width) LDPC_REFUSE_SYNDROME("live round shape mismatch");
        window_detail::LiveCursor::check_binary(values);
        // A round's rows hold consecutive ranks in id order: one interval of the current window's rows.
        const auto place = static_cast<std::size_t>(live_.next_rank() - window(live_.window).first_rank());
        for (std::size_t shot = 0; shot < live_shots_; ++shot)
            std::copy_n(values.data() + shot * width, width, residual_.data() + shot * max_rows_ + place);
        live_.advance(*plan_);
    }
    // Whether every round of the next window is in.
    bool stream_ready() const {
        live_.require_unready();
        return live_.window != plan_->window_count() && live_.rounds_ready(window(live_.window).end());
    }
    bool stream_decode_ready() {
        if (!stream_ready()) return false;
        const Window at = window(live_.window);
        const bool last = live_.window + 1 == plan_->window_count();
        const auto row_capacity = max_rows_;
        const auto count = live_shots_;
        const auto local_s = detail::make_mutable_rows(
            local_syndromes_.data(), at.shape.rows, count, at.shape.rows);
        const auto local_c = detail::make_mutable_rows(
            local_corrections_.data(), at.shape.columns, count, at.shape.columns);
        const int workers = count >= 256 ? std::min(live_threads_, static_cast<int>(count)) : 1;
        batch_detail::run_static_shots(static_cast<int>(count), workers, [&](int shot, int) {
            const auto index = static_cast<std::size_t>(shot);
            gather_rows({residual_.data() + index * row_capacity, row_capacity}, local_s.row(index), at.shape);
        });
        const auto* const support = decode_window(live_.window, local_s.read(), local_c, live_threads_);
        ++counters_.window_calls;
        const auto committed = at.shape.committed;
        const auto logical_count = static_cast<std::size_t>(logical_.check_count);
        auto& columns = live_pending_.columns;
        columns.resize(committed);
        int* next = columns.data();
        for (const ColumnBlock& block : at.run.commits) {
            std::iota(next, next + block.count, static_cast<int>(block.first + at.offset * block.step));
            next += block.count;
        }
        if (live_publish_) live_pending_.corrections.assign(count * committed, 0);
        else live_pending_.corrections.clear();
        live_pending_.logical_delta.assign(count * logical_count, 0);
        live_pending_.satisfied.resize(count);
        batch_detail::run_static_shots(static_cast<int>(count), workers, [&](int shot, int) {
            const auto index = static_cast<std::size_t>(shot);
            const auto correction = local_c.row(index);
            std::uint8_t* remaining = residual_.data() + index * row_capacity;
            std::uint8_t* delta = live_pending_.logical_delta.data() + index * logical_count;
            std::uint8_t* running = live_logical_.data() + index * logical_count;
            const bool binary = commit(at, support, correction, {remaining, row_capacity},
                                       [&](std::size_t c, std::size_t col) {
                if (live_publish_) live_pending_.corrections[index * committed + c] = 1;
                if (has_logical_) {
                    for (int edge = logical_.csc_ptr[col]; edge < logical_.csc_ptr[col + 1]; ++edge) {
                        const auto bit = static_cast<std::size_t>(logical_.csc_ind[static_cast<std::size_t>(edge)]);
                        delta[bit] ^= std::uint8_t{1};
                        running[bit] ^= std::uint8_t{1};
                    }
                }
            });
            const bool retired = retired_zero({remaining, row_capacity}, proof(live_.window));
            if (!last) retire({remaining, row_capacity}, at.shape);
            failed_[index] = static_cast<std::uint8_t>(!binary || !retired);
            binary_valid_[index] &= static_cast<std::uint8_t>(binary);
            proof_valid_[index] &= static_cast<std::uint8_t>(retired);
            live_pending_.satisfied[index] = binary_valid_[index] & proof_valid_[index];
        });
        for (std::size_t shot = 0; shot < count; ++shot) counters_.failed_windows += failed_[shot];
        live_pending_.window = live_.window;
        live_pending_.final = last;
        live_.ready = true;
        return true;
    }
    const WindowStreamCommit& stream_pending() const { live_.require_pending(); return live_pending_; }
    void stream_acknowledge() { live_.acknowledge(); }
    void stream_finish(std::span<std::uint8_t> logical, std::span<std::uint8_t> satisfied) {
        live_.require_complete(plan_->window_count());
        if (logical.size() != live_logical_.size() || satisfied.size() != live_shots_)
            LDPC_THROW("live result shape mismatch");
        std::copy(live_logical_.begin(), live_logical_.end(), logical.begin());
        counters_.unresolved = 0;
        for (std::size_t shot = 0; shot < live_shots_; ++shot) {
            satisfied[shot] = static_cast<std::uint8_t>(
                binary_valid_[shot] && proof_valid_[shot]);
            counters_.unresolved += !satisfied[shot];
        }
    }
    void stream_close() noexcept { live_.close(); }
    std::size_t stream_logical_count() const noexcept { return static_cast<std::size_t>(logical_.check_count); }
    std::size_t stream_workspace_bytes() const noexcept {
        return residual_.capacity() + local_syndromes_.capacity() + local_corrections_.capacity() +
            failed_.capacity() + binary_valid_.capacity() + proof_valid_.capacity() + live_logical_.capacity() +
            live_pending_.columns.capacity() * sizeof(int) + live_pending_.corrections.capacity() +
            live_pending_.logical_delta.capacity() + live_pending_.satisfied.capacity();
    }
    std::size_t stream_row_capacity() const noexcept { return max_rows_; }

    const WindowPlan& plan() const noexcept { return *plan_; }
    const WindowCounters& counters() const noexcept { return counters_; }
    std::size_t batch_chunk_size() const noexcept { return batch_chunk_size_; }
    // An omitted chunk: batch_chunk_size is a minimum, and a call gives each
    // worker kChunkTilesPerWorker of the widest cross-shot tile (64 int8 lanes),
    // so a wide team's inner calls have tiles to refill from. Partial-window
    // scratch stays bounded by the chunk, never the batch, and the chunk stops
    // where that scratch reaches kChunkScratchBytes, but never below
    // batch_chunk_size: where one shot's staging exceeds kChunkScratchBytes /
    // batch_chunk_size, the minimum passes kChunkScratchBytes. A chunk the caller
    // named stays exact.
    void follow_workers_with_chunk() noexcept { chunk_follows_workers_ = true; }
    bool has_logical_observables() const noexcept { return has_logical_; }
    // The inners' sentence a logical-sector window's physical calls refuse with; null when they publish.
    const char* physical_refusal() const noexcept { return physical_refusal_; }
    int logical_observable_count() const noexcept { return logical_.check_count; }
    std::size_t workspace_bytes() const noexcept {
        std::size_t adapter_bytes = 0;
        for (const auto& inner : inners_) adapter_bytes += inner->workspace_bytes();
        return adapter_bytes + stream_workspace_bytes();
    }

private:
    // One worker a core, for every region and inner call of a call: a second one
    // on a core speeds up no route of a window. CUDA windows (window/gpu) have
    // their own entry and never come here.
    static int call_width(int num_threads) {
        return detail::one_worker_a_core(batch_detail::resolve_thread_count<
            batch_detail::SerialThreadFallback::ForceSingle>(num_threads));
    }
    // The maps of one plan template, shared by its windows. A local row's place in the residual is its rank relative
    // to the window's first row.
    struct Shape {
        explicit Shape(const WindowTemplate& t)
            : rows(static_cast<std::size_t>(t.pcm.check_count)), columns(static_cast<std::size_t>(t.pcm.bit_count)),
              committed(t.commit_local_columns.size()), retiring(t.retire_local_rows.size()),
              carried(static_cast<std::size_t>(t.carried)), entering(t.entering_local_rows) {
            const auto& ranks = t.relative_ranks;
            for (std::size_t i = 0; i < rows && places.empty(); ++i)
                if (ranks[i] != static_cast<int>(i)) places = ranks;
            // The plan lists committed local columns in increasing order: each consecutive run is kept once.
            column_ptr.assign(columns + 1, 0);
            for (int local : t.commit_local_columns) {
                if (commit_runs.empty() || commit_runs.back().second != local) commit_runs.emplace_back(local, local + 1);
                else ++commit_runs.back().second;
                column_ptr[static_cast<std::size_t>(local) + 1] =
                    t.pcm.csc_ptr[static_cast<std::size_t>(local) + 1] - t.pcm.csc_ptr[static_cast<std::size_t>(local)];
            }
            std::partial_sum(column_ptr.begin(), column_ptr.end(), column_ptr.begin());
            // The overlap covers a committed column's complete original support, so its local rows are all of it.
            for (int local : t.commit_local_columns)
                for (int edge = t.pcm.csc_ptr[static_cast<std::size_t>(local)];
                     edge < t.pcm.csc_ptr[static_cast<std::size_t>(local) + 1]; ++edge)
                    column_places.push_back(ranks[static_cast<std::size_t>(t.pcm.csc_ind[static_cast<std::size_t>(edge)])]);
        }
        std::size_t place(std::size_t local) const {
            return places.empty() ? local : static_cast<std::size_t>(places[local]);
        }
        void flip(std::size_t column, std::span<std::uint8_t> residual) const noexcept {
            for (int edge = column_ptr[column]; edge < column_ptr[column + 1]; ++edge)
                residual[static_cast<std::size_t>(column_places[static_cast<std::size_t>(edge)])] ^= 1U;
        }
        std::size_t rows, columns, committed;
        std::size_t retiring, carried;      // the retiring rows are the first places, the entering rows those from `carried`
        const std::vector<int>& entering;   // the entering local rows
        std::vector<int> places;            // empty: local row i is at place i
        std::vector<std::pair<int, int>> commit_runs;  // half-open ranges of committed local columns, in order
        std::vector<int> column_ptr, column_places;    // each committed local column's rows; empty for the others
    };
    // Consecutive original columns: in window `offset` of the run, `count` of them from first + offset * step.
    struct ColumnBlock {
        std::int64_t first, step;
        std::size_t count;
    };
    // One plan run. `first` >= 0: the entering rows are the consecutive original rows from first + offset * step, in
    // the order of their places. `commits`: the committed columns in the plan's order.
    struct Run {
        Run(const WindowRun& run, const WindowTemplate& t) : plan(run) {
            for (int local : t.commit_local_columns) {
                const std::int64_t origin = run.column_origin[static_cast<std::size_t>(local)];
                const std::int64_t lane = run.column_step[static_cast<std::size_t>(local)];
                if (commits.empty() || commits.back().step != lane ||
                    commits.back().first + static_cast<std::int64_t>(commits.back().count) != origin)
                    commits.push_back({origin, lane, 0});
                ++commits.back().count;
            }
            const auto& entering = t.entering_local_rows;
            for (std::size_t e = 0; e < entering.size(); ++e) {
                const auto local = static_cast<std::size_t>(entering[e]);
                const std::int64_t origin = run.row_origin[local], lane = run.row_step[local];
                if (e == 0) first = origin, step = lane;
                if (t.relative_ranks[local] != t.carried + static_cast<int>(e) ||
                    origin != first + static_cast<std::int64_t>(e) || lane != step) {
                    first = -1;
                    return;
                }
            }
        }
        const WindowRun& plan;
        std::int64_t first = -1, step = 0;
        std::vector<ColumnBlock> commits;
    };
    // The retiring rows one window's proof checks: a byte a place, 1 where the row is checked.
    struct Proof {
        explicit Proof(std::vector<std::uint8_t> selected)
            : mask(std::move(selected)),
              count(static_cast<std::size_t>(std::count(mask.begin(), mask.end(), std::uint8_t{1}))) {}
        std::vector<std::uint8_t> mask;
        std::size_t count;
    };
    // Window `offset` of its run.
    struct Window {
        const Run& run;
        const Shape& shape;
        std::int64_t offset;
        int span;
        int row(std::size_t local) const {
            return static_cast<int>(run.plan.row_origin[local] + offset * run.plan.row_step[local]);
        }
        int column(std::size_t local) const {
            return static_cast<int>(run.plan.column_origin[local] + offset * run.plan.column_step[local]);
        }
        int end() const { return static_cast<int>(run.plan.begin_origin + offset * run.plan.begin_step) + span; }
        std::int64_t first_rank() const { return run.plan.rank_origin + offset * run.plan.rank_step; }
    };
    Window window(std::size_t w) const {
        const WindowRun& run = plan_->run_of(w);
        return {runs_[static_cast<std::size_t>(&run - plan_->runs().data())], shapes_[run.template_id],
                static_cast<std::int64_t>(w - run.first_window), plan_->window_template(run.template_id).span};
    }
    const Proof& proof(std::size_t w) const { return proofs_[proof_of_window_[w]]; }

    // Window w's inner call. One shot reads its correction as a list where the inner gives one; else the result is
    // null and `corrections` holds the rows. The local rows are gathered from the checked input and the XOR of
    // committed low bits: binary by construction.
    const std::vector<int>* decode_window(std::size_t w, detail::SyndromeRowsView syndromes,
                                          detail::MutableRowsView corrections, int threads) {
        if (syndromes.shots == 1)
            if (const auto* support = inners_[w]->decode_support_counted(syndromes.row(0), threads, counters_))
                return support;
        inners_[w]->batch_decode_counted(syndromes, corrections, threads, counters_, nullptr, true);
        return nullptr;
    }
    // XORs the committed columns that `support` or the correction row sets into the residual and gives each to
    // write(its position in the commit, its original column). Whether every committed byte is binary: only committed
    // bytes affect the proof, and a malformed byte still counts by its low bit.
    template <class Write>
    static bool commit(const Window& at, const std::vector<int>* support, std::span<const std::uint8_t> correction,
                       std::span<std::uint8_t> remaining, Write write) {
        if (!support) return commit_bits(at, correction, remaining, write);
        const Shape& shape = at.shape;
        std::size_t run = 0, offset = 0;
        for (const int set : *support) {
            while (run < shape.commit_runs.size() && set >= shape.commit_runs[run].second) {
                offset += static_cast<std::size_t>(shape.commit_runs[run].second - shape.commit_runs[run].first);
                ++run;
            }
            if (run == shape.commit_runs.size()) break;
            const int first = shape.commit_runs[run].first;
            if (set < first) continue;
            const auto j = static_cast<std::size_t>(set);
            shape.flip(j, remaining);
            write(offset + static_cast<std::size_t>(set - first), static_cast<std::size_t>(at.column(j)));
        }
        return true;
    }
    template <class Write>
    static bool commit_bits(const Window& at, std::span<const std::uint8_t> correction,
                            std::span<std::uint8_t> remaining, Write write) {
        const Shape& shape = at.shape;
        bool binary = true;
        std::size_t offset = 0;
        for (const auto& [first, last] : shape.commit_runs) {
            const auto begin = static_cast<std::size_t>(first);
            const auto end = static_cast<std::size_t>(last);
            const auto visit = [&](std::size_t j) {
                const auto raw = correction[j];
                binary = binary && raw <= 1;
                if (!(raw & 1U)) return;
                shape.flip(j, remaining);
                write(offset + (j - begin), static_cast<std::size_t>(at.column(j)));
            };
            std::size_t local = begin;
            for (; local + 8 <= end; local += 8) {
                std::uint64_t word;
                std::memcpy(&word, correction.data() + local, sizeof word);
                if (word)
                    for (std::size_t j = local; j < local + 8; ++j) visit(j);
            }
            for (; local < end; ++local) visit(local);
            offset += end - begin;
        }
        return binary;
    }

    // Whether every byte of the residual row is zero: one OR over 8-byte words.
    static bool all_zero(std::span<const std::uint8_t> row) noexcept {
        std::uint64_t any = 0;
        std::size_t i = 0;
        for (; i + 8 <= row.size(); i += 8) {
            std::uint64_t word;
            std::memcpy(&word, row.data() + i, sizeof word);
            any |= word;
        }
        for (; i < row.size(); ++i) any |= row[i];
        return any == 0;
    }
    // Whether every selected retiring row of the residual is zero.
    static bool selected_zero(std::span<const std::uint8_t> residual, const Proof& proof) noexcept {
        if (proof.count == proof.mask.size()) return all_zero(residual.first(proof.mask.size()));
        std::uint8_t any = 0;
        for (std::size_t i = 0; i < proof.mask.size(); ++i) any |= residual[i] & proof.mask[i];
        return any == 0;
    }
    // The final proof of a full window's logical call.
    static bool proved_zero(std::span<const std::uint8_t> residual, const Proof& proof) noexcept {
#ifdef LDPC_WINDOW_TEST_WORK
        LDPC_WINDOW_TEST_WORK(proof_rows, proof.count);
#endif
        return selected_zero(residual, proof);
    }
    static constexpr std::size_t kChunkTileShots = 64, kChunkTilesPerWorker = 4;
    static constexpr std::size_t kChunkScratchBytes = std::size_t(64) << 20;
    std::size_t call_chunk(int workers) const noexcept {
        if (!chunk_follows_workers_) return batch_chunk_size_;
        const std::size_t shot_bytes = 2 * max_rows_ + max_columns_ + 3U;
#ifdef LDPC_WINDOW_TEST_WORK
        LDPC_WINDOW_TEST_WORK(chunk_shot_bytes, shot_bytes);
#endif
        const std::size_t wanted = static_cast<std::size_t>(workers) * kChunkTilesPerWorker * kChunkTileShots;
        return std::max(batch_chunk_size_, std::min(wanted, kChunkScratchBytes / shot_bytes));
    }
    static bool retired_zero(std::span<const std::uint8_t> residual, const Proof& proof) noexcept {
#ifdef LDPC_WINDOW_TEST_WORK
        LDPC_WINDOW_TEST_WORK(retired_rows, proof.count);
#endif
        return selected_zero(residual, proof);
    }
    // The next window's carried rows move to its first places.
    static void retire(std::span<std::uint8_t> residual, const Shape& shape) noexcept {
        std::copy(residual.begin() + static_cast<std::ptrdiff_t>(shape.retiring),
                  residual.begin() + static_cast<std::ptrdiff_t>(shape.rows), residual.begin());
    }
    // The full window's inner call reads and writes a byte a value: a packed batch goes there in chunks.
    void decode_unpacked_chunks(detail::SyndromeRowsView syndromes, detail::MutableRowsView output,
                                std::uint8_t* satisfied, int num_threads, bool logical_output) {
        const std::size_t checks = syndromes.checks, width = output.width, shots = syndromes.shots;
        const std::size_t chunk = std::min(shots, call_chunk(batch_detail::resolve_thread_count<
            batch_detail::SerialThreadFallback::ForceSingle>(num_threads)));
        std::vector<std::uint8_t> rows(chunk * checks), made(chunk * width);
        WindowCounters total = counters_;
        for (std::size_t base = 0, count; base < shots; base += count) {
            count = std::min(chunk, shots - base);
            for (std::size_t shot = 0; shot < count; ++shot)
                detail::expand_packed_row(syndromes.row(base + shot).data(), rows.data() + shot * checks, checks);
            batch_decode({rows.data(), checks, count, checks}, {made.data(), width, count, width},
                         satisfied ? satisfied + base : nullptr, num_threads, logical_output, true);
            total.add(counters_);
            for (std::size_t shot = 0; shot < count; ++shot)
                detail::pack_binary_row(made.data() + shot * width, output.row(base + shot).data(), width);
        }
        counters_ = total;
    }
    // `packed`: `input` holds a bit a row.
    static void load_entering(detail::SyndromeView input, std::span<std::uint8_t> residual, const Window& at,
                              bool packed = false) noexcept {
        const Shape& shape = at.shape;
        if (packed) {
            for (std::size_t i = 0; i < shape.entering.size(); ++i) {
                const auto local = static_cast<std::size_t>(shape.entering[i]);
                const auto row = static_cast<std::size_t>(at.row(local));
                residual[shape.place(local)] = static_cast<std::uint8_t>((input.data()[row >> 3] >> (row & 7U)) & 1U);
            }
        } else if (at.run.first >= 0) {
            std::copy_n(input.data() + (at.run.first + at.offset * at.run.step), shape.entering.size(),
                        residual.data() + shape.carried);
        } else {
            for (int row : shape.entering) {
                const auto local = static_cast<std::size_t>(row);
                residual[shape.place(local)] = input[static_cast<std::size_t>(at.row(local))];
            }
        }
#ifdef LDPC_WINDOW_TEST_WORK
        LDPC_WINDOW_TEST_WORK(finite_input_bytes, shape.entering.size());
#endif
    }
    static void gather_rows(detail::SyndromeView residual, std::span<std::uint8_t> target, const Shape& shape) noexcept {
        if (shape.places.empty()) std::copy_n(residual.data(), shape.rows, target.data());
        else
            for (std::size_t row = 0; row < shape.rows; ++row)
                target[row] = residual[static_cast<std::size_t>(shape.places[row])];
    }
    static void grow(std::vector<std::uint8_t>& buffer, std::size_t rows,
                     std::size_t width) {
        const auto bytes = detail::checked_rows_extent(width, rows, width);
        if (buffer.size() < bytes) buffer.resize(bytes);
    }
    static bool proves(const PCM& pcm, detail::SyndromeView syndrome,
                       detail::SyndromeView correction) noexcept {
        for (const auto bit : correction) if (bit > 1) return false;
        for (int row = 0; row < pcm.check_count; ++row) {
            std::uint8_t parity = 0;
            for (int edge = pcm.csr_ptr[static_cast<std::size_t>(row)];
                 edge < pcm.csr_ptr[static_cast<std::size_t>(row + 1)]; ++edge) {
                parity ^= correction[static_cast<std::size_t>(
                    pcm.csr_ind[static_cast<std::size_t>(edge)])];
            }
            if (parity != syndrome[static_cast<std::size_t>(row)]) return false;
        }
        return true;
    }

    std::shared_ptr<const WindowPlan> plan_;
    std::vector<Shape> shapes_;  // one a plan template
    std::vector<Run> runs_;      // one a plan run
    // The distinct proof selections, and each window's: a logical-sector window checks that sector's rows, every
    // other window all of its retiring rows.
    std::vector<Proof> proofs_;
    std::vector<std::size_t> proof_of_window_;
    std::vector<std::unique_ptr<WindowInner>> inners_;
    std::size_t batch_chunk_size_, max_rows_ = 0, max_columns_ = 0, max_committed_ = 0;
    bool chunk_follows_workers_ = false;
    PCM logical_;
    bool has_logical_ = false;
    WindowCounters counters_;
    std::vector<std::uint8_t> residual_, local_syndromes_, local_corrections_,
        failed_, binary_valid_, proof_valid_;
    // The live session reuses bounded batch scratch and adds running logical
    // parity and one pending packet.
    std::vector<std::uint8_t> live_logical_;
    WindowStreamCommit live_pending_;
    window_detail::LiveCursor live_;
    std::size_t live_shots_ = 0;
    int live_threads_ = 1;
    bool live_publish_ = true;
    // The inners' physical refusal (null: every row proved, physical calls published).
    const char* physical_refusal_ = nullptr;

    // The call-scoped input classification, released before every return.
    syndrome_detail::RetainedClassification input_classification_;

};

}  // namespace ldpc

#endif  // LDPC_DECODERS_WINDOW_WINDOW_DECODER_HPP
