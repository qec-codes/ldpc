// decode_request.hpp
//
// Common owning per-shot decode input for generic decoder wrappers, ensembles,
// and pipelines. Holds a syndrome vector and an optional ChannelModel; owns its
// data so requests can be queued or copied between threads. Internal validation
// helpers keep the immutable binary-syndrome contract identical across decoder
// families. The BP decoder exposes its own concrete entry points for
// performance and does not consume this type directly. The SyndromeDecoder
// concept in decoder_concepts.hpp formalises "accepts DecodeRequest<T> and
// returns DecodeResult".

#ifndef LDPC_DECODERS_CORE_DECODE_REQUEST_HPP
#define LDPC_DECODERS_CORE_DECODE_REQUEST_HPP

#include "../../core/error.hpp"
#include "channel_models.hpp"
#include "detail/flat_rows.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace ldpc {

namespace syndrome_detail {

// The one zero-syndrome classification of a call: one byte per shot, 1 when
// at least one check is set. It is produced by the validation walk: that
// loop already reads every byte of every row, so the classification costs one
// OR per byte there and nothing below the boundary may walk the rows again to
// ask the same question. `shot_count` records what the answer covers, so a
// consumer can prove the classification it holds belongs to the call it is
// serving. `shot_is_nonzero` is grow-only (assign never releases capacity),
// like every other call-scoped buffer on the decoders.
struct ZeroSyndromeClassification {
    std::vector<uint8_t> shot_is_nonzero;
    size_t shot_count = 0;
    size_t nonzero_count = 0;

    void reset(size_t shots) {
        shot_is_nonzero.assign(shots, 0U);
        shot_count = shots;
        nonzero_count = 0;
    }
    void mark_nonzero(size_t shot) {
        shot_is_nonzero[shot] = 1U;
        ++nonzero_count;
    }
    [[nodiscard]] bool covers(size_t shots) const noexcept {
        return shot_count == shots && shot_is_nonzero.size() == shots;
    }
    [[nodiscard]] bool is_zero(size_t shot) const noexcept {
        return shot_is_nonzero[shot] == 0U;
    }
    // The per-shot flags as the backends' ABI takes them; null on an empty
    // call, which is also what that ABI's "classify it yourself" means (there
    // is nothing to classify).
    [[nodiscard]] const uint8_t* flags() const noexcept {
        return shot_is_nonzero.empty() ? nullptr : shot_is_nonzero.data();
    }
};

// One row's walk: whether any check is set, and, unless the bytes are
// binary by construction (`CheckBinary` false)) a refusal of any byte above
// 1. The loop ORs the bytes and their high bits and decides after it, so it
// has no early exit and the compiler vectorises it; a row raises the same
// message as a byte-by-byte test would.
template <bool CheckBinary = true>
inline bool walk_row(const uint8_t* row, size_t checks) {
    uint8_t nonzero = 0;
    uint8_t high = 0;
    for (size_t check = 0; check < checks; ++check) {
        nonzero |= row[check];
        if constexpr (CheckBinary) {
            high |= static_cast<uint8_t>(row[check] & 0xFEU);
        }
    }
    if (CheckBinary && high != 0U) {
        LDPC_REFUSE_SYNDROME("syndrome entries must be binary");
    }
    return nonzero != 0U;
}

// Returns whether the syndrome has at least one set check: the single-shot
// half of the same rule: the caller has just paid for a full pass over the
// row, so it leaves holding the classification and never re-reads the row to
// recover it. Callers that only want the check ignore the value.
inline bool validate(detail::SyndromeView syndrome,
                     int check_count) {
    if (syndrome.size() != static_cast<size_t>(check_count)) {
        LDPC_REFUSE_SYNDROME("syndrome size does not match check_count");
    }
    return walk_row(syndrome.data(), syndrome.size());
}

inline void validate_batch(
    const std::vector<std::vector<uint8_t>>& syndromes,
    int check_count,
    ZeroSyndromeClassification* classification = nullptr) {
    if (syndromes.size() >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
        LDPC_THROW("batch size exceeds the supported integer range");
    }
    if (classification != nullptr) {
        classification->reset(syndromes.size());
    }
    for (size_t shot = 0; shot < syndromes.size(); ++shot) {
        const bool nonzero = validate(syndromes[shot], check_count);
        if (classification != nullptr && nonzero) {
            classification->mark_nonzero(shot);
        }
    }
}

// The flat twin, byte for byte the same contract and the same error
// precedence: the batch-size range first, then (shot by shot, in ascending
// order) the row width and the binary check. A flat block has one width for
// every row, so the width test is hoisted out of the loop; it still reports
// the first row's failure first, because every row would report the same one.
// `binary_known` says every byte is 0 or 1 by construction (a bool block,
// rows checked while converting): the walk then only classifies, and with no
// classification to produce it reads no row.
inline void validate_batch(detail::SyndromeRowsView syndromes,
                           int check_count,
                           ZeroSyndromeClassification* classification =
                               nullptr,
                           bool binary_known = false) {
    if (syndromes.shots >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
        LDPC_THROW("batch size exceeds the supported integer range");
    }
    // After the range check, so an unrepresentable
    // batch reports exactly that.
    if (classification != nullptr) {
        classification->reset(syndromes.shots);
    }
    if (syndromes.shots == 0) {
        return;
    }
    if (syndromes.checks != static_cast<size_t>(check_count)) {
        LDPC_REFUSE_SYNDROME("syndrome size does not match check_count");
    }
    // A zero-width problem addresses nothing, so the block is allowed to be
    // null, and `data + shot * stride` would be undefined on it even though
    // the row loop below would never run. Nothing to check, so return; every
    // shot of a zero-check problem is a zero syndrome, which is what the
    // all-zero classification above already says.
    if (syndromes.checks == 0 || syndromes.data == nullptr) {
        return;
    }
    if (classification == nullptr) {
        if (binary_known) {
            return;
        }
        // Validation alone: one OR of the high bits per row, which the
        // compiler can vectorise, and the same row raising the same message.
        for (size_t shot = 0; shot < syndromes.shots; ++shot) {
            const uint8_t* const row = syndromes.data + shot * syndromes.stride;
            uint8_t high = 0;
            for (size_t check = 0; check < syndromes.checks; ++check) {
                high |= static_cast<uint8_t>(row[check] & 0xFEU);
            }
            if (high != 0U) {
                LDPC_REFUSE_SYNDROME("syndrome entries must be binary");
            }
        }
        return;
    }
    // The classification rides the same walk: a binary row's OR is its "any
    // check set" answer.
    for (size_t shot = 0; shot < syndromes.shots; ++shot) {
        const uint8_t* const row = syndromes.data + shot * syndromes.stride;
        const bool nonzero = binary_known
                                 ? walk_row<false>(row, syndromes.checks)
                                 : walk_row<true>(row, syndromes.checks);
        if (nonzero) {
            classification->mark_nonzero(shot);
        }
    }
}

// The shape half of the flat contract above, same messages, same order, for a
// block whose every byte the language boundary has already checked (a
// narrowing conversion or a nested flatten): the rows are not walked again.
inline void validate_batch_shape(detail::SyndromeRowsView syndromes,
                                 int check_count) {
    if (syndromes.shots >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
        LDPC_THROW("batch size exceeds the supported integer range");
    }
    if (syndromes.shots != 0 &&
        syndromes.checks != static_cast<size_t>(check_count)) {
        LDPC_REFUSE_SYNDROME("syndrome size does not match check_count");
    }
}

}  // namespace syndrome_detail

namespace channel_detail {

// Whether every value is finite. The loop has no early exit, so the compiler
// vectorises it.
template <typename T>
inline bool all_finite(std::span<const T> values) noexcept {
    unsigned finite = 1U;
    for (const T value : values) finite &= static_cast<unsigned>(std::isfinite(value));
    return finite != 0U;
}

}  // namespace channel_detail

template <typename T>
struct DecodeRequest {
    // Syndrome bits to satisfy (one per parity-check-matrix row).
    std::vector<uint8_t> syndrome;
    // Optional per-shot channel side-information; decoders that received a
    // model they do not support must reject the request loudly.
    std::optional<ChannelModel<T>> channel;
    // When true, a decoder may return only logical observables (smaller
    // output) if it supports logical projection; see DecodeResult.
    bool logical_only = false;
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_DECODE_REQUEST_HPP
