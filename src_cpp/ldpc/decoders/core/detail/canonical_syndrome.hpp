// canonical_syndrome.hpp
//
// Prepares the syndrome bytes of a CPU call: one walk checks the shape, refuses
// a byte above 1 ("syndrome entries must be binary") and finds the all-zero
// rows. Every later stage borrows that one view, so no row is checked twice.
//
// - The walk finishes before any worker starts.
// - A view is borrowed for one synchronous call and never kept after it. The
//   zero classification is released with the call
//   (RetainedClassification::release), so an owner keeps nothing that grows
//   with the shot count.
// - Rows that the caller knows are binary (a bool block, or rows checked while
//   they were converted) are classified without the check of the high bits.
// - Packed input already holds bits and has an ABI of its own.

#ifndef LDPC_DECODERS_CORE_DETAIL_CANONICAL_SYNDROME_HPP
#define LDPC_DECODERS_CORE_DETAIL_CANONICAL_SYNDROME_HPP

#include "../decode_request.hpp"
#include "team_validation.hpp"

#include <type_traits>
#include <utility>

namespace ldpc::syndrome_detail {

// Owner classification uses the existing flags/count contract. It is call
// scoped: the owning batch entry calls release() on every exit, so no owner
// retains bytes that scale with the shot count (the pool rule). A copy/clone
// begins empty; no parent call's classification is duplicated into a worker.
class RetainedClassification final : public ZeroSyndromeClassification {
public:
    RetainedClassification() = default;
    RetainedClassification(const RetainedClassification&) noexcept
        : ZeroSyndromeClassification{} {}
    RetainedClassification& operator=(const RetainedClassification& other) noexcept {
        if (this != &other) {
            shot_is_nonzero.clear();
            shot_count = nonzero_count = 0;
        }
        return *this;
    }
    RetainedClassification(RetainedClassification&&) noexcept = default;
    RetainedClassification& operator=(RetainedClassification&&) noexcept = default;

    // Ends the call: frees the per-shot flags and clears the counts.
    void release() noexcept {
        std::vector<uint8_t>().swap(shot_is_nonzero);
        shot_count = nonzero_count = 0;
    }
};

// Refuse overlapping caller input and output blocks before any write. Padding
// remains part of the alias contract.
inline void reject_output_overlap(detail::SyndromeRowsView input,
                                  detail::MutableRowsView output,
                                  const char* message) {
    const size_t in_extent = detail::checked_rows_extent(input.stride, input.shots, input.checks);
    const size_t out_extent = detail::checked_rows_extent(output.stride, output.shots, output.width);
    const auto in_address = reinterpret_cast<std::uintptr_t>(input.data);
    const auto out_address = reinterpret_cast<std::uintptr_t>(output.data);
    if (in_extent && out_extent &&
        (in_address <= out_address ? out_address - in_address < in_extent
                                   : in_address - out_address < out_extent)) {
        LDPC_THROW(message);
    }
}

struct PreparedRow {
    detail::SyndromeView view;
    bool nonzero = false;
};

// Scoped child prevalidation is keyed to the prepared row's pointer and extent,
// including an active zero-length row. Decoder copies/moves must not inherit
// another object's live call. A scope explicitly saves/restores a plain value
// snapshot, so nested use and exceptions preserve the previous marker.
class ValidatedRowMarker {
public:
    struct State {
        const uint8_t* data = nullptr;
        size_t size = 0;
        bool nonzero = false;
    };
    using Snapshot = std::optional<State>;

    ValidatedRowMarker() = default;
    ValidatedRowMarker(const ValidatedRowMarker&) noexcept {}
    ValidatedRowMarker& operator=(const ValidatedRowMarker&) noexcept {
        state_.reset();
        return *this;
    }
    ValidatedRowMarker(ValidatedRowMarker&& other) noexcept {
        other.state_.reset();
    }
    ValidatedRowMarker& operator=(ValidatedRowMarker&& other) noexcept {
        state_.reset();
        other.state_.reset();
        return *this;
    }
    [[nodiscard]] Snapshot snapshot() const noexcept { return state_; }
    void restore(Snapshot saved) noexcept { state_ = saved; }
    void install(detail::SyndromeView row, bool nonzero) noexcept {
        state_ = State{row.data(), row.size(), nonzero};
    }
    [[nodiscard]] bool matches(detail::SyndromeView row) const noexcept {
        return state_.has_value() && state_->data == row.data() &&
               state_->size == row.size();
    }
    [[nodiscard]] bool nonzero() const noexcept { return state_->nonzero; }

private:
    Snapshot state_;
};

// A parent's prepared flat block is borrowed only during one synchronous
// child call. All geometry and pointer fields must match; copies/moves never
// inherit the live borrow. The owner keeps both bytes and classification alive.
class ValidatedBatchMarker {
public:
    struct State {
        detail::SyndromeRowsView rows;
        const ZeroSyndromeClassification* classification = nullptr;
    };
    using Snapshot = std::optional<State>;
    ValidatedBatchMarker() = default;
    ValidatedBatchMarker(const ValidatedBatchMarker&) noexcept {}
    ValidatedBatchMarker& operator=(const ValidatedBatchMarker&) noexcept {
        state_.reset(); return *this;
    }
    ValidatedBatchMarker(ValidatedBatchMarker&& other) noexcept { other.state_.reset(); }
    ValidatedBatchMarker& operator=(ValidatedBatchMarker&& other) noexcept {
        state_.reset(); other.state_.reset(); return *this;
    }
    [[nodiscard]] Snapshot snapshot() const noexcept { return state_; }
    void restore(Snapshot saved) noexcept { state_ = saved; }
    void install(detail::SyndromeRowsView rows, const ZeroSyndromeClassification& classification) {
        if (!classification.covers(rows.shots)) LDPC_THROW("batch classification does not cover the prepared input");
        state_ = State{rows, &classification};
    }
    // A block binary by construction (a NumPy bool block, or rows the binding
    // checked while converting them) but not classified: a walk over it
    // classifies without the high-bit test.
    void install_binary(detail::SyndromeRowsView rows) noexcept {
        state_ = State{rows, nullptr};
    }
    // Null for a binary-only borrow: its caller classifies the rows itself.
    [[nodiscard]] const ZeroSyndromeClassification* classification(
        detail::SyndromeRowsView rows) const noexcept {
        return binary(rows) ? state_->classification : nullptr;
    }
    // True for either borrow: every byte of these rows is 0 or 1.
    [[nodiscard]] bool binary(detail::SyndromeRowsView rows) const noexcept {
        return state_ && state_->rows.data == rows.data && state_->rows.stride == rows.stride &&
               state_->rows.shots == rows.shots && state_->rows.checks == rows.checks;
    }
private:
    Snapshot state_;
};

// `CheckBinary` false: the caller knows the row is binary (a bool row, or one
// checked while converting), so the walk only classifies it.
template <bool CheckBinary = true>
inline PreparedRow prepare_row(detail::SyndromeView input, int check_count) {
    if (input.size() != static_cast<size_t>(check_count)) {
        LDPC_REFUSE_SYNDROME("syndrome size does not match check_count");
    }
    return {input, walk_row<CheckBinary>(input.data(), input.size())};
}

// A prepared batch is always the caller's own block: a byte above 1 is
// refused, so no input is copied. `input_scanned` is false when a parent's
// prevalidation supplied the classification.
template <class Rows>
struct PreparedRows {
    Rows borrowed;
    size_t shots = 0;
    size_t checks = 0;
    bool input_scanned = true;

    [[nodiscard]] detail::SyndromeView row(size_t shot) const noexcept {
        return borrowed.row(shot);
    }
    [[nodiscard]] detail::SyndromeRowsView flat_view() const noexcept
        requires std::is_same_v<Rows, detail::SyndromeRowsView> {
        return borrowed;
    }
};

// RowAt supplies the actual row extent, so a nested short row cannot be hidden
// by a view whose width is only a caller-declared shape. The borrowed wrapper
// is consumed only after every actual row has passed this walk.
template <bool CheckBinary = true, class Rows, class RowAt>
PreparedRows<Rows> prepare_rows_impl(Rows borrowed, int check_count,
                                    ZeroSyndromeClassification& classification,
                                    RowAt row_at) {
    const size_t checks = static_cast<size_t>(check_count);
    if (borrowed.shots >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
        LDPC_THROW("batch size exceeds the supported integer range");
    }
    classification.reset(borrowed.shots);
    if (borrowed.checks != checks) {
        LDPC_REFUSE_SYNDROME("syndrome size does not match check_count");
    }
    (void)detail::checked_rows_extent(checks, borrowed.shots, checks);
    for (size_t shot = 0; shot < borrowed.shots; ++shot) {
        const auto input = row_at(shot);
        if (input.size() != checks) {
            LDPC_REFUSE_SYNDROME("syndrome size does not match check_count");
        }
        if (walk_row<CheckBinary>(input.data(), checks)) classification.mark_nonzero(shot);
    }
    return {borrowed, borrowed.shots, checks};
}

inline PreparedRows<detail::SyndromeRowsView> prepare_rows(
    detail::SyndromeRowsView input, int check_count,
    ZeroSyndromeClassification& classification,
    const ValidatedBatchMarker* prevalidated = nullptr) {
    // Keep the shared stride/extent/null checks at the view boundary.
    input = detail::make_syndrome_rows(input.data, input.stride,
                                       input.shots, input.checks);
    const auto row_at = [input](size_t shot) { return input.row(shot); };
    if (prevalidated != nullptr) {
        if (const auto* parent = prevalidated->classification(input)) {
            if (input.checks != static_cast<size_t>(check_count))
                LDPC_REFUSE_SYNDROME("syndrome size does not match check_count");
            classification = *parent;
            return {input, input.shots, input.checks, false};
        }
    }
    const bool binary_known = prevalidated != nullptr && prevalidated->binary(input);
    // A large call under an entry's walk team (team_validation.hpp) is walked
    // on that team: the same test, classification and message.
    if (const int team = walk_team();
        team > 1 && input.checks == static_cast<size_t>(check_count) && walks_on_team(input, team)) {
        (void)detail::checked_rows_extent(input.checks, input.shots, input.checks);
        walk_rows_on_team(input, &classification, !binary_known, team);
        return {input, input.shots, input.checks};
    }
    if (binary_known) {
        return prepare_rows_impl<false>(input, check_count, classification, row_at);
    }
    return prepare_rows_impl(input, check_count, classification, row_at);
}

inline PreparedRows<detail::NestedSyndromeRowsView> prepare_rows(
    const std::vector<std::vector<uint8_t>>& input, int check_count,
    ZeroSyndromeClassification& classification) {
    const auto borrowed = detail::make_nested_syndrome_rows(
        input, static_cast<size_t>(check_count));
    return prepare_rows_impl(borrowed, check_count, classification,
                             [&input](size_t shot) {
                                 return detail::SyndromeView(input[shot]);
                             });
}

}  // namespace ldpc::syndrome_detail

#endif  // LDPC_DECODERS_CORE_DETAIL_CANONICAL_SYNDROME_HPP
