// flat_rows.hpp
//
// The private row layout of a batch: borrowed views over one block of rows
// (SyndromeRowsView, MutableRowsView), the owned block behind them (OwnedRows),
// and the same views over a caller's nested vectors. Every CPU batch engine
// reads and writes these types.
//
// - They stay private. No public signature takes or returns one, although the
//   umbrella header reaches this file. The bindings enter a decoder's private
//   flat entry through FlatBatchAccess below.
// - `stride` is at least the row width. The bytes between rows are never read
//   or written.
// - Shapes are multiplied with overflow checks where a view is built, and an
//   overflowing shape is refused.
// - `data` may be null only where a view addresses nothing (no shots, or a
//   width of zero).
// - A caller's contiguous block is borrowed. A nested batch is flattened once,
//   and scattered back once, at the public entry. A bit-packed batch is
//   expanded once, and its packed form is passed on beside it.
// - Iterations, convergence flags and selected members stay in vectors of their
//   own, because their types and lifetimes differ.

#ifndef LDPC_DECODERS_CORE_DETAIL_FLAT_ROWS_HPP
#define LDPC_DECODERS_CORE_DETAIL_FLAT_ROWS_HPP

#include "../../../core/error.hpp"
#include "scope_exit.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ldpc {
namespace detail {

// One shot's bytes. This is the type every per-shot decoder entry point
// takes: a syndrome row of a borrowed contiguous block, of a padded caller
// block, of call-local flat storage and of a caller's `std::vector<uint8_t>` are
// all the same thing to the engine, and `std::vector<uint8_t>` converts to it
// implicitly.
using SyndromeView = std::span<const uint8_t>;
using MutableRowView = std::span<uint8_t>;

// The addressed extent of a row block, or 0 when nothing is addressed. Every
// product is checked before it is formed: an overflowing shape is refused,
// never wrapped into a short buffer and a wild pointer.
inline size_t checked_rows_extent(size_t stride,
                                  size_t shots,
                                  size_t width) {
    if (width > stride) {
        LDPC_THROW("flat row stride is smaller than the row width");
    }
    if (shots == 0 || width == 0) {
        return 0;
    }
    if (stride != 0 &&
        shots - 1 > std::numeric_limits<size_t>::max() / stride) {
        LDPC_THROW("flat row span overflows");
    }
    const size_t offset = (shots - 1) * stride;
    if (offset > std::numeric_limits<size_t>::max() - width) {
        LDPC_THROW("flat row span overflows");
    }
    return offset + width;
}

// Ordinary repair non-convergence is a per-row outcome for native
// compositions and for the language binding's batch entries, which pass
// `allow_unresolved` on every call and publish the rows as each shot's proof.
// The C++ nested batch entries keep the default throwing policy: they have no
// flag output. A composition may omit the status block when it independently
// proves the physical output, as the window owner does. No buffer is owned or
// retained.
struct BatchSatisfaction {
    uint8_t* output = nullptr;
    bool allow_unresolved = false;

    void record(size_t shot, bool satisfied) const noexcept {
        if (output) output[shot] = static_cast<uint8_t>(satisfied);
    }
};

// A read-only block of `shots` syndrome rows of `checks` bytes each, `stride`
// bytes apart. Borrowed: it owns nothing and must not outlive whatever does.
struct SyndromeRowsView {
    const uint8_t* data = nullptr;
    size_t stride = 0;
    size_t shots = 0;
    size_t checks = 0;

    // `data + shot * stride` is undefined when `data` is null, even when the
    // row it would form is empty, so the addressed-nothing case returns an
    // empty span and forms no pointer. A zero-width problem
    // and a zero-shot batch are both legal shapes with a null block.
    SyndromeView row(size_t shot) const noexcept {
        if (data == nullptr || checks == 0) {
            return SyndromeView();
        }
        return SyndromeView(data + shot * stride, checks);
    }
    bool empty() const noexcept { return shots == 0; }
};

// The mutable twin: `shots` output rows of `width` bytes, `stride` apart.
struct MutableRowsView {
    uint8_t* data = nullptr;
    size_t stride = 0;
    size_t shots = 0;
    size_t width = 0;

    // Null-guarded for the same reason as the read-only twin above.
    MutableRowView row(size_t shot) const noexcept {
        if (data == nullptr || width == 0) {
            return MutableRowView();
        }
        return MutableRowView(data + shot * stride, width);
    }
    SyndromeRowsView read() const noexcept {
        return SyndromeRowsView{data, stride, shots, width};
    }
    // True when the rows are back to back, which is the shape a bulk zero or
    // a cross-shot kernel can treat as one run.
    bool contiguous() const noexcept { return stride == width; }
    bool empty() const noexcept { return shots == 0; }
};

// Checked constructors. Used wherever a view is built from numbers that came
// from outside this file: a NumPy block's shape and strides, a packed
// batch's stride, a nested batch's row count.
inline SyndromeRowsView make_syndrome_rows(const uint8_t* data,
                                           size_t stride,
                                           size_t shots,
                                           size_t checks) {
    if (checked_rows_extent(stride, shots, checks) != 0 && data == nullptr) {
        LDPC_THROW("flat syndrome rows pointer is null");
    }
    return SyndromeRowsView{data, stride, shots, checks};
}

inline MutableRowsView make_mutable_rows(uint8_t* data,
                                         size_t stride,
                                         size_t shots,
                                         size_t width) {
    if (checked_rows_extent(stride, shots, width) != 0 && data == nullptr) {
        LDPC_THROW("flat output rows pointer is null");
    }
    return MutableRowsView{data, stride, shots, width};
}

// Grow-only flat row storage. One allocation backs every shot; a later reset
// of the same object that needs no more bytes reuses it and allocates nothing.
// Every library instance is call-local, so the block is released with the
// call that made it.
//
// `capacity` is the size of the allocation, which can exceed `shots * stride`
// after a smaller call.
struct OwnedRows {
    std::unique_ptr<uint8_t[]> data;
    size_t stride = 0;
    size_t shots = 0;
    size_t width = 0;
    size_t capacity = 0;

    // Size the block for this call. Returns the writable view. `zero_fill`
    // reproduces the nested `out.assign(shots, vector(width, 0))` the batch
    // entry points perform: a route that leaves a row untouched (a shot a
    // raising batch never reached) must still see zeros, so the fill is part
    // of the contract.
    MutableRowsView reset(size_t shots_in, size_t width_in, bool zero_fill) {
        const size_t bytes =
            checked_rows_extent(width_in, shots_in, width_in);
        if (bytes > capacity) {
            // Grow-only: a smaller call keeps the larger allocation.
            data = std::make_unique_for_overwrite<uint8_t[]>(bytes);
            capacity = bytes;
        }
        stride = width_in;
        shots = shots_in;
        width = width_in;
        if (zero_fill && bytes != 0) {
            std::memset(data.get(), 0, bytes);
        }
        return MutableRowsView{bytes == 0 ? nullptr : data.get(), stride,
                               shots, width};
    }

    SyndromeRowsView view() const noexcept {
        return SyndromeRowsView{
            capacity == 0 ? nullptr : data.get(), stride, shots, width};
    }
    size_t retained_bytes() const noexcept { return capacity; }
};

// The zero of a flat output block. It is part of the contract: a
// shot that a batch which raised part way never reached must read as
// zeros (ZeroRowsOnUnwind below keeps it for a flat entry).
inline void zero_rows(MutableRowsView out) noexcept {
    if (out.width == 0 || out.shots == 0 || out.data == nullptr) {
        return;
    }
    if (out.contiguous()) {
        std::memset(out.data, 0, out.shots * out.stride);
        return;
    }
    for (size_t shot = 0; shot < out.shots; ++shot) {
        std::memset(out.data + shot * out.stride, 0, out.width);
    }
}

// The overwrite poison. An engine that does not zero its output writes every
// byte of every row it is given, and a test build checks that with this fill.
// A no-op (no branch, no state) unless
// LDPC_ROW_OVERWRITE_POISON is defined, which no library build, no CMake
// target and no environment variable does: only
// tests/cpp/ensemble_flat_batch_io.cpp's band F defines it, for its own
// instantiations, and then any byte an engine failed to write reads 0xA5 and
// cannot match the per-shot reference (which publishes 0 or 1).
template <typename OutRows>
inline void poison_rows_for_overwrite_check(
    [[maybe_unused]] OutRows out) noexcept {
#ifdef LDPC_ROW_OVERWRITE_POISON
    for (size_t shot = 0; shot < out.shots; ++shot) {
        const MutableRowView row = out.row(shot);
        for (size_t index = 0; index < row.size(); ++index) {
            row[index] = 0xA5U;
        }
    }
#endif
}

// The flat entries' zero, armed where the engine starts. Every route writes
// every byte of every row on a normal return (gated by the poison above), so
// the block is zeroed only if the call unwinds: a shot a raising batch never
// reached still reads as zeros, and a normal call makes no pass over its
// output before the parallel decode.
class ZeroRowsOnUnwind {
public:
    explicit ZeroRowsOnUnwind(MutableRowsView out) noexcept
        : out_(out), unwinding_(std::uncaught_exceptions()) {
        poison_rows_for_overwrite_check(out_);
    }
    ZeroRowsOnUnwind(const ZeroRowsOnUnwind&) = delete;
    ZeroRowsOnUnwind& operator=(const ZeroRowsOnUnwind&) = delete;
    ~ZeroRowsOnUnwind() {
        if (std::uncaught_exceptions() > unwinding_) {
            zero_rows(out_);
        }
    }

private:
    MutableRowsView out_;
    int unwinding_;
};

// The nested pair, as row sources. `run_nested_batch` (flat_batch_boundary.hpp)
// serves a cross-shot engine, which wants one contiguous block; an engine that only ever
// addresses one row at a time does not need it, because a nested row is already
// contiguous. Handing these two to such an engine is the direct row
// path: no flatten, no flat output block, no scatter, and no
// second zero of rows the entry point has already allocated. They present the
// exact surface the flat views do (`shots`, `width`/`checks`, `row(shot)`,
// `empty()`), so one engine template serves both shapes and the flat path's
// generated code is unchanged.
struct NestedSyndromeRowsView {
    const std::vector<std::vector<uint8_t>>* rows = nullptr;
    size_t shots = 0;
    size_t checks = 0;

    SyndromeView row(size_t shot) const noexcept {
        if (rows == nullptr || checks == 0) {
            return SyndromeView();
        }
        return SyndromeView((*rows)[shot].data(), checks);
    }
    bool empty() const noexcept { return shots == 0; }
};

struct NestedMutableRowsView {
    std::vector<std::vector<uint8_t>>* rows = nullptr;
    size_t shots = 0;
    size_t width = 0;

    MutableRowView row(size_t shot) const noexcept {
        if (rows == nullptr || width == 0) {
            return MutableRowView();
        }
        return MutableRowView((*rows)[shot].data(), width);
    }
    bool empty() const noexcept { return shots == 0; }
};

// The two constructors, so a caller states the widths once and the views
// cannot disagree with the container they wrap.
inline NestedSyndromeRowsView make_nested_syndrome_rows(
    const std::vector<std::vector<uint8_t>>& rows, size_t checks) noexcept {
    return NestedSyndromeRowsView{&rows, rows.size(), checks};
}

inline NestedMutableRowsView make_nested_mutable_rows(
    std::vector<std::vector<uint8_t>>& rows, size_t width) noexcept {
    return NestedMutableRowsView{&rows, rows.size(), width};
}

// The nested output allocation, and the whole of what a caller observes when
// a batch raises part way: every row exists and reads as zeros before the
// engine is entered, so a row no worker reached is zeros and a row a worker
// completed is its result. This is the strong initialisation the direct row
// path keeps: the engines below it write every byte of every row they are
// given and zero nothing themselves.
inline NestedMutableRowsView allocate_nested_rows(
    std::vector<std::vector<uint8_t>>& rows, size_t shots, size_t width) {
    rows.assign(shots, std::vector<uint8_t>(width, 0U));
    return make_nested_mutable_rows(rows, width);
}

// The one boundary flatten. A nested batch becomes one flat block,
// here and nowhere else; the rows have already been validated by the caller,
// so this copies and does not check. Rows are written back to back, so the
// resulting view is contiguous and every cross-shot kernel can stream it.
inline SyndromeRowsView flatten_rows(
    const std::vector<std::vector<uint8_t>>& rows,
    size_t width,
    OwnedRows& storage) {
    const MutableRowsView flat = storage.reset(rows.size(), width, false);
    if (width != 0 && flat.data != nullptr) {
        for (size_t shot = 0; shot < rows.size(); ++shot) {
            std::memcpy(flat.data + shot * flat.stride, rows[shot].data(),
                        width);
        }
    }
    return flat.read();
}

// The one boundary scatter. The flat result becomes the caller's nested rows.
// The rows must already have been sized by the entry point, because their
// allocation is what a caller observes when a batch raises part way through.
inline void scatter_rows(SyndromeRowsView flat,
                         std::vector<std::vector<uint8_t>>& rows) {
    if (flat.checks == 0 || flat.data == nullptr) {
        return;
    }
    for (size_t shot = 0; shot < flat.shots; ++shot) {
        std::memcpy(rows[shot].data(), flat.data + shot * flat.stride,
                    flat.checks);
    }
}

// Internal plumbing for the language binding, and the only route to a
// decoder's private flat batch entry point. Decoder owners keep that entry
// private and befriend this type, which is what lets the binding
// hand the engine a borrowed NumPy block without any public batch signature
// gaining a flat overload.
struct FlatBatchAccess {
    // Private synchronous row hand-off: the parent owns canonical bytes and
    // the masked zero answer. Exact pointer/extent identity prevents reuse on
    // another row; copies and all exits clear/restore the borrow.
    template <class DecoderT, class Fn>
    static decltype(auto) with_prepared_row(DecoderT& decoder, SyndromeView row,
                                           bool nonzero, Fn&& fn) {
        const auto saved = decoder.prevalidated_row_.snapshot();
        decoder.prevalidated_row_.install(row, nonzero);
        auto restore = ScopeExit([&decoder, saved]() noexcept {
            decoder.prevalidated_row_.restore(saved);
        });
        return std::forward<Fn>(fn)();
    }
    // A bound public batch attempt starts before Python input conversion and
    // output allocation.  Maintained pipeline witnesses therefore need this
    // separate, private hook: `decode()` is necessarily too late when either
    // boundary operation raises.  Only decoder types that explicitly
    // befriend this adapter and implement the hook can instantiate it.
    template <typename DecoderT>
    static void begin_public_batch(DecoderT& decoder) noexcept {
        decoder.reset_batch_bp_failed_witness();
    }

    template <typename DecoderT, typename Classification, typename Fn>
    static decltype(auto) with_classified(DecoderT& decoder, SyndromeRowsView rows,
                                        const Classification& classification, Fn&& fn) {
        if constexpr (requires { decoder.prevalidated_batch_; }) {
            const auto saved = decoder.prevalidated_batch_.snapshot();
            decoder.prevalidated_batch_.install(rows, classification);
            ScopeExit restore([&decoder, saved]() noexcept {
                decoder.prevalidated_batch_.restore(saved);
            });
            return std::forward<Fn>(fn)();
        } else {
            return std::forward<Fn>(fn)();
        }
    }

    // The binding's twin of with_classified for a block it knows is binary
    // (`binary`: a bool block, or rows it checked while converting them): the
    // decoder's walk classifies without the high-bit test. An owner without a
    // batch marker, or `binary` false, runs its own walk unchanged.
    template <typename DecoderT, typename Fn>
    static decltype(auto) with_binary_rows(DecoderT& decoder, SyndromeRowsView rows,
                                         bool binary, Fn&& fn) {
        if constexpr (requires { decoder.prevalidated_batch_; }) {
            if (binary) {
                const auto saved = decoder.prevalidated_batch_.snapshot();
                decoder.prevalidated_batch_.install_binary(rows);
                ScopeExit restore([&decoder, saved]() noexcept {
                    decoder.prevalidated_batch_.restore(saved);
                });
                return std::forward<Fn>(fn)();
            }
        }
        return std::forward<Fn>(fn)();
    }

    template <typename DecoderT, typename... Args>
    static void decode(DecoderT& decoder, Args&&... args) {
        decoder.batch_decode_flat(std::forward<Args>(args)...);
    }

    // Compositions reuse the maintained pipeline's exact solve census.
    template <typename DecoderT, typename... Args>
    static void decode_counted(DecoderT& decoder, Args&&... args) {
        decoder.batch_decode_counted_flat(std::forward<Args>(args)...);
    }

    // Binding-only witnesses for the maintained BP flat route. Keeping the
    // fields private to BpDecoder avoids turning an execution diagnostic into
    // a new C++ decoder API while still letting benchmarks prove which
    // backend the most recent contiguous Python batch actually ran.
    template <typename DecoderT>
    static bool last_flat_batch_used_native(
        const DecoderT& decoder) noexcept {
        return decoder.last_flat_batch_used_native_;
    }

    template <typename DecoderT>
    static size_t last_flat_batch_native_vector_bytes(
        const DecoderT& decoder) noexcept {
        return decoder.last_flat_batch_native_vector_bytes_;
    }

    template <typename DecoderT>
    static size_t last_flat_batch_exceptional_reruns(
        const DecoderT& decoder) noexcept {
        return decoder.last_flat_batch_exceptional_reruns_;
    }
};

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_DETAIL_FLAT_ROWS_HPP
