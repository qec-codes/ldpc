// ensemble_flat_batch_io.cpp: the private flat batch interface (decoders/core/detail/flat_rows.hpp), where Python
// cannot see the C++ signatures, padded rows or allocations.
//
// Band A: checked products, `stride >= width`, null data only for an empty view, and storage that only grows.
// Band B: the nested batch calls of SerialScheduleEnsemble, EnsembleLsdDecoder and EnsembleOsdDecoder give the output,
// metadata and counters of the flat entry, at both precisions and in both output modes.
// Band C: a batch equals the shot-by-shot loop, and padded rows with garbage in the padding equal contiguous ones. No
// shots, and no shots after a failing batch.
// Band D: what a warmed decoder allocates in a call, by a counting `operator new`. A flat call allocates nothing, a
// nested one three blocks. Failed rows beyond the 256 MiB bound are repaired in parts with the same rows and counts.
// Band E: a batch whose engine raises early leaves the caller's rows zero, and a view without elements never forms a
// pointer.
// Band F: the nested entries of BpDecoder, BpOsdDecoder and BpLsdDecoder equal `decode()` shot by shot, with one block
// and the engine's own.

// Band F: the three engines fill their output with 0xA5 first. Defined before any decoder header, for this program
// only.
#define LDPC_ROW_OVERWRITE_POISON 1

#include "ldpc/decoders/core/decode_request.hpp"
#include "ldpc/decoders/core/detail/flat_batch_boundary.hpp"
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#include "ldpc/decoders/pipelines/bp_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_osd_decoder.hpp"
#include "ldpc/decoders/pipelines/ensemble_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/ensemble_osd_decoder.hpp"
#include "support/check.hpp"
#include "support/allocation_probe.hpp"
#include "support/csr_syndrome.hpp"
#include "support/parity_support.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using ldpc_test::expect, ldpc_test::fail, ldpc_test::finish;

namespace {

using ldpc::BpDecoder;
using ldpc::BpLsdDecoder;
using ldpc::BpOsdDecoder;
using ldpc::EnsembleLsdDecoder;
using ldpc::EnsembleOsdDecoder;
using ldpc::LsdOptions;
using ldpc::OsdOptions;
using ldpc::PCM;
using ldpc::SerialEnsembleAxis;
using ldpc::SerialEnsembleMember;
using ldpc::SerialEnsembleOptions;
using ldpc::SerialScheduleEnsemble;
using ldpc::detail::FlatBatchAccess;
using ldpc::detail::MutableRowsView;
using ldpc::detail::OwnedRows;
using ldpc::detail::SyndromeRowsView;


// ---------------------------------------------------------------------------
// The allocation counter
// ---------------------------------------------------------------------------

std::size_t allocation_count = 0;
std::size_t largest_allocation = 0;
bool allocation_counting = false;

std::size_t allocations_since(std::size_t mark) {
    return allocation_count - mark;
}

// ---------------------------------------------------------------------------
// The case
// ---------------------------------------------------------------------------

// 6 checks x 9 bits, three bits per check: small enough to enumerate and dense
// enough that BP fails often, so the repair stage really runs.
PCM make_pcm() {
    const std::vector<int> csr_ptr{0, 3, 6, 9, 12, 15, 18};
    const std::vector<int> csr_ind{
        0, 1, 2,
        3, 4, 5,
        6, 7, 8,
        0, 3, 6,
        1, 4, 7,
        2, 5, 8};
    return PCM(6, 9, csr_ptr, csr_ind);
}

std::vector<SerialEnsembleMember> members_of(const PCM& pcm, int count) {
    std::vector<SerialEnsembleMember> members;
    for (int member = 0; member < count; ++member) {
        SerialEnsembleMember entry;
        entry.axis = SerialEnsembleAxis::HorizontalChecks;
        entry.order.resize(static_cast<std::size_t>(pcm.check_count));
        for (int index = 0; index < pcm.check_count; ++index) {
            entry.order[static_cast<std::size_t>(index)] =
                (index + member) % pcm.check_count;
        }
        members.push_back(entry);
    }
    return members;
}

// Every syndrome is `H * e`, because the repair raises on one without a solution. Shot zero is the zero syndrome.
std::vector<std::vector<std::uint8_t>> make_batch(const PCM& pcm,
                                                  std::size_t shots) {
    std::vector<std::vector<std::uint8_t>> rows(
        shots, std::vector<std::uint8_t>(
                   static_cast<std::size_t>(pcm.check_count), 0U));
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    std::vector<std::uint8_t> error(
        static_cast<std::size_t>(pcm.bit_count), 0U);
    for (std::size_t shot = 1; shot < shots; ++shot) {
        for (int bit = 0; bit < pcm.bit_count; ++bit) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            error[static_cast<std::size_t>(bit)] =
                ((state >> 40) & 3U) == 0U ? 1U : 0U;
        }
        rows[shot] = ldpc_test::syndrome_of(pcm, error);
    }
    return rows;
}

PCM make_logical_pcm() {
    // Two observables over the nine bits.
    const std::vector<int> csr_ptr{0, 3, 6};
    const std::vector<int> csr_ind{0, 4, 8, 1, 5, 6};
    return PCM(2, 9, csr_ptr, csr_ind);
}

template <typename T>
SerialEnsembleOptions<T> options_of(int members) {
    SerialEnsembleOptions<T> options;
    options.bp.max_iterations = 3;
    options.correction_limit = 1;
    options.collect_statistics = true;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    (void)members;
    return options;
}

template <typename T>
std::vector<T> channel_of(const PCM& pcm) {
    return std::vector<T>(static_cast<std::size_t>(pcm.bit_count),
                          static_cast<T>(0.08));
}

// ---------------------------------------------------------------------------
// Band A: the ABI's own invariants
// ---------------------------------------------------------------------------

bool throws(void (*body)()) {
    try {
        body();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void check_abi_invariants() {
    // stride >= width.
    expect(throws([]() {
               (void)ldpc::detail::make_syndrome_rows(nullptr, 3, 4, 5);
           }),
           "a stride below the row width was accepted");
    // A checked product: shots * stride must be addressable.
    expect(throws([]() {
               (void)ldpc::detail::make_syndrome_rows(
                   nullptr, std::size_t{1} << 62, 64, 8);
           }),
           "an overflowing row span was accepted");
    // Null is legal only when nothing is addressed.
    expect(!throws([]() {
               (void)ldpc::detail::make_syndrome_rows(nullptr, 8, 0, 8);
           }),
           "a zero-shot view was refused a null pointer");
    expect(!throws([]() {
               (void)ldpc::detail::make_syndrome_rows(nullptr, 0, 4, 0);
           }),
           "a zero-width view was refused a null pointer");
    expect(throws([]() {
               (void)ldpc::detail::make_syndrome_rows(nullptr, 8, 4, 8);
           }),
           "a non-empty view was accepted with a null pointer");

    // Grow-only retention: a smaller call keeps the larger allocation and
    // reallocates nothing.
    OwnedRows rows;
    (void)rows.reset(64, 16, true);
    const std::size_t large = rows.retained_bytes();
    const std::uint8_t* const large_data = rows.view().data;
    (void)rows.reset(4, 16, true);
    expect(rows.retained_bytes() == large,
           "a smaller call shrank the retained row buffer");
    expect(rows.view().data == large_data,
           "a smaller call moved the retained row buffer");
    expect(rows.view().shots == 4 && rows.view().checks == 16,
           "the retained buffer reported the wrong shape for a smaller call");
    (void)rows.reset(64, 16, true);
    expect(rows.view().data == large_data,
           "growing back to the retained size reallocated");

    // The zero fill is a contract.
    MutableRowsView block = rows.reset(3, 5, false);
    for (std::size_t index = 0; index < 15; ++index) {
        block.data[index] = 0xAB;
    }
    ldpc::detail::zero_rows(block);
    bool all_zero = true;
    for (std::size_t index = 0; index < 15; ++index) {
        all_zero = all_zero && block.data[index] == 0U;
    }
    expect(all_zero, "zero_rows left a byte behind");
}

// ---------------------------------------------------------------------------
// Band B: the private view versus the shipped nested signatures
// ---------------------------------------------------------------------------

struct BatchAnswer {
    std::vector<std::uint8_t> rows;
    std::size_t width = 0;
    std::vector<int> iters;
    std::vector<std::uint8_t> converged;
    std::vector<int> selected;
    std::vector<std::uint8_t> used;
};

bool same(const BatchAnswer& left, const BatchAnswer& right,
          const std::string& label) {
    bool ok = true;
    if (left.width != right.width || left.rows != right.rows) {
        fail(label + ": output bytes differ");
        ok = false;
    }
    if (left.iters != right.iters) {
        fail(label + ": iteration counts differ");
        ok = false;
    }
    if (left.converged != right.converged) {
        fail(label + ": convergence flags differ");
        ok = false;
    }
    if (left.selected != right.selected) {
        fail(label + ": selected members differ");
        ok = false;
    }
    if (left.used != right.used) {
        fail(label + ": postprocessor flags differ");
        ok = false;
    }
    return ok;
}

// The nested and the flat entry of one decoder answer alike, with the flags that the ensemble and the two repair
// pipelines each publish (a pipeline adds `used_postprocessor`).
template <bool kPipeline, typename Make>
void check_nested_and_flat(const std::string& label, Make make, bool logical, std::size_t width) {
    const PCM pcm = make_pcm();
    const auto batch = make_batch(pcm, 24);
    // Calls `entry` with the outputs of `answer`: three flags, or four.
    const auto with_flags = [](BatchAnswer& answer, auto entry) {
        if constexpr (kPipeline) {
            entry(&answer.iters, &answer.converged, &answer.selected, &answer.used);
        } else {
            entry(&answer.iters, &answer.converged, &answer.selected);
        }
    };

    BatchAnswer nested;
    auto nested_decoder = make();
    std::vector<std::vector<std::uint8_t>> rows;
    if (logical) {
        with_flags(nested, [&](auto*... flags) {
            nested_decoder.batch_decode_logical(batch, rows, flags..., 1);
        });
    } else {
        with_flags(nested, [&](auto*... flags) {
            nested_decoder.batch_decode(batch, rows, flags..., 1);
        });
    }
    nested.width = width;
    for (const auto& row : rows) nested.rows.insert(nested.rows.end(), row.begin(), row.end());

    BatchAnswer flat;
    auto flat_decoder = make();
    OwnedRows input;
    const SyndromeRowsView view = ldpc::detail::flatten_rows(batch, static_cast<std::size_t>(pcm.check_count), input);
    OwnedRows output;
    const MutableRowsView out = output.reset(batch.size(), width, false);
    const ldpc::PackedSyndromeRows* packed = nullptr;
    with_flags(flat, [&](auto*... flags) {
        FlatBatchAccess::decode(flat_decoder, view, out, flags..., 1, logical, packed);
    });
    flat.width = width;
    flat.rows.assign(out.data, out.data + batch.size() * width);

    same(nested, flat, label);
    if constexpr (!kPipeline) {
        const auto x = nested_decoder.counters(), y = flat_decoder.counters();
        expect(x.bp_success_shots == y.bp_success_shots && x.all_members_failed_shots == y.all_members_failed_shots &&
                   x.zero_syndrome_fastpath_shots == y.zero_syndrome_fastpath_shots,
               label + ": counters differ between the nested and flat routes");
    }
}

template <typename T>
void check_bare(const std::string& label, bool logical) {
    const PCM pcm = make_pcm();
    const PCM logical_pcm = make_logical_pcm();
    check_nested_and_flat<false>(label, [&] {
        SerialScheduleEnsemble<T> decoder(pcm, channel_of<T>(pcm), members_of(pcm, 3), options_of<T>(3));
        if (logical) decoder.set_logical_observables(logical_pcm, false);
        return decoder;
    }, logical, static_cast<std::size_t>(logical ? logical_pcm.check_count : pcm.bit_count));
}

template <typename T>
void check_pipelines(const std::string& type) {
    const PCM pcm = make_pcm();
    const PCM logical_pcm = make_logical_pcm();
    const auto both = [&](const std::string& name, auto build) {
        for (const bool logical : {false, true}) {
            check_nested_and_flat<true>(name + type + (logical ? " logical" : " physical"), [&] {
                auto decoder = build();
                if (logical) decoder.set_logical_observables(logical_pcm, false);
                return decoder;
            }, logical, static_cast<std::size_t>(logical ? logical_pcm.check_count : pcm.bit_count));
        }
    };
    both("EnsembleLsdDecoder", [&] {
        return EnsembleLsdDecoder<T>(pcm, channel_of<T>(pcm), members_of(pcm, 3), options_of<T>(3), LsdOptions<T>{});
    });
    both("EnsembleOsdDecoder", [&] {
        return EnsembleOsdDecoder<T>(pcm, channel_of<T>(pcm), members_of(pcm, 3), options_of<T>(3), OsdOptions<T>{});
    });
}

// ---------------------------------------------------------------------------
// Band C: per-shot, padded input, zero shots
// ---------------------------------------------------------------------------

void check_per_shot_and_padding() {
    const PCM pcm = make_pcm();
    const auto batch = make_batch(pcm, 17);
    const std::size_t checks = static_cast<std::size_t>(pcm.check_count);
    const std::size_t bits = static_cast<std::size_t>(pcm.bit_count);

    auto make = [&]() {
        return SerialScheduleEnsemble<double>(
            pcm, channel_of<double>(pcm), members_of(pcm, 3),
            options_of<double>(3));
    };

    // Native batch, through the flat entry.
    std::vector<std::uint8_t> native;
    {
        auto decoder = make();
        OwnedRows input;
        const SyndromeRowsView view =
            ldpc::detail::flatten_rows(batch, checks, input);
        OwnedRows output;
        const MutableRowsView out = output.reset(batch.size(), bits, false);
        FlatBatchAccess::decode(
            decoder, view, out, static_cast<std::vector<int>*>(nullptr),
            static_cast<std::vector<std::uint8_t>*>(nullptr),
            static_cast<std::vector<int>*>(nullptr), 1, false,
            static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
        native.assign(out.data, out.data + batch.size() * bits);
    }

    // Shot by shot, through the shipped single-shot entry point.
    std::vector<std::uint8_t> per_shot;
    {
        auto decoder = make();
        for (const auto& row : batch) {
            const auto& answer = decoder.decode(row);
            per_shot.insert(per_shot.end(), answer.begin(), answer.end());
        }
    }
    expect(native == per_shot,
           "the native batch disagrees with the per-shot loop");

    // A padded block: rows spaced `checks + 5` bytes apart, with a poison
    // byte in every padding slot. Nothing may read it, so the answer must not
    // move.
    std::vector<std::uint8_t> padded;
    {
        const std::size_t stride = checks + 5;
        std::vector<std::uint8_t> block(batch.size() * stride, 0xEE);
        for (std::size_t shot = 0; shot < batch.size(); ++shot) {
            for (std::size_t check = 0; check < checks; ++check) {
                block[shot * stride + check] = batch[shot][check];
            }
        }
        auto decoder = make();
        const SyndromeRowsView view = ldpc::detail::make_syndrome_rows(
            block.data(), stride, batch.size(), checks);
        OwnedRows output;
        const MutableRowsView out = output.reset(batch.size(), bits, false);
        FlatBatchAccess::decode(
            decoder, view, out, static_cast<std::vector<int>*>(nullptr),
            static_cast<std::vector<std::uint8_t>*>(nullptr),
            static_cast<std::vector<int>*>(nullptr), 1, false,
            static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
        padded.assign(out.data, out.data + batch.size() * bits);
    }
    expect(native == padded,
           "a padded row block changed the answer");

    // Zero shots, and a zero-shot call after a fail-heavy one: the flat entry
    // must clear the metadata and leave nothing behind.
    {
        auto decoder = make();
        OwnedRows input;
        const SyndromeRowsView busy =
            ldpc::detail::flatten_rows(batch, checks, input);
        OwnedRows output;
        MutableRowsView out = output.reset(batch.size(), bits, false);
        std::vector<int> iters;
        FlatBatchAccess::decode(
            decoder, busy, out, &iters,
            static_cast<std::vector<std::uint8_t>*>(nullptr),
            static_cast<std::vector<int>*>(nullptr), 1, false,
            static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
        expect(iters.size() == batch.size(), "the busy call sized nothing");

        OwnedRows empty_input;
        const SyndromeRowsView empty = ldpc::detail::flatten_rows(
            std::vector<std::vector<std::uint8_t>>{}, checks, empty_input);
        OwnedRows empty_output;
        out = empty_output.reset(0, bits, false);
        FlatBatchAccess::decode(
            decoder, empty, out, &iters,
            static_cast<std::vector<std::uint8_t>*>(nullptr),
            static_cast<std::vector<int>*>(nullptr), 1, false,
            static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
        expect(iters.empty(),
               "a zero-shot call kept the previous call's metadata");
    }
}

// ---------------------------------------------------------------------------
// Band C (continued): the shipped errors, in the shipped order
// ---------------------------------------------------------------------------

void check_error_order() {
    const PCM pcm = make_pcm();
    static const PCM shared = make_pcm();

    // The nested outer-alias rejection happens before any resize, so the
    // aliased container is untouched.
    {
        SerialScheduleEnsemble<double> decoder(
            pcm, channel_of<double>(pcm), members_of(pcm, 2),
            options_of<double>(2));
        auto rows = make_batch(pcm, 4);
        const auto before = rows;
        bool raised = false;
        try {
            decoder.batch_decode(rows, rows);
        } catch (const std::exception&) {
            raised = true;
        }
        expect(raised, "an aliased nested batch was accepted");
        expect(rows == before,
               "the aliased nested batch was resized before it was refused");
    }

    // A wrong row width is refused with the shipped message, on the nested
    // route and on the flat one alike.
    {
        SerialScheduleEnsemble<double> decoder(
            pcm, channel_of<double>(pcm), members_of(pcm, 2),
            options_of<double>(2));
        auto rows = make_batch(pcm, 4);
        rows[2].pop_back();
        std::vector<std::vector<std::uint8_t>> out;
        std::string nested_message;
        try {
            decoder.batch_decode(rows, out);
        } catch (const std::exception& error) {
            nested_message = error.what();
        }
        expect(nested_message == "syndrome size does not match check_count",
               "the nested width error changed: '" + nested_message + "'");

        std::vector<std::uint8_t> block(
            4 * (static_cast<std::size_t>(pcm.check_count) + 1), 0U);
        OwnedRows output;
        const MutableRowsView out_view = output.reset(
            4, static_cast<std::size_t>(pcm.bit_count), false);
        const SyndromeRowsView wrong = ldpc::detail::make_syndrome_rows(
            block.data(), static_cast<std::size_t>(pcm.check_count) + 1, 4,
            static_cast<std::size_t>(pcm.check_count) + 1);
        std::string flat_message;
        try {
            FlatBatchAccess::decode(
                decoder, wrong, out_view,
                static_cast<std::vector<int>*>(nullptr),
                static_cast<std::vector<std::uint8_t>*>(nullptr),
                static_cast<std::vector<int>*>(nullptr), 1, false,
                static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
        } catch (const std::exception& error) {
            flat_message = error.what();
        }
        expect(flat_message == nested_message,
               "the flat width error differs from the nested one: '" +
                   flat_message + "'");
    }

    // A non-binary entry is refused with the shipped message on both routes,
    // and the batch-size check still comes first.
    {
        SerialScheduleEnsemble<double> decoder(
            pcm, channel_of<double>(pcm), members_of(pcm, 2),
            options_of<double>(2));
        auto rows = make_batch(pcm, 4);
        rows[1][0] = 2U;
        std::vector<std::vector<std::uint8_t>> out;
        std::string nested_message;
        try {
            decoder.batch_decode(rows, out);
        } catch (const std::exception& error) {
            nested_message = error.what();
        }
        expect(nested_message == "syndrome entries must be binary",
               "the nested binary error changed: '" + nested_message + "'");

        OwnedRows input;
        const SyndromeRowsView view = ldpc::detail::flatten_rows(
            rows, static_cast<std::size_t>(pcm.check_count), input);
        OwnedRows output;
        const MutableRowsView out_view = output.reset(
            rows.size(), static_cast<std::size_t>(pcm.bit_count), false);
        std::string flat_message;
        try {
            FlatBatchAccess::decode(
                decoder, view, out_view,
                static_cast<std::vector<int>*>(nullptr),
                static_cast<std::vector<std::uint8_t>*>(nullptr),
                static_cast<std::vector<int>*>(nullptr), 1, false,
                static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
        } catch (const std::exception& error) {
            flat_message = error.what();
        }
        expect(flat_message == nested_message,
               "the flat binary error differs from the nested one: '" +
                   flat_message + "'");
    }

    // The logical route still refuses a decoder without observables, before
    // it touches any output.
    {
        SerialScheduleEnsemble<double> decoder(
            pcm, channel_of<double>(pcm), members_of(pcm, 2),
            options_of<double>(2));
        const auto rows = make_batch(pcm, 4);
        std::vector<std::vector<std::uint8_t>> out;
        std::string message;
        try {
            decoder.batch_decode_logical(rows, out);
        } catch (const std::exception& error) {
            message = error.what();
        }
        expect(message == "logical observables not set",
               "the logical rejection changed: '" + message + "'");
        expect(out.empty(),
               "the refused logical call allocated its output rows");
    }
    (void)shared;
}

// ---------------------------------------------------------------------------
// Band D: allocations of a call
// ---------------------------------------------------------------------------

void check_allocation() {
    const PCM pcm = make_pcm();
    const auto batch = make_batch(pcm, 24);
    const auto small_batch = make_batch(pcm, 4);
    const std::size_t checks = static_cast<std::size_t>(pcm.check_count);
    const std::size_t bits = static_cast<std::size_t>(pcm.bit_count);

    SerialEnsembleOptions<double> options = options_of<double>(3);
    // The decline reason is a std::string assignment, which allocates; it is
    // a counter and not a boundary, so it is switched off here to leave the
    // boundary as the only thing this band can see.
    options.collect_statistics = false;
    SerialScheduleEnsemble<double> decoder(
        pcm, channel_of<double>(pcm), members_of(pcm, 3), options);

    OwnedRows input;
    OwnedRows output;
    const SyndromeRowsView view =
        ldpc::detail::flatten_rows(batch, checks, input);
    MutableRowsView out = output.reset(batch.size(), bits, false);
    auto flat_call = [&]() {
        FlatBatchAccess::decode(
            decoder, view, out, static_cast<std::vector<int>*>(nullptr),
            static_cast<std::vector<std::uint8_t>*>(nullptr),
            static_cast<std::vector<int>*>(nullptr), 1, false,
            static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
    };
    // Warm: the first calls size whatever a call sizes once.
    flat_call();
    flat_call();
    allocation_counting = true;
    std::size_t mark = allocation_count;
    flat_call();
    const std::size_t flat_per_call = allocations_since(mark);
    allocation_counting = false;
    expect(flat_per_call == 0,
           "a warmed flat batch allocated " +
               std::to_string(flat_per_call) + " times");

    std::vector<std::vector<std::uint8_t>> nested_out;
    auto nested_call = [&](const std::vector<std::vector<std::uint8_t>>& in) {
        decoder.batch_decode(in, nested_out);
    };
    nested_call(batch);
    nested_call(batch);
    allocation_counting = true;
    mark = allocation_count;
    nested_call(batch);
    const std::size_t nested_per_call = allocations_since(mark);
    allocation_counting = false;
    // Three: the row prototype of `out.assign(shots, ...)` and the two flat blocks, all freed with the call.
    expect(nested_per_call <= 3,
           "a warmed nested batch allocated " +
               std::to_string(nested_per_call) +
               " times; the nested boundary must allocate at most its three "
               "call-local blocks");

    nested_call(small_batch);
    allocation_counting = true;
    mark = allocation_count;
    nested_call(small_batch);
    const std::size_t small_per_call = allocations_since(mark);
    allocation_counting = false;
    // A smaller call after a larger one allocates the same three: the blocks
    // are call-local, so there is nothing to reuse and nothing to churn.
    expect(small_per_call <= 3,
           "a smaller nested batch allocated " +
               std::to_string(small_per_call) + " times");

    nested_call(batch);
    allocation_counting = true;
    mark = allocation_count;
    nested_call(batch);
    const std::size_t regrow_per_call = allocations_since(mark);
    allocation_counting = false;
    expect(regrow_per_call <= 3,
           "returning to the larger size allocated " +
               std::to_string(regrow_per_call) + " times");

    std::printf(
        "flat batch allocations per warmed call=%zu, nested=%zu "
        "(small=%zu, regrown=%zu)\n",
        flat_per_call, nested_per_call, small_per_call, regrow_per_call);
}

// A logical ensemble+LSD call whose failed rows come to about two and a half times the bound, on each route that
// stores them. Independent checks of two bits with one prior are ties that BP never resolves, and each is a cluster of
// one check, so every shot fails and the repair is cheap. The largest allocation stays within twice the bound and a
// chunk (one and a half where whole chunks reach it exactly, `aligned`), and rows and counts equal those of smaller
// calls.
template <typename T, typename Configure, typename Route>
void check_staging_bound(const char* label, std::size_t checks, std::size_t shots,
                         Configure configure, Route ran_route, bool aligned = false) {
    const std::size_t bits = 2 * checks;
    constexpr std::size_t part = 320;
    std::vector<int> csr_ptr(checks + 1), csr_ind(bits);
    for (std::size_t check = 0; check <= checks; ++check) csr_ptr[check] = static_cast<int>(2 * check);
    for (std::size_t bit = 0; bit < bits; ++bit) csr_ind[bit] = static_cast<int>(bit);
    const PCM pcm(static_cast<int>(checks), static_cast<int>(bits), csr_ptr, csr_ind);
    const PCM logical(1, static_cast<int>(bits), {0, 3}, {0, 2, 5});
    SerialEnsembleOptions<T> options = options_of<T>(2);
    options.bp.max_iterations = 1;
    configure(options);
    const auto make = [&]() {
        EnsembleLsdDecoder<T> decoder(pcm, channel_of<T>(pcm),
                                      members_of(pcm, 2), options,
                                      LsdOptions<T>{});
        decoder.set_logical_observables(logical, false);
        return decoder;
    };
    std::vector<std::uint8_t> rows(shots * checks, 0U);
    for (std::size_t shot = 0; shot < shots; ++shot)
        for (std::size_t defect = 0; defect < 3; ++defect)
            rows[shot * checks + (shot * 7919 + defect * 104729) % checks] = 1U;
    const auto decode = [&](EnsembleLsdDecoder<T>& decoder,
                            std::size_t first, std::size_t count,
                            std::uint8_t* out) {
        FlatBatchAccess::decode(
            decoder,
            SyndromeRowsView{rows.data() + first * checks, checks, count, checks},
            MutableRowsView{out, 1, count, 1},
            static_cast<std::vector<int>*>(nullptr),
            static_cast<std::vector<std::uint8_t>*>(nullptr),
            static_cast<std::vector<int>*>(nullptr),
            static_cast<std::vector<std::uint8_t>*>(nullptr), 1, true,
            static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
    };
    std::vector<std::uint8_t> expected(shots), actual(shots);
    std::uint64_t expected_solves = 0;
    {
        auto reference = make();
        for (std::size_t first = 0; first < shots; first += part) {
            decode(reference, first, std::min(part, shots - first), expected.data() + first);
            expected_solves += reference.lsd_invocations();
        }
    }
    // A fresh owner, so the staging grows inside the counted call.
    auto decoder = make();
    largest_allocation = 0;
    allocation_counting = true;
    decode(decoder, 0, shots, actual.data());
    allocation_counting = false;
    const auto& counters = decoder.ensemble_counters();
    std::size_t chunk = 32;  // the scalar route's stage-one chunk at one worker
    for (const auto executed : counters.executed_chunk_shots)
        chunk = std::max(chunk, static_cast<std::size_t>(executed));
    const std::size_t row_bytes = bits * sizeof(T);
    const std::size_t ceiling = ldpc::ensemble_simd::kForcedChunkByteCeiling;
    const std::size_t chunks_to_flush = ceiling / (chunk * row_bytes);
    const std::size_t bound = aligned ? ceiling + ceiling / 2 + chunk * row_bytes
                                      : 2 * (ceiling + chunk * row_bytes);
    expect(!aligned || (ceiling % (chunk * row_bytes) == 0 &&
                        (chunks_to_flush & (chunks_to_flush - 1)) == 0),
           std::string(label) + ": whole chunks do not reach the bound at a capacity doubling");
    expect(ran_route(counters), std::string(label) + ": the staging call did not run its route");
    expect(shots * row_bytes > bound,
           std::string(label) + ": the staged rows do not outgrow the bound; the check is vacuous");
    expect(expected_solves == shots && decoder.lsd_invocations() == shots,
           std::string(label) + ": the staging-bound call did not repair every shot exactly once");
    expect(actual == expected,
           std::string(label) + ": repairing the staged failures as they fill changed a row");
    expect(largest_allocation <= bound,
           std::string(label) + ": a call whose failures outgrow the staging bound allocated " +
               std::to_string(largest_allocation) + " bytes at once (bound " +
               std::to_string(bound) + ")");
    std::printf(
        "staging bound (%s): %zu failed shots of %zu-byte rows, chunk %zu, "
        "largest single allocation=%zu (bound %zu), vector width %d\n",
        label, shots, row_bytes, chunk, largest_allocation, bound,
        counters.selected_vector_width);
}

// A call that repairs in several stages reports its widest one: at four
// workers this call repairs 512, 512 and then 2 failed rows of 512 KiB.
void check_staging_stage_witness() {
    const std::size_t checks = std::size_t{1} << 15;
    const std::size_t shots = 1026;
    std::vector<int> csr_ptr(checks + 1), csr_ind(2 * checks);
    for (std::size_t check = 0; check <= checks; ++check) csr_ptr[check] = static_cast<int>(2 * check);
    for (std::size_t bit = 0; bit < 2 * checks; ++bit) csr_ind[bit] = static_cast<int>(bit);
    const PCM pcm(static_cast<int>(checks), static_cast<int>(2 * checks), csr_ptr, csr_ind);
    SerialEnsembleOptions<double> options = options_of<double>(2);
    options.bp.max_iterations = 1;
    // The budget prices clones only; these solves stay small.
    LsdOptions<double> lsd;
    lsd.repair_pool_budget_bytes = std::size_t{1} << 40;
    EnsembleLsdDecoder<double> decoder(pcm, channel_of<double>(pcm), members_of(pcm, 2),
                                       options, lsd);
    std::vector<std::uint8_t> rows(shots * checks, 0U);
    for (std::size_t shot = 0; shot < shots; ++shot)
        rows[shot * checks + (shot * 7919) % checks] = 1U;
    std::vector<std::uint8_t> out(shots * 2 * checks);
    const auto decode = [&](std::size_t count) {
        FlatBatchAccess::decode(
            decoder, SyndromeRowsView{rows.data(), checks, count, checks},
            MutableRowsView{out.data(), 2 * checks, count, 2 * checks},
            static_cast<std::vector<int>*>(nullptr),
            static_cast<std::vector<std::uint8_t>*>(nullptr),
            static_cast<std::vector<int>*>(nullptr),
            static_cast<std::vector<std::uint8_t>*>(nullptr), 4, false,
            static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
    };
    decode(64);
    const int one_stage = decoder.postprocess_active_workers();
    decode(shots);
    expect(decoder.lsd_invocations() == shots && one_stage > 0 &&
               decoder.postprocess_active_workers() == one_stage,
           "staging stages: the call reported " +
               std::to_string(decoder.postprocess_active_workers()) +
               " active repair workers, its widest stage " + std::to_string(one_stage));
}

void check_staging_bounds() {
    check_staging_stage_witness();
    check_staging_bound<double>(
        "scalar", std::size_t{1} << 15, 1280, [](auto&) {},
        // The per-shot route: no vector object ran, or the members' own edge
        // body did where its licence admits these two-bit checks (two f64
        // lanes on NEON do; four on AVX2 do not).
        [](const ldpc::SerialEnsembleCounters& c) {
            return c.selected_backend == ldpc::SerialEnsembleBackend::Scalar ||
                   (ldpc::bp_simd::horizontal_edge_vector_width_for<double>() <= 2 &&
                    c.selected_backend == ldpc::SerialEnsembleBackend::Neon &&
                    c.selected_vector_width ==
                        ldpc::bp_simd::horizontal_edge_vector_width_for<double>());
        }, true);
    // The forced routes need a build and CPU that carry them.
    const auto forced = [](auto& o) {
        o.simd_mode = ldpc::SerialEnsembleSimdMode::Force;
        o.chunk_byte_budget = ldpc::SerialEnsembleChunkByteBudget::Default;
    };
    const auto int8 = [&forced](auto& o) {
        forced(o);
        o.message_precision = ldpc::SerialEnsembleMessagePrecision::Int8;
    };
    // The int8 route runs one lane per register byte, four times the float
    // route's width on the same ISA: 16 on NEON, 32 or more on x86-64.
    const auto int8_lanes = [](ldpc::SerialEnsembleBackend backend) {
        return backend == ldpc::SerialEnsembleBackend::Neon ? 16 : 32;
    };
    const auto available = [](const char* label, auto configure) {
        const PCM small = make_pcm();
        SerialEnsembleOptions<float> probe = options_of<float>(2);
        configure(probe);
        try {
            EnsembleLsdDecoder<float> route(small, channel_of<float>(small),
                                            members_of(small, 2), probe,
                                            LsdOptions<float>{});
        } catch (const std::exception& error) {
            expect(ldpc_test::is_unavailable_isa_refusal(error.what()),
                   std::string("staging bound (") + label + "): " + error.what());
            std::printf("staging bound (%s): skipped, unavailable here\n", label);
            return false;
        }
        return true;
    };
    if (available("cross-shot", forced))
        check_staging_bound<float>(
            "cross-shot", std::size_t{1} << 16, 1280, forced,
            [&int8_lanes](const ldpc::SerialEnsembleCounters& c) {
                return c.selected_backend != ldpc::SerialEnsembleBackend::Scalar &&
                       c.selected_vector_width < int8_lanes(c.selected_backend);
            });
    if (available("packed rows", forced)) {
        // The cross-shot route reads the caller's packed rows, here a byte a shot, and takes no stride below a row.
        const PCM pcm = make_pcm();
        const auto batch = make_batch(pcm, 24);
        std::vector<std::uint8_t> bits(batch.size(), 0U);
        for (std::size_t shot = 0; shot < batch.size(); ++shot)
            for (std::size_t check = 0; check < batch[shot].size(); ++check)
                bits[shot] = static_cast<std::uint8_t>(bits[shot] | (batch[shot][check] << check));
        SerialEnsembleOptions<float> options = options_of<float>(2);
        forced(options);
        SerialScheduleEnsemble<float> decoder(pcm, channel_of<float>(pcm), members_of(pcm, 2), options);
        std::vector<std::vector<std::uint8_t>> plain, rows;
        decoder.batch_decode(batch, plain, nullptr, nullptr, nullptr, 1);
        for (const std::size_t stride : {std::size_t{0}, std::size_t{1}, SIZE_MAX}) {
            const ldpc::PackedSyndromeRows packed{bits.data(), stride};
            const std::string message = ldpc_test::refusal(
                [&] { decoder.batch_decode(batch, rows, nullptr, nullptr, nullptr, 1, &packed); });
            expect(stride == 1U ? message.empty() && rows == plain
                                : message == "packed syndrome stride is below ceil(check_count / 8) or too large for the batch",
                   "packed rows at a stride of " + std::to_string(stride) + ": " + message);
        }
    }
    // The int8 chunk holds 255 shots at this budget, so its rows outgrow
    // twice (bound plus a chunk) only past 1,534 shots.
    if (available("int8", int8))
        check_staging_bound<float>(
            "int8", std::size_t{1} << 16, 1600, int8,
            [&int8_lanes](const ldpc::SerialEnsembleCounters& c) {
                return c.selected_backend != ldpc::SerialEnsembleBackend::Scalar &&
                       c.selected_vector_width >= int8_lanes(c.selected_backend);
            });
}

// ---------------------------------------------------------------------------
// Band E: the boundary's zero contract, and the zero-width view
// ---------------------------------------------------------------------------

// The band-A `throws()` above takes a plain function pointer, which the
// capturing probes below cannot be. Same contract, one template parameter.
template <typename Body>
bool raises(Body&& body) {
    try {
        body();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// Band F: the reference decodes the same rows through the single-shot entry. A nested batch may allocate the row
// prototype and `engine_blocks`: the two repair pipelines have a vector of exceptions and one of flags for the
// workers, the plain BP decoder none.
template <typename Batch, typename Shot>
void check_direct_row_path(const std::string& label,
                           std::size_t width,
                           std::size_t engine_blocks,
                           const std::vector<std::vector<std::uint8_t>>& batch,
                           Batch&& nested_call,
                           Shot&& shot_call) {
    std::vector<std::vector<std::uint8_t>> nested_out;
    nested_call(batch, nested_out);

    bool equal = nested_out.size() == batch.size();
    bool written = true;
    for (std::size_t shot = 0; equal && shot < batch.size(); ++shot) {
        const std::vector<std::uint8_t>& expected = shot_call(batch[shot]);
        equal = equal && nested_out[shot].size() == width &&
                expected.size() == width;
        for (std::size_t bit = 0; equal && bit < width; ++bit) {
            equal = equal && nested_out[shot][bit] == expected[bit];
            written = written && expected[bit] <= 1U;
        }
    }
    expect(equal,
           label + ": the direct row path and the per-shot route differ");
    // The pipelines' single-shot entries zero their row only on unwind; under
    // this TU's overwrite poison a byte no writer covered reads 0xA5.
    expect(written,
           label + ": the per-shot route published an unwritten byte");

    // Warm both shapes, then price one call of each.
    for (const std::vector<std::uint8_t>& row : batch) {
        (void)shot_call(row);
    }
    allocation_counting = true;
    std::size_t mark = allocation_count;
    for (const std::vector<std::uint8_t>& row : batch) {
        (void)shot_call(row);
    }
    const std::size_t per_shot_per_call = allocations_since(mark);
    allocation_counting = false;

    nested_call(batch, nested_out);
    allocation_counting = true;
    mark = allocation_count;
    nested_call(batch, nested_out);
    const std::size_t nested_per_call = allocations_since(mark);
    allocation_counting = false;

    expect(nested_per_call <= per_shot_per_call + 1 + engine_blocks,
           label + ": a warmed nested batch allocated " +
               std::to_string(nested_per_call) +
               " blocks against the per-shot route's " +
               std::to_string(per_shot_per_call) +
               "; the direct row path may cost at most the prototype row plus "
               "the engine's " + std::to_string(engine_blocks) +
               " per-call blocks");
    std::printf("%s: per-shot=%zu nested=%zu allocations per warmed call\n",
                label.c_str(), per_shot_per_call, nested_per_call);
}

void check_direct_row_paths() {
    const PCM pcm = make_pcm();
    const auto batch = make_batch(pcm, 24);
    const std::size_t bits = static_cast<std::size_t>(pcm.bit_count);

    BpDecoder<double> bp(pcm, channel_of<double>(pcm), 6);
    check_direct_row_path(
        "BpDecoder<double>", bits, 0, batch,
        [&](const std::vector<std::vector<std::uint8_t>>& in,
            std::vector<std::vector<std::uint8_t>>& out) {
            bp.batch_decode(in, out, nullptr, 1);
        },
        [&](const std::vector<std::uint8_t>& row)
            -> const std::vector<std::uint8_t>& { return bp.decode(row); });

    ldpc::BpOptions<double> bp_options;
    bp_options.max_iterations = 6;
    BpOsdDecoder<double> bp_osd(pcm, channel_of<double>(pcm), bp_options);
    check_direct_row_path(
        "BpOsdDecoder<double>", bits, 2, batch,
        [&](const std::vector<std::vector<std::uint8_t>>& in,
            std::vector<std::vector<std::uint8_t>>& out) {
            bp_osd.batch_decode(in, out, nullptr, 1);
        },
        [&](const std::vector<std::uint8_t>& row)
            -> const std::vector<std::uint8_t>& {
            return bp_osd.decode(row);
        });

    BpLsdDecoder<double> bp_lsd(pcm, channel_of<double>(pcm), bp_options);
    check_direct_row_path(
        "BpLsdDecoder<double>", bits, 2, batch,
        [&](const std::vector<std::vector<std::uint8_t>>& in,
            std::vector<std::vector<std::uint8_t>>& out) {
            bp_lsd.batch_decode(in, out, nullptr, 1);
        },
        [&](const std::vector<std::uint8_t>& row)
            -> const std::vector<std::uint8_t>& {
            return bp_lsd.decode(row);
        });
}

// An engine that raises must leave the caller's rows as zeros, whatever an
// earlier call wrote.
void check_raising_batch_publishes_zeros() {
    OwnedRows input_storage;
    OwnedRows output_storage;
    const std::size_t checks = 4;
    const std::size_t width = 6;
    const std::vector<std::vector<std::uint8_t>> batch(
        3, std::vector<std::uint8_t>(checks, 1U));
    std::vector<std::vector<std::uint8_t>> out;

    // A good call first, so the retained block is full of a non-zero answer.
    ldpc::detail::run_nested_batch(
        batch, out, checks, width, input_storage, output_storage,
        [](SyndromeRowsView, MutableRowsView flat_out) {
            for (std::size_t shot = 0; shot < flat_out.shots; ++shot) {
                const auto row = flat_out.row(shot);
                for (std::size_t byte = 0; byte < row.size(); ++byte) {
                    row[byte] = 0xEEU;
                }
            }
        });
    bool wrote = true;
    for (const auto& row : out) {
        for (const std::uint8_t byte : row) {
            wrote = wrote && byte == 0xEEU;
        }
    }
    expect(wrote, "the boundary did not publish the engine's own bytes");

    // Next, an engine that raises before it writes, and before it would have
    // zeroed: every caller row must still read as zeros.
    bool raised = false;
    try {
        ldpc::detail::run_nested_batch(
            batch, out, checks, width, input_storage, output_storage,
            [](SyndromeRowsView, MutableRowsView) {
                throw std::runtime_error("refused before the zero");
            });
    } catch (const std::exception&) {
        raised = true;
    }
    expect(raised, "the raising engine's exception did not reach the caller");
    expect(out.size() == batch.size(),
           "a raising batch resized the caller's rows away");
    std::size_t nonzero = 0;
    for (const auto& row : out) {
        expect(row.size() == width,
               "a raising batch published a row of the wrong width");
        for (const std::uint8_t byte : row) {
            nonzero += byte != 0U ? 1U : 0U;
        }
    }
    expect(nonzero == 0,
           "a raising batch published " + std::to_string(nonzero) +
               " byte(s) the engine never wrote");

    // The retained buffer is still grow-only and still usable afterwards.
    ldpc::detail::run_nested_batch(
        batch, out, checks, width, input_storage, output_storage,
        [](SyndromeRowsView, MutableRowsView flat_out) {
            for (std::size_t shot = 0; shot < flat_out.shots; ++shot) {
                const auto row = flat_out.row(shot);
                for (std::size_t byte = 0; byte < row.size(); ++byte) {
                    row[byte] = 0x5AU;
                }
            }
        });
    bool reused = true;
    for (const auto& row : out) {
        for (const std::uint8_t byte : row) {
            reused = reused && byte == 0x5AU;
        }
    }
    expect(reused, "the boundary stopped working after a raising call");

    // A flat entry arms ZeroRowsOnUnwind where its engine starts: a call that
    // raises reads as zeros, and one that returns is never zeroed (in this TU
    // the guard's poison is all a normal exit leaves behind).
    std::vector<std::uint8_t> block(3 * width, 0xEEU);
    const MutableRowsView view =
        ldpc::detail::make_mutable_rows(block.data(), width, 3, width);
    { const ldpc::detail::ZeroRowsOnUnwind guard(view); }
    expect(std::count(block.begin(), block.end(), std::uint8_t{0}) == 0,
           "a flat entry that returned normally zeroed its output");
    expect(raises([&]() {
               const ldpc::detail::ZeroRowsOnUnwind guard(view);
               throw std::runtime_error("raised after the engine started");
           }),
           "the raising flat entry's exception did not reach the caller");
    expect(std::count(block.begin(), block.end(), std::uint8_t{0}) ==
               static_cast<std::ptrdiff_t>(block.size()),
           "a flat entry that raised published bytes it never wrote");
}

// ---------------------------------------------------------------------------
// Band F (continued): the checklist's two named cases, poisoned directly
// ---------------------------------------------------------------------------

// A zero row, which never enters BP, and a smaller batch after a larger one, which uses its storage again. A byte that
// nobody writes would be 0xA5.
void check_poisoned_zero_row_and_shrinking_batch() {
    const PCM pcm = make_pcm();
    const std::size_t checks = static_cast<std::size_t>(pcm.check_count);
    const std::size_t bits = static_cast<std::size_t>(pcm.bit_count);
    const auto large = make_batch(pcm, 17);
    // Shot zero of every batch this suite builds is the all-zero syndrome.
    for (const std::uint8_t value : large[0]) {
        expect(value == 0U, "shot zero is not the all-zero syndrome");
    }
    const std::vector<std::vector<std::uint8_t>> small(
        large.begin(), large.begin() + 4);

    auto make = [&]() {
        return SerialScheduleEnsemble<double>(
            pcm, channel_of<double>(pcm), members_of(pcm, 3),
            options_of<double>(3));
    };
    const auto decode = [&](SerialScheduleEnsemble<double>& decoder,
                            const std::vector<std::vector<std::uint8_t>>& rows,
                            OwnedRows& input, OwnedRows& output) {
        const SyndromeRowsView view =
            ldpc::detail::flatten_rows(rows, checks, input);
        const MutableRowsView out = output.reset(rows.size(), bits, false);
        FlatBatchAccess::decode(
            decoder, view, out, static_cast<std::vector<int>*>(nullptr),
            static_cast<std::vector<std::uint8_t>*>(nullptr),
            static_cast<std::vector<int>*>(nullptr), 1, false,
            static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
        return std::vector<std::uint8_t>(out.data,
                                         out.data + rows.size() * bits);
    };

    auto shrinking = make();
    OwnedRows first_input;
    OwnedRows first_output;
    const std::vector<std::uint8_t> first =
        decode(shrinking, large, first_input, first_output);
    // The zero shot's row: published, all zero, no poison byte anywhere.
    for (std::size_t bit = 0; bit < bits; ++bit) {
        expect(first[bit] == 0U,
               "the all-zero shot's row is not the all-zero correction");
    }
    OwnedRows second_input;
    OwnedRows second_output;
    const std::vector<std::uint8_t> second =
        decode(shrinking, small, second_input, second_output);

    // The reference: the same short batch on a decoder that never saw a
    // larger one. A poison byte in either answer, or a difference between
    // them, is a row no writer covered.
    auto fresh = make();
    OwnedRows fresh_input;
    OwnedRows fresh_output;
    const std::vector<std::uint8_t> reference =
        decode(fresh, small, fresh_input, fresh_output);
    expect(second == reference,
           "a smaller batch after a larger one did not publish the same rows");
    for (const std::uint8_t value : second) {
        expect(value <= 1U,
               "a smaller batch after a larger one published an unwritten "
               "byte");
    }
}

// `shots = 3, checks = 0, stride = 0, data = nullptr`: the shape a problem
// with no checks produces. It is a legal view, and `data + shot * stride` is
// undefined on it, so no accessor and no helper may form that pointer.
void check_zero_width_view() {
    const SyndromeRowsView rows =
        ldpc::detail::make_syndrome_rows(nullptr, 0, 3, 0);
    expect(rows.shots == 3 && rows.checks == 0 && rows.data == nullptr,
           "the zero-width view did not keep its own shape");
    for (std::size_t shot = 0; shot < rows.shots; ++shot) {
        const auto row = rows.row(shot);
        expect(row.empty() && row.data() == nullptr,
               "a zero-width syndrome row formed a pointer");
    }
    const MutableRowsView writable =
        ldpc::detail::make_mutable_rows(nullptr, 0, 3, 0);
    for (std::size_t shot = 0; shot < writable.shots; ++shot) {
        const auto row = writable.row(shot);
        expect(row.empty() && row.data() == nullptr,
               "a zero-width output row formed a pointer");
    }
    ldpc::detail::zero_rows(writable);
    expect(!raises([&]() {
               ldpc::syndrome_detail::validate_batch(rows, 0);
           }),
           "a zero-width batch was refused by validation");
    std::vector<std::vector<std::uint8_t>> nested(3);
    expect(!raises([&]() { ldpc::detail::scatter_rows(rows, nested); }),
           "scattering a zero-width block raised");
    OwnedRows storage;
    const SyndromeRowsView flat =
        ldpc::detail::flatten_rows(nested, 0, storage);
    expect(flat.shots == 3 && flat.checks == 0 && flat.data == nullptr,
           "flattening a zero-width batch allocated a block");
    // The same shape through the boundary helper, end to end.
    std::vector<std::vector<std::uint8_t>> out;
    OwnedRows input_storage;
    OwnedRows output_storage;
    expect(!raises([&]() {
               ldpc::detail::run_nested_batch(
                   nested, out, 0, 0, input_storage, output_storage,
                   [](SyndromeRowsView in, MutableRowsView block) {
                       for (std::size_t shot = 0; shot < in.shots; ++shot) {
                           (void)in.row(shot);
                           (void)block.row(shot);
                       }
                       ldpc::detail::zero_rows(block);
                   });
           }),
           "a zero-width batch did not survive the boundary");
    expect(out.size() == 3, "a zero-width batch lost its rows");
}

}  // namespace

void allocation_probe::admit(std::size_t size, bool) {
    if (allocation_counting) {
        ++allocation_count;
        largest_allocation = std::max(largest_allocation, size);
    }
}

int main() {
    const PCM pcm = make_pcm();
    const PCM logical_pcm = make_logical_pcm();

    check_abi_invariants();
    check_poisoned_zero_row_and_shrinking_batch();

    check_bare<float>("SerialScheduleEnsemble<float> physical", false);
    check_bare<double>("SerialScheduleEnsemble<double> physical", false);
    check_bare<float>("SerialScheduleEnsemble<float> logical", true);
    check_bare<double>("SerialScheduleEnsemble<double> logical", true);

    check_pipelines<double>("<double>");
    check_pipelines<float>("<float>");

    check_per_shot_and_padding();
    check_error_order();
    check_allocation();
    check_staging_bounds();
    check_direct_row_paths();
    check_raising_batch_publishes_zeros();
    check_zero_width_view();

    return finish();
}
