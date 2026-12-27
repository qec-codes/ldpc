// vertical_wave_i16.cpp
//
// The part of vertical_wave_i16.hpp that needs no vector instructions: the
// state of a member, the CPU check, the start of a shot and the call of a
// round. Compiled for the baseline instruction set.
//
// It has no tiler and no policy: the layout depends only on the graph, the
// order and the width, so build_vertical_wave_layout and vertical_wave_policy
// are called unchanged. Do not add a second copy here.

#include "vertical_wave_i16_internal.hpp"

#include "../../../../runtime/backend_registry.hpp"
#include "../../../../runtime/memory/retained_bytes.hpp"

#include "../../../../core/error.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ldpc {
namespace bp_simd {

VerticalWaveStateI16::VerticalWaveStateI16()
    : impl_(std::make_unique<Impl>()) {}
VerticalWaveStateI16::~VerticalWaveStateI16() = default;
VerticalWaveStateI16::VerticalWaveStateI16(VerticalWaveStateI16&&) noexcept =
    default;
VerticalWaveStateI16& VerticalWaveStateI16::operator=(
    VerticalWaveStateI16&&) noexcept = default;

void VerticalWaveStateI16::invalidate_template() noexcept {
    if (impl_) {
        impl_->template_valid = false;
    }
}

std::size_t VerticalWaveStateI16::retained_bytes() const noexcept {
    if (!impl_) return 0;
    runtime::memory::RetainedBytes bytes(sizeof(Impl));
    bytes.vector(impl_->record);
    bytes.vector(impl_->record_template);
    bytes.vector(impl_->channel_staged);
    bytes.vector(impl_->b2c);
    bytes.vector(impl_->parked);
    bytes.vector(impl_->message);
    bytes.vector(impl_->stash_pair);
    bytes.vector(impl_->stash_min3);
    bytes.vector(impl_->stash_meta);
    bytes.vector(impl_->lane_pad);
    bytes.vector(impl_->row_messages);
    return bytes.bytes();
}

bool vertical_wave_i16_avx2_available() noexcept {
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX2) && !defined(LDPC_DISABLE_SIMD)
    return ensemble_simd::detail::runtime_has_avx2();
#else
    return false;
#endif
}

bool vertical_wave_i16_compiled() noexcept {
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    return true;
#elif defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return true;
#else
    return false;
#endif
}

runtime::CpuSimdBackend vertical_wave_i16_backend() noexcept {
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    return runtime::CpuSimdBackend::Avx512;
#elif defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return runtime::CpuSimdBackend::Neon;
#else
    return runtime::CpuSimdBackend::Scalar;
#endif
}

bool vertical_wave_i16_runtime_available() noexcept {
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    // The probe of the int16 node-lane object: AVX512F for the arithmetic, the
    // opmasks and the dword gathers/scatters, AVX512DQ for the mask-blend
    // forms, AVX512BW for the saturating word arithmetic and its 16-bit
    // opmasks, and AVX512VL for their 256-bit encodings. Cached, and executed
    // in this baseline-ISA translation unit.
    static const bool available =
        ensemble_simd::detail::runtime_has_avx512bw_vl();
    return available;
#elif defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    static const bool available =
        runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon);
    return available;
#else
    return false;
#endif
}

void vertical_wave_i16_begin_shot(const VerticalWaveGraphI16& graph,
                                  const VerticalWaveLayout& layout,
                                  const std::uint8_t* syndrome,
                                  VerticalWaveStateI16& state,
                                  std::int32_t* posterior) {
    auto& impl = *state.impl_;
    impl.round = nullptr;
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX512) && !defined(LDPC_DISABLE_SIMD)
    if (!graph.avx2) impl.round = vertical_wave_round_avx512_i16;
#endif
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX2) && !defined(LDPC_DISABLE_SIMD)
    if (graph.avx2) impl.round = vertical_wave_round_avx2_i16;
#endif
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_NEON) && !defined(LDPC_DISABLE_SIMD)
    if (!graph.avx2) impl.round = vertical_wave_round_neon_i16;
#endif

    const std::size_t rows = static_cast<std::size_t>(graph.check_count);
    const std::size_t bits = static_cast<std::size_t>(graph.bit_count);
    const std::size_t message_slots =
        static_cast<std::size_t>(layout.slot_count) *
        static_cast<std::size_t>(layout.width);
    const std::size_t tile_scratch =
        static_cast<std::size_t>(std::max(layout.max_tile_slots, 1)) *
        static_cast<std::size_t>(layout.width);

    const std::size_t record_words =
        rows * static_cast<std::size_t>(kRecordI16Stride);
    if (impl.record.size() != record_words) {
        impl.record.assign(record_words, 0);
        impl.template_valid = false;
    }
    if (impl.channel_staged.size() != bits) {
        impl.channel_staged.assign(bits, 0);
    }
    if (impl.b2c.size() != message_slots) {
        impl.b2c.assign(message_slots, std::int16_t{0});
    }
    if (impl.parked.size() != tile_scratch) {
        impl.parked.assign(tile_scratch, std::int16_t{0});
        impl.message.assign(tile_scratch, std::int16_t{0});
        impl.stash_pair.assign(tile_scratch, 0);
        impl.stash_min3.assign(tile_scratch, 0);
        impl.stash_meta.assign(tile_scratch, 0);
        impl.lane_pad.assign(
            static_cast<std::size_t>(layout.width) * 4U, 0);
    }
    if (impl.row_messages.size() !=
        static_cast<std::size_t>(kVerticalWaveMaxRowDegree) + 1U) {
        impl.row_messages.assign(
            static_cast<std::size_t>(kVerticalWaveMaxRowDegree) + 1U,
            std::int16_t{0});
    }

    // The staging widen, once per shot: the quantised prior is int16 and both
    // the column iteration's reload and the posterior scatter address a dword, so
    // this copy is the one place the two widths meet outside the kernel.
    for (std::size_t bit = 0; bit < bits; ++bit) {
        impl.channel_staged[bit] =
            static_cast<std::int32_t>(graph.channel_llrs[bit]);
    }
    if (posterior != nullptr && bits != 0) {
        std::copy_n(impl.channel_staged.data(), bits, posterior);
    }

    // In slot-major coordinates, every edge's b2c starts at its column's
    // quantised channel prior. Padding lanes keep zero; they are masked out of
    // every store and their contribution is blended out of every fold, so what
    // they hold is never observable.
    std::fill(impl.b2c.begin(), impl.b2c.end(), std::int16_t{0});
    for (int edge = 0; edge < graph.edge_count; ++edge) {
        const int position = layout.edge_pos[static_cast<std::size_t>(edge)];
        impl.b2c[static_cast<std::size_t>(position)] =
            graph.channel_llrs[static_cast<std::size_t>(
                graph.csr_ind[static_cast<std::size_t>(edge)])];
    }

    // The template trick, in this storage. Every serial-vertical shot starts
    // from b2c == the channel priors, so the minima and their argmin ids are
    // shot-independent and only the syndrome-seeded parity moves; folding once
    // per (matrix, channel) and re-seeding the parity per shot is bit-identical
    // to rebuilding every row and turns an O(E) step into an O(C) copy.
    //
    // It is member-independent too: the fold walks a row's own CSR range
    // of a value that depends only on the edge's column, so a member's visiting
    // order cannot reach it. The caller that owns a member set may therefore
    // build it once; here it is simply cached per state.
    if (!impl.template_valid ||
        impl.template_check_count != graph.check_count) {
        impl.record_template.assign(record_words, 0);
        for (int row = 0; row < graph.check_count; ++row) {
            const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
            const int degree =
                graph.csr_ptr[static_cast<std::size_t>(row) + 1U] - start;
            for (int local = 0; local < degree; ++local) {
                impl.row_messages[static_cast<std::size_t>(local)] =
                    graph.channel_llrs[static_cast<std::size_t>(
                        graph.csr_ind[static_cast<std::size_t>(start +
                                                               local)])];
            }
            // The builder: minima plus the sign-parity XOR fold. The syndrome
            // is seeded false here and XORed in per shot below: the fold is
            // commutative, so template + syndrome lands on the same bit as
            // seeding the syndrome and folding once.
            build_row_record_i16(
                impl.row_messages.data(), degree, /*syndrome_bit=*/false,
                impl.record_template.data() +
                    static_cast<std::size_t>(row) *
                        static_cast<std::size_t>(kRecordI16Stride));
        }
        impl.template_valid = true;
        impl.template_check_count = graph.check_count;
    }
    std::copy(impl.record_template.begin(), impl.record_template.end(),
              impl.record.begin());
    for (int row = 0; row < graph.check_count; ++row) {
        if (syndrome[static_cast<std::size_t>(row)] == 0U) {
            continue;
        }
        std::int32_t& meta = impl.record[
            static_cast<std::size_t>(row) *
                static_cast<std::size_t>(kRecordI16Stride) +
            static_cast<std::size_t>(kRecordI16MetaWord)];
        meta = static_cast<std::int32_t>(
            static_cast<std::uint32_t>(meta) ^ kRecordParityBit);
    }
}

void vertical_wave_i16_round(const VerticalWaveGraphI16& graph,
                             const VerticalWaveLayout& layout,
                             VerticalWaveStateI16& state,
                             std::int32_t* posterior) {
    if (state.impl_->round == nullptr)
        LDPC_THROW("the selected int16 vertical wave backend was not prepared");
    state.impl_->round(graph, layout, *state.impl_, posterior);
}

}  // namespace bp_simd
}  // namespace ldpc
