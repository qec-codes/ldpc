// vertical_wave_i16.hpp
//
// The vertical wave with int16 messages, for one shot of one member of an
// ensemble. The layout, the tiler and the policy are those of
// vertical_wave.hpp, which also explains the terms; only the message format and
// its saturating arithmetic differ.
//
// - The result must equal the scalar int16 member of
//   serial_ensemble_vertical_i16.cpp byte for byte. It differs from float32,
//   as any quantised format does.
// - The posterior, the channel prior and the row records are held as int32,
//   because they are addressed by column or row and AVX-512 has no 16-bit
//   gather. A posterior or a prior fits an int16; a record packs two magnitudes
//   and a 30-bit meta word. The messages, stored by slot, stay int16.
// - The float schedule's choice between +0.0 and -0.0 has no counterpart: for
//   integers a == b means the same bits.
//
// The default format is Q10.5, with five fraction bits. mag_max is 32767, and
// -32768 is never stored.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_I16_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_I16_HPP

#include "../../../../runtime/backend_registry.hpp"
#include "vertical_wave.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ldpc {
namespace bp_simd {

// Everything the round reads about the graph and the quantised min-sum
// transform. A view of caller-owned arrays; the kernel allocates nothing.
//
// The three transform fields carry the same meaning they carry on
// `HorizontalBatchInput<int16_t>`: `min_sum_offset` and `min_sum_clamp` are
// quantised steps of the message format and keep their "zero disables"
// meaning, while the normalisation scale has no int16 spelling at all and
// travels as the Q0.15 rounding multiplier (`normalization_q15`, zero meaning
// identity and issuing no multiply). `degree_one_magnitude` is the canonical
// finite BP bound already quantised in the caller's Q format; it is not the
// storage ceiling.
struct VerticalWaveGraphI16 {
    // Chosen once at preparation; true only for the AVX2 object.
    bool avx2 = false;
    int check_count = 0;
    int bit_count = 0;
    int edge_count = 0;
    const int* csr_ptr = nullptr;
    const int* csr_ind = nullptr;
    // The quantised channel prior, one int16 per bit.
    const std::int16_t* channel_llrs = nullptr;
    std::int16_t min_sum_offset = 0;
    std::int16_t min_sum_clamp = 0;
    std::int16_t normalization_q15 = 0;
    std::int16_t degree_one_magnitude = 0;
};

// Per-member state that lives across the rounds of one shot.
//
// `record` is the three-dword packed row summary: min1_abs and min2_abs
// sharing one dword, then min3_abs, then the packed meta word. `b2c` is the
// slot-major int16 bit-to-check array.
// `record_template` is the shot-independent copy: every serial-vertical shot
// starts from b2c == the (quantised) channel priors, so the minima and their
// argmin ids are identical on every shot and only the syndrome-seeded parity
// differs, which turns the per-shot record build from O(E) into O(C). The
// template is also member-independent: it is a fold over each row's own CSR
// range of a value that depends on the column, not on the visiting order.
// Each state retains its template and invalidates it when the channel changes.
class VerticalWaveStateI16 {
public:
    VerticalWaveStateI16();
    ~VerticalWaveStateI16();
    VerticalWaveStateI16(VerticalWaveStateI16&&) noexcept;
    VerticalWaveStateI16& operator=(VerticalWaveStateI16&&) noexcept;
    VerticalWaveStateI16(const VerticalWaveStateI16&) = delete;
    VerticalWaveStateI16& operator=(const VerticalWaveStateI16&) = delete;

    // Drops the shot-independent template; call whenever the channel moves.
    void invalidate_template() noexcept;
    // Opaque state and retained vector capacities; excludes this wrapper.
    // Used only at owner planning boundaries, never from a decoding round.
    std::size_t retained_bytes() const noexcept;

    // The storage layout itself is private (vertical_wave_i16_internal.hpp),
    // but its name is public so each ISA translation unit can declare the
    // round it defines.
    struct Impl;

private:
    std::unique_ptr<Impl> impl_;

    friend void vertical_wave_i16_begin_shot(const VerticalWaveGraphI16&,
                                             const VerticalWaveLayout&,
                                             const std::uint8_t*,
                                             VerticalWaveStateI16&,
                                             std::int32_t*);
    friend void vertical_wave_i16_round(const VerticalWaveGraphI16&,
                                        const VerticalWaveLayout&,
                                        VerticalWaveStateI16&,
                                        std::int32_t*);

};

// True when the int16 vertical wave object exists in this build / is usable on
// this CPU. The runtime answer asks for AVX512F+DQ (the dword half: gathers,
// scatters, the record ladder) and AVX512BW+VL (the word half: the saturating
// epi16 arithmetic and its masked loads and stores) (the same pair the int16
// node-lane object asks for). Both answers are process-stable and cached.
// The AVX2 object (compiled and runnable under the process cap) has its own
// answer: it is selected where the primary object is not admitted.
bool vertical_wave_i16_compiled() noexcept;
bool vertical_wave_i16_avx2_available() noexcept;
bool vertical_wave_i16_runtime_available() noexcept;
// The ISA of the int16 wave object this build carries (Avx512 on x86-64,
// Neon on AArch64, Scalar when none): what a decoder's cap has to admit.
runtime::CpuSimdBackend vertical_wave_i16_backend() noexcept;

// Seeds `state` for one shot: b2c from the quantised channel priors, the
// record from the shot-independent template with the syndrome bit folded into
// each row's sign parity, and the staged `posterior` block from the channel.
// Byte for byte the scalar vertical i16 oracle's starting state, in this
// object's storage.
void vertical_wave_i16_begin_shot(const VerticalWaveGraphI16& graph,
                                  const VerticalWaveLayout& layout,
                                  const std::uint8_t* syndrome,
                                  VerticalWaveStateI16& state,
                                  std::int32_t* posterior);

// One complete round over every column of the member order, in wave-major
// tiled form. Reads and writes the staged `posterior` in place, exactly as the
// scalar column iteration does over its own posterior row.
void vertical_wave_i16_round(const VerticalWaveGraphI16& graph,
                             const VerticalWaveLayout& layout,
                             VerticalWaveStateI16& state,
                             std::int32_t* posterior);

}  // namespace bp_simd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_I16_HPP
