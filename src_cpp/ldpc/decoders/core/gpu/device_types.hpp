// device_types.hpp
//
// The plan and state structures that the BP and ensemble kernels receive,
// without CUDA headers. Host and device code compile the same definitions.
#pragma once
#include <cstddef>
#include <cstdint>
namespace ldpc::bp {
template <class T>
struct RowSummary;
}
namespace ldpc::gpu {
// One min-sum check's outgoing messages, stored compressed: every edge of the
// row sends +-magnitude except the argmin edge, which sends +-argmin_magnitude
// (both already offset, normalised and clamped; -1 names no edge). The signs
// are one bit per edge; row r's bits start at word (csr_ptr[r] >> 5) + r.
template <class T>
struct BpCheckMessages {
    T magnitude, argmin_magnitude;
    int argmin;
};
// Words of edge-sign bits a compressed message store needs for e edges on m rows.
constexpr std::size_t bp_message_sign_words(int m, int e) {
    return (static_cast<std::size_t>(e) >> 5) + static_cast<std::size_t>(m) + 1;
}
// The direct entries' own per-check state. It travels beside BpDeviceState,
// which every other entry and the ensembles build without it: the f32
// horizontal min-sum entry's compressed store (a record per row and the sign
// words) and the f32 prior's check parity, which that entry tracks on a busy
// order (null: every check round re-walks the rows).
template <class T>
struct BpCheckStore {
    BpCheckMessages<T>* rows{};
    unsigned* signs{};
    // Bit r of word r / 32: the parity, over check r's row, of the strict-sign
    // (`v <= 0`) hard decisions of the f32 prior.
    const unsigned* prior_parity{};
};
// Shared bytes of a block's check-parity words, one bit a check, rounded up to
// 8 bytes; a model of more checks than the limit keeps the full check.
constexpr std::size_t bp_parity_bytes(int m) {
    return ((static_cast<std::size_t>(m) + 63) / 64) * 8;
}
constexpr int bp_parity_check_limit = 65536;
template <class T>
struct BpDevicePlan {
    int m{}, n{}, e{}, waves{}, budget{}, interval{1};
    bool check_syndrome{true};
    bool allow_zero_syndrome_shortcut{true};
    const int *csr_ptr{}, *csr_ind{}, *csc_ptr{}, *csc_ind{}, *csc_edge{}, *wave_begin{}, *order{};
    // A vertical min-sum order's cells, one an edge in the order of the waves (kernels/bp_vertical_device.cuh): the
    // first cell of each place of `order`, a cell's row, and the first round's cells in the owner's message format.
    const int *wave_ptr{}, *wave_rows{};
    const void* wave_first{};
    const T* prior{};
    T offset{}, normalization{1}, clamp{};
    const T* ratios{};
    int message_bits{}, fractional_bits{};
    // The dequantisation step, prepared once with the exponent above. Every
    // published element would otherwise recompute 2^-fractional_bits; the sector
    // family's `Quantization::dequant_scale` (sector_quantization.hpp) is the same.
    T dequant_step{1};
    const std::int16_t* quantized_prior{};
    std::int16_t quantized_offset{}, quantized_clamp{}, normalization_q15{}, degree_one_magnitude{};
    const std::int8_t* quantized_prior_i8{};
    // Message code ceiling M, both integer widths; accumulator ceiling P >= M.
    // Two int16 fields keep the plan, a kernel argument passed by value, compact.
    std::int16_t quantized_max = 127, posterior_max = 127;
    bool sticky_posterior = true;
};
// The ensemble's member_state fills the fields in this order: a further one goes last.
template <class T>
struct BpDeviceState {
    T *posterior{}, *b2c{}, *c2b{}, *temporary{}, *prefix{}, *phi_sums{}, *edge_phi{};
    unsigned char *signs{}, *row_signs{}, *hard{};
    std::int16_t *quantized_posterior{}, *quantized_b2c{}, *quantized_c2b{}, *quantized_temporary{};
    std::int8_t *quantized_posterior_i8{}, *quantized_c2b_i8{};
    bp::RowSummary<T>* row_summaries{};
    bp::RowSummary<std::int16_t>* quantized_row_summaries{};
    std::int8_t *quantized_b2c_i8{}, *quantized_temporary_i8{};
    bp::RowSummary<std::int8_t>* quantized_row_summaries_i8{};
    // A vertical min-sum round's rows (BpVerticalRow), where the launch does not hold them in shared memory.
    void* rows{};
};
}  // namespace ldpc::gpu
