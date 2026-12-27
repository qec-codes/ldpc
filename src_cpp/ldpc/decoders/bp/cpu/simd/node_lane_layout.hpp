// node_lane_layout.hpp
//
// NodeLaneLayout, the tiles of the node lane: one update order rewritten wave
// by wave, `width` check rows without a common column at a time. The tiler, its
// report, the working set of a member and the entry of every kernel
// (serial_ensemble_nodelane_*.cpp, each under its build guard) are here too.
//
// NodeLaneReads tells the iterations on int16 posteriors which whole registers to read
// in place of single words. The columns are numbered as the tiles first read
// them, a tile gives the edges of its rows to its slots by the register that
// holds their column's last update, and one permutation then fills a slot. Only
// the order of the edges within a row changes, on which no message depends.
// build_node_lane_reads makes it from the tiles; it holds no prior.
//
// A part of node_lane_backend_internal.hpp; the ensemble's
// serial_ensemble_backend_internal.hpp includes it directly. The tiler is
// defined in serial_ensemble_dispatch.cpp.
//
// A new kernel declares its iteration here under its
// LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_* guard, beside those of its precision,
// and joins the round entry of that precision.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_LAYOUT_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_LAYOUT_HPP

#include "aligned_lane_storage.hpp"
#include "node_lane_batch_input.hpp"
#include "node_lane_policy.hpp"

#include <cstdint>
#include <vector>

namespace ldpc::axis_layering {
struct WaveDecomposition;
}

namespace ldpc::ensemble_simd::detail {

// How the iterations on int16 posteriors read their words, in registers of `width`.
//
// The columns are numbered in the order in which the tiles first read them, so
// the first reads of a slot are neighbours. The words begin with the numbered
// columns, filled up to a whole register, and one register of the largest word,
// which the idle lanes read; the updates of slot k follow at base + k * width.
// The words of a slot then come from few registers. A slot that is one register
// loads it, one of at most two, four, eight or sixteen takes a permutation of
// those, as far as the instruction set has it (`registers`), and any other slot
// reads its words one by one: `kinds` counts the slots of a tile in these
// classes, of 1 << class registers each, which is also their order in the tile.
//
// Where a sector has too many columns or rows for the numbers, the columns keep
// their own order: `number` and `column` are empty, and an iteration returns its
// posteriors.
struct NodeLaneReads {
    // The classes where a register has `lanes` words.
    static constexpr std::size_t kinds_of(std::size_t lanes) noexcept { return lanes > 16U ? 6U : 5U; }
    // The most registers that the look-up of a unit takes: the AVX2, the NEON and the two AVX-512 ones.
    enum Registers : std::size_t { kAvx2 = 2, kNeon = 4, kAvx512 = 8, kAvx512Wide = 16 };
    // The words of a register, which are the rows of a tile; kAvx512Wide has twice as many.
#if defined(__aarch64__)
    static constexpr std::size_t kLanes = kHorizontalVectorWidthNeonI16;
#else
    static constexpr std::size_t kLanes = kHorizontalVectorWidthAvx512;
#endif
    std::size_t columns = 0;
    // The word of the first update.
    std::size_t base = 0;
    // [tile * kinds_of(width) + class], then the classes of the last loop, which returns
    // each column's final update to the numbered columns.
    std::vector<std::uint32_t> kinds;
    // For each slot, then for each register of the last loop: the first words of
    // its source registers, or its own words. Behind them the word of each
    // column's final update, in the columns' order. All are in `wide_source`
    // where a word needs more than sixteen bits.
    std::vector<std::uint16_t> source;
    std::vector<std::uint32_t> wide_source;
    // [the slots of a permutation][lane]: the word's place in the sources (AVX-512), or the places of its two bytes,
    // for kAvx2 within half a register: bit 7 of a place names the upper half and bit 6 the second register.
    AlignedVector<std::uint16_t> index;
    // [register of the last loop]: the first numbered column it holds.
    std::vector<std::uint16_t> final_at;
    // [column]: its number.
    std::vector<std::uint16_t> number;
    // [number]: the column.
    std::vector<std::uint16_t> column;
};

// Batch-one node-as-lane layout: one member's order re-linearised wave by
// wave and tiled `width` check rows at a time. A tile's lanes are pairwise
// column-disjoint (conflict-free gather/scatter; c2b in slot-major aligned
// blocks): rows of one wave give that for free, and a wave's sub-width tail
// tile, which the tiler may fill from the next wave, admits only rows
// disjoint from the ones already in it. Slot (tile, j) holds the
// j-th CSR edge of each row, or with `reads` the edge build_node_lane_reads
// gives it; a tile has max-degree slots and shorter rows /
// padding lanes are masked off in `slot_active`. Rows inside a wave are
// sorted by descending degree before tiling, which collapses the padding.
struct NodeLaneLayout {
    int width = 0;
    int wave_count = 0;
    int tile_count = 0;
    int slot_count = 0;
    // Largest slot count of any one tile. The pass-one posterior cache is
    // tile-local, so this (not the layout-wide slot count) sizes it.
    int max_tile_slots = 0;
    // [slot * width + lane]: padding lanes carry column 0 and are masked.
    std::vector<int> slot_col;
    // [slot]: lane mask of edge-carrying lanes.
    std::vector<uint32_t> slot_active;
    // tile -> first slot; size tile_count + 1.
    std::vector<int> tile_slot_begin;
    // [tile * width + lane]: -1 marks a padding lane.
    std::vector<int> tile_row;
    // [tile * width + lane]: row degree, 0 for padding lanes.
    std::vector<int> tile_degree;
    // Rows in each wave, one entry
    // per wave, in wave order.
    //
    // The tiler already knows these (they are the wave_begin differences
    // it tiles between) and the route policy's layer-geometry inputs
    // are about exactly this distribution, so they are reported.
    std::vector<int> wave_units;

    // The int16 staging, under the sector's headroom bound for both installed
    // priors and messages (build_node_lane_reads): the caller supplies
    // reads.base int16 words and one word a padded edge.
    NodeLaneReads reads;
};

// The true minimum and the true median of a pooled wave-size multiset, on the
// lower-median convention (the clause this feeds is a floor, so rounding a
// median upward would admit a shape no layer actually has). Sorts `pooled` in
// place. Declared here because the single-path device summarises its own
// order's waves through the same function the cohort's are pooled by.
void summarise_wave_units(std::vector<int>& pooled,
                          HorizontalNodeLaneShape& shape);

// ISA-neutral, and precision-independent: the layout is a function of the
// graph, the member order and the width alone (no lane value ever enters it),
// so the int16 iteration runs the identical tiles the f32 one does. Defined in
// the serial ensemble's baseline dispatch unit beside the adoption policy,
// so the policy and the kernel can never disagree about the shape being
// priced. `width` must be in [1, 32]; the lane
// masks are uint32_t. The typed entries below forward to one body, so a
// second message format cannot acquire a second tiler.
//
// The graph-fact entry is the same body reached without a batch input at all,
// for the callers that have no batch: the single-path horizontal node-lane
// device (horizontal_wave.cpp) tiles one decoder's own update
// order and has four pointers to hand over. It is the primary
// overload; the typed ones are one-line forwards to it.
void build_node_lane_layout(int check_count,
                            int bit_count,
                            const int* csr_ptr,
                            const int* csr_ind,
                            const int* member_order,
                            int width,
                            NodeLaneLayout& layout);
// Prepared buckets must describe this graph and the caller's validated order.
// Ownership transfers because the tiler degree-sorts within each legal wave.
void build_node_lane_layout(int check_count,
                            int bit_count,
                            const int* csr_ptr,
                            const int* csr_ind,
                            axis_layering::WaveDecomposition waves,
                            int width,
                            NodeLaneLayout& layout);
void build_node_lane_layout(const HorizontalBatchInputF32& input,
                            const int* member_order,
                            int width,
                            NodeLaneLayout& layout);
void build_node_lane_layout(const HorizontalBatchInputI16& input,
                            const int* member_order,
                            int width,
                            NodeLaneLayout& layout);
// One layout's per-round lane occupancy: the kernel issues one full register
// per tile per edge slot, so `issued` is what it does every round and `live`
// the lanes that carried an edge. Declared here because the parity suites read
// it; the definition is in the dispatch translation unit beside the tiler.
NodeLaneOccupancy node_lane_layout_occupancy(const NodeLaneLayout& layout);

void build_node_lane_layout(const HorizontalBatchInputF64& input,
                            const int* member_order,
                            int width,
                            NodeLaneLayout& layout);

// Fills layout.reads. The edges of each row change their slots within the tile,
// so that a slot reads few registers: `edges` returns the CSR edge of
// [slot * width + lane], -1 for an idle lane, and the layout's slots follow it.
// `numbered`: the columns take numbers, which the caller has checked to have
// sixteen bits. Returns what the reads of an iteration cost: eight for each
// register that it fills and one for each that it loads.
std::size_t build_node_lane_reads(int bit_count,
                                  const int* csr_ptr,
                                  const int* csr_ind,
                                  bool numbered,
                                  NodeLaneReads::Registers registers,
                                  NodeLaneLayout& layout,
                                  std::vector<int>& edges);

struct NodeLaneScratchF32 {
    // [bit]
    AlignedVector<float> posterior;
    // [slot * width + lane]
    AlignedVector<float> c2b;
    // [tile-local slot * width + lane]: pass-one gathered posterior. Sized
    // once from the largest tile and reused by every tile/member round.
    AlignedVector<float> pass_one_posterior;
    // [tile]: syndrome lane mask, rebuilt once per member pass.
    std::vector<uint32_t> tile_syndrome;
};

// The f64 twin: the same precision-independent layout tiled at the f64 width
// (8 on AVX-512, 2 on NEON), with every lane value a double. No staging is needed at this
// precision (AVX-512F has a native pd gather/scatter), so the shapes
// mirror the f32 record exactly.
struct NodeLaneScratchF64 {
    // [bit]
    AlignedVector<double> posterior;
    // [slot * width + lane]
    AlignedVector<double> c2b;
    // [tile-local slot * width + lane]
    AlignedVector<double> pass_one_posterior;
    // [tile]: syndrome lane mask, rebuilt once per member pass.
    std::vector<uint32_t> tile_syndrome;
};

// The int16 twin. Two widths: AVX-512 has no 16-bit gather or scatter, so the
// member posterior is staged as int32 (one dword per bit, every value inside
// the int16 range), read by plain loads on AVX-512 and by vpgatherdd on AVX2,
// while c2b (which is addressed contiguously by slot and needs no gather at
// all) stays int16 and costs half the f32 object's message bytes. The
// register boundary is crossed by vpmovdw on the way in and vpmovsxwd on the
// way out; the arithmetic between them is saturating epi16.
struct NodeLaneScratchI16 {
    // [bit]: int32 staging of an int16-valued posterior; see above.
    AlignedVector<std::int32_t> posterior;
    // [slot * width + lane]
    AlignedVector<std::int16_t> c2b;
    // [tile-local slot * width + lane]: the exact int16 narrowing of the
    // pass-one dword gather, reused in pass two on canonical rows.
    AlignedVector<std::int16_t> pass_one_posterior;
    // [tile]: syndrome lane mask, rebuilt once per member pass.
    std::vector<uint32_t> tile_syndrome;
};

// The int8 node lane's per-member working set. The store already stages the
// member posterior as int32 (`int8_posteriors32_`, the array the direct
// family's own vector kernel works in and the one place a posterior lives),
// so this scratch owns only what the layout adds: the slot-major message
// block, the pass-one gather cache and the per-tile syndrome mask.
//
// c2b is int8 and needs no gather. It is addressed contiguously by slot
// (`width` bytes per slot), so it costs one byte per edge per lane, a quarter
// of the float32 object's message bytes; the posterior, which is addressed by
// column, is the staged dword array the gather and scatter reach.
struct NodeLaneScratchI8 {
    // [slot * width + lane]
    AlignedVector<std::int8_t> c2b;
    // [tile-local slot * width + lane]: the pass-one dword gather, reused
    // in pass two on canonical rows.
    AlignedVector<std::int32_t> pass_one;
    // [tile]: syndrome lane mask, rebuilt once per member round.
    std::vector<uint32_t> tile_syndrome;
};

// Everything one int8 node-lane round reads, gathered so the kernel entry
// takes one argument. The quantisation parameters are the direct family's
// own, carried by value from the store's per-round arguments; they are int32
// here because every lane of this kernel is a dword.
struct NodeLaneI8Round {
    const NodeLaneLayout* layout = nullptr;
    const uint32_t* tile_syndrome = nullptr;
    std::int32_t* posterior = nullptr;
    std::int8_t* c2b = nullptr;
    std::int32_t* pass_one = nullptr;
    std::int32_t offset_q = 0;
    std::int32_t norm_q15 = 0;
    std::int32_t mag_max = 127;
    std::int32_t degree_one_mag = 0;
    std::int32_t post_max = 0;
};

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX2)
void node_lane_iteration_avx2_i8(const NodeLaneI8Round& args, bool transform,
                            bool sticky);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX512)
// One member's complete round in the node-as-lane layout, int8 messages.
// Reads and writes `posterior` in place and `c2b` in the layout's slot-major
// blocks. `transform` and `sticky` are the direct family's own two
// compile-time arms, selected here at run time exactly as
// `layered_iteration_i8_avx512` selects them.
void node_lane_iteration_avx512_i8(const NodeLaneI8Round& args, bool transform,
                               bool sticky);
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON)
// The four-lane NEON object (serial_ensemble_nodelane_i8_neon.cpp).
void node_lane_iteration_neon_i8(const NodeLaneI8Round& args, bool transform,
                             bool sticky);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512)
// One member's complete round in the node-as-lane layout. Reads and writes
// `posterior` in place and `c2b` in the layout's slot-major blocks, exactly as
// the scalar horizontal iteration does over its own arrays.
void node_lane_iteration_avx512_f32(const HorizontalBatchInputF32& input,
                                const NodeLaneLayout& layout,
                                const uint32_t* tile_syndrome,
                                float* posterior,
                                float* c2b,
                                float* pass_one_posterior);

// The same round for a member's first one, where `c2b` is provably all +0.0
// and is substituted instead of read (the span stream's `C2bSource::Initial`
// shape). Callers must use it for round one and only for round one: it is
// what makes clearing the slab unnecessary, and it would read a previous
// member's messages as zero on any later round. Byte-identical output to the
// sibling above on the round it is admitted for.
void node_lane_iteration_initial_avx512_f32(const HorizontalBatchInputF32& input,
                                        const NodeLaneLayout& layout,
                                        const uint32_t* tile_syndrome,
                                        float* posterior,
                                        float* c2b,
                                        float* pass_one_posterior);

// The f64 twins: the identical two-entry contract at width 8.
// Same object-availability guard as the f32 pair: both need only F+DQ and
// ship in the same flag-tested group.
void node_lane_iteration_avx512_f64(const HorizontalBatchInputF64& input,
                                const NodeLaneLayout& layout,
                                const uint32_t* tile_syndrome,
                                double* posterior,
                                double* c2b,
                                double* pass_one_posterior);
void node_lane_iteration_initial_avx512_f64(const HorizontalBatchInputF64& input,
                                        const NodeLaneLayout& layout,
                                        const uint32_t* tile_syndrome,
                                        double* posterior,
                                        double* c2b,
                                        double* pass_one_posterior);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2)
// The f32 pair above on plain AVX2: the same sixteen-lane layout processed as
// two ymm halves (serial_ensemble_nodelane_avx2.cpp), the same two-entry
// contract, byte-identical output.
void node_lane_iteration_avx2_f32(const HorizontalBatchInputF32& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome,
                              float* posterior,
                              float* c2b,
                              float* pass_one_posterior);
void node_lane_iteration_initial_avx2_f32(const HorizontalBatchInputF32& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      float* posterior,
                                      float* c2b,
                                      float* pass_one_posterior);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON)
// The AArch64 node-lane iterations: the AVX-512 pair above at four f32 (two f64)
// check rows per 128-bit register, over the same slot-major layout
// (serial_ensemble_nodelane_neon.cpp).
void node_lane_iteration_neon_f32(const HorizontalBatchInputF32& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome, float* posterior,
                              float* c2b, float* pass_one_posterior);
void node_lane_iteration_initial_neon_f32(const HorizontalBatchInputF32& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      float* posterior, float* c2b,
                                      float* pass_one_posterior);
void node_lane_iteration_neon_f64(const HorizontalBatchInputF64& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome, double* posterior,
                              double* c2b, double* pass_one_posterior);
void node_lane_iteration_initial_neon_f64(const HorizontalBatchInputF64& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      double* posterior, double* c2b,
                                      double* pass_one_posterior);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON)
// The eight-lane NEON int16 node-lane iterations
// (serial_ensemble_nodelane_i16_neon.cpp).
void node_lane_iteration_neon_i16(const HorizontalBatchInputI16& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome,
                              std::int32_t* posterior,
                              std::int16_t* c2b,
                              std::int16_t* pass_one_posterior);
void node_lane_iteration_initial_neon_i16(const HorizontalBatchInputI16& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      std::int32_t* posterior,
                                      std::int16_t* c2b,
                                      std::int16_t* pass_one_posterior);
// The same iterations on the row method (minima by value, one pair a row).
void node_lane_iteration_neon_i16_row(const HorizontalBatchInputI16& input,
                                  const NodeLaneLayout& layout,
                                  const uint32_t* tile_syndrome,
                                  std::int32_t* posterior,
                                  std::int16_t* c2b,
                                  std::int16_t* pass_one_posterior);
void node_lane_iteration_initial_neon_i16_row(const HorizontalBatchInputI16& input,
                                          const NodeLaneLayout& layout,
                                          const uint32_t* tile_syndrome,
                                          std::int32_t* posterior,
                                          std::int16_t* c2b,
                                          std::int16_t* pass_one_posterior);
// The row method on int16 posterior words, as the AVX-512 iteration below.
void node_lane_iteration_linked_neon_i16(const HorizontalBatchInputI16& input,
                                     const NodeLaneLayout& layout,
                                     const uint32_t* tile_syndrome,
                                     std::int16_t* words,
                                     std::int16_t* c2b,
                                     std::int16_t* pass_one,
                                     bool initial_round,
                                     std::int16_t* posterior);
void node_lane_gather_neon_i16(std::int16_t* to,
                               const std::int16_t* from,
                               const std::uint16_t* at,
                               std::size_t count,
                               const std::int16_t* ceiling);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512)
// The int16 sibling of the iteration above, over the same layout: `posterior` is
// the int32 staging array and `c2b` the contiguous int16 slot blocks. Byte for
// byte run_horizontal_batch_scalar<int16_t>'s arithmetic on the same operands.
void node_lane_iteration_avx512_i16(const HorizontalBatchInputI16& input,
                                const NodeLaneLayout& layout,
                                const uint32_t* tile_syndrome,
                                std::int32_t* posterior,
                                std::int16_t* c2b,
                                std::int16_t* pass_one_posterior);

// The same round for a member's first one, where `c2b` is provably all zero
// and is substituted instead of read (the span stream's `C2bSource::Initial`
// shape, and the f32 sibling's). Callers must use it for round one and only
// for round one: it is what makes clearing the slab unnecessary, and it would
// read a previous member's messages as zero on any later round.
// Byte-identical output to the sibling above on the round it is admitted for.
void node_lane_iteration_initial_avx512_i16(const HorizontalBatchInputI16& input,
                                        const NodeLaneLayout& layout,
                                        const uint32_t* tile_syndrome,
                                        std::int32_t* posterior,
                                        std::int16_t* c2b,
                                        std::int16_t* pass_one_posterior);
// The same iteration through layout.reads, on int16 posterior words. An
// inactive lane's c2b word is any message within the clamp. The final updates
// go to `posterior`, in column order, or, where it is null, to the numbered
// columns, which the next iteration reads.
void node_lane_iteration_linked_avx512_i16(const HorizontalBatchInputI16& input,
                                           const NodeLaneLayout& layout,
                                           const uint32_t* tile_syndrome,
                                           std::int16_t* words,
                                           std::int16_t* c2b,
                                           std::int16_t* pass_one,
                                           bool initial_round,
                                           std::int16_t* posterior);
// The iteration on tiles of thirty-two rows.
void node_lane_iteration_linked_avx512_i16_w32(const HorizontalBatchInputI16& input,
                                               const NodeLaneLayout& layout,
                                               const uint32_t* tile_syndrome,
                                               std::int16_t* words,
                                               std::int16_t* c2b,
                                               std::int16_t* pass_one,
                                               bool initial_round,
                                               std::int16_t* posterior);
void node_lane_gather_avx512_i16(std::int16_t* to,
                                 const std::int16_t* from,
                                 const std::uint16_t* at,
                                 std::size_t count,
                                 const std::int16_t* ceiling);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2)
// The AVX2 twin of the int16 iteration above, at the same
// sixteen lanes over the same layout. It exists so
// that a process or a decoder capped away from AVX-512 has an int16 node lane
// at all; the AVX-512 object is preferred wherever it may run. Byte-identical
// to run_horizontal_batch_scalar<int16_t>, hence to its AVX-512 sibling.
void node_lane_iteration_avx2_i16(const HorizontalBatchInputI16& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome,
                              std::int32_t* posterior,
                              std::int16_t* c2b,
                              std::int16_t* pass_one_posterior);

// The same round for a member's first one, under the same caller contract as
// every other `_initial_` entry point in this header.
void node_lane_iteration_initial_avx2_i16(const HorizontalBatchInputI16& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      std::int32_t* posterior,
                                      std::int16_t* c2b,
                                      std::int16_t* pass_one_posterior);

// The same round over `padded_col`, the layout's slot_col with every inactive
// lane pointed at one spare posterior word (the caller's, past its columns):
// unmasked gathers, a whole scatter and a whole c2b store. The active lanes'
// messages and posterior words are the iteration's above, byte for byte; an
// inactive lane's c2b word is left undefined, so only a caller that reads the
// active slots alone may use it (the sector's node-lane visit).
void node_lane_iteration_padded_avx2_i16(const HorizontalBatchInputI16& input,
                                     const NodeLaneLayout& layout,
                                     const int* padded_col,
                                     const uint32_t* tile_syndrome,
                                     std::int32_t* posterior,
                                     std::int16_t* c2b,
                                     std::int16_t* pass_one_posterior,
                                     bool initial_round);
// The iteration through layout.reads, as the AVX-512 one.
void node_lane_iteration_linked_avx2_i16(const HorizontalBatchInputI16& input,
                                         const NodeLaneLayout& layout,
                                         const uint32_t* tile_syndrome,
                                         std::int16_t* words,
                                         std::int16_t* c2b,
                                         std::int16_t* pass_one,
                                         bool initial_round,
                                         std::int16_t* posterior);
void node_lane_gather_avx2_i16(std::int16_t* to,
                               const std::int16_t* from,
                               const std::uint16_t* at,
                               std::size_t count,
                               const std::int16_t* ceiling);
#endif

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_LAYOUT_HPP
