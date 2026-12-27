// horizontal_edge.hpp
//
// The interface of the kernels that decode one shot with the edges of a check
// row in the vector lanes: eight float32, four float64 or sixteen int16 edges
// with AVX2, on AVX-512 hosts too, and half of that with NEON. BpDecoder and
// BpSimdDecoder use them for the serial-horizontal schedule and for flooding,
// and the ensemble for the former. The caller keeps the order of the rows, the
// convergence test and the thread team.
//
// - A build has the kernels of one instruction set at most. Ask the accessors
//   below for it, for the lanes of a message type and whether this process may
//   run them. Do not name an instruction set yourself.
// - A row names each bit once (PCM checks this), so the second pass may reuse
//   the posteriors that the first one read.
// - The decoder owns the scratch and sizes it at configuration. No round
//   allocates.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_HORIZONTAL_EDGE_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_HORIZONTAL_EDGE_HPP

#include "../../../../runtime/backend_registry.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace ldpc {
namespace bp_simd {

// The layer split's whole-team ceiling: M members of T' threads split only
// while M x T' stays within it (serial_ensemble_route_policy.tpp). It bounds
// the split, never the per-member kernel: a member team of any width, like
// shot-parallel and sequential members, runs this object in every member.
inline constexpr int kHorizontalEdgeMaxConcurrentMembers = 16;

// The edges of a check row in whole registers: first those of single columns,
// then pairs and then fours of consecutive columns, which a kernel reads and
// writes together. The columns of a detector error model come in such runs.
struct EdgeRow {
    std::size_t first = 0;  // of its columns and messages
    int degree = 0;
    // Where each kind ends, counted from `first`. The register of the last
    // single columns repeats the last one, so `fours` counts these repeats too.
    int singles = 0;
    int pairs = 0;
    int fours = 0;
};

// The rows of a graph for registers of `lanes` lanes. The messages of a round
// stand in the order of `columns`; a message of a repeated column repeats too.
// The two minima and the parity of a row do not depend on the order of its
// edges, so no output byte does.
struct EdgeRows {
    int lanes = 0;
    int widest = 0;  // the lanes of the widest row
    std::vector<EdgeRow> rows;
    std::vector<int> columns;
};

EdgeRows make_edge_rows(const int* csr_ptr, const int* csr_ind, int check_count,
                        int lanes);

// A round, or a part of one: check rows one after the other, for one shot.
//
// The serial-horizontal round reads and writes one posterior. The flooding
// round reads that of the round before and adds its messages to `posterior`,
// which starts at the channel priors. Its signs use the tolerance band of the
// flooding schedules (bp::llr_is_nonpositive). Both flooding schedules run it.
// A column gets its messages in the order of the rows, so its sum is the scalar
// sum term for term.
//
// The message types are float, double and int16. int8 values run in int16
// lanes, where every intermediate of an int8 round fits.
template <typename T>
struct EdgeRound {
    const EdgeRows* rows = nullptr;
    // The `count` rows to run, or null for the first `count`.
    const int* order = nullptr;
    int count = 0;
    // One byte a check row.
    const std::uint8_t* syndrome = nullptr;
    const T* posterior_in = nullptr;  // read by the flooding round alone
    T* posterior = nullptr;
    T* messages = nullptr;  // from check to bit
    T* scratch = nullptr;   // EdgeRows::widest elements
    // The first round of a shot: every old message is +0 and `messages` is
    // written without being read.
    bool initial_round = false;
    // Null, or for a serial round of one row a byte for each of its registers:
    // the lanes whose posterior changed its strict sign, v <= 0.
    std::uint8_t* sign_moves = nullptr;

    // The transform of the two magnitudes that a row sends: offset, floored at
    // zero, normalisation and symmetric clamp (bp::min_sum_row_pair).
    // `default_transform` says that it is the identity.
    bool default_transform = true;
    T offset = T(0);
    T normalization = T(1);
    T clamp = T(0);
    // The least magnitudes of a floating row clip here before the transform:
    // bp::message_bound of the graph.
    T message_bound = std::numeric_limits<T>::max();
    // int16 has ceilings of the messages and of the posterior instead, the
    // normalisation in Q0.15 (0 is the identity), and the transformed magnitude
    // that the only edge of a row sends.
    T mag_max = T(0);
    T post_max = T(0);
    std::int32_t norm_q15 = 0;
    T degree_one = T(0);
    // A posterior of an int8 serial round that reaches its ceiling stays there.
    bool sticky = false;
};

// Runs the round on the kernel of this build. The caller has asked
// horizontal_edge_runtime_available().
void horizontal_edge_round(const EdgeRound<float>& round) noexcept;
void horizontal_edge_round(const EdgeRound<double>& round) noexcept;
void horizontal_edge_round(const EdgeRound<std::int16_t>& round) noexcept;
void flooding_edge_round(const EdgeRound<float>& round) noexcept;
void flooding_edge_round(const EdgeRound<double>& round) noexcept;
void flooding_edge_round(const EdgeRound<std::int16_t>& round) noexcept;

bool horizontal_edge_avx2_compiled() noexcept;
bool horizontal_edge_avx2_runtime_available() noexcept;
bool horizontal_edge_neon_runtime_available() noexcept;

// The kernels of this build: their instruction set, which a decoder's `backend=`
// cap has to admit (Scalar where there is none), the bytes of a register (0
// where there is none), and whether this process may run them (the CPU, the
// operating system and the LDPC_SIMD_BACKEND cap).
runtime::CpuSimdBackend horizontal_edge_backend() noexcept;
int horizontal_edge_vector_bytes() noexcept;
bool horizontal_edge_runtime_available() noexcept;

// The lanes of a round for message type T. int8 values stand in int16 lanes.
template <typename T>
int horizontal_edge_vector_width_for() noexcept {
    constexpr int kWord = sizeof(T) == 1 ? 2 : static_cast<int>(sizeof(T));
    return horizontal_edge_vector_bytes() / kWord;
}

// Test the remainder before stepping a complete vector. The final partial
// block can start less than a vector width below INT_MAX.
static constexpr bool full_row_block(int offset, int degree, int width) noexcept {
    return degree - offset >= width;
}

// A partial vector can extend beyond INT_MAX even for an int row degree.
static constexpr std::size_t row_scratch_elements(int degree, std::size_t width) {
    if (degree <= 0) return 0;
    return ((static_cast<std::size_t>(degree) + width - 1) / width) * width;
}

}  // namespace bp_simd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_HORIZONTAL_EDGE_HPP
