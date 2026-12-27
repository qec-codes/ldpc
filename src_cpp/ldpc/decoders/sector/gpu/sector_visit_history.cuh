// gpu/sector_visit_history.cuh
//
// The round-minimum history of the CUDA sector decoder: a view of its planes
// that only the history kernels take, so that the Plan and Storage records and
// the other kernels keep their layouts.
//
// - A path's iteration count says that each of its column folds is complete.
//   The code slots hold the path's own message type.
// - A repair reads through repair_codes and dequantises a code once.
// - The checkpoint bank keeps the final codes apart from the history, because
//   its local proof and correction start from the state the trajectory ended
//   in.
// - A test view may watch the folds; the production kernels carry no hooks for
//   it.

#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ldpc::gpu::sector_kernels {
struct NoVisitHistory {
    static constexpr bool enabled = false;
};

template <typename Code> struct VisitHistoryView {
    static constexpr bool enabled = true;
    Code *x{}, *z{};
    int *completed_x{}, *completed_z{};
    Code *checkpoint_final{};

    template <class Group>
    __device__ void reset_all(std::size_t path_slot) const {
        if (Group::rank() == 0) {
            completed_x[path_slot] = 0;
            completed_z[path_slot] = 0;
        }
        Group::sync();
    }
    template <class Group>
    __device__ void reset(int sector, std::size_t path_slot) const {
        if (Group::rank() == 0) (sector ? completed_z : completed_x)[path_slot] = 0;
        Group::sync();
    }
    template <class Group>
    __device__ void fold(int sector, std::size_t code_slot, std::size_t path_slot,
            int columns, const Code *post, std::size_t, int iteration) const {
        Code *held = (sector ? z : x) + code_slot * columns;
        Group::sync();
        for (int c = Group::rank(); c < columns; c += Group::width)
            held[c] = iteration == 1 || post[c] < held[c] ? post[c] : held[c];
        Group::sync();
        if (Group::rank() == 0) (sector ? completed_z : completed_x)[path_slot] = iteration;
        Group::sync();
    }
};

template <typename Code>
__device__ __forceinline__ const Code *repair_codes(VisitHistoryView<Code> view,
        int sector, std::size_t code_slot, std::size_t path_slot, int columns,
        const Code *final_row) {
    const int *completed = sector ? view.completed_z : view.completed_x;
    return completed && completed[path_slot] > 0
        ? (sector ? view.z : view.x) + code_slot * columns : final_row;
}
// Each type region uses the existing posterior census. All three views share
// canonical completed counts; only their code-plane offsets differ.
template <typename Real> struct MixedVisitHistoryView {
    VisitHistoryView<Real> floating;
    VisitHistoryView<std::int16_t> i16;
    VisitHistoryView<std::int8_t> i8;
    template <typename Code> __host__ __device__ VisitHistoryView<Code> view() const {
        if constexpr (std::is_same_v<Code, Real>) return floating;
        else if constexpr (std::is_same_v<Code, std::int16_t>) return i16;
        else return i8;
    }
};
} // namespace ldpc::gpu::sector_kernels
