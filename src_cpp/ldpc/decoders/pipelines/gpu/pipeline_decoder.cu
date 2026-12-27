// gpu/pipeline_decoder.cu
//
// BP or an ensemble followed by an order-0 repair, all on the device: the hand-over of failed shots, the repair solves
// and the logical projection. Data crosses to the host only at the start and the end of a call.
//
// A failed shot gets one solve, or up to four for the four rows of an ensemble (failure_aggregate 'both', the default);
// a row equal to an earlier one is not solved.
//
// The constructor, the entries for decoding, submission and collection and the read-backs of Pipeline<T> are in
// pipeline_decoder_entries.inc, included after the implementation record.

#include "../../../core/pcm_graph.hpp"
#include "../../bp/shared/bp_numerics.hpp"
#include "../../core/channel_llr.hpp"
#include "../../core/gpu/channel.cuh"
#include "../../core/gpu/chunk_stream.hpp"
#include "../../../runtime/memory_budget.hpp"
#include "../../core/gpu/repair_batch.hpp"
#include "../../core/gpu/repair_workspace.hpp"
#include "../../core/gpu/logical_projection.cuh"
#include "../../core/gpu/device_view.cuh"
#include "pipeline_decoder.hpp"
#include "pipeline_records.hpp"
#include "../../core/detail/flat_rows.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <array>
#include <cstring>
#include <exception>
#include <type_traits>
#include <utility>
#include <atomic>
#include <bit>
namespace ldpc::gpu {
namespace {
// A batch LSD launch lasts as long as its slowest solve, and that solve's
// barrier-separated waves shorten with the block width; the BP width is a BP choice.
constexpr int kPipelineRepairThreads = 512;
__global__ void validate_small_device_binary(const uint8_t* input, size_t count, unsigned* bits) {
  unsigned combined = 0;
  for (size_t i = threadIdx.x; i < count; i += blockDim.x) combined |= input[i];
  const bool invalid = __syncthreads_or(combined > 1) != 0;
  if (!threadIdx.x) *bits = invalid ? 2U : 0U;
}
__global__ void validate_device_binary(const uint8_t* input, size_t count, unsigned* bits) {
  unsigned combined = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(gridDim.x) * blockDim.x)
    combined |= input[i];
  for (int offset = 16; offset; offset /= 2)
    combined |= __shfl_down_sync(0xffffffffU, combined, offset);
  if (!(threadIdx.x & 31)) atomicOr(bits, combined);
}
// Typed regions precede byte regions, preserving alignment for both tail types.
struct ResultLayout {
  size_t iterations, selected, errors, output, success, satisfied, active, work, check, bytes;
};
template <class T> ResultLayout result_layout(size_t shots, size_t bits, size_t width,
                                             bool statistics, size_t check_blocks = 0) {
  size_t cursor = checked_product(checked_product(shots, bits), sizeof(T));
  auto append = [&](size_t bytes) {
    const size_t offset = cursor;
    if (bytes > std::numeric_limits<size_t>::max() - cursor)
      throw std::length_error("CUDA result size overflow");
    cursor += bytes;
    return offset;
  };
  ResultLayout l{};
  l.iterations = append(checked_product(shots, sizeof(int)));
  l.selected = append(checked_product(shots, sizeof(int)));
  l.errors = append(sizeof(int));
  l.output = append(checked_product(shots, width));
  l.success = append(shots);
  l.satisfied = append(shots);
  l.active = append(shots);
  if (statistics) {
    append((alignof(WorkCount) - cursor % alignof(WorkCount)) % alignof(WorkCount));
    l.work = append(sizeof(WorkCounters));
  }
  l.check = append(check_blocks);
  l.bytes = cursor;
  return l;
}
// One shot's logical rows from its physical row. Fewer long rows than warps:
// the CTA's warps split among the rows, all rows at once (XOR is associative,
// so the bytes are the shared helper's). Collective on the CTA; `shot` is
// uniform within it.
__device__ __forceinline__ void project_shot(const uint8_t *output, uint8_t *logical, const int *ptr,
                                             const int *ind, int n, int l, size_t shot) {
  __shared__ unsigned warp_parity[32];
  const uint8_t* hard = n ? output + shot * n : output;
  if (uint64_t(ptr[l] - ptr[0]) <= uint64_t(l) * 32 || l * 32 >= int(blockDim.x)) {
    project_hard_logicals(hard, l ? logical + shot * l : logical, ptr, ind, l);
    return;
  }
  // Every row at once: the rows' entries [ptr[0], ptr[l]) split into one equal
  // contiguous span a warp (every warp, however l divides them), its lanes
  // stride the span, and the warp folds its XOR into the shared word of each
  // row the span meets: one join, not two a row. A lane reads eight indices
  // before any of their bytes, so its gathers are in flight together. XOR is
  // order-free, so the rows are the ones a row-by-row fold gives.
  constexpr int run = 8;
  const int warp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), warps = int(blockDim.x >> 5);
  if (threadIdx.x < unsigned(l)) warp_parity[threadIdx.x] = 0;
  __syncthreads();
  const long long total = ptr[l] - ptr[0];
  const int lo = ptr[0] + int(total * warp / warps), hi = ptr[0] + int(total * (warp + 1) / warps);
  int r = 0;
  while (r + 1 < l && ptr[r + 1] <= lo) ++r;
  for (int begin = lo; begin < hi; ++r) {
    const int end = min(hi, ptr[r + 1]);
    unsigned value = 0;
    for (int k = begin + lane; k < end; k += run * 32) {
      int column[run];
#pragma unroll
      for (int i = 0; i < run; ++i)
        column[i] = k + 32 * i < end ? ind[k + 32 * i] : -1;
#pragma unroll
      for (int i = 0; i < run; ++i)
        if (column[i] >= 0) value ^= hard[column[i]];
    }
    value = __reduce_xor_sync(0xffffffffu, value);
    if (!lane && value) atomicXor(&warp_parity[r], value);
    begin = end;
  }
  __syncthreads();
  if (threadIdx.x < unsigned(l)) logical[shot * l + threadIdx.x] = uint8_t(warp_parity[threadIdx.x]);
  __syncthreads();
}
// `Project`: `output` holds physical rows, and the call's logical rows are
// projected from them through the logical CSR (`ptr`, `ind`, `n` bits) straight
// into the packet, one CTA a shot. The launch
// then has at least one CTA a shot.
template <class T, bool CaptureWork, bool DeferredRepair = false, bool Project = false>
__global__ void pack_result(uint8_t *packed, ResultLayout l, const T *posterior,
    const uint8_t *output, const uint8_t *success, const uint8_t *satisfied,
    const uint8_t *active, const int *iterations, const int *selected,
    const int *error, size_t shots, size_t bits, size_t width,
    const WorkCount* ensemble_work, const uint8_t* check, size_t check_bytes,
    const int* ptr = nullptr, const int* ind = nullptr, int n = 0) {
  const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  // Fused binary check: one flag byte per CTA, every byte rewritten per launch.
  if (check) {
    unsigned value = 0;
    for (size_t i = index; i < check_bytes; i += stride) value |= check[i];
    const int bad = __syncthreads_or(value > 1);
    if (!threadIdx.x) packed[l.check + blockIdx.x] = uint8_t(bad != 0);
  }
  for (size_t i = index; i < shots * bits; i += stride)
    reinterpret_cast<T *>(packed)[i] = posterior[i];
  if constexpr (Project) {
    for (size_t shot = blockIdx.x; shot < shots; shot += gridDim.x)
      project_shot(output, packed + l.output, ptr, ind, n, int(width), shot);
  } else {
    for (size_t i = index; i < shots * width; i += stride) {
      // A failed BP row has no correction yet. Do not read discarded output;
      // the joined publisher skips these placeholders until repair scatters it.
      if constexpr (DeferredRepair)
        packed[l.output + i] = success[i / width] ? output[i] : 0;
      else packed[l.output + i] = output[i];
    }
  }
  for (size_t i = index; i < shots; i += stride) {
    reinterpret_cast<int *>(packed + l.iterations)[i] = iterations[i];
    // Direct BP has one candidate; repair never changes its convergence flag.
    // Standalone repair starts unconverged, so it also publishes no candidate.
    reinterpret_cast<int *>(packed + l.selected)[i] =
        selected ? selected[i] : (success[i] ? 0 : -1);
    packed[l.success + i] = success[i];
    packed[l.satisfied + i] = satisfied[i];
    packed[l.active + i] = active ? active[i] : 0;
  }
  if (!index) *reinterpret_cast<int *>(packed + l.errors) = error ? *error : 0;
  // Four warps reduce the optional per-shot records into 32 bytes per chunk.
  // No counter bytes, reduction, allocation or extra transfer when disabled.
  if constexpr (CaptureWork) {
    // D2H copies the entire packed allocation, including at most seven bytes
    // that align the work record. Initialise that gap in this existing launch.
    for (size_t i = l.active + shots + index; i < l.work; i += stride)
      packed[i] = 0;
  }
  if constexpr (CaptureWork) if (blockIdx.x == 0 && threadIdx.x < 32 * WorkFieldCount) {
    const unsigned field = threadIdx.x / 32, lane = threadIdx.x % 32;
    WorkCount sum = 0;
    for (size_t shot = lane; shot < shots; shot += 32)
      sum += ensemble_work ? ensemble_work[shot * WorkFieldCount + field]
          : field == AdmittedCandidates ? success[shot] : iterations[shot];
    for (int offset = 16; offset; offset /= 2)
      sum += __shfl_down_sync(0xffffffffU, sum, offset);
    if (!lane) reinterpret_cast<WorkCount*>(packed + l.work)[field] = sum;
  }
}
template <class T>
__global__ void initialise_standalone(const T *prior, T *post, uint8_t *success,
                                      int *rounds, int n,
                                      size_t shots) {
  size_t shot = blockIdx.x;
  if (shot >= shots)
    return;
  for (int b = threadIdx.x; b < n; b += blockDim.x)
    post[shot * n + b] = prior[b];
  if (!threadIdx.x) {
    success[shot] = 0;
    rounds[shot] = 0;
  }
}
// A failed shot's repair reliability of bit b: the posterior, plus (integer
// owners) its column's prior quantisation remainder in double, rounded to T,
// through the repair hand-off sanitise (bp/shared/bp_numerics.hpp) against the
// store's bound: NaN to 0, +-inf to +-bound, finite values unchanged.
template<class T>
__device__ __forceinline__ T restored(const T* post, const double* prior_residual, size_t at, int b,
                                      T bound) {
  return bp::sanitize_handoff_llr(prior_residual ? T(double(post[at]) + prior_residual[b]) : post[at], bound);
}
// The rows a failed shot hands to its repair under a resolved 'both': the
// first-two row, the SECS row, the final first-two row and the all-member row
// (ensemble_detail::failure_row_count).
constexpr int kRepairRows = int(ensemble_detail::failure_row_count(3, SerialEnsembleFailureAggregate::Both));
// Which of a failed shot's rows (`rows[k]`: the first-two `post`, then the
// further rows, shot-major rows of n) are solved: the first row always, a
// later row where it differs bit for bit from every earlier row (under 'final'
// the final first-two row is the first-two row). Uniform within the shot's CTA.
template<class T>
__device__ __forceinline__ void further_rows_differ(const T* const (&rows)[kRepairRows], size_t shot, int n,
                                                    bool (&solve)[kRepairRows]) {
  using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  const auto bits = [&](const T* row, int b) { return reinterpret_cast<const Bits*>(row)[shot * n + b]; };
  solve[0] = true;
  for (int k = 1; k < kRepairRows; ++k) {
    bool distinct = true;
    for (int j = 0; j < k; ++j) {
      bool differs = false;
      for (int b = threadIdx.x; b < n; b += blockDim.x) differs |= bits(rows[k], b) != bits(rows[j], b);
      distinct &= __syncthreads_or(differs) != 0;
    }
    solve[k] = distinct;
  }
}
template<class T> struct ImmediateRepairSink {
  static constexpr bool queues = false;
  __device__ __forceinline__ void count() const {}
};
// A counting window call's sink: the thread that marks a shot's solve adds it,
// from the verdict it holds, with no reread of the mark.
template<class T> struct CountingRepairSink : ImmediateRepairSink<T> {
  unsigned long long* solves;
  __device__ __forceinline__ void count() const { atomicAdd(solves, 1ULL); }
};
template<class T, class ShotBase> struct DeferredRepairSink {
  static constexpr bool queues = true;
  uint8_t* queued_targets;
  T* queued_llrs;
  unsigned long long* ids;
  unsigned long long* tail;
  size_t rows;
  ShotBase first;
  size_t* reserved_row;
  // Four rows a shot (a resolved 'both'): the ensemble's further rows, the
  // SECS rows of the launch's shots, then their final first-two rows, then
  // their all-member rows, queued as the quadruple (4k first-two, 4k + 1 SECS,
  // 4k + 2 final first-two, 4k + 3 all-member). Every reservation then takes 4
  // of the ring's rows, a multiple of 4, so a quadruple never straddles the
  // wrap or a flush. As per chunk, a further row equal to an earlier row bit
  // for bit is not solved: its ring mark (`row_active`) is 0, and the shot's
  // `active` mark counts the rows solved.
  const T* other = nullptr;
  uint8_t* row_active = nullptr;
  uint8_t* solves = nullptr;
  __device__ __forceinline__ void reserve(size_t shot) const {
    if (!threadIdx.x) {
      const unsigned long long width = other ? kRepairRows : 1;
      *reserved_row = size_t(atomicAdd(tail, width) % rows);
      for (unsigned long long k = 0; k < width; ++k) {
        if constexpr (std::is_pointer_v<ShotBase>) ids[*reserved_row + k] = *first + shot;
        else ids[*reserved_row + k] = static_cast<unsigned long long>(first) + shot;
      }
    }
    __syncthreads();
  }
  __device__ __forceinline__ void copy_row(
      const uint8_t* syndrome, const T* post, const double* prior_residual,
      size_t shot, int m, int n, T bound) const {
    const size_t destination = *reserved_row;
    for (int r = threadIdx.x; r < m; r += blockDim.x) {
      queued_targets[destination * m + r] = syndrome[shot * m + r];
      if (other)
        for (int k = 1; k < kRepairRows; ++k) queued_targets[(destination + k) * m + r] = syndrome[shot * m + r];
    }
    for (int b = threadIdx.x; b < n; b += blockDim.x)
      queued_llrs[destination * n + b] = restored(post, prior_residual, shot * n + b, b, bound);
    if (other) {
      const T* rows[kRepairRows] = {post};
      for (int k = 1; k < kRepairRows; ++k) rows[k] = other + size_t(k - 1) * size_t(gridDim.x) * n;
      bool solve[kRepairRows];
      further_rows_differ(rows, shot, n, solve);
      if (!threadIdx.x) {
        int solved = 0;
        for (int k = 0; k < kRepairRows; ++k) {
          row_active[destination + k] = k == 0 || solve[k];
          solved += k == 0 || solve[k];
        }
        solves[shot] = uint8_t(solved);
      }
      for (int k = 1; k < kRepairRows; ++k)
        if (solve[k])
          for (int b = threadIdx.x; b < n; b += blockDim.x)
            queued_llrs[(destination + k) * n + b] = bp::sanitize_handoff_llr(rows[k][shot * n + b], bound);
    }
  }
  __device__ __forceinline__ void count() const {}
};
template <class T, class Sink>
__device__ __forceinline__ void
prepare_repair_body(const uint8_t *syndrome, T *post,
                    const double *prior_residual, const uint8_t *success, uint8_t *active, uint8_t *satisfied,
                    T *restored_llrs, int m, int n, bool aggregate_row,
                    const int *error, T bound, Sink sink) {
  const size_t shot = blockIdx.x;
  const bool run = !success[shot] && (!error || *error == 0);
  // The decision is uniform within this shot's CTA. Successful shots need
  // only their status publication, with no posterior scan or barrier.
  if (!run) {
    if (!threadIdx.x) {
      active[shot] = 0;
      satisfied[shot] = success[shot];
    }
    return;
  }
  // The repair hand-off sanitise. An ensemble posterior reaches here finite:
  // its producer flags every non-finite stored value in the error word read
  // above. Every copy below goes through restored(); the one route that hands
  // the solver this row itself (a direct BP or standalone floating row, not
  // queued) sanitises it in place. Finite values pass bit for bit.
  // The predicate is uniform.
  if (!aggregate_row && !prior_residual && !Sink::queues) {
    for (int b = threadIdx.x; b < n; b += blockDim.x) {
      const T value = post[shot * n + b];
      if (!isfinite(value)) post[shot * n + b] = bp::sanitize_handoff_llr(value, bound);
    }
    __syncthreads();
  }
  if (!threadIdx.x) {
    active[shot] = 1;
    satisfied[shot] = success[shot];
    sink.count();
  }
  if constexpr (Sink::queues) {
    sink.reserve(shot);
    sink.copy_row(syndrome, post, prior_residual, shot, m, n, bound);
  } else if (prior_residual) {
    // Immediate repair borrows syndrome/posterior directly; an integer owner
    // reads its restored row from `restored_llrs`.
    for (int b = threadIdx.x; b < n; b += blockDim.x)
      restored_llrs[shot * n + b] = restored(post, prior_residual, shot * n + b, b, bound);
  }
}
// Four rows a failed shot (`stacked_llrs` non-null): the first-two rows [0, S), the
// SECS rows [S, 2S), the final first-two rows [2S, 3S) and the all-member rows
// [3S, 4S) with their syndromes, so one solve covers 4S rows. The published
// row is the first-two row, stacked first, and the ensemble wrote the further
// rows after. Every block's active marks are written on every call. A further
// row equal to an earlier row bit for bit has the same solve, so it is not
// solved (further_rows_differ); the shot's `active` mark counts the rows
// solved (1 to 4).
// `Count` is empty on every ordinary launch, which keeps that kernel's code and
// signature; a counting window call passes one `solves` counter, to which the
// thread that writes the shot's solve mark adds its rows (the body the first,
// the further-row branch the others).
template <class T, class... Count>
__global__ void
prepare_repair(const uint8_t *syndrome, T *post,
               const double *prior_residual, const uint8_t *success, uint8_t *active, uint8_t *satisfied,
               T *restored_llrs, int m, int n, bool aggregate_row,
               const int *error, T bound, T *stacked_llrs = nullptr,
               uint8_t *stacked_syndromes = nullptr, uint8_t *stacked_active = nullptr,
               Count*... solves) {
  if constexpr (sizeof...(Count) > 0)
    prepare_repair_body(syndrome, post, prior_residual, success, active, satisfied,
        restored_llrs, m, n, aggregate_row, error, bound, CountingRepairSink<T>{{}, solves...});
  else
    prepare_repair_body(syndrome, post, prior_residual, success, active, satisfied,
        restored_llrs, m, n, aggregate_row, error, bound, ImmediateRepairSink<T>{});
  if (!stacked_llrs) return;
  // The body's returns are uniform within the CTA, as is this branch.
  __syncthreads();
  const size_t shot = blockIdx.x, shots = gridDim.x;
  const bool repaired = active[shot];
  bool solve[kRepairRows] = {repaired};
  if (repaired) {
    const T* rows[kRepairRows] = {post};
    for (int k = 1; k < kRepairRows; ++k) rows[k] = stacked_llrs + size_t(k) * shots * size_t(n);
    further_rows_differ(rows, shot, n, solve);
  }
  if (!threadIdx.x) {
    int solved = 0;
    for (int k = 0; k < kRepairRows; ++k) {
      stacked_active[k * shots + shot] = solve[k];
      solved += solve[k];
    }
    if (repaired) active[shot] = uint8_t(solved);
    if constexpr (sizeof...(Count) > 0)
      for (int k = 1; k < kRepairRows; ++k)
        if (solve[k]) (atomicAdd(solves, 1ULL), ...);
  }
  if (!repaired) return;
  for (int r = threadIdx.x; r < m; r += blockDim.x) {
    stacked_syndromes[shot * m + r] = syndrome[shot * m + r];
    for (int k = 1; k < kRepairRows; ++k)
      if (solve[k]) stacked_syndromes[(k * shots + shot) * m + r] = syndrome[shot * m + r];
  }
  for (int b = threadIdx.x; b < n; b += blockDim.x)
    stacked_llrs[shot * n + b] = post[shot * n + b];
}
template<class T, class ShotBase>
__global__ void prepare_deferred_repair(
    const uint8_t* syndrome, T* post, const double* prior_residual,
    const uint8_t* success, uint8_t* active, uint8_t* satisfied,
    uint8_t* targets, T* queued_llrs,
    unsigned long long* ids, unsigned long long* tail, size_t rows,
    ShotBase first, int m, int n, bool aggregate_row, const int* error, T bound,
    const T* other = nullptr, uint8_t* row_active = nullptr) {
  __shared__ size_t reserved_row;
  prepare_repair_body<T>(syndrome, post, prior_residual, success, active, satisfied,
      nullptr, m, n, aggregate_row, error,
      bound, DeferredRepairSink<T, ShotBase>{targets, queued_llrs,
          ids, tail, rows, first, &reserved_row, other, row_active, active});
}
// A gathered flush's and a resident call's projection; a host call's pack_result
// projects its own rows (compute_pack).
__global__ void project(const uint8_t *output, uint8_t *logical, const int *ptr,
                        const int *ind, int n, int l) {
  project_shot(output, logical, ptr, ind, n, l, blockIdx.x);
}
__global__ void project_successful(const uint8_t *output, uint8_t *logical,
    const uint8_t *success, const int *ptr, const int *ind, int n, int l) {
  const size_t shot = blockIdx.x;
  if (success[shot])
    project_hard_logicals(n ? output + shot * n : output,
                         l ? logical + shot * l : logical, ptr, ind, l);
}
// A repaired batch call that leaves a shot unsatisfied raises, naming its repair.
[[noreturn]] void throw_unsatisfied(Repair repair) {
  throw std::runtime_error(repair == Repair::Osd ? "BP+OSD failed to satisfy one or more batch syndromes"
                                                 : "BP+LSD failed to satisfy one or more batch syndromes");
}
} // namespace
template <class T> struct Pipeline<T>::Impl {
  PipelineOptions<T> options;
  // A standalone solve's runtime LLRs (standalone_llrs) reach the record only
  // when it is read: the per-call hash and record copy are not decode work.
  mutable detail::ConfigurationRecord inference;
  mutable bool inference_stale = false;
  std::vector<T> standalone_llrs;
  Event standalone_uploaded;  // the last upload of standalone_llrs
  PCM pcm;
  int logical_count = 0;
  bool logical_present = false;
  Stream stream;
  std::unique_ptr<BpDecoderGpu<T>> bp;
  std::unique_ptr<SerialScheduleEnsembleGpu<T>> ensemble;
  std::unique_ptr<OsdDecoderGpu<T>> osd;
  std::unique_ptr<LsdDecoderGpu<T>> lsd;
  // An ensemble's lsd_refine counts under collect_statistics (several members: one member is the direct bypass,
  // which counts nothing, as on the CPU): one word a shot of a four-row repair launch, which counts each shot of a
  // quadruple once.
  Buffer<unsigned> refine_shots;
  bool refine_counted = false;
  // The counts' reset at a host call's start, joined before the call's launches on any stream.
  void reset_refine_counts() {
    if (!refine_counted) return;
    lsd->reset_refine_counts(static_cast<cudaStream_t>(stream));
    stream.synchronize();
  }
  // Zeroed shot words for a repair launch of `words` shots (sized at construction to the repair chunk).
  unsigned* refine_shot_words(size_t words, cudaStream_t on) {
    if (words > refine_shots.capacity())
      throw std::logic_error("CUDA refinement shot counts exceed their repair chunk");
    check(cudaMemsetAsync(refine_shots.data(), 0, words * sizeof(unsigned), on), "reset refinement shot counts");
    return refine_shots.data();
  }
  size_t inert_repair_budget = 0;
  int repair_threads = 0;
  Buffer<int> logical_ptr, logical_ind, iterations, selected;
  // The solves of decode_device calls with count_repairs, cumulative, once a composer asked for
  // the counter (device_repair_counter); `solves_seen` is the last value published.
  Buffer<unsigned long long> device_solves;
  unsigned long long solves_seen = 0;
  Buffer<T> prior, posterior, restored_llrs;
  // The direct BP stage's round-minimum planes (llr_history RoundMinimum), a
  // row a shot beside `posterior`; a failed shot's repair reads its row
  // instead of the final posterior (round_history). Empty otherwise.
  Buffer<T> history;
  // Whether a failed shot hands its round-minimum plane over. A failed direct
  // shot completes every round of a positive budget, so its plane is valid; a
  // zero budget completes none and hands over the prior row as before.
  bool round_history() const noexcept {
    return bp && options.llr_history == LlrHistoryMode::RoundMinimum && options.bp.max_iterations > 0;
  }
  // Integer BP + LSD/OSD: each column's prior quantisation remainder (master -
  // code * step); the repair reads posterior + remainder. Empty otherwise.
  Buffer<double> prior_residual;
  const double* restoration() const noexcept {
    return prior_residual.capacity() ? prior_residual.data() : nullptr;
  }
  // The repair hand-off sanitise's bound: the store's representable maximum,
  // the dequantised posterior saturation of an integer BP store, else T's.
  T handoff_bound() const noexcept {
    if (!restoration()) return bp::handoff_llr_bound<T>();
    const auto plan = bp->device_plan();
    return bp::handoff_llr_bound<T>(plan.dequant_step, plan.posterior_max);
  }
  // `active` holds each shot's repair solve count (0 to 4 under a resolved
  // 'both'); publish_chunk sums it into the invocation counter.
  Buffer<uint8_t> output, logical_output, success, satisfaction, active;
  // A resolved 'both': the four hand-off rows of a shot, stacked, first-two
  // rows in [0, S), then the SECS, the final first-two and the all-member rows,
  // S each, with (immediate repair only) their syndromes, active marks,
  // solves and satisfaction. The gathered queue copies a failed shot's four
  // rows out of `stacked_llrs`/posterior.
  Buffer<T> stacked_llrs;
  Buffer<uint8_t> stacked_syndromes, stacked_active, stacked_output, stacked_ok;
  bool multiple_rows() const noexcept { return ensemble && ensemble->has_further_failure_rows(); }
  // Queue rows a failed shot takes: 4 for a further-row hand-off
  // (ensemble_detail::failure_row_count).
  size_t queue_rows() const noexcept {
    return multiple_rows() ? ensemble_detail::failure_row_count(options.members.size(), SerialEnsembleFailureAggregate::Both)
                      : 1;
  }
  // `rows` rounded down to whole shots' rows.
  size_t whole_rows(size_t rows) const noexcept { return rows - rows % queue_rows(); }
  // A logical call whose rows this owner projects from its physical rows (a
  // bare ensemble projects inside its finaliser).
  bool projects(bool logical) const noexcept {
    return logical && logical_count && !(ensemble && !osd && !lsd);
  }
  // The per-shot hand-off kernels' width: a batch-one call has the device to
  // itself and runs at the repair owner's one-shot width.
  int handoff_threads(size_t shots) const noexcept {
    return shots == 1 && (osd || lsd) ? (osd ? osd->one_shot_threads() : lsd->one_shot_threads()) : 128;
  }
  struct RepairBatch {
    RepairBatchPlan plan;
    Buffer<T> llrs;
    // row_active: a four-row hand-off's per-ring-row solve marks.
    Buffer<uint8_t> targets, output, logical, satisfied, row_active;
    Buffer<unsigned long long> ids, tail, original_base;
    PinnedBuffer<unsigned long long> host_base;
    ResultStaging host;
    // Flushes run here, beside later BP chunks; flight counts the rows of the
    // one launched, uncollected flush. None is in flight outside a joined call:
    // every joined call ends in a final flush or the poison path.
    Stream stream;
    size_t head = 0, pending = 0, flushes = 0, peak_pending = 0, flight = 0;
    bool poisoned = false;
    size_t bytes() const noexcept {
      return llrs.bytes() + targets.bytes() + output.bytes() +
          logical.bytes() + satisfied.bytes() + row_active.bytes() + ids.bytes() + tail.bytes() +
          original_base.bytes();
    }
    size_t pinned_bytes() const noexcept { return host.bytes() + host_base.bytes(); }
  };
  std::unique_ptr<RepairBatch> repair_batch;
  // The gathered repair batch in force (zero: per-chunk repair). A planned one
  // may step down once, at its first queue growth (begin_repair_batch).
  size_t deferred_batch = 0;
  bool deferred_planned = false;
  // A planned queue serves the call at hand: at most its shots rounded up to
  // whole chunks, never below the batch already prepared (buffers and graphs
  // stay put across calls), within the batch in force. warm() plans for the
  // shots it is asked to warm (plan_shots), not the chunks it decodes. An
  // explicit batch keeps its size.
  size_t plan_shots = 0;
  size_t call_batch(size_t shots, size_t at_chunk, size_t cap) const {
    if (!deferred_planned || !cap) return cap;
    shots = std::max(shots, plan_shots);
    // In queue rows: a further-row hand-off's batch holds whole quadruples, at
    // the call's size and under any cap a halving left.
    const size_t call = std::min<size_t>(whole_rows(65535),
        checked_product((shots + at_chunk - 1) / at_chunk, at_chunk * queue_rows()));
    const size_t prepared = repair_batch ? repair_batch->plan.batch : 0;
    return std::min(whole_rows(cap), std::max(call, prepared));
  }
  size_t call_batch(size_t shots) const { return call_batch(shots, chunk(), deferred_batch); }
  // Only a call of more shots than its batch launches a flush while later
  // chunks still gather, so only its ring holds the extra batch. A ring once
  // prepared so keeps it for that batch: captured gathers hold its row count.
  bool call_overlaps(size_t shots, size_t batch) const {
    return std::max(shots, plan_shots) * queue_rows() > batch ||
        (repair_batch && repair_batch->plan.batch == batch && repair_batch->plan.overlap);
  }
  std::vector<T> host_posterior;
  std::vector<uint8_t> host_success, host_satisfied;
  ChunkStream io{true};
  bool stream_reserved = false;
  size_t capacity_shots = 0, device_capacity_shots = 0,
         immediate_capacity_shots = 0;
  // The largest prepare_device (a composing window's) since the last release_workspace.
  size_t prepared_shots = 0;
  size_t workspace_generation = 0;
  std::vector<int> host_iterations, host_selected;
  size_t invocations = 0;
  std::unique_ptr<WorkCounters> host_work;
  bool host_work_available = true;
  struct GraphEntry : CudaGraph {
    size_t shots = 0, age = 0;
    bool logical = false, streamed = false, deferred = false;
    size_t slot = 0;
    void clear() noexcept { CudaGraph::clear(); *this = {}; }
  };
  std::array<GraphEntry, 8> graphs{};
  struct ResidentState {
    Buffer<uint8_t> metadata;
    ResultStaging host{true};
    Buffer<unsigned> invalid;
    ResultStaging host_invalid{true};
    Event ready, completed;
    struct Entry {
      GraphEntry graph;
      std::uintptr_t input = 0, output = 0;
      bool defer_validation = false;
    } entries[2];
    void clear() noexcept { for (auto& entry : entries) entry.graph.clear(); }
    ~ResidentState() { clear(); }
  };
  std::unique_ptr<ResidentState> resident;
  // Four keys (a full chunk and a tail, each with and without the logical
  // projection) is one transport slot's working set. The slot is part of the
  // key, so the streamed transport's two slots need twice as many: a cache
  // sized for one slot evicts the entry the next chunk asks for, on every call.
  size_t graph_capacity() const noexcept {
    return stream_reserved ? graphs.size() : graphs.size() / 2;
  }
  size_t graph_age = 0, graph_capture_count = 0;
  Impl(const PCM &source, const std::vector<T> &channel,
       const PipelineOptions<T> &config, const PCM *logical,
       const std::vector<T> *probabilities, const std::vector<double> *quantization_llrs,
       const std::vector<double> *refine_probabilities, bool automatic_cohort)
      : options(config), pcm(source.check_count, source.bit_count,
                             source.csr_ptr, source.csr_ind) {
    resolve_repair_fraction(options);
    if ((quantization_llrs || refine_probabilities) && (options.standalone || !options.members.empty() ||
                                                        options.gpu.message_bits == 0))
      throw std::invalid_argument("double quantization priors require a direct integer BP path");
    if (refine_probabilities && refine_probabilities->size() != size_t(source.bit_count))
      throw std::invalid_argument("refinement probabilities must hold one value per column");
    // Integer BP quantises the double master.
    const auto* bp_master = quantization_llrs;
    if (!options.gpu.chunk_shots)
      throw std::invalid_argument("CUDA chunk_shots must be positive");
    if (options.gpu.cooperative_threads < 32 || options.gpu.cooperative_threads > 1024 ||
        options.gpu.cooperative_threads % 32)
      throw std::invalid_argument("CUDA cooperative_threads must be a warp multiple in [32,1024]");
    if (channel.size() != size_t(pcm.bit_count))
      throw std::invalid_argument("channel_llrs length must match bit_count");
    for (T v : channel)
      if (!std::isfinite(v))
        throw std::invalid_argument("channel_llrs must be finite");
    if (options.standalone && options.repair == Repair::None)
      throw std::invalid_argument(
          "standalone CUDA decoder requires a repair family");
    if (options.standalone && options.gpu.message_bits != 0)
      throw std::invalid_argument("standalone CUDA repair uses floating LLRs");
    if (options.repair != Repair::None && options.repair != Repair::Osd &&
        options.repair != Repair::Lsd)
      throw std::invalid_argument("invalid CUDA repair family");
    if ((options.gpu.member_refill_slots || options.gpu.member_threads) &&
        (options.standalone || options.members.empty()))
      throw std::invalid_argument("ensemble execution controls require an ensemble pipeline");
    if (!options.gpu.lsd_overflow_slots || options.gpu.lsd_overflow_slots > 65535 ||
        (options.gpu.lsd_overflow_slots != 1 && !options.gpu.lsd_local_columns))
      throw std::invalid_argument("lsd_overflow_slots must be in [1,65535] and requires compact LSD");
    if (options.gpu.lsd_local_rows && !options.gpu.lsd_local_columns)
      throw std::invalid_argument("lsd_local_rows requires local columns");
    if (options.gpu.lsd_local_columns && options.repair != Repair::Lsd)
      throw std::invalid_argument("lsd_local_columns requires LSD");
    if (options.llr_history != LlrHistoryMode::Final && options.llr_history != LlrHistoryMode::RoundMinimum)
      throw std::invalid_argument("llr_history must be Final or RoundMinimum");
    // An ensemble stage one keeps its failure members' planes (SerialScheduleEnsembleGpu::prepare_history,
    // which refuses what the CPU twin refuses); a direct one its own.
    if (options.llr_history == LlrHistoryMode::RoundMinimum &&
        (options.standalone || options.repair == Repair::None ||
         (options.members.empty() && options.bp.check_update == BpCheckUpdate::ProductSumProbabilityRatios)))
      throw std::invalid_argument("llr_history RoundMinimum needs a BP+OSD or BP+LSD pipeline and a MinSum or "
                                  "ProductSum update (not ProductSumProbabilityRatios)");
    if (!options.standalone) {
      if (options.members.empty()) {
        bp = std::make_unique<BpDecoderGpu<T>>(
            pcm,
            probabilities && !bp_master
                ? BpChannelInput<T>::from_probabilities(*probabilities)
                : BpChannelInput<T>::from_llrs(channel),
            options.bp, options.gpu, options.serial_order.value_or(std::vector<int>{}),
            bp_master);
        if (options.llr_history == LlrHistoryMode::RoundMinimum) bp->prepare_history();
      } else {
        // An automatic cohort plans at the floor here, halved until one shot of the cohort fits
        // beside its I/O rows; its owner re-plans it at its limit (Pipeline, plan_whole_cohort).
        auto member_gpu = options.gpu;
        if (automatic_cohort) member_gpu.chunk_shots = kAutomaticChunkFloor;
        ensemble = std::make_unique<SerialScheduleEnsembleGpu<T>>(
            pcm, channel, options.members, options.bp, options.correction_limit,
            member_gpu,
            options.score_arithmetic, options.member_min_sum_normalizations,
            options.member_min_sum_offsets,
            options.convergence_check, 0, options.failure_aggregate,
            options.member_cutoff, automatic_cohort);
        if (options.llr_history == LlrHistoryMode::RoundMinimum) ensemble->prepare_history();
      }
    }
    // A nested owner's growth invalidates every launch captured over it (this
    // owner's graphs and, through the generation, a composing owner's).
    const auto before_growth = [](void* context) noexcept {
      auto& owner = *static_cast<Impl*>(context);
      ++owner.workspace_generation;
      owner.clear_graphs();
    };
    if (ensemble) ensemble->set_before_growth(before_growth, this);
    auto repair_gpu = options.gpu;
    // A further-row hand-off solves a chunk's 4S stacked rows in one launch
    // (its latency is the slowest solve), so the owner's chunk grows fourfold with it.
    repair_gpu.chunk_shots = std::max(repair_gpu.chunk_shots * queue_rows(), options.repair_batch_shots);
    if (options.repair == Repair::Lsd && options.lsd.bits_per_step == 1)
      repair_gpu.cooperative_threads = std::max(repair_gpu.cooperative_threads, kPipelineRepairThreads);
    repair_threads = repair_gpu.cooperative_threads;
    // The refinement's priors (osd_refine, lsd_refine), once: the channel probabilities where this owner was given
    // them, else its prior LLRs, as the CPU pipelines hand theirs over. An integer direct lane weighs the caller's
    // double probabilities as given (refine_probabilities, unclamped, as the
    // CPU integer lanes weigh theirs), else its double master prior.
    const auto refine_priors = [&] {
      if (refine_probabilities)
        return channel_detail::fixed_prior_weights_from_probs(std::span<const double>(*refine_probabilities));
      if (options.members.empty() && options.gpu.message_bits && !probabilities)
        return channel_detail::fixed_prior_weights(quantization_llrs ? *quantization_llrs
            : integer_master_channel(channel, false));
      return probabilities
          ? channel_detail::fixed_prior_weights_from_probs(std::span<const T>(*probabilities))
          : channel_detail::fixed_prior_weights(std::vector<double>(channel.begin(), channel.end()));
    };
    if (options.repair == Repair::Osd) {
      osd = std::make_unique<OsdDecoderGpu<T>>(pcm, options.osd, repair_gpu);
      if (options.osd.osd_refine > 0) osd->set_refine_priors(refine_priors(), {});
    }
    if (options.repair == Repair::Lsd) {
      lsd = std::make_unique<LsdDecoderGpu<T>>(pcm, options.lsd, repair_gpu);
      if (options.lsd.lsd_refine > 0) {
        lsd->set_refine_priors(refine_priors(), lsd_detail::refine_pipeline_constants(options.lsd.lsd_refine));
        if (options.members.size() > 1 && options.gpu.collect_statistics) {
          lsd->keep_refine_counts();
          refine_shots.reserve(repair_gpu.chunk_shots);
          refine_counted = true;
        }
      }
      lsd->fit_launch_to_count();
    }
    if (osd) osd->set_before_growth(before_growth, this);
    if (lsd) lsd->set_before_growth(before_growth, this);
    // With no repair owner the budget is inert; an omitted one
    // still reads back as the device's resolution.
    if (!osd && !lsd)
      inert_repair_budget = options.gpu.repair_workspace_budget_bytes == kRepairBudgetFromDevice
          ? RepairWorkspacePlan::device_budget(query_device_facts(options.gpu.device_id))
          : options.gpu.repair_workspace_budget_bytes;
    prior.upload(channel.data(), channel.size(), stream);
    // The caller's double master prior, else the one integer_master_channel
    // derives from this owner's own channel input.
    std::vector<double> master;
    if constexpr (std::is_same_v<T, float>)  // integer messages run on float32 only
    if (bp && options.gpu.message_bits && (osd || lsd) && pcm.bit_count) {
      if (!quantization_llrs)
        master = integer_master_channel(probabilities ? *probabilities : channel, probabilities != nullptr);
      const auto& source = quantization_llrs ? *quantization_llrs : master;
      // The repair stage restores the prior in T: a master beyond T's range has no finite repair input.
      for (double value : source)
        if (!(std::fabs(value) <= double(std::numeric_limits<T>::max())))
          throw std::invalid_argument("channel LLR values must be finite in the repair stage's float32 "
                                      "precision (|LLR| <= 3.4e38)");
      prior_residual.upload(source.data(), source.size(), stream);
      prepare_prior_residual<<<(pcm.bit_count + 127) / 128, 128, 0, stream>>>(
          bp->device_plan(), nullptr, prior_residual.data(), pcm.bit_count);
      check(cudaGetLastError(), "integer repair prior restoration");
    }
    if (logical) {
      PCM copy(logical->check_count, logical->bit_count, logical->csr_ptr,
               logical->csr_ind);
      if (copy.bit_count != pcm.bit_count)
        throw std::invalid_argument("logical observables bit_count mismatch");
      logical_present = true;
      logical_count = copy.check_count;
      logical_ptr.upload(copy.csr_ptr.data(), copy.csr_ptr.size(), stream);
      logical_ind.upload(copy.csr_ind.data(), copy.csr_ind.size(), stream);
      stream.synchronize();
    }
    stream.synchronize();
    inference = pipeline_inference_record(pcm, channel, options, logical,
                                          probabilities, quantization_llrs, refine_probabilities);
    if (bp) inference.set("effective_order", bp->effective_order_fingerprint());
    if (ensemble) {
      const auto orders = ensemble->effective_order_fingerprints();
      for (size_t i = 0; i < orders.size(); ++i)
        inference.set("member." + std::to_string(i) + ".effective_order", orders[i]);
    }
    if (options.gpu.collect_statistics) host_work = std::make_unique<WorkCounters>();
  }
  ~Impl() {
    io.drain(stream);
    clear_graphs();
  }
  void clear_graphs() noexcept {
    for (auto &entry : graphs) entry.clear();
    if (resident) resident->clear();
  }
  template<class Reserve>
  void visit_device_buffers(size_t shots, bool immediate, Reserve&& reserve) {
    const size_t bits = checked_product(shots, pcm.bit_count),
                 checks = checked_product(shots, pcm.check_count);
    if (shots > device_capacity_shots) {
      reserve(posterior, bits);
      if (round_history()) reserve(history, bits);
      reserve(success, shots);
      reserve(satisfaction, shots);
      reserve(iterations, shots);
      if (ensemble) reserve(selected, shots);
      if (osd || lsd) reserve(active, shots);
    }
    if (immediate && (osd || lsd) && restoration())
      reserve(restored_llrs, bits);
    if ((osd || lsd) && multiple_rows()) reserve(stacked_llrs, checked_product(queue_rows(), bits));
    if (immediate && (osd || lsd) && multiple_rows()) {
      reserve(stacked_syndromes, checked_product(queue_rows(), checks));
      reserve(stacked_active, checked_product(queue_rows(), shots));
      reserve(stacked_output, checked_product(queue_rows(), bits));
      reserve(stacked_ok, checked_product(queue_rows(), shots));
    }
  }
  void reserve_device(size_t shots, bool immediate = true) {
    const bool grow_device = shots > device_capacity_shots;
    if (!grow_device && (!immediate || shots <= immediate_capacity_shots)) return;
    const size_t bits = checked_product(shots, pcm.bit_count),
                 checks = checked_product(shots, pcm.check_count);
    const bool grow_handoff = immediate && (osd || lsd) &&
        ((restoration() && restored_llrs.capacity() < bits) ||
         (multiple_rows() &&
          (stacked_llrs.capacity() < queue_rows() * bits || stacked_syndromes.capacity() < queue_rows() * checks ||
           stacked_active.capacity() < queue_rows() * shots || stacked_output.capacity() < queue_rows() * bits ||
           stacked_ok.capacity() < queue_rows() * shots)));
    if (grow_device || grow_handoff) {
      // Invalidate borrowed graphs before any allocation can move, including
      // a reserve sequence that only partly succeeds and then throws.
      ++workspace_generation;
      clear_graphs();
      visit_device_buffers(shots, immediate, ReserveBuffers{});
    }
    // Commit capacities only after every requested allocation succeeds. An
    // immediate call records its own shape, so one that follows a deferred-first
    // warm still grows its hand-off storage.
    if (grow_device) device_capacity_shots = shots;
    if (immediate) immediate_capacity_shots = std::max(immediate_capacity_shots, shots);
  }
  // The chunk a joined host batch runs at: chunk_shots, halved for the
  // owner's lifetime whenever the device cannot hold a chunk of that size.
  size_t admitted_chunk = 0;
  size_t chunk() const noexcept { return admitted_chunk ? admitted_chunk : options.gpu.chunk_shots; }
  // An omitted chunk_shots (automatic): options.gpu.chunk_shots holds the owner's limit. A light
  // call (logical rows, no posteriors) runs at light_chunk (0: the limit), composed from memory
  // when the call is larger than any composed before; every other call publishes rows the host
  // copies out chunk by chunk, overlapped with the next chunk's device work, and runs at
  // heavy_chunk. An admission that steps a chunk down keeps it so for its kind of call.
  bool automatic = false;
  size_t composed_shots = 0, light_chunk = 0, heavy_chunk = kAutomaticChunkFloor;
  bool light(bool logical) const noexcept { return logical && !options.collect_posteriors; }
  size_t automatic_chunk(bool logical) const noexcept {
    return light(logical) ? (light_chunk ? light_chunk : options.gpu.chunk_shots)
                          : std::min(heavy_chunk, options.gpu.chunk_shots);
  }
  // The largest shape already admitted: every buffer is grow-only, so a call
  // it covers needs no preparation (a warm call costs one comparison).
  size_t admitted_shots = 0;
  bool admitted_streaming = false;
  // Joined automatic-budget preparation shares one growth allowance across
  // BP, transport, queued failures and solver scratch.
  // These readbacks are capacity decisions.
  size_t combined_repair_shots = 0, combined_queries = 0;
  size_t combined_free = 0, combined_allowance = 0, combined_peak = 0;
  struct HostPreparation {
    size_t chunk = 0, batch_cap = 0, repair_shots = 0, slots = 0;
    bool streaming = false, deferred = false;
    RepairBatchPlan queue;
  };
  HostPreparation host_shape(size_t shots, size_t at_chunk, size_t batch_cap) const {
    HostPreparation shape;
    shape.chunk = at_chunk; shape.batch_cap = batch_cap;
    shape.streaming = options.gpu.stream_chunks && shots > at_chunk;
    shape.deferred = batch_cap && shots > at_chunk;
    // A resolved 'both' solves four stacked rows a shot, the owner's fourfold chunk.
    shape.repair_shots = shape.deferred ? call_batch(shots, at_chunk, batch_cap)
        : std::min(shots, at_chunk) * queue_rows();
    shape.slots = std::min(shape.repair_shots, osd ? osd->worker_slot_limit() : lsd->worker_slot_limit());
    if (shape.deferred)
      shape.queue = RepairBatchPlan::make(shape.repair_shots, at_chunk * queue_rows(), shape.streaming ? 2 : 1,
          pcm.check_count, pcm.bit_count, logical_count, sizeof(T), options.gpu.use_cuda_graph,
          call_overlaps(shots, shape.repair_shots));
    return shape;
  }
  bool queue_ready(const HostPreparation& shape) const noexcept {
    if (!shape.deferred) return true;
    if (!repair_batch) return false;
    const auto& a = repair_batch->plan;
    const auto& b = shape.queue;
    return a.rows == b.rows && a.batch == b.batch &&
           a.device_bytes == b.device_bytes && a.pinned_bytes == b.pinned_bytes;
  }
  void append_stage_one_workspace(BufferPlan& plan, size_t count, bool streaming, bool immediate) {
    visit_device_buffers(count, immediate, plan);
    const auto transport = std::max(count, capacity_shots);
    plan(output, checked_product(transport, pcm.bit_count));
    plan(logical_output, checked_product(transport, logical_count));
    const auto layout = result_layout<T>(transport, options.collect_posteriors ? pcm.bit_count : 0,
        std::max(pcm.bit_count, logical_count), options.gpu.collect_statistics);
    io.visit_device_buffers(checked_product(transport, pcm.check_count), layout.bytes, streaming || stream_reserved, plan);
    if (bp) bp->append_workspace(plan, count);
    else if (ensemble) ensemble->append_workspace(plan, count);
  }
  // BP alone is faster the more shots it launches: its limit is the most that fit 2 GiB, at least 8,192.
  static constexpr size_t kFewestAlone = 8192;
  void limit_stage_one_chunk() {
    constexpr size_t bytes = size_t(2) << 30;
    for (size_t& limit = options.gpu.chunk_shots; limit > kFewestAlone; limit = std::max(kFewestAlone, (limit + 1) / 2)) {
      BufferPlan plan;
      append_stage_one_workspace(plan, limit, options.gpu.stream_chunks, true);
      if (plan.block_bytes() <= bytes) return;
    }
  }
  void append_host_workspace(BufferPlan& plan, const HostPreparation& shape, size_t shots) {
    append_stage_one_workspace(plan, std::min(shots, shape.chunk), shape.streaming, !shape.deferred);
    if (shape.deferred) visit_queue_buffers(*repair_batch, shape.queue, shape.streaming, plan);
    if (osd) osd->append_workspace(plan, shape.repair_shots, shape.slots);
    else lsd->append_workspace(plan, shape.repair_shots, shape.slots);
  }
  void invalidate_preparation() noexcept {
    clear_graphs(); ++workspace_generation;
    admitted_shots = capacity_shots = device_capacity_shots = immediate_capacity_shots = 0;
    combined_repair_shots = 0;
    admitted_streaming = stream_reserved = false;
    if (repair_batch) repair_batch->plan = {};
  }
  void admit_host_workspace(size_t shots) {
    // Explicit repair budgets keep the solver's own headroom policy. A standalone
    // repair joins with its transport alone (it has no front end).
    if (!shots || (!osd && !lsd) ||
        options.gpu.repair_workspace_budget_bytes != kRepairBudgetFromDevice) return;
    auto shape = host_shape(shots, chunk(), deferred_batch);
    const auto ready_count = std::min(shots, shape.chunk);
    if (ready_count <= admitted_shots && shape.repair_shots <= combined_repair_shots &&
        (!shape.streaming || admitted_streaming) &&
        (shape.deferred || ready_count <= immediate_capacity_shots) && queue_ready(shape)) return;
    if (shape.batch_cap && !repair_batch) repair_batch = std::make_unique<RepairBatch>();
    size_t free = 0, total = 0, allowance = 0;
    bool priced = false;
    for (;;) {
      BufferPlan requests;
      append_host_workspace(requests, shape, shots);
      if (requests.peak_bytes() && !priced) {
        check(cudaMemGetInfo(&free, &total), "CUDA combined pipeline admission");
        ++combined_queries;
        // Retain the device reserve and any explicitly requested headroom.
        const auto floor = options.gpu.repair_device_headroom_bytes;
        allowance = std::min(RepairGrowthPlan::device_allowance(free, total),
                             free > floor ? free - floor : 0);
        priced = true;
      }
      if (requests.peak_bytes() > allowance) {
        // Keep the BP chunk when possible: repair workers refill failed shots,
        // so lower their resident count before shrinking the stage-one grid.
        size_t lo = 0, hi = shape.slots - 1;
        while (lo < hi) {
          const auto mid = lo + (hi - lo + 1) / 2;
          auto candidate = shape; candidate.slots = mid;
          BufferPlan price; append_host_workspace(price, candidate, shots);
          if (price.peak_bytes() <= allowance) lo = mid; else hi = mid - 1;
        }
        if (lo) { shape.slots = lo; continue; }
        if (shape.deferred && deferred_planned) {
          // Halved while two chunks' queue rows remain, else released.
          const auto smaller = whole_rows(shape.repair_shots / 2);
          shape = host_shape(shots, shape.chunk, smaller >= 2 * shape.chunk * queue_rows() ? smaller : 0);
        } else if (std::min(shots, shape.chunk) > 1) {
          shape = host_shape(shots, std::min(shots, shape.chunk) / 2, shape.batch_cap);
        } else throw std::invalid_argument("CUDA pipeline workspace cannot fit one shot within its device allowance");
        continue;
      }
      clear_graphs(); ++workspace_generation;
      const auto discard = [&] {
        requests.rollback();
        invalidate_preparation();
      };
      try {
        requests.reserve();
        const auto count = std::min(shots, shape.chunk);
        reserve(count, shape.streaming, !shape.deferred);
        if (bp) bp->prepare_device(count); else if (ensemble) ensemble->prepare_device(count);
        if (shape.deferred) {
          const auto base_slots = options.gpu.use_cuda_graph ? size_t(shape.streaming ? 2 : 1) : 0;
          repair_batch->host_base.reserve(base_slots);
          repair_batch->host.reserve(shape.queue.pinned_bytes - base_slots * sizeof(unsigned long long));
        }
        if (osd) osd->restrict_workspace(shape.repair_shots, shape.slots);
        else lsd->restrict_workspace(shape.repair_shots, shape.slots);
        requests.commit();
        if (shape.chunk < chunk()) admitted_chunk = shape.chunk;
        deferred_batch = shape.batch_cap;
        if (shape.deferred) repair_batch->plan = shape.queue;
        else if (!deferred_batch) repair_batch.reset();
        admitted_shots = std::max(admitted_shots, count);
        admitted_streaming |= shape.streaming;
        combined_repair_shots = std::max(combined_repair_shots, shape.repair_shots);
        if (priced) { combined_free = free; combined_allowance = allowance; combined_peak = requests.peak_bytes(); }
        return;
      } catch (const std::bad_alloc&) {
        discard();
        if (std::min(shots, shape.chunk) <= 1) throw;
      } catch (const CudaError& error) {
        discard();
        if (error.code() != cudaErrorMemoryAllocation) throw;
        clear_refused_allocation();
        if (std::min(shots, shape.chunk) <= 1) throw;
      } catch (...) { discard(); throw; }
      // Another owner can consume memory after the snapshot. Release every
      // successful growth before retrying against a new snapshot and chunk.
      shape = host_shape(shots, std::min(shots, shape.chunk) / 2, shape.batch_cap);
      priced = false;
    }
  }
  // Prepare every stage for one chunk before the transport starts, where an
  // allocation failure is recoverable: halve the chunk and try again, down to
  // one shot. Roll back successful device growth from each failed attempt;
  // successful preparation and pinned transport remain grow-only.
  void admit_chunk(size_t shots, bool streaming, bool immediate) {
    for (;;) {
      const size_t count = std::min(shots, chunk());
      // Deferred admission can exceed the immediate hand-off capacity: a
      // subsequent single shot prepares only one row, not the whole chunk.
      if (count <= admitted_shots && (!streaming || admitted_streaming) &&
          (!immediate || count <= immediate_capacity_shots))
        return;
      std::exception_ptr failure;
      BufferPlan requests;
      const auto discard = [&] {
        invalidate_preparation();
        requests.rollback();
      };
      try {
        append_stage_one_workspace(requests, count, streaming, immediate);
        clear_graphs(); ++workspace_generation;
        requests.reserve();
        reserve(count, streaming, immediate);
        if (bp) bp->prepare_device(count);
        else if (ensemble) ensemble->prepare_device(count);
        requests.commit();
        admitted_shots = std::max(admitted_shots, count);
        admitted_streaming |= streaming;
        return;
      } catch (const std::bad_alloc&) {
        discard();
        failure = std::current_exception();
      } catch (const CudaError& error) {
        discard();
        if (error.code() != cudaErrorMemoryAllocation) throw;
        clear_refused_allocation();
        failure = std::current_exception();
      } catch (...) { discard(); throw; }
      if (count <= 1) std::rethrow_exception(failure);
      admitted_chunk = count / 2;
    }
  }
  // The automatic chunk, composed when a light call is larger than any composed before, or than
  // the chunk it was composed or stepped down to: from min(shots, limit), halving, the first chunk
  // whose priced growth (every stage, transport and a planned gathered queue as
  // admit_host_workspace prices them, the stage one alone without a repair stage) fits
  // RepairGrowthPlan::device_allowance, never below kAutomaticChunkFloor nor the shots already
  // admitted. A planned queue follows the chunk as it would a named one; the admissions after
  // this one then hold or step down that chunk exactly as they do a named one.
  void compose_automatic_chunk(size_t shots, bool logical) {
    if (!automatic) return;
    const bool gathers = deferred_planned && !options.standalone && (osd || lsd);
    const auto use = [&] {
      const size_t before = chunk();
      admitted_chunk = automatic_chunk(logical);
      // planned_batch takes the chunk in shots and returns failed-shot queue rows (repair_batch.hpp).
      if (gathers && chunk() != before) deferred_batch = RepairBatchPlan::planned_batch(chunk());
    };
    if (!light(logical) || (shots <= composed_shots && !(light_chunk && shots > light_chunk))) return use();
    const size_t top = std::min(shots, options.gpu.chunk_shots);
    const auto price = [&](size_t at) {
      BufferPlan plan;
      if (osd || lsd) {
        const auto shape = host_shape(shots, at,
            gathers ? (at > 1 ? RepairBatchPlan::planned_batch(at) : 0) : deferred_batch);
        if (shape.deferred && !repair_batch) repair_batch = std::make_unique<RepairBatch>();
        append_host_workspace(plan, shape, shots);
      } else {
        append_stage_one_workspace(plan, std::min(shots, at), options.gpu.stream_chunks && shots > at, true);
      }
      return plan.peak_bytes();
    };
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "CUDA automatic chunk");
    const size_t floor = std::max(std::min(top, kAutomaticChunkFloor), std::min(top, admitted_shots));
    const auto budget = RepairGrowthPlan::device_allowance(free, total);
    size_t at = top;
    while (at > floor && price(at) > budget) at = std::max(floor, (at + 1) / 2);
    light_chunk = at < top ? at : 0;
    composed_shots = shots;
    use();
  }
  // After a call's admissions: a chunk they stepped down stays so for its kind of call.
  void keep_automatic_chunk(bool logical) noexcept {
    if (!automatic || chunk() >= automatic_chunk(logical)) return;
    (light(logical) ? light_chunk : heavy_chunk) = chunk();
  }
  void reserve(size_t shots, bool streaming, bool immediate = true) {
    const bool held = shots <= capacity_shots && (!streaming || stream_reserved);
    const size_t grown = std::max(shots, capacity_shots);
    // The pinned transport (input and result per slot) is priced against the
    // host's headroom before anything grows: a fresh block is allocated before
    // the one it replaces is freed, so each growing block counts whole. A
    // refusal is a std::bad_alloc, so a joined call halves its chunk.
    if (!held) {
      const size_t input = checked_product(grown, pcm.check_count);
      const size_t result = result_layout<T>(grown, options.collect_posteriors ? pcm.bit_count : 0,
          std::max(pcm.bit_count, logical_count), options.gpu.collect_statistics).bytes;
      size_t pinned = 0;
      for (size_t i = 0; i < (streaming || stream_reserved ? 2U : 1U); ++i) {
        if (input > io.slots[i].pinned_input.bytes()) pinned = runtime::saturating_sum(pinned, input);
        if (result > io.slots[i].pinned_result.bytes()) pinned = runtime::saturating_sum(pinned, result);
      }
      runtime::require_host_growth("this CUDA call's pinned transport", pinned, grown,
                                   pinned / std::max<size_t>(grown, 1));
    }
    // Immediate handoff storage may still be cold when a prior deferred call
    // already prepared the common and host capacity for this shape.
    reserve_device(shots, immediate);
    if (held) return;
    shots = grown;
    // A composing device owner needs no pinned buffers or private I/O copies.
    clear_graphs();
    const size_t checks = checked_product(shots, pcm.check_count);
    output.reserve(checked_product(shots, pcm.bit_count));
    logical_output.reserve(checked_product(shots, logical_count));
    const auto layout = result_layout<T>(shots, options.collect_posteriors ? pcm.bit_count : 0,
                                         std::max(pcm.bit_count, logical_count), options.gpu.collect_statistics);
    // A second slot once reserved grows with the first: a later streamed call at a chunk the
    // first slot already holds finds it as large (an automatic chunk can step down and back up).
    io.reserve(checks, layout.bytes, streaming || stream_reserved);
    stream_reserved |= streaming;
    capacity_shots = shots;
  }
  template<class Reserve>
  void visit_queue_buffers(RepairBatch& q, const RepairBatchPlan& plan,
                           bool streaming, Reserve&& reserve) {
    reserve(q.llrs, checked_product(plan.rows, pcm.bit_count));
    reserve(q.targets, checked_product(plan.rows, pcm.check_count));
    reserve(q.ids, plan.rows);
    reserve(q.tail, 1);
    reserve(q.output, checked_product(plan.batch, pcm.bit_count));
    reserve(q.logical, checked_product(plan.batch, logical_count));
    reserve(q.satisfied, plan.batch);
    reserve(q.original_base, options.gpu.use_cuda_graph ? size_t(streaming ? 2 : 1) : 0);
    if (multiple_rows()) reserve(q.row_active, plan.rows);
  }
  // Prepares the gathered queue for this call and returns true. A planned
  // batch is sized for the call (call_batch) and takes at most the device
  // allowance at its first growth: it halves (never below two chunks' queue
  // rows) until that growth fits, else the owner repairs per chunk from then
  // on and this returns false. An explicit batch is never resized.
  bool begin_repair_batch(bool streaming, size_t shots) {
    const auto plan_for = [&](size_t batch) {
      return RepairBatchPlan::make(batch, chunk() * queue_rows(), streaming ? 2 : 1, pcm.check_count,
          pcm.bit_count, logical_count, sizeof(T), options.gpu.use_cuda_graph,
          call_overlaps(shots, batch));
    };
    auto plan = plan_for(call_batch(shots));
    // Checked geometry/total bytes precede allocation. Nothing grows while a
    // transport job or gathered row is live; a later call resets this queue.
    if (!repair_batch) repair_batch = std::make_unique<RepairBatch>();
    auto& q = *repair_batch;
    const bool prepare = q.plan.rows != plan.rows || q.plan.batch != plan.batch ||
        q.plan.device_bytes != plan.device_bytes || q.plan.pinned_bytes != plan.pinned_bytes;
    if (prepare) {
      // Invalidate before stage-one or queue preparation can move an address,
      // including a partial failed allocation sequence. A committed identical
      // queue plan needs no queue/stage-one preflight and keeps both graph
      // caches intact; independent solver policy preparation remains below.
      clear_graphs();
      ++workspace_generation;
      const size_t base_slots = options.gpu.use_cuda_graph ? (streaming ? 2 : 1) : 0;
      const auto reserve_host = [&] {
        q.host_base.reserve(base_slots);
        q.host.reserve(plan.pinned_bytes - base_slots * sizeof(unsigned long long));
      };
      const auto reserve_device = [&] {
        visit_queue_buffers(q, plan, streaming, ReserveBuffers{});
      };
      const auto growth = [&] {
        BufferPlan requests;
        visit_queue_buffers(q, plan, streaming, requests);
        return requests.peak_bytes();
      };
      if (deferred_planned) {
        // Stage-one state for a full chunk is already live (admit_chunk). An
        // explicit headroom floor, when also given, still applies. A planned
        // queue the device cannot hold is released; the owner then repairs
        // per chunk, as it would without a queue.
        const auto drop = [&] {
          deferred_batch = 0;
          repair_batch.reset();
          return false;
        };
        for (size_t peak = growth(); peak; peak = growth()) {
          size_t free = 0, total = 0;
          check(cudaMemGetInfo(&free, &total), "CUDA planned repair queue admission");
          const auto floor = options.gpu.repair_device_headroom_bytes;
          if (peak <= std::min(RepairGrowthPlan::device_allowance(free, total), free > floor ? free - floor : 0)) break;
          if (deferred_batch / 2 < 2 * chunk() * queue_rows()) return drop();
          deferred_batch = whole_rows(deferred_batch / 2);
          plan = plan_for(call_batch(shots));
        }
        try {
          reserve_device();
          reserve_host();
        } catch (const std::bad_alloc&) {
          return drop();
        } catch (const CudaError& error) {
          if (error.code() != cudaErrorMemoryAllocation) throw;
          clear_refused_allocation();
          return drop();
        }
      } else if (options.gpu.repair_device_headroom_bytes) {
        // Make all stage-one scratch for a full BP chunk live before pricing
        // the deferred queue. Ensemble preparation owns cohort state; only its
        // M1 bypass (any format) prepares the underlying direct BP owner.
        if (bp) bp->prepare_device(chunk());
        else ensemble->prepare_device(chunk());
        // Pinned staging precedes the free-memory snapshot. It is part of the
        // fixed queue shape but not the device Buffer replacement peak.
        reserve_host();
        if (const auto peak = growth()) {
          size_t free = 0, total = 0;
          check(cudaMemGetInfo(&free, &total), "CUDA deferred repair queue admission");
          const auto floor = options.gpu.repair_device_headroom_bytes;
          const auto available = free > floor ? free - floor : 0;
          if (peak > available)
            throw std::invalid_argument(
                "CUDA repair_device_headroom_bytes cannot fit deferred repair queue growth");
        }
        reserve_device();
      } else {
        // Preserve the default-zero cold allocation order.
        reserve_device();
        reserve_host();
      }
    }
    // With headroom enabled, solver admission observes the now-live stage-one
    // and queue payloads. Keep this call outside queue-shape preparation: an
    // LSD policy setter can require new solver scratch without changing the
    // queue plan, and the solver itself skips queries when fully warm.
    if (osd) osd->prepare_device(plan.batch); else lsd->prepare_device(plan.batch);
    // The plan is the readiness marker: publish it only after every nested
    // preparation and queue reserve succeeds.
    if (prepare) q.plan = plan;
    q.head = q.pending = q.flight = 0;
    q.poisoned = false;
    check(cudaMemsetAsync(q.tail.data(), 0, sizeof(unsigned long long), stream), "reset gathered repair tail");
    return true;
  }
  void flush_repair_batch(bool final, bool logical, const HostBatch& batch, bool& failed) {
    auto& q = *repair_batch;
    const size_t width = batch.width;
    // An enqueue/join failure has an uncertain device completion point. Never
    // retry that solve from the transport's best-effort error-drain callbacks.
    if (q.poisoned) return;
    // Scatter the joined flush. Count before the scatter, so an exception
    // cannot repeat an accepted solve.
    const auto collect = [&] {
      const size_t count = std::exchange(q.flight, 0);
      if (!count) return;
      ++q.flushes;
      // A further-row hand-off counted its solves (1 to 4 a shot) at publication.
      if (!multiple_rows()) invocations += count;
      const size_t id_bytes = count * sizeof(unsigned long long);
      const auto* packed = q.host.data();
      for (size_t row = 0; row < count; ++row) {
        unsigned long long original;
        std::memcpy(&original, packed + row * sizeof(original), sizeof(original));
        if (original >= host_satisfied.size())
          throw std::runtime_error("gathered CUDA repair shot ID is out of range");
        const size_t shot = size_t(original);
        host_satisfied[shot] = packed[id_bytes + row];
        failed |= !host_satisfied[shot];
        batch.publish(packed + id_bytes + count + row * width, shot, 1);
      }
    };
    try {
      while (q.pending && (final || q.pending >= q.plan.batch)) {
        const size_t count = std::min(q.pending, q.plan.batch), head = q.head;
        // Join the previous flush: this one reuses its result buffers, and
        // its host scatter (collect) overlaps this solve.
        q.stream.synchronize();
        // Capacity is a multiple of batch; only the terminal flush is partial.
        // Repair admission prices/fills the same bounded workers.
        // A queued quadruple's rows are adjacent: one shot.
        if (refine_counted)
          lsd->set_refine_shots(multiple_rows() ? refine_shot_words(count / queue_rows(), q.stream) : nullptr,
                                int(queue_rows()), 0);
        const auto solve = [&](auto& solver) {
          solver.solve_device(pcm.check_count ? q.targets.data() + head * pcm.check_count : q.targets.data(),
              pcm.bit_count ? q.llrs.data() + head * pcm.bit_count : q.llrs.data(), q.output.data(), q.satisfied.data(),
              count, pcm.bit_count, q.stream, multiple_rows() ? q.row_active.data() + head : nullptr);
        };
        if (osd) solve(*osd); else solve(*lsd);
        // A queued quadruple keeps its cheapest solve in each of its rows.
        if (multiple_rows())
          ensemble->pick_cheaper_device(q.output.data(), q.satisfied.data(), q.output.data(),
              q.satisfied.data(), q.row_active.data() + head, count / queue_rows(), q.stream, true);
        if (logical && logical_count)
          project<<<count, 128, 0, q.stream>>>(q.output.data(), q.logical.data(),
              logical_ptr.data(), logical_ind.data(), pcm.bit_count, logical_count);
        check(cudaGetLastError(), "gathered CUDA repair launch");
        q.head = (head + count) % q.plan.rows;
        q.pending -= count;
        collect();
        // The single pinned staging block is refilled only after that scatter.
        const size_t id_bytes = count * sizeof(unsigned long long);
        auto* packed = q.host.data();
        check(cudaMemcpyAsync(packed, q.ids.data() + head, id_bytes,
                              cudaMemcpyDeviceToHost, q.stream), "download repaired shot IDs");
        check(cudaMemcpyAsync(packed + id_bytes, q.satisfied.data(), count,
                              cudaMemcpyDeviceToHost, q.stream), "download gathered satisfaction");
        if (width)
          check(cudaMemcpyAsync(packed + id_bytes + count,
                                logical ? q.logical.data() : q.output.data(), count * width,
                                cudaMemcpyDeviceToHost, q.stream), "download gathered correction");
        q.flight = count;
      }
      if (final) {
        q.stream.synchronize();
        collect();
      }
    } catch (...) {
      q.poisoned = true;
      // A launched flush whose copies completed is published before the
      // failure propagates, as every earlier accepted row is.
      if (q.flight && cudaStreamSynchronize(q.stream) == cudaSuccess)
        try { collect(); } catch (...) {}
      q.flight = 0;
      (void)cudaStreamSynchronize(q.stream);
      (void)cudaStreamSynchronize(stream);
      throw;
    }
  }
  void run_device(size_t shots, bool logical, const uint8_t *input_data,
                  uint8_t *output_data, uint8_t *satisfaction_data,
                  cudaStream_t execution_stream, uint8_t* resident_logical = nullptr,
                  bool deferred = false, size_t first = 0,
                  const unsigned long long* original_base = nullptr,
                  unsigned long long* solves = nullptr) {
    auto* logical_target = resident_logical ? resident_logical : logical_output.data();
    try {
      if (bp) {
        bp->decode_device(input_data, output_data, posterior.data(),
                          success.data(), iterations.data(), shots, execution_stream,
                          round_history() ? history.data() : nullptr);
      } else if (ensemble) {
        const bool direct_logical = logical && !osd && !lsd;
        // Without posterior export, repair reads only failed shots' aggregates:
        // a winner's posterior is not copied (winner_posteriors).
        ensemble->decode_device(input_data,
                                direct_logical ? logical_target : output_data,
                                (options.collect_posteriors || osd || lsd) ? posterior.data() : nullptr,
                                success.data(), iterations.data(), selected.data(), shots, execution_stream,
                                direct_logical ? logical_ptr.data() : nullptr,
                                direct_logical ? logical_ind.data() : nullptr,
                                direct_logical ? logical_count : 0,
                                (osd || lsd) && multiple_rows() ? stacked_llrs.data() + shots * size_t(pcm.bit_count) : nullptr,
                                nullptr,
                                options.collect_posteriors);
      } else
        initialise_standalone<<<shots, 128, 0, execution_stream>>>(
            prior.data(), posterior.data(), success.data(), iterations.data(),
            pcm.bit_count, shots);
    } catch (...) {
      // Outer capacity may have committed before nested scratch allocation
      // failed. A smaller successful call must not hide that pending growth.
      invalidate_preparation();
      throw;
    }
    if (osd || lsd) {
      const int threads = handoff_threads(shots);
      // The row a failed shot hands over: its round-minimum plane, or the
      // final posterior, which the published posteriors keep either way.
      T* const handoff = round_history() ? history.data() : posterior.data();
      // An ensemble's aggregate row; direct BP and a one-member ensemble (its
      // direct bypass) hand over BP's own row.
      const bool aggregate_row = ensemble && options.members.size() > 1;
      if (deferred) {
        auto& q = *repair_batch;
        auto prepare = [&](auto base) {
          prepare_deferred_repair<<<shots, 128, 0, execution_stream>>>(
              input_data, handoff, restoration(), success.data(),
              active.data(), satisfaction_data, q.targets.data(), q.llrs.data(),
              q.ids.data(), q.tail.data(), q.plan.rows, base, pcm.check_count, pcm.bit_count,
              aggregate_row, ensemble ? ensemble->device_error() : nullptr,
              handoff_bound(), multiple_rows() ? stacked_llrs.data() + shots * size_t(pcm.bit_count) : nullptr,
              multiple_rows() ? q.row_active.data() : nullptr);
        };
        if (original_base) prepare(original_base);
        else prepare(first);
      } else {
        // A resolved 'both' stacks four rows a shot in `stacked_llrs` (prepare_repair),
        // solve all 4S rows in one call, and keep the cheapest solve per shot.
        const bool stack_rows = multiple_rows();
        const auto hand_off = [&](auto kernel, auto... count) {
          kernel<<<shots, threads, 0, execution_stream>>>(
              input_data, handoff, restoration(), success.data(),
              active.data(), satisfaction_data, restored_llrs.data(),
              pcm.check_count, pcm.bit_count,
              aggregate_row, ensemble ? ensemble->device_error() : nullptr,
              handoff_bound(), stack_rows ? stacked_llrs.data() : nullptr,
              stack_rows ? stacked_syndromes.data() : nullptr, stack_rows ? stacked_active.data() : nullptr,
              count...);
        };
        if (solves) hand_off(prepare_repair<T, unsigned long long>, solves);
        else hand_off(prepare_repair<T>);
        const auto *repair_llrs = restoration() ? restored_llrs.data() : handoff;
        // Compile one launch contract against the concrete family policy.
        // Selection occurs once per chunk, outside every shot/edge loop.
        // A chunk's stacked rows i, shots + i, 2 shots + i and 3 shots + i are one shot.
        if (refine_counted)
          lsd->set_refine_shots(stack_rows ? refine_shot_words(shots, execution_stream) : nullptr, 1, int(shots));
        const auto solve = [&](auto& solver) {
          if (!stack_rows) {
            solver.solve_device(input_data, repair_llrs, output_data, satisfaction_data,
                shots, pcm.bit_count, execution_stream, active.data());
            return;
          }
          solver.solve_device(stacked_syndromes.data(), stacked_llrs.data(), stacked_output.data(), stacked_ok.data(),
              queue_rows() * shots, pcm.bit_count, execution_stream, stacked_active.data());
          ensemble->pick_cheaper_device(output_data, satisfaction_data, stacked_output.data(),
              stacked_ok.data(), stacked_active.data(), shots, execution_stream);
        };
        if (osd) solve(*osd); else solve(*lsd);
      }
    }
    if (!osd && !lsd && satisfaction_data != success.data())
      check(cudaMemcpyAsync(satisfaction_data, success.data(), shots,
                            cudaMemcpyDeviceToDevice, execution_stream),
            "copy device pipeline satisfaction");
    // A host call's pack_result projects its rows itself (compute_pack): only
    // a deferred call (the shots BP satisfied) and a resident one project here.
    if (projects(logical) && (deferred || resident_logical)) {
      if (deferred)
        project_successful<<<shots, 128, 0, execution_stream>>>(output_data, logical_target,
            success.data(), logical_ptr.data(), logical_ind.data(), pcm.bit_count, logical_count);
      else project<<<shots, handoff_threads(shots), 0, execution_stream>>>(output_data, logical_target,
                                         logical_ptr.data(), logical_ind.data(),
                                         pcm.bit_count, logical_count);
    }
    check(cudaGetLastError(), "CUDA pipeline launch");
  }
  template<bool Deferred = false>
  void compute_pack(size_t shots, bool logical, size_t index, size_t first = 0) {
    auto& slot = io.slots[index];
    run_device(shots, logical, slot.input.data(), output.data(),
               (osd || lsd) ? satisfaction.data() : success.data(), stream,
               nullptr, Deferred, first,
               Deferred && options.gpu.use_cuda_graph ? repair_batch->original_base.data() + index : nullptr);
    const size_t width = logical ? logical_count : pcm.bit_count;
    const size_t posterior_bits = options.collect_posteriors ? pcm.bit_count : 0;
    const auto layout = result_layout<T>(shots, posterior_bits, width, options.gpu.collect_statistics);
    const size_t work = std::max({shots, shots * posterior_bits, shots * width});
    // A logical call this owner projects is packed straight from its physical
    // rows (run_device leaves them to pack_result), one CTA a shot, at least as
    // wide as the projection would run alone (a batch-one call's whole device).
    const bool project_rows = !Deferred && projects(logical);
    const int threads = project_rows ? std::max(256, handoff_threads(shots)) : 256;
    const auto blocks = static_cast<unsigned>(std::min(size_t(65535),
        std::max((work + threads - 1) / threads, project_rows ? shots : size_t(0))));
    auto *mapped_result = slot.pinned_result.device_data(layout.bytes);
    auto pack = [&]<bool CaptureWork, bool Project>() {
    pack_result<T, CaptureWork, Deferred, Project><<<blocks, threads, 0, stream>>>(mapped_result ? mapped_result : slot.result.data(), layout,
        posterior.data(), (logical && !Project ? logical_output : output).data(),
        // Without repair, satisfaction is exactly the BP success flag. Read it
        // twice while packing: no separate device copy is scheduled.
        success.data(), (osd || lsd) ? satisfaction.data() : success.data(),
        (osd || lsd) ? active.data() : nullptr,
        iterations.data(), selected.data(), ensemble ? ensemble->device_error() : nullptr,
        shots, posterior_bits, width,
        ensemble ? ensemble->device_work_counters() : nullptr, nullptr, 0,
        logical_ptr.data(), logical_ind.data(), pcm.bit_count);
    };
    const auto pack_rows = [&]<bool Project>() {
      if (options.gpu.collect_statistics) pack.template operator()<true, Project>();
      else pack.template operator()<false, Project>();
    };
    if constexpr (Deferred) pack_rows.template operator()<false>();
    else if (project_rows) pack_rows.template operator()<true>();
    else pack_rows.template operator()<false>();
    check(cudaGetLastError(), "pack CUDA pipeline result");
  }
  template<bool Deferred = false>
  void transfer_run(size_t shots, bool logical, size_t index, size_t first = 0) {
    auto& slot = io.slots[index];
    slot.input.upload(slot.pinned_input.data(), shots * pcm.check_count, stream);
    compute_pack<Deferred>(shots, logical, index, first);
    const auto layout = result_layout<T>(shots, options.collect_posteriors ? pcm.bit_count : 0,
                                         logical ? logical_count : pcm.bit_count, options.gpu.collect_statistics);
    slot.download(layout.bytes, stream);
  }
  void execute(size_t shots, bool logical, size_t slot, bool streamed,
               bool deferred = false, size_t first = 0) {
    if (deferred && options.gpu.use_cuda_graph) {
      auto& q = *repair_batch;
      // The transport leases this pinned slot through completion. Update before
      // capture/replay on the compute stream.
      q.host_base.data()[slot] = static_cast<unsigned long long>(first);
      check(cudaMemcpyAsync(q.original_base.data() + slot, q.host_base.data() + slot,
                            sizeof(unsigned long long), cudaMemcpyHostToDevice, stream),
            "upload gathered original-shot base");
    }
    auto launch = [&] {
      if (deferred) {
        if (streamed) compute_pack<true>(shots, logical, slot, first);
        else transfer_run<true>(shots, logical, slot, first);
      } else {
        if (streamed) compute_pack(shots, logical, slot);
        else transfer_run(shots, logical, slot);
      }
    };
    // Graphs are captured for one-shot calls only; a larger call runs eagerly.
    if (!options.gpu.use_cuda_graph || shots > 1) {
      launch();
      return;
    }
    const size_t cached = graph_capacity();
    for (size_t i = 0; i < cached; ++i) {
      auto &entry = graphs[i];
      if (entry.executable && entry.shots == shots && entry.logical == logical &&
          entry.slot == slot && entry.streamed == streamed && entry.deferred == deferred) {
        check(cudaGraphLaunch(entry.executable, stream), "cudaGraphLaunch");
        entry.age = ++graph_age;
        return;
      }
    }
    auto &entry = *std::min_element(graphs.begin(), graphs.begin() + cached,
        [](const auto &a, const auto &b) { return a.age < b.age; });
    entry.clear();
    // Warm once to allocate nested scratch. Capture does not execute a second
    // solve: this call publishes the warm result, subsequent calls replay.
    launch();
    stream.synchronize();
    capture_graph(stream, entry, launch, "cudaStreamBeginCapture", "cudaStreamEndCapture",
                  "cudaGraphInstantiate");
    ++graph_capture_count;
    entry.shots = shots;
    entry.logical = logical;
    entry.slot = slot;
    entry.streamed = streamed;
    entry.deferred = deferred;
    entry.age = ++graph_age;
  }
  // One chunk's packed result. The joined call and the split pair share it, so
  // both publish the same bytes in the same order into the same host blocks.
  void publish_chunk(const uint8_t *packed, size_t base, const HostBatch& batch, size_t count, bool &failed,
                     bool deferred = false) {
    const size_t posterior_bits = options.collect_posteriors ? pcm.bit_count : 0, width = batch.width;
    const auto layout = result_layout<T>(count, posterior_bits, width, options.gpu.collect_statistics);
    if (deferred) {
      for (size_t shot = 0; shot < count; ++shot)
        if (packed[layout.success + shot]) batch.publish(packed + layout.output + shot * width, base + shot, 1);
    } else batch.publish(packed + layout.output, base, count);
    if (count * posterior_bits)
      std::memcpy(host_posterior.data() + base * posterior_bits, packed,
                  count * posterior_bits * sizeof(T));
    std::memcpy(host_success.data() + base, packed + layout.success, count);
    std::memcpy(host_satisfied.data() + base, packed + layout.satisfied, count);
    std::memcpy(host_iterations.data() + base, packed + layout.iterations, count * sizeof(int));
    std::memcpy(host_selected.data() + base, packed + layout.selected, count * sizeof(int));
    if (!deferred || multiple_rows())
      for (size_t i = 0; i < count; ++i) invocations += packed[layout.active + i];
    if (layout.work) {
      WorkCounters chunk_work;
      std::memcpy(chunk_work.data(), packed + layout.work, sizeof(chunk_work));
      for (size_t field = 0; field < WorkFieldCount; ++field) (*host_work)[field] += chunk_work[field];
    }
    int error;
    std::memcpy(&error, packed + layout.errors, sizeof(error));
    if (error)
      throw NumericalError(
          "serial ensemble member posterior norm or aggregate is not finite");
    for (size_t i = base; i < base + count; ++i)
      if (!deferred || !packed[layout.active + i - base]) failed |= !host_satisfied[i];
  }
  // The zero row: one all-zero host shot's published answer, physical [0] and logical [1],
  // kept the first time a decode satisfies it. The graph is deterministic and the channel
  // fixed for an owner's life, so a later all-zero shot republishes it and launches nothing.
  // A call of more shots, a resident call, a warm, a standalone solver and an
  // owner with statistics or a capture seam open take the ordinary route.
  struct ZeroRow {
    bool held = false;
    std::vector<uint8_t> row;
    std::vector<T> posterior;
    int iterations = 0, selected = 0;
  } zero_rows[2];
  bool capturing_scores = false;
  bool zero_shot(std::span<const uint8_t> s, size_t shots) const noexcept {
    return shots == 1 && !options.standalone && !host_work && !capturing_scores &&
           !plan_shots && all_zero_row(s);
  }
  void replay_zero(const ZeroRow& zero, const HostBatch& batch) {
    prepare_publication(1);
    batch.publish(zero.row.data(), 0, 1);
    if (!zero.posterior.empty()) std::memcpy(host_posterior.data(), zero.posterior.data(), zero.posterior.size() * sizeof(T));
    host_success[0] = host_satisfied[0] = 1;
    host_iterations[0] = zero.iterations;
    host_selected[0] = zero.selected;
  }
  void keep_zero(ZeroRow& zero, const HostBatch& batch) {
    if (!host_success[0] || !host_satisfied[0] || invocations) return;
    batch.keep(zero.row);
    zero.posterior = host_posterior;
    zero.iterations = host_iterations[0];
    zero.selected = host_selected[0];
    zero.held = true;
  }
  // Host blocks a call of this size publishes into, sized before the first chunk.
  void prepare_publication(size_t shots) {
    // Every call publishes anew.
    invocations = 0;
    reset_refine_counts();
    if (repair_batch) repair_batch->flushes = repair_batch->peak_pending = 0;
    if (host_work) host_work->fill(0);
    host_work_available = true;
    // Priced against the host's headroom before any of them grows.
    const size_t posteriors = options.collect_posteriors ? checked_product(shots, pcm.bit_count) : 0;
    runtime::require_host_growth("this CUDA batch's host publication (status, iterations, selected members"
                                 " and any posteriors)",
        runtime::saturating_sum(
            runtime::saturating_sum(runtime::vector_growth_bytes(host_posterior, posteriors),
                                    runtime::vector_growth_bytes(host_success, shots)),
            runtime::saturating_sum(runtime::vector_growth_bytes(host_satisfied, shots),
                runtime::saturating_sum(runtime::vector_growth_bytes(host_iterations, shots),
                                        runtime::vector_growth_bytes(host_selected, shots)))),
        shots, runtime::saturating_sum(runtime::saturating_bytes(posteriors / std::max<size_t>(shots, 1), sizeof(T)),
                                       2 * sizeof(uint8_t) + 2 * sizeof(int)));
    host_posterior.reserve(posteriors);
    for (auto *v : {&host_success, &host_satisfied}) v->reserve(shots);
    for (auto *v : {&host_iterations, &host_selected}) v->reserve(shots);
    host_posterior.resize(posteriors);
    host_success.resize(shots);
    host_satisfied.resize(shots);
    host_iterations.resize(shots);
    host_selected.resize(shots);
  }
};
#include "pipeline_decoder_entries.inc"
template class Pipeline<float>;
template class Pipeline<double>;
} // namespace ldpc::gpu
