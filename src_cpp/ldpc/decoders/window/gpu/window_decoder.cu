// gpu/window_decoder.cu
//
// Sliding windows on CUDA. The windows of a chunk of shots run in order on one stream. Up to kSegmentWindows
// consecutive windows are captured as one graph, which is launched again and again: each window's tables and positions
// are kernel parameters that the host sets before the launch.
//
// - A logical call over partial windows copies the rows that enter a segment once, from one of two pinned halves, and
//   keeps the logical parity and the proof of retired rows for each shot. A physical call reads the whole input of its
//   chunk.
// - A window that covers every round runs a logical call as one graph for the chunk.
// - A sector window's one-shot logical call over partial windows may launch windows ahead, on the streams of their
//   inner decoders.
// - When a sector window cannot grow its memory, it tries again at the capacity that works before it halves that.

#include "window_decoder.hpp"
#include "window_inner.cuh"
#include "../../core/gpu/buffer_plan.hpp"
#include "../../core/gpu/chunk_stream.hpp"
#include "../../core/gpu/device_arena.hpp"
#include "../../core/gpu/repair_workspace.hpp"
#include "../../core/gpu/logical_projection.cuh"
#include "../../sector/gpu/sector_decoder.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <numeric>
#include <optional>

namespace ldpc::gpu {
namespace {
using window_detail::DeviceInner;
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
// Native-test-only work and reservation witnesses; no production readback.
struct FiniteLogicalWork {
  unsigned long long terminal_proof_rows, terminal_projection_edges, retirement_rows, input_rows;
};
__device__ FiniteLogicalWork finite_logical_work;
__device__ int finite_logical_poison;
struct FiniteLogicalReservation {
  size_t physical, device_input, pinned_input, device_result, pinned_result, device_stage, pinned_stage;
};
FiniteLogicalReservation finite_logical_reservation{};
// Test seams of the compact route: a segment length in place of kSegmentWindows (0: production), host-function
// nodes found in captured segment graphs, pinned-half joins, the n-th staging copy failing, and a capture
// failure at begin (1), in the body (2) or at instantiation (3) of the n-th capture (finite_fail_capture_at).
size_t finite_segment_windows = 0, finite_host_nodes = 0, finite_half_joins = 0;
// A segment cache size in place of the construction bound (0: production), to force eviction.
size_t finite_cache_entries = 0;
// The last constructed owner's shared tables (the private residency readback): template, variant
// and execution-run counts, the segment cache's entries and the tables' device bytes.
struct FiniteTables {
  size_t templates, logical_variants, proof_variants, runs, cache_entries, bytes, patterns;
  bool crossing;
};
// A per-inner pattern cap in place of kSequencesPerInner (0: production), to force the per-run fallback.
size_t finite_sequence_cap = 0;
// The n-th pinned staging reservation fails for memory (0: none).
size_t finite_fail_stage_reserve = 0;
FiniteTables finite_tables{};
size_t finite_fail_copy_at = 0, finite_copies = 0;
int finite_fail_capture = 0;
size_t finite_fail_capture_at = 0, finite_capture_attempts = 0;
// Counts the host-function nodes of a captured window graph.
void count_host_nodes(cudaGraph_t graph) {
  size_t count = 0;
  check(cudaGraphGetNodes(graph, nullptr, &count), "count CUDA window graph nodes");
  std::vector<cudaGraphNode_t> nodes(count);
  check(cudaGraphGetNodes(graph, nodes.data(), &count), "read CUDA window graph nodes");
  for (auto node : nodes) {
    cudaGraphNodeType type{};
    check(cudaGraphNodeGetType(node, &type), "read CUDA window graph node type");
    finite_host_nodes += type == cudaGraphNodeTypeHost;
  }
}
#endif

// A transport slot's caller-owned source for the chunk it runs: the host reads
// its entering rows into a pinned half when it enqueues each segment.
struct LogicalSource {
  const uint8_t* data = nullptr;
  size_t shots = 0, stride = 0;
  bool packed = false;
  uint8_t bit(size_t shot, size_t row) const {
    const uint8_t* rows = data + shot * stride;
    return packed ? (rows[row / 8] >> (row % 8)) & 1u : rows[row];
  }
  // `count` consecutive rows of a shot from `first` on, a byte each.
  void copy(size_t shot, size_t first, size_t count, uint8_t* target) const {
    const uint8_t* rows = data + shot * stride;
    if (!packed) {
      std::memcpy(target, rows + first, count);
      return;
    }
    const size_t skipped = first % 8, head = skipped ? std::min(8 - skipped, count) : 0;
    rows += first / 8;
    if (head) std::memcpy(target, detail::packed_byte_expansion[*rows++].data() + skipped, head);
    detail::expand_packed_row(rows, target + head, count - head);
  }
};
// One device inner per window, a repeated engine folded into one; a sector inner reads its window's local matrix
// (the template's), materialised transiently.
template <class T, class Engine>
std::vector<std::shared_ptr<DeviceInner<T>>>
bind_inners(const WindowPlan &plan, const std::vector<Engine *> &engines) {
  if (engines.size() != plan.window_count())
    throw std::invalid_argument("one CUDA inner decoder is required per window");
  std::vector<std::shared_ptr<DeviceInner<T>>> out;
  out.reserve(engines.size());
  for (size_t i = 0; i < engines.size(); ++i) {
    auto found = std::find_if(out.begin(), out.end(), [&](const auto &inner) {
      return inner->identity() == engines[i];
    });
    if (found != out.end()) {
      out.push_back(*found);
      continue;
    }
    if constexpr (!std::is_same_v<Engine, Pipeline<T>>)
      out.push_back(std::make_shared<DeviceInner<T>>(engines[i], plan.materialise(i).pcm));
    else
      out.push_back(std::make_shared<DeviceInner<T>>(engines[i]));
  }
  return out;
}
// The packet's tail: each counter's cumulative value (an inner's repair
// solves), 8 bytes little-endian. The
// finishing kernel follows every inner call of its chunk in stream order, so the
// values include this chunk's counts; the host keeps the last chunk's and
// publishes them once the call joins.
struct RepairCounts {
  const unsigned long long* const* counters;
  int count;
};
// Shot 0's threads carry the counters, one each: the kernel loads its thread's
// first at entry, so the load overlaps the shot's work, and stores at exit.
__device__ unsigned long long load_repair_count(RepairCounts counts) {
  return blockIdx.x || int(threadIdx.x) >= counts.count ? 0 : *counts.counters[threadIdx.x];
}
__device__ void store_repair_counts(uint8_t* tail, RepairCounts counts, unsigned long long first) {
  if (blockIdx.x) return;
  for (int i = threadIdx.x; i < counts.count; i += blockDim.x) {
    const unsigned long long value = i == int(threadIdx.x) ? first : *counts.counters[i];
    for (int b = 0; b < 8; ++b) tail[8 * i + b] = uint8_t(value >> (8 * b));
  }
}
// The compact route. A segment's template, logical and proof
// variants and outer storage are fixed by its executable's key; a window's
// descriptor (its slot base and its staged entering rows) arrives as
// kernel parameters, set by the host before every launch. Local row i of a
// window whose rank base is b lives in slot b + rank(i), less C at C (the
// rank ring). Every kernel gives one CTA to a shot.
struct CompactTables {
  // `staged`: per local row, its index among the entering rows (-1 for a row an earlier window loaded). `ptr`, `ind`
  // and `logical_ptr`, `logical_ind`: per local column, the affected rows (as indices into `affected`) and the
  // observables its commitment flips, both empty for a column the window does not commit.
  const int *ranks, *staged, *affected, *ptr, *ind, *proof, *logical_ptr, *logical_ind;
  int rows, entering_count, affected_count, proof_count, columns, capacity, logical_count;
  uint8_t *residual, *target, *valid, *parity;
  const uint8_t* local;
  const int* inner_error;
  int* error;
};
struct CompactWindow {
  const uint8_t* staging;  // shots x entering_count bytes
  int base;
};
__device__ __forceinline__ int compact_slot(const CompactTables& t, int base, int local) {
  const int slot = base + t.ranks[local];
  return slot >= t.capacity ? slot - t.capacity : slot;
}
// Ingests a window's entering rows into their slots and gathers its target in one pass: an entering row's value
// comes from the staging, a carried row's from its slot, and the two never share a slot.
__device__ void compact_gather(const CompactTables& t, CompactWindow w) {
  const size_t shot = blockIdx.x;
  for (int i = threadIdx.x; i < t.rows; i += blockDim.x) {
    const int j = t.staged[i];
    auto& slot = t.residual[shot * t.capacity + compact_slot(t, w.base, i)];
    if (j >= 0) {
      slot = w.staging[shot * t.entering_count + j];
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
      atomicAdd(&finite_logical_work.input_rows, 1ULL);
#endif
    }
    t.target[shot * t.rows + i] = slot;
  }
}
// A window's commitment on one shot. A correction holds few faults, so the block scans the shot's decision bytes eight
// at a time and only a set column walks its two lists. The flips meet as bits in shared memory, the affected rows'
// before the observables', and one thread applies each that is left: flip_row(r) for affected row r, then
// flip_observable(o); the caller joins them. A window with more rows and observables than the bits held takes them in
// passes. True when a byte is no decision.
constexpr int kFlipWords = 256;
template <class FlipRow, class FlipObservable>
__device__ __forceinline__ bool commit_columns(const uint8_t* local, int columns, const int* ptr, const int* ind,
    int affected, const int* logical_ptr, const int* logical_ind, int observables, FlipRow&& flip_row,
    FlipObservable&& flip_observable) {
  __shared__ unsigned flips[kFlipWords];
  const int bits = affected + observables, lane = threadIdx.x, lanes = blockDim.x;
  const uint8_t* row = local + blockIdx.x * size_t(columns);
  const int head = min(columns, int(-uintptr_t(row) & 7U)), words = (columns - head) / 8;
  bool invalid = false;
  for (int first = 0; first < bits; first += 32 * kFlipWords) {
    const int span = min(bits - first, 32 * kFlipWords), used = (span + 31) / 32;
    if (first) __syncthreads();
    for (int i = lane; i < used; i += lanes) flips[i] = 0;
    __syncthreads();
    const auto flip = [&](int bit) {
      if (unsigned(bit - first) < unsigned(span)) atomicXor(&flips[(bit - first) >> 5], 1U << ((bit - first) & 31));
    };
    const auto commit = [&](int column) {
      for (int k = ptr[column]; k < ptr[column + 1]; ++k) flip(ind[k]);
      for (int k = observables ? logical_ptr[column] : 0; observables && k < logical_ptr[column + 1]; ++k)
        flip(affected + logical_ind[k]);
    };
    for (int i = lane; i < words; i += lanes)
      for (uint64_t set = *reinterpret_cast<const uint64_t*>(row + head + 8 * size_t(i)); set;) {
        const int byte = (__ffsll(set) - 1) >> 3;
        invalid |= (set >> 8 * byte & 0xffU) != 1U;
        set &= ~(uint64_t(0xff) << 8 * byte);
        commit(head + 8 * i + byte);
      }
    for (int i = lane; i < columns - 8 * words; i += lanes) {  // the bytes beside the aligned words
      const int column = i < head ? i : 8 * words + i;
      if (!row[column]) continue;
      invalid |= row[column] != 1U;
      commit(column);
    }
    __syncthreads();
    for (int i = lane; i < used; i += lanes)
      for (unsigned set = flips[i]; set; set &= set - 1) {
        const int bit = first + 32 * i + __ffs(set) - 1;
        if (bit < affected) flip_row(bit);
        else flip_observable(bit - affected);
      }
  }
  return invalid;
}
// Commits a window's columns into the residual and the logical parity, then
// votes its proof rows once, at retirement, into the sticky flag.
__device__ void compact_commit(const CompactTables& t, int base) {
  const size_t shot = blockIdx.x;
  if (!shot && !threadIdx.x && t.inner_error && *t.inner_error) *t.error = 1;
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
  if (!shot && !threadIdx.x && finite_logical_poison) *t.error = 1;
#endif
  bool mismatch = commit_columns(t.local, t.columns, t.ptr, t.ind, t.affected_count, t.logical_ptr, t.logical_ind,
      t.logical_count, [&](int r) { t.residual[shot * t.capacity + compact_slot(t, base, t.affected[r])] ^= 1; },
      [&](int o) { t.parity[shot * t.logical_count + o] ^= 1; });
  __syncthreads();
  for (int r = threadIdx.x; r < t.proof_count; r += blockDim.x) {
    mismatch |= t.residual[shot * t.capacity + compact_slot(t, base, t.proof[r])] != 0;
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
    atomicAdd(&finite_logical_work.retirement_rows, 1ULL);
#endif
  }
  const bool good = !__syncthreads_or(mismatch);
  if (!threadIdx.x) t.valid[shot] &= good;
}
// A segment's first window; the chunk's first segment also initialises the
// sticky proof, the logical parity and the only clear of the outer error word.
__global__ void compact_enter(CompactTables t, CompactWindow w, bool first) {
  const size_t shot = blockIdx.x;
  if (first) {
    if (!threadIdx.x) t.valid[shot] = 1;
    if (!shot && !threadIdx.x) *t.error = 0;
    for (int bit = threadIdx.x; bit < t.logical_count; bit += blockDim.x)
      t.parity[shot * t.logical_count + bit] = 0;
  }
  compact_gather(t, w);
}
// Commits window w on its tables, then ingests and gathers the next window on its own (a segment crosses
// template and variant boundaries).
__global__ void compact_advance(CompactTables t, CompactWindow w, CompactTables next_tables, CompactWindow next) {
  compact_commit(t, w.base);
  // The retirement vote joins every read before a released slot is overwritten.
  compact_gather(next_tables, next);
}
// Every outer kernel's argument block stays well within CUDA's 4 KiB kernel-parameter limit.
static_assert(2 * sizeof(CompactTables) + 2 * sizeof(CompactWindow) <= 1024,
              "compact window kernel parameters exceed their bound");
// A segment's last window; the chunk's last segment publishes the packet.
__global__ void compact_leave(CompactTables t, CompactWindow w, bool last, uint8_t* result,
    size_t shots, RepairCounts counts) {
  const unsigned long long count = last ? load_repair_count(counts) : 0;
  compact_commit(t, w.base);
  if (!last) return;
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
  if (!threadIdx.x) {
    atomicAdd(&finite_logical_work.terminal_proof_rows, static_cast<unsigned long long>(t.proof_count));
    atomicAdd(&finite_logical_work.terminal_projection_edges, t.logical_count
        ? static_cast<unsigned long long>(t.logical_ptr[t.columns]) : 0ULL);
  }
#endif
  const size_t shot = blockIdx.x;
  for (int bit = threadIdx.x; bit < t.logical_count; bit += blockDim.x)
    result[shot * t.logical_count + bit] = t.parity[shot * t.logical_count + bit];
  if (!threadIdx.x) result[shots * t.logical_count + shot] = t.valid[shot];
  if (!shot && !threadIdx.x)
    result[shots * (size_t(t.logical_count) + 1)] = *t.error != 0;
  store_repair_counts(result + shots * (size_t(t.logical_count) + 1) + 1, counts, count);
}
// A window launched ahead of its commitments read the original rows. Ingests and gathers the window as compact_enter
// does, and counts in `moved` a shot whose entering rows differ from the rows the launch read: that call publishes
// nothing.
__global__ void compact_take(CompactTables t, CompactWindow w, const uint8_t* launched, unsigned* moved) {
  compact_gather(t, w);
  const size_t shot = blockIdx.x;
  bool differs = false;
  for (int i = threadIdx.x; i < t.rows; i += blockDim.x)
    differs |= t.target[shot * t.rows + i] != launched[shot * t.rows + i];
  if (__syncthreads_or(differs) && !threadIdx.x) atomicAdd(moved, 1u);
}
// An inner's error word is its last call's. A launch made ahead keeps its own beside the calls that follow it.
__global__ void keep_error(const int* error, int* kept) { *kept = *error; }
// The physical route on the same segments. The residual is the transport slot's full-frame input; window k of a
// plan run reads local row i at global row origin[i] + k * step[i] and writes local column j at origin[j] +
// k * step[j] (the run's lanes, kernel parameters with the template tables). Every global correction column is
// committed exactly once, including detector-free columns, so no correction clear is needed.
struct PhysicalTables {
  const int *row_origin, *row_step, *column_origin, *column_step, *commit, *affected, *ptr, *ind;
  int rows, committed, affected_count, columns, m, n;
  uint8_t *residual, *correction, *target;
  const uint8_t* local;
  const int* inner_error;
  int* error;
};
__device__ __forceinline__ int physical_lane(const int* origin, const int* step, int i, int k) {
  return origin[i] + k * step[i];
}
__device__ void physical_gather(const PhysicalTables& t, int k) {
  const size_t shot = blockIdx.x;
  for (int i = threadIdx.x; i < t.rows; i += blockDim.x)
    t.target[shot * t.rows + i] = t.residual[shot * t.m + physical_lane(t.row_origin, t.row_step, i, k)];
}
__device__ void physical_commit(const PhysicalTables& t, int k) {
  const size_t shot = blockIdx.x;
  if (!shot && !threadIdx.x && t.inner_error && *t.inner_error) *t.error = 1;
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
  if (!shot && !threadIdx.x && finite_logical_poison) *t.error = 1;
#endif
  for (int c = threadIdx.x; c < t.committed; c += blockDim.x) {
    const int local = t.commit[c];
    t.correction[shot * t.n + physical_lane(t.column_origin, t.column_step, local, k)] =
        t.local[shot * t.columns + local];
  }
  commit_columns(t.local, t.columns, t.ptr, t.ind, t.affected_count, nullptr, nullptr, 0,
      [&](int r) { t.residual[shot * t.m + physical_lane(t.row_origin, t.row_step, t.affected[r], k)] ^= 1; },
      [](int) {});
}
// The chunk's first segment clears the outer error word, once.
__global__ void physical_enter(PhysicalTables t, int k, bool first) {
  if (first && !blockIdx.x && !threadIdx.x) *t.error = 0;
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
  if (first && !threadIdx.x) atomicAdd(&finite_logical_work.input_rows, static_cast<unsigned long long>(t.m));
#endif
  physical_gather(t, k);
}
// A shot has exactly one CTA: every residual write is visible before the next window's gather.
__global__ void physical_advance(PhysicalTables t, int k, PhysicalTables next_tables, int next) {
  physical_commit(t, k);
  __syncthreads();
  physical_gather(next_tables, next);
}
// The chunk's last segment publishes the corrections, the residual proof (`proof_rows`, null: every row), the
// numerical-error byte and the repair counters.
__global__ void physical_leave(PhysicalTables t, int k, bool last, uint8_t* result, size_t shots,
                               RepairCounts counts, const uint8_t* proof_rows) {
  const unsigned long long count = last ? load_repair_count(counts) : 0;
  physical_commit(t, k);
  if (!last) return;
  __syncthreads();
  const size_t shot = blockIdx.x;
  auto* output = t.n ? result + shot * t.n : result;
  const auto* hard = t.n ? t.correction + shot * t.n : t.correction;
  for (int b = threadIdx.x; b < t.n; b += blockDim.x) output[b] = hard[b];
  bool mismatch = false;
  for (int r = threadIdx.x; r < t.m; r += blockDim.x)
    mismatch |= t.residual[shot * t.m + r] != 0 && (!proof_rows || proof_rows[r]);
  const bool satisfied = __syncthreads_or(mismatch) == 0;
  if (!threadIdx.x) result[shots * t.n + shot] = satisfied;
  if (!shot && !threadIdx.x) result[shots * (size_t(t.n) + 1)] = *t.error != 0;
  store_repair_counts(result + shots * (size_t(t.n) + 1) + 1, counts, count);
}
static_assert(2 * sizeof(PhysicalTables) + 2 * sizeof(int) <= 1024,
              "physical window kernel parameters exceed their bound");
// The outer logical matrix belongs to the window owner, even when its one
// inner decoder was constructed without logical observables.
template<bool ExactRepairProof>
__global__ void finish_full_window(const uint8_t *correction,
    const uint8_t *target, uint8_t *result, size_t shots, int m, int n,
    const int *ptr, const int *ind,
    const int *logical_ptr, const int *logical_ind, int logical_count,
    const int *error, const uint8_t *repair_satisfied, RepairCounts counts, const uint8_t *proof_rows) {
  const size_t shot = blockIdx.x;
  const unsigned long long count = load_repair_count(counts);
  project_hard_logicals(n ? correction + shot * n : correction,
      logical_count ? result + shot * logical_count : result,
      logical_ptr, logical_ind, logical_count);
  if constexpr (ExactRepairProof) {
    // The completed repair and exact residual composition already decide
    // H*c=s in both directions. No second H walk or CTA proof vote is needed.
    if (!threadIdx.x)
      result[shots * logical_count + shot] = repair_satisfied[shot];
  } else {
    bool mismatch = false;
    for (int r = threadIdx.x; r < m; r += blockDim.x) {
      if (proof_rows && !proof_rows[r]) continue;
      uint8_t value = target[shot * m + r];
      for (int e = ptr[r]; e < ptr[r + 1]; ++e)
        value ^= correction[shot * n + ind[e]];
      mismatch |= value != 0;
    }
    const bool satisfied = __syncthreads_or(mismatch) == 0;
    if (!threadIdx.x) result[shots * logical_count + shot] = satisfied;
  }
  if (!shot && !threadIdx.x)
    result[shots * (size_t(logical_count) + 1)] = error && *error;
  store_repair_counts(result + shots * (size_t(logical_count) + 1) + 1, counts, count);
}
// The compact route's immutable device tables, shared by the finite and live routes of one owner: per plan
// template its relative ranks, entering local rows, committed local columns, affected local rows and the ones each
// column flips; interned logical variants (per local column, the observables it flips) and proof variants (the
// retiring local rows the proof reads); and the execution runs (consecutive windows of one plan run, inner and
// pair of variants).
struct CompactTemplate {
  Buffer<int> ranks, staged, affected, ptr, ind, commit;
  int rows = 0, entering_count = 0, affected_count = 0, columns = 0, committed = 0;
};
struct CompactVariant {
  Buffer<int> ptr, ind;
  int count = 0;
};
struct ExecRun {
  size_t first = 0, count = 0, plan_run = 0, owner = 0, logical = 0, proof = 0;
};
// A plan run's lanes for the physical route: per local row and column, its global id at window offset 0 and its
// step.
struct RunLanes {
  Buffer<int> row_origin, row_step, column_origin, column_step;
};
}  // namespace

} // namespace ldpc::gpu
#include "window_stream.inc"
namespace ldpc::gpu {

template <class T> struct SlidingWindowDecoder<T>::Impl final : SectorScratchHost {
  struct ZeroRow { bool held = false; std::vector<uint8_t> row; } zero_rows[2];
  std::shared_ptr<const WindowPlan> shared_plan;
  const WindowPlan &plan;
  // The distinct inners, in first-occurrence window order (owning, and as the raw view the live state and
  // execution runs index), and the workspace generation each last showed.
  std::vector<std::shared_ptr<DeviceInner<T>>> engines;
  std::vector<DeviceInner<T>*> distinct;
  std::vector<size_t> inner_generations;
  std::shared_ptr<window_detail::InnerWorkspace> inner_workspace =
      std::make_shared<window_detail::InnerWorkspace>();
  GpuOptions options;
  int logical_count = 0;
  bool logical_present = false;
  Stream stream;
  std::unique_ptr<PCM> logical_matrix;
  std::unique_ptr<WindowStreamState<T>> live;
  std::array<LogicalSource, 2> logical_sources{};
  std::vector<RunLanes> run_lanes;
  Buffer<int> logical_ptr, logical_ind, full_ptr, full_ind, error;
  // An entry for each distinct repair counter (adapters over one decoder, e.g. through two
  // transform plans, share one); their counters on device, and the values the last parsed
  // packet carried.
  std::vector<DeviceInner<T>*> counted;
  Buffer<const unsigned long long*> counters;
  std::vector<unsigned long long> counted_values;
  const unsigned long long* counted_counter(size_t i) const { return counted[i]->repair_counter(); }
  void publish_counted(size_t i, unsigned long long value) const noexcept {
    counted[i]->publish_repair_count(value);
  }
  RepairCounts repair_counts() const noexcept { return {counters.data(), int(counted.size())}; }
  size_t tail_bytes() const noexcept { return 8 * counted.size(); }
  Buffer<uint8_t> correction, local_target, local_output;
  Buffer<uint8_t> active_residual, logical_parity, logical_valid;
  // A result packet that fits mapped staging is stored straight into the
  // host slot, as the pipeline's is; the transport then skips its copy.
  ChunkStream io{true};
  ChunkStream logical_io{true};
  bool stream_reserved = false;
  bool logical_stream_reserved = false;
  size_t logical_capacity = 0;
  // The compact route: the shared tables below, built for every owner and read by the partial
  // logical finite route and the live route, and the segments a finite chunk launches. Each transport slot stages
  // up to a segment's entering rows in S[sigma] (`stage`), copied on the compute stream from one of two pinned
  // halves (`stage_pinned`); a half is rewritten only after its event.
  static constexpr size_t kSegmentWindows = 8;
  std::vector<CompactTemplate> compact_templates;
  std::vector<CompactVariant> logical_variants, proof_variants;
  std::vector<ExecRun> exec_runs;
  size_t segment_windows = kSegmentWindows, max_entering = 0, ring = 0;
  std::array<Buffer<uint8_t>, 2> stage;
  std::array<PinnedBuffer<uint8_t>, 2> stage_pinned;
  std::array<std::array<Event, 2>, 2> stage_events;
  std::array<size_t, 2> stage_turn{};
  // A segment is up to segment_windows consecutive windows of the chunk, crossing template, variant and inner
  // boundaries; each window's tables and descriptor are kernel parameters, so a segment's executable
  // is fixed by its pattern: the inners at its positions, its length, first and last. The patterns are counted at
  // construction; when an inner appears in more than kSequencesPerInner of them, the owner segments per execution
  // run instead (`crossing` false), keyed by template, owner and both variants.
  static constexpr size_t kSequencesPerInner = 4;
  struct SegmentPattern {
    std::array<size_t, kSegmentWindows> owners{};
    size_t windows = 0;
    bool first = false, last = false;
    bool operator==(const SegmentPattern&) const = default;
  };
  std::vector<SegmentPattern> patterns;
  bool crossing = true;
  struct SegmentWindow {
    const ExecRun* run = nullptr;
    size_t offset = 0;  // in the execution run
  };
  // Visits a chunk's segments in order: visit(windows, n, first, last).
  template <class Visit> void for_each_segment(Visit&& visit) const {
    size_t total = 0;
    for (const auto& run : exec_runs)
      total += crossing ? run.count : (run.count + segment_windows - 1) / segment_windows;
    if (crossing) total = (total + segment_windows - 1) / segment_windows;
    std::array<SegmentWindow, kSegmentWindows> windows{};
    size_t n = 0, ordinal = 0;
    const auto emit = [&] {
      visit(windows, n, ordinal == 0, ordinal + 1 == total);
      ++ordinal;
      n = 0;
    };
    for (const auto& run : exec_runs) {
      for (size_t offset = 0; offset < run.count; ++offset) {
        windows[n++] = {&run, offset};
        if (n == segment_windows) emit();
      }
      if (!crossing && n) emit();
    }
    if (n) emit();
  }
  // One executable per segment key: the pattern or template, owner and both variants (per-run fallback),
  // with the segment length, cohort, transport slot, first and last. It holds the outer nodes whose descriptors and
  // tables a launch sets, in segment order; least recently used beyond a capacity fixed at construction. Growth,
  // release and a changed inner generation drop them all.
  struct SegmentKey {
    size_t pattern = 0, tpl = 0, owner = 0, logical = 0, proof = 0, windows = 0, shots = 0, slot = 0;
    bool first = false, last = false, physical = false;
    bool operator==(const SegmentKey&) const = default;
  };
  struct SegmentGraph : CudaGraph {
    SegmentKey key;
    size_t age = 0;
    std::vector<cudaGraphNode_t> nodes;
    void clear() noexcept { CudaGraph::clear(); nodes.clear(); key = {}; age = 0; }
  };
  std::vector<SegmentGraph> segment_graphs;
  // Windows launched ahead of their commitments, on a sector window's one-shot compact call. A window's frontier is
  // its rows an earlier window's commitment can toggle. While the syndrome is zero there the window enters on its
  // original rows, unless a commitment toggles a zero row. Such a window starts with the call, the windows of one
  // inner as the shots of one launch on that inner's stream, and the chain takes its result where it would have run
  // the inner, behind compact_take. An inner decode is a function of its rows, so a taken result is the serial
  // one; a call that finds a row changed publishes nothing and runs in series. One inner runs one launch at a time:
  // the chain waits for an inner's launch before it runs or takes a window of that inner.
  struct AheadOwner {
    std::vector<size_t> windows;    // its windows after the first, ascending
    Stream stream;
    Event done;
    Buffer<uint8_t> rows, output;   // a slot a window: the rows its launch reads, its correction
    Buffer<SectorResult> results;
    Buffer<int> error;              // the launch's error word (keep_error)
    PinnedBuffer<uint8_t> staged;
    std::vector<CudaGraph> graphs;  // by the launch's shots, less one
    size_t launched = 0;            // this call's shots, until the chain has waited for them
  };
  struct AheadWindow {
    const ExecRun* run = nullptr;
    size_t offset = 0, slot = 0;    // in its execution run; in its inner's launch of the call
    std::vector<int> frontier;      // original rows
  };
  // The smallest plan-time validity a window is launched ahead on: under the priors, the probability that no fault
  // an earlier window commits has a detector among the window's rows. Below it a zero frontier is rare and a weak
  // sign that the rows stay. From the circuits' priors, windows of 3 rounds that commit 1 and of 5 that commit 2
  // read 0.86, 0.74 and 0.61 on superdense d5, d7 and d9 at p = 1e-3.
  static constexpr double kAheadValidity = 0.5;
  std::vector<std::unique_ptr<AheadOwner>> ahead_owners;  // a distinct inner each; empty: nothing is launched ahead
  std::vector<AheadWindow> ahead_windows;
  Buffer<unsigned> ahead_moved;
  PinnedBuffer<unsigned> ahead_moved_host;
  unsigned ahead_moved_seen = 0;
  bool ahead_ready = false;
  size_t ahead_device_bytes() const noexcept {
    size_t bytes = ahead_moved.bytes();
    for (const auto& owner : ahead_owners)
      bytes += owner->rows.bytes() + owner->output.bytes() + owner->results.bytes() + owner->error.bytes();
    return bytes;
  }
  size_t ahead_pinned_bytes() const noexcept {
    size_t bytes = ahead_moved_host.bytes();
    for (const auto& owner : ahead_owners) bytes += owner->staged.bytes();
    return bytes;
  }
  // Admits the owner to launches ahead and prepares their plan facts: a sector window whose partial logical call
  // is one segment, every later window at kAheadValidity or more, every window's paths resident on the device at
  // once, graphs on, and no refinement counts (an inner's are its last call's).
  void prepare_ahead() {
    const size_t windows = plan.window_count();
    if (plan.full_window() || !logical_present || !crossing || !options.use_cuda_graph || windows < 2 ||
        windows > segment_windows) return;
    for (const auto* inner : distinct) {
      const auto* sector = inner->sector();
      if (!sector || sector->options().lsd.lsd_refine) return;
      const auto capacity = sector->path_capacity();
      if (windows * size_t(capacity.requested) > size_t(capacity.available)) return;
    }
    std::vector<AheadWindow> facts(windows);
    for (const auto& run : exec_runs)
      for (size_t offset = 0; offset < run.count; ++offset) facts[run.first + offset] = {&run, offset, 0, {}};
    const auto runs = shared_plan->runs();
    const auto tpl_of = [&](size_t w) -> const WindowTemplate& {
      return shared_plan->window_template(runs[facts[w].run->plan_run].template_id);
    };
    const auto original_row = [&](size_t w, int local) {
      const auto& prun = runs[facts[w].run->plan_run];
      return size_t(prun.row_origin[size_t(local)] +
                    static_cast<std::int64_t>(w - prun.first_window) * prun.row_step[size_t(local)]);
    };
    const size_t checks = size_t(plan.check_count());
    std::vector<size_t> last_window(checks, 0), first_writer(checks, windows);
    for (size_t w = 0; w < windows; ++w)
      for (int local = 0; local < tpl_of(w).pcm.check_count; ++local) last_window[original_row(w, local)] = w;
    std::vector<double> validity(windows, 1.0);
    for (size_t w = 0; w < windows; ++w) {
      const auto& tpl = tpl_of(w);
      const auto& model = distinct[facts[w].run->owner]->sector()->model();
      std::vector<double> prior(size_t(tpl.pcm.bit_count), 0.0);
      for (size_t parent = 0; parent < std::min(model.llr().size(), model.original_index().size()); ++parent)
        prior[size_t(model.original_index()[parent])] = 1.0 / (1.0 + std::exp(model.llr()[parent]));
      for (int column : tpl.commit_local_columns) {
        size_t reach = w;  // the last window that holds one of the column's rows
        for (int e = tpl.pcm.csc_ptr[column]; e < tpl.pcm.csc_ptr[column + 1]; ++e) {
          const size_t row = original_row(w, tpl.pcm.csc_ind[e]);
          reach = std::max(reach, last_window[row]);
          first_writer[row] = std::min(first_writer[row], w);
        }
        for (size_t later = w + 1; later <= reach; ++later) validity[later] *= 1.0 - prior[size_t(column)];
      }
    }
    if (*std::min_element(validity.begin() + 1, validity.end()) < kAheadValidity) return;
    for (size_t o = 0; o < distinct.size(); ++o) ahead_owners.push_back(std::make_unique<AheadOwner>());
    for (size_t w = 1; w < windows; ++w) {
      for (int local = 0; local < tpl_of(w).pcm.check_count; ++local)
        if (const size_t row = original_row(w, local); first_writer[row] < w) facts[w].frontier.push_back(int(row));
      ahead_owners[facts[w].run->owner]->windows.push_back(w);
    }
    for (auto& owner : ahead_owners) owner->graphs.resize(owner->windows.size());
    ahead_windows = std::move(facts);
    // An executable a run of windows between launches ahead, beside the chunk's own.
    segment_graphs.resize(segment_graphs.size() + windows * (windows + 1) / 2);
  }
  bool compact(bool logical) const noexcept { return logical && !plan.full_window(); }
  // The original problem's shape (H's rows and columns).
  struct Shape {
    int check_count, bit_count;
  };
  Shape shape() const noexcept { return {plan.check_count(), plan.bit_count()}; }
  ChunkStream& transport(bool logical) noexcept { return logical ? logical_io : io; }
  std::vector<uint8_t> host_satisfied;
  // A sector window's distinct inners, each holding this window's composition lease; the
  // configured outer cap (0: none), the inners' smallest chunk within it, and whether the composed
  // chunk is current (cleared by trim() and a failure at one shot; other windows compose at their
  // first call).
  std::vector<SectorDecoderT<T>*> sectors;
  size_t cap = 0, configured = 0;
  // The distinct sector owners' named shares also cover the window's mutable device buffers.
  bool budgeted = false;
  size_t memory_limit = 0;
  bool admitted = false;
  bool composed_logical = false;
  // The distinct inners (folded by owner). Two or more run strictly one
  // after another on this stream and none reads its call scratch across calls, so that scratch
  // shares the arena: each inner carves from the region's start through its own scope, and
  // the window holds the largest inner's scratch. `prepared`: the shots they hold.
  // Pipeline inners always share. Sector inners share (`sector_sharing`) where scratch of their own would make
  // the automatic chunk smaller, and only for a call of more than `apart_shots`: up to those they hold scratch of
  // their own beside the outer buffers of a whole chunk. Launches ahead run them side by side, so a call with such
  // launches gives the region back. So does any use of an inner but this window's (give_back): sector scratch in the
  // region serves this window's calls alone, and the next of them that shares carves it again.
  struct ArenaInner {
    DeviceInner<T>* inner;
    ArenaScope scope;
  };
  std::vector<ArenaInner> pipelines, sector_inners;
  DeviceArena arena;
  size_t prepared = 0;
  bool sector_sharing = false;
  size_t apart_shots = 0;
  // Only the shared arena returns to free memory on recomposition.
  // Its price is for the next larger chunk, or the ceiling at full capacity (`priced_shots`).
  size_t arena_price = 0, priced_shots = 0, retry_shots = 0;
  bool sharing() const noexcept { return sector_sharing || pipelines.size() > 1; }
  std::vector<ArenaInner>& arena_inners() noexcept { return sector_sharing ? sector_inners : pipelines; }
  // Inners that another window composes keep scratch of their own, and so do those whose memory budgets are named.
  bool sectors_may_share() const noexcept {
    return sectors.size() > 1 && pipelines.empty() && !budgeted &&
        std::all_of(sectors.begin(), sectors.end(), [](auto* inner) { return inner->leases().composers == 1; });
  }
  size_t max_rows = 0, max_columns = 0, capacity = 0;
  size_t launches = 0, captures = 0, age = 0;
  struct GraphEntry : CudaGraph {
    size_t shots = 0, age = 0;
    bool logical = false, streamed = false;
    size_t slot = 0;
    void clear() noexcept { CudaGraph::clear(); *this = {}; }
  };
  std::array<GraphEntry, 8> graphs{};
  // Four keys (a full chunk and a tail, each with and without the logical
  // projection) is one transport slot's working set. The slot is part of the
  // key, so the streamed transport's two slots need twice as many: a cache
  // sized for one slot evicts the entry the next chunk asks for, on every call.
  size_t graph_capacity() const noexcept {
    return stream_reserved || logical_stream_reserved ? graphs.size() : graphs.size() / 2;
  }

  // A logical-sector window's proof rows (one byte per original detector row, empty: every row) and its inners'
  // physical refusal (null: physical calls publish).
  std::vector<uint8_t> proof_mask;
  Buffer<uint8_t> proof_rows;
  const char* physical_refusal = nullptr;
  // `inner`: one entry per window (a repeated inner shared), transient; the owner keeps the distinct ones.
  Impl(std::shared_ptr<const WindowPlan> source, const std::vector<std::shared_ptr<DeviceInner<T>>>& inner,
       const PCM *logical, size_t chunk_shots, std::vector<uint8_t> proof = {}, int proof_sector = -1)
      : shared_plan(std::move(source)), plan(*shared_plan), cap(chunk_shots),
        proof_mask(std::move(proof)) {
    if (inner.size() != plan.window_count() || inner.empty())
      throw std::invalid_argument("one CUDA inner decoder is required per window");
    for (const auto& engine : inner)
      if (!engine) throw std::invalid_argument("CUDA window inner decoder is null");
    physical_refusal = inner.front()->physical_refusal();
    for (const auto& engine : inner)
      if ((engine->physical_refusal() != nullptr) != (physical_refusal != nullptr) ||
          engine->proof_sector() != inner.front()->proof_sector())
        throw std::invalid_argument("window: every inner must certify the same proof (all syndrome or all one logical sector)");
    // The proof scope arrives certified on the enclosing model (the public constructor's logical_sector_scope).
    if (physical_refusal && proof_sector < 0)
      throw std::invalid_argument("window: logical-sector inners need the enclosing model that certifies their proof "
                                  "sector");
    if (physical_refusal && proof_sector != inner.front()->proof_sector())
      throw std::invalid_argument("window: the inners' proof sector is not the one the enclosing model certifies");
    if (!physical_refusal && proof_sector >= 0)
      throw std::invalid_argument("window: a proof model applies to logical-sector inners only");
    if (physical_refusal && !logical)
      throw std::invalid_argument("window: logical-sector inners need logical observables");
    if (proof_sector >= 0) {
      if (std::find(proof_mask.begin(), proof_mask.end(), uint8_t{1}) == proof_mask.end())
        throw std::invalid_argument("window: the certified proof sector has no row");
      proof_rows.upload(proof_mask.data(), proof_mask.size(), stream);
      stream.synchronize();
    }
    // The distinct inners in first-occurrence order and each window's index into them (transient).
    std::vector<size_t> window_owner(inner.size());
    for (size_t w = 0; w < inner.size(); ++w) {
      const auto found = std::find(distinct.begin(), distinct.end(), inner[w].get());
      window_owner[w] = size_t(found - distinct.begin());
      if (found == distinct.end()) {
        distinct.push_back(inner[w].get());
        engines.push_back(inner[w]);
      }
      inner[w]->share_workspace(inner_workspace);
    }
    inner_generations.resize(distinct.size());
    options = engines.front()->options().gpu;
    if (chunk_shots) options.chunk_shots = std::min(options.chunk_shots, chunk_shots);
    // Every window's inner against its template's local matrix, in window order.
    for (const auto& run : plan.runs()) {
      const auto& tpl = plan.window_template(run.template_id);
      max_rows = std::max(max_rows, size_t(tpl.pcm.check_count));
      max_columns = std::max(max_columns, size_t(tpl.pcm.bit_count));
      for (size_t k = 0; k < run.count; ++k) {
        const auto* engine = inner[run.first_window + k].get();
        if (engine->options().gpu.device_id != options.device_id)
          throw std::invalid_argument("CUDA window decoders must use the same device");
        if (engine->check_count() != tpl.pcm.check_count || engine->bit_count() != tpl.pcm.bit_count)
          throw std::invalid_argument("CUDA inner decoder shape does not match its window");
        if (engine->pcm().csr_ptr != tpl.pcm.csr_ptr || engine->pcm().csr_ind != tpl.pcm.csr_ind)
          throw std::invalid_argument("CUDA inner decoder matrix does not match its window");
        options.chunk_shots = std::min(options.chunk_shots,
            chunk_shots || !engine->pipeline() ? engine->options().gpu.chunk_shots
                                               : engine->pipeline()->window_chunk_shots());
      }
    }
    std::vector<const unsigned long long*> pointers;
    for (const auto& engine : engines)
      if (const auto* counter = engine->repair_counter())
        if (std::find(pointers.begin(), pointers.end(), counter) == pointers.end()) {
          counted.push_back(engine.get());
          pointers.push_back(counter);
        }
    counted_values.assign(counted.size(), 0);
    configured = options.chunk_shots;
    for (const auto& engine : engines) {
      auto& owners = engine->pipeline() ? pipelines : sector_inners;
      if (std::none_of(owners.begin(), owners.end(),
                       [&](const auto& p) { return p.inner->identity() == engine->identity(); }))
        owners.push_back({engine.get(), {}});
    }
    if (!pointers.empty()) {
      counters.upload(pointers.data(), pointers.size(), stream);
      stream.synchronize();
    }
    if (logical) {
      PCM copy(logical->check_count, logical->bit_count, logical->csr_ptr,
               logical->csr_ind);
      if (copy.bit_count != plan.bit_count())
        throw std::invalid_argument("window logical observables bit_count mismatch");
      if (plan.full_window()) {
        // A full window's one template is H itself.
        const auto& global = plan.window_template(0).pcm;
        full_ptr.upload(global.csr_ptr.data(), global.csr_ptr.size(), stream);
        full_ind.upload(global.csr_ind.data(), global.csr_ind.size(), stream);
      }
      logical_present = true;
      logical_count = copy.check_count;
      logical_matrix = std::make_unique<PCM>(copy);
      logical_ptr.upload(copy.csr_ptr.data(), copy.csr_ptr.size(), stream);
      logical_ind.upload(copy.csr_ind.data(), copy.csr_ind.size(), stream);
      stream.synchronize();
    }
    prepare_compact(logical_matrix.get(), window_owner);
    // A partial window's finite logical and live routes read the shared tables only: the original logical matrix,
    // its whole-observable upload and the proof mask go (a physical partial call reads neither).
    if (!plan.full_window()) {
      logical_matrix.reset();
      logical_ptr = Buffer<int>{};
      logical_ind = Buffer<int>{};
      proof_rows = Buffer<uint8_t>{};
      proof_mask = std::vector<uint8_t>{};
    }
  }
  // The compact route's device tables, variants and execution runs, from the compact plan, for every owner (a
  // live session reads them on full windows and without logical observables too); the transient walk over
  // every window is O(K) once, and only the template and variant tables stay on the device.
  void prepare_compact(const PCM* logical, const std::vector<size_t>& window_owner) {
    const WindowPlan& compact = *shared_plan;
    PCM copy = logical ? *logical : PCM(0, plan.bit_count(), {0}, {});
    copy.ensure_csc();
    ring = compact.active_capacity();
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
    if (finite_segment_windows) segment_windows = std::min(finite_segment_windows, kSegmentWindows);
#endif
    compact_templates.resize(compact.template_count());
    for (size_t t = 0; t < compact.template_count(); ++t) {
      const auto& tpl = compact.window_template(t);
      auto& device = compact_templates[t];
      // The rows the committed columns touch, in original order, and each local column's among them; a duplicate
      // edge keeps XOR semantics.
      const std::span<const int> rows(tpl.pcm.csc_ind);
      std::vector<int> affected, ptr(size_t(tpl.pcm.bit_count) + 1), ind;
      for (int local : tpl.commit_local_columns) {
        const auto edges = rows.subspan(size_t(tpl.pcm.csc_ptr[local]),
                                        size_t(tpl.pcm.csc_ptr[local + 1] - tpl.pcm.csc_ptr[local]));
        affected.insert(affected.end(), edges.begin(), edges.end());
        ptr[size_t(local) + 1] = int(edges.size());
      }
      std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
      std::sort(affected.begin(), affected.end());
      affected.erase(std::unique(affected.begin(), affected.end()), affected.end());
      ind.resize(size_t(ptr.back()));
      for (int local : tpl.commit_local_columns)
        for (int e = tpl.pcm.csc_ptr[local], at = ptr[size_t(local)]; e < tpl.pcm.csc_ptr[local + 1]; ++e, ++at)
          ind[size_t(at)] = int(std::lower_bound(affected.begin(), affected.end(), rows[size_t(e)]) - affected.begin());
      device.rows = tpl.pcm.check_count;
      device.columns = tpl.pcm.bit_count;
      device.entering_count = int(tpl.entering_local_rows.size());
      device.affected_count = int(affected.size());
      device.committed = int(tpl.commit_local_columns.size());
      max_entering = std::max(max_entering, tpl.entering_local_rows.size());
      device.ranks.upload(tpl.relative_ranks.data(), tpl.relative_ranks.size(), stream);
      std::vector<int> staged(size_t(tpl.pcm.check_count), -1);
      for (size_t j = 0; j < tpl.entering_local_rows.size(); ++j) staged[size_t(tpl.entering_local_rows[j])] = int(j);
      device.staged.upload(staged.data(), staged.size(), stream);
      device.affected.upload(affected.data(), affected.size(), stream);
      device.ptr.upload(ptr.data(), ptr.size(), stream);
      device.ind.upload(ind.data(), ind.size(), stream);
      device.commit.upload(tpl.commit_local_columns.data(), tpl.commit_local_columns.size(), stream);
      stream.synchronize();
    }
    // Variants interned by content; execution runs split where the plan run, owner or either variant changes.
    std::map<std::vector<int>, size_t> logical_ids, proof_ids;
    const auto intern = [&](std::map<std::vector<int>, size_t>& ids, std::vector<CompactVariant>& variants,
                            const std::vector<int>& ptr, const std::vector<int>& ind) {
      std::vector<int> key(ptr);
      key.push_back(-1);
      key.insert(key.end(), ind.begin(), ind.end());
      const auto [at, fresh] = ids.emplace(std::move(key), variants.size());
      if (fresh) {
        auto& variant = variants.emplace_back();
        variant.count = int(ind.size());
        variant.ptr.upload(ptr.data(), ptr.size(), stream);
        variant.ind.upload(ind.data(), ind.size(), stream);
        stream.synchronize();
      }
      return at->second;
    };
    const auto runs = compact.runs();
    for (size_t r = 0; r < runs.size(); ++r) {
      const auto& run = runs[r];
      const auto& tpl = compact.window_template(run.template_id);
      for (size_t k = 0; k < run.count; ++k) {
        const size_t w = run.first_window + k;
        const auto kk = static_cast<std::int64_t>(k);
        std::vector<int> lp(size_t(tpl.pcm.bit_count) + 1), li, proof;
        for (int local : tpl.commit_local_columns) {  // ascending, so the lists follow in column order
          const auto column = static_cast<int>(run.column_origin[size_t(local)] + kk * run.column_step[size_t(local)]);
          li.insert(li.end(), copy.csc_ind.begin() + copy.csc_ptr[column], copy.csc_ind.begin() + copy.csc_ptr[column + 1]);
          lp[size_t(local) + 1] = copy.csc_ptr[column + 1] - copy.csc_ptr[column];
        }
        std::partial_sum(lp.begin(), lp.end(), lp.begin());
        for (int local : tpl.retire_local_rows)
          if (proof_mask.empty() ||
              proof_mask[size_t(run.row_origin[size_t(local)] + kk * run.row_step[size_t(local)])])
            proof.push_back(local);
        const size_t logical_id = intern(logical_ids, logical_variants, lp, li);
        const size_t proof_id = intern(proof_ids, proof_variants, {0, int(proof.size())}, proof);
        const size_t owner = window_owner[w];
        if (!exec_runs.empty()) {
          auto& last = exec_runs.back();
          if (last.plan_run == r && last.owner == owner && last.logical == logical_id && last.proof == proof_id) {
            ++last.count;
            continue;
          }
        }
        exec_runs.push_back({w, 1, r, owner, logical_id, proof_id});
      }
    }
    // Each plan run's lanes for the physical route (an owner whose inners refuse physical output has none).
    if (!physical_refusal) {
      run_lanes.resize(runs.size());
      for (size_t r = 0; r < runs.size(); ++r) {
        const auto lanes = [](const std::vector<std::int64_t>& values) {
          return std::vector<int>(values.begin(), values.end());
        };
        auto& device = run_lanes[r];
        const auto row_origin = lanes(runs[r].row_origin), row_step = lanes(runs[r].row_step);
        const auto column_origin = lanes(runs[r].column_origin), column_step = lanes(runs[r].column_step);
        device.row_origin.upload(row_origin.data(), row_origin.size(), stream);
        device.row_step.upload(row_step.data(), row_step.size(), stream);
        device.column_origin.upload(column_origin.data(), column_origin.size(), stream);
        device.column_step.upload(column_step.data(), column_step.size(), stream);
        stream.synchronize();
      }
    }
    // The chunk's segment patterns, and whether every inner stays within the cap.
    size_t sequence_cap = kSequencesPerInner;
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
    if (finite_sequence_cap) sequence_cap = finite_sequence_cap;
#endif
    for_each_segment([&](const auto& windows, size_t n, bool first, bool last) {
      SegmentPattern pattern{{}, n, first, last};
      for (size_t j = 0; j < n; ++j) pattern.owners[j] = windows[j].run->owner;
      if (std::find(patterns.begin(), patterns.end(), pattern) == patterns.end()) patterns.push_back(pattern);
    });
    for (size_t owner = 0; owner < distinct.size() && crossing; ++owner)
      crossing = size_t(std::count_if(patterns.begin(), patterns.end(), [&](const auto& pattern) {
        return std::find(pattern.owners.begin(), pattern.owners.begin() + pattern.windows, owner) !=
               pattern.owners.begin() + pattern.windows;
      })) <= sequence_cap;
    if (!crossing) patterns.clear();
    // The cache bound: two cohorts (a chunk and its tail) and two transport slots of every pattern; on the
    // fallback, of each distinct (template, owner, variants) at every segment length its runs produce, first and
    // last each set or not.
    std::vector<std::array<size_t, 4>> combos;
    std::vector<size_t> lengths;
    for (const auto& run : exec_runs) {
      const std::array<size_t, 4> combo{runs[run.plan_run].template_id, run.owner, run.logical, run.proof};
      if (std::find(combos.begin(), combos.end(), combo) == combos.end()) combos.push_back(combo);
      for (size_t n : {std::min(run.count, segment_windows), run.count % segment_windows})
        if (n && std::find(lengths.begin(), lengths.end(), n) == lengths.end()) lengths.push_back(n);
    }
    segment_graphs.resize((crossing ? patterns.size() : combos.size() * lengths.size() * 4) * 2 * 2 *
                          (physical_refusal ? 1 : 2));
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
    if (finite_cache_entries) segment_graphs.resize(finite_cache_entries);
    size_t bytes = 0;
    for (const auto& t : compact_templates)
      bytes += t.ranks.bytes() + t.staged.bytes() + t.affected.bytes() + t.ptr.bytes() + t.ind.bytes() +
          t.commit.bytes();
    for (const auto* variants : {&logical_variants, &proof_variants})
      for (const auto& v : *variants) bytes += v.ptr.bytes() + v.ind.bytes();
    for (const auto& l : run_lanes)
      bytes += l.row_origin.bytes() + l.row_step.bytes() + l.column_origin.bytes() + l.column_step.bytes();
    finite_tables = {compact_templates.size(), logical_variants.size(), proof_variants.size(), exec_runs.size(),
                     segment_graphs.size(), bytes, patterns.size(), crossing};
#endif
  }
  ~Impl() {
    io.drain(stream);
    logical_io.drain(stream);
    clear_graphs();
    const bool session = live && live->active();
    for (auto* inner : sectors) {
      --inner->leases().composers;
      if (session) --inner->leases().sessions;
    }
    // The inners outlive this window: their carved scratch goes back to empty with the arena.
    if (sectors.empty() && arena.bytes()) (void)cudaStreamSynchronize(stream);
    if (!sectors.empty() || arena.bytes()) release_inners();
  }
  size_t call_chunk() const noexcept {
    size_t chunk = options.chunk_shots;
    for (const auto* inner : sectors) chunk = std::min(chunk, inner->execution().chunk_shots);
    return chunk;
  }
  size_t outer_device_bytes() const noexcept {
    return inner_workspace->bytes() + io.device_bytes() + logical_io.device_bytes() +
        correction.bytes() + local_target.bytes() + local_output.bytes() + error.bytes() +
        active_residual.bytes() + logical_parity.bytes() + logical_valid.bytes() +
        stage[0].bytes() + stage[1].bytes() + ahead_device_bytes() + (live ? live->device_bytes() : 0);
  }
  size_t sector_window_bytes() const noexcept {
    std::lock_guard lock(SectorScratchHost::mutex());
    size_t bytes = outer_device_bytes() + arena.bytes();
    // Scratch carved from the arena is the arena's, counted once.
    for (const auto& p : sector_inners)
      bytes += p.inner->sector()->device_workspace_bytes() - (hosts(p) ? p.scope.carved : 0);
    return bytes;
  }
  size_t shared_limit(size_t available) const noexcept {
    size_t limit = 0;
    for (const auto* inner : sectors) {
      const auto& e = inner->execution();
      // Full-window delegation shares its one owner's admission. For several owners, bound
      // their fractions by the common snapshot after the immutable uploads.
      size_t share = inner->automatic_chunk_record().owner_budget;
      if (e.memory_budget_fraction && !plan.full_window())
        share = std::min(share, size_t(e.memory_budget_fraction * double(available)));
      limit += std::min(share, std::numeric_limits<size_t>::max() - limit);
    }
    return limit;
  }
  // trim()'s and the composed retry's joined release, to zero: borrowed-stream inner work is
  // invisible to this stream. The immutable shared tables (and a full window's logical matrices) stay.
  void release(bool readmit = false) {
    io.drain(stream);
    logical_io.drain(stream);
    check(cudaDeviceSynchronize(), "join CUDA window before release");
    clear_graphs();
    for (auto* buffer : {&correction, &local_target, &local_output, &active_residual,
                         &logical_parity, &logical_valid, &stage[0], &stage[1]}) *buffer = Buffer<uint8_t>{};
    error = Buffer<int>{};
    for (auto& pinned : stage_pinned) pinned.release();
    for (auto& owner : ahead_owners) {
      owner->rows = Buffer<uint8_t>{};
      owner->output = Buffer<uint8_t>{};
      owner->results = Buffer<SectorResult>{};
      owner->error = Buffer<int>{};
      owner->staged.release();
    }
    ahead_moved = Buffer<unsigned>{};
    ahead_moved_host.release();
    ahead_ready = false;
    io.release();
    logical_io.release();
    inner_workspace->release();
    if (live) live->release();
    stream_reserved = false;
    logical_stream_reserved = false;
    logical_sources = {};
    logical_capacity = 0;
    capacity = 0;
    for (auto* inner : sectors) {
      if (inner->leases().sessions) continue;
      if (readmit && budgeted) inner->trim_workspace();
      else inner->release_workspace();
    }
    if (readmit) memory_limit = 0;
    for (auto& p : pipelines) p.inner->release_workspace();
    release_inners();
  }
  // Whether this window's region holds the inner's call scratch. Scratch of its own may be in use by itself.
  bool hosts(const ArenaInner& p) const noexcept { return p.inner->sector() && p.inner->sector()->leases().host == this; }
  void drop(ArenaInner& p) noexcept {
    if (auto* sector = p.inner->sector()) sector->leases().host = nullptr;
    p.inner->release_workspace();
    p.scope = {};
  }
  void drop_region() noexcept {
    for (auto& p : pipelines) if (pipelines.size() > 1) drop(p);
    for (auto& p : sector_inners) if (hosts(p)) drop(p);
    arena.release();
    prepared = 0;
  }
  // Every sharing inner's call scratch back to empty, then the arena.
  void release_inners() noexcept {
    std::lock_guard lock(SectorScratchHost::mutex());
    drop_region();
  }
  // One of the inners is about to be used by itself or by another window. The whole region goes, so that the memory is
  // there for the scratch it takes instead. A live session keeps the region and loses that inner's scratch until its
  // next window (prepare_shared), which carves it from the same bytes.
  void give_back(const SectorLeases& owner) override {
    if (!live || !live->active()) return drop_region();
    for (auto& p : sector_inners) if (&p.inner->sector()->leases() == &owner) drop(p);
  }
  // Price the largest inner on empty workspaces before carving the arena.
  size_t shared_bytes(size_t shots) {
    size_t bytes = 0;
    for (const auto& p : arena_inners()) bytes = std::max(bytes, p.inner->growth_bytes(shots));
    return bytes;
  }
  // Shared inners hold their call scratch for `shots` in the arena: priced on empty inners, the
  // region holds the largest, and each inner's prepare carves from its start. Grow-only.
  // An inner that gave its scratch back alone carves it again.
  void prepare_shared(size_t shots) {
    if (!sharing()) return;
    if (shots <= prepared) {
      if (sector_sharing) for (auto& p : sector_inners) if (!hosts(p)) {
        p.inner->release_workspace();
        carve(p, prepared);
      }
      return;
    }
    if (sector_sharing && shots <= apart_shots) return;
    release_inners();
    // Scratch of the inners' own would keep the region from fitting.
    if (sector_sharing) for (auto& p : sector_inners) p.inner->release_workspace();
    arena.reserve(shared_bytes(shots));
    for (auto& p : arena_inners()) carve(p, shots);
    prepared = shots;
  }
  void carve(ArenaInner& p, size_t shots) {
    if (auto* sector = p.inner->sector()) {
      std::lock_guard lock(SectorScratchHost::mutex());
      sector->leases().host = this;
    }
    p.scope = arena.scope();
    ArenaCarve carve(p.scope);
    p.inner->prepare_device(shots);
  }
  // Before a call decides on its chunk: scratch that another window's region holds goes back to that window, and a
  // window whose inners another one composes by now takes scratch of their own.
  void claim_inners() {
    for (auto* inner : sectors) if (inner->leases().host != this) inner->own_scratch();
    if (sector_sharing && !sectors_may_share()) admitted = false;
  }
  WindowStreamState<T>& live_buffers() {
    if (!live) live = std::make_unique<WindowStreamState<T>>(*shared_plan, compact_templates, logical_variants,
        proof_variants, exec_runs, distinct, ring, logical_count, stream, options.use_cuda_graph);
    return *live;
  }
  WindowStreamState<T>& live_state() const {
    if (!live || !live->active()) throw std::logic_error("CUDA window stream is closed");
    return *live;
  }
  void clear_graphs() noexcept {
    for (auto &entry : graphs) entry.clear();
    for (auto& entry : segment_graphs) entry.clear();
    clear_ahead_graphs();
  }
  // An inner's launch ahead ends before its executable goes; the next call with launches ahead captures again.
  void clear_ahead_graphs() noexcept {
    for (auto& owner : ahead_owners) {
      if (owner->launched) (void)cudaStreamSynchronize(owner->stream);
      for (auto& graph : owner->graphs) graph.clear();
    }
    ahead_ready = false;
  }
  void clear_route_graphs(bool logical) noexcept {
    for (auto& entry : graphs)
      if (entry.logical == logical) entry.clear();
    for (auto& entry : segment_graphs)
      if (entry.key.physical != logical) entry.clear();
    if (logical) clear_ahead_graphs();
  }
  // Once a call, over the distinct inners: a borrowed inner's own host call can move its buffers.
  bool refresh_inner_generations() {
    bool changed = false;
    for (size_t i = 0; i < distinct.size(); ++i) {
      const size_t generation = distinct[i]->workspace_generation();
      changed |= inner_generations[i] != generation;
      inner_generations[i] = generation;
    }
    if (changed) clear_graphs();
    return changed;
  }
  // The compact route's staging of one transport slot: up to a segment's entering rows of a cohort.
  size_t stage_bytes(size_t shots) const {
    return checked_product(segment_windows, checked_product(shots, max_entering));
  }
  std::pair<size_t, size_t> transport_sizes(size_t shots, bool logical) const {
    const auto& h = shape();
    const size_t width = logical ? size_t(logical_count) : size_t(std::max(h.bit_count, logical_count));
    const size_t bytes = checked_product(shots, width + 1);
    if (bytes > std::numeric_limits<size_t>::max() - 1 - tail_bytes())
      throw std::length_error("CUDA window result size overflow");
    return {compact(logical) ? 0 : checked_product(shots, size_t(h.check_count)), bytes + 1 + tail_bytes()};
  }
  // The requested route and every retained route grow to the same cohort cap.
  // A partial logical-only owner never visits the full-frame buffers.
  // Shared buffers are visited once; composition and reservation use this list.
  template <class Visit, class Adapter>
  void visit_outer(size_t shots, bool streaming, bool logical, Visit&& visit, Adapter&& adapter) {
    const auto &h = shape();
    const bool active = compact(logical);
    shots = std::max(shots, std::max(capacity, logical_capacity));
    std::size_t adapter_bytes = 0;
    for (const auto& engine : engines)
      adapter_bytes = std::max(adapter_bytes, engine->required_workspace_bytes(shots));
    adapter(adapter_bytes);
    if (!active || capacity) visit(correction, checked_product(shots, h.bit_count));
    if (!plan.full_window() || !logical || capacity) {
      visit(local_target, checked_product(shots, max_rows));
      visit(local_output, checked_product(shots, max_columns));
    }
    visit(error, 1);
    if (!logical || capacity) {
      const auto [input, result] = transport_sizes(shots, false);
      io.visit_device_buffers(input, result, stream_reserved || (!logical && streaming), visit);
    }
    if (logical || logical_capacity) {
      if (!plan.full_window()) {
        visit(active_residual, checked_product(shots, ring));
        visit(logical_parity, checked_product(shots, logical_count));
        visit(logical_valid, shots);
        for (size_t i = 0; i < (logical_stream_reserved || (logical && streaming) ? 2U : 1U); ++i)
          visit(stage[i], stage_bytes(shots));
        // Launches ahead hold a slot a window of each inner, whatever the cohort.
        for (size_t o = 0; o < ahead_owners.size(); ++o) {
          auto& owner = *ahead_owners[o];
          const size_t held = owner.windows.size();
          if (!held) continue;
          visit(owner.rows, checked_product(held, size_t(distinct[o]->check_count())));
          visit(owner.output, checked_product(held, size_t(distinct[o]->bit_count())));
          visit(owner.results, held);
          visit(owner.error, 1);
        }
        if (!ahead_owners.empty()) visit(ahead_moved, 1);
      }
      const auto [input, result] = transport_sizes(shots, true);
      logical_io.visit_device_buffers(input, result, logical_stream_reserved || (logical && streaming), visit);
    }
  }
  void reserve(size_t shots, bool streaming, bool logical) {
    prepare_shared(shots);
    const size_t held = logical ? logical_capacity : capacity;
    if (shots <= held && (!streaming || (logical ? logical_stream_reserved : stream_reserved))) return;
    const size_t previous = std::max(capacity, logical_capacity);
    shots = std::max(shots, previous);
    if (shots > previous) clear_graphs();
    else clear_route_graphs(logical);
    const bool physical_held = !logical || capacity;
    const bool logical_held = logical || logical_capacity;
    visit_outer(shots, streaming, logical, ReserveBuffers{},
        [&](size_t bytes) { inner_workspace->reserve(bytes); });
    if (physical_held) {
      const auto [input, result] = transport_sizes(shots, false);
      io.reserve(input, result, stream_reserved || (!logical && streaming));
    }
    if (logical_held) {
      const auto [input, result] = transport_sizes(shots, true);
      logical_io.reserve(input, result, logical_stream_reserved || (logical && streaming));
      if (!plan.full_window())
        for (size_t i = 0; i < (logical_stream_reserved || (logical && streaming) ? 2U : 1U); ++i)
        {
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
          if (finite_fail_stage_reserve && !--finite_fail_stage_reserve)
            throw CudaError(cudaErrorMemoryAllocation, "reserve CUDA window staging: injected");
#endif
          stage_pinned[i].reserve(checked_product(2, stage_bytes(shots)));
        }
      for (size_t o = 0; o < ahead_owners.size(); ++o)
        if (const size_t held = ahead_owners[o]->windows.size())
          ahead_owners[o]->staged.reserve(checked_product(held, size_t(distinct[o]->check_count())));
      if (!ahead_owners.empty()) ahead_moved_host.reserve(1);
    }
    stream_reserved |= !logical && streaming;
    logical_stream_reserved |= logical && streaming;
    if (physical_held) capacity = shots;
    if (logical_held) logical_capacity = shots;
  }
  // Retained buffers reduce the growth requested from the device. A shared
  // arena has its own price because composition releases it before admission.
  size_t window_growth(size_t shots, bool logical, size_t shared) {
    if (budgeted && plan.full_window() && !logical)
      return sectors.front()->growth_bytes(shots, true, options.stream_chunks);
    BufferPlan requests;
    size_t adapter = 0;
    visit_outer(shots, options.stream_chunks, logical, requests, [&](size_t bytes) {
      adapter = bytes > inner_workspace->bytes() ? bytes - inner_workspace->bytes() : 0;
    });
    size_t bytes = requests.increment_bytes() + adapter + shared;
    if (!sector_sharing) for (auto* inner : sectors) bytes += inner->growth_bytes(shots);
    if (pipelines.size() == 1) bytes += pipelines.front().inner->growth_bytes(shots);
    return bytes;
  }
  size_t sector_live_growth(size_t shots, bool publish) {
    const size_t adapter = engines.front()->required_workspace_bytes(shots);
    size_t bytes = live_buffers().growth_bytes(shots, publish) + (adapter - std::min(adapter, inner_workspace->bytes()));
    if (sector_sharing) return bytes + size_t(double(arena_price) / double(priced_shots) * double(shots));
    for (auto* inner : sectors) bytes += inner->growth_bytes(shots);
    return bytes;
  }
  size_t recomposition_budget() const {
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "CUDA window recomposition");
    return RepairGrowthPlan::device_allowance(free + arena.bytes(), total);
  }
  void recheck(size_t shots, std::optional<bool> publish_corrections = {}) {
    if (!admitted || !retry_shots || shots <= options.chunk_shots) return;
    size_t growth = window_growth(retry_shots, composed_logical, arena_price);
    // Finite slots can be warm while the live ring is empty. A live
    // cohort runs in one piece, so the entire request must fit to grow.
    if (publish_corrections.has_value() && !sectors.empty()) {
      if (shots > chunk_record.hi) return;
      growth = std::max(growth, sector_live_growth(shots, *publish_corrections));
    }
    if (growth <= recomposition_budget()) admitted = false;
  }
  // The automatic outer chunk: the largest in [lo, hi] whose growth fits the budget: the outer buffers' and the
  // distinct inners' call scratch (the largest one's when they share the arena, else their
  // sum). Sector inners share it when hi does not fit with their sum. Only the automatic
  // allowance admits lo when even it does not fit. hi is the inners' smallest chunk within a
  // nonzero cap. lo is the sector inners' floors, 1 for pipelines or a named window budget.
  // A sector window composes at construction, any other window
  // at its first call (and a pipeline window after a shortfall), against the device allowance (the
  // memory free then but the device reserve), with shared inners' scratch released.
  WindowChunkRecord chunk_record;
  void compose_chunk(bool logical = false) {
    for (auto* inner : sectors) inner->admit();
    release_inners();  // re-carved at the next call; a lone inner keeps its own
    sector_sharing = false;
    WindowChunkRecord r;
    r.hi = sectors.empty() ? configured : cap ? cap : std::numeric_limits<size_t>::max();
    for (const auto* inner : sectors) r.hi = std::min(r.hi, inner->execution().chunk_shots);
    r.lo = pipelines.empty() && !budgeted ? r.hi : 1;
    for (const auto* inner : sectors) r.lo = std::min(r.lo, inner->floor_chunk());
    const auto growth = [&](size_t shots) {
      return window_growth(shots, logical, sharing() ? shared_bytes(shots) : 0);
    };
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "CUDA window composed chunk");
    r.budget = RepairGrowthPlan::device_allowance(free, total);
    if (budgeted) {
      const size_t held = sector_window_bytes();
      // Borrowed allocations already reduce free memory. Credit them once when resolving a
      // fraction and charge them once against the resulting total before pricing new growth.
      const size_t limit = memory_limit ? memory_limit : shared_limit(free + held);
      r.budget = std::min(r.budget, limit - std::min(held, limit));
      if (held > limit || growth(1) > r.budget) {
        // A retained route can leave no room for even one shot on the other route. As on an
        // allocation shortfall, release the group before pricing that route from empty.
        if (held && chunk_record.chunk && std::none_of(sectors.begin(), sectors.end(),
              [](auto* inner) { return inner->leases().sessions; })) {
          release();
          return compose_chunk(logical);
        }
        // A long horizon can price even one whole-frame correction above the limit.
        if (!chunk_record.chunk && !logical && logical_present) return compose_chunk(true);
        throw std::invalid_argument("CUDA window: memory_budget cannot fit one shot");
      }
      memory_limit = limit;
    }
    if (sectors_may_share() && growth(r.hi) > r.budget) {
      // Shared scratch is priced on empty inners, against the memory free without what they held.
      for (auto* inner : sectors) inner->release_workspace();
      sector_sharing = true;
      check(cudaMemGetInfo(&free, &total), "CUDA window composed chunk");
      r.budget = RepairGrowthPlan::device_allowance(free, total);
    }
    r.chunk = sector_detail::largest_fitting(r.lo, r.hi, [&](size_t shots) { return growth(shots) <= r.budget; });
    r.growth = growth(r.chunk);
    if (sector_sharing) {
      const size_t outer = r.growth - shared_bytes(r.chunk);
      apart_shots = sector_detail::largest_fitting(1, r.chunk, [&](size_t shots) {
        size_t bytes = outer;
        for (auto* inner : sectors) bytes += inner->growth_bytes(shots);
        return bytes <= r.budget;
      });
    }
    const bool automatic = !pipelines.empty() || (!sectors.empty() && !budgeted);
    // A live sector cohort can fit before there is room to double the chunk.
    retry_shots = 0;
    if (automatic && r.chunk < r.hi)
      retry_shots = r.chunk + (sectors.empty() ? std::min(r.hi - r.chunk, r.chunk) : 1);
    priced_shots = retry_shots ? retry_shots : r.hi;
    arena_price = sharing() ? shared_bytes(priced_shots) : 0;
    options.chunk_shots = r.chunk;
    chunk_record = r;
    composed_logical = logical;
    admitted = true;
  }
  void compose_call(size_t shots, bool logical) {
    claim_inners();
    for (auto* inner : sectors) inner->admit();
    // A separate call on a borrowed owner can add retained transport or change its chunk.
    if (budgeted && refresh_inner_generations()) admitted = false;
    if (admitted && composed_logical != logical) {
      const size_t held = logical ? logical_capacity : capacity;
      const bool streamed = logical ? logical_stream_reserved : stream_reserved;
      // A fully admitted, already reserved call needs no new price or free-memory read.
      if (!retry_shots && held >= std::min(shots, call_chunk()) &&
          (!(options.stream_chunks && shots > call_chunk()) || streamed)) return;
      bool retained = false;
      if (sharing() && sectors.empty() && options.chunk_shots == chunk_record.hi) {
        const size_t budget = recomposition_budget();
        const size_t growth = window_growth(chunk_record.hi, logical, arena_price);
        if (growth <= budget) {
          chunk_record.budget = budget;
          chunk_record.growth = growth;
          composed_logical = logical;
          retained = true;
        }
      }
      if (!retained) admitted = false;
    }
    recheck(shots);
    if (!admitted) compose_chunk(logical);
  }
  CompactTables tables_of(const ExecRun& run) {
    const auto& tpl = compact_templates[shared_plan->runs()[run.plan_run].template_id];
    const auto& logical = logical_variants[run.logical];
    const auto& proof = proof_variants[run.proof];
    return {tpl.ranks.data(), tpl.staged.data(), tpl.affected.data(), tpl.ptr.data(), tpl.ind.data(),
            proof.ind.data(), logical.ptr.data(), logical.ind.data(), tpl.rows, tpl.entering_count,
            tpl.affected_count, proof.count, tpl.columns, int(ring), logical_count, active_residual.data(),
            local_target.data(), logical_valid.data(), logical_parity.data(), local_output.data(),
            distinct[run.owner]->device_error(), error.data()};
  }
  PhysicalTables physical_of(const ExecRun& run, uint8_t* residual) {
    const auto& tpl = compact_templates[shared_plan->runs()[run.plan_run].template_id];
    const auto& lanes = run_lanes[run.plan_run];
    return {lanes.row_origin.data(), lanes.row_step.data(), lanes.column_origin.data(), lanes.column_step.data(),
            tpl.commit.data(), tpl.affected.data(), tpl.ptr.data(), tpl.ind.data(), tpl.rows, tpl.committed,
            tpl.affected_count, tpl.columns, plan.check_count(), plan.bit_count(), residual, correction.data(),
            local_target.data(), local_output.data(), distinct[run.owner]->device_error(), error.data()};
  }
  // One segment's n windows. The compact route stages their entering rows, concatenated, from the slot's source
  // through a pinned half into S[sigma] on the compute stream; the physical route reads the slot's full-frame
  // input as its residual. Then the windows run, from a cached executable whose outer nodes take each window's
  // tables and descriptor, or eagerly and then captured for the key.
  std::vector<int> stage_rows_scratch;
  // Stages n windows' entering rows, concatenated, from the slot's source through a pinned half into S[sigma] on
  // the compute stream, and gives each window its descriptor and tables.
  void stage_segment(const std::array<SegmentWindow, kSegmentWindows>& segment, size_t n, size_t shots, size_t index,
                     std::array<CompactWindow, kSegmentWindows>& windows,
                     std::array<CompactTables, kSegmentWindows>& tables) {
    const size_t half = stage_turn[index]++ % 2;
    auto& copied = stage_events[index][half];
    copied.join();
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
    ++finite_half_joins;
#endif
    uint8_t* pinned = stage_pinned[index].data() + half * (stage_pinned[index].bytes() / 2);
    const auto& source = logical_sources[index];
    size_t staged = 0;  // bytes of the segment's staging before window j
    for (size_t j = 0; j < n; ++j) {
      const auto& run = *segment[j].run;
      const auto& prun = shared_plan->runs()[run.plan_run];
      const auto& tpl = shared_plan->window_template(prun.template_id);
      const size_t entering = tpl.entering_local_rows.size(), window_bytes = checked_product(shots, entering);
      const auto k = static_cast<std::int64_t>(run.first + segment[j].offset - prun.first_window);
      stage_rows_scratch.resize(entering);
      for (size_t e = 0; e < entering; ++e) {
        const auto local = size_t(tpl.entering_local_rows[e]);
        stage_rows_scratch[e] = static_cast<int>(prun.row_origin[local] + k * prun.row_step[local]);
      }
      uint8_t* target = pinned + staged;
      // Entering rows are usually one run of consecutive original rows (a round's rows in id order): a shot's
      // run is then one copy; any other set is gathered row by row.
      bool consecutive = true;
      for (size_t e = 1; e < entering && consecutive; ++e)
        consecutive = stage_rows_scratch[e] == stage_rows_scratch[e - 1] + 1;
      if (consecutive && entering)
        for (size_t shot = 0; shot < shots; ++shot)
          source.copy(shot, size_t(stage_rows_scratch[0]), entering, target + shot * entering);
      else
        for (size_t shot = 0; shot < shots; ++shot)
          for (size_t e = 0; e < entering; ++e)
            target[shot * entering + e] = source.bit(shot, size_t(stage_rows_scratch[e]));
      const std::int64_t base = prun.rank_origin + k * prun.rank_step;
      windows[j] = {stage[index].data() + staged, ring ? int(base % std::int64_t(ring)) : 0};
      tables[j] = tables_of(run);
      staged += window_bytes;
    }
    if (staged) {
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
      if (finite_fail_copy_at && ++finite_copies == finite_fail_copy_at)
        throw CudaError(cudaErrorUnknown, "stage CUDA window entering rows: injected");
#endif
      check(cudaMemcpyAsync(stage[index].data(), pinned, staged, cudaMemcpyHostToDevice, stream),
            "stage CUDA window entering rows");
    }
    copied.record(stream);
  }
  // `staged`: the n windows' descriptors when their rows are staged already (a call with launches ahead stages
  // its windows once). `capture_only`: capture the key's executable, if it has none, and run nothing.
  void run_segment(const std::array<SegmentWindow, kSegmentWindows>& segment, size_t n, bool first, bool last,
                   size_t shots, size_t index, uint8_t* result, const SegmentKey& key,
                   const CompactWindow* staged = nullptr, bool capture_only = false) {
    std::array<CompactWindow, kSegmentWindows> windows{};
    std::array<CompactTables, kSegmentWindows> tables{};
    std::array<PhysicalTables, kSegmentWindows> lanes{};
    std::array<int, kSegmentWindows> offsets{};
    if (key.physical) {
      for (size_t j = 0; j < n; ++j) {
        const auto& run = *segment[j].run;
        lanes[j] = physical_of(run, io.slots[index].input.data());
        offsets[j] = int(run.first + segment[j].offset - shared_plan->runs()[run.plan_run].first_window);
      }
    } else if (staged) {
      for (size_t j = 0; j < n; ++j) {
        windows[j] = staged[j];
        tables[j] = tables_of(*segment[j].run);
      }
    } else {
      stage_segment(segment, n, shots, index, windows, tables);
    }
    const unsigned threads = window_detail::shot_threads(shots);
    // The outer kernels' argument blocks, in segment order: what a launch passes and what a cached node takes.
    struct Arguments {
      bool first, last;
      uint8_t* result;
      size_t shots;
      RepairCounts counts;
      const uint8_t* proof;
    } a{first, last, result, shots, repair_counts(), proof_rows.data()};
    std::array<std::array<void*, 7>, kSegmentWindows + 1> args{};
    if (key.physical) {
      args[0] = {&lanes[0], &offsets[0], &a.first};
      for (size_t j = 0; j + 1 < n; ++j) args[j + 1] = {&lanes[j], &offsets[j], &lanes[j + 1], &offsets[j + 1]};
      args[n] = {&lanes[n - 1], &offsets[n - 1], &a.last, &a.result, &a.shots, &a.counts, &a.proof};
    } else {
      args[0] = {&tables[0], &windows[0], &a.first};
      for (size_t j = 0; j + 1 < n; ++j) args[j + 1] = {&tables[j], &windows[j], &tables[j + 1], &windows[j + 1]};
      args[n] = {&tables[n - 1], &windows[n - 1], &a.last, &a.result, &a.shots, &a.counts};
    }
    const auto kernel_of = [&](size_t node) -> const void* {
      if (key.physical)
        return node == 0 ? reinterpret_cast<const void*>(physical_enter)
                         : node == n ? reinterpret_cast<const void*>(physical_leave)
                                     : reinterpret_cast<const void*>(physical_advance);
      return node == 0 ? reinterpret_cast<const void*>(compact_enter)
                       : node == n ? reinterpret_cast<const void*>(compact_leave)
                                   : reinterpret_cast<const void*>(compact_advance);
    };
    const auto body = [&](SegmentGraph* capture) {
      const auto outer = [&](size_t node) {
        check(cudaLaunchKernel(kernel_of(node), dim3(unsigned(shots)), dim3(threads), args[node].data(), 0, stream),
              "launch CUDA compact window kernel");
        if (!capture) return;
        cudaStreamCaptureStatus status{};
        const cudaGraphNode_t* tail = nullptr;
        size_t count = 0;
        check(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &tail, nullptr, &count),
              "read CUDA compact capture");
        if (count != 1) throw std::logic_error("CUDA compact capture lost its kernel node");
        capture->nodes.push_back(tail[0]);
      };
      outer(0);
      for (size_t j = 0; j < n; ++j) {
        distinct[segment[j].run->owner]->decode_device(local_target.data(), local_output.data(), shots, stream, true);
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
        if (capture && finite_fail_capture == 2 && finite_capture_attempts == finite_fail_capture_at)
          throw CudaError(cudaErrorMemoryAllocation, "end CUDA compact window graph: injected");
#endif
        outer(j + 1);
      }
    };
    if (!options.use_cuda_graph) {
      body(nullptr);
      return;
    }
    for (auto& entry : segment_graphs) {
      if (!entry.executable || !(entry.key == key)) continue;
      if (capture_only) return;
      for (size_t node = 0; node <= n; ++node) {
        cudaKernelNodeParams params{};
        params.func = const_cast<void*>(kernel_of(node));
        params.gridDim = dim3(unsigned(shots));
        params.blockDim = dim3(threads);
        params.kernelParams = args[node].data();
        check(cudaGraphExecKernelNodeSetParams(entry.executable, entry.nodes[node], &params),
              "set CUDA compact window descriptor");
      }
      check(cudaGraphLaunch(entry.executable, stream), "launch CUDA compact window graph");
      entry.age = ++age;
      ++launches;
      return;
    }
    // A miss runs the segment once, eagerly, as its production execution; the capture executes nothing.
    if (!capture_only) {
      body(nullptr);
      stream.synchronize();
      refresh_inner_generations();
    }
    auto& entry = *std::min_element(segment_graphs.begin(), segment_graphs.end(),
        [](const auto& a, const auto& b) { return a.age < b.age; });
    entry.clear();
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
    ++finite_capture_attempts;
    if (finite_fail_capture == 1 && finite_capture_attempts == finite_fail_capture_at)
      throw CudaError(cudaErrorMemoryAllocation, "begin CUDA compact window graph: injected");
#endif
    capture_graph(stream, entry, [&] { body(&entry); }, "begin CUDA compact window graph",
                  "end CUDA compact window graph", "instantiate CUDA compact window graph");
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
    if (finite_fail_capture == 3 && finite_capture_attempts == finite_fail_capture_at) {
      entry.clear();
      throw CudaError(cudaErrorMemoryAllocation, "instantiate CUDA compact window graph: injected");
    }
    count_host_nodes(entry.graph);
#endif
    entry.key = key;
    entry.age = ++age;
    ++captures;
  }
  // A chunk's segments (by pattern, or per execution run on the fallback) on the compact or the physical route; the
  // chunk's first segment initialises its state and its last publishes the packet.
  void compute_segments(size_t shots, size_t index, uint8_t* result, bool physical) {
    if (options.use_cuda_graph) refresh_inner_generations();
    for_each_segment([&](const auto& segment, size_t n, bool first, bool last) {
      SegmentKey key{0, 0, 0, 0, 0, n, shots, index, first, last, physical};
      if (crossing) {
        SegmentPattern pattern{{}, n, first, last};
        for (size_t j = 0; j < n; ++j) pattern.owners[j] = segment[j].run->owner;
        key.pattern = size_t(std::find(patterns.begin(), patterns.end(), pattern) - patterns.begin());
      } else {
        const auto& run = *segment[0].run;
        key = {0, shared_plan->runs()[run.plan_run].template_id, run.owner, run.logical, run.proof, n, shots, index,
               first, last, physical};
      }
      run_segment(segment, n, first, last, shots, index, result, key);
    });
  }
  // The windows a one-shot call launches ahead: those whose frontier the syndrome leaves zero.
  unsigned clean_windows(const LogicalSource& syndrome) const noexcept {
    unsigned clean = 0;
    for (size_t w = 1; w < ahead_windows.size(); ++w) {
      const auto& frontier = ahead_windows[w].frontier;
      if (std::none_of(frontier.begin(), frontier.end(), [&](int row) { return syndrome.bit(0, size_t(row)) != 0; }))
        clean |= 1u << w;
    }
    return clean;
  }
  // Joined, before any launch ahead is queued: every inner grows to its largest launch, the changed-row count
  // starts at zero, and every executable a call with launches ahead can take is captured (a launch of each size
  // on each inner, and each run of consecutive windows short of the whole chain), so no later call captures.
  void warm_ahead(size_t index) {
    // Every inner runs once at one shot, as the chain runs it, so no capture below allocates.
    check(cudaMemsetAsync(local_target.data(), 0, local_target.bytes(), stream), "clear CUDA window target");
    for (auto* inner : distinct) inner->decode_device(local_target.data(), local_output.data(), 1, stream, true);
    stream.synchronize();
    for (size_t o = 0; o < ahead_owners.size(); ++o) {
      auto& owner = *ahead_owners[o];
      if (owner.windows.empty()) continue;
      const cudaStream_t ahead = owner.stream;
      check(cudaMemsetAsync(owner.rows.data(), 0, owner.rows.bytes(), ahead), "clear CUDA window rows ahead");
      distinct[o]->decode_ahead(owner.rows.data(), owner.output.data(), owner.results.data(), owner.windows.size(),
                                ahead);
      owner.stream.synchronize();
    }
    check(cudaMemsetAsync(ahead_moved.data(), 0, sizeof(unsigned), stream), "clear CUDA window changed-row count");
    stream.synchronize();
    ahead_moved_seen = 0;
    refresh_inner_generations();
    for (size_t o = 0; o < ahead_owners.size(); ++o)
      for (size_t shots = 1; shots <= ahead_owners[o]->windows.size(); ++shots)
        if (!ahead_owners[o]->graphs[shots - 1].executable) capture_ahead(o, shots);
    const size_t count = ahead_windows.size();
    const std::array<CompactWindow, kSegmentWindows> blank{};
    for (size_t w = 0; w < count; ++w)
      for (size_t n = 1; w + n <= count && n < count; ++n) {
        std::array<SegmentWindow, kSegmentWindows> segment{};
        for (size_t j = 0; j < n; ++j) segment[j] = {ahead_windows[w + j].run, ahead_windows[w + j].offset};
        run_segment(segment, n, w == 0, w + n == count, 1, index, nullptr,
                    ahead_key(segment, n, w == 0, w + n == count, index), blank.data(), true);
      }
    ahead_ready = true;
  }
  // The key of a run of n windows between launches ahead: its pattern joins the chunk's own.
  SegmentKey ahead_key(const std::array<SegmentWindow, kSegmentWindows>& segment, size_t n, bool first, bool last,
                       size_t index) {
    SegmentPattern pattern{{}, n, first, last};
    for (size_t j = 0; j < n; ++j) pattern.owners[j] = segment[j].run->owner;
    auto at = std::find(patterns.begin(), patterns.end(), pattern);
    if (at == patterns.end()) at = patterns.insert(at, pattern);
    return {size_t(at - patterns.begin()), 0, 0, 0, 0, n, 1, index, first, last, false};
  }
  void join_ahead() noexcept {
    for (auto& owner : ahead_owners) {
      (void)cudaStreamSynchronize(owner->stream);
      owner->launched = 0;
    }
  }
  // One inner's windows of this call as the shots of one launch on its stream: their rows from the pinned
  // staging, the decode and the launch's error word.
  void ahead_body(size_t o, size_t shots) {
    auto& owner = *ahead_owners[o];
    const cudaStream_t ahead = owner.stream;
    check(cudaMemcpyAsync(owner.rows.data(), owner.staged.data(), shots * size_t(distinct[o]->check_count()),
                          cudaMemcpyHostToDevice, ahead), "stage CUDA window rows ahead");
    distinct[o]->decode_ahead(owner.rows.data(), owner.output.data(), owner.results.data(), shots, ahead);
    keep_error<<<1, 1, 0, ahead>>>(distinct[o]->device_error(), owner.error.data());
    check(cudaGetLastError(), "launch CUDA window ahead");
  }
  void capture_ahead(size_t o, size_t shots) {
    capture_graph(ahead_owners[o]->stream, ahead_owners[o]->graphs[shots - 1], [&] { ahead_body(o, shots); },
                  "begin CUDA window graph ahead", "end CUDA window graph ahead",
                  "instantiate CUDA window graph ahead");
    ++captures;
  }
  void launch_ahead(size_t o, size_t shots) {
    auto& owner = *ahead_owners[o];
    if (!owner.graphs[shots - 1].executable) capture_ahead(o, shots);
    check(cudaGraphLaunch(owner.graphs[shots - 1].executable, owner.stream), "launch CUDA window graph ahead");
    ++launches;
    owner.launched = shots;
    owner.done.record(owner.stream);
  }
  // A one-shot compact call with the windows of `clean` launched ahead. Every window's entering rows are staged
  // as one segment's. Each inner's clean windows start as one launch; the chain follows, a segment a run of the
  // other windows, and takes a clean window's result behind compact_take. The changed-row count returns with the
  // packet.
  void compute_ahead(unsigned clean, size_t index, uint8_t* result) {
    const size_t count = ahead_windows.size();
    refresh_inner_generations();
    if (!ahead_ready) warm_ahead(index);
    std::array<SegmentWindow, kSegmentWindows> chunk{};
    for (size_t w = 0; w < count; ++w) chunk[w] = {ahead_windows[w].run, ahead_windows[w].offset};
    std::array<CompactWindow, kSegmentWindows> windows{};
    std::array<CompactTables, kSegmentWindows> tables{};
    stage_segment(chunk, count, 1, index, windows, tables);
    const auto runs = shared_plan->runs();
    const auto& source = logical_sources[index];
    for (size_t o = 0; o < ahead_owners.size(); ++o) {
      auto& owner = *ahead_owners[o];
      const size_t rows = size_t(distinct[o]->check_count());
      size_t shots = 0;
      for (size_t w : owner.windows) {
        if (!((clean >> w) & 1u)) continue;
        const auto& prun = runs[ahead_windows[w].run->plan_run];
        const auto k = static_cast<std::int64_t>(w - prun.first_window);
        uint8_t* target = owner.staged.data() + shots * rows;
        for (size_t local = 0; local < rows; ++local)
          target[local] = source.bit(0, size_t(prun.row_origin[local] + k * prun.row_step[local]));
        ahead_windows[w].slot = shots++;
      }
      owner.launched = shots;
    }
    // The chain's first windows whose inners launch nothing ahead start before the launches; every wait below
    // follows the launch it waits for.
    bool started = false;
    const unsigned threads = window_detail::shot_threads(1);
    for (size_t w = 0; w < count;) {
      const size_t o = ahead_windows[w].run->owner;
      auto& owner = *ahead_owners[o];
      if (!started && (owner.launched || ((clean >> w) & 1u))) {
        for (size_t other = 0; other < ahead_owners.size(); ++other)
          if (ahead_owners[other]->launched) launch_ahead(other, ahead_owners[other]->launched);
        started = true;
      }
      if (owner.launched) {
        owner.done.wait(stream);
        owner.launched = 0;
      }
      if ((clean >> w) & 1u) {
        const size_t slot = ahead_windows[w].slot;
        compact_take<<<1, threads, 0, stream>>>(tables[w], windows[w],
            owner.rows.data() + slot * size_t(distinct[o]->check_count()), ahead_moved.data());
        CompactTables taken = tables[w];
        taken.local = owner.output.data() + slot * size_t(distinct[o]->bit_count());
        taken.inner_error = owner.error.data();
        compact_leave<<<1, threads, 0, stream>>>(taken, windows[w], w + 1 == count, result, size_t(1),
                                                 repair_counts());
        check(cudaGetLastError(), "take a CUDA window launched ahead");
        ++w;
        continue;
      }
      // A segment ends before a clean window and before a window whose inner still runs its launch.
      size_t n = 1;
      while (w + n < count && !((clean >> (w + n)) & 1u) && !ahead_owners[ahead_windows[w + n].run->owner]->launched)
        ++n;
      std::array<SegmentWindow, kSegmentWindows> segment{};
      for (size_t j = 0; j < n; ++j) segment[j] = chunk[w + j];
      run_segment(segment, n, w == 0, w + n == count, 1, index, result,
                  ahead_key(segment, n, w == 0, w + n == count, index), &windows[w]);
      w += n;
    }
    check(cudaMemcpyAsync(ahead_moved_host.data(), ahead_moved.data(), sizeof(unsigned), cudaMemcpyDeviceToHost,
                          stream), "read CUDA window changed-row count");
  }
  // A one-shot compact call with launches ahead. False when the call must run in series: a row changed under a
  // window, an inner reported an error, an inner's chunk is below its launch, or the device has no room.
  bool decode_ahead(const LogicalSource& syndrome, unsigned clean, const HostBatch& batch) {
    for (size_t o = 0; o < ahead_owners.size(); ++o)
      if (ahead_owners[o]->windows.size() > distinct[o]->sector()->execution().chunk_shots ||
          (budgeted && ahead_owners[o]->windows.size() > options.chunk_shots)) return false;
    release_inners();  // side by side, each on scratch of its own
    const size_t width = size_t(logical_count), bytes = width + 2 + tail_bytes(), launched = launches;
    bool kept = false;
    try {
      reserve(1, false, true);
      logical_io.run_prepared(1, 0, 1, false, stream,
          [&](std::span<uint8_t>, size_t, size_t) {
            logical_sources[0] = syndrome;
          },
          [&](size_t) { return bytes; },
          [&](size_t slot, size_t, bool) {
            auto& transport = logical_io.slots[slot];
            auto* result = transport.pinned_result.device_data(bytes);
            if (!result) result = transport.result.data();
            compute_ahead(clean, slot, result);
            transport.download(bytes, stream);
          },
          [&](const uint8_t* packed, size_t, size_t) {
            const unsigned moved = *ahead_moved_host.data();
            kept = moved == ahead_moved_seen && !packed[width + 1];
            ahead_moved_seen = moved;
            if (!kept) return;
            batch.publish(packed, 0, 1);
            host_satisfied[0] = packed[width];
          });
    } catch (const SectorMemoryShortfall&) {
      join_ahead();
    } catch (const RepairMemoryShortfall&) {
      join_ahead();
    } catch (const CudaError& error) {
      join_ahead();
      if (error.code() != cudaErrorMemoryAllocation) throw;
      clear_refused_allocation();
    } catch (...) {
      join_ahead();
      throw;
    }
    if (!kept) launches = launched;  // its launches published nothing
    return kept;
  }
  void compute_pack(size_t shots, bool logical, size_t index) {
    auto& slot = transport(logical).slots[index];
    auto& residual = slot.input;
    const auto &h = shape();
    // Graph keys fix the slot and the packet size, so a replay stores where
    // this capture did.
    const size_t width = logical ? logical_count : h.bit_count;
    auto* result = slot.pinned_result.device_data(shots * (width + 1) + 1 + tail_bytes());
    if (!result) result = slot.result.data();
    if (compact(logical)) {
      compute_segments(shots, index, result, false);
      return;
    }
    if (plan.full_window() && logical) {
      engines.front()->decode_device(residual.data(), correction.data(),
          shots, stream, true);
      const auto finish = [&]<bool ExactRepairProof>() {
        const uint8_t* proof = nullptr;
        if constexpr (ExactRepairProof)
          proof = engines.front()->device_repair_satisfaction();
        finish_full_window<ExactRepairProof><<<shots, window_detail::shot_threads(shots), 0, stream>>>(
            correction.data(), residual.data(), result, shots, h.check_count, h.bit_count,
            full_ptr.data(), full_ind.data(), logical_ptr.data(), logical_ind.data(), logical_count,
            engines.front()->device_error(), proof, repair_counts(), proof_rows.data());
      };
      if (engines.front()->has_exact_repair_proof()) finish.template operator()<true>();
      else finish.template operator()<false>();
      check(cudaGetLastError(), "CUDA full-window projection");
      return;
    }
    compute_segments(shots, index, result, true);
  }
  void transfer_run(size_t shots, bool logical, size_t index) {
    auto& slot = transport(logical).slots[index];
    if (!compact(logical)) slot.input.upload(slot.pinned_input.data(), shots * shape().check_count, stream);
    compute_pack(shots, logical, index);
    const size_t width = logical ? logical_count : shape().bit_count;
    slot.download(shots * (width + 1) + 1 + tail_bytes(), stream);
  }
  void execute(size_t shots, bool logical, size_t slot, bool streamed) {
    auto launch = [&] {
      if (streamed) compute_pack(shots, logical, slot);
      else transfer_run(shots, logical, slot);
    };
    // Partial windows and physical calls launch their own segment executables; a full window's logical call is
    // one chunk graph.
    if (!options.use_cuda_graph || !(plan.full_window() && logical)) {
      launch();
      return;
    }
    // A caller may reuse a borrowed inner between joined window calls. Its
    // buffers can then move without changing this owner's scratch capacity.
    refresh_inner_generations();
    const size_t cached = graph_capacity();
    for (size_t i = 0; i < cached; ++i) {
      auto &entry = graphs[i];
      if (entry.executable && entry.shots == shots && entry.logical == logical &&
          entry.slot == slot && entry.streamed == streamed) {
        check(cudaGraphLaunch(entry.executable, stream), "launch CUDA window graph");
        entry.age = ++age;
        ++launches;
        return;
      }
    }
    // Warm all existing inner owners before capture; captured calls allocate
    // nothing and publish no intermediate host arrays or metadata.
    launch();
    stream.synchronize();
    refresh_inner_generations();
    auto &entry = *std::min_element(graphs.begin(), graphs.begin() + cached,
        [](const auto &a, const auto &b) { return a.age < b.age; });
    entry.clear();
    capture_graph(stream, entry, launch, "begin CUDA window graph", "end CUDA window graph",
                  "instantiate CUDA window graph");
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
    count_host_nodes(entry.graph);
#endif
    entry.shots = shots;
    entry.logical = logical;
    entry.slot = slot;
    entry.streamed = streamed;
    entry.age = ++age;
    ++captures;
  }
};

template <class T>
SlidingWindowDecoder<T>::SlidingWindowDecoder(const WindowPlan &plan,
    std::vector<Pipeline<T> *> engines, const PCM *logical, size_t chunk_shots)
    : SlidingWindowDecoder(std::make_shared<WindowPlan>(plan),
                           std::move(engines), logical, chunk_shots) {}
template <class T>
SlidingWindowDecoder<T>::SlidingWindowDecoder(std::shared_ptr<const WindowPlan> plan,
    std::vector<Pipeline<T> *> engines, const PCM *logical, size_t chunk_shots) {
  if (!plan) throw std::invalid_argument("CUDA window plan is null");
  if (engines.empty() || !engines.front())
    throw std::invalid_argument("one CUDA inner decoder is required per window");
  DeviceGuard guard(engines.front()->options().gpu.device_id);
  auto bound=bind_inners<T>(*plan,engines);
  impl_ = std::make_unique<Impl>(std::move(plan), bound, logical, chunk_shots);
}
template <class T>
SlidingWindowDecoder<T>::SlidingWindowDecoder(std::shared_ptr<const WindowPlan> plan,
    std::vector<SectorDecoderT<T>*> engines,const PCM* logical,size_t chunk_shots,
    const SectorModel* proof_model) {
  if(!plan)throw std::invalid_argument("CUDA window plan is null");
  if(engines.empty() || !engines.front())throw std::invalid_argument("one CUDA inner decoder is required per window");
  // The proof scope, certified natively on the enclosing whole model against this window's own matrices.
  sector_detail::LogicalSectorScope scope;
  if (proof_model) {
    if (!logical) throw std::invalid_argument("window: logical-sector inners need logical observables");
    scope = sector_detail::logical_sector_scope(*proof_model, plan->materialise_pcm(), logical);
  }
  DeviceGuard guard(engines.front()->execution().device_id);
  auto bound=bind_inners<T>(*plan,engines);
  impl_=std::make_unique<Impl>(std::move(plan),bound,logical,chunk_shots,
                              std::move(scope.rows),
                              proof_model ? scope.sector : -1);
  for (auto* engine : engines)
    if (std::find(impl_->sectors.begin(), impl_->sectors.end(), engine) == impl_->sectors.end()) {
      impl_->sectors.push_back(engine);
      // This window's memory is priced beside scratch of the inners' own, not beside another window's region.
      engine->own_scratch();
      ++engine->leases().composers;
    }
  impl_->prepare_ahead();
  impl_->budgeted = std::all_of(impl_->sectors.begin(), impl_->sectors.end(), [](const auto* inner) {
    const auto& e = inner->execution();
    return e.memory_budget_bytes || e.memory_budget_fraction;
  });
  impl_->compose_chunk(impl_->physical_refusal != nullptr);
}
template <class T> SlidingWindowDecoder<T>::~SlidingWindowDecoder() {
  if (impl_) {
    NoThrowDeviceGuard guard(impl_->options.device_id);
    impl_.reset();
  }
}
template <class T>
void SlidingWindowDecoder<T>::batch_decode_host(std::span<const uint8_t> syndromes, size_t shots,
    std::span<uint8_t> output, bool logical, bool raise_unsatisfied, bool packed_rows, size_t stride) {
  auto &p = *impl_;
  if (p.live && p.live->active())
    throw std::logic_error("close the active CUDA window stream before batch decoding");
  const auto &h = p.shape();
  if (logical && !p.logical_present)
    throw std::invalid_argument("window decoder has no logical observables");
  if (!logical && p.physical_refusal) throw std::invalid_argument(p.physical_refusal);
  const size_t width = logical ? p.logical_count : h.bit_count;
  const HostBatch batch{syndromes, output, shots, size_t(h.check_count), width, packed_rows,
                        packed_rows ? stride : size_t(h.check_count)};
  batch.require_shape("CUDA window batch shape mismatch");
  if (!packed_rows) require_binary_syndrome(syndromes, "syndrome entries must be binary");
  p.host_satisfied.assign(shots, 0);
  if (!shots) {
    for (size_t i = 0; i < p.counted.size(); ++i) p.publish_counted(i, 0);  // ran no solve
    return;
  }
  // The zero row (Pipeline's): an all-zero shot's windows are all-zero, so a later one
  // republishes the first's satisfied row, its inners running no solve. A full window's
  // delegated call keeps its own (the owner's).
  const bool delegated = p.plan.full_window() && !logical;
  const bool zero_shot = shots == 1 && !delegated && all_zero_row(syndromes);
  auto& zero = p.zero_rows[logical];
  if (zero_shot && zero.held) {
    batch.publish(zero.row.data(), 0, 1);
    p.host_satisfied[0] = 1;
    for (size_t i = 0; i < p.counted.size(); ++i) p.publish_counted(i, 0);
    return;
  }
  DeviceGuard guard(p.options.device_id);
  if (delegated) {
    // A full window uses its inner's own host chunk. Release retained logical or live storage
    // if that reservation needs the whole budget. The inner enforces its own admission.
    if (p.budgeted && p.outer_device_bytes()) {
      auto* inner = p.sectors.front();
      inner->admit();
      const size_t chunk = std::min(shots, inner->execution().chunk_shots);
      const size_t growth = inner->growth_bytes(chunk, true, p.options.stream_chunks && shots > chunk);
      if (p.sector_window_bytes() + growth > inner->automatic_chunk_record().owner_budget) {
        p.release();
        p.admitted = false;
      }
    }
    p.engines.front()->batch_decode(batch);
    p.host_satisfied = p.engines.front()->satisfied();
    // A positive inner verdict is already an exact proof on the validated
    // original matrix, and so is a repair inner's negative one (as on the
    // device route, finish_full_window<true>). A negative BP convergence flag
    // (BP checking disabled, the zero-budget route) needs the window API's
    // independent proof, not a false failure report.
    // A full window's one template is H itself.
    const auto& global = p.plan.window_template(0).pcm;
    const LogicalSource rows{syndromes.data(), shots, batch.stride, packed_rows};
    const LogicalSource faults{output.data(), shots, batch.bytes(width), packed_rows};
    if (!p.engines.front()->has_exact_repair_proof())
    for (size_t shot = 0; shot < shots; ++shot) {
      if (p.host_satisfied[shot]) continue;
      bool proven = true;
      for (int r = 0; r < h.check_count && proven; ++r) {
        uint8_t value = rows.bit(shot, size_t(r));
        for (int e = global.csr_ptr[r]; e < global.csr_ptr[r + 1]; ++e)
          value ^= faults.bit(shot, size_t(global.csr_ind[e]));
        proven = value == 0;
      }
      p.host_satisfied[shot] = proven;
    }
  } else {
    // The inners' repair counters report this call's solves, published before any rethrow:
    // the last parsed packet's values, or, when unwinding, the counters read once the stream joins.
    bool parsed = false;
    struct Publish {
      Impl& p; const bool& parsed; const int unwinding = std::uncaught_exceptions();
      ~Publish() {
        if (std::uncaught_exceptions() > unwinding) try {
          check(cudaStreamSynchronize(p.stream), "join CUDA window repair count");
          for (size_t i = 0; i < p.counted.size(); ++i)
            check(cudaMemcpy(&p.counted_values[i], p.counted_counter(i), sizeof(unsigned long long),
                             cudaMemcpyDeviceToHost), "read CUDA window repair count");
        } catch (...) {}
        else if (!parsed) return;
        for (size_t i = 0; i < p.counted.size(); ++i) p.publish_counted(i, p.counted_values[i]);
      }
    } publish{p, parsed};
    const bool compact = p.compact(logical);
    const size_t held = logical ? p.logical_capacity : p.capacity;
    const size_t warm = !p.sectors.empty() && p.retry_shots && held >= p.options.chunk_shots
                            ? p.options.chunk_shots : 0;
    p.compose_call(shots, logical);
    auto& transport = p.transport(logical);
    // A slot's source is read while its chunk is enqueued; the lease ends with the call.
    struct SourceLease {
      Impl& p;
      ~SourceLease() { p.logical_sources = {}; }
    } sources{p};
    for (auto* inner : p.sectors) inner->admit();  // an inner left pending by its own failure
    // A one-shot compact call launches ahead the windows its syndrome leaves on their original rows; a call that
    // publishes nothing so runs below, in series.
    const LogicalSource source{h.check_count ? syndromes.data() : nullptr, shots, batch.stride, packed_rows};
    const unsigned clean = shots == 1 && compact && !p.ahead_owners.empty() ? p.clean_windows(source) : 0;
    if (!clean || !p.decode_ahead(source, clean, batch))
    // A capacity shortfall in any inner or in the outer buffers releases the whole window.
    // Only a failed full chunk or a failed attempt to grow it lowers the window's cap.
    for (size_t chunk = p.call_chunk();;) {
      const bool streaming = p.options.stream_chunks && shots > chunk;
      try {
        p.reserve(std::min(shots, chunk), streaming, logical);
#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
        finite_logical_reservation = {p.correction.bytes(), transport.slots[0].input.bytes(),
            transport.slots[0].pinned_input.bytes(), transport.slots[0].result.bytes(),
            transport.slots[0].pinned_result.bytes(), p.stage[0].bytes(), p.stage_pinned[0].bytes()};
#endif
        const auto bytes = [&](size_t count) { return count * (width + 1) + 1 + p.tail_bytes(); };
        const auto execute = [&](size_t slot, size_t count, bool streamed) { p.execute(count, logical, slot, streamed); };
        const auto publish_packet = [&](const uint8_t* packed, size_t first, size_t count) {
          if (packed[count * (width + 1)])
            throw std::runtime_error("CUDA window inner decoder produced non-finite posterior state");
          batch.publish(packed, first, count);
          std::memcpy(p.host_satisfied.data() + first,
                      packed + count * width, count);
          for (size_t i = 0; i < p.counted.size(); ++i) {
            unsigned long long value = 0;
            for (int b = 0; b < 8; ++b)
              value |= static_cast<unsigned long long>(packed[count * (width + 1) + 1 + 8 * i + b]) << (8 * b);
            p.counted_values[i] = value;
          }
          parsed = true;
        };
        if (compact)
          transport.run_prepared(shots, 0, chunk, streaming, p.stream,
              [&](std::span<uint8_t>, size_t first, size_t count) {
                const size_t slot = (first / chunk) % (streaming ? 2 : 1);
                p.logical_sources[slot] = {h.check_count ? syndromes.data() + first * batch.stride : nullptr,
                                           count, batch.stride, packed_rows};
              }, bytes, execute, publish_packet);
        else
          transport.run(batch, chunk, streaming, p.stream, bytes, execute, publish_packet);
        if (p.budgeted && !p.options.use_cuda_graph) p.refresh_inner_generations();
        break;
      } catch (const SectorMemoryShortfall&) {
      } catch (const RepairMemoryShortfall&) {
      } catch (const CudaError& error) {
        if (error.code() != cudaErrorMemoryAllocation) throw;
        clear_refused_allocation();
      }
      const size_t failed = std::min(shots, chunk);
      p.release(failed == 1);
      if (failed == 1) {
        p.admitted = false;
        throw std::invalid_argument("CUDA window: cannot fit one shot in free device memory");
      }
      const bool grew = warm && failed > warm;
      const size_t next = grew ? warm : failed / 2;
      if (failed == chunk || grew) {
        p.options.chunk_shots = next;
        p.retry_shots = 0;
      }
      chunk = next;
      if (!p.pipelines.empty()) {
        // Priced inners: the retry composes against the memory now free, keeping the device reserve,
        // and the next call composes again, back to the full chunk once the memory is.
        p.compose_chunk(logical);
        p.options.chunk_shots = chunk = std::min(chunk, p.options.chunk_shots);
        p.admitted = false;
      }
    }
  }
  if (raise_unsatisfied && std::find(p.host_satisfied.begin(), p.host_satisfied.end(), 0)
                              != p.host_satisfied.end())
    throw std::runtime_error("sliding window failed to satisfy one or more batch syndromes");
  if (zero_shot && p.host_satisfied[0]) {
    batch.keep(zero.row);
    zero.held = true;
  }
}
template <class T>
const std::vector<uint8_t> &SlidingWindowDecoder<T>::satisfied() const noexcept {
  return impl_->host_satisfied;
}
template <class T>
size_t SlidingWindowDecoder<T>::device_workspace_bytes() const noexcept {
  const auto &p = *impl_;
  if (!p.sectors.empty()) return p.sector_window_bytes();
  size_t bytes = p.outer_device_bytes();
  // A repeated engine pointer is one retained owner.
  for (size_t i = 0; i < p.engines.size(); ++i)
    if (std::find_if(p.engines.begin(), p.engines.begin() + i, [&](const auto& inner) {
          return inner->identity() == p.engines[i]->identity();
        }) == p.engines.begin() + i)
      bytes += p.engines[i]->decoder_workspace_bytes();
  // Shared inners' carved scratch is the arena's, counted once.
  for (const auto& inner : p.pipelines) bytes -= std::min(bytes, inner.scope.carved);
  return bytes + p.arena.bytes();
}
template <class T>
size_t SlidingWindowDecoder<T>::pinned_workspace_bytes() const noexcept {
  const auto &p = *impl_;
  size_t bytes = p.io.pinned_bytes() + p.logical_io.pinned_bytes() + p.stage_pinned[0].bytes() +
      p.stage_pinned[1].bytes() + p.ahead_pinned_bytes() + (p.live ? p.live->pinned_bytes() : 0);
  for (size_t i = 0; i < p.engines.size(); ++i)
    if (std::find_if(p.engines.begin(), p.engines.begin() + i, [&](const auto& inner) {
          return inner->identity() == p.engines[i]->identity();
        }) == p.engines.begin() + i)
      bytes += p.engines[i]->pinned_workspace_bytes();
  return bytes;
}
template <class T>
size_t SlidingWindowDecoder<T>::window_workspace_bytes() const noexcept {
  const auto &p = *impl_;
  return p.inner_workspace->bytes() + p.io.device_bytes() + p.io.pinned_bytes() +
      p.logical_io.device_bytes() + p.logical_io.pinned_bytes() + p.correction.bytes() +
      p.local_target.bytes() + p.local_output.bytes() + p.error.bytes() +
      p.active_residual.bytes() + p.logical_parity.bytes() + p.logical_valid.bytes() + p.stage[0].bytes() +
      p.stage[1].bytes() + p.stage_pinned[0].bytes() + p.stage_pinned[1].bytes() + p.ahead_device_bytes() +
      p.ahead_pinned_bytes() + stream_workspace_bytes();
}
template <class T> size_t SlidingWindowDecoder<T>::graph_launches() const noexcept {
  return impl_->launches + (impl_->live ? impl_->live->launches : 0);
}
template <class T> size_t SlidingWindowDecoder<T>::graph_captures() const noexcept {
  return impl_->captures + (impl_->live ? impl_->live->captures : 0);
}
template <class T> size_t SlidingWindowDecoder<T>::chunk_shots() const noexcept {
  return impl_->call_chunk();
}
template <class T> void SlidingWindowDecoder<T>::trim() {
  auto& p = *impl_;
  if (p.sectors.empty()) throw std::invalid_argument("CUDA window trim() requires sector inners");
  for (auto* inner : p.sectors)
    if (inner->leases().sessions)
      throw std::logic_error("close the live CUDA window stream over these inners before trim()");
  DeviceGuard guard(p.options.device_id);
  p.release(true);
  p.options.chunk_shots = p.chunk_record.chunk;  // the last composition, until recomposed
  p.admitted = false;
}
template <class T> const WindowChunkRecord& SlidingWindowDecoder<T>::composed_chunk_record() const noexcept {
  return impl_->chunk_record;
}
template<class T> void SlidingWindowDecoder<T>::start_stream(size_t shots, bool publish_corrections) {
  auto& p = *impl_;
  // Refused before anything below runs: they recompose, re-admit and re-carve the inners a live session decodes with.
  if (p.live && p.live->active()) throw std::logic_error("CUDA window stream is already active");
  if (p.physical_refusal && publish_corrections)
    throw std::invalid_argument("window: a logical-sector window streams with publish_corrections=False: its "
                                "commitments' physical corrections certify the proof sector only");
  DeviceGuard guard(p.options.device_id);
  try {
    // Only a recovery retains the automatic sector window's current route.
    p.claim_inners();
    const bool recovering = p.admitted && !p.sectors.empty();
    p.recheck(shots, publish_corrections);
    if (!p.admitted && !p.memory_limit) p.compose_chunk((p.budgeted || recovering) && p.composed_logical);
    for (auto* inner : p.sectors) inner->admit();
    if (!shots || shots > p.call_chunk())
      throw std::invalid_argument("CUDA window stream shots must be between 1 and chunk_shots");
    p.prepare_shared(shots);
    if (p.budgeted) {
      // Live sessions have an exact cohort. Include their private buffers and the shared
      // adapter, and price the distinct owners before a commitment can grow any of them.
      const size_t bytes = p.sector_window_bytes() + p.sector_live_growth(shots, publish_corrections);
      if (bytes > p.memory_limit)
        throw std::invalid_argument("CUDA window: memory_budget cannot fit the live stream cohort");
      p.admitted = false;  // a later finite call prices the live storage, even after a failed start
    }
    p.live_buffers().start(shots, publish_corrections);
  } catch (const CudaError& error) {
    // A start refused for memory leaves no stale status for the next session's first launch.
    if (error.code() == cudaErrorMemoryAllocation) clear_refused_allocation();
    throw;
  }
  for (auto* inner : p.sectors) ++inner->leases().sessions;
}
template<class T> int SlidingWindowDecoder<T>::stream_next_round() const {
  return impl_->live_state().next_round();
}
template<class T> std::vector<int> SlidingWindowDecoder<T>::stream_next_rows() const {
  return impl_->live_state().next_rows();
}
template<class T> void SlidingWindowDecoder<T>::stream_push_round(int round, std::span<const uint8_t> values) {
  DeviceGuard guard(impl_->options.device_id);
  impl_->live_state().push(round, values);
}
template<class T> bool SlidingWindowDecoder<T>::stream_decode_ready() {
  DeviceGuard guard(impl_->options.device_id);
  auto& live = impl_->live_state();
  if (impl_->prepared) impl_->prepare_shared(live.shots());
  return live.decode_ready();
}
template<class T> const WindowStreamCommit& SlidingWindowDecoder<T>::stream_pending() const {
  return impl_->live_state().pending();
}
template<class T> void SlidingWindowDecoder<T>::stream_acknowledge() { impl_->live_state().acknowledge(); }
template<class T> void SlidingWindowDecoder<T>::stream_finish(std::span<uint8_t> logical, std::span<uint8_t> satisfied) {
  DeviceGuard guard(impl_->options.device_id);
  impl_->live_state().finish(logical, satisfied);
}
template<class T> void SlidingWindowDecoder<T>::stream_close() {
  DeviceGuard guard(impl_->options.device_id);
  if (!impl_->live || !impl_->live->active()) return;
  impl_->live->close();
  for (auto* inner : impl_->sectors) --inner->leases().sessions;
}
template<class T> size_t SlidingWindowDecoder<T>::stream_shots() const { return impl_->live_state().shots(); }
template<class T> bool SlidingWindowDecoder<T>::stream_publishes_corrections() const {
  return impl_->live_state().publishes();
}
template<class T> const char* SlidingWindowDecoder<T>::physical_refusal() const noexcept {
  return impl_->physical_refusal;
}
template<class T> size_t SlidingWindowDecoder<T>::stream_logical_count() const noexcept { return impl_->logical_count; }
template<class T> size_t SlidingWindowDecoder<T>::stream_workspace_bytes() const noexcept {
  return impl_->live ? impl_->live->device_bytes() + impl_->live->pinned_bytes() : 0;
}
template<class T> size_t SlidingWindowDecoder<T>::stream_row_capacity() const noexcept {
  return impl_->live ? impl_->live->row_capacity() : 0;
}
template class SlidingWindowDecoder<float>;
template class SlidingWindowDecoder<double>;
}  // namespace ldpc::gpu

#if defined(LDPC_CUDA_WINDOW_LOOKUP_TEST)
#include "window_stream_lookup_test.inc"
#endif

#if defined(LDPC_CUDA_WINDOW_FINITE_TEST)
#include "window_finite_logical_test.inc"
#endif
