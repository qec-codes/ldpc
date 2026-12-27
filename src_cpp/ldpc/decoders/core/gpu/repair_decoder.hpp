// repair_decoder.hpp
//
// The host interface of the CUDA repair decoders, LSD and OSD. CUDA resources stay behind the Impl pointer, and each
// algorithm lives in the gpu/ directory of its family.
#pragma once
#include "../../../core/pcm.hpp"
#include "../../lsd/lsd_options.hpp"
#include "../../osd/osd_options.hpp"
#include "gpu_options.hpp"
#include "active_shots.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
namespace ldpc::gpu {
template<class T> class Pipeline;
template<class T> class SectorDecoderT;
class BufferPlan;
class BufferWatch;
// The LSD owner's refusal of a positive refinement off the kernels that run the second stage (RepairDecoder::
// refine_fits); Python's omitted-refinement fallback reads its opening words (_REFINEMENT_REFUSALS).
inline constexpr const char* kLsdRefineRefusal =
    "CUDA LSD: refinement runs on the ordinary, wide and wider kernels only: bits_per_step=1, no lsd_local_columns, no more "
    "checks than bits and at most 22,528 checks (8,192 above 512 cooperative_threads, 2,048 at 32)";
template <class T, bool Local> class RepairDecoder {
  public:
    using Options = std::conditional_t<Local, LsdOptions<T>, OsdOptions<T>>;
    explicit RepairDecoder(const PCM &, Options = {}, GpuOptions = {});
    // LSD: whether a positive lsd_refine runs on `pcm` under `options` and `execution` (the constructor refuses it
    // otherwise, kLsdRefineRefusal): bits_per_step=1, pivot-labelled dense rows and a kernel with a refine
    // instance at the launch width. OSD: always.
    static bool refine_fits(const PCM &pcm, const Options &options, const GpuOptions &execution) noexcept;
    ~RepairDecoder();
    RepairDecoder(RepairDecoder &&) noexcept;
    RepairDecoder &operator=(RepairDecoder &&) noexcept;
    RepairDecoder(const RepairDecoder &) = delete;
    RepairDecoder &operator=(const RepairDecoder &) = delete;
    void set_channel_probs(const std::vector<T> &);
    void set_channel_llrs(const std::vector<T> &);
    const std::vector<uint8_t> &solve(const std::vector<uint8_t> &, const std::vector<T> &);
    const std::vector<uint8_t> &decode(const std::vector<uint8_t> &);
    const std::vector<uint8_t> &solve_logical(const std::vector<uint8_t> &, const std::vector<T> &);
    const std::vector<uint8_t> &decode_logical(const std::vector<uint8_t> &);
    void set_logical_observables(const PCM &, bool enable_logical_only = true);
    void clear_logical_observables();
    bool has_logical_observables() const noexcept;
    int logical_observable_count() const noexcept;
    bool get_logical_only() const noexcept;
    void set_logical_only(bool);
    bool last_satisfied() const noexcept;
    int bit_count() const noexcept;
    int check_count() const noexcept;
    void batch_decode(const std::vector<std::vector<uint8_t>> &,
                      std::vector<std::vector<uint8_t>> &, int num_threads = 0);
    void batch_decode_logical(const std::vector<std::vector<uint8_t>> &,
                              std::vector<std::vector<uint8_t>> &, int num_threads = 0);
    // Internal composition seam: borrowed device blocks, LLR stride 0 means
    // broadcast channel. Enqueues on caller stream; caller joins before reuse. Without `refine` the solve stops at
    // order 0 whatever the options say.
    void solve_device(const uint8_t *syndromes, const T *llrs, uint8_t *corrections,
                      uint8_t *satisfied, size_t shots, size_t llr_stride, void *stream,
                      const uint8_t *active = nullptr, ActiveShots compact = {}, bool refine = true);
    // LSD's second stage (lsd_refine): the fixed-point prior weights (one a bit, the host's
    // channel_detail::fixed_prior_weights) and the owner's constants, set by the composing owner before it
    // plans or solves (a standalone owner's set_channel_* sets its own); the device converts nothing. A no-op
    // at lsd_refine 0.
    void set_refine_priors(std::vector<std::int64_t> weights, lsd_detail::RefineConstants constants);
    // The second stage's lsd_refine_* counts, in lsd_detail::RefineTotals order, over the solves since the
    // owner's last reset_refine_counts (enqueued on its stream). keep_refine_counts allocates them (lsd_refine
    // > 0), or, given `shared`, counts into those seven words instead, which their owner zeroes and reads (this
    // owner's reset and read then do nothing). set_refine_shots folds the rows of the next solves into shots: row r is shot ((r / div) % mod),
    // mod 0 meaning none, counted once each through `shot_flags`, one word a shot the owner zeroes; null keeps
    // every row its own shot. refine_counts joins `stream`.
    void keep_refine_counts(unsigned long long* shared = nullptr);
    void reset_refine_counts(void* stream);
    void set_refine_shots(unsigned* shot_flags, int div, int mod) noexcept;
    lsd_detail::RefineTotals refine_counts(void* stream) const;
    size_t device_workspace_bytes() const noexcept;
    // Retained buffer payload capacity; excludes CUDA opaque/allocator overhead.
    size_t device_immutable_bytes() const noexcept;
    size_t device_owned_bytes() const noexcept;
    // Prepared occupancy/chunk/byte bound.
    size_t worker_slot_limit() const noexcept;
    size_t worker_slot_bytes() const noexcept;
    const char* worker_limit_reason() const noexcept;
    // The scratch budget in force: the configured bytes, or the device's
    // resolution of an omitted one (gpu::kRepairBudgetFromDevice).
    size_t workspace_budget_bytes() const noexcept;
    // Block width of a single-shot solve (the widest its kernel launches).
    int one_shot_threads() const noexcept;
    // Queries include the compact owner's dense overflow pool. The last-price
    // witnesses describe this owner's latest query, or the dense pool when only
    // batch one has run. They are not a driver-wide peak-memory measurement.
    size_t headroom_query_count() const noexcept;
    size_t last_admission_free_bytes() const noexcept;
    size_t last_growth_peak_bytes() const noexcept;

  private:
    template<class> friend class Pipeline;
    template<class> friend class SectorDecoderT;
    // Admit all scratch, including compact LSD's dense overflow pool, before
    // a composing owner starts transport. Does not enqueue a synthetic solve.
    void prepare_device(size_t);
    void append_workspace(BufferPlan&, size_t count, size_t slots);
    void watch_workspace(BufferWatch&);
    // The entries watch_workspace observes, so a composing owner sizes its watch from its configuration.
    size_t watch_entries() const noexcept;
    // The mutable scratch walk back to empty (the next solve regrows it). The composing owner
    // joins every stream that may read it and drops captured launches first.
    void release_workspace() noexcept;
    // notify(context) runs before any scratch growth (a dense overflow pool's included) moves
    // a pointer, so a composing owner invalidates the launches it captured over this one.
    void set_before_growth(void (*notify)(void*) noexcept, void* context) noexcept;
    void restrict_workspace(size_t count, size_t slots) noexcept;
    // A composing owner's launches of at most wide_launch_shots() rows (four
    // per SM; zero until set) run at the one-shot width, larger ones at
    // cooperative_threads. A directly constructed owner keeps zero.
    void fit_launch_to_count() noexcept;
    size_t wide_launch_shots() const noexcept;
    // The LSD-0 kernel a solve of `rows` rows launches first (lsd0, lsd0-wide,
    // lsd0-wider, radix or one-warp, "+certified" where certified waves run, "+refine" with the
    // second stage); OSD: nullptr.
    const char* kernel_variant(size_t rows) const noexcept;
    // Every LSD-0 kernel solves of lo..hi rows can launch, the hi-row solve's
    // first, joined by '|' (a compact owner's dense overflow pool included).
    std::string kernel_variants(size_t lo, size_t hi) const;
    const std::vector<uint8_t> &solve_host(const std::vector<uint8_t> &, const std::vector<T> &, bool);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    void batch(const std::vector<std::vector<uint8_t>> &, std::vector<std::vector<uint8_t>> &,
               bool);
};
} // namespace ldpc::gpu
