// gpu/bp_decoder.hpp
//
// BpDecoderGpu, BP on CUDA. It takes the same byte syndromes and gives the same
// posterior LLRs as the CPU decoder. Allocation and launches stay in
// bp_decoder.cu, so that host code can include this header.

#pragma once
#include <algorithm>
#include <memory>
#include <span>
#include <vector>

#include "../../../core/pcm.hpp"
#include "../../core/gpu/gpu_options.hpp"
#include "../shared/bp_options.hpp"
#include "../shared/bp_channel_adapter.hpp"
#include "../../core/gpu/device_types.hpp"
#include "../../core/gpu/channel.hpp"
namespace ldpc {
template <class T> class SerialScheduleEnsembleGpu;
namespace gpu { template <class T> class Pipeline; class BufferPlan; }
// Prepared kernel resources, not measured occupancy or retained allocation.
struct GpuBpStagingInfo {
    const char* mode = "global";
    std::size_t dynamic_shared_bytes = 0, static_shared_bytes = 0;
    int registers_per_thread = 0, resident_blocks_per_sm = 0;
    // A chunk of one shot runs on a thread-block cluster of
    // one_shot_cluster_blocks blocks of one_shot_cluster_threads when that is
    // more than one (the cluster keeps the state in device memory, even an
    // integer owner's whose block launches stage it); otherwise a launch of at
    // most wide_shots shots runs at wide_threads, the widest block the entry
    // holds (flooding: as wide as it needs), and every larger one at batch_threads when the owner set one, else
    // at the configured width, a one-shot launch at no fewer than 256 threads.
    int one_shot_cluster_blocks = 1, one_shot_cluster_threads = 0;
    // A launch of n > 1 shots runs n clusters of cluster_blocks(n) blocks: the
    // largest halving of the one-shot cluster at which n clusters fill at most
    // the device's multiprocessors and are resident at once (cluster_shots[k]
    // shots at 2^k blocks, 0 where none). Otherwise it keeps one block a shot.
    std::size_t cluster_shots[5] = {};
    std::size_t wide_shots = 0;
    int wide_threads = 0, batch_threads = 0;
    // A staged integer horizontal owner that holds its prior codes' parity runs
    // a launch of more than staged_shots shots (one a multiprocessor) on its
    // device-memory entry, which tracks that parity in global_bytes of dynamic
    // shared memory; every other owner stages every launch it stages.
    std::size_t staged_shots = static_cast<std::size_t>(-1), global_bytes = 0;
    const char* launch_mode(std::size_t shots) const noexcept { return shots > staged_shots ? "global" : mode; }
    std::size_t launch_bytes(std::size_t shots) const noexcept {
        return shots > staged_shots ? global_bytes : dynamic_shared_bytes;
    }
    int cluster_blocks(std::size_t shots) const noexcept {
        if (shots == 1) return one_shot_cluster_blocks;
        for (int k = 4; k > 0; --k)
            if (shots && shots <= cluster_shots[k]) return 1 << k;
        return 1;
    }
    bool clustered(std::size_t shots) const noexcept { return cluster_blocks(shots) > 1; }
    int launch_threads(std::size_t shots, int configured) const noexcept {
        return clustered(shots) ? one_shot_cluster_threads : shots <= wide_shots ? wide_threads
               : batch_threads ? batch_threads
               : shots == 1 ? std::max(configured, std::min(256, wide_threads)) : configured;
    }
};
template <class T>
class BpDecoderGpu {
   public:
    // Optional int8 master priors retain double ranks while T remains the
    // published posterior type. The constructor does not retain the pointer.
    BpDecoderGpu(const PCM&, const std::vector<T>& channel_llrs, const BpOptions<T>&,
                 GpuOptions = {}, const std::vector<int>& serial_order = {},
                 const std::vector<double>* quantization_llrs = nullptr);
    BpDecoderGpu(const PCM&, BpChannelInput<T>, const BpOptions<T>&,
                 GpuOptions = {}, const std::vector<int>& serial_order = {},
                 const std::vector<double>* quantization_llrs = nullptr);
    ~BpDecoderGpu();
    BpDecoderGpu(BpDecoderGpu&&) noexcept;
    BpDecoderGpu& operator=(BpDecoderGpu&&) noexcept;
    BpDecoderGpu(const BpDecoderGpu&) = delete;
    BpDecoderGpu& operator=(const BpDecoderGpu&) = delete;
    const std::vector<unsigned char>& decode(const std::vector<unsigned char>&);
    void batch_decode_flat(std::span<const unsigned char> syndromes, std::size_t shots,
                           std::span<unsigned char> output);
    void batch_decode(const std::vector<std::vector<unsigned char>>& syndromes,
                      std::vector<std::vector<unsigned char>>& output);
    // Internal asynchronous pipeline seam. Pointers belong to device_id;
    // the caller synchronises stream before reusing this decoder or buffers.
    // `history` (n values a shot) receives each shot's round-minimum LLR plane
    // (decoders/core/llr_history.hpp), folded after every completed round: a
    // failed shot's row is its hand-off row, a converged shot's is never read
    // (an integer owner folds codes in its own workspace and writes only a
    // failed shot's row, dequantised, at the kernel's exit); null keeps none.
    void decode_device(const unsigned char* syndromes, unsigned char* output, T* posteriors,
                       unsigned char* converged, int* iterations, std::size_t shots, void* stream,
                       T* history = nullptr);
    const std::vector<int>& batch_iterations() const noexcept;
    const std::vector<unsigned char>& batch_converged() const noexcept;
    const std::vector<T>& batch_posteriors() const noexcept;
    const BpOptions<T>& options() const noexcept;
    const GpuOptions& gpu_options() const noexcept;
    GpuBpStagingInfo staging_info() const noexcept;
    // Admits the history twins' launch shape (their own clusters) before any
    // call hands decode_device a plane: a pipeline that keeps the round-minimum
    // history calls it at construction, outside any graph capture. The shape
    // reads back as history_staging_info (staging_info until it is prepared).
    void prepare_history();
    GpuBpStagingInfo history_staging_info() const noexcept;
    const std::string& effective_order_fingerprint() const noexcept;
    // Internal composition seam: all pointers refer to this owner's device.
    gpu::BpDevicePlan<T> device_plan() const noexcept;
    int bit_count() const noexcept;
    int check_count() const noexcept;
    std::size_t device_workspace_bytes() const noexcept;
    // Internal owner-scoped composition seam, for ensemble construction: share
    // graph/channel; reuse quantised priors only at the same format, while
    // preparing this member's own min-sum coefficients. Schedules/orders and
    // mutable decode state stay private.
    BpDecoderGpu shared_member(const BpOptions<T>&, const std::vector<int>& order,
                              const GpuOptions&) const;
    // Immutable bytes are separate from workspace and counted once per shared owner.
    std::size_t device_model_bytes() const noexcept;
    std::vector<unsigned char> decoding;
    std::vector<T> decoding_llrs;
    int iterations_run = 0;
    bool last_syndrome_satisfied = false;

   private:
    // Immutable geometry, borrowed only during ensemble preparation:
    // the longest column, the most rows one of the order's waves can queue
    // for a rescan (0 below the queue's gate or off the vertical min-sum axis),
    // and the most units (rows or columns) one of its waves holds; and how many
    // of its waves hold fewer units than `warps`.
    int max_column_degree() const noexcept;
    int queue_rows() const noexcept;
    int widest_wave() const noexcept;
    int narrow_waves(int warps) const noexcept;
    void prepare_device(std::size_t);
    void append_workspace(gpu::BufferPlan&, std::size_t);
    template <class> friend class SerialScheduleEnsembleGpu;
    template <class> friend class gpu::Pipeline;
    struct Impl;
    explicit BpDecoderGpu(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
};
extern template class BpDecoderGpu<float>;
extern template class BpDecoderGpu<double>;
}  // namespace ldpc
