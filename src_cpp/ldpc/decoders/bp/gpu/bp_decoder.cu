// gpu/bp_decoder.cu
//
// BP on CUDA: the kernels' launch entries and the owner BpDecoderGpu (bp_decoder.hpp). One shot runs on one block, or
// on a cluster of blocks. Its dependent iterations stay on the device, and the threads of the block share the nodes of
// a dependency wave, which commute.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../../core/pcm_graph.hpp"
#include "../../../utils/axis_layer_plan.hpp"
#include "../../core/gpu/runtime.hpp"
#include "../../../runtime/memory_budget.hpp"
#include "../../core/gpu/buffer_plan.hpp"
#include "../../core/gpu/device_arena.hpp"
#include "../../core/gpu/capabilities.hpp"
#include "../shared/bp_prior_rank.hpp"
#include "bp_decoder.hpp"
#include "kernels/bp_device.cuh"
#include "kernels/bp_history.cuh"
#include "kernels/bp_flooding_device.cuh"
#include "kernels/bp_vertical_device.cuh"
#include "../../core/channel_llr.hpp"
#include "../../core/detail/configuration_record.hpp"
namespace ldpc {
namespace {
template<class T>std::vector<T> resolve_bp_llrs(BpChannelInput<T> channel) {
    if(bool(channel.llrs)==bool(channel.probabilities))
        throw std::invalid_argument("provide exactly one of channel_probs and channel_llrs");
    if(channel.llrs)return *channel.llrs;
    channel_detail::validate_finite_channel_probabilities(*channel.probabilities);
    std::vector<T> llrs(channel.probabilities->size());
    std::transform(channel.probabilities->begin(),channel.probabilities->end(),llrs.begin(),
                   [](T p){return channel_detail::bsc_prob_to_llr_prevalidated(p);});
    return llrs;
}
// One initialisation/proof/publication body of every round but flooding min-sum's
// (kernels/bp_flooding_device.cuh). The serial min-sum entries are compiled once
// per message format (Bits is 16, 8 or, for the floating type, 0: the format the
// owner prepared), so each holds registers for its own rounds only. The format reaches the rounds as a
// template argument, never as a write to the plan: a written parameter struct
// is copied, which costs the integer entries registers. The product-sum entries
// carry no integer rounds and keep reading the plan's format, as the ensembles'
// member entries do. Bits -1 is that format-reading
// body for the f32 horizontal min-sum entry of a narrow order on heavy rows
// (prepare_staging). Narrow selects an integer entry's
// ceilings the same way (with_format): the plan's when integer_bits narrows
// them, otherwise the format's, compiled in. History folds each completed
// round's posterior into the shot's round-minimum plane before the round's
// convergence check (kernels/bp_history.cuh); only a history twin sets it. A
// floating twin's plane is `history`; an integer twin's is `codes`, in its
// message format, and `history` is the failed shot's hand-off row, written once
// from the plane at the kernel's exit.
template <int Bits>
using HistoryCode = std::conditional_t<Bits == 8, std::int8_t, std::int16_t>;
// The vertical min-sum round reads the kernel's own arguments, which saves it
// registers; the horizontal and product-sum ones take a copy.
template <class Argument, BpSchedule Schedule, BpCheckUpdate Update>
using ShotArgument = std::conditional_t<
    Schedule == BpSchedule::SerialHorizontalCheckwise || Update != BpCheckUpdate::MinSum, Argument, const Argument&>;
template <class T, BpSchedule Schedule, BpCheckUpdate Update, bool Staged, int Bits, bool Compressed, bool Tracked,
          bool Clustered = false, bool Narrow = false, bool History = false>
__device__ __forceinline__ void decode_shot(ShotArgument<gpu::BpDevicePlan<T>, Schedule, Update> p,
                                            ShotArgument<gpu::BpDeviceState<T>, Schedule, Update> base,
                                            const unsigned char* targets, int* iterations,
                                            unsigned char* converged, gpu::BpCheckStore<T> store,
                                            T* history = nullptr, HistoryCode<Bits>* codes = nullptr) {
    static_assert(Bits == 0 || ((Bits == 8 || Bits == 16) && Update == BpCheckUpdate::MinSum) ||
                  (Bits == -1 && std::is_same_v<T, float> && Schedule == BpSchedule::SerialHorizontalCheckwise &&
                   Update == BpCheckUpdate::MinSum && !Staged && !Compressed && !Tracked && !Clustered));
    static_assert(!History || Update != BpCheckUpdate::ProductSumProbabilityRatios);
    static_assert(Update != BpCheckUpdate::MinSum || gpu::capability::serial(Schedule));
    // The vertical min-sum rounds (bp_vertical_round) keep a cell an edge in the b2c array of the message format, and
    // their rows in shared memory where they fit (Staged), and no other message. They read their first round from the
    // model, take the convergence check from the round's own walk and publish the hard bits once, after the rounds.
    constexpr bool vertical = Schedule == BpSchedule::SerialVerticalBitwise && Update == BpCheckUpdate::MinSum;
    constexpr int format = Bits != 0 || Update == BpCheckUpdate::MinSum ? Bits : -1;
    const int bits = format < 0 ? p.message_bits : format;
    // Compressed: the f32 horizontal min-sum entry of a launch the owner
    // compresses (launch_update) keeps its messages in store, a record per row
    // and a sign bit per edge (bp_device.cuh), no c2b or signs; every other
    // entry ignores store.
    static_assert(!Compressed || (std::is_same_v<T, float> && format == 0 && !Staged &&
                                  Schedule == BpSchedule::SerialHorizontalCheckwise &&
                                  Update == BpCheckUpdate::MinSum));
    // Tracked: the f32 horizontal min-sum entry's form for a busy order (prepare,
    // launch_update), and the integer horizontal entries' in device memory (a
    // staged state's refresh and walk read shared memory). When the owner holds
    // the prior's parity (an integer owner its prior codes') it keeps one parity
    // bit per check in shared memory (bp_add_posterior, bp_fixed_flip) and
    // refreshes no hard bit after an iteration: a check reads m / 32 words.
    // Otherwise it refreshes and walks the
    // rows at a check. Either way it publishes the hard bits once, after the
    // iterations.
    static_assert(!Tracked || (Schedule == BpSchedule::SerialHorizontalCheckwise &&
                               Update == BpCheckUpdate::MinSum && !Staged &&
                               ((std::is_same_v<T, float> && format == 0) || format > 0)));
    // Clustered spreads each shot over a thread-block cluster (a few-shot
    // launch, cluster_decode_kernel): its blocks share the shot's lanes, every join spans
    // the cluster (bp_barrier), and the state stays global (an f32 serial
    // horizontal owner's int16 or int8 state too, whose rounds address only
    // lanes and join only through bp_barrier). It is never tracked: each block's
    // check-parity words would see only its own columns' flips.
    static_assert(!Clustered || (Update == BpCheckUpdate::MinSum && !Staged && !Compressed && !Tracked &&
                                 Schedule == BpSchedule::SerialHorizontalCheckwise &&
                                 (Bits == 0 || (std::is_same_v<T, float> && (Bits == 8 || Bits == 16)))));
    int rank, blocks;
    gpu::bp_cluster_shape<Clustered>(rank, blocks);
    const std::size_t shot = blockIdx.x / blocks;
    auto s = base;
    s.posterior += shot * p.n;
    s.hard += shot * p.n;
    if constexpr (History) history += shot * p.n;
    if constexpr (History && Bits > 0) codes += shot * p.n;
    if constexpr (Compressed) {
        store.rows += shot * p.m;
        store.signs += shot * gpu::bp_message_sign_words(p.m, p.e);
    }
    // Only an owner whose rounds write a sign byte an edge keeps one (prepare).
    s.signs += s.signs ? shot * p.e : 0;
    if (bits == 0) {
        if (s.b2c) s.b2c += shot * p.e;
        if constexpr (!Compressed && !vertical) s.c2b += shot * p.e;
        if constexpr (Update != BpCheckUpdate::MinSum) s.temporary += shot * p.e;
        if constexpr (Update != BpCheckUpdate::MinSum) s.prefix += shot * p.e;
        if constexpr (Update == BpCheckUpdate::ProductSum) {
            s.edge_phi += shot * p.e;
            s.phi_sums += shot * p.m;
            s.row_signs += shot * p.m;
        }
    }
    if (bits == 16) {
        s.quantized_posterior += shot * p.n;
        if (s.quantized_b2c) s.quantized_b2c += shot * p.e;
        if constexpr (!vertical) s.quantized_c2b += shot * p.e;
    }
    if (bits == 8) {
        s.quantized_posterior_i8 += shot * p.n;
        if constexpr (!vertical) s.quantized_c2b_i8 += shot * p.e;
        if (s.quantized_b2c_i8) s.quantized_b2c_i8 += shot * p.e;
    }
    using Code = std::conditional_t<Bits == 8, std::int8_t, std::conditional_t<Bits == 16, std::int16_t, T>>;
    using Row = gpu::BpVerticalRow<gpu::BpCell<Code>>;
    [[maybe_unused]] Row* rows = nullptr;
    if constexpr (vertical && !Staged) rows = static_cast<Row*>(s.rows) + shot * p.m;
    if constexpr (Staged) {
        // Only an integer horizontal state or the vertical rows stage
        // (prepare_staging); the floating horizontal entry runs from device memory.
        extern __shared__ __align__(16) unsigned char hot_state[];
        if constexpr (vertical) rows = reinterpret_cast<Row*>(hot_state);
        else {
            static_assert(Bits == 8 || Bits == 16);
            if constexpr (Bits == 16) {
                s.quantized_posterior = reinterpret_cast<std::int16_t*>(hot_state);
                s.quantized_c2b = s.quantized_posterior + p.n;
            } else {
                s.quantized_posterior_i8 = reinterpret_cast<std::int8_t*>(hot_state);
                s.quantized_c2b_i8 = s.quantized_posterior_i8 + p.n;
            }
        }
    }
    const auto* target = targets + shot * p.m;
    const int lane = rank * int(blockDim.x) + int(threadIdx.x), width = blocks * int(blockDim.x);
    // Every block of a cluster reads the whole target, so all take one route.
    const int block_lane = Clustered ? int(threadIdx.x) : lane;
    const int block_width = Clustered ? int(blockDim.x) : width;
    bool nonzero = false;
    for (int r = block_lane; r < p.m; r += block_width) nonzero |= target[r] != 0;
    const bool zero = __syncthreads_or(nonzero) == 0;
    if (zero && p.allow_zero_syndrome_shortcut) {
        // The qualified zero route publishes the same prior payload, a
        // floating prior under the prior bound (gpu::bp_prior), without
        // initialising edge messages or opening vertical rows.
        for (int c = lane; c < p.n; c += width) {
            s.hard[c] = 0;
            s.posterior[c] = bits == 8
                ? T(p.quantized_prior_i8[c]) * p.dequant_step
                : bits == 16
                    ? T(p.quantized_prior[c]) * p.dequant_step
                    : gpu::bp_prior(p, c);
        }
        if (lane == 0) {
            iterations[shot] = 0;
            converged[shot] = 1;
        }
        return;
    }
    // The words start from the prior's parity XOR the target, a warp packing
    // 32 targets with one ballot (a block is whole warps); bp_initialize's
    // barrier orders them before the first flip. A busy owner whose model holds
    // no prior parity passes none.
    unsigned* words = nullptr;
    if constexpr (Tracked)
        if (store.prior_parity) {
            extern __shared__ __align__(16) unsigned char hot_state[];
            words = reinterpret_cast<unsigned*>(hot_state);
            for (int w = lane / 32; w < (p.m + 31) / 32; w += width / 32) {
                const int r = 32 * w + (lane & 31);
                const unsigned ones = __ballot_sync(0xffffffffu, r < p.m && target[r] != 0);
                if ((lane & 31) == 0) words[w] = store.prior_parity[w] ^ ones;
            }
        }
    [[maybe_unused]] Code* posterior;
    if constexpr (Bits == 8) posterior = s.quantized_posterior_i8;
    else if constexpr (Bits == 16) posterior = s.quantized_posterior;
    else posterior = s.posterior;
    if constexpr (vertical) gpu::bp_vertical_open<Code>(p, rows, target, lane, width);
    // Its first round writes each posterior before any read.
    if (vertical && p.budget > 0) gpu::bp_barrier(width);
    else if constexpr (format > 0)
        gpu::bp_fixed_initialize<format>(p, s, lane, width);
    else
        gpu::bp_initialize<T, Update, format == 0, Compressed>(p, s, lane, width, store);
    // Only the zero-budget route publishes these initial hard bits. Every
    // positive-budget iteration replaces them before proof. Reading a shared
    // posterior here on that route races the first wave's writes by other
    // threads; omit the discarded refresh.
    // Integer initialisation already applies its strict sign rule.
    if constexpr (Schedule == BpSchedule::SerialHorizontalCheckwise ||
                  Schedule == BpSchedule::SerialVerticalBitwise)
        if (bits == 0 && p.budget == 0)
            for (int c = lane; c < p.n; c += width)
                s.hard[c] = bp::negative_sign(s.posterior[c]);
    if (lane == 0) {
        iterations[shot] = 0;
        converged[shot] = 0;
    }
    if constexpr (Update == BpCheckUpdate::ProductSumProbabilityRatios) {
        // A nonzero target with no iterations still publishes ratio-domain priors.
        // Original probabilities may exceed one half although the LLR adapter clamps them.
        for (int c = lane; c < p.n; c += width) {
            s.posterior[c] = p.ratios[c];
            s.hard[c] = bp::hard_decision_from_ratio(p.ratios[c]);
        }
        if (p.budget > 0) {
            for (int k = lane; k < p.e; k += width) {
                s.c2b[k] = T(1);
                s.b2c[k] = p.ratios[p.csr_ind[k]];
            }
            gpu::bp_barrier(width);
        }
    }
    // The last budget iteration carries its own publication, so the terminal export
    // below is left to the paths that never reach it: zero budget, early break.
    bool published = false, proved = false;
    for (int round = 0; round < p.budget; ++round) {
        const bool last = round + 1 == p.budget;
        if constexpr (Update == BpCheckUpdate::ProductSumProbabilityRatios)
            gpu::bp_ratio_round<T, Schedule>(p, s, target, lane, width);
        else {
            if constexpr (vertical) {
                gpu::BpCell<Code>* cells;
                if constexpr (Bits == 8) cells = reinterpret_cast<gpu::BpCell<Code>*>(s.quantized_b2c_i8);
                else if constexpr (Bits == 16) cells = reinterpret_cast<gpu::BpCell<Code>*>(s.quantized_b2c);
                else cells = reinterpret_cast<gpu::BpCell<Code>*>(s.b2c);
                if (round) {
                    gpu::bp_vertical_suffixes<Code>(p, cells, rows, lane, width);
                    gpu::bp_vertical_open<Code>(p, rows, target, lane, width);
                    gpu::bp_barrier(width);
                }
                gpu::bp_vertical_round<Code, Narrow>(p, cells, rows, posterior, lane, width, round == 0);
            }
            else if constexpr (Bits == 16)
                gpu::bp_fixed_round<T, Schedule, false, Narrow>(p, s, target, lane, width, round == 0, last, nullptr,
                                                                words ? 0 : -1);
            else if constexpr (Bits == 8)
                gpu::bp_i8_horizontal_round<T, Narrow>(p, s, target, lane, width, round == 0, last, nullptr,
                                                       words ? 0 : -1);
            else
                gpu::bp_round<T, Schedule, Update, format == 0, Compressed, Tracked>(p, s, target, lane, width,
                                                                                     round == 0, last, store, words);
            published |= last && bits != 0 && !vertical;
        }
        if (lane == 0) iterations[shot] = round + 1;
        // The fold joins on its own only where no check follows (a check's vote
        // joins the shot) and another round does.
        const bool tested = p.check_syndrome && ((round + 1) % p.interval == 0 || last);
        if constexpr (History) {
            const bool join = !last && !tested;
            if constexpr (Bits == 8)
                gpu::bp_history_fold(s.quantized_posterior_i8, codes, p.n, lane, width, round == 0, join);
            else if constexpr (Bits == 16)
                gpu::bp_history_fold(s.quantized_posterior, codes, p.n, lane, width, round == 0, join);
            else
                gpu::bp_history_fold(s.posterior, history, p.n, lane, width, round == 0, join);
        }
        if (tested) {
            bool mismatch = false;
            if constexpr (vertical) mismatch = gpu::bp_vertical_mismatch(rows, p.m, lane, width);
            else if constexpr (Tracked) {
                if (words)
                    for (int w = lane; w < (p.m + 31) / 32; w += width) mismatch |= words[w] != 0;
                else {
                    // An untracked integer round refreshed its hard bits.
                    if constexpr (format == 0) {
                        for (int c = lane; c < p.n; c += width) s.hard[c] = bp::negative_sign(s.posterior[c]);
                        gpu::bp_barrier(width);
                    }
                    mismatch = gpu::bp_mismatch(p, s, target, lane, width);
                }
            } else
                mismatch = gpu::bp_mismatch(p, s, target, lane, width);
            if (!gpu::bp_shot_any<Clustered>(mismatch)) {
                if (lane == 0) converged[shot] = 1;
                proved = true;
                break;
            }
        }
    }
    // The busy-order and vertical forms publish the hard bits of a positive
    // budget here, once; a zero budget published them above. An integer entry of
    // these publishes them with its posterior, below.
    if constexpr ((Tracked || vertical) && Bits <= 0)
        if (p.budget > 0)
            for (int c = lane; c < p.n; c += width) s.hard[c] = bp::negative_sign(s.posterior[c]);
    gpu::bp_shot_leave<Clustered>();
    // Zero budget and an early break reach here without a published payload; the
    // integer engines dequantise once, at this boundary.
    if constexpr (Bits > 0) {
        if constexpr (Tracked || vertical)
            if (!published && p.budget > 0) {
                gpu::bp_fixed_refresh_and_publish<T, Bits == 8>(p, s, lane, width);
                published = true;
            }
        if (!published) gpu::bp_fixed_export_posterior<Bits>(p, s, s.posterior, lane, width);
    }
    // A failed shot's one dequantisation of its plane, the hand-off row; each lane
    // reads the columns it folded. A converged shot's row is never read.
    if constexpr (History && Bits > 0)
        if (!proved && p.budget > 0) gpu::bp_history_dequantise(codes, history, p.n, p.dequant_step, lane, width);
    if constexpr (Update == BpCheckUpdate::ProductSumProbabilityRatios)
        for (int c = lane; c < p.n; c += width)
            s.posterior[c] = std::log(bp::clamp_ratio(s.posterior[c]));
}
// A tracked integer horizontal entry in device memory holds the registers of
// its untracked form: 64 at int16 (1,024 threads a block) and at most 80
// otherwise (three 256-thread blocks a multiprocessor); every other entry is
// unbounded (0).
template <class T, BpSchedule Schedule, BpCheckUpdate Update, bool Staged, int Bits, bool Compressed = false,
          bool Tracked = false, bool Narrow = false>
__global__ void __launch_bounds__(Tracked && Bits > 0 && !Staged ? (Bits == 16 && !Narrow ? 1024 : 768) : 0)
decode_kernel(gpu::BpDevicePlan<T> p, gpu::BpDeviceState<T> base,
                              const unsigned char* targets, int* iterations,
                              unsigned char* converged, gpu::BpCheckStore<T> store) {
    decode_shot<T, Schedule, Update, Staged, Bits, Compressed, Tracked, false, Narrow>(
        p, base, targets, iterations, converged, store);
}
// What the first round of every shot reads of a vertical min-sum owner's model in place of stored messages
// (BpDevicePlan::wave_first), made once by the round's own walk, one block for all.
template <class T, int Bits>
__global__ void vertical_first_kernel(gpu::BpDevicePlan<T> p, void* first, void* rest) {
    using Code = std::conditional_t<Bits == 8, std::int8_t, std::conditional_t<Bits == 16, std::int16_t, T>>;
    gpu::bp_vertical_prepare<Code>(p, static_cast<gpu::BpCell<Code>*>(first),
                                   static_cast<gpu::BpVerticalRow<gpu::BpCell<Code>>*>(rest), threadIdx.x, blockDim.x);
}
// Flooding min-sum (kernels/bp_flooding_device.cuh). Codes: an integer format's. In 32 registers two of the widest
// blocks of floats fit a multiprocessor. Few: a launch of few shots, on one block that has the multiprocessor to itself
// or, Clustered, on a cluster of blocks of 512 threads a shot, which fit in 128 registers.
template <class T, bool Codes, gpu::BpFloodingHeld Held, bool Few = false, bool Clustered = false>
__global__ void __maxnreg__(std::min<std::size_t>(128, 8 * sizeof(T) << (Few + Clustered)))
flooding_kernel(gpu::BpDevicePlan<T> p, gpu::BpFloodingPlan<T> q, gpu::BpFloodingShots<T> shots,
                const unsigned char* targets, int* iterations, unsigned char* converged) {
    gpu::bp_flooding_shot<Codes, Held, Few, Clustered>(p, q, shots, targets, iterations, converged);
}
template <class T, bool Codes>
constexpr auto kFloodingCluster = flooding_kernel<T, Codes, gpu::BpFloodingHeld::Nothing, true, true>;
template <class T, bool Codes>
__global__ void flooding_first_kernel(gpu::BpDevicePlan<T> p, gpu::BpFloodingPlan<T> q, T* prior,
                                      gpu::BpFloodingRow<T>* first) {
    gpu::bp_flooding_prepare<Codes>(p, q, prior, first, threadIdx.x, blockDim.x);
}
// Calls f.template operator()<Codes>() for the owner's message format.
template <class T, class F>
decltype(auto) with_codes(const gpu::BpDevicePlan<T>& plan, F&& f) {
    if constexpr (std::is_same_v<T, float>)
        if (plan.message_bits) return f.template operator()<true>();
    return f.template operator()<false>();
}
// A few-shot launch's horizontal min-sum shots, a thread-block cluster each
// (one_shot_cluster_rule): the per-edge form, never compressed or tracked; an
// integer format's state in device memory.
template <class T, int Bits = 0, bool Narrow = false>
__global__ void cluster_decode_kernel(gpu::BpDevicePlan<T> p, gpu::BpDeviceState<T> base,
                                      const unsigned char* targets, int* iterations,
                                      unsigned char* converged) {
    decode_shot<T, BpSchedule::SerialHorizontalCheckwise, BpCheckUpdate::MinSum, false, Bits, false, false, true,
                Narrow>(p, base, targets, iterations, converged, {});
}
// The round-minimum history twins: decode_kernel and cluster_decode_kernel with
// the shots' planes, `history` (n values a shot), as one more argument
// (kernels/bp_history.cuh). A launch takes one only when its caller hands it a
// plane (launch_entry); every other launch runs its plain entry.
template <class T, BpSchedule Schedule, BpCheckUpdate Update, bool Staged, int Bits, bool Compressed = false,
          bool Tracked = false>
__global__ void history_decode_kernel(gpu::BpDevicePlan<T> p, gpu::BpDeviceState<T> base,
                                      const unsigned char* targets, int* iterations,
                                      unsigned char* converged, gpu::BpCheckStore<T> store, T* history) {
    decode_shot<T, Schedule, Update, Staged, Bits, Compressed, Tracked, false, false, true>(
        p, base, targets, iterations, converged, store, history);
}
template <class T>
__global__ void history_cluster_decode_kernel(gpu::BpDevicePlan<T> p, gpu::BpDeviceState<T> base,
                                              const unsigned char* targets, int* iterations,
                                              unsigned char* converged, T* history) {
    decode_shot<T, BpSchedule::SerialHorizontalCheckwise, BpCheckUpdate::MinSum, false, 0, false, false, true, false,
                true>(p, base, targets, iterations, converged, {}, history);
}
// An integer entry's twins, which take the shots' code planes (n codes a shot)
// beside the hand-off rows and hold the entry's register bound.
template <class T, BpSchedule Schedule, bool Staged, int Bits, bool Tracked, bool Narrow>
__global__ void __launch_bounds__(Tracked && !Staged ? (Bits == 16 && !Narrow ? 1024 : 768) : 0)
integer_history_decode_kernel(gpu::BpDevicePlan<T> p, gpu::BpDeviceState<T> base, const unsigned char* targets,
                              int* iterations, unsigned char* converged, gpu::BpCheckStore<T> store, T* history,
                              HistoryCode<Bits>* codes) {
    decode_shot<T, Schedule, BpCheckUpdate::MinSum, Staged, Bits, false, Tracked, false, Narrow, true>(
        p, base, targets, iterations, converged, store, history, codes);
}
template <class T, int Bits, bool Narrow>
__global__ void integer_history_cluster_decode_kernel(gpu::BpDevicePlan<T> p, gpu::BpDeviceState<T> base,
                                                      const unsigned char* targets, int* iterations,
                                                      unsigned char* converged, T* history,
                                                      HistoryCode<Bits>* codes) {
    decode_shot<T, BpSchedule::SerialHorizontalCheckwise, BpCheckUpdate::MinSum, false, Bits, false, false, true,
                Narrow, true>(p, base, targets, iterations, converged, {}, history, codes);
}
// The planes a launch hands its history twin: the shots' rows, and an integer
// owner's code planes (the entry's HistoryCode). Empty: no plane, the entry runs.
// `widths`: the owner's widest-block cache of its history twins (its device's), filled on a twin's first launch.
template <class T>
struct HistoryPlanes {
    T* row = nullptr;
    void* codes = nullptr;
    std::vector<std::pair<const void*, int>>* widths = nullptr;
    explicit operator bool() const noexcept { return row != nullptr; }
};
// One launch of a decode_kernel entry, or of its history twin when `history`
// holds a plane. The owner sizes blocks
// for the entry; a twin that holds more registers runs at most its own widest
// block, which changes no bit (a block's width is execution only).
template <class T, BpSchedule Schedule, BpCheckUpdate Update, bool Staged, int Bits, bool Compressed = false,
          bool Tracked = false, bool Narrow = false>
void launch_entry(unsigned shots, int threads, std::size_t bytes, cudaStream_t stream,
                  const gpu::BpDevicePlan<T>& plan, const gpu::BpDeviceState<T>& state,
                  const unsigned char* targets, int* iterations, unsigned char* converged,
                  const gpu::BpCheckStore<T>& store, const HistoryPlanes<T>& history) {
    if constexpr (Update != BpCheckUpdate::ProductSumProbabilityRatios)
        if (history) {
            const auto launch_twin = [&](auto twin, auto... planes) {
                int widest = 0;
                for (const auto& [kernel, width] : *history.widths)
                    if (kernel == (const void*)twin) widest = width;
                if (!widest) {
                    cudaFuncAttributes attributes{};
                    gpu::check(cudaFuncGetAttributes(&attributes, twin), "CUDA BP history attributes");
                    widest = gpu::widest_block(attributes);
                    history.widths->emplace_back((const void*)twin, widest);
                }
                twin<<<shots, std::min(threads, widest), bytes, stream>>>(plan, state, targets, iterations, converged,
                                                                        store, planes...);
            };
            if constexpr (Bits > 0)
                launch_twin(integer_history_decode_kernel<T, Schedule, Staged, Bits, Tracked, Narrow>, history.row,
                            static_cast<HistoryCode<Bits>*>(history.codes));
            else
                launch_twin(history_decode_kernel<T, Schedule, Update, Staged, Bits, Compressed, Tracked>,
                            history.row);
            return;
        }
    decode_kernel<T, Schedule, Update, Staged, Bits, Compressed, Tracked, Narrow>
        <<<shots, threads, bytes, stream>>>(plan, state, targets, iterations, converged, store);
}
// Calls f.template operator()<Schedule>() for the schedule whose entries an owner runs: the rounds of the two flooding
// schedules differ in probability ratios alone, so SingleScanFlooding's entries serve both elsewhere.
template <class T, class F>
decltype(auto) with_schedule(const BpOptions<T>& options, F&& f) {
    if (options.schedule == BpSchedule::Flooding && options.check_update == BpCheckUpdate::ProductSumProbabilityRatios)
        return f.template operator()<BpSchedule::Flooding>();
    if (options.schedule == BpSchedule::SerialHorizontalCheckwise)
        return f.template operator()<BpSchedule::SerialHorizontalCheckwise>();
    if (options.schedule == BpSchedule::SerialVerticalBitwise)
        return f.template operator()<BpSchedule::SerialVerticalBitwise>();
    return f.template operator()<BpSchedule::SingleScanFlooding>();
}
// Calls f.template operator()<Bits, Narrow>() for the owner's prepared message
// format and integer ceilings (gpu::bp_integer_narrow; never at floating). A
// float64 owner has floating messages only (capability::kF64IntegerRefusal).
template <class T, class F>
decltype(auto) with_format(const gpu::BpDevicePlan<T>& plan, F&& f) {
    if constexpr (std::is_same_v<T, float>) {
        const bool narrow = gpu::bp_integer_narrow(plan);
        if (plan.message_bits == 8) return narrow ? f.template operator()<8, true>() : f.template operator()<8, false>();
        if (plan.message_bits == 16) return narrow ? f.template operator()<16, true>() : f.template operator()<16, false>();
    }
    return f.template operator()<0, false>();
}
struct PreparedStaging {
    bool staged = false;  // the whole hot state in shared memory
    bool tracked = false;  // the f32 horizontal entry's busy-order form (decode_shot)
    bool dispatching = false;  // its format-reading body, a narrow order on heavy rows
    gpu::BpFloodingHeld held{};  // what of a flooding min-sum shot's state shared memory holds
    GpuBpStagingInfo info;
};
// Whose I/O a prepared chunk publishes to (Impl::prepare): a host call's, which
// the owner reserves and keeps, or a borrowed device call's, which supplies its
// own targets, posteriors, hard bits and metadata (decode_device, prepare_device).
enum class BpIo { Owned, Borrowed };
// The blocks a batch-one min-sum shot spreads over (1: its own block), priced
// per round against one 1,024-thread block; a cluster pays a step more for each
// join. The cheapest cluster of at most `largest` blocks is kept when it costs
// at most a share of the block's price, the margin a cluster has to be cheaper
// by, since the count of steps is only near to the time of a launch. Vertical
// waves keep one block, whose row summaries it stages.
constexpr double kHorizontalClusterShare = 0.75, kFloodingClusterShare = 0.9;
// The columns a wave from which a one-shot launch of a horizontal min-sum order that is not busy takes the
// widest block (the owner's wide_columns rule, beside its busy rule). Of three-round windows in their natural
// row order it admits superdense d5 (54-72 columns a wave) and d7 (85-119), and leaves surface d5 (26-43) and
// BB72 X (8-10) on the configured width.
constexpr long long kHorizontalColumnsPerWave = 48;
template <class Price>
int cheapest_cluster(int largest, double share, Price&& price) {
    int best = 1;
    for (int blocks = 2; blocks <= largest; blocks *= 2)
        if (price(blocks) < price(best)) best = blocks;
    return price(best) <= share * price(1) ? best : 1;
}
int cluster_threads(int blocks) { return blocks == 1 ? 1024 : blocks * gpu::kBpClusterBlockThreads; }
// Serial horizontal, on a graph of more than eight edges a check
// (bp_horizontal_warp_route): a wave of R rows costs ceil(R / warps) passes of
// ceil(e / 32m) warp steps.
int one_shot_cluster_rule(const PCM& h, const std::vector<int>& wave_units, int largest) {
    const long long m = h.check_count, e = h.edge_count;
    if (!m || !h.bit_count || e <= 8 * m) return 1;
    return cheapest_cluster(largest, kHorizontalClusterShare, [&](int blocks) {
        const long long warps = cluster_threads(blocks) / 32;
        long long steps = blocks == 1 ? 0 : static_cast<long long>(wave_units.size());
        for (int rows : wave_units) steps += (rows + warps - 1) / warps * ((e + 32 * m - 1) / (32 * m));
        return steps;
    });
}
// Flooding: the lanes walk the parts of the checks, up to 32 neighbours one part (bp_flooding_checks), and then the
// bits. A cluster's state is in device memory, where a step costs half as much again, and a round some more with its
// blocks.
int flooding_cluster_rule(const PCM& h, long long parts, int largest) {
    const long long n = h.bit_count, e = h.edge_count;
    if (!parts || !n) return 1;
    return cheapest_cluster(largest, kFloodingClusterShare, [&](int blocks) {
        const long long threads = cluster_threads(blocks);
        long long lanes = 1;
        while (lanes < 32 && 2 * lanes * parts <= threads) lanes *= 2;
        const long long steps = (parts * lanes + threads - 1) / threads * (e / parts / lanes + 1) +
                                (n + threads - 1) / threads * (e / n + 1);
        return blocks == 1 ? 2 * steps : 3 * steps + 2 * blocks + 16;
    });
}
// The cluster one shot of this owner spreads over: the largest of `rule`
// (blocks at most its argument) that the device launches and that can be
// resident; otherwise one block.
// A size the device refuses (the non-portable 16 on a part that allows only
// the portable 8, or any size fewer multiprocessors a cluster cannot hold) is
// asked again below it, so the shot keeps the largest smaller cluster that
// still pays (8, 4 or 2). `shots` receives the few-shot table
// (GpuBpStagingInfo::cluster_shots) for the kept cluster and its halvings.
template <class Kernel, class Rule>
int prepare_one_shot_cluster(Kernel* kernel, int device, std::size_t (&shots)[5], Rule&& rule) {
    int multiprocessors = 0, blocks = rule(16);
    if (blocks < 2) return 1;
    if (!gpu::cluster_image((const void*)kernel, device) ||
        cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return 1;
    }
    while (blocks > 1) {
        int clusters = 0;
        const gpu::ClusterLaunch shape(blocks, 1, nullptr);
        if ((blocks <= 8 || cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) ==
                                cudaSuccess) &&
            cudaOccupancyMaxActiveClusters(&clusters, kernel, &shape.config) == cudaSuccess && clusters >= 1)
            break;
        (void)cudaGetLastError();
        blocks = rule(blocks / 2);
    }
    for (int k = 4; k > 0; --k) {
        const int size = 1 << k;
        int clusters = 0;
        const gpu::ClusterLaunch shape(size, std::size_t(multiprocessors / size), nullptr);
        if (size <= blocks && cudaOccupancyMaxActiveClusters(&clusters, kernel, &shape.config) == cudaSuccess)
            shots[k] = std::size_t(std::min(clusters, multiprocessors / size));
        (void)cudaGetLastError();
    }
    return blocks;
}
// The clusters of the horizontal history twin (history_cluster_decode_kernel),
// which holds its own registers: the entry's one-shot cluster, halved until the
// twin is resident at that size, with its own few-shot table; one block sends
// the twin's shot to the block route. A cluster's size is execution only, and
// the entry's own sizes in `info` are not read back into it.
template <class T, int Bits = 0, bool Narrow = false>
GpuBpStagingInfo history_cluster_shape(GpuBpStagingInfo info, int device) {
    const auto kernel = [] {
        if constexpr (Bits > 0) return integer_history_cluster_decode_kernel<T, Bits, Narrow>;
        else return history_cluster_decode_kernel<T>;
    }();
    const int entry = info.one_shot_cluster_blocks;
    std::fill(std::begin(info.cluster_shots), std::end(info.cluster_shots), std::size_t(0));
    info.one_shot_cluster_blocks = prepare_one_shot_cluster(kernel, device, info.cluster_shots,
                                                            [&](int largest) { return std::min(largest, entry); });
    if (info.one_shot_cluster_blocks < 2) info.one_shot_cluster_threads = 0;
    return info;
}
template <class T, BpSchedule Schedule, BpCheckUpdate Update, bool Staged, int Bits, bool Tracked = false,
          bool Narrow = false>
PreparedStaging describe_staging(std::size_t bytes, int threads) {
    const auto kernel = decode_kernel<T, Schedule, Update, Staged, Bits, false, Tracked, Narrow>;
    cudaFuncAttributes attributes{};
    gpu::check(cudaFuncGetAttributes(&attributes, kernel), "CUDA BP staging attributes");
    PreparedStaging result;
    result.staged = Staged;
    result.tracked = Tracked;
    result.dispatching = Bits < 0;
    result.info.mode = !Staged ? "global" :
        Schedule == BpSchedule::SerialHorizontalCheckwise ? "posterior_messages" : "rows";
    result.info.dynamic_shared_bytes = bytes;
    result.info.static_shared_bytes = attributes.sharedSizeBytes;
    result.info.registers_per_thread = attributes.numRegs;
    result.info.wide_threads = gpu::widest_block(attributes);
    gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &result.info.resident_blocks_per_sm, kernel, threads, bytes),
               "CUDA BP staging occupancy capacity");
    if (result.info.resident_blocks_per_sm == 0)
        throw std::invalid_argument("CUDA BP requested shared staging cannot launch with this block size");
    return result;
}
// One staging rule but for flooding min-sum. Auto stages a whole integer
// horizontal state (posterior and messages) or the vertical rows when it fits
// the portable 48 KiB of dynamic shared memory. The floating horizontal entry always runs from device
// memory, where its compressed state is served from L1 at one shot and keeps
// the global kernel's resident blocks at batch. Global runs every launch from
// device memory, the arithmetic oracle. On a busy order the f32 horizontal
// entry runs its busy-order form, whose only shared bytes are the owner's
// check-parity words (parity_bytes; zero without them). On a narrow order it
// keeps the format-reading body (decode_shot, Bits -1) when the graph's rows
// average more than two warp passes, 64 edges a check.
template <class T, BpSchedule Schedule, BpCheckUpdate Update>
PreparedStaging prepare_staging(const gpu::BpDevicePlan<T>& plan, const GpuOptions& execution, bool busy,
                                std::size_t parity_bytes, std::size_t row_bytes) {
    constexpr bool horizontal = Schedule == BpSchedule::SerialHorizontalCheckwise;
    const auto requested = execution.bp_staging;
    // The entry of the owner's own message format (decode_shot); no staged
    // floating horizontal entry is compiled.
    const auto describe = [&]<bool Staged>(std::size_t bytes) {
        if constexpr (Update == BpCheckUpdate::MinSum)
            return with_format(plan, [&]<int Bits, bool Narrow>() {
                constexpr bool staged = Staged && !(horizontal && Bits == 0);
                if constexpr (std::is_same_v<T, float> && horizontal && Bits == 0) {
                    if (busy)
                        return describe_staging<T, Schedule, Update, false, 0, true>(
                            parity_bytes, execution.cooperative_threads);
                    if (plan.e > 64LL * plan.m)
                        return describe_staging<T, Schedule, Update, false, -1>(0, execution.cooperative_threads);
                }
                if constexpr (horizontal && Bits > 0 && !staged)
                    return describe_staging<T, Schedule, Update, false, Bits, true, Narrow>(
                        parity_bytes, execution.cooperative_threads);
                else
                    return describe_staging<T, Schedule, Update, staged, Bits, false, Narrow>(
                        staged ? bytes : 0, execution.cooperative_threads);
            });
        else
            return describe_staging<T, Schedule, Update, false, 0>(0, execution.cooperative_threads);
    };
    if constexpr (Update == BpCheckUpdate::MinSum) {
        // A floating horizontal state counts no bytes: it never stages.
        const std::size_t full_bytes = horizontal ? gpu::checked_product(
            static_cast<std::size_t>(plan.e) + plan.n, static_cast<std::size_t>(plan.message_bits / 8)) : row_bytes;
        if (requested == GpuBpStaging::Auto && full_bytes && full_bytes <= 48U * 1024U)
            return describe.template operator()<true>(full_bytes);
    }
    return describe.template operator()<false>(0);
}
// Calls f.template operator()<Codes, Held>() for the owner's message format and what its shots keep in shared memory.
template <class T, class F>
decltype(auto) with_flooding(const gpu::BpDevicePlan<T>& plan, gpu::BpFloodingHeld held, F&& f) {
    using enum gpu::BpFloodingHeld;
    return with_codes(plan, [&]<bool Codes>() {
        if (held == Whole) return f.template operator()<Codes, Whole>();
        if (held == Records) return f.template operator()<Codes, Records>();
        return f.template operator()<Codes, Nothing>();
    });
}
// A flooding min-sum owner's shots keep their state in shared memory: whole, or else its records alone, where the
// widest blocks that fill the multiprocessor's registers take two thirds of it at most. The last third is the L1's,
// through which every shot reads the lists. Global keeps the state in device memory, the arithmetic oracle. A batch
// runs at the narrowest block, from the configured width on, that keeps to the same share, and one with its state in
// device memory at the widest. So does a launch of at most a shot a multiprocessor, but with no more threads than the
// matrix has bits, rounded up to a power of two and 256 at least: more would only wait at the barriers.
template <class T>
PreparedStaging prepare_flooding_staging(const gpu::BpDevicePlan<T>& plan, int parts, const GpuOptions& execution) {
    using enum gpu::BpFloodingHeld;
    const char* const action = "CUDA BP flooding launch shape";
    int most = 0, multiprocessors = 0;
    gpu::check(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, execution.device_id), action);
    gpu::check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, execution.device_id), action);
    const std::size_t records = (std::size_t(parts) + 1) * sizeof(gpu::BpFloodingRow<T>);
    PreparedStaging result;
    auto& info = result.info;
    for (const auto held : {Whole, Records, Nothing}) {
        if (held != Nothing && execution.bp_staging == GpuBpStaging::Global) continue;
        const std::size_t bytes = held == Nothing ? 0 : records + (held == Whole ? plan.n * sizeof(T) : 0);
        const bool fits = with_flooding(plan, held, [&]<bool Codes, gpu::BpFloodingHeld Held>() {
            const auto batch = flooding_kernel<T, Codes, Held>;
            const auto few = flooding_kernel<T, Codes, Held, true>;
            cudaFuncAttributes attributes{}, few_attributes{};
            gpu::check(cudaFuncGetAttributes(&attributes, batch), action);
            gpu::check(cudaFuncGetAttributes(&few_attributes, few), action);
            const auto resident = [&](int threads) {
                int blocks = 0;
                gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, batch, threads, 0), action);
                return blocks;
            };
            const auto keeps = [&](int threads) { return 3 * bytes * resident(threads) <= 2 * std::size_t(most); };
            const int widest = gpu::widest_block(attributes);
            if (!keeps(widest)) return false;
            int threads = held == Nothing ? widest : execution.cooperative_threads;
            while (!keeps(threads)) threads = std::min(2 * threads, widest);
            // Above 48 KiB a kernel says so; the bound is the kernel's, so every owner sets the device's.
            for (const auto kernel : {batch, few})
                gpu::check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, most), action);
            info.batch_threads = threads > execution.cooperative_threads ? threads : 0;
            info.static_shared_bytes = attributes.sharedSizeBytes;
            info.registers_per_thread = attributes.numRegs;
            info.resident_blocks_per_sm = resident(threads);
            info.wide_threads = std::min(gpu::widest_block(few_attributes),
                                         std::max(256, int(std::bit_ceil(unsigned(plan.n)))));
            return true;
        });
        if (!fits) continue;
        result.held = held;
        info.dynamic_shared_bytes = bytes;
        info.mode = held == Nothing ? "global" : "rows";
        info.wide_shots = std::size_t(multiprocessors);
        break;
    }
    return result;
}
template <class T, BpSchedule Schedule>
PreparedStaging prepare_update_staging(const gpu::BpDevicePlan<T>& plan, const BpOptions<T>& options,
                                       const GpuOptions& execution, bool busy, std::size_t parity_bytes,
                                       std::size_t row_bytes) {
    if constexpr (gpu::capability::serial(Schedule))
        if (options.check_update == BpCheckUpdate::MinSum)
            return prepare_staging<T, Schedule, BpCheckUpdate::MinSum>(plan, execution, busy, parity_bytes, row_bytes);
    if constexpr (Schedule != BpSchedule::Flooding)
        if (options.check_update == BpCheckUpdate::ProductSum)
            return prepare_staging<T, Schedule, BpCheckUpdate::ProductSum>(plan, execution, false, 0, 0);
    if constexpr (!gpu::capability::serial(Schedule))
        return prepare_staging<T, Schedule, BpCheckUpdate::ProductSumProbabilityRatios>(plan, execution, false, 0, 0);
    return {};  // Serial probability-ratio updates are refused at construction.
}
// One launch of a flooding min-sum owner. A cluster's blocks share a shot, whose state is then in device memory.
template <class T>
void launch_flooding(const gpu::BpDevicePlan<T>& plan, const gpu::BpFloodingPlan<T>& flooding,
                     const gpu::BpFloodingShots<T>& state, const unsigned char* targets, int* iterations,
                     unsigned char* converged, unsigned shots, int threads, cudaStream_t stream,
                     const PreparedStaging& staging) {
    const auto& info = staging.info;
    with_flooding(plan, staging.held, [&]<bool Codes, gpu::BpFloodingHeld Held>() {
        if (const int blocks = info.cluster_blocks(shots); blocks > 1) {
            const gpu::ClusterLaunch launch(blocks, shots, stream);
            gpu::check(cudaLaunchKernelEx(&launch.config, kFloodingCluster<T, Codes>, plan, flooding, state, targets,
                                          iterations, converged),
                       "CUDA BP cluster launch");
            return;
        }
        const auto kernel = shots <= info.wide_shots ? flooding_kernel<T, Codes, Held, true>
                                                     : flooding_kernel<T, Codes, Held>;
        kernel<<<shots, info.launch_threads(shots, threads), info.dynamic_shared_bytes, stream>>>(
            plan, flooding, state, targets, iterations, converged);
    });
}
template <class T, BpSchedule Schedule>
void launch_update(BpCheckUpdate update, gpu::BpDevicePlan<T> plan, gpu::BpDeviceState<T> state,
                   const unsigned char* targets, int* iterations, unsigned char* converged,
                   unsigned shots, int threads, cudaStream_t stream, const PreparedStaging& staging,
                   gpu::BpCheckStore<T> store, std::size_t per_edge_shots, HistoryPlanes<T> history = {},
                   const GpuBpStagingInfo* history_shape = nullptr) {
    // A few-shot chunk of an owner with a one-shot cluster runs a cluster a shot
    // (GpuBpStagingInfo::cluster_blocks), in the per-edge form (never compressed
    // or tracked). Otherwise the prepared
    // staging, the owner's message format and, for the f32 horizontal min-sum
    // entry, the launch's size pick the entry. A launch of at most the
    // staging's wide_shots runs at its widest block, a larger one at the
    // staging's batch width when it set one. On a busy order the f32
    // horizontal entry runs its busy-order form, the owner's words (if any) the
    // launch's shared bytes: a launch of at most per_edge_shots keeps per-edge
    // messages, a larger one compressed ones (only a busy order sets
    // per_edge_shots, so no other launch compresses). A narrow order on heavy
    // rows runs its format-reading body; every other launch
    // runs the plain entry. A caller that hands
    // over `history` (the shots' round-minimum planes) runs each entry's history
    // twin instead, at the twin's own clusters (`history_shape`,
    // history_cluster_shape).
    const GpuBpStagingInfo& shape = history ? *history_shape : staging.info;
    if constexpr (Schedule == BpSchedule::SerialHorizontalCheckwise) {
        if (const int blocks = shape.cluster_blocks(shots); update == BpCheckUpdate::MinSum && blocks > 1) {
            const gpu::ClusterLaunch launch(blocks, shots, stream);
            with_format(plan, [&]<int Bits, bool Narrow>() {
                const auto launch_cluster = [&](auto kernel, auto... planes) {
                    gpu::check(cudaLaunchKernelEx(&launch.config, kernel, plan, state, targets, iterations, converged,
                                                  planes...),
                               "CUDA BP cluster launch");
                };
                if (!history) launch_cluster(cluster_decode_kernel<T, Bits, Narrow>);
                else if constexpr (Bits > 0)
                    launch_cluster(integer_history_cluster_decode_kernel<T, Bits, Narrow>, history.row,
                                   static_cast<HistoryCode<Bits>*>(history.codes));
                else launch_cluster(history_cluster_decode_kernel<T>, history.row);
            });
            return;
        }
    }
    threads = shape.launch_threads(shots, threads);
    const auto launch = [&]<BpCheckUpdate Update, int Bits, bool Narrow>() {
        constexpr auto S = Schedule;
        if constexpr (std::is_same_v<T, float> && Update == BpCheckUpdate::MinSum &&
                      S == BpSchedule::SerialHorizontalCheckwise && !Bits) {
            if (staging.tracked) {
                const std::size_t words = staging.info.dynamic_shared_bytes;
                if (shots > per_edge_shots)
                    launch_entry<T, S, Update, false, 0, true, true>(shots, threads, words, stream, plan, state,
                                                                     targets, iterations, converged, store, history);
                else
                    launch_entry<T, S, Update, false, 0, false, true>(shots, threads, words, stream, plan, state,
                                                                      targets, iterations, converged, store, history);
                return;
            }
            if (staging.dispatching) {
                launch_entry<T, S, Update, false, -1>(shots, threads, 0, stream, plan, state, targets, iterations,
                                                      converged, store, history);
                return;
            }
        }
        if constexpr (Update == BpCheckUpdate::MinSum && (S != BpSchedule::SerialHorizontalCheckwise || Bits)) {
            constexpr bool tracked = S == BpSchedule::SerialHorizontalCheckwise;
            if (staging.staged && shots <= staging.info.staged_shots) {
                launch_entry<T, S, Update, true, Bits, false, false, Narrow>(shots, threads,
                    staging.info.dynamic_shared_bytes, stream, plan, state, targets, iterations, converged, store,
                    history);
                return;
            }
            if constexpr (tracked) {
                launch_entry<T, S, Update, false, Bits, false, true, Narrow>(shots, threads,
                    staging.info.launch_bytes(shots), stream, plan, state, targets, iterations, converged, store,
                    history);
                return;
            }
        }
        // An unstaged integer horizontal launch (above) carries its tracked words;
        // every entry here has no shared bytes.
        if constexpr (!(Update == BpCheckUpdate::MinSum && S == BpSchedule::SerialHorizontalCheckwise && Bits))
            launch_entry<T, S, Update, false, Bits, false, false, Narrow>(shots, threads,
                staging.info.dynamic_shared_bytes, stream, plan, state, targets, iterations, converged, store,
                history);
    };
    if constexpr (Schedule == BpSchedule::Flooding || Schedule == BpSchedule::SingleScanFlooding)
        if (update == BpCheckUpdate::ProductSumProbabilityRatios)
            launch.template operator()<BpCheckUpdate::ProductSumProbabilityRatios, 0, false>();
    if constexpr (gpu::capability::serial(Schedule))
        if (update == BpCheckUpdate::MinSum)
            with_format(plan, [&]<int Bits, bool Narrow>() {
                launch.template operator()<BpCheckUpdate::MinSum, Bits, Narrow>();
            });
    if constexpr (Schedule != BpSchedule::Flooding)
        if (update == BpCheckUpdate::ProductSum) launch.template operator()<BpCheckUpdate::ProductSum, 0, false>();
}
}  // namespace
template <class T>
struct BpDecoderGpu<T>::Impl {
    detail::PcmGraphPtr graph;
    BpOptions<T> config;
    GpuOptions gpu_config;
    PreparedStaging staging;
    gpu::Stream stream;
    struct ImmutableModel {
        gpu::Buffer<int> csr_ptr, csr_ind, csc_ptr, csc_ind, csc_edge;
        gpu::Buffer<T> prior, ratios;
        // The f32 prior's check parity (BpCheckStore::prior_parity), prepared by an
        // f32 horizontal min-sum owner of at most bp_parity_check_limit checks that
        // checks syndromes, whatever its order: a shared member on a busy order
        // may track from it.
        gpu::Buffer<unsigned> prior_parity;
        std::vector<T> host_prior;
        std::size_t bytes() const noexcept {
            return csr_ptr.bytes() + csr_ind.bytes() + csc_ptr.bytes() + csc_ind.bytes() +
                csc_edge.bytes() + prior.bytes() + ratios.bytes() + prior_parity.bytes();
        }
    };
    // An integer horizontal min-sum owner's prior parity is its codes' (strict
    // signs), prepared as the f32 model's is.
    struct QuantizedPrior {
        gpu::Buffer<std::int16_t> i16;
        gpu::Buffer<std::int8_t> i8;
        gpu::Buffer<unsigned> parity;
        std::size_t bytes() const noexcept { return i16.bytes() + i8.bytes() + parity.bytes(); }
    };
    // Graph/native channel and each format's prior payload are independently
    // immutable. Sharing never changes another member's coefficients or codes.
    std::shared_ptr<ImmutableModel> model;
    std::shared_ptr<QuantizedPrior> quantized_prior;
    gpu::Buffer<int> order, wave_begin, device_iterations;
    // A vertical min-sum order's places (BpDevicePlan::wave_ptr, wave_rows) and first round (vertical_first_kernel),
    // and the shots' rows.
    gpu::Buffer<int> wave_ptr, wave_rows;
    gpu::Buffer<unsigned char> first_cells, rows;
    // A flooding min-sum owner's lists (BpFloodingLists), first round and shots' state in device memory.
    gpu::BpFloodingPlan<T> flooding;
    gpu::Buffer<int> flooding_begins, flooding_bits, flooding_places;
    gpu::Buffer<gpu::BpFloodingPart> flooding_part;
    gpu::Buffer<gpu::BpFloodingSlice> flooding_slices;
    gpu::Buffer<unsigned> flooding_edges;
    gpu::Buffer<gpu::BpFloodingRow<T>> flooding_first, flooding_rows;
    gpu::Buffer<T> flooding_prior, flooding_sums, flooding_folded;
    bool floods() const noexcept { return flooding.begins; }
    std::string effective_order = "not-serial";
    // Whether a round this owner launches writes a sign byte an edge (prepare).
    bool edge_signs = true;
    // The most units one wave of a serial order holds (widest_wave()), and each
    // wave's units (narrow_waves()).
    int widest_wave = 0;
    std::vector<int> wave_sizes;
    // The most rows one wave of a vertical min-sum order can queue for a rescan in an ensemble's round (queue_rows()).
    int queue_rows = 0;
    // The largest launch the f32 horizontal min-sum entry runs with per-edge
    // messages; a larger one keeps them compressed (launch_update, prepare).
    std::size_t per_edge_shots = std::numeric_limits<std::size_t>::max();
    gpu::Buffer<T> posterior, b2c, c2b, temporary, prefix, phi_sums, edge_phi;
    gpu::Buffer<std::int16_t> quantized_posterior, quantized_b2c, quantized_c2b;
    gpu::Buffer<std::int8_t> quantized_posterior_i8, quantized_c2b_i8, quantized_b2c_i8;
    // An integer owner's round-minimum code planes, a shot's n codes a row, for
    // the launches of an owner that prepared the history (prepare).
    gpu::Buffer<std::int16_t> history_codes;
    gpu::Buffer<std::int8_t> history_codes_i8;
    // The history twins' widest blocks on this owner's device (HistoryPlanes::widths).
    std::vector<std::pair<const void*, int>> history_widths;
    gpu::Buffer<unsigned char> signs, row_signs, hard, targets, device_converged;
    gpu::Buffer<unsigned> message_signs;
    gpu::Buffer<gpu::BpCheckMessages<T>> check_messages;
    // The model's prior parity when this owner's f32 horizontal min-sum entry
    // tracks check parity (decode_shot); null otherwise.
    const unsigned* check_parity = nullptr;
    void launch(gpu::BpDeviceState<T> state, const unsigned char* target,
                int* iterations_out, unsigned char* converged_out,
                std::size_t count, cudaStream_t launch_stream, T* history = nullptr) {
        if (floods()) {
            launch_flooding<T>(plan, flooding,
                               {flooding_rows.data(), flooding_sums.data(), state.posterior, state.hard, history,
                                flooding_folded.data()},
                               target, iterations_out, converged_out, static_cast<unsigned>(count),
                               gpu_config.cooperative_threads, launch_stream, staging);
            return;
        }
        with_schedule(config, [&]<BpSchedule S>() {
            launch_update<T, S>(config.check_update, plan, state, target,
                iterations_out, converged_out, static_cast<unsigned>(count),
                gpu_config.cooperative_threads, launch_stream, staging,
                check_store(), per_edge_shots,
                HistoryPlanes<T>{history, plan.message_bits == 8 ? static_cast<void*>(history_codes_i8.data())
                                                                 : static_cast<void*>(history_codes.data()),
                                 &history_widths},
                &history_shape);
        });
    }
    // The history twins' launch shape (prepare_history): the entry's, with the
    // cluster twin's own clusters (history_cluster_shape).
    GpuBpStagingInfo history_shape;
    bool history_prepared = false;
    void prepare_history() {
        if (history_prepared) return;
        history_shape = staging.info;
        // A flooding owner's kernel folds the history itself.
        if (staging.info.one_shot_cluster_blocks > 1 && !floods())
            history_shape = with_format(plan, [&]<int Bits, bool Narrow>() {
                return history_cluster_shape<T, Bits, Narrow>(staging.info, gpu_config.device_id);
            });
        history_prepared = true;
    }
    // Fills what a shot's first round reads from the model. It is the owner's for good, so it is never carved from the
    // scratch a window's inners share. The vertical walk takes one shot's rows for the while.
    void prepare_first_round() {
        gpu::ArenaScope apart;
        const gpu::ArenaCarve carve(apart);
        gpu::Buffer<unsigned char> walk;
        if (floods()) {
            flooding_prior.reserve(std::max(plan.n, 1));
            flooding_first.reserve(std::size_t(flooding.parts) + 1);
            flooding.prior = flooding_prior.data();
            with_codes(plan, [&]<bool Codes>() {
                flooding_first_kernel<T, Codes><<<1, 128, 0, stream>>>(plan, flooding, flooding_prior.data(),
                                                                       flooding_first.data());
            });
        } else {
            const std::size_t code = plan.message_bits ? std::size_t(plan.message_bits) / 8 : sizeof(T);
            first_cells.reserve(std::max(plan.e * code, std::size_t(1)));
            walk.reserve(std::max(plan.m * row_size(), std::size_t(1)));
            with_format(plan, [&]<int Bits, bool Narrow>() {
                vertical_first_kernel<T, Bits><<<1, 128, 0, stream>>>(plan, first_cells.data(), walk.data());
            });
        }
        gpu::check(cudaGetLastError(), "CUDA BP first round");
        stream.synchronize();  // a call may decode on a stream of its own
        plan.wave_first = first_cells.data();  // last: prepare() asks these two whether all is there
        flooding.first = flooding_first.data();
    }
    std::size_t row_size() const { return gpu::bp_vertical_row_bytes(plan.message_bits, sizeof(T)); }
    gpu::BpCheckStore<T> check_store() noexcept {
        return {check_messages.data(), message_signs.data(), check_parity};
    }
    gpu::BpDevicePlan<T> plan;
    std::vector<int> iterations;
    std::vector<unsigned char> converged;
    std::vector<T> posteriors;
    Impl(const PCM& pcm, const std::vector<T>& llrs, const BpOptions<T>& opts, GpuOptions execution,
         const std::vector<int>& serial_order, const std::vector<double>* quantization_llrs,
         const Impl* shared = nullptr)
        : graph(shared ? shared->graph : detail::capture_pcm_graph(pcm)), config(opts), gpu_config(execution),
          model(shared ? shared->model : std::make_shared<ImmutableModel>()) {
        // An omitted fraction is the direct lane's for this width and schedule
        // (gpu::capability::default_fraction: Q10.5 at int16).
        if (execution.fractional_bits == ensemble_simd::kFractionalBitsFromContext)
            gpu_config.fractional_bits = execution.fractional_bits =
                gpu::capability::default_fraction(execution.message_bits, opts.schedule, 1);
        const auto& h = graph->pcm();
        // Prior codes are keyed by (width, fraction, message ceiling); the
        // posterior count never reaches them.
        const auto integer_bits = [](const GpuOptions& g) {
            return ensemble_simd::resolved_integer_bits(g.message_bits, g.fractional_bits,
                                                        g.integer_bits);
        };
        const bool same_quantization = shared &&
            execution.message_bits == shared->gpu_config.message_bits &&
            execution.fractional_bits == shared->gpu_config.fractional_bits &&
            integer_bits(execution) == integer_bits(shared->gpu_config);
        quantized_prior = same_quantization ? shared->quantized_prior
                                            : std::make_shared<QuantizedPrior>();
        if (llrs.size() != static_cast<std::size_t>(h.bit_count))
            throw std::invalid_argument("channel_llrs length must equal bit_count");
        for (T value : llrs)
            if (!std::isfinite(value)) throw std::invalid_argument("channel_llrs must be finite");
        if (quantization_llrs) {
            if (!execution.message_bits || quantization_llrs->size() != llrs.size())
                throw std::invalid_argument("double quantization priors require integer messages and "
                                            "bit_count entries");
            for (double value : *quantization_llrs)
                if (!std::isfinite(value))
                    throw std::invalid_argument("quantization priors must be finite");
        }
        if (opts.max_iterations < 0)
            throw std::invalid_argument("max_iterations must be nonnegative");
        if (opts.check_update != BpCheckUpdate::MinSum &&
            opts.check_update != BpCheckUpdate::ProductSum &&
            opts.check_update != BpCheckUpdate::ProductSumProbabilityRatios)
            throw std::invalid_argument("unsupported CUDA BP check update");
        if (opts.check_update == BpCheckUpdate::ProductSum && !execution.allow_approximate_math)
            throw std::invalid_argument(
                "CUDA ProductSum requires allow_approximate_math=true: CUDA and CPU transcendental "
                "functions can change corrections and convergence near ties");
        const bool horizontal = opts.schedule == BpSchedule::SerialHorizontalCheckwise;
        const bool serial = gpu::capability::serial(opts.schedule);
        if (execution.bp_staging != GpuBpStaging::Auto && execution.bp_staging != GpuBpStaging::Global)
            throw std::invalid_argument("invalid CUDA BP staging policy");
        if (execution.message_bits != 0 && execution.message_bits != 16 &&
            execution.message_bits != 8)
            throw std::invalid_argument("CUDA BP message_bits must be 0, 8 or 16");
        if (execution.message_bits == 0)
            ensemble_simd::validate_integer_bits(0, 0, execution.integer_bits,
                                                 execution.posterior_integer_bits);
        const bool supported_integer_pair = gpu::capability::pair_supported(
            gpu::capability::Family::Bp, execution.message_bits, opts.schedule, opts.check_update);
        if (execution.message_bits == 16 && !supported_integer_pair)
            throw std::invalid_argument("CUDA int16 supports flooding and serial horizontal/vertical MinSum");
        if (execution.message_bits == 8 && !supported_integer_pair)
            throw std::invalid_argument("CUDA int8 supports flooding and serial horizontal/vertical MinSum");
        if (execution.message_bits && !serial) {
            if (execution.sticky_posterior)
                throw std::invalid_argument("CUDA integer flooding requires sticky_posterior=false");
            if (opts.min_sum_clamp != T(0))
                throw std::invalid_argument("CUDA integer flooding requires min_sum_clamp=0");
        }
        if (serial && opts.check_update == BpCheckUpdate::ProductSumProbabilityRatios)
            throw std::invalid_argument("probability ratios require a flooding schedule");
        if (!gpu::capability::schedule_supported(gpu::capability::Family::Bp, 0, opts.schedule))
            throw std::invalid_argument("unsupported CUDA BP schedule");
        if ((opts.layered || opts.layers || !serial_order.empty()) && !serial)
            throw std::invalid_argument("layers and serial_order require a serial schedule");
        if (opts.layers && !opts.layered)
            throw std::invalid_argument("layers requires layered=true");
        if (!execution.chunk_shots || execution.chunk_shots > 65535)
            throw std::invalid_argument("chunk_shots must be in [1,65535]");
        if (execution.cooperative_threads != 32 && execution.cooperative_threads != 64 &&
            execution.cooperative_threads != 128 && execution.cooperative_threads != 256)
            throw std::invalid_argument("cooperative_threads must be 32,64,128 or 256");
        if (opts.check_update == BpCheckUpdate::MinSum)
            config = validated_min_sum_transforms(std::move(config));
        else
            config = validated_product_sum_transforms(std::move(config));
        if (std::is_same_v<T, double> && execution.message_bits)
            throw std::invalid_argument(gpu::capability::kF64IntegerRefusal);
        // Every copy below reads a host vector until the stream is joined: this guard joins it before a throw frees a
        // vector declared above it; `parity` and `channel_ratios`, built below, are joined on their normal path only.
        struct JoinOnThrow {
            const gpu::Stream& stream;
            const int entered = std::uncaught_exceptions();
            ~JoinOnThrow() { if (std::uncaught_exceptions() > entered) (void)cudaStreamSynchronize(stream); }
        };
        const JoinOnThrow inputs{stream};
        auto upload = [&](auto& dst, const auto& src) {
            dst.upload(src.data(), src.size(), stream);
        };
        if (shared) {
            plan = shared->plan;
        } else {
            model->host_prior = llrs;
            upload(model->csr_ptr, h.csr_ptr);
            upload(model->csr_ind, h.csr_ind);
            upload(model->csc_ptr, h.csc_ptr);
            upload(model->csc_ind, h.csc_ind);
            upload(model->csc_edge, h.csc_edge);
            upload(model->prior, llrs);
            plan.m = h.check_count;
            plan.n = h.bit_count;
            plan.e = h.edge_count;
            plan.csr_ptr = model->csr_ptr.data();
            plan.csr_ind = model->csr_ind.data();
            plan.csc_ptr = model->csc_ptr.data();
            plan.csc_ind = model->csc_ind.data();
            plan.csc_edge = model->csc_edge.data();
            plan.prior = model->prior.data();
            if (std::is_same_v<T, float> && horizontal &&
                opts.check_update == BpCheckUpdate::MinSum && execution.message_bits == 0 &&
                opts.check_syndrome && h.check_count <= gpu::bp_parity_check_limit) {
                std::vector<unsigned> parity((h.check_count + 31) / 32, 0U);
                for (int r = 0; r < h.check_count; ++r)
                    for (int k = h.csr_ptr[r]; k < h.csr_ptr[r + 1]; ++k)
                        parity[r >> 5] ^= unsigned(bp::negative_sign(llrs[h.csr_ind[k]])) << (r & 31);
                upload(model->prior_parity, parity);
                stream.synchronize();  // the vector is local and the upload asynchronous
            }
            plan.allow_zero_syndrome_shortcut =
                bp::allows_zero_syndrome_shortcut(llrs.data(), h.bit_count);
            if (quantization_llrs)
                plan.allow_zero_syndrome_shortcut &= bp::allows_zero_syndrome_shortcut(
                    quantization_llrs->data(), h.bit_count);
            if (opts.check_update == BpCheckUpdate::ProductSumProbabilityRatios) {
                std::vector<T> channel_ratios(llrs.size());
                std::transform(llrs.begin(), llrs.end(), channel_ratios.begin(),
                               [](T v) { return bp::llr_to_ratio(v); });
                upload(model->ratios, channel_ratios);
                stream.synchronize();  // the vector is local and the upload asynchronous
                plan.ratios = model->ratios.data();
            }
        }
        // Schedule arrays always belong to this member, even when the model is shared.
        plan.waves = 0;
        plan.order = plan.wave_begin = plan.wave_ptr = plan.wave_rows = nullptr;
        plan.wave_first = nullptr;
        plan.budget = opts.max_iterations;
        plan.interval = std::max(1, opts.syndrome_check_interval);
        plan.check_syndrome = opts.check_syndrome;
        const bool minsum = opts.check_update == BpCheckUpdate::MinSum;
        const bool vertical_cells = minsum && serial && !horizontal;
        plan.offset = minsum ? opts.min_sum_offset : opts.product_sum_offset;
        plan.normalization = minsum ? opts.min_sum_normalization : opts.product_sum_normalization;
        plan.clamp = minsum ? opts.min_sum_clamp : opts.product_sum_clamp;
        // A copied graph plan must not retain another format's numeric pointers.
        plan.message_bits = execution.message_bits;
        plan.fractional_bits = 0;
        plan.dequant_step = T(1);
        plan.quantized_prior = nullptr;
        plan.quantized_prior_i8 = nullptr;
        if (execution.message_bits) {
            // One integer configuration for both widths: the message ceiling M
            // bounds every message quantity, the posterior ceiling P every
            // accumulator (kernels/bp_fixed_device.cuh); the omitted counts are
            // the full width and the message ceiling.
            const int bits = execution.message_bits, fraction = execution.fractional_bits;
            if (fraction < gpu::capability::minimum_fraction(bits) ||
                fraction > gpu::capability::maximum_fraction(bits))
                throw std::invalid_argument("CUDA int" + std::to_string(bits) +
                    " fractional_bits must be in [0," +
                    std::to_string(gpu::capability::maximum_fraction(bits)) + "]");
            ensemble_simd::validate_integer_bits(bits, fraction, execution.integer_bits,
                                                 execution.posterior_integer_bits);
            const int message_integer_bits =
                ensemble_simd::resolved_integer_bits(bits, fraction, execution.integer_bits);
            plan.message_bits = bits;
            plan.fractional_bits = fraction;
            plan.dequant_step = static_cast<T>(ensemble_simd::fixed_point_step(fraction));
            plan.quantized_max = static_cast<std::int16_t>(
                ensemble_simd::integer_code_ceiling(fraction, message_integer_bits));
            plan.posterior_max = static_cast<std::int16_t>(ensemble_simd::integer_code_ceiling(
                fraction, execution.posterior_integer_bits == ensemble_simd::kPosteriorBitsFromMessages
                              ? message_integer_bits : execution.posterior_integer_bits));
            // The freeze is the int8 lane's; an int16 plan never carries it.
            plan.sticky_posterior = bits == 8 && execution.sticky_posterior;
            const auto capped = [&](std::int16_t code) {
                return std::min<std::int16_t>(plan.quantized_max, code);
            };
            plan.quantized_offset =
                capped(ensemble_simd::fixed_point_quantize_offset(plan.offset, fraction));
            plan.quantized_clamp =
                capped(ensemble_simd::fixed_point_quantize_clamp(plan.clamp, fraction));
            plan.normalization_q15 =
                ensemble_simd::fixed_point_normalization_q15(plan.normalization);
            plan.degree_one_magnitude =
                capped(ensemble_simd::fixed_point_degree_one_magnitude(fraction));
            std::vector<unsigned> code_parity;
            const auto upload_code_parity = [&](const auto& codes) {
                if (!horizontal || opts.check_update != BpCheckUpdate::MinSum ||
                    !opts.check_syndrome || h.check_count > gpu::bp_parity_check_limit)
                    return;
                code_parity.assign((h.check_count + 31) / 32, 0U);
                for (int r = 0; r < h.check_count; ++r)
                    for (int k = h.csr_ptr[r]; k < h.csr_ptr[r + 1]; ++k)
                        code_parity[r >> 5] ^= unsigned(codes[h.csr_ind[k]] <= 0) << (r & 31);
                upload(quantized_prior->parity, code_parity);
            };
            if (!same_quantization) {
                // The double master prior when the owner holds one, else this T channel.
                const std::vector<double> fallback_priors = quantization_llrs
                    ? std::vector<double>{} : std::vector<double>(llrs.begin(), llrs.end());
                const auto& float_priors = quantization_llrs ? *quantization_llrs : fallback_priors;
                if (bits == 16) {
                    std::vector<std::int16_t> codes;
                    ensemble_simd::rank_preserving_quantize_priors<std::int16_t>(
                        h.check_count, h.bit_count, h.csr_ptr, h.csr_ind, float_priors, fraction,
                        static_cast<std::int16_t>(plan.quantized_max), codes);
                    const JoinOnThrow joined{stream};
                    upload(quantized_prior->i16, codes);
                    upload_code_parity(codes);
                    stream.synchronize();  // the codes are local and the uploads asynchronous
                } else {
                    std::vector<std::int8_t> codes;
                    ensemble_simd::rank_preserving_quantize_priors<std::int8_t>(
                        h.check_count, h.bit_count, h.csr_ptr, h.csr_ind, float_priors,
                        fraction, static_cast<std::int8_t>(plan.quantized_max), codes);
                    const JoinOnThrow joined{stream};
                    upload(quantized_prior->i8, codes);
                    upload_code_parity(codes);
                    stream.synchronize();  // the codes are local and the uploads asynchronous
                }
            }
            if (bits == 16) plan.quantized_prior = quantized_prior->i16.data();
            else plan.quantized_prior_i8 = quantized_prior->i8.data();
        }
        // A sign byte an edge is written only by a row one thread walks of product-sum
        // and of a horizontal wave off the warp route; every other round keeps none.
        edge_signs = opts.check_update == BpCheckUpdate::ProductSum;
        std::vector<int> wave_units;  // units of each serial dependency wave, in order
        if (serial) {
            const auto layers = axis_layering::AxisLayerPlan::build(
                h, horizontal, opts.layers ? &*opts.layers : nullptr,
                single_path_colouring({}, horizontal, opts.layers.has_value()));
            std::vector<int> sequence = serial_order;
            if (sequence.empty()) {
                if (opts.layered)
                    sequence = layers->layered_identity_order();
                else {
                    sequence.resize(layers->unit_count());
                    std::iota(sequence.begin(), sequence.end(), 0);
                }
            }
            std::vector<int> sorted = sequence;
            std::sort(sorted.begin(), sorted.end());
            if (sorted.size() != static_cast<std::size_t>(layers->unit_count()))
                throw std::invalid_argument("serial_order must cover the scheduled axis");
            for (std::size_t i = 0; i < sorted.size(); ++i)
                if (sorted[i] != static_cast<int>(i))
                    throw std::invalid_argument("serial_order must be a permutation");
            axis_layering::WaveDecomposition waves;
            detail::ConfigurationDigest order_digest;
            order_digest.range(std::span<const int>(sequence));
            effective_order = "fnv1a64:" + order_digest.hex();
            std::vector<int> a, b, paired;
            layers->wave_decomposition(sequence, waves, a, b);
            const bool queued = vertical_cells && gpu::bp_refresh_deferred(plan.e, plan.m);
            for (int w = 1; w <= waves.wave_count; ++w) {
                const int units = waves.wave_begin[w + 1] - waves.wave_begin[w];
                wave_units.push_back(units);
                wave_sizes.push_back(units);
                widest_wave = std::max(widest_wave, units);
                // A wave's columns share no check: it touches as many rows as edges.
                int rows = 0;
                for (int j = waves.wave_begin[w]; queued && j < waves.wave_begin[w + 1]; ++j)
                    rows += h.csc_ptr[waves.ordered[j] + 1] - h.csc_ptr[waves.ordered[j]];
                queue_rows = std::max(queue_rows, std::min(rows, plan.m));
                if (minsum && horizontal && !edge_signs)
                    edge_signs = !gpu::bp_horizontal_warp_rows(plan.e, plan.m, units, execution.cooperative_threads);
            }
            // A horizontal min-sum order carries the paired wave's order after its own
            // m rows (gpu::bp_horizontal_paired_wave): each wave's rows heaviest first.
            // The rows of a wave share no column, so any order inside a wave updates
            // the same bytes.
            std::vector<int> cell_ptr, cell_rows;
            const JoinOnThrow joined{stream};
            if (vertical_cells) {
                cell_ptr.reserve(plan.n + 1);
                cell_rows.reserve(plan.e);
                cell_ptr.push_back(0);
                for (int c : waves.ordered) {
                    const auto rows = h.csc_ind.begin();
                    cell_rows.insert(cell_rows.end(), rows + h.csc_ptr[c], rows + h.csc_ptr[c + 1]);
                    cell_ptr.push_back(static_cast<int>(cell_rows.size()));
                }
                upload(wave_ptr, cell_ptr);
                upload(wave_rows, cell_rows);
                plan.wave_ptr = wave_ptr.data();
                plan.wave_rows = wave_rows.data();
            }
            paired.assign(waves.ordered.begin(), waves.ordered.end());
            if (minsum && horizontal) {
                const auto degree = [&](int r) { return h.csr_ptr[r + 1] - h.csr_ptr[r]; };
                for (int w = 1; w <= waves.wave_count; ++w)
                    std::stable_sort(paired.begin() + waves.wave_begin[w], paired.begin() + waves.wave_begin[w + 1],
                                     [&](int x, int y) { return degree(x) > degree(y); });
                paired.insert(paired.begin(), waves.ordered.begin(), waves.ordered.end());
            }
            upload(order, paired);
            upload(wave_begin, waves.wave_begin);
            plan.waves = waves.wave_count;
            plan.order = order.data();
            plan.wave_begin = wave_begin.data();
            stream.synchronize();  // wave vectors are local and upload is asynchronous
        }
        if (minsum && !serial) {
            const gpu::BpFloodingLists lists(h);
            const JoinOnThrow joined{stream};
            const auto place = [&](auto& buffer, const auto& list) { upload(buffer, list); return buffer.data(); };
            flooding = {int(lists.part.size()), lists.joined, lists.joined_parts, place(flooding_begins, lists.begins),
                        place(flooding_part, lists.part), place(flooding_bits, lists.bits),
                        place(flooding_slices, lists.slices), place(flooding_edges, lists.edges),
                        place(flooding_places, lists.places), nullptr, nullptr, T(plan.quantized_max),
                        T(plan.posterior_max)};
            stream.synchronize();  // the lists are local and the uploads asynchronous
        }
        stream.synchronize();
        // An order every wave of which runs on the warp route (no sign bytes) and
        // whose waves average a row a warp keeps a block's warps busy, at the
        // configured width, or at the reference 128 threads, so an order busy at
        // 128 takes the same shape under a wider configured width.
        const bool busy = minsum && horizontal &&
            (gpu::bp_busy_order(plan.e, plan.m, plan.waves, widest_wave, execution.cooperative_threads) ||
             (execution.cooperative_threads > 128 &&
              gpu::bp_busy_order(plan.e, plan.m, plan.waves, widest_wave, 128)));
        // On a busy order the f32 entry runs its busy-order form (decode_shot), which
        // keeps the check-parity words when the model holds the prior's parity and
        // otherwise refreshes and walks the rows at a check; an order of
        // one-row waves is not busy and keeps the plain entry. Only
        // warp-routed rows flip words (bp_round), and every wave of a busy order is
        // warp-routed at any launch width: the route rule never demotes a wave as a
        // launch widens.
        if (busy && !execution.message_bits && plan.check_syndrome)
            check_parity = model->prior_parity.data();
        if (execution.message_bits && opts.schedule == BpSchedule::SerialHorizontalCheckwise &&
            plan.check_syndrome && quantized_prior->parity.data())
            check_parity = quantized_prior->parity.data();
        const std::size_t parity_bytes = check_parity ? gpu::bp_parity_bytes(plan.m) : 0;
        const std::size_t row_bytes = gpu::checked_product(plan.m, row_size());  // a vertical min-sum shot's
        staging = floods() ? prepare_flooding_staging<T>(plan, flooding.parts, execution)
                                : with_schedule(opts, [&]<BpSchedule Schedule>() {
            return prepare_update_staging<T, Schedule>(plan, opts, execution, busy, parity_bytes, row_bytes);
        });
        // Sparse launches use the widest legal block on busy horizontal orders,
        // horizontal orders of enough columns a wave and vertical orders of
        // enough columns per wave. Busy f32
        // launches above three shots per SM use compressed messages to reduce
        // memory traffic; sparse launches use the per-edge store.
        const bool vertical = opts.schedule == BpSchedule::SerialVerticalBitwise;
        const bool wide_vertical = minsum && vertical && plan.waves > 0 &&
            plan.n >= static_cast<long long>(plan.waves) * execution.cooperative_threads;
        // An f32 owner's product-sum flooding order whose checks outnumber the 256
        // threads of the one-shot floor takes the widest block for a launch of at
        // most a shot a multiprocessor (the shot has the multiprocessor to itself).
        const bool wide_flooding = std::is_same_v<T, float> && !serial && plan.m > 256 &&
            opts.check_update == BpCheckUpdate::ProductSum;
        // A horizontal min-sum order that is not busy (its waves average less than a row a warp) still runs
        // each round's column passes (the posterior hard decisions and the syndrome check) over all n
        // columns. Where its columns number at least kHorizontalColumnsPerWave a wave, a launch of at most a
        // shot a multiprocessor takes the widest block: those passes shorten while a wave's rows cost the
        // same. An order of short waves over few columns keeps the one-shot floor, whose barriers are cheaper.
        const bool wide_columns = minsum && horizontal && !busy && plan.waves > 0 &&
            plan.n >= static_cast<long long>(plan.waves) * kHorizontalColumnsPerWave;
        if (busy || wide_vertical || wide_flooding || wide_columns) {
            int multiprocessors = 0;
            gpu::check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                                             execution.device_id), "CUDA BP multiprocessor count");
            if (staging.info.wide_threads > execution.cooperative_threads)
                staging.info.wide_shots = static_cast<std::size_t>(multiprocessors);
            if (busy && std::is_same_v<T, float> && !execution.message_bits)
                per_edge_shots = 3 * static_cast<std::size_t>(multiprocessors);
            // Busy batches use 512 threads (256 for int8), or 1,024 when
            // fewer resident f32 shots keep posterior state within half L2.
            if (busy && std::is_same_v<T, float>) {
                int l2 = 0;
                gpu::check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, execution.device_id),
                           "CUDA BP L2 size");
                const std::size_t resident = static_cast<std::size_t>(multiprocessors) *
                    static_cast<std::size_t>(std::max(1, staging.info.resident_blocks_per_sm *
                                                             execution.cooperative_threads / 512));
                const int width = execution.message_bits == 8 ? 256
                    : !execution.message_bits &&
                              gpu::checked_product(resident, static_cast<std::size_t>(plan.n) * sizeof(T)) >
                                  static_cast<std::size_t>(l2) / 2
                          ? 1024 : 512;
                // A launch above per_edge_shots runs the compressed entry at this width, so the
                // width is capped at that entry's widest block as well as the per-edge form's.
                int widest = staging.info.wide_threads;
                if constexpr (std::is_same_v<T, float>)
                    if (!execution.message_bits) {
                        const auto entry = decode_kernel<T, BpSchedule::SerialHorizontalCheckwise,
                                                         BpCheckUpdate::MinSum, false, 0, true, true>;
                        cudaFuncAttributes compressed{};
                        gpu::check(cudaFuncGetAttributes(&compressed, entry), "CUDA BP compressed attributes");
                        widest = std::min(widest, gpu::widest_block(compressed));
                    }
                const int threads = std::min(width, widest);
                if (threads > execution.cooperative_threads)
                    staging.info.batch_threads = threads;
            }
        }
        // A staged integer horizontal owner holding code parity keeps the staged
        // entry for launches of at most one shot a multiprocessor and runs larger
        // ones in device memory with tracked words, where that entry holds the
        // batch width.
        if (staging.staged && horizontal && execution.message_bits && check_parity)
            with_format(plan, [&]<int Bits, bool Narrow>() {
                if constexpr (Bits > 0) {
                    const auto global = describe_staging<T, BpSchedule::SerialHorizontalCheckwise,
                                                         BpCheckUpdate::MinSum, false, Bits, true, Narrow>(
                        gpu::bp_parity_bytes(plan.m), execution.cooperative_threads);
                    const auto batch = staging.info.launch_threads(std::numeric_limits<std::size_t>::max(),
                                                                   execution.cooperative_threads);
                    if (global.info.wide_threads >= batch) {
                        int multiprocessors = 0;
                        gpu::check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                                                         execution.device_id), "CUDA BP multiprocessor count");
                        staging.info.staged_shots = static_cast<std::size_t>(multiprocessors);
                        staging.info.global_bytes = global.info.dynamic_shared_bytes;
                    }
                }
            });
        // Auto tries a per-shot cluster before the widest block for horizontal and
        // flooding min-sum launches.
        if (minsum && !vertical && execution.bp_staging == GpuBpStaging::Auto) {
            auto& info = staging.info;
            if (floods())
                info.one_shot_cluster_blocks = with_codes(plan, [&]<bool Codes>() {
                    return prepare_one_shot_cluster(
                        kFloodingCluster<T, Codes>, execution.device_id, info.cluster_shots,
                        [&](int largest) { return flooding_cluster_rule(h, flooding.parts, largest); });
                });
            else
                info.one_shot_cluster_blocks = with_format(plan, [&]<int Bits, bool Narrow>() {
                    return prepare_one_shot_cluster(
                        cluster_decode_kernel<T, Bits, Narrow>, execution.device_id, info.cluster_shots,
                        [&](int largest) { return one_shot_cluster_rule(h, wave_units, largest); });
                });
            if (info.one_shot_cluster_blocks > 1) info.one_shot_cluster_threads = gpu::kBpClusterBlockThreads;
        }
    }
    template<class Reserve>
    gpu::BpDeviceState<T> prepare(std::size_t shots, BpIo io, Reserve&& reserve) {
        const auto n = gpu::checked_product(shots, plan.n), m = gpu::checked_product(shots, plan.m),
                   e = gpu::checked_product(shots, plan.e);
        // Device composition supplies these fields; retain only empty-matrix
        // dummies. Previously owned host I/O stays valid across route switches.
        if (io == BpIo::Owned || !plan.n) {
            reserve(posterior, std::max(n, std::size_t(1)));
            reserve(hard, std::max(n, std::size_t(1)));
        }
        const bool integer = plan.message_bits != 0;
        const bool product = config.check_update == BpCheckUpdate::ProductSum;
        const bool ratios_mode = config.check_update == BpCheckUpdate::ProductSumProbabilityRatios;
        const auto real_edges = integer ? std::size_t(1) : std::max(e, std::size_t(1));
        const bool vertical = config.check_update == BpCheckUpdate::MinSum &&
            config.schedule == BpSchedule::SerialVerticalBitwise;
        const bool records = floods();
        const bool horizontal_min_sum = config.check_update == BpCheckUpdate::MinSum &&
            config.schedule == BpSchedule::SerialHorizontalCheckwise;
        // Per-edge messages for a launch of at most per_edge_shots, compressed ones
        // (a record per row, a sign bit per edge) for a larger one; both are held
        // for a chunk, whose last launch may be the smaller.
        const std::size_t packed_shots = shots > per_edge_shots ? shots : 0,
                          edges = std::max(gpu::checked_product(std::min(shots, per_edge_shots), plan.e),
                                           std::size_t(1));
        if (!integer && !horizontal_min_sum && !records) reserve(b2c, real_edges);
        if (!integer) reserve(c2b, vertical || records ? 1 : edges);
        reserve(check_messages, gpu::checked_product(packed_shots, std::max(plan.m, 1)));
        // Shared memory holds a staged owner's rows, but for a cluster's shot.
        std::size_t row_shots = vertical || records ? shots : 0;
        const std::size_t sum_shots = staging.held == gpu::BpFloodingHeld::Whole ? 0 : row_shots;
        if ((staging.staged || staging.held != gpu::BpFloodingHeld::Nothing) && row_shots) {
            row_shots = staging.info.one_shot_cluster_blocks > 1;
            for (const auto* info : {&staging.info, &history_shape})
                for (const std::size_t most : info->cluster_shots)
                    row_shots = std::max(row_shots, std::min(shots, most));
        }
        reserve(message_signs, gpu::checked_product(packed_shots, gpu::bp_message_sign_words(plan.m, plan.e)));
        reserve(temporary, product || ratios_mode ? real_edges : 1);
        reserve(prefix, product || ratios_mode ? real_edges : 1);
        reserve(edge_phi, product ? real_edges : 1);
        reserve(signs, edge_signs ? edges : 0);
        reserve(phi_sums, product ? std::max(m, std::size_t(1)) : 1);
        reserve(row_signs, product ? std::max(m, std::size_t(1)) : 1);
        if (io == BpIo::Owned || !plan.m) reserve(targets, std::max(m, std::size_t(1)));
        if (io == BpIo::Owned) {
            reserve(device_iterations, shots);
            reserve(device_converged, shots);
        }
        gpu::BpDeviceState<T> state{
            posterior.data(), b2c.data(),      c2b.data(),   temporary.data(), prefix.data(),
            phi_sums.data(),  edge_phi.data(), signs.data(), row_signs.data(), hard.data()};
        const int code_bits = records ? 0 : plan.message_bits;  // a flooding owner's codes lie in floating values
        if (history_prepared && code_bits == 16) reserve(history_codes, std::max(n, std::size_t(1)));
        if (history_prepared && code_bits == 8) reserve(history_codes_i8, std::max(n, std::size_t(1)));
        if (code_bits == 16) {
            reserve(quantized_posterior, std::max(n, std::size_t(1)));
            if (vertical) reserve(quantized_b2c, std::max(e, std::size_t(1)));
            else reserve(quantized_c2b, std::max(e, std::size_t(1)));
            state.quantized_posterior = quantized_posterior.data();
            state.quantized_b2c = quantized_b2c.data();
            state.quantized_c2b = quantized_c2b.data();
        }
        if (code_bits == 8) {
            reserve(quantized_posterior_i8, std::max(n, std::size_t(1)));
            if (vertical) reserve(quantized_b2c_i8, std::max(e, std::size_t(1)));
            else reserve(quantized_c2b_i8, std::max(e, std::size_t(1)));
            state.quantized_posterior_i8 = quantized_posterior_i8.data();
            state.quantized_b2c_i8 = quantized_b2c_i8.data();
            state.quantized_c2b_i8 = quantized_c2b_i8.data();
        }
        if (vertical) reserve(rows, gpu::checked_product(gpu::checked_product(row_shots, plan.m), row_size()));
        if (records) {
            reserve(flooding_rows, gpu::checked_product(row_shots, std::size_t(flooding.parts) + 1));
            reserve(flooding_sums, gpu::checked_product(std::max(row_shots, sum_shots), plan.n));
            if (history_prepared) reserve(flooding_folded, n);
        }
        state.rows = rows.data();
        return state;
    }
    gpu::BpDeviceState<T> prepare(std::size_t shots, BpIo io) {
        // Made by the first call, for most members of an ensemble only lend their plan.
        if ((plan.wave_ptr && !plan.wave_first) || (floods() && !flooding.first)) prepare_first_round();
        return prepare(shots, io, gpu::ReserveBuffers{});
    }
};
template <class T>
BpDecoderGpu<T>::BpDecoderGpu(const PCM& pcm, const std::vector<T>& llrs, const BpOptions<T>& opts,
                              GpuOptions execution, const std::vector<int>& serial_order,
                              const std::vector<double>* quantization_llrs) {
    gpu::DeviceGuard guard(execution.device_id);
    gpu::require_supported_device(execution.device_id);
    impl_ = std::make_unique<Impl>(pcm, llrs, opts, execution, serial_order, quantization_llrs);
    decoding.resize(pcm.bit_count);
    decoding_llrs = llrs;
}
template <class T>
BpDecoderGpu<T>::~BpDecoderGpu() {
    if (impl_) {
        gpu::NoThrowDeviceGuard guard(impl_->gpu_config.device_id);
        impl_.reset();
    }
}
template<class T>
BpDecoderGpu<T>::BpDecoderGpu(const PCM& pcm,BpChannelInput<T> channel,const BpOptions<T>& options,
                             GpuOptions execution,const std::vector<int>& order,
                             const std::vector<double>* quantization_llrs) {
    auto llrs = resolve_bp_llrs(channel);
    std::vector<double> master;
    if (execution.message_bits && channel.probabilities) {
        master = gpu::integer_master_channel(*channel.probabilities, true);
        if (!quantization_llrs) quantization_llrs = &master;
    }
    gpu::DeviceGuard construction_guard(execution.device_id);
    gpu::require_supported_device(execution.device_id);
    impl_ = std::make_unique<Impl>(pcm, llrs, options, execution, order, quantization_llrs);
    decoding.resize(pcm.bit_count);
    decoding_llrs = std::move(llrs);
    if(channel.probabilities && options.check_update == BpCheckUpdate::ProductSumProbabilityRatios) {
        std::vector<T> ratios(channel.probabilities->size());
        const T upper=channel_detail::clamp_bound_strictly_below(T(1));
        std::transform(channel.probabilities->begin(),channel.probabilities->end(),ratios.begin(),
                       [&](T p){return bp::prob1_to_ratio(bp::clamp_value(p,FloatTraits<T>::p_min(),upper));});
        gpu::DeviceGuard guard(execution.device_id);
        impl_->model->ratios.upload(ratios.data(),ratios.size(),impl_->stream);
        impl_->plan.ratios=impl_->model->ratios.data();
        impl_->plan.allow_zero_syndrome_shortcut &= bp::allows_zero_syndrome_shortcut(
            ratios.data(), impl_->plan.n, T(1));
        impl_->stream.synchronize();
    }
}
template <class T>
BpDecoderGpu<T>::BpDecoderGpu(BpDecoderGpu&&) noexcept = default;
template <class T>
const std::string& BpDecoderGpu<T>::effective_order_fingerprint() const noexcept {
    return impl_->effective_order;
}
template <class T>
BpDecoderGpu<T>& BpDecoderGpu<T>::operator=(BpDecoderGpu&& other) noexcept {
    if (this != &other) {
        BpDecoderGpu old(std::move(*this));
        impl_ = std::move(other.impl_);
        decoding = std::move(other.decoding);
        decoding_llrs = std::move(other.decoding_llrs);
        iterations_run = other.iterations_run;
        last_syndrome_satisfied = other.last_syndrome_satisfied;
    }
    return *this;
}
template <class T>
void BpDecoderGpu<T>::decode_device(const unsigned char* syndromes, unsigned char* output,
                                    T* posteriors, unsigned char* converged, int* iterations,
                                    std::size_t shots, void* stream_handle, T* history) {
    auto& x = *impl_;
    gpu::DeviceGuard guard(x.gpu_config.device_id);
    const auto stream = static_cast<cudaStream_t>(stream_handle);
    if (history && x.config.check_update == BpCheckUpdate::ProductSumProbabilityRatios)
        throw std::invalid_argument("a round-minimum history plane needs MinSum or ProductSum BP; "
                                    "ProductSumProbabilityRatios keeps none");
    // Normally prepared at construction by the pipeline (a launch captured into a
    // graph must not query the device); a direct caller's first plane prepares it.
    if (history) x.prepare_history();
    // Capacity is established once before any launch, so growing a later chunk
    // cannot free storage an earlier asynchronous launch is still reading.
    auto scratch = x.prepare(std::min(shots, x.gpu_config.chunk_shots), BpIo::Borrowed);
    for (std::size_t first = 0; first < shots; first += x.gpu_config.chunk_shots) {
        const auto count = std::min(shots - first, x.gpu_config.chunk_shots);
        auto state = scratch;
        if(x.plan.n) {
            state.hard = output + first * x.plan.n;
            state.posterior = posteriors + first * x.plan.n;
        }
        const auto* target=x.plan.m?syndromes+first*x.plan.m:x.targets.data();
        x.launch(state, target, iterations + first, converged + first, count, stream,
                 history && x.plan.n ? history + first * x.plan.n : nullptr);
        gpu::check(cudaGetLastError(), "CUDA BP device launch");
    }
}
template <class T>
void BpDecoderGpu<T>::append_workspace(gpu::BufferPlan& plan, std::size_t shots) {
    if (shots > impl_->gpu_config.chunk_shots)
        throw std::invalid_argument("prepared BP shots exceed chunk_shots");
    (void)impl_->prepare(shots, BpIo::Borrowed, plan);
}
template <class T>
void BpDecoderGpu<T>::prepare_history() {
    gpu::DeviceGuard guard(impl_->gpu_config.device_id);
    impl_->prepare_history();
}
template <class T>
void BpDecoderGpu<T>::prepare_device(std::size_t shots) {
    auto& x = *impl_;
    gpu::DeviceGuard guard(x.gpu_config.device_id);
    if (shots > x.gpu_config.chunk_shots)
        throw std::invalid_argument("prepared BP shots exceed chunk_shots");
    (void)x.prepare(shots, BpIo::Borrowed);
}
template <class T>
void BpDecoderGpu<T>::batch_decode_flat(std::span<const unsigned char> syndromes, std::size_t shots,
                                        std::span<unsigned char> output) {
    auto& x = *impl_;
    const auto in_count = gpu::checked_product(shots, x.plan.m),
               out_count = gpu::checked_product(shots, x.plan.n);
    if (syndromes.size() != in_count || output.size() != out_count)
        throw std::invalid_argument("CUDA BP batch shape mismatch");
    gpu::reject_overlapping_rows(syndromes, output);
    gpu::require_binary_syndrome(syndromes, "syndrome entries must be binary");
    gpu::DeviceGuard guard(x.gpu_config.device_id);
    // The whole-batch host publications (posteriors, iterations, convergence)
    // are priced against the host's headroom before any of them grows.
    runtime::require_host_growth("CUDA BP batch_decode_flat's posterior and iteration readback",
        runtime::saturating_sum(runtime::vector_growth_bytes(x.posteriors, out_count),
            runtime::saturating_sum(runtime::vector_growth_bytes(x.iterations, shots),
                                    runtime::vector_growth_bytes(x.converged, shots))),
        shots, runtime::saturating_sum(runtime::saturating_bytes(x.plan.n, sizeof(T)),
                                       sizeof(x.iterations[0]) + sizeof(x.converged[0])));
    x.iterations.reserve(shots);
    x.converged.reserve(shots);
    x.posteriors.reserve(out_count);
    x.iterations.resize(shots);
    x.converged.resize(shots);
    x.posteriors.resize(out_count);
    for (std::size_t first = 0; first < shots; first += x.gpu_config.chunk_shots) {
        const auto count = std::min(shots - first, x.gpu_config.chunk_shots);
        const auto state = x.prepare(count, BpIo::Owned);
        x.targets.upload(x.plan.m ? syndromes.data() + first * x.plan.m : nullptr, count * x.plan.m,
                         x.stream);
        x.launch(state, x.targets.data(), x.device_iterations.data(),
                 x.device_converged.data(), count, x.stream);
        gpu::check(cudaGetLastError(), "CUDA BP launch");
        x.hard.download(x.plan.n ? output.data() + first * x.plan.n : nullptr, count * x.plan.n,
                        x.stream);
        x.posterior.download(x.plan.n ? x.posteriors.data() + first * x.plan.n : nullptr,
                             count * x.plan.n, x.stream);
        x.device_iterations.download(x.iterations.data() + first, count, x.stream);
        x.device_converged.download(x.converged.data() + first, count, x.stream);
        x.stream.synchronize();
    }
    if (shots) {
        iterations_run = x.iterations.back();
        last_syndrome_satisfied = x.converged.back() != 0;
        if (x.plan.n) {
            std::copy(output.end() - x.plan.n, output.end(), decoding.begin());
            std::copy(x.posteriors.end() - x.plan.n, x.posteriors.end(), decoding_llrs.begin());
        }
    }
}
template <class T>
const std::vector<unsigned char>& BpDecoderGpu<T>::decode(
    const std::vector<unsigned char>& syndrome) {
    batch_decode_flat(syndrome, 1, decoding);
    return decoding;
}
template <class T>
void BpDecoderGpu<T>::batch_decode(const std::vector<std::vector<unsigned char>>& syndromes,
                                   std::vector<std::vector<unsigned char>>& output) {
    if (&syndromes == &output)
        throw std::invalid_argument("syndrome and output containers must not alias");
    std::vector<unsigned char> flat;
    flat.reserve(gpu::checked_product(syndromes.size(), check_count()));
    for (const auto& row : syndromes) {
        if (row.size() != static_cast<std::size_t>(check_count()))
            throw std::invalid_argument("syndrome length mismatch");
        flat.insert(flat.end(), row.begin(), row.end());
    }
    std::vector<unsigned char> result(gpu::checked_product(syndromes.size(), bit_count()));
    batch_decode_flat(flat, syndromes.size(), result);
    output.resize(syndromes.size());
    for (std::size_t i = 0; i < output.size(); ++i)
        output[i].assign(result.begin() + i * bit_count(), result.begin() + (i + 1) * bit_count());
}
template <class T>
const std::vector<int>& BpDecoderGpu<T>::batch_iterations() const noexcept {
    return impl_->iterations;
}
template <class T>
const std::vector<unsigned char>& BpDecoderGpu<T>::batch_converged() const noexcept {
    return impl_->converged;
}
template <class T>
const std::vector<T>& BpDecoderGpu<T>::batch_posteriors() const noexcept {
    return impl_->posteriors;
}
template <class T>
const BpOptions<T>& BpDecoderGpu<T>::options() const noexcept {
    return impl_->config;
}
template <class T>
GpuBpStagingInfo BpDecoderGpu<T>::staging_info() const noexcept {
    return impl_->staging.info;
}
template <class T>
GpuBpStagingInfo BpDecoderGpu<T>::history_staging_info() const noexcept {
    return impl_->history_prepared ? impl_->history_shape : impl_->staging.info;
}
template <class T>
const GpuOptions& BpDecoderGpu<T>::gpu_options() const noexcept {
    return impl_->gpu_config;
}
template <class T>
gpu::BpDevicePlan<T> BpDecoderGpu<T>::device_plan() const noexcept {
    return impl_->plan;
}
template <class T>
int BpDecoderGpu<T>::bit_count() const noexcept {
    return impl_->plan.n;
}
template <class T>
int BpDecoderGpu<T>::check_count() const noexcept {
    return impl_->plan.m;
}
template <class T>
int BpDecoderGpu<T>::max_column_degree() const noexcept {
    return impl_->graph->max_col_degree();
}
template <class T>
int BpDecoderGpu<T>::queue_rows() const noexcept {
    return impl_->queue_rows;
}
template <class T>
int BpDecoderGpu<T>::widest_wave() const noexcept {
    return impl_->widest_wave;
}
template <class T>
int BpDecoderGpu<T>::narrow_waves(int warps) const noexcept {
    return int(std::count_if(impl_->wave_sizes.begin(), impl_->wave_sizes.end(), [&](int units) { return units < warps; }));
}
template <class T>
std::size_t BpDecoderGpu<T>::device_workspace_bytes() const noexcept {
    const auto& x = *impl_;
    return x.device_iterations.bytes() + x.posterior.bytes() + x.b2c.bytes() + x.c2b.bytes() +
           x.temporary.bytes() + x.prefix.bytes() + x.phi_sums.bytes() + x.edge_phi.bytes() +
           x.signs.bytes() + x.row_signs.bytes() + x.hard.bytes() + x.targets.bytes() +
           x.device_converged.bytes() + x.quantized_posterior.bytes() + x.quantized_b2c.bytes() +
           x.quantized_c2b.bytes() + x.quantized_posterior_i8.bytes() + x.quantized_c2b_i8.bytes() +
           x.quantized_b2c_i8.bytes() + x.rows.bytes() + x.flooding_rows.bytes() + x.flooding_sums.bytes() +
           x.flooding_folded.bytes() +
           x.check_messages.bytes() + x.message_signs.bytes() + x.history_codes.bytes() + x.history_codes_i8.bytes();
}
template <class T>
BpDecoderGpu<T>::BpDecoderGpu(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
    decoding.resize(impl_->plan.n);
    decoding_llrs = impl_->model->host_prior;
}
template <class T>
BpDecoderGpu<T> BpDecoderGpu<T>::shared_member(const BpOptions<T>& opts,
                                              const std::vector<int>& order,
                                              const GpuOptions& execution) const {
    const auto& x = *impl_;
    if (execution.device_id != x.gpu_config.device_id ||
        opts.check_update != BpCheckUpdate::MinSum ||
        x.config.check_update != BpCheckUpdate::MinSum)
        throw std::invalid_argument("numeric CUDA members require the same device and MinSum model");
    gpu::DeviceGuard guard(execution.device_id);
    return BpDecoderGpu(std::make_unique<Impl>(x.graph->pcm(), x.model->host_prior,
        opts, execution, order, nullptr, &x));
}
template <class T>
std::size_t BpDecoderGpu<T>::device_model_bytes() const noexcept {
    return impl_->model->bytes() + impl_->quantized_prior->bytes();
}
template class BpDecoderGpu<float>;
template class BpDecoderGpu<double>;
}  // namespace ldpc
