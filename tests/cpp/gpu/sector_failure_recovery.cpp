// Failure-path recovery for the CUDA sector decoder (sector_decoder.cu and
// sector_decoder_launch.inc), using linker wraps (cmake/cuda.cmake) with no
// test seam in the library:
// (a) Post-fork launch error on a branched batch-one call (host eager,
//     borrowed-stream eager and host graph capture): a side-stream tail held
//     by a host callback opens only when the caller's stream waits on the side
//     stream's join event during unwind, so completion afterwards proves the
//     join without timing; re-running the same call on the same owner then
//     matches a fresh owner's rows and records.
// (b) A single shot after a growth that failed (failed_growth_cases).
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"
#include "ldpc/decoders/core/gpu/allocation_audit.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include "runs.hpp"
#include "../support/check.hpp"
#include "../support/sector_model_input.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <vector>

using namespace ldpc;
using namespace ldpc::gpu;

namespace {

using ldpc_test::require;

struct ForkFault {
    bool gate = true;
    cudaStream_t main = nullptr, side = nullptr;
    cudaEvent_t fork_event = nullptr, join_event = nullptr;
    std::size_t side_launches = 0, main_launches = 0;
    bool gated = false, pending = false, injected = false;
    bool join_attempted = false, joined = false, expired = false, open = false;
    std::mutex lock;
    std::condition_variable opened;
    Buffer<std::uint8_t> tail;
    Event done;

    explicit ForkFault(bool enable_gate = true) : gate(enable_gate) {
        if (gate) tail.reserve(1);
    }
    void release() {
        {
            std::lock_guard<std::mutex> guard(lock);
            open = true;
        }
        opened.notify_all();
    }
};

ForkFault* fork_active = nullptr;

struct ArmFork {
    explicit ArmFork(ForkFault& state) { fork_active = &state; }
    ~ArmFork() { fork_active = nullptr; }
};

struct AllocFault {
    std::size_t device_allocs = 0;
    std::size_t oom_after = std::numeric_limits<std::size_t>::max();
    std::size_t oom_failures = 0;
    bool poison = false;
    bool in_poison = false;

    void arm_oom_after(std::size_t skip) {
        oom_after = skip;
        oom_failures = 0;
    }
    void disarm_oom() {
        oom_after = std::numeric_limits<std::size_t>::max();
    }
} alloc_fault;

struct ArmOom {
    explicit ArmOom(std::size_t skip) { alloc_fault.arm_oom_after(skip); }
    ~ArmOom() { alloc_fault.disarm_oom(); }
};

struct PoisonAlloc {
    PoisonAlloc() { alloc_fault.poison = true; }
    ~PoisonAlloc() { alloc_fault.poison = false; }
};

void CUDART_CB gate_tail(void* data) {
    // CUDA-free. The timeout only bounds cleanup when the join regresses.
    auto& state = *static_cast<ForkFault*>(data);
    std::unique_lock<std::mutex> guard(state.lock);
    state.expired = !state.opened.wait_for(guard, std::chrono::seconds(10), [&] { return state.open; });
}

}  // namespace

extern "C" cudaError_t CUDARTAPI __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
extern "C" cudaError_t CUDARTAPI __wrap_cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (fork_active) {
        auto& state = *fork_active;
        if (!state.side) {
            state.fork_event = event;
            state.main = stream;
        } else if (state.gated && !state.join_event && stream == state.side) {
            state.join_event = event;
        }
    }
    return __real_cudaEventRecord(event, stream);
}

extern "C" cudaError_t CUDARTAPI __real_cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int);
extern "C" cudaError_t CUDARTAPI __wrap_cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event,
                                                           unsigned int flags) {
    if (fork_active && fork_active->join_event && event == fork_active->join_event &&
        stream == fork_active->main) {
        fork_active->join_attempted = true;
    }
    const auto result = __real_cudaStreamWaitEvent(stream, event, flags);
    if (result == cudaSuccess && fork_active) {
        auto& state = *fork_active;
        if (!state.side && state.fork_event && event == state.fork_event && stream != state.main) {
            state.side = stream;
        } else if (state.join_event && event == state.join_event && stream == state.main) {
            state.joined = true;
            state.release();
        }
    }
    return result;
}

#ifndef LDPC_CUDA_LAUNCH_WRAP_INTERNAL
#error "cmake/cuda.cmake defines LDPC_CUDA_LAUNCH_WRAP_INTERNAL from the symbol the compiler's launch stubs call"
#endif
#if LDPC_CUDA_LAUNCH_WRAP_INTERNAL
using LaunchedKernel = cudaKernel_t;
#define LDPC_TEST_LAUNCH(prefix) prefix##__cudaLaunchKernel
#else
using LaunchedKernel = const void*;
#define LDPC_TEST_LAUNCH(prefix) prefix##cudaLaunchKernel
#endif
extern "C" cudaError_t CUDARTAPI LDPC_TEST_LAUNCH(__real_)(LaunchedKernel, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t CUDARTAPI LDPC_TEST_LAUNCH(__wrap_)(LaunchedKernel kernel, dim3 grid, dim3 block, void** args, size_t shared,
                                                          cudaStream_t stream) {
    dim3 launch_block = block;
    if (fork_active && fork_active->join_event && !fork_active->injected && stream == fork_active->main &&
        ++fork_active->main_launches == 3) {
        fork_active->injected = true;
        launch_block = dim3(2048);
    }
    const auto result = LDPC_TEST_LAUNCH(__real_)(kernel, grid, launch_block, args, shared, stream);
    if (result == cudaSuccess && fork_active && fork_active->side && stream == fork_active->side) {
        auto& state = *fork_active;
        ++state.side_launches;
        if (!state.gated) {
            if (state.gate) {
                check(cudaLaunchHostFunc(stream, gate_tail, &state), "gate post-fork tail");
                check(cudaMemsetAsync(state.tail.data(), 0x5a, 1, stream), "enqueue post-fork tail");
                state.done.record(stream);
                state.pending = !state.done.ready();
            }
            state.gated = true;
        }
    }
    return result;
}

extern "C" cudaError_t __real_cudaMalloc(void**, size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** pointer, size_t bytes) {
    ++alloc_fault.device_allocs;
    if (alloc_fault.oom_after != std::numeric_limits<std::size_t>::max()) {
        if (alloc_fault.oom_after == 0) {
            alloc_fault.oom_after = std::numeric_limits<std::size_t>::max();
            ++alloc_fault.oom_failures;
            // A request no device can hold: the runtime refuses it as it refuses a real shortfall, last-error
            // slot included, and allocates nothing, whatever the card has free.
            return __real_cudaMalloc(pointer, std::numeric_limits<std::size_t>::max());
        }
        --alloc_fault.oom_after;
    }
    const auto status = __real_cudaMalloc(pointer, bytes);
    if (status == cudaSuccess && alloc_fault.poison && !alloc_fault.in_poison && bytes) {
        alloc_fault.in_poison = true;
        (void)cudaMemset(*pointer, 0xff, bytes);
        (void)cudaStreamSynchronize(nullptr);
        alloc_fault.in_poison = false;
    }
    return status;
}

namespace {

bool same_result(const SectorResult& a, const SectorResult& b, bool check_repairs = true) {
    return a.valid == b.valid && a.sector_only == b.sector_only && a.route == b.route &&
           a.cost == b.cost && a.path == b.path && a.checkpoint == b.checkpoint &&
           a.paths_started == b.paths_started && (!check_repairs || a.repairs == b.repairs);
}

// (a) Post-fork launch error in launch_segmented_local: host eager, borrowed-stream eager and host graph capture.
// The side-stream fork runs only on 512-thread batch-one tasks, which the device's own task rule selects for this
// fixture on some GPUs (the RTX 5090) and not on others (the GH200 selects narrower tasks): there the cases are
// skipped and said so, as no fork exists to fail. Returns whether they ran.
bool branched_post_fork_launch_error_cases() {
    // 1,199 local columns, at least kBranchColumns and below kClusterColumns, so a mixed soft and hard Exact cohort runs
    // branched launches of one shot on 512 threads.
    const auto model = ldpc_test::chain_model(600, true);
    require(model->local_graph(0).columns == 1199 && model->local_graph(1).columns == 1199,
            "branched fixture columns moved out of the 512-thread branch band");
    SectorOptions<float> options;
    options.paths = 4;
    options.passes = 5;
    options.iterations_per_pass = {2, 2, 1, 1, 2};
    options.prior_policy = SectorPriorPolicy::Feedback;
    options.interface_rule = SectorInterfaceRule::Exact;
    options.stop_at_first_valid_path = false;
    options.repair = SectorRepair::SectorOsd;
    options.node_lane_mode = SectorNodeLaneMode::Force;
    for (int path = 0; path < options.paths; ++path) {
        options.path_exchanges.push_back(path % 2
            ? SectorPathExchange{SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, false, 0.75}
            : SectorPathExchange{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75});
    }

    const std::size_t checks = static_cast<std::size_t>(model->detector_count());
    const std::size_t bits = static_cast<std::size_t>(model->input_parent_count());
    const std::size_t logs = static_cast<std::size_t>(model->observable_count());
    std::vector<std::uint8_t> syndrome(checks, 0);
    for (std::size_t d = 0; d < checks; ++d) {
        syndrome[d] = static_cast<std::uint8_t>((d % 29 == 0) || (d % 43 == 3));
    }

    SectorExecution ref_exec{0, 256, false};
    ref_exec.cooperative_threads = 128;
    SectorDecoderT<float> fresh(model, options, ref_exec);
    if (fresh.launch_task_threads(1) != 512) {
        std::cout << "SKIP branched cases: this device selects " << fresh.launch_task_threads(1)
                  << "-thread batch-one tasks for the fixture; the side-stream fork runs only at 512\n";
        return false;
    }
    std::vector<std::uint8_t> expected_physical(bits), expected_logical(logs);
    fresh.batch_decode_flat(syndrome, 1, expected_physical, false);
    const SectorResult expected_result = fresh.results()[0];
    fresh.batch_decode_flat(syndrome, 1, expected_logical, true);

    // Eager host and borrowed-stream calls: a gated tail on side_stream proves the join without timing.
    for (const bool borrowed : {false, true}) {
        SectorExecution exec{0, 256, false};
        exec.cooperative_threads = 128;
        SectorDecoderT<float> owner(model, options, exec);
        require(owner.launch_task_threads(1) == 512,
                "eager branched owner did not select 512-thread batch-one tasks");

        Stream caller;
        Buffer<std::uint8_t> d_in, d_out;
        Buffer<SectorResult> d_res;
        if (borrowed) {
            d_in.upload(syndrome.data(), syndrome.size(), caller);
            d_out.reserve(bits);
            d_res.reserve(1);
            caller.synchronize();
        }

        std::vector<std::uint8_t> actual(bits), actual_logical(logs);
        ForkFault refusal(true);
        bool refused = false;
        {
            ArmFork armed(refusal);
            try {
                if (borrowed) {
                    try {
                        owner.decode_device(d_in.data(), d_out.data(), d_res.data(), 1, caller, false);
                    } catch (...) {
                        caller.synchronize();
                        throw;
                    }
                } else {
                    owner.batch_decode_flat(syndrome, 1, actual, false);
                }
            } catch (const CudaError& error) {
                // A block of 2,048 threads is refused as an invalid value through __cudaLaunchKernel (CUDA 13.4).
                refused = error.code() == cudaErrorInvalidConfiguration || error.code() == cudaErrorInvalidValue;
            }
        }
        const bool completed = refusal.injected && refusal.done.ready() &&
                               cudaStreamQuery(refusal.side) == cudaSuccess;
        // Release the gate after observing the unwound boundary so a regression fails promptly.
        refusal.release();
        if (refusal.side) check(cudaStreamSynchronize(refusal.side), "drain branched refusal witness");

        require(refused && refusal.injected && refusal.pending && refusal.side_launches >= 1,
                "post-fork launch error did not fire after a live branched fork");
        require(cudaPeekAtLastError() == cudaSuccess,
                "post-fork launch error left the thread last-error slot set");
        require(refusal.joined, "branched unwind did not wait on the side stream's join event");
        require(completed && !refusal.expired,
                "branched soft-path work outlived the joined exception boundary");

        std::uint8_t tail = 0;
        refusal.tail.download(&tail, 1, caller);
        caller.synchronize();
        require(tail == 0x5a, "branched post-fork side-stream tail did not complete");

        if (borrowed) {
            owner.decode_device(d_in.data(), d_out.data(), d_res.data(), 1, caller, false);
            SectorResult rec{};
            d_out.download(actual.data(), actual.size(), caller);
            d_res.download(&rec, 1, caller);
            caller.synchronize();
            require(actual == expected_physical && same_result(rec, expected_result),
                    "borrowed-stream owner reuse after post-fork launch error differs from a fresh owner");
        }
        owner.batch_decode_flat(syndrome, 1, actual, false);
        require(actual == expected_physical && same_result(owner.results()[0], expected_result),
                "same-owner retry after post-fork launch error differs from a fresh owner");
        owner.batch_decode_flat(syndrome, 1, actual_logical, true);
        require(actual_logical == expected_logical,
                "same-owner logical retry after post-fork launch error differs from a fresh owner");
    }

    // Captured host call: an error during graph capture attempts the join and leaves capture cleanly ended.
    {
        SectorExecution exec{0, 256, true};
        exec.cooperative_threads = 128;
        SectorDecoderT<float> owner(model, options, exec);
        require(owner.launch_task_threads(1) == 512,
                "captured branched owner did not select 512-thread batch-one tasks");

        std::vector<std::uint8_t> actual(bits), actual_logical(logs);
        ForkFault refusal(false);
        bool refused = false;
        {
            ArmFork armed(refusal);
            try {
                owner.batch_decode_flat(syndrome, 1, actual, false);
            } catch (const CudaError& error) {
                refused = error.code() == cudaErrorInvalidConfiguration || error.code() == cudaErrorInvalidValue ||
                          error.code() == cudaErrorStreamCaptureInvalidated;
            }
        }
        require(refused && refusal.injected && refusal.side_launches >= 1,
                "captured post-fork launch error did not fire after the fork");
        require(refusal.join_attempted,
                "captured branched unwind did not join the side branch before ending capture");
        require(cudaPeekAtLastError() == cudaSuccess,
                "captured post-fork launch error left the thread last-error slot set");
        require(owner.graph_captures() == 0,
                "failed branched graph capture kept a cached graph");
        cudaStreamCaptureStatus side_status = cudaStreamCaptureStatusActive;
        check(cudaStreamIsCapturing(refusal.side, &side_status), "query branched side-stream capture");
        require(side_status == cudaStreamCaptureStatusNone,
                "branched side stream remained in capture mode after unwind");

        for (int replay = 0; replay < 2; ++replay) {
            owner.batch_decode_flat(syndrome, 1, actual, false);
            require(actual == expected_physical && same_result(owner.results()[0], expected_result),
                    "captured same-owner retry after post-fork launch error differs from a fresh owner");
        }
        require(owner.graph_captures() == 1 && owner.graph_launches() == 2,
                "captured same-owner retry did not capture once and replay cleanly");
        owner.batch_decode_flat(syndrome, 1, actual_logical, true);
        require(actual_logical == expected_logical,
                "captured same-owner logical retry differs from a fresh owner");
    }

    return true;
}

// (b) A single shot, a call of two whose last allocation fails, and the single shot again over new memory filled with 0xff: the state
// of a call is cleared, and its rows are those of a fresh decoder. The growth fails at cudaMalloc under a call with device memory, and
// at a `Buffer` under one from the host.
void failed_growth_cases() {
    const auto model = ldpc_test::chain_model(8, true);
    const auto checks = static_cast<std::size_t>(model->detector_count()), bits = static_cast<std::size_t>(model->input_parent_count());
    std::vector<std::uint8_t> two_shots(2 * checks);
    for (const std::size_t entry : {0, 2, 5, 7, 11, 14}) two_shots[entry] = 1;
    for (const std::size_t entry : {1, 3, 4, 8, 12, 15}) two_shots[checks + entry] = 1;
    const std::vector<std::uint8_t> shot(two_shots.begin(), two_shots.begin() + static_cast<std::ptrdiff_t>(checks));

    for (const bool first_valid_path : {false, true}) for (const bool graphs : {false, true}) {
        SectorOptions<float> options;
        options.paths = 4;
        options.passes = 5;
        options.iterations_per_pass = {2, 2, 1, 1, 2};
        options.prior_policy = SectorPriorPolicy::HardReweight;
        options.stop_at_first_valid_path = first_valid_path;
        options.repair = SectorRepair::SectorOsd;
        options.node_lane_mode = SectorNodeLaneMode::Force;
        SectorExecution exec{0, 0, graphs};  // an automatic chunk
        exec.cooperative_threads = 128;
        // A fixed budget, so that the automatic chunk, and with it the count of allocations, does not follow the free memory of the card.
        exec.memory_budget_bytes = std::size_t{64} << 20;

        SectorDecoderT<float> fresh(model, options, exec);
        require(fresh.execution().chunk_shots >= 2, "an automatic chunk of two shots at least");
        std::vector<std::uint8_t> physical(bits), logical(static_cast<std::size_t>(model->observable_count()));
        fresh.batch_decode_flat(shot, 1, physical, false);
        const SectorResult result = fresh.results()[0];
        fresh.batch_decode_flat(shot, 1, logical, true);
        const auto expect_shot = [&](SectorDecoderT<float>& owner, const char* what) {
            std::vector<std::uint8_t> output(bits);
            owner.batch_decode_flat(shot, 1, output, false);
            require(output == physical && same_result(owner.results()[0], result, !first_valid_path), what);
        };

        Stream stream;
        Buffer<std::uint8_t> input, output;
        Buffer<SectorResult> results;
        input.upload(two_shots.data(), two_shots.size(), stream);
        output.reserve(2 * bits);
        results.reserve(2);
        stream.synchronize();
        std::vector<std::uint8_t> host_output(2 * bits);
        for (const bool from_host : {false, true}) {
            const auto grow = [&](SectorDecoderT<float>& owner) {
                if (from_host) owner.batch_decode_flat(two_shots, 2, host_output, false);
                else owner.decode_device(input.data(), output.data(), results.data(), 2, stream, false), stream.synchronize();
            };
            std::size_t allocations = 0;
            {
                SectorDecoderT<float> probe(model, options, exec);
                expect_shot(probe, "a single shot differs from a fresh decoder's");
                AllocationAudit audit;
                const std::size_t before = alloc_fault.device_allocs;
                grow(probe);
                allocations = from_host ? audit.attempts : alloc_fault.device_allocs - before;
            }
            require(allocations >= 2, "a growth from one shot to two allocates more than once");

            SectorDecoderT<float> owner(model, options, exec);
            expect_shot(owner, "a single shot differs from a fresh decoder's");
            const std::size_t held = owner.device_workspace_bytes();
            bool refused = false;
            if (from_host) {
                AllocationAudit audit(allocations - 1);
                try { grow(owner); } catch (const std::bad_alloc&) { refused = true; }
                require(!audit.live_bytes && audit.allocations == audit.frees, "a failed growth keeps device memory");
            } else {
                ArmOom oom(allocations - 1);
                try { grow(owner); } catch (const CudaError& error) { refused = error.code() == cudaErrorMemoryAllocation; }
                require(alloc_fault.oom_failures == 1, "one allocation fails");
            }
            require(refused && cudaPeekAtLastError() == cudaSuccess, "a failed growth raises, and clears the thread's last error");
            require(owner.device_workspace_bytes() < held, "a failed growth keeps the state of a call");
            {
                PoisonAlloc poison;
                expect_shot(owner, "a single shot after a failed growth differs from a fresh decoder's");
            }
            std::vector<std::uint8_t> observables(logical.size());
            owner.batch_decode_flat(shot, 1, observables, true);
            require(observables == logical, "the logical output after a failed growth differs from a fresh decoder's");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    return make_run([](bool) {
        branched_post_fork_launch_error_cases();
        failed_growth_cases();
    }, argc, argv);
}
