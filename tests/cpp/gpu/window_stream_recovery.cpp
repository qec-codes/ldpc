// Guarded pinned-allocation refusal: a failed live-window growth must not
// publish a stride beyond retained backing; a standalone repair batch downloads
// its correction rows alone; a refused refinement-weight upload installs no
// weights. Link wrappers stay in this test.
#include "ldpc/decoders/window/gpu/window_decoder.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include "ldpc/decoders/osd/gpu/osd_decoder.hpp"
#include "ldpc/decoders/lsd/gpu/lsd_decoder.hpp"
#include "runs.hpp"
#include "../support/check.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

using namespace ldpc;
using namespace ldpc::gpu;
using ldpc_test::require;
namespace {
struct PinnedProbe {
    enum Action { None, Guard, Refuse, Grow } action = None;
    std::array<void*, 2> allocations{};
    uint8_t* current = nullptr;
    size_t requested = 0, failures = 0, copies = 0;
    std::array<size_t, 4> offsets{};
    bool observe = false, unexpected = false;
    static constexpr size_t incoming = 2, backing = 5 * incoming * 2;
} probe;
}
extern "C" cudaError_t __real_cudaMallocHost(void**, size_t);
extern "C" cudaError_t __real_cudaFreeHost(void*);
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMallocHost(void** pointer, size_t bytes) {
    const auto action = std::exchange(probe.action, PinnedProbe::None);
    if (action == PinnedProbe::None) return __real_cudaMallocHost(pointer, bytes);
    const size_t wanted = action == PinnedProbe::Guard ? 2 * probe.incoming : probe.backing;
    if (bytes != wanted) { probe.unexpected = true; return cudaErrorInvalidValue; }
    if (action == PinnedProbe::Refuse) { ++probe.failures; return cudaErrorMemoryAllocation; }
    // The library sees the size it asked for. The real pinned allocation is
    // larger, so a host write past that size stays inside it and is counted.
    const auto result = __real_cudaMallocHost(pointer, probe.backing);
    if (result == cudaSuccess) {
        probe.allocations[action == PinnedProbe::Guard ? 0 : 1] = *pointer;
        probe.current = static_cast<uint8_t*>(*pointer);
        probe.requested = bytes;
        std::fill_n(probe.current, probe.backing, uint8_t(0xa5));
    }
    return result;
}
extern "C" cudaError_t __wrap_cudaFreeHost(void* pointer) {
    const auto result = __real_cudaFreeHost(pointer);
    if (result == cudaSuccess) {
        for (auto& allocation : probe.allocations) if (allocation == pointer) allocation = nullptr;
        if (probe.current == pointer) probe.current = nullptr;
    }
    return result;
}
// Device-to-host copies while `count_downloads` is set; `refuse_upload` refuses the next host-to-device copy.
bool count_downloads = false, refuse_upload = false;
size_t downloads = 0;
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* target, const void* source, size_t bytes,
                                              cudaMemcpyKind kind, cudaStream_t stream) {
    if (count_downloads && kind == cudaMemcpyDeviceToHost) ++downloads;
    if (refuse_upload && kind == cudaMemcpyHostToDevice) {
        refuse_upload = false;
        return cudaErrorMemoryAllocation;
    }
    const auto offset = reinterpret_cast<uintptr_t>(source) - reinterpret_cast<uintptr_t>(probe.current);
    if (probe.observe && probe.current && kind == cudaMemcpyHostToDevice && offset < probe.backing) {
        if (probe.copies < probe.offsets.size()) probe.offsets[probe.copies] = offset;
        ++probe.copies;
    }
    return __real_cudaMemcpyAsync(target, source, bytes, kind, stream);
}

static bool session(SlidingWindowDecoder<float>& decoder, size_t shots, size_t stride) {
    probe.copies = 0;
    probe.observe = true;
    // Four nonempty rounds alternate both slots twice, including after restart.
    std::vector<uint8_t> expected(8 * shots);
    for (int round = 0; round < 4; ++round) {
        std::vector<uint8_t> values(2 * shots);
        for (size_t s = 0; s < shots; ++s)
            for (size_t r = 0; r < 2; ++r)
                expected[s * 8 + round * 2 + r] = values[s * 2 + r] = (s + round + r) % 2;
        decoder.stream_push_round(round, values);
    }
    probe.observe = false;
    require(decoder.stream_decode_ready(), "complete live window was not ready");
    const auto& result = decoder.stream_pending();
    require(result.corrections == expected && result.satisfied == std::vector<uint8_t>(shots, 1),
            "recovered live window changed correction or proof");
    decoder.stream_acknowledge();
    std::vector<uint8_t> satisfied(shots);
    decoder.stream_finish({}, satisfied);
    decoder.stream_close();
    require(satisfied == std::vector<uint8_t>(shots, 1), "live finish lost proof");
    require(probe.current && probe.copies == 4, "upload-offset witness missed staging or a round");
    std::cout << "shots=" << shots << " requested=" << probe.requested << " offsets=";
    for (auto offset : probe.offsets) std::cout << offset << ',';
    std::cout << '\n';
    return probe.offsets == std::array<size_t, 4>{0, stride, 0, stride} &&
        std::all_of(probe.current + probe.requested, probe.current + probe.backing,
                    [](uint8_t value) { return value == 0xa5; });
}
// A standalone repair batch publishes its correction rows: one download a chunk, the inconsistent second target
// included, and no satisfaction flags it would not publish.
static void repair_batch_downloads() {
    const PCM h(2, 1, {0, 1, 1}, {0});
    GpuOptions options;
    options.chunk_shots = 1;
    OsdDecoderGpu<float> osd(h, OsdOptions<float>{}, options);
    osd.set_channel_llrs({1.f});
    std::vector<std::vector<uint8_t>> out;
    downloads = 0;
    count_downloads = true;
    osd.batch_decode({{1, 0}, {0, 1}}, out, 0);
    count_downloads = false;
    require(out.size() == 2 && out[0] == std::vector<uint8_t>{1}, "standalone repair rows changed");
    require(downloads == 2, "a standalone repair batch downloads more than its correction rows");
}
// A fresh lsd_refine owner whose weight upload is refused installs no weights: the next solve is refused for
// its missing priors, and a retried channel decodes.
static void refused_refinement_upload() {
    LsdOptions<double> lsd;
    lsd.lsd_refine = 16;
    GpuOptions options;
    options.chunk_shots = 1;
    options.cooperative_threads = 32;
    options.repair_workspace_budget_bytes = size_t(16) << 20;
    LsdDecoderGpu<double> decoder(PCM(1, 2, {0, 2}, {0, 1}), lsd, options);
    bool refused = false;
    refuse_upload = true;
    try { decoder.set_channel_llrs({1., 2.}); }
    catch (const std::exception&) { refused = true; }
    refuse_upload = false;
    require(refused, "the refused weight upload was not reported");
    bool missing = false;
    try { (void)decoder.solve({1}, {1., 2.}); }
    catch (const std::invalid_argument& error) {
        missing = std::string(error.what()).find("prior weights") != std::string::npos;
    }
    require(missing, "a solve after a refused weight upload ran without its priors");
    decoder.set_channel_llrs({1., 2.});
    require(decoder.solve({1}, {1., 2.}) == std::vector<uint8_t>{1, 0}, "a retried channel does not decode");
}
int main(int argc, char** argv) {
    return make_run([](bool) {
        repair_batch_downloads();
        refused_refinement_upload();
        bool safe = true;
        {
            std::vector<int> ptr(9), ind(8);
            std::iota(ptr.begin(), ptr.end(), 0); std::iota(ind.begin(), ind.end(), 0);
            PCM h(8, 8, ptr, ind);
            WindowPlan plan(h, {0, 0, 1, 1, 2, 2, 3, 3}, 4, 4, 4);
            require(plan.window_count() == 1, "guard fixture must use one full window");
            PipelineOptions<float> options;
            options.member_cutoff = GpuMemberCutoff::CompleteRound;
            options.standalone = true; options.repair = Repair::Osd;
            options.gpu.chunk_shots = 5; options.gpu.use_cuda_graph = false;
            Pipeline<float> inner(h, std::vector<float>(8, 1), options);
            SlidingWindowDecoder<float> decoder(plan, {&inner});
            probe.action = PinnedProbe::Guard;
            decoder.start_stream(1);
            require(probe.current && !probe.unexpected, "initial pinned guard was not installed");
            require(session(decoder, 1, 2), "no-refusal control changed pinned guard or slot offsets");
            auto* retained = probe.current;
            probe.action = PinnedProbe::Refuse;
            bool refused = false;
            try { decoder.start_stream(5); }
            catch (const CudaError& error) { refused = error.code() == cudaErrorMemoryAllocation; }
            require(refused && probe.failures == 1 && probe.current == retained && probe.requested == 4,
                    "larger start did not retain the original pinned allocation on refusal");
            decoder.start_stream(1); // Skips growth: it must retain the old stride too.
            safe &= session(decoder, 1, 2);
            // A stale stride makes the second slot write these two bytes into the
            // contained guard, at offset 10, outside the requested [0,4).
            if (!safe)
                for (size_t i = 4; i < probe.backing; ++i)
                    require(retained[i] == (i == 10 ? 1 : i == 11 ? 0 : 0xa5),
                            "negative witness changed bytes outside the predicted bad offset");
            std::fill_n(retained, probe.backing, uint8_t(0xa5));
            decoder.start_stream(1);
            safe &= session(decoder, 1, 2);
            probe.action = PinnedProbe::Grow;
            decoder.start_stream(5);
            require(!probe.unexpected && probe.requested == 20 && !probe.allocations[0],
                    "later successful growth did not replace pinned backing");
            safe &= session(decoder, 5, 10);
            decoder.start_stream(1);
            safe &= session(decoder, 1, 10); // Retained capacity survives close/restart.
        }
        require(!probe.allocations[0] && !probe.allocations[1], "guarded pinned storage leaked");
        require(safe, "failed pinned growth published an out-of-bounds live-window staging stride");
    }, argc, argv);
}
