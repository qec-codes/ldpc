// Exercise the shared chunk transport with real H2D, D2D, memset and D2H work.
// One compute workspace is reused; publication order and device completion are
// checked independently of the driver's private slot/event bookkeeping.
#include "ldpc/decoders/core/gpu/chunk_stream.hpp"
#include "../support/check.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using ldpc::gpu::Buffer;
using ldpc::gpu::ChunkStream;
using ldpc::gpu::Stream;
using ldpc::gpu::check;

using ldpc_test::require;

struct Failure {
    int publication = -1;
    bool later_publications = false;
    int enqueue = -1;
};
struct Report {
    std::size_t executions = 0, publications = 0, published_shots = 0;
    std::size_t mapped_results = 0;
    std::string error;
};
struct Job {
    std::size_t first, count, slot;
};

class Probe {
    Stream compute_;
    ChunkStream io_;
    Buffer<std::uint8_t> workspace_, trace_;

public:
    explicit Probe(bool mapped = false) : io_(mapped) {}
    ~Probe() { io_.drain(compute_); }
    std::size_t device_bytes() const { return io_.device_bytes(); }
    std::size_t pinned_bytes() const { return io_.pinned_bytes(); }

    Report run(std::size_t shots, std::size_t chunk, std::size_t columns,
               bool streaming, unsigned nonce, Failure failure = {},
               bool empty_result = false) {
        require(chunk != 0, "test chunk must be positive");
        const std::size_t jobs = shots / chunk + (shots % chunk != 0);
        const auto result_bytes = [&](std::size_t count) {
            return empty_result ? std::size_t(0) : count * columns + count + 17;
        };
        const auto tag = [&](std::size_t ordinal) {
            return static_cast<std::uint8_t>((nonce + ordinal * 17) % 191 + 1);
        };
        io_.reserve(chunk * columns, result_bytes(chunk), streaming);
        workspace_.reserve(chunk * columns);
        trace_.reserve(jobs);
        // Unsubmitted jobs must retain this marker even after an exception.
        if (jobs) check(cudaMemsetAsync(trace_.data(), 0xd3, jobs, compute_), "clear trace");

        std::vector<std::uint8_t> input(shots * columns);
        for (std::size_t i = 0; i < input.size(); ++i)
            input[i] = static_cast<std::uint8_t>((i * 37 + nonce * 53 + i / columns * 11) % 251 + 1);
        const auto original = input;
        std::vector<std::uint8_t> output(input.size(), 0);
        std::vector<Job> executed;
        std::vector<std::size_t> published;
        executed.reserve(jobs);
        published.reserve(jobs);
        const auto unused = std::numeric_limits<std::size_t>::max();
        std::array<std::size_t, 2> previous{unused, unused};
        std::size_t next_first = 0;
        Report report;

        try {
            io_.run({input, {}, shots, columns, 0}, chunk, streaming, compute_, result_bytes,
                [&](std::size_t index, std::size_t count, bool streamed) {
                    const std::size_t ordinal = executed.size();
                    require(streamed == streaming, "execution mode changed");
                    require(index == ordinal % (streaming ? 2 : 1), "wrong execution slot");
                    require(count == std::min(chunk, shots - next_first), "wrong chunk count");
                    if (previous[index] != unused)
                        require(std::find(published.begin(), published.end(), previous[index]) != published.end(),
                                "slot refilled before its preceding result was published");
                    previous[index] = ordinal;
                    executed.push_back({next_first, count, index});
                    next_first += count;
                    auto& slot = io_.slots[index];
                    const std::size_t payload = count * columns;
                    if (!streamed) slot.input.upload(slot.pinned_input.data(), payload, compute_);

                    // The payload must cross the actual device input and one
                    // shared workspace before reaching the per-slot result.
                    if (payload) {
                        check(cudaMemcpyAsync(workspace_.data(), slot.input.data(), payload,
                                              cudaMemcpyDeviceToDevice, compute_), "stage device input");
                        check(cudaMemcpyAsync(trace_.data() + ordinal, workspace_.data(), 1,
                                              cudaMemcpyDeviceToDevice, compute_), "record device input");
                    } else {
                        check(cudaMemsetAsync(trace_.data() + ordinal, tag(ordinal), 1, compute_),
                              "record empty device input");
                    }
                    if (!empty_result) {
                        auto* destination = slot.pinned_result.device_data(result_bytes(count));
                        if (destination) ++report.mapped_results;
                        else destination = slot.result.data();
                        check(cudaMemsetAsync(destination, 0xa7, result_bytes(count), compute_),
                              "poison packed device result");
                        if (payload)
                            check(cudaMemcpyAsync(destination, workspace_.data(), payload,
                                                  cudaMemcpyDeviceToDevice, compute_), "pack device payload");
                        check(cudaMemsetAsync(destination + payload, tag(ordinal), count + 17, compute_),
                              "pack device metadata");
                    }
                    // An enqueue failure can leave valid work using this
                    // slot, even though no result download was submitted.
                    if (failure.enqueue == static_cast<int>(ordinal))
                        throw std::runtime_error("first enqueue failure");
                    if (!streamed)
                        slot.download(result_bytes(count), compute_);
                },
                [&](const std::uint8_t* packed, std::size_t first, std::size_t count) {
                    const std::size_t ordinal = published.size();
                    require(ordinal < executed.size(), "publication without a producer");
                    const auto& job = executed[ordinal];
                    require(first == job.first && count == job.count, "publication changed chunk order");
                    const std::size_t payload = count * columns;
                    if (!empty_result) {
                        for (std::size_t i = 0; i < payload; ++i)
                            require(packed[i] == original[first * columns + i], "device payload changed");
                        for (std::size_t i = payload; i < result_bytes(count); ++i)
                            require(packed[i] == tag(ordinal), "device metadata belongs to another slot generation");
                        if (payload) std::memcpy(output.data() + first * columns, packed, payload);
                    } else if (!io_.slots[job.slot].result.bytes()) {
                        require(packed == nullptr, "zero-sized result unexpectedly allocated staging");
                    }
                    // Account before a numerical/publication exception, as
                    // the pipeline callback does. Later submitted jobs still
                    // need their own publication and accounting exactly once.
                    published.push_back(ordinal);
                    report.published_shots += count;
                    if (failure.publication == static_cast<int>(ordinal))
                        throw std::runtime_error("first publication failure");
                    if (failure.later_publications && failure.publication >= 0 &&
                        ordinal > static_cast<std::size_t>(failure.publication))
                        throw std::runtime_error("secondary publication failure");
                });
        } catch (const std::exception& error) {
            report.error = error.what();
        }
        report.executions = executed.size();
        report.publications = published.size();
        require(input == original, "transport changed the caller's input");
        require(cudaStreamQuery(compute_) == cudaSuccess, "run returned with compute still queued");

        // This copy is issued only after the completion query. It cannot
        // make an undrained producer pass the preceding assertion.
        std::vector<std::uint8_t> trace(jobs);
        trace_.download(trace.data(), trace.size(), compute_);
        compute_.synchronize();
        for (std::size_t ordinal = 0; ordinal < jobs; ++ordinal) {
            const auto expected = ordinal < executed.size()
                ? (columns ? original[executed[ordinal].first * columns] : tag(ordinal))
                : static_cast<std::uint8_t>(0xd3);
            require(trace[ordinal] == expected, "queued device work was lost or an extra job executed");
        }
        if (!empty_result) {
            const std::size_t entries = report.published_shots * columns;
            require(std::equal(output.begin(), output.begin() + static_cast<std::ptrdiff_t>(entries), original.begin()),
                    "published owned output changed after slot reuse");
        }
        return report;
    }
};

void expect(const Report& report, std::size_t executions, std::size_t publications,
            std::size_t published_shots, const std::string& error = {}) {
    require(report.executions == executions, "wrong number of executed chunks");
    require(report.publications == publications, "wrong number of published chunks");
    require(report.published_shots == published_shots, "queued publication counters were dropped or duplicated");
    require(report.error == error, "wrong first exception: " + report.error);
}

void successful_calls(bool streaming) {
    Probe probe;
    constexpr std::size_t chunk = 5;
    unsigned nonce = 1;
    // Include exact and partial one/two/three-chunk calls, several odd chunk
    // counts, changing payloads, and repeated event/slot generations.
    for (std::size_t shots : std::array<std::size_t, 11>{0, 1, 4, 5, 6, 10, 11, 15, 16, 26, 37}) {
        const auto report = probe.run(shots, chunk, 4099, streaming, nonce++);
        const std::size_t jobs = shots / chunk + (shots % chunk != 0);
        expect(report, jobs, jobs, shots);
    }
    const auto device = probe.device_bytes(), pinned = probe.pinned_bytes();
    for (unsigned repeat = 0; repeat < 4; ++repeat)
        expect(probe.run(23, chunk, 4099, streaming, nonce++), 5, 5, 23);
    require(probe.device_bytes() == device && probe.pinned_bytes() == pinned,
            "transport storage grew with cumulative shots");
    // Switching depth keeps old slots/events harmless and their storage valid.
    expect(probe.run(17, chunk, 4099, !streaming, nonce++), 4, 4, 17);
    expect(probe.run(12, chunk, 4099, streaming, nonce++), 3, 3, 12);
}

void publication_failures(bool streaming, bool mapped = false) {
    Probe probe(mapped);
    constexpr std::size_t chunk = 3;
    if (streaming) {
        // No new third job after publication 0 throws; publication 1 must
        // still be retained even when it raises a secondary exception.
        expect(probe.run(20, chunk, 1031, true, 20, {0, true, -1}),
               2, 2, 6, "first publication failure");
        expect(probe.run(7, chunk, 1031, true, 21), 3, 3, 7);
        // Error during the final drain, with the odd tail already submitted.
        expect(probe.run(7, chunk, 1031, true, 22, {1, false, -1}),
               3, 3, 7, "first publication failure");
        expect(probe.run(7, chunk, 1031, true, 23, {2, false, -1}),
               3, 3, 7, "first publication failure");
        // Failure after each slot has been reused at least once.
        expect(probe.run(20, chunk, 1031, true, 24, {3, false, -1}),
               5, 5, 15, "first publication failure");
    } else {
        expect(probe.run(20, chunk, 1031, false, 25, {0, true, -1}),
               1, 1, 3, "first publication failure");
        expect(probe.run(7, chunk, 1031, false, 26, {2, false, -1}),
               3, 3, 7, "first publication failure");
    }
    expect(probe.run(16, chunk, 1031, streaming, 27), 6, 6, 16);
}

void enqueue_failures(bool streaming, bool mapped = false) {
    Probe probe(mapped);
    constexpr std::size_t chunk = 3;
    expect(probe.run(20, chunk, 2053, streaming, 30, {-1, false, 0}),
           1, 0, 0, "first enqueue failure");
    expect(probe.run(10, chunk, 2053, streaming, 31), 4, 4, 10);
    // The first job was submitted; the second queued device work and threw.
    expect(probe.run(20, chunk, 2053, streaming, 32, {-1, false, 1}),
           2, 1, 3, "first enqueue failure");
    if (streaming)
        expect(probe.run(20, chunk, 2053, true, 33, {0, false, 1}),
               2, 1, 3, "first enqueue failure");
    expect(probe.run(20, chunk, 2053, streaming, 34, {-1, false, 3}),
           4, 3, 9, "first enqueue failure");
    expect(probe.run(13, chunk, 2053, streaming, 35), 5, 5, 13);
    // The full chunk uses DMA, the one-shot tail uses mapped output when
    // enabled. Both exceptions must drain the two different completion paths.
    expect(probe.run(4, chunk, 2053, streaming, 36, {-1, false, 1}),
           2, 1, 3, "first enqueue failure");
    expect(probe.run(4, chunk, 2053, streaming, 37, {1, false, -1}),
           2, 2, 4, "first publication failure");
    expect(probe.run(4, chunk, 2053, streaming, 38), 2, 2, 4);
}

void empty_regions(bool streaming, bool mapped = false) {
    Probe with_result(mapped), without_result(mapped);
    for (std::size_t shots : std::array<std::size_t, 6>{0, 1, 2, 3, 5, 9}) {
        const std::size_t jobs = shots / 2 + (shots % 2 != 0);
        expect(with_result.run(shots, 2, 0, streaming, 40), jobs, jobs, shots);
        expect(without_result.run(shots, 2, 0, streaming, 41, {}, true), jobs, jobs, shots);
        expect(without_result.run(shots, 2, 131, streaming, 42, {}, true), jobs, jobs, shots);
    }
}

void mapped_boundaries(bool streaming) {
    Probe probe(true);
    unsigned nonce = 50;
    // One row adds 18 metadata bytes. Grow past the mapping limit, then
    // return below it without shrinking the retained allocation.
    for (std::size_t columns : {4077U, 4078U, 4079U, 4077U, 4079U, 4078U}) {
        const auto report = probe.run(5, 1, columns, streaming, nonce++);
        expect(report, 5, 5, 5);
        require(report.mapped_results == (columns <= 4078 ? 5U : 0U),
                "producer did not use the actual result-size mapping policy");
    }
    const auto mixed = probe.run(5, 2, 2040, streaming, nonce++);
    expect(mixed, 3, 3, 5);
    require(mixed.mapped_results == 1, "full DMA chunks lost their mapped tail");
    expect(probe.run(5, 2, 2040, !streaming, nonce++, {}, true), 3, 3, 5);
    expect(probe.run(5, 2, 2040, streaming, nonce++), 3, 3, 5);
}

void continuous_admission(bool progress_witness, bool mapped = false) {
    struct Gate { std::atomic<bool> released{false}, timed_out{false}; } gate;
    Stream compute;
    ChunkStream io(mapped);
    constexpr std::size_t width = 4099;
    io.reserve(width, width, true);
    const auto device = io.device_bytes(), pinned = io.pinned_bytes();
    std::vector<std::uint8_t> source(width);
    const auto bytes_for = [&](std::size_t id) {
        // Odd period switches both slots between empty, mapped and DMA.
        constexpr std::array<std::size_t, 5> sizes{4095, 4096, 4097, 0, 4095};
        return mapped ? sizes[id % sizes.size()] : width;
    };
    std::size_t active_bytes = bytes_for(0);
    auto execute = [&](std::size_t slot, std::size_t, bool streamed) {
        require(streamed, "admission lost independent transfers");
        auto* destination = io.slots[slot].pinned_result.device_data(active_bytes);
        if (!destination) destination = io.slots[slot].result.data();
        if (active_bytes)
            check(cudaMemcpyAsync(destination, io.slots[slot].input.data(),
                                  active_bytes, cudaMemcpyDeviceToDevice, compute), "admission copy");
    };
    // Hold the compute stream behind host work to prove submit and poll do
    // not secretly join it. The timeout turns an accidental join into a
    // deterministic failure.
    if (progress_witness) for (const auto size : {bytes_for(0), std::size_t(0)}) {
        gate.released = false;
        gate.timed_out = false;
        active_bytes = size;
        check(cudaLaunchHostFunc(compute, [](void* raw) {
            auto& value = *static_cast<Gate*>(raw);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!value.released.load()) {
                if (std::chrono::steady_clock::now() >= deadline) { value.timed_out = true; break; }
                std::this_thread::yield();
            }
        }, &gate), "admission blocked compute witness");
        io.begin(compute);
        io.submit(std::span(source).first(active_bytes), 0, 1, active_bytes, execute);
        require(!io.front(false), "poll waited for an in-flight front");
        gate.released = true;
        require(!gate.timed_out, "submission waited for computation");
        require(io.front(true) != nullptr, "released admission failed to complete");
        io.acknowledge(); io.end();
    }
    for (std::size_t session = 0; session < 3; ++session) {
        io.begin(compute);
        require(!io.front(false), "empty admission query returned data");
        for (std::size_t id = 0; id < 14; ++id) {
            if (io.full()) {
                const auto* front = io.front(true);
                require(front && front->first == id - 2, "admission order changed");
                const auto* repeated = io.front(false);
                require(repeated && repeated->first == front->first && io.pending() == 2,
                        "unacknowledged front was consumed");
                const auto* bytes = io.slots[front->slot].pinned_result.data();
                require(std::all_of(bytes, bytes + bytes_for(front->first), [&](auto v) { return v == front->first + 1; }),
                        "admission borrowed input or reused live output");
                io.acknowledge();
            }
            std::fill(source.begin(), source.end(), std::uint8_t(id + 1));
            active_bytes = bytes_for(id);
            io.submit(std::span(source).first(active_bytes), id, 1, active_bytes, execute);
            std::fill(source.begin(), source.end(), 0xe7);
            if (io.full()) {
                bool refused = false;
                try { io.submit(source, 999, 1, width, execute); }
                catch (const std::runtime_error&) { refused = true; }
                require(refused && io.pending() == 2, "full admission consumed a job");
                refused = false;
                try { io.reserve(width * 2, width * 2, true); }
                catch (const std::logic_error&) { refused = true; }
                require(refused, "active transport grew");
            }
        }
        while (io.pending()) {
            const auto job = *io.front(true);
            const auto* bytes = io.slots[job.slot].pinned_result.data();
            require(std::all_of(bytes, bytes + bytes_for(job.first), [&](auto v) { return v == job.first + 1; }),
                    "final admission payload changed");
            io.acknowledge();
        }
        require(!io.front(true), "empty admission wait returned data");
        io.end();
        require(io.device_bytes() == device && io.pinned_bytes() == pinned,
                "continuous transport grew with cumulative submissions");
    }
}

// The rows of a host call in both forms against bits read one by one: staged from rows that begin `stride` bytes apart
// with every unused bit set, published into rows whose unused bits are zero, and the first one kept a byte a bit.
void host_batches() {
    using Bytes = std::vector<std::uint8_t>;
    constexpr std::size_t shots = 5, first = 1, count = 3;
    const auto value = [](std::size_t shot, std::size_t bit) {
        return std::uint8_t((shot * 5 + bit * 3 + bit / 7) % 4 == 0);
    };
    for (const bool packed : {false, true})
        for (const std::size_t bits : {0, 1, 7, 8, 9, 18, 70})
            for (const std::size_t padding : {0, 3}) {
                const std::size_t row = packed ? (bits + 7) / 8 : bits, stride = packed ? row + padding : row;
                Bytes in(row ? (shots - 1) * stride + row : 0, packed ? 0xFF : 0), out(shots * row, 0xFF);
                Bytes slot(count * bits, 7), results(shots * bits), kept;
                const auto set = [&](std::size_t shot, std::size_t bit) {
                    if (!packed) in[shot * stride + bit] = value(shot, bit);
                    else if (!value(shot, bit)) in[shot * stride + bit / 8] &= std::uint8_t(~(1u << bit % 8));
                };
                for (std::size_t shot = 0; shot < shots; ++shot)
                    for (std::size_t bit = 0; bit < bits; ++bit) set(shot, bit);
                const ldpc::gpu::HostBatch batch{in, out, shots, bits, bits, packed, stride};
                batch.require_shape("a well-formed batch was refused");
                batch.stage(slot.data(), first, count);
                for (std::size_t i = 0; i < slot.size(); ++i)
                    require(slot[i] == value(first + i / bits, i % bits), "a staged row is not the caller's");
                for (std::size_t i = 0; i < results.size(); ++i) results[i] = value(i / bits, i % bits);
                batch.publish(results.data(), 0, 2);
                batch.publish(results.data() + 2 * bits, 2, shots - 2);
                for (std::size_t shot = 0; shot < shots; ++shot)
                    for (std::size_t bit = 0; bit < 8 * row && packed; ++bit)
                        require((out[shot * row + bit / 8] >> bit % 8 & 1) == (bit < bits && value(shot, bit)),
                                "a published packed row is not the result's");
                if (!packed) require(out == results, "a published row is not the result's");
                const ldpc::gpu::HostBatch one{{in.data(), row}, {out.data(), row}, 1, bits, bits, packed, stride};
                one.keep(kept);
                results.resize(bits);
                require(kept == results, "a kept row is not the first");
            }
}
} // namespace

int main(int argc, char** argv) {
    // Instrumentation can synchronise intercepted APIs. Keep the native
    // progress witness separate; every payload/ordering/error test still runs.
    const bool instrumented = argc == 2 && std::string_view(argv[1]) == "--instrumented";
    if (argc > 1 && !instrumented) return 2;
    int devices = 0;
    try {
        host_batches();
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
        ldpc::gpu::DeviceGuard guard(0);
        ldpc::gpu::ResultStaging mapping(true);
        mapping.reserve(1);
        const bool mapped = mapping.device_data(1) != nullptr;
        continuous_admission(!instrumented);
        for (bool streaming : {false, true}) {
            successful_calls(streaming);
            publication_failures(streaming);
            enqueue_failures(streaming);
            empty_regions(streaming);
            if (mapped) {
                mapped_boundaries(streaming);
                publication_failures(streaming, true);
                enqueue_failures(streaming, true);
                empty_regions(streaming, true);
            }
        }
        if (mapped) continuous_admission(!instrumented, true);
        std::cout << "CUDA chunk stream mapped results: " << (mapped ? "covered" : "unavailable") << '\n';
        return ldpc_test::finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
