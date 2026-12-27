// Check device vertical-cache maintenance against a full host row rebuild after
// every update, including unchanged messages and zero signs, in every format and
// at every block width: an update that cannot repair the cache in place queues
// its row and a warp rebuilds it after the wave's join, an update that can
// queues nothing, and a repeated rebuild publishes the same summary. A wave of
// more rescans than the queue holds rescans the rest in their own threads.
#include "ldpc/decoders/bp/gpu/kernels/bp_device.cuh"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include "runs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using ldpc::gpu::Buffer, ldpc::gpu::check;
using ldpc_test::expect, ldpc_test::same_bits;
constexpr int base = 3, capacity = base + 257 + 1, steps = 96;
template <class T> using Summary = ldpc::bp::RowSummary<T>;

// The summary of the messages [first, last), its edges counted from messages[0].
template <class T> __host__ __device__ Summary<T> rebuild(const T* messages, int first, int last) {
    auto summary = ldpc::bp::build_row_summary_min3(messages + first, nullptr, last - first, false);
    if (summary.min1_edge >= 0) summary.min1_edge += first;
    if (summary.min2_edge >= 0) summary.min2_edge += first;
    if (summary.min3_edge >= 0) summary.min3_edge += first;
    return summary;
}
template <class T> bool same(const Summary<T>& a, const Summary<T>& b) {
    return a.known == b.known && a.degree == b.degree && a.sign_parity == b.sign_parity && a.min1_edge == b.min1_edge && a.min2_edge == b.min2_edge &&
           a.min3_edge == b.min3_edge && same_bits(a.min1_abs, b.min1_abs) && same_bits(a.min2_abs, b.min2_abs) && same_bits(a.min3_abs, b.min3_abs);
}
template <class T> void put(Buffer<T>& device, const std::vector<T>& host) {
    device.upload(host.data(), host.size(), nullptr);
    check(cudaStreamSynchronize(nullptr), "upload");
}
// Room for `count` values, written before the kernels run: a download reads the padding of a struct too.
template <class T> void fill(Buffer<T>& device, std::size_t count) {
    device.reserve(count);
    check(cudaMemset(device.data(), 0xa5, count * sizeof(T)), "fill");
}
template <class T> std::vector<T> get(const Buffer<T>& device, std::size_t count) {
    check(cudaGetLastError(), "launch");
    std::vector<T> host(count);
    device.download(host.data(), count, nullptr);
    check(cudaStreamSynchronize(nullptr), "download");
    return host;
}

template <class T> struct Input {
    int ptr[2];
    int edges[steps];
    T values[steps], initial[capacity];
};
template <class T> struct Output {
    Summary<T> summaries[steps], repeated[steps];
    T published[steps], messages[capacity];
    unsigned char flags[steps];
};

// Each step is a wave of one update: its push, if any, is counted in `flags`.
template <class T, bool Deferred>
__global__ void update_rows(const Input<T>* inputs, Output<T>* outputs) {
    const auto& input = inputs[blockIdx.x];
    auto& output = outputs[blockIdx.x];
    __shared__ int queue[1], counts[3];
    ldpc::gpu::BpWaveContext context{queue, counts, 1};
    ldpc::gpu::BpDevicePlan<double> plan{};
    plan.csr_ptr = input.ptr;
    if (threadIdx.x < 3) counts[threadIdx.x] = 0;
    for (int edge = threadIdx.x; edge < capacity; edge += blockDim.x)
        output.messages[edge] = input.initial[edge];
    __syncthreads();
    for (int step = 0; step < steps; ++step) {
        const int edge = input.edges[step];
        auto& summary = output.summaries[step];
        ldpc::gpu::bp_wave_open(&context, int(threadIdx.x));
        if (threadIdx.x == 0) {
            if (step) summary = output.summaries[step - 1];
            else summary = rebuild(output.messages, base, input.ptr[1]);
            ldpc::gpu::bp_update_summary(plan, output.messages, summary, 0, edge,
                                         input.values[step], Deferred ? &context : nullptr);
            output.flags[step] = Deferred ? counts[context.clock % 3] : 0;
        }
        __syncthreads();
        if constexpr (Deferred) {
            ldpc::gpu::bp_wave_close(plan, output.messages, &summary, &context, int(threadIdx.x),
                                     int(blockDim.x));
            __syncthreads();
            if (threadIdx.x == 0) output.repeated[step] = summary;
            __syncthreads();
            ldpc::gpu::bp_refresh_rows(plan, output.messages, &summary, queue, output.flags[step],
                                       int(threadIdx.x), int(blockDim.x));
        }
        __syncthreads();
        if (threadIdx.x == 0) output.published[step] = output.messages[edge];
    }
}

template <class T> std::vector<T> alphabet() {
    const T largest = std::numeric_limits<T>::max();
    std::vector<T> values{T(0), T(1), T(-1), T(2), T(-2), largest, T(-largest)};
    if constexpr (std::is_floating_point_v<T>) {
        const T tiny = std::numeric_limits<T>::denorm_min();
        const T inf = std::numeric_limits<T>::infinity();
        values.insert(values.end(), {T(-0.0), tiny, -tiny, inf, -inf,
                                     std::numeric_limits<T>::quiet_NaN(), T(.25), T(-.25)});
    }
    return values;
}

template <class T> std::vector<Input<T>> make_inputs() {
    const auto values = alphabet<T>();
    std::vector<Input<T>> inputs;
    for (int degree : {1, 2, 3, 4, 7, 31, 32, 33, 129, 257}) {
        for (int pattern = 0; pattern < 5; ++pattern) {
            Input<T> input{};
            input.ptr[0] = base;
            input.ptr[1] = base + degree;
            for (int edge = 0; edge < capacity; ++edge)
                input.initial[edge] = T(17); // Prefix/suffix canaries, too.
            for (int edge = base; edge < base + degree; ++edge) {
                input.initial[edge] = pattern == 0 ? T(0) : pattern == 1 ? T(1) :
                    pattern == 2 ? T(edge % 2 ? -1 : 1) :
                    values[(edge * 7 + pattern) % values.size()];
            }
            std::array<T, capacity> current{};
            std::copy_n(input.initial, capacity, current.begin());
            for (int step = 0; step < steps; ++step) {
                const int edge = base + ((step / 4) * 13 + pattern) % degree;
                const T value = step % 4 == 0 ? values[(step / 4 + pattern) % values.size()] :
                    step % 4 == 2 ? T(-current[edge]) : current[edge];
                input.edges[step] = edge;
                input.values[step] = current[edge] = value;
            }
            inputs.push_back(input);
        }
    }
    // Flip a cached boundary with known=3, then shorten the prefix by
    // increasing that boundary and flip the now-known=2 boundary. Later
    // magnitude changes must still agree with a complete row rebuild.
    Input<T> boundary{};
    boundary.ptr[0] = base;
    boundary.ptr[1] = base + 3;
    std::fill_n(boundary.initial, capacity, T(17));
    boundary.initial[base] = T(1);
    boundary.initial[base + 1] = T(2);
    boundary.initial[base + 2] = T(3);
    constexpr int edges[] = {2, 2, 2, 1, 1, 0};
    constexpr int values_after[] = {-3, 3, 4, -2, 5, -1};
    for (int step = 0; step < steps; ++step) {
        boundary.edges[step] = base + edges[step % 6];
        boundary.values[step] = T(values_after[step % 6]);
    }
    inputs.push_back(boundary);
    return inputs;
}

template <class T> void compare(const Input<T>& input, const Output<T>& output, bool deferred, const std::string& tag) {
    std::array<T, capacity> messages{};
    std::copy_n(input.initial, capacity, messages.begin());
    auto previous = rebuild(messages.data(), base, input.ptr[1]);
    for (int step = 0; step < steps; ++step) {
        const auto is = [&](bool ok, const char* what) { expect(ok, ok ? std::string() : tag + ", step " + std::to_string(step) + ": " + what); };
        const int edge = input.edges[step];
        const T old = messages[edge], value = input.values[step];
        messages[edge] = value;
        const auto& actual = output.summaries[step];
        // A repaired cache may know fewer than three minima; those that it knows are the row's.
        auto expected = rebuild(messages.data(), base, input.ptr[1]);
        is(actual.known >= 0 && actual.known <= expected.known, "the minima known");
        expected.known = actual.known;
        if (actual.known < 3) expected.min3_edge = actual.min3_edge, expected.min3_abs = actual.min3_abs;
        is(same(actual, expected), "the summary of the row");
        is(same_bits(output.published[step], value), "the message");
        if (old != value && old == -value) {
            is(actual.sign_parity != previous.sign_parity, "the parity after a change of sign");
            previous.sign_parity = actual.sign_parity;
            is(same(actual, previous) && (!deferred || output.flags[step] == 0), "a change of sign changes the parity alone and queues nothing");
        }
        if (deferred) is(same(output.repeated[step], actual), "a rebuild after a rebuild");
        if (deferred && old == value) {
            bool other_zero = false;
            if constexpr (std::is_floating_point_v<T>) other_zero = std::signbit(old) != std::signbit(value);
            is(output.flags[step] == other_zero, "a message that stays queues nothing");
        }
        previous = actual;
    }
    for (int edge = 0; edge < capacity; ++edge) expect(same_bits(output.messages[edge], messages[edge]), "the messages, and those beside the row");
}

template <class T> void run_updates() {
    const auto inputs = make_inputs<T>();
    Buffer<Input<T>> device_inputs;
    Buffer<Output<T>> device_outputs;
    put(device_inputs, inputs);
    for (int width : {32, 128, 256}) for (bool deferred : {false, true}) {
        fill(device_outputs, inputs.size());
        if (deferred) update_rows<T, true><<<inputs.size(), width>>>(device_inputs.data(), device_outputs.data());
        else update_rows<T, false><<<inputs.size(), width>>>(device_inputs.data(), device_outputs.data());
        const auto outputs = get(device_outputs, inputs.size());
        for (std::size_t row = 0; row < inputs.size(); ++row)
            compare(inputs[row], outputs[row], deferred, std::to_string(sizeof(T)) + " bytes, " + std::to_string(width) + " threads, deferred " + std::to_string(deferred) + ", row " + std::to_string(row));
    }
}

// Put three messages in each of lanes 0 and 16 so the first shuffle merges
// two complete local prefixes. Exhaust the alphabet to cover every prefix
// length, head interleaving and tie, including signed-zero payloads. NaNs and
// infinities are excluded by the ordinary finite-max row-summary sentinel.
constexpr int merge_degree = 96, merge_alphabet = 7, merge_cases = 117649;
__global__ void merge_rows(const double* alphabet, Summary<double>* summaries) {
    __shared__ double messages[merge_degree];
    for (int edge = threadIdx.x; edge < merge_degree; edge += blockDim.x)
        messages[edge] = alphabet[merge_alphabet - 1];
    __syncthreads();
    if (threadIdx.x < 6) {
        int code = int(blockIdx.x);
        for (unsigned i = 0; i < threadIdx.x; ++i) code /= merge_alphabet;
        messages[threadIdx.x * 16] = alphabet[code % merge_alphabet];
    }
    if (threadIdx.x == 0) summaries[blockIdx.x] = {};
    __syncthreads();
    const int ptr[2] = {0, merge_degree}, row = 0;
    ldpc::gpu::BpDevicePlan<double> plan{};
    plan.csr_ptr = ptr;
    ldpc::gpu::bp_refresh_rows(plan, messages, summaries + blockIdx.x, &row, 1, int(threadIdx.x),
                               int(blockDim.x));
}

void run_merges() {
    const std::vector<double> values{0., -0., std::numeric_limits<double>::denorm_min(), 1., std::numeric_limits<double>::max(),
                                     std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
    Buffer<double> device_values;
    Buffer<Summary<double>> device_summaries;
    put(device_values, values), fill(device_summaries, merge_cases);
    merge_rows<<<merge_cases, 128>>>(device_values.data(), device_summaries.data());
    const auto summaries = get(device_summaries, merge_cases);
    for (int row = 0; row < merge_cases; ++row) {
        std::array<double, merge_degree> messages;
        messages.fill(values.back());
        for (int i = 0, code = row; i < 6; ++i, code /= merge_alphabet) messages[i * 16] = values[code % merge_alphabet];
        auto expected = rebuild(messages.data(), 0, merge_degree);
        expected.sign_parity = summaries[row].sign_parity, expected.degree = summaries[row].degree;  // a refresh leaves them
        expect(same(summaries[row], expected), "two prefixes merged");
    }
}

// A wave whose eight rows all need rescans (each update finds its cache short)
// against queues of 0, 1, 3 and 8 rows: the first pushes queue and a warp a row
// rebuilds them after the join, the rest rescan in their own threads. Every push
// is counted, every row ends each wave as the host rebuild, and four waves turn
// the three counters once.
constexpr int wave_rows = 8, wave_degree = 40, waves = 4;
template <class T>
__global__ void queue_wave(const int* ptr, T* messages, Summary<T>* summaries, const T* values,
                           int queued, int* pushes, Summary<T>* after) {
    extern __shared__ int queue[];
    ldpc::gpu::BpWaveContext context{};
    if (queued) {
        context.rows = queue;
        context.counts = queue + queued;
        context.capacity = queued;
        if (threadIdx.x < 3) context.counts[threadIdx.x] = 0;
    }
    ldpc::gpu::BpDevicePlan<double> plan{};
    plan.csr_ptr = ptr;
    __syncthreads();
    for (int wave = 0; wave < waves; ++wave) {
        ldpc::gpu::bp_wave_open(&context, int(threadIdx.x));
        if (threadIdx.x < wave_rows) {
            const int row = int(threadIdx.x);
            summaries[row].known = 0;
            ldpc::gpu::bp_update_summary(plan, messages, summaries[row], row,
                                         ptr[row] + (7 * wave + row) % wave_degree,
                                         values[wave * wave_rows + row], &context);
        }
        __syncthreads();
        if (threadIdx.x == 0) pushes[wave] = queued ? context.counts[context.clock % 3] : 0;
        ldpc::gpu::bp_wave_close(plan, messages, summaries, &context, int(threadIdx.x), int(blockDim.x));
        __syncthreads();
        for (int row = int(threadIdx.x); row < wave_rows; row += int(blockDim.x))
            after[wave * wave_rows + row] = summaries[row];
        __syncthreads();
    }
}

template <class T> void run_queue() {
    std::vector<int> ptr(wave_rows + 1);
    for (int row = 0; row <= wave_rows; ++row) ptr[row] = row * wave_degree;
    std::vector<T> messages(wave_rows * wave_degree), values(waves * wave_rows);
    for (std::size_t k = 0; k < messages.size(); ++k) messages[k] = T(int(k * 37 % 23) - 11);
    std::vector<Summary<T>> initial, expected;
    for (int row = 0; row < wave_rows; ++row) initial.push_back(rebuild(messages.data(), ptr[row], ptr[row + 1]));
    auto current = messages;
    for (int wave = 0; wave < waves; ++wave) for (int row = 0; row < wave_rows; ++row) {
        const int edge = ptr[row] + (7 * wave + row) % wave_degree;
        current[edge] = values[wave * wave_rows + row] = T(current[edge] + T(5));
        expected.push_back(rebuild(current.data(), ptr[row], ptr[row + 1]));
    }
    Buffer<int> device_ptr, pushes;
    Buffer<T> device_messages, device_values;
    Buffer<Summary<T>> summaries, after;
    put(device_ptr, ptr), put(device_values, values), pushes.reserve(waves), fill(after, expected.size());
    for (int width : {32, 128, 256}) for (int queued : {0, 1, 3, wave_rows}) {
        put(device_messages, messages), put(summaries, initial);
        queue_wave<T><<<1, width, ldpc::gpu::bp_queue_bytes(queued)>>>(device_ptr.data(), device_messages.data(), summaries.data(), device_values.data(), queued,
                                                                      pushes.data(), after.data());
        const auto actual = get(after, expected.size());
        const std::string tag = std::to_string(sizeof(T)) + " bytes, " + std::to_string(width) + " threads, a queue of " + std::to_string(queued);
        expect(get(pushes, waves) == std::vector<int>(waves, queued ? wave_rows : 0), tag + ": every push is counted");
        for (std::size_t k = 0; k < expected.size(); ++k) expect(same(actual[k], expected[k]), tag + ": a row is its rebuild");
    }
}

// The integer row-cache update in 32-bit registers (bp_update_minima) against
// the shared update_row_summary_min3 on random streams over the alphabet,
// ceilings included: the same summary and the same rebuild request after every
// update its caller passes on (a changed value that is not a sign reversal).
template <class T> void run_minima_twin() {
    std::mt19937 rng(20261008);
    const auto values = alphabet<T>();
    for (int degree : {2, 3, 4, 9, 40}) for (int stream = 0; stream < 200; ++stream) {
        std::vector<T> row(static_cast<std::size_t>(degree));
        for (auto& v : row) v = values[rng() % values.size()];
        auto shared = rebuild(row.data(), 0, degree), twin = shared;
        for (int step = 0; step < 64; ++step) {
            const int edge = int(rng() % unsigned(degree));
            const T old = row[size_t(edge)], value = rng() % 2 ? values[rng() % values.size()] : T(int(rng() % 255) - 127);
            row[size_t(edge)] = value;
            if (value == old || old == -value) continue;
            const bool short_of = ldpc::bp::update_row_summary_min3(shared, edge, old, value);
            const bool twin_short_of = ldpc::gpu::bp_update_minima(twin, edge, int(old), int(value));
            expect(short_of == twin_short_of && same(shared, twin), "the update in 32-bit registers");
            if (short_of) ldpc::bp::refresh_row_summary_minima_min3(shared, row.data(), degree, 0), twin = shared;
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    return make_run([](bool) {
        run_updates<float>(), run_updates<double>(), run_updates<int8_t>(), run_updates<int16_t>();
        run_merges();
        run_queue<float>(), run_queue<double>(), run_queue<int8_t>(), run_queue<int16_t>();
        run_minima_twin<int8_t>(), run_minima_twin<int16_t>();
    }, argc, argv);
}
