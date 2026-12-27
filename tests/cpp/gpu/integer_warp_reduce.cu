// Differential test of the production integer warp reducer against a
// sorted host oracle.
#include "ldpc/decoders/bp/gpu/kernels/bp_device.cuh"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

struct Row {
    int start, degree, edge_base, sentinel;
};
struct Result {
    int first, second, edge, parity;
};
void checked(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
__global__ void reduce_rows(const Row* rows, int count, const int* messages, Result* output) {
    const int thread = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int row_id = thread / 32, lane = thread & 31;
    // Every lane of an active warp participates, including lanes without an edge.
    if (row_id >= count) return;
    const Row row = rows[row_id];
    int first = row.sentinel, second = first, edge = -1, parity = 0;
    for (int local = lane; local < row.degree; local += 32) {
        const int message = messages[row.start + local];
        const int magnitude = message < 0 ? -message : message;
        parity ^= message <= 0;
        if (magnitude <= first) {
            second = first;
            first = magnitude;
            edge = row.edge_base + local;
        } else if (magnitude <= second) {
            second = magnitude;
        }
    }
    ldpc::gpu::bp_integer_warp_reduce(first, second, edge, parity);
    output[thread] = {first, second, edge, parity};
}
int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cerr << "CUDA device unavailable; skipping integer warp reduction test\n";
        return 77;
    }
    try {
        std::vector<Row> rows;
        std::vector<int> messages;
        std::vector<Result> expected;
        std::mt19937 rng(692027);
        for (int sentinel : {1, 3, 7, 127, 32767}) {
            for (int degree : {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17,
                               31, 32, 33, 63, 64, 65, 127, 128, 129, 257}) {
                for (int pattern = 0; pattern < 10; ++pattern) {
                    Row row{int(messages.size()), degree, 1000 + 301 * int(rows.size()), sentinel};
                    std::vector<std::pair<int, int>> keys;
                    int parity = 0;
                    for (int local = 0; local < degree; ++local) {
                        int value = 0;
                        switch (pattern) {
                        case 0: value = 0; break;
                        case 1: value = sentinel; break;
                        case 2: value = -sentinel; break;
                        case 3: value = local % 2 ? sentinel : -sentinel; break;
                        case 4: value = local % (sentinel + 1); break;
                        case 5: value = sentinel - local % (sentinel + 1); break;
                        case 6: value = local % 3 ? 0 : sentinel; break;
                        case 7: value = int(rng() % unsigned(2 * sentinel + 1)) - sentinel; break;
                        // Equal first/last minima exercise latest-edge ties in
                        // one lane and across lanes as the degree changes.
                        case 8: value = local == 0 || local + 1 == degree ? 0 : sentinel; break;
                        // A unique last minimum leaves the sentinel runner-up.
                        default: value = local + 1 == degree ? 0 : -sentinel; break;
                        }
                        messages.push_back(value);
                        keys.emplace_back(value < 0 ? -value : value, -(row.edge_base + local));
                        parity ^= value <= 0;
                    }
                    std::sort(keys.begin(), keys.end());
                    expected.push_back({degree ? keys[0].first : sentinel,
                                        degree > 1 ? keys[1].first : sentinel,
                                        degree ? -keys[0].second : -1, parity});
                    rows.push_back(row);
                }
            }
        }
        // An odd row count leaves a partial final CTA.
        rows.push_back(rows.back());
        expected.push_back(expected.back());
        Row* device_rows = nullptr;
        int* device_messages = nullptr;
        Result* device_output = nullptr;
        checked(cudaMalloc(&device_rows, rows.size() * sizeof(Row)));
        checked(cudaMalloc(&device_messages, messages.size() * sizeof(int)));
        constexpr std::size_t guard_lanes = 256;
        checked(cudaMalloc(&device_output, (rows.size() * 32 + guard_lanes) * sizeof(Result)));
        checked(cudaMemcpy(device_rows, rows.data(), rows.size() * sizeof(Row), cudaMemcpyHostToDevice));
        checked(cudaMemcpy(device_messages, messages.data(), messages.size() * sizeof(int), cudaMemcpyHostToDevice));
        std::size_t checks = 0;
        for (int width : {32, 64, 128, 256}) {
            const int block_warps = width / 32;
            std::vector<int> counts{1, 2, block_warps - 1, block_warps, block_warps + 1,
                                    int(rows.size())};
            std::sort(counts.begin(), counts.end());
            counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
            for (int count : counts) {
                if (count <= 0) continue;
                // The nonempty, mixed-pattern tail makes row-assignment
                // errors visible in partial launch shapes.
                const std::size_t begin = rows.size() - std::size_t(count);
                const std::size_t lanes = std::size_t(count) * 32;
                std::vector<Result> actual(lanes + guard_lanes);
                checked(cudaMemset(device_output, 0xa5, actual.size() * sizeof(Result)));
                reduce_rows<<<(lanes + width - 1) / width, width>>>(
                    device_rows + begin, count, device_messages, device_output);
                checked(cudaGetLastError());
                checked(cudaMemcpy(actual.data(), device_output, actual.size() * sizeof(Result), cudaMemcpyDeviceToHost));
                const auto tag = "width=" + std::to_string(width) +
                    " rows=" + std::to_string(count);
                for (int row = 0; row < count; ++row) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const auto a = actual[std::size_t(row) * 32 + lane], e = expected[begin + row];
                        if (a.first != e.first || a.second != e.second || a.edge != e.edge || a.parity != e.parity)
                            throw std::runtime_error("integer warp reduction differs: " + tag +
                                                     " row=" + std::to_string(row) + " lane=" + std::to_string(lane));
                        checks += 4;
                    }
                }
                const auto* guard = reinterpret_cast<const unsigned char*>(actual.data() + lanes);
                for (std::size_t byte = 0; byte < guard_lanes * sizeof(Result); ++byte) {
                    if (guard[byte] != 0xa5)
                        throw std::runtime_error("integer warp reduction overwrote inactive output: " + tag);
                    ++checks;
                }
            }
        }
        checked(cudaFree(device_output));
        checked(cudaFree(device_messages));
        checked(cudaFree(device_rows));
        std::cout << "integer warp reduction: " << checks << " checks, 0 failures\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
