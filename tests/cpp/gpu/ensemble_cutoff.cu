// Compare every lane's cutoff with an independent host order statistic, one
// value a lane (up to 32 members) and four a lane (up to 128 members).
#include <cuda_runtime.h>
#include "ldpc/decoders/ensemble/gpu/kernels/cutoff.cuh"
#include <algorithm>
#include <array>
#include <climits>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

constexpr int kSlots = 4;
struct Case { int values[32 * kSlots]; int limit, budget, expected, minimum; };
static void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
// Up to 32 members through the one-value form; up to 128 through four slots,
// member j in lane j % 32, slot j / 32.
__global__ void probe(const Case* cases, int count, int* errors) {
  const int index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (index >= count) return;
  const Case& c = cases[index];
  const int lane = threadIdx.x & 31;
  int values[kSlots];
  for (int slot = 0; slot < kSlots; ++slot) values[slot] = c.values[lane + 32 * slot];
  const int general = ldpc::ensemble_gpu_detail::warp_cutoff_round<true>(values, c.limit, c.budget);
  const int first = ldpc::ensemble_gpu_detail::warp_cutoff_round<false>(values, 1, c.budget);
  if (general != c.expected || first != c.minimum) atomicAdd(errors, 1);
  bool narrow = true;
  for (int slot = 1; slot < kSlots; ++slot) narrow &= c.values[lane + 32 * slot] == c.budget;
  if (__all_sync(0xffffffffu, narrow) && c.limit <= 32) {
    const int one = ldpc::ensemble_gpu_detail::warp_cutoff_round<true>(values[0], c.limit, c.budget);
    const int least = ldpc::ensemble_gpu_detail::warp_cutoff_round<false>(values[0], 1, c.budget);
    if (one != c.expected || least != c.minimum) atomicAdd(errors, 1);
  }
}
int main(int argc, char**) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
  try {
    std::vector<Case> cases;
    auto add = [&](int members, int limit, int budget, const std::array<int, 32 * kSlots>& input) {
      Case c{}; c.limit = limit; c.budget = budget;
      for (int member = 0; member < 32 * kSlots; ++member)
        c.values[member] = member < members ? std::min(input[member], budget) : budget;
      std::array<int, 32 * kSlots> sorted{};
      std::copy(c.values, c.values + 32 * kSlots, sorted.begin());
      c.minimum = *std::min_element(sorted.begin(), sorted.end());
      std::nth_element(sorted.begin(), sorted.begin() + limit - 1, sorted.end());
      c.expected = sorted[limit - 1]; cases.push_back(c);
    };
    std::mt19937 random(20260916);
    for (int members : {2, 3, 5, 8, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128})
      for (int limit = 1; limit <= members; limit += members > 32 ? 7 : 1)
        for (int budget : {0, 1, 5, 64, INT_MAX})
          for (int sample = 0; sample < (argc > 1 ? 4 : 32); ++sample) {
            std::array<int, 32 * kSlots> values{};
            for (int& value : values)
              value = sample == 0 ? 0 : sample == 1 ? INT_MAX :
                  sample % 3 == 0 ? int(random() & 1) :
                  int(random() % (static_cast<unsigned long long>(budget) + 1));
            add(members, limit, budget, values);
            if (limit != members) add(members, members, budget, values);
          }
    if (argc == 1)
      for (int members = 2; members <= 8; ++members)
        for (int mask = 0; mask < (1 << members); ++mask)
          for (int limit = 1; limit <= members; ++limit) {
            std::array<int, 32 * kSlots> values{};
            for (int lane = 0; lane < members; ++lane) values[lane] = (mask >> lane) & 1;
            add(members, limit, 1, values);
          }
    Case* device{}; int* errors{};
    check(cudaMalloc(&device, cases.size() * sizeof(Case)));
    check(cudaMalloc(&errors, sizeof(int)));
    check(cudaMemcpy(device, cases.data(), cases.size() * sizeof(Case), cudaMemcpyHostToDevice));
    check(cudaMemset(errors, 0, sizeof(int)));
    probe<<<(cases.size() + 3) / 4,128>>>(device, int(cases.size()), errors);
    check(cudaGetLastError());
    int failures = 0; check(cudaMemcpy(&failures, errors, sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaFree(errors)); check(cudaFree(device));
    if (failures) throw std::runtime_error("warp cutoff differs from host order statistic");
    std::cout << cases.size() << " cutoff cases match in every lane\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
