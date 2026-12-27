// gpu/kernels/sparse_fixed_score.cuh
//
// The integer candidate score of the CUDA ensembles (score_arithmetic == Integer): a base plus one delta for each set
// bit, from the tables that serial_ensemble_options.hpp builds for both backends. Integer addition gives the same sum
// in any order, so several warps may share a candidate.
//
// It is a fragment without a namespace of its own: include it inside the user's namespace, after <cstdint> and the CUDA
// vector types.

// `fixed` is [delta[0..n), base]. Lanes [0, stride) stride the bits, each warp adds its lanes with one shuffle
// butterfly, and the caller adds the warps' sums to the base. Every lane of the warp returns the warp's sum. The
// butterfly is needed because __reduce_add_sync is 32-bit only, while __shfl_xor_sync moves a long long as two 32-bit
// shuffles.
//
// The hard row may start at any byte. The bytes before its first 16-byte boundary and after its last take one scalar
// load each: fewer than 32 together, so one lane each. The 16-byte chunks between are read four a lane, and a zero word
// is skipped, so the costs of set bits alone are loaded. The loads must stay plain: the hard bytes may be another
// block's stores made visible by a fence, never read-only data.
__device__ __forceinline__ long long sparse_fixed_score(const uint8_t *hard,
                                                        const long long *fixed,
                                                        int n, int lane, int stride) {
  constexpr int run = 4;
  const int head = min(n, int((16 - (reinterpret_cast<uintptr_t>(hard) & 15)) & 15));
  const int chunks = (n - head) / 16, tail = head + 16 * chunks;
  long long sum = 0;
  const int edge = lane < head ? lane : tail + lane - head;
  if (edge < n && hard[edge])
    sum += fixed[edge];
  const uint4 *body = reinterpret_cast<const uint4 *>(hard + head);
  for (int c = lane; c < chunks; c += run * stride) {
    uint4 staged[run];
#pragma unroll
    for (int i = 0; i < run; ++i)
      staged[i] = c + i * stride < chunks ? body[c + i * stride] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < run; ++i) {
      const unsigned words[4] = {staged[i].x, staged[i].y, staged[i].z, staged[i].w};
      const long long *cost = fixed + head + 16 * (c + i * stride);
#pragma unroll
      for (int w = 0; w < 4; ++w)
        if (words[w])
#pragma unroll
          for (int k = 0; k < 4; ++k)
            if ((words[w] >> (8 * k)) & 0xffu)
              sum += cost[4 * w + k];
    }
  }
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  return sum;
}
