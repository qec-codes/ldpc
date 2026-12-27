// horizontal_edge.cpp
//
// Chooses the kernel of horizontal_edge.hpp at run time. This unit is compiled for the baseline instruction set and
// asks what the CPU and the operating system support; the kernels themselves must not. On AArch64 there is nothing to
// ask, and only the LDPC_SIMD_BACKEND cap can refuse. When an entry declines, the caller's scalar row gives the same
// bytes.

#include "horizontal_edge_internal.hpp"

#include "node_lane_backend_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace ldpc {
namespace bp_simd {

// Which object this build carries, as plain 0/1 macros: `defined` inside a
// macro body is undefined behaviour, so the guards are resolved here once.
#if defined(LDPC_HAVE_BP_HORIZONTAL_EDGE_AVX2) && !defined(LDPC_DISABLE_SIMD)
#define LDPC_EDGE_AVX2_OBJECT 1
#else
#define LDPC_EDGE_AVX2_OBJECT 0
#endif
#if defined(LDPC_HAVE_BP_HORIZONTAL_EDGE_NEON) && !defined(LDPC_DISABLE_SIMD)
#define LDPC_EDGE_NEON_OBJECT 1
#else
#define LDPC_EDGE_NEON_OBJECT 0
#endif

EdgeRows make_edge_rows(const int* csr_ptr, const int* csr_ind, int check_count,
                        int lanes) {
    EdgeRows out;
    out.lanes = lanes;
    out.rows.reserve(static_cast<std::size_t>(std::max(check_count, 0)));
    std::vector<int> singles, pairs, fours;
    // What does not fill a register counts as the next smaller kind.
    const auto keep_whole = [lanes](std::vector<int>& kind,
                                    std::vector<int>& smaller) {
        const auto rest =
            kind.end() - static_cast<std::ptrdiff_t>(kind.size()) % lanes;
        smaller.insert(smaller.end(), rest, kind.end());
        kind.erase(rest, kind.end());
    };
    for (int check = 0; check < check_count; ++check) {
        const int* run = csr_ind + csr_ptr[check];
        const int* const end = csr_ind + csr_ptr[check + 1];
        EdgeRow row;
        row.first = out.columns.size();
        row.degree = static_cast<int>(end - run);
        singles.clear();
        pairs.clear();
        fours.clear();
        while (run != end) {
            int length = 1;
            while (length < 4 && run + length != end &&
                   run[length] == run[length - 1] + 1) {
                ++length;
            }
            if (length == 3) length = 2;
            std::vector<int>& kind =
                length == 4 ? fours : length == 2 ? pairs : singles;
            kind.insert(kind.end(), run, run + length);
            run += length;
        }
        keep_whole(fours, pairs);
        keep_whole(pairs, singles);
        if (!singles.empty()) {
            singles.resize(row_scratch_elements(static_cast<int>(singles.size()),
                                                static_cast<std::size_t>(lanes)),
                           singles.back());
        }
        for (const auto* kind : {&singles, &pairs, &fours}) {
            out.columns.insert(out.columns.end(), kind->begin(), kind->end());
        }
        row.singles = static_cast<int>(singles.size());
        row.pairs = row.singles + static_cast<int>(pairs.size());
        row.fours = row.pairs + static_cast<int>(fours.size());
        out.widest = std::max(out.widest, row.fours);
        out.rows.push_back(row);
    }
    return out;
}

bool horizontal_edge_avx2_compiled() noexcept {
#if LDPC_EDGE_AVX2_OBJECT
    return true;
#else
    return false;
#endif
}

bool horizontal_edge_avx2_runtime_available() noexcept {
#if LDPC_EDGE_AVX2_OBJECT
    static const bool available =
        ensemble_simd::detail::runtime_has_avx2();
    return available;
#else
    return false;
#endif
}

bool horizontal_edge_neon_runtime_available() noexcept {
#if LDPC_EDGE_NEON_OBJECT
    // No CPUID question on AArch64: the object is runnable wherever it was
    // compiled. The process cap is the one thing that can withhold it.
    static const bool available =
        runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon);
    return available;
#else
    return false;
#endif
}

int horizontal_edge_vector_bytes() noexcept {
#if LDPC_EDGE_AVX2_OBJECT
    return 32;
#elif LDPC_EDGE_NEON_OBJECT
    return 16;
#else
    return 0;
#endif
}

runtime::CpuSimdBackend horizontal_edge_backend() noexcept {
#if LDPC_EDGE_AVX2_OBJECT
    return runtime::CpuSimdBackend::Avx2;
#elif LDPC_EDGE_NEON_OBJECT
    return runtime::CpuSimdBackend::Neon;
#else
    return runtime::CpuSimdBackend::Scalar;
#endif
}

bool horizontal_edge_runtime_available() noexcept {
#if LDPC_EDGE_AVX2_OBJECT
    return horizontal_edge_avx2_runtime_available();
#elif LDPC_EDGE_NEON_OBJECT
    return horizontal_edge_neon_runtime_available();
#else
    return false;
#endif
}

#if LDPC_EDGE_AVX2_OBJECT
#define LDPC_EDGE_ROUND(kind, round) detail::kind##_edge_round_avx2(round)
#elif LDPC_EDGE_NEON_OBJECT
#define LDPC_EDGE_ROUND(kind, round) detail::kind##_edge_round_neon(round)
#else
// No caller reaches a round, as no kernel is available.
#define LDPC_EDGE_ROUND(kind, round) static_cast<void>(round)
#endif

void horizontal_edge_round(const EdgeRound<float>& round) noexcept {
    LDPC_EDGE_ROUND(horizontal, round);
}
void horizontal_edge_round(const EdgeRound<double>& round) noexcept {
    LDPC_EDGE_ROUND(horizontal, round);
}
void horizontal_edge_round(const EdgeRound<std::int16_t>& round) noexcept {
    LDPC_EDGE_ROUND(horizontal, round);
}
void flooding_edge_round(const EdgeRound<float>& round) noexcept {
    LDPC_EDGE_ROUND(flooding, round);
}
void flooding_edge_round(const EdgeRound<double>& round) noexcept {
    LDPC_EDGE_ROUND(flooding, round);
}
void flooding_edge_round(const EdgeRound<std::int16_t>& round) noexcept {
    LDPC_EDGE_ROUND(flooding, round);
}

#undef LDPC_EDGE_ROUND
#undef LDPC_EDGE_AVX2_OBJECT
#undef LDPC_EDGE_NEON_OBJECT

}  // namespace bp_simd
}  // namespace ldpc
