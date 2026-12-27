// Shared scaffolding for the stand-alone tests/cpp parity suites.
//
// The suites are separate executables with separate fixtures. They share the
// deterministic case-stream PRNG, the label-prefixed failure reporting, the
// min-sum transform table the parity bands iterate, the team width of a
// batch-one node team and the test for an unavailable vector object.
//
// Header-only, with the OpenMP limit on OpenMP builds. Each suite uses a
// relative path, so no build file needs to know about it.

#ifndef LDPC_TESTS_CPP_SUPPORT_PARITY_SUPPORT_HPP
#define LDPC_TESTS_CPP_SUPPORT_PARITY_SUPPORT_HPP

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ldpc_test {

#ifdef _OPENMP
// Batch-one node-lane probes collect statistics. A zero shortcut reports the
// planned partition. The sanitiser's node team runs it with std::thread,
// while the scalar member team always takes the OpenMP limit.
inline int node_team_workers(const auto& report, int threads, int members) {
    const int planned = std::min(threads, members);
    if (report.zero_syndrome_fastpath_shots != 0) return planned;
#ifdef LDPC_TSAN_STD_THREADS
    if (report.selected_backend != decltype(report.selected_backend)::Scalar) return planned;
#endif
    return std::min(planned, omp_get_thread_limit());
}
#endif

// A construction refusal raised because no object exists for an instruction
// set on this build, CPU or cap: the one refusal a suite may skip on. The
// phrases are tests/_helpers.py's UNAVAILABLE_ISA_PHRASES.
inline bool is_unavailable_isa_refusal(const std::string& message) {
    for (const char* phrase :
         {" is unavailable to the ", " is unavailable in this process",
          " is unavailable in this build or CPU", " is unavailable on this CPU",
          "SIMD was disabled at compile time",
          "no float64 cross-shot SIMD object is usable on this runtime",
          "no serial-ensemble SIMD backend was compiled",
          "no serial-ensemble SIMD object was compiled"}) {
        if (message.find(phrase) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// Deterministic PRNG (splitmix64) without <random>, so the case stream is
// identical on every platform and standard library.
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) : state_(seed) {}

    uint64_t next() {
        uint64_t value = (state_ += 0x9e3779b97f4a7c15ULL);
        value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31U);
    }

    size_t bounded(size_t limit) {
        if (limit == 0) {
            throw std::logic_error("SplitMix64 bounded(0)");
        }
        return static_cast<size_t>(next() % static_cast<uint64_t>(limit));
    }

    // Same draw, for the suites that read a 32-bit bound.
    uint32_t below(uint32_t bound) {
        return static_cast<uint32_t>(bounded(bound));
    }

private:
    uint64_t state_;
};

inline void shuffle(SplitMix64& random, std::span<int> values) {
    for (size_t end = values.size(); end > 1U; --end) std::swap(values[end - 1U], values[random.bounded(end)]);
}

// A random order of 0 to `count` - 1.
inline std::vector<int> shuffled(SplitMix64& random, int count) {
    std::vector<int> order(static_cast<size_t>(count));
    std::iota(order.begin(), order.end(), 0);
    shuffle(random, order);
    return order;
}

// A failure names the fixture it came from: the suites run hundreds of
// generated cases and a bare message would not say which one broke.
template <typename FixtureT>
[[noreturn]] void fail(const FixtureT& fixture, const std::string& message) {
    throw std::runtime_error(fixture.label + ": " + message);
}

template <typename FixtureT>
void require(const FixtureT& fixture,
             bool condition,
             const std::string& message) {
    if (!condition) {
        fail(fixture, message);
    }
}

template <typename FixtureT, typename T>
void require_equal(const FixtureT& fixture,
                   const T& actual,
                   const T& expected,
                   const std::string& field) {
    if (actual != expected) {
        std::ostringstream message;
        message << field << " mismatch: actual=" << actual
                << " expected=" << expected;
        fail(fixture, message.str());
    }
}

// Which min-sum knobs one transform moved, for the suites that must prove
// their band covered each of them.
struct MinSumTransformTouched {
    bool offset = false;
    bool normalization = false;
    bool clamp = false;
};

// Eight settings of the check rule: offset, factor and clamp, in steps of a prior. An int16 fixture has no factor above
// one and takes its inverse.
template <typename FixtureT>
MinSumTransformTouched apply_min_sum_transform(FixtureT& fixture, uint64_t transform) {
    static constexpr float kSettings[8][3] = {{0, 1, 0},         {0.125F, 1, 0},     {0, 0.75F, 0},
                                              {0, 1, 1.5F},      {0.25F, 0.8125F, 0}, {0.5F, 1, 0.75F},
                                              {0, 1.125F, 2.5F}, {0.125F, 0.875F, 1.75F}};
    const auto& [offset, factor, clamp] = kSettings[transform % 8U];
    if constexpr (requires { fixture.frac_bits; }) {
        const auto one = static_cast<float>(1 << fixture.frac_bits);
        fixture.offset = static_cast<std::int16_t>(offset * one);
        fixture.normalization_q15 = static_cast<std::int16_t>(factor == 1 ? 0 : 32768 * std::min(factor, 1 / factor));
        fixture.clamp = static_cast<std::int16_t>(clamp * one);
    } else {
        fixture.offset = offset;
        fixture.normalization = factor;
        fixture.clamp = clamp;
    }
    return {offset != 0, factor != 1, clamp != 0};
}

}  // namespace ldpc_test

#endif  // LDPC_TESTS_CPP_SUPPORT_PARITY_SUPPORT_HPP
