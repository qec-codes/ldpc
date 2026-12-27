// simd_executor_dispatch.cpp
//
// Decides which build of the BP kernels runs on this host: scalar, AVX2,
// AVX-512 or NEON. CMake decides which of them exist; the checks here decide
// which one is entered, so that one wheel works on every host.
//
// Compile this file for the baseline instruction set only. It runs before
// anything is known about the host.

#include "cpu/simd/bp_simd_engine.hpp"
#include "../../core/error.hpp"
#include "../../runtime/backend_registry.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace ldpc {
namespace bpsimd {

namespace {

// One process cap. LDPC_SIMD_BACKEND ("avx512" / "avx2" / "scalar" /
// "off") is parsed once by runtime/backend_registry and is the upper bound
// for direct BP, maintained within-shot kernels, and ensemble SIMD alike.
// Per-decoder modes still decide whether an eligible route is used, and the
// ensemble's call-shape rule may choose a narrower eligible width, but no
// local selector may exceed this cap. In particular `scalar`/`off` disable
// every CPU vector route. This file only reports which direct-BP ISA objects
// this binary contains; CPU/OS discovery is likewise owned by the registry.

// See direct_engine_kernel() below: this counts the table walks that a decoder
// with a resolved plan does not make.
std::atomic<std::uint64_t> kDirectPolicyInvocations{0};

// Which of the kernel shapes the direct route compiled, capability- and
// cap-resolved once. There is no 256-bit AVX-512 direct-BP object: the
// AVX-512 TU builds the 512-bit cross-shot engines and the 512-bit round of
// the ensemble's int8 members, so avx512vl_256 is false here and the policy
// never has that shape to offer this route. The 128-bit NEON object
// exists exactly on an AArch64 build (simd_executor_neon.cpp).
const runtime::SimdKernelAvailability& direct_kernel_availability() {
    static const runtime::SimdKernelAvailability available = []() {
        runtime::validate_process_simd_backend_cap();
        constexpr runtime::SimdKernelAvailability built{
#if defined(LDPC_BP_SIMD_AVX2)
        true,
#else
        false,
#endif
false,  // No 256-bit AVX-512 object.
#if defined(LDPC_BP_SIMD_AVX512)
        true,
#else
        false,
#endif
#if defined(LDPC_BP_SIMD_NEON)
        true,
#else
        false,
#endif
        };
        return runtime::resolve_kernel_availability(built);
    }();
    return available;
}

}  // namespace

InterframeWorkspace::~InterframeWorkspace() { release(); }

InterframeWorkspace& InterframeWorkspace::operator=(
    const InterframeWorkspace& other) noexcept {
    if (this != &other) {
        release();
        growth_count_ = 0;
    }
    return *this;
}

InterframeWorkspace::InterframeWorkspace(
    InterframeWorkspace&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0)),
      growth_count_(std::exchange(other.growth_count_, 0)) {}

InterframeWorkspace& InterframeWorkspace::operator=(
    InterframeWorkspace&& other) noexcept {
    if (this != &other) {
        release();
        data_ = std::exchange(other.data_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        growth_count_ = std::exchange(other.growth_count_, 0);
    }
    return *this;
}

void InterframeWorkspace::release() noexcept {
    if (data_ != nullptr) {
        ::operator delete(data_, std::align_val_t{4096});
    }
    data_ = nullptr;
    capacity_ = 0;
}

void InterframeWorkspace::ensure(std::size_t required_bytes) {
    if (required_bytes <= capacity_) {
        return;
    }
    // No C++ object can have a size that cannot be represented by
    // ptrdiff_t. Reject that impossible request before aligned operator new:
    // ordinary allocators throw either way, while sanitising allocators abort
    // before the strong-exception guarantee below can be observed.
    if (required_bytes > static_cast<std::size_t>(
                             std::numeric_limits<std::ptrdiff_t>::max())) {
        throw std::bad_alloc();
    }
    // Allocate first: if this throws, the old hot allocation and every byte
    // reported for it remain untouched. Only then retire the old block.
    auto* const replacement = static_cast<unsigned char*>(
        ::operator new(required_bytes, std::align_val_t{4096}));
    release();
    data_ = replacement;
    capacity_ = required_bytes;
    ++growth_count_;
}

std::size_t interframe_stream_layout(const std::size_t* stream_bytes,
                                     std::size_t stream_count,
                                     std::size_t* offsets) noexcept {
    constexpr std::size_t kPage = 4096;
    constexpr std::size_t kStreamSeparation = 320;
    constexpr std::size_t kMax =
        std::numeric_limits<std::size_t>::max();
    const auto add = [](std::size_t left, std::size_t right) noexcept {
        return left > kMax - right ? kMax : left + right;
    };
    const auto mul = [](std::size_t left, std::size_t right) noexcept {
        return left != 0 && right > kMax / left ? kMax : left * right;
    };
    const auto page_up = [](std::size_t value) noexcept {
        if (value > kMax - (kPage - 1)) {
            return kMax;
        }
        return (value + (kPage - 1)) & ~(kPage - 1);
    };

    std::size_t cursor = 0;
    for (std::size_t i = 0; i < stream_count; ++i) {
        cursor = add(page_up(cursor), mul(i, kStreamSeparation));
        if (offsets != nullptr) {
            offsets[i] = cursor;
        }
        cursor = add(cursor, stream_bytes[i]);
    }
    return cursor;
}

bool avx512_runtime_available() {
    return direct_kernel_availability().avx512_512;
}

bool avx2_runtime_available() {
    return direct_kernel_availability().avx2_256;
}

bool neon_runtime_available() {
    return direct_kernel_availability().neon_128;
}

runtime::RouteKernelPlan direct_route_plan(
    const runtime::KernelRequest& request) noexcept {
    return runtime::plan_simd_kernels(request, direct_kernel_availability());
}

// The zero-per-call-policy seam. This function is the only way a
// direct-route call reaches the table, and a decoder that resolved a plan
// never calls it, so the counter it increments stays at zero for every
// configured route. It is a gate: it counts what no
// configured route does, and costs those routes
// nothing.
runtime::SimdKernel direct_engine_kernel(
    const runtime::KernelRequest& request) noexcept {
    kDirectPolicyInvocations.fetch_add(1, std::memory_order_relaxed);
    return runtime::select_simd_kernel(request, direct_kernel_availability())
        .kernel;
}

std::uint64_t direct_engine_policy_invocations() noexcept {
    return kDirectPolicyInvocations.load(std::memory_order_relaxed);
}

const char* active_simd_backend() {
    return runtime::backend_name(runtime::simd_kernel_isa(runtime::widest_available(direct_kernel_availability())));
}

size_t active_vector_bytes() {
    return runtime::backend_vector_bytes(runtime::simd_kernel_isa(runtime::widest_available(direct_kernel_availability())));
}

}  // namespace bpsimd
}  // namespace ldpc
