// memory_budget.hpp
//
// Byte budgets for memory that a decoder keeps or allocates by batch: the
// worker clones of a repair pool, a cross-shot chunk, and a batch-sized
// allocation on the host.
//
// - A budget takes half of the available memory and divides it by the
//   cooperating processes or by their share of the CPUs. It reserves nothing
//   and coordinates no process.
// - Where the memory cannot be read a fixed bound applies. A domain that is
//   known to be full admits no growth.
// - An explicit budget of a pool replaces the estimate.
// - The resolver is a pure function of the readings. Tests give it a simulated
//   share (set_memory_share_for_testing).

#ifndef LDPC_RUNTIME_MEMORY_BUDGET_HPP
#define LDPC_RUNTIME_MEMORY_BUDGET_HPP

#include "memory/probe.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>
#include <span>
#include <string>
#include <utility>

namespace ldpc::runtime {

inline constexpr std::size_t kUnknownMemoryShareBytes = std::size_t{256} << 20;

struct MemoryBudget {
    std::size_t available_bytes = 0; // Smallest observed unsplit headroom.
    std::size_t process_count = 1;   // Explicit count or largest inferred count.
    std::size_t share_bytes = kUnknownMemoryShareBytes;
    bool known = false;
    const char* reason = "unknown_memory_256mib_fallback";
};

// Pure, saturating admission estimate. Each domain keeps half its headroom;
// absent an explicit count, ceil(domain CPUs / process affinity CPUs) divides
// that remainder. total_budget_bytes, when nonzero, further caps the share
// after division by the largest inferred (or explicit) process count. It is a
// caller's allowance, so the half-headroom reserve is not applied to it again.
// An incomplete snapshot also caps the answer at the portability fallback.
MemoryBudget resolve_memory_budget(
    std::span<const MemoryDomain> domains,
    std::size_t affinity_cpus,
    std::size_t process_count = 0,
    std::size_t total_budget_bytes = 0,
    bool complete = true) noexcept;

// Fresh snapshot, intended for configuration, diagnostics or a pool append,
// never an inner decoding loop. No global setting or reservation is changed.
MemoryBudget memory_budget(std::size_t total_budget_bytes = 0,
                           std::size_t process_count = 0) noexcept;

// The cross-shot chunk allowance: the bytes of chunk state one decoder may
// hold, from the full snapshot (MemAvailable, every visible cgroup-v2
// ancestor and a finite RLIMIT_AS). Each domain contributes
// (available + own_retained) / 2 / inferred process count, the repair share's
// rule with the decoder's own retained chunk block added back, so a decoder
// never shrinks against itself. An incomplete reading still applies every
// domain it read and caps the rest at kUnknownMemoryShareBytes; a blocked
// growth marker, or unread usage under a finite limit, affords zero growth (a
// domain of zero headroom); a known empty domain is a known zero. Only a
// reading with nothing readable is unknown.
struct ChunkMemoryAllowance {
    std::size_t bytes = 0;
    bool known = false;
};

// Pure: the allowance over a supplied snapshot.
ChunkMemoryAllowance resolve_chunk_memory_allowance(
    const memory::Snapshot& snapshot, std::size_t affinity_cpus,
    std::size_t own_retained) noexcept;

// Fresh snapshot; once per call at most, outside every OpenMP region. Read on
// Linux only: the allowance takes no process count, and macOS has no affinity
// to infer one from, so there and on every other platform it is unknown.
ChunkMemoryAllowance chunk_memory_allowance(std::size_t own_retained) noexcept;

// The host preflight: before a call grows a host block whose size scales with
// its batch (a whole-batch publication, an expanded or shifted copy, pinned
// transport), it asks whether the growth fits the host allowance. With `free`
// the smallest available_bytes of the domains a fresh snapshot reads
// (MemAvailable, every visible cgroup-v2 ancestor, a finite RLIMIT_AS) and
// `total` that domain's limit (MemTotal, memory.max, the address-space limit;
// `free` when unread), the allowance is the device side's rule,
// max(free / 2, free - max(256 MiB, total / 20)): the margin keeps memory for
// the rest of the process and its neighbours. A refusal changes no decoded
// byte: the call it refuses does not run. Growth up to
// kHostPreflightFloorBytes is not probed (a small call reads no file), and a
// snapshot that read no domain affords any growth.
inline constexpr std::size_t kHostPreflightFloorBytes = std::size_t{64} << 20;
inline constexpr std::size_t kHostPreflightReserveBytes = std::size_t{256} << 20;
struct HostPreflight {
    bool fits = true;
    std::size_t headroom = 0;  // the allowance when the growth does not fit
};
// Pure: the allowance of the snapshot's smallest-available domain, or zero
// with `known` false when it read none.
struct HostHeadroom {
    std::size_t bytes = 0;
    bool known = false;
};
HostHeadroom resolve_host_headroom(const memory::Snapshot& snapshot) noexcept;
// Pure: the verdict of `growth_bytes` against a supplied snapshot (no floor).
HostPreflight host_preflight(std::size_t growth_bytes, const memory::Snapshot& snapshot) noexcept;
// A fresh snapshot for growth above the floor; never inside a decoding loop.
HostPreflight host_preflight(std::size_t growth_bytes) noexcept;
// Test seam: a fixed allowance, applied to every growth with no floor, in place
// of the snapshot; kHostHeadroomFromSnapshot restores the snapshot.
inline constexpr std::size_t kHostHeadroomFromSnapshot = static_cast<std::size_t>(-1);
void set_host_headroom_for_testing(std::size_t bytes) noexcept;
std::size_t host_headroom_for_testing() noexcept;
// A simulated repair-pool share for tests: memory_budget() answers `bytes`
// (available and share, one process) without reading the host, until
// kMemoryShareFromSnapshot restores the live reading. Never the host's limit.
// Python: `_core._set_memory_share_for_testing`.
inline constexpr std::size_t kMemoryShareFromSnapshot = static_cast<std::size_t>(-1);
void set_memory_share_for_testing(std::size_t bytes) noexcept;

// The preflight's refusal, a std::bad_alloc (Python: MemoryError) thrown
// before anything grows: what would grow, by how much, the headroom and the
// largest batch that fits.
class HostMemoryRefusal : public std::bad_alloc {
    std::string message_;
public:
    explicit HostMemoryRefusal(std::string message) : message_(std::move(message)) {}
    const char* what() const noexcept override { return message_.c_str(); }
};
inline std::size_t saturating_bytes(std::size_t count, std::size_t size) noexcept {
    return size && count > std::numeric_limits<std::size_t>::max() / size
               ? std::numeric_limits<std::size_t>::max() : count * size;
}
inline std::size_t saturating_sum(std::size_t a, std::size_t b) noexcept {
    return a > std::numeric_limits<std::size_t>::max() - b ? std::numeric_limits<std::size_t>::max() : a + b;
}
// The block a vector must allocate to hold `count` entries: zero within its
// capacity, else `count` entries exactly (the caller reserves exactly, so a
// resize never doubles).
template <class Vector>
std::size_t vector_growth_bytes(const Vector& v, std::size_t count) noexcept {
    return count > v.capacity() ? saturating_bytes(count, sizeof(typename Vector::value_type)) : 0;
}
// Throws HostMemoryRefusal when `growth_bytes` (for `shots` shots of
// `per_shot_bytes` each) do not fit the host allowance.
inline void require_host_growth(const char* what, std::size_t growth_bytes, std::size_t shots,
                                std::size_t per_shot_bytes) {
    const HostPreflight verdict = host_preflight(growth_bytes);
    if (verdict.fits) return;
    const std::size_t fit = per_shot_bytes ? std::min(shots, verdict.headroom / per_shot_bytes) : shots;
    throw HostMemoryRefusal(std::string(what) + " needs " + std::to_string(growth_bytes) +
                            " more bytes of host memory for " + std::to_string(shots) + " shots and the host allows " +
                            std::to_string(verdict.headroom) + " (its available memory less the preflight margin); "
                            "nothing was allocated: " +
                            (fit ? "decode at most " + std::to_string(fit) + " shots a call"
                                 : std::string("not even one shot fits")));
}

namespace memory_detail {
// Deterministic file-system seam for Linux/procfs fixture tests. mountinfo's
// mount points are authoritative; proc_root only relocates the /proc inputs.
MemoryBudget read_procfs_budget(const char* proc_root,
                               std::size_t affinity_cpus,
                               std::size_t system_cpus,
                               std::size_t total_budget_bytes = 0,
                               std::size_t process_count = 0) noexcept;
}  // namespace memory_detail

}  // namespace ldpc::runtime

#endif  // LDPC_RUNTIME_MEMORY_BUDGET_HPP
