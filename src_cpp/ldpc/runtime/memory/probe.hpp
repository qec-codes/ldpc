// probe.hpp
//
// How much memory is left to this process: the facts, without a policy. All
// parsing of operating-system files stays behind this header.
//
// - Linux reads MemAvailable and the memory.max of every visible cgroup v2
//   ancestor less its use, where the file cache counts as free on both.
//   snapshot() also applies a finite RLIMIT_AS less VmSize; the share of the
//   repair pools keeps to physical memory.
// - macOS estimates one host domain from the Mach page statistics: the free
//   pages and an upper bound on the inactive file cache, below hw.memsize
//   (probe.cpp says why).
// - Windows is one host domain too: the free physical memory, or what is left
//   to commit where that is less.
// - A missing controller, a hidden ancestor or an unsupported platform leaves
//   the snapshot incomplete. Never read an incomplete snapshot as unlimited.

#ifndef LDPC_RUNTIME_MEMORY_PROBE_HPP
#define LDPC_RUNTIME_MEMORY_PROBE_HPP

#include <cstddef>
#include <vector>

namespace ldpc::runtime {

struct MemoryDomain {
    std::size_t available_bytes = 0;
    std::size_t cpu_count = 1;
    std::size_t limit_bytes = 0;
    bool limit_known = false;
    // False when the limit was read but its usage was not: available_bytes is
    // then the limit, an upper bound the repair share keeps and the chunk
    // allowance reads as zero growth.
    bool usage_known = true;
};

namespace memory {

struct Snapshot {
    std::vector<MemoryDomain> domains;
    bool complete = false;
    // Allocation-free refusal when an observed constraint cannot be stored.
    bool growth_blocked = false;
};

// Configuration/planning only: never call from an iteration or shot loop.
Snapshot snapshot() noexcept;

namespace detail {
// Proc inputs are relocated for deterministic fixtures; mountinfo remains
// authoritative for controller paths. Exceptions leave empty/incomplete
// fallback facts and block adaptive growth, so a lost constraint cannot become
// credit.
Snapshot read_procfs_snapshot(const char* proc_root,
                             std::size_t system_cpus) noexcept;
// A supplied finite virtual-address limit uses VmSize from the relocated proc
// tree. Missing/malformed usage returns zero headroom and marks incomplete.
MemoryDomain address_space_domain(const char* proc_root,
                                  std::size_t limit_bytes,
                                  bool& complete) noexcept;
}  // namespace detail

}  // namespace memory
}  // namespace ldpc::runtime
#endif  // LDPC_RUNTIME_MEMORY_PROBE_HPP
