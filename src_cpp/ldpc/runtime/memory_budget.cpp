// memory_budget.cpp
//
// Turns the readings of memory/probe.hpp into byte budgets: the share of a
// repair pool, the allowance of a cross-shot chunk and the host's check before
// a batch-sized allocation.
//
// A repair pool may use half of the free memory, divided by the processes that
// share the CPUs, and a fixed bound where the memory is unknown. The budgets
// are estimates: nothing is reserved.

#include "memory_budget.hpp"
#include "cpu_topology.hpp"

#include <algorithm>
#include <atomic>
#include <limits>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace ldpc::runtime {

MemoryBudget resolve_memory_budget(
    std::span<const MemoryDomain> domains, std::size_t affinity_cpus,
    std::size_t process_count, std::size_t total_budget_bytes,
    bool complete) noexcept {
    MemoryBudget answer;
    answer.known = complete && !domains.empty();
    answer.reason = answer.known ? "available_memory_share"
                                 : "unknown_memory_256mib_fallback";
    answer.process_count = std::max(std::size_t{1}, process_count);
    answer.share_bytes = answer.known ? std::numeric_limits<std::size_t>::max()
                                      : kUnknownMemoryShareBytes;
    affinity_cpus = std::max(std::size_t{1}, affinity_cpus);
    for (std::size_t index = 0; index < domains.size(); ++index) {
        const auto& domain = domains[index];
        const std::size_t cpus = std::max(std::size_t{1}, domain.cpu_count);
        const std::size_t inferred = cpus / affinity_cpus +
                                    (cpus % affinity_cpus != 0 ? 1U : 0U);
        const std::size_t count = process_count != 0 ? process_count
                                                     : std::max(std::size_t{1}, inferred);
        answer.process_count = std::max(answer.process_count, count);
        answer.available_bytes = index == 0 ? domain.available_bytes
                                            : std::min(answer.available_bytes, domain.available_bytes);
        answer.share_bytes = std::min(answer.share_bytes, domain.available_bytes / 2 / count);
    }
    if (total_budget_bytes != 0) {
        answer.share_bytes = std::min(answer.share_bytes,
                                     total_budget_bytes / answer.process_count);
    }
    return answer;
}

namespace memory_detail {
MemoryBudget read_procfs_budget(const char* proc_root, std::size_t affinity_cpus,
                               std::size_t system_cpus, std::size_t total_budget_bytes,
                               std::size_t process_count) noexcept {
    const auto reading = memory::detail::read_procfs_snapshot(proc_root, system_cpus);
    return resolve_memory_budget(reading.domains, affinity_cpus, process_count,
                                 total_budget_bytes, reading.complete);
}
}  // namespace memory_detail

ChunkMemoryAllowance resolve_chunk_memory_allowance(
    const memory::Snapshot& snapshot, std::size_t affinity_cpus,
    std::size_t own_retained) noexcept {
    ChunkMemoryAllowance answer;
    if (snapshot.domains.empty() && !snapshot.growth_blocked) {
        return answer;
    }
    // Every readable domain applies; an incomplete reading caps what it could
    // not read at the bounded fallback, and a blocked growth marker (one more
    // domain of zero headroom) or unread usage under a finite limit affords
    // zero growth.
    answer.known = true;
    answer.bytes = snapshot.complete ? std::numeric_limits<std::size_t>::max()
                                     : kUnknownMemoryShareBytes;
    const auto apply = [&](MemoryDomain domain) {
        if (!domain.usage_known) {
            domain.available_bytes = 0;
        }
        domain.available_bytes =
            saturating_sum(domain.available_bytes, own_retained);
        answer.bytes = std::min(
            answer.bytes,
            resolve_memory_budget(std::span<const MemoryDomain>(&domain, 1),
                                  affinity_cpus).share_bytes);
    };
    if (snapshot.growth_blocked) {
        apply(MemoryDomain{});
    }
    for (const MemoryDomain& domain : snapshot.domains) {
        apply(domain);
    }
    return answer;
}

ChunkMemoryAllowance chunk_memory_allowance(std::size_t own_retained) noexcept {
#if defined(__linux__)
    const auto affinity = static_cast<std::size_t>(std::max(1, cpu_budget().logical_cpus));
    return resolve_chunk_memory_allowance(memory::snapshot(), affinity, own_retained);
#else
    (void)own_retained;
    return {};
#endif
}

namespace {
std::atomic<std::size_t> test_host_headroom{kHostHeadroomFromSnapshot};
}  // namespace

HostHeadroom resolve_host_headroom(const memory::Snapshot& snapshot) noexcept {
    const MemoryDomain* smallest = nullptr;
    for (const MemoryDomain& domain : snapshot.domains)
        if (!smallest || domain.available_bytes < smallest->available_bytes) smallest = &domain;
    if (!smallest) return {};
    // The device allowance's rule (RepairGrowthPlan::device_allowance), on the host.
    const std::size_t free = smallest->available_bytes;
    const std::size_t total = smallest->limit_known ? smallest->limit_bytes : free;
    const std::size_t margin = std::max(kHostPreflightReserveBytes, total / 20);
    return {std::max(free / 2, free > margin ? free - margin : 0), true};
}

HostPreflight host_preflight(std::size_t growth_bytes, const memory::Snapshot& snapshot) noexcept {
    const HostHeadroom allowance = resolve_host_headroom(snapshot);
    if (!allowance.known || growth_bytes <= allowance.bytes) return {};
    return {false, allowance.bytes};
}

HostPreflight host_preflight(std::size_t growth_bytes) noexcept {
    const std::size_t fixed = test_host_headroom.load(std::memory_order_relaxed);
    if (fixed != kHostHeadroomFromSnapshot)
        return {growth_bytes <= fixed, fixed};
    if (growth_bytes <= kHostPreflightFloorBytes) return {};
    return host_preflight(growth_bytes, memory::snapshot());
}

void set_host_headroom_for_testing(std::size_t bytes) noexcept {
    test_host_headroom.store(bytes, std::memory_order_relaxed);
}

std::size_t host_headroom_for_testing() noexcept {
    return test_host_headroom.load(std::memory_order_relaxed);
}

namespace {
std::atomic<std::size_t> test_memory_share{kMemoryShareFromSnapshot};
}  // namespace

void set_memory_share_for_testing(std::size_t bytes) noexcept {
    test_memory_share.store(bytes, std::memory_order_relaxed);
}

MemoryBudget memory_budget(std::size_t total_budget_bytes, std::size_t process_count) noexcept {
    if (const std::size_t fixed = test_memory_share.load(std::memory_order_relaxed);
        fixed != kMemoryShareFromSnapshot) {
        return {fixed, 1, fixed, true, "testing_memory_share"};
    }
#if defined(__linux__)
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    const auto system_cpus = online > 0 ? static_cast<std::size_t>(online) : std::size_t{1};
    const auto affinity = static_cast<std::size_t>(std::max(1, cpu_budget().logical_cpus));
    return memory_detail::read_procfs_budget("/proc", affinity, system_cpus,
                                            total_budget_bytes, process_count);
#elif defined(__APPLE__) || defined(_WIN32)
    // One host domain: the affinity is the CPU budget's logical count, which
    // equals the domain's unless the process may use fewer CPUs or the OpenMP
    // runtime sees fewer processors than the system. A failed reading is empty and
    // incomplete, and resolves exactly as the unknown platform below.
    const auto reading = memory::snapshot();
    const auto affinity = static_cast<std::size_t>(std::max(1, cpu_budget().logical_cpus));
    return resolve_memory_budget(reading.domains, affinity, process_count,
                                 total_budget_bytes, reading.complete);
#else
    return resolve_memory_budget({}, 1, process_count, total_budget_bytes, false);
#endif
}

}  // namespace ldpc::runtime
