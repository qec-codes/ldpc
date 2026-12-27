// cpu_topology_windows.hpp
//
// Reads the CPU, cache and memory facts of Windows from the Win32 calls, which
// Linux answers from sched_getaffinity, /sys and /proc. cpu_topology.cpp and
// memory/probe.cpp include it, under _WIN32 alone, so that no other unit sees
// <windows.h>.
//
// - Zero means that the system did not report a figure. It never means none.
// - The topology is read once per process; the affinity of the process is read
//   at every call, because another process may change it.
// - Windows sorts more than 64 CPUs into groups, and an affinity mask names the
//   CPUs of one group. On such a host the set is every active CPU.
// - Fast and efficient cores can differ in their L2. The figure is that of a
//   fast core, where the scheduler places a team first.

#ifndef LDPC_RUNTIME_CPU_TOPOLOGY_WINDOWS_HPP
#define LDPC_RUNTIME_CPU_TOPOLOGY_WINDOWS_HPP

#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ldpc::runtime::windows {

struct CpuTopology {
    int active_cpus = 0;
    int groups = 0;
    std::vector<KAFFINITY> cores;       // the CPUs of each physical core, inside its group
    std::vector<KAFFINITY> l3_domains;  // the CPUs under each L3, inside its group
    std::size_t l2_bytes = 0;           // one fast core's share of its L2
    std::size_t l3_bytes = 0;           // the largest L3
};

inline CpuTopology read_topology() noexcept {
    CpuTopology topology;
    topology.active_cpus = static_cast<int>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
    topology.groups = static_cast<int>(GetActiveProcessorGroupCount());
    try {
        DWORD bytes = 0;
        (void)GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
        std::vector<std::uint64_t> buffer(bytes / sizeof(std::uint64_t) + 1U);  // aligned for the records
        const auto* first = reinterpret_cast<const unsigned char*>(buffer.data());
        if (!GetLogicalProcessorInformationEx(
                RelationAll, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &bytes))
            return topology;
        const auto visit = [&](const auto& body) {
            for (DWORD at = 0; at < bytes;) {
                const auto& record = *reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(first + at);
                body(record);
                at += record.Size;
            }
        };
        int fastest = -1;
        GROUP_AFFINITY fast{};
        visit([&](const auto& record) {
            if (record.Relationship != RelationProcessorCore) return;
            topology.cores.push_back(record.Processor.GroupMask[0].Mask);
            if (record.Processor.EfficiencyClass > fastest) {
                fastest = record.Processor.EfficiencyClass;
                fast = record.Processor.GroupMask[0];
            }
        });
        visit([&](const auto& record) {
            if (record.Relationship != RelationCache || record.Cache.Type == CacheInstruction) return;
            const GROUP_AFFINITY& under = record.Cache.GroupMask;
            if (record.Cache.Level == 3) {
                topology.l3_domains.push_back(under.Mask);
                topology.l3_bytes = std::max<std::size_t>(topology.l3_bytes, record.Cache.CacheSize);
            } else if (record.Cache.Level == 2 && under.Group == fast.Group && (under.Mask & fast.Mask) != 0) {
                const int sharers = std::popcount(under.Mask) / std::max(std::popcount(fast.Mask), 1);
                topology.l2_bytes = record.Cache.CacheSize / static_cast<std::size_t>(std::max(sharers, 1));
            }
        });
    } catch (...) {
        topology.cores.clear();
        topology.l3_domains.clear();
    }
    return topology;
}

inline const CpuTopology& cpu_topology() noexcept {
    static const CpuTopology topology = read_topology();
    return topology;
}

// The CPUs this process may use: its affinity mask, or every CPU (all bits)
// where the host has several groups or the call fails.
inline KAFFINITY process_affinity() noexcept {
    DWORD_PTR own = 0, system = 0;
    if (cpu_topology().groups != 1 || !GetProcessAffinityMask(GetCurrentProcess(), &own, &system) || own == 0)
        return ~KAFFINITY{0};
    return own;
}

// How many of `sets` hold a CPU of `affinity`, and the most such CPUs in one.
struct Occupancy {
    int sets = 0;
    int largest = 0;
};
inline Occupancy occupancy(const std::vector<KAFFINITY>& sets, KAFFINITY affinity) noexcept {
    Occupancy out;
    for (const KAFFINITY set : sets) {
        const int held = std::popcount(set & affinity);
        out.sets += held > 0;
        out.largest = std::max(out.largest, held);
    }
    return out;
}

}  // namespace ldpc::runtime::windows

#endif  // _WIN32
#endif  // LDPC_RUNTIME_CPU_TOPOLOGY_WINDOWS_HPP
