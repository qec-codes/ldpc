// cpu_topology_darwin.hpp
//
// Reads the CPU and cache facts of macOS from sysctl, which Linux answers from
// sched_getaffinity and /sys. This is the one place that names a Darwin key or
// decides what a missing key means. cpu_topology.cpp, memory/probe.cpp and, on
// AArch64, the path team of the sector decoder include it, under __APPLE__
// alone.
//
// - Zero means that the kernel did not report a figure. It never means none.
// - Apple silicon has two performance levels, 0 for the fast cores and 1 for
//   the efficient ones, each with its own L2, which a cluster of cores shares.
//   It reports no L3 and has no SMT, and its cache line holds 128 bytes. An
//   Intel Mac reports the classic per-core L2 and the L3 instead.
// - macOS cannot bind a thread to a core, and libomp ignores OMP_PLACES and
//   OMP_PROC_BIND there. The CPU set is every active CPU, and a caller controls
//   the thread count alone.
// - No function allocates or throws. The topology is read once per process. The
//   page statistics of the memory budget are a Mach call and live in
//   memory/probe.cpp.

#ifndef LDPC_RUNTIME_CPU_TOPOLOGY_DARWIN_HPP
#define LDPC_RUNTIME_CPU_TOPOLOGY_DARWIN_HPP

#if defined(__APPLE__)

#include <cstddef>
#include <cstdint>
#include <mach/mach_time.h>
#include <sys/sysctl.h>
#include <sys/types.h>

namespace ldpc::runtime::darwin {

// One integer sysctl, whatever width the kernel stores it at (the CPU counts
// are 32-bit, the cache sizes 64-bit). False when the key is absent on this
// macOS / hardware, which the callers treat as "unknown".
inline bool read_integer(const char* name, std::uint64_t& value) noexcept {
    std::uint64_t wide = 0;
    std::size_t length = sizeof(wide);
    if (::sysctlbyname(name, &wide, &length, nullptr, 0) != 0) {
        return false;
    }
    if (length == sizeof(std::uint32_t)) {
        std::uint32_t narrow = 0;
        // Re-read at the exact width: a partially written
        // buffer has a meaningless low half.
        length = sizeof(narrow);
        if (::sysctlbyname(name, &narrow, &length, nullptr, 0) != 0) {
            return false;
        }
        value = narrow;
        return true;
    }
    if (length != sizeof(wide)) {
        return false;
    }
    value = wide;
    return true;
}

inline int read_count(const char* name) noexcept {
    std::uint64_t value = 0;
    if (!read_integer(name, value) || value == 0 ||
        value > static_cast<std::uint64_t>(1) << 30) {
        return 0;
    }
    return static_cast<int>(value);
}

inline std::size_t read_bytes(const char* name) noexcept {
    std::uint64_t value = 0;
    if (!read_integer(name, value)) {
        return 0;
    }
    return static_cast<std::size_t>(value);
}

struct CpuTopology {
    // Every field is zero when the kernel did not report it.
    int active_cpus = 0;        // hw.activecpu, else hw.logicalcpu
    int physical_cores = 0;     // hw.physicalcpu
    int performance_cores = 0;  // hw.perflevel0.physicalcpu (0 on Intel)
    int efficiency_cores = 0;   // hw.perflevel1.physicalcpu (0 on Intel)
    // The performance level's cluster L2 and how many cores share it; on an
    // Intel Mac the classic per-core hw.l2cachesize with one sharer.
    std::size_t l2_bytes = 0;
    std::size_t cores_per_l2 = 0;
    // hw.l3cachesize where the kernel reports one (Intel); zero on Apple
    // Silicon, whose system-level cache is not published.
    std::size_t l3_bytes = 0;
};

inline CpuTopology read_topology() noexcept {
    CpuTopology topology;
    topology.active_cpus = read_count("hw.activecpu");
    if (topology.active_cpus == 0) {
        topology.active_cpus = read_count("hw.logicalcpu");
    }
    topology.physical_cores = read_count("hw.physicalcpu");
    if (read_count("hw.nperflevels") >= 1) {
        topology.performance_cores = read_count("hw.perflevel0.physicalcpu");
        topology.efficiency_cores = read_count("hw.perflevel1.physicalcpu");
        topology.l2_bytes = read_bytes("hw.perflevel0.l2cachesize");
        topology.cores_per_l2 =
            static_cast<std::size_t>(read_count("hw.perflevel0.cpusperl2"));
    }
    if (topology.l2_bytes == 0) {
        topology.l2_bytes = read_bytes("hw.l2cachesize");
        topology.cores_per_l2 = topology.l2_bytes != 0 ? 1 : 0;
    }
    topology.l3_bytes = read_bytes("hw.l3cachesize");
    return topology;
}

#if defined(__aarch64__)
// The first CPU number of the fastest performance level (hw.perflevel0) where the host has two levels or more, or 0
// (unknown). Apple silicon numbers that level's cores last: the M5 Max's device tree lists cpu 12-17, its six
// "Super" cores, as the one cluster of type P after two clusters of type M. Read once a process; the sector path
// team's core-class-aware claims read it (sector_decoder_entries.inc).
inline int fast_level_first_cpu() noexcept {
    static const int first = [] {
        const int all = read_count("hw.logicalcpu"), fast = read_count("hw.perflevel0.logicalcpu");
        return read_count("hw.nperflevels") >= 2 && fast > 0 && all > fast ? all - fast : 0;
    }();
    return first;
}

// The number of CPUs of that level, or 0 where the host has one level alone.
inline int fast_level_cpus() noexcept {
    static const int count = fast_level_first_cpu() > 0 ? read_count("hw.perflevel0.logicalcpu") : 0;
    return count;
}

// A span of mach_absolute_time in nanoseconds.
inline std::int64_t ticks_to_ns(std::int64_t ticks) noexcept {
    static const mach_timebase_info_data_t base = [] {
        mach_timebase_info_data_t read{};
        return ::mach_timebase_info(&read) == KERN_SUCCESS && read.denom != 0U ? read : mach_timebase_info_data_t{1U, 1U};
    }();
    return ticks * static_cast<std::int64_t>(base.numer) / static_cast<std::int64_t>(base.denom);
}
#endif

// Read once; the answers are immutable for the life of the process.
inline const CpuTopology& cpu_topology() noexcept {
    static const CpuTopology topology = read_topology();
    return topology;
}

// One core's share of the L2 it sits under: the Darwin reading of the
// per-core figure Linux gets from sysconf(_SC_LEVEL2_CACHE_SIZE). Zero when
// the kernel reported no L2, which the callers treat as "unknown".
//
// It is the share of the fast level (16 MiB / 4 cores = 4 MiB on an M4),
// because the scheduler places a team there first; the share of the efficient
// level would decline shapes that those cores hold. A worker that runs alone
// has more.
inline std::size_t per_core_l2_share_bytes() noexcept {
    const CpuTopology& topology = cpu_topology();
    if (topology.l2_bytes == 0) {
        return 0;
    }
    const std::size_t sharers =
        topology.cores_per_l2 == 0 ? std::size_t{1} : topology.cores_per_l2;
    return topology.l2_bytes / sharers;
}

// The last-level cache the kernel reports, or zero. Apple Silicon reports
// none; the callers already treat zero as "charge the workers against their
// private L2 shares instead".
inline std::size_t last_level_cache_bytes() noexcept {
    return cpu_topology().l3_bytes;
}

// The installed physical memory (hw.memsize), the limit of the memory probe's
// host domain. Zero when the kernel did not report it, which the probe treats
// as a failed reading.
inline std::size_t installed_memory_bytes() noexcept {
    return read_bytes("hw.memsize");
}

}  // namespace ldpc::runtime::darwin

#endif  // __APPLE__
#endif  // LDPC_RUNTIME_CPU_TOPOLOGY_DARWIN_HPP
