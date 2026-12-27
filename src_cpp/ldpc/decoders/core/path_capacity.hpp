// path_capacity.hpp
//
// PathCapacity: how many paths one shot runs, and how many of them the machine can run at once. Sector passing, the
// ensembles, the windows and the streams report it, on the CPU and on CUDA. Facts only: no owner lowers its path count
// because of it.
//
// An owner states the record twice:
//
// - At configuration, for a batch of one shot. `available` is what one shot could use: the physical cores of the
//   process's affinity, or the tasks the device holds in its batch-one form. `rounds` above 1 means that the paths of a
//   shot run in turns, and the binding warns once.
// - For each call, `available` counts the units that ran one shot's paths at once. A route that runs them in turn by
//   design (a batch tile, a call on one thread) reads `rounds` equal to its paths. This record never warns.
//
// A new owner fills make_path_capacity() from its own rule and publishes it through
// src_python/readback/path_capacity_readback.hpp. Host-only, header-only and free of any backend.

#ifndef LDPC_DECODERS_CORE_PATH_CAPACITY_HPP
#define LDPC_DECODERS_CORE_PATH_CAPACITY_HPP

namespace ldpc {

enum class PathCapacityUnit : unsigned char { Threads, DeviceTasks };

struct PathCapacity {
    int paths = 0;      // the paths (sector) or members (ensemble) one shot runs: the configured count
    int requested = 0;  // the path work units one shot asks for at once
    int available = 0;  // the units that can run (configuration) or ran (a call) at once for one shot
    int rounds = 0;     // ceil(requested / available): 1 while every path runs at once; 0 where available is 0
    PathCapacityUnit unit = PathCapacityUnit::Threads;
    int task_threads = 0;  // device tasks: the threads a task `available` counts runs (512, 128, the owner's width);
                           // 0 where the unit is threads
};

constexpr PathCapacity make_path_capacity(int paths, int requested, int available,
                                          PathCapacityUnit unit = PathCapacityUnit::Threads,
                                          int task_threads = 0) noexcept {
    const int rounds = available > 0 ? requested / available + (requested % available != 0) : 0;
    return PathCapacity{paths, requested, available, rounds, unit, task_threads};
}

// The unit's published spelling.
constexpr const char* path_capacity_unit_name(PathCapacityUnit unit) noexcept {
    return unit == PathCapacityUnit::Threads ? "threads" : "device tasks";
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_PATH_CAPACITY_HPP
