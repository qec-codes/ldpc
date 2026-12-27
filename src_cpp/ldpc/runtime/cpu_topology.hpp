// cpu_topology.hpp
//
// What the library knows about the CPUs of the host: how many workers a call
// may use, on which cores they run, and how much cache each can count on. Every
// C++ thread pool and the Python presets ask here, so that they agree.
//
// - cpu_budget() answers how many. A CallBudgetScope keeps the answer fixed for
//   the length of a call.
// - openmp_team(), LeaderPlaceGuard and TeamCorePlacement keep the threads of
//   an OpenMP team on cores of their own. Every OpenMP region of the library
//   takes its width from openmp_team().
// - team_cpus() and bound_team_cpus() place the threads that the library starts
//   itself.
// - worker_cache_bytes() and its neighbours answer how much cache.
//
// Nothing here writes an OMP_* variable, and a thread's affinity is changed
// only for the life of a guard or for the moment of a
// move, then restored. A figure that the host does not
// report is zero, which means unknown.
//
// macOS facts come from cpu_topology_darwin.hpp and Windows facts from
// cpu_topology_windows.hpp. A new fact about the host belongs here; a test
// hands the readers in detail:: a made-up /sys tree.

#ifndef LDPC_RUNTIME_CPU_TOPOLOGY_HPP
#define LDPC_RUNTIME_CPU_TOPOLOGY_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ldpc::runtime {

struct CpuBudget {
    int logical_cpus = 1;
    // Zero means the operating system did not provide a complete answer.
    int physical_cores = 0;
    // The production worker recommendation: the
    // logical CPU count, bounded by a cgroup v2 CPU quota
    // where one is stated; callers that require one stream per physical core
    // use physical_cores explicitly.
    int recommended_workers = 1;
    std::uint64_t affinity_fingerprint = 0;
    std::uint64_t process_id = 0;
};

// Seed the native resolver with Python's pre-extension affinity capture.
// Loading the extension may bind the leader thread to one OpenMP place, so
// native code cannot obtain this mask itself afterwards. Configuration
// restores the captured leader mask once when possible; every later affinity
// query is authoritative, even if a caller intentionally chooses the exact
// former OpenMP-place mask. If restoration is refused, the smaller live mask
// is retained conservatively. Fork, taskset/cgroup narrowing, and later
// sched_setaffinity calls therefore always use the live kernel answer.
// Invalid CPU IDs are ignored; an empty/invalid seed simply disables the
// restoration. This is a private language-binding seam.
void configure_python_startup_affinity(const int* cpus,
                                       std::size_t count,
                                       bool openmp_binding_requested) noexcept;

// The OpenMP leader's place while a team runs. The startup restore above
// leaves the leader (the thread-group leader, Python's main thread) on the
// whole process mask, and libgomp never rebinds it when it forms a later team.
// Under OpenMP binding with a mask no wider than the team, the leader can
// settle on a core that a bound worker also holds; both spin and every call
// costs two scheduler slices.
//
// Constructed on the leader immediately before a team of `workers` > 1 opens,
// outside any parallel region, the guard acts only when all of these hold:
// the binding is close, true (which libgomp binds as close) or spread; there
// is more than one place and no more workers than places; OMP_WAIT_POLICY is
// not passive (sleeping waiters share a core at no cost); and the leader is
// running on a place one of the team's workers is bound to, as libgomp
// partitions the places for that binding. It then binds the leader to its own
// place for the guard's scope and restores its mask afterwards; otherwise it
// costs one sched_getcpu (none when unbound) and no syscall. While it
// holds, cpu_budget() reads the restored mask. A one-worker
// call and a non-leader thread construct nothing.
// `spread` names a team opened with a `proc_bind(spread)` clause, whose
// workers take every (places / workers)-th place.
//
// Sites: the shared team helpers of decoders/core/batch_types.hpp (every BP
// batch, native or per shot, and the LSD, OSD, repair-pipeline and window
// batches built on them), every team the serial ensemble and its two
// repair pipelines open, batch-one member teams included, the LSD
// cluster-parallel solve's team, the sector decoder's path team and
// shot-tile team, and the one team of two sector halves (sector_halves.hpp).
class LeaderPlaceGuard {
public:
    explicit LeaderPlaceGuard(int workers, bool spread = false) noexcept;
    ~LeaderPlaceGuard();
    LeaderPlaceGuard(const LeaderPlaceGuard&) = delete;
    LeaderPlaceGuard& operator=(const LeaderPlaceGuard&) = delete;

private:
    bool pinned_ = false;
};

// The OpenMP team in a forked child. GNU libgomp keeps its thread pool in the
// process that opened it: a child forked after its parent opened a team of two
// or more threads inherits the pool's bookkeeping and none of its threads, and
// its next team of two or more waits for ever. Every OpenMP region of the
// library names its width through openmp_team(): the first team of two or more
// records that a pool exists (and registers a fork handler, once), and in a
// child forked after that record every team resolves to one worker, which
// every route publishes byte for byte as its one-worker answer. A child of a
// process that opened no OpenMP team through ldpc keeps its full width (a team
// another library or the caller opened is not seen). The persistent team
// (decoders/core/detail/persistent_team.hpp) is not an OpenMP team and keeps
// its own fork handling. The cost is two relaxed loads a region.
//
// The team on isolated cores. Linux never balances the CPUs it isolates from
// its scheduler (`isolcpus`, listed in /sys/devices/system/cpu/isolated): a
// thread there stays on the CPU it last ran on, and a thread started from a
// balanced CPU never reaches one, so an unbound team fills only the balanced
// CPUs of its affinity. On a host that isolates a CPU, in a process with no
// OpenMP binding (openmp_team_settles, set by the first team and never
// cleared), openmp_team() therefore settles the team it is about to open
// (settle_openmp_team): outside any parallel region, where the calling
// thread's affinity holds an isolated CPU, it opens one region of the same
// width in which worker t >= 1 takes the t-th CPU of the calling thread's
// table: team_cpus(), a CPU a physical core with the caller's own core first,
// then the affinity's other CPUs, wrapping where the team is wider. A worker
// whose CPU is isolated moves there by setting its mask to that CPU and
// restoring its own mask at once; a worker whose CPU is balanced only leaves
// an isolated one (its mask without the isolated CPUs, then restored), and
// the scheduler places it. No mask is widened or left changed, a CPU outside a
// worker's own mask is not taken, a refused move leaves the worker where it
// was, and the caller is never moved. libgomp keeps a pool thread in its team
// slot and ends the pool's extra threads when a narrower team runs, so the
// region runs again when a team is wider than the calling thread's last one,
// when the affinity changes or the caller reaches another isolated core, and
// every 100 ms (another user of the pool may have run a narrower team); a
// worker already in place pays one sched_getcpu() there. Between those, and
// with no isolated CPU in the affinity, a region costs one call that compares
// the affinity's fingerprint (the call's reading; outside a CallBudgetScope
// the thread's latest one, reused for a millisecond). Under an OpenMP binding,
// in a forked child's one-worker teams and on a host that isolates no CPU
// nothing settles: the flag stays false and a region pays its load alone.
// Processes that share isolated CPUs settle on the same ones, as a close
// binding of the same places does: give each its own mask.
inline std::atomic<bool> openmp_pool_opened{false};
inline std::atomic<bool> openmp_child_serial{false};
inline std::atomic<bool> openmp_team_settles{false};
void note_openmp_pool() noexcept;
void settle_openmp_team(int workers) noexcept;
inline int openmp_team(int workers) noexcept {
    if (workers < 2) return workers;
    if (openmp_child_serial.load(std::memory_order_relaxed)) return 1;
    if (!openmp_pool_opened.load(std::memory_order_relaxed)) note_openmp_pool();
    if (openmp_team_settles.load(std::memory_order_relaxed)) settle_openmp_team(workers);
    return workers;
}
// A thread the library starts itself (the persistent team's workers) calls
// this once as it starts, with the CPU its owner's table gives it: on a host
// that isolates a CPU, in a process with no OpenMP binding, it moves as a
// settled team's worker does. Elsewhere, and for a negative CPU, it does
// nothing.
void settle_started_thread(int cpu) noexcept;

// The cores of a narrowed team. A team opened with fewer threads than its
// request (a physical-core or work cap) cannot leave its placement to OpenMP
// binding alone: under OMP_PLACES=threads, whose places list each core's SMT
// siblings side by side, a close-bound team of half the places fills half the
// cores. Constructed on the leader immediately before such a team opens, a
// TeamCorePlacement is active only when `workers` is below `requested`, OpenMP
// binding is on (omp_get_proc_bind() is not false) and the OpenMP places hold
// at least `workers` places and `workers` physical cores. The placement is
// decided from the place list alone (read once per process, with each CPU's
// core from sysfs), never from a per-call affinity read: a process whose
// affinity narrows after the runtime started is one OpenMP's own binding
// cannot honour either, and a refused pin leaves the thread on its place.
// Active, it gives each team thread a target core: the core of the place
// libgomp binds it to for this binding (`spread` names a team opened with a
// `proc_bind(spread)` clause, close otherwise; the places counted from the
// leader's, as LeaderPlaceGuard counts them), and to a thread whose place
// spans cores or repeats an earlier thread's core, the lowest core no thread
// has. The leader (team thread 0) is bound to its target's lowest CPU
// only while sched_getcpu() puts it on another thread's target (its mask
// published for cpu_budget(), as LeaderPlaceGuard publishes it); each other
// team thread `t` constructs a Pin inside the region, which binds it only when
// its place is not on its target core. Both restore the mask on exit (a
// calling thread that is not the process's leader is bound directly). Where
// the binding already puts every thread on its own core and the leader is on
// its own, nothing makes a syscall. Inactive, both are no-ops and the
// placement is OpenMP's, or the OS's when unbound. A caller replaces its
// LeaderPlaceGuard with this object while it is active (a one-worker guard
// constructs nothing).
class TeamCorePlacement {
public:
    TeamCorePlacement(int workers, int requested, bool spread = false) noexcept;
    // Whether a team of `workers` takes a core of its own a thread with no
    // syscall by opening with a `proc_bind(spread)` clause, where a close one
    // would pair SMT siblings: outside any parallel region, the binding is
    // close, true or spread, the places hold at least `2 x workers` places and
    // `workers` physical cores, and they list SMT siblings as places of their
    // own (more places than cores, as OMP_PLACES=threads does). There a spread
    // team's threads lie at least two places apart, on distinct cores. False
    // unbound, under a primary binding and under a place list of whole cores,
    // where the bind-var already separates the team. Read from the place list
    // alone, as the placement is. The batch-one teams (the member teams, their
    // scoring team and the LSD tail) ask it, so every team of a call that fits
    // on distinct cores opens on the same places; so do the batch teams (the
    // batch_types.hpp helpers, the ensemble's shot, stream, staging and
    // repair-stage teams).
    static bool spreads(int workers) noexcept;
    ~TeamCorePlacement();
    TeamCorePlacement(const TeamCorePlacement&) = delete;
    TeamCorePlacement& operator=(const TeamCorePlacement&) = delete;
    bool active() const noexcept { return active_; }

    class Pin {
    public:
        Pin(const TeamCorePlacement& team, int thread) noexcept;
        ~Pin();
        Pin(const Pin&) = delete;
        Pin& operator=(const Pin&) = delete;

    private:
        bool pinned_ = false;
        // The thread's own mask, restored on exit (a cpu_set_t on Linux).
        alignas(8) unsigned char saved_[128] = {};
    };

private:
    bool active_ = false;
    bool leader_pinned_ = false;
    bool self_pinned_ = false;
    alignas(8) unsigned char saved_[128] = {};
    // The calling thread's per-team-thread target cores (indices into the
    // process's place-core table), read-only while the team runs.
    const short* target_ = nullptr;
};

// One affinity read a call. A decode call asks the budget several times (its
// team width, the width's verification key, the split rule, the tail budget),
// and each live read is two system calls (getpid, sched_getaffinity). While a
// CallBudgetScope is alive on a thread, the first cpu_budget() on that thread
// takes the thread's reading of the kernel and every later one on the same
// thread answers from it; the outermost scope's end drops it. A call reuses
// the thread's latest reading for one millisecond (a fork or the library's
// leader pin reads again at once), so a loop of short calls reads the kernel
// once a millisecond; a cpu_budget() outside every scope reads live and
// refreshes that reading. Scopes nest, a scope serves only its own thread, and
// a call that never asks pays nothing. The binding opens one in every CPU
// OwnerCall and lock_all.
class CallBudgetScope {
public:
    CallBudgetScope() noexcept;
    // The test seam of a controlled budget (a CPU quota the host cannot impose): the calls inside answer from
    // `known` unless an enclosing scope already read, and an enclosing scope that had not read reads live once this
    // one closes. The library opens only the live scope.
    explicit CallBudgetScope(const CpuBudget& known) noexcept;
    ~CallBudgetScope();
    CallBudgetScope(const CallBudgetScope&) = delete;
    CallBudgetScope& operator=(const CallBudgetScope&) = delete;

private:
    bool seeded_ = false;  // this scope set the reading the calls inside it answer from
};

// The CPUs that this process may use now.
//
// - Linux: the affinity of the process's leading thread decides, whichever
//   thread asks, and OpenMP places can only narrow it. The count of physical
//   cores is kept for each process and affinity, so neither a fork nor a
//   changed affinity, once read, inherits an old one.
// - The affinity is read live, with two exceptions. A CallBudgetScope may reuse
//   a reading for a millisecond, so a change from outside can reach a call that
//   much late; and while a LeaderPlaceGuard holds the leader, its saved mask is
//   read.
// - A native process under an OpenMP binding finds its leader pinned to the
//   first place by libgomp. While the leader's mask is exactly that place, the
//   budget is the union of the places, narrowed by the process's cgroup v2
//   cpuset. Any other mask is the caller's and is used as it is. A Python
//   process hands in the mask it had before libgomp loaded
//   (configure_python_startup_affinity).
// - A cgroup v2 CPU quota (`cpu.max` of the process's cgroup and its ancestors)
//   bounds recommended_workers alone. It is read once for each process and
//   affinity, so a changed quota is seen after the next change of affinity or
//   in a new process.
// - macOS has no affinity: the counts come from sysctl, and the fingerprint is
//   made from the counts.
// - Windows: the affinity mask of the process, read live, on a host with one
//   processor group, and every active CPU on a host with several.
// - Elsewhere the counts are those of hardware_concurrency() and OpenMP, and
//   physical_cores is zero.
CpuBudget cpu_budget() noexcept;
int hardware_worker_budget() noexcept;
int physical_core_budget() noexcept;
// The bytes of one last-level cache instance as the host reports it, read once
// per process: sysconf(_SC_LEVEL3_CACHE_SIZE) where it exists, the Darwin
// reading on macOS (zero on Apple Silicon, which publishes no L3), the system's
// cache records on Windows, sysfs where the C library reports nothing (below),
// and zero where the host reports nothing.
std::size_t reported_l3_cache_bytes() noexcept;
// One core's share of the L2 it sits under, read once per process:
// sysconf(_SC_LEVEL2_CACHE_SIZE) where it answers, the Darwin share on macOS,
// that of a fastest core on Windows, and zero where the host reports nothing. Where the C library reports no
// size (AArch64 Linux, musl) both readings come from sysfs instead
// (detail::sysfs_cache_bytes for the lowest CPU of the process's affinity).
std::size_t reported_l2_cache_bytes() noexcept;

// The most workers of a team of `workers` that one last-level cache can hold:
// min(workers, the largest number of the process's CPUs that share one L3
// domain), whatever the placement. A CPU's domain is the CPU list of its sysfs
// `cache/index3/shared_cpu_list`, read once per process and CPU set (keyed
// like the physical-core count). Where that reading is absent, is not the
// level-3 cache (`cache/index3/level`) or is not a well-formed list holding
// its own CPU (any CPU of the set) the answer is `workers`: the whole team
// is charged against one reported L3, as on macOS. Windows reads its cache
// records in place of sysfs.
std::size_t workers_per_l3_domain(std::size_t workers) noexcept;

// The L2 of one worker's core, in bytes: reported_l2_cache_bytes, for at most a core's part of the L3, since a hybrid
// processor can report its largest core's L2 for every core. The cores of an L3 domain are counted once, on the first
// caller's. Zero where the host reports none.
std::size_t worker_l2_bytes() noexcept;

// The part of an L3 domain one worker has, in bytes, in a team of `workers` on distinct cores: reported_l3_cache_bytes over
// the workers on the domain. An unbound team spreads over the domains of the process's CPUs in proportion to their CPUs, and
// a team bound close (or true) fills one domain first. One worker shares its domain with the processes of its set
// (set_worker_processes), at most one a core. Zero, no bound, where the host reports no L3 and for one worker of a process
// on its own: the memory is then its own, and state that streams from it costs little. The workers of a team share the
// memory, so each keeps its bound even with a domain to itself.
std::size_t worker_l3_bytes(std::size_t workers) noexcept;

// The cache one worker can count on, in bytes: that part of the L3 and twice its core's L2 (worker_l2_bytes), which answers
// several times faster. Zero, no bound, where worker_l3_bytes is.
std::size_t worker_cache_bytes(std::size_t workers) noexcept;

// Whether a batch that decodes one shot in each vector lane runs its widest vectors. Every iteration sweeps the worker's
// whole block of lanes, `block_bytes`. While the blocks of the workers on one L3 fit in it together, wide vectors decode the
// most shots. Past that each iteration streams the block from the memory the workers share, and half the lanes take less
// than half as long. `l3_bytes` is a worker's part (worker_l3_bytes), zero no bound. The rows are the same at either width.
constexpr bool wide_lanes_fit(std::size_t block_bytes, std::size_t l3_bytes) noexcept {
    return l3_bytes == 0 || block_bytes <= l3_bytes;
}

// How many processes decode beside each other, this one included: the workers of a multiprocessing parent, such as
// Sinter's. One, a process on its own, until it is set.
void set_worker_processes(std::size_t processes) noexcept;

// The team's CPUs: one CPU per physical core of the process's affinity, the calling thread's L3 domain first (its
// own core first of all), then the other domains in ascending order; `domain_cores` is how many lead it, the
// calling thread's domain's cores; `core_of[cpu]` and `domain_of[cpu]` are the physical core and the L3 domain (each
// named by its lowest CPU) of every CPU of the affinity, -1 elsewhere. Empty where the topology is unknown. A team
// owner shares the calling thread's reading for its current affinity. Unbound no member pins
// (detail::PersistentTeam), and under a close binding the team pins member m to bound_team_cpus()[m] instead, keeping
// entry 0's core for the caller (its caller-collision rule).
struct TeamCpus {
    std::vector<int> cpus;
    int domain_cores = 0;
    std::vector<int> core_of;
    std::vector<int> domain_of;
};
TeamCpus team_cpus() noexcept;
// The team's CPUs under an OpenMP binding: where the binding is close (or true, which binds as close) and the calling
// thread is outside any parallel region, the lowest available CPU of each place of its partition intersecting
// the live affinity. A close-bound team starts at the caller's own place (omp_get_place_num(), the partition's
// first where the caller has none), then takes successive places of the partition, wrapping. A place on a core
// already listed follows every place on a new core, so the first `w` entries never pair SMT siblings while the
// partition holds `w` cores. Empty unbound, under spread or a primary binding, inside a parallel region, off Linux,
// and where a place or a CPU's core cannot be read. Built from the place list (read once per process) and kept per
// thread for the last caller place and affinity it answered. The reference holds until the
// thread's next call.
const std::vector<int>& bound_team_cpus() noexcept;

namespace detail {
// The CPUs of `<cpu_root>/isolated`, an `a[-b](,a[-b])*` list, in ascending
// order. Empty where the file is absent, blank (a host that isolates nothing
// writes one newline) or malformed. Exposed so a test can hand it a
// fabricated tree.
std::vector<int> isolated_cpus(const char* cpu_root) noexcept;
// The CPUs of `<cpu_root>/<leaf>`, a list of the same form.
std::vector<int> listed_cpus(const char* cpu_root, const char* leaf) noexcept;
// Read-back for tests: the settling regions opened and the threads moved in
// this process (by this copy of the library).
std::uint64_t settled_teams() noexcept;
std::uint64_t settled_threads() noexcept;
// The CPUs a cgroup v2 quota grants: walking from `<cgroup_root><cgroup_path>`
// up to `cgroup_root`, the smallest ceil(quota / period) among the levels
// whose `cpu.max` states one, at least 1. Zero when no level states one
// (`max`, or no file) and when any file is malformed. Exposed so a test can
// hand it a fabricated tree.
int cgroup_cpu_quota(const char* cgroup_root,
                     const char* cgroup_path) noexcept;
// The bytes of `cpu`'s cache at `level` under `<cpu_root>/cpu<cpu>/cache/
// index*/` (type `Unified` or `Data`, size `<n>K` or `<n>M`); with `per_core`,
// divided by its cores: the CPUs of its `shared_cpu_list` over the CPUs of
// `cpu`'s `topology/thread_siblings_list`. Zero where any of it is absent or
// malformed. Exposed so a test can hand it a fabricated tree.
std::size_t sysfs_cache_bytes(const char* cpu_root, int cpu, int level,
                              bool per_core) noexcept;
// The largest number of the `count` CPU ids that share one L3 domain, each
// domain named by the lowest id of `<cpu_root>/cpu<N>/cache/index3/
// shared_cpu_list`; zero when any `index3/level` is not 3 or any list is
// unreadable, is not a well-formed `a[-b](,a[-b])*` list or does not hold its
// own CPU. Exposed so a test can hand it a fabricated tree.
int l3_domain_occupancy(const char* cpu_root, const int* cpus,
                        std::size_t count) noexcept;
// `threads` spread over a CPU set's L3 domains in proportion to their CPUs: the threads on the largest domain, which
// holds `occupancy` of the set's `cpus`, rounded up. All of them where the domains are unknown (zero).
constexpr std::size_t threads_per_l3_domain(std::size_t threads, std::size_t occupancy, std::size_t cpus) noexcept {
    return occupancy == 0 || cpus == 0 ? threads : (threads * occupancy + cpus - 1U) / cpus;
}
// workers_per_l3_domain() read under `cpu_root` in place of sysfs, uncached
// for any root but sysfs: the seam a test pins the composition through on a
// fabricated tree, whatever the host's own topology.
std::size_t workers_per_l3_domain(std::size_t workers,
                                  const char* cpu_root) noexcept;
}  // namespace detail

}  // namespace ldpc::runtime

#endif  // LDPC_RUNTIME_CPU_TOPOLOGY_HPP
