// cpu_topology.cpp
//
// Reads the CPUs of the host for cpu_topology.hpp, which states what each
// function promises: the affinity, the OpenMP places, the cgroup limits, and
// the cores, caches and isolated CPUs that /sys lists.
//
// - Everything that depends on the affinity is kept under the process id and
//   the fingerprint of the CPU set. Keep a new reading the same way, or a fork
//   inherits an old one.
// - Keep what a file said where a decode call may ask again. The cpuset of a
//   native process under an OpenMP binding is read live on purpose.
// - A missing or malformed file gives "unknown".

#include "cpu_topology.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <strings.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include "cpu_topology_darwin.hpp"

#include <pthread.h>
#include <unistd.h>
#elif defined(_WIN32)
#include "cpu_topology_windows.hpp"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc::runtime {
namespace {

#if defined(__linux__)
struct EffectiveCpuSet {
    cpu_set_t mask{};
    int count = 0;
    unsigned long long fingerprint = 1469598103934665603ULL;
    pid_t pid = 0;
    bool valid = false;
};

// Written once by the Python package immediately after the extension loads,
// before a decoder can escape to user code. The fixed-mask restore below is
// allocation-free; every query afterwards reads only the live kernel state.
std::atomic<long long> python_topology_configured_pid{0};

// The leader's own mask while a LeaderPlaceGuard binds it to its OpenMP
// place: every budget query reads this, whatever the one-place pin says. Only
// the leader writes it, before raising the flag; a reader on any thread copies
// it under a sequence lock of relaxed atomic words, so a copy that overlaps the
// next pin's write retries. Nothing here is read while
// the flag is down, which is every call outside a guard's scope.
constexpr std::size_t kMaskWords = sizeof(cpu_set_t) / sizeof(unsigned long);
static_assert(sizeof(cpu_set_t) % sizeof(unsigned long) == 0);
std::array<std::atomic<unsigned long>, kMaskWords> pinned_mask_words{};
std::atomic<unsigned> pinned_mask_sequence{0};
std::atomic<bool> leader_pinned{false};

#ifdef _OPENMP
void publish_pinned_mask(const cpu_set_t& mask) noexcept {
    std::array<unsigned long, kMaskWords> words{};
    std::memcpy(words.data(), &mask, sizeof(mask));
    const unsigned sequence =
        pinned_mask_sequence.load(std::memory_order_relaxed);
    pinned_mask_sequence.store(sequence + 1U, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    for (std::size_t word = 0; word < kMaskWords; ++word) {
        pinned_mask_words[word].store(words[word], std::memory_order_relaxed);
    }
    pinned_mask_sequence.store(sequence + 2U, std::memory_order_release);
}
#endif

void read_pinned_mask(cpu_set_t& mask) noexcept {
    std::array<unsigned long, kMaskWords> words{};
    for (;;) {
        const unsigned before =
            pinned_mask_sequence.load(std::memory_order_acquire);
        for (std::size_t word = 0; word < kMaskWords; ++word) {
            words[word] =
                pinned_mask_words[word].load(std::memory_order_relaxed);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if ((before & 1U) == 0U &&
            pinned_mask_sequence.load(std::memory_order_relaxed) == before) {
            break;
        }
    }
    std::memcpy(&mask, words.data(), sizeof(mask));
}

bool strict_subset(const cpu_set_t& subset,
                   const cpu_set_t& superset) noexcept {
    bool proper = false;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        const auto index = static_cast<std::size_t>(cpu);
        const bool in_subset = CPU_ISSET(index, &subset);
        const bool in_superset = CPU_ISSET(index, &superset);
        if (in_subset && !in_superset) {
            return false;
        }
        proper = proper || (!in_subset && in_superset);
    }
    return proper;
}

void fingerprint_cpu(EffectiveCpuSet& result, int cpu) noexcept {
    result.fingerprint ^= static_cast<unsigned long long>(cpu) + 1ULL;
    result.fingerprint *= 1099511628211ULL;
}

#ifdef _OPENMP
// Every CPU id on an OpenMP place, and the first place's own. The place table
// is fixed when the runtime starts (from the affinity the process had before
// libgomp bound anything), so it is read once; `complete` is false when there
// are no places or a place reports a count the walk cannot hold. `bound`:
// the binding is active (anything but OMP_PROC_BIND=false; OMP_PLACES alone
// turns it on). libgomp reports no places while unbound; a runtime that does
// leaves its leader unpinned, which is what the flag keeps the union from.
struct OpenMpPlaces {
    cpu_set_t cpus;
    cpu_set_t first;
    bool complete = false;
    bool bound = false;
};

const OpenMpPlaces& openmp_places() noexcept {
    static const OpenMpPlaces places = [] {
        OpenMpPlaces result;
        CPU_ZERO(&result.cpus);
        CPU_ZERO(&result.first);
        const int place_count = omp_get_num_places();
        result.complete = place_count > 0;
        result.bound = omp_get_proc_bind() != omp_proc_bind_false;
        std::array<int, CPU_SETSIZE> ids{};
        for (int place = 0; place < place_count; ++place) {
            const int count = omp_get_place_num_procs(place);
            if (count < 0 || count > CPU_SETSIZE) {
                result.complete = false;
                break;
            }
            if (count == 0) {
                continue;
            }
            omp_get_place_proc_ids(place, ids.data());
            for (int index = 0; index < count; ++index) {
                const int cpu = ids[static_cast<std::size_t>(index)];
                if (cpu >= 0 && cpu < CPU_SETSIZE) {
                    CPU_SET(static_cast<std::size_t>(cpu), &result.cpus);
                    if (place == 0) {
                        CPU_SET(static_cast<std::size_t>(cpu), &result.first);
                    }
                }
            }
        }
        return result;
    }();
    return places;
}

// The descriptor of the cpuset file and the process that opened it, packed as
// (pid << 32 | fd) so a reader takes both in one load. A fork's child sees its
// parent's pid and opens its own; it leaves the inherited number alone, since
// the child may have closed it and reused it for something else.
std::atomic<unsigned long long> cgroup_cpuset_handle{0};

// The process's cgroup v2 cpuset, read live: `cpuset.cpus.effective` of its
// own cgroup or of the nearest ancestor that has the file (the controller is
// often enabled only higher up), the path resolved once. The file stays open
// and every call re-reads it from offset 0, which re-renders the kernel's
// current contents. False where there is no readable cgroup v2 cpuset
// (cgroup v1, no /proc), or on unexpected text. `pid` is the caller's getpid().
bool cgroup_cpus(cpu_set_t& out, pid_t pid) noexcept {
    static const std::array<char, 512> path = [] {
        std::array<char, 512> found{};
        std::array<char, 512> line{};
        std::FILE* self = std::fopen("/proc/self/cgroup", "rb");
        if (self == nullptr) {
            return found;
        }
        bool v2 = false;
        while (std::fgets(line.data(), static_cast<int>(line.size()), self)) {
            if (std::strncmp(line.data(), "0::/", 4) == 0) {
                v2 = true;
                break;
            }
        }
        std::fclose(self);
        if (!v2) {
            return found;
        }
        line[std::strcspn(line.data(), "\n")] = '\0';
        std::array<char, 512> dir{};
        if (std::snprintf(dir.data(), dir.size(), "/sys/fs/cgroup%s",
                          line.data() + 3) >= static_cast<int>(dir.size())) {
            return found;
        }
        for (;;) {
            std::array<char, 512> file{};
            if (std::snprintf(file.data(), file.size(),
                              "%s/cpuset.cpus.effective", dir.data()) <
                    static_cast<int>(file.size()) &&
                access(file.data(), R_OK) == 0) {
                return file;
            }
            char* slash = std::strrchr(dir.data(), '/');
            if (slash == nullptr || std::strcmp(dir.data(), "/sys/fs/cgroup") == 0) {
                return found;
            }
            *slash = '\0';
        }
    }();
    if (path[0] == '\0') {
        return false;
    }
    const unsigned long long owner =
        static_cast<unsigned long long>(static_cast<unsigned>(pid)) << 32U;
    unsigned long long handle =
        cgroup_cpuset_handle.load(std::memory_order_acquire);
    if ((handle & ~0xffffffffULL) != owner) {
        const int opened = ::open(path.data(), O_RDONLY | O_CLOEXEC);
        if (opened < 0) {
            return false;
        }
        const unsigned long long mine =
            owner | static_cast<unsigned>(opened);
        if (cgroup_cpuset_handle.compare_exchange_strong(
                handle, mine, std::memory_order_acq_rel)) {
            handle = mine;
        } else {
            // Another thread of this process published its descriptor first.
            ::close(opened);
        }
    }
    char text[1024];
    ssize_t got = 0;
    do {
        got = ::pread(static_cast<int>(handle & 0xffffffffULL), text,
                      sizeof(text) - 1U, 0);
    } while (got < 0 && errno == EINTR);
    if (got < 0) {
        return false;
    }
    text[got] = '\0';
    CPU_ZERO(&out);
    // `a[-b](,a[-b])*` and a final newline.
    const char* cursor = text;
    while (*cursor >= '0' && *cursor <= '9') {
        char* end = nullptr;
        const long first = std::strtol(cursor, &end, 10);
        long last = first;
        if (*end == '-') {
            last = std::strtol(end + 1, &end, 10);
        }
        if (first < 0 || last < first || last >= CPU_SETSIZE) {
            return false;
        }
        for (long cpu = first; cpu <= last; ++cpu) {
            CPU_SET(static_cast<std::size_t>(cpu), &out);
        }
        cursor = *end == ',' ? end + 1 : end;
    }
    return *cursor == '\n' || *cursor == '\0' ? CPU_COUNT(&out) > 0 : false;
}
#endif

EffectiveCpuSet read_effective_cpu_set() noexcept {
    EffectiveCpuSet result;
    CPU_ZERO(&result.mask);
    result.pid = getpid();
    // Name the thread-group leader explicitly. Passing zero would read the
    // calling worker's affinity and could mistake one OpenMP place for the
    // process configuration.
    // A pin that began during the syscall may have handed it the one-place
    // mask, so the flag is asked again after it.
    if (leader_pinned.load(std::memory_order_acquire)) {
        read_pinned_mask(result.mask);
    } else if (sched_getaffinity(result.pid, sizeof(result.mask),
                                 &result.mask) != 0) {
        return result;
    } else if (leader_pinned.load(std::memory_order_acquire)) {
        read_pinned_mask(result.mask);
    }

#ifdef _OPENMP
    // The loader's pin, in a native process. With the binding active libgomp
    // binds the thread-group leader to its first place when it loads; Python
    // gives the leader its pre-load mask back
    // (configure_python_startup_affinity), a native process keeps the pin, and
    // the live mask would budget one place. While the leader's mask is exactly
    // the first place's CPUs, the budget reads the union of the places (built
    // from the pre-pin affinity) narrowed by the process's cgroup cpuset where
    // one is readable; any other leader mask (a later sched_setaffinity or
    // taskset) is the caller's own and is read as it is. A Python process,
    // and its forks, never take this branch.
    const OpenMpPlaces& places = openmp_places();
    if (places.complete && places.bound &&
        python_topology_configured_pid.load(std::memory_order_acquire) == 0 &&
        CPU_EQUAL(&result.mask, &places.first) &&
        !CPU_EQUAL(&places.first, &places.cpus)) {
        result.mask = places.cpus;
        cpu_set_t allowed;
        if (cgroup_cpus(allowed, result.pid)) {
            cpu_set_t narrowed;
            CPU_AND(&narrowed, &result.mask, &allowed);
            if (CPU_COUNT(&narrowed) > 0) {
                result.mask = narrowed;
            }
        }
    }
    // Places constrain Linux affinity; they never add excluded CPUs. If a
    // runtime cannot report all IDs, retain the authoritative affinity set.
    if (places.complete) {
        cpu_set_t placed;
        CPU_AND(&placed, &result.mask, &places.cpus);
        if (CPU_COUNT(&placed) > 0) {
            result.mask = placed;
        }
    }
#endif

    // Count and fingerprint a word at a time, visiting set bits only: the
    // same CPUs in the same ascending order, so the same count and the same
    // fingerprint as a walk over every CPU id.
    std::array<unsigned long, kMaskWords> words;
    std::memcpy(words.data(), &result.mask, sizeof(result.mask));
    constexpr int kWordBits = std::numeric_limits<unsigned long>::digits;
    for (std::size_t word = 0; word < kMaskWords; ++word) {
        for (unsigned long bits = words[word]; bits != 0; bits &= bits - 1) {
            ++result.count;
            fingerprint_cpu(result, static_cast<int>(word) * kWordBits +
                                        std::countr_zero(bits));
        }
    }
    result.fingerprint ^= static_cast<unsigned long long>(result.count);
    result.fingerprint *= 1099511628211ULL;
    result.valid = result.count > 0;
    return result;
}

int cpu_core_key(int cpu) noexcept {
    char path[112];
    const int written = std::snprintf(
        path, sizeof(path),
        "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    if (written <= 0 || static_cast<std::size_t>(written) >= sizeof(path)) {
        return -1;
    }
    std::FILE* handle = std::fopen(path, "rb");
    if (handle == nullptr) {
        return -1;
    }
    char text[96];
    const std::size_t got = std::fread(text, 1, sizeof(text) - 1U, handle);
    std::fclose(handle);
    if (got == 0) {
        return -1;
    }
    text[got] = '\0';
    int first = -1;
    return std::sscanf(text, "%d", &first) == 1 && first >= 0 ? first : -1;
}

int count_physical_cores(const EffectiveCpuSet& cpus) noexcept {
    std::array<int, CPU_SETSIZE> keys{};
    int key_count = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(static_cast<std::size_t>(cpu), &cpus.mask)) {
            continue;
        }
        const int key = cpu_core_key(cpu);
        if (key < 0) {
            return 0;
        }
        bool known = false;
        for (int index = 0; index < key_count; ++index) {
            if (keys[static_cast<std::size_t>(index)] == key) {
                known = true;
                break;
            }
        }
        if (!known) {
            keys[static_cast<std::size_t>(key_count++)] = key;
        }
    }
    return key_count;
}

constexpr const char* kSysfsCpuRoot = "/sys/devices/system/cpu";

// The CPU set's largest L3 domain occupancy under `cpu_root`: from sysfs once
// per PID and affinity fingerprint, as the physical-core count is, and afresh
// from any other root (a test's fabricated tree).
int l3_domain_occupancy_of(const EffectiveCpuSet& cpus,
                           const char* cpu_root) noexcept {
    struct DomainCache {
        pid_t pid = 0;
        unsigned long long fingerprint = 0;
        int occupancy = 0;
        bool populated = false;
    };
    thread_local DomainCache cache;
    const bool system = cpu_root == kSysfsCpuRoot;
    if (system && cache.populated && cache.pid == cpus.pid &&
        cache.fingerprint == cpus.fingerprint) {
        return cache.occupancy;
    }
    std::array<int, CPU_SETSIZE> ids{};
    std::size_t count = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(static_cast<std::size_t>(cpu), &cpus.mask)) {
            ids[count++] = cpu;
        }
    }
    const int occupancy =
        detail::l3_domain_occupancy(cpu_root, ids.data(), count);
    if (system) {
        cache = {cpus.pid, cpus.fingerprint, occupancy, true};
    }
    return occupancy;
}

int cached_physical_core_count(const EffectiveCpuSet& cpus) noexcept {
    struct PhysicalCache {
        pid_t pid = 0;
        unsigned long long fingerprint = 0;
        int cores = 0;
        bool populated = false;
    };
    thread_local PhysicalCache cache;
    if (!cache.populated || cache.pid != cpus.pid ||
        cache.fingerprint != cpus.fingerprint) {
        cache.pid = cpus.pid;
        cache.fingerprint = cpus.fingerprint;
        cache.cores = count_physical_cores(cpus);
        cache.populated = true;
    }
    return cache.cores;
}

// The process's cgroup v2 CPU quota (detail::cgroup_cpu_quota under
// /sys/fs/cgroup from its `0::` line of /proc/self/cgroup), read once per PID
// and affinity fingerprint as the physical-core count is; zero off cgroup v2.
int cached_cgroup_cpu_quota(const EffectiveCpuSet& cpus) noexcept {
    struct QuotaCache {
        pid_t pid = 0;
        unsigned long long fingerprint = 0;
        int quota = 0;
        bool populated = false;
    };
    thread_local QuotaCache cache;
    if (!cache.populated || cache.pid != cpus.pid ||
        cache.fingerprint != cpus.fingerprint) {
        int quota = 0;
        if (std::FILE* self = std::fopen("/proc/self/cgroup", "rb")) {
            std::array<char, 4096> line{};
            while (std::fgets(line.data(), static_cast<int>(line.size()), self)) {
                if (std::strncmp(line.data(), "0::/", 4) == 0) {
                    line[std::strcspn(line.data(), "\n")] = '\0';
                    quota = detail::cgroup_cpu_quota("/sys/fs/cgroup",
                                                     line.data() + 3);
                    break;
                }
            }
            std::fclose(self);
        }
        cache = {cpus.pid, cpus.fingerprint, quota, true};
    }
    return cache.quota;
}
#endif

int fallback_worker_budget() noexcept {
    unsigned int budget = std::thread::hardware_concurrency();
#ifdef _OPENMP
    const int procs = omp_get_num_procs();
    if (procs > 0) {
        const auto omp_budget = static_cast<unsigned int>(procs);
        budget = budget == 0U ? omp_budget : std::min(budget, omp_budget);
    }
#endif
    if (budget == 0U) {
        return 1;
    }
    const auto ceiling =
        static_cast<unsigned int>(std::numeric_limits<int>::max());
    return static_cast<int>(std::min(budget, ceiling));
}

}  // namespace

void configure_python_startup_affinity(
    const int* cpus,
    std::size_t count,
    bool openmp_binding_requested) noexcept {
#if defined(__linux__)
    const pid_t pid = getpid();
    long long expected = 0;
    // Exactly one publication is accepted in a process. A repeated private
    // binding call cannot race a reader or silently rewrite its authority.
    if (!python_topology_configured_pid.compare_exchange_strong(
            expected, -1, std::memory_order_acq_rel)) {
        return;
    }

    cpu_set_t startup;
    cpu_set_t post_import;
    CPU_ZERO(&startup);
    CPU_ZERO(&post_import);
    int accepted = 0;
    if (cpus != nullptr) {
        for (std::size_t index = 0; index < count; ++index) {
            const int cpu = cpus[index];
            if (cpu >= 0 && cpu < CPU_SETSIZE &&
                !CPU_ISSET(static_cast<std::size_t>(cpu), &startup)) {
                CPU_SET(static_cast<std::size_t>(cpu), &startup);
                ++accepted;
            }
        }
    }
    // Loading libgomp with binding enabled can narrow only the thread-group
    // leader to its first OpenMP place. Restore the pre-load mask now, while
    // that transition is known to be loader-owned. This removes the otherwise
    // insoluble ambiguity between an untouched libgomp mask and a later
    // intentional sched_setaffinity to exactly the same CPUs. OpenMP retains
    // its place table and binds worker threads when teams are formed; this
    // merely returns the leader's between-team affinity to the process mask.
    // If the restore is refused, every query still trusts the smaller live
    // mask: conservative under-use is safer than overstating available CPUs.
    const bool post_import_valid =
        sched_getaffinity(pid, sizeof(post_import), &post_import) == 0;
    if (openmp_binding_requested && accepted > 0 && post_import_valid &&
        strict_subset(post_import, startup)) {
        (void)sched_setaffinity(pid, sizeof(startup), &startup);
    }
    python_topology_configured_pid.store(
        static_cast<long long>(pid), std::memory_order_release);
#else
    (void)cpus;
    (void)count;
    (void)openmp_binding_requested;
#endif
}

#if defined(__linux__) && defined(_OPENMP)
namespace {

// The leader's OpenMP place and, per CPU, how many places after it that CPU's
// place lies (-1 off every place), read once. `active` only when the binding
// is close, true or spread, there is more than one place, and waiting threads
// spin: a passive wait policy sleeps them, so a shared core costs nothing and
// a pin would only fight the scheduler's wake placement, and a primary binding
// puts every thread on the leader's place by request.
struct LeaderPlaces {
    cpu_set_t own;
    std::array<int, CPU_SETSIZE> offset;
    int count = 0;
    bool spread = false;
    bool active = false;
};

const LeaderPlaces& leader_places() noexcept {
    static const LeaderPlaces places = [] {
        LeaderPlaces result;
        CPU_ZERO(&result.own);
        result.offset.fill(-1);
        result.count = omp_get_num_places();
        const omp_proc_bind_t bind = omp_get_proc_bind();
        const char* wait = std::getenv("OMP_WAIT_POLICY");
        if ((bind != omp_proc_bind_close && bind != omp_proc_bind_true &&
             bind != omp_proc_bind_spread) ||
            result.count < 2 ||
            (wait != nullptr && strcasecmp(wait, "passive") == 0)) {
            return result;
        }
        result.spread = bind == omp_proc_bind_spread;
        const int leader = std::max(omp_get_place_num(), 0);
        std::array<int, CPU_SETSIZE> ids{};
        for (int place = 0; place < result.count; ++place) {
            const int procs = omp_get_place_num_procs(place);
            if (procs <= 0 || procs > CPU_SETSIZE) {
                continue;
            }
            omp_get_place_proc_ids(place, ids.data());
            for (int slot = 0; slot < procs; ++slot) {
                const int cpu = ids[static_cast<std::size_t>(slot)];
                if (cpu < 0 || cpu >= CPU_SETSIZE) {
                    continue;
                }
                result.offset[static_cast<std::size_t>(cpu)] =
                    (place - leader + result.count) % result.count;
                if (place == leader) {
                    CPU_SET(static_cast<std::size_t>(cpu), &result.own);
                }
            }
        }
        result.active = CPU_COUNT(&result.own) > 0;
        return result;
    }();
    return places;
}

// Whether a team of `workers` (no more than the places) binds a worker to the
// place `offset` places after the leader's, as libgomp partitions the places:
// close fills the T - 1 places after the leader's (true binds as close);
// spread splits the P places into T runs of P / T, the first P % T one longer,
// and binds thread i to the first place of run i.
bool worker_place(const LeaderPlaces& places, int offset, int workers,
                  bool spread) {
    if (!spread) {
        return offset < workers;
    }
    const int run = places.count / workers;
    const int longer = places.count % workers;
    for (int thread = 1; thread < workers; ++thread) {
        if (thread * run + std::min(thread, longer) == offset) {
            return true;
        }
    }
    return false;
}

}  // namespace
#endif

#if defined(__linux__)
namespace {

// The host's isolated CPUs, read once per process.
struct IsolatedCpus {
    cpu_set_t mask{};
    bool any = false;
};
const IsolatedCpus& host_isolated_cpus() noexcept {
    static const IsolatedCpus host = [] {
        IsolatedCpus result;
        CPU_ZERO(&result.mask);
        for (const int cpu : detail::isolated_cpus("/sys/devices/system/cpu")) {
            if (cpu < CPU_SETSIZE) {
                CPU_SET(static_cast<std::size_t>(cpu), &result.mask);
                result.any = true;
            }
        }
        return result;
    }();
    return host;
}

// Whether this process settles its threads (cpu_topology.hpp, the team on
// isolated cores): the host isolates a CPU and OpenMP binds nothing.
bool settles_unbound_threads() noexcept {
    static const bool settles = [] {
#ifdef _OPENMP
        if (omp_get_proc_bind() != omp_proc_bind_false) return false;
#endif
        return host_isolated_cpus().any;
    }();
    return settles;
}

std::atomic<std::uint64_t> settled_team_count{0};
std::atomic<std::uint64_t> settled_thread_count{0};

// Moves the calling thread as a settled worker with CPU `target` moves.
void settle_calling_thread(int target) noexcept {
    const cpu_set_t& isolated = host_isolated_cpus().mask;
    if (target < 0 || target >= CPU_SETSIZE) return;
    const auto at = static_cast<std::size_t>(target);
    const bool exact = CPU_ISSET(at, &isolated) != 0;
    const int here = sched_getcpu();
    if (here >= 0 && here < CPU_SETSIZE &&
        (exact ? here == target : !CPU_ISSET(static_cast<std::size_t>(here), &isolated)))
        return;
    cpu_set_t own;
    cpu_set_t to;
    CPU_ZERO(&own);
    CPU_ZERO(&to);
    if (sched_getaffinity(0, sizeof(own), &own) != 0) return;
    if (exact) {
        if (!CPU_ISSET(at, &own)) return;
        CPU_SET(at, &to);
    } else {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            const auto id = static_cast<std::size_t>(cpu);
            if (CPU_ISSET(id, &own) && !CPU_ISSET(id, &isolated)) CPU_SET(id, &to);
        }
        if (CPU_COUNT(&to) == 0) return;
    }
    if (sched_setaffinity(0, sizeof(to), &to) != 0) return;
    (void)sched_setaffinity(0, sizeof(own), &own);
    settled_thread_count.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace
#endif

void settle_started_thread(int cpu) noexcept {
#if defined(__linux__)
    if (cpu >= 0 && settles_unbound_threads()) settle_calling_thread(cpu);
#else
    (void)cpu;
#endif
}

namespace detail {
std::uint64_t settled_teams() noexcept {
#if defined(__linux__)
    return settled_team_count.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}
std::uint64_t settled_threads() noexcept {
#if defined(__linux__)
    return settled_thread_count.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}
}  // namespace detail

void note_openmp_pool() noexcept {
#if defined(__linux__) || defined(__APPLE__)
    // Once per process; a child inherits the registration with the record.
    static const int registered = pthread_atfork(nullptr, nullptr, [] {
        if (openmp_pool_opened.load(std::memory_order_relaxed))
            openmp_child_serial.store(true, std::memory_order_relaxed);
    });
    (void)registered;
#endif
#if defined(__linux__)
    openmp_team_settles.store(settles_unbound_threads(), std::memory_order_relaxed);
#endif
    openmp_pool_opened.store(true, std::memory_order_relaxed);
}

LeaderPlaceGuard::LeaderPlaceGuard(int workers, bool spread) noexcept {
#if defined(__linux__) && defined(_OPENMP)
    if (workers < 2 || omp_in_parallel() ||
        leader_pinned.load(std::memory_order_relaxed)) {
        return;
    }
    // One gettid per thread: only the leader is the thread
    // the budget reads and the one libgomp left unbound.
    thread_local const bool leader =
        static_cast<pid_t>(syscall(SYS_gettid)) == getpid();
    if (!leader) {
        return;
    }
    const LeaderPlaces& places = leader_places();
    if (!places.active || workers > places.count) {
        return;
    }
    const int cpu = sched_getcpu();
    const int offset = cpu >= 0 && cpu < CPU_SETSIZE
                           ? places.offset[static_cast<std::size_t>(cpu)]
                           : -1;
    if (offset < 1 ||
        !worker_place(places, offset, workers, places.spread || spread)) {
        return;
    }
    // On a place one of this team's workers is bound to: bind it to its own
    // place for the team, never outside the caller's own mask. A leader on its
    // own place, or on one the team leaves free, is not moved.
    cpu_set_t saved;
    if (sched_getaffinity(0, sizeof(saved), &saved) != 0) {
        return;
    }
    cpu_set_t inside;
    CPU_AND(&inside, &places.own, &saved);
    if (!CPU_EQUAL(&inside, &places.own)) {
        return;
    }
    publish_pinned_mask(saved);
    leader_pinned.store(true, std::memory_order_release);
    pinned_ = sched_setaffinity(0, sizeof(places.own), &places.own) == 0;
    if (!pinned_) {
        leader_pinned.store(false, std::memory_order_release);
    }
#else
    (void)workers;
    (void)spread;
#endif
}

LeaderPlaceGuard::~LeaderPlaceGuard() {
#if defined(__linux__) && defined(_OPENMP)
    if (pinned_) {
        cpu_set_t saved;
        read_pinned_mask(saved);
        (void)sched_setaffinity(0, sizeof(saved), &saved);
        leader_pinned.store(false, std::memory_order_release);
    }
#endif
}

#if defined(__linux__) && defined(_OPENMP)
namespace {

static_assert(sizeof(cpu_set_t) <= 128);

// The OpenMP places' cores, read once per process (the place list is fixed
// when the runtime starts): `core_cpu` lists each core's lowest CPU in
// ascending order, `core_of` maps a CPU on a place to its core's index and
// `place_core` a place to its core's index (-1 for a place spanning cores).
// Empty (no cores) when a place or a CPU's topology cannot be read.
struct PlaceCores {
    int places = 0;
    int cores = 0;
    std::array<short, CPU_SETSIZE> core_cpu{};
    std::array<short, CPU_SETSIZE> core_of{};
    std::array<short, CPU_SETSIZE> place_core{};
};

const PlaceCores& place_cores() noexcept {
    static const PlaceCores table = [] {
        PlaceCores result;
        result.core_of.fill(-1);
        result.place_core.fill(-1);
        const int count = omp_get_num_places();
        if (count < 1 || count > CPU_SETSIZE) {
            return result;
        }
        std::array<int, CPU_SETSIZE> key{};
        key.fill(-1);
        std::array<int, CPU_SETSIZE> ids{};
        for (int place = 0; place < count; ++place) {
            const int procs = omp_get_place_num_procs(place);
            if (procs < 1 || procs > CPU_SETSIZE) {
                return PlaceCores{};
            }
            omp_get_place_proc_ids(place, ids.data());
            for (int slot = 0; slot < procs; ++slot) {
                const int cpu = ids[static_cast<std::size_t>(slot)];
                if (cpu < 0 || cpu >= CPU_SETSIZE) {
                    return PlaceCores{};
                }
                key[static_cast<std::size_t>(cpu)] = cpu_core_key(cpu);
                if (key[static_cast<std::size_t>(cpu)] < 0) {
                    return PlaceCores{};
                }
            }
        }
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            const int own = key[static_cast<std::size_t>(cpu)];
            if (own < 0) {
                continue;
            }
            int core = 0;
            while (core < result.cores &&
                   key[static_cast<std::size_t>(
                       result.core_cpu[static_cast<std::size_t>(core)])] !=
                       own) {
                ++core;
            }
            if (core == result.cores) {
                result.core_cpu[static_cast<std::size_t>(result.cores++)] =
                    static_cast<short>(cpu);
            }
            result.core_of[static_cast<std::size_t>(cpu)] =
                static_cast<short>(core);
        }
        for (int place = 0; place < count; ++place) {
            omp_get_place_proc_ids(place, ids.data());
            const int procs = omp_get_place_num_procs(place);
            short core = result.core_of[static_cast<std::size_t>(ids[0])];
            for (int slot = 1; slot < procs; ++slot) {
                if (result.core_of[static_cast<std::size_t>(
                        ids[static_cast<std::size_t>(slot)])] != core) {
                    core = -1;
                }
            }
            result.place_core[static_cast<std::size_t>(place)] = core;
        }
        result.places = count;
        return result;
    }();
    return table;
}

}  // namespace
#endif

TeamCorePlacement::TeamCorePlacement(int workers, int requested,
                                     bool spread) noexcept {
#if defined(__linux__) && defined(_OPENMP)
    if (workers < 2 || workers >= requested || omp_in_parallel() ||
        omp_get_proc_bind() == omp_proc_bind_false ||
        leader_pinned.load(std::memory_order_relaxed)) {
        return;
    }
    const PlaceCores& table = place_cores();
    if (table.cores < workers || table.places < workers) {
        return;
    }
    // Each team thread's target: its place's core as libgomp partitions the
    // places from the leader's (close: the next ones; spread: P / T runs, the
    // first P % T one longer), or the lowest core no thread has.
    thread_local std::array<short, CPU_SETSIZE> target;
    std::bitset<CPU_SETSIZE> taken;
    const int leader_place = std::max(omp_get_place_num(), 0);
    const int run = table.places / workers;
    const int longer = table.places % workers;
    for (int thread = 0; thread < workers; ++thread) {
        const int offset =
            spread ? thread * run + std::min(thread, longer) : thread;
        const short core = table.place_core[static_cast<std::size_t>(
            (leader_place + offset) % table.places)];
        const bool fresh =
            core >= 0 && !taken.test(static_cast<std::size_t>(core));
        target[static_cast<std::size_t>(thread)] = fresh ? core : short{-1};
        if (fresh) {
            taken.set(static_cast<std::size_t>(core));
        }
    }
    for (int thread = 0, core = 0; thread < workers; ++thread) {
        if (target[static_cast<std::size_t>(thread)] < 0) {
            while (taken.test(static_cast<std::size_t>(core))) {
                ++core;
            }
            target[static_cast<std::size_t>(thread)] = static_cast<short>(core);
            taken.set(static_cast<std::size_t>(core));
        }
    }
    target_ = target.data();
    active_ = true;
    // The calling thread is team thread 0. It stays where it runs unless that
    // is another team thread's core (or off the places); then it is bound to
    // its target, the process's leader the way LeaderPlaceGuard binds it, its
    // mask published for the budget, any other thread directly.
    const int cpu = sched_getcpu();
    const short own = cpu >= 0 && cpu < CPU_SETSIZE
                          ? table.core_of[static_cast<std::size_t>(cpu)]
                          : short{-1};
    bool clash = own < 0;
    for (int thread = 1; thread < workers && !clash; ++thread) {
        clash = target[static_cast<std::size_t>(thread)] == own;
    }
    if (!clash) {
        return;
    }
    cpu_set_t saved;
    if (sched_getaffinity(0, sizeof(saved), &saved) != 0) {
        return;
    }
    cpu_set_t pin;
    CPU_ZERO(&pin);
    CPU_SET(static_cast<std::size_t>(
                table.core_cpu[static_cast<std::size_t>(target[0])]),
            &pin);
    thread_local const bool leader =
        static_cast<pid_t>(syscall(SYS_gettid)) == getpid();
    if (!leader) {
        std::memcpy(saved_, &saved, sizeof(saved));
        self_pinned_ = sched_setaffinity(0, sizeof(pin), &pin) == 0;
        return;
    }
    publish_pinned_mask(saved);
    leader_pinned.store(true, std::memory_order_release);
    leader_pinned_ = sched_setaffinity(0, sizeof(pin), &pin) == 0;
    if (!leader_pinned_) {
        leader_pinned.store(false, std::memory_order_release);
    }
#else
    (void)workers;
    (void)requested;
    (void)spread;
#endif
}

bool TeamCorePlacement::spreads(int workers) noexcept {
#if defined(__linux__) && defined(_OPENMP)
    const omp_proc_bind_t bind = omp_get_proc_bind();
    if (workers < 2 || omp_in_parallel() ||
        (bind != omp_proc_bind_close && bind != omp_proc_bind_true &&
         bind != omp_proc_bind_spread)) {
        return false;
    }
    const PlaceCores& table = place_cores();
    return table.cores >= workers && table.places >= 2 * workers &&
           table.places > table.cores;
#else
    (void)workers;
    return false;
#endif
}

TeamCorePlacement::~TeamCorePlacement() {
#if defined(__linux__) && defined(_OPENMP)
    if (leader_pinned_) {
        cpu_set_t saved;
        read_pinned_mask(saved);
        (void)sched_setaffinity(0, sizeof(saved), &saved);
        leader_pinned.store(false, std::memory_order_release);
    } else if (self_pinned_) {
        cpu_set_t saved;
        std::memcpy(&saved, saved_, sizeof(saved));
        (void)sched_setaffinity(0, sizeof(saved), &saved);
    }
#endif
}

TeamCorePlacement::Pin::Pin(const TeamCorePlacement& team,
                            int thread) noexcept {
#if defined(__linux__) && defined(_OPENMP)
    if (!team.active_ || thread < 1) {
        return;
    }
    // A thread whose OpenMP place is on its target core stays there.
    const PlaceCores& table = place_cores();
    const short target = team.target_[static_cast<std::size_t>(thread)];
    const int place = omp_get_place_num();
    if (place >= 0 && place < table.places &&
        table.place_core[static_cast<std::size_t>(place)] == target) {
        return;
    }
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        return;
    }
    cpu_set_t own;
    CPU_ZERO(&own);
    CPU_SET(static_cast<std::size_t>(
                table.core_cpu[static_cast<std::size_t>(target)]),
            &own);
    std::memcpy(saved_, &mask, sizeof(mask));
    pinned_ = sched_setaffinity(0, sizeof(own), &own) == 0;
#else
    (void)team;
    (void)thread;
#endif
}

TeamCorePlacement::Pin::~Pin() {
#if defined(__linux__) && defined(_OPENMP)
    if (pinned_) {
        cpu_set_t mask;
        std::memcpy(&mask, saved_, sizeof(mask));
        (void)sched_setaffinity(0, sizeof(mask), &mask);
    }
#endif
}

namespace {
// The calling thread's open CallBudgetScopes and the reading the outermost
// one holds (valid once the first cpu_budget() inside it has read live).
struct CallBudgetMemo {
    int depth = 0;
    bool valid = false;
    CpuBudget budget;
#if defined(__linux__)
    EffectiveCpuSet cpus;
#endif
};
thread_local CallBudgetMemo call_budget_memo;

#if defined(__linux__)
// The call's reading of the live mask. A direct reading (outside every
// CallBudgetScope) reads live and is remembered on the thread; a decoder
// call reuses the thread's latest reading for kCallCpuSetReuse, so a loop of
// short calls pays one sched_getaffinity a millisecond. A fork and the
// library's own leader pin read again at once; any other placement change
// reaches the first call after the reuse interval, or after a direct reading.
constexpr auto kCallCpuSetReuse = std::chrono::milliseconds(1);
std::atomic<std::uint64_t> cpu_set_fork_generation{0};
[[maybe_unused]] const int cpu_set_fork_registration = pthread_atfork(
    nullptr, nullptr, [] { cpu_set_fork_generation.fetch_add(1, std::memory_order_relaxed); });
struct RecentCpuSet {
    EffectiveCpuSet cpus;
    std::chrono::steady_clock::time_point at;
    std::uint64_t generation = 0;
    bool pinned = false;
};
thread_local RecentCpuSet recent_cpu_set;

const EffectiveCpuSet& fresh_cpu_set() noexcept {
    auto& recent = recent_cpu_set;
    recent.generation = cpu_set_fork_generation.load(std::memory_order_relaxed);
    recent.pinned = leader_pinned.load(std::memory_order_acquire);
    recent.cpus = read_effective_cpu_set();
    recent.at = std::chrono::steady_clock::now();
    return recent.cpus;
}

const EffectiveCpuSet& call_cpu_set() noexcept {
    const auto& recent = recent_cpu_set;
    if (!recent.cpus.valid || recent.generation != cpu_set_fork_generation.load(std::memory_order_relaxed) ||
        recent.pinned != leader_pinned.load(std::memory_order_acquire) ||
        std::chrono::steady_clock::now() - recent.at >= kCallCpuSetReuse)
        return fresh_cpu_set();
    return recent.cpus;
}

// A placement table or L3 share may be the first reader of this call's mask.
const EffectiveCpuSet& current_cpu_set() noexcept {
    auto& memo = call_budget_memo;
    if (memo.depth == 0) {
        memo.cpus = fresh_cpu_set();
    } else if (!memo.cpus.valid) {
        memo.cpus = call_cpu_set();
    }
    return memo.cpus;
}
#endif

CpuBudget live_cpu_budget() noexcept {
    CpuBudget budget;
#if defined(__linux__)
    const EffectiveCpuSet& cpus = current_cpu_set();
    if (cpus.valid) {
        budget.logical_cpus = cpus.count;
        budget.physical_cores = cached_physical_core_count(cpus);
        const int quota = cached_cgroup_cpu_quota(cpus);
        budget.recommended_workers =
            quota > 0 ? std::min(cpus.count, quota) : cpus.count;
        budget.affinity_fingerprint = cpus.fingerprint;
        budget.process_id = static_cast<std::uint64_t>(cpus.pid);
        return budget;
    }
#elif defined(__APPLE__)
    // macOS has no per-process affinity mask, so the effective set is every
    // active CPU and the physical count is the kernel's own (no SMT on Apple
    // Silicon, so it equals the logical count there; an Intel Mac reports the
    // SMT-collapsed figure). The OpenMP runtime may still see fewer processors
    // than the kernel; take the narrower answer exactly as the generic
    // fallback does. The fingerprint is a function of the counts alone: with
    // no affinity API there is no other way the set can change under a
    // process, and a fork keeps the same machine.
    const darwin::CpuTopology& topology = darwin::cpu_topology();
    if (topology.active_cpus > 0) {
        int logical = topology.active_cpus;
#ifdef _OPENMP
        const int procs = omp_get_num_procs();
        if (procs > 0) {
            logical = std::min(logical, procs);
        }
#endif
        budget.logical_cpus = logical;
        budget.physical_cores =
            std::min(topology.physical_cores, logical);
        budget.recommended_workers = logical;
        std::uint64_t fingerprint = 1469598103934665603ULL;
        for (const int count :
             {logical, topology.physical_cores, topology.performance_cores}) {
            fingerprint ^= static_cast<std::uint64_t>(count) + 1ULL;
            fingerprint *= 1099511628211ULL;
        }
        budget.affinity_fingerprint = fingerprint;
        budget.process_id = static_cast<std::uint64_t>(getpid());
        return budget;
    }
#elif defined(_WIN32)
    const windows::CpuTopology& topology = windows::cpu_topology();
    const KAFFINITY affinity = windows::process_affinity();
    if (topology.active_cpus > 0) {
        int logical = topology.active_cpus;
        if (topology.groups == 1) logical = std::min(logical, std::popcount(affinity));
#ifdef _OPENMP
        if (const int procs = omp_get_num_procs(); procs > 0) logical = std::min(logical, procs);
#endif
        budget.logical_cpus = budget.recommended_workers = logical;
        budget.physical_cores = std::min(windows::occupancy(topology.cores, affinity).sets, logical);
        budget.affinity_fingerprint = (static_cast<std::uint64_t>(affinity) ^ static_cast<std::uint64_t>(logical)) *
                                      1099511628211ULL;
        budget.process_id = GetCurrentProcessId();
        return budget;
    }
#endif
    budget.logical_cpus = fallback_worker_budget();
    budget.recommended_workers = budget.logical_cpus;
    return budget;
}

}  // namespace

CallBudgetScope::CallBudgetScope() noexcept {
#if defined(__linux__)
    if (call_budget_memo.depth == 0) call_budget_memo.cpus.valid = false;
#endif
    ++call_budget_memo.depth;
}

CallBudgetScope::CallBudgetScope(const CpuBudget& known) noexcept : CallBudgetScope() {
    CallBudgetMemo& memo = call_budget_memo;
    if (!memo.valid) {
        memo.budget = known;
        memo.valid = true;
        seeded_ = true;
    }
}

CallBudgetScope::~CallBudgetScope() {
    // A seeded reading ends with its scope: an enclosing scope had not read when it opened.
    if (--call_budget_memo.depth == 0 || seeded_) {
        call_budget_memo.valid = false;
    }
}

CpuBudget cpu_budget() noexcept {
    CallBudgetMemo& memo = call_budget_memo;
    if (memo.depth == 0) {
        return live_cpu_budget();
    }
    if (!memo.valid) {
        memo.budget = live_cpu_budget();
        memo.valid = true;
    }
    return memo.budget;
}

int hardware_worker_budget() noexcept {
    return cpu_budget().recommended_workers;
}

int physical_core_budget() noexcept {
    return cpu_budget().physical_cores;
}

namespace {
// The sysfs reading of a cache `level` for the lowest CPU of the process's
// affinity (detail::sysfs_cache_bytes), where the C library reports none:
// glibc answers the _SC_LEVEL*_CACHE_SIZE names on x86 only, so on glibc
// x86-64 sysconf answers first and this is never read; AArch64 Linux and musl
// read it.
[[maybe_unused]] std::size_t process_sysfs_cache_bytes(int level,
                                                       bool per_core) noexcept {
#if defined(__linux__)
    const EffectiveCpuSet& cpus = current_cpu_set();
    for (int cpu = 0; cpus.valid && cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(static_cast<std::size_t>(cpu), &cpus.mask)) {
            return detail::sysfs_cache_bytes(kSysfsCpuRoot, cpu, level,
                                             per_core);
        }
    }
#endif
    return 0;
}
}  // namespace

std::size_t reported_l2_cache_bytes() noexcept {
    static const std::size_t reported_l2_bytes = []() noexcept {
#if defined(_SC_LEVEL2_CACHE_SIZE)
        const long reported = sysconf(_SC_LEVEL2_CACHE_SIZE);
        if (reported > 0) {
            return static_cast<std::size_t>(reported);
        }
#elif defined(__APPLE__)
        // One core's share of its cluster L2 (cpu_topology_darwin.hpp says
        // why that is the comparable figure).
        return darwin::per_core_l2_share_bytes();
#elif defined(_WIN32)
        return windows::cpu_topology().l2_bytes;
#endif
        return process_sysfs_cache_bytes(2, true);
    }();
    return reported_l2_bytes;
}

std::size_t reported_l3_cache_bytes() noexcept {
    static const std::size_t reported_l3_bytes = []() noexcept {
#if defined(_SC_LEVEL3_CACHE_SIZE)
        const long reported = sysconf(_SC_LEVEL3_CACHE_SIZE);
        if (reported > 0) {
            return static_cast<std::size_t>(reported);
        }
#elif defined(__APPLE__)
        // Zero on Apple Silicon (no published L3), which the ensemble's
        // aggregate gate reads as "charge the workers against their L2 shares".
        return darwin::last_level_cache_bytes();
#elif defined(_WIN32)
        return windows::cpu_topology().l3_bytes;
#endif
        return process_sysfs_cache_bytes(3, false);
    }();
    return reported_l3_bytes;
}

namespace detail {

namespace {

// One sysfs CPU list, `a[-b](,a[-b])*` with an optional final newline and
// a <= b: its lowest id and whether it holds `cpu`. False on any other text.
bool parse_cpu_list(const char* text, int cpu, int& lowest,
                    bool& holds) noexcept {
    constexpr long kMaxCpu = 1L << 20;
    const auto number = [&text](long& value) noexcept {
        if (*text < '0' || *text > '9') {
            return false;
        }
        value = 0;
        while (*text >= '0' && *text <= '9') {
            value = value * 10 + (*text++ - '0');
            if (value > kMaxCpu) {
                return false;
            }
        }
        return true;
    };
    lowest = -1;
    holds = false;
    for (;;) {
        long first = 0;
        long last = 0;
        if (!number(first)) {
            return false;
        }
        last = first;
        if (*text == '-' && (++text, !number(last) || last < first)) {
            return false;
        }
        lowest = lowest < 0 ? static_cast<int>(first)
                            : std::min(lowest, static_cast<int>(first));
        holds = holds || (cpu >= first && cpu <= last);
        if (*text != ',') {
            break;
        }
        ++text;
    }
    return (*text == '\0' || (*text == '\n' && text[1] == '\0'));
}

}  // namespace

std::vector<int> isolated_cpus(const char* cpu_root) noexcept { return listed_cpus(cpu_root, "isolated"); }

std::vector<int> listed_cpus(const char* cpu_root, const char* leaf) noexcept {
    std::vector<int> out;
    try {
        char path[512];
        char text[4096];
        const int written = std::snprintf(path, sizeof(path), "%s/%s", cpu_root, leaf);
        if (written <= 0 || written >= static_cast<int>(sizeof(path))) return out;
        std::FILE* handle = std::fopen(path, "rb");
        if (handle == nullptr) return out;
        text[std::fread(text, 1, sizeof(text) - 1U, handle)] = '\0';
        std::fclose(handle);
        // Each `a[-b]` of the list, strictly ascending; any other text is malformed.
        constexpr long kMaxCpu = 1L << 20;
        const char* at = text;
        long previous = -1;
        while (*at != '\0' && *at != '\n') {
            char* end = nullptr;
            if (*at < '0' || *at > '9') return {};
            const long first = std::strtol(at, &end, 10);
            long last = first;
            if (*end == '-') {
                at = end + 1;
                if (*at < '0' || *at > '9') return {};
                last = std::strtol(at, &end, 10);
            }
            if (first <= previous || last < first || last > kMaxCpu) return {};
            for (long cpu = first; cpu <= last; ++cpu) out.push_back(static_cast<int>(cpu));
            previous = last;
            at = end;
            if (*at == ',') {
                ++at;
                if (*at < '0' || *at > '9') return {};
            }
        }
        if (*at == '\n' && at[1] != '\0') return {};
    } catch (...) {
        out.clear();
    }
    return out;
}

std::size_t sysfs_cache_bytes(const char* cpu_root, int cpu, int level,
                              bool per_core) noexcept {
    // The first line of `<cpu_root>/cpu<cpu>/cache/index<index>/<leaf>`
    // (`<cpu_root>/cpu<cpu>/<leaf>` for a negative index), or "".
    char text[4096];
    const auto read = [&](int index, const char* leaf) noexcept {
        char path[512];
        const int written =
            index < 0 ? std::snprintf(path, sizeof(path), "%s/cpu%d/%s",
                                      cpu_root, cpu, leaf)
                      : std::snprintf(path, sizeof(path),
                                      "%s/cpu%d/cache/index%d/%s", cpu_root,
                                      cpu, index, leaf);
        text[0] = '\0';
        if (written > 0 && written < static_cast<int>(sizeof(path))) {
            if (std::FILE* handle = std::fopen(path, "rb")) {
                text[std::fread(text, 1, sizeof(text) - 1U, handle)] = '\0';
                std::fclose(handle);
            }
        }
        text[std::strcspn(text, "\n")] = '\0';
        return text;
    };
    // The CPUs of an `a[-b](,a[-b])*` list; zero on any other text.
    const auto listed = [](const char* list) noexcept {
        unsigned long long count = 0;
        unsigned long first = 0;
        unsigned long last = 0;
        int used = 0;
        while (std::sscanf(list, "%lu%n", &first, &used) == 1) {
            list += used;
            last = first;
            if (*list == '-' && std::sscanf(list + 1, "%lu%n", &last, &used) == 1) {
                list += used + 1;
            }
            count += last >= first ? last - first + 1U : 1ULL << 40U;
            list += *list == ',' ? 1 : 0;
        }
        return *list == '\0' && count < (1ULL << 20U) ? count : 0ULL;
    };
    for (int index = 0; *read(index, "level") != '\0'; ++index) {
        if (std::atoi(text) != level ||
            (std::strcmp(read(index, "type"), "Unified") != 0 &&
             std::strcmp(text, "Data") != 0)) {
            continue;
        }
        // `<n>K` or `<n>M`; one core's share is the size over the cores of
        // its CPU list, the CPUs over this CPU's SMT siblings.
        unsigned long long size = 0;
        char unit = '\0';
        char tail = '\0';
        if (std::sscanf(read(index, "size"), "%llu%c%c", &size,
                        &unit, &tail) != 2 || (unit != 'K' && unit != 'M') ||
            size > (1ULL << 30U)) {
            return 0;
        }
        const unsigned long long bytes = size << (unit == 'K' ? 10U : 20U);
        if (!per_core) {
            return static_cast<std::size_t>(bytes);
        }
        const unsigned long long cpus =
            listed(read(index, "shared_cpu_list"));
        const unsigned long long siblings =
            std::max(1ULL, listed(read(-1, "topology/thread_siblings_list")));
        return cpus == 0 ? 0 : static_cast<std::size_t>(
                                   bytes / std::max(1ULL, cpus / siblings));
    }
    return 0;
}

int cgroup_cpu_quota(const char* cgroup_root,
                     const char* cgroup_path) noexcept {
    char dir[4096];
    const int written =
        std::snprintf(dir, sizeof(dir), "%s%s", cgroup_root, cgroup_path);
    if (written <= 0 || static_cast<std::size_t>(written) >= sizeof(dir)) {
        return 0;
    }
    const std::size_t root_length = std::strlen(cgroup_root);
    std::size_t length = static_cast<std::size_t>(written);
    while (length > root_length && dir[length - 1U] == '/') {
        dir[--length] = '\0';
    }
    long long fewest = 0;
    for (;;) {
        char path[4120];
        std::snprintf(path, sizeof(path), "%s/cpu.max", dir);
        if (std::FILE* handle = std::fopen(path, "rb")) {
            // `max <period>` or `<quota> <period>`, and a final newline.
            char text[64];
            const std::size_t got =
                std::fread(text, 1, sizeof(text) - 1U, handle);
            std::fclose(handle);
            text[got] = '\0';
            long long quota = 0;
            long long period = 0;
            char tail = '\0';
            if (std::strncmp(text, "max ", 4) == 0) {
                if (std::sscanf(text + 4, "%lld%c", &period, &tail) != 2 ||
                    period <= 0 || tail != '\n') {
                    return 0;
                }
            } else if (std::sscanf(text, "%lld %lld%c", &quota, &period,
                                   &tail) != 3 ||
                       quota <= 0 || period <= 0 || tail != '\n') {
                return 0;
            } else {
                const long long cpus = (quota + period - 1) / period;
                fewest = fewest == 0 ? cpus : std::min(fewest, cpus);
            }
        }
        char* slash = std::strrchr(dir, '/');
        if (length <= root_length || slash == nullptr ||
            static_cast<std::size_t>(slash - dir) < root_length) {
            break;
        }
        *slash = '\0';
        length = static_cast<std::size_t>(slash - dir);
    }
    return static_cast<int>(std::min<long long>(
        fewest, std::numeric_limits<int>::max()));
}

int l3_domain_occupancy(const char* cpu_root, const int* cpus,
                        std::size_t count) noexcept {
    std::array<int, 256> keys{};
    std::array<int, 256> members{};
    std::size_t key_count = 0;
    int occupancy = 0;
    for (std::size_t index = 0; index < count; ++index) {
        char path[512];
        const int written = std::snprintf(
            path, sizeof(path), "%s/cpu%d/cache/index3/shared_cpu_list",
            cpu_root, cpus[index]);
        if (written <= 0 || static_cast<std::size_t>(written) >= sizeof(path)) {
            return 0;
        }
        // index3 must be the level-3 cache, or the topology is unknown.
        char level_path[512];
        const int level_written = std::snprintf(
            level_path, sizeof(level_path), "%s/cpu%d/cache/index3/level",
            cpu_root, cpus[index]);
        if (level_written <= 0 ||
            static_cast<std::size_t>(level_written) >= sizeof(level_path)) {
            return 0;
        }
        std::FILE* level = std::fopen(level_path, "rb");
        if (level == nullptr) {
            return 0;
        }
        char level_text[4] = {};
        const std::size_t level_got =
            std::fread(level_text, 1, sizeof(level_text) - 1U, level);
        std::fclose(level);
        if (level_got == 0U || (std::strcmp(level_text, "3\n") != 0 &&
                                std::strcmp(level_text, "3") != 0)) {
            return 0;
        }
        std::FILE* handle = std::fopen(path, "rb");
        if (handle == nullptr) {
            return 0;
        }
        char text[4096];
        const std::size_t got = std::fread(text, 1, sizeof(text) - 1U, handle);
        std::fclose(handle);
        text[got] = '\0';
        int key = -1;
        bool holds = false;
        if (got == sizeof(text) - 1U ||
            !parse_cpu_list(text, cpus[index], key, holds) || !holds) {
            return 0;
        }
        const auto end = keys.begin() + static_cast<std::ptrdiff_t>(key_count);
        const auto found = std::find(keys.begin(), end, key);
        if (found == end) {
            if (key_count == keys.size()) {
                return 0;
            }
            keys[key_count++] = key;
        }
        const auto slot = static_cast<std::size_t>(found - keys.begin());
        occupancy = std::max(occupancy, ++members[slot]);
    }
    return occupancy;
}

std::size_t workers_per_l3_domain(std::size_t workers,
                                  [[maybe_unused]] const char* cpu_root) noexcept {
#if defined(__linux__)
    if (workers > 1) {
        const EffectiveCpuSet& cpus = current_cpu_set();
        const int occupancy =
            cpus.valid ? l3_domain_occupancy_of(cpus, cpu_root) : 0;
        if (occupancy > 0) {
            return std::min(workers, static_cast<std::size_t>(occupancy));
        }
    }
#elif defined(_WIN32)
    const int held = windows::occupancy(windows::cpu_topology().l3_domains, windows::process_affinity()).largest;
    if (held > 0) return std::min(workers, static_cast<std::size_t>(held));
#endif
    return workers;
}

}  // namespace detail

std::size_t workers_per_l3_domain(std::size_t workers) noexcept {
#if defined(__linux__)
    return detail::workers_per_l3_domain(workers, kSysfsCpuRoot);
#else
    return detail::workers_per_l3_domain(workers, nullptr);
#endif
}

#if defined(__linux__)
namespace {
// The CPUs of the calling thread's L3 domain, from sysfs. Empty where the host publishes none.
std::vector<int> calling_l3_domain() noexcept {
    char leaf[64];
    std::snprintf(leaf, sizeof(leaf), "cpu%d/cache/index3/shared_cpu_list", std::max(sched_getcpu(), 0));
    return detail::listed_cpus(kSysfsCpuRoot, leaf);
}
}  // namespace
#endif

namespace {
std::atomic<std::size_t> worker_processes{1};

// The cores of the L3 domain of the first caller's CPU, each counted at its lowest CPU: cores may differ in threads. One
// where the host publishes no domain.
std::size_t l3_domain_cores() noexcept {
#if defined(__linux__)
    static const std::size_t domain_cores = []() noexcept {
        std::size_t cores = 0;
        for (const int cpu : calling_l3_domain()) {
            const int first = cpu_core_key(cpu);
            cores += first < 0 || first == cpu;
        }
        return std::max<std::size_t>(cores, 1);
    }();
    return domain_cores;
#elif defined(_WIN32)
    const windows::CpuTopology& topology = windows::cpu_topology();
    if (topology.l3_domains.empty()) return 1;
    return static_cast<std::size_t>(
        std::max(windows::occupancy(topology.cores, topology.l3_domains.front()).sets, 1));
#else
    return 1;
#endif
}
}  // namespace

void set_worker_processes(std::size_t processes) noexcept {
    worker_processes.store(std::max<std::size_t>(processes, 1), std::memory_order_relaxed);
}

std::size_t worker_l2_bytes() noexcept {
    const std::size_t l2 = reported_l2_cache_bytes(), l3 = reported_l3_cache_bytes();
    return l3 == 0 ? l2 : std::min(l2, l3 / l3_domain_cores());
}

std::size_t worker_l3_bytes(std::size_t workers) noexcept {
    const std::size_t l3 = reported_l3_cache_bytes();
    std::size_t sharers = workers > 1 ? workers : worker_processes.load(std::memory_order_relaxed);
    if (l3 == 0 || sharers == 1) return 0;
#if defined(__linux__)
    const EffectiveCpuSet& cpus = current_cpu_set();
    const int occupancy = cpus.valid ? l3_domain_occupancy_of(cpus, kSysfsCpuRoot) : 0;
    if (workers <= 1) {
        sharers = std::min(sharers, l3_domain_cores());
    } else if (occupancy > 0) {
        const auto held = static_cast<std::size_t>(occupancy);
        const auto logical = static_cast<std::size_t>(cpus.count);
#ifdef _OPENMP
        const auto binding = omp_get_proc_bind();
        const bool close = binding == omp_proc_bind_close || binding == omp_proc_bind_true;
#else
        constexpr bool close = false;
#endif
        if (close) {
            const auto cores = static_cast<std::size_t>(std::max(cached_physical_core_count(cpus), 1));
            sharers = std::min(sharers, detail::threads_per_l3_domain(cores, held, logical));
        } else {
            sharers = detail::threads_per_l3_domain(sharers, held, logical);
        }
    }
#elif defined(_WIN32)
    const windows::CpuTopology& topology = windows::cpu_topology();
    if (!topology.l3_domains.empty()) {
        if (workers <= 1) {
            sharers = std::min(sharers, l3_domain_cores());
        } else {
            const auto held = windows::occupancy(topology.l3_domains, windows::process_affinity()).largest;
            sharers = detail::threads_per_l3_domain(sharers, static_cast<std::size_t>(std::max(held, 1)),
                                                    static_cast<std::size_t>(cpu_budget().logical_cpus));
        }
    }
#endif
    return l3 / sharers;
}

std::size_t worker_cache_bytes(std::size_t workers) noexcept {
    const std::size_t part = worker_l3_bytes(workers);
    return part == 0 ? 0 : 2U * worker_l2_bytes() + part;
}

TeamCpus team_cpus() noexcept {
    TeamCpus out;
#if defined(__linux__)
    try {
        const EffectiveCpuSet& set = current_cpu_set();
        if (!set.valid) return out;
        // The lowest CPU of each physical core, with the lowest CPU of its L3 domain (both from sysfs lists).
        const auto first_of = [](int cpu, const char* leaf) noexcept {
            char path[160];
            const int written = std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/%s", cpu, leaf);
            if (written <= 0 || static_cast<std::size_t>(written) >= sizeof(path)) return -1;
            std::FILE* handle = std::fopen(path, "rb");
            if (handle == nullptr) return -1;
            char text[96];
            const std::size_t got = std::fread(text, 1, sizeof(text) - 1U, handle);
            std::fclose(handle);
            text[got] = '\0';
            int first = -1;
            return got && std::sscanf(text, "%d", &first) == 1 && first >= 0 ? first : -1;
        };
        struct Core { int cpu, core, domain; };
        std::vector<Core> cores;
        std::vector<int> core_of, domain_of;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(static_cast<std::size_t>(cpu), &set.mask)) continue;
            const int core = first_of(cpu, "topology/thread_siblings_list");
            const int domain = first_of(cpu, "cache/index3/shared_cpu_list");
            if (core < 0 || domain < 0) return out;
            core_of.resize(static_cast<std::size_t>(cpu) + 1U, -1);
            domain_of.resize(static_cast<std::size_t>(cpu) + 1U, -1);
            core_of[static_cast<std::size_t>(cpu)] = core;
            domain_of[static_cast<std::size_t>(cpu)] = domain;
            if (std::none_of(cores.begin(), cores.end(), [&](const Core& c) { return c.core == core; }))
                cores.push_back({cpu, core, domain});
        }
        const int self = sched_getcpu();
        const int self_core = self >= 0 ? first_of(self, "topology/thread_siblings_list") : -1;
        const auto own = std::find_if(cores.begin(), cores.end(), [&](const Core& c) { return c.core == self_core; });
        const int home = own != cores.end() ? own->domain : cores.empty() ? -1 : cores.front().domain;
        // The caller's core first, then its domain's other cores, then the other domains, each in ascending order.
        std::stable_sort(cores.begin(), cores.end(), [&](const Core& a, const Core& b) {
            const auto rank = [&](const Core& c) { return c.core == self_core ? 0 : c.domain == home ? 1 : 2; };
            if (rank(a) != rank(b)) return rank(a) < rank(b);
            if (a.domain != b.domain) return a.domain < b.domain;
            return a.cpu < b.cpu;
        });
        for (const Core& c : cores) {
            out.cpus.push_back(c.cpu);
            out.domain_cores += c.domain == home;
        }
        out.core_of = std::move(core_of);
        out.domain_of = std::move(domain_of);
    } catch (...) {
        return TeamCpus{};
    }
#endif
    return out;
}

void settle_openmp_team(int workers) noexcept {
#if defined(__linux__) && defined(_OPENMP)
    // The calling thread's table and the last team it settled or let pass (libgomp keeps a pool a calling thread).
    struct Settled {
        std::vector<int> cpus, core_of;
        std::chrono::steady_clock::time_point checked;
        unsigned long long fingerprint = 0;
        pid_t pid = 0;
        int width = 0;
        bool valid = false, active = false;
    };
    thread_local Settled settled;
    if (omp_get_level() != 0) return;
    try {
        // The call's reading; outside every CallBudgetScope the thread's latest one, reused for a millisecond.
        const EffectiveCpuSet& set = call_budget_memo.depth == 0 ? call_cpu_set() : current_cpu_set();
        if (!set.valid) return;
        const cpu_set_t& isolated = host_isolated_cpus().mask;
        const int here = sched_getcpu();
        const auto core = [&](int cpu) noexcept {
            return cpu >= 0 && static_cast<std::size_t>(cpu) < settled.core_of.size()
                       ? settled.core_of[static_cast<std::size_t>(cpu)] : -1;
        };
        // The caller on an isolated core that is not the table's first is on a core the table gives a worker.
        const bool moved = settled.valid && settled.active && here >= 0 && here < CPU_SETSIZE &&
                           CPU_ISSET(static_cast<std::size_t>(here), &isolated) && core(here) >= 0 &&
                           core(here) != core(settled.cpus.front());
        if (!settled.valid || settled.pid != set.pid || settled.fingerprint != set.fingerprint || moved) {
            settled.valid = settled.active = false;
            settled.width = 0;
            settled.pid = set.pid;
            settled.fingerprint = set.fingerprint;
            bool holds = false;
            for (int cpu = 0; cpu < CPU_SETSIZE && !holds; ++cpu) {
                const auto id = static_cast<std::size_t>(cpu);
                holds = CPU_ISSET(id, &set.mask) && CPU_ISSET(id, &isolated);
            }
            if (holds) {
                TeamCpus team = team_cpus();
                settled.cpus = std::move(team.cpus);
                settled.core_of = std::move(team.core_of);
                const std::size_t cores = settled.cpus.size();
                for (int cpu = 0; cpu < CPU_SETSIZE && cores != 0; ++cpu) {
                    if (CPU_ISSET(static_cast<std::size_t>(cpu), &set.mask) &&
                        std::find(settled.cpus.begin(), settled.cpus.begin() + static_cast<std::ptrdiff_t>(cores),
                                  cpu) == settled.cpus.begin() + static_cast<std::ptrdiff_t>(cores))
                        settled.cpus.push_back(cpu);
                }
                settled.active = cores != 0;
            }
            settled.valid = true;
        }
        if (!settled.active) return;
        const auto now = std::chrono::steady_clock::now();
        const int last = settled.width;
        settled.width = workers;
        if (workers <= last && now - settled.checked < std::chrono::milliseconds(100)) return;
        settled.checked = now;
        const int* cpus = settled.cpus.data();
        const int count = static_cast<int>(settled.cpus.size());
#pragma omp parallel num_threads(workers)
        {
            const int thread = omp_get_thread_num();
            if (thread > 0) settle_calling_thread(cpus[thread % count]);
        }
        settled_team_count.fetch_add(1, std::memory_order_relaxed);
    } catch (...) {
        settled.valid = false;
    }
#else
    (void)workers;
#endif
}

const std::vector<int>& bound_team_cpus() noexcept {
    static const std::vector<int> none;
#if defined(__linux__) && defined(_OPENMP)
    const omp_proc_bind_t bind = omp_get_proc_bind();
    if ((bind != omp_proc_bind_close && bind != omp_proc_bind_true) || omp_in_parallel()) return none;
    thread_local std::vector<int> cpus;
    thread_local int answered = -2;  // the caller place `cpus` was built for
    const int own = omp_get_place_num();
    const auto& set = current_cpu_set();
    thread_local unsigned long long affinity = 0;
    if (!set.valid) return none;
    if (own == answered && affinity == set.fingerprint) return cpus;
    cpus.clear();
    answered = -2;
    try {
        const PlaceCores& table = place_cores();
        const int count = omp_get_partition_num_places();
        if (table.places < 1 || count < 1) return none;
        std::vector<int> nums(static_cast<std::size_t>(count));
        omp_get_partition_place_nums(nums.data());
        const auto at = std::find(nums.begin(), nums.end(), own);
        const std::size_t first = at == nums.end() ? 0U : static_cast<std::size_t>(at - nums.begin());
        std::bitset<CPU_SETSIZE> listed;  // the cores already listed
        std::vector<int> siblings;        // places on a listed core, in order
        std::array<int, CPU_SETSIZE> ids{};
        for (std::size_t i = 0; i < nums.size(); ++i) {
            const int place = nums[(first + i) % nums.size()];
            const int procs = omp_get_place_num_procs(place);
            if (procs < 1 || procs > CPU_SETSIZE) return none;
            omp_get_place_proc_ids(place, ids.data());
            // A place can lose its first CPU, or every CPU, after the runtime builds the table.
            int cpu = CPU_SETSIZE;
            for (int j = 0; j < procs; ++j) {
                const int id = ids[static_cast<std::size_t>(j)];
                if (id >= 0 && id < cpu && CPU_ISSET(static_cast<std::size_t>(id), &set.mask)) cpu = id;
            }
            if (cpu == CPU_SETSIZE) continue;
            const short core = table.core_of[static_cast<std::size_t>(cpu)];
            if (core < 0) {
                cpus.clear();
                return none;
            }
            if (listed.test(static_cast<std::size_t>(core))) {
                siblings.push_back(cpu);
            } else {
                listed.set(static_cast<std::size_t>(core));
                cpus.push_back(cpu);
            }
        }
        cpus.insert(cpus.end(), siblings.begin(), siblings.end());
        answered = own;
        affinity = set.fingerprint;
        return cpus;
    } catch (...) {
        cpus.clear();
        return none;
    }
#else
    return none;
#endif
}

}  // namespace ldpc::runtime
