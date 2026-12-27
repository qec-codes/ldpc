// smt_worker_rule.hpp
//
// Decides whether a team runs two workers on one physical core. The teams that
// share the shots of a batch call smt_worker_count() in the serial ensemble and
// the sector decoder; the path team of one shot, BP, the repair pipelines and
// the windows take one_worker_a_core().
//
// The rule only ever lowers a request. To use it, an owner states the bytes its
// worker keeps hot and reports the count that ran through its own counters; it
// derives no second budget.
#ifndef LDPC_DECODERS_CORE_DETAIL_SMT_WORKER_RULE_HPP
#define LDPC_DECODERS_CORE_DETAIL_SMT_WORKER_RULE_HPP

#include "../../../runtime/cpu_topology.hpp"

#include <algorithm>
#include <cstddef>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc::detail {

// One worker a core, for a team with no hot-state price. It reads the process's
// physical cores alone, so an explicit request keeps bypassing the OpenMP thread
// count (batch_detail::resolve_thread_count()); a request within the cores, and
// a host whose topology is unknown, stay as asked.
inline int one_worker_a_core(int requested) noexcept {
    if (requested <= 1) {
        return requested;
    }
    const int cores = runtime::physical_core_budget();
    return cores > 0 && requested > cores ? cores : requested;
}

// The threads one shot's paths may run on at once (decoders/core/path_capacity.hpp, the "threads" unit): one a
// physical core of the process's affinity, the logical CPUs where the topology is unknown. An owner's configuration
// record reads it; its teams keep their own width rules.
inline int path_thread_capacity() noexcept {
    const auto budget = runtime::cpu_budget();
    return budget.physical_cores > 0 ? std::min(budget.physical_cores, budget.recommended_workers)
                                     : budget.recommended_workers;
}

// A team never has more workers than OpenMP grants. Beyond the physical cores
// of the process's affinity (no bound where the topology is unknown) it keeps
// the SMT siblings only while the `worker_hot_bytes` of every worker fit its
// share of the L3 domain. Two workers on one core hide each other's L3 latency
// while the domain holds the state of all of them, and double the DRAM traffic
// once it does not. Zero bytes means unknown and gives one worker a core.
inline int smt_worker_count(int requested, [[maybe_unused]] std::size_t worker_hot_bytes) noexcept {
    int threads = requested > 1 ? requested : 1;
#if defined(_OPENMP) && !defined(LDPC_TSAN_STD_THREADS)
    const int runtime_max = omp_get_max_threads();
    threads = threads < runtime_max ? threads : runtime_max;
    if (threads <= 1) return 1;
    const int cores = runtime::physical_core_budget();
    if (cores > 0 && threads > cores) {
        const std::size_t l3 = runtime::reported_l3_cache_bytes();
        const std::size_t domain = runtime::workers_per_l3_domain(static_cast<std::size_t>(threads));
        const bool siblings_fit =
            worker_hot_bytes != 0 && l3 != 0 && worker_hot_bytes <= l3 / std::max<std::size_t>(domain, 1);
        threads = siblings_fit ? threads : cores;
    }
#elif !defined(LDPC_TSAN_STD_THREADS)
    threads = 1;
#endif
    return threads;
}

}  // namespace ldpc::detail

#endif  // LDPC_DECODERS_CORE_DETAIL_SMT_WORKER_RULE_HPP
