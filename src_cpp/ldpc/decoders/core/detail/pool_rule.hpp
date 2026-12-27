// pool_rule.hpp
//
// PoolRule: how many worker slots a decoder's pool keeps, and how many of them
// a call uses. Every owner of worker clones follows it.
//
// 1. The cap is frozen when the decoder is configured, from the CPUs the
//    process may run on (runtime::hardware_worker_budget()), and no call can
//    raise it. It does not read the OpenMP thread count.
// 2. The target of a call is the smallest of the cap, the resolved threads, the
//    CPUs available now and the active items (failed shots for a repair pool,
//    shots for a first stage). A narrower affinity at a later call lowers it.
// 3. Slots are only ever appended, up to the largest target seen. A smaller or
//    empty call releases nothing; only a new configuration and destruction do.
// 4. A call activates exactly its target. No loop may touch a slot beyond it,
//    so an unused clone can neither count nor answer.
//
// An owner with expensive slots also divides its byte budget by the size of a
// slot after its largest solve (limit_by_retained_byte_ceiling). That limit may
// be zero, and the owner then decodes on its own state without a clone.

#ifndef LDPC_DECODERS_CORE_DETAIL_POOL_RULE_HPP
#define LDPC_DECODERS_CORE_DETAIL_POOL_RULE_HPP

#include "../../../runtime/cpu_topology.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ldpc {
namespace detail {

inline size_t retained_ceiling_add(size_t lhs, size_t rhs) noexcept {
    const size_t limit = std::numeric_limits<size_t>::max();
    return rhs > limit - lhs ? limit : lhs + rhs;
}

inline size_t retained_ceiling_mul(size_t lhs, size_t rhs) noexcept {
    const size_t limit = std::numeric_limits<size_t>::max();
    return lhs != 0 && rhs > limit / lhs ? limit : lhs * rhs;
}

// The cap comes from runtime::hardware_worker_budget(): how many
// workers this hardware can run at once, which every pool cap in the library
// is frozen from.
//
// It never reads `omp_get_max_threads()`: runtime/cpu_topology.hpp reads the
// Linux process affinity and intersects usable OpenMP places; other platforms
// retain a conservative runtime/hardware fallback. The result is at least one.
class PoolRule {
public:
    // A pool whose cap is frozen at construction. Used as a default member
    // initialiser, so every constructor of an owning decoder (including the
    // clone and finaliser-clone tags) freezes the same cap without four
    // copies of the same line.
    static PoolRule with_cap(int cap) noexcept {
        PoolRule rule;
        rule.freeze_cap(cap);
        return rule;
    }

    // Freeze the cap. Called once, when the decoder is configured, from
    // runtime::hardware_worker_budget(), so a decoder can never retain more
    // clones than the machine can run at once, whatever a single call asks
    // for, and so no environment variable can move it.
    void freeze_cap(int cap) noexcept { cap_ = cap > 0 ? cap : 0; }
    int cap() const noexcept { return cap_; }

    // `resolved_threads` is the route's own rule. On the serial ensemble the
    // cross-shot SIMD teams (float, int16 and the int8 member-major batch) keep
    // an explicit request within the OpenMP limit
    // (horizontal_resolve_available_threads); the scalar per-shot loop and the
    // batch-one member team honour it above that limit.
    //
    // This call's target. `active_items` is the work this call actually has:
    // failed shots for a repair pool, shots for a stage-one pool. The cap is
    // frozen, while the native live budget is sampled per call so a later
    // taskset/cgroup/sched_setaffinity narrowing is respected.
    int target(size_t active_items, int resolved_threads) const noexcept {
        const int items =
            active_items >
                    static_cast<size_t>(std::numeric_limits<int>::max())
                ? std::numeric_limits<int>::max()
                : static_cast<int>(active_items);
        const int value = std::min({cap_, resolved_threads, items});
        return value > 1 ? std::min(value, runtime::hardware_worker_budget()) : std::max(0, value);
    }

    // Apply an internal retained-memory ceiling to a resolved target. The
    // caller supplies the complete high-water byte ceiling for one slot,
    // including inline object storage; zero describes a genuinely
    // allocation-free slot. This answer is invariant across calls and cannot
    // be invalidated by a later solve.
    static int limit_by_retained_byte_ceiling(
        int resolved_target,
        size_t byte_budget,
        size_t complete_slot_byte_ceiling) noexcept {
        if (resolved_target <= 0 || complete_slot_byte_ceiling == 0) {
            return std::max(0, resolved_target);
        }
        const size_t affordable =
            byte_budget / complete_slot_byte_ceiling;
        const size_t target = static_cast<size_t>(resolved_target);
        return static_cast<int>(std::min(target, affordable));
    }

    // Grow to `target` by appending, then activate exactly `target`.
    // `append_one(slot)` constructs the clone for one new slot; it is called
    // only for slots that do not exist yet, and never for a smaller call.
    //
    // Exception safety. `append_one` must be all-or-nothing for one slot
    // (every owner here reserves its parallel vectors before the first append,
    // so the pushes that finish a slot cannot reallocate and cannot throw)
    // and `constructed_` advances only after a slot has been completed. A
    // throw out of `append_one` therefore leaves the pool holding exactly
    // `constructed()` complete slots, every owner vector that length, and the
    // next call resuming the append from there. The partial growth is
    // kept, which is the grow-only rule applied to the
    // failure path: nothing that was successfully built is thrown away, and
    // nothing half-built is retained or reported.
    //
    // `active_` is the slots the last call actually used, and a call that
    // threw out of an append ran no worker at all. It is therefore cleared
    // at entry and the target published only after every append succeeded,
    // so a throw leaves `active()
    // == 0`.
    template <typename Append>
    int activate(int target, Append&& append_one) {
        active_ = 0;
        if (target > constructed_) {
            // Counted before the appends, so a call that grew the pool and
            // then threw is still visible in the growth history.
            ++growth_events_;
            while (constructed_ < target) {
                append_one(constructed_);
                ++constructed_;
            }
        }
        active_ = target;
        return target;
    }

    // A call with nothing to do activates nothing and retains everything.
    void deactivate() noexcept { active_ = 0; }

    // Configuration invalidation and destruction: the only two events that
    // may release a pool. The growth history is not reset: it is
    // a lifetime churn diagnostic, and a reconfiguration that rebuilds the
    // pool is exactly the kind of event it exists to make visible.
    void clear() noexcept {
        constructed_ = 0;
        active_ = 0;
    }

    // Retained clones. This is what `postprocess_pool_size()` reports.
    int constructed() const noexcept { return constructed_; }
    // Slots the last call actually used.
    int active() const noexcept { return active_; }
    // How many calls in this decoder's life appended to the pool. A call that
    // began appending and then threw counts too; see activate().
    uint64_t growth_events() const noexcept { return growth_events_; }

private:
    int cap_ = 0;
    int constructed_ = 0;
    int active_ = 0;
    uint64_t growth_events_ = 0;
};

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_DETAIL_POOL_RULE_HPP
