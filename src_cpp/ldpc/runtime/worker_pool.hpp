// worker_pool.hpp
//
// The worker slots that a decoder keeps between calls. Slots are only added,
// and a call uses the first ones up to its own count.
//
// - With the default budget a share of zero refuses new slots; the ones that
//   exist stay usable. An explicit budget is taken as it is.
// - A call that the budget narrows is described by TeamNarrowing, the one
//   record that every owner with a byte budget publishes.

#ifndef LDPC_RUNTIME_WORKER_POOL_HPP
#define LDPC_RUNTIME_WORKER_POOL_HPP

#include "cpu_topology.hpp"
#include "memory_budget.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ldpc::runtime {

// Compatibility floor and absolute ceiling of the width-scaled default.
// A live process memory share may narrow the floor. Nonzero per-pool overrides
// keep their existing verbatim meaning. Retained high-water ceilings remain
// shape/configuration bounds; current available memory is only an admission
// input and cannot shrink a ceiling below already-retained state.
inline constexpr std::size_t kExpensiveWorkerPoolBudgetBytes =
    std::size_t{256} << 20;
inline constexpr std::size_t kScaledExpensiveWorkerPoolBudgetCeilingBytes =
    std::size_t{12} << 30;

// Published when a pool admitted fewer clones than the call asked for because
// its byte budget could not price them. The environment cap and the item count
// clamp the target before this rule sees it, so this sentence is about the
// budget and nothing else.
inline constexpr const char* kExpensiveWorkerPoolBudgetDeclineReason =
    "the repair pool byte budget prices fewer clones than the call asked for";

// The narrowing record, one type for every byte-budgeted worker pool: a call
// whose budget admitted fewer workers than it asked for publishes the workers
// requested and admitted (counted as the call's team: an owner that works
// beside the slots counts once, and a pool whose every worker is a slot runs
// the caller alone on zero slots), one slot's complete price, the budget it
// was priced against and the decline reason above. `reason` is null on every
// other call, so a reader tests it and nothing else.
struct TeamNarrowing {
    int requested = 0, admitted = 0;
    std::size_t slot_bytes = 0, budget_bytes = 0;
    const char* reason = nullptr;
};

// The record of one admission: empty (`reason` null) unless `admitted` workers
// are fewer than `requested`.
inline TeamNarrowing team_narrowing(int requested, int admitted,
                                    std::size_t slot_bytes,
                                    std::size_t budget_bytes) noexcept {
    if (admitted >= requested) return {};
    return {requested, admitted, slot_bytes, budget_bytes,
            kExpensiveWorkerPoolBudgetDeclineReason};
}

// The configuration-only upper bound, independent of transient free memory.
// This is also what conservative complete retained-byte ceilings must price:
// future memory availability can increase and admit the remaining slots.
inline std::size_t scaled_expensive_worker_pool_budget(
    int target,
    std::size_t configured,
    std::size_t complete_slot_byte_ceiling) noexcept {
    if (configured != 0) {
        return configured;
    }
    const std::size_t clones =
        static_cast<std::size_t>(target > 0 ? target : 0);
    const std::size_t limit = std::numeric_limits<std::size_t>::max();
    const std::size_t scaled =
        (clones != 0 && complete_slot_byte_ceiling > limit / clones)
            ? limit
            : clones * complete_slot_byte_ceiling;
    if (scaled <= kExpensiveWorkerPoolBudgetBytes) {
        return kExpensiveWorkerPoolBudgetBytes;
    }
    return scaled < kScaledExpensiveWorkerPoolBudgetCeilingBytes
               ? scaled
               : kScaledExpensiveWorkerPoolBudgetCeilingBytes;
}

// Default admission is capped by the live process share; explicit per-pool
// budgets remain verbatim. The supplied snapshot overload is the deterministic
// policy seam used by pool tests and callers that already captured a budget.
inline std::size_t resolved_expensive_worker_pool_budget(
    int target, std::size_t configured, std::size_t complete_slot_byte_ceiling,
    const MemoryBudget& memory) noexcept {
    const auto scaled = scaled_expensive_worker_pool_budget(
        target, configured, complete_slot_byte_ceiling);
    return configured != 0 ? scaled : std::min(scaled, memory.share_bytes);
}

inline std::size_t resolved_expensive_worker_pool_budget(
    int target, std::size_t configured,
    std::size_t complete_slot_byte_ceiling) noexcept {
    if (configured != 0) return configured;
    return resolved_expensive_worker_pool_budget(
        target, configured, complete_slot_byte_ceiling, memory_budget());
}

// Rule supplies the shared cap/target/active-prefix policy. Keeping it a
// template parameter leaves this runtime owner independent of decoder-layer
// compatibility namespaces while allowing those seams to preserve their
// existing Rule type and diagnostics exactly.
template <typename Slot, typename Rule>
class WorkerPool {
public:
    WorkerPool()
        : rule_(Rule::with_cap(runtime::hardware_worker_budget())) {}

    // Internal deterministic-construction seam used by owners that already
    // froze an execution-resource snapshot and by the standalone state-machine
    // test. Public decoders continue to use the affinity-derived default.
    explicit WorkerPool(int frozen_cap)
        : rule_(Rule::with_cap(frozen_cap)) {}

    // Slots are transient: copies retain only the frozen configuration cap.
    WorkerPool(const WorkerPool& source) noexcept
        : rule_(Rule::with_cap(source.rule_.cap())) {}

    WorkerPool& operator=(const WorkerPool& source) noexcept {
        if (this != &source) {
            release_slots();
            rule_ = Rule::with_cap(source.rule_.cap());
        }
        return *this;
    }

    WorkerPool(WorkerPool&& source) noexcept
        : rule_(source.rule_), slots_(std::move(source.slots_)) {
        // A defaulted move leaves a scalar Rule untouched while moving the
        // slot vector away.  The source would then report constructed()>0 and
        // active()>0 despite owning no slots, making even its diagnostics
        // internally inconsistent.  Leave it as the same frozen
        // configuration with an empty transient pool, just like a copy.
        source.release_slots();
        source.rule_ = Rule::with_cap(source.rule_.cap());
    }

    WorkerPool& operator=(WorkerPool&& source) noexcept {
        if (this != &source) {
            release_slots();
            rule_ = source.rule_;
            slots_ = std::move(source.slots_);
            source.release_slots();
            source.rule_ = Rule::with_cap(source.rule_.cap());
        }
        return *this;
    }

    int target(std::size_t items, int resolved_threads) const noexcept {
        // Rule owns both the frozen construction cap and the per-call live
        // affinity clamp, so raw Rule owners and WorkerPool owners resolve
        // the same target.
        return rule_.target(items, resolved_threads);
    }

    template <typename Builder>
    int activate(int target, Builder&& build_one) {
        // Reserve before construction. A reserve or slot-constructor failure
        // preserves every complete retained slot and publishes active()==0.
        rule_.deactivate();
        slots_.reserve(static_cast<std::size_t>(target));
        return rule_.activate(target, [&](int slot) {
            std::unique_ptr<Slot> built = build_one(slot);
            slots_.push_back(std::move(built));
        });
    }

    // Activate a prefix admitted by a complete per-slot high-water ceiling.
    // `slot_heap_byte_ceiling` prices the owned Slot's retained allocations
    // after its largest supported solve; this owner also prices one pointer
    // table entry per slot. The target is therefore stable before/after solve,
    // and retained capacity stays grow-only with no measurement/discard churn.
    // A default budget reads live memory only when an append is possible.
    // Existing slots remain usable under a later smaller share: an ordinary
    // call never frees retained state, and querying /proc cannot enter a warm
    // decoding path. Explicit budgets retain their original prefix clamp.
    // `resolved_budget`, when given, receives the budget the admission priced
    // against (left untouched on the warm path, which prices nothing).
    template <typename Builder>
    int activate_with_resolved_budget(
        int target, std::size_t configured_budget,
        std::size_t slot_heap_byte_ceiling, Builder&& build_one,
        std::size_t* resolved_budget = nullptr) {
        target = std::max(0, target);
        if (configured_budget == 0 && target <= constructed()) {
            return activate(target, std::forward<Builder>(build_one));
        }
        const MemoryBudget memory = configured_budget == 0
                                        ? memory_budget() : MemoryBudget{};
        return activate_with_memory_budget(target, configured_budget,
                                            slot_heap_byte_ceiling, memory,
                                            std::forward<Builder>(build_one),
                                            resolved_budget);
    }

    // Same state transition with a caller-owned snapshot; no system reads.
    template <typename Builder>
    int activate_with_memory_budget(
        int target, std::size_t configured_budget,
        std::size_t slot_heap_byte_ceiling, const MemoryBudget& memory,
        Builder&& build_one, std::size_t* resolved_budget = nullptr) {
        target = std::max(0, target);
        const std::size_t complete =
            complete_slot_byte_ceiling(slot_heap_byte_ceiling);
        const std::size_t budget = resolved_expensive_worker_pool_budget(
            target, configured_budget, complete, memory);
        if (resolved_budget != nullptr) *resolved_budget = budget;
        // A live share of zero affords no new slot; a complete prefix already
        // retained stays usable.
        int admitted =
            Rule::limit_by_retained_byte_ceiling(target, budget, complete);
        if (configured_budget == 0) {
            admitted = std::min(target, std::max(constructed(), admitted));
        }
        return activate(admitted, std::forward<Builder>(build_one));
    }

    void deactivate() noexcept { rule_.deactivate(); }

    void clear() noexcept {
        // `clear` is reserved for configuration invalidation. Unlike a
        // smaller activation, it is a true purge: release both the slots and
        // the pointer table so retained-byte reporting falls back to zero.
        release_slots();
        rule_.clear();
    }

    int cap() const noexcept { return rule_.cap(); }
    int constructed() const noexcept { return rule_.constructed(); }
    int active() const noexcept { return rule_.active(); }
    std::uint64_t growth_events() const noexcept {
        return rule_.growth_events();
    }

    Slot& operator[](std::size_t slot) noexcept { return *slots_[slot]; }
    const Slot& operator[](std::size_t slot) const noexcept {
        return *slots_[slot];
    }

    // Borrowed ownership views for the few orchestration paths that
    // must iterate slots. `slots()` includes every retained
    // slot; `active_slots()` exposes only the prefix admitted for this call.
    // Neither accessor transfers ownership or permits changing the prefix.
    std::span<std::unique_ptr<Slot>> slots() noexcept {
        return {slots_.data(), slots_.size()};
    }
    std::span<const std::unique_ptr<Slot>> slots() const noexcept {
        return {slots_.data(), slots_.size()};
    }
    std::span<std::unique_ptr<Slot>> active_slots() noexcept {
        return {slots_.data(), static_cast<std::size_t>(active())};
    }
    std::span<const std::unique_ptr<Slot>> active_slots() const noexcept {
        return {slots_.data(), static_cast<std::size_t>(active())};
    }

    std::size_t pointer_storage_bytes() const noexcept {
        return slots_.capacity() * sizeof(std::unique_ptr<Slot>);
    }

    // Actual bytes owned exclusively by this pool: pointer-table capacity,
    // every separately allocated Slot object, and each slot's reported heap
    // retention. Shared immutable decoder state remains the owner's concern.
    // Keeping this sum here prevents every decoder family from forgetting the
    // out-of-line Slot allocation or reimplementing saturating arithmetic.
    std::size_t retained_bytes() const noexcept {
        std::size_t bytes = pointer_storage_bytes();
        for (const auto& slot : slots_) {
            bytes = saturating_add(bytes, sizeof(Slot));
            bytes = saturating_add(bytes, slot->retained_bytes());
        }
        return bytes;
    }

    std::size_t pointer_table_byte_ceiling() const noexcept {
        return saturating_mul(static_cast<std::size_t>(cap()),
                              sizeof(std::unique_ptr<Slot>));
    }

    std::size_t total_retained_byte_ceiling(
        std::size_t owner_ceiling,
        std::size_t per_slot_ceiling) const noexcept {
        return saturating_add(
            saturating_add(owner_ceiling, pointer_table_byte_ceiling()),
            saturating_mul(static_cast<std::size_t>(cap()),
                           per_slot_ceiling));
    }

    // Complete lifetime ceiling: use the configured scaled upper bound, never
    // the memory free at the call. A tighter live share can restrict new admission but
    // cannot make already-retained slots disappear from accounting.
    std::size_t budgeted_total_retained_byte_ceiling_resolved(
        std::size_t owner_ceiling,
        std::size_t configured_budget,
        std::size_t slot_heap_byte_ceiling) const noexcept {
        const std::size_t complete =
            complete_slot_byte_ceiling(slot_heap_byte_ceiling);
        const std::size_t budget = scaled_expensive_worker_pool_budget(
            cap(), configured_budget, complete);
        const std::size_t slots = static_cast<std::size_t>(
            Rule::limit_by_retained_byte_ceiling(cap(), budget, complete));
        return saturating_add(owner_ceiling,
                              saturating_mul(slots, complete));
    }

    // What that admission would answer, so an owner can publish the width its
    // budget affords without building anything. A caller-owned snapshot also
    // supplies the deterministic diagnostic seam without system reads.
    int resolved_budget_slot_cap(
        std::size_t configured_budget,
        std::size_t slot_heap_byte_ceiling,
        const MemoryBudget& memory) const noexcept {
        const std::size_t complete =
            complete_slot_byte_ceiling(slot_heap_byte_ceiling);
        const std::size_t budget = resolved_expensive_worker_pool_budget(
            cap(), configured_budget, complete, memory);
        const int admitted =
            Rule::limit_by_retained_byte_ceiling(cap(), budget, complete);
        return configured_budget == 0 ? std::max(constructed(), admitted)
                                       : admitted;
    }

    int resolved_budget_slot_cap(
        std::size_t configured_budget,
        std::size_t slot_heap_byte_ceiling) const noexcept {
        const MemoryBudget memory = configured_budget == 0
                                        ? memory_budget() : MemoryBudget{};
        return resolved_budget_slot_cap(configured_budget,
                                        slot_heap_byte_ceiling, memory);
    }

    // One slot's complete price, what the budget is divided by: its heap
    // ceiling, the inline slot and its owning pointer.
    static std::size_t complete_slot_byte_ceiling(
        std::size_t slot_heap_byte_ceiling) noexcept {
        return saturating_add(
            saturating_add(slot_heap_byte_ceiling, sizeof(Slot)),
            sizeof(std::unique_ptr<Slot>));
    }

private:
    void release_slots() noexcept {
        std::vector<std::unique_ptr<Slot>> empty;
        slots_.swap(empty);
    }

    static std::size_t saturating_add(std::size_t lhs,
                                      std::size_t rhs) noexcept {
        const std::size_t limit = std::numeric_limits<std::size_t>::max();
        return rhs > limit - lhs ? limit : lhs + rhs;
    }

    static std::size_t saturating_mul(std::size_t lhs,
                                      std::size_t rhs) noexcept {
        const std::size_t limit = std::numeric_limits<std::size_t>::max();
        return lhs != 0 && rhs > limit / lhs ? limit : lhs * rhs;
    }

    Rule rule_;
    std::vector<std::unique_ptr<Slot>> slots_;
};

}  // namespace ldpc::runtime

#endif  // LDPC_RUNTIME_WORKER_POOL_HPP
