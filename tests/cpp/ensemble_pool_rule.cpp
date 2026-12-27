// ensemble_pool_rule.cpp
//
// The pool rule's own state machine, checked at the class boundary where the
// Python pool tests cannot reach: `tests/ensembles/test_ensemble_pool_rule.py` drives
// the rule through the LSD and OSD pipelines, whose clone constructors do not
// throw on demand, so the exception path of `PoolRule::activate` is covered
// here alone.
//
// Band A: the gate sequence. Calls whose targets are 1, 8, 1, 0, 8 must
// construct +1, +7, 0, 0, 0 slots, activate 1, 8, 1, 0, 8, and count exactly
// two growth events; the target is min(cap, threads, CPU budget, items).
//
// Band B: a throwing append. A call that begins appending and throws
// leaves the pool holding exactly the complete slots (constructed() counts
// them), counts the growth event, and reports zero active slots: the call
// ran no worker, so the previous call's `active()` must not survive it. The
// next successful call resumes the append from the retained prefix.
//
// Band C: deactivate / clear. `deactivate()` keeps everything and uses
// nothing; `clear()` releases the slots and keeps the growth history.
//
// Exit codes: 0 pass, 1 fail. No AVX2 or OpenMP requirement, so this suite
// never reports the repository's clean-skip status 77.

#include "support/check.hpp"

#include "ldpc/decoders/core/detail/pool_rule.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using ldpc_test::expect, ldpc_test::finish;

namespace {

using ldpc::detail::PoolRule;


void expect_state(const PoolRule& rule, int constructed, int active,
                  std::uint64_t growth, const std::string& where) {
    expect(rule.constructed() == constructed,
           where + ": constructed=" + std::to_string(rule.constructed()) +
               " expected " + std::to_string(constructed));
    expect(rule.active() == active,
           where + ": active=" + std::to_string(rule.active()) +
               " expected " + std::to_string(active));
    expect(rule.growth_events() == growth,
           where + ": growth_events=" +
               std::to_string(rule.growth_events()) + " expected " +
               std::to_string(growth));
}

// The owner's side of the contract: one vector per slot, appended only when a
// slot completes, so its length must always equal `constructed()`.
struct Owner {
    std::vector<int> slots;
    int append(int slot) {
        slots.push_back(slot);
        return slot;
    }
};

void band_a_gate_sequence() {
    PoolRule rule = PoolRule::with_cap(8);
    // `target()` is min(cap, resolved_threads, live affinity budget, items),
    // and the third term is deliberately sampled per call so a later taskset
    // or cgroup narrowing is respected. The expectations are written against
    // the budget the rule itself consults, so every term of the arithmetic is
    // pinned exactly on a machine of any size.
    const int budget = ldpc::runtime::hardware_worker_budget();
    const int eight = budget < 8 ? budget : 8;
    const int three = budget < 3 ? budget : 3;
    expect(rule.cap() == 8, "band A: cap");
    expect(rule.target(1, 8) == 1, "band A: target(1, 8)");
    expect(rule.target(8, 8) == eight, "band A: target(8, 8)");
    expect(rule.target(64, 8) == eight, "band A: target is capped");
    expect(rule.target(64, 3) == three, "band A: target follows threads");
    expect(rule.target(0, 8) == 0, "band A: target(0, 8)");
    expect(rule.target(5, 0) == 0, "band A: target with zero threads");
    expect(PoolRule::with_cap(-3).cap() == 0, "band A: negative cap is 0");

    Owner owner;
    const auto append = [&](int slot) { owner.append(slot); };
    const int targets[] = {1, 8, 1, 0, 8};
    const int constructed[] = {1, 8, 8, 8, 8};
    const std::uint64_t growth[] = {1, 2, 2, 2, 2};
    for (int call = 0; call < 5; ++call) {
        const int used = rule.activate(targets[call], append);
        expect(used == targets[call],
               "band A: activate returns its target on call " +
                   std::to_string(call));
        expect_state(rule, constructed[call], targets[call], growth[call],
                     "band A call " + std::to_string(call));
        expect(static_cast<int>(owner.slots.size()) == rule.constructed(),
               "band A: owner vector length tracks constructed()");
    }
    for (int slot = 0; slot < 8; ++slot) {
        expect(owner.slots[static_cast<std::size_t>(slot)] == slot,
               "band A: slots are appended in order");
    }
}

void band_b_throwing_append() {
    PoolRule rule = PoolRule::with_cap(8);
    Owner owner;
    const auto append = [&](int slot) { owner.append(slot); };
    rule.activate(1, append);
    expect_state(rule, 1, 1, 1, "band B after the first call");

    // The second call wants four slots and the append of slot 2 throws: slot
    // 1 is complete, slot 2 was never pushed, and the call ran no worker.
    bool thrown = false;
    try {
        rule.activate(4, [&](int slot) {
            if (slot == 2) {
                throw std::runtime_error("clone construction failed");
            }
            owner.append(slot);
        });
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    expect(thrown, "band B: the append exception propagates");
    expect_state(rule, 2, 0, 2, "band B after the throwing call");
    expect(owner.slots.size() == 2U,
           "band B: the owner holds exactly the complete slots");

    // The next call resumes from the retained prefix: slots 2 and 3 are
    // appended, nothing is rebuilt, and the growth history counts it.
    const int used = rule.activate(4, append);
    expect(used == 4, "band B: the resumed call activates its target");
    expect_state(rule, 4, 4, 3, "band B after the resumed call");
    expect(owner.slots.size() == 4U, "band B: the resumed call appended two");
    expect(owner.slots[2] == 2 && owner.slots[3] == 3,
           "band B: the resumed call appended slots 2 and 3");

    // A throw on the first append of a call that had a previous activation:
    // constructed unchanged, active cleared, growth counted.
    thrown = false;
    try {
        rule.activate(6, [&](int) {
            throw std::runtime_error("clone construction failed");
        });
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    expect(thrown, "band B: the first-append exception propagates");
    expect_state(rule, 4, 0, 4, "band B after the first-append throw");

    // A smaller call after the throw needs no append and cannot throw; it
    // activates exactly its own prefix.
    expect(rule.activate(3, append) == 3, "band B: smaller call after throw");
    expect_state(rule, 4, 3, 4, "band B after the smaller call");
}

void band_c_deactivate_and_clear() {
    PoolRule rule = PoolRule::with_cap(4);
    Owner owner;
    const auto append = [&](int slot) { owner.append(slot); };
    rule.activate(4, append);
    expect_state(rule, 4, 4, 1, "band C after growth");

    rule.deactivate();
    expect_state(rule, 4, 0, 1, "band C after deactivate");

    rule.clear();
    expect_state(rule, 0, 0, 1, "band C after clear");

    // Regrowth after a clear is a new growth event on an empty pool.
    owner.slots.clear();
    rule.activate(2, append);
    expect_state(rule, 2, 2, 2, "band C after regrowth");
    expect(owner.slots.size() == 2U, "band C: regrowth appended two");
}

}  // namespace

int main() {
    band_a_gate_sequence();
    band_b_throwing_append();
    band_c_deactivate_and_clear();

    return finish();
}
