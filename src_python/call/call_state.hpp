// call/call_state.hpp
//
// Provide per-owner call locks, fork-safe mutex abandonment and CUDA window
// lease guards for the central, sector, window and CUDA bindings.
//
// Construct OwnerCall and CudaCallGuard only while holding the GIL. The
// pthread_atfork child handler abandons in-flight mutex slots without freeing
// or destroying them. New Python-bound native classes that release the GIL can
// use OwnerCall and CudaCallGuard directly.
#pragma once

#include <nanobind/nanobind.h>
#include "array_output.hpp"
#include "gil_release.hpp"
#include "numpy_rows.hpp"
#include "ldpc/runtime/cpu_topology.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif

namespace ldpc_py {

// Per-owner call lock for CPU bindings. Native C++ decoder types have no
// binding member for a mutex, so a slot table maps each active owner's address
// to one. Construct `OwnerCall` with the GIL held, since the slot table is
// accessed only under the GIL. `released(f)` releases the GIL, locks the
// owner's mutex and opens a `runtime::CallBudgetScope` (reading the CPU budget
// once), so calls, setters and read-backs waiting on a busy owner leave other
// Python threads running. `f` uses C++ state or takes the GIL briefly, and no
// thread waits for this mutex with the GIL held. Idle slots are reused,
// bounding the table by the peak number of concurrent calls.
//
// After a fork, only the forking thread runs in the child. A slot active in
// another thread keeps a mutex no thread will unlock, a count no call will
// decrement and an owner whose state may be half written. The fork handler,
// registered on first use (`persistent_team.hpp`'s fork-epoch pattern),
// abandons every slot without destroying it, because a held mutex must not be
// destroyed. Idle owners take a fresh slot on their next call, while active
// owners are poisoned so later calls raise `kForkPoisonedMessage`. Through
// `fork_hook` below, the child takes a reference to each poisoned owner before
// Python code runs, keeping it alive until exit so no new decoder reuses its
// address. An owner with no Python lookup (such as an inner decoder locked
// only by address in a window or stream) stays poisoned by address.
inline constexpr const char* kForkPoisonedMessage =
    "this decoder was in use by another thread when the process forked; construct a new decoder in the child, "
    "or use the 'spawn'/'forkserver' start method";

class OwnerCall {
    using Finder = nanobind::object (*)(const void*) noexcept;
    struct Slot {
        const void* owner = nullptr;
        std::size_t users = 0;
        Finder find = nullptr;  // looks up the Python wrapper for typed owners
        std::mutex mutex;
    };
    struct Poisoned {
        const void* owner;
        Finder find;
        nanobind::object held;
    };
    // Never freed, as a thread may hold a slot mutex at process exit.
    static std::vector<std::unique_ptr<Slot>>& table() {
        static auto* slots = new std::vector<std::unique_ptr<Slot>>();
        return *slots;
    }
    static std::vector<std::unique_ptr<Slot>>& slots() {
#if defined(__unix__) || defined(__APPLE__)
        static const int registered = pthread_atfork(nullptr, nullptr, &OwnerCall::after_fork_in_child);
        (void)registered;  // without the handler a child waits on a busy owner
#endif
        return table();
    }
    // Never destroyed, so no destructor drops Python references after
    // interpreter finalisation.
    static std::vector<Poisoned>& poisoned() {
        static auto* owners = new std::vector<Poisoned>();
        return *owners;
    }
    static bool& unresolved() {
        static bool pending = false;
        return pending;
    }
    template <class T>
    static nanobind::object find_owner(const void* owner) noexcept {
        return nanobind::find(*static_cast<const T*>(owner));
    }
    // Run in the child after fork on only the forking thread, before Python
    // state is ready. Allocates nothing because the parent reserves space in
    // `poisoned()` as the slot table grows.
    static void after_fork_in_child() noexcept {
        for (auto& slot : table()) {
            if (slot->users) {
                poisoned().push_back({slot->owner, slot->find, {}});
                unresolved() = true;
            }
            (void)slot.release();
        }
        table().clear();
    }
    Slot* slot_ = nullptr;

public:
    // Take Python references to poisoned owners under the GIL, either from
    // the child's at-fork hook or on the first call if no Python hook ran.
    static void resolve_fork_poison() noexcept {
        if (!unresolved()) return;
        unresolved() = false;
        for (auto& entry : poisoned())
            if (entry.find && !entry.held.is_valid()) {
                entry.held = entry.find(entry.owner);
                if (PyErr_Occurred()) PyErr_Clear();
            }
    }
    template <class T>
    explicit OwnerCall(const T* owner) : OwnerCall(static_cast<const void*>(owner), &find_owner<T>) {}
    explicit OwnerCall(const void* owner, Finder find = nullptr) {
        resolve_fork_poison();
        for (const auto& entry : poisoned())
            if (entry.owner == owner) throw std::runtime_error(kForkPoisonedMessage);
        Slot* idle = nullptr;
        for (const auto& slot : slots()) {
            if (slot->users && slot->owner == owner) { slot_ = slot.get(); break; }
            if (!slot->users && !idle) idle = slot.get();
        }
        if (!slot_) {
            if (!idle) {
                idle = slots().emplace_back(std::make_unique<Slot>()).get();
                // Reserve room for every slot so the fork handler never
                // allocates.
                poisoned().reserve(poisoned().size() + table().size());
            }
            idle->owner = owner;
            idle->find = find;
            slot_ = idle;
        } else if (find) {
            slot_->find = find;
        }
        ++slot_->users;
    }
    OwnerCall(const OwnerCall&) = delete;
    OwnerCall& operator=(const OwnerCall&) = delete;
    ~OwnerCall() { --slot_->users; }

    template <class F>
    decltype(auto) released(F&& f) {
        GilRelease release;
        const std::lock_guard<std::mutex> lock(slot_->mutex);
        const ldpc::runtime::CallBudgetScope budget;
        return std::forward<F>(f)();
    }
    // Run `f` with both the owner's mutex and the GIL held, for read-backs
    // that build Python objects from state modified by calls or setters.
    // Acquire the mutex with the GIL released so no thread waits for it
    // while holding the GIL.
    template <class F>
    decltype(auto) held(F&& f) {
        std::unique_lock<std::mutex> lock(slot_->mutex, std::defer_lock);
        {
            GilRelease release;
            lock.lock();
        }
        return std::forward<F>(f)();
    }
    std::mutex& mutex() const noexcept { return slot_->mutex; }
};

// Register the Python at-fork hook once, when an extension module that includes
// this header is imported. Python runs it in a forked child before user code,
// so poisoned owners are retained before any reference to them can be dropped.
inline void fork_hook() {
    const nanobind::module_ os = nanobind::module_::import_("os");
    if (nanobind::hasattr(os, "register_at_fork"))
        os.attr("register_at_fork")(nanobind::arg("after_in_child") =
                                        nanobind::cpp_function([] { OwnerCall::resolve_fork_poison(); }));
}

// Sort and deduplicate owner addresses once when a composite is built.
inline void distinct_owners(std::vector<const void*>& owners) {
    std::sort(owners.begin(), owners.end());
    owners.erase(std::unique(owners.begin(), owners.end()), owners.end());
}

// Run `f` for a window or stream with the GIL released while holding the call
// lock of each inner CPU owner in `owners` (`distinct_owners` address order).
// Direct calls on an inner wait for the composite, and composites sharing
// inners cannot deadlock. Up to eight owners (one for a whole-matrix plan's
// identity window) use stack storage without allocating. Call under the GIL.
template <class F>
decltype(auto) lock_all(const std::vector<const void*>& owners, F&& f) {
    if (owners.size() == 1) return OwnerCall(owners.front()).released(std::forward<F>(f));
    // Store up to eight locks on the stack, and larger counts on the heap.
    constexpr std::size_t kInlineOwners = 8;
    if (owners.size() <= kInlineOwners) {
        std::optional<OwnerCall> calls[kInlineOwners];
        for (std::size_t i = 0; i < owners.size(); ++i) calls[i].emplace(owners[i]);
        GilRelease release;
        std::unique_lock<std::mutex> locks[kInlineOwners];
        for (std::size_t i = 0; i < owners.size(); ++i) locks[i] = std::unique_lock<std::mutex>(calls[i]->mutex());
        const ldpc::runtime::CallBudgetScope budget;
        return std::forward<F>(f)();
    }
    std::vector<std::unique_ptr<OwnerCall>> calls;
    for (const void* owner : owners) calls.push_back(std::make_unique<OwnerCall>(owner));
    GilRelease release;
    std::vector<std::unique_lock<std::mutex>> locks;
    for (const auto& call : calls) locks.emplace_back(call->mutex());
    const ldpc::runtime::CallBudgetScope budget;
    return std::forward<F>(f)();
}

// Run a single-shot decode `row()` inside `call` with the GIL released and the
// owner's call lock held. Copy the output row before releasing the lock, using
// stack storage for short rows and an adopted output buffer for longer ones.
template <class Call, class Row>
ByteRow row_of_call(Call&& call, Row&& row) {
    std::uint8_t short_row[256];
    OutputBuf<std::uint8_t> storage;
    std::size_t count = 0;
    std::forward<Call>(call)([&] {
        const std::vector<std::uint8_t>& values = std::forward<Row>(row)();
        count = values.size();
        if (count > sizeof(short_row) || !numpy_rows.ready()) storage = alloc_output<std::uint8_t>(count);
        std::copy(values.begin(), values.end(), storage ? storage.get() : short_row);
    });
    if (!storage) return {numpy_rows.output<std::uint8_t>(short_row, {count})};
    return adopt_row(std::move(storage), count);
}
template <class T, class Row>
ByteRow released_row(const T* owner, Row&& row) {
    return row_of_call([&](auto&& decode) { OwnerCall(owner).released(decode); }, std::forward<Row>(row));
}

// Wrap a member function to run under its owner's call lock with the GIL
// released, used for setters. `Self` is the bound type.
template <class Self, class R, class C, class... A>
auto locked(R (C::*method)(A...)) {
    return [method](Self& self, A... args) -> R {
        return OwnerCall(&self).released([&]() -> R { return (self.*method)(std::forward<A>(args)...); });
    };
}
template <class Self, class R, class C, class... A>
auto locked(R (C::*method)(A...) noexcept) {
    return [method](Self& self, A... args) -> R {
        return OwnerCall(&self).released([&]() -> R { return (self.*method)(std::forward<A>(args)...); });
    };
}

// Copy mutable owner state (such as `iter`, a vector, a record or worker-pool
// counts) under the owner's call lock. Any unlocked read would race with a
// concurrent writer running without the GIL.
template <class Self, class R, class C>
auto locked_copy(R (C::*getter)() const) {
    return [getter](const Self& self) -> std::decay_t<R> {
        return OwnerCall(&self).released([&]() -> std::decay_t<R> { return (self.*getter)(); });
    };
}
template <class Self, class R, class C>
auto locked_copy(R (C::*getter)() const noexcept) {
    return [getter](const Self& self) -> std::decay_t<R> {
        return OwnerCall(&self).released([&]() -> std::decay_t<R> { return (self.*getter)(); });
    };
}

// Access only under the GIL. A call stays busy across GIL release and result
// publication, and a window lease prevents engine replacement. CPU window and
// stream owners share this guard, and `cpu_owner` selects their error message.
struct CudaCallState {
    bool busy = false;
    bool cpu_owner = false;
    std::size_t window_borrows = 0;
    void require_idle() const {
        if (busy) throw std::runtime_error(cpu_owner ? "decoder is already in use"
                                                     : "CUDA decoder is already in use");
    }
    void require_unborrowed() const {
        if (window_borrows)
            throw std::runtime_error("CUDA channel cannot change while borrowed by a window");
    }
};

struct CudaWindowLease {
    std::shared_ptr<CudaCallState> state;
    explicit CudaWindowLease(std::shared_ptr<CudaCallState> value) : state(std::move(value)) {
        state->require_idle();
        ++state->window_borrows;
    }
    CudaWindowLease(const CudaWindowLease&) = delete;
    CudaWindowLease& operator=(const CudaWindowLease&) = delete;
    CudaWindowLease(CudaWindowLease&&) noexcept = default;
    CudaWindowLease& operator=(CudaWindowLease&&) = delete;
    ~CudaWindowLease() { if (state) --state->window_borrows; }
};

class CudaCallGuard {
    CudaCallState* state_;
    const std::vector<CudaWindowLease>* inners_;
public:
    explicit CudaCallGuard(CudaCallState* state,
                           const std::vector<CudaWindowLease>* inners = nullptr)
        : state_(state), inners_(inners) {
        if (!state_) return;
        state_->require_idle();
        // Check every distinct inner before changing any state. No Python or
        // native call can intervene under the GIL, so failure needs no rollback.
        if (inners_) for (const auto& inner : *inners_) inner.state->require_idle();
        state_->busy = true;
        if (inners_) for (const auto& inner : *inners_) inner.state->busy = true;
    }
    CudaCallGuard(const CudaCallGuard&) = delete;
    CudaCallGuard& operator=(const CudaCallGuard&) = delete;
    ~CudaCallGuard() {
        if (!state_) return;
        if (inners_) for (const auto& inner : *inners_) inner.state->busy = false;
        state_->busy = false;
    }
};

} // namespace ldpc_py
