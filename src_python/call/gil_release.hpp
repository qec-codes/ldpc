// call/gil_release.hpp
//
// GilRelease releases the GIL while a binding decodes. GilAcquire takes it back inside that scope.
//
// Constraint: Before Python 3.14, CPython calls pthread_exit when a thread requests the GIL from a finalised
// interpreter. glibc then unwinds the stack, which aborts the process if it exits a destructor or a noexcept
// function. A thread still running at shutdown therefore waits here until the process exits, as Python 3.14 and
// later do.
#pragma once

#include <nanobind/nanobind.h>

#if defined(__GLIBC__) && PY_VERSION_HEX < 0x030E0000
#include <unistd.h>
#define LDPC_THREAD_WAITS_AT_EXIT 1
#else
#define LDPC_THREAD_WAITS_AT_EXIT 0
#endif

namespace ldpc_py {

// `ask` takes the GIL. A thread that does not get it blocks in the destructor of `wait` during stack unwinding.
// Catching the unwind would abort the process when another exception is active, and GCC may skip the destructor of a
// local object in a noexcept function, so `take_gil` is a separate function and is not inlined.
#if LDPC_THREAD_WAITS_AT_EXIT
template <class Ask>
[[gnu::noinline]] void take_gil(Ask&& ask) {
    struct Wait {
        bool taken = false;
        ~Wait() {
            while (!taken) pause();
        }
    } wait;
    ask();
    wait.taken = true;
}
#else
template <class Ask>
void take_gil(Ask&& ask) {
    ask();
}
#endif

class GilRelease {
    PyThreadState* const state_ = PyEval_SaveThread();

public:
    GilRelease() = default;
    GilRelease(const GilRelease&) = delete;
    GilRelease& operator=(const GilRelease&) = delete;
    ~GilRelease() { take_gil([this] { PyEval_RestoreThread(state_); }); }
};

class GilAcquire {
    PyGILState_STATE state_;

public:
    GilAcquire() { take_gil([this] { state_ = PyGILState_Ensure(); }); }
    GilAcquire(const GilAcquire&) = delete;
    GilAcquire& operator=(const GilAcquire&) = delete;
    ~GilAcquire() { PyGILState_Release(state_); }
};

}  // namespace ldpc_py
