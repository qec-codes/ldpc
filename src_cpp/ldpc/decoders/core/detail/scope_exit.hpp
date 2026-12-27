// scope_exit.hpp
//
// ScopeExit runs a callable when its scope ends, normally or by an exception,
// unless it was released. The batch scatter and the pipelines use it for their
// clean-up. The destructor is noexcept, so the callable must not throw.

#ifndef LDPC_DECODERS_CORE_DETAIL_SCOPE_EXIT_HPP
#define LDPC_DECODERS_CORE_DETAIL_SCOPE_EXIT_HPP

#include <utility>

namespace ldpc {
namespace detail {

template <typename F>
class ScopeExit {
public:
    explicit ScopeExit(F function) : function_(std::move(function)) {}
    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    ~ScopeExit() noexcept {
        if (active_) {
            function_();
        }
    }
    void release() noexcept { active_ = false; }

private:
    F function_;
    bool active_ = true;
};

template <typename F>
ScopeExit(F) -> ScopeExit<F>;

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_DETAIL_SCOPE_EXIT_HPP
