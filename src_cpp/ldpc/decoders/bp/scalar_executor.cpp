// scalar_executor.cpp
//
// The scalar BP helpers that must exist once, compiled for the baseline
// instruction set: the functions that grow the workspace and the
// serial-vertical iteration of one shot. The other scalar hot loops stay in
// headers, so that each caller inlines them.
//
// Objects compiled for AVX2 or AVX-512 call these helpers too. If one of them
// emitted its own copy under the same symbol, the linker could give the
// baseline code a function that the host cannot run.

#include "cpu/simd/bp_simd_engine.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ldpc::bpsimd {

template <typename T>
void ScalarWorkspace<T>::ensure(int bit_count, int check_count, int edge_count,
                                bool packed) {
    if (static_cast<int>(dl.size()) < bit_count) {
        dl.resize(static_cast<std::size_t>(bit_count));
        dl_b.resize(static_cast<std::size_t>(bit_count));
    }
    if (static_cast<int>(cb.size()) < edge_count) {
        cb.resize(static_cast<std::size_t>(edge_count));
        sign_scratch.resize(static_cast<std::size_t>(edge_count));
    }
    if (packed && static_cast<int>(synd_expand.size()) < check_count) {
        synd_expand.resize(static_cast<std::size_t>(check_count));
    }
}

template void ScalarWorkspace<float>::ensure(int, int, int, bool);
template void ScalarWorkspace<double>::ensure(int, int, int, bool);
template void ScalarWorkspace<std::int8_t>::ensure(int, int, int, bool);
template void ScalarWorkspace<std::int16_t>::ensure(int, int, int, bool);

template <typename T>
bool vertical_iteration(const VerticalState<T, OneLane<T>>& state, const VerticalRule<T>& rule, bool sticky,
                        ColumnHook hook) {
    const auto run = [&](auto visited) {
        if constexpr (std::is_same_v<T, std::int8_t>) {
            if (sticky) {
                return rule.transform ? vertical_sweeps<true, true>(state, rule, visited)
                                      : vertical_sweeps<false, true>(state, rule, visited);
            }
        }
        return rule.transform ? vertical_sweeps<true, false>(state, rule, visited)
                              : vertical_sweeps<false, false>(state, rule, visited);
    };
    if (hook.call != nullptr) {
        return run([hook](int step, int column) { return hook.call(hook.context, step, column); });
    }
    return run([](int, int) { return false; });
}

template bool vertical_iteration(const VerticalState<float, OneLane<float>>&, const VerticalRule<float>&, bool,
                                 ColumnHook);
template bool vertical_iteration(const VerticalState<double, OneLane<double>>&, const VerticalRule<double>&, bool,
                                 ColumnHook);
template bool vertical_iteration(const VerticalState<std::int16_t, OneLane<std::int16_t>>&,
                                 const VerticalRule<std::int16_t>&, bool, ColumnHook);
template bool vertical_iteration(const VerticalState<std::int8_t, OneLane<std::int8_t>>&,
                                 const VerticalRule<std::int8_t>&, bool, ColumnHook);

}  // namespace ldpc::bpsimd
