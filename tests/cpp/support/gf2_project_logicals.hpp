// gf2_project_logicals.hpp
//
// The reference oracles' logical projection: a packed correction through
// packed logical-observable rows, one parity bit per row. The library projects
// through compute_logical_observables_into (decoders/core/logical_observables.hpp);
// only the OSD-0 and LSD-0 reference oracles project packed words, so the helper
// lives beside them.
//
// Header-only; each oracle includes it with a relative path.

#ifndef LDPC_TESTS_CPP_SUPPORT_GF2_PROJECT_LOGICALS_HPP
#define LDPC_TESTS_CPP_SUPPORT_GF2_PROJECT_LOGICALS_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ldpc/decoders/core/gf2_dense.hpp"

namespace ldpc_test_support {

// Project a packed correction x through packed logical-observable rows, writing
// one parity bit per logical row. `out_logicals` must be pre-sized to at least
// num_logicals (no allocation here).
inline void gf2_project_logicals(const uint64_t* logical_rows, const uint64_t* x,
                                 int num_logicals, int words,
                                 std::vector<uint8_t>& out_logicals) {
    if (words <= 0) {
        std::fill_n(out_logicals.begin(), num_logicals, uint8_t{0});
        return;
    }
    for (int r = 0; r < num_logicals; ++r) {
        const uint64_t* row = logical_rows + static_cast<size_t>(r) * static_cast<size_t>(words);
        out_logicals[static_cast<size_t>(r)] = ldpc::gf2_row_parity(row, x, words);
    }
}

}  // namespace ldpc_test_support

#endif  // LDPC_TESTS_CPP_SUPPORT_GF2_PROJECT_LOGICALS_HPP
