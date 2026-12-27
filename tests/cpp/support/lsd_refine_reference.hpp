// lsd_refine_reference.hpp: oracle, the second stage of the LSD and OSD refinement with one byte a column.
//
// A witness is a set of columns that adds up to zero on every check. In each cluster the witness that lowers the weight
// of the correction the most is added to it, the first of equals, while one lowers it; twice the witnesses and two
// moves at most.

#ifndef LDPC_TESTS_CPP_SUPPORT_LSD_REFINE_REFERENCE_HPP
#define LDPC_TESTS_CPP_SUPPORT_LSD_REFINE_REFERENCE_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ldpc_reference {

using Witnesses = std::vector<std::vector<int>>;  // of one cluster, in the order of their capture

inline std::vector<std::uint8_t> refine_reference(std::vector<std::uint8_t> correction,
                                                  const std::vector<Witnesses>& clusters,
                                                  const std::vector<std::int64_t>& weights) {
    for (const Witnesses& witnesses : clusters) {
        for (std::size_t move = 0; move < 2U * witnesses.size() + 2U; ++move) {
            const std::vector<int>* best = nullptr;
            std::int64_t best_change = 0;
            for (const std::vector<int>& witness : witnesses) {
                std::int64_t change = 0;
                for (const int bit : witness) {
                    const auto column = static_cast<std::size_t>(bit);
                    change += correction[column] != 0U ? -weights[column] : weights[column];
                }
                if (change < best_change) {
                    best = &witness;
                    best_change = change;
                }
            }
            if (best == nullptr) break;
            for (const int bit : *best) correction[static_cast<std::size_t>(bit)] ^= 1U;
        }
    }
    return correction;
}

}  // namespace ldpc_reference

#endif  // LDPC_TESTS_CPP_SUPPORT_LSD_REFINE_REFERENCE_HPP
