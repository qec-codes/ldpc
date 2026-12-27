// sector/shared/sector_commit_votes.hpp
//
// The words that the votes of SectorOptions::commit_votes compare, and the order of the proofs that vote.
//
// A word is linear: the XOR, over the committed columns a correction holds, of one fixed 64-bit word for each detector
// and each observable that such a column flips. Corrections that commit the same therefore have the same word whatever
// columns they use, and two that commit something else can share one, which 64 bits make rare. Under a prior above one
// half a correction is held as its difference from the shifted columns, which adds the same word to every correction.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../../core/error.hpp"
#include "../../../core/platform.hpp"
#include "../../../utils/seed.hpp"
#include "sector_model.hpp"

namespace ldpc::sector_detail {
// The cheapest proof of one path's checkpoints: its cost, the word of what it commits, and its tier, 0 for the whole
// syndrome and 1 for the logical sector alone.
struct CommitVote {
    double cost = 0.0;
    std::uint64_t word = 0;
    std::uint8_t tier = 0;
    LDPC_HOST_DEVICE bool precedes(const CommitVote& other) const noexcept {
        if (tier != other.tier) return tier < other.tier;
        return cost != other.cost ? cost < other.cost : word < other.word;
    }
};

// Per stochastic parent (ascending) the word of what committing it flips, 0 for a column the window keeps open.
// `commits` has one entry an input parent, or none for a whole problem, which commits every column; `proof_sector`
// limits the detectors to one sector's (-1: every detector).
inline std::vector<std::uint64_t> commit_words(const SectorModel& model, const std::vector<std::uint8_t>& commits,
                                               int proof_sector) {
    if (!commits.empty() && commits.size() != static_cast<std::size_t>(model.input_parent_count()))
        LDPC_THROW("sector: commit_columns needs one entry per column of the model");
    const auto word = [](std::uint64_t i) {
        std::uint64_t state = i * UINT64_C(0x9E3779B97F4A7C15);
        return utils::splitmix64(state);
    };
    const auto detectors = static_cast<std::uint64_t>(model.detector_count());
    std::vector<std::uint64_t> words(static_cast<std::size_t>(model.parent_count()), 0U);
    for (std::size_t j = 0; j < words.size(); ++j) {
        if (!commits.empty() && !commits[static_cast<std::size_t>(model.original_index()[j])]) continue;
        for (int p = model.parent_det_ptr()[j]; p < model.parent_det_ptr()[j + 1]; ++p) {
            const int d = model.parent_det_ind()[static_cast<std::size_t>(p)];
            if (proof_sector < 0 || model.detector_sector()[static_cast<std::size_t>(d)] == proof_sector)
                words[j] ^= word(static_cast<std::uint64_t>(d));
        }
        for (int p = model.parent_obs_ptr()[j]; p < model.parent_obs_ptr()[j + 1]; ++p)
            words[j] ^= word(detectors + static_cast<std::uint64_t>(model.parent_obs_ind()[static_cast<std::size_t>(p)]));
    }
    return words;
}
}  // namespace ldpc::sector_detail
