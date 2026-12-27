// team_validation.hpp
//
// Checks the syndromes of a large batch on the worker team of the call. The
// walk reads every byte of every row; on one thread it is the largest serial
// part of a wide call.
//
// - The team applies the test, the classification of all-zero rows and the
//   refusal of the serial walk (syndrome_detail::validate_batch). A refusal is
//   raised after every row was read and before any shot is decoded.
// - A small call, a call with one worker and a call from inside a team keep the
//   serial walk (walks_on_team).
// - Pass the width of the team that decodes next, after any narrowing such as
//   smt_worker_rule.hpp. OpenMP regions of different widths leave the unused
//   threads spinning, and those can sit on the CPUs of the other team's
//   workers.
// - Bit-packed rows need no test: every bit is binary (packed_row_weight).

#ifndef LDPC_DECODERS_CORE_DETAIL_TEAM_VALIDATION_HPP
#define LDPC_DECODERS_CORE_DETAIL_TEAM_VALIDATION_HPP

#include "../batch_types.hpp"
#include "../decode_request.hpp"
#include "persistent_team.hpp"

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ldpc::syndrome_detail {

// The set bits of a row of `bits` little-endian packed bits. Those beyond the last one do not count.
inline std::uint32_t packed_row_weight(const std::uint8_t* row, std::size_t bits) noexcept {
    std::uint32_t weight = 0;
    std::size_t at = 0;
    for (; at + 64 <= bits; at += 64) {
        std::uint64_t word;
        std::memcpy(&word, row + at / 8, sizeof word);
        weight += static_cast<std::uint32_t>(std::popcount(word));
    }
    for (; at + 8 <= bits; at += 8) weight += static_cast<std::uint32_t>(std::popcount(row[at / 8]));
    if (at < bits) weight += static_cast<std::uint32_t>(std::popcount(row[at / 8] & ((1U << (bits - at)) - 1U)));
    return weight;
}

// The bytes below which a team's wake-up costs more than the walk it shares.
inline constexpr std::size_t kTeamWalkBytes = std::size_t{1} << 16;

// The team that a batch entry is about to run its shots on, for a walk below
// layers that carry no thread count (an ensemble's validate_and_classify_batch,
// prepare_rows). The entry holds a WalkTeamScope of its worker count around its
// validation. Thread-local, and 1, the serial walk, unless a scope is open.
inline int& walk_team() noexcept {
    thread_local int team = 1;
    return team;
}

class WalkTeamScope {
public:
    explicit WalkTeamScope(int team) noexcept : saved_(walk_team()) { walk_team() = team < 1 ? 1 : team; }
    ~WalkTeamScope() { walk_team() = saved_; }
    WalkTeamScope(const WalkTeamScope&) = delete;
    WalkTeamScope& operator=(const WalkTeamScope&) = delete;

private:
    int saved_;
};

inline bool walks_on_team(detail::SyndromeRowsView rows, int workers) noexcept {
#ifdef _OPENMP
    return workers > 1 && rows.data != nullptr && rows.checks != 0 &&
           rows.shots >= 2U * static_cast<std::size_t>(workers) &&
           rows.shots <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
           rows.shots * rows.checks >= kTeamWalkBytes && omp_get_level() == 0 &&
           detail::team_job_depth() == 0;
#else
    (void)rows;
    (void)workers;
    return false;
#endif
}

// The walk itself, for a call walks_on_team admits: `classification` (may be
// null) is reset and filled as the serial walk fills it; `check_binary`
// refuses a byte above 1 with the serial walk's message.
inline void walk_rows_on_team(detail::SyndromeRowsView syndromes, ZeroSyndromeClassification* classification,
                              bool check_binary, int workers) {
#ifdef _OPENMP
    if (classification != nullptr) classification->reset(syndromes.shots);
    std::uint8_t* const flags = classification != nullptr ? classification->shot_is_nonzero.data() : nullptr;
    std::atomic<bool> bad{false};
    std::atomic<std::size_t> nonzero_shots{0};
    batch_detail::open_worker_team(workers, [&] {
        std::size_t mine = 0;
        bool refused = false;
#pragma omp for schedule(static) nowait
        for (int shot = 0; shot < static_cast<int>(syndromes.shots); ++shot) {
            const std::uint8_t* const row = syndromes.data + static_cast<std::size_t>(shot) * syndromes.stride;
            std::uint8_t nonzero = 0, high = 0;
            for (std::size_t check = 0; check < syndromes.checks; ++check) {
                nonzero |= row[check];
                high |= static_cast<std::uint8_t>(row[check] & 0xFEU);
            }
            refused |= high != 0U;
            if (flags != nullptr && nonzero != 0U) {
                flags[shot] = 1U;
                ++mine;
            }
        }
        if (refused && check_binary) bad.store(true, std::memory_order_relaxed);
        if (mine != 0) nonzero_shots.fetch_add(mine, std::memory_order_relaxed);
    });
    if (bad.load(std::memory_order_relaxed)) {
        LDPC_REFUSE_SYNDROME("syndrome entries must be binary");
    }
    if (classification != nullptr) classification->nonzero_count = nonzero_shots.load(std::memory_order_relaxed);
#else
    (void)syndromes;
    (void)classification;
    (void)check_binary;
    (void)workers;
#endif
}

// validate_batch (decode_request.hpp), its walk on `workers` threads where the
// call is large enough: the same shape checks first, in the same order.
inline void validate_batch_on_team(detail::SyndromeRowsView syndromes, int check_count,
                                   ZeroSyndromeClassification* classification, bool binary_known,
                                   int workers) {
    if (!walks_on_team(syndromes, workers) || syndromes.checks != static_cast<std::size_t>(check_count) ||
        (classification == nullptr && binary_known)) {
        validate_batch(syndromes, check_count, classification, binary_known);
        return;
    }
    walk_rows_on_team(syndromes, classification, !binary_known, workers);
}

// weight[i] = the set checks of row shots[i] of `syndromes` (of row i where `shots` is null), for every i below
// `count`, dealt over `workers` threads. `packed`: the rows hold a bit a check.
inline void row_weights_on_team(detail::SyndromeRowsView syndromes, const std::size_t* shots, std::size_t count,
                                std::uint32_t* weight, int workers, bool packed = false) {
    const auto one = [&](std::size_t index) {
        const std::size_t shot = shots ? shots[index] : index;
        const std::uint8_t* const row = syndromes.data + shot * syndromes.stride;
        if (packed) {
            weight[index] = packed_row_weight(row, syndromes.checks);
            return;
        }
        std::uint32_t w = 0;
        for (std::size_t check = 0; check < syndromes.checks; ++check) w += row[check] & 1U;
        weight[index] = w;
    };
#ifdef _OPENMP
    if (walks_on_team(syndromes, workers) && count >= 2U * static_cast<std::size_t>(workers) &&
        count * syndromes.checks >= kTeamWalkBytes) {
        batch_detail::open_worker_team(workers, [&] {
#pragma omp for schedule(static) nowait
            for (int index = 0; index < static_cast<int>(count); ++index) one(static_cast<std::size_t>(index));
        });
        return;
    }
#else
    (void)workers;
#endif
    for (std::size_t index = 0; index < count; ++index) one(index);
}

}  // namespace ldpc::syndrome_detail

#endif  // LDPC_DECODERS_CORE_DETAIL_TEAM_VALIDATION_HPP
