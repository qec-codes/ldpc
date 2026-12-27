// The automatic chunk search on fake monotone prices: the largest chunk in [lo, hi] a budget
// admits, the floor when nothing fits, and the interval's ends. Capacity and tile counts
// cover the limits of the owner's signed counters.
#include "support/check.hpp"

#include "ldpc/decoders/core/path_capacity.hpp"
#include "ldpc/decoders/sector/shared/sector_execution.hpp"
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>

using ldpc::sector_detail::largest_fitting;
using ldpc::sector_detail::sector_tile_count;
using ldpc::sector_detail::kInt8WorkspaceShare;
using ldpc::sector_detail::kWorkspaceShare;
using ldpc::sector_detail::rounds_fit;
using ldpc::sector_detail::tiles_fit;
using ldpc::sector_detail::tiles_run_twice;
using ldpc::sector_detail::tiles_staffed;
using ldpc_test::require, ldpc_test::finish;

int main() {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    constexpr auto last = std::numeric_limits<int>::max();
    static_assert(ldpc::make_path_capacity(last, last, last).rounds == 1);
    static_assert(ldpc::make_path_capacity(last, last, 1).rounds == last);
    static_assert(ldpc::make_path_capacity(4, last, 2, ldpc::PathCapacityUnit::DeviceTasks, 128).rounds ==
                  last / 2 + 1);
    static_assert(ldpc::make_path_capacity(4, last, 0).rounds == 0);
    static_assert(ldpc::make_path_capacity(4, 0, last).rounds == 0);
    require(sector_tile_count(0, 4) == 0 && sector_tile_count(4ULL * last, 4) == last &&
                sector_tile_count(4ULL * last + 1, 4) == last + 1LL &&
                sector_tile_count(max, 4) == static_cast<std::int64_t>(max / 4 + 1),
            "the sector loop lost a whole or partial tile above the int limit");
    bool refused = false;
    try {
        (void)sector_tile_count(max, 1);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "an unrepresentable tile index was admitted");
    std::size_t probes = 0;
    require(largest_fitting(0, max, [&](auto n) {
                require(++probes <= 65, "the chunk search made no progress");
                return n < max;
            }) == max - 1,
            "the full interval missed its last fitting count");
    require(!tiles_fit(max, max, 0.5) && tiles_fit(max, max, 1.5) && tiles_fit(max, 0, 0.5),
            "the largest workspace wrapped below its cache, or an unknown cache refused the tiles");
    std::size_t calls = 0;
    // 1,000 bytes a shot plus a 5,000-byte constant, against a quarter-of-free budget.
    const auto under = [&](std::size_t budget) {
        return [&calls, budget](std::size_t shots) { ++calls; return 5000 + 1000 * shots <= budget; };
    };
    require(largest_fitting(1, 65535, under(7'405'000)) == 7400, "the budget-bound chunk is not the largest fit");
    require(calls <= 18, "the search is not logarithmic");
    // Nothing in [lo, hi] fits: the floor wins over the budget.
    require(largest_fitting(2720, 8000, under(1'000'000)) == 2720, "an infeasible aggregate moved the floor");
    // An explicit window cap equal to the floor: lo == hi, priced or not.
    require(largest_fitting(64, 64, under(1)) == 64, "lo == hi did not resolve lo");
    require(largest_fitting(64, 64, under(1ULL << 40)) == 64, "lo == hi did not resolve lo");
    // Everything fits: the cap edge.
    require(largest_fitting(1, 65535, under(1ULL << 40)) == 65535, "the cap edge is not reached");
    require(largest_fitting(65534, 65535, under(5000 + 1000 * 65535)) == 65535, "the cap edge is not admitted");
    require(largest_fitting(65534, 65535, under(5000 + 1000 * 65534)) == 65534, "a fit one below the cap was lost");
    // The tile rule of layered int16 (rounds_fit) on the bytes a round of a tile touches. With 1 MB of L2, 32 MB of L3 and
    // 16 lanes, eight workers a domain keep superdense d7's tiles (2.4 MB) and leave BB72's (4.1 MB), four keep superdense
    // d9's (5.4 MB) and leave surface d11's (6.1 MB), two keep surface d13's (10.4 MB). With 1.5 MB of L2, 30 MB of L3 and
    // eight lanes, twenty workers keep the tiles of 24 rounds of BB144 with one check type (2.39 MB) and leave superdense
    // d9's with one check type (2.58 MB).
    constexpr double MB = 1U << 20;
    const auto bytes = [&](double megabytes) { return static_cast<std::size_t>(megabytes * MB); };
    const auto rounds = [&](double round, double l2, double l3) {
        return rounds_fit(bytes(round), bytes(l2), bytes(2 * l2 + l3));
    };
    require(rounds(2.4, 1, 4) && !rounds(4.1, 1, 4) && rounds(5.4, 1, 8) && !rounds(6.1, 1, 8) && rounds(10.4, 1, 16) &&
                rounds(2.39, 1.5, 1.5) && !rounds(2.58, 1.5, 1.5) && rounds_fit(max, bytes(1), 0),
            "a measured round took the slower layout");
    const auto fits = [&](double workspace, double cache, double share) {
        return tiles_fit(bytes(workspace), bytes(cache), share);
    };
    // Float32 on the whole workspace, eight workers a domain: 16 lanes keep surface d9's (14.2 MB) and leave BB72's
    // (18.5 MB). Int8 keeps superdense d11's eight lanes (20.4 MB) and leaves its sixteen (40.8 MB).
    require(fits(14.2, 6, kWorkspaceShare) && !fits(18.5, 6, kWorkspaceShare) && fits(20.4, 6, kInt8WorkspaceShare) &&
                !fits(40.8, 6, kInt8WorkspaceShare),
            "a measured workspace took the slower tiles");
    // A batch staffs its tiles (tiles_staffed) with two for each worker of a team, one with vertical paths, and with
    // three quarters of one for a worker alone.
    require(!tiles_staffed(255, 16, 8) && tiles_staffed(256, 16, 8) && !tiles_staffed(11, 16, 1) &&
                tiles_staffed(12, 16, 1) && !tiles_staffed(5, 8, 1) && tiles_staffed(6, 8, 1) &&
                !tiles_staffed(63, 8, 8, 1) && tiles_staffed(64, 8, 8, 1) && tiles_staffed(6, 8, 1, 1),
            "the shots that staff a team's tiles moved");
    // The unique-optimum exit tiles a batch twice (tiles_run_twice) from six tiles for each worker; one-lane tiles have
    // no lanes to move.
    require(!tiles_run_twice(5, 16, 1) && tiles_run_twice(6, 16, 1) && !tiles_run_twice(95, 16, 16) &&
                tiles_run_twice(96, 8, 16) && !tiles_run_twice(600, 1, 1),
            "the tiles a worker needs for two rounds moved");
    return finish();
}
