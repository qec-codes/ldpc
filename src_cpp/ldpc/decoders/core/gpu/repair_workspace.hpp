// repair_workspace.hpp
//
// Decides how many repair workers of CUDA LSD and OSD fit a byte budget.
//
// The budget covers the scratch memory that a solver keeps and its queue cursor. Graphs, the caller's input and output,
// pinned staging and the overhead of the CUDA allocator are separate. An omitted budget (kRepairBudgetFromDevice) is
// resolved from DeviceFacts. The rules are pure functions, so tests run them on invented cards.
#pragma once
#include "device_facts.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace ldpc::gpu {
// The budget value that asks the device to decide; kRepairBudgetFloor is the
// floor of that decision.
inline constexpr std::size_t kRepairBudgetFromDevice = std::numeric_limits<std::size_t>::max();
inline constexpr std::size_t kRepairBudgetFloor = std::size_t(512) * 1024 * 1024;
// Device allowance is max(free / 2, free - max(this reserve, total / 20)).
// The reserve covers allocator granularity, graphs and caller device arrays.
inline constexpr std::size_t kRepairDeviceReserve = std::size_t(256) * 1024 * 1024;
// An automatic chunk (an omitted chunk_shots) is never composed below this many
// shots, and calls that publish host rows run at it.
inline constexpr std::size_t kAutomaticChunkFloor = 2048;
// A solver growth the memory free now cannot hold one slot of. A smaller chunk
// leaves it more, so the owners that retry smaller (windows) catch it
// by type; any other std::invalid_argument stays a refusal.
struct RepairMemoryShortfall : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
struct RepairWorkspacePlan {
    std::size_t slot_bytes = 0;
    std::size_t slots = 0;
    bool byte_limited = false;

    // An omitted budget caps retained solver scratch at a quarter of the card,
    // never below the floor. Growth-time admission (RepairGrowthPlan) then
    // takes only part of what is free, so owners do not reserve this up front.
    static std::size_t device_budget(const DeviceFacts& facts) {
        return std::max(kRepairBudgetFloor, facts.total_bytes / 4);
    }

    static RepairWorkspacePlan make(std::size_t words, std::size_t ints,
                                    std::size_t bytes, std::size_t resident_slots,
                                    std::size_t chunk, std::size_t budget) {
        const auto add = [](std::size_t a, std::size_t b) {
            if (b > std::numeric_limits<std::size_t>::max() - a)
                throw std::overflow_error("CUDA repair scratch size overflow");
            return a + b;
        };
        const auto multiply = [](std::size_t a, std::size_t b) {
            if (b && a > std::numeric_limits<std::size_t>::max() / b)
                throw std::overflow_error("CUDA repair scratch size overflow");
            return a * b;
        };
        RepairWorkspacePlan result;
        result.slot_bytes = add(add(multiply(words, sizeof(std::uint64_t)),
                                   multiply(ints, sizeof(int))), bytes);
        const auto limit = std::min(resident_slots, chunk);
        if (!limit)
            throw std::invalid_argument("CUDA repair launch has no resident worker capacity");
        // A chunk that fits in one launch needs no admission cursor. Avoid a
        // product overflow while deciding whether that exact-fit case fits.
        if (limit == chunk && (!result.slot_bytes || limit <= budget / result.slot_bytes)) {
            result.slots = limit;
            return result;
        }
        constexpr auto cursor_bytes = sizeof(unsigned);
        if (budget < cursor_bytes || result.slot_bytes > budget - cursor_bytes)
            throw std::invalid_argument("CUDA repair_workspace_budget_bytes cannot fit one solver slot and admission cursor");
        result.slots = result.slot_bytes
            ? std::min(limit, (budget - cursor_bytes) / result.slot_bytes) : limit;
        result.byte_limited = result.slots < limit;
        return result;
    }
};
} // namespace ldpc::gpu

namespace ldpc::gpu {
// Compose Buffer::reserve operations in their actual order. A replacement
// allocates before freeing the old block; smaller requests retain that block.
struct DeviceGrowthPrice {
    std::size_t increment = 0, peak = 0;
    void append(std::size_t wanted, std::size_t retained) {
        if (wanted <= retained) return;
        if (wanted > std::numeric_limits<std::size_t>::max() - increment)
            throw std::overflow_error("CUDA repair growth peak overflow");
        peak = std::max(peak, increment + wanted);
        increment += wanted - retained;
    }
};
// Transient free-memory price for Buffer::reserve's allocate-before-free order.
// Existing buffers stay retained when a requested component is smaller. This
// is a growth-time snapshot, not a reservation against other CUDA owners.
struct RepairGrowthPlan {
    std::size_t slots = 0;
    std::size_t peak_increment_bytes = 0;
    bool headroom_limited = false;

    static std::size_t peak(std::span<const std::size_t> wanted,
                            std::span<const std::size_t> retained) {
        if (wanted.size() != retained.size())
            throw std::invalid_argument("CUDA repair growth component mismatch");
        DeviceGrowthPrice price;
        for (std::size_t i = 0; i < wanted.size(); ++i)
            price.append(wanted[i], retained[i]);
        return price.peak;
    }

    static std::size_t peak(const std::size_t (&per_slot)[3],
                            const std::size_t (&retained)[5],
                            std::size_t slots, std::size_t shots,
                            std::size_t queue_bytes = 0) {
        std::size_t wanted[5]{};
        for (int i = 0; i < 3; ++i) {
            if (per_slot[i] && slots >
                    std::numeric_limits<std::size_t>::max() / per_slot[i])
                throw std::overflow_error("CUDA repair growth size overflow");
            wanted[i] = slots * per_slot[i];
        }
        wanted[3] = shots > slots ? sizeof(unsigned) : 0;
        wanted[4] = queue_bytes;
        return peak(std::span<const std::size_t>(wanted),
                    std::span<const std::size_t>(retained));
    }

    // What one growth of a device-budget owner may take from the bytes free at
    // that moment. A card serves one decoder simulation at a time, so it may take
    // everything free but the reserve (the larger of kRepairDeviceReserve and a
    // twentieth of the card: context, graphs, the caller's resident arrays), and
    // half of what is free where that is more. Never all of it.
    static std::size_t device_allowance(std::size_t free_bytes, std::size_t total_bytes) {
        const auto reserve = std::max(kRepairDeviceReserve, total_bytes / 20);
        return std::max(free_bytes / 2, free_bytes > reserve ? free_bytes - reserve : 0);
    }

    static RepairGrowthPlan make(const std::size_t (&per_slot)[3],
                                 const std::size_t (&retained)[5],
                                 std::size_t slot_limit, std::size_t shots,
                                 std::size_t free_bytes, std::size_t headroom,
                                 std::size_t queue_bytes = 0,
                                 const char* refusal =
                                     "CUDA repair_device_headroom_bytes cannot fit one solver slot growth") {
        const auto limit = std::min(slot_limit, shots);
        if (!limit) return {};
        const auto available = free_bytes > headroom ? free_bytes - headroom : 0;
        // The no-cursor whole-chunk case has a different price: check it
        // first, then search the monotone queued range below it.
        if (peak(per_slot, retained, limit, shots, queue_bytes) <= available)
            return {limit, peak(per_slot, retained, limit, shots, queue_bytes), false};
        if (peak(per_slot, retained, 1, shots, queue_bytes) > available)
            throw RepairMemoryShortfall(refusal);
        std::size_t lo = 1, hi = limit - 1;
        while (lo < hi) {
            const auto mid = lo + (hi - lo + 1) / 2;
            if (peak(per_slot, retained, mid, shots, queue_bytes) <= available) lo = mid;
            else hi = mid - 1;
        }
        return {lo, peak(per_slot, retained, lo, shots, queue_bytes), lo < limit};
    }
};
} // namespace ldpc::gpu
