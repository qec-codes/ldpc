// How much memory a call may take: from the free memory of the host, its cgroups and the address space, shared between the
// processes that run beside this one, and what worker pools, chunks and publications do with it.
//
// Trees of files stand for the kernel's, and prices and shares are given, so no case depends on the machine.

#include "ldpc/decoders/core/detail/pool_rule.hpp"
#include "ldpc/decoders/pipelines/bp_lsd_decoder.hpp"
#include "ldpc/runtime/memory_budget.hpp"
#include "ldpc/runtime/worker_pool.hpp"
#include "support/check.hpp"
#include "support/physical_core.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {

using namespace ldpc::runtime;
using namespace ldpc_test;
constexpr std::size_t kMiB = std::size_t{1} << 20, kGiB = std::size_t{1} << 30, kMax = std::numeric_limits<std::size_t>::max();

// Each domain has its own count of CPUs, and the least share counts. A domain without room is a share of zero and nothing
// read is the fallback.
void shares() {
    const std::array domains{MemoryDomain{4096 * kMiB, 16}, MemoryDomain{512 * kMiB, 4}};
    const auto budget = resolve_memory_budget(domains, 2);
    expect(budget.known && budget.available_bytes == 512 * kMiB && budget.process_count == 8 && budget.share_bytes == 128 * kMiB, "the least share of two domains");
    const auto declared = resolve_memory_budget(domains, 2, 4, 64 * kMiB);
    expect(declared.process_count == 4 && declared.share_bytes == 16 * kMiB, "a total that the caller states for four processes");
    const auto none = resolve_memory_budget(std::array{MemoryDomain{0, 4}}, 1);
    expect(none.known && none.share_bytes == 0, "a domain without room");
    const auto unknown = resolve_memory_budget({}, 0);
    expect(!unknown.known && unknown.share_bytes == kUnknownMemoryShareBytes && std::string(unknown.reason) == "unknown_memory_256mib_fallback", "no domain");
    const auto partial = resolve_memory_budget(domains, 16, 0, 0, false);
    expect(!partial.known && partial.share_bytes <= kUnknownMemoryShareBytes, "an incomplete reading");
    expect_equal(resolve_memory_budget(std::array{MemoryDomain{kMax, kMax}}, 1).share_bytes, std::size_t{0}, "a share of more processes than bytes");

    MemoryBudget given;
    const auto pool = [&](std::size_t share, bool known, std::size_t stated, std::size_t owner, int workers = 1) {
        given.share_bytes = share;
        given.known = known;
        return resolved_expensive_worker_pool_budget(workers, stated, owner, given);
    };
    expect(pool(1, false, 91, 64, 4) == 91 && pool(1, false, 0, 64, 4) == 1, "a stated budget of a pool stays as it is");
    expect(pool(kGiB, true, 0, 500 * kMiB) == 500 * kMiB && pool(500 * kMiB - 1, true, 0, 500 * kMiB) < 500 * kMiB, "a pool of 500 MiB and a share about that");
    expect(pool(kUnknownMemoryShareBytes, false, 0, 500 * kMiB) == kUnknownMemoryShareBytes, "a pool of 500 MiB in unknown memory");
    expect(pool(64 * kGiB, true, 0, 13 * kGiB) == kScaledExpensiveWorkerPoolBudgetCeilingBytes &&
               scaled_expensive_worker_pool_budget(4, 0, kMax) == kScaledExpensiveWorkerPoolBudgetCeilingBytes, "the ceiling of a pool");
}

// The files of a host with 4 GiB free for eight CPUs, and of a cgroup `team` with four CPUs and 384 of its 512 MiB free. The
// process is in its child `leaf`, which has no limit.
struct Host {
    Tree files;
    std::string proc = files.root + "/proc", mount = files.root + "/cgroup mount";
    Host() {
        memory("MemAvailable: 4194304 kB\n");
        member("0::/team/leaf");
        mounted("/", "");
        files.put("cgroup mount/team/memory.max", std::to_string(512 * kMiB));
        files.put("cgroup mount/team/memory.current", std::to_string(128 * kMiB));
        files.put("cgroup mount/team/cpuset.cpus.effective", "0-3\n");
        leaf("max\n", "100\n");
    }
    void memory(const std::string& line) const { files.put("proc/meminfo", "MemTotal: 8388608 kB\n" + line); }
    void member(const std::string& line) const { files.put("proc/self/cgroup", line + "\n"); }
    void leaf(const std::string& most, const std::string& current) const {
        files.put("cgroup mount/team/leaf/memory.max", most);
        files.put("cgroup mount/team/leaf/memory.current", current);
    }
    void mounted(const std::string& root, const std::string& at) const {
        std::string target;
        for (const char c : mount + at) target += c == ' ' ? "\\040" : std::string(1, c);
        files.put("proc/self/mountinfo", "31 20 0:28 " + root + " " + target + " rw,nosuid shared:5 - cgroup2 cgroup rw\n");
    }
    // The share of a worker of eight, and what a chunk may take of the same reading, which is never more than of the same
    // reading taken as complete.
    void check(bool known, std::size_t share, std::size_t chunk, const char* what) const {
        const auto budget = memory_detail::read_procfs_budget(proc.c_str(), 1, 8);
        expect(budget.known == known, std::string(what) + (known ? ": not known" : ": taken as known"));
        expect_equal(budget.share_bytes, share, std::string(what) + ", the share");
        auto reading = memory::detail::read_procfs_snapshot(proc.c_str(), 8);
        const auto got = resolve_chunk_memory_allowance(reading, 1, 0);
        expect_equal(got.known ? got.bytes : kMax, chunk, std::string(what) + ", of a chunk");
        reading.complete = true;
        const auto whole = resolve_chunk_memory_allowance(reading, 1, 0);
        expect(!got.known || !whole.known || got.bytes <= whole.bytes, std::string(what) + ": an incomplete reading gives a chunk more");
    }
};

void files_of_the_kernel() {
    const Host host;
    host.check(true, 48 * kMiB, 48 * kMiB, "a limit of the parent");
    host.files.put("cgroup mount/team/memory.current", std::to_string(512 * kMiB));
    host.files.put("cgroup mount/team/memory.stat", "anon 134217728\ninactive_file 268435456\nactive_file 134217728\n");
    host.check(true, 48 * kMiB, 48 * kMiB, "a file cache up to the limit");
    host.files.put("cgroup mount/team/memory.stat", "");
    host.files.put("cgroup mount/team/memory.current", std::to_string(128 * kMiB));
    host.memory("");
    host.check(false, 48 * kMiB, 48 * kMiB, "no MemAvailable");
    host.memory("MemAvailable: 4194304 kB\n");
    host.member("0::/gone/leaf");
    host.check(false, kUnknownMemoryShareBytes, kUnknownMemoryShareBytes, "a cgroup without a directory");
    host.member("0::/team/leaf");
    host.mounted("/team", "/team");
    host.check(false, 48 * kMiB, 48 * kMiB, "a mount of the subtree, with hidden parents");
    host.member("0::/team-other/leaf");
    host.check(false, kUnknownMemoryShareBytes, kUnknownMemoryShareBytes, "a cgroup beside the mounted one, with a longer name");
    host.member("0::/../team");
    host.check(false, kUnknownMemoryShareBytes, kUnknownMemoryShareBytes, "a path out of the namespace");
    host.member("6:memory:/team");
    host.check(false, kUnknownMemoryShareBytes, kUnknownMemoryShareBytes, "the first version of cgroups");
    host.member("0::/team/leaf");
    host.mounted("/", "");
    host.leaf("32\n", "64\n");
    host.check(true, 0, 0, "use above the limit");
    host.leaf("max\n", "100\n");
    host.files.put("cgroup mount/team/memory.current", "unreadable\n");
    host.check(false, 32 * kMiB, 0, "unreadable use under a limit");
    host.files.put("cgroup mount/team/memory.current", std::to_string(128 * kMiB));
    host.files.put("cgroup mount/team/cpuset.cpus.effective", "0-2,2-3\n");
    host.check(true, 24 * kMiB, 24 * kMiB, "a malformed list of CPUs");
    host.member("6:memory:/team");
    host.memory("MemAvailable: 0 kB\n");
    host.check(false, 0, 0, "a host without room");
    std::filesystem::remove(host.proc + "/meminfo");
    host.check(false, kUnknownMemoryShareBytes, kMax, "no file of the memory");
}

// What the chunks of a call may take: half a domain's room over its processes, with the block that the decoder holds. An
// incomplete reading keeps every domain it has, at most the fallback; unread use and a stop of growth leave nothing.
void allowances_of_a_chunk() {
    using Domains = std::vector<MemoryDomain>;
    struct Case {
        const char* what;
        Domains domains;
        bool complete, blocked;
        std::size_t held, bytes;
    };
    const Domains two{{4096 * kMiB, 16}, {512 * kMiB, 4}};
    for (const Case& c : std::vector<Case>{{"two domains", two, true, false, 0, 128 * kMiB}, {"a held block", two, true, false, 256 * kMiB, 192 * kMiB},
                                           {"growth is stopped", two, true, true, 0, 0}, {"growth is stopped, with nothing read", {}, false, true, 0, 0},
                                           {"incomplete", two, false, false, 0, 128 * kMiB}, {"incomplete and small", {{16 * kMiB, 2}}, false, false, 0, 8 * kMiB},
                                           {"incomplete, without room", {{4096 * kMiB, 2}, {0, 2}}, false, false, 0, 0},
                                           {"incomplete and large", {{128 * kGiB, 2}}, false, false, 0, kUnknownMemoryShareBytes},
                                           {"no room", {{0, 4}}, true, false, 0, 0}, {"nothing read", {}, false, false, 0, kMax}, {"no domain", {}, true, false, 0, kMax}}) {
        memory::Snapshot reading;
        reading.domains = c.domains;
        reading.complete = c.complete;
        reading.growth_blocked = c.blocked;
        const auto got = resolve_chunk_memory_allowance(reading, 2, c.held);
        expect_equal(got.known ? got.bytes : kMax, c.bytes, std::string("a chunk's allowance: ") + c.what);
        if (!c.blocked || c.domains.empty()) continue;
        const auto held = resolve_chunk_memory_allowance(reading, 2, 256 * kMiB);
        expect(held.known && held.bytes <= 128 * kMiB, "stopped growth credits more than the held block");
    }
    // An address space of 1 GiB, half of it in use, is a further domain; where the use is unread it leaves nothing.
    const Tree files;
    for (const auto& [text, bytes] : {std::pair{"VmSize:\t524288 kB\n", 256 * kMiB}, {"", std::size_t{0}}}) {
        files.put("self/status", std::string("Name:\ttest\n") + text);
        memory::Snapshot reading;
        reading.complete = true;
        reading.domains = {MemoryDomain{4096 * kMiB, 1}, memory::detail::address_space_domain(files.root.c_str(), 1024 * kMiB, reading.complete)};
        const auto got = resolve_chunk_memory_allowance(reading, 1, 0);
        expect(reading.complete == (bytes != 0) && got.known && got.bytes == bytes, "a limit of the address space");
    }
}

// A pool builds the slots that the share pays for, the object and its pointer in the price, and keeps what it has built.
void pools() {
    struct Slot {
        int number;
        std::array<std::uint8_t, 60> rest{};
        std::size_t retained_bytes() const noexcept { return 0; }
    };
    using Pool = WorkerPool<Slot, ldpc::detail::PoolRule>;
    int builds = 0;
    const auto build = [&](int index) {
        ++builds;
        return std::make_unique<Slot>(Slot{index});
    };
    for (const std::size_t heap : {std::size_t{0}, 300 * kMiB}) {  // prices alone: the slots are small
        const std::size_t price = heap + sizeof(Slot) + sizeof(std::unique_ptr<Slot>);
        Pool pool(4);
        MemoryBudget share;
        builds = 0;
        const auto workers = [&](int wanted, std::size_t bytes, std::size_t stated = 0) {
            share.known = true;
            share.share_bytes = bytes;
            const int active = pool.activate_with_memory_budget(wanted, stated, heap, share, build);
            expect(pool.constructed() == builds && pool.active() == active, "the slots of a pool");
            return active;
        };
        if (heap != 0) {
            expect(workers(3, 0) == 0 && pool.resolved_budget_slot_cap(0, heap, share) == 0, "a pool without a share");
            expect(pool.activate_with_memory_budget(3, 0, heap, MemoryBudget{}, build) == 0 && pool.resolved_budget_slot_cap(0, heap, MemoryBudget{}) == 0, "a dear pool in unknown memory");
            expect(workers(3, price - 1) == 0, "a pool with a byte less than a slot");
        }
        expect(workers(3, 3 * price - 1) == 2 && workers(3, 3 * price) == 3, "a pool with a share of three slots, and a byte less");
        const std::vector<Slot*> built{&pool[0], &pool[1]};
        expect(workers(4, 0) == 3 && workers(1, 0) == 1 && builds == 3 && pool.resolved_budget_slot_cap(0, heap, share) == 3, "a smaller share drops a slot, or builds one");
        expect(pool.activate_with_resolved_budget(1, 0, heap, build) == 1 && builds == 3, "a smaller team without a reading");
        share.share_bytes = 4 * price;
        expect(refusal([&] { pool.activate_with_memory_budget(4, 0, heap, share, [](int) -> std::unique_ptr<Slot> { throw std::bad_alloc(); }); }) != "" &&
                   pool.active() == 0 && pool.constructed() == 3, "a slot that cannot be built");
        expect(workers(4, 4 * price) == 4 && &pool[0] == built[0] && &pool[1] == built[1], "a larger share builds the others again");
        expect(pool.budgeted_total_retained_byte_ceiling_resolved(500 * kMiB, 0, heap) == 500 * kMiB + 4 * price &&
                   pool.retained_bytes() <= pool.budgeted_total_retained_byte_ceiling_resolved(0, 0, heap), "the most that a pool can hold");
        if (heap == 0) expect(workers(4, 4 * price, 1) == 0, "a stated budget below one slot");
        // A stated budget does not read the share.
        Pool stated(4);
        for (const std::size_t bytes : {1U, 0U}) {
            share.share_bytes = bytes;
            expect(stated.activate_with_memory_budget(4, 2 * price, heap, share, build) == 2 && stated.resolved_budget_slot_cap(2 * price, heap, share) == 2 &&
                       stated.resolved_budget_slot_cap(2 * price, heap) == 2, "a stated budget of two slots");
        }
    }
}

// The budget of the repair and the CPUs of the process move no byte of a batch.
void repairs() {
    const ldpc::PCM pcm(3, 7, {0, 4, 8, 12}, {0, 2, 4, 6, 1, 2, 5, 6, 3, 4, 5, 6});
    std::vector<std::vector<std::uint8_t>> shots, expected, rows;
    for (unsigned shot = 0; shot < 64; ++shot) shots.push_back({static_cast<std::uint8_t>(shot & 1U), static_cast<std::uint8_t>((shot >> 1) & 1U), static_cast<std::uint8_t>((shot >> 2) & 1U)});
    const auto decoder = [&](std::size_t bytes) {
        ldpc::BpOptions<float> bp;
        bp.max_iterations = 0;  // every nonzero shot is repaired
        ldpc::LsdOptions<float> repair;
        repair.repair_pool_budget_bytes = bytes;
        return ldpc::BpLsdDecoder<float>(pcm, std::vector<float>(7, 0.05F), bp, repair);
    };
    auto one = decoder(1), wide = decoder(64 * kMiB);
    one.batch_decode(shots, expected, nullptr, 1);
    const auto check = [&](int threads, const char* what) {
        wide.batch_decode(shots, rows, nullptr, threads);
        expect(rows == expected, what);
    };
    for (const int threads : {1, 2, 4}) check(threads, "the budget of the repair changes a row");
#pragma omp parallel num_threads(1)
    check(4, "a batch in a region changes a row");
#if defined(__linux__)
    const Moved moved({*mask_of_process().begin()});
    check(4, "a batch on one CPU changes a row");
#endif
}

// Before a large publication: the least domain gives max(free / 2, free - max(256 MiB, total / 20)), growth below the floor
// is not looked at, and a refusal is a bad_alloc that names the growth, the room and the batch that fits.
void publications() {
    memory::Snapshot reading;
    expect(!resolve_host_headroom(reading).known && host_preflight(kMax, reading).fits, "a reading without a domain");
    reading.domains = {{.available_bytes = 900}, {.available_bytes = 300}, {.available_bytes = 600}};
    expect(resolve_host_headroom(reading).known && resolve_host_headroom(reading).bytes == 150, "half the room of domains with unread limits");
    struct Case {
        std::vector<MemoryDomain> domains;
        std::size_t least, room;
    };
    for (const Case& c : std::vector<Case>{{{{8 * kGiB, 1, 16 * kGiB, true}}, 8 * kGiB, 8 * kGiB - 16 * kGiB / 20},
                                           {{{300 * kMiB, 1, kGiB, true}}, 300 * kMiB, 150 * kMiB},
                                           {{{kGiB, 1, 4 * kGiB, true}}, kGiB, kGiB - 256 * kMiB},
                                           {{{32 * kGiB, 1, 64 * kGiB, true}, {2 * kGiB, 1, 4 * kGiB, true}}, 2 * kGiB, 2 * kGiB - 256 * kMiB}}) {
        reading.domains = c.domains;
        expect_equal(resolve_host_headroom(reading).bytes, c.room, "the room of a publication");
        const auto refused = host_preflight(c.room + 1, reading);
        expect(host_preflight(c.room, reading).fits && !refused.fits && refused.headroom == c.room && !host_preflight(c.least, reading).fits, "a publication as large as the room, and a byte more");
    }
    expect(host_preflight(kHostPreflightFloorBytes).fits && host_headroom_for_testing() == kHostHeadroomFromSnapshot, "a publication at the floor");
    std::vector<int> grown(10);
    expect(vector_growth_bytes(grown, 10) == 0 && vector_growth_bytes(grown, 11) == 11 * sizeof(int), "the growth of a vector");
    expect(saturating_bytes(kMax, 2) == kMax && saturating_sum(kMax, 1) == kMax, "sizes that overflow");

    set_host_headroom_for_testing(1000);
    expect(host_preflight(1000).fits && !host_preflight(1001).fits && host_preflight(1001).headroom == 1000, "a given room");
    const auto refused = [](std::size_t shots, std::size_t bytes_a_shot) -> std::string {
        try {
            require_host_growth("a test publication", 1200, shots, bytes_a_shot);
        } catch (const std::bad_alloc& error) {
            return error.what();
        }
        return "";
    };
    expect_equal(refused(12, 100), std::string("a test publication needs 1200 more bytes of host memory for 12 shots and the host allows 1000 (its available memory "
                                               "less the preflight margin); nothing was allocated: decode at most 10 shots a call"), "the text of a refusal");
    expect(refused(1, 1200).ends_with("not even one shot fits"), "the text of a refusal of one shot");
    require_host_growth("a test publication", 1000, 10, 100);
    set_host_headroom_for_testing(kHostHeadroomFromSnapshot);
    expect(host_preflight(kHostPreflightFloorBytes).fits, "the room is read again");
}

#if defined(__APPLE__)
// One complete domain within the installed memory, of which a process with every CPU keeps half.
void darwin() {
    const auto reading = memory::snapshot();
    expect(reading.complete && !reading.growth_blocked && reading.domains.size() == 1, "one domain");
    if (reading.domains.size() != 1) return;
    const MemoryDomain& host = reading.domains.front();
    expect(host.limit_known && host.usage_known && host.limit_bytes != 0 && host.available_bytes <= host.limit_bytes && host.cpu_count >= 1, "the installed memory");
    const auto alone = resolve_memory_budget(reading.domains, host.cpu_count, 0, 0, reading.complete);
    expect(alone.known && alone.process_count == 1 && alone.share_bytes == host.available_bytes / 2, "a process with every CPU");
    const auto live = memory_budget();
    expect(live.known && std::string(live.reason) == "available_memory_share" && live.available_bytes <= host.limit_bytes && live.share_bytes <= live.available_bytes / 2, "the budget now");
}
#endif

}  // namespace

int main() {
    shares();
    files_of_the_kernel();
    allowances_of_a_chunk();
    pools();
    repairs();
    publications();
#if defined(__APPLE__)
    darwin();
#endif
    return finish();
}
