// probe.cpp
//
// Reads the memory that the host and its cgroups leave to this process, for the
// budgets declared in probe.hpp.
//
// - snapshot() alone adds the address-space limit of the process. The other
//   parsing is shared with the repair pools.
// - Every visible cgroup v2 ancestor bounds the headroom. A hidden, v1,
//   unreadable or malformed view leaves the snapshot incomplete.
// - Probes allocate and read files, so a
//   caller uses them between decodes.
// - macOS and Windows have neither procfs nor cgroups. There snapshot() is one
//   host domain, read from the kernel (the Darwin reading below; Windows' in
//   snapshot() itself).

#include "probe.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include "../cpu_topology_darwin.hpp"

#include <cstdint>
#include <mach/mach.h>
#endif
#if defined(_WIN32)
#include "../cpu_topology_windows.hpp"
#endif

namespace ldpc::runtime::memory {

namespace {

enum class ReadStatus { Ok, Missing, Failed };
struct FileCloser {
    void operator()(std::FILE* file) const noexcept { (void)std::fclose(file); }
};

ReadStatus read_text(const std::string& path, std::string& text) {
    text.clear();
    std::unique_ptr<std::FILE, FileCloser> owner(std::fopen(path.c_str(), "rb"));
    std::FILE* file = owner.get();
    if (file == nullptr) return errno == ENOENT ? ReadStatus::Missing : ReadStatus::Failed;
    // Proc mount tables can be large, but a bounded snapshot must never read
    // an unbounded file through the deterministic fixture seam.
    constexpr std::size_t limit = std::size_t{1} << 20;
    char buffer[4096];
    bool ok = true;
    while (const std::size_t count = std::fread(buffer, 1, sizeof(buffer), file)) {
        if (count > limit - text.size()) { ok = false; break; }
        text.append(buffer, count);
    }
    ok = ok && std::ferror(file) == 0;
    return ok ? ReadStatus::Ok : ReadStatus::Failed;
}

std::string_view trimmed(std::string_view text) noexcept {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

bool unsigned_value(std::string_view text, std::size_t& value) noexcept {
    text = trimmed(text);
    if (text.empty()) return false;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}

bool absolute_path(std::string_view path) noexcept {
    if (path.empty() || path.front() != '/' || path.find('\0') != std::string_view::npos) return false;
    for (std::size_t pos = 1; pos < path.size();) {
        const auto end = path.find('/', pos);
        const auto part = path.substr(pos, end == std::string_view::npos ? end : end - pos);
        if (part == "." || part == ".." || part.empty()) return false;
        if (end == std::string_view::npos) break;
        pos = end + 1;
    }
    return true;
}

std::string unescape_mount(std::string_view value) {
    std::string decoded;
    for (std::size_t index = 0; index < value.size(); ++index) {
        if (value[index] == '\\') {
            if (index + 3 >= value.size()) return {};
            unsigned char character = 0;
            for (std::size_t digit = 1; digit <= 3; ++digit) {
                if (value[index + digit] < '0' || value[index + digit] > '7') return {};
                character = static_cast<unsigned char>(character * 8U +
                            static_cast<unsigned char>(value[index + digit] - '0'));
            }
            decoded.push_back(static_cast<char>(character));
            index += 3;
        } else {
            decoded.push_back(value[index]);
        }
    }
    return absolute_path(decoded) ? decoded : std::string{};
}

bool below(std::string_view path, std::string_view root) noexcept {
    return root == "/" || path == root ||
           (path.starts_with(root) && path.size() > root.size() && path[root.size()] == '/');
}

std::size_t cpu_list_count(std::string_view text) noexcept {
    text = trimmed(text);
    std::size_t count = 0, previous = 0;
    bool first = true;
    while (!text.empty()) {
        const auto comma = text.find(',');
        const auto range = text.substr(0, comma);
        const auto dash = range.find('-');
        std::size_t start = 0, end = 0;
        if (!unsigned_value(range.substr(0, dash), start)) return 0;
        if (dash == std::string_view::npos) end = start;
        else if (!unsigned_value(range.substr(dash + 1), end)) return 0;
        if (end < start || (!first && start <= previous) ||
            end - start == std::numeric_limits<std::size_t>::max() ||
            end - start + 1 > std::numeric_limits<std::size_t>::max() - count) return 0;
        count += end - start + 1;
        first = false; previous = end;
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
        if (text.empty()) return 0;
    }
    return count;
}

bool kibibytes(std::string_view text, std::size_t& bytes) noexcept {
    text = trimmed(text);
    if (!text.ends_with("kB")) return false;
    text.remove_suffix(2);
    std::size_t kib = 0;
    if (!unsigned_value(text, kib) || kib > std::numeric_limits<std::size_t>::max() / 1024) return false;
    bytes = kib * 1024;
    return true;
}

void read_host(const std::string& proc_root, std::size_t system_cpus,
               std::vector<MemoryDomain>& domains, bool& complete) {
    std::string text;
    if (read_text(proc_root + "/meminfo", text) != ReadStatus::Ok) { complete = false; return; }
    MemoryDomain host;
    host.cpu_count = system_cpus;
    bool available = false;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        const std::string_view view(line);
        if (view.starts_with("MemAvailable:")) {
            available = kibibytes(view.substr(13), host.available_bytes);
        } else if (view.starts_with("MemTotal:")) {
            host.limit_known = kibibytes(view.substr(9), host.limit_bytes);
        }
    }
    if (available) domains.push_back(host);
    else complete = false;
}

// The file cache of a cgroup, which the kernel drops before it refuses memory, as MemAvailable counts it on the host.
std::size_t file_cache(const std::string& path) {
    std::string text;
    if (read_text(path + "/memory.stat", text) != ReadStatus::Ok) return 0;
    std::size_t total = 0;
    std::istringstream lines(text);
    std::string name, bytes;
    while (lines >> name >> bytes) {
        std::size_t value = 0;
        if ((name == "active_file" || name == "inactive_file") && unsigned_value(bytes, value))
            total += std::min(value, std::numeric_limits<std::size_t>::max() - total);
    }
    return total;
}

void read_cgroup_ancestors(const std::string& mount, std::string path,
                          std::size_t system_cpus,
                          std::vector<MemoryDomain>& domains, bool& complete) {
    for (;;) {
        // Missing controller files mean disabled only on an existing cgroup.
        // A moved/deleted membership or an unavailable mount is incomplete.
        std::error_code directory_error;
        if (!std::filesystem::is_directory(path, directory_error)) complete = false;
        std::string maximum, current, cpuset;
        const auto max_status = read_text(path + "/memory.max", maximum);
        const auto current_status = read_text(path + "/memory.current", current);
        if (max_status == ReadStatus::Ok && trimmed(maximum) != "max") {
            std::size_t limit = 0, used = 0;
            if (unsigned_value(maximum, limit) && current_status == ReadStatus::Ok &&
                unsigned_value(current, used)) {
                std::size_t cpus = system_cpus;
                if (read_text(path + "/cpuset.cpus.effective", cpuset) == ReadStatus::Ok) {
                    const auto count = cpu_list_count(cpuset);
                    if (count != 0) cpus = std::min(cpus, count);
                }
                used -= std::min(used, file_cache(path));
                domains.push_back({used >= limit ? 0 : limit - used, cpus, limit, true});
            } else {
                complete = false;
                // A readable hard limit still bounds headroom even when the
                // current usage was unavailable; zero must never turn unknown.
                if (unsigned_value(maximum, limit)) domains.push_back({limit, system_cpus, limit, true, false});
            }
        } else if (max_status == ReadStatus::Failed ||
                   current_status == ReadStatus::Failed ||
                   (max_status == ReadStatus::Missing && current_status == ReadStatus::Ok)) {
            complete = false;
        }
        // Missing controller files together are normal at the hierarchy root
        // or where the parent's subtree does not enable the memory controller.
        if (path == mount) break;
        const auto slash = path.rfind('/');
        path.resize(slash);
        if (path.empty()) path = "/";
    }
}

void read_cgroups(const std::string& proc_root, std::size_t system_cpus,
                  std::vector<MemoryDomain>& domains, bool& complete) {
    std::string text;
    if (read_text(proc_root + "/self/cgroup", text) != ReadStatus::Ok) { complete = false; return; }
    std::string membership;
    std::istringstream memberships(text);
    for (std::string line; std::getline(memberships, line);) {
        if (std::string_view(line).starts_with("0::")) { membership = line.substr(3); break; }
    }
    if (!absolute_path(membership)) { complete = false; return; }
    if (read_text(proc_root + "/self/mountinfo", text) != ReadStatus::Ok) { complete = false; return; }
    std::istringstream mounts(text);
    bool found = false;
    bool root_visible = false;
    for (std::string line; std::getline(mounts, line);) {
        if (line.find(" - cgroup2 ") == std::string::npos) continue;
        std::istringstream fields(line);
        std::vector<std::string> values;
        for (std::string value; fields >> value;) values.push_back(std::move(value));
        const auto separator = std::find(values.begin(), values.end(), "-");
        if (values.size() < 10 || separator == values.end() ||
            std::distance(separator, values.end()) < 4 || *(separator + 1) != "cgroup2") continue;
        const std::string root = unescape_mount(values[3]);
        const std::string mount = unescape_mount(values[4]);
        if (root.empty() || mount.empty() || !below(membership, root)) continue;
        found = true;
        root_visible = root_visible || root == "/";
        std::string relative = root == "/" ? membership.substr(1) : membership.substr(root.size());
        if (!relative.empty() && relative.front() == '/') relative.erase(0, 1);
        const std::string path = relative.empty() ? mount : mount + (mount == "/" ? "" : "/") + relative;
        read_cgroup_ancestors(mount, path, system_cpus, domains, complete);
    }
    if (!found || !root_visible) complete = false;
}

}  // namespace

namespace detail {
Snapshot read_procfs_snapshot(const char* proc_root, std::size_t system_cpus) noexcept {
    Snapshot answer;
    try {
        answer.complete = proc_root != nullptr;
        if (answer.complete) {
            system_cpus = std::max(std::size_t{1}, system_cpus);
            read_host(proc_root, system_cpus, answer.domains, answer.complete);
            read_cgroups(proc_root, system_cpus, answer.domains, answer.complete);
        }
    } catch (...) {
        // Leave empty/incomplete fallback facts on error. Callers must not
        // regain unknown credit after losing an observed constraint.
        answer.domains.clear();
        answer.complete = false;
        answer.growth_blocked = true;
    }
    return answer;
}

MemoryDomain address_space_domain(const char* proc_root,
                                  std::size_t limit_bytes,
                                  bool& complete) noexcept {
    MemoryDomain answer{0, 1, limit_bytes, true};
    try {
        std::string text;
        if (proc_root != nullptr &&
            read_text(std::string(proc_root) + "/self/status", text) == ReadStatus::Ok) {
            std::istringstream lines(text);
            for (std::string line; std::getline(lines, line);) {
                const std::string_view view(line);
                std::size_t used = 0;
                if (view.starts_with("VmSize:") && kibibytes(view.substr(7), used)) {
                    answer.available_bytes = used >= limit_bytes ? 0 : limit_bytes - used;
                    return answer;
                }
            }
        }
    } catch (...) {
        // A known finite address limit with unknown usage affords no growth.
    }
    complete = false;
    answer.usage_known = false;
    return answer;
}
}  // namespace detail

#if defined(__APPLE__)
namespace {

// The Darwin reading: one host domain, from the Mach page statistics.
//
// What counts as available. MemAvailable is free memory plus the page cache
// the kernel can drop without swapping; anonymous memory is never in it. The
// estimate taken here is free_count, in which the kernel already counts the
// speculative read-ahead pages, plus an upper bound on the pages that are
// both file-backed and inactive, the cache no running program is using.
// That count is not published. It is at most inactive_count, which also
// holds anonymous pages the kernel can only compress or swap, and at most
// external_page_count less the speculative pages already counted, which
// also holds mapped files in active use; the smaller of the two is added.
// Purgeable pages are anonymous and the statistics do not say which queue
// holds them, so they are left out.
//
// What the number means. Under pressure macOS compresses anonymous pages
// before it swaps them. Neither the compressor's own pages nor what
// compressing would free is counted, so this is estimated headroom: what an
// allocation can take before the compressor runs. It falls under pressure.
//
// The limit and the CPU count. hw.memsize is the limit and bounds the
// available figure. The domain's CPU count is the active CPU count
// cpu_budget() starts from: macOS has no affinity mask, so the share by
// process count infers one process unless the OpenMP runtime sees fewer
// processors than the kernel reports.
//
// What is not read. There is no cgroup analogue, so the host is the only
// domain, and a finite RLIMIT_AS adds no address-space domain: the snapshot
// is the physical-memory facts alone. A failed call, or a key the kernel does
// not report, leaves the snapshot empty and incomplete, which every caller
// resolves as it does the unknown platform; nothing here throws.
Snapshot read_mach_snapshot() noexcept {
    Snapshot answer;
    try {
        const std::size_t limit = darwin::installed_memory_bytes();
        const int cpus = darwin::cpu_topology().active_cpus;
        vm_statistics64_data_t pages{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        vm_size_t page_bytes = 0;
        // Every mach_host_self() call takes one more reference to the host
        // port; it is given back whatever the two readings answered.
        const mach_port_t host = mach_host_self();
        const bool counted =
            host_statistics64(host, HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&pages), &count) == KERN_SUCCESS &&
            host_page_size(host, &page_bytes) == KERN_SUCCESS;
        (void)mach_port_deallocate(mach_task_self(), host);
        if (!counted || page_bytes == 0 || limit == 0 || cpus <= 0) return answer;
        const std::uint64_t file_backed =
            pages.external_page_count > pages.speculative_count
                ? pages.external_page_count - pages.speculative_count : 0;
        const std::uint64_t droppable =
            std::min<std::uint64_t>(pages.inactive_count, file_backed);
        const std::uint64_t available =
            (std::uint64_t{pages.free_count} + droppable) * page_bytes;
        MemoryDomain host_domain;
        host_domain.available_bytes =
            static_cast<std::size_t>(std::min<std::uint64_t>(available, limit));
        host_domain.cpu_count = static_cast<std::size_t>(cpus);
        host_domain.limit_bytes = limit;
        host_domain.limit_known = true;
        answer.domains.push_back(host_domain);
        answer.complete = true;
    } catch (...) {
        // As on the procfs path: a domain that was read and could not be
        // stored blocks growth.
        answer.domains.clear();
        answer.complete = false;
        answer.growth_blocked = true;
    }
    return answer;
}

}  // namespace
#endif

Snapshot snapshot() noexcept {
#if defined(__linux__)
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    const auto system_cpus = online > 0 ? static_cast<std::size_t>(online) : std::size_t{1};
    auto answer = detail::read_procfs_snapshot("/proc", system_cpus);
    rlimit limit{};
    if (getrlimit(RLIMIT_AS, &limit) != 0) {
        answer.complete = false;
    } else if (limit.rlim_cur != RLIM_INFINITY) {
        const auto maximum = std::numeric_limits<std::size_t>::max();
        const std::size_t bytes = std::cmp_greater(limit.rlim_cur, maximum)
            ? maximum : static_cast<std::size_t>(limit.rlim_cur);
        const auto domain = detail::address_space_domain("/proc", bytes, answer.complete);
        try {
            answer.domains.push_back(domain);
        } catch (...) {
            answer.complete = false;
            // Even an empty domain vector must preserve the known constraint:
            // a zero reserve must not convert this failure to unknown credit.
            answer.growth_blocked = true;
        }
    }
    return answer;
#elif defined(__APPLE__)
    return read_mach_snapshot();
#elif defined(_WIN32)
    // One host domain: the free physical memory, or what is left to commit where that is less, since Windows refuses an
    // allocation beyond its commit limit.
    Snapshot answer;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) == 0) return answer;
    MemoryDomain host;
    host.available_bytes = static_cast<std::size_t>(std::min(status.ullAvailPhys, status.ullAvailPageFile));
    host.cpu_count = static_cast<std::size_t>(std::max(windows::cpu_topology().active_cpus, 1));
    host.limit_bytes = static_cast<std::size_t>(status.ullTotalPhys);
    host.limit_known = true;
    try {
        answer.domains.push_back(host);
        answer.complete = true;
    } catch (...) {
        answer.growth_blocked = true;
    }
    return answer;
#else
    return {};
#endif
}

}  // namespace ldpc::runtime::memory
