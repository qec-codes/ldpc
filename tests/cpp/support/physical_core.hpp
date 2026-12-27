// The processors of this process and their cores, read from Linux and not from the library, and trees of files such as the
// kernel publishes.
#ifndef LDPC_TESTS_CPP_SUPPORT_PHYSICAL_CORE_HPP
#define LDPC_TESTS_CPP_SUPPORT_PHYSICAL_CORE_HPP

#include "check.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

#if defined(__linux__)
#include <sched.h>
#endif
#if !defined(_WIN32)
#include <unistd.h>  // mkdtemp on macOS
#endif

namespace ldpc_test {

// The number that a file of a processor starts with, or -1.
inline int first_of(int cpu, const std::string& file) {
    std::ifstream stream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/" + file);
    int first = -1;
    return stream >> first ? first : -1;
}

// The first processor of the list of its SMT siblings, or -1.
inline int core_of(int cpu) { return first_of(cpu, "topology/thread_siblings_list"); }

#if defined(__linux__)
using Cpus = std::set<int>;

inline Cpus mask_of_process() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    Cpus cpus;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0)
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(static_cast<std::size_t>(cpu), &mask)) cpus.insert(cpu);
    return cpus;
}
inline bool move_to(const Cpus& cpus) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (const int cpu : cpus) CPU_SET(static_cast<std::size_t>(cpu), &mask);
    return sched_setaffinity(0, sizeof(mask), &mask) == 0;
}

// The calling thread on other processors until the end of the scope.
class Moved {
public:
    explicit Moved(const Cpus& cpus) : before_(mask_of_process()) { expect(move_to(cpus), "the process keeps its mask"); }
    Moved(const Moved&) = delete;
    Moved& operator=(const Moved&) = delete;
    ~Moved() { expect(move_to(before_), "the mask of the process is not given back"); }

private:
    Cpus before_;
};
#endif

#if !defined(_WIN32)
// A directory of small files that is removed at the end of the scope.
class Tree {
public:
    Tree() {
        std::string name = (std::filesystem::canonical(std::filesystem::temp_directory_path()) / "ldpc_tree_XXXXXX").string();
        require(mkdtemp(name.data()) != nullptr, "no temporary directory");
        root = name;
    }
    Tree(const Tree&) = delete;
    Tree& operator=(const Tree&) = delete;
    ~Tree() {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
    void put(const std::string& file, const std::string& text) const {
        const std::filesystem::path path = root + "/" + file;
        std::filesystem::create_directories(path.parent_path());
        require(static_cast<bool>(std::ofstream(path) << text), "a file cannot be written");
    }
    std::string root;
};
#endif

}  // namespace ldpc_test

#endif  // LDPC_TESTS_CPP_SUPPORT_PHYSICAL_CORE_HPP
