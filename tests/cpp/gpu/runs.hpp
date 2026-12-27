// The runs of a CUDA test program, named by its first argument; without one the first run of the table is made.
// "<name>-sanitize" asks for the smaller panel of a run, which fits a memory or race checker. Exit 77: no device.
#pragma once

#include "../support/check.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

// Thrown by a run that this device has no case for.
struct Skip : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Run {
    std::string_view name;
    void (*make)(bool bounded);
};

template <std::size_t N>
int make_run(const Run (&runs)[N], int argc, char** argv) {
    constexpr std::string_view suffix = "-sanitize";
    std::string_view name = argc > 1 ? std::string_view(argv[1]) : runs[0].name;
    const bool bounded = name.ends_with(suffix);
    if (bounded) name.remove_suffix(suffix.size());
    for (const Run& run : runs) {
        if (run.name != name || argc > 2) continue;
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
        try {
            run.make(bounded);
            return ldpc_test::finish();
        } catch (const Skip& reason) {
            std::cout << name << ": skipped, " << reason.what() << '\n';
            return 77;
        } catch (const std::exception& error) {
            std::cerr << name << ": " << error.what() << '\n';
            return 1;
        }
    }
    std::cerr << "the runs of this program:";
    for (const Run& run : runs) std::cerr << ' ' << run.name;
    std::cerr << '\n';
    return 1;
}

// A program of one run, called "all".
inline int make_run(void (*make)(bool bounded), int argc, char** argv) {
    const Run runs[] = {{"all", make}};
    return make_run(runs, argc, argv);
}
