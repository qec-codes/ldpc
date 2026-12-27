// Fault injection for the shared successful-capsule-before-release boundary.
#include "ldpc/runtime/output_allocator.hpp"
#include <cassert>
#include <cstdio>
#include <memory>
#include <stdexcept>

struct Tracked {
    int* destroyed;
    ~Tracked() { ++*destroyed; }
};

int main() {
    int destroyed = 0;
    {
        auto storage = std::make_unique<Tracked>(&destroyed);
        try {
            auto capsule = ldpc::runtime::transfer_output_ownership(storage,
                [](Tracked*) -> std::unique_ptr<Tracked> { throw std::bad_alloc(); });
            assert(false);
        } catch (const std::bad_alloc&) {
            assert(storage && destroyed == 0);
        }
    }
    assert(destroyed == 1);
    try {
        auto storage = std::make_unique<Tracked>(&destroyed);
        auto capsule = ldpc::runtime::transfer_output_ownership(storage,
            [](Tracked* pointer) { return std::unique_ptr<Tracked>(pointer); });
        assert(!storage && destroyed == 1);
        throw std::runtime_error("array factory failed");
    } catch (const std::runtime_error&) {
        assert(destroyed == 2);
    }
    std::printf("output ownership: PASS\n");
}
