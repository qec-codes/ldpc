// sector_joint_tables.hpp
//
// What the search of the joint repair's loops reads and writes: records of
// plain pointers and numbers. sector_joint_loops.hpp says what a loop is, makes
// the tables and calls the search; simd/sector_joint_search.inc is the search.
//
// - JointLoopTables: the tables, one flat array each, and the model's matrix
//   and prices. They can be copied anywhere as they are.
// - JointLoopSpace: one thread's working memory.
//
// The vector units include this header, so its one function is always inlined.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_JOINT_TABLES_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_JOINT_TABLES_HPP

#include "../../../core/platform.hpp"

#include <cstddef>
#include <cstdint>

namespace ldpc::sector_detail {

// A price as a whole number of 2^-20, the unit of the joint repair: floor(llr 2^20 + 1/2), at most 2^40.
LDPC_ALWAYS_INLINE std::int64_t whole_price(double llr) noexcept {
    const double price = (llr < 1048576.0 ? llr : 1048576.0) * 1048576.0 + 0.5;
    const auto whole = static_cast<std::int64_t>(price);
    return whole - static_cast<std::int64_t>(static_cast<double>(whole) > price);
}

// What the search reads. No pointer owns anything.
struct JointLoopTables {
    struct Check {
        std::size_t beside = 0;  // its first word in `beside` and `before`
        std::size_t row = 0;     // its first word in `row`: row_words for each check beside it, in their order
        int first = 0;           // the word of the check numbers that its words of `beside` begin with
        int row_words = 0;       // a bit for each fault of the check, in the model's order
    };
    // the model's: the checks of each fault, the faults of each check, the prices
    const int* fault_ptr;
    const int* fault_check;
    const int* check_ptr;
    const int* check_fault;
    const double* llr;
    // JointLoops's
    const std::uint64_t* key;     // [fault] what it flips
    const int* slot;              // the faults by key, from key >> slot_shift on; -1: free
    const int* twin;              // [fault] the next one with the same key; null: no two have one key
    const std::uint64_t* filter;  // two bits a key in the word key >> filter_shift: most keys that no fault has end here
    const Check* check;           // [check + 1]
    const std::uint64_t* beside;  // the checks that some fault sets with this one, as bits by check number
    const std::uint32_t* before;  // how many of them stand before each word
    const std::uint64_t* row;
    std::size_t slot_mask;
    int slot_shift, filter_shift;
    int checks, most_checks;      // of the model; of one fault
};

struct JointLoop {
    std::int64_t saving;
    int first, second;       // the entering faults, ascending; second -1: one alone
    std::int8_t leaving[3];  // slots, -1: none
};

// A longer correction stays as it is, and the joint repair does not take it.
inline constexpr int kMostLoopFaults = 128;
inline constexpr std::int64_t kMostLoopSets = 65536;

struct JointSlotBits {
    std::uint64_t low, high;
};

// What a thread knows of a shot. A fault that it has met keeps a slot until the slot is needed. The searches are
// numbered modulo 64: a set of faults that were in the correction at one of them has been looked at, and its loops are
// in the list as long as each fault keeps its slot.
struct JointLoopShot {
    JointSlotBits held;                       // the slots with a fault
    JointSlotBits live[64];                   // [search] those of the correction
    std::uint64_t searches[kMostLoopFaults];  // [slot] the searches that had its fault in the correction, as bits
    std::uint64_t key[kMostLoopFaults];
    std::int64_t price[kMostLoopFaults];
    JointSlotBits near[kMostLoopFaults];  // the held faults near this one
    int fault[kMostLoopFaults];           // -1: none
    int slots;                            // the first ones, a multiple of 16; the others were never used
    int searched, checks;                 // how many so far
    std::size_t loops;
};

// Where the search works. It numbers the checks that the shot's faults set in the order in which it meets them.
struct JointLoopSpace {
    int* place;             // [check] its number + 1, 0: not met
    std::uint64_t* met;     // the same as bits
    int* check;             // [room] by number
    std::uint64_t* beside;  // [room][stride] by number, the numbers that some fault sets with this one, itself among them
    std::uint64_t* sets;    // [stride][128] by word and slot, the numbers that the slot's fault sets
    std::uint64_t* row;     // one check's faults
    int* list;              // those that may enter
    std::uint64_t* work;    // eleven rows of bits by number
    JointLoop* loops;       // [most_loops]
    JointLoopShot* shot;
    std::size_t stride, most_loops;
    int room;
};

using JointSearch = std::int64_t (*)(const JointLoopTables&, const JointLoopSpace&, int* faults, int& count, bool same_shot) noexcept;

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_JOINT_TABLES_HPP
