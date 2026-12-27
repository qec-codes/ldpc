// sector_joint_loops.hpp
//
// JointLoops makes a whole correction cheaper: a list of a model's faults (its
// stochastic parents, over both sectors) that explains a syndrome.
//
// - A loop takes two or three faults of the correction out and puts one or two
//   others in. Every check and the class word stay as they are. The faults that
//   leave open at least one check, and of three one is near both others: they
//   share a check, or one fault touches both. A fault without a check neither
//   leaves nor enters, and of faults that flip the same only the cheapest
//   enters, the lowest on a tie.
// - improve() takes the loop that saves most until none saves. Among loops that
//   save the same the one with the lowest entering faults comes first, then the
//   one with the lowest leaving faults (their numbers, ascending; one entering
//   fault comes before two that begin with it).
// - Two limits, read off the correction alone: more than kMostFaults faults come
//   back as they are, and the loops end with the pass that brings the sets of
//   three looked at above kMostSets. A pass looks at each set of three that holds
//   a fault of the last loop, the first pass at every one.
// - Prices are whole numbers (whole_price), so a sum depends on no order. They
//   are read from the model's llr at each call: the tables hold the structure
//   alone and stay valid under other priors.
// - The object is const after its construction and every thread may read it. A
//   JointLoopScratch belongs to one thread, and improve() allocates nothing.
// - The corrections of one shot have many faults in common. A scratch keeps what
//   the calls of a shot have found, and a set of faults that one of them has
//   looked at costs the later ones nothing. It counts towards the limit in each,
//   so every answer is that of a call alone.
//
// The tables are flat arrays of offsets, numbers and bits (JointLoopTables,
// sector_joint_tables.hpp). The search over them is
// simd/sector_joint_search.inc, compiled for the baseline processor and for
// AVX2; both take the same loops.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_JOINT_LOOPS_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_JOINT_LOOPS_HPP

#include "../../../utils/seed.hpp"
#include "../simd/sector_simd.hpp"
#include "sector_joint_tables.hpp"
#include "sector_model.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace ldpc::sector_detail {

// One thread's scratch, sized by JointLoops::prepare.
struct JointLoopScratch {
    std::vector<int> place, check, list;
    std::vector<std::uint64_t> met, beside, sets, row, work;
    std::vector<JointLoop> loops;
    JointLoopShot shot{};
    std::size_t stride = 0;
};

class JointLoops {
    using Check = JointLoopTables::Check;

public:
    static constexpr int kMostFaults = kMostLoopFaults;

    JointLoops() = default;
    // `class_word`, one word a fault (empty: none), is linear: a loop's words cancel.
    explicit JointLoops(const SectorModel& model, std::span<const std::uint64_t> class_word = {},
                        runtime::CpuSimdBackend cap = runtime::CpuSimdBackend::Avx512)
        : search_(sector_simd::select_joint_search(cap)) {
        const int faults = model.parent_count(), checks = model.detector_count();
        const int* const fault_ptr = model.parent_det_ptr().data();
        const int* const fault_check = model.parent_det_ind().data();
        const int* const check_ptr = model.det_parent_ptr().data();
        const int* const check_fault = model.det_parent_ind().data();
        // Keys: the class word and a random word a check, which are not those of commit_words.
        std::vector<std::uint64_t> word(static_cast<std::size_t>(checks));
        for (std::size_t c = 0; c < word.size(); ++c) word[c] = utils::splitmix64_mix(UINT64_C(0xD1B54A32D192ED03) * (c + 1U));
        key_.resize(static_cast<std::size_t>(faults));
        for (int f = 0; f < faults; ++f) {
            std::uint64_t key = class_word.empty() ? 0U : class_word[static_cast<std::size_t>(f)];
            for (int e = fault_ptr[f]; e < fault_ptr[f + 1]; ++e) key ^= word[static_cast<std::size_t>(fault_check[e])];
            key_[static_cast<std::size_t>(f)] = key;
            most_checks_ = std::max(most_checks_, fault_ptr[f + 1] - fault_ptr[f]);
        }
        // From a key back to its fault, the lowest of those with one key; the others hang on it.
        int bits = 6;
        while ((std::size_t{3} << bits) < 4U * key_.size()) ++bits;
        slot_shift_ = 64 - bits;
        filter_shift_ = slot_shift_ + 3;
        slot_.assign(std::size_t{1} << bits, -1);
        filter_.assign(std::size_t{1} << (bits - 3), 0U);
        for (int f = 0; f < faults; ++f) {
            const std::uint64_t key = key_[static_cast<std::size_t>(f)];
            if (fault_ptr[f] == fault_ptr[f + 1]) continue;  // opens no check: never enters
            std::size_t at = key >> slot_shift_;
            while (slot_[at] >= 0 && key_[static_cast<std::size_t>(slot_[at])] != key) at = (at + 1U) & (slot_.size() - 1U);
            if (slot_[at] < 0) {
                slot_[at] = f;
                filter_[key >> filter_shift_] |= std::uint64_t{1} << (key & 63U) | std::uint64_t{1} << (key >> 6 & 63U);
                continue;
            }
            if (twin_.empty()) twin_.assign(key_.size(), -1);
            twin_[static_cast<std::size_t>(f)] = std::exchange(twin_[static_cast<std::size_t>(slot_[at])], f);
        }
        // The checks beside each check, and for each of them the faults that set both.
        check_.resize(static_cast<std::size_t>(checks) + 1U);
        std::vector<std::uint64_t> wide;  // one check's rows, a place for each check around it; all 0 between checks
        for (int c = 0; c < checks; ++c) {
            const int begin = check_ptr[c], end = check_ptr[c + 1], words = (end - begin + 63) / 64;
            most_words_ = std::max(most_words_, words);
            int low = c, high = c;  // a fault's checks ascend
            for (int e = begin; e < end; ++e) {
                low = std::min(low, fault_check[fault_ptr[check_fault[e]]]);
                high = std::max(high, fault_check[fault_ptr[check_fault[e] + 1] - 1]);
            }
            const int first = low / 64, blocks = high / 64 - first + 1;
            wide.resize(std::max(wide.size(), static_cast<std::size_t>(blocks * 64) * static_cast<std::size_t>(words)));
            for (int e = begin; e < end; ++e) {
                const std::uint64_t bit = std::uint64_t{1} << ((e - begin) % 64);
                for (int k = fault_ptr[check_fault[e]]; k < fault_ptr[check_fault[e] + 1]; ++k)
                    wide[static_cast<std::size_t>((fault_check[k] - first * 64) * words + (e - begin) / 64)] |= bit;
            }
            for (int w = 0; w < words; ++w) wide[static_cast<std::size_t>((c - first * 64) * words + w)] = 0U;
            check_[static_cast<std::size_t>(c)] = {beside_.size(), row_.size(), first, words};
            std::uint32_t before = 0;
            for (int block = 0; block < blocks; ++block) {
                std::uint64_t* const from = wide.data() + block * 64 * words;
                // Which of the 64 checks have a row: a byte each, then eight bytes of 0 or 1 as eight bits.
                std::uint8_t has[64] = {};
                for (int w = 0; w < words; ++w)
                    for (int k = 0; k < 64; ++k) has[k] |= static_cast<std::uint8_t>(from[k * words + w] != 0U);
                std::uint64_t bits = 0;
                for (int k = 0; k < 64; k += 8) {
                    std::uint64_t eight;
                    std::memcpy(&eight, has + k, 8);
                    bits |= (eight * UINT64_C(0x0102040810204080)) >> 56 << k;
                }
                beside_.push_back(bits);
                before_.push_back(before);
                const int here = std::popcount(bits);
                before += static_cast<std::uint32_t>(here);
                row_.resize(row_.size() + static_cast<std::size_t>(here * words));
                for (std::uint64_t* to = row_.data() + row_.size() - here * words; bits; bits &= bits - 1U, to += words)
                    for (int k = std::countr_zero(bits), w = 0; w < words; ++w) to[w] = std::exchange(from[k * words + w], 0U);
            }
        }
        check_.back().beside = beside_.size();
        for (auto* words : {&beside_, &row_}) words->shrink_to_fit();
        before_.shrink_to_fit();
    }

    // The bytes of the tables.
    std::size_t bytes() const noexcept {
        return key_.capacity() * 8U + (slot_.capacity() + twin_.capacity()) * 4U + filter_.capacity() * 8U +
               check_.capacity() * sizeof(Check) + (beside_.capacity() + row_.capacity()) * 8U + before_.capacity() * 4U;
    }

    // Sizes a thread's scratch. improve() allocates nothing on a prepared one.
    void prepare(JointLoopScratch& s) const {
        const std::size_t all = check_.size() - 1U;
        // Room for the checks of 128 faults and of the two that one loop puts in.
        const std::size_t room = std::min(all, static_cast<std::size_t>(kMostFaults + 2) * static_cast<std::size_t>(most_checks_));
        s.place.assign(all, 0);
        s.met.assign((all + 63U) / 64U, 0U);
        s.check.resize(room);
        s.stride = (room + 511U) / 512U * 8U;
        s.beside.resize(room * s.stride);
        s.sets.resize(static_cast<std::size_t>(kMostFaults) * s.stride);
        s.row.resize(static_cast<std::size_t>(most_words_));
        s.list.resize(static_cast<std::size_t>(most_words_) * 64U);
        s.work.resize(11U * s.stride);
        s.loops.resize(1024U);
        s.shot = {};
    }

    // The tables with the matrix and the prices of `model`, the one of the constructor or one with other priors.
    JointLoopTables tables(const SectorModel& model) const noexcept {
        return {model.parent_det_ptr().data(), model.parent_det_ind().data(), model.det_parent_ptr().data(), model.det_parent_ind().data(),
                model.llr().data(), key_.data(), slot_.data(), twin_.empty() ? nullptr : twin_.data(), filter_.data(), check_.data(),
                beside_.data(), before_.data(), row_.data(), slot_.size() - 1U, slot_shift_, filter_shift_,
                static_cast<int>(check_.size()) - 1, most_checks_};
    }

    // Takes the loops out of `faults` (ascending, each once, `count` of them), in place, and returns what they save in
    // units of whole_price. `count` never grows. `same_shot`: the last call with this scratch had the same model and
    // prices, and what it found holds.
    std::int64_t improve(const SectorModel& model, JointLoopScratch& s, int* faults, int& count, bool same_shot = false) const noexcept {
        const JointLoopSpace space{s.place.data(), s.met.data(), s.check.data(), s.beside.data(), s.sets.data(), s.row.data(), s.list.data(),
                                   s.work.data(), s.loops.data(), &s.shot, s.stride, s.loops.size(), static_cast<int>(s.check.size())};
        return search_(tables(model), space, faults, count, same_shot);
    }

private:
    JointSearch search_ = nullptr;
    int most_checks_ = 0, most_words_ = 0;  // of one fault; of a row of one check's faults
    int slot_shift_ = 58, filter_shift_ = 61;
    std::vector<std::uint64_t> key_, filter_, beside_, row_;
    std::vector<int> slot_, twin_;
    std::vector<Check> check_;
    std::vector<std::uint32_t> before_;
};

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_JOINT_LOOPS_HPP
