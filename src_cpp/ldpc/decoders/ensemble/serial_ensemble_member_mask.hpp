// serial_ensemble_member_mask.hpp
//
// A set of ensemble members as a bit mask, in one word up to 64 members and two
// words up to 128. It has nothing to do with the masks of SIMD lanes.
//
// - The two-word mask does not convert to an integer. A caller names the word
//   it reads, so member 64 cannot be lost in a truncation.
// - A member id or count that is out of range is refused before any shift.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_MEMBER_MASK_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_MEMBER_MASK_HPP

#include "../../core/error.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ldpc::ensemble_detail {

template <std::size_t WordCount>
class MemberMask {
    static_assert(WordCount == 1U || WordCount == 2U);

public:
    static constexpr std::size_t kWordBits = 64U;
    static constexpr std::size_t kCapacity = WordCount * kWordBits;
    using Words = std::array<std::uint64_t, WordCount>;

    constexpr MemberMask() noexcept = default;
    explicit constexpr MemberMask(Words words) noexcept : words_(words) {}

    // A zero-member prefix is the empty mask. A prefix beyond this value's
    // capacity is an error.
    static constexpr MemberMask all(std::size_t count) {
        if (count > kCapacity) {
            LDPC_THROW("serial ensemble member-mask count exceeds capacity");
        }
        Words words{};
        for (std::size_t word = 0; word < WordCount; ++word) {
            const std::size_t first = word * kWordBits;
            const std::size_t live = count > first ? count - first : 0U;
            words[word] = live >= kWordBits
                              ? std::numeric_limits<std::uint64_t>::max()
                              : ((std::uint64_t{1} << live) - 1U);
        }
        return MemberMask(words);
    }

    static constexpr MemberMask single(std::size_t member) {
        MemberMask result;
        result.set(member);
        return result;
    }

    constexpr void set(std::size_t member) {
        validate_member(member);
        words_[member / kWordBits] |=
            std::uint64_t{1} << (member % kWordBits);
    }

    constexpr void reset(std::size_t member) {
        validate_member(member);
        words_[member / kWordBits] &=
            ~(std::uint64_t{1} << (member % kWordBits));
    }

    constexpr bool test(std::size_t member) const {
        validate_member(member);
        return (words_[member / kWordBits] &
                (std::uint64_t{1} << (member % kWordBits))) != 0U;
    }

    constexpr void clear() noexcept { words_ = {}; }

    constexpr bool empty() const noexcept {
        for (const auto word : words_) {
            if (word != 0U) {
                return false;
            }
        }
        return true;
    }

    constexpr int count() const noexcept {
        int result = 0;
        for (const auto word : words_) {
            result += std::popcount(word);
        }
        return result;
    }

    // Both iteration entries return kCapacity for an empty mask. No sentinel
    // is shifted or used as a member ID, including repeated empty pops.
    constexpr std::size_t first() const noexcept {
        for (std::size_t word = 0; word < WordCount; ++word) {
            if (words_[word] != 0U) {
                return word * kWordBits +
                       static_cast<std::size_t>(std::countr_zero(words_[word]));
            }
        }
        return kCapacity;
    }

    constexpr std::size_t pop_first() noexcept {
        for (std::size_t word = 0; word < WordCount; ++word) {
            if (words_[word] != 0U) {
                const auto member = word * kWordBits +
                    static_cast<std::size_t>(std::countr_zero(words_[word]));
                words_[word] &= words_[word] - 1U;
                return member;
            }
        }
        return kCapacity;
    }

    constexpr const Words& words() const noexcept { return words_; }
    constexpr std::uint64_t low_word() const noexcept { return words_[0]; }
    constexpr std::uint64_t high_word() const noexcept {
        if constexpr (WordCount == 2U) {
            return words_[1];
        }
        return 0U;
    }

    constexpr MemberMask& operator&=(const MemberMask& other) noexcept {
        for (std::size_t word = 0; word < WordCount; ++word) {
            words_[word] &= other.words_[word];
        }
        return *this;
    }

    constexpr MemberMask& operator|=(const MemberMask& other) noexcept {
        for (std::size_t word = 0; word < WordCount; ++word) {
            words_[word] |= other.words_[word];
        }
        return *this;
    }

    constexpr MemberMask& operator^=(const MemberMask& other) noexcept {
        for (std::size_t word = 0; word < WordCount; ++word) {
            words_[word] ^= other.words_[word];
        }
        return *this;
    }

    friend constexpr MemberMask operator&(MemberMask left,
                                           const MemberMask& right) noexcept {
        return left &= right;
    }

    friend constexpr MemberMask operator|(MemberMask left,
                                           const MemberMask& right) noexcept {
        return left |= right;
    }

    friend constexpr MemberMask operator^(MemberMask left,
                                           const MemberMask& right) noexcept {
        return left ^= right;
    }

    friend constexpr MemberMask operator~(MemberMask mask) noexcept {
        for (auto& word : mask.words_) {
            word = ~word;
        }
        return mask;
    }

    friend constexpr bool operator==(const MemberMask&,
                                       const MemberMask&) noexcept = default;

private:
    static constexpr void validate_member(std::size_t member) {
        if (member >= kCapacity) {
            LDPC_THROW("serial ensemble member-mask ID exceeds capacity");
        }
    }

    Words words_{};
};

using MemberMask128 = MemberMask<2U>;

}  // namespace ldpc::ensemble_detail

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_MEMBER_MASK_HPP
