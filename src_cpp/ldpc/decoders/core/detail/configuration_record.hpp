// configuration_record.hpp
//
// The configuration of a decoder as ordered fields with a stable digest, for its readback.
//
// Hash scalars by their bit patterns and give every length explicitly. Never hash an object's address or a number
// printed in the locale's format. Add fields through the shared setters.

#pragma once
#include <bit>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc::detail {
inline std::string configuration_hex(std::uint64_t value) {
    std::string result(16, '0');
    for (unsigned i = 0; i < 16; ++i)
        result[15-i] = "0123456789abcdef"[(value >> (4*i)) & 15];
    return result;
}
// A compact provenance fingerprint (FNV-1a, a 64-bit hash over bytes); it is no
// cryptographic proof of equality.
// Keep the typed fields beside it; correctness comparisons still compare payloads.
class ConfigurationDigest {
    std::uint64_t state_ = 14695981039346656037ULL;
public:
    void byte(std::uint8_t value) noexcept { state_ = (state_ ^ value) * 1099511628211ULL; }
    void word(std::uint64_t value) noexcept {
        for (int i = 0; i < 8; ++i) { byte(std::uint8_t(value)); value >>= 8; }
    }
    void text(std::string_view value) noexcept {
        word(value.size());
        for (unsigned char c : value) byte(c);
    }
    template<class T> void scalar(T value) noexcept {
        if constexpr (std::is_floating_point_v<T>) {
            byte(sizeof(T) == 4 ? 'f' : 'd');
            if constexpr (sizeof(T) == 4) word(std::bit_cast<std::uint32_t>(value));
            else word(std::bit_cast<std::uint64_t>(value));
        } else {
            byte('i'); word(static_cast<std::uint64_t>(value));
        }
    }
    template<class T> void range(std::span<const T> values) noexcept {
        word(values.size());
        for (const auto value : values) scalar(value);
    }
    std::string hex() const {
        return configuration_hex(state_);
    }
};

struct ConfigurationRecord {
    std::vector<std::pair<std::string, std::string>> fields;
    void set(std::string key, std::string value) {
        for (auto& field : fields) if (field.first == key) {
            field.second = std::move(value); return;
        }
        fields.emplace_back(std::move(key), std::move(value));
    }
    template<class T> void number(std::string key, T value) {
        if constexpr (std::is_floating_point_v<T>) {
            // Bit spelling preserves signed zero and avoids locale/decimal drift.
            if constexpr (sizeof(T) == 4)
                set(std::move(key), "f32:" + configuration_hex(std::bit_cast<std::uint32_t>(value)));
            else set(std::move(key), "f64:" + configuration_hex(std::bit_cast<std::uint64_t>(value)));
        } else if constexpr (std::is_enum_v<T>)
            set(std::move(key), std::to_string(static_cast<std::underlying_type_t<T>>(value)));
        else set(std::move(key), std::to_string(value));
    }
    template<class T> void array(std::string key, std::span<const T> value) {
        ConfigurationDigest d; d.range(value);
        set(key + ".count", std::to_string(value.size()));
        set(key + ".fnv1a64", d.hex());
    }
    template<class T> void array(std::string key, const std::vector<T>& value) {
        array(std::move(key), std::span<const T>(value));
    }
    std::string fingerprint() const {
        ConfigurationDigest d;
        for (const auto& [key, value] : fields) { d.text(key); d.text(value); }
        return "fnv1a64:" + d.hex();
    }
};
} // namespace ldpc::detail
