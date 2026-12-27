// json.hpp
//
// A small reader for JSON (RFC 8259). It checks the whole text once and then returns views of it, so a long list of numbers
// needs no memory beyond the text. Strings keep their escapes. Integers are read as integers and never rounded.

#ifndef LDPC_CLI_JSON_HPP
#define LDPC_CLI_JSON_HPP

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

class Json {
public:
    // The value in `text`, which must outlive it.
    explicit Json(const std::string& text) {
        Cursor in{text.data(), text.data(), text.data() + text.size()};
        text_ = in.value(0);
        in.next();
        if (in.at != in.end) in.fail();
    }

    // Calls part(value) for each value of a list.
    template <class Part> void items(Part&& part) const {
        if (text_.front() != '[') refuse("a list");
        walk([&](std::string_view, std::string_view value) { part(Json(value)); });
    }
    // Calls part(name, value) for each member of an object.
    template <class Part> void members(Part&& part) const {
        if (text_.front() != '{') refuse("an object");
        walk([&](std::string_view name, std::string_view value) { part(std::string(name), Json(value)); });
    }

    // The value as a bool, a number, a string or a vector of these.
    template <class T> T as() const {
        if constexpr (std::is_same_v<T, bool>) {
            if (text_ != "true" && text_ != "false") refuse("true or false");
            return text_ == "true";
        } else if constexpr (std::is_same_v<T, std::string>) {
            if (text_.front() != '"') refuse("a string");
            return std::string(text_.substr(1, text_.size() - 2));
        } else if constexpr (std::is_integral_v<T>) {
            T value{};
            const char* const end = text_.data() + text_.size();
            const auto [stop, error] = std::from_chars(text_.data(), end, value);
            if (error != std::errc{} || stop != end) refuse("a whole number in the range of this option");
            return value;
        } else if constexpr (std::is_floating_point_v<T>) {
            const bool number = text_.front() == '-' || (text_.front() >= '0' && text_.front() <= '9');
            const double value = number ? std::strtod(text_.data(), nullptr) : 0.0;  // stops at the end of the number
            if (!number || std::abs(value) > std::numeric_limits<T>::max()) refuse("a number in the range of this option");
            return static_cast<T>(value);
        } else {
            T values;
            items([&](const Json& value) { values.push_back(value.as<typename T::value_type>()); });
            return values;
        }
    }

    // The characters of the value, such as 0.5 or "auto" with its quotes.
    std::string_view text() const { return text_; }

private:
    struct Cursor {
        const char *begin, *at, *end;

        [[noreturn]] void fail() const {
            throw std::runtime_error(at == end ? "the JSON text ends too early"
                                               : "the JSON text is broken at byte " + std::to_string(at - begin + 1));
        }
        // The next character that is not a space, or 0 at the end.
        char next() {
            while (at != end && (*at == ' ' || *at == '\n' || *at == '\r' || *at == '\t')) ++at;
            return at == end ? '\0' : *at;
        }
        bool is(char wanted) const { return at != end && *at == wanted; }
        void take(char wanted) {
            if (!is(wanted)) fail();
            ++at;
        }
        void digits() {
            if (at == end || *at < '0' || *at > '9') fail();
            while (at != end && *at >= '0' && *at <= '9') ++at;
        }
        void number() {
            if (is('-')) ++at;
            if (is('0')) ++at;
            else digits();
            if (is('.')) ++at, digits();
            if (is('e') || is('E')) {
                ++at;
                if (is('+') || is('-')) ++at;
                digits();
            }
        }
        std::string_view string() {
            take('"');
            const char* const from = at;
            for (; at != end && *at != '"'; ++at)
                if (static_cast<unsigned char>(*at) < ' ' || (*at == '\\' && ++at == end)) fail();
            take('"');
            return {from, static_cast<std::size_t>(at - 1 - from)};
        }
        // Passes one value and returns its text.
        std::string_view value(int depth) {
            const char first = next();
            const char* const from = at;
            const std::string_view word = first == 't' ? "true" : first == 'f' ? "false" : first == 'n' ? "null" : "";
            if (first == '{' || first == '[') {
                if (depth == 64) fail();
                parts(depth, [](std::string_view, std::string_view) {});
            } else if (first == '"') {
                string();
            } else if (!word.empty()) {
                for (const char letter : word) take(letter);
            } else {
                number();
            }
            return {from, static_cast<std::size_t>(at - from)};
        }
        // Passes the object or the list that starts here and calls part(name, text) for each of its values.
        template <class Part> void parts(int depth, Part&& part) {
            const bool object = *at++ == '{';
            const char close = object ? '}' : ']';
            for (bool first = true; next() != close; first = false) {
                if (!first) take(','), next();
                std::string_view name;
                if (object) name = string(), next(), take(':');
                part(name, value(depth + 1));
            }
            ++at;
        }
    };

    explicit Json(std::string_view text) : text_(text) {}

    template <class Part> void walk(Part&& part) const {
        Cursor{text_.data(), text_.data(), text_.data() + text_.size()}.parts(0, part);
    }
    [[noreturn]] void refuse(const std::string& wanted) const {
        throw std::runtime_error("'" + std::string(text_.substr(0, 40)) + "' is not " + wanted);
    }

    std::string_view text_;  // from the first character of the value to its last
};

#endif  // LDPC_CLI_JSON_HPP
