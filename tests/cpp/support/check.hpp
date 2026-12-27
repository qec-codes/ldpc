// The checks of a test program. `expect` counts a failure and goes on, `require` throws, and an exception that leaves
// `main` ends the program with its text and a failing status. `main` ends with `return finish();`.

#ifndef LDPC_TESTS_CPP_SUPPORT_CHECK_HPP
#define LDPC_TESTS_CPP_SUPPORT_CHECK_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc_test {

inline long long checks_run = 0;
inline long long failures = 0;

inline void fail(std::string_view what) {
    if (++failures <= 40) std::cerr << "FAIL: " << what << '\n';
}

inline void expect(bool ok, std::string_view what) {
    ++checks_run;
    if (!ok) fail(what);
}

// Checks two values that a stream can write, and shows both where they differ.
template <typename A, typename B>
void expect_equal(const A& found, const B& expected, std::string_view what) {
    ++checks_run;
    if (found == expected) return;
    std::ostringstream text;
    text << what << ": " << found << ", expected " << expected;
    fail(text.str());
}

inline void require(bool ok, std::string_view what) {
    ++checks_run;
    if (!ok) throw std::runtime_error(std::string(what));
}

// The text of the exception that leaves `call`, or "" where none does.
template <typename Call>
std::string refusal(Call&& call) {
    try {
        call();
    } catch (const std::exception& error) {
        return error.what();
    }
    return "";
}

// Checks that `call` is refused with `text` in the message.
template <typename Call>
void expect_refusal(Call&& call, const std::string& text, const std::string& what = "a refusal") {
    const std::string message = refusal(call);
    expect(!message.empty() && message.find(text) != std::string::npos,
           what + ": expected \"" + text + "\", but: " + (message.empty() ? "accepted" : message));
}

// Whether two numbers, or two vectors or spans of them, have the same bytes, which tells -0 from 0 and holds for a NaN.
template <typename T>
    requires std::is_arithmetic_v<T>
bool same_bits(T a, T b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template <typename A, typename B>
    requires requires(const A& a, const B& b) { a.data() == b.data(); }
bool same_bits(const A& a, const B& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

// Whether two vectors are equal. A difference counts as a failure and is named by its first index.
template <typename T>
bool same_values(const std::vector<T>& left, const std::vector<T>& right, const std::string& where) {
    ++checks_run;
    const auto first = std::mismatch(left.begin(), left.end(), right.begin(), right.end()).first;
    const auto at = static_cast<std::size_t>(first - left.begin());
    if (at == left.size() && at == right.size()) return true;
    if (at == std::min(left.size(), right.size())) {
        fail(where + ": lengths " + std::to_string(left.size()) + " and " + std::to_string(right.size()));
    } else {
        fail(where + ": entry " + std::to_string(at) + " is " + std::to_string(left[at]) + " and " +
             std::to_string(right[at]));
    }
    return false;
}

// The entry of a row, a column, a member or an edge, whose numbers are int.
template <typename Values>
auto& at(Values& values, int index) {
    return values[static_cast<std::size_t>(index)];
}

// How often a path ran, or whether it did.
struct Ran {
    template <typename Number>
    Ran(Number count) : yes(count != Number{}) {}
    bool yes;
};

// Each named path must have run, or its agreement with a reference shows nothing.
inline void expect_ran(std::initializer_list<std::pair<const char*, Ran>> paths) {
    for (const auto& [name, ran] : paths) expect(ran.yes, std::string(name) + " never ran");
}

// How often a run met each named condition.
struct Tally {
    std::map<std::string, std::uint64_t> seen;

    void operator()(const std::string& name, std::uint64_t count = 1) { seen[name] += count; }
    std::uint64_t of(const std::string& name) const {
        const auto found = seen.find(name);
        return found == seen.end() ? 0 : found->second;
    }
    void expect_met(std::initializer_list<const char*> names, std::uint64_t least = 1) const {
        for (const char* name : names) {
            expect(of(name) >= least, std::string(name) + " came " + std::to_string(of(name)) + " times");
        }
    }
    void print() const {
        for (const auto& [name, count] : seen) std::cout << name << ": " << count << '\n';
    }
};

inline int finish() {
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << checks_run << " checks, " << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}

}  // namespace ldpc_test

#endif  // LDPC_TESTS_CPP_SUPPORT_CHECK_HPP
