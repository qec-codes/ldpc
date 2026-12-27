// sector_quiet_exchange.hpp
//
// QuietExchange, the tables with which the last visit of an int16 path forms its priors from the first cycle of the
// other sector (the exact rule on codes, shared/sector_phi_table.hpp; a single shot on the CPU).
//
// Most groups of a shot send what they send in a shot without detection events, the quiet shot. The tables hold the
// sums of the quiet shot over every receiving group and, for each sending group, the evidence at which its messages
// leave those sums unchanged. A pass then evaluates the messages of the other groups alone and adds what they change.
// Every sum is exact, so the priors are those of the dense pass whatever the quiet evidence is.
//
// The tables follow from the priors: SectorDecoder builds them again when it takes other priors.

#ifndef LDPC_DECODERS_SECTOR_SECTOR_QUIET_EXCHANGE_HPP
#define LDPC_DECODERS_SECTOR_SECTOR_QUIET_EXCHANGE_HPP

#include "shared/sector_phi_table.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace ldpc::sector_detail {

struct QuietExchange {
    // The receiving groups that no member names: a reader place without a member writes to one of them, each to another.
    static constexpr int kSpare = 96;
    // The records are screened this many at a time, against as many evidence codes from the group of the first one on: a
    // row of evidence has that many codes to spare.
    static constexpr int kScreen = 32;

    // Up to two classes of one sending group. The members of a class share their exclusion and their prior, so they share
    // the cavity. Each adds Phi of it to the sum of its receiving group: readers 0 to 3 for the first class, 4 and 5 for
    // the second. A class with more members takes more records, and one that is absent has the cap for its prior.
    struct alignas(32) Record {
        std::int32_t excl[2];   // the exclusion less one
        std::int32_t quiet[2];  // Phi of the quiet cavity, negated
        struct { std::uint16_t reader; std::int16_t prior; } front[2];
        std::uint16_t back[4];
        LDPC_ALWAYS_INLINE std::uint16_t& reader(int k) noexcept { return k < 2 ? front[k].reader : back[k - 2]; }
        LDPC_ALWAYS_INLINE int reader(int k) const noexcept { return const_cast<Record*>(this)->reader(k); }
    };
    // A member that has a group for itself: in the sending sector its message is the evidence, in the receiving sector
    // its cavity is the prior. The cavity is `quiet` at an evidence from `low` to `high`.
    struct Lone {
        int group, reader;
        std::int32_t excl;
        std::int16_t prior, quiet, low, high;
        bool sent_alone;
    };
    // A parent of a sending group that has no receiving group: its belief is negative where the evidence lies below `limit`.
    struct Outside { int parent, limit; };

    int columns = 0;                          // the receiving groups
    int records = 0;                          // in pairs of screens
    std::vector<Record> record;               // by sending group, and one without a member behind them
    std::vector<std::array<std::uint8_t, 8>> reader_top;  // [record]: the bits 16 to 23 of its readers, empty where all are 0
    std::vector<int> base;                    // [screens]: the group of the first record
    std::vector<std::uint16_t> place;         // [records]: the group less that one
    std::vector<std::int16_t> low, high;      // [records]: it changes nothing at an evidence from low to high
    // [2 C + 1]: at C + e Phi of the size of the evidence e plus one, under its sign. Silent evidence has a sum for Phi
    // from which on every message is 0.
    std::vector<std::int32_t> term;
    std::vector<Lone> sent, read;             // the members alone where they are sent, and those alone where they are read
    std::vector<std::int32_t> sum;            // [row(columns)]: Phi of the quiet cavities
    std::vector<Outside> outside;             // by sending group
    std::vector<int> outside_ptr;             // [sending groups + 1]
    std::vector<std::int16_t> outside_limit;  // [sending groups]: the largest limit of the group

    // The entries of a row over the receiving groups, in whole registers.
    static std::size_t row(int columns) noexcept { return static_cast<std::size_t>((columns + 15) / 16 * 16); }
};

// The message of the first cycle at `evidence` to a member with exclusion `excl`: positive priors leave it the sign of
// the evidence. A member without others in its group receives the evidence.
template <class Table>
LDPC_ALWAYS_INLINE int first_cycle_message(const Table& table, std::int32_t excl, int evidence, bool alone) noexcept {
    if (alone || evidence == 0) return evidence;
    const int m = table.inv(static_cast<std::int32_t>(table.phi[static_cast<std::size_t>(std::abs(evidence))]) + excl);
    return evidence < 0 ? -m : m;
}

// The tables for what sector `s` of `model` sends in the first cycle, under the interface `code` with positive priors.
// `evidence` ([groups of s]) is its evidence in the quiet shot. Empty where a reader's number has more than 24 bits, the
// inverse has no sum for silent evidence, or most members are alone in a group, for which the dense pass is quick.
template <typename Model>
QuietExchange make_quiet_exchange(const Model& model, int s, const BasicCodeInterface<std::int16_t>& code,
                                  const std::int16_t* evidence) {
    using Record = QuietExchange::Record;
    const auto& from = model.sector(s);
    const auto& to = model.sector(1 - s);
    const SectorPhiTable16& t = code.table;
    const int C = t.C;
    const auto size = [](auto count) { return static_cast<std::size_t>(count); };
    const auto narrow = [](int x) { return static_cast<std::int16_t>(x); };
    const auto phi = [&](int m) { return static_cast<std::int32_t>(t.phi[size(m)]); };
    const auto degree = [&](const auto& graph, int a) { return graph.group_parent_ptr[size(a) + 1U] - graph.group_parent_ptr[size(a)]; };
    QuietExchange out;
    const std::size_t row = QuietExchange::row(std::max(from.columns, to.columns));  // the spare places lie past both sectors
    const std::int32_t widest = *std::max_element(code.excl_phi[s].begin(), code.excl_phi[s].end()), silent = t.reach[1] + 1;
    if (t.inv(t.domain) != 0 || silent > t.domain - widest || row + size(QuietExchange::kSpare) > 1U << 24 ||
        C >= std::numeric_limits<std::int16_t>::max()) return out;
    const bool wide = row + size(QuietExchange::kSpare) > 65536U;
    for (int e = -C; e <= C; ++e) out.term.push_back(e == 0 ? silent + 1 : e < 0 ? -phi(-e) - 1 : phi(e) + 1);
    // The least magnitude above 0 whose Phi is at most `sum`, C + 1 for none.
    int zero = 1;
    while (zero <= C && phi(zero) != 0) ++zero;
    const auto magnitude = [&](std::int32_t sum) {
        if (sum < 0) return C + 1;
        int k = std::clamp(t.inv(sum), 1, zero);
        while (k > 1 && phi(k - 1) <= sum) --k;
        while (k <= C && phi(k) > sum) ++k;
        return k;
    };
    struct Class { std::int32_t excl; int prior; bool alone; };  // what the cavity of a member hangs on beside the evidence
    const auto cavity = [&](const Class& x, int e) { return std::min(x.prior + first_cycle_message(t, x.excl, e, x.alone), C); };
    // The least evidence, from -C on, at which that cavity is `m` or more, C + 1 for none: a message rises with the
    // evidence and changes its sign with it.
    const auto reaches = [&](const Class& x, int m) {
        const auto at = [&](int message) { return message > C ? C + 1 : x.alone ? message : magnitude(t.reach[size(message)] - x.excl); };
        return m > x.prior ? at(m - x.prior) : std::max(1 - at(1 + x.prior - m), -C);
    };
    // The evidence at which it lies between two values.
    const auto between = [&](const Class& x, int least, int most) {
        return std::pair{narrow(reaches(x, least)), narrow(most == C ? C : reaches(x, most + 1) - 1)};
    };
    out.sum.assign(row, 0);
    const auto set_reader = [&](int k, std::size_t group) {  // of the last record
        out.record.back().reader(k) = static_cast<std::uint16_t>(group);
        if (wide) out.reader_top.back()[size(k)] = static_cast<std::uint8_t>(group >> 16);
    };
    int spare = 0;
    const auto empty = [&]() -> Record& {
        Record& r = out.record.emplace_back();
        if (wide) out.reader_top.emplace_back();
        for (int k = 0; k < 6; ++k) set_reader(k, row + size(spare++ % QuietExchange::kSpare));
        for (int at = 0; at < 2; ++at) r.excl[at] = -1, r.quiet[at] = 0, r.front[at].prior = narrow(C);
        return r;
    };
    // A record of group b, which no evidence changes yet.
    const auto add = [&](int b) -> Record& {
        if (out.records++ % QuietExchange::kScreen == 0) out.base.push_back(b);
        out.place.push_back(static_cast<std::uint16_t>(b - out.base.back()));
        out.low.push_back(narrow(-C)), out.high.push_back(narrow(C));
        return empty();
    };
    struct Piece { Class of; int cavity, count, reader[4]; };  // up to four members of a class
    std::vector<Piece> piece;
    out.outside_ptr.assign(1, 0);
    for (int b = 0; b < from.columns; ++b) {
        const auto first = size(from.group_parent_ptr[size(b)]);
        const int n = degree(from, b);
        const auto member = [&](std::size_t at) { return Class{code.excl_phi[s][size(code.initial_order[s][at])], code.initial_prior[s][at], n == 1}; };
        // The first member has the least cavity. Evidence at the cap leaves every one positive.
        const int quiet = n == 0 || cavity(member(first), evidence[b]) > 0 ? evidence[b] : C;
        int below = -C;
        piece.clear();
        for (std::size_t at = first; at < first + size(n); ++at) {
            const Class x = member(at);
            const int a = code.initial_other[s][at];
            if (a == to.columns) {
                out.outside.push_back({code.initial_order[s][at], reaches(x, 0)});
                below = std::max(below, out.outside.back().limit);
                continue;
            }
            const bool same = !piece.empty() && piece.back().of.excl == x.excl && piece.back().of.prior == x.prior;
            const int m = same ? piece.back().cavity : cavity(x, quiet);
            const bool read_alone = degree(to, a) == 1;
            if (!read_alone) out.sum[size(a)] += phi(m);
            if (read_alone || x.alone) {
                const auto [low, high] = between(x, m, m);
                (read_alone ? out.read : out.sent).push_back({b, a, x.excl, narrow(x.prior), narrow(m), low, high, x.alone});
                continue;
            }
            if (!same || piece.back().count == 4) piece.emplace_back().of = x, piece.back().cavity = m;
            Piece& p = piece.back();
            p.reader[p.count++] = a;
        }
        out.outside_ptr.push_back(static_cast<int>(out.outside.size()));
        out.outside_limit.push_back(narrow(below));
        std::stable_sort(piece.begin(), piece.end(), [](const Piece& x, const Piece& y) { return x.count > y.count; });
        for (std::size_t front = 0, back = piece.size(); front < back;) {
            while (out.records % QuietExchange::kScreen != 0 && b - out.base.back() >= QuietExchange::kScreen) add(out.base.back());
            Record& r = add(b);
            const auto put = [&](int at, const Piece& p) {
                r.excl[at] = p.of.excl - 1, r.quiet[at] = -phi(p.cavity), r.front[at].prior = narrow(p.of.prior);
                for (int i = 0; i < p.count; ++i) set_reader(4 * at + i, size(p.reader[i]));
                const auto [low, high] = between(p.of, magnitude(phi(p.cavity)), magnitude(phi(p.cavity) - 1) - 1);  // the same Phi
                out.low.back() = std::max(out.low.back(), low), out.high.back() = std::min(out.high.back(), high);
            };
            put(0, piece[front++]);
            if (front < back && piece[back - 1U].count <= 2) put(1, piece[--back]);
        }
    }
    while (out.records % 64 != 0) add(out.base.back());
    empty();
    // The members outside sector s have their prior for a cavity.
    for (int a = 0; a < to.columns; ++a)
        for (int k = to.group_parent_ptr[size(a)]; k < to.group_parent_ptr[size(a) + 1U]; ++k) {
            const int j = to.group_parent_ind[size(k)];
            const std::int16_t prior = code.lambda[size(j)];
            if (model.group_of(s)[size(j)] >= 0) continue;
            if (degree(to, a) == 1) out.read.push_back({0, a, 0, prior, prior, narrow(-C), narrow(C), false});
            else out.sum[size(a)] += phi(prior);
        }
    if (4U * (out.sent.size() + out.read.size()) > code.initial_order[s].size()) return {};
    out.columns = to.columns;
    return out;
}

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SECTOR_QUIET_EXCHANGE_HPP
