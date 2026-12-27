// lsd_reference_order0.hpp: oracle, a plain LSD-0 decoder.
//
// A cluster holds its columns, its checks and a basis of whole reduced columns. Every round reads every row around
// every cluster again, and every change solves the cluster anew: what the library keeps from round to round and from
// shot to shot does not exist here. The decisions come out in the library's trace format (LDPC_LSD_TRACE).

#ifndef LDPC_TESTS_CPP_SUPPORT_LSD_REFERENCE_ORDER0_HPP
#define LDPC_TESTS_CPP_SUPPORT_LSD_REFERENCE_ORDER0_HPP

#include "ldpc/core/pcm.hpp"
#include "ldpc/decoders/lsd/lsd_decoder.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace ldpc_reference {

struct LsdAnswer {
    std::vector<std::uint8_t> correction;
    bool satisfied = false;
    std::vector<long long> trace;
};

template <typename T>
class LsdReference {
public:
    LsdReference(const ldpc::PCM& pcm, const ldpc::LsdOptions<T>& options)
        : step_(static_cast<std::size_t>(options.bits_per_step)), shift_(options.candidate_tie_shift),
          rows_(static_cast<std::size_t>(pcm.check_count)), columns_(static_cast<std::size_t>(pcm.bit_count)) {
        for (std::size_t check = 0; check < rows_.size(); ++check) {
            for (int edge = pcm.csr_ptr[check]; edge < pcm.csr_ptr[check + 1]; ++edge) {
                const auto bit = static_cast<std::size_t>(pcm.csr_ind[static_cast<std::size_t>(edge)]);
                rows_[check].push_back(bit);
                columns_[bit].push_back(check);
            }
        }
    }

    LsdAnswer solve(const std::vector<std::uint8_t>& syndrome, const std::vector<T>& llrs) {
        start(syndrome, llrs);
        answer_.satisfied = grow_until_valid() || solve_all_columns();
        return std::move(answer_);
    }

    // The solve over all columns at once, without growth.
    LsdAnswer solve_whole(const std::vector<std::uint8_t>& syndrome, const std::vector<T>& llrs) {
        start(syndrome, llrs);
        answer_.satisfied = solve_all_columns();
        return std::move(answer_);
    }

private:
    static constexpr std::size_t kNobody = static_cast<std::size_t>(-1);
    using Words = std::vector<std::uint64_t>;  // a sum of columns: its checks, then the columns themselves

    struct Cluster {
        bool active = true, valid = false;
        std::vector<std::size_t> bits, checks, solution;
        std::vector<Words> basis;
        std::vector<long long> pivots;  // the highest check of each basis vector
    };

    std::size_t check_words() const { return rows_.size() / 64U + 1U; }

    void start(const std::vector<std::uint8_t>& syndrome, const std::vector<T>& llrs) {
        syndrome_ = syndrome;
        llrs_ = llrs;
        answer_ = {std::vector<std::uint8_t>(columns_.size(), 0U), false, {}};
        owner_of_check_.assign(rows_.size(), kNobody);
        owner_of_bit_.assign(columns_.size(), kNobody);
        clusters_.clear();
    }

    void trace(std::initializer_list<long long> values) { answer_.trace.insert(answer_.trace.end(), values); }
    template <typename Values>
    void trace_all(const Values& values) {
        for (const auto value : values) trace({static_cast<long long>(value)});
    }

    // The order of the candidates: a NaN after every number, the smaller value, the lower index of the rotated columns.
    std::tuple<bool, double, long long, std::size_t> place(std::size_t bit) const {
        const double key = static_cast<double>(llrs_[bit]);
        const auto count = static_cast<long long>(columns_.size());
        const long long rank = ((static_cast<long long>(bit) + shift_) % count + count) % count;
        return {std::isnan(key), std::isnan(key) ? 0.0 : key, rank, bit};
    }

    // Reduces `sum` by the basis and returns the highest check that stays, or -1.
    long long reduce(const Cluster& cluster, Words& sum) const {
        while (true) {
            long long top = -1;
            for (std::size_t word = check_words(); word-- > 0 && top < 0;) {
                if (sum[word] != 0) top = static_cast<long long>(64U * word) + 63 - std::countl_zero(sum[word]);
            }
            const auto known = std::find(cluster.pivots.begin(), cluster.pivots.end(), top);
            if (top < 0 || known == cluster.pivots.end()) return top;
            const Words& other = cluster.basis[static_cast<std::size_t>(known - cluster.pivots.begin())];
            for (std::size_t word = 0; word < sum.size(); ++word) sum[word] ^= other[word];
        }
    }

    // Adds a sum of columns to the basis, unless it depends on the others.
    bool add(Cluster& cluster, Words sum) const {
        const long long pivot = reduce(cluster, sum);
        if (pivot < 0) return false;
        cluster.pivots.push_back(pivot);
        cluster.basis.push_back(std::move(sum));
        return true;
    }

    Words column(std::size_t bit) const {
        Words out(check_words() + columns_.size() / 64U + 1U, 0U);
        for (const std::size_t check : columns_[bit]) out[check / 64U] ^= std::uint64_t{1} << (check % 64U);
        out[check_words() + bit / 64U] |= std::uint64_t{1} << (bit % 64U);
        return out;
    }

    void solve(Cluster& cluster) const {
        Words rest(check_words() + columns_.size() / 64U + 1U, 0U);
        for (const std::size_t check : cluster.checks) {
            if ((syndrome_[check] & 1U) != 0U) rest[check / 64U] |= std::uint64_t{1} << (check % 64U);
        }
        cluster.valid = reduce(cluster, rest) < 0;
        cluster.solution.clear();
        for (const std::size_t bit : cluster.bits) {
            if ((rest[check_words() + bit / 64U] >> (bit % 64U) & 1U) != 0U) cluster.solution.push_back(bit);
        }
    }

    // The cheapest columns around a cluster, `bits_per_step` at most.
    std::vector<std::size_t> candidates(std::size_t id) const {
        std::set<std::tuple<bool, double, long long, std::size_t>> around;
        for (const std::size_t check : clusters_[id].checks) {
            for (const std::size_t bit : rows_[check]) {
                if (owner_of_bit_[bit] != id) around.insert(place(bit));
            }
        }
        std::vector<std::size_t> out;
        for (auto next = around.begin(); next != around.end() && out.size() < step_; ++next) {
            out.push_back(std::get<3>(*next));
        }
        return out;
    }

    // Gives a column to a growing cluster and joins every cluster that it meets to the largest of them. Returns the
    // cluster that holds the column then, or `id` where nothing grew.
    std::size_t grow(std::size_t id, std::size_t bit, bool& grew) {
        if (clusters_[id].valid || owner_of_bit_[bit] == id) return id;
        grew = true;
        std::set<std::size_t> meeting{id};
        const bool is_new = owner_of_bit_[bit] == kNobody;
        if (!is_new) meeting.insert(owner_of_bit_[bit]);
        if (is_new) {
            clusters_[id].bits.push_back(bit);
            for (const std::size_t check : columns_[bit]) {
                if (owner_of_check_[check] == kNobody) {
                    owner_of_check_[check] = id;
                    clusters_[id].checks.push_back(check);
                }
                meeting.insert(owner_of_check_[check]);
            }
        }
        const auto smaller = [&](std::size_t a, std::size_t b) {
            return clusters_[a].bits.size() < clusters_[b].bits.size();
        };
        const std::size_t largest = *std::max_element(meeting.begin(), meeting.end(), smaller);  // the first of equals
        Cluster& base = clusters_[largest];
        const auto name = static_cast<long long>(largest);
        const auto rank = [&] { return static_cast<long long>(base.basis.size()); };
        for (const std::size_t other : meeting) {
            if (other == largest) continue;
            Cluster& joining = clusters_[other];
            base.bits.insert(base.bits.end(), joining.bits.begin(), joining.bits.end());
            base.checks.insert(base.checks.end(), joining.checks.begin(), joining.checks.end());
            for (const std::size_t check : joining.checks) owner_of_check_[check] = largest;
            for (const std::size_t member : joining.bits) owner_of_bit_[member] = largest;
            for (Words& sum : joining.basis) add(base, std::move(sum));
            joining = Cluster{};
            joining.active = false;
            trace({ldpc::lsd_detail::kTraceMerge, name, static_cast<long long>(other), rank()});
            trace_all(base.pivots);
        }
        owner_of_bit_[bit] = largest;
        bool changed = meeting.size() > 1U;
        if (is_new) {
            const bool independent = add(base, column(bit));
            trace({ldpc::lsd_detail::kTraceAdmit, name, static_cast<long long>(bit), independent, rank(),
                   independent ? base.pivots.back() : -1});
            changed = changed || independent;
        }
        if (changed) {
            solve(base);
            trace({ldpc::lsd_detail::kTraceValid, name, base.valid, rank()});
        }
        return largest;
    }

    // Every cluster that is not valid grows once a round. False where none can.
    bool grow_until_valid() {
        for (std::size_t check = 0; check < rows_.size(); ++check) {
            if ((syndrome_[check] & 1U) == 0U) continue;
            owner_of_check_[check] = clusters_.size();
            clusters_.emplace_back().checks.push_back(check);
        }
        if (clusters_.empty()) return true;
        const auto growing = [](const Cluster& cluster) { return cluster.active && !cluster.valid; };
        for (long long round = 1; std::any_of(clusters_.begin(), clusters_.end(), growing); ++round) {
            std::vector<std::vector<std::size_t>> picked(clusters_.size());
            for (std::size_t id = 0; id < clusters_.size(); ++id) {
                if (!growing(clusters_[id])) continue;
                picked[id] = candidates(id);
                const auto count = static_cast<long long>(picked[id].size());
                if (step_ > 1U) {
                    trace({ldpc::lsd_detail::kTraceBucket, round, static_cast<long long>(id), count});
                    trace_all(picked[id]);
                } else {
                    trace({ldpc::lsd_detail::kTraceSelect, round, static_cast<long long>(id),
                           count == 0 ? -1 : static_cast<long long>(picked[id][0])});
                }
            }
            bool grew = false;
            for (std::size_t first = 0; first < clusters_.size(); ++first) {
                std::size_t id = first;
                for (const std::size_t bit : picked[first]) {
                    if (clusters_[id].active) id = grow(id, bit, grew);
                }
            }
            if (!grew) return false;
        }
        for (std::size_t id = 0; id < clusters_.size(); ++id) {
            const auto name = static_cast<long long>(id);
            if (clusters_[id].active) publish(clusters_[id], {ldpc::lsd_detail::kTraceSolution, name});
        }
        trace({ldpc::lsd_detail::kTraceRepair, -1});
        return true;
    }

    bool solve_all_columns() {
        Cluster whole;
        for (std::size_t check = 0; check < rows_.size(); ++check) whole.checks.push_back(check);
        std::set<std::tuple<bool, double, long long, std::size_t>> order;
        for (std::size_t bit = 0; bit < columns_.size(); ++bit) order.insert(place(bit));
        for (const auto& next : order) {
            if (whole.basis.size() < rows_.size() && add(whole, column(std::get<3>(next)))) {
                whole.bits.push_back(std::get<3>(next));
            }
        }
        solve(whole);
        const auto rank = static_cast<long long>(whole.basis.size());
        if (!whole.valid) {
            trace({ldpc::lsd_detail::kTraceFallback, rank, -1});
            return false;
        }
        publish(whole, {ldpc::lsd_detail::kTraceFallback, rank});
        trace({ldpc::lsd_detail::kTraceRepair, -1});
        return true;
    }

    void publish(const Cluster& cluster, std::initializer_list<long long> name) {
        trace(name);
        trace({static_cast<long long>(cluster.solution.size())});
        trace_all(cluster.solution);
        for (const std::size_t bit : cluster.solution) answer_.correction[bit] ^= 1U;
    }

    std::size_t step_;
    long long shift_;
    std::vector<std::vector<std::size_t>> rows_, columns_;
    std::vector<std::uint8_t> syndrome_;
    std::vector<T> llrs_;
    std::vector<Cluster> clusters_;
    std::vector<std::size_t> owner_of_check_, owner_of_bit_;
    LsdAnswer answer_;
};

}  // namespace ldpc_reference

#endif  // LDPC_TESTS_CPP_SUPPORT_LSD_REFERENCE_ORDER0_HPP
