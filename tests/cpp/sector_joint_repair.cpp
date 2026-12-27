// The joint repair of both sectors on random models whose observable follows from sector 0.
//
// Reference: a plain program (Plain) that repairs a shot from the candidates the decoder kept, one start after another, with
// the public BP+LSD decoder as the solver of a sector and every set of two or three faults tried as a loop. The decoder's
// float32 shots publish its corrections. Whatever the format, the team or the batch, the rows of one thread stay.
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/pipelines/bp_lsd_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ldpc::sector_detail {
// The decoder's friend for tests: what the last shot of one thread left.
struct HardReweightAccess {
    struct Candidate {
        double price;
        std::vector<int> groups;  // of sector 0
        std::vector<int> faults;  // a repair's, or a fault for each group of a proof
        bool end;
    };
    template <typename T>
    static std::vector<Candidate> candidates(SectorDecoder<T>& d) {
        auto& ws = d.single_workspace(0);
        std::vector<Candidate> out;
        for (const auto& c : ws.joint.candidates) {
            const auto groups = d.logical_groups(ws, c.held, c.groups);
            std::vector<int> faults(c.held.begin(), c.held.end());
            for (int& f : faults) f = c.groups ? d.model().canonical_member(0)[static_cast<std::size_t>(f)] : f;
            out.push_back({c.price, {groups.begin(), groups.end()}, faults, c.cycle == d.pass_plan_->checkpoint_count(c.path) - 1});
        }
        return out;
    }
    template <typename T> static bool proved(SectorDecoder<T>& d) { return d.single_workspace(0).lanes_proved != 0U; }
    // Whether that shot's correction is one of both sectors, and the checkpoint it comes from.
    template <typename T> static bool whole(SectorDecoder<T>& d) { return d.single_workspace(0).best_tier[0] == 0U; }
    template <typename T> static int cycle(SectorDecoder<T>& d) { return d.single_workspace(0).best_cycle[0]; }
    template <typename T>
    static std::vector<int> correction(SectorDecoder<T>& d) {
        const auto parents = d.single_workspace(0).best_support[0].parents();
        return {parents.begin(), parents.end()};
    }
    template <typename T> static const std::vector<int>& order(const SectorDecoder<T>& d, int s) { return d.orders_[d.order_index(0, s)]; }
};
}  // namespace ldpc::sector_detail

namespace {

using namespace ldpc;
using namespace ldpc_test;
using Access = sector_detail::HardReweightAccess;
using Decoder = SectorDecoder<float>;
using Bytes = std::vector<std::uint8_t>;
using List = std::vector<int>;
using Precision = SerialEnsembleMessagePrecision;

constexpr std::int64_t kNone = std::int64_t{1} << 48;

SectorOptions<float> joint_options(Precision precision, bool joint = true) {
    SectorOptions<float> o;
    o.paths = 6;
    o.passes = 3;
    o.iterations_per_pass = {1, 1, 2};
    o.local_check_interval = 1;
    o.stop_at_first_valid = true;
    o.stop_at_first_valid_path = false;
    o.commit_votes = 2;
    o.proof = SectorProof::LogicalSector;
    o.min_sum_normalization = 0.875F;
    o.message_precision = precision;
    o.path_exchanges.assign(6, SectorPathExchange{});
    for (int p = 1; p < 6; p += 2) at(o.path_exchanges, p).policy = SectorPriorPolicy::HardReweight;
    o.joint_repair = joint;
    return o;
}

// A correction and its price, a whole number of 2^-20.
struct Whole {
    std::int64_t price = kNone;
    List faults;
};

class Plain {
public:
    // `last`: the fault this test plants, a start's last pair in place of the cheaper one.
    explicit Plain(const Decoder& decoder, bool last = false)
        : model_(decoder.model()), last_(last), commits_(decoder.options().commit_columns) {
        const int faults = model_.parent_count();
        std::vector<double> p(static_cast<std::size_t>(faults));
        for (int f = 0; f < faults; ++f) {
            const double llr = at(model_.llr(), f);
            at(p, f) = 1.0 / (1.0 + std::exp(llr));
            price_.push_back(static_cast<std::int64_t>(std::floor(std::min(llr, 1048576.0) * 1048576.0 + 0.5)));
            List flips;
            for (int e = at(model_.parent_det_ptr(), f); e < at(model_.parent_det_ptr(), f + 1); ++e) flips.push_back(at(model_.parent_det_ind(), e));
            for (int e = at(model_.parent_obs_ptr(), f); e < at(model_.parent_obs_ptr(), f + 1); ++e)
                flips.push_back(model_.detector_count() + at(model_.parent_obs_ind(), e));
            std::sort(flips.begin(), flips.end());
            flips_.push_back(flips);
            const auto [known, first] = fault_.try_emplace(flips, f);
            if (!first && at(price_, f) < at(price_, known->second)) known->second = f;
            const std::pair groups{at(model_.group_of(0), f), at(model_.group_of(1), f)};
            std::erase_if(flips, [&](int d) { return d < model_.detector_count() && at(model_.detector_sector(), d) == 1; });
            if (!commits_.empty() && !at(commits_, at(model_.original_index(), f))) flips.clear();
            commits_flip_.push_back(flips);
            const auto [pair, only] = pair_.try_emplace(groups, f);
            if (!only && at(price_, f) < at(price_, pair->second)) pair->second = f;
        }
        for (int f = 0; f < faults; ++f)
            for (Bytes& row = near_.emplace_back(); std::ssize(row) < faults;) row.push_back(find_near(f, static_cast<int>(row.size())));
        const auto add = [](double& sum, double x) { sum = sum + x - 2.0 * sum * x; };
        std::map<std::pair<int, int>, double> both;
        for (int s = 0; s < 2; ++s) prior_[s].assign(static_cast<std::size_t>(model_.sector(s).columns), 0.0);
        for (int f = 0; f < faults; ++f) {
            const int a = at(model_.group_of(0), f), b = at(model_.group_of(1), f);
            if (a >= 0) add(at(prior_[0], a), at(p, f));
            if (b >= 0) add(at(prior_[1], b), at(p, f));
            if (a >= 0 && b >= 0) add(both[{a, b}], at(p, f));
        }
        for (const auto& [groups, x] : both)
            for (int s = 0; s < 2; ++s) {
                const int from = s == 0 ? groups.first : groups.second, to = s == 0 ? groups.second : groups.first;
                const double rho = std::min(x / at(prior_[s], from), 0.499);
                beside_[s][from].push_back({to, std::log((1.0 - rho) / rho)});
            }
        for (int s = 0; s < 2; ++s) {
            const auto& g = model_.sector(s);
            for (double& x : prior_[s]) x = std::log((1.0 - x) / x);
            BpOptions<float> bp;
            bp.max_iterations = 3;
            bp.min_sum_normalization = 0.875F;
            bp.layered = true;
            bp.layers.emplace();
            for (const int row : Access::order(decoder, s)) bp.layers->push_back({row});
            solver_[s] = std::make_unique<BpLsdDecoder<float>>(PCM(g.rows, g.columns, List(g.csr_ptr.begin(), g.csr_ptr.end()), List(g.csr_ind.begin(), g.csr_ind.end())),
                                                              std::vector<float>(static_cast<std::size_t>(g.columns), 0.1F), bp);
        }
    }

    std::int64_t price_of(const List& faults) const {
        std::int64_t sum = 0;
        for (const int f : faults) sum += at(price_, f);
        return sum;
    }

    // The class of some faults: what those that the decoder commits flip in sector 0 and of the observables.
    List class_of(const List& faults) const {
        List out;
        for (const int f : faults) out = flip(out, at(commits_flip_, f));
        return out;
    }
    // How many classes the ends are of.
    std::size_t classes(const std::vector<Access::Candidate>& candidates) const {
        std::set<List> out;
        for (const auto& c : candidates)
            if (c.end) out.insert(class_of(c.faults));
        return out.size();
    }
    // The correction from the candidates in the order of their price.
    Whole repair(const Bytes& syndrome, const std::vector<Access::Candidate>& candidates) {
        Whole best;
        std::map<List, std::set<List>> starts;
        int count = 0;
        for (const auto& c : candidates) {
            auto& same = starts[class_of(c.faults)];
            if (count == 8 || same.size() == 2 || !same.insert(c.groups).second) continue;
            ++count;
            const auto other = solve(1, syndrome, c.groups);
            if (!other) continue;
            Whole whole = pair(c.groups, *other);
            if (const auto again = solve(0, syndrome, *other))
                if (Whole second = pair(*again, *other); last_ || second.price < whole.price) whole = std::move(second);
            if (whole.price >= kNone) continue;
            loops(whole);
            if (whole.price < best.price) best = std::move(whole);
        }
        return best;
    }

private:
    // A sector from cold messages, every group at its least price beside the groups `held` of the other one.
    std::optional<List> solve(int s, const Bytes& syndrome, const List& held) {
        std::vector<double> prior = prior_[s];
        for (const int a : held)
            for (const auto& [b, price] : beside_[1 - s][a]) at(prior, b) = std::min(at(prior, b), price);
        solver_[s]->update_llrs(std::span<const double>(prior));
        Bytes rows;
        for (int d = 0; d < model_.detector_count(); ++d)
            if (at(model_.detector_sector(), d) == s) rows.push_back(at(syndrome, d));
        const Bytes bits = solver_[s]->decode(rows);
        if (!solver_[s]->last_converged()) return std::nullopt;
        List groups;
        for (int a = 0; a < static_cast<int>(bits.size()); ++a)
            if (at(bits, a)) groups.push_back(a);
        return groups;
    }
    std::int64_t price(int a, int b) const {
        const auto found = pair_.find({a, b});
        return found == pair_.end() ? kNone : at(price_, found->second);
    }
    // The faults of two solutions: the pair that saves most first, then the lower groups, and what is left alone.
    Whole pair(const List& first, const List& second) const {
        std::vector<std::tuple<std::int64_t, int, int>> saves;
        for (const int a : first)
            for (const int b : second)
                if (pair_.contains({a, b}) && price(a, -1) + price(-1, b) > price(a, b)) saves.emplace_back(price(a, b) - price(a, -1) - price(-1, b), a, b);
        std::sort(saves.begin(), saves.end());
        std::set<int> left[2] = {{first.begin(), first.end()}, {second.begin(), second.end()}};
        Whole whole{0, {}};
        const auto take = [&](int a, int b) {
            whole.price += price(a, b);
            if (price(a, b) < kNone) whole.faults.push_back(pair_.at({a, b}));
        };
        for (const auto& [saved, a, b] : saves)
            if (left[0].contains(a) && left[1].contains(b)) left[0].erase(a), left[1].erase(b), take(a, b);
        for (const int a : left[0]) take(a, -1);
        for (const int b : left[1]) take(-1, b);
        std::sort(whole.faults.begin(), whole.faults.end());
        return whole;
    }
    static List flip(List a, const List& b) {
        List out;
        std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
        return out;
    }
    bool checks(const List& flips) const { return !flips.empty() && flips.front() < model_.detector_count(); }
    // Whether two faults share a check, or a third one touches a check of each.
    bool find_near(int f, int g) const {
        const auto meets = [&](const List& a, const List& b) {
            return std::any_of(a.begin(), a.end(), [&](int d) { return d < model_.detector_count() && std::binary_search(b.begin(), b.end(), d); });
        };
        return meets(at(flips_, f), at(flips_, g)) ||
               std::any_of(flips_.begin(), flips_.end(), [&](const List& h) { return meets(h, at(flips_, f)) && meets(h, at(flips_, g)); });
    }
    void loops(Whole& whole) const {
        if (whole.faults.size() > 128) return;
        for (;;) {
            const int n = static_cast<int>(whole.faults.size());
            std::vector<List> sets;
            const auto close = [&](int i, int j) { return at(at(near_, at(whole.faults, i)), at(whole.faults, j)) != 0U; };
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j) {
                    if (close(i, j)) sets.push_back({i, j});
                    for (int k = j + 1; k < n; ++k)
                        if (close(i, j) + close(i, k) + close(j, k) >= 2) sets.push_back({i, j, k});
                }
            std::tuple<std::int64_t, List, List> best{0, {}, {}};
            for (const List& set : sets) {
                List open, leaving;
                std::int64_t paid = 0;
                for (const int i : set) open = flip(open, at(flips_, at(whole.faults, i))), leaving.push_back(at(whole.faults, i)), paid += at(price_, leaving.back());
                if (!checks(open)) continue;
                const auto offer = [&](List entering) {
                    std::sort(entering.begin(), entering.end());
                    std::int64_t cost = 0;
                    for (const int f : entering) {
                        if (std::find(whole.faults.begin(), whole.faults.end(), f) != whole.faults.end()) return;
                        cost += at(price_, f);
                    }
                    if (cost < paid) best = std::min(best, std::tuple{cost - paid, entering, leaving});
                };
                for (const auto& [flips, f] : fault_) {
                    if (!checks(flips)) continue;
                    const List rest = flip(open, flips);
                    if (rest.empty()) offer({f});
                    else if (const auto g = fault_.find(rest); g != fault_.end() && checks(rest)) offer({f, g->second});
                }
            }
            const auto& [saving, entering, leaving] = best;
            if (saving == 0) return;
            whole.price += saving;
            for (const int f : leaving) std::erase(whole.faults, f);
            whole.faults.insert(whole.faults.end(), entering.begin(), entering.end());
            std::sort(whole.faults.begin(), whole.faults.end());
        }
    }

    const SectorModel& model_;
    bool last_;
    std::vector<std::int64_t> price_;
    std::vector<List> flips_;                           // [fault] its checks, then its observables
    std::vector<Bytes> near_;                           // [fault][fault] find_near
    std::map<List, int> fault_;                         // the cheapest fault of what it flips
    Bytes commits_;                                     // the columns that a window commits, or none: all
    std::vector<List> commits_flip_;                    // [fault] its part of a class
    std::map<std::pair<int, int>, int> pair_;           // the cheapest fault of its groups
    std::vector<double> prior_[2];
    std::map<int, std::vector<std::pair<int, double>>> beside_[2];
    std::unique_ptr<BpLsdDecoder<float>> solver_[2];
};

struct Case {
    SectorModelInput input;
    std::shared_ptr<const SectorModel> model;
    std::vector<Bytes> shots;
};
// `lone`: so many more checks in sector 1, each with one fault of its own and set in every shot.
Case random_case(std::uint64_t seed, int shots, int lone = 0) {
    std::mt19937_64 rng(seed);
    auto in = factored_model(rng, 28, 90, {1});
    auto drawn = samples(in, rng, shots, 0.8);
    for (int i = 0; i < lone; ++i) {
        in.detector_sector.push_back(1);
        in.parent_det_ind.push_back(in.detector_count++);
        in.parent_det_ptr.push_back(static_cast<int>(in.parent_det_ind.size()));
        in.parent_obs_ptr.push_back(static_cast<int>(in.parent_obs_ind.size()));
        in.probabilities.push_back(0.1);
    }
    for (Bytes& syndrome : drawn) syndrome.resize(syndrome.size() + static_cast<std::size_t>(lone), 1U);
    return {in, std::make_shared<const SectorModel>(in), drawn};
}
Bytes one_shot(Decoder& decoder, const Bytes& syndrome, int threads, bool logical) {
    const detail::SyndromeView view(syndrome.data(), syndrome.size());
    return logical ? decoder.decode_logical(view, threads) : decoder.decode(view, threads);
}

void plain_program(Tally& seen) {
    for (std::uint64_t trial = 0; trial < 7; ++trial) {
        const Case c = random_case(20261225U + trial, 150, trial == 6 ? 122 : 0);  // the last one's corrections have about 128 faults
        auto options = joint_options(Precision::Float), none = joint_options(Precision::Float, false);
        if (trial >= 4) options.commit_votes = none.commit_votes = 0;  // every path runs
        for (std::size_t j = 0; trial % 2 == 1 && j < static_cast<std::size_t>(c.model->input_parent_count()); ++j)  // as in a window
            options.commit_columns.push_back(j % 3 != 0), none.commit_columns.push_back(j % 3 != 0);
        Decoder decoder(c.model, options), off(c.model, none);
        Plain plain(decoder), planted(decoder, true);
        for (const Bytes& syndrome : c.shots) {
            const Bytes row = one_shot(decoder, syndrome, 1, true), before = one_shot(off, syndrome, 1, true);
            if (decoder.counters().joint_repairs == 0) {  // its first stages are not repaired
                expect(row == before || Access::cycle(off) == 0, "a shot that does not open has another row");
                if (Access::proved(decoder) || syndrome == Bytes(syndrome.size())) continue;
                const auto ends = Access::candidates(decoder);
                expect(plain.classes(ends) == 1, "ends of several classes do not open a shot");
                for (const auto& end : ends)  // 100: the rounding of the prices, which the choice does not have
                    expect(plain.price_of(Access::correction(decoder)) <= plain.price_of(end.faults) + 100, "a dearer end is the answer");
                seen("ends that agree");
                continue;
            }
            const auto candidates = Access::candidates(decoder);
            expect(plain.classes(candidates) > 1, "ends of one class open a shot");
            expect(std::ranges::is_sorted(candidates, {}, &Access::Candidate::price), "the starts are not the cheapest");
            const Whole want = plain.repair(syndrome, candidates);
            if (want.price >= kNone) continue;
            const bool too_long = want.faults.size() > 128;
            if (too_long || (Access::whole(off) && plain.price_of(Access::correction(off)) <= want.price)) {
                expect(Access::correction(decoder) == Access::correction(off), "a dearer or too long correction takes the place of an answer");
                seen(too_long ? "a correction too long for the loops" : "a whole answer that stands");
                continue;
            }
            seen("a long correction that the loops shorten", trial == 6);
            expect(Access::correction(decoder) == want.faults, "the plain program has another correction");
            seen("a shot without a proof", !Access::proved(decoder));
            seen(trial < 4 ? "a shot with a proof" : "a shot with a proof and no votes", Access::proved(decoder));
            seen("another row by the joint repair", row != before);
            seen("the planted fault", planted.repair(syndrome, candidates).faults != want.faults);
        }
    }
}

// One shot, teams, batches and full corrections, for every format and for the vector and the scalar kernels.
void every_way_in(Tally& seen) {
    for (const Precision precision : {Precision::Float, Precision::Int16, Precision::Int8}) {
        const Case c = random_case(20261231U, 200);
        for (const auto cap : {runtime::CpuSimdBackend::Avx512, runtime::CpuSimdBackend::Avx2, runtime::CpuSimdBackend::Scalar}) {
            auto o = joint_options(precision);
            o.backend_cap = cap;
            if (cap == runtime::CpuSimdBackend::Avx2) o.commit_votes = 0;
            o.layered = true;  // int16 batches fill their tiles anew after every path
            Decoder decoder(c.model, o);
            for (const bool logical : {true, false}) {
                Bytes expected;
                std::uint64_t opened = 0;
                for (const Bytes& syndrome : c.shots) {
                    const Bytes row = one_shot(decoder, syndrome, 1, logical);
                    const std::uint64_t repairs = decoder.counters().joint_repairs;
                    opened += repairs;
                    expect(logical || !Access::whole(decoder) || syndrome_of(c.input, row) == syndrome, "a correction of both sectors misses a check");
                    expect(one_shot(decoder, syndrome, 4, logical) == row && decoder.counters().joint_repairs == repairs, "a team has another row");
                    expected.insert(expected.end(), row.begin(), row.end());
                }
                for (const int threads : {1, 3}) {
                    Bytes routes;
                    expect(batch(decoder, c.shots, threads, &routes, logical) == expected && decoder.counters().joint_repairs == opened, "a batch has other rows");
                }
                seen("a joint repair in every format", opened > 0);
            }
        }
    }
}

// The words of the checks `more` cancel: what flips them as well has the word of what does not.
void checks_of_one_word() {
    const List more{3, 4, 5, 11, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24, 25, 29, 30, 31, 32, 33, 34, 35, 37, 40, 46, 47, 48, 50, 53, 55, 58, 59, 60, 64, 65, 66};
    List all = more;
    all.insert(all.begin(), 2);
    Bytes sector(67, 1U);
    sector[0] = sector[1] = 0U;
    const SectorModel model(make_input({{0.1, {0, 1}, {}}, {0.1, {2}, {}}, {0.2, all, {}}, {0.3, {more.begin() + 1, more.end()}, {}}}, sector, 0));
    const sector_detail::JointLoops loops(model, sector_detail::commit_words(model, {}, -1));
    sector_detail::JointLoopScratch scratch;
    loops.prepare(scratch);
    for (const List& whole : {List{1}, List{1, 2}}) {
        List faults = whole;
        int count = static_cast<int>(faults.size());
        expect(loops.improve(model, scratch, faults.data(), count) == 0 && faults == whole, "a loop flips a check");
    }
}

}  // namespace

int main() {
    Tally seen;
    checks_of_one_word();
    plain_program(seen);
    every_way_in(seen);
    seen.expect_met({"a shot without a proof", "a shot with a proof", "a shot with a proof and no votes", "a whole answer that stands", "ends that agree", "another row by the joint repair", "the planted fault", "a correction too long for the loops", "a long correction that the loops shorten", "a joint repair in every format"});
    return finish();
}
