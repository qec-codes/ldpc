// The sliding window owner round decoders whose answers are known.
//
// Prepared answers, malformed bytes and lists among them, are followed column by column: what each window's decoder is
// given, what is published, which rows are proved and what is counted, for batches, one-shot calls and live streams.
// Exact decoders then show that every window can be solved, and the adapters show which matrices, flags and repair counts
// they accept. The work of long streams is counted through hooks that ordinary builds do not have.
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"

#include <atomic>
#include <cstddef>

namespace window_work {
inline std::atomic<std::size_t> setup_zero_bytes{0}, proof_rows{0}, chunk_shot_bytes{0}, finite_input_bytes{0},
    retired_rows{0};
}
#define LDPC_WINDOW_TEST_WORK(name, count) window_work::name.fetch_add((count), std::memory_order_relaxed)
#include "ldpc/decoders/window/window_inner.hpp"
#include "support/pcm_fixtures.hpp"
#include "support/sector_model_input.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace ldpc_test;
using Bytes = std::vector<std::uint8_t>;
using Inners = std::vector<std::unique_ptr<ldpc::WindowInner>>;
using Plan = std::shared_ptr<const ldpc::WindowPlan>;

template <typename Values>
bool all(const Values& values, std::uint8_t value) {
    return std::all_of(values.begin(), values.end(), [&](auto x) { return x == value; });
}

// Answers the shots of its calls one after another with prepared rows, or with zeros where there are none, and keeps the
// syndromes it was given.
class Prepared final : public ldpc::WindowInner {
public:
    explicit Prepared(Bytes rows = {}) : answers(std::move(rows)) {}

    void batch_decode(ldpc::detail::SyndromeRowsView input, ldpc::detail::MutableRowsView output, int) override {
        if (const auto* known = prevalidated_batch_.classification(input)) {
            ++classified;
            for (std::size_t shot = 0; shot < input.shots; ++shot)
                require(known->is_zero(shot) == all(input.row(shot), 0), "a row's classification is not its own");
        }
        counts = {};
        for (std::size_t shot = 0; shot < input.shots; ++shot, ++next) {
            ++(osd ? counts.osd_invocations : counts.lsd_invocations);
            if (raises && shot == 1) throw std::runtime_error("prepared failure");
            given.insert(given.end(), input.row(shot).begin(), input.row(shot).end());
            const auto row = output.row(shot);
            if (answers.empty()) std::fill(row.begin(), row.end(), std::uint8_t{0});
            else std::copy_n(answers.data() + next * output.width, output.width, row.begin());
        }
    }
    const std::vector<int>* decode_support(ldpc::detail::SyndromeView input, int) override {
        if (columns == 0) return nullptr;
        given.insert(given.end(), input.begin(), input.end());
        list.clear();
        for (std::size_t c = 0; c < columns; ++c)
            if (answers[next * columns + c] & 1U) list.push_back(static_cast<int>(c));
        ++next;
        return &list;
    }
    bool proves(const ldpc::PCM* logical) const override { return proving && logical == nullptr; }
    void batch_decode_proven(ldpc::detail::SyndromeRowsView input, ldpc::detail::MutableRowsView output,
                             std::uint8_t* satisfied, int threads, bool) override {
        batch_decode(input, output, threads);
        std::fill_n(satisfied, input.shots, std::uint8_t{1});
    }
    const char* physical_refusal() const noexcept override { return scoped ? "logical calls only" : nullptr; }
    int proof_sector() const noexcept override { return scoped ? 0 : -1; }
    ldpc::WindowRepairInvocations last_repair_invocations() const noexcept override { return counts; }

    Bytes answers, given;
    std::size_t next = 0;     // the shot whose row comes next
    std::size_t columns = 0;  // of a window that answers one shot with a list
    bool proving = false, scoped = false, osd = false, raises = false;
    int classified = 0;
private:
    ldpc::WindowRepairInvocations counts;
    std::vector<int> list;
};

// One decoder a window, which `make` builds from the window's index and slice.
template <typename Make>
Inners inners_of(const ldpc::WindowPlan& plan, Make&& make) {
    Inners inners;
    for (const auto& slice : ldpc::window_detail::slices(plan)) inners.push_back(make(inners.size(), slice));
    return inners;
}

Inners zeros(const ldpc::WindowPlan& plan) {
    return inners_of(plan, [](std::size_t, const auto&) { return std::make_unique<Prepared>(); });
}

struct Answer {
    Bytes rows, flags;
    bool operator==(const Answer&) const = default;
};

// A batch call. The `pad` bytes after each input and output row must not change.
Answer decode(ldpc::WindowDecoder& decoder, const Bytes& input, std::size_t shots, int threads, bool logical = false, std::size_t pad = 3) {
    const auto checks = static_cast<std::size_t>(decoder.plan().check_count());
    const auto width = static_cast<std::size_t>(logical ? decoder.logical_observable_count() : decoder.plan().bit_count());
    Bytes padded(shots * (checks + pad), 0xA5), output(shots * (width + pad), 0xA5);
    for (std::size_t shot = 0; shot < shots; ++shot)
        std::copy_n(input.data() + shot * checks, checks, padded.data() + shot * (checks + pad));
    const Bytes before = padded;
    Answer answer{{}, Bytes(shots, 0xA5)};
    decoder.batch_decode({padded.data(), checks + pad, shots, checks}, {output.data(), width + pad, shots, width},
                         answer.flags.data(), threads, logical);
    require(padded == before, "a call changed its input");
    for (std::size_t shot = 0; shot < shots; ++shot) {
        const auto* row = output.data() + shot * (width + pad);
        require(std::count(row + width, row + width + pad, 0xA5) == static_cast<long>(pad), "a call wrote into the padding");
        answer.rows.insert(answer.rows.end(), row, row + width);
    }
    return answer;
}

// A live session over the same shots: `visit` sees every commitment. The logical rows and the flags are read twice.
template <typename Visit>
Answer stream(ldpc::WindowDecoder& decoder, const Bytes& input, std::size_t shots, int threads, bool publish, Visit&& visit) {
    const std::size_t checks = input.size() / shots;
    decoder.start_stream(shots, threads, publish);
    for (;;) {
        while (decoder.stream_decode_ready()) {
            visit(decoder.stream_pending());
            decoder.stream_acknowledge();
        }
        const int round = decoder.stream_next_round();
        if (round < 0) break;
        Bytes values;
        for (std::size_t shot = 0; shot < shots; ++shot)
            for (const int row : decoder.stream_next_rows()) values.push_back(input[shot * checks + static_cast<std::size_t>(row)]);
        decoder.stream_push_round(round, values);
    }
    Answer first{Bytes(shots * decoder.stream_logical_count(), 0xA5), Bytes(shots, 0xA5)}, again = first;
    decoder.stream_finish(first.rows, first.flags);
    decoder.stream_finish(again.rows, again.flags);
    require(first == again, "a second finish changed the result");
    decoder.stream_close();
    return first;
}

// Rounds of `per_round` rows in random order with two empty rounds after the second. Parent 0 meets no row, each row has a
// parent of its own, and `extra` more join two rows of one round or of rounds one apart. The two observables of a parent
// follow from its rows in sector 0, so that sector proves them; `silent` adds parent 0 to an observable, and none does.
// `regular`: every round has the same parents, and a row's neighbours are the same row of other rounds, so that windows repeat.
struct Model {
    Model(int rounds, int per_round, int extra, bool silent, unsigned seed, bool regular = false) : horizon(rounds + 2) {
        std::mt19937 rng(seed);
        const int rows = rounds * per_round;
        std::vector<int> slot(static_cast<std::size_t>(rows));
        std::iota(slot.begin(), slot.end(), 0);
        if (regular) for (int r = 0; r < rows; ++r) at(slot, r) = r / per_round + rounds * (r % per_round);
        else std::shuffle(slot.begin(), slot.end(), rng);
        std::vector<std::uint8_t> sector(slot.size());
        labels.resize(slot.size());
        for (int r = 0; r < rows; ++r) {
            const int round = r / per_round;
            at(labels, at(slot, r)) = round < 2 ? round : round + 2;
            at(sector, at(slot, r)) = static_cast<std::uint8_t>(r & 1);
        }
        std::vector<Fault> faults{{.1, {}, silent ? std::vector<int>{0} : std::vector<int>{}}};
        const auto add = [&](int first, int second) {  // two rows, or one twice
            Fault fault{.1, {at(slot, first)}, {}};
            int met = first % 2 == 0, sum = first % 2 == 0 ? first / 2 : 0;
            if (second != first) {
                fault.dets.push_back(at(slot, second));
                std::sort(fault.dets.begin(), fault.dets.end());
                if (second % 2 == 0) ++met, sum += second / 2;
            }
            if (met & 1) fault.obs.push_back(0);
            if (sum & 1) fault.obs.push_back(1);
            faults.push_back(std::move(fault));
        };
        const auto draw = [&](int below) { return static_cast<int>(rng() % static_cast<unsigned>(below)); };
        for (int r = 0; r < rows; ++r) add(r, r);
        for (int j = 0; j < extra; ++j) {
            if (regular) {
                const int from = draw(per_round), to = draw(per_round), apart = draw(2);
                for (int round = 0; round + apart < rounds; ++round)
                    if (round != 1 || !apart) add(round * per_round + from, (round + apart) * per_round + to);
                continue;
            }
            const int r = draw(rows), round = r / per_round, reach = std::min(rounds, round == 1 ? 2 : round + 2) * per_round;
            add(r, r + draw(reach - r));
        }
        std::vector<std::vector<int>> flips;
        for (const Fault& fault : faults) {
            columns.push_back(fault.dets);
            flips.push_back(fault.obs);
        }
        pcm = pcm_from_columns(rows, columns);
        logical = pcm_from_columns(2, flips);
        enclosing = std::make_unique<ldpc::SectorModel>(make_input(faults, sector, 2));
        for (const auto s : sector) proved.push_back(static_cast<std::uint8_t>(s == 0));
    }
    Plan plan(int window, int stride) const {
        return std::make_shared<ldpc::WindowPlan>(pcm, labels, horizon, window, stride);
    }

    int horizon;
    std::vector<int> labels;
    std::vector<std::vector<int>> columns;
    ldpc::PCM pcm{0, 0, {0}, {}}, logical{0, 0, {0}, {}};
    std::unique_ptr<ldpc::SectorModel> enclosing;
    Bytes proved;  // a row of the sector that proves the observables
};

// Reference: random answers for every window, and what the owner publishes, worked out column by column. A committed byte
// counts by its low bit, and one above 1 fails its shot. A window fails a shot by such a byte or by a proved row that it
// leaves behind, and the shot's flag is false from there on. One shot in five has a malformed byte, committed or not.
// The committed columns explain every third syndrome; the others miss one row.
struct Replay {
    Replay(const Model& m, const ldpc::WindowPlan& plan, std::size_t shot_count, bool scoped, unsigned seed)
        : shots(shot_count), slices(ldpc::window_detail::slices(plan)) {
        std::mt19937 rng(seed);
        const std::size_t checks = m.labels.size(), bits = m.columns.size();
        rows.assign(shots * bits, 0);
        logicals.assign(shots * 2, 0);
        final.assign(shots, 1);
        for (const auto& slice : slices) {
            Bytes& answer = answers.emplace_back(shots * slice.columns.size());
            for (auto& byte : answer) byte = rng() % 8 == 0;
        }
        for (std::size_t shot = 0; shot < shots; shot += 5) {
            const std::size_t w = shot % 10 == 0 ? slices.size() - 1 : rng() % slices.size();
            const auto& local = slices[w].columns;
            const std::size_t column = shot % 10 != 0 ? rng() % local.size() :  // or the column without a row
                static_cast<std::size_t>(std::find(local.begin(), local.end(), 0) - local.begin());
            answers[w][shot * local.size() + column] = static_cast<std::uint8_t>(2 + rng() % 2);
        }
        for (std::size_t w = 0; w < slices.size(); ++w)
            for (std::size_t shot = 0; shot < shots; ++shot)
                for (const int c : slices[w].commit_local_columns)
                    rows[shot * bits + original(w, c)] = answers[w][shot * slices[w].columns.size() + static_cast<std::size_t>(c)];
        input = syndromes_of(m.pcm, rows);
        for (auto& bit : input) bit &= 1U;
        for (std::size_t shot = 0; shot < shots; ++shot)
            if (shot % 3 != 0) input[shot * checks + rng() % checks] ^= 1U;
        Bytes residual = input;
        for (std::size_t w = 0; w < slices.size(); ++w) {
            const auto& slice = slices[w];
            Bytes& taken = given.emplace_back();
            for (std::size_t shot = 0; shot < shots; ++shot) {
                std::uint8_t* remaining = residual.data() + shot * checks;
                for (const int row : slice.rows) taken.push_back(remaining[row]);
                bool good = true;
                for (const int c : slice.commit_local_columns) {
                    const std::size_t column = original(w, c);
                    const std::uint8_t byte = rows[shot * bits + column];
                    good = good && byte <= 1;
                    if ((byte & 1U) == 0) continue;
                    for (const int row : m.columns[column]) remaining[row] ^= 1U;
                }
                for (const int local : slice.retire_local_rows) {
                    const int row = at(slice.rows, local);
                    good = good && (remaining[row] == 0 || (scoped && !at(m.proved, row)));
                }
                failed_windows += !good;
                final[shot] = final[shot] && good;
                flags.push_back(final[shot]);
            }
        }
        for (auto& byte : rows) low.push_back(byte & 1U);
        logicals = syndromes_of(m.logical, low);
        for (auto& bit : logicals) bit &= 1U;
        unresolved = static_cast<std::uint64_t>(std::count(final.begin(), final.end(), std::uint8_t{0}));
        require(unresolved > 0 && unresolved < shots, "a replay has one outcome only");
    }
    std::size_t original(std::size_t w, int local) const { return static_cast<std::size_t>(at(slices[w].columns, local)); }

    std::size_t shots;
    std::vector<ldpc::WindowSlice> slices;
    std::vector<Bytes> answers, given;       // a window: its decoder's answers and syndromes
    Bytes input, rows, low, logicals, flags, final;  // `flags`: after each window, `final`: after the last
    std::uint64_t failed_windows = 0, unresolved = 0;
};

// The owner publishes the replay at every chunk and thread count, in batches, live and one shot at a time. `scoped`: its
// decoders prove one sector only, so it proves that sector's rows and publishes logical rows alone.
void follows_the_replay(const Model& m, int window, int stride, std::size_t shots, bool scoped, unsigned seed) {
    const Plan plan = m.plan(window, stride);
    const Replay r(m, *plan, shots, scoped, seed);
    const std::size_t windows = r.slices.size(), checks = m.labels.size(), bits = m.columns.size();
    std::vector<Prepared*> inners;
    const auto owner = [&](std::size_t chunk) {
        inners.clear();
        return ldpc::WindowDecoder(plan, inners_of(*plan, [&](std::size_t w, const auto&) {
            auto inner = std::make_unique<Prepared>(r.answers[w]);
            inner->scoped = scoped;
            inners.push_back(inner.get());
            return inner;
        }), chunk, &m.logical, scoped ? m.enclosing.get() : nullptr);
    };
    // What a call over the shots from `first` on found, against the replay.
    const auto handed = [&](std::size_t first, std::size_t count) {
        for (std::size_t w = 0; w < windows; ++w) {
            const std::size_t width = r.slices[w].rows.size();
            require(inners[w]->given.size() == count * width &&
                    std::equal(inners[w]->given.begin(), inners[w]->given.end(), r.given[w].begin() + static_cast<long>(first * width)),
                    "a window's decoder was given other syndromes");
            inners[w]->given.clear();
            inners[w]->next = first;
        }
    };
    // The commitments of a live session that starts at shot `first`.
    const auto visitor = [&](std::size_t first, std::size_t count, bool publish) {
        return [&, first, count, publish, w = std::size_t{0}, sum = Bytes(count * 2, 0)](const auto& packet) mutable {
            const auto& commits = r.slices[w].commit_local_columns;
            require(packet.window == w && packet.columns.size() == commits.size() &&
                    packet.corrections.size() == (publish ? count * commits.size() : 0), "a commitment has another shape");
            for (std::size_t c = 0; c < commits.size(); ++c) {
                const std::size_t column = r.original(w, commits[c]);
                require(packet.columns[c] == static_cast<int>(column), "a commitment names another column");
                for (std::size_t shot = 0; publish && shot < count; ++shot)
                    require(packet.corrections[shot * commits.size() + c] == r.low[(first + shot) * bits + column],
                            "a commitment has another correction");
            }
            require(std::equal(packet.satisfied.begin(), packet.satisfied.end(),
                               r.flags.begin() + static_cast<long>(w * shots + first)), "a commitment has another flag");
            for (std::size_t i = 0; i < sum.size(); ++i) sum[i] ^= packet.logical_delta[i];
            if (++w == windows)
                require(std::equal(sum.begin(), sum.end(), r.logicals.begin() + static_cast<long>(first * 2)),
                        "the commitments' logical rows do not add up");
        };
    };
    for (const auto& [chunk, threads] : std::vector<std::pair<std::size_t, int>>{{shots, 1}, {7, 1}, {64, 2}, {1024, 4}}) {
        auto decoder = owner(chunk);
        const auto counted = [&] {
            require(decoder.counters().failed_windows == r.failed_windows && decoder.counters().unresolved == r.unresolved,
                    "a call counted other failures");
            handed(0, shots);
        };
        if (!scoped) {
            require(decode(decoder, r.input, shots, threads) == Answer{plan->full_window() ? r.rows : r.low, r.final},
                    "a physical call differs from the replay");
            counted();
            const bool bypass = decoder.counters().full_window_bypass;
            require(bypass == plan->full_window() && inners.front()->classified == int(bypass),
                    "a full window's physical call is its decoder's own, with the rows classified");
        }
        require(decode(decoder, r.input, shots, threads, true) == Answer{r.logicals, r.final},
                "a logical call differs from the replay");
        require(!decoder.counters().full_window_bypass, "a logical call was its decoder's own");
        counted();
        for (const bool publish : {false, true}) {
            if (chunk < shots || (publish && scoped)) continue;
            require(stream(decoder, r.input, shots, threads, publish, visitor(0, shots, publish)) == Answer{r.logicals, r.final},
                    "a live session differs from the replay");
            counted();
        }
        // A call that failed leaves nothing behind.
        for (auto* inner : inners) inner->answers.clear();
        require(decode(decoder, Bytes(shots * checks, 0), shots, threads, true) == Answer{Bytes(shots * 2, 0), Bytes(shots, 1)} &&
                decoder.counters().unresolved == 0 && decoder.counters().failed_windows == 0, "a failure outlived its call");
    }
    // One shot at a time, by rows and, where its bytes are binary, by lists of columns.
    auto decoder = owner(64);
    for (std::size_t shot = 0; shot < std::min<std::size_t>(shots, 24); ++shot) {
        const auto part = [&](const Bytes& whole, std::size_t width) {
            return Bytes(whole.begin() + static_cast<long>(shot * width), whole.begin() + static_cast<long>((shot + 1) * width));
        };
        const Bytes input = part(r.input, checks), flag = part(r.final, 1), logicals = part(r.logicals, 2);
        const auto one = [&](bool lists, auto&& call) {
            for (std::size_t w = 0; w < windows; ++w) {
                inners[w]->given.clear();
                inners[w]->next = shot;
                inners[w]->columns = lists ? r.slices[w].columns.size() : 0;
            }
            call();
            handed(shot, 1);
        };
        for (const bool lists : {false, true}) {
            if (lists && shot % 5 == 0) continue;  // a list has no malformed byte
            if (!scoped) one(lists, [&] {
                require(decode(decoder, input, 1, 1) == Answer{part(plan->full_window() ? r.rows : r.low, bits), flag},
                        "a one-shot call differs from the replay");
            });
            one(lists, [&] {
                require(decode(decoder, input, 1, 1, true) == Answer{logicals, flag}, "a one-shot logical call differs");
            });
            one(lists, [&] {
                require(stream(decoder, input, 1, 1, !scoped, visitor(shot, 1, !scoped)) == Answer{logicals, flag},
                        "a one-shot session differs from the replay");
            });
        }
    }
    // A full window takes the flags of a decoder that proves its rows, and proves them itself where it has no flags.
    if (!plan->full_window() || scoped) return;
    auto proven = owner(1024);
    inners.front()->proving = true;
    require(decode(proven, r.input, shots, 1) == Answer{r.rows, Bytes(shots, 1)} && inners.front()->classified == 1 &&
            proven.counters().full_window_bypass && proven.counters().unresolved == 0, "a proving decoder's flags were not taken");
    inners.front()->next = 0;
    Bytes rows(shots * bits);
    proven.batch_decode({r.input.data(), checks, shots, checks}, {rows.data(), bits, shots, bits}, nullptr, 1);
    require(rows == r.rows && proven.counters().unresolved == r.unresolved, "a call without flags skipped its proof");
}

// Every window and stride over exact decoders explains every syndrome, and neither the team nor the output changes a row
// or the memory that is kept.
void exact_windows(const Model& m) {
    constexpr std::size_t shots = 513;
    std::mt19937 rng(7);
    Bytes input(shots * m.labels.size());
    for (auto& bit : input) bit = rng() & 1U;
    for (const int window : {2, 3, 4, m.horizon, m.horizon + 4})
        for (int stride = 1; stride <= std::max(1, std::min(window, m.horizon) - 1); ++stride) {
            const Plan plan = m.plan(window, stride);
            std::vector<std::unique_ptr<ldpc::OsdDecoder<float>>> solvers;
            ldpc::WindowDecoder decoder(plan, inners_of(*plan, [&](std::size_t, const auto& slice) {
                solvers.push_back(std::make_unique<ldpc::OsdDecoder<float>>(slice.pcm));
                return ldpc::make_window_inner(*solvers.back());
            }), 256, &m.logical);
            const Answer serial = decode(decoder, input, shots, 1);
            require(all(serial.flags, 1) && decoder.counters().unresolved == 0 && decoder.counters().failed_windows == 0,
                    "a window left a syndrome unexplained");
            require(syndromes_of(m.pcm, serial.rows) == input, "a proved correction has another syndrome");
            require(decoder.counters().window_calls == (plan->full_window() ? 1 : plan->window_count() * 3),
                    "a call ran another number of windows and chunks");
            const std::size_t kept = decoder.workspace_bytes();
            // One worker a core: a request above the budget runs at the budget, whatever OpenMP's own default is.
            const int budget = ldpc::runtime::physical_core_budget(), request = std::max(2, 2 * budget);
#ifdef _OPENMP
            const int narrowed = ldpc::detail::one_worker_a_core(request), before = omp_get_max_threads();
            omp_set_num_threads(1);
#else
            const int narrowed = 1;
#endif
            for (const int threads : {4, request, narrowed}) {
                require(decode(decoder, input, shots, threads) == serial, "the team changed a row");
                require(threads == 4 || decoder.counters().threads == narrowed, "a call did not run one worker a core");
            }
            require(budget <= 0 || narrowed <= budget, "a call ran more workers than cores");
#ifdef _OPENMP
            omp_set_num_threads(before);
#endif
            require(decode(decoder, input, shots, 4, true) == Answer{syndromes_of(m.logical, serial.rows), serial.flags},
                    "a logical call is not the projection of the physical one");
            const std::size_t logical_kept = decoder.workspace_bytes();
            require(plan->full_window() || logical_kept == kept, "the team or the logical rows kept more memory");
            decode(decoder, input, 1, 1);
            require(decoder.workspace_bytes() == logical_kept, "a small call changed the memory that is kept");
        }
}

// Refused plans, matrices and calls. A refused call writes nothing.
void refusals(const Model& m) {
    const auto plan = [&](std::vector<int> labels, int window, int stride) {
        return [&m, labels = std::move(labels), window, stride] { ldpc::WindowPlan(m.pcm, labels, m.horizon, window, stride); };
    };
    expect_refusal(plan(m.labels, 2, 2), "overlap");
    expect_refusal(plan({}, 2, 1), "detector_rounds");
    expect_refusal(plan(m.labels, 0, 1), "positive");
    expect_refusal(plan(m.labels, 2, 0), "commit");
    const ldpc::PCM one(1, 1, {0, 1}, {0});
    const auto single = std::make_shared<ldpc::WindowPlan>(one, std::vector<int>{0}, 1, 1, 1);
    ldpc::WindowDecoder decoder(single, zeros(*single));
    Bytes input{0, 2}, output(2, 0xA5), flags(2, 0xA5);
    expect_refusal([&] { decoder.batch_decode({input.data(), 1, 2, 1}, {output.data(), 1, 2, 1}, flags.data(), 1); }, "binary");
    expect_refusal([&] { decoder.batch_decode({input.data(), 2, 1, 2}, {output.data(), 1, 1, 1}, flags.data(), 1); }, "shape");
    expect_refusal([&] { decoder.batch_decode({output.data(), 1, 1, 1}, {output.data(), 1, 1, 1}, flags.data(), 1); }, "alias");
    expect(all(output, 0xA5) && all(flags, 0xA5), "a refused call wrote its output");
    ldpc::PCM twice(1, 1, {0, 1}, {0});  // its public arrays can be changed behind its checks
    twice.csr_ind.push_back(0);
    twice.csr_ptr.back() = 2;
    expect_refusal([&] { ldpc::WindowDecoder(single, zeros(*single), 2, &twice); }, "duplicate");

    // Decoders that prove one sector need the whole model that shows it, and publish logical rows only.
    const Plan sliding = m.plan(3, 1);
    const auto scoped = [&](const ldpc::SectorModel* model, bool marked = true) {
        return [&, model, marked] {
            return ldpc::WindowDecoder(sliding, inners_of(*sliding, [&](std::size_t, const auto&) {
                auto inner = std::make_unique<Prepared>();
                inner->scoped = marked;
                return inner;
            }), 4, &m.logical, model);
        };
    };
    const auto changed = [&](auto&& change) {  // the enclosing model after a change of its input
        std::vector<Fault> faults;
        std::vector<std::uint8_t> sector(m.enclosing->detector_sector().begin(), m.enclosing->detector_sector().end());
        const auto flips = [&](std::size_t j) {
            std::vector<int> obs;
            for (int o = 0; o < 2; ++o)
                for (int k = m.logical.csr_ptr[static_cast<std::size_t>(o)]; k < m.logical.csr_ptr[static_cast<std::size_t>(o) + 1]; ++k)
                    if (at(m.logical.csr_ind, k) == static_cast<int>(j)) obs.push_back(o);
            return obs;
        };
        for (std::size_t j = 0; j < m.columns.size(); ++j) faults.push_back({.1, m.columns[j], flips(j)});
        ldpc::SectorModelInput in;
        int marker = -1;
        change(faults, sector, marker);
        in = make_input(faults, sector, 2);
        in.logical_sector = marker;
        return ldpc::SectorModel(in);
    };
    const auto other = changed([](auto&, auto& sector, int&) { for (auto& s : sector) s ^= 1U; });
    const auto marked = changed([](auto&, auto&, int& marker) { marker = 0; });
    const auto wider = changed([](auto& faults, auto&, int&) { faults.push_back(faults.back()); });
    expect_refusal(scoped(nullptr), "enclosing model that certifies");
    expect_refusal(scoped(&other), "not the one the enclosing model certifies");
    expect_refusal(scoped(&marked), "whole SectorModel only");
    expect_refusal(scoped(&wider), "must be its enclosing model's");
    expect_refusal(scoped(m.enclosing.get(), false), "logical-sector inners only");
    auto accepted = scoped(m.enclosing.get())();
    Bytes syndrome(m.labels.size(), 0), row(m.columns.size(), 0);
    expect_refusal([&] {
        accepted.batch_decode({syndrome.data(), syndrome.size(), 1, syndrome.size()}, {row.data(), row.size(), 1, row.size()}, flags.data(), 1);
    }, "logical calls only");
    expect_refusal([&] { accepted.start_stream(1); }, "publish_corrections=False");
}

// Windows without rows, columns, observables or shots, and labels with wide gaps or rounds past the last label.
void empty_windows() {
    constexpr int huge = std::numeric_limits<int>::max();
    const ldpc::PCM empty(0, 0, {0}, {}), one(1, 1, {0, 1}, {0}), no_observables(0, 1, {0}, {}), two(2, 2, {0, 1, 2}, {0, 1});
    const auto nothing = std::make_shared<ldpc::WindowPlan>(empty, std::vector<int>{}, 3, 2, 1);
    ldpc::WindowDecoder decoder(nothing, zeros(*nothing), 2, &empty);
    for (const bool logical : {false, true}) {
        expect(decode(decoder, {}, 1, 1, logical) == Answer{{}, {1}}, "an empty matrix is not satisfied");
        decode(decoder, {}, 0, 1, logical);
        expect(decoder.counters().shots == 0 && decoder.counters().window_calls == 0, "an empty batch ran a window");
    }
    const auto single = std::make_shared<ldpc::WindowPlan>(one, std::vector<int>{0}, 1, 1, 1);
    ldpc::WindowDecoder silent(single, zeros(*single), 2, &no_observables);
    expect(decode(silent, {0, 1, 0}, 3, 1, true) == Answer{{}, {1, 0, 1}}, "a call without observables proves other rows");

    const ldpc::WindowPlan gap(two, {0, huge - 1}, huge, 2, 1);
    expect(gap.window_count() == 2 && gap.materialise(1).begin == huge - 2, "a gap changed the windows round it");
    expect(ldpc::WindowPlan(two, {0, huge - 1}, huge, huge / 2, 1).window_count() == 2, "wide windows over a gap do nothing");
    const ldpc::WindowPlan rowless(empty, {}, huge, 2, 1);
    expect(rowless.window_count() == 1 && rowless.materialise(0).end == huge, "an empty matrix has one window");
    for (const int rounds : {3, 40, huge}) {
        const ldpc::WindowPlan beyond(two, {0, 1}, rounds, 2, 1);
        std::vector<int> committed;
        for (const auto& slice : ldpc::window_detail::slices(beyond))
            for (const int local : slice.commit_local_columns) committed.push_back(at(slice.columns, local));
        std::sort(committed.begin(), committed.end());
        expect(beyond.window_count() == 2 && committed == std::vector<int>{0, 1}, "rounds past the last label added a window");
    }
}

// One shot at one worker may stop each sector decoder at a unique optimum, by the window's own model. The rows, the flags
// and the live commitments stay those of decoders that run every path, and some call starts fewer paths.
void unique_optimum_exit() {
    constexpr int rounds = 6, per_round = 2, paths = 6;
    std::vector<Fault> faults;
    for (int a = 0; a < rounds * per_round; a += per_round) {
        const int b = a + 1;
        faults.push_back({.04, {a}, {0}});
        faults.push_back({.05, {b}, {}});
        faults.push_back({.01, {a, b}, {}});
        if (a + per_round == rounds * per_round) break;
        faults.push_back({.02, {a, a + per_round}, {}});
        faults.push_back({.02, {b, b + per_round}, {0}});
    }
    std::vector<std::vector<int>> columns, flips;
    for (const Fault& fault : faults) {
        columns.push_back(fault.dets);
        flips.push_back(fault.obs);
    }
    std::vector<int> labels;
    for (int row = 0; row < rounds * per_round; ++row) labels.push_back(row / per_round);
    const ldpc::PCM pcm = pcm_from_columns(rounds * per_round, columns), logical = pcm_from_columns(1, flips);
    const auto plan = std::make_shared<ldpc::WindowPlan>(pcm, labels, rounds, 3, 1);
    using Sector = ldpc::SectorDecoder<float>;
    std::vector<std::unique_ptr<Sector>> stopping, complete;
    const auto build = [&](std::vector<std::unique_ptr<Sector>>& decoders, int correction_limit) {
        return std::make_unique<ldpc::WindowDecoder>(plan, inners_of(*plan, [&](std::size_t, const auto& slice) {
            std::vector<Fault> local;
            std::vector<std::uint8_t> sector;
            for (const int row : slice.rows) sector.push_back(static_cast<std::uint8_t>(row % per_round));
            for (const int column : slice.columns) {
                Fault& fault = local.emplace_back(at(faults, column));
                fault.dets.clear();
                for (const int row : at(columns, column)) {
                    const auto found = std::find(slice.rows.begin(), slice.rows.end(), row);
                    if (found != slice.rows.end()) fault.dets.push_back(static_cast<int>(found - slice.rows.begin()));
                }
            }
            ldpc::SectorOptions<float> options;
            options.paths = paths;
            options.iterations_per_sector = 3;
            options.stop_at_first_valid = true;
            options.stop_at_first_valid_path = false;
            options.interface_rule = ldpc::SectorInterfaceRule::MinSum;
            options.correction_limit = correction_limit;
            decoders.push_back(std::make_unique<Sector>(std::make_shared<const ldpc::SectorModel>(make_input(local, sector, 1)), options));
            return ldpc::make_window_inner(*decoders.back());
        }), 64, &logical);
    };
    const auto fast = build(stopping, 0), slow = build(complete, paths);
    const auto started = [](const auto& decoders) {
        std::uint64_t total = 0;
        for (const auto& decoder : decoders) total += decoder->counters().paths_started;
        return total;
    };
    const auto live = [](ldpc::WindowDecoder& window, const Bytes& syndrome) {
        Bytes record;
        const Answer final = stream(window, syndrome, 1, 1, true, [&](const auto& packet) {
            for (const auto* part : {&packet.corrections, &packet.logical_delta, &packet.satisfied})
                record.insert(record.end(), part->begin(), part->end());
        });
        return std::pair{record, final.flags};
    };
    constexpr std::size_t shots = 300;
    std::mt19937_64 rng(20261);
    const auto input = make_input(faults, interleaved(rounds * per_round), 1);
    Bytes block;
    int stopped = 0;
    for (std::size_t shot = 0; shot < shots; ++shot) {
        const Bytes syndrome = sample(input, rng);
        block.insert(block.end(), syndrome.begin(), syndrome.end());
        for (const bool logical_call : {false, true}) {
            require(decode(*fast, syndrome, 1, 1, logical_call) == decode(*slow, syndrome, 1, 1, logical_call),
                    "a one-shot call that stops early has another row or flag");
            stopped += started(stopping) < started(complete);
        }
        require(live(*fast, syndrome) == live(*slow, syndrome), "a live session that stops early has another commitment");
    }
    expect_ran({{"a one-shot call that starts fewer paths", stopped}});
    require(decode(*fast, block, shots, 1, true) == decode(*slow, block, shots, 1, true),
            "a batch that may stop early has another row or flag");
}

// A row that no correction explains, between two that have one, is an outcome of its shot: every other shot is repaired,
// each flag is an independent proof, and the repairs are counted. The decoder's own batch call still raises after that.
// `make` builds the decoder of a slice. With `bp_solves_none` each nonzero row is one repair. A window that is the whole
// problem hands the caller's rows on, and the integer decoders take no padding.
template <typename Make>
void repairs_in_a_window(bool osd, bool bp_solves_none, Make&& make, std::size_t pad = 3) {
    const ldpc::PCM pcm(3, 2, {0, 1, 1, 2}, {0, 1});
    const Bytes input{0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1};
    for (const int window : {2, 3}) {
        const auto plan = std::make_shared<ldpc::WindowPlan>(pcm, std::vector<int>{0, 1, 2}, 3, window, 1);
        std::vector<decltype(make(pcm))> solvers;
        ldpc::WindowDecoder decoder(plan, inners_of(*plan, [&](std::size_t, const auto& slice) {
            solvers.push_back(make(slice.pcm));
            return ldpc::make_window_inner(*solvers.back());
        }), 3, &pcm);
        for (const int threads : {1, 4}) {
            const auto counted = [&] {
                const auto& c = decoder.counters();
                return (osd ? c.lsd_invocations : c.osd_invocations) == 0 &&
                    (!bp_solves_none || (osd ? c.osd_invocations : c.lsd_invocations) == (window == 2 ? 7U : 4U));
            };
            const Answer physical = decode(decoder, input, 5, threads, false, pad);
            require(counted(), "a window counted other repairs");
            const Bytes syndromes = syndromes_of(pcm, physical.rows);
            for (std::size_t shot = 0; shot < 5; ++shot)
                require(physical.flags[shot] == std::equal(input.begin() + static_cast<long>(3 * shot), input.begin() + static_cast<long>(3 * shot + 3),
                                                           syndromes.begin() + static_cast<long>(3 * shot)), "a flag is not its row's proof");
            require(physical.flags == Bytes{1, 1, 0, 1, 0}, "a shot after an unsolvable one was not repaired");
            const Answer logical = decode(decoder, input, 5, threads, true, pad);
            require(counted() && logical == Answer{syndromes, physical.flags}, "a logical call repaired other rows");
        }
        if (window == 3) {
            if (pad == 0) expect_refusal([&] { decode(decoder, input, 5, 1); }, "requires tightly packed rows");
            expect_refusal([&] {
                auto& own = *solvers.front();
                if constexpr (requires { own.batch_decode_flat(input.data(), 5, nullptr, nullptr, 2); }) {
                    Bytes rows(10);
                    own.batch_decode_flat(input.data(), 5, rows.data(), nullptr, 2);
                } else {
                    std::vector<Bytes> rows(40, {0, 1, 0}), out;
                    own.batch_decode(rows, out);
                }
            }, "failed to satisfy");
            expect_refusal([&] { ldpc::make_window_inner(*solvers.front())->validate_pcm(ldpc::PCM(3, 2, {0, 1, 1, 2}, {1, 0})); },
                           "exact correction matrix and column order");
        }
    }
}

void repairs() {
    const auto priors = [](const ldpc::PCM& pcm) { return std::vector<float>(static_cast<std::size_t>(pcm.bit_count), .1F); };
    const auto bp = [&]<template <typename> class Decoder>(bool osd, int iterations) {
        repairs_in_a_window(osd, iterations == 0, [&, iterations](const ldpc::PCM& pcm) {
            ldpc::BpOptions<float> options;
            options.max_iterations = iterations;
            return std::make_unique<Decoder<float>>(pcm, priors(pcm), options);
        });
    };
    const auto simd = [&]<template <typename> class Decoder, typename T>(bool osd) {
        repairs_in_a_window(osd, true, [](const ldpc::PCM& pcm) {
            return std::make_unique<Decoder<T>>(pcm, std::vector<double>(static_cast<std::size_t>(pcm.bit_count), .1), false, 0);
        }, 0);
    };
    const auto ensemble = [&]<template <typename> class Decoder>(bool osd, int count, ldpc::SerialEnsembleSimdMode mode) {
        repairs_in_a_window(osd, false, [&, count, mode](const ldpc::PCM& pcm) {
            std::vector<ldpc::SerialEnsembleMember> members(static_cast<std::size_t>(count));
            for (auto& member : members) {
                member.axis = ldpc::SerialEnsembleAxis::HorizontalChecks;
                for (int row = 0; row < pcm.check_count; ++row) member.order.push_back(row);
                if (&member != &members.front()) std::reverse(member.order.begin(), member.order.end());
            }
            ldpc::SerialEnsembleOptions<float> options;
            options.bp.max_iterations = 1;
            options.simd_mode = mode;
            return std::make_unique<Decoder<float>>(pcm, priors(pcm), members, options);
        });
    };
    for (const int iterations : {0, 1}) {
        bp.operator()<ldpc::BpLsdDecoder>(false, iterations);
        bp.operator()<ldpc::BpOsdDecoder>(true, iterations);
    }
    simd.operator()<ldpc::BpSimdLsdDecoder, std::int8_t>(false);
    simd.operator()<ldpc::BpSimdLsdDecoder, std::int16_t>(false);
    simd.operator()<ldpc::BpSimdOsdDecoder, std::int8_t>(true);
    simd.operator()<ldpc::BpSimdOsdDecoder, std::int16_t>(true);
    for (const int count : {1, 2})
        for (const auto mode : {ldpc::SerialEnsembleSimdMode::Off, ldpc::SerialEnsembleSimdMode::Auto}) {
            ensemble.operator()<ldpc::EnsembleLsdDecoder>(false, count, mode);
            ensemble.operator()<ldpc::EnsembleOsdDecoder>(true, count, mode);
        }
}

// The repairs of every chunk are counted, those before a decoder raised as well, and none outlives its call.
void repair_counts() {
    const ldpc::PCM pcm(2, 2, {0, 1, 2}, {0, 1});
    for (const int width : {1, 2}) {
        const auto plan = std::make_shared<ldpc::WindowPlan>(pcm, std::vector<int>{0, 1}, 2, width, 1);
        Prepared* last = nullptr;
        ldpc::WindowDecoder decoder(plan, inners_of(*plan, [&](std::size_t w, const auto&) {
            auto inner = std::make_unique<Prepared>();
            inner->osd = w == 1;
            last = inner.get();
            return inner;
        }), 2, &pcm);
        const auto counted = [&](std::uint64_t each) {
            return decoder.counters().lsd_invocations == each && decoder.counters().osd_invocations == (width == 1 ? each : 0);
        };
        for (const bool logical : {false, true}) {
            decode(decoder, Bytes(10, 0), 5, 2, logical);
            require(counted(5), "the repairs of a chunk were lost");
            last->raises = true;
            expect_refusal([&] { decode(decoder, Bytes(10, 0), 5, 2, logical); }, "prepared failure");
            require(counted(2), "a call that raised lost its repairs");
            last->raises = false;
            decode(decoder, Bytes(2, 0), 1, 2, logical);
            require(counted(1), "repairs outlived their call");
            decode(decoder, {}, 0, 2, logical);
            require(counted(0), "an empty call kept repairs");
        }
    }
}

// An adapter accepts its decoder's own matrix alone, columns in order, and says whether the decoder's flags are proofs.
void adapters() {
    const char* const text = "exact correction matrix and column order";
    const ldpc::PCM own(2, 2, {0, 1, 2}, {0, 1}), permuted(2, 2, {0, 1, 2}, {1, 0}), denser(2, 2, {0, 2, 3}, {0, 1, 1});
    const std::vector<float> priors{.1F, .2F};
    ldpc::BpDecoder<float> bp(own, priors, 2);
    ldpc::LsdDecoder<float> lsd(own);
    ldpc::OsdDecoder<float> osd(own);
    ldpc::SerialEnsembleMember member;
    member.order = {0, 1};
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 2;
    ldpc::SerialScheduleEnsemble<float> ensemble(own, priors, std::vector<ldpc::SerialEnsembleMember>{member}, options);
    const auto check = [&](auto& decoder) {
        ldpc::make_window_inner(decoder)->validate_pcm(own);
        for (const auto* wrong : {&permuted, &denser})
            expect_refusal([&] { ldpc::make_window_inner(decoder)->validate_pcm(*wrong); }, text);
    };
    check(bp);
    check(lsd);
    check(osd);
    check(ensemble);
    ldpc::OsdDecoder<float> wrong(permuted);
    const auto plan = std::make_shared<ldpc::WindowPlan>(own, std::vector<int>{0, 1}, 2, 2, 1);
    expect_refusal([&] {
        ldpc::WindowDecoder(plan, inners_of(*plan, [&](std::size_t, const auto&) { return ldpc::make_window_inner(wrong); }));
    }, text);
    // BP proves its rows while it checks its last iteration; an ensemble's best row can satisfy H without a flag.
    expect(ldpc::make_window_inner(bp)->proves(nullptr), "the flags of BP are proofs");
    bp.check_syndrome = false;
    expect(!ldpc::make_window_inner(bp)->proves(nullptr) && !ldpc::make_window_inner(ensemble)->proves(nullptr),
           "these flags are no proofs");

    // A sector decoder compares the parents that can occur, and the offset of those that always do.
    const auto model = std::make_shared<ldpc::SectorModel>(make_input({{0, {0}, {}}, {.1, {0}, {}}, {1, {1}, {}}, {.2, {1}, {}}}, {0, 1}, 0));
    ldpc::SectorDecoder<float> sector(model, {});
    const auto adapter = ldpc::make_window_inner(sector);
    adapter->validate_pcm(ldpc::PCM(2, 4, {0, 2, 4}, {0, 1, 2, 3}));
    adapter->validate_pcm(ldpc::PCM(2, 4, {0, 1, 4}, {1, 0, 2, 3}));  // the impossible parent 0 moved
    expect_refusal([&] { adapter->validate_pcm(ldpc::PCM(2, 4, {0, 3, 4}, {0, 1, 2, 3})); }, text);
    expect_refusal([&] { adapter->validate_pcm(ldpc::PCM(2, 4, {0, 2, 4}, {0, 3, 1, 2})); }, text);
    for (const int width : {63, 64, 65}) {  // about one word
        ldpc::OsdDecoder<float> wide(ldpc::PCM(2, width, {0, 1, 2}, {0, width - 1}));
        ldpc::make_window_inner(wide)->validate_pcm(ldpc::PCM(2, width, {0, 1, 2}, {0, width - 1}));
        expect_refusal([&] { ldpc::make_window_inner(wide)->validate_pcm(ldpc::PCM(2, width, {0, 1, 2}, {0, width - 2})); }, text);
    }
}

// A chunk that is not named gives each worker four tiles of 64 lanes and holds 1,024 shots at least; a named one stays.
void chunk_follows_the_workers() {
#ifdef _OPENMP
    const ldpc::PCM pcm(2, 2, {0, 1, 2}, {0, 1});
    const auto plan = std::make_shared<ldpc::WindowPlan>(pcm, std::vector<int>{0, 1}, 2, 1, 1);
    constexpr std::size_t shots = 3000;
    std::size_t width = 0;  // of the call, one worker a core
    const auto chunks = [&](bool follow, int threads) {
        ldpc::WindowDecoder decoder(plan, zeros(*plan), 1024);
        if (follow) decoder.follow_workers_with_chunk();
        decode(decoder, Bytes(shots * 2, 0), shots, threads);
        width = static_cast<std::size_t>(decoder.counters().threads);
        return decoder.counters().window_calls / plan->window_count();
    };
    expect(chunks(false, 8) == 3, "a named chunk moved with the workers");
    expect(chunks(true, 1) == 3, "one worker left the smallest chunk");
    const std::size_t followed = chunks(true, 8), chunk = std::max<std::size_t>(1024, width * 4 * 64);
    expect(followed == (shots + chunk - 1) / chunk, "the chunk did not follow the workers");
#endif
}

// The memory and the work of a long stream follow the rows of its active window, not its length: the first session
// clears that much, later ones nothing, and each row is proved once, where it retires.
void long_streams() {
    using namespace window_work;
    constexpr std::size_t shots = 7;
    for (const int rounds : {20, 100, 400}) {
        const std::size_t checks = 2 * static_cast<std::size_t>(rounds);
        std::vector<std::vector<int>> columns;
        std::vector<int> labels;
        for (int row = 0; row < 2 * rounds; ++row) {
            columns.push_back({row});
            labels.push_back((2 * rounds - row - 1) / 2);
        }
        const ldpc::PCM pcm = pcm_from_columns(2 * rounds, columns), logical(1, pcm.bit_count, {0, 1}, {0});
        const auto plan = std::make_shared<ldpc::WindowPlan>(pcm, labels, rounds, 5, 2);
        std::size_t rows = 0, width = 0;
        for (const auto& slice : ldpc::window_detail::slices(*plan)) {
            rows = std::max(rows, slice.rows.size());
            width = std::max(width, slice.columns.size());
        }
        ldpc::WindowDecoder decoder(plan, zeros(*plan), shots, &logical);
        decoder.follow_workers_with_chunk();
        const Bytes input(shots * checks, 0);
        for (int session = 0; session < 3; ++session) {
            setup_zero_bytes = proof_rows = chunk_shot_bytes = finite_input_bytes = retired_rows = 0;
            decoder.start_stream(shots, 1, false);
            const std::size_t cleared = setup_zero_bytes, price = chunk_shot_bytes;
            decoder.stream_close();
            require(session == 0 ? cleared > 0 && cleared <= shots * rows : cleared == 0, "a session clears more than a window");
            require(price <= rows * 2 + width + 8, "a session's memory limit counts the rows of every round");
            require(all(stream(decoder, input, shots, 1, false, [](const auto&) {}).flags, 1), "a zero stream failed");
            require(retired_rows == shots * checks && proof_rows == 0, "a row was not proved once, where it retires");
            require(decoder.stream_workspace_bytes() <= shots * (rows * 2 + width + 16) + 128, "a session keeps the rows of every round");
            decode(decoder, input, shots, 1, true);  // a batch in between grows nothing either
        }
    }
}

}  // namespace

int main() {
    const Model small(6, 4, 24, false, 1), silent(6, 4, 24, true, 2), long_model(100, 2, 150, false, 3), regular(60, 4, 4, false, 4, true);
    require(regular.plan(3, 1)->runs().size() <= 8, "the windows of equal rounds do not repeat");
    unsigned seed = 0;
    for (const auto& [window, stride] : std::vector<std::pair<int, int>>{{2, 1}, {3, 1}, {4, 2}, {5, 3}, {8, 1}}) {
        follows_the_replay(silent, window, stride, 306, false, ++seed);
        follows_the_replay(small, window, stride, 306, true, ++seed);
    }
    for (const auto& [window, stride] : std::vector<std::pair<int, int>>{{3, 1}, {5, 2}, {7, 2}}) {
        for (const Model* model : {&long_model, &regular})
            for (const bool scoped : {false, true}) follows_the_replay(*model, window, stride, 40, scoped, ++seed);
    }
    exact_windows(small);
    refusals(small);
    empty_windows();
    unique_optimum_exit();
    repairs();
    repair_counts();
    adapters();
    chunk_follows_the_workers();
    long_streams();
    return finish();
}
