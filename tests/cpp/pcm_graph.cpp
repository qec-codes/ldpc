// pcm_graph.cpp: the check matrix of a decoder.
//
// ldpc::PCM refuses every array that is no matrix over GF(2), each with its own text, and keeps the order of a row. The
// view by columns lists the same entries.
//
// Every decoder class takes a copy of the matrix that it is given: it checks the public fields again, for the logical
// matrix too, answers the same after the caller has changed or destroyed the matrix, and several threads can build and
// use decoders of one matrix. Run it under a race detector for the last. A repair pipeline, its ensemble and their
// copies for more threads share one copy.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/pipelines/bp_simd_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_osd_decoder.hpp"
#include "ldpc/ldpc.hpp"

#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using ldpc_test::at, ldpc_test::expect, ldpc_test::refusal;
using Bytes = std::vector<std::uint8_t>;

// A friend of the owners of a graph.
struct ldpc::PcmGraphOwnershipTestAccess {
    template <typename Pipeline>
    static bool one_graph(const Pipeline& pipeline) {
        if (pipeline.direct_pipeline_ != nullptr) {
            using Direct = typename Pipeline::Direct;
            const Direct copy(*pipeline.direct_pipeline_, typename Direct::CloneTag{});
            return pipeline.direct_pipeline_->bp_.immutable_graph() == pipeline.graph_storage_ &&
                   copy.bp_.immutable_graph() == pipeline.graph_storage_;
        }
        using Ensemble = SerialScheduleEnsemble<double>;
        const Ensemble copy(*pipeline.ensemble_, typename Ensemble::CloneTag{});
        return pipeline.ensemble_->graph_storage_ == pipeline.graph_storage_ &&
               copy.graph_storage_ == pipeline.graph_storage_;
    }
};

namespace {

void check_refusals() {
    const auto refused = [](int checks, int bits, std::vector<int> ptr, std::vector<int> ind, const std::string& why) {
        const std::string text = refusal([&] { const ldpc::PCM pcm(checks, bits, ptr, ind); });
        expect(why.empty() ? text.empty() : text.find(why) != std::string::npos,
               "the matrix \"" + why + "\" gave \"" + text + '"');
    };
    refused(-1, 2, {0}, {}, "non-negative");
    refused(1, -1, {0, 0}, {}, "non-negative");
    refused(2, 2, {0, 1}, {0}, "csr_ptr length");
    refused(std::numeric_limits<int>::max(), 0, {0}, {}, "csr_ptr length");
    refused(1, 2, {1, 1}, {0}, "start at zero");
    refused(2, 2, {0, 2, 1}, {0}, "monotonic");
    refused(1, 2, {0, 1}, {0, 1}, "final entry");
    refused(1, 2, {0, 1}, {2}, "outside");
    refused(1, 2, {0, 1}, {-1}, "outside");
    refused(1, 2, {0, 3}, {0, 0, 1}, "duplicate");
    refused(2, 4, {0, 2, 6}, {0, 1, 2, 0, 3, 2}, "duplicate");

    refused(0, 0, {0}, {}, "");
    refused(2, 3, {0, 0, 0}, {}, "");
    refused(3, 2, {0, 2, 2, 4}, {1, 0, 0, 1}, "");
}

void check_columns() {
    // Rows out of order, a row and a column without entries.
    ldpc::PCM pcm(4, 5, {0, 3, 5, 5, 6}, {2, 0, 3, 3, 0, 2});
    expect(pcm.edge_count == 6 && pcm.csr_ind == std::vector<int>({2, 0, 3, 3, 0, 2}), "a row keeps its order");
    for (int round = 0; round < 2; ++round) {
        expect(!pcm.has_csc() && pcm.csc_ptr.empty(), "the view by columns is made when it is asked for");
        pcm.ensure_csc();
        expect(pcm.has_csc() && pcm.csc_ptr == std::vector<int>({0, 2, 2, 4, 6, 6}) &&
                   pcm.csc_ind == std::vector<int>({0, 1, 0, 3, 0, 1}) &&
                   pcm.csc_edge == std::vector<int>({1, 4, 0, 5, 2, 3}),
               "the entries by columns");
        pcm.clear_csc();
    }
    ldpc::PCM empty(2, 2, {0, 0, 0}, {});
    empty.ensure_csc();
    expect(empty.has_csc() && empty.csc_ptr == std::vector<int>({0, 0, 0}) && empty.csc_ind.empty(), "no entries");
}

// ---------------------------------------------------------------------------
// The decoder classes
// ---------------------------------------------------------------------------

constexpr int kChecks = 16, kBits = 32;
const std::vector<double> kProbabilities(kBits, 0.05);

struct AnyDecoder {
    std::function<Bytes(const Bytes&)> decode;
    std::function<void(const ldpc::PCM&)> set_logicals;
};

template <typename Decoder, typename... Args>
AnyDecoder made(const ldpc::PCM& pcm, const Args&... args) {
    const auto decoder = std::make_shared<Decoder>(pcm, args...);
    if constexpr (sizeof...(Args) == 0) decoder->set_channel_probs(kProbabilities);
    return {[decoder](const Bytes& syndrome) -> Bytes { return decoder->decode(syndrome); },
            [decoder](const ldpc::PCM& logicals) { decoder->set_logical_observables(logicals); }};
}

std::vector<ldpc::SerialEnsembleMember> members(int count) {
    std::vector<ldpc::SerialEnsembleMember> out;
    for (int member = 0; member < count; ++member) {
        std::vector<int> order;
        for (int check = 0; check < kChecks; ++check) order.push_back((check + 5 * member) % kChecks);
        out.push_back({ldpc::SerialEnsembleAxis::HorizontalChecks, order});
    }
    return out;
}

ldpc::SerialEnsembleOptions<double> ensemble_options() {
    ldpc::SerialEnsembleOptions<double> options;
    options.bp.max_iterations = 4;
    options.correction_limit = 1;
    return options;
}

using Make = std::function<AnyDecoder(const ldpc::PCM&)>;

std::vector<std::pair<std::string, Make>> classes() {
    using namespace ldpc;
    BpOptions<double> bp;
    bp.max_iterations = 4;
    const auto options = ensemble_options();
    std::vector<std::pair<std::string, Make>> out{
        {"OsdDecoder", [](const PCM& pcm) { return made<OsdDecoder<double>>(pcm); }},
        {"LsdDecoder", [](const PCM& pcm) { return made<LsdDecoder<double>>(pcm); }},
        {"BpOsdDecoder", [=](const PCM& pcm) { return made<BpOsdDecoder<double>>(pcm, kProbabilities, bp); }},
        {"BpLsdDecoder", [=](const PCM& pcm) { return made<BpLsdDecoder<double>>(pcm, kProbabilities, bp); }},
        {"BpSimdOsdDecoder",
         [](const PCM& pcm) { return made<BpSimdOsdDecoder<std::int16_t>>(pcm, kProbabilities, false, 4); }},
        {"BpSimdLsdDecoder",
         [](const PCM& pcm) { return made<BpSimdLsdDecoder<std::int16_t>>(pcm, kProbabilities, false, 4); }},
        {"SerialScheduleEnsemble",
         [=](const PCM& pcm) {
             return made<SerialScheduleEnsemble<double>>(pcm, kProbabilities, members(2), options);
         }},
        {"EnsembleOsdDecoder",
         [=](const PCM& pcm) { return made<EnsembleOsdDecoder<double>>(pcm, kProbabilities, members(2), options); }},
        {"EnsembleLsdDecoder",
         [=](const PCM& pcm) { return made<EnsembleLsdDecoder<double>>(pcm, kProbabilities, members(2), options); }},
    };
    for (const auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding, BpSchedule::SerialVerticalBitwise,
                                BpSchedule::SerialHorizontalCheckwise}) {
        const std::string name = ", schedule " + std::to_string(static_cast<int>(schedule));
        out.emplace_back("BpDecoder" + name, [=](const PCM& pcm) {
            return made<BpDecoder<double>>(pcm, kProbabilities, 4, true, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, nullptr, nullptr,
                                           schedule);
        });
        out.emplace_back("BpSimdDecoder" + name, [=](const PCM& pcm) {
            return made<BpSimdDecoder<std::int16_t>>(pcm, kProbabilities, false, 4, -1, 0.0, 1, 0, 1.0, schedule);
        });
        out.emplace_back("BpDecoder set to" + name, [=](const PCM& pcm) {
            const auto decoder = std::make_shared<BpDecoder<double>>(pcm, kProbabilities, 4);
            decoder->set_schedule(schedule);
            return AnyDecoder{[decoder](const Bytes& syndrome) {
                                  std::vector<Bytes> rows;
                                  decoder->batch_decode({syndrome, syndrome}, rows, nullptr, 1);
                                  return rows[1];
                              },
                              [decoder](const PCM& logicals) { decoder->set_logical_observables(logicals); }};
        });
    }
    return out;
}

void check_decoders() {
    const ldpc::PCM pcm = ldpc_test::weight_three_pcm(kChecks, kBits, 7U);
    const auto syndromes = ldpc_test::nonzero_syndromes(pcm, 12, 0.06, 3U);
    expect(syndromes.size() == 12U, "the syndromes");
    ldpc::PCM repeated = pcm, repeated_logicals(1, kBits, {0, 2}, {0, 1});
    repeated.csr_ind[1] = repeated.csr_ind[0];
    repeated_logicals.csr_ind[1] = 0;

    std::vector<std::vector<Bytes>> answers;
    for (const auto& [name, make] : classes()) {
        expect(refusal([&] { make(repeated); }).find("duplicate") != std::string::npos,
               name + " takes a repeated entry in the matrix");

        auto source = std::make_unique<ldpc::PCM>(pcm);
        const AnyDecoder decoder = make(*source);
        expect(refusal([&] { decoder.set_logicals(repeated_logicals); }).find("duplicate") != std::string::npos,
               name + " takes a repeated entry in the logical matrix");
        const auto all = [&] {
            std::vector<Bytes> rows;
            for (const Bytes& syndrome : syndromes) rows.push_back(decoder.decode(syndrome));
            return rows;
        };
        answers.push_back(all());
        source->csr_ind.assign(source->csr_ind.size(), 2);
        source->edge_count = 1;
        source->clear_csc();
        expect(all() == answers.back(), name + " reads the changed matrix");
        source.reset();
        expect(all() == answers.back(), name + " reads the destroyed matrix");
        if (name.find("Osd") != std::string::npos || name.find("Lsd") != std::string::npos) {
            for (std::size_t shot = 0; shot < syndromes.size(); ++shot) {
                expect(ldpc_test::syndrome_of(pcm, answers.back()[shot]) == syndromes[shot], name + ": a solution");
            }
        }
    }

    std::vector<int> wrong(4);
    std::vector<std::thread> threads;
    for (int thread = 0; thread < 4; ++thread) {
        threads.emplace_back([&, thread] {
            const auto table = classes();
            for (std::size_t each = 0; each < 3 * table.size(); ++each) {
                const std::size_t index = (each + static_cast<std::size_t>(thread) * 5U) % table.size();
                const AnyDecoder decoder = table[index].second(pcm);
                for (std::size_t shot = 0; shot < syndromes.size(); ++shot) {
                    at(wrong, thread) += decoder.decode(syndromes[shot]) != answers[index][shot];
                }
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
    expect(wrong == std::vector<int>(4), "decoders of one matrix in four threads");
    expect(!pcm.has_csc(), "a decoder writes to the matrix that it is given");

    using Access = ldpc::PcmGraphOwnershipTestAccess;
    for (const int count : {1, 2}) {
        const ldpc::EnsembleLsdDecoder<double> lsd(pcm, kProbabilities, members(count), ensemble_options());
        const ldpc::EnsembleOsdDecoder<double> osd(pcm, kProbabilities, members(count), ensemble_options());
        expect(Access::one_graph(lsd) && Access::one_graph(osd), "a pipeline holds one copy of the matrix");
    }
}

}  // namespace

int main() {
    check_refusals();
    check_columns();
    check_decoders();
    return ldpc_test::finish();
}
