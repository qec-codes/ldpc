// The program ldpc-decode. It decodes a file of shots, or shots as they arrive, with a decoder that `ldpc export` wrote.
//
// The file of the decoder holds the problem and the value of every option. The program has no default values, and it stops
// at an option that it does not know, so it always builds the decoder that Python built. It builds the decoder once, warms
// it up on random shots of the problem and then reads the shots.
//
// benchmarks/run.py measures decoders with this program and its option --repeats.
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "json.hpp"
#include "ldpc/ldpc.hpp"
#include "ldpc/decoders/core/detail/packed_byte_codec.hpp"
#include "ldpc/decoders/higher_order/higher_order_decoder.hpp"
#include "ldpc/decoders/sector/sector_halves.hpp"
#ifdef LDPC_HAS_CUDA
#include "ldpc/decoders/pipelines/gpu/pipeline_decoder.hpp"
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"
#endif

using namespace ldpc;
using Bytes = std::vector<uint8_t>;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

// ---- the file of the decoder -----------------------------------------------------------------------------------------
template <class E> using Names = std::vector<std::pair<const char*, E>>;

// The members of a JSON object, read by name. finish() refuses a member that was not read.
class Options {
public:
    explicit Options(const Json& object) {
        object.members([&](const std::string& name, const Json& value) {
            if (!held_.emplace(name, value).second) fail(name + " is given twice");
        });
    }
    bool has(const std::string& name) const { return held_.count(name) != 0; }

    // Calls use(value) with the member `name` and puts the name before an error.
    template <class Use> auto with(const std::string& name, Use&& use) {
        if (!has(name)) fail(name + " is missing");
        used_.insert(name);
        try {
            return use(held_.at(name));
        } catch (const std::runtime_error& error) {
            fail(name + ": " + error.what());
        }
    }
    template <class T> T get(const std::string& name) {
        return with(name, [](const Json& value) { return value.as<T>(); });
    }
    template <class T> void read(const std::string& name, T& into) { into = get<T>(name); }
    template <class E> void read(const std::string& name, E& into, const Names<E>& names) {
        into = named(name, get<std::string>(name), names);
    }
    template <class E> void read(const std::string& name, std::vector<E>& into, const Names<E>& names) {
        for (const auto& word : get<std::vector<std::string>>(name)) into.push_back(named(name, word, names));
    }
    template <class T> void expect(const std::string& name, const T& value) {
        if (get<T>(name) != value) fail("this program knows only one value of " + name + ", and the file has another");
    }
    void finish() const {
        for (const auto& [name, value] : held_)
            if (!used_.count(name)) fail("this program does not know the option " + name);
    }

private:
    template <class E> static E named(const std::string& name, const std::string& word, const Names<E>& names) {
        for (const auto& [known, value] : names) if (word == known) return value;
        fail("this program does not know " + name + " = " + word);
    }
    std::map<std::string, Json> held_;
    std::set<std::string> used_;
};

// Lists of whole numbers, one after another in `held`. List j starts at begins[j] and ends at begins[j + 1].
struct Lists {
    std::vector<int> begins{0}, held;

    size_t size() const { return begins.size() - 1; }
    std::span<const int> operator[](size_t j) const { return {held.data() + begins[j], held.data() + begins[j + 1]}; }
};

// The faults of a circuit. Each one has a probability and flips some detectors and observables.
struct Problem {
    int detectors = 0, observables = 0;
    std::vector<double> probabilities;
    Lists fault_detectors, fault_observables;

    explicit Problem(Options& file) {
        file.read("detectors", detectors);
        file.read("observables", observables);
        if (detectors < 1 || observables < 1) fail("a decoder needs detectors and observables");
        file.read("probabilities", probabilities);
        for (const double p : probabilities) if (!(p >= 0 && p <= 1)) fail("a probability is below 0 or above 1");
        const auto lists = [&](const std::string& name, int limit) {
            Lists out;
            file.with(name, [&](const Json& all) {
                all.items([&](const Json& list) {
                    list.items([&](const Json& item) {
                        const int number = item.as<int>();
                        if (number < 0 || number >= limit) fail(std::to_string(number) + " is not a number from 0 to " + std::to_string(limit - 1));
                        out.held.push_back(number);
                    });
                    out.begins.push_back(int(out.held.size()));
                });
                if (out.size() != probabilities.size()) fail("a list for each fault is needed");
            });
            return out;
        };
        fault_detectors = lists("fault_detectors", detectors);
        fault_observables = lists("fault_observables", observables);
    }

    // Draws random shots, with one byte per detector. A fault happens in each shot with its own probability.
    void draw(size_t shots, std::mt19937_64& random, Bytes& rows) const {
        const size_t width = size_t(detectors);
        rows.assign(shots * width, 0);
        for (size_t j = 0; j < probabilities.size(); ++j) {
            const auto pass = [&] {   // the number of shots without the fault before the next shot with it
                return std::floor(std::log1p(-std::generate_canonical<double, 53>(random)) / std::log1p(-probabilities[j]));
            };
            for (double shot = pass(); shot < double(shots); shot += 1 + pass())
                for (const int d : fault_detectors[j]) rows[size_t(shot) * width + size_t(d)] ^= 1;
        }
    }
};

const Names<LlrHistoryMode> kHistory{{"final", LlrHistoryMode::Final}, {"round_minimum", LlrHistoryMode::RoundMinimum}};
const Names<bool> kCutoff{{"complete_round", false}, {"arrival", true}};

// ---- decoders --------------------------------------------------------------------------------------------------------
struct Decoder {
    std::function<const Bytes&(const Bytes&)> one;                 // decodes one shot, with one byte per detector
    std::function<void(const uint8_t*, size_t, uint8_t*)> batch;   // decodes many shots in one call
};

// The matrix whose column j has its ones in the rows of list j.
PCM matrix(int rows, const Lists& columns) {
    std::vector<int> begins(size_t(rows) + 1), held(columns.held.size());
    for (const int row : columns.held) ++begins[size_t(row) + 1];
    std::partial_sum(begins.begin(), begins.end(), begins.begin());
    auto next = begins;
    for (size_t j = 0; j < columns.size(); ++j)
        for (const int row : columns[j]) held[size_t(next[size_t(row)]++)] = int(j);
    return PCM(rows, int(columns.size()), begins, held);
}

// BP on the whole check matrix, without repair or with OSD or LSD, as in BpDecoder(circuit), BpOsdDecoder(circuit) and
// BpLsdDecoder(circuit).
Decoder matrix_decoder(Options& s, const std::string& kind, const Problem& problem, int threads) {
    BpOptions<float> bp;
    s.read("max_iterations", bp.max_iterations);
    s.read("schedule", bp.schedule, {{"Flooding", BpSchedule::Flooding}, {"SingleScanFlooding", BpSchedule::SingleScanFlooding},
                                     {"SerialVerticalBitwise", BpSchedule::SerialVerticalBitwise},
                                     {"SerialHorizontalCheckwise", BpSchedule::SerialHorizontalCheckwise}});
    s.read("check_update", bp.check_update, {{"MinSum", BpCheckUpdate::MinSum}, {"ProductSum", BpCheckUpdate::ProductSum},
                                             {"ProductSumProbabilityRatios", BpCheckUpdate::ProductSumProbabilityRatios}});
    s.read("min_sum_offset", bp.min_sum_offset);
    s.read("min_sum_normalization", bp.min_sum_normalization);
    s.read("min_sum_clamp", bp.min_sum_clamp);
    s.read("layered", bp.layered);
    if (s.has("layers")) s.read("layers", bp.layers.emplace());
    const auto backend = s.get<std::string>("backend");
    const std::vector<float> probabilities(problem.probabilities.begin(), problem.probabilities.end());
    const PCM checks = matrix(problem.detectors, problem.fault_detectors);
    const PCM observables = matrix(problem.observables, problem.fault_observables);
    const size_t width = size_t(problem.detectors), flips = size_t(problem.observables);
#ifdef LDPC_HAS_CUDA
    if (backend == "cuda") {
        gpu::PipelineOptions<float> o;
        o.bp = bp;
        s.read("check_syndrome", o.bp.check_syndrome);
        s.read("syndrome_check_interval", o.bp.syndrome_check_interval);
        s.read("product_sum_offset", o.bp.product_sum_offset);
        s.read("product_sum_normalization", o.bp.product_sum_normalization);
        s.read("product_sum_clamp", o.bp.product_sum_clamp);
        if (s.has("serial_order")) s.read("serial_order", o.serial_order.emplace());
        o.repair = kind == "bp_osd" ? gpu::Repair::Osd : kind == "bp_lsd" ? gpu::Repair::Lsd : gpu::Repair::None;
        s.read("device_id", o.gpu.device_id);
        s.read("chunk_shots", o.gpu.chunk_shots);
        s.read("cooperative_threads", o.gpu.cooperative_threads);
        s.read("repair_device_headroom_bytes", o.gpu.repair_device_headroom_bytes);
        s.read("use_cuda_graph", o.gpu.use_cuda_graph);
        s.read("stream_chunks", o.gpu.stream_chunks);
        s.read("sticky_posterior", o.gpu.sticky_posterior);
        s.read("collect_statistics", o.gpu.collect_statistics);
        s.read("collect_posteriors", o.collect_posteriors);
        s.read("allow_approximate_math", o.gpu.allow_approximate_math);
        if (kind != "bp") s.read("llr_history", o.llr_history, kHistory);
        if (kind == "bp_osd") s.read("refinement", o.osd.osd_refine);
        if (kind == "bp_lsd") {
            s.read("refinement", o.lsd.lsd_refine);
            s.read("bits_per_step", o.lsd.bits_per_step);
            s.read("candidate_tie_shift", o.lsd.candidate_tie_shift);
            s.read("lsd_local_columns", o.gpu.lsd_local_columns);
            s.read("lsd_local_rows", o.gpu.lsd_local_rows);
            s.read("lsd_overflow_slots", o.gpu.lsd_overflow_slots);
        }
        s.finish();
        std::vector<float> llrs;
        for (const float p : probabilities) llrs.push_back(bsc_prob_to_llr(p));
        const auto d = std::make_shared<gpu::Pipeline<float>>(checks, llrs, o, &observables, &probabilities);
        const auto row_out = std::make_shared<Bytes>(flips);
        return {[=](const Bytes& row) -> const Bytes& { d->decode(row, *row_out, true); return *row_out; },
                [=](const uint8_t* rows, size_t shots, uint8_t* out) {
                    d->decode_batch({rows, shots * width}, shots, {out, shots * flips}, true, false);
                }};
    }
#endif
    const auto ready = [&](auto d) -> Decoder {
        s.finish();
        d->set_backend_request(backend.c_str());
        d->set_logical_observables(observables, true);
        const auto iterations = std::make_shared<std::vector<int>>();
        return {[d](const Bytes& row) -> const Bytes& { return d->decode_logical(row); },
                [=](const uint8_t* rows, size_t shots, uint8_t* out) {
                    const auto in = detail::make_syndrome_rows(rows, width, shots, width);
                    const auto to = detail::make_mutable_rows(out, flips, shots, flips);
                    if constexpr (requires { d->last_converged_bp(); }) {  // with a repair: keep the row of a shot without a solution
                        detail::FlatBatchAccess::decode(*d, in, to, iterations.get(), threads, true, detail::BatchSatisfaction{nullptr, true});
                    } else {
                        detail::FlatBatchAccess::decode(*d, in, to, iterations.get(), threads, true);
                    }
                }};
    };
    if (kind == "bp")
        return ready(std::make_shared<BpDecoder<float>>(checks, probabilities, bp.max_iterations, true, bp.min_sum_offset,
                                                        bp.min_sum_normalization, bp.min_sum_clamp, 0.0F, 1.0F, 0.0F, nullptr, nullptr,
                                                        bp.schedule, bp.check_update, bp.layered,
                                                        bp.layers ? &*bp.layers : nullptr));
    LlrHistoryMode history;
    s.read("llr_history", history, kHistory);
    const auto repaired = [&]<class Order0, class Search>(std::shared_ptr<Order0>, std::shared_ptr<Search>, auto repair) {
        s.read("repair_pool_budget_bytes", repair.repair_pool_budget_bytes);
        typename Search::Options search{repair};
        s.read("order", search.order);
        if (search.order == 0) return ready(std::make_shared<Order0>(checks, probabilities, bp, repair, nullptr, nullptr, history));
        s.read("method", search.method, {{"E", OrderMethod::Exhaustive}, {"CS", OrderMethod::CombinationSweep}});
        return ready(std::make_shared<Search>(checks, probabilities, bp, search, nullptr, nullptr, history));
    };
    if (kind == "bp_osd") {
        OsdOptions<float> osd;
        s.read("refinement", osd.osd_refine);
        return repaired(std::shared_ptr<BpOsdDecoder<float>>(), std::shared_ptr<BpOsdHigherOrderDecoder<float>>(), osd);
    }
    LsdOptions<float> lsd;
    s.read("refinement", lsd.lsd_refine);
    s.read("bits_per_step", lsd.bits_per_step);
    s.read("candidate_tie_shift", lsd.candidate_tie_shift);
    s.read("small_cluster_enum_max_bits", lsd.small_cluster_enum_max_bits);
    return repaired(std::shared_ptr<BpLsdDecoder<float>>(), std::shared_ptr<BpLsdHigherOrderDecoder<float>>(), lsd);
}

// Sector passing, with one path (the BP classes) or several (Vibe).
SectorOptions<float> sector_options(Options& s) {
    const Names<SerialEnsembleMessagePrecision> precision{{"float", SerialEnsembleMessagePrecision::Float},
        {"i16", SerialEnsembleMessagePrecision::Int16}, {"i8", SerialEnsembleMessagePrecision::Int8}};
    const Names<SectorAxis> axis{{"horizontal", SectorAxis::Horizontal}, {"vertical", SectorAxis::Vertical},
                                 {"flooding", SectorAxis::Flooding}};
    const Names<SectorPriorPolicy> policy{{"feedback", SectorPriorPolicy::Feedback}, {"fixed_marginals", SectorPriorPolicy::FixedMarginals},
                                          {"hard_reweight", SectorPriorPolicy::HardReweight}};
    const Names<SectorInterfaceRule> rule{{"exact", SectorInterfaceRule::Exact}, {"minsum", SectorInterfaceRule::MinSum}};
    SectorOptions<float> o;
    s.read("passes", o.passes);
    s.read("message_precision", o.message_precision, precision);
    s.read("message_frac_bits", o.message_frac_bits);
    s.read("path_message_precisions", o.path_message_precisions, precision);
    s.read("path_message_frac_bits", o.path_message_frac_bits);
    s.read("path_min_sum_normalizations", o.path_min_sum_normalizations);
    s.read("prior_policy", o.prior_policy, policy);
    s.read("hard_reweight_weight", o.hard_reweight_weight);
    s.read("llr_history", o.llr_history, kHistory);
    s.read("path_refill", o.path_refill);
    s.read("iterations_per_sector", o.iterations_per_sector);
    s.read("iterations_per_pass", o.iterations_per_pass);
    s.read("local_check_interval", o.local_check_interval);
    s.read("stop_at_first_valid", o.stop_at_first_valid);
    s.read("min_feedback_visits", o.min_feedback_visits);
    s.read("ensemble_size", o.paths);
    s.read("proof", o.proof, {{"syndrome", SectorProof::Syndrome}, {"logical_sector", SectorProof::LogicalSector}});
    s.read("layered", o.layered);
    s.read("stop_at_first_valid_path", o.stop_at_first_valid_path);
    s.read("correction_limit", o.correction_limit);
    s.read("member_cutoff", o.arrival_cutoff, kCutoff);
    s.read("seed", o.seed);
    s.read("axis", o.axis, axis);
    s.read("path_axes", o.path_axes, axis);
    s.read("direction", o.direction, {{"sector_0_first", SectorDirection::XFirst}, {"sector_1_first", SectorDirection::ZFirst},
                                      {"alternate", SectorDirection::Alternate}, {"logical_support", SectorDirection::LogicalSupport}});
    s.read("interface_rule", o.interface_rule, rule);
    s.read("exact_math", o.exact_math, {{"double", SectorExactMath::Double}, {"lane", SectorExactMath::Lane}});
    s.read("warm", o.warm);
    s.read("llr_cap", o.llr_cap);
    s.read("min_sum_offset", o.min_sum_offset);
    s.read("min_sum_normalization", o.min_sum_normalization);
    s.read("min_sum_clamp", o.min_sum_clamp);
    s.read("repair", o.repair, {{"none", SectorRepair::None}, {"sector_lsd", SectorRepair::SectorLsd}, {"sector_osd", SectorRepair::SectorOsd}});
    s.read("intervisit_repair", o.intervisit_repair, {{"off", SectorIntervisitRepair::Off}, {"every_visit", SectorIntervisitRepair::EveryVisit}});
    s.read("fallback", o.fallback, {{"none", SectorFallback::None}, {"full_lsd", SectorFallback::FullLsd}, {"full_osd", SectorFallback::FullOsd}});
    s.read("bits_per_step", o.lsd.bits_per_step);
    s.read("candidate_tie_shift", o.lsd.candidate_tie_shift);
    s.read("repair_prior_residual", o.repair_prior_residual);
    s.read("refinement", o.lsd.lsd_refine);
    s.read("vote_lead", o.commit_votes);
    s.read("joint_repair", o.joint_repair);
    s.expect<std::string>("failure_aggregate", "both");
    s.expect("force_lane_width", 0);
    std::vector<SectorPriorPolicy> policies;
    std::vector<SectorInterfaceRule> rules;
    s.read("path_prior_policies", policies, policy);
    s.read("path_interface_rules", rules, rule);
    for (const size_t held : {policies.size(), rules.size()})
        if (held != 0 && held != size_t(o.paths)) fail("path_prior_policies and path_interface_rules need a value for each path");
    for (int path = 0; path < o.paths && !(policies.empty() && rules.empty()); ++path) {
        SectorPathExchange exchange{policies.empty() ? o.prior_policy : policies[size_t(path)],
                                    rules.empty() ? o.interface_rule : rules[size_t(path)], o.warm, 0.75};
        if (exchange.policy == SectorPriorPolicy::HardReweight) exchange.hard_reweight_weight = o.hard_reweight_weight;
        o.path_exchanges.push_back(exchange);
    }
    return o;
}

Decoder sector_decoder(Options& file, std::vector<Options>& parts, const Problem& problem, int threads) {
    const size_t width = size_t(problem.detectors), flips = size_t(problem.observables);
    std::vector<int> sides;   // with two parts, the one that predicts each observable
    if (parts.size() == 2) file.read("observable_parts", sides);
    if (parts.size() == 2 && (sides.size() != flips || std::any_of(sides.begin(), sides.end(), [](int part) { return part != 0 && part != 1; })))
        fail("observable_parts needs 0 or 1 for each observable");
    SectorModelInput in;
    in.detector_count = problem.detectors;
    in.observable_count = problem.observables;
    file.read("sectors", in.detector_sector);
    in.parent_det_ptr = problem.fault_detectors.begins;
    in.parent_det_ind = problem.fault_detectors.held;
    in.probabilities = problem.probabilities;
    SectorRewriteOptions rewrite;
    rewrite.max_bicliques = rewrite.max_row_xors = 0;
    rewrite.candidate_budget = 16384;
    rewrite.min_edge_saving = 1;
    const auto model = [&](int part) {   // the model with only the observables that this part predicts
        in.parent_obs_ptr.assign(1, 0);
        in.parent_obs_ind.clear();
        for (size_t j = 0; j < problem.fault_observables.size(); ++j) {
            for (const int o : problem.fault_observables[j]) if (sides.empty() || sides[size_t(o)] == part) in.parent_obs_ind.push_back(o);
            in.parent_obs_ptr.push_back(int(in.parent_obs_ind.size()));
        }
        return std::make_shared<const SectorModel>(in, SectorDecomposition::Compact, rewrite);
    };
#ifdef LDPC_HAS_CUDA
    if (parts[0].get<std::string>("backend") == "cuda") {
        Options& s = parts[0];
        auto options = sector_options(s);
        gpu::SectorExecution execution;
        s.with("memory_budget", [&](const Json& value) {   // "auto", a whole number of bytes, or a fraction such as 0.5
            if (value.text() == "\"auto\"") return;
            if (value.text().find_first_of(".e") == std::string_view::npos) execution.memory_budget_bytes = value.as<size_t>();
            else execution.memory_budget_fraction = value.as<double>();
        });
        s.read("node_lane_mode", options.node_lane_mode, {{"off", SectorNodeLaneMode::Off}, {"force", SectorNodeLaneMode::Force}});
        s.read("device_id", execution.device_id);
        s.read("chunk_shots", execution.chunk_shots);
        s.read("use_cuda_graph", execution.use_cuda_graph);
        s.read("stream_chunks", execution.stream_chunks);
        s.read("cooperative_threads", execution.cooperative_threads);
        s.read("repair_workspace_budget_bytes", execution.repair_workspace_budget_bytes);
        s.read("collect_statistics", execution.collect_statistics);
        s.finish();
        const auto d = std::make_shared<gpu::SectorDecoderT<float>>(model(0), options, execution);
        const auto held = std::make_shared<Bytes>(flips);
        return {[=](const Bytes& row) -> const Bytes& { d->batch_decode_binary(row, 1, *held, true); return *held; },
                [=](const uint8_t* rows, size_t shots, uint8_t* out) {
                    d->batch_decode_binary({rows, shots * width}, shots, {out, shots * flips}, true);
                }};
    }
#endif
    const auto built = [&](int part) {
        Options& s = parts[size_t(part)];
        auto options = sector_options(s);
        s.expect<std::string>("node_lane_mode", "off");
        auto cap = runtime::CpuSimdBackend::Avx512;
        if (!runtime::parse_backend_request(s.get<std::string>("backend").c_str(), options.backend_forced, cap)) fail("unknown backend");
        options.backend_cap = options.backend_forced ? cap : runtime::CpuSimdBackend::Avx512;
        s.finish();
        return std::make_shared<SectorDecoder<float>>(model(part), options);
    };
    const auto routes = std::make_shared<Bytes>();
    const auto ready = [&](auto d, auto batch) -> Decoder {
        return {[=](const Bytes& row) -> const Bytes& { return d->decode_logical(row, threads); },
                [=](const uint8_t* rows, size_t shots, uint8_t* out) {
                    routes->resize(shots);
                    const auto syndromes = detail::make_syndrome_rows(rows, width, shots, width);
                    detail::FlatBatchAccess::with_binary_rows(*d, syndromes, true, [&] {
                        batch(*d, syndromes, detail::make_mutable_rows(out, flips, shots, flips), routes->data());
                    });
                }};
    };
    if (parts.size() == 1)
        return ready(built(0), [threads](auto& d, auto rows, auto out, uint8_t* route) { d.batch_decode(rows, out, route, threads, true); });
    return ready(std::make_shared<SectorHalves<float>>(built(0), built(1)),
                 [threads](auto& d, auto rows, auto out, uint8_t* route) { d.batch_decode_logical(rows, out, route, threads); });
}

Decoder decoder_of(Options& file, const Problem& problem, int threads) {
    const auto kind = file.get<std::string>("decoder");
    std::vector<Options> parts;
    file.with("options", [&](const Json& all) { all.items([&](const Json& options) { parts.emplace_back(options); }); });
    if (parts.empty()) fail("options is empty");
    const bool cuda = parts[0].get<std::string>("backend") == "cuda";
#ifndef LDPC_HAS_CUDA
    if (cuda) fail("this program was built without CUDA");
#endif
    if (parts.size() > (kind == "sector_passing" && !cuda ? 2 : 1)) fail("options has too many parts");
    if (kind == "sector_passing") return sector_decoder(file, parts, problem, threads);
    if (kind == "bp" || kind == "bp_osd" || kind == "bp_lsd") return matrix_decoder(parts[0], kind, problem, threads);
    fail("this program does not know the decoder " + kind);
}

// ---- shots -----------------------------------------------------------------------------------------------------------
// The program knows two of Stim's formats. In b8 each shot is packed into whole bytes. In 01 each shot is a line of digits.

using File = std::shared_ptr<std::FILE>;

// Opens a file, or returns standard input or output if the path is empty.
File opened(const std::string& path, const char* mode, std::FILE* standard) {
#ifdef _WIN32
    if (path.empty()) _setmode(_fileno(standard), _O_BINARY);
#endif
    if (path.empty()) return {standard, [](std::FILE*) {}};
    std::FILE* const file = std::fopen(path.c_str(), mode);
    if (!file) fail(path + ": " + std::strerror(errno));
    return {file, [](std::FILE* f) { std::fclose(f); }};
}

// Whether a file is in the format b8. If no format is given, the file extension decides. Any other file or a pipe is 01.
bool is_b8(const std::string& path, const std::string& asked) {
    const std::string ending = std::filesystem::path(path).extension().string();
    const std::string name = !asked.empty() ? asked : ending.empty() ? "01" : ending.substr(1);
    if ((!asked.empty() && name != "b8" && name != "01") || name == "r8" || name == "hits" || name == "dets" || name == "ptb64")
        fail("ldpc-decode reads and writes the formats 01 and b8, not " + name);
    return name == "b8";
}

class Reader {
public:
    Reader(const std::string& path, const std::string& format, size_t width)
        : path_(path), name_(path.empty() ? "standard input" : path), b8_(is_b8(path, format)), width_(width),
          size_(b8_ ? (width + 7) / 8 : width + 1), file_(opened(path, "rb", stdin)) {}
    const std::string& name() const { return name_; }

    // Reads up to `most` shots into `rows`, with one byte per bit. Returns their number, which is smaller only at the end.
    size_t read(size_t most, Bytes& rows) {
        if (held_ < most && b8_) raw_.reset(new uint8_t[(held_ = most) * size_]);
        const size_t shots = b8_ ? read_b8(most, rows) : read_01(most, rows);
        if (std::ferror(file_.get())) fail(name_ + ": " + std::strerror(errno));
        return shots;
    }
    // Checks a file to its end, so that nothing is decoded if it is broken. A pipe is not checked.
    void check(Bytes& rows) {
        if (!std::filesystem::is_regular_file(path_)) return;
        if (b8_) return whole(std::filesystem::file_size(path_) % size_ == 0);
        while (read(1024, rows)) {}
        std::rewind(file_.get());
    }

private:
    size_t read_b8(size_t most, Bytes& rows) {
        const size_t got = std::fread(raw_.get(), 1, most * size_, file_.get()), shots = got / size_;
        whole(got % size_ == 0);
        rows.resize(shots * width_);
        for (size_t s = 0; s < shots; ++s) detail::expand_packed_row(raw_.get() + s * size_, rows.data() + s * width_, width_);
        return shots;
    }
    size_t read_01(size_t most, Bytes& rows) {
        rows.clear();
        line_.resize(size_);
        for (size_t s = 0; s < most; ++s) {
            const size_t got = std::fread(line_.data(), 1, size_, file_.get());
            if (got == 0) return s;
            const int last = line_[width_] == '\r' ? std::getc(file_.get()) : line_[width_];
            unsigned other = got == size_ && last == '\n' ? 0U : 2U;
            rows.resize((s + 1) * width_);
            for (size_t b = 0; b < width_; ++b) other |= rows[s * width_ + b] = static_cast<uint8_t>(line_[b] - '0');
            whole(other < 2);
        }
        return most;
    }
    void whole(bool good) const {
        if (good) return;
        fail(name_ + (b8_ ? " ends within a shot: a shot has " + std::to_string(size_) + " bytes (" + std::to_string(width_) + " bits)"
                          : " has a line that is not " + std::to_string(width_) + " digits 0 or 1 and a line end"));
    }

    std::string path_, name_;
    bool b8_;
    size_t width_, size_, held_ = 0;   // bits per shot, bytes per shot, and the number of shots that fit in raw_
    File file_;
    std::unique_ptr<uint8_t[]> raw_;
    Bytes line_;
};

class Writer {
public:
    Writer(const std::string& path, const std::string& format, size_t width)
        : path_(path), b8_(is_b8(path, format)), width_(width), size_(b8_ ? (width + 7) / 8 : width + 1) {}

    // Writes the rows and flushes them, so that the reader of a pipe gets them immediately.
    void write(const Bytes& rows) {
        const size_t shots = rows.size() / width_;
        std::string text(shots * size_, '\n');
        for (size_t s = 0; s < shots; ++s) {
            const uint8_t* const row = rows.data() + s * width_;
            char* const at = text.data() + s * size_;
            if (b8_) detail::pack_binary_row(row, reinterpret_cast<uint8_t*>(at), width_);
            else for (size_t b = 0; b < width_; ++b) at[b] = static_cast<char>('0' + row[b]);
        }
        write(text);
    }
    // Opens the file for the first result, so that an error before it leaves the file as it was.
    void write(const std::string& text) {
        if (!file_) file_ = opened(path_, "wb", stdout);
        std::fwrite(text.data(), 1, text.size(), file_.get());
        if (std::fflush(file_.get()) != 0 || std::ferror(file_.get()))
            fail((path_.empty() ? "standard output" : path_) + ": " + std::strerror(errno));
    }

private:
    std::string path_;
    bool b8_;
    size_t width_, size_;
    File file_;
};

// ---- the program -----------------------------------------------------------------------------------------------------
constexpr const char* kHelp = R"(usage: ldpc-decode DECODER.json [options]

Predict the logical flips of recorded shots, or of shots as they arrive. 'ldpc export' writes DECODER.json.

  --in FILE               detection events (defaults to standard input)
  --in_format FORMAT      01 or b8 (defaults to the file extension, or 01)
  --in_includes_appended_observables
                          every shot ends with its true flips: also print the number of mistakes to standard error
  --out FILE              output file (defaults to standard output)
  --out_format FORMAT     01 or b8 (defaults to the file extension, or 01)
  --obs_in FILE           true flips: print MISTAKES / SHOTS instead of the predictions
  --obs_in_format FORMAT  01 or b8 (defaults to the file extension, or 01)
  --num_threads N         CPU threads (the decoder chooses by default)
  --one_by_one            decode each shot when it arrives and write its prediction at once. The last line on standard
                          error has the mean time per shot and the median of the last 1,048,576 shots
  --warm_up SHOTS         decode this many random shots first (defaults to 1000 with --one_by_one, or 0)
  --repeats R             decode all shots R times and print the times as JSON (needs --out). The program then reads
                          the shots before it decodes them, also with --one_by_one, and repeats the warm-up until
                          half a second has passed
)";

// The value of each option by its name, and the decoder's file under the empty name.
std::map<std::string, std::string> arguments(int argc, char** argv) {
    const std::set<std::string> switches{"--one_by_one", "--in_includes_appended_observables", "--help"},
        options{"--in", "--in_format", "--out", "--out_format", "--obs_in", "--obs_in_format", "--num_threads", "--warm_up", "--repeats"};
    std::map<std::string, std::string> given;
    for (int k = 1; k < argc; ++k) {
        const std::string word = argv[k];
        const size_t equals = word.find('=');
        const std::string name = word.rfind("--", 0) == 0 ? word.substr(0, equals) : "";
        std::string value = word;
        if (options.count(name)) {
            if (equals == std::string::npos && ++k == argc) fail(name + " needs a value");
            value = equals == std::string::npos ? argv[k] : word.substr(equals + 1);
        } else if (!name.empty() && !switches.count(word)) {
            fail("unknown option " + word + " (ldpc-decode --help lists the options)");
        }
        if (!given.emplace(name, value).second) fail(name.empty() ? "'" + word + "' is a second decoder file" : name + " is given twice");
    }
    return given;
}

struct Loaded {
    Problem problem;
    Decoder decoder;
};

Loaded loaded(const std::string& path, int threads) {
    std::string text;
    const File held = opened(path, "rb", stdin);
    char part[1 << 16];
    for (size_t got; (got = std::fread(part, 1, sizeof part, held.get())) != 0;) text.append(part, got);
    if (std::ferror(held.get())) fail(path + ": " + std::strerror(errno));
    try {
        Options file{Json(text)};
        for (const char* const unused : {"version", "configuration"}) file.with(unused, [](const Json&) {});
        Problem problem(file);
        Decoder decoder = decoder_of(file, problem, threads);
        file.finish();
        return {std::move(problem), std::move(decoder)};
    } catch (const std::exception& error) {
        fail(path + ": " + error.what());
    }
}

// Decodes the shots in `rows`, in one call or one by one, and measures the time of each call.
class Clock {
public:
    Bytes rows, flips;           // one byte per bit
    std::vector<double> calls;   // the seconds of each call, or of the last kKept calls

    Clock(const Loaded& from, bool one)
        : decoder_(from.decoder), one_(one), shot_(size_t(from.problem.detectors)), observables_(size_t(from.problem.observables)) {}
    // Returns the seconds that the decoder took.
    double decode(size_t shots) {
        flips.resize(shots * observables_);
        if (!one_) return timed([&] { decoder_.batch(rows.data(), shots, flips.data()); });
        double seconds = 0;
        for (size_t s = 0; s < shots; ++s) {
            std::copy_n(rows.data() + s * shot_.size(), shot_.size(), shot_.data());
            const Bytes* row = nullptr;
            seconds += timed([&] { row = &decoder_.one(shot_); });
            std::copy_n(row->data(), observables_, flips.data() + s * observables_);
        }
        return seconds;
    }
    // Drops the times of the warm-up.
    void forget() {
        calls.clear();
        count_ = 0;
    }

private:
    template <class Call> double timed(Call&& call) {
        const auto begin = std::chrono::steady_clock::now();
        call();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        if (calls.size() < kKept) calls.push_back(seconds);
        else calls[count_ % kKept] = seconds;
        ++count_;
        return seconds;
    }
    static constexpr size_t kKept = size_t{1} << 20;
    const Decoder& decoder_;
    bool one_;
    Bytes shot_;
    size_t observables_, count_ = 0;
};

int decode_shots(const std::map<std::string, std::string>& args) {
    const auto text = [&](const std::string& name) { return args.count(name) ? args.at(name) : std::string(); };
    const auto number = [&](const std::string& name, int least, int otherwise) {
        if (!args.count(name)) return otherwise;
        const std::string word = text(name);
        int value = 0;
        const auto [stop, error] = std::from_chars(word.data(), word.data() + word.size(), value);
        if (error != std::errc{} || stop != word.data() + word.size() || value < least)
            fail(name + " takes a whole number from " + std::to_string(least) + " on, not '" + word + "'");
        return value;
    };
    const bool one = args.count("--one_by_one") != 0, appended = args.count("--in_includes_appended_observables") != 0;
    const int threads = number("--num_threads", 0, 0), repeats = number("--repeats", 1, 0);
    const size_t warm_up = size_t(number("--warm_up", 0, one ? 1000 : 0));
    if (repeats && text("--out").empty()) fail("--repeats needs --out, because the times go to standard output");
    if (appended && args.count("--obs_in")) fail("--obs_in and --in_includes_appended_observables both give the true flips, so omit one");
    if (text("").empty()) fail("no decoder file: 'ldpc export' writes one");

    const Loaded from = loaded(text(""), threads);
    const size_t width = size_t(from.problem.detectors), observables = size_t(from.problem.observables);
    const size_t bits = width + (appended ? observables : 0);   // the bits of each shot of --in
    const size_t part = std::max<size_t>(1, (size_t{1} << 28) / bits);   // shots per batch, at most 256 MB
    Reader in(text("--in"), text("--in_format"), bits);
    std::optional<Reader> truth;
    if (args.count("--obs_in")) truth.emplace(text("--obs_in"), text("--obs_in_format"), observables);
    Writer out(text("--out"), text("--out_format"), observables);
    Clock clock(from, one);
    in.check(clock.rows);
    if (truth) truth->check(clock.rows);
    for (const char* const name : {"", "--in", "--obs_in"})
        if (std::error_code none; std::filesystem::equivalent(text(name), text("--out"), none))
            fail(text("--out") + " is one of the files to read: --out must name another");
    const auto folder = std::filesystem::path(text("--out")).parent_path();   // the file is opened for the first result
    if (!folder.empty() && !std::filesystem::exists(folder)) fail(text("--out") + ": " + std::strerror(ENOENT));

    std::mt19937_64 random(1);
    double warm = 0;   // the seconds of the warm-up, at least half a second with --repeats
    for (size_t left = warm_up; left != 0 || (repeats && warm_up && warm < 0.5);) {
        const size_t shots = std::min(left != 0 ? left : warm_up, part);
        from.problem.draw(shots, random, clock.rows);
        warm += clock.decode(shots);
        left -= std::min(left, shots);
    }
    clock.forget();
    if (one) std::fprintf(stderr, "ready\n");

    std::vector<double> seconds(size_t(std::max(repeats, 1)));
    Bytes actual;
    size_t done = 0, mistakes = 0;
    for (size_t shots; (shots = in.read(one && !repeats ? 1 : part, clock.rows)) != 0; done += shots) {
        if (truth && truth->read(shots, actual) != shots) fail(text("--obs_in") + " holds fewer shots than " + in.name());
        if (appended) {   // move the true flips from the end of each shot to `actual`
            actual.resize(shots * observables);
            for (size_t s = 0; s < shots; ++s) {
                const uint8_t* const shot = &clock.rows[s * bits];
                std::copy_n(shot + width, observables, &actual[s * observables]);
                std::memmove(&clock.rows[s * width], shot, width);
            }
        }
        for (double& each : seconds) each += clock.decode(shots);
        if (!truth) out.write(clock.flips);
        for (size_t s = 0; s < shots && (truth || appended); ++s)
            mistakes += std::memcmp(&clock.flips[s * observables], &actual[s * observables], observables) != 0;
    }
    if (!done) fail(in.name() + " holds no shots");
    if (truth && truth->read(1, actual)) fail(text("--obs_in") + " holds more shots than " + in.name());
    if (truth) out.write(std::to_string(mistakes) + " / " + std::to_string(done) + "\n");

    auto& calls = clock.calls;
    std::sort(calls.begin(), calls.end());
    const double median = calls[calls.size() / 2] * 1e6, total = std::accumulate(seconds.begin(), seconds.end(), 0.0),
                 decoded = double(done) * double(seconds.size());
    const std::string shots = std::to_string(done) + " shots, " + (appended ? std::to_string(mistakes) + " mistakes, " : "");
    if (repeats) {
        std::printf("{\"seconds\": [");
        for (size_t k = 0; k < seconds.size(); ++k) std::printf("%s%.9g", k ? ", " : "", seconds[k]);
        std::printf("], \"median_us\": %.6g, \"p99_us\": %.6g}\n", median, calls[calls.size() * 99 / 100] * 1e6);
    }
    if (one) std::fprintf(stderr, "%smedian %.2f us and mean %.2f us per shot\n", shots.c_str(), median, total / decoded * 1e6);
    else std::fprintf(stderr, "%s%.0f shots per second\n", shots.c_str(), decoded / total);
    return 0;
}

int main(int argc, char** argv) try {
    const auto args = arguments(argc, argv);
    if (args.count("--help") || argc == 1) {
        std::fputs(kHelp, args.count("--help") ? stdout : stderr);
        return args.count("--help") ? 0 : 2;
    }
    return decode_shots(args);
} catch (const std::exception& error) {
    std::fprintf(stderr, "ldpc-decode: error: %s\n", error.what());
    return 2;
}
