// The records a CUDA pipeline gives of its configuration and execution, and which options may change them.
#include "ldpc/decoders/pipelines/gpu/pipeline_decoder.hpp"
#include "../support/check.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <limits>
#include <random>
using namespace ldpc;
using ldpc_test::require;
static std::string field(const detail::ConfigurationRecord& r, const std::string& key) {
    for (const auto& [name, value] : r.fields) if (name == key) return value;
    throw std::runtime_error("missing record field: " + key);
}
// Column-weight-three code with targets H e of weight-six errors: every row is
// consistent, so every repair satisfies, and LSD grows several clusters a shot.
struct RepairRows {
    PCM h; std::vector<float> channel; std::vector<uint8_t> targets;
    explicit RepairRows(size_t shots) {
        constexpr int m = 60, n = 120;
        std::mt19937 rng(69);
        std::vector<std::vector<int>> rows(m);
        for (int b = 0; b < n; ++b) for (int k = 0; k < 3; ++k) rows[(b + k * 23 + int(rng() % 7)) % m].push_back(b);
        std::vector<int> ptr{0}, ind;
        for (auto& row : rows) { ind.insert(ind.end(), row.begin(), row.end()); ptr.push_back(int(ind.size())); }
        h = PCM(m, n, ptr, ind);
        for (int b = 0; b < n; ++b) channel.push_back(1.f + float(rng() % 16) / 4.f);
        targets.assign(shots * m, 0);
        for (size_t shot = 0; shot < shots; ++shot)
            for (int e = 0; e < 6; ++e) {
                const int b = int(rng() % n);
                for (int r = 0; r < m; ++r)
                    for (int k = ptr[r]; k < ptr[r + 1]; ++k) if (ind[k] == b) targets[shot * m + r] ^= 1;
            }
    }
    std::vector<std::vector<uint8_t>> nested() const {
        std::vector<std::vector<uint8_t>> out;
        for (size_t at = 0; at < targets.size(); at += h.check_count)
            out.emplace_back(targets.begin() + at, targets.begin() + at + h.check_count);
        return out;
    }
};
// A pipeline's LSD owner, behind BP or standalone, records a batch width of at
// least 512 threads; OSD and multi-bit LSD steps keep the configured width.
// The corrections are those of a direct owner's batch at 128 threads.
static int pipeline_repair_widths() {
    constexpr size_t shots = 64;
    const RepairRows rows(shots);
    GpuOptions narrow; narrow.cooperative_threads = 128;
    LsdDecoderGpu<float> direct(rows.h, {}, narrow);
    direct.set_channel_llrs(rows.channel);
    std::vector<std::vector<uint8_t>> expected;
    direct.batch_decode(rows.nested(), expected);
    int cases = 0;
    for (int threads : {128, 256}) for (bool standalone : {false, true}) {
        gpu::PipelineOptions<float> o;
        o.member_cutoff = GpuMemberCutoff::CompleteRound;
        o.repair = gpu::Repair::Lsd; o.standalone = standalone; o.bp.max_iterations = 0;
        o.gpu.cooperative_threads = threads;
        gpu::Pipeline<float> owner(rows.h, rows.channel, o);
        require(field(owner.execution_record(shots), "repair_threads") == "512", "pipeline LSD kept the BP width");
        std::vector<uint8_t> out(shots * rows.h.bit_count);
        owner.batch_decode_flat(rows.targets, shots, out, false, false);
        for (size_t shot = 0; shot < shots; ++shot)
            require(std::equal(expected[shot].begin(), expected[shot].end(), out.begin() + shot * rows.h.bit_count) &&
                    owner.satisfied()[shot], "pipeline LSD width changed a correction");
        ++cases;
    }
    for (bool osd : {false, true}) {
        gpu::PipelineOptions<float> o;
        o.member_cutoff = GpuMemberCutoff::CompleteRound;
        o.repair = osd ? gpu::Repair::Osd : gpu::Repair::Lsd; o.lsd.bits_per_step = 2;
        o.gpu.cooperative_threads = 128;
        gpu::Pipeline<float> owner(rows.h, rows.channel, o);
        require(field(owner.execution_record(shots), "repair_threads") == "128",
                "OSD or multi-bit LSD left the configured width");
        ++cases;
    }
    return cases;
}
// A pipeline LSD launch of at most four rows per SM runs at the one-shot
// width, a larger one at the batch width; both publish one-shot bytes.
static int pipeline_wide_launches() {
    int sms = 0;
    require(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess, "SM count");
    const size_t wide = 4 * size_t(sms);
    const RepairRows rows(wide + 1);
    const size_t m = rows.h.check_count, n = rows.h.bit_count;
    LsdDecoderGpu<float> direct(rows.h);
    direct.set_channel_llrs(rows.channel);
    std::vector<uint8_t> expected, satisfied;
    for (const auto& target : rows.nested()) {
        const auto& one = direct.decode(target);
        expected.insert(expected.end(), one.begin(), one.end());
        satisfied.push_back(direct.last_satisfied());
    }
    gpu::PipelineOptions<float> o;
    o.member_cutoff = GpuMemberCutoff::CompleteRound;
    o.repair = gpu::Repair::Lsd; o.bp.max_iterations = 0;
    o.gpu.chunk_shots = wide + 1; o.repair_batch_shots = 0;
    gpu::Pipeline<float> owner(rows.h, rows.channel, o);
    const auto record = owner.execution_record(wide + 1);
    const bool wider = std::stoi(field(record, "repair_one_shot_threads")) > std::stoi(field(record, "repair_threads"));
    require(field(record, "repair_wide_launch_shots") == std::to_string(wider ? wide : 0),
            "pipeline LSD wide launch bound is not four rows per SM where a wider shape exists");
    int cases = 0;
    for (size_t shots : {size_t(2), size_t(7), wide + 1}) {
        std::vector<uint8_t> out(shots * n);
        owner.batch_decode_flat(std::span<const uint8_t>(rows.targets).first(shots * m), shots, out, false, false);
        require(std::equal(out.begin(), out.end(), expected.begin()) &&
                std::equal(satisfied.begin(), satisfied.begin() + shots, owner.satisfied().begin()),
                "a wide or batch-width launch changed one-shot bytes");
        ++cases;
    }
    o.repair = gpu::Repair::Osd;
    gpu::Pipeline<float> osd(rows.h, rows.channel, o);
    require(field(osd.execution_record(wide + 1), "repair_wide_launch_shots") == "0", "OSD took a wide launch bound");
    return cases + 1;
}
int main() {
    try {
        detail::ConfigurationRecord zero, negative, large;
        zero.number("v", 0.f); negative.number("v", -0.f);
        require(zero.fingerprint() != negative.fingerprint(), "signed zero lost");
        require(field(zero, "v") == "f32:0000000000000000", "unstable bit spelling");
        large.number("v", std::numeric_limits<uint64_t>::max());
        require(field(large, "v") == "18446744073709551615", "unsigned value truncated");
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
        const int widths = pipeline_repair_widths() + pipeline_wide_launches();
        PCM h(2, 3, {0, 2, 4}, {0, 1, 1, 2});
        std::vector<float> channel{1,2,3};
        std::vector<uint8_t> targets{1,0, 0,1, 1,1, 0,0, 1,1}, expected(15);
        int cases = 0;
        for (int bits : {0, 8, 16}) for (bool ensemble : {false, true}) {
            gpu::PipelineOptions<float> o;
            o.member_cutoff = GpuMemberCutoff::CompleteRound;
            o.bp.max_iterations = 3;
            o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
            o.gpu.message_bits = bits; o.gpu.fractional_bits = bits == 8 ? 2 : 6;
            o.gpu.chunk_shots = 5;
            o.repair = gpu::Repair::Lsd;
            if (ensemble) o.members = {{SerialEnsembleAxis::HorizontalChecks,{0,1}},
                                      {SerialEnsembleAxis::HorizontalChecks,{1,0}}};
            gpu::Pipeline<float> baseline(h,channel,o);
            require(field(baseline.inference_record(), "failure_members") ==
                (ensemble ? "configured:0,1" : "none:direct-bp"), "incorrect failure member scope");
            baseline.batch_decode_flat(targets,5,expected);
            const auto identity = baseline.inference_record().fingerprint();
            const auto execution = baseline.execution_record(5).fingerprint();
            for (int variant = 0; variant < 8; ++variant) {
                auto x = o;
                x.gpu.chunk_shots = variant & 1 ? 1 : 3;
                x.gpu.use_cuda_graph = variant & 2;
                x.gpu.stream_chunks = variant & 4;
                x.gpu.cooperative_threads = 256;
                gpu::Pipeline<float> candidate(h,channel,x);
                require(candidate.inference_record().fingerprint() == identity, "execution changed recipe");
                require(candidate.execution_record(5).fingerprint() != execution, "execution identity stale");
                std::vector<uint8_t> actual(expected.size());
                for (int replay = 0; replay < 3; ++replay) {
                    candidate.decode_batch(targets,5,actual);
                    require(actual == expected, "execution changed correction");
                    require(candidate.posteriors() == baseline.posteriors(), "execution changed posterior");
                    require(candidate.iterations() == baseline.iterations(), "execution changed cutoff");
                    require(candidate.selected_members() == baseline.selected_members(), "execution changed winner");
                    require(candidate.converged() == baseline.converged(), "execution changed convergence");
                    require(candidate.satisfied() == baseline.satisfied(), "execution changed satisfaction");
                    require(candidate.inference_record().fingerprint() == identity, "replay changed recipe");
                    std::vector<uint8_t> one(3);
                    candidate.decode(std::span<const uint8_t>(targets.data(),2), one);
                    require(std::equal(one.begin(),one.end(),expected.begin()), "single/batch payload changed");
                    require(candidate.iterations().size() == 1, "single call retained batch metadata shape");
                    require(candidate.inference_record().fingerprint() == identity, "single call changed recipe");
                    ++cases;
                }
            }
            for (int variant = 0; variant < 3; ++variant) {
                auto x = o;
                if (variant == 0) x.bp.min_sum_clamp = 3;
                if (variant == 0 && ensemble && bits == 8) continue;  // int8 cohorts refuse a clamp
                if (variant == 1 && ensemble && bits != 8) continue;  // refused outside int8
                if (variant == 1) x.gpu.sticky_posterior = false;
                if (variant == 2) x.score_arithmetic = SerialEnsembleScoreArithmetic::Double;
                gpu::Pipeline<float> changed(h,channel,x);
                require(changed.inference_record().fingerprint() != identity, "numerical field omitted");
                ++cases;
            }
            if (ensemble) {
                // Only a hand-off other than first_two above two members
                // enters the record (the default 'both' does, as 'best_of_four'): at
                // M = 2 every value is the first-two row.
                auto x = o;
                x.failure_aggregate = SerialEnsembleFailureAggregate::Combined;
                require(gpu::Pipeline<float>(h,channel,x).inference_record().fingerprint() == identity,
                        "a two-member hand-off is first_two whatever the value");
                auto three = o;
                three.members.push_back({SerialEnsembleAxis::HorizontalChecks,{0,1}});
                x.members = three.members;
                gpu::Pipeline<float> defaulted(h,channel,three);
                three.failure_aggregate = SerialEnsembleFailureAggregate::FirstTwo;
                gpu::Pipeline<float> plain(h,channel,three), changed(h,channel,x);
                const auto& fields = plain.inference_record().fields;
                require(std::none_of(fields.begin(), fields.end(),
                            [](const auto& f) { return f.first == "failure_aggregate"; }) &&
                        changed.inference_record().fingerprint() != plain.inference_record().fingerprint() &&
                        field(changed.inference_record(), "failure_aggregate") == "combined_secs" &&
                        field(changed.inference_record(), "failure_members") == "configured:secs" &&
                        field(defaulted.inference_record(), "failure_aggregate") == "best_of_four" &&
                        field(defaulted.inference_record(), "failure_members") == "configured:0,1|secs|0,1-final|all-final",
                        "failure_aggregate is recorded only when it is not first_two");
                ++cases;
            }
        }
        for (int bits : {0,8,16}) {
            gpu::PipelineOptions<float> single;
            single.member_cutoff = GpuMemberCutoff::CompleteRound;
            single.bp.max_iterations=3;
            single.bp.schedule=BpSchedule::SerialHorizontalCheckwise;
            single.gpu.message_bits=bits; single.gpu.fractional_bits=bits==8?2:6;
            single.members={{SerialEnsembleAxis::HorizontalChecks,{0,1}}};
            gpu::Pipeline<float> owner(h,channel,single);
            require(field(owner.inference_record(), "failure_members") == "none:direct-bp",
                "incorrect singleton failure member scope");
        }
        gpu::PipelineOptions<float> o;
        o.member_cutoff = GpuMemberCutoff::CompleteRound;
        o.standalone = true; o.repair = gpu::Repair::Lsd;
        gpu::Pipeline<float> repair(h,channel,o);
        require(field(repair.inference_record(), "failure_members") == "none:channel-prior",
                "standalone repair claims ensemble failure aggregation");
        auto prior = repair.inference_record().fingerprint();
        std::vector<uint8_t> output(3);
        channel[0] = 4; repair.set_standalone_channel(channel);
        require(repair.inference_record().fingerprint() != prior, "runtime prior identity stale");
        bool shape_refused = false;
        try { repair.decode(targets, output); }
        catch (const std::invalid_argument&) { shape_refused = true; }
        require(shape_refused, "single decode accepted multiple syndromes");
        gpu::PipelineOptions<float> impossible_options;
        impossible_options.member_cutoff = GpuMemberCutoff::CompleteRound;
        impossible_options.bp.max_iterations = 0;
        impossible_options.repair = gpu::Repair::Lsd;
        gpu::Pipeline<float> impossible(PCM(1,1,{0,0},{}), {1.f}, impossible_options);
        std::vector<uint8_t> target{1}, correction(1);
        impossible.decode(target, correction);
        require(impossible.satisfied() == std::vector<uint8_t>{0}, "single failure flag missing");
        bool batch_refused = false;
        try { impossible.decode_batch(target,1,correction); }
        catch (const std::runtime_error&) { batch_refused = true; }
        require(batch_refused, "batch silently returned unsatisfied repair");
        std::cout << cases << " inference/execution record and payload cases; " << widths
                  << " pipeline repair width cases; channel lease passed\n";
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
