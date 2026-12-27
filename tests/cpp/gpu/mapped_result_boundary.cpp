// Packed-result destination boundaries and freshness across graph reuse.
#include "ldpc/decoders/pipelines/gpu/pipeline_decoder.hpp"
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"
#include "ldpc/decoders/core/detail/packed_byte_codec.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

#include "runs.hpp"

template <class T> int boundaries(bool bounded) {
    using namespace ldpc;
    int checks = 0;
    // At one shot without posteriors these physical layouts occupy
    // 4095/4096/4097 bytes, straddling the mapped-result admission limit.
    for (int n : {0, 4080, 4081, 4082})
        for (bool graphs : {false, true})
            for (bool posterior : {false, true})
                for (bool streaming : {false, true}) {
                if (bounded && (posterior || !streaming)) continue;
                PCM pcm(1, n, {0, 0}, {});
                PCM logical(33, n, std::vector<int>(34, 0), {});
                gpu::PipelineOptions<T> options;
                options.member_cutoff = GpuMemberCutoff::CompleteRound;
                options.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
                options.bp.max_iterations = 0;
                options.gpu.chunk_shots = bounded ? 2 : 32;
                options.gpu.use_cuda_graph = graphs;
                options.gpu.stream_chunks = streaming;
                options.collect_posteriors = posterior;
                std::vector<T> priors(static_cast<std::size_t>(n), T(1));
                // A neutral prior decides bit one under the serial sign rule and
                // still admits the zero-syndrome shortcut, so a satisfied call
                // publishes zeros where an unsatisfied one publishes the pattern.
                for (int b = 0; b < n; ++b)
                    if (b % 3 == 0) priors[static_cast<std::size_t>(b)] = T(0);
                gpu::Pipeline<T> decoder(pcm, priors, options, &logical);
                const std::vector<int> counts = bounded ? std::vector<int>{3, 3, 1, 0, 1}
                                                       : std::vector<int>{1, 32, 33, 1, 0, 1};
                std::size_t captures = 0, launches = 0;
                for (std::size_t pass = 0; pass < counts.size(); ++pass) {
                    const int shots = counts[pass];
                    for (bool only_logical : {false, true}) {
                        // Change the warmed B3 target without changing its
                        // graph keys: stale mapped bytes/status must fail.
                        const bool failed = shots == 1 || (bounded && pass == 1);
                        const auto count = static_cast<std::size_t>(shots);
                        const auto width = static_cast<std::size_t>(only_logical ? 33 : n);
                        std::vector<uint8_t> input(count, uint8_t(failed));
                        std::vector<uint8_t> output(count * width, 77);
                        decoder.batch_decode_flat(input, count, output, only_logical, false);
                        for (std::size_t i = 0; i < output.size(); ++i) {
                            const auto expected = uint8_t(!only_logical && failed &&
                                (i % static_cast<std::size_t>(n)) % 3 == 0);
                            if (output[i] != expected)
                                throw std::runtime_error("stale or incorrect packed output");
                        }
                        if (decoder.satisfied() != decoder.converged() ||
                            std::count(decoder.satisfied().begin(), decoder.satisfied().end(), uint8_t(1)) !=
                                (failed ? 0 : shots))
                            throw std::runtime_error("stale packed satisfaction");
                        ++checks;
                    }
                    // Only one-shot calls replay graphs: each three-shot call runs its
                    // two-shot chunk eagerly and replays its warmed one-shot tail.
                    if (bounded && graphs && pass == 1 &&
                        (decoder.graph_captures() != captures || decoder.graph_launches() != launches + 2))
                        throw std::runtime_error("mapped streamed graph did not replay both warmed output modes");
                    captures = decoder.graph_captures(); launches = decoder.graph_launches();
                }
            }
    return checks;
}

template <class T> int packed_boundaries(bool bounded) {
    using namespace ldpc;
    int checks = 0;
    for (int m : {0, 1, 9, 17}) for (int k : {0, 1, 9})
      for (bool graphs : {false, true}) for (bool streaming : {false, true}) {
        if (bounded && (m != 17 || k != 9 || !streaming)) continue;
        const int n = std::max(m, 1);
        std::vector<int> ptr{0}, ind, lp{0}, li;
        for (int r = 0; r < m; ++r) { ind.push_back(r); ptr.push_back(ind.size()); }
        for (int r = 0; r < k; ++r) { li.push_back(r % n); lp.push_back(li.size()); }
        PCM pcm(m, n, ptr, ind), logical(k, n, lp, li);
        gpu::PipelineOptions<T> options;
        options.member_cutoff = GpuMemberCutoff::CompleteRound;
        options.bp.max_iterations = 2;
        options.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
        options.gpu.chunk_shots = 3; options.gpu.use_cuda_graph = graphs;
        options.gpu.stream_chunks = streaming;
        gpu::Pipeline<T> decoder(pcm, std::vector<T>(n, T(1)), options, &logical);
        // Rows two bytes apart, whose tail holds bits beyond the last check: neither may reach the decoder.
        const size_t iw = (m + 7) / 8, stride = iw + 2;
        size_t pinned_ceiling = 0;
        for (bool observables : {true, false})
        for (size_t shots : {size_t(7), size_t(1), size_t(3), size_t(0), size_t(13), size_t(7)}) {
          const size_t width = observables ? k : n, ow = (width + 7) / 8;
          std::vector<uint8_t> input(shots && iw ? (shots - 1) * stride + iw : 0);
          for (size_t i = 0; i < input.size(); ++i) input[i] = uint8_t(0xd3 ^ (37 * i));
          std::vector<uint8_t> output(shots * ow, 0xda), unpacked(shots * m), expected(shots * width);
          for (size_t s = 0; s < shots; ++s) for (size_t bit = 0; bit < size_t(m); ++bit)
            unpacked[s * m + bit] = (input[s * stride + bit / 8] >> (bit % 8)) & 1U;
          decoder.batch_decode_flat(unpacked, shots, expected, observables);
          const auto rounds = decoder.iterations(), selected = decoder.selected_members();
          const auto converged = decoder.converged(), satisfied = decoder.satisfied();
          decoder.batch_decode_packed(input, stride, shots, output, observables);
          if (rounds != decoder.iterations() || selected != decoder.selected_members() ||
              converged != decoder.converged() || satisfied != decoder.satisfied())
            throw std::runtime_error("packed transport changed full-batch metadata");
          for (size_t s = 0; s < shots; ++s) for (size_t byte = 0; byte < ow; ++byte) {
            uint8_t value = 0;
            for (size_t bit = 0; bit < std::min(size_t(8), width - byte * 8); ++bit)
              value |= uint8_t(expected[s * width + byte * 8 + bit] << bit);
            if (output[s * ow + byte] != value) throw std::runtime_error("packed transport changed a row");
          }
          if (!pinned_ceiling) pinned_ceiling = decoder.pinned_workspace_bytes();
          if (decoder.pinned_workspace_bytes() != pinned_ceiling)
            throw std::runtime_error("packed staging grew with total shots after chunk warmup");
          ++checks;
        }
      }
    return checks;
}

// Sector host results whose one-shot layout (a record, the error word and n physical bits) is 4095/4096/4097 bytes,
// straddling the mapped admission limit, with graphs on and off, streamed and not: every call's rows and records equal
// a 64-shot reference batch (a DMA layout), and consecutive calls take different shots, so stale mapped bytes fail.
int sector_boundaries(bool bounded) {
    using namespace ldpc;
    int checks = 0;
    const int base = 4096 - int(sizeof(gpu::SectorResult)) - int(sizeof(int));
    for (int n : {base - 1, base, base + 1}) {
        SectorModelInput in;
        in.detector_count = 12;
        in.observable_count = 1;
        for (int d = 0; d < 12; ++d) in.detector_sector.push_back(uint8_t(d & 1));
        in.parent_det_ptr = {0};
        in.parent_obs_ptr = {0};
        std::mt19937 random(static_cast<unsigned>(n));
        for (int j = 0; j < n; ++j) {
            in.probabilities.push_back(0.01 + double(random() % 40) / 1000.0);
            const int a = int(random() % 12);
            in.parent_det_ind.push_back(a);
            in.parent_det_ind.push_back((a + 1 + int(random() % 11)) % 12);
            in.parent_det_ptr.push_back(int(in.parent_det_ind.size()));
            if (j % 7 == 0) in.parent_obs_ind.push_back(0);
            in.parent_obs_ptr.push_back(int(in.parent_obs_ind.size()));
        }
        const auto model = std::make_shared<const SectorModel>(in);
        SectorOptions<float> o;
        o.paths = 2; o.layered = true; o.stop_at_first_valid_path = false;
        o.node_lane_mode = SectorNodeLaneMode::Force;
        const auto checks_per = std::size_t(in.detector_count), bits = std::size_t(model->input_parent_count());
        std::vector<uint8_t> input(64 * checks_per), reference(64 * bits);
        for (auto &value : input) value = uint8_t(random() % 3 == 0);
        gpu::SectorExecution whole{0, 64, false};
        whole.cooperative_threads = 128;
        gpu::SectorDecoderT<float> full(model, o, whole);
        full.batch_decode_flat(input, 64, reference);
        const auto expected = full.results();
        for (bool graphs : {false, true})
            for (bool streaming : {false, true}) {
                if (bounded && (!graphs || !streaming)) continue;
                gpu::SectorExecution execution{0, 3, graphs};
                execution.cooperative_threads = 128;
                execution.stream_chunks = streaming;
                gpu::SectorDecoderT<float> decoder(model, o, execution);
                std::size_t first = 0;
                for (std::size_t shots : {std::size_t(1), std::size_t(3), std::size_t(1), std::size_t(0), std::size_t(1),
                                          std::size_t(7), std::size_t(1)}) {
                    std::vector<uint8_t> output(shots * bits, 77);
                    decoder.batch_decode_flat(std::span<const uint8_t>(input.data() + first * checks_per, shots * checks_per),
                                              shots, output);
                    for (std::size_t s = 0; s < shots; ++s) {
                        const auto &a = decoder.results()[s];
                        const auto &b = expected[first + s];
                        if (!std::equal(output.begin() + std::ptrdiff_t(s * bits), output.begin() + std::ptrdiff_t((s + 1) * bits),
                                        reference.begin() + std::ptrdiff_t((first + s) * bits)) ||
                            a.valid != b.valid || a.route != b.route || a.cost != b.cost || a.path != b.path ||
                            a.checkpoint != b.checkpoint)
                            throw std::runtime_error("sector: stale or incorrect mapped result");
                    }
                    first = (first + shots + 5) % 48;
                    ++checks;
                }
            }
    }
    return checks;
}

void codec_boundaries() {
    ldpc::detail::expand_packed_row(nullptr, nullptr, 0);
    ldpc::detail::pack_binary_row(nullptr, nullptr, 0);
    for (unsigned value = 0; value < 256; ++value)
        for (size_t bits = 0; bits <= 16; ++bits) {
            const uint8_t input[]{uint8_t(value), uint8_t(value ^ 0x5aU)};
            std::array<uint8_t, 18> out;
            out.fill(0xcd);
            ldpc::detail::expand_packed_row(input, out.data() + 1, bits);
            for (size_t bit = 0; bit < bits; ++bit)
                if (out[bit + 1] != ((input[bit / 8] >> (bit % 8)) & 1U))
                    throw std::runtime_error("packed byte expansion changed a bit");
            if (out.front() != 0xcd || !std::all_of(out.data() + 1 + bits, out.data() + out.size(),
                                                  [](uint8_t v) { return v == 0xcd; }))
                throw std::runtime_error("packed byte expansion crossed its row extent");
            std::array<uint8_t, 4> packed;
            packed.fill(0xcd);
            ldpc::detail::pack_binary_row(out.data() + 1, packed.data() + 1, bits);
            const size_t bytes = (bits + 7) / 8;
            for (size_t byte = 0; byte < bytes; ++byte) {
                const auto mask_bits = byte + 1 == bytes && bits % 8 ? (1U << (bits % 8)) - 1 : 255U;
                if (packed[byte + 1] != (input[byte] & mask_bits))
                    throw std::runtime_error("packed byte contraction changed a bit");
            }
            if (packed.front() != 0xcd || !std::all_of(packed.data() + 1 + bytes, packed.data() + packed.size(),
                                                     [](uint8_t v) { return v == 0xcd; }))
                throw std::runtime_error("packed byte contraction crossed its row extent");
        }
}

int main(int argc, char** argv) {
    return make_run([](bool bounded) {
        codec_boundaries();
        const int checks = boundaries<float>(bounded) + boundaries<double>(bounded) +
                           packed_boundaries<float>(bounded) + packed_boundaries<double>(bounded) +
                           sector_boundaries(bounded);
        std::cout << "mapped result boundaries: " << checks << " checks\n";
    }, argc, argv);
}
