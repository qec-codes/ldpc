// sector_regressions.cpp: a flat batch of the sector decoder refuses overlapping syndrome, output and route blocks
// before it writes a byte, and packed rows given with their width in bytes; the evidence of the code interface keeps its
// sign on a column whose int32 sum would wrap.

#include "support/check.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/simd/sector_simd.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using ldpc_test::expect_refusal, ldpc_test::fail, ldpc_test::finish, ldpc_test::require;

namespace {

using namespace ldpc;

// One X parent on one detector, H = [[1]], p = 0.1.
std::shared_ptr<const SectorModel> one_parent_model() {
    SectorModelInput input;
    input.detector_count = 1;
    input.observable_count = 0;
    input.detector_sector = {0};
    input.parent_det_ptr = {0, 1};
    input.parent_det_ind = {0};
    input.parent_obs_ptr = {0, 0};
    input.probabilities = {0.1};
    return std::make_shared<const SectorModel>(input);
}

template <typename Call>
bool refuses_overlap(Call&& call) {
    try {
        call();
    } catch (const std::runtime_error& error) {
        return std::string(error.what()) == "sector: batch syndrome, output and route blocks must not overlap";
    }
    return false;
}

// The rows [0, 1] at offset 0 and the output rows at offset 1 of one buffer: publishing the zero shot's row
// first would overwrite the second shot's syndrome.
void overlapping_batch_blocks() {
    SectorDecoder<float> decoder(one_parent_model(), SectorOptions<float>{});
    std::vector<std::uint8_t> buffer{0, 1, 9};
    const auto syndromes = detail::make_syndrome_rows(buffer.data(), 1, 2, 1);
    require(refuses_overlap([&] {
                decoder.batch_decode(syndromes, detail::make_mutable_rows(buffer.data() + 1, 1, 2, 1), nullptr, 1,
                                     false);
            }),
            "an output block over the syndrome block is not refused");
    require(buffer == std::vector<std::uint8_t>{0, 1, 9}, "a refused call wrote a byte");
    std::vector<std::uint8_t> out(2, 7), routes(2, 7);
    require(refuses_overlap([&] { decoder.batch_decode(syndromes, detail::make_mutable_rows(out.data(), 1, 2, 1),
                                                       buffer.data() + 1, 1, false); }),
            "a route block over the syndrome block is not refused");
    require(refuses_overlap([&] { decoder.batch_decode(syndromes, detail::make_mutable_rows(out.data(), 1, 2, 1),
                                                       out.data() + 1, 1, false); }),
            "a route block over the output block is not refused");
    decoder.batch_decode(syndromes, detail::make_mutable_rows(out.data(), 1, 2, 1), routes.data(), 1, false);
    require(out == std::vector<std::uint8_t>{0, 1}, "disjoint blocks do not decode the two targets");
}

// `checks` of packed rows counts the detectors: the two bytes that twelve take are refused as a byte row's width is, by
// one shot and by several, and the right count decodes the last detector's flip.
void packed_batch_width() {
    SectorModelInput input;
    input.detector_count = 12;
    input.observable_count = 0;
    input.parent_det_ptr = {0};
    input.parent_obs_ptr.assign(13, 0);
    for (int d = 0; d < 12; ++d) {
        input.detector_sector.push_back(static_cast<std::uint8_t>(d % 2));
        input.parent_det_ind.push_back(d);
        input.parent_det_ptr.push_back(d + 1);
        input.probabilities.push_back(0.1);
    }
    SectorDecoder<float> decoder(std::make_shared<const SectorModel>(input), SectorOptions<float>{});
    const std::vector<std::uint8_t> bits{0, 8, 0, 8, 0, 8};
    for (const std::size_t shots : {1U, 3U}) {
        std::vector<std::uint8_t> out(2 * shots, 7);
        const detail::MutableRowsView rows{out.data(), 2, shots, 12};
        expect_refusal([&] { decoder.batch_decode({bits.data(), 2, shots, 2}, rows, nullptr, 1, false, true); },
                       "syndrome size does not match check_count", "the bytes of packed rows in place of the detectors");
        decoder.batch_decode({bits.data(), 2, shots, 12}, rows, nullptr, 1, false, true);
        require(std::equal(out.begin(), out.end(), bits.begin()), "packed rows do not decode their last detector");
    }
}

// One column of `degree` edges, every stored code +cap in the even lanes and -cap in the odd ones. At cap 15,360 the
// int32 sum of 139,811 codes wraps to the opposite sign; the kernel reads the column's degree and sums it in int64
// there (code_sum_fits_int32), and every table, scalar, lane and width 1, publishes +-cap, as one degree lower, where
// the int32 sum fits.
void wide_code_evidence() {
    constexpr std::int16_t cap = 15360;
    constexpr int fits = std::numeric_limits<std::int32_t>::max() / cap;
    require(fits == 139810 && sector_simd::code_sum_fits_int32(fits, cap) &&
                !sector_simd::code_sum_fits_int32(fits + 1, cap),
            "code_sum_fits_int32 does not bound the int32 code sum at 139,810 codes of 15,360");
    const auto isa = sector_simd::select_sector_single_kernels_f32(runtime::CpuSimdBackend::Avx512).isa;
    const std::pair<const char*, sector_simd::Kernels<std::int16_t>> tables[] = {
        {"i16 scalar", sector_simd::select_sector_kernels_i16(runtime::CpuSimdBackend::Scalar)},
        {"i16 lanes", sector_simd::select_sector_kernels_i16(isa)},
        {"i16 width 1", sector_simd::select_sector_single_kernels_i16(isa)}};
    for (const auto& [tag, table] : tables) {
        const auto lanes = static_cast<std::size_t>(table.width);
        for (const int degree : {fits, fits + 1}) {
            std::vector<std::int16_t> messages(static_cast<std::size_t>(degree) * lanes);
            for (std::size_t i = 0; i < messages.size(); ++i) messages[i] = i % lanes % 2 ? -cap : cap;
            std::vector<int> ptr{0, degree}, edges(static_cast<std::size_t>(degree));
            std::iota(edges.begin(), edges.end(), 0);
            std::vector<std::int16_t> evidence(lanes, 0);
            sector_simd::CodeEvidenceArgs<std::int16_t> ea;
            ea.columns = 1;
            ea.messages = messages.data();
            ea.csc_ptr = ptr.data();
            ea.csc_edge = edges.data();
            ea.evidence = evidence.data();
            ea.cap = cap;
            table.export_codes(ea);
            for (std::size_t l = 0; l < lanes; ++l)
                require(evidence[l] == (l % 2 ? -cap : cap),
                        std::string(tag) + ": a column of " + std::to_string(degree) + " codes publishes " +
                            std::to_string(evidence[l]) + " in lane " + std::to_string(l));
        }
    }
}

}  // namespace

int main() {
    for (const auto& [name, test] : {std::pair{"overlapping_batch_blocks", &overlapping_batch_blocks},
                                     std::pair{"packed_batch_width", &packed_batch_width},
                                     std::pair{"wide_code_evidence", &wide_code_evidence}}) {
        try {
            test();
        } catch (const std::exception& error) {
            fail(std::string(name) + ": " + error.what());
        }
    }
    return finish();
}
