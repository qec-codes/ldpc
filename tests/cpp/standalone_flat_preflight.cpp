// standalone_flat_preflight.cpp: the flat batch entry of the two standalone
// repair families (OsdDecoder and LsdDecoder, float and double) refuses a call
// through one preflight (core/detail/standalone_repair_batch.hpp), in one
// order: a logical call without logical observables, then the rows (the shape
// alone when the boundary vouches for every byte, every byte otherwise), then
// the output block's shape. With two invalid arguments the earlier check
// speaks; a refused call leaves the caller's rows and satisfaction bytes
// untouched; an empty batch is accepted; an accepted call writes each row of a
// padded (strided) block, leaves the padding alone, and records each shot's
// satisfaction.
#include "support/check.hpp"

#include "ldpc/ldpc.hpp"
#include "ldpc/decoders/core/detail/flat_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

using ldpc_test::expect, ldpc_test::finish;

namespace {


constexpr std::uint8_t kPoison = 0xa5U;
// H = [[1, 1, 0], [0, 1, 1]]: two checks over three bits; L = [[1, 1, 1]].
const ldpc::PCM kH(2, 3, {0, 2, 4}, {0, 1, 1, 2});
const ldpc::PCM kL(1, 3, {0, 3}, {0, 1, 2});

struct Call {
    std::vector<std::uint8_t> rows;   // syndrome rows, `checks` bytes each
    std::size_t shots = 0;
    std::size_t checks = 2;
    std::size_t out_shots = 0;
    std::size_t width = 3;
    std::size_t stride = 3;
    bool logical = false;
    bool binary = false;
};

// The sentence a call raises ("" when it is accepted), with the caller's
// output and satisfaction bytes as the call leaves them.
template <typename Decoder>
std::string run(Decoder& decoder, const Call& c, std::vector<std::uint8_t>& out,
                std::vector<std::uint8_t>& satisfied) {
    out.assign(c.out_shots * c.stride + 4U, kPoison);
    satisfied.assign(c.out_shots + 2U, kPoison);
    try {
        ldpc::detail::FlatBatchAccess::decode(
            decoder, ldpc::detail::make_syndrome_rows(c.rows.data(), c.checks, c.shots, c.checks),
            ldpc::detail::make_mutable_rows(out.data(), c.stride, c.out_shots, c.width), 1, c.logical,
            c.binary, satisfied.data());
    } catch (const std::exception& error) {
        return error.what();
    }
    return "";
}

bool all_poison(const std::vector<std::uint8_t>& bytes) {
    for (const std::uint8_t b : bytes) {
        if (b != kPoison) {
            return false;
        }
    }
    return true;
}

template <typename Decoder>
void refusals_keep_their_order_and_the_callers_bytes(const std::string& name) {
    Decoder bare(kH);   // no logical observables
    bare.set_channel_probs({0.1, 0.1, 0.1});
    std::vector<std::uint8_t> out, satisfied;
    const Call good{{1U, 0U, 0U, 1U}, 2, 2, 2, 3, 3, false, false};
    expect(run(bare, good, out, satisfied).empty(), name + ": a valid call was refused");

    Call logical = good;
    logical.logical = true;
    logical.width = 1;
    logical.stride = 1;
    const std::string no_logicals = run(bare, logical, out, satisfied);
    expect(no_logicals == "logical observables not set", name + ": logical refusal reads '" + no_logicals + "'");
    expect(all_poison(out) && all_poison(satisfied), name + ": the logical refusal touched the caller's bytes");

    Call bad_rows = good;
    bad_rows.rows = {1U, 2U, 0U, 1U};
    const std::string not_binary = run(bare, bad_rows, out, satisfied);
    expect(!not_binary.empty(), name + ": a non-binary row was accepted");
    expect(all_poison(out) && all_poison(satisfied), name + ": the row refusal touched the caller's bytes");

    Call bad_out = good;
    bad_out.width = 2;
    bad_out.stride = 2;
    const std::string shape = run(bare, bad_out, out, satisfied);
    expect(shape == "flat batch output block does not match the call shape", name + ": shape refusal reads '" + shape + "'");
    expect(all_poison(out) && all_poison(satisfied), name + ": the shape refusal touched the caller's bytes");

    // Two invalid arguments: the earlier check speaks.
    Call logical_and_rows = bad_rows;
    logical_and_rows.logical = true;
    logical_and_rows.width = 2;
    expect(run(bare, logical_and_rows, out, satisfied) == no_logicals, name + ": the logical refusal does not come first");
    Call rows_and_out = bad_rows;
    rows_and_out.out_shots = 1;
    expect(run(bare, rows_and_out, out, satisfied) == not_binary, name + ": the row refusal does not precede the shape");
    // With the boundary vouching for every byte only the rows' shape is read, so
    // the output block's shape is the next refusal; a row of the wrong width
    // still precedes it.
    Call trusted_rows_and_out = rows_and_out;
    trusted_rows_and_out.binary = true;
    expect(run(bare, trusted_rows_and_out, out, satisfied) == shape, name + ": a trusted block's bytes were read");
    Call wrong_width = good;
    wrong_width.rows = {1U, 0U, 0U, 0U, 1U, 0U};
    wrong_width.checks = 3;
    wrong_width.out_shots = 1;
    for (const bool trusted : {false, true}) {
        wrong_width.binary = trusted;
        const std::string width_refusal = run(bare, wrong_width, out, satisfied);
        expect(!width_refusal.empty() && width_refusal != shape,
               name + ": a row of the wrong width did not precede the output shape (" + width_refusal + ")");
    }
}

template <typename Decoder>
void accepted_calls_write_each_row_and_its_satisfaction(const std::string& name) {
    Decoder decoder(kH);
    decoder.set_channel_probs({0.1, 0.1, 0.1});
    decoder.set_logical_observables(kL, false);
    std::vector<std::uint8_t> out, satisfied;
    for (const bool trusted : {false, true}) {
        const Call empty{{}, 0, 2, 0, 3, 3, false, trusted};
        expect(run(decoder, empty, out, satisfied).empty(), name + ": an empty batch was refused");
        expect(all_poison(out) && all_poison(satisfied), name + ": an empty batch wrote a byte");

        const std::vector<std::uint8_t> rows{1U, 0U, 0U, 1U, 1U, 1U};
        const Call padded{rows, 3, 2, 3, 3, 5, false, trusted};
        expect(run(decoder, padded, out, satisfied).empty(), name + ": a padded block was refused");
        std::uint8_t parity[3]{};
        for (std::size_t shot = 0; shot < 3U; ++shot) {
            const std::uint8_t* row = out.data() + shot * 5U;
            const std::uint8_t s0 = static_cast<std::uint8_t>((row[0] ^ row[1]) & 1U);
            const std::uint8_t s1 = static_cast<std::uint8_t>((row[1] ^ row[2]) & 1U);
            expect(row[0] <= 1U && row[1] <= 1U && row[2] <= 1U, name + ": a row byte is not a bit");
            expect(s0 == rows[2U * shot] && s1 == rows[2U * shot + 1U], name + ": a row does not satisfy its syndrome");
            expect(row[3] == kPoison && row[4] == kPoison, name + ": the padding of a row was written");
            parity[shot] = static_cast<std::uint8_t>((row[0] ^ row[1] ^ row[2]) & 1U);
        }
        expect(satisfied[0] == 1U && satisfied[1] == 1U && satisfied[2] == 1U && satisfied[3] == kPoison &&
                   satisfied[4] == kPoison,
               name + ": the satisfaction bytes, or the bytes past them, are wrong");

        const Call logical{rows, 3, 2, 3, 1, 2, true, trusted};
        expect(run(decoder, logical, out, satisfied).empty(), name + ": a logical call was refused");
        expect(out[1] == kPoison && out[3] == kPoison && out[5] == kPoison, name + ": a logical row's padding was written");
        for (std::size_t shot = 0; shot < 3U; ++shot)
            expect(out[2U * shot] == parity[shot], name + ": a logical bit is not its correction's");
        expect(satisfied[0] == 1U && satisfied[1] == 1U && satisfied[2] == 1U,
               name + ": a logical call's satisfaction bytes are wrong");
    }
}

}  // namespace

int main() {
    refusals_keep_their_order_and_the_callers_bytes<ldpc::OsdDecoder<double>>("OSD-0 f64");
    refusals_keep_their_order_and_the_callers_bytes<ldpc::OsdDecoder<float>>("OSD-0 f32");
    refusals_keep_their_order_and_the_callers_bytes<ldpc::LsdDecoder<double>>("LSD-0 f64");
    refusals_keep_their_order_and_the_callers_bytes<ldpc::LsdDecoder<float>>("LSD-0 f32");
    accepted_calls_write_each_row_and_its_satisfaction<ldpc::OsdDecoder<double>>("OSD-0 f64");
    accepted_calls_write_each_row_and_its_satisfaction<ldpc::OsdDecoder<float>>("OSD-0 f32");
    accepted_calls_write_each_row_and_its_satisfaction<ldpc::LsdDecoder<double>>("LSD-0 f64");
    accepted_calls_write_each_row_and_its_satisfaction<ldpc::LsdDecoder<float>>("LSD-0 f32");
    return finish();
}
