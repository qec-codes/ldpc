// call/syndrome_batch.inc
//
// Convert batch syndrome inputs (to_syndrome_view) and allocate the NumPy
// output buffer that decoding writes into (BatchOutputBlock). With
// bit_packed=True, input and output rows store one bit per value.
//
// decoder_bindings.inc includes this input-conversion file directly.
// Nothing here is public API.

// Holds batch syndrome input across the flat-batch boundary. Contiguous `uint8` and `bool` arrays are read in place by
// SyndromeInput. Rows already checked for 0/1 set `binary_validated`, so the decoder classifies zero rows without
// checking their values again.
//
// Bit-packed rows (`packed`) are unpacked into `flat` for byte-oriented engines, while ensemble lanes read `packed`
// directly.
struct BatchSyndromeInput {
    ldpc::detail::SyndromeRowsView view;
    SyndromeInput rows;
    ldpc::detail::OwnedRows flat;
    PackedRows packed;
    bool binary_validated = false;
};

// Read bit-packed rows for batch_decode(..., bit_packed=True). Unpacked syndromes and outputs take `scratch_width`
// bytes per shot, checked against host memory headroom before allocation.
static PackedRows read_packed_batch(const nb::object& syndromes, size_t width, size_t scratch_width) {
    PackedRows rows = read_packed_rows(syndromes, width);
    ldpc::runtime::require_host_growth("this bit-packed batch's rows of one byte a bit",
                                       ldpc::runtime::saturating_bytes(rows.shots, scratch_width), rows.shots,
                                       scratch_width);
    return rows;
}

static BatchSyndromeInput to_syndrome_view(
    const nb::object& syndromes,
    size_t expected_width,
    bool bit_packed = false,
    size_t output_width = 0) {
    BatchSyndromeInput input;
    if (bit_packed) {
        input.packed = read_packed_batch(syndromes, expected_width,
                                         ldpc::runtime::saturating_sum(expected_width, output_width));
        const PackedRows& packed = input.packed;
        ldpc_py::GilRelease release;
        const auto rows = input.flat.reset(packed.shots, expected_width, false);
        for (size_t shot = 0; rows.data != nullptr && shot < packed.shots; ++shot)
            ldpc::detail::expand_packed_row(packed.data + shot * packed.stride, rows.row(shot).data(), expected_width);
        input.view = rows.read();
        input.binary_validated = true;
        return input;
    }
    static constexpr SyndromeWords words{
        "syndrome batch must be a two-dimensional array", "syndrome batch array must have an integer or boolean dtype",
        "syndrome batch must be a two-dimensional array of zeros and ones", "syndrome batch width does not match check_count"};
    // An empty list has 0 shots, whereas NumPy treats [] as 1D.
    const bool list = PyList_CheckExact(syndromes.ptr()) || PyTuple_CheckExact(syndromes.ptr());
    if (list && nb::len(syndromes) == 0) input.rows.binary = true;
    else input.rows = read_syndromes(syndromes, 2, expected_width, words);
    input.view = ldpc::detail::make_syndrome_rows(input.rows.data, expected_width, input.rows.shots, expected_width);
    input.binary_validated = input.rows.binary;
    return input;
}

// Allocate the NumPy-owned output before decoding. The native engine writes
// directly into it through MutableRowsView, without an intermediate row copy.
class BatchOutputBlock {
public:
    BatchOutputBlock(size_t shots, size_t width)
        : shots_(shots), width_(width) {
        if (width != 0 && shots > std::numeric_limits<size_t>::max() / width) {
            throw_value_error("batch output size overflow");
        }
        const size_t bytes = shots * width;
        storage_ = alloc_output<uint8_t>(bytes);
        if (bytes == 0) {
            // A zero-size buffer exists purely so data() is never null.
            storage_[0] = 0U;
        }
    }

    ldpc::detail::MutableRowsView view() {
        return ldpc::detail::make_mutable_rows(
            shots_ * width_ == 0 ? nullptr : storage_.get(), width_, shots_,
            width_);
    }

    // With `bit_packed`, pack eight values per byte with unused bits zero.
    ByteMatrix adopt(bool bit_packed = false) {
        if (!bit_packed)
            return adopt_output<uint8_t, ByteMatrix>(
                std::move(storage_), {shots_, width_});
        const size_t bytes = (width_ + 7) / 8;
        auto rows = alloc_output<uint8_t>(shots_ * bytes);
        {
            ldpc_py::GilRelease release;
            for (size_t shot = 0; shot < shots_; ++shot)
                ldpc::detail::pack_binary_row(storage_.get() + shot * width_, rows.get() + shot * bytes, width_);
        }
        return adopt_output<uint8_t, ByteMatrix>(std::move(rows), {shots_, bytes});
    }

private:
    OutputBuf<uint8_t> storage_;
    size_t shots_;
    size_t width_;
};
