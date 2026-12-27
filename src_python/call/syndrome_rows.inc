// call/syndrome_rows.inc
//
// Convert a single-shot row for a matrix decoder via RowArg<T> and its
// nanobind type caster.
//
// ldpc_bindings.cpp and ldpc_order_bindings.cpp include this input-conversion
// file directly. Nothing here is public API.

namespace ldpc_py {
// Throw a row error when the row is read. Kept out of line and cold so the conversion operator inlines only the null
// check.
[[noreturn]] LDPC_COLD inline void refuse_row(const char* refusal) {
    throw nb::value_error(refusal);
}

// Wrap a single-shot row for CPU `decode` and `decode_correction` calls taking `const std::vector<T>&` (a `uint8_t`
// syndrome or float `llrs=`). Syndromes use SyndromeInput like batches. Since a caster cannot raise, `refusal` is
// thrown on access, while wrong-dimension arrays and non-sequences fail casting with TypeError. The decoder rejects
// non-binary entries itself after clearing last-shot state, so contiguous uint8 rows pass as-is and other non-binary
// rows are filled with 2s.
template <typename T>
struct RowArg {
    std::vector<T> values;
    const char* refusal = nullptr;
    LDPC_ALWAYS_INLINE operator const std::vector<T>&() const {
        if (refusal != nullptr) [[unlikely]] refuse_row(refusal);
        return values;
    }
};
}  // namespace ldpc_py

namespace nanobind::detail {
template <typename T>
struct type_caster<ldpc_py::RowArg<T>> {
    using Sequence = make_caster<std::vector<T>>;
    NB_TYPE_CASTER(ldpc_py::RowArg<T>, Sequence::Name)

    // Allocation failure also returns false because this function is noexcept.
    bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept {
        try {
            if constexpr (std::is_same_v<T, std::uint8_t>) {
                static constexpr ldpc_py::SyndromeWords words{
                    nullptr, "syndrome array must have an integer or boolean dtype",
                    "syndrome must be a one-dimensional array of zeros and ones", nullptr};
                if (const auto plain = ldpc_py::numpy_rows.input_rows(src.ptr(), 1);
                    plain.data != nullptr && plain.kind == ldpc_py::NumpyRows::Bytes && plain.column_stride == 1) {
                    value.values.assign(plain.data, plain.data + plain.width);
                    return true;
                }
                const ldpc_py::SyndromeInput row(src, 1, 0, words);
                if (row.data != nullptr) {
                    value.values.assign(row.data, row.data + row.detectors);
                } else if (row.refusal == ldpc_py::SyndromeInput::kNotBinary) {
                    value.values.assign(row.detectors, 2);
                } else {
                    value.refusal = row.refusal;
                    return row.refusal != nullptr;
                }
            } else {
                const object given = ldpc_py::readable(src);
                ndarray<const T, ndim<1>, c_contig, device::cpu> row;
                if (try_cast(given, row, false)) {
                    value.values.assign(row.data(), row.data() + row.shape(0));
                } else {
                    Sequence sequence;
                    if (!sequence.from_python(given, flags, cleanup)) return false;
                    value.values = std::move(sequence.value);
                }
            }
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }

    static handle from_cpp(const ldpc_py::RowArg<T>& row, rv_policy policy,
                           cleanup_list* cleanup) noexcept {
        return Sequence::from_cpp(row.values, policy, cleanup);
    }
};
}  // namespace nanobind::detail
