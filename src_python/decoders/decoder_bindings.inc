// decoders/decoder_bindings.inc
//
// This file converts arguments, reads matrices, sets logical observables,
// binds decode methods and defines shared docstrings for modules that bind
// central classes. It also includes bp_bindings.inc, order0_bindings.inc and
// bp_repair_bindings.inc for the BP, order-0 and BP+repair classes.
//
// ldpc_bindings.cpp and ldpc_order_bindings.cpp include this file inside
// namespace ldpc_py. It is not a self-contained header.

template <typename T>
using Decoder = ldpc::BpDecoder<T>;

// Nanobind marks storage as destructible only after a custom __init__ returns.
// Once placement construction succeeds, this guard destroys the C++ object if
// later binding-side configuration throws.
template <typename T>
class ConstructedInstanceGuard {
public:
    explicit ConstructedInstanceGuard(T* instance) noexcept
        : instance_(instance) {}

    ConstructedInstanceGuard(const ConstructedInstanceGuard&) = delete;
    ConstructedInstanceGuard& operator=(const ConstructedInstanceGuard&) =
        delete;

    ~ConstructedInstanceGuard() {
        if (instance_ != nullptr) {
            std::destroy_at(instance_);
        }
    }

    void release() noexcept { instance_ = nullptr; }

private:
    T* instance_;
};

#include "../call/array_types.inc"

static ByteVector bytes_to_ndarray(const std::vector<uint8_t>& values) {
    return copy_output<uint8_t, ByteVector>(values);
}

template <typename T>
static FloatVector<T> floats_to_ndarray(const std::vector<T>& values) {
    return copy_output<T, FloatVector<T>>(values);
}

#include "../call/syndrome_batch.inc"

// Return the bit count, check count and output row width. BP classes use
// get_bit_count and get_check_count.
template <typename DecoderT>
static size_t bits_of(const DecoderT& self) {
    if constexpr (requires { self.bit_count(); }) return static_cast<size_t>(self.bit_count());
    else return static_cast<size_t>(self.get_bit_count());
}
template <typename DecoderT>
static size_t checks_of(const DecoderT& self) {
    if constexpr (requires { self.check_count(); }) return static_cast<size_t>(self.check_count());
    else return static_cast<size_t>(self.get_check_count());
}
template <typename DecoderT>
static size_t row_width(const DecoderT& self, bool logical) {
    return logical ? static_cast<size_t>(self.logical_observable_count()) : bits_of(self);
}

#include "../call/decode_converted.inc"

// Reject a negative worker count at the start of every CPU batch entry.
static void check_num_threads(int num_threads) {
    if (num_threads < 0) throw_value_error("num_threads must be non-negative");
}

static constexpr const char* kPriorsRefusal =
    "A check matrix needs its error probabilities: give channel_probs (one number, or one for each column) "
    "or channel_llrs, not both";

static void validate_channel_args(const nb::object& probs, const nb::object& llrs) {
    const bool has_probs = !probs.is_none();
    const bool has_llrs = !llrs.is_none();
    if (has_probs == has_llrs) {
        throw_value_error(kPriorsRefusal);
    }
}

// Refinement after OSD-0 or LSD-0 weights each column by the log-odds of its
// probability in double (channel_detail::fixed_prior_weights_from_probs),
// which is finite for every positive probability, even tiny ones. When
// refine > 0, reject non-finite channel probabilities before changing native
// state. Values 0 and 1 still use the helper's clamps. Without refinement,
// each decoder runs its own validation.
template <typename T>
static void refuse_unweighable_refine_probs(const std::vector<T>& probs, int refine) {
    if (refine <= 0) return;
    for (const T value : probs)
        if (!std::isfinite(static_cast<double>(value))) throw_value_error("channel probabilities must be finite");
}
// Return the refinement witness count of a decoder or options struct, or 0.
// Higher-order search reads the same prior weights, so its order counts too.
template <typename O>
static int refine_witnesses(const O& owner) {
    if constexpr (requires { owner.order; }) return owner.order;
    else if constexpr (requires { owner.repair().order; }) return owner.repair().order;
    else if constexpr (requires { owner.osd_refine; }) return owner.osd_refine;
    else if constexpr (requires { owner.lsd_refine; }) return owner.lsd_refine;
    else if constexpr (requires { owner.osd_refine(); }) return owner.osd_refine();
    else if constexpr (requires { owner.lsd_refine(); }) return owner.lsd_refine();
    else return 0;
}

static const char* kDocUpdateChannelProbs = R"doc(Replace the channel with per-bit error probabilities.

Parameters
----------
channel_probs : sequence of float, shape (bit_count,)
    Finite probabilities, converted to priors as at construction.

Notes
-----
The decoder then gives the same results, byte for byte, as one built with
these probabilities. If an error is raised, the decoder is unchanged.
)doc";

static const char* kDocUpdateLlrs = R"doc(Change the log-likelihood ratios of the faults.

The values are not checked. Give LLRs from 1e-5 to 27 (probabilities from
2e-12 to just below 1/2).

Parameters
----------
channel_llrs : float or array_like of float, shape (bit_count,)
    Per-column LLRs ``log((1 - p) / p)``, or one value for all columns. A
    contiguous float32 or float64 array is read fastest.

Notes
-----
The decoder then decodes like one built with these ``channel_llrs``. It treats
NaN and infinity as very large values. It reads all values of a shorter array
and the first ``bit_count`` of a longer one. ``Vibe`` with more than one path
and a repair treats negative LLRs (probabilities above 1/2) as 0.
)doc";

static const char* kDocPropMinSumOffset =
    "Amount subtracted from each min-sum message magnitude before ``min_sum_normalization``. It is 0 because "
    "no keyword sets it.";
static const char* kDocPropMinSumClamp =
    "Maximum magnitude of a min-sum message (0 means no limit). It is 0 because no keyword sets it.";

// The caller owns the array, so `channel_llrs` stays valid for the call.
template <class DecoderT, typename T>
static void update_llrs(DecoderT& self, const LlrArg<T>& channel_llrs) {
    OwnerCall(&self).released([&] {
        channel_llrs.over(bits_of(self)).visit([&](auto llrs) { self.update_llrs(llrs); });
    });
}

static constexpr auto kPcmBinaryError = "pcm entries must be finite binary values (0 or 1)";

static bool binary_pcm_coefficient(nb::handle value) {
    // Python and NumPy complex scalars can convert lossily to double with only
    // a ComplexWarning. A binary GF(2) matrix does not accept complex entries,
    // including 1+0j, so reject them before converting.
    if (PyComplex_Check(value.ptr())) {
        throw_value_error(kPcmBinaryError);
    }
    double coefficient = 0.0;
    try {
        coefficient = nb::cast<double>(value);
    } catch (const nb::cast_error&) {
        throw_value_error(kPcmBinaryError);
    }
    if (!std::isfinite(coefficient) ||
        (coefficient != 0.0 && coefficient != 1.0)) {
        throw_value_error(kPcmBinaryError);
    }
    return coefficient == 1.0;
}

static void reject_complex_pcm_dtype(const nb::object& array) {
    if (!nb::hasattr(array, "dtype")) {
        return;
    }
    const nb::object dtype = array.attr("dtype");
    if (!nb::hasattr(dtype, "kind")) {
        return;
    }
    const std::string kind = nb::cast<std::string>(dtype.attr("kind"));
    if (kind == "c") {
        throw_value_error(kPcmBinaryError);
    }
}

// Extract one COO field as a contiguous array, converting it with same-kind
// casting when needed.
template <typename Value>
static auto coordinate_array(const nb::object& coo, const char* field, const char* dtype) {
    const nb::object array = nb::module_::import_("numpy").attr("asarray")(coo.attr(field));
    return nb::cast<nb::ndarray<const Value, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(
        array.attr("astype")(dtype, "C", "casting"_a = "same_kind", "copy"_a = false));
}

static ldpc::PCM pcm_from_sparse(const nb::object& sparse, const char* name) {
    // COO preserves coordinate occurrences. Converting to CSR first can
    // coalesce duplicates using the sparse library's arithmetic (and bool
    // addition can turn 1 + 1 into True), destroying the GF(2) parity we must
    // resolve at this boundary.
    nb::object coo = sparse.attr("tocoo")();
    nb::tuple shape = nb::cast<nb::tuple>(coo.attr("shape"));
    if (shape.size() != 2)  // one row of a SciPy sparse array has one dimension
        throw_value_error(std::string(name) + " must be a 2D array-like or sparse matrix");
    const int check_count = nb::cast<int>(shape[0]);
    const int bit_count = nb::cast<int>(shape[1]);
    reject_complex_pcm_dtype(coo.attr("data"));
    const auto rows = coordinate_array<int64_t>(coo, "row", "int64");
    const auto columns = coordinate_array<int64_t>(coo, "col", "int64");
    const auto values = coordinate_array<double>(coo, "data", "float64");
    const size_t stored = values.size();
    if (rows.size() != stored || columns.size() != stored) {
        throw_value_error("sparse pcm coordinates and data have different lengths");
    }
    if (stored > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw_value_error("pcm has too many entries for CSR indices");

    // Collect column indices of 1s by row.
    std::vector<int> csr_ptr(static_cast<size_t>(check_count) + 1U, 0);
    for (size_t entry = 0; entry < stored; ++entry) {
        if (rows(entry) < 0 || rows(entry) >= check_count || columns(entry) < 0 || columns(entry) >= bit_count) {
            throw_value_error("sparse pcm coordinate lies outside matrix shape");
        }
        if (values(entry) != 0.0 && values(entry) != 1.0) throw_value_error(kPcmBinaryError);
        csr_ptr[static_cast<size_t>(rows(entry)) + 1U] += values(entry) == 1.0;
    }
    for (size_t row = 1; row < csr_ptr.size(); ++row) csr_ptr[row] += csr_ptr[row - 1];
    std::vector<int> ones(stored), next = csr_ptr;
    for (size_t entry = 0; entry < stored; ++entry) {
        if (values(entry) == 1.0)
            ones[static_cast<size_t>(next[static_cast<size_t>(rows(entry))]++)] = static_cast<int>(columns(entry));
    }
    // Sort each row in ascending order and cancel duplicate pairs.
    std::vector<int> csr_ind;
    csr_ind.reserve(stored);
    auto one = ones.begin();
    for (size_t row = 1; row < csr_ptr.size(); ++row) {
        const auto end = ones.begin() + csr_ptr[row];
        const size_t first = csr_ind.size();
        std::sort(one, end);
        for (; one != end; ++one) {
            if (csr_ind.size() > first && csr_ind.back() == *one) csr_ind.pop_back();
            else csr_ind.push_back(*one);
        }
        csr_ptr[row] = static_cast<int>(csr_ind.size());
    }
    return ldpc::PCM(check_count, bit_count, csr_ptr, csr_ind);
}

// Read native numeric arrays without boxing each zero as a Python scalar.
// Validate the original value before narrowing. NumPy bool views treat any
// non-zero byte as true and a strided view can start at an unaligned address.
static bool read_dense_pcm(const nb::object& array, std::vector<int>& ptr, std::vector<int>& ind) {
    nb::ndarray<nb::ro, nb::ndim<2>, nb::device::cpu> view;
    if (!nb::try_cast(array, view, false)) return false;
    const auto read = [&]<typename Source, bool BinaryByType>() {
        const auto* data = static_cast<const unsigned char*>(view.data());
        const auto row_step = view.stride(0) * static_cast<int64_t>(sizeof(Source));
        const auto column_step = view.stride(1) * static_cast<int64_t>(sizeof(Source));
        for (size_t r = 0; r < view.shape(0); ++r) {
            const auto row = static_cast<int64_t>(r) * row_step;
            for (size_t c = 0; c < view.shape(1); ++c) {
                Source value;
                std::memcpy(&value, data + row + static_cast<int64_t>(c) * column_step, sizeof value);
                if (value == 0) continue;
                if constexpr (!BinaryByType) {
                    if (value != 1) throw_value_error(kPcmBinaryError);
                }
                ind.push_back(static_cast<int>(c));
            }
            if (ind.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw_value_error("pcm has too many entries for CSR indices");
            ptr.push_back(static_cast<int>(ind.size()));
        }
    };
    if (view.dtype() == nb::dtype<float>()) read.template operator()<float, false>();
    else if (view.dtype() == nb::dtype<double>()) read.template operator()<double, false>();
    else return visit_syndrome_dtype(view.dtype(), read);
    return true;
}

// `name` is the argument name used in errors ("pcm" or "logical_observables").
static ldpc::PCM pcm_from_arraylike(const nb::object& pcm_obj, const char* name = "pcm") {
    if (nb::isinstance<ldpc::PCM>(pcm_obj)) {
        const auto& source = nb::cast<const ldpc::PCM&>(pcm_obj);
        return ldpc::PCM(source.check_count, source.bit_count,
                         source.csr_ptr, source.csr_ind);
    }

    if (nb::hasattr(pcm_obj, "tocoo")) {
        return pcm_from_sparse(pcm_obj, name);
    }

    nb::object rows;
    try {
        rows = nb::module_::import_("numpy").attr("asarray")(pcm_obj);
    } catch (const nb::python_error&) {
        // A generic nested sequence may have no NumPy representation.
    }
    const bool array = rows.is_valid();
    size_t row_count, bit_count;
    if (array) {
        reject_complex_pcm_dtype(rows);
        if (nb::cast<int>(rows.attr("ndim")) != 2)
            throw_value_error(std::string(name) + " must be a 2D array-like or sparse matrix");
        const auto shape = nb::cast<nb::tuple>(rows.attr("shape"));
        row_count = nb::cast<size_t>(shape[0]);
        bit_count = nb::cast<size_t>(shape[1]);
    } else {
        rows = nb::list(readable(pcm_obj));
        row_count = nb::len(rows);
        if (!row_count) throw_value_error(std::string(name) + " must be a non-empty 2D array-like");
        bit_count = nb::len(nb::cast<nb::sequence>(rows[nb::int_(0)]));
    }
    constexpr auto limit = static_cast<size_t>(std::numeric_limits<int>::max());
    if (row_count > limit || bit_count > limit)
        throw_value_error(std::string(name) + " dimensions exceed the CSR index range");
    std::vector<int> csr_ptr{0}, csr_ind;
    csr_ptr.reserve(row_count + 1U);
    if (!array || !read_dense_pcm(rows, csr_ptr, csr_ind)) {
        for (size_t r = 0; r < row_count; ++r) {
            const nb::object row = rows[nb::int_(r)];
            if (nb::len(row) != bit_count)
                throw_value_error(std::string(name) + " rows must all have the same length");
            for (size_t c = 0; c < bit_count; ++c)
                if (binary_pcm_coefficient(row[nb::int_(c)])) csr_ind.push_back(static_cast<int>(c));
            if (csr_ind.size() > limit) throw_value_error("pcm has too many entries for CSR indices");
            csr_ptr.push_back(static_cast<int>(csr_ind.size()));
        }
    }
    return ldpc::PCM(static_cast<int>(row_count), static_cast<int>(bit_count), csr_ptr, csr_ind);
}

// Set logical observables once at construction for all eight families.
// `decode` and `batch_decode` then return logical rows, while
// `decode_correction` returns the correction. Reject empty matrices. The
// native setter checks the width before construction finishes.
template <typename DecoderT>
static void install_logical_observables(DecoderT* self,
                                        const nb::object& logical_observables) {
    if (logical_observables.is_none()) return;
    const ldpc::PCM logical_pcm = pcm_from_arraylike(logical_observables, "logical_observables");
    if (logical_pcm.check_count == 0) {
        throw_value_error(
            "logical_observables must have at least one row");
    }
    self->set_logical_observables(logical_pcm, true);
}

// Convert an optional Python sequence into an owned vector and a pointer that
// is null for None. For `order_ptr_from_object`, null means no order was
// given. For `layers_ptr_from_object`, null means no partition was given and
// any other value is a sequence of sequences of axis units. Callers keep the
// vector on the stack across placement-new so it outlives construction. The
// contents of `layers` are not checked here because the shared layer plan
// (utils/axis_layering.hpp:colouring_from_groups) validates the exact-cover
// rule and reports the first violation for all callers.
static const std::vector<std::vector<int>>* layers_ptr_from_object(
    const nb::object& layers,
    std::vector<std::vector<int>>& storage) {
    if (layers.is_none()) {
        return nullptr;
    }
    storage = nb::cast<std::vector<std::vector<int>>>(layers);
    return &storage;
}

static const std::vector<int>* order_ptr_from_object(const nb::object& order,
                                                     std::vector<int>& storage) {
    if (order.is_none()) {
        return nullptr;
    }
    storage = nb::cast<std::vector<int>>(order);
    return &storage;
}

template <typename T>
static void init_decoder(Decoder<T>* self,
                         const ldpc::PCM& pcm,
                         nb::object channel_probs,
                         nb::object channel_llrs,
                         int max_iterations,
                         bool check_syndrome,
                         int syndrome_check_interval,
                         T min_sum_offset,
                         T min_sum_normalization,
                         T min_sum_clamp,
                         T product_sum_offset,
                         T product_sum_normalization,
                         T product_sum_clamp,
                         ldpc::BpSchedule schedule,
                         ldpc::BpCheckUpdate check_update,
                         nb::object bit_order,
                         nb::object check_order,
                         bool layered,
                         nb::object layers) {
    validate_channel_args(channel_probs, channel_llrs);
    std::vector<int> bit_order_vec;
    std::vector<int> check_order_vec;
    std::vector<std::vector<int>> layers_vec;
    const std::vector<int>* bit_order_ptr = order_ptr_from_object(bit_order, bit_order_vec);
    const std::vector<int>* check_order_ptr = order_ptr_from_object(check_order, check_order_vec);
    const std::vector<std::vector<int>>* layers_ptr =
        layers_ptr_from_object(layers, layers_vec);
    const bool llrs = channel_probs.is_none();
    const auto priors = llrs ? channel_vector<T>(channel_llrs, "channel_llrs")
                             : channel_vector<T>(channel_probs, "channel_probs");
    new (self) Decoder<T>(pcm,
                          llrs ? Decoder<T>::ChannelInput::from_llrs(priors)
                               : Decoder<T>::ChannelInput::from_probabilities(priors),
                          max_iterations,
                          check_syndrome,
                          syndrome_check_interval,
                          min_sum_offset,
                          min_sum_normalization,
                          min_sum_clamp,
                          product_sum_offset,
                          product_sum_normalization,
                          product_sum_clamp,
                          bit_order_ptr,
                          check_order_ptr,
                          schedule,
                          check_update,
                          layered,
                          layers_ptr);
}

// Check if decode and batch_decode output observables, fixed at construction.
template <typename DecoderT>
static bool predicts_observables(const DecoderT& self) {
    return self.get_logical_only() && self.has_logical_observables();
}

// A decoder without members runs one shot on one thread, ignoring num_threads.
struct OneThread {
    explicit OneThread(int) noexcept {}
};

// Bind `decode` (returning observables when set) and `decode_correction`. Both
// release the GIL under the owner's call lock so other decoders can run in
// parallel while calls on one decoder run one at a time. `Team` configures
// `num_threads` for the call, and the row is copied before unlocking.
template <typename Team = OneThread, typename DecoderT>
static void bind_decode_pair(nb::class_<DecoderT>& cls, const char* doc, const char* correction_doc) {
    cls.def("decode",
            [](DecoderT& self, const RowArg<uint8_t>& syndrome, int num_threads) {
                check_num_threads(num_threads);
                return released_row(&self, [&]() -> const std::vector<uint8_t>& {
                    [[maybe_unused]] const Team team(num_threads);
                    return predicts_observables(self) ? self.decode_logical(syndrome) : self.decode(syndrome);
                });
            },
            "syndrome"_a, nb::kw_only(), "num_threads"_a = 0, doc)
        .def("decode_correction",
             [](DecoderT& self, const RowArg<uint8_t>& syndrome, int num_threads) {
                 check_num_threads(num_threads);
                 return released_row(&self, [&]() -> const std::vector<uint8_t>& {
                     [[maybe_unused]] const Team team(num_threads);
                     return self.decode(syndrome);
                 });
             },
             "syndrome"_a, nb::kw_only(), "num_threads"_a = 0, correction_doc);
}

// Bind `batch_decode` (returning observables when set) and
// `batch_decode_correction`. Both call
// `batch(self, syndromes, num_threads, logical, details, bit_packed)`.
template <typename DecoderT, typename Batch>
static void bind_batch_pair(nb::class_<DecoderT>& cls, Batch batch, const char* doc, const char* correction_doc) {
    cls.def("batch_decode",
            [batch](DecoderT& self, const nb::object& syndromes, int num_threads, bool details, bool bit_packed) {
                check_num_threads(num_threads);
                return batch(self, syndromes, num_threads, predicts_observables(self), details, bit_packed);
            },
            nb::sig(ldpc_py::kBatchDecodeSig), "syndromes"_a, nb::kw_only(), "num_threads"_a = 0, "details"_a = false,
            "bit_packed"_a = false, doc)
        .def("batch_decode_correction",
             [batch](DecoderT& self, const nb::object& syndromes, int num_threads, bool details) {
                 check_num_threads(num_threads);
                 return batch(self, syndromes, num_threads, false, details, false);
             },
             nb::sig(ldpc_py::kBatchDecodeCorrectionSig), "syndromes"_a, nb::kw_only(), "num_threads"_a = 0,
             "details"_a = false, correction_doc);
}

template <typename T>
static const char* decoder_precision_doc();

template <>
const char* decoder_precision_doc<float>() {
    return R"doc(
This specialisation stores channel and internal decoding values in
single-precision floating point (`float32` / C++ `float`).
)doc";
}

template <>
const char* decoder_precision_doc<double>() {
    return R"doc(
This specialisation stores channel and internal decoding values in
double-precision floating point (`float64` / C++ `double`).
)doc";
}

// The float32 ensemble supports float32, int16 and int8 messages.
static const char* kDocEnsembleFloat32 = R"doc(
The channel is stored in ``float32``. Messages are in ``float32``, or in
integers with ``precision='i16'`` or ``precision='i8'``.
)doc";

// `None` and `0` both select the scaled default. Reject negative values here
// so they do not wrap to a huge unsigned budget.
static std::size_t repair_pool_budget_option(nb::object value) {
    if (value.is_none()) {
        return 0U;
    }
    const long long requested = nb::cast<long long>(value);
    if (requested < 0) {
        throw_value_error(
            "repair_pool_budget_bytes must be non-negative; 0 or None selects "
            "the default budget");
    }
    return static_cast<std::size_t>(requested);
}

// Document `repair_pool_budget_bytes` once for standalone and composed
// post-processor classes that own a repair-clone pool.
static const char* kDocRepairPoolBudgetParam =
    R"doc(repair_pool_budget_bytes : int or None, default=None
    Byte budget for additional repair-solver clones. ``None`` or ``0`` scales
    it to the requested workers within this process's memory share.
)doc";

// Document `logical_observables` where `decode` returns logical rows when set
// and corrections otherwise, with no output-mode keyword.
static const char* kDocLogicalObservablesParam =
    R"doc(logical_observables : PCM or array-like, shape (logical_count, bit_count), optional
    Observable matrix with at least one row, fixed at construction (no setter).
    When given, ``decode`` and ``batch_decode`` return logical observable
    values, and ``decode_correction`` and ``batch_decode_correction`` return
    corrections.
)doc";

// Build the docstring header shared by native classes behind public
// constructors. It shows the public call, such as
// ``ldpc.BpDecoder(..., precision='f32')`` or ``ldpc.Vibe(..., repair=None)``
// (`repair` is empty for non-ensemble classes). The float32 ensemble also
// handles integer messages, so its example omits `precision`. `spellings`
// notes native keywords that the public constructor sets itself and rejects
// if passed directly.
template <typename T>
static std::string built_by_doc(const char* front, const char* summary,
                                const char* spellings, const char* repair = "") {
    const bool any_message = *repair && std::is_same_v<T, float>;
    const char* precision = any_message ? "" : std::is_same_v<T, float> ? "precision='f32'" : "precision='f64'";
    std::string doc = std::string("\nBuilt by ``ldpc.") + front + "(..., " + repair
        + (*repair && *precision ? ", " : "") + precision + ")``"
        + (*repair ? ".\n\n" : ",\nwhose docstring documents every keyword.\n\n")
        + summary + "\n" + (any_message ? kDocEnsembleFloat32 : decoder_precision_doc<T>());
    if (spellings != nullptr && *spellings != '\0') {
        doc += spellings;
    }
    return doc;
}

// Note how the central class specifies serial orders for float BP.
static const char* kDocSerialOrderSpellings = R"doc(
On the central class, pass ``layers=[[i] for i in order]`` for a serial order.
)doc";

// Document `pcm` for native classes behind central ones.
static const char* kDocNativePcm =
    R"doc(pcm : PCM or array-like, shape (check_count, bit_count)
    Binary parity-check matrix. Duplicate sparse coordinates add modulo two.
    The decoder copies it, so changing the source later has no effect.
)doc";

// Document schedule and layer keywords for float BP classes.
static const char* kDocNativeBpSchedule =
    R"doc(schedule : BpSchedule, default=BpSchedule.SerialHorizontalCheckwise
    The default visits check rows serially. It uses a layer partition only
    when ``layered=True`` or ``layers`` is given. Use ``SingleScanFlooding``
    for version 2's ``"parallel"``. ``ProductSumProbabilityRatios`` needs a
    flooding schedule.
check_update : BpCheckUpdate, default=BpCheckUpdate.MinSum
    Check-node update rule.
layered : bool, default=False
    Use a generated layer partition of the serial schedule's axis.
layers : sequence of sequence of int, optional
    Explicit layer partition of check rows (horizontal) or bit columns
    (vertical). This native constructor requires ``layered=True`` with it. The
    central Python class infers ``layered=True`` when ``layers`` is given and
    ``layered`` is omitted.
)doc";

// Document the min-sum keywords shared by all BP classes.
static const char* kDocNativeMinSum =
    R"doc(min_sum_offset, min_sum_normalization, min_sum_clamp : float, default=0, 1, 0
    Min-sum offset, normalisation and clamp, applied in that order. The offset
    and clamp are non-negative (a clamp of 0 disables it) and the
    normalisation lies in (0, 1].
)doc";

template <typename T>
static std::string decoder_doc() {
    return built_by_doc<T>("BpDecoder",
                           "CPU belief propagation for a binary linear code.",
                           kDocSerialOrderSpellings)
        + R"doc(
Parameters
----------
)doc"
        + kDocNativePcm
        + R"doc(channel_probs : sequence of float, shape (bit_count,), optional
    Per-bit error probabilities.
channel_llrs : sequence of float, shape (bit_count,), optional
    Per-bit channel LLRs, positive favouring 0. Give exactly one of the two.
max_iterations : int
    Maximum number of BP iterations (non-negative). ``0`` skips message
    passing and outputs the channel hard decision and soft input. For an
    all-zero syndrome, the zero correction is marked converged only when every
    channel LLR is non-negative (every ratio-domain prior at least 1).
    Otherwise it is unconverged.
)doc"
        + kDocNativeBpSchedule
        + kDocNativeMinSum
        + R"doc(product_sum_offset, product_sum_normalization, product_sum_clamp : float, default=0, 1, 0
    Product-sum transforms, with the same ranges as min-sum.
check_syndrome : bool, default=True
    Test convergence during message passing. When False, an active shot runs
    for ``max_iterations`` and is reported unconverged. The all-zero-syndrome
    shortcut still returns the zero correction with 0 iterations and
    ``converged=True`` when every channel LLR is non-negative (every
    ratio-domain prior at least 1).
syndrome_check_interval : int, default=1
    BP iterations between syndrome checks, at least 1.
)doc"
        + kDocLogicalObservablesParam
        + R"doc(
Raises
------
ValueError
    If neither or both of ``channel_probs`` and ``channel_llrs`` are given.

Notes
-----
See docs/bp.md for schedules, check updates and iterations.
``serial_schedule_order`` returns the serial visit order, or ``None`` for a
flooding schedule. ``channel_llrs`` and ``log_prob_ratios`` return independent
copies of the stored channel LLRs and current posterior LLRs as
``numpy.ndarray`` objects of shape ``(bit_count,)``. Their dtype matches this
specialisation (``float32`` for ``precision='f32'`` and ``float64`` for
``precision='f64'``).
)doc";
}

// Define argument and return docs for single-shot methods.
#define LDPC_DOC_SYNDROME \
    "syndrome : array-like of int or bool, shape (check_count,)\n" \
    "    0 or 1 for each check.\n"
#define LDPC_DOC_SINGLE_NUM_THREADS  \
    "num_threads : int, default=0\n" \
    "    CPU threads for ensemble members. 0 selects automatically. A decoder\n" \
    "    without members runs one shot on one thread.\n"
#define LDPC_DOC_SINGLE_RETURNS \
    "\nReturns\n-------\n" \
    "numpy.ndarray of uint8\n" \
    "    Observable flips if observables are set, or the correction otherwise\n" \
    "    (1 for each bit to flip). ``converged`` indicates whether the shot was\n" \
    "    solved.\n"
#define LDPC_DOC_SINGLE_RETURNS_CORRECTION \
    "\nReturns\n-------\n" \
    "numpy.ndarray of uint8, shape (bit_count,)\n" \
    "    1 for each bit to flip.\n"

static const char* kDecodeDoc = R"doc(
Decode one syndrome.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_SINGLE_NUM_THREADS LDPC_DOC_SINGLE_RETURNS;

static const char* kDecodeCorrectionDoc = R"doc(
Decode one syndrome and return its correction, even if the decoder has observables.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_SINGLE_NUM_THREADS LDPC_DOC_SINGLE_RETURNS_CORRECTION;

// Define batch docstring fragments once and concatenate them at compile time
// so shared descriptions cannot drift apart.
#define LDPC_DOC_BATCH_SYNDROMES \
    "syndromes : array-like of shape (shots, check_count)\n" \
    "    One syndrome per row.\n"
#define LDPC_DOC_BATCH_BORROWED \
    "Do not change the input until the call returns. Contiguous ``uint8`` and\n" \
    "``bool`` arrays are read in place, and other inputs are copied.\n"
#define LDPC_DOC_ONE_DECODER_PER_THREAD \
    "Calls on one decoder run one at a time, so use one decoder per Python thread.\n"
// Document `num_threads` for ensemble batch methods.
#define LDPC_DOC_ENSEMBLE_NUM_THREADS \
    "num_threads : int, default=0\n" \
    "    CPU threads. 0 chooses a count from the batch. Values of at least twice\n" \
    "    ``ensemble_size`` also split single iterations. A large batch can stay\n" \
    "    within ``OMP_NUM_THREADS`` even if you pass more. The result is the\n" \
    "    same, except with ``member_cutoff='arrival'``.\n"
// Document `num_threads` for BP, OSD and LSD batch methods.
#define LDPC_DOC_NUM_THREADS \
    "num_threads : int, default=0\n" \
    "    CPU threads. 0 uses ``OMP_NUM_THREADS``, or all CPUs available to this\n" \
    "    process (also the maximum).\n"

// Define shared option and return docs for batch methods.
#define LDPC_DOC_DETAILS \
    "details : bool, default=False\n" \
    "    Also return which shots were solved.\n"
#define LDPC_DOC_BIT_PACKED \
    "bit_packed : bool, default=False\n" \
    "    Accept and return eight bits per byte, lowest bit first, matching\n" \
    "    Stim's ``sample(..., bit_packed=True)``. Syndromes are ``uint8`` of\n" \
    "    shape ``(shots, ceil(check_count / 8))``.\n"
#define LDPC_DOC_BATCH_ROWS \
    "\nReturns\n-------\nrows : numpy.ndarray of uint8\n" \
    "    Observable flips of shape ``(shots, logical_count)`` if observables are\n" \
    "    set, or corrections of shape ``(shots, bit_count)`` otherwise. With\n" \
    "    ``bit_packed=True``, a row of n values has ``ceil(n / 8)`` bytes.\n"
#define LDPC_DOC_BATCH_RETURNS_DETAILS \
    "details : BatchDetails\n" \
    "    Returned if ``details=True``. ``converged`` is True for each solved\n" \
    "    shot and ``iterations`` has its BP iterations.\n"
// Note on repair and ensemble batches that unsolved shots return a row.
#define LDPC_DOC_UNRESOLVED_ROW \
    "An unsolved shot still returns a row, with ``details.converged`` set to\n" \
    "False.\n"

static const char* kBatchDecodeDoc = R"doc(
Decode many syndromes.

Parameters
----------
)doc" LDPC_DOC_BATCH_SYNDROMES LDPC_DOC_NUM_THREADS LDPC_DOC_DETAILS LDPC_DOC_BIT_PACKED
    LDPC_DOC_BATCH_ROWS LDPC_DOC_BATCH_RETURNS_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_BATCH_BORROWED "\n" LDPC_DOC_ONE_DECODER_PER_THREAD;

static const char* kBatchDecodeCorrectionDoc = R"doc(
Decode many syndromes and return their corrections, even if the decoder has observables.

Parameters
----------
)doc" LDPC_DOC_BATCH_SYNDROMES LDPC_DOC_NUM_THREADS LDPC_DOC_DETAILS R"doc(
Returns
-------
rows : numpy.ndarray of uint8, shape (shots, bit_count)
    The corrections.
)doc" LDPC_DOC_BATCH_RETURNS_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_BATCH_BORROWED "\n" LDPC_DOC_ONE_DECODER_PER_THREAD;

#include "../readback/decoder_counters.inc"
#include "bp_bindings.inc"

#include "order0_bindings.inc"

#include "bp_repair_bindings.inc"
