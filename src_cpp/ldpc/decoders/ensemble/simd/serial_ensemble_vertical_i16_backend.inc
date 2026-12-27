// serial_ensemble_vertical_i16_backend.inc
//
// The vertical int16 part of serial_ensemble_backend.hpp: the route for one
// shot (input, wave shape, scratch and drivers) and the route for many (widths,
// capability checks, entry and scalar reference). That header includes it once,
// after the int16 types that it extends; include the header. It
// opens ldpc::ensemble_simd itself.
//
// No intrinsic type may appear here, so that the records have the same layout
// in every build. A new vertical int16 kernel adds its width and its check here
// and is called from serial_ensemble_dispatch.cpp.

namespace ldpc::ensemble_simd {

// ---------------------------------------------------------------------------
// The vertical int16 route
// ---------------------------------------------------------------------------
//
// A lane is a bit column of one commuting wave of a single member's own
// permutation. This is the batch-one integer route for `VerticalBits` members:
// it answers a vertical member at the configured precision, with bp_simd's
// int16 vertical wave kernel where the shape adopts and with the scalar
// vertical iteration where it does not.
//
// Two shapes, and this block is the batch-one one. The cross-shot shape
// (a lane per shot) is the block further down
// (`run_vertical_cross_shot_batch_i16`); it is what a batch on this axis runs
// where the object is reachable, and this block is what a single shot runs and
// what a batch falls back to where it is not. The two are separate objects
// with separate lane meanings and separate gates, exactly as the horizontal
// axis's node-lane and cross-shot objects are.
//
// The dense output, the report and the K-earliest cutoff rule are the shared
// ones: published state is still [shot][member][bit] with `shot_count == 1`,
// posterior rows are published in the message format, and the caller
// dequantises at the member-posterior boundary.

// Sibling input: `HorizontalBatchInputI16` keeps its exact layout and counters,
// and everything shared is reached through the embedded `horizontal` member. Its
// `member_orders` holds bit permutations here (so `member_order_stride` must be
// at least `bit_count`), and that is the whole difference in the block. The CSC
// view must be the exact transpose of the same canonical CSR.
struct VerticalBatchInputI16 {
    HorizontalBatchInputI16 horizontal;
    const int* csc_ptr = nullptr;
    const int* csc_ind = nullptr;
    const int* csc_edge = nullptr;
    // D = the widest column. It sizes the two per-column temporaries of the
    // scalar arm. Supplied so the caller's byte model and the route price the
    // same shape.
    int max_column_degree = 0;
    // The hard disable, read by prepare() only. False makes every member
    // decline with the wave gate's own "disabled by configuration" reason and
    // the whole route run the scalar vertical iteration, at the same precision
    // and, by the parity gate, on the same bytes. It is the raw-ABI spelling of
    // `SerialEnsembleVerticalWaveMode::Off`, and it is
    // a performance and bisection lever.
    bool wave_enabled = true;
};

// Stable reasons. The first is a refusal (the caller asked for a call shape
// this route does not serve); the rest are the wave gate's own decline
// reasons, which are reported and never thrown: a declined member runs the
// scalar vertical iteration at the same precision.
inline constexpr const char* kVerticalI16NotBatchOneReason =
    "the vertical int16 route runs one shot per call";
// The call-shaped reason a cross-shot batch publishes for the wave, at any
// precision: the wave is a batch-one device, so a call that took a cross-shot
// route never asked one to run. Without it the field is empty on such a call,
// which its own contract reserves for "a wave ran or there was no vertical
// member to ask".
inline constexpr const char* kVerticalWaveNotBatchOneReason =
    "the vertical wave backend requires exactly one shot";

// What one prepare() decided, per member set. `decline_reason` is the first
// declining member's, empty when every member adopted; `mean_wave_size` and
// `lane_padding` are the last adopting member's, for provenance.
struct VerticalWaveI16Shape {
    int adopted_members = 0;
    int declined_members = 0;
    size_t total_waves = 0;
    size_t total_padded_lanes = 0;
    size_t total_edges = 0;
    size_t total_units = 0;
    double mean_wave_size = 0.0;
    double lane_padding = 0.0;
    const char* decline_reason = "";
    // Per-round lane occupancy of the adopting members' layouts, summed as
    // they are built. The same four numbers the horizontal node lane
    // publishes, so the two axes are read off one vocabulary.
    NodeLaneOccupancy occupancy;
};

// Per-member layouts, adoption decisions and working slabs. Grow-only, like
// every other scratch here. Each concurrent invocation needs its own.
class VerticalI16Scratch {
public:
    VerticalI16Scratch();
    ~VerticalI16Scratch();
    VerticalI16Scratch(VerticalI16Scratch&&) noexcept;
    VerticalI16Scratch& operator=(VerticalI16Scratch&&) noexcept;
    VerticalI16Scratch(const VerticalI16Scratch&) = delete;
    VerticalI16Scratch& operator=(const VerticalI16Scratch&) = delete;

    // True once vertical_i16_prepare() has run on this object.
    bool prepared() const noexcept;
    // Owned opaque records, layouts and vector capacities, excluding wrapper.
    std::size_t retained_bytes() const noexcept;
    // Call whenever the priors change: every state here folds what a shot
    // starts from once, and folds it again at its next shot after this. The
    // layouts stay.
    void priors_changed() noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;

    friend VerticalWaveI16Shape vertical_i16_prepare(
        const ::ldpc::PCM&, const VerticalBatchInputI16&,
        VerticalI16Scratch&, bool, bool);
    friend HorizontalBatchReport run_vertical_batch_i16(
        const VerticalBatchInputI16&, HorizontalBatchOutputI16&,
        VerticalI16Scratch&);
    friend HorizontalBatchReport run_vertical_batch_parallel_i16(
        const VerticalBatchInputI16&, HorizontalBatchOutputI16&,
        VerticalI16Scratch&);
};

// True when this build has a compiled and runtime-usable int16 vertical wave
// object. This is an optional batch-one acceleration: the
// scalar vertical arm always exists and the
// mandatory cross-shot capability is reported separately by
// vertical_cross_shot_i16_available().
bool vertical_i16_available() noexcept;

// Builds one layout per member and runs the wave adoption gate on each, in two
// stages (mean wave first, from one O(edge_count) level pass; padding second,
// after tiling). Takes the matrix as well as the graph view because the tiler
// is written against `PCM`; the two must describe the same graph and prepare
// checks it.
// `input.shot_count` and the syndromes are ignored here.
// `primary_permitted` admits this build's AVX-512 or NEON object under the
// caller's own `backend=` cap; `avx2_permitted` admits the AVX2 object where
// the primary one is not admitted. The runtime probes also apply the process
// cap. A caller with no cap keeps the default primary admission.
VerticalWaveI16Shape vertical_i16_prepare(const ::ldpc::PCM& pcm,
                                          const VerticalBatchInputI16& input,
                                          VerticalI16Scratch& scratch,
                                          bool primary_permitted = true,
                                          bool avx2_permitted = false);

// The batch-one entry: member-major, running complete-round cutoff,
// zero-syndrome fast path, the same quantised min-sum transform and the strict
// `<= 0` sign rule. Every member runs the arm its own adoption decided.
// It checks the shot count, the syndrome pointer and the prepared shape; the
// ensemble has checked the rest.
HorizontalBatchReport run_vertical_batch_i16(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    VerticalI16Scratch& scratch);

// The member-parallel twin: same arms, same arithmetic, the member pace, the
// same checks.
HorizontalBatchReport run_vertical_batch_parallel_i16(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    VerticalI16Scratch& scratch);

// ---------------------------------------------------------------------------
// The vertical int16 cross-shot route
// ---------------------------------------------------------------------------
//
// A lane is a shot again, as on every other cross-shot route of this
// boundary: a register holds 8, 16 or 32 of them.
// It runs the same serial-vertical fused-parking iteration the batch-one route
// runs and is held to the same int16 vertical scalar arithmetic.
//
// All-vertical only: at
// Int16 a mixed member set is refused one level up, because no executor runs a
// check permutation and a bit permutation in one integer call. So this object
// carries no per-member axis branch: it is an ordinary span-stream traits
// object like the horizontal int16 tile, with no virtual boundary and no
// second kernel to switch to. Where the refusal actually lives: at
// construction, in serial_ensemble_validation.hpp ("int16 message precision
// supports a single-axis member set; this one mixes horizontal and vertical
// members"), and the entry below cannot repeat it (`VerticalBatchInputI16`
// carries no per-member axis field, so there is nothing there to check). The
// route term `vertical_int16_route()` is the second half of the same
// guarantee: it holds only when every member is `VerticalBits`. A raw-ABI
// caller that assembles this input itself is therefore trusted to have an
// all-vertical set, exactly as it is trusted for the CSC view it supplies.
//
// The register widths at this axis.
inline constexpr size_t kVerticalCrossShotVectorWidthAvx2I16 = 16;
inline constexpr size_t kVerticalCrossShotVectorWidthAvx512I16 = 32;
inline constexpr size_t kVerticalCrossShotVectorWidthNeonI16 = 8;
// The narrow vertical int16 cross-shot width of this build (16 on x86, 8 on
// AArch64); the twin of horizontal_narrow_vector_width(sizeof(int16_t)).
size_t vertical_cross_shot_i16_narrow_vector_width() noexcept;

// The one reason this route reports. There is no axis
// reason here: the axis question is settled at
// construction and this entry has no field to re-ask it of.
inline constexpr const char* kVerticalCrossShotI16NoObjectReason =
    "no int16 vertical cross-shot object is usable on this build or CPU";

// True when this build has a compiled and runtime-usable int16 vertical
// cross-shot object after the typed process cap. It is the all-vertical Int16
// Force capability; the optional batch-one wave is not.
bool vertical_cross_shot_i16_available() noexcept;

// The widest object this route can actually execute: width 32 only when its
// AVX-512BW translation unit was compiled, CPUID provides F+DQ+BW, the OS
// enabled opmask/ZMM state in XCR0, and the typed process cap admits it.
// Otherwise AVX2 width 16 is returned. Kept route-specific: reduced builds
// may compile one int16 axis without the other, and a width request must never
// claim the sibling axis's object.
size_t vertical_cross_shot_i16_widest_vector_width() noexcept;

// The cross-shot entry. Like the forced entries, it refuses an unreachable
// object. The ensemble has checked the graph, the member set and the rows.
HorizontalBatchReport run_vertical_cross_shot_batch_i16(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    HorizontalBatchScratchI16& scratch);

// The cross-shot scalar oracle at this axis and this precision: shot by shot,
// member-major, the same running complete-round cutoff the all-horizontal
// reference keeps, with every member's iteration executed by the same
// per-member scalar arithmetic the batch-one route's oracle runs. Exported so
// the parity suite can hold the lanes to it directly.
HorizontalBatchReport run_vertical_cross_shot_batch_scalar_i16(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output);

}  // namespace ldpc::ensemble_simd
