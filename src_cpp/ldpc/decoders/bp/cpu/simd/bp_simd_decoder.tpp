// bp_simd_decoder.tpp
//
// Definitions of BpSimdDecoder<T>. bp_simd_decoder.hpp describes its message
// types and schedules.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_DECODER_TPP
#define LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_DECODER_TPP

#include "../../../core/channel_llr.hpp"

#include <string>

namespace ldpc {

template <typename T>
BpSimdDecoder<T>::BpSimdDecoder(const PCM& pcm,
                                const std::vector<double>& channel,
                                bool channel_is_llrs,
                                int max_iterations,
                                int frac_bits,
                                double min_sum_offset,
                                int syndrome_check_interval,
                                int quant_mag_bits,
                                double min_sum_normalization,
                                BpSchedule schedule)
    : executor_(bp_detail::BpPlan(pcm, schedule)),
      pcm_(&executor_.plan().pcm()),
      max_iterations_(max_iterations),
      frac_bits_(frac_bits == kFracBitsFromSchedule ? default_frac_bits(schedule) : frac_bits),
      check_interval_(syndrome_check_interval),
      min_sum_offset_(min_sum_offset) {
    if (max_iterations_ < 0) {
        LDPC_THROW("max_iterations must be non-negative");
    }
    if (check_interval_ < 1) {
        LDPC_THROW("syndrome_check_interval must be at least 1");
    }
    validate_fixed_point_format(frac_bits_, quant_mag_bits);
    // The int8 lane keeps a saturated posterior where it is (sticky
    // saturation) on the layered and the serial vertical schedule, whose
    // scalar and vector iterations carry the guard `vsticky(old, updated)`.
    // On any other schedule nothing honours it, so the flag reads `false`.
    if constexpr (std::is_same_v<T, std::int8_t>) {
        sticky_posterior_ =
            get_schedule() == BpSchedule::SerialHorizontalCheckwise ||
            get_schedule() == BpSchedule::SerialVerticalBitwise;
    }
    validate_min_sum_transform(min_sum_offset, min_sum_normalization);
    min_sum_normalization_ = min_sum_normalization;
    norm_q15_ = normalization_code(min_sum_normalization);
    mag_max_ = magnitude_ceiling(quant_mag_bits);
    offset_q_ = offset_code(min_sum_offset, frac_bits_, mag_max_);
    set_channel(channel, channel_is_llrs);
    decoding_.assign(static_cast<size_t>(pcm_->bit_count), 0);
    posterior_q_.assign(static_cast<size_t>(pcm_->bit_count), T(0));
    const bp_detail::BpPlan& plan = executor_.plan();
    const int edge_lanes = bp_simd::horizontal_edge_vector_width_for<T>();
    if (edge_lanes > 0 && !plan.is_vertical()) {
        edge_rows_ = std::make_shared<const bp_simd::EdgeRows>(
            bp_simd::make_edge_rows(plan.csr_ptr(), plan.csr_ind(), plan.check_count(), edge_lanes));
    }
}

template <typename T>
const std::vector<uint8_t>& BpSimdDecoder<T>::decode(const std::vector<uint8_t>& syndrome) {
    return decode_impl(syndrome, decoding_, false, false);
}

template <typename T>
const std::vector<uint8_t>& BpSimdDecoder<T>::decode_logical(
    const std::vector<uint8_t>& syndrome) {
    // Configuration preflight precedes even syndrome validation and therefore
    // cannot mutate state or allocate output on an unconfigured call.
    if (!executor_.plan().has_logical_projection()) {
        LDPC_THROW("logical observables not set");
    }
    return decode_impl(syndrome, logical_output_, true, false);
}

template <typename T>
bool BpSimdDecoder<T>::prepare_nontrivial_shots(
    const bpsimd::EngineArgs<T>& args,
    bpsimd::EngineArgs<T>& active,
    std::vector<int>& fallback_ids) const {
    return bp_detail::prepare_native_nontrivial_shots(
        executor_.plan(), args, active, fallback_ids);
}

template <typename T>
const std::vector<uint8_t>& BpSimdDecoder<T>::decode_impl(
    const std::vector<uint8_t>& syndrome,
    std::vector<uint8_t>& out,
    bool logical,
    bool publish_output_only_converged,
    const syndrome_detail::PreparedRow* prepared_input,
    T* history_row,
    std::uint8_t* history_written) {
    const auto prepared = prepared_input != nullptr
        ? *prepared_input
        : prevalidated_row_.matches(syndrome)
            ? syndrome_detail::PreparedRow{syndrome, prevalidated_row_.nonzero()}
            : syndrome_detail::prepare_row(syndrome, pcm_->check_count);
    if (prepared_input != nullptr &&
        (prepared.view.data() != syndrome.data() || prepared.view.size() != syndrome.size())) {
        LDPC_THROW("prevalidated single row does not match the prepared input");
    }
    const uint8_t nonzero = prepared.nonzero ? 1U : 0U;
    const int shot0 = 0;
    bpsimd::EngineArgs<T> args = logical ? logical_engine_args() : base_args();
    args.syndromes = prepared.view.data();
    args.shot_is_nonzero = &nonzero;
    args.syndrome_stride = 0;  // single row
    args.shot_ids = &shot0;
    args.shot_count = 1;
    args.out = out.data();
    args.out_stride = 0;
    args.publish_output_only_converged = publish_output_only_converged;
    int iters = 0;
    uint8_t converged = 0;
    args.iters_out = &iters;
    args.converged_out = &converged;
    args.posteriors_out = posterior_q_.data();
    args.posterior_stride = 0;
    args.history_out = history_row;
    args.history_written = history_written;
    bpsimd::EngineArgs<T> active;
    std::vector<int> fallback_ids;
    // A shot without work is published here and enters no schedule.
    if (!prepare_nontrivial_shots(args, active, fallback_ids)) {
        executor_.run_single_shot(active, scalar_ws_, vertical_ws_);
    }
    iterations_run_ = iters > 0 ? iters : -iters;
    last_converged_ = converged != 0;
    return out;
}

template <typename T>
std::vector<double> BpSimdDecoder<T>::decoding_llrs() const {
    std::vector<double> out(posterior_q_.size());
    decoding_llrs_into(out.data());
    return out;
}

template <typename T>
void BpSimdDecoder<T>::decoding_llrs_into(double* out) const noexcept {
    for (size_t i = 0; i < posterior_q_.size(); ++i) {
        out[i] = bpsimd::dequantize_llr<T>(posterior_q_[i], frac_bits_);
    }
}

template <typename T>
void BpSimdDecoder<T>::set_logical_observables(const PCM& logical_pcm,
                                               bool enable_logical_only) {
    // Match maintained BP and both post-processors: a zero-row logical PCM is
    // the public spelling of "no logical observables".
    // Besides keeping composed state in
    // agreement, this prevents the native publisher from receiving an empty
    // destination merely to execute a no-op projection.
    const PCM canonical(logical_pcm.check_count, logical_pcm.bit_count,
                        logical_pcm.csr_ptr, logical_pcm.csr_ind);
    if (canonical.bit_count != executor_.plan().bit_count()) {
        LDPC_THROW("logical observables bit_count does not match PCM bit_count");
    }
    if (canonical.check_count == 0) {
        clear_logical_observables();
        return;
    }
    // Any growth of the output row is allocated before the projection is
    // installed, and the two commit together: a failed allocation leaves the
    // old projection with its own row, never a wider projection beside a
    // narrower row. The row stays grow-only, as an assign keeps it.
    const auto rows = static_cast<size_t>(canonical.check_count);
    std::vector<uint8_t> grown;
    if (logical_output_.capacity() < rows) grown.assign(rows, 0);
    executor_.install_logical_projection(canonical);
    if (grown.empty()) logical_output_.assign(rows, 0); else logical_output_.swap(grown);
    logical_only_ = enable_logical_only;
}

template <typename T>
void BpSimdDecoder<T>::clear_logical_observables() {
    executor_.clear_logical_projection();
    logical_output_.clear();
    // The mode cannot outlive the matrix it projects through: a decoder with
    // no observables has no logical output
    // to publish, so clearing one clears
    // the other.
    logical_only_ = false;
}

template <typename T>
void BpSimdDecoder<T>::batch_decode_logical_flat(const uint8_t* syndromes,
                                                 size_t shots,
                                                 uint8_t* out_logical,
                                                 int* iters_out,
                                                 int num_threads) {
    if (!executor_.plan().has_logical_projection()) {
        LDPC_THROW("logical observables not set");
    }
    run_batch(syndromes, static_cast<size_t>(pcm_->check_count), false, shots,
              out_logical,
              static_cast<size_t>(executor_.plan().logical_count()),
              iters_out, nullptr, false, num_threads, true);
}

template <typename T>
void BpSimdDecoder<T>::batch_decode_logical_flat_packed(
    const uint8_t* syndromes,
    size_t packed_stride,
    size_t shots,
    uint8_t* out_logical,
    int* iters_out,
    int num_threads) {
    if (!executor_.plan().has_logical_projection()) {
        LDPC_THROW("logical observables not set");
    }
    validate_packed_stride(packed_stride);
    run_batch(syndromes, packed_stride, true, shots, out_logical,
              static_cast<size_t>(executor_.plan().logical_count()), iters_out,
              nullptr, false, num_threads, true);
}

template <typename T>
void BpSimdDecoder<T>::batch_decode(const std::vector<std::vector<uint8_t>>& syndromes,
                                    std::vector<std::vector<uint8_t>>& out,
                                    std::vector<int>* iters_out,
                                    int num_threads) {
    batch_detail::reject_outer_alias(syndromes, out);
    const size_t shots = syndromes.size();
    // Validate shape and binary entries and classify once before the
    // existing flatten. The raw flat entry owns the same preparation when its parent
    // has not supplied an exact scoped classification.
    auto& classification = batch_classification_;
    const detail::ScopeExit release_classification(
        [&]() noexcept { classification.release(); });
    const auto prepared = syndrome_detail::prepare_rows(
        syndromes, pcm_->check_count, classification);
    const size_t check_count = static_cast<size_t>(pcm_->check_count);
    const size_t bit_count = static_cast<size_t>(pcm_->bit_count);
    using ByteDifference = std::vector<uint8_t>::difference_type;
    std::vector<uint8_t> flat_synd(shots * check_count);
    for (size_t s = 0; s < shots; ++s) {
        std::copy(prepared.row(s).begin(), prepared.row(s).end(),
                  flat_synd.begin() +
                      static_cast<ByteDifference>(s * check_count));
    }
    std::vector<uint8_t> flat_out(shots * bit_count);
    std::vector<int> iters(shots, 0);
    run_batch(flat_synd.data(), check_count, false, shots, flat_out.data(),
              bit_count, iters.data(), nullptr, false, num_threads, false,
              &classification);
    out.assign(shots, std::vector<uint8_t>(bit_count));
    for (size_t s = 0; s < shots; ++s) {
        std::copy(flat_out.begin() +
                      static_cast<ByteDifference>(s * bit_count),
                  flat_out.begin() +
                      static_cast<ByteDifference>((s + 1) * bit_count),
                  out[s].begin());
    }
    if (iters_out) {
        *iters_out = std::move(iters);
    }
}

template <typename T>
void BpSimdDecoder<T>::validate_fixed_point_format(int frac_bits,
                                                   int quant_mag_bits) {
    const int native_bits = static_cast<int>(sizeof(T)) * 8;
    if (frac_bits < 0 || frac_bits > kMaxFractionalBits) {
        LDPC_THROW("frac_bits out of range for the lane type");
    }
    if (quant_mag_bits != 0 &&
        (quant_mag_bits < 2 || quant_mag_bits > native_bits)) {
        LDPC_THROW("quant_mag_bits out of range for the lane type");
    }
}

template <typename T>
void BpSimdDecoder<T>::validate_min_sum_transform(double min_sum_offset,
                                                  double min_sum_normalization) {
    if (!std::isfinite(min_sum_offset) || min_sum_offset < 0.0) {
        LDPC_THROW("min_sum_offset must be finite and non-negative");
    }
    if (!(min_sum_normalization > 0.0) || min_sum_normalization > 1.0) {
        LDPC_THROW("min_sum_normalization must be in (0, 1]");
    }
}

template <typename T>
int32_t BpSimdDecoder<T>::normalization_code(double min_sum_normalization) {
    // Zero is the identity sentinel; see EngineArgs::norm_q15. A factor
    // that rounds to no Q0.15 steps at all is refused: where the
    // configuration says alpha = 1e-6, the kernel would apply alpha =
    // 1/32768.
    bool degenerate = false;
    const int32_t code =
        bpsimd::normalization_q15(min_sum_normalization, &degenerate);
    if (degenerate) {
        LDPC_THROW(
            "min_sum_normalization quantises to zero in the Q0.15 "
            "message scale; raise it or use a float lane");
    }
    return code;
}

template <typename T>
T BpSimdDecoder<T>::magnitude_ceiling(int quant_mag_bits) noexcept {
    T mag_max = bpsimd::LaneTraits<T>::type_mag_max();
    if (quant_mag_bits != 0) {
        const T narrowed = static_cast<T>((int64_t{1} << (quant_mag_bits - 1)) - 1);
        mag_max = std::min(mag_max, narrowed);
    }
    return mag_max;
}

template <typename T>
T BpSimdDecoder<T>::offset_code(double min_sum_offset, int frac_bits,
                                T mag_max) {
    T offset_q = bpsimd::quantize_llr<T>(min_sum_offset, frac_bits, mag_max);
    if (offset_q < T(0)) {
        offset_q = T(0);
    }
    // The quantised offset rule, adopted from
    // ensemble_simd::fixed_point_quantize_offset. With an offset
    // that rounds to zero steps the run would decode as plain
    // min-sum while its configuration said
    // otherwise. `min_sum_offset == 0` is the explicit "no offset" state
    // and stays legal.
    if (min_sum_offset > 0.0 && offset_q == T(0)) {
        LDPC_THROW(
            "min_sum_offset quantises to zero at this frac_bits; "
            "raise frac_bits or the offset");
    }
    return offset_q;
}

template <typename T>
double BpSimdDecoder<T>::channel_prior_llr(double channel, bool is_llrs) {
    // The one prior contract of every non-sector route (channel_llr.hpp),
    // evaluated in double: the lanes keep a double master prior and quantise it.
    const double llr = is_llrs ? channel : bsc_prob_to_llr<double>(channel);
    if (!std::isfinite(llr)) {
        LDPC_THROW("channel requires finite LLR values");
    }
    return llr;
}

template <typename T>
quantization::QuantizationReport BpSimdDecoder<T>::quantise_channel_priors(
    const PCM& pcm, const std::vector<double>& llrs, int frac_bits, T mag_max,
    T offset_q, int32_t norm_q15, std::vector<T>& codes,
    bool rank_preserving) {
    ensemble_simd::PriorRankReport rank;
    if (rank_preserving) {
        rank = ensemble_simd::rank_preserving_quantize_priors<T>(
            pcm.check_count, static_cast<int>(llrs.size()), pcm.csr_ptr,
            pcm.csr_ind, llrs, frac_bits, mag_max, codes);
    } else {
        codes.resize(llrs.size());
        for (std::size_t bit = 0; bit < llrs.size(); ++bit) {
            codes[bit] = ensemble_simd::detail::prior_rank_nearest<T>(
                llrs[bit], frac_bits, mag_max);
        }
    }
    quantization::QuantizationFormat format;
    format.precision = std::is_same_v<T, std::int8_t>
                           ? quantization::QuantizationPrecision::Int8
                       : std::is_same_v<T, std::int16_t>
                           ? quantization::QuantizationPrecision::Int16
                           : quantization::QuantizationPrecision::Int32;
    // The format is the smallest signed one holding the ceiling, not the
    // container: 8 and 16 bits at the int8/int16 type ceilings, b bits for a
    // narrowed ceiling 2^(b-1) - 1, and 26 bits for the int32 lane, whose
    // ceiling 2^24 leaves epi32 headroom.
    format.total_bits = static_cast<int>(std::bit_width(
                            static_cast<std::uint64_t>(mag_max))) + 1;
    format.fractional_bits = frac_bits;
    format.magnitude = static_cast<long long>(mag_max);
    quantization::QuantizationTransform transform;
    transform.offset = static_cast<long long>(offset_q);
    transform.degree_one = static_cast<long long>(
        bpsimd::LaneTraits<T>::degree_one_mag(mag_max, frac_bits));
    transform.normalization_q15 = static_cast<int>(norm_q15);
    if (rank_preserving) {
        return quantization::make_rank_preserving_report<T>(
            pcm.check_count, pcm.csr_ptr, pcm.csr_ind, llrs,
            std::span<const T>(codes), format,
            quantization::QuantizationRouteKind::Unmodelled, transform, rank);
    }
    return quantization::make_quantization_report<T>(
        quantization::make_quantization_inputs(
            pcm.check_count, static_cast<int>(llrs.size()), pcm.csr_ptr,
            pcm.csr_ind, llrs),
        llrs, std::span<const T>(codes), format,
        quantization::QuantizationRouteKind::Unmodelled, transform);
}

template <typename T>
quantization::QuantizationRouteKind BpSimdDecoder<T>::quantization_route_kind(
    BpSchedule schedule, bool sticky_posterior) noexcept {
    if (sticky_posterior) {
        return quantization::QuantizationRouteKind::BpFrozen;
    }
    if (schedule == BpSchedule::Flooding ||
        schedule == BpSchedule::SingleScanFlooding) {
        return quantization::QuantizationRouteKind::BpRecomputed;
    }
    return quantization::QuantizationRouteKind::BpInPlace;
}

template <typename T>
void BpSimdDecoder<T>::refresh_quantization_route() noexcept {
    quantization::QuantizationReport& report = quantization_report_;
    report.route_kind = quantization_route_kind(get_schedule(), sticky_posterior_);
    report.posterior_codes = posterior_mag_max_ != T(0)
                                 ? static_cast<long long>(posterior_mag_max_)
                                 : report.magnitude_codes;
    report.posterior_ceiling =
        static_cast<double>(report.posterior_codes) * report.step;
}

template <typename T>
void BpSimdDecoder<T>::set_channel(const std::vector<double>& channel, bool is_llrs) {
    if (!channel_detail::matches_bit_count(channel.size(), pcm_->bit_count)) {
        LDPC_THROW("channel size does not match bit_count");
    }
    // A refused row (a non-finite entry, a group the quantiser cannot code)
    // leaves the owner as it was: the master priors, the codes, the shortcut
    // and the report are formed aside and installed together.
    std::vector<double> master(channel.size());
    for (size_t i = 0; i < channel.size(); ++i) {
        master[i] = channel_prior_llr(channel[i], is_llrs);
    }
    // The channel priors go through the rank-preserving quantiser.
    //
    // Nearest-value quantisation is closed on the Q-format grid, so two
    // structurally identical columns (same incident check multiset) whose
    // priors land on the same code become indistinguishable to the
    // schedule for the whole decode: their messages stay equal edge for
    // edge until a row cancels an equal opposite-sign pair to an exact
    // zero, where the strict `posterior <= 0` rule turns the tie into a
    // negative hard bit, which costs accuracy (see
    // bp/shared/bp_prior_rank.hpp).
    //
    // The repair is configuration-time, deterministic and touches only
    // the priors: message arithmetic is unchanged. Equal float priors
    // stay equal; unequal ones inside an identical-column group get
    // distinct, strictly increasing codes at minimum weighted squared
    // error. A matrix with no structurally identical columns (which is
    // most of them) gets byte-identical codes either way.
    //
    // This is part of the fixed-point decoder definition:
    // identical constructor metadata must always
    // select identical priors and outputs. The report of what it did is
    // kept for the `quantization` readback.
    std::vector<T> codes;
    quantization_report_ = quantise_channel_priors(
        *pcm_, master, frac_bits_, mag_max_, offset_q_, norm_q15_, codes);
    refresh_quantization_route();
    // The codes keep the signs of the priors (bp_prior_rank.hpp), so the priors decide.
    allow_zero_syndrome_shortcut_ =
        bp::allows_zero_syndrome_shortcut(master.data(), static_cast<int>(master.size()));
    assert(!allow_zero_syndrome_shortcut_ ||
           bp::allows_zero_syndrome_shortcut(codes.data(), static_cast<int>(codes.size())));
    llr_master_ = std::move(master);
    llr_q_ = std::move(codes);
}

template <typename T>
const char* BpSimdDecoder<T>::vertical_backend() const {
    const bpsimd::EngineArgs<T> args = base_args();
    return executor_.vertical_backend(args);
}

template <typename T>
const char* BpSimdDecoder<T>::single_shot_backend() const {
    bpsimd::EngineArgs<T> args = base_args();
    const int shot0 = 0;
    args.shot_ids = &shot0;
    args.shot_count = 1;
    return executor_.single_shot_backend(args);
}

template <typename T>
int BpSimdDecoder<T>::single_shot_width() const {
    bpsimd::EngineArgs<T> args = base_args();
    const int shot0 = 0;
    args.shot_ids = &shot0;
    args.shot_count = 1;
    return executor_.single_shot_width(args);
}

template <typename T>
const char* BpSimdDecoder<T>::single_shot_decline_reason() const {
    bpsimd::EngineArgs<T> args = base_args();
    const int shot0 = 0;
    args.shot_ids = &shot0;
    args.shot_count = 1;
    return executor_.single_shot_decline_reason(args);
}

template <typename T>
std::size_t BpSimdDecoder<T>::per_shot_crossover() const {
    const bp_detail::BpPlan& plan = executor_.plan();
    const runtime::KernelSchedule axis =
        plan.is_vertical() ? runtime::KernelSchedule::Vertical
        : plan.uses_flooding_recurrence() ? runtime::KernelSchedule::SingleScan
                                          : runtime::KernelSchedule::Horizontal;
    return runtime::per_shot_crossover(
        axis, bpsimd::kernel_precision<T>(),
        executor_.kernel_plan().batch_one.kernel,
        executor_.kernel_plan().cross_shot.kernel,
        per_shot_vector_bytes() != 0
            ? runtime::PerShotObject::WithinShotVector
            : runtime::PerShotObject::Scalar);
}

template <typename T>
std::size_t BpSimdDecoder<T>::per_shot_vector_bytes() const {
    bpsimd::EngineArgs<T> args = base_args();
    const int shot0 = 0;
    args.shot_ids = &shot0;
    args.shot_count = 1;
    return executor_.single_shot_width(args) > 0
               ? static_cast<std::size_t>(bp_simd::horizontal_edge_vector_bytes())
               : 0;
}

template <typename T>
bpsimd::EngineArgs<T> BpSimdDecoder<T>::base_args() const {
    bpsimd::EngineArgs<T> args;
    // The same resolved plan the maintained facade hands along:
    // the route table walked once at configuration, with this decoder's
    // `backend=` cap already inside the answer.
    args.kernel_plan = &executor_.kernel_plan();
    const bp_detail::BpPlan& plan = executor_.plan();
    args.csr_ptr = plan.csr_ptr();
    args.csr_ind = plan.csr_ind();
    args.csc_ptr = plan.csc_ptr();
    args.csc_ind = plan.csc_ind();
    args.edge_rows = edge_rows_.get();
    if (plan.is_vertical()) {
        args.col_visit = column_visit_.get();
    }
    // An installed row order (a flooding decoder never holds one; see
    // update_order_).
    if (!update_order_.empty()) {
        args.row_order = update_order_.data();
    }
    args.check_count = plan.check_count();
    args.bit_count = plan.bit_count();
    args.edge_count = plan.edge_count();
    args.max_row_degree = plan.max_row_degree();
    args.max_col_degree = plan.max_col_degree();
    args.llr_q = llr_q_.data();
    args.allow_zero_syndrome_shortcut = allow_zero_syndrome_shortcut_;
    args.max_iterations = max_iterations_;
    args.check_interval = check_interval_;
    args.offset_q = offset_q_;
    args.norm_q15 = norm_q15_;
    args.norm_f = min_sum_normalization_;
    args.mag_max = mag_max_;
    args.frac_bits = frac_bits_;
    args.sticky_posterior = sticky_posterior_;
    args.posterior_mag_max = posterior_mag_max_;
    return args;
}

template <typename T>
bpsimd::EngineArgs<T> BpSimdDecoder<T>::logical_engine_args() const {
    if (!executor_.plan().has_logical_projection()) {
        LDPC_THROW("logical observables not set");
    }
    bpsimd::EngineArgs<T> args = base_args();
    const auto* const projection = executor_.plan().logical_projection();
    const auto& logical_ptr = projection->csr_ptr_storage();
    const auto& logical_ind = projection->csr_ind_storage();
    args.logical_output = true;
    args.logical_count = projection->logical_count();
    args.logical_csr_ptr = logical_ptr.data();
    args.logical_csr_ind = logical_ind.data();
    return args;
}

template <typename T>
int BpSimdDecoder<T>::resolve_thread_count(int num_threads) const {
    return batch_detail::resolve_thread_count<
        batch_detail::SerialThreadFallback::ForceSingle>(num_threads);
}

template <typename T>
void BpSimdDecoder<T>::run_batch(const uint8_t* syndromes,
                                 size_t syndrome_stride,
                                 bool packed,
                                 size_t shots,
                                 uint8_t* out,
                                 size_t out_width,
                                 int* iters_out,
                                 T* posteriors,
                                 bool posteriors_only_failed,
                                 int num_threads,
                                 bool logical,
                                 const syndrome_detail::ZeroSyndromeClassification* classification,
                                 uint8_t* converged_out) {
    last_batch_nontrivial_shots_ = 0;
    last_batch_native_vector_bytes_ = 0;
    if (logical && !executor_.plan().has_logical_projection()) {
        LDPC_THROW("logical observables not set");
    }
    if (shots > static_cast<size_t>(std::numeric_limits<int>::max())) {
        LDPC_THROW("direct SIMD batch shot count exceeds the index range");
    }
    std::uint8_t empty_syndrome_byte = 0;
    std::uint8_t empty_output_byte = 0;
    if (shots != 0 && syndromes == nullptr) {
        if (pcm_->check_count != 0) {
            LDPC_THROW("direct SIMD batch syndrome pointer is null");
        }
        syndromes = &empty_syndrome_byte;
    }
    if (shots != 0 && out == nullptr) {
        if (out_width != 0) {
            LDPC_THROW("direct SIMD batch output pointer is null");
        }
        out = &empty_output_byte;
    }
    // Check the caller's blocks before canonical storage can substitute input.
    if (!packed) {
        syndrome_detail::reject_output_overlap(
            detail::SyndromeRowsView{syndromes, syndrome_stride, shots,
                                    static_cast<size_t>(pcm_->check_count)},
            detail::MutableRowsView{out, out_width, shots, out_width},
            "syndrome and output blocks must not overlap");
    }
    if (!packed && classification == nullptr) {
        classification = prevalidated_batch_.classification(
            detail::SyndromeRowsView{syndromes, syndrome_stride, shots,
                                    static_cast<size_t>(pcm_->check_count)});
    }
    auto& owned_classification = batch_classification_;
    const bool owns_classification = !packed && classification == nullptr;
    const detail::ScopeExit release_classification([&]() noexcept {
        if (owns_classification) owned_classification.release();
    });
    if (owns_classification) {
        // A caller's binary-only borrow of this block (FlatBatchAccess::
        // with_binary_rows) makes the walk classify without checking.
        const auto prepared = syndrome_detail::prepare_rows(
            detail::SyndromeRowsView{syndromes, syndrome_stride, shots,
                                     static_cast<size_t>(pcm_->check_count)},
            pcm_->check_count, owned_classification, &prevalidated_batch_);
        const auto rows = prepared.flat_view();
        syndromes = rows.data;
        syndrome_stride = rows.stride;
        classification = &owned_classification;
    }
    if (classification != nullptr && !classification->covers(shots)) {
        LDPC_THROW("batch classification does not cover the prepared input");
    }
    if (shots == 0) {
        batch_workers_.deactivate();
        return;
    }
    // One worker a core: two that share a core compete for its vector units and
    // its caches (decoders/core/detail/smt_worker_rule.hpp).
    const int requested_threads = detail::one_worker_a_core(resolve_thread_count(num_threads));
    const size_t bit_count = static_cast<size_t>(pcm_->bit_count);
    // Both modes stream their final rows into caller storage, so blocks serve
    // dynamic load balancing and lane-drain occupancy only.
    const int target = batch_workers_.target(shots, requested_threads);
    const size_t block = batch_block_size(shots, target, logical);
    const int threads =
        prepare_batch_scratch(requested_threads, shots, block);

    bpsimd::EngineArgs<T> args =
        logical ? logical_engine_args() : base_args();
    args.kernel_plan = &executor_.batch_plan(
        interframe_workspace_bytes(), bp_detail::native_batch_workers(shots, block, threads));
    args.syndromes = syndromes;
    args.syndrome_stride = syndrome_stride;
    args.syndromes_packed = packed;
    args.out = out;
    args.out_stride = out_width;
    args.iters_out = iters_out;
    args.converged_out = converged_out;
    if (posteriors) {
        args.posteriors_out = posteriors;
        args.posterior_stride = bit_count;
        args.posteriors_only_failed = posteriors_only_failed;
    }

    args.shot_is_nonzero = classification == nullptr ? nullptr : classification->flags();

    const auto scratch_at = [&](int tid) -> BatchScratch& {
        return batch_workers_[static_cast<size_t>(tid)];
    };
    const auto publish_diagnostics = [&]() noexcept {
        for (int tid = 0; tid < threads; ++tid) {
            const auto& diagnostics =
                batch_workers_[static_cast<size_t>(tid)].diagnostics;
            last_batch_nontrivial_shots_ +=
                diagnostics.nontrivial_shots;
            last_batch_native_vector_bytes_ = std::max(
                last_batch_native_vector_bytes_,
                diagnostics.native_vector_bytes);
        }
    };
    // A sub-width batch (runtime/call_shape.hpp). A batch of at most one
    // block is one claim, so one worker runs it and may use this owner's
    // single-shot workspaces: a claim that compacts below the crossover
    // decodes each shot on the object decode() runs. A call whose share per
    // worker is below the crossover is cut into those shares, each worker on
    // its slot's workspace. Any other batch keeps the engine for every claim.
    const auto run_claim_shot = [&](const bpsimd::EngineArgs<T>& active,
                                    int shot, int tid) {
        run_one_claim_shot(active, shot,
                           shots <= block ? scalar_ws_ : scratch_at(tid).shot_ws,
                           vertical_ws_);
    };
    const bp_detail::NativePerShotRoute<decltype(run_claim_shot)> per_shot{
        shots <= block || worker_share_per_shot(shots, target)
            ? per_shot_crossover()
            : 0,
        per_shot_vector_bytes(), run_claim_shot};
    try {
#ifdef LDPC_DIRECT_SIMD_POOL_TESTING
    const auto inject_failure = [&](size_t shot) {
        const auto signed_shot = static_cast<std::int64_t>(shot);
        return signed_shot == batch_test_failure_shot_ ||
               std::find(batch_test_failure_shots_.begin(),
                         batch_test_failure_shots_.end(),
                         signed_shot) != batch_test_failure_shots_.end();
    };
    bp_detail::run_native_batch_blocks(
        executor_, args, shots, block, threads,
        static_cast<const bp_detail::BpNativeAdoptionPolicy<T>*>(nullptr),
        scratch_at, bp_detail::NoNativeBatchRerun{}, inject_failure, nullptr,
        per_shot);
#else
    bp_detail::run_native_batch_blocks(
        executor_, args, shots, block, threads,
        static_cast<const bp_detail::BpNativeAdoptionPolicy<T>*>(nullptr),
        scratch_at, bp_detail::NoNativeBatchRerun{},
        bp_detail::NoNativeBatchInjection{}, nullptr, per_shot);
#endif
    } catch (...) {
        publish_diagnostics();
        throw;
    }
    publish_diagnostics();
}

template <typename T>
size_t BpSimdDecoder<T>::interframe_workspace_bytes() const noexcept {
    return bp_detail::native_interframe_workspace_bytes<T>(
        executor_.plan(), base_args());
}

// Both output modes stream their rows once into caller storage, so
// blocks are work partitions. Physical mode keeps the
// 512-shot block and 4096 cap for calls of 512 shots or more per worker and
// below that shares the call out a whole tile per claim. Logical mode keeps
// the 512-shot floor for one worker; several take the fewest whole waves of
// claims no larger than the lane-drain floor and no smaller than 128 shots
// unless one wave gives each worker at least half a tile
// (native_batch_block_size), up to the 4096-shot capacity that native
// retirement makes safe.
template <typename T>
size_t BpSimdDecoder<T>::batch_block_size(size_t shots,
                                          int threads,
                                          bool logical) const {
    if (worker_share_per_shot(shots, threads)) {
        return (shots + static_cast<size_t>(threads) - 1) /
               static_cast<size_t>(threads);
    }
    return bp_detail::native_batch_block_size<T>(
        executor_.plan(), shots, threads, logical, 0);
}

// Every worker's share of the call runs shot by shot on its own slot. The
// serial-vertical body's workspace is not a slot's, so it keeps one claim.
template <typename T>
bool BpSimdDecoder<T>::worker_share_per_shot(size_t shots, int threads) const {
    if (threads <= 1 || executor_.plan().is_vertical() || max_iterations_ <= 0) {
        return false;
    }
    const size_t workers = static_cast<size_t>(threads);
    return runtime::per_shot_route(
        (shots + workers - 1) / workers,
        std::min(per_shot_crossover(), runtime::kWorkerSharePerShotCrossover));
}

template <typename T>
bool BpSimdDecoder<T>::prepared_batch_per_shot_route(size_t shots,
                                                     int num_threads) const {
    const int workers = detail::one_worker_a_core(resolve_thread_count(num_threads));
    return prepared_per_shot_route(shots) ||
           worker_share_per_shot(shots, batch_workers_.target(shots, workers));
}

template <typename T>
int BpSimdDecoder<T>::prepare_batch_scratch(int thread_count,
                                            size_t shots,
                                            size_t id_block) {
    batch_workers_.deactivate();
    const int target = batch_workers_.target(shots, thread_count);
    const size_t workspace_bytes = interframe_workspace_bytes();
    // Grow retained existing scratch before publishing this call's active
    // prefix. A failed allocation therefore leaves active()==0.
    for (int slot = 0; slot < std::min(target, batch_workers_.constructed());
         ++slot) {
        auto& ws = batch_workers_[static_cast<size_t>(slot)];
        if (ws.ids.size() < id_block) {
            if (ws.ids.capacity() < kBatchScratchBlockCeiling) {
                ws.ids.reserve(kBatchScratchBlockCeiling);
            }
            ws.ids.resize(id_block);
        }
        ws.interframe.ensure(workspace_bytes);
    }
    return batch_workers_.activate(target, [&](int) {
        auto ws = std::make_unique<BatchScratch>();
        ws->ids.reserve(kBatchScratchBlockCeiling);
        ws->ids.resize(id_block);
        ws->interframe.ensure(workspace_bytes);
        return ws;
    });
}

template <typename T>
size_t BpSimdDecoder<T>::batch_worker_retained_bytes() const noexcept {
    return batch_workers_.retained_bytes();
}

template <typename T>
size_t BpSimdDecoder<T>::batch_worker_retained_byte_ceiling() const noexcept {
    const size_t block = kBatchScratchBlockCeiling;
    // A vector implementation may geometrically grow once before reaching
    // the fixed block cap, hence the factor two for its int storage.
    size_t per_slot = detail::retained_ceiling_mul(
        2 * sizeof(int), block);
    per_slot = detail::retained_ceiling_add(
        per_slot, interframe_workspace_bytes());
    const bp_detail::BpPlan& plan = executor_.plan();
    per_slot = detail::retained_ceiling_add(
        per_slot, bpsimd::ScalarWorkspace<T>::retained_byte_ceiling(
                      static_cast<size_t>(plan.bit_count()),
                      static_cast<size_t>(plan.check_count()),
                      static_cast<size_t>(plan.edge_count()),
                      static_cast<size_t>(plan.max_row_degree())));
    per_slot = detail::retained_ceiling_add(
        per_slot, sizeof(BatchScratch));
    return batch_workers_.total_retained_byte_ceiling(0, per_slot);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_DECODER_TPP
