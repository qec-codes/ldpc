// Test-only entry in ensemble_decoder.cu: use its actual anonymous workspace,
// joined finaliser and its failed shots' readers (the denominators and the
// per-bit pass). Cancelled payloads and successful shots' failure records
// stay unwritten for Compute Sanitizer initcheck.
#include <bit>
#include <iostream>
#include <numeric>

namespace ldpc {
namespace {
constexpr int finalizer_test_bits = 65;

template<class T>
__global__ void finalizer_test_payload(T* values, uint8_t* bytes,
                                       int cancelled, int winner, bool poison, bool failed,
                                       int nonfinite, T scale = T(1)) {
  const int member = int(blockIdx.x);
  if (member == cancelled && !poison) return;
  auto state = member_state(values, bytes, nullptr, nullptr, member,
                            finalizer_test_bits, finalizer_test_bits, 1,
                            static_cast<bp::RowSummary<T>*>(nullptr), nullptr, nullptr, nullptr);
  for (int b = int(threadIdx.x); b < finalizer_test_bits; b += int(blockDim.x)) {
    if (member == cancelled) {
      state.posterior[b] = std::numeric_limits<T>::quiet_NaN();
      state.hard[b] = 0xa5;
    } else if (failed) {
      state.posterior[b] = scale * (member ? (b == 64 ? T(-2) : T(4)) : (b == 64 ? T(4) : T(2)));
      state.hard[b] = member ? (b == 32 || b == 64) : (b == 0 || b == 1);
    } else {
      const bool set = member == winner ? (b == 0 || b == 32 || b == 64)
                                        : (b == 1 || b == 33 || b == 63);
      state.posterior[b] = set ? -2.0f : 1.0f;
      state.hard[b] = set;
    }
    state.c2b[b] = member == cancelled ? std::numeric_limits<T>::quiet_NaN() : T(0);
    // Both positions are unset in the affected candidate's hard vector.
    // A selected/sole invalid candidate exercises lane31, while a non-winner
    // exercises lane0 of the next tile: neither winner-only nor hard-support
    // validation is sufficient.
    const int invalid_bit = member == winner ? 63 : 64;
    if (member == nonfinite && b == invalid_bit)
      state.posterior[b] = std::numeric_limits<T>::infinity();
  }
}

template<class T> void finalizer_test_upload(gpu::Buffer<T>& device, const std::vector<T>& host) {
  device.upload(host.data(), host.size(), nullptr);
  gpu::check(cudaStreamSynchronize(nullptr), "finalizer test upload");
}
template<class T> std::vector<T> finalizer_test_read(const gpu::Buffer<T>& device, size_t count) {
  std::vector<T> host(count);
  device.download(host.data(), count, nullptr);
  gpu::check(cudaStreamSynchronize(nullptr), "finalizer test download");
  return host;
}
void finalizer_test_require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// The payload's failed rows (finalizer_test_payload: member 0's 2, 4 at bit 64;
// every other member's 4, -2 at bit 64; times a power of two, so every sum
// below is exact in any order) aggregated on the host by failure_value's rule,
// with the overflow form of the L2 denominator: a row whose squares leave
// double sums the squares of P / kL2OverflowScale and carries the root negated.
template<class T>
std::vector<T> finalizer_failure_reference(int aggregated, T scale) {
  constexpr int n = finalizer_test_bits;
  const auto entry = [&](int m, int b) { return scale * (m ? (b == 64 ? T(-2) : T(4)) : (b == 64 ? T(4) : T(2))); };
  double scales[gpu::kEnsembleMemberCap] = {};
  for (int m = 0; m < aggregated; ++m) {
    double squares = 0;
    for (int b = 0; b < n; ++b) {
      const T v = std::abs(entry(m, b));
      squares += double(v) * double(v);
    }
    double root = std::sqrt(squares);
    if (!std::isfinite(squares)) {
      double scaled = 0;
      for (int b = 0; b < n; ++b) {
        const double v = double(entry(m, b)) / ensemble_detail::kL2OverflowScale;
        scaled += v * v;
      }
      root = -std::sqrt(scaled);
    }
    scales[m] = root;
  }
  std::vector<T> out(n);
  for (int b = 0; b < n; ++b) {
    double sum = 0;
    for (int m = 0; m < aggregated; ++m)
      if (scales[m] > 0) sum += double(entry(m, b)) / scales[m];
      else if (scales[m] < 0) sum += double(entry(m, b)) / ensemble_detail::kL2OverflowScale / -scales[m];
    out[size_t(b)] = T(sum * (1.0 / double(aggregated)));
  }
  return out;
}
// A failed shot (`failed`) hands off its `failure_members` (members 0 and 1)
// through the join's own pass (`slices` 0, a wide launch) or a spread launch's
// readers over `slices` bit slices, its rows times `scale`. `winner_posterior`
// false (a repair pipeline exporting no posterior) leaves a winner's aggregate
// row unwritten and still publishes a failed shot's. `all_row`: the further
// rows run (failure_members is every member): the final first-two and the
// all-member rows, published beside the first-two aggregate
// (failure_record_count).
template<class T = float>
void finalizer_test_case(int members, int cancelled, bool integer, bool logical,
                         bool posterior, bool poison, bool failed = false,
                         int nonfinite = -1, bool late = false, int failure_members = 2,
                         int slices = 1, T scale = T(1), bool winner_posterior = true,
                         bool all_row = false) {
  constexpr int n = finalizer_test_bits, budget = 5;
  const int winner = cancelled == 0 ? 1 : 0;
  std::vector<int> columns(n);
  std::iota(columns.begin(), columns.end(), 0);
  const PCM matrix(1, n, {0, n}, columns);
  BpOptions<T> options;
  options.max_iterations = budget;
  BpDecoderGpu<T> owner(matrix, std::vector<T>(n, T(1)), options);
  gpu::Buffer<gpu::BpDevicePlan<T>> plans;
  finalizer_test_upload(plans, std::vector<gpu::BpDevicePlan<T>>(size_t(members), owner.device_plan()));
  gpu::Buffer<int> axes, prepared_rounds, iterations, selected, errors, logical_ptr, logical_ind;
  gpu::Buffer<uint8_t> prepared_done, target, output, success, bytes;
  gpu::Buffer<T> values, aggregate, all, final_two;
  gpu::Buffer<double> scores;
  gpu::Buffer<long long> fixed_scores, captured_scores;
  gpu::Buffer<gpu::WorkCount> work;
  gpu::Buffer<FailedRow<T>> failure;
  finalizer_test_upload(axes, std::vector<int>(size_t(members), 0));
  auto done = std::vector<uint8_t>(size_t(members), failed ? 0 : 1);
  auto rounds = std::vector<int>(size_t(members), failed ? budget : 2);
  if (!failed) { done[size_t(cancelled)] = late; rounds[size_t(cancelled)] = 4; }
  finalizer_test_upload(prepared_done, done);
  finalizer_test_upload(prepared_rounds, rounds);
  finalizer_test_upload(target, std::vector<uint8_t>{1});
  finalizer_test_upload(output, std::vector<uint8_t>(logical ? 2 : n, 0xa5));
  finalizer_test_upload(success, std::vector<uint8_t>{0xa5});
  finalizer_test_upload(iterations, std::vector<int>{-99});
  finalizer_test_upload(selected, std::vector<int>{-99});
  finalizer_test_upload(errors, std::vector<int>{0});
  finalizer_test_upload(work, std::vector<gpu::WorkCount>(gpu::WorkFieldCount, 0));
  finalizer_test_upload(captured_scores, std::vector<long long>(size_t(members), -99));
  finalizer_test_upload(aggregate, std::vector<T>(n, T(-999)));
  finalizer_test_upload(all, std::vector<T>(n, T(-999)));
  finalizer_test_upload(final_two, std::vector<T>(n, T(-999)));
  T* const all_rows = all_row && posterior ? all.data() : nullptr;
  T* const final_two_rows = all_rows ? final_two.data() : nullptr;
  const int records = failure_record_count(failure_members, all_rows != nullptr, false);
  finalizer_test_upload(logical_ptr, std::vector<int>{0, 3, 6});
  finalizer_test_upload(logical_ind, std::vector<int>{0, 32, 64, 1, 33, 63});
  // Equal-cardinality live supports cost 3 and 15, including bit64 beyond two
  // warp-sized tiles. Use the same fixed-point table builder as the owner.
  std::vector<double> costs(size_t(2 * n), 0.0);
  for (int b = 0; b < n; ++b) costs[size_t(n + b)] = b == 0 || b == 32 || b == 64 ? 1.0 : 5.0;
  finalizer_test_upload(scores, costs);
  const auto fixed = build_serial_ensemble_score_fixed_point(costs.data(), costs.data() + n, n);
  auto packed = fixed.delta;
  packed.push_back(fixed.base);
  finalizer_test_upload(fixed_scores, packed);
  values.reserve(size_t(members) * size_t(2 * n));
  bytes.reserve(size_t(members) * size_t(n)); // e > 8m: hard bytes only, no sign bytes
  failure.reserve(size_t(records)); // No success-only record is initialised, even in poison mode.
  finalizer_test_payload<<<members,128>>>(values.data(), bytes.data(),
                                         failed ? -1 : cancelled, winner, poison, failed, nonfinite, scale);
  gpu::check(cudaGetLastError(), "finalizer test payload");
  // A spread launch's readers as decode_device launches them after the join
  // where something reads the shot (the denominators, then the per-bit pass
  // for an aggregate), even on success: their selection guards return before
  // reading the unwritten records.
  const bool readers = slices && !unread_failure(posterior ? aggregate.data() : nullptr);
  ensemble_kernel<T,512,false,true><<<1,512>>>(
      plans.data(), axes.data(), members, 1, failure_members,
      scores.data(), target.data(), output.data(), posterior ? aggregate.data() : nullptr,
      success.data(), iterations.data(), selected.data(), values.data(), bytes.data(),
      nullptr, nullptr, nullptr, nullptr, errors.data(), nullptr, nullptr,
      logical ? logical_ptr.data() : nullptr, logical ? logical_ind.data() : nullptr,
      logical ? 2 : 0, prepared_done.data(), prepared_rounds.data(),
      integer ? fixed_scores.data() : nullptr, captured_scores.data(), work.data(),
      readers ? failure.data() : nullptr, nullptr, winner_posterior, nullptr, nullptr, nullptr, nullptr,
      all_rows, final_two_rows);
  gpu::check(cudaGetLastError(), "finalizer test join");
  if (readers) {
    failure_denominators<T><<<dim3(1, unsigned(records)), 32>>>(failure.data(), selected.data(), n,
                                                               records, errors.data());
    if (posterior)
      spread_failure_aggregate<T><<<dim3(1, unsigned(slices)), 128>>>(failure.data(), selected.data(), n,
          failure_members, records, 0, aggregate.data(), final_two_rows, all_rows, errors.data());
  }
  gpu::check(cudaGetLastError(), "finalizer test readers");
  // A failed shot raises exactly on a non-finite failure member; huge finite
  // rows publish finite aggregates (finalizer_failure_reference).
  const bool raises = failed ? nonfinite >= 0 && nonfinite < failure_members
      : nonfinite >= 0 && nonfinite != cancelled;
  finalizer_test_require(finalizer_test_read(errors, 1)[0] == int(raises),
                         "finalizer must raise on exactly the non-finite admitted candidates and failure members");
  if (raises) return; // The existing owner error path rejects this publication.
  finalizer_test_require(finalizer_test_read(success, 1)[0] == (failed ? 0 : 1), "finalizer success");
  finalizer_test_require(finalizer_test_read(selected, 1)[0] == (failed ? -1 : winner), "finalizer winner");
  finalizer_test_require(finalizer_test_read(iterations, 1)[0] == (failed ? budget : 2), "finalizer cutoff");
  const auto counts = finalizer_test_read(work, gpu::WorkFieldCount);
  finalizer_test_require(counts[gpu::ExecutedMemberRounds] == (failed ? members * budget : 4 + (members - 1) * 2) &&
                         counts[gpu::PublishedMemberRounds] == (failed ? members * budget : members * 2) &&
                         counts[gpu::AdmittedCandidates] == (failed ? 0 : members - 1) &&
                         counts[gpu::PublishedShotRounds] == (failed ? budget : 2), "entered versus clipped finalizer work");
  const auto captured = finalizer_test_read(captured_scores, size_t(members));
  const auto missing = integer ? std::numeric_limits<long long>::max()
                               : std::bit_cast<long long>(std::numeric_limits<double>::infinity());
  for (int m = 0; m < members; ++m) {
    long long expected = missing;
    if (!failed && m != cancelled) {
      if (members == 2) expected = 0; // One live candidate needs no scoring read.
      else if (integer) {
        const int lo = m == winner ? 0 : 1, mid = m == winner ? 32 : 33, hi = m == winner ? 64 : 63;
        expected = fixed.base + fixed.delta[size_t(lo)] + fixed.delta[size_t(mid)] + fixed.delta[size_t(hi)];
      } else expected = std::bit_cast<long long>(m == winner ? 3.0 : 15.0);
    }
    finalizer_test_require(captured[size_t(m)] == expected, "cancelled score sentinel or live score");
  }
  std::vector<uint8_t> expected_output(logical ? 2 : n, 0);
  if (!failed) {
    if (logical) expected_output[0] = 1;
    else for (int b : {0, 32, 64}) expected_output[size_t(b)] = 1;
  } else {
    // Member0's even-parity support differs physically and logically from
    // member1's, so the fallback cannot pass by publishing the other row.
    expected_output[0] = expected_output[1] = 1;
  }
  finalizer_test_require(finalizer_test_read(output, expected_output.size()) == expected_output,
                         "selected physical/logical correction or failed member0 fallback");
  std::vector<T> published(n, T(-999));
  if (posterior && !failed && winner_posterior)
    for (int b = 0; b < n; ++b) published[size_t(b)] = b == 0 || b == 32 || b == 64 ? T(-2) : T(1);
  if (failed && posterior) published = finalizer_failure_reference(std::min(failure_members, 2), scale);
  finalizer_test_require(finalizer_test_read(aggregate, n) == published,
                         "selected posterior, or a failed shot's aggregate");
  // The further rows: members 0 and 1's and every member's final rows under the
  // same mean, written for a failed shot only.
  if (all_rows) {
    finalizer_test_require(finalizer_test_read(all, n) == (failed ? finalizer_failure_reference(members, scale)
                                                                    : std::vector<T>(n, T(-999))),
                           "a failed shot's all-member row");
    finalizer_test_require(finalizer_test_read(final_two, n) == (failed ? finalizer_failure_reference(2, scale)
                                                                          : std::vector<T>(n, T(-999))),
                           "a failed shot's final first-two row");
  }
}
// Failed shots, both regimes, a non-finite member inside and outside the
// failure members, and huge rows (finalizer_test_case).
template<class T> int finalizer_failure_cases() {
  int cases = 0;
  for (int members : {2, 3})
    for (bool posterior : {false, true}) for (int slices : {0, 1, 2}) {
      if (!posterior && slices > 1) continue;
      for (int nonfinite : {-1, 0, 1, members - 1, -2}) {
        const T scale = nonfinite == -2 ? std::ldexp(T(1), std::numeric_limits<T>::max_exponent - 5) : T(1);
        finalizer_test_case<T>(members, -1, false, false, posterior, false, true, std::max(nonfinite, -1), false,
                               2, slices, scale);
        ++cases;
        // Above two members the further rows read every member's final row.
        if (members > 2 && posterior) {
          finalizer_test_case<T>(members, -1, false, false, posterior, false, true, std::max(nonfinite, -1), false,
                                 members, slices, scale, true, true);
          ++cases;
        }
      }
    }
  return cases;
}
int run_ensemble_finalizer_test() {
  // The candidate teams' gate on the host: both paths publish the same bytes,
  // so only the predicate shows its boundary, at the 16 and 32 warps of the
  // one-shot joins, and with no live candidate.
  using ensemble_gpu_detail::candidate_teams;
  finalizer_test_require(candidate_teams(16, 8, 8) && candidate_teams(32, 16, 16),
                         "candidate teams where the block has two warps a member");
  finalizer_test_require(!candidate_teams(16, 9, 1) && !candidate_teams(32, 17, 1),
                         "no candidate teams below two warps a member");
  finalizer_test_require(!candidate_teams(16, 2, 0), "no candidate teams without a live candidate");
  int cases = 5 + finalizer_failure_cases<float>() + finalizer_failure_cases<double>();
  for (int members : {2, 3}) for (int cancelled = 0; cancelled < members; ++cancelled)
    for (bool integer : {false, true}) for (bool logical : {false, true})
      for (bool posterior : {false, true}) for (bool poison : {false, true}) {
        finalizer_test_case(members, cancelled, integer, logical, posterior, poison);
        ++cases;
      }
  for (bool integer : {false, true}) for (bool logical : {false, true}) {
    finalizer_test_case(2, -1, integer, logical, true, false, true);
    ++cases;
  }
  // winner_posterior false: a winner's aggregate row stays unwritten; a failed
  // shot's aggregate is published through the join's pass and the spread readers.
  for (bool integer : {false, true}) for (bool logical : {false, true}) {
    finalizer_test_case(2, 0, integer, logical, true, false, false, -1, false, 2, 1, 1.0f, false);
    for (int slices : {0, 1})
      finalizer_test_case(2, -1, integer, logical, true, false, true, -1, false, 2, slices, 1.0f, false);
    cases += 3;
  }
  const auto finite_cases = [&]<class T>() {
    for (bool integer : {false, true}) for (bool logical : {false, true})
      for (bool posterior : {false, true}) {
      // Sole candidate, selected candidate, non-winning candidate and a
      // proven-but-late candidate excluded by the canonical K1 cutoff. The
      // late candidate of two leaves one live: its survivor is not scored.
      finalizer_test_case<T>(2, 1, integer, logical, posterior, true, false, 0);
      finalizer_test_case<T>(2, 1, integer, logical, posterior, true, false, -1, true);
      finalizer_test_case<T>(3, 2, integer, logical, posterior, true, false, 0);
      finalizer_test_case<T>(3, 2, integer, logical, posterior, true, false, 1);
      finalizer_test_case<T>(3, 2, integer, logical, posterior, true, false, 2, true);
      cases += 5;
      }
  };
  finite_cases.template operator()<float>();
  finite_cases.template operator()<double>();
  const auto wide_finite_cases = [&]<class T>() {
    // The finaliser has sixteen physical warps. Check the last candidate
    // after each warp strides beyond its first member, including the M32
    // boundary and the largest supported cohort, and both sides of the
    // candidate teams' gate (eight members teamed, nine not). Late payloads
    // stay unread.
    for (int members : {8, 9, 32, 33, 128}) for (bool integer : {false, true}) {
      finalizer_test_case<T>(members, members - 2, integer, true, false,
                             true, false, members - 1);
      finalizer_test_case<T>(members, members - 1, integer, true, false,
                             true, false, members - 1, true);
      cases += 2;
    }
  };
  wide_finite_cases.template operator()<float>();
  wide_finite_cases.template operator()<double>();
  std::cout << cases << " real finalizer/spread cases; admitted posteriors and failure rows checked, cancelled payload and success records unread\n";
  return 0;
}
} // namespace
} // namespace ldpc

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
  try { return ldpc::run_ensemble_finalizer_test(); }
  catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
