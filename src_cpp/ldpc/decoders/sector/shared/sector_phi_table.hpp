// shared/sector_phi_table.hpp
//
// The exact interface rule on integer codes. An int8 path keeps its priors,
// cavities and messages between the sectors in the codes of its own format and
// combines them through two small tables, Phi and Inv, in place of the function
// phi (SectorPhiTable). An int16 path does the same over SectorPhiTable16,
// unless sector_int16_codes (sector_options.hpp) keeps its interface in float.
//
// The tables are built once, on the host, in double precision with
// round-to-nearest-even whatever the caller's rounding mode. A device holds a
// copy and reads it through the same `inv`.
//
// A backend reads `phi`, `inv_base` and `inv_step` (and `inv_packed` when
// `packed`) as laid out here. `inv_packed` and `phi_planes` come after the
// fields that a device reads. A new rule adds its first-cycle table to the
// builder.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_PHI_TABLE_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_PHI_TABLE_HPP

#include "sector_numerics.hpp"
#include "sector_quantization.hpp"
#include "../../../core/error.hpp"
#include "../../../core/platform.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc {
class SectorModel;
}

namespace ldpc::sector_detail {

// The int8 tables, for f fraction bits and the cap code C = min(Q_f(llr_cap),
// 127). The priors are lambda_q = Q_C(lambda), the cavities m_q =
// sat_C(lambda_q + n_q), and the publications n_q are codes.
//
// - Phi[k] = rne(phi(k 2^-f) 2^F) for k = 1..127, and Phi[0] = 0: a zero member
//   is counted, never summed. F is the largest value with Phi[1] <= 65535 (16,
//   15, 14, 14 at f = 0..3).
// - Inv(s) = min(rne(phi(s 2^-F) 2^f), C) and Inv(0) = C, over every reachable
//   sum s in [0, max_group Phi[1]]. The table is indexed by the bucket of s: s
//   itself below 8, else its exponent and the three bits below its leading one.
//   One compare with the bucket's step corrects the value. Inv is monotone, so
//   one step is exact when the two ends of a bucket differ by at most one code,
//   which holds for f <= 3.
// - `packed`: every reachable sum lies below kNoStep = 2^24 - 1. Each bucket
//   then also holds the word step << 8 | base, with the step kNoStep where the
//   bucket has none, so that a vector reader gathers once a lane.
//
// A device takes the exponent from __clz after the buckets s < 8, so s = 0
// never reaches it.
struct SectorPhiTable {
    static constexpr int kBuckets = 240;  // s < 2^32: 8 exact + 29 exponents x 8
    int f = 0, F = 0, C = 0;
    std::int32_t domain = 0;              // max_group * Phi[1]
    std::uint16_t phi[128] = {};
    std::uint8_t inv_base[kBuckets] = {};
    std::int32_t inv_step[kBuckets] = {};  // first s of the bucket at inv_base - 1
    static constexpr std::uint32_t kNoStep = (1U << 24) - 1;
    std::uint32_t inv_packed[kBuckets] = {};  // min(inv_step, kNoStep) << 8 | inv_base, when packed
    bool packed = false;                      // domain < kNoStep
    std::uint8_t phi_planes[2][128] = {};     // the low and high bytes of phi (NEON's table lookups)

    LDPC_HOST_DEVICE static int bucket(std::uint32_t s) noexcept {
        if (s < 8U) return static_cast<int>(s);
#if defined(__CUDA_ARCH__)
        const int e = 31 - __clz(static_cast<int>(s));
#else
        const int e = 31 - std::countl_zero(s);
#endif
        return 8 * (e - 2) + static_cast<int>((s >> (e - 3)) & 7U);
    }
    LDPC_HOST_DEVICE int inv(std::int32_t s) const noexcept {
        const int b = bucket(static_cast<std::uint32_t>(s));
        return inv_base[b] - (s >= inv_step[b] ? 1 : 0);
    }
    // The evaluations the tables are built from and tested against.
    static std::uint32_t phi_ref(int k, int f, int F) noexcept {
        const double y = phi_of<double>(std::ldexp(static_cast<double>(k), -f));
        return static_cast<std::uint32_t>(std::nearbyint(std::ldexp(y, F)));
    }
    int inv_ref(std::int32_t s) const noexcept {
        if (s == 0) return C;
        const double y = std::ldexp(phi_of<double>(std::ldexp(static_cast<double>(s), -F)), f);
        return y >= static_cast<double>(C) ? C : static_cast<int>(std::nearbyint(y));
    }
};

// libm and std::nearbyint in FE_TONEAREST, the caller's mode restored on every exit
struct NearestEvenScope {
    int mode = std::fegetround();
    NearestEvenScope() { std::fesetround(FE_TONEAREST); }
    ~NearestEvenScope() { std::fesetround(mode); }
    NearestEvenScope(const NearestEvenScope&) = delete;
    NearestEvenScope& operator=(const NearestEvenScope&) = delete;
};

struct InvBucketEntry {
    int base = 0;
    std::int32_t step = std::numeric_limits<std::int32_t>::max();
};

template <class Table>
inline InvBucketEntry bucket_base_and_step(const Table& t, std::int64_t lo,
                                           std::int64_t hi, const char* err) {
    hi = std::min<std::int64_t>(hi, t.domain);
    const int base = t.inv_ref(static_cast<std::int32_t>(lo));
    const int end = t.inv_ref(static_cast<std::int32_t>(hi));
    if (base - end > 1) LDPC_THROW(err);
    if (base == end) return {base, std::numeric_limits<std::int32_t>::max()};
    std::int64_t a = lo, z = hi;  // the smallest s in (lo, hi] with Inv(s) = base - 1
    while (a + 1 < z) {
        const std::int64_t mid = (a + z) / 2;
        (t.inv_ref(static_cast<std::int32_t>(mid)) == base ? a : z) = mid;
    }
    return {base, static_cast<std::int32_t>(z)};
}

inline SectorPhiTable make_sector_phi_table(int f, int cap_code, int max_group) {
    if (f < 0 || f > 3 || cap_code < 1 || cap_code > 127)
        LDPC_THROW("sector: the i8 interface table needs message_frac_bits in [0, 3] and a cap code in [1, 127]");
    const NearestEvenScope nearest_even;
    SectorPhiTable t;
    t.f = f;
    t.C = cap_code;
    t.F = 24;
    while (SectorPhiTable::phi_ref(1, f, t.F) > 65535U) --t.F;
    for (int k = 1; k < 128; ++k) t.phi[k] = static_cast<std::uint16_t>(SectorPhiTable::phi_ref(k, f, t.F));
    // The publication's suffix sums the evidence and every member: (max_group + 1) Phi[1] stays in int32.
    const std::int64_t group = std::max(max_group, 1);
    if ((group + 1) * t.phi[1] > std::numeric_limits<std::int32_t>::max())
        LDPC_THROW("sector: the i8 interface table needs (max_group + 1) * Phi[1] within int32");
    const std::int64_t domain = group * t.phi[1];
    t.domain = static_cast<std::int32_t>(domain);
    for (int b = 0; b < SectorPhiTable::kBuckets; ++b) {
        std::int64_t lo = b, hi = b;
        if (b >= 8) {
            const int e = b / 8 + 2;
            lo = static_cast<std::int64_t>(8 + b % 8) << (e - 3);
            hi = lo + (std::int64_t{1} << (e - 3)) - 1;
        }
        t.inv_step[b] = std::numeric_limits<std::int32_t>::max();
        if (lo > t.domain) continue;  // unreachable: base 0, never stepped
        const InvBucketEntry entry = bucket_base_and_step(
            t, lo, hi, "sector: the i8 interface table needs one Inv step per bucket");
        t.inv_base[b] = static_cast<std::uint8_t>(entry.base);
        t.inv_step[b] = entry.step;
    }
    for (int k = 0; k < 128; ++k) {
        t.phi_planes[0][k] = static_cast<std::uint8_t>(t.phi[k] & 0xFFU);
        t.phi_planes[1][k] = static_cast<std::uint8_t>(t.phi[k] >> 8);
    }
    t.packed = t.domain < static_cast<std::int32_t>(SectorPhiTable::kNoStep);
    if (t.packed)
        for (int b = 0; b < SectorPhiTable::kBuckets; ++b)
            t.inv_packed[b] = (std::min(static_cast<std::uint32_t>(t.inv_step[b]), SectorPhiTable::kNoStep) << 8) |
                             std::uint32_t{t.inv_base[b]};
    return t;
}

// The int16 interface in the codes of an int16 path's own format
// (sector_int16_codes, sector_options.hpp; f in [5, 8], cap code C =
// Q_f(llr_cap)), the same rule
// at a wider grid: Phi[k] = rne(phi(k 2^-f) 2^F) for k = 0..C (u32, Phi[0] =
// 0), F the largest scale with (max_group + 1) Phi[1] < 2^31; Inv(s) =
// min(rne(phi(s 2^-F) 2^f), C), Inv(0) = C, over every reachable sum, from
// the bucket of s (s itself below 2^B, else its exponent and the B = f bits
// below its leading one). The builder verifies that the base and a single
// downward step describe each bucket exactly. Both representations use
// this same step. Built on the host in nearest-even rounding.
struct SectorPhiTable16 {
    int f = 0, F = 0, C = 0, B = 0;
    std::int32_t domain = 0;                 // max_group * Phi[1]
    static constexpr bool packed = false;    // (the i8 table's packed word has no int16 form)
    std::vector<std::uint32_t> phi;          // [C + 1]
    // [buckets up to the domain's][2]: the bucket's base Inv, then its step
    // (the first s of the bucket at base - 1)
    std::vector<std::int32_t> inv_entry;
    // For a bucket of width w, r is the sum just before the step,
    // or the full bucket end if no step lies in the reachable domain.
    // The word base*w + r gives Inv(s) = (word - s) >> log2(w). The
    // difference r - s lies strictly between -w and w and can be negative
    // only for a positive base. For w > 1, lo >= w * 2^f and phi(x) < 2/x.
    // With F <= 30 the rounded base is at most the integer 2^31 / w.
    // A unit bucket has base <= C, and r <= INT32_MAX throughout.
    std::vector<std::uint32_t> inv_word;
    std::vector<std::int32_t> reach;         // [C + 1]: the largest sum whose Inv is the index or more
    // Always inlined: the per-ISA sector objects call these, and an
    // out-of-line copy there would be an ISA-flagged COMDAT body the baseline
    // callers could be linked to (decoders/isa_neutral_std.hpp).
    LDPC_ALWAYS_INLINE int bucket(std::uint32_t s) const noexcept {
        if (s < (1U << B)) return static_cast<int>(s);
        const int e = 31 - std::countl_zero(s);
        return ((e - B + 1) << B) + static_cast<int>((s >> (e - B)) & ((1U << B) - 1U));
    }
    LDPC_ALWAYS_INLINE int inv(std::int32_t s) const noexcept {
        const auto b = 2U * static_cast<std::size_t>(bucket(static_cast<std::uint32_t>(s)));
        return inv_entry[b] - (s >= inv_entry[b + 1U] ? 1 : 0);
    }
    int inv_ref(std::int32_t s) const noexcept {
        if (s == 0) return C;
        const double y = std::ldexp(phi_of<double>(std::ldexp(static_cast<double>(s), -F)), f);
        return y >= static_cast<double>(C) ? C : static_cast<int>(std::nearbyint(y));
    }
};

inline SectorPhiTable16 make_sector_phi_table16(int f, int cap_code, int max_group) {
    if (f < 5 || f > 8 || cap_code < 1 || cap_code > 32767)
        LDPC_THROW("sector: the int16 interface table needs message_frac_bits in [5, 8] and a cap code in [1, 32767]");
    const NearestEvenScope nearest_even;
    SectorPhiTable16 t;
    t.f = t.B = f;
    t.C = cap_code;
    const std::int64_t group = std::max(max_group, 1);
    // (in double: Phi[1] at a too-large scale does not fit the u32 reference)
    const double phi1 = phi_of<double>(std::ldexp(1.0, -f));
    t.F = 30;
    while (static_cast<double>(group + 1) * std::nearbyint(std::ldexp(phi1, t.F)) >= std::ldexp(1.0, 31)) --t.F;
    t.phi.assign(static_cast<std::size_t>(cap_code) + 1U, 0U);
    for (int k = 1; k <= cap_code; ++k) t.phi[static_cast<std::size_t>(k)] = SectorPhiTable::phi_ref(k, f, t.F);
    t.domain = static_cast<std::int32_t>(group * t.phi[1]);
    const int buckets = t.bucket(static_cast<std::uint32_t>(t.domain)) + 1;
    t.inv_entry.resize(2U * static_cast<std::size_t>(buckets));
    t.inv_word.resize(static_cast<std::size_t>(buckets));
    t.reach.assign(static_cast<std::size_t>(cap_code) + 1U, 0);
    for (int b = 0; b < buckets; ++b) {
        std::int64_t lo = b, hi = b;
        if (b >= (1 << f)) {
            const int e = (b >> f) + f - 1;
            lo = static_cast<std::int64_t>((1 << f) + (b & ((1 << f) - 1))) << (e - f);
            hi = lo + (std::int64_t{1} << (e - f)) - 1;
        }
        const InvBucketEntry entry = bucket_base_and_step(
            t, lo, hi,
            "sector: the int16 interface table needs one Inv step per bucket, which this message_frac_bits "
            "does not give");
        const auto index = static_cast<std::size_t>(b);
        t.inv_entry[2U * index] = entry.base;
        t.inv_entry[2U * index + 1U] = entry.step;
        const auto last = entry.step == std::numeric_limits<std::int32_t>::max() ? hi : entry.step - 1;
        t.inv_word[index] = static_cast<std::uint32_t>(entry.base * (hi - lo + 1) + last);
        t.reach[static_cast<std::size_t>(entry.base)] = std::min(static_cast<std::int32_t>(last), t.domain);
        if (last < hi) t.reach[static_cast<std::size_t>(entry.base) - 1U] = static_cast<std::int32_t>(std::min<std::int64_t>(hi, t.domain));
    }
    for (std::size_t m = t.reach.size() - 1U; m-- > 0;) t.reach[m] = std::max(t.reach[m], t.reach[m + 1U]);
    return t;
}

// The code table of a code type: the i8 table for int8 codes, the int16
// table for int16 codes.
template <typename Q>
using SectorCodeTable = std::conditional_t<std::is_same_v<Q, std::int16_t>, SectorPhiTable16, SectorPhiTable>;
inline SectorPhiTable make_code_table(const Quantization<std::int8_t>& q, int max_group) {
    return make_sector_phi_table(q.frac_bits, q.cap, max_group);
}
inline SectorPhiTable16 make_code_table(const Quantization<std::int16_t>& q, int max_group) {
    return make_sector_phi_table16(q.frac_bits, q.cap, max_group);
}

// One i8 format's interface: its table, the physical priors as codes and,
// per sector, the cycle-0 tables. Per parent, the exclusion of the other
// members of its group: the exact rule's Phi sum, with bit 0 of `negative` the parity of
// their strict signs and bit 1 a zero among them; the min-sum rule's minimum
// magnitude (the code type's maximum for a singleton) and the parity of their
// nonpositive signs. An int16 format's is the same over int16 codes and the
// int16 table.
//
// The first cycle reads every cavity as lambda_q, so a member's message without
// itself is a construction table too. A marginal visit installs Q_f(alpha0) of
// its path's own floating marginal. The single-shot tables of the vector
// objects run the rule with groups in the lanes and keep a deferred full
// first-cycle publication as one message a class (sector_code_lanes.hpp).
template <typename Q>
struct BasicCodeInterface {
    SectorCodeTable<Q> table;
    std::vector<Q> lambda;
    // For the initial threshold with positive priors, E below this value can supply more than
    // half a member's prior. One comparison screens all the group's members.
    std::vector<Q> half_prior_limit[2];
    // The largest message evidence of each code can publish: max(k, Inv(Phi[k])), a singleton's message being k,
    // and zero for silent evidence.
    std::vector<std::int32_t> message_bound;
    int exact_bound = 0;  // the first code whose bound is not itself (the cap code + 1: none)
    // The place of each prior code -cap..cap among them all, ordered by Phi of the magnitude, the largest first, and
    // then by the code: the order of a group's members in initial_order.
    std::vector<std::int32_t> code_rank;
    std::vector<Q> excl_mag[2];
    std::vector<std::int32_t> excl_phi[2];
    std::vector<std::uint8_t> negative[2];
    // The exact rule's members of each group (the sector's group_parent_ptr ranges) ordered by excl_phi, equal
    // exclusions adjacent: the multi-lane cycle-0 publication evaluates one inverse per run of equal exclusions
    // and writes each member's own row, so the order of a group's members changes no byte. Equal exclusions are
    // ordered by prior, so with positive priors a group's priors ascend: the initial threshold reads each member's
    // prior and group in the other sector (none: that sector's column count, where a row of evidence holds a 0) in
    // this order, and leaves a group at the first prior its bound cannot reach. Both rows have kMemberPad more entries.
    static constexpr std::size_t kMemberPad = 16;
    std::vector<int> initial_order[2];
    std::vector<Q> initial_prior[2];
    std::vector<int> initial_other[2];
    // The same order as runs: group a's runs of equal exclusions are [initial_run_ptr[a], initial_run_ptr[a + 1]),
    // each with its exclusion (initial_run_phi) and that exclusion's inverse alone (initial_run_inv = Inv(excl),
    // the magnitude where the evidence's Phi is zero), and each member of initial_order names the row of its
    // group's publication it receives (initial_row): 0, the zero row, where one of the others is zero (bit 1 of
    // `negative`), else 1 + 2 * (its run within the group) + (bit 0 of `negative`), the run's inverse under the
    // evidence's sign or its negative. A publication that fills the rows once a run then copies one a member.
    std::vector<int> initial_run_ptr[2];
    std::vector<std::int32_t> initial_run_phi[2];
    std::vector<std::int32_t> initial_run_inv[2];
    std::vector<std::int32_t> initial_row[2];
};
using SectorCodeInterface = BasicCodeInterface<std::int8_t>;

// The numbers of `code` that follow from the priors of `model`, written in place: all but `table`, `message_bound`,
// `exact_bound` and `code_rank`. `minsum` names the rule whose exclusions they are. For an int8 and an int16 code.
template <typename Q>
void set_code_priors(const SectorModel& model, const Quantization<Q>& q, bool minsum, BasicCodeInterface<Q>& code);

// One format's interface on `model`, whose largest group sizes the table.
template <typename Model, typename Q>
BasicCodeInterface<Q> make_sector_code_interface(const Model& model, const Quantization<Q>& q, bool minsum) {
    BasicCodeInterface<Q> code;
    code.table = make_code_table(q, model.census().max_group_size);
    const auto& t = code.table;
    code.message_bound.push_back(0);
    for (int k = 1; k <= q.cap; ++k)
        code.message_bound.push_back(std::max(k, t.inv(static_cast<std::int32_t>(t.phi[static_cast<std::size_t>(k)]))));
    while (code.exact_bound <= q.cap && code.message_bound[static_cast<std::size_t>(code.exact_bound)] == code.exact_bound)
        ++code.exact_bound;
    // Phi decreases with magnitude and Inv decreases with its argument, including after rounding.
    // Thus message_bound is nondecreasing and starts at zero.
    assert(std::is_sorted(code.message_bound.begin(), code.message_bound.end()));
    // Phi decreases with a magnitude above 0, so equal values lie side by side: each run of them gives its negative
    // codes, then its positive ones, and 0, whose Phi is 0, stands between those of the run at 0 or alone at the end.
    code.code_rank.resize(2 * static_cast<std::size_t>(q.cap) + 1);
    std::int32_t rank = 0;
    const auto place = [&](int k) { code.code_rank[static_cast<std::size_t>(q.cap + k)] = rank++; };
    const auto phi = [&](int k) { return t.phi[static_cast<std::size_t>(k)]; };
    for (int first = 1, last = 1; first <= q.cap; first = last) {
        while (last <= q.cap && phi(last) == phi(first)) ++last;
        for (int k = last - 1; k >= first; --k) place(-k);
        if (phi(first) == 0) place(0);
        for (int k = first; k < last; ++k) place(k);
    }
    if (q.cap == 0 || phi(q.cap) != 0) place(0);
    set_code_priors(model, q, minsum, code);
    return code;
}

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_PHI_TABLE_HPP
