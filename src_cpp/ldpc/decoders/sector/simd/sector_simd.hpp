// simd/sector_simd.hpp
//
// The boundary between the sector decoder and its CPU kernels: the argument
// records and the table of functions that `select_sector_kernels()` returns. No
// intrinsic type crosses it, and the decoder names no instruction set.
//
// - A lane is one shot. Every array is laid out [slot][W], where W is the width
//   of the kernel: 1 scalar, 4 NEON, 8 AVX2, 16 AVX-512 (for float64, 4 AVX2
//   and 2 NEON).
// - The kernels are in sector_kernels.inc, compiled once for each instruction
//   set.
// - `backend_cap` and the process-wide LDPC_SIMD_BACKEND are upper bounds,
//   never requests. The answer is the widest table in this build that the CPU,
//   the operating system and both bounds admit.
// - `force_lane_width` is for tests.

#ifndef LDPC_DECODERS_SECTOR_SIMD_SECTOR_SIMD_HPP
#define LDPC_DECODERS_SECTOR_SIMD_SECTOR_SIMD_HPP

#include "../../../runtime/backend_registry.hpp"
#include "../sector_quiet_exchange.hpp"
#include "../shared/sector_joint_tables.hpp"
#include "../shared/sector_phi_table.hpp"
#include "../shared/sector_quantization.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ldpc {
namespace sector_simd {

// A partial vector at the end of the last CSR row can advance a full
// register beyond the final int edge index. Only live offsets index the row.
using EdgeCursor = std::int64_t;

// History and check intervals use one-based iteration numbers. Test the budget
// before incrementing so the last number can be INT_MAX.
static constexpr bool next_iteration(int& number, int budget) noexcept {
    if (number >= budget) return false;
    ++number;
    return true;
}

// Immutable geometry of one sector (borrowed from SectorGraph).
struct Geometry {
    int rows = 0;
    int columns = 0;
    int edges = 0;
    int max_col_degree = 0;
    const int* csr_ptr = nullptr;
    const int* csr_ind = nullptr;
    const int* csc_ptr = nullptr;
    const int* csc_row = nullptr;
    const int* csc_edge = nullptr;
    // Optional one-lane int16 check when one word holds all local rows.
    const std::uint64_t* packed_columns = nullptr;
    std::uint64_t packed_syndrome = 0;
    // The local check on a posterior in another order: the column at each place (null: the columns' own order).
    const std::uint16_t* column_at = nullptr;
};

// The local min-sum transform, in this order: offset (floored at
// +0), normalisation, sign, optional clamp, then the family ceiling `cap`.
// `default_transform` is the exact identity predicate offset == 0 &&
// normalisation == 1 && clamp == 0, so the default route issues only the
// ceiling min.
template <typename T>
struct Transform {
    T offset = T(0);
    T normalization = T(1);
    T clamp = T(0);
    T cap = T(30);
    bool default_transform = true;
    std::int16_t normalization_q15 = 0; // integer local state only
    T storage_cap = std::numeric_limits<T>::max();
};

// One sector's lane state. Every pointer addresses [slot][W] storage owned
// by the decoder's workspace; `W` is the kernel width the workspace was
// sized for and must equal the selected kernel's width.
template <typename T>
struct SectorTile {
    T* posterior = nullptr;             // [columns][W]
    T* messages = nullptr;              // [edges][W]    check -> bit
    const std::uint16_t* syndrome = nullptr;  // [rows] lane bitmask
    // the width-1 row lanes only (sector_row_lanes.inc): the integer visit's
    // int32-staged posterior and scratch for one row (gathered posteriors or widened
    // differences). Without them the scalar body runs.
    std::int32_t* posterior32 = nullptr;  // [columns] plus [edges] and seven with LocalVisitArgs::posterior_links
    std::int32_t* row_stash = nullptr;    // [max_row_degree rounded up to 16]
    // width 1: `syndrome` as one byte a row, the targets of the local check's
    // fold; null selects the gathered check
    const std::uint8_t* syndrome_bytes = nullptr;  // [rows]
};

// The round-minimum plane of a width-1 integer visit (decoders/core/llr_history.hpp's rule on codes), folded
// from the visit's staged posterior after a completed iteration: the first copies, a later one keeps the smaller code.
// Codes order as their dequantised values, so the plane is the code of the physical plane.
template <typename Q, typename Word>
inline void fold_staged_history(Q* history, const Word* posterior, int columns, bool first) noexcept {
    for (int c = 0; c < columns; ++c) {
        const Q p = static_cast<Q>(posterior[c]);
        history[c] = first || p < history[c] ? p : history[c];
    }
}

// The rows a one-lane horizontal iteration runs between two readings of a path team's settled test (LocalVisitArgs::
// stop): a row of a sector is some twenty edges, so sixteen rows are a fraction of a microsecond, where a whole
// iteration of a distance-9 sector is several. A power of two.
inline constexpr int kSettledTestRows = 16;

// The group members in a slice of a code pass, between two readings of the same test (GroupArgs::stop). The code
// interface's aggregate and its publications are passes over every member of a sector's groups, several
// microseconds on a distance-9 sector; 512 members are a fraction of one.
inline constexpr int kSettledTestMembers = 512;

// One local visit: `iterations` iterations of the bound min-sum body (one of the three
// axis entries of Kernels) over the active lanes, with the optional local
// syndrome check every `check_interval` iterations. The axis is not an argument:
// it selects the body, once, at construction.
template <typename T>
struct LocalVisitArgs {
    Geometry geo;
    SectorTile<T> tile;
    Transform<T> tf;
    const int* order = nullptr;     // row order (horizontal) / column order (vertical)
    int iterations = 1;
    int check_interval = 0;         // 0 = fixed budget, no local check
    std::uint32_t active_mask = 0;  // lanes to update (bit i = lane i)
    T* history = nullptr;           // [columns][W] round-minimum plane folded per completed iteration (null: off)
    // outputs
    std::uint32_t satisfied_mask = 0;  // lanes found locally satisfied at a check
    int iterations_executed = 0;
    std::uint64_t active_lane_iterations = 0;
    // A path-team path's settled test (null: none), read after each iteration, every 64 columns of a vertical iteration
    // and every kSettledTestRows rows of a one-lane horizontal one: once it holds the visit ends and `stopped` is
    // set, and the path is abandoned unread.
    bool (*stop)(const void*) noexcept = nullptr;
    const void* stop_context = nullptr;
    bool stopped = false;
    // Scratch of the flooding body, [columns][W] for the posteriors as they stood at the iteration's start, and of the
    // vertical one, [rows + edges][W] for a running value a row and a slot an edge. The horizontal bodies never read it.
    T* scratch = nullptr;
    // x86 width-1 int16 row orders with prior headroom only. Each
    // CSR edge's previous position, each column's final position, then seven zeros.
    const std::uint16_t* posterior_links = nullptr;
    // The messages are all zero but unwritten (a cold install told to defer its fill, QuantizedInstallArgs::
    // defer_message_zero): the pair iteration's first iteration reads every message as zero and writes every one (the
    // decoder sets this only for an order naming every row, never for a flooding visit); any other horizontal body, or
    // a visit that runs no iteration, fills them with zeros first.
    bool messages_zero = false;
    // With `history`: the first iteration's copy of the posterior into the plane is left undone, and done before a
    // second iteration changes the posterior; `history_on_posterior` (out) is set while the plane is the posterior.
    bool defer_history_copy = false;
    bool history_on_posterior = false;
    // The node-lane visit on a layout with reads keeps the columns in the layout's own numbers. `history_number` (out;
    // null elsewhere): after a second iteration `history` holds the least of the iterations before the last in those
    // numbers, and column c's value is the least of posterior[c] and history[history_number[c]]. `numbered_prior`: the
    // priors of a cold visit in those numbers, which it starts from in place of an installed posterior (null: none).
    const std::uint16_t* history_number = nullptr;
    const T* numbered_prior = nullptr;
};

// Install a new prior. Warm: rebuild from the new prior and stored messages.
// Cold: posterior = new, messages = 0.
template <typename T>
struct InstallArgs {
    int columns = 0;
    int edges = 0;
    T* posterior = nullptr;
    const T* new_prior = nullptr;   // [columns][W]
    T* messages = nullptr;
    const int* csc_ptr = nullptr;
    const int* csc_edge = nullptr;
    bool warm = false;
    // integer codes only (the code interface's fused warm install): each
    // stored message folds with saturation at this limit, as
    // QuantizedInstallArgs' fold does
    T storage_cap = std::numeric_limits<T>::max();
};

// Extrinsic evidence is the ordered sum of stored check messages. Subtracting
// the prior from a rounded posterior can erase a small but nonzero message.
// The same pass reports the active lanes holding a non-finite posterior over
// every local column, auxiliaries included; a null `posterior` (state finite
// by construction) forms the evidence alone and reports none.
template <typename T>
struct EvidenceArgs {
    int columns = 0;
    const T* messages = nullptr;
    const int* csc_ptr = nullptr;
    const int* csc_edge = nullptr;
    T* evidence = nullptr;          // [columns][W]
    const T* posterior = nullptr;   // [posterior_columns][W]
    int posterior_columns = 0;
    std::uint32_t active_mask = 0;
    std::uint32_t nonfinite = 0;    // out: active lanes with a non-finite posterior
};

// Integer local state (Q = int16 / int8 codes; P = the decoder's physical
// float or double). Install: posterior = the quantised incoming prior
// (Quantization::quantize of new_prior, the prepared cycle-0 codes of
// `initial_prior` broadcast to every lane, or the code interface's aggregate
// codes `code_prior`), then, warm, each stored message
// folded in CSC order with the saturation of each addition
// (Quantization::add_message). A cold install zeroes the supplied extent,
// which is empty when the first iteration initialises the messages. Every lane
// is installed, whatever the active mask. A warm install given
// `previous_prior` (the codes the posterior's last install started from,
// under headroom: no addition since could saturate, so the posterior is
// that prior plus the stored messages exactly) adds the change of prior to
// the posterior instead, the same codes.
template <typename Q, typename P>
struct QuantizedInstallArgs {
    int columns = 0;
    int edges = 0;
    Q* posterior = nullptr;                 // [columns][W]
    Q* messages = nullptr;                  // [edges][W]
    const P* new_prior = nullptr;           // [columns][W]  read when initial_prior is null
    const Q* initial_prior = nullptr;       // [columns]     cycle-0 codes, or null
    const Q* code_prior = nullptr;          // [columns][W]  read when initial_prior is null, or null
    const Q* previous_prior = nullptr;      // [columns]     warm only: the posterior's last prior codes, or null
    const int* csc_ptr = nullptr;
    const int* csc_edge = nullptr;
    const sector_detail::Quantization<Q>* quantization = nullptr;
    bool warm = false;
    // cold only: leave the messages unwritten; the visit that follows is told they are zero
    // (LocalVisitArgs::messages_zero) and defines them
    bool defer_message_zero = false;
};

// Integer evidence export: evidence = sum over the column's CSC edges, in
// CSC order and in P arithmetic, of code * scale (scale = the P value of
// 2^-frac_bits), starting from +0 and without any integer saturation. With
// `integer_sum` the codes add in int32 and the column sum is scaled once:
// the same value while every partial sum stays below 2^24 steps, which
// integer_evidence_exact states for the sector's column degree and storage
// limit.
template <typename Q, typename P>
struct DequantizedEvidenceArgs {
    int columns = 0;
    const Q* messages = nullptr;            // [edges][W]
    const int* csc_ptr = nullptr;
    const int* csc_edge = nullptr;
    P scale = P(0);
    P* evidence = nullptr;                  // [columns][W]
    bool integer_sum = false;
};

constexpr bool integer_evidence_exact(int max_col_degree, int storage_cap) noexcept {
    return static_cast<long long>(max_col_degree) * storage_cap < (1LL << 24);
}

// The int32 sum of a column's stored codes, each in [-cap, cap], cannot wrap
// while the column degree times the cap stays within int32.
constexpr bool code_sum_fits_int32(int max_col_degree, int cap) noexcept {
    return static_cast<long long>(max_col_degree) * cap <= std::numeric_limits<std::int32_t>::max();
}

// The code interface's evidence (an int8 path, or an int16 path on codes):
// per column the sum of its stored codes in CSC order, saturated at +-cap
// (the interface cap code C). The sum is int32, or int64 in each lane for a
// column whose degree fails code_sum_fits_int32.
template <typename Q>
struct CodeEvidenceArgs {
    int columns = 0;
    const Q* messages = nullptr;            // [edges][W]
    const int* csc_ptr = nullptr;
    const int* csc_edge = nullptr;
    Q* evidence = nullptr;                  // [columns][W]
    Q cap = Q(0);
    // When the caller proves the posterior is exactly the installed prior plus the stored messages (no rail
    // reached), the evidence is clip(posterior - prior): the installed prior per column and lane, or one code
    // per column (prior_lanes false). Null: the CSC sum of the messages.
    const Q* posterior = nullptr;           // [columns][W]
    const Q* prior = nullptr;
    bool prior_lanes = true;
};

// Hard decisions (posterior <= 0) and the local syndrome check. The
// decisions are one byte (0 or 1) per lane, expanded from the lane mask of
// each column eight lanes per 64-bit word.
template <typename T>
struct HardCheckArgs {
    Geometry geo;
    const T* posterior = nullptr;
    const std::uint16_t* syndrome = nullptr;   // [rows]
    std::uint8_t* hard = nullptr;              // [columns][W]
    std::uint32_t satisfied_mask = 0;          // out
};

// Group (projection-factor) min-sum rule for one sector.
//   aggregate: m[j] = clip(lambda[j] + other[j]) stored to `cavity`, then
//              alpha[a] = minsum-XOR of m[j], j in G_a  (initial sector prior);
//              with `install` set, also the warm install of column a (on
//              codes, the integer local state's: alpha folded with the column's
//              stored messages under install.storage_cap)
//   extrinsic: out[j] = minsum-XOR of E[a] and m[k], k in G_a, k != j
// The code interface runs the same entries on codes, and its exact rule on the
// Phi/Inv tables of `table` (sector_phi_table.hpp), with strict signs:
//   code_aggregate: m[j] as above; alpha[a] = sign Inv(sum Phi[|m_j|]), zero
//              when a member is zero, m[j] for a singleton
//   code_extrinsic: out[j] = sign Inv(prefix_j + Phi[|E_a|] + suffix_j),
//              zero when E_a or another member is zero, E_a for a singleton
//   code_extrinsic_initial: cycle 0, out[j] = sign Inv(excl_phi[j] + Phi[|E_a|])
//              (excl_neg bit 0: the others' sign parity, bit 1: a zero among them)
template <typename T>
struct GroupArgs {
    int columns = 0;
    const int* group_parent_ptr = nullptr;
    const int* group_parent_ind = nullptr;
    T* cavity = nullptr;            // [parents][W]  m_{j -> s} (aggregate writes, extrinsic reads)
    const T* lambda = nullptr;      // [parents]     (aggregate only)
    const T* other = nullptr;       // [parents][W]  n_{other -> j} (aggregate only)
    const InstallArgs<T>* install = nullptr;  // aggregate only; warm
    const T* evidence = nullptr;    // [columns][W]  E_a (extrinsic only)
    T* alpha = nullptr;             // [columns][W]  (aggregate only)
    T* out = nullptr;               // [parents][W]  (extrinsic only)
    // Cycle-0 tables (extrinsic_initial only): per parent, the min-sum
    // exclusion of the other members' physical priors (magnitude, +inf for
    // a singleton group; sign parity of the others).
    const T* excl_mag = nullptr;    // [parents]
    const std::uint8_t* excl_neg = nullptr;  // [parents]
    T cap = T(30);
    // the code interface's exact rule only (the i8 table; the int16 table
    // of an int16 path)
    const sector_detail::SectorCodeTable<T>* table = nullptr;
    std::int32_t* prefix = nullptr;          // [max group size][W] scratch (code_extrinsic)
    std::int32_t* cavity_phi = nullptr;      // [parents][W] Phi[|cavity|] (code_aggregate writes, code_extrinsic reads)
    // code_aggregate only, when set: each group's least cavity code per lane, [columns][W] (a group without
    // parents is not written), which the deferred threshold reads after a consuming visit
    std::int32_t* group_min = nullptr;
    const std::int32_t* excl_phi = nullptr;  // [parents] (code_extrinsic_initial)
    // code_extrinsic_initial's members as runs of equal exclusions (BasicCodeInterface::initial_run_ptr and the
    // arrays beside it; null: none), set only with group_parent_ind in that interface's exclusion order: a table
    // whose vocabulary has the run body fills a group's rows once a run and copies one a member.
    const int* initial_run_ptr = nullptr;            // [columns + 1]
    const std::int32_t* initial_run_phi = nullptr;   // [runs]
    const std::int32_t* initial_run_inv = nullptr;   // [runs]
    const std::int32_t* initial_row = nullptr;       // [members]
    // the int8 width-1 tables' dense routes (sector_row_lanes.inc; the
    // bodies ignore them): the model's parent count and the sector's
    // per-parent group words, of which the group pass writes the members
    // only, so a parent outside the sector reads 0 and receives 0, which its
    // message already is. With the words set, the dense aggregate stores each
    // cavity as |m| | (m <= 0) << 7, which the dense extrinsic reads.
    int parents = 0;
    std::int32_t* group_word = nullptr;      // [parents]
    // The all-groups width-1 route (shared/sector_group_lanes.hpp's layout of
    // this sector with MinSum's cycle-0 exclusions in its member order,
    // shared/sector_interface_approx.hpp; width-1 float tables of the gather
    // objects, whose group entries run the per-group body without it):
    // chunks of 16 groups of one degree, [chunks][3] (degree, live lanes,
    // member offset), [chunks][16] groups, and the k-major member blocks.
    int bucket_chunks = 0;
    // The code extrinsics only: when set, the chunks to publish, of bucket_chunks.
    const int* bucket_list = nullptr;
    int bucket_list_count = 0;
    // The code extrinsics' per-group bodies only: when set, the groups to publish, of columns.
    const int* group_list = nullptr;
    int group_list_count = 0;
    const int* bucket_chunk = nullptr;
    const int* bucket_group = nullptr;
    const int* bucket_parent = nullptr;
    const T* bucket_lambda = nullptr;
    const T* bucket_excl_mag = nullptr;
    const std::uint16_t* bucket_excl_neg = nullptr;
    // The code exact rule's all-groups route (the width-1 integer tables of
    // the gather objects; sector_code_lanes.hpp's CodeGroupLanes): the
    // layout above with bucket_lambda = lambda_q, the cycle-0 exclusions in
    // member order (bucket_excl_phi; bucket_excl_neg and bucket_excl_zero the
    // lane bits of bits 0 and 1 of excl_neg) and int32 scratch: the cavity
    // codes and their Phi in member order (the aggregate writes them in
    // place of `cavity`, the extrinsic reads them), and a row of
    // max(parents, columns) that `other` or `evidence` is widened into. Then
    // `prefix` holds [max group size][16].
    const std::int32_t* bucket_excl_phi = nullptr;
    const std::uint16_t* bucket_excl_zero = nullptr;
    std::int32_t* bucket_cavity = nullptr;      // [members]
    std::int32_t* bucket_cavity_phi = nullptr;  // [members]
    std::int32_t* bucket_stage = nullptr;       // [max(parents, columns)]
    // the aggregate also keeps each group lane's least cavity code, [chunks][16] (null: not kept), which the
    // deferred threshold reads
    std::int32_t* bucket_cavity_min = nullptr;
    // The aggregate's constant rows (CodeGroupLanes::constant and constant_phi; null: none): the first
    // bucket_constant[c + 1] - bucket_constant[c] member rows of chunk c hold, on every lane, a parent whose slot
    // of `other` is never written, so its cavity is its lambda_q and its Phi the prepared row.
    const int* bucket_constant = nullptr;               // [chunks + 1]
    const std::int32_t* bucket_constant_phi = nullptr;  // [constant rows][16]
    // The class form of the cycle-0 publication (sector_code_lanes.hpp's CodeClassLanes; the width-1
    // integer tables of the gather objects). code_class_initial writes one message per class slot of this sector
    // into class_row ([class_slots + 1]: the last reads zero) from `evidence` (widened into bucket_stage): the
    // class_chunks chunks of sixteen groups (class_chunk: class rows, first slot; class_group) through the table,
    // a class row of sixteen slots at a time, reading `stop` between class rows in slices of about stop_members
    // published members (class_members a class row); the singleton groups that follow (class_single, the slots
    // from class_inverses) run to the publication's end without a reading. code_class_expand stores each of this
    // sector's class_member_count members' class message at its parent in `out`: the row the full publication writes.
    int class_slots = 0, class_inverses = 0, class_member_count = 0, class_chunks = 0;
    const int* class_chunk = nullptr;                 // [class_chunks][2]
    const int* class_group = nullptr;                 // [class_chunks][16]
    const std::int32_t* class_excl_phi = nullptr;     // [class_inverses]
    const std::uint16_t* class_parity = nullptr;      // [class_inverses / 16]
    const std::uint16_t* class_zero = nullptr;
    const int* class_members = nullptr;               // [class_inverses / 16]
    const int* class_single = nullptr;                // [class_slots - class_inverses]
    const int* class_parent = nullptr;                // [class_member_count, padded to 16]
    const int* class_slot = nullptr;
    std::int32_t* class_row = nullptr;
    bool* class_cut = nullptr;                        // code_class_initial: set where `stop` ended the pass
    // The aggregate over a class-form publication: when set, each member slot's message is pull_row[bucket_pull]
    // (the other sector's class row and CodeClassLanes::pull) in place of `other` at bucket_parent.
    const std::int32_t* pull_row = nullptr;
    const int* bucket_pull = nullptr;                 // [members]
    // A path-team path's settled test (LocalVisitArgs::stop's; null: none). The code interface's aggregate
    // (code_aggregate and its all-groups route), its all-groups publications and the per-group cycle-0 publication
    // (code_extrinsic_initial, which a listed publication runs) run in slices of about `stop_members` members, read it
    // between two slices and return where it holds, the pass unfinished: the caller abandons the path, so nothing reads
    // what the pass wrote. Every other entry ignores it.
    bool (*stop)(const void*) noexcept = nullptr;
    const void* stop_context = nullptr;
    int stop_members = kSettledTestMembers;
};

// The priors of an int16 path's last visit, one shot, from the evidence of the other sector's first cycle, as changes to
// those of a shot without detection events (../sector_quiet_exchange.hpp), in two passes. quiet_terms takes the records
// [first, last), multiples of 64, adds what they change to `change` and marks the receiving groups with a cavity that is
// not positive (quiet_mark). quiet_priors takes the receiving groups [first, last), from a multiple of 16 on, adds the
// changes of a second member (`more`; null: none), writes the magnitude of each prior to `alpha`, the lesser of it and
// `top` negated to `limit`, and leaves both rows of changes zero. Two members can thus take disjoint records, each with
// rows of its own, and then disjoint receiving groups. What a register holds behind `last` has a prior of 0.
struct QuietArgs {
    const sector_detail::QuietExchange* tables = nullptr;
    const sector_detail::SectorPhiTable16* table = nullptr;
    const std::int16_t* evidence = nullptr;  // [sending groups + QuietExchange::kScreen]
    int first = 0, last = 0;
    std::int32_t* change = nullptr;          // [QuietExchange::row(columns of the larger sector) + kSpare], zero before the first pass
    std::int32_t* more = nullptr;
    std::uint8_t* marks = nullptr;           // [columns], zero before the first pass: 1 an odd number of negative cavities, 2 a zero, 4 marked
    int* marked = nullptr;                   // [columns]: the marked groups
    int marked_count = 0;
    std::int16_t* alpha = nullptr;           // [QuietExchange::row(columns)]
    std::int16_t* limit = nullptr;           // [as alpha]
    int top = 0;
    // LocalVisitArgs::stop's test, which quiet_terms reads after each `block` changed records (a multiple of 16 from 32
    // to kBlock). Where it holds the pass ends unfinished and says so in `cut`; the caller clears the rows.
    static constexpr int kBlock = 128;
    int block = kBlock;
    bool (*stop)(const void*) noexcept = nullptr;
    const void* stop_context = nullptr;
    bool cut = false;
};

// Marks a receiving group (a reader place without a member names none): `odd` changes the parity, `set` adds bits.
LDPC_ALWAYS_INLINE void quiet_mark(QuietArgs& args, int column, unsigned odd, unsigned set) noexcept {
    if (column >= args.tables->columns) return;
    std::uint8_t& marks = args.marks[column];
    if (marks == 0U) args.marked[args.marked_count++] = column;
    marks = static_cast<std::uint8_t>((marks ^ odd) | set | 4U);
}

// The deferred cycle-0 threshold of a code interface (both sectors' initial publications pending): group a of
// sector s is marked when a lane l with negative evidence E_a < 0 has a parent j (in group b of the other sector,
// or in none) with lambda[j] < bound[-E_a] + (b >= 0 ? bound[max(-E_b, 0)] : 0), and that b is marked with it.
// bound[] is the code interface's message bound by evidence magnitude. Each sector's marks go to `list[s]`
// (`count[s]` entries, flags in `marked[s]`, which a mark sets and the caller clears); `scratch[s]` holds
// [columns][W] lane bounds. Every lane's test is independent, so the marked set is the union of the lanes'.
template <typename T>
struct ThresholdArgs {
    int columns[2] = {0, 0};
    const T* evidence[2] = {nullptr, nullptr};        // [columns][W]
    const int* group_parent_ptr[2] = {nullptr, nullptr};
    const int* group_parent_ind[2] = {nullptr, nullptr};
    const int* other_group[2] = {nullptr, nullptr};   // [parents]: the group of j in sector 1 - s, or -1
    const T* lambda = nullptr;                        // [parents]
    const std::int32_t* bound = nullptr;              // [max magnitude + 1]
    std::int32_t* scratch[2] = {nullptr, nullptr};    // [columns][W]
    std::uint8_t* marked[2] = {nullptr, nullptr};     // [columns]
    int* list[2] = {nullptr, nullptr};                // [columns]
    int count[2] = {0, 0};
};

// The parents of negative belief after the two initial visits of one shot (SectorDecoder::initial_threshold holds the
// rule). The settled test is read once `stop_members` members have passed since the last time; where it holds the pass
// ends unfinished and says so in `cut`.
template <typename T>
struct FirstThresholdArgs {
    const sector_detail::BasicCodeInterface<T>* code = nullptr;
    int columns[2] = {0, 0};
    const T* evidence[2] = {nullptr, nullptr};  // [columns + 1], the last one 0
    const int* group_parent_ptr[2] = {nullptr, nullptr};
    int* groups = nullptr;                // [the larger sector's columns]: scratch
    int* parents = nullptr;               // [parents]: those found, each once
    int count = 0;                        // how many
    int listed = 0;                       // the groups that passed the screen
    bool (*stop)(const void*) noexcept = nullptr;
    const void* stop_context = nullptr;
    int stop_members = kSettledTestMembers;
    bool cut = false;
};

// Parent-level lane ops.
//   cavity:   m[j] = clip(lambda[j] + other[j])        (over `parents`)
//   belief:   mask[j] = lane bits of (lambda[j] + n_x[j] + n_z[j]) < 0   (a tie prefers 0)
template <typename T>
struct ParentArgs {
    int parents = 0;
    const T* lambda = nullptr;        // [parents]
    const T* other = nullptr;         // [parents][W]
    const T* n_x = nullptr;           // [parents][W]
    const T* n_z = nullptr;           // [parents][W]
    T* out = nullptr;                 // [parents][W]
    std::uint16_t* mask = nullptr;    // [parents] lane bitmask (belief only)
    T cap = T(30);
    // only parents in [begin, end) of an index list are touched when set
    const int* index = nullptr;
    int index_count = 0;
};

// Cycle-0 exact interface publication: for every group a with evidence E_a,
// each member j receives boxplus(E_a, excl0_j) = phi(phi(|E_a|) + phi_j)
// signed by the two signs, zero evidence sends zeros, a singleton receives
// its clipped evidence. `excl_phi[j]` is the prepared phi of the exclusion
// (0 for a singleton) and `excl_neg[j]` its sign. Float lanes evaluate phi
// with the lane algorithm of sector_phi.inc (float precision, no
// cancellation in a sum of two positives); the double body uses libm. The
// float lanes evaluate one outer phi per coefficient class of a classed group
// (sector_initial_priors.hpp's ExclusionClasses; the class pointers are
// optional, and the double body ignores them), and no phi in a group whose
// evidence is zero on every active lane.
template <typename T>
struct ExactInitialArgs {
    int columns = 0;
    const int* group_parent_ptr = nullptr;
    const int* group_parent_ind = nullptr;
    const T* evidence = nullptr;      // [columns][W]
    const T* excl_phi = nullptr;      // [parents]
    const std::uint8_t* excl_neg = nullptr;  // [parents]
    // ExclusionClasses' arrays (all four or none)
    const int* class_count = nullptr;        // [columns]
    const int* class_member = nullptr;       // [incidences]
    const int* class_end = nullptr;          // [incidences]
    const T* class_phi = nullptr;            // [incidences]
    T cap = T(30);
    std::uint32_t active_mask = 0;    // lanes stored to (multi-member groups)
    T* out = nullptr;                 // [parents][W]
    // When set, the groups to publish, of columns (a deferred publication's
    // threshold); the per-group body runs them and stores nothing else.
    const int* group_list = nullptr;
    int group_list_count = 0;
    // Float lanes only: evaluate under flush-to-zero, as the lane exact math
    // does (the same bits, without subnormal microcode assists).
    bool flush_subnormals = false;
    // The all-groups width-1 route (the gather objects' width-1 float tables;
    // every other table ignores these): the sector's all-groups layout
    // (shared/sector_group_lanes.hpp, as GroupArgs::bucket_*), the classes
    // over it (shared/sector_initial_priors.hpp's ExactGroupLanes) and a
    // [max group size][16] scratch.
    int bucket_chunks = 0;
    const int* bucket_chunk = nullptr;
    const int* bucket_group = nullptr;
    const int* bucket_parent = nullptr;
    const int* lane_class_chunk = nullptr;
    const int* lane_class_slot = nullptr;
    const std::uint16_t* lane_class_negative = nullptr;
    const T* lane_class_phi = nullptr;
    T* lane_scratch = nullptr;
};

// The exact projection factor on a consuming visit in float lanes
// (SectorExactMath::Lane; float kernels only). Per group a with members G_a:
//   aggregate: alpha[a] = phi(sum_j phi(|m_j|)) signed by the parity of the
//              strict signs (m_j < 0), zero when any member is zero; a
//              singleton copies its cavity. Caches each member's phi in
//              `cavity_phi` (0 for a zero member) for the extrinsic of the
//              same visit.
//   extrinsic: out[j] = phi(prefix_j + phi(|E_a|) + suffix_j) from those
//              cached phis (left-associated prefix over the members before
//              j, suffix from the evidence back over the members after j:
//              sums of positives, never a subtraction), signed by the group
//              parity, the evidence sign and m_j's sign, zero when E_a is
//              zero or another member is zero; a singleton receives its
//              clipped evidence.
// Magnitudes are capped at `cap`; lanes outside `active_mask` are never
// changed in a multi-member group. The scalar instantiation is the byte
// oracle of the vector objects; the double route (sector_interface.hpp) is
// the numerical reference.
template <typename T>
struct ExactLaneArgs {
    int columns = 0;
    const int* group_parent_ptr = nullptr;
    const int* group_parent_ind = nullptr;
    // The per-group bodies form each cavity in the aggregate's group loop,
    // m = clip(lambda + other) (aggregate only), and keep its phi and its
    // zero and sign lane masks in member order (the position in
    // group_parent_ind), which the extrinsic reads in the same order.
    const T* lambda = nullptr;        // [parents]
    const T* other = nullptr;         // [parents][W]  n_{other -> j}
    T* member_phi = nullptr;          // [members][W]
    std::uint32_t* member_mask = nullptr;  // [members]: zero lanes | sign lanes << 16
    // The all-groups width-1 route reads parent-order cavities and keeps
    // their phis in bucket member order, including each chunk's padding.
    const T* cavity = nullptr;        // [parents][W]  m_{j -> s}
    T* cavity_phi = nullptr;          // [bucket members]  aggregate writes, extrinsic reads
    const T* evidence = nullptr;      // [columns][W]  (extrinsic only)
    T* alpha = nullptr;               // [columns][W]  (aggregate only)
    T* prefix = nullptr;              // [max group size][W] scratch (extrinsic only)
    T* out = nullptr;                 // [parents][W]  (extrinsic only)
    T cap = T(30);
    std::uint32_t active_mask = 0;
    // The all-groups width-1 route (as ExactInitialArgs): the sector's
    // all-groups layout; `prefix` then holds [max group size][16].
    int bucket_chunks = 0;
    const int* bucket_chunk = nullptr;
    const int* bucket_group = nullptr;
    const int* bucket_parent = nullptr;
    // On that route the aggregate also keeps each group lane's least cavity,
    // [chunks][16] (null: not kept), and the extrinsic, when set, publishes
    // only the listed chunks, of bucket_chunks (a deferred publication's
    // threshold).
    T* bucket_cavity_min = nullptr;
    const int* bucket_list = nullptr;
    int bucket_list_count = 0;
};

template <typename T>
using LocalVisitBody = void (*)(LocalVisitArgs<T>&) noexcept;

template <typename T>
struct Kernels {
    int width = 1;
    const char* name = "scalar";
    runtime::CpuSimdBackend isa = runtime::CpuSimdBackend::Scalar;
    // One min-sum visit body per axis, bound by the decoder at
    // construction: no configuration branch inside an iteration.
    void (*local_visit_h_minsum)(LocalVisitArgs<T>&) noexcept = nullptr;
    void (*local_visit_v_minsum)(LocalVisitArgs<T>&) noexcept = nullptr;
    void (*install_prior)(const InstallArgs<T>&) noexcept = nullptr;
    void (*export_evidence)(EvidenceArgs<T>&) noexcept = nullptr;
    void (*hard_check)(HardCheckArgs<T>&) noexcept = nullptr;
    // The decision bytes of hard_check alone (every lane; satisfied_mask is
    // not written): the export when the check state is already known.
    void (*export_hard)(HardCheckArgs<T>&) noexcept = nullptr;
    void (*minsum_aggregate)(const GroupArgs<T>&) noexcept = nullptr;
    void (*minsum_extrinsic)(const GroupArgs<T>&) noexcept = nullptr;
    void (*minsum_extrinsic_initial)(const GroupArgs<T>&) noexcept = nullptr;
    void (*exact_extrinsic_initial)(const ExactInitialArgs<T>&) noexcept = nullptr;
    // The lane exact math: float tables only (nullptr for double and the
    // integer local-state tables).
    void (*exact_aggregate)(const ExactLaneArgs<T>&) noexcept = nullptr;
    void (*exact_extrinsic)(const ExactLaneArgs<T>&) noexcept = nullptr;
    // The integer local state's prior install and evidence export, one entry
    // per physical type of the decoder (integer tables only; nullptr in the
    // float and double tables). A double source quantises per lane through
    // the scalar definition; the double decoder reaches it through the
    // width-1 table.
    void (*install_quantized_f32)(const QuantizedInstallArgs<T, float>&) noexcept = nullptr;
    void (*install_quantized_f64)(const QuantizedInstallArgs<T, double>&) noexcept = nullptr;
    void (*export_dequantized_f32)(const DequantizedEvidenceArgs<T, float>&) noexcept = nullptr;
    void (*export_dequantized_f64)(const DequantizedEvidenceArgs<T, double>&) noexcept = nullptr;
    // The code interface (integer tables: the i8 interface, and an int16
    // path's on int16 codes): the saturated evidence codes and the exact rule
    // on codes; its min-sum rule and the belief threshold are
    // minsum_aggregate / minsum_extrinsic[_initial] / belief_hard over codes.
    void (*export_codes)(const CodeEvidenceArgs<T>&) noexcept = nullptr;
    void (*code_aggregate)(const GroupArgs<T>&) noexcept = nullptr;
    void (*code_extrinsic)(const GroupArgs<T>&) noexcept = nullptr;
    void (*code_extrinsic_initial)(const GroupArgs<T>&) noexcept = nullptr;
    // The class form of the cycle-0 publication and its expansion into parent order (GroupArgs::class_*; the
    // width-1 integer tables of the gather objects, nullptr otherwise).
    void (*code_class_initial)(const GroupArgs<T>&) noexcept = nullptr;
    void (*code_class_expand)(const GroupArgs<T>&) noexcept = nullptr;
    // Multi-shot initial threshold. Width-one vector tables instead list the groups whose evidence
    // falls below their limit, in ascending order. The output has room for all columns.
    void (*code_threshold_initial)(ThresholdArgs<T>&) noexcept = nullptr;
    int (*code_threshold_groups)(const T* evidence, const T* limit, int columns, int* groups) noexcept = nullptr;
    // The first checkpoint's threshold and, at int16, the two passes over a QuietExchange (QuietArgs): the width-1 integer
    // tables of the vector objects, nullptr otherwise.
    void (*first_threshold)(FirstThresholdArgs<T>&) noexcept = nullptr;
    void (*quiet_terms)(QuietArgs&) noexcept = nullptr;
    void (*quiet_priors)(QuietArgs&) noexcept = nullptr;
    void (*parent_cavity)(const ParentArgs<T>&) noexcept = nullptr;
    void (*belief_hard)(const ParentArgs<T>&) noexcept = nullptr;
    // The scans of the candidate proof (float and double tables; element-type free, sector_lanes.hpp): the ascending
    // i < n with mask[i] != 0, over 16-bit lane masks, or with f[i] != 0, over a correction or decision row of zeros and
    // ones, written to `out` (capacity n); each returns their count.
    int (*nonzero_masks)(const std::uint16_t* mask, int n, int* out) noexcept = nullptr;
    int (*set_bytes)(const std::uint8_t* f, int n, int* out) noexcept = nullptr;
    // The chunk width of this table's all-groups group entries (16: the
    // width-1 float tables' group rules and exact rule, the width-1 integer
    // tables' exact code rule), 0 when its group entries are the per-group
    // bodies only.
    int group_bucket_lanes = 0;
    // The third axis body, flooding min-sum (SectorAxis::Flooding): every table's own instantiation of the one
    // body, at width 1 too (no row-lane form); it reads LocalVisitArgs::scratch.
    void (*local_visit_f_minsum)(LocalVisitArgs<T>&) noexcept = nullptr;
    // The width-1 visits' local check on a staged posterior and the byte targets (SectorBody::local_satisfied; the
    // width-1 integer tables), which the node-lane visit calls.
    bool (*local_satisfied_i16)(const Geometry&, const std::int16_t*, const std::uint8_t*) noexcept = nullptr;
    bool (*local_satisfied_i32)(const Geometry&, const std::int32_t*, const std::uint8_t*) noexcept = nullptr;
};

// Which objects this build carries.
bool sector_avx2_compiled() noexcept;
bool sector_avx512_compiled() noexcept;
bool sector_neon_compiled() noexcept;

// The kernel set for T = float: the widest admitted object, or the scalar
// body. `force_lane_width` in {0, 1, 4, 8, 16}; a width this build/CPU/cap
// cannot serve is refused (LDPC_THROW), so a
// test that pins a width knows which body ran.
Kernels<float> select_sector_kernels_f32(runtime::CpuSimdBackend cap,
                                         int force_lane_width);
// The width-1 float table of the single-shot routes: the scalar definition
// compiled into the widest vector object the build, the CPU, the OS and
// `cap` admit ("avx512-w1-fma", "avx2-w1-fma", "neon-w1-fma"; hardware fused
// multiply-adds and rounds in the phi polynomial, byte-identical to the
// scalar body), or
// the baseline scalar body ("scalar") when none is admitted. Width 1 always;
// `force_lane_width` does not apply (it pins the tiled kernel).
Kernels<float> select_sector_single_kernels_f32(runtime::CpuSimdBackend cap);
// The kernel set for T = double: the AVX2 object's four-lane table when the
// build carries it and the CPU, the OS and `cap` admit AVX2, else the NEON
// object's two-lane table where that is admitted, else the scalar body (no
// AVX-512 object carries a double table; an AVX-512 host runs the AVX2
// table). `force_lane_width` in {0, 1, 4}: 1 pins the scalar body, 4 the AVX2
// table (refused when it cannot run); 8 and 16 are refused, and the NEON
// table is reached only unforced.
Kernels<double> select_sector_kernels_f64(runtime::CpuSimdBackend cap,
                                          int force_lane_width);
// Geometry/mask widths exactly match the selected floating interface table.
Kernels<std::int16_t> select_sector_kernels_i16(runtime::CpuSimdBackend isa);
Kernels<std::int8_t> select_sector_kernels_i8(runtime::CpuSimdBackend isa);
// The horizontal visit of `table` with the int16 pair iteration (sixteen 16-bit lanes, two edges of a row a
// register; sector_kernels.inc, horizontal_iteration_pairs) when `table` is the AVX2 object's 8-lane int16 table
// (the AVX-512 object's 16-lane table: its own pair iteration); the row-lane word iteration (sixteen edges of a row a
// register; sector_row_lanes.inc, iteration_words) when `table` is the AVX2 object's width-1 int16 table; else
// nullptr. The decoder binds it in place of table.local_visit_h_minsum only under its admission.
LocalVisitBody<std::int16_t> select_sector_pair_visit_i16(const Kernels<std::int16_t>& table);
// The width-1 integer tables paired with a width-1 float table: the integer
// bodies compiled into that table's object ("avx512-w1", "avx2-w1",
// "neon-w1", byte-identical to the scalar body; at int16 the NEON object's
// "neon-w1-edge", whose long horizontal rows run the ensemble's eight-word
// edge row) for a flagged object's `isa`, else the baseline scalar body
// ("scalar").
Kernels<std::int16_t> select_sector_single_kernels_i16(runtime::CpuSimdBackend isa);
Kernels<std::int8_t> select_sector_single_kernels_i8(runtime::CpuSimdBackend isa);
// The search of the joint repair's loops (sector_joint_search.inc): the AVX2 object's where the build, the CPU, the OS
// and `cap` admit it, under an AVX-512 cap too, else the baseline's, which has NEON on Arm. Both take the same loops.
sector_detail::JointSearch select_joint_search(runtime::CpuSimdBackend cap);

}  // namespace sector_simd
}  // namespace ldpc

#endif  // LDPC_DECODERS_SECTOR_SIMD_SECTOR_SIMD_HPP
