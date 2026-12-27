// bp_simd_kernels.inc
//
// The vector kernels of bp_simd_engine.hpp for all lane types. It names no
// instruction set: simd_executor_avx512.cpp, simd_executor_avx2.cpp and
// simd_executor_neon.cpp define LDPC_SIMD_ISA_* and include it once each, and
// simd_lanes.hpp supplies the vector type and the symbol suffix.
//
// State is stored by lane, [edge][lane] and [bit][lane], so every access is one
// load or store of a whole register and never a gather. The number of lanes W
// is 8 double, 16 float, 32 int16 or 64 int8 with AVX-512, half of that with
// AVX2 and a quarter with NEON.
//
// - A shot must decode to the bytes of the scalar code (layered_minsum_scalar
//   and its siblings), whatever W is. W only changes how many shots run at
//   once.
// - A lane that is refilled must start exactly like the first fill, signed
//   zeros included: its first round reads every old message as +0
//   (row_iteration.hpp). Magnitudes clear the sign of a float zero, as
//   LaneTraits::magnitude does.
//   tests/cpp/interframe_refill_signed_zero_parity.cpp checks this.
// - Callers must first ask *_runtime_available(); the AVX units are compiled
//   with their own flags.
// - With EngineArgs::history_out each stream runs its HISTORY instance, which
//   also keeps the round-minimum plane of every lane and writes it for a shot
//   that did not converge. The other instances do not contain that code.

#include "bp_simd_engine.hpp"
#include "simd_lanes.hpp"
#include "row_iteration.hpp"

#if defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_AVX2) || \
    defined(LDPC_SIMD_ISA_NEON)

#if defined(LDPC_SIMD_ISA_NEON)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

#include <cstring>

namespace ldpc {
namespace bpsimd {

namespace {

// Retire-path decision extraction: out[b] = (words[b] >> lane) & 1 for every
// bit b. The scalar per-bit form runs bit_count scalar iterations per retired
// shot; the vector form spreads 8 (AVX-512) or 4 (AVX2, NEON) qwords a step into
// bytes, and the bytes are identical. Internal linkage (anonymous namespace)
// for the same per-ISA COMDAT reason as the rest of this file.
static inline void spread_lane_bits(const uint64_t* words, int count, int lane,
                                    uint8_t* out) {
    int b = 0;
#if defined(LDPC_SIMD_ISA_AVX512)
#include "bsimd_spread_lane_bits_avx512.inc"
#elif defined(LDPC_SIMD_ISA_AVX2)
#include "bsimd_spread_lane_bits_avx2.inc"
#elif defined(LDPC_SIMD_ISA_NEON)
#include "bsimd_spread_lane_bits_neon.inc"
#endif
    for (; b < count; ++b) {
        out[b] = static_cast<uint8_t>((words[b] >> lane) & 1);
    }
}

// The same for a stream whose decision words are narrower.
template <typename Word>
static inline void spread_lane_bits(const Word* words, int count, int lane,
                                    uint8_t* out) {
    for (int b = 0; b < count; ++b) {
        out[b] = static_cast<uint8_t>((words[b] >> lane) & 1);
    }
}

// Batched retire extraction: one call for a whole retire burst over the
// per-lane kernel (a fused mask-broadcast form costs more mask-register
// traffic than it saves).
template <typename Word>
static inline void spread_lanes_bits(const Word* words, int count,
                                     const int* lanes,
                                     uint8_t* const* outs, int nlanes) {
    for (int i = 0; i < nlanes; ++i) {
        spread_lane_bits(words, count, lanes[i], outs[i]);
    }
}

// Logical projection consumes the bit-sliced decision representation in its
// native shape: XOR each logical row once, then extract all lanes retiring in
// this burst. In particular it never expands bit_count bytes for any shot.
template <typename T, typename Word>
static inline void spread_lanes_output(const EngineArgs<T>& a,
                                       const Word* words,
                                       const int* lanes,
                                       uint8_t* const* outs,
                                       const uint8_t* converged,
                                       int nlanes) {
    if (!a.publish_hard) {
        return;
    }
    if (!a.logical_output) {
        if (!a.publish_output_only_converged) {
            spread_lanes_bits(words, a.bit_count, lanes, outs, nlanes);
        } else {
            for (int i = 0; i < nlanes; ++i) {
                if (converged[i] != 0) {
                    spread_lane_bits(words, a.bit_count, lanes[i], outs[i]);
                }
            }
        }
        return;
    }
    bool any_output = false;
    for (int i = 0; i < nlanes; ++i) {
        any_output = any_output ||
                     should_publish_output(a, converged[i] != 0);
    }
    if (!any_output) {
        return;
    }
    for (int logical = 0; logical < a.logical_count; ++logical) {
        uint64_t parity = 0;
        for (int edge = a.logical_csr_ptr[logical];
             edge < a.logical_csr_ptr[logical + 1]; ++edge) {
            parity ^= words[a.logical_csr_ind[edge]];
        }
        for (int i = 0; i < nlanes; ++i) {
            if (should_publish_output(a, converged[i] != 0)) {
                outs[i][logical] =
                    static_cast<uint8_t>((parity >> lanes[i]) & 1U);
            }
        }
    }
}

// Retire-burst posterior export from the [bit][lane] block. Each exported
// shot owns its row, so the bytes are those of a per-lane copy. The int8
// AVX-512 lane transposes sixteen-bit by 64-lane tiles in registers once the
// burst is wide enough to pay for the transpose; every other lane, and the
// tail bits, copy per lane.
template <int W, typename T>
static inline void export_lanes_posteriors(const EngineArgs<T>& a,
                                           const T* dl,
                                           const int* lanes,
                                           const int* lane_shot,
                                           const uint8_t* converged,
                                           int nlanes) {
    if (a.posteriors_out == nullptr) {
        return;
    }
    int lane[static_cast<size_t>(W)];
    T* row[static_cast<size_t>(W)];
    int count = 0;
    for (int i = 0; i < nlanes; ++i) {
        if (a.posteriors_only_failed && converged[i] != 0) {
            continue;
        }
        lane[count] = lanes[i];
        row[count] = a.posteriors_out +
                     static_cast<size_t>(lane_shot[lanes[i]]) *
                         a.posterior_stride;
        ++count;
    }
    const int bit_count = a.bit_count;
    int b = 0;
#if defined(LDPC_SIMD_ISA_AVX512)
    if constexpr (std::is_same_v<T, std::int8_t> && W == 64) {
        if (count >= 4) {
#include "bsimd_export_lanes_i8_avx512.inc"
        }
    }
#endif
    for (int i = 0; i < count; ++i) {
        T* const out = row[i];
        const T* const src = dl + lane[i];
        for (int bit = b; bit < bit_count; ++bit) {
            out[bit] = src[static_cast<size_t>(bit) * W];
        }
    }
}

// The round-minimum HISTORY's lane form (decoders/core/llr_history.hpp):
// `posterior < held ? posterior : held`, the held value winning ties. x86
// MINPS/MINPD return their second operand unless the first is strictly
// smaller, so vmin(posterior, held) is the rule; NEON's FMIN orders signed
// zeros, so that ISA takes the ordered compare and select.
// On an integer lane the plane holds codes, whose minimum is exact (no
// signed zero, no NaN), so every ISA takes the integer min.
template <typename V, typename T>
static inline typename V::v history_min_lanes(typename V::v posterior,
                                              typename V::v held) {
    if constexpr (LaneTraits<T>::is_int) {
        return V::vmin(posterior, held);
    } else {
#if defined(LDPC_SIMD_ISA_NEON)
        return V::blend_p(V::lt_p(posterior, held), held, posterior);
#else
        return V::vmin(posterior, held);
#endif
    }
}

// Whether a stream keeps the plane: a destination, and lane storage for
// bit_count x W values. An integer lane's plane holds codes; its owner
// dequantises them (restoring any prior residual) at the hand-off.
template <typename T, int W>
static inline bool history_requested(const EngineArgs<T>& a) {
    return a.history_out != nullptr && a.history_lanes != nullptr &&
           a.history_lanes_capacity >=
               static_cast<size_t>(a.bit_count) * static_cast<size_t>(W);
}

// One completed round, fused into the decision pass: every bit's posterior
// vector `p` folds into its plane vector at `held`; the lanes in `first`
// (a shot's first round) copy instead of reading what an earlier shot left.
template <typename V, typename T>
static inline void history_fold_lanes(T* held, typename V::v p,
                                      typename V::pred first) {
    V::store(held, V::blend_p(first, history_min_lanes<V, T>(p, V::load(held)), p));
}

// The plane of every lane that retires unconverged in this burst, beside
// export_lanes_posteriors: one row per shot, and its written byte.
template <int W, typename T>
static inline void export_lanes_history(const EngineArgs<T>& a,
                                        const T* plane,
                                        const int* lanes,
                                        const int* lane_shot,
                                        const uint8_t* converged,
                                        int nlanes) {
    for (int i = 0; i < nlanes; ++i) {
        if (converged[i] != 0) {
            continue;
        }
        const int shot = lane_shot[lanes[i]];
        T* const out = a.history_out +
                       static_cast<size_t>(shot) * a.posterior_stride;
        const T* const src = plane + lanes[i];
        for (int bit = 0; bit < a.bit_count; ++bit) {
            out[bit] = src[static_cast<size_t>(bit) * W];
        }
        a.history_written[shot - a.exceptional_index_base] = 1U;
    }
}

// ---------------------------------------------------------------------------
// The stream of the row schedules: serial-horizontal and flooding
// ---------------------------------------------------------------------------

template <typename T>
using RowIteration = void (*)(const EngineArgs<T>&, const RowState<T>&, typename VLanes<T>::mask);

// The iteration of a round that starts shots, and that of the others.
template <typename T>
struct RowIterations {
    RowIteration<T> starting;
    RowIteration<T> running;
};

template <typename T, bool kFlooding, bool kMessages, bool TRANSFORM, bool FULL = false, bool STICKY = false>
constexpr RowIterations<T> kRowIterations = {
    row_iteration<T, kFlooding, kMessages, TRANSFORM, FULL, STICKY, true>,
    row_iteration<T, kFlooding, kMessages, TRANSFORM, FULL, STICKY, false>,
};

// The instance for a call: FULL where the upper ceiling is the range of the type, STICKY for the int8 posterior that
// keeps its value once it has reached its ceiling (sticky_posterior).
template <typename T, bool kFlooding, bool kMessages, bool TRANSFORM>
RowIterations<T> row_iterations(const EngineArgs<T>& a) {
    if constexpr (!LaneTraits<T>::is_int) {
        return kRowIterations<T, kFlooding, kMessages, TRANSFORM>;
    } else {
        const T ceiling = kFlooding || a.posterior_mag_max == T(0) ? a.mag_max : a.posterior_mag_max;
        const bool full = ceiling == LaneTraits<T>::type_mag_max();
        if constexpr (!kFlooding && std::is_same_v<T, std::int8_t>) {
            if (a.sticky_posterior) {
                return full ? kRowIterations<T, kFlooding, kMessages, TRANSFORM, true, true>
                            : kRowIterations<T, kFlooding, kMessages, TRANSFORM, false, true>;
            }
        }
        return full ? kRowIterations<T, kFlooding, kMessages, TRANSFORM, true>
                    : kRowIterations<T, kFlooding, kMessages, TRANSFORM>;
    }
}

template <typename T, bool kFlooding, bool kMessages>
RowIterations<T> row_iterations(const EngineArgs<T>& a) {
    return engine_has_transform(a) ? row_iterations<T, kFlooding, kMessages, true>(a)
                                   : row_iterations<T, kFlooding, kMessages, false>(a);
}

template <typename T, bool kFlooding, bool HISTORY>
void run_row_stream(const EngineArgs<T>& a) {
    using V = VLanes<T>;
    using v = typename V::v;
    using mask = typename V::mask;
    constexpr int W = V::W;

    const int bit_count = a.bit_count;
    const int check_count = a.check_count;
    const int* const csc_ptr = a.csc_ptr;
    const int* const csc_ind = a.csc_ind;
    const T* const __restrict priors = a.llr_q;
    const bool check_syndrome = a.check_syndrome;

    InterframeWorkspace transient_workspace;
    InterframeWorkspace& workspace =
        a.interframe_workspace != nullptr ? *a.interframe_workspace : transient_workspace;
    size_t at[kRowStreamCount];
    workspace.ensure(row_stream_layout<T>(check_count, bit_count, a.edge_count, resolved_max_row_degree(a), kFlooding,
                                          W * sizeof(T), at));
    unsigned char* const base = workspace.data();
    RowState<T> state;
    state.sums = reinterpret_cast<T*>(base + at[kRowSums]);
    T* before = reinterpret_cast<T*>(base + at[kRowBefore]);
    state.on_least = reinterpret_cast<T*>(base + at[kRowOnLeast]);
    state.otherwise = reinterpret_cast<T*>(base + at[kRowOtherwise]);
    state.messages = reinterpret_cast<T*>(base + at[kRowMessages]);
    state.bits = reinterpret_cast<typename V::bitpair*>(base + at[kRowMessages]);
    state.kept = reinterpret_cast<T*>(base + at[kRowKept]);
    mask* const __restrict syndrome = reinterpret_cast<mask*>(base + at[kRowSyndrome]);
    mask* const __restrict odd = reinterpret_cast<mask*>(base + at[kRowOdd]);
    mask* const __restrict decisions = reinterpret_cast<mask*>(base + at[kRowDecisions]);
    state.syndrome = syndrome;
    std::fill_n(syndrome, static_cast<size_t>(check_count), mask(0));

    const RowIterations<T> iterations = [&] {
        if constexpr (row_message_limit(kFlooding, W * sizeof(T)) == std::numeric_limits<size_t>::max()) {
            return row_iterations<T, kFlooding, true>(a);
        } else {
            return row_stream_keeps_messages(kFlooding, a.edge_count, W * sizeof(T))
                       ? row_iterations<T, kFlooding, true>(a)
                       : row_iterations<T, kFlooding, false>(a);
        }
    }();
    const auto seed = [&](T* posteriors, mask lanes) {
        for (int b = 0; b < bit_count; ++b) {
            V::blendstore(posteriors + static_cast<size_t>(b) * W, lanes, V::bcast(priors[b]));
        }
    };
    const auto seed_all = [&](T* posteriors) {
        for (int b = 0; b < bit_count; ++b) {
            V::store(posteriors + static_cast<size_t>(b) * W, V::bcast(priors[b]));
        }
    };

    int lane_shot[static_cast<size_t>(W)];
    int lane_iter[static_cast<size_t>(W)];
    int next = 0;
    uint64_t active = 0;
    const auto refill = [&](int l) {
        if (next >= a.shot_count) {
            lane_shot[l] = -1;
            active &= ~(1ull << l);
            return false;
        }
        const int shot = a.shot_ids[next++];
        lane_shot[l] = shot;
        lane_iter[l] = 0;
        active |= (1ull << l);
        const uint8_t* const sy = a.syndromes + static_cast<size_t>(shot) * a.syndrome_stride;
        const mask others = static_cast<mask>(~(mask(1) << l));
        const auto scatter = [&](auto bit_of) {
            for (int r = 0; r < check_count; ++r) {
                syndrome[r] = static_cast<mask>((syndrome[r] & others) | (static_cast<mask>(bit_of(r)) << l));
            }
        };
        if (a.syndromes_packed) {
            scatter([sy](int r) { return syndrome_bit_packed(sy, r) != 0; });
        } else {
            scatter([sy](int r) { return sy[r] != 0; });
        }
        return true;
    };
    for (int l = 0; l < W; ++l) {
        refill(l);
    }
    // Every lane starts, those without a shot as well: they compute with finite values.
    mask starting = V::kAll;
    seed_all(kFlooding ? before : state.sums);

    // An idle lane folds finite values; an integer plane needs no reset, as a lane's first round copies.
    [[maybe_unused]] T* const history = HISTORY ? a.history_lanes : nullptr;
    if constexpr (HISTORY && !LaneTraits<T>::is_int) {
        std::fill_n(history, static_cast<size_t>(bit_count) * W, T(0));
    }
    const v band = V::bcast(kFlooding ? bp::llr_zero_tolerance<T>() : T(0));
    // The parity of a round goes by the rows where so many lanes decide most bits as one, or where the last round
    // decided more than one column in twenty as one.
    bool by_rows = W > 16;
    while (active) {
        if (a.tile_metrics != nullptr) {
            ++a.tile_metrics->tile_iterations;
            a.tile_metrics->active_lane_iterations += static_cast<uint64_t>(std::popcount(active));
        }
        if constexpr (kFlooding) {
            seed_all(state.sums);
            state.before = before;
        }
        (starting != 0 ? iterations.starting : iterations.running)(a, state, starting);

        // One pass over the posteriors for the decisions and the history, and the parity of each check.
        [[maybe_unused]] const typename V::pred first = V::bits_to_pred(starting);
        const auto decided_lanes = [&](v posterior) {
            if constexpr (LaneTraits<T>::is_int) {
                return static_cast<uint64_t>(V::nonpos(posterior));
            } else {
                return static_cast<uint64_t>(V::le(posterior, band));
            }
        };
        const T* const posteriors = state.sums;  // A local, as the history's stores may alias the state.
        const auto posterior_of = [&, posteriors](int b) {
            const v posterior = V::load(posteriors + static_cast<size_t>(b) * W);
            if constexpr (HISTORY) {
                history_fold_lanes<V>(history + static_cast<size_t>(b) * W, posterior, first);
            }
            return posterior;
        };
        uint64_t mismatch = 0;
        int decided_count = 0;
        if (by_rows) {
            int b = 0;
            if constexpr (requires(typename V::pred p) { V::pred_bits_of_four(p, p, p, p); }) {
                const auto decided = [&](int bit) { return V::le_p(posterior_of(bit), band); };
                for (; b + 4 <= bit_count; b += 4) {
                    const uint32_t four =
                        V::pred_bits_of_four(decided(b), decided(b + 1), decided(b + 2), decided(b + 3));
                    std::memcpy(decisions + b, &four, sizeof(four));
                    decided_count += four != 0;
                }
            }
            for (; b < bit_count; ++b) {
                decisions[b] = static_cast<mask>(decided_lanes(posterior_of(b)));
                decided_count += decisions[b] != 0;
            }
            // Until no lane can converge.
            for (int r = 0; r < check_count && (mismatch & active) != active; ++r) {
                uint64_t parity = syndrome[r];
                for (int k = a.csr_ptr[r]; k < a.csr_ptr[r + 1]; ++k) {
                    parity ^= decisions[a.csr_ind[k]];
                }
                mismatch |= parity;
            }
        } else {
            // By the columns that some lane decides as one. Up to eight lanes mostly hold none on four bits, which one
            // test settles.
            constexpr int kColumns = 1024;
            int decided[kColumns];
            int listed = 0;
            const auto decide = [&](int b, v posterior) {
                decisions[b] = static_cast<mask>(decided_lanes(posterior));
                decided[listed] = b;
                listed += decisions[b] != 0;
            };
            std::copy_n(syndrome, check_count, odd);
            for (int b = 0; b < bit_count;) {
                const int end = std::min(bit_count, b + kColumns);
                listed = 0;
                for (; W <= 8 && b + 4 <= end; b += 4) {
                    const v four[] = {posterior_of(b), posterior_of(b + 1), posterior_of(b + 2), posterior_of(b + 3)};
                    if (decided_lanes(V::vmin(V::vmin(four[0], four[1]), V::vmin(four[2], four[3]))) == 0) {
                        std::fill_n(decisions + b, 4, mask(0));
                        continue;
                    }
                    for (int i = 0; i < 4; ++i) {
                        decide(b + i, four[i]);
                    }
                }
                for (; b < end; ++b) {
                    decide(b, posterior_of(b));
                }
                for (int i = 0; i < listed; ++i) {
                    const mask word = decisions[decided[i]];
                    for (int k = csc_ptr[decided[i]]; k < csc_ptr[decided[i] + 1]; ++k) {
                        odd[csc_ind[k]] = static_cast<mask>(odd[csc_ind[k]] ^ word);
                    }
                }
                decided_count += listed;
            }
            for (int r = 0; r < check_count; ++r) {
                mismatch |= odd[r];
            }
        }
        by_rows = W > 16 || decided_count > bit_count / 20;
        // Without check_syndrome no lane converges.
        if (!check_syndrome) {
            mismatch = ~uint64_t{0};
        }
        starting = 0;

        // The lanes that converged on a round that is checked, or that ran out of rounds, all published together.
        int retire_lane[static_cast<size_t>(W)];
        uint8_t* retire_out[static_cast<size_t>(W)];
        uint8_t retire_done[static_cast<size_t>(W)];
        int retire_count = 0;
        for (uint64_t left = active; left != 0; left &= left - 1) {
            const int l = std::countr_zero(left);
            ++lane_iter[l];
            const bool at_limit = lane_iter[l] >= lane_budget(a, lane_shot[l]);
            const bool due = at_limit || a.check_interval <= 1 || lane_iter[l] % a.check_interval == 0;
            const bool done = due && !((mismatch >> l) & 1);
            if (done || at_limit) {
                retire_lane[retire_count] = l;
                retire_out[retire_count] = a.out + static_cast<size_t>(lane_shot[l]) * a.out_stride;
                retire_done[retire_count] = static_cast<uint8_t>(done);
                ++retire_count;
            }
        }
        if (retire_count > 0) {
            spread_lanes_output(a, decisions, retire_lane, retire_out, retire_done, retire_count);
            export_lanes_posteriors<W>(a, state.sums, retire_lane, lane_shot, retire_done, retire_count);
            if constexpr (HISTORY) {
                export_lanes_history<W>(a, history, retire_lane, lane_shot, retire_done, retire_count);
            }
            for (int i = 0; i < retire_count; ++i) {
                const int l = retire_lane[i];
                const int shot = lane_shot[l];
                const bool done = retire_done[i] != 0;
                clear_exceptional(a, shot);
                publish_decode_status(a, shot, done, lane_iter[l]);
                if (done && a.publish_convergence != nullptr) {
                    a.publish_convergence(a.cutoff_context, shot, lane_iter[l]);
                }
                if (refill(l)) {
                    starting = static_cast<mask>(starting | (mask(1) << l));
                    if (a.tile_metrics != nullptr) {
                        ++a.tile_metrics->refill_events;
                    }
                }
            }
        }
        if constexpr (kFlooding) {
            std::swap(state.sums, before);
        }
        if (starting != 0) {
            seed(kFlooding ? before : state.sums, starting);
        }
    }
}

template <typename T, bool kFlooding>
void dispatch_row_stream(const EngineArgs<T>& a) {
    if (history_requested<T, VLanes<T>::W>(a)) {
        run_row_stream<T, kFlooding, true>(a);
    } else {
        run_row_stream<T, kFlooding, false>(a);
    }
}

}  // namespace

namespace {

// ---------------------------------------------------------------------------
// Inter-frame serial-vertical ("bitwise") min-sum (all lane types)
// ---------------------------------------------------------------------------
// Same lane machinery as run_row_stream (lane = shot, refill on retire, batched
// fresh-lane reset, batched retire burst, spread_lanes_bits decision
// extraction) around the two sweeps of vertical_sweeps.hpp.
//
//  * A fresh lane's slots take the priors, one an edge.
//  * An all-zero syndrome is answered at refill, as the scalar driver does
//    (publish_zero_syndrome_state: the zero correction, the priors as
//    posteriors, no iteration), so no lane takes such a shot.
template <typename T, bool TRANSFORM, bool STICKY = false, bool HISTORY = false>
void run_vertical_stream(const EngineArgs<T>& a) {
    using V = VLanes<T>;
    using v = typename V::v;
    using mask = typename V::mask;
    constexpr int W = V::W;

    const int nb = a.bit_count;
    const int nc = a.check_count;
    const ColumnVisit visit = column_visit(a);
    // Raw callers retain the derive-on-zero fallback; decoder-owned calls
    // take the configured O(1) branch and never rescan CSC per batch block.
    const bool allow_zero = allows_zero_syndrome_shortcut(a);
    const int max_col_degree = resolved_max_col_degree(a);

    // The streams live in the decoder's per-worker InterframeWorkspace; a raw
    // call without one owns its own.
    InterframeWorkspace transient_workspace;
    InterframeWorkspace& workspace =
        a.interframe_workspace != nullptr ? *a.interframe_workspace
                                          : transient_workspace;
    size_t stream_offs[kVerticalInterframeStreamCount];
    const size_t workspace_bytes = vertical_interframe_stream_layout<T>(
        nc, nb, a.edge_count, max_col_degree, static_cast<size_t>(W) * sizeof(T),
        sizeof(mask), stream_offs);
    workspace.ensure(workspace_bytes);
    unsigned char* const base = workspace.data();
    VerticalState<T, V> state;
    state.visit = visit;
    state.row_ptr = a.csr_ptr;
    state.priors = a.llr_q;
    state.slots = reinterpret_cast<T*>(base + stream_offs[kVerticalSlots]);
    state.posteriors = reinterpret_cast<T*>(base + stream_offs[kVerticalPosterior]);
    state.running = reinterpret_cast<T*>(base + stream_offs[kVerticalRunning]);
    state.partial = reinterpret_cast<T*>(base + stream_offs[kVerticalPartial]);
    state.sent = reinterpret_cast<T*>(base + stream_offs[kVerticalSent]);
    mask* const syndm =
        reinterpret_cast<mask*>(base + stream_offs[kVerticalSyndrome]);
    state.syndrome = syndm;
    T* const dl = state.posteriors;
    uint64_t* const decm =
        reinterpret_cast<uint64_t*>(base + stream_offs[kVerticalDecision]);
    std::fill_n(state.slots, static_cast<size_t>(a.edge_count) * W, T(0));
    std::fill_n(dl, static_cast<size_t>(nb) * W, T(0));
    std::fill_n(syndm, static_cast<size_t>(nc), mask(0));
    std::fill_n(decm, static_cast<size_t>(nb), uint64_t{0});

    const int* const ptr = a.csr_ptr;
    const int* const ind = a.csr_ind;
    // Hoisted for the per-iteration fresh-reset loops: the masked stores would
    // otherwise force a re-load of the EngineArgs field on every iteration.
    const T* const llr_q = a.llr_q;

    const VerticalRule<T> rule = vertical_rule(a);
    const bool check_syndrome = a.check_syndrome;

    int lane_shot[static_cast<size_t>(W)];
    int lane_iter[static_cast<size_t>(W)];
    int next = 0;
    uint64_t active = 0;
    mask fresh = 0;

    const auto refill = [&](int l) {
        const mask bit = static_cast<mask>(mask(1) << l);
        for (;;) {
            if (next >= a.shot_count) {
                // Idle lane: still give it a clean reset (zero syndrome) so it
                // rides along on well-behaved numbers.
                lane_shot[l] = -1;
                active &= ~(1ull << l);
                fresh = static_cast<mask>(fresh | bit);
                for (int r = 0; r < nc; ++r) {
                    syndm[static_cast<size_t>(r)] =
                        static_cast<mask>(syndm[static_cast<size_t>(r)] &
                                          static_cast<mask>(~bit));
                }
                return;
            }
            const int shot = a.shot_ids[next++];
            const uint8_t* sy =
                a.syndromes + static_cast<size_t>(shot) * a.syndrome_stride;
            bool all_zero = allow_zero;
            if (all_zero && a.syndromes_packed) {
                for (int r = 0; r < nc; ++r) {
                    if (syndrome_bit_packed(sy, r)) { all_zero = false; break; }
                }
            } else if (all_zero) {
                for (int r = 0; r < nc; ++r) {
                    if (sy[r] != 0) { all_zero = false; break; }
                }
            }
            if (all_zero && allow_zero) {
                // publish_zero_syndrome_state: zero correction,
                // priors as posteriors, zero iterations. No lane time spent.
                clear_exceptional(a, shot);
                publish_zero_decisions(a, shot);
                publish_decode_status(a, shot, true, 0);
                if (a.posteriors_out && !a.posteriors_only_failed) {
                    std::copy(llr_q, llr_q + nb,
                              a.posteriors_out +
                                  static_cast<size_t>(shot) * a.posterior_stride);
                }
                continue;
            }
            lane_shot[l] = shot;
            lane_iter[l] = 0;
            active |= (1ull << l);
            fresh = static_cast<mask>(fresh | bit);
            if (a.syndromes_packed) {
                for (int r = 0; r < nc; ++r) {
                    syndm[static_cast<size_t>(r)] = static_cast<mask>(
                        (syndm[static_cast<size_t>(r)] & static_cast<mask>(~bit)) |
                        (syndrome_bit_packed(sy, r) ? bit : mask(0)));
                }
            } else {
                for (int r = 0; r < nc; ++r) {
                    syndm[static_cast<size_t>(r)] = static_cast<mask>(
                        (syndm[static_cast<size_t>(r)] & static_cast<mask>(~bit)) |
                        (static_cast<mask>(sy[r] != 0) << l));
                }
            }
            return;
        }
    };
    for (int l = 0; l < W; ++l) {
        lane_shot[l] = -1;
        lane_iter[l] = 0;
        refill(l);
    }

    // The history plane, as in run_row_stream (no reset on an integer lane).
    [[maybe_unused]] T* const hist = HISTORY ? a.history_lanes : nullptr;
    if constexpr (HISTORY && !LaneTraits<T>::is_int) {
        std::fill_n(hist, static_cast<size_t>(nb) * W, T(0));
    }
    while (active) {
        [[maybe_unused]] const mask first = fresh;
        // The vertical stream's round-level witness; the horizontal one above
        // carries the same three lines and the same argument for their cost.
        if (a.tile_metrics != nullptr) {
            ++a.tile_metrics->tile_iterations;
            a.tile_metrics->active_lane_iterations +=
                static_cast<uint64_t>(std::popcount(active));
        }
        if (fresh) {
            for (int step = 0; step < nb; ++step) {
                const int column = visit.order != nullptr ? visit.order[step] : step;
                const v prior = V::bcast(llr_q[static_cast<size_t>(column)]);
                for (int slot = visit.ptr[step]; slot < visit.ptr[step + 1]; ++slot) {
                    V::blendstore(state.slots + static_cast<size_t>(slot) * W, fresh, prior);
                }
            }
            fresh = 0;
        }

        vertical_sweeps<TRANSFORM, STICKY>(state, rule, [](int, int) { return false; });

        // Strict hard decisions (v <= 0) for every lane, then per-row parity
        // against the per-lane syndromes. The history plane folds in the
        // same pass.
        if constexpr (HISTORY) {
            const typename V::pred first_p = V::bits_to_pred(first);
            for (int b = 0; b < nb; ++b) {
                const v p = V::load(dl + static_cast<size_t>(b) * W);
                decm[static_cast<size_t>(b)] = static_cast<uint64_t>(V::nonpos(p));
                history_fold_lanes<V>(hist + static_cast<size_t>(b) * W, p, first_p);
            }
        } else {
            for (int b = 0; b < nb; ++b) {
                decm[static_cast<size_t>(b)] =
                    static_cast<uint64_t>(V::nonpos(V::load(dl + static_cast<size_t>(b) * W)));
            }
        }
        // check_syndrome=False: no parity test, every lane mismatched (see
        // run_row_stream).
        uint64_t mismatch = check_syndrome ? 0 : ~uint64_t{0};
        for (int r = 0; check_syndrome && r < nc; ++r) {
            uint64_t acc = 0;
            for (int k = ptr[r]; k < ptr[r + 1]; ++k) {
                acc ^= decm[static_cast<size_t>(ind[k])];
            }
            mismatch |= (acc ^ static_cast<uint64_t>(syndm[static_cast<size_t>(r)]));
            if ((mismatch & active) == active) {
                break;
            }
        }

        int retire_lane[static_cast<size_t>(W)];
        uint8_t* retire_out[static_cast<size_t>(W)];
        uint8_t retire_done[static_cast<size_t>(W)];
        int retire_count = 0;
        for (int l = 0; l < W; ++l) {
            if (!(active & (1ull << l))) {
                continue;
            }
            ++lane_iter[l];
            const bool at_limit = lane_iter[l] >= lane_budget(a, lane_shot[l]);
            const bool due = (a.check_interval <= 1) ||
                             (lane_iter[l] % a.check_interval == 0) || at_limit;
            const bool done = due && !((mismatch >> l) & 1);
            if (done || at_limit) {
                retire_lane[retire_count] = l;
                retire_out[retire_count] =
                    a.out + static_cast<size_t>(lane_shot[l]) * a.out_stride;
                retire_done[retire_count] = static_cast<uint8_t>(done);
                ++retire_count;
            }
        }
        if (retire_count > 0) {
            spread_lanes_output(a, decm, retire_lane, retire_out, retire_done,
                                retire_count);
            export_lanes_posteriors<W>(a, dl, retire_lane, lane_shot,
                                       retire_done, retire_count);
            if constexpr (HISTORY) {
                export_lanes_history<W>(a, hist, retire_lane, lane_shot,
                                        retire_done, retire_count);
            }
            for (int i = 0; i < retire_count; ++i) {
                const int l = retire_lane[i];
                const int shot = lane_shot[l];
                const bool done = retire_done[i] != 0;
                clear_exceptional(a, shot);
                publish_decode_status(a, shot, done, lane_iter[l]);
                if (done && a.publish_convergence != nullptr) {
                    a.publish_convergence(a.cutoff_context, shot, lane_iter[l]);
                }
                const int queued_before = next;
                refill(l);
                if (a.tile_metrics != nullptr && next != queued_before) {
                    ++a.tile_metrics->refill_events;
                }
            }
        }
    }
}

}  // namespace

template <typename T, bool TRANSFORM, bool STICKY = false>
static void run_vertical_stream_or_history(const EngineArgs<T>& a,
                                           bool history) {
    if (history) {
        run_vertical_stream<T, TRANSFORM, STICKY, true>(a);
    } else {
        run_vertical_stream<T, TRANSFORM, STICKY>(a);
    }
}

// Chooses the instantiation once a call. The int8 lane's posterior freeze
// (sticky_posterior) is one of its template parameters.
template <typename T>
static void dispatch_vertical(const EngineArgs<T>& a) {
    const bool history = a.history_out != nullptr &&
                         history_requested<T, VLanes<T>::W>(a);
    // The round-minimum history of a floating lane: its own instantiation.
    if constexpr (!LaneTraits<T>::is_int) {
        if (history) {
            if (engine_has_offset_or_normalization(a)) {
                run_vertical_stream<T, true, false, true>(a);
            } else {
                run_vertical_stream<T, false, false, true>(a);
            }
            return;
        }
    }
    if constexpr (std::is_same_v<T, int8_t>) {
        if (a.sticky_posterior) {
            if (engine_has_offset_or_normalization(a)) {
                run_vertical_stream_or_history<T, true, true>(a, history);
            } else {
                run_vertical_stream_or_history<T, false, true>(a, history);
            }
            return;
        }
    }
    if (engine_has_offset_or_normalization(a)) {
        run_vertical_stream_or_history<T, true>(a, history);
    } else {
        run_vertical_stream_or_history<T, false>(a, history);
    }
}

void LDPC_SIMD_SYM(serial_vertical_minsum)(const EngineArgs<float>& a) {
    dispatch_vertical<float>(a);
}
void LDPC_SIMD_SYM(serial_vertical_minsum)(const EngineArgs<double>& a) {
    dispatch_vertical<double>(a);
}
// Integer lanes: the same iteration with saturating sums. int16 holds twice
// the shots of float in the same memory, int8 four times.
void LDPC_SIMD_SYM(serial_vertical_minsum)(const EngineArgs<int16_t>& a) {
    dispatch_vertical<int16_t>(a);
}
void LDPC_SIMD_SYM(serial_vertical_minsum)(const EngineArgs<int8_t>& a) {
    dispatch_vertical<int8_t>(a);
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------
void LDPC_SIMD_SYM(layered_minsum)(const EngineArgs<float>& a) {
    dispatch_row_stream<float, false>(a);
}
void LDPC_SIMD_SYM(layered_minsum)(const EngineArgs<double>& a) {
    dispatch_row_stream<double, false>(a);
}
void LDPC_SIMD_SYM(layered_minsum)(const EngineArgs<int16_t>& a) {
    dispatch_row_stream<int16_t, false>(a);
}
void LDPC_SIMD_SYM(layered_minsum)(const EngineArgs<int8_t>& a) {
    dispatch_row_stream<int8_t, false>(a);
}
void LDPC_SIMD_SYM(single_scan_flooding)(const EngineArgs<float>& a) {
    dispatch_row_stream<float, true>(a);
}
void LDPC_SIMD_SYM(single_scan_flooding)(const EngineArgs<double>& a) {
    dispatch_row_stream<double, true>(a);
}
void LDPC_SIMD_SYM(single_scan_flooding)(const EngineArgs<int16_t>& a) {
    dispatch_row_stream<int16_t, true>(a);
}
void LDPC_SIMD_SYM(single_scan_flooding)(const EngineArgs<int8_t>& a) {
    dispatch_row_stream<int8_t, true>(a);
}

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_SIMD_ISA_*
