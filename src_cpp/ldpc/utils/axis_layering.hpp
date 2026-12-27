// axis_layering.hpp
//
// Splits one axis of a parity-check matrix into sets of units that can be
// updated together. It holds the incidence views, the level pass that finds the
// waves of an order, the colouring that builds layers, and the check of layers
// that a caller supplies. The layered member generator, the schedule
// fingerprint and the node-lane layout all use this one implementation;
// axis_layer_plan.hpp keeps the results.
//
// Notation:
//
// - H: the parity-check matrix, C checks by N bits, with nnz ones.
// - axis: horizontal, where the units are checks, or vertical, where they are
//   bits. An opposite entry is an element of the other dimension.
// - conflict: two units share an opposite entry, so they do not commute.
// - level, wave: the depth of a unit in the dependences of an order
//   (build_schedule_levels); a wave is one level.
// - layer: one block of the partition of the axis, either a class of
//   build_colouring, free of conflicts inside, or a group of the caller's
//   `layers=` (colouring_from_groups), checked but not coloured again. L is the
//   number of layers.
// - DSATUR: greedy colouring that takes the unit with the most colours among
//   its neighbours first (Brelaz 1979). WeightAscending: first fit by ascending
//   weight, whose classes keep the order in which they were created, because
//   that is the layer order.
//
// Units without a conflict read and write disjoint memory in the serial
// kernels, and the rules that depend on order (which edge wins a tie of the
// minimum, the sign of zero, the fold of the two minima) act inside one unit.
// Hence the units of a wave commute. Layers and waves are different partitions;
// axis_layer_plan.hpp says how they relate.
//
// Cost: the level pass takes O(units + nnz) an order. The colouring walks
// incident edges and never builds a conflict graph or H H^T. Its cache of
// neighbour colours is bounded by the incidence, and colours beyond it are
// found by scanning neighbours. Balancing takes at most eight passes. All of it
// runs at setup, never in an iteration.

#ifndef LDPC_UTILS_AXIS_LAYERING_HPP
#define LDPC_UTILS_AXIS_LAYERING_HPP

#include "../core/error.hpp"
#include "../core/pcm.hpp"
#include "colouring_options.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace ldpc {
namespace axis_layering {

// Column-major transpose of a PCM's CSR view (`out_ptr` has bit_count + 1
// entries; `out_ind` lists each column's rows ascending). A local transpose
// rather than PCM::ensure_csc() because the const generator paths and the
// trace counter must never mutate a caller-owned matrix's cache
// policy. H*H^T / H^T*H are never materialised.
inline void build_transpose(const PCM& pcm,
                            std::vector<int>& out_ptr,
                            std::vector<int>& out_ind) {
    out_ptr.assign(static_cast<std::size_t>(pcm.bit_count) + 1, 0);
    out_ind.assign(static_cast<std::size_t>(pcm.edge_count), 0);
    for (int edge = 0; edge < pcm.edge_count; ++edge) {
        ++out_ptr[static_cast<std::size_t>(
            pcm.csr_ind[static_cast<std::size_t>(edge)] + 1)];
    }
    for (int column = 0; column < pcm.bit_count; ++column) {
        out_ptr[static_cast<std::size_t>(column + 1)] +=
            out_ptr[static_cast<std::size_t>(column)];
    }
    std::vector<int> cursor = out_ptr;
    for (int row = 0; row < pcm.check_count; ++row) {
        const int begin = pcm.csr_ptr[static_cast<std::size_t>(row)];
        const int end = pcm.csr_ptr[static_cast<std::size_t>(row + 1)];
        for (int slot = begin; slot < end; ++slot) {
            const int column = pcm.csr_ind[static_cast<std::size_t>(slot)];
            out_ind[static_cast<std::size_t>(
                cursor[static_cast<std::size_t>(column)]++)] = row;
        }
    }
}

// Bipartite incidence views of one axis: `unit_ptr/unit_ind` maps a scheduled
// unit to the opposite-dimension entries it touches, and `opposite_ptr/
// opposite_ind` maps back. Two units conflict exactly when they share an
// opposite entry, so a conflict-neighbour walk is
// `for e in unit_ind[u]: for v in opposite_ind[e]`. This is the "implicit
// conflict relation via incident-edge walks" the layered generator colours
// over; no conflict matrix is ever built.
struct AxisIncidence {
    const int* unit_ptr = nullptr;
    const int* unit_ind = nullptr;
    const int* opposite_ptr = nullptr;
    const int* opposite_ind = nullptr;
    int unit_count = 0;
    int opposite_count = 0;
};

// Builds the transpose into `storage_ptr/storage_ind` and returns views into
// it plus the PCM's own CSR. The caller owns the storage lifetime.
inline AxisIncidence axis_incidence(const PCM& pcm,
                                    bool horizontal,
                                    std::vector<int>& storage_ptr,
                                    std::vector<int>& storage_ind) {
    build_transpose(pcm, storage_ptr, storage_ind);
    AxisIncidence view;
    if (horizontal) {
        view.unit_ptr = pcm.csr_ptr.data();
        view.unit_ind = pcm.csr_ind.data();
        view.opposite_ptr = storage_ptr.data();
        view.opposite_ind = storage_ind.data();
        view.unit_count = pcm.check_count;
        view.opposite_count = pcm.bit_count;
    } else {
        view.unit_ptr = storage_ptr.data();
        view.unit_ind = storage_ind.data();
        view.opposite_ptr = pcm.csr_ptr.data();
        view.opposite_ind = pcm.csr_ind.data();
        view.unit_count = pcm.bit_count;
        view.opposite_count = pcm.check_count;
    }
    return view;
}

// Level pass. `unit_ptr`/`unit_ind` is the scheduled axis's incidence view
// (CSR for horizontal, CSC for vertical); `order` is the member's permutation.
// Fills `unit_level` (size unit_count, indexed by unit id) and uses
// `opposite_level` (size opposite_count) as the "latest level that touched this
// opposite entry" running state. Returns the maximum level.
//
// Both scratch vectors are caller-owned so a whole member set is levelled
// with two allocations. `order` is a span so the member-order
// pointer the node-lane layout holds and the `std::vector<int>` the generator
// and the fingerprint hold reach the same pass without a copy.
inline int build_schedule_levels(const int* unit_ptr,
                                 const int* unit_ind,
                                 std::span<const int> order,
                                 int unit_count,
                                 int opposite_count,
                                 std::vector<int>& unit_level,
                                 std::vector<int>& opposite_level) {
    unit_level.assign(static_cast<std::size_t>(unit_count), 0);
    opposite_level.assign(static_cast<std::size_t>(opposite_count), 0);
    int max_level = 0;
    for (const int unit : order) {
        const auto index = static_cast<std::size_t>(unit);
        const int begin = unit_ptr[index];
        const int end = unit_ptr[index + 1];
        int level = 1;
        for (int slot = begin; slot < end; ++slot) {
            const int neighbour =
                opposite_level[static_cast<std::size_t>(unit_ind[slot])];
            if (neighbour >= level) {
                level = neighbour + 1;
            }
        }
        unit_level[index] = level;
        if (level > max_level) {
            max_level = level;
        }
        for (int slot = begin; slot < end; ++slot) {
            opposite_level[static_cast<std::size_t>(unit_ind[slot])] = level;
        }
    }
    return max_level;
}

// Stable level sets of one complete order. Wave w in [1, wave_count] owns
// ordered[wave_begin[w] .. wave_begin[w + 1]); the unused level zero keeps
// wave_begin[0] == wave_begin[1] == 0. Empty axes have no waves.
struct WaveDecomposition {
    int wave_count = 0;
    std::vector<int> wave_begin;
    std::vector<int> ordered;
};

// Finish the stable buckets after a caller's level-only admission screen.
// `order`, `unit_levels` and `wave_count` must come from the same validated
// order/graph passed to build_schedule_levels. No incidence walk is repeated.
inline void build_wave_decomposition_from_levels(
    std::span<const int> order, std::span<const int> unit_levels,
    int wave_count, WaveDecomposition& out) {
    out.wave_count = wave_count;
    out.wave_begin.assign(static_cast<std::size_t>(wave_count) + 2U, 0);
    for (const int level : unit_levels) {
        ++out.wave_begin[static_cast<std::size_t>(level) + 1U];
    }
    for (std::size_t index = 1; index < out.wave_begin.size(); ++index) {
        out.wave_begin[index] += out.wave_begin[index - 1U];
    }
    // Stable counting sort preserves ties in a later within-wave degree sort.
    out.ordered.resize(order.size());
    std::vector<int> cursor = out.wave_begin;
    for (const int unit : order) {
        const std::size_t wave = static_cast<std::size_t>(
            unit_levels[static_cast<std::size_t>(unit)]);
        out.ordered[static_cast<std::size_t>(cursor[wave]++)] = unit;
    }
}

// The earliest legal wave for each unit in the supplied serial order.
// Every conflicting predecessor must finish first, so its wave plus one is
// a lower bound; build_schedule_levels attains their maximum for every unit.
// The resulting depth is therefore minimal while preserving this order's
// dependencies. It is not a minimum colouring over all possible orders.
//
// Geometry comes from a validated sparse matrix. Validate the complete order
// before indexing it, including for read-only inspection at a public boundary.
// Scratch is caller-owned and reused across paths. This is a setup utility;
// decoders retain its result and never call it during an iteration.
inline void build_wave_decomposition(const int* unit_ptr,
                                     const int* unit_ind,
                                     std::span<const int> order,
                                     int unit_count,
                                     int opposite_count,
                                     WaveDecomposition& out,
                                     std::vector<int>& unit_scratch,
                                     std::vector<int>& opposite_scratch) {
    if (unit_count < 0 || opposite_count < 0 ||
        order.size() != static_cast<std::size_t>(unit_count)) {
        LDPC_THROW("axis layer plan: the member order does not match the axis unit count");
    }
    unit_scratch.assign(static_cast<std::size_t>(unit_count), 0);
    for (const int unit : order) {
        if (unit < 0 || unit >= unit_count) {
            LDPC_THROW("axis layer plan: member order contains an out-of-range unit");
        }
        if (unit_scratch[static_cast<std::size_t>(unit)]++ != 0) {
            LDPC_THROW("axis layer plan: member order repeats a unit");
        }
    }
    const int waves = build_schedule_levels(
        unit_ptr, unit_ind, order, unit_count, opposite_count,
        unit_scratch, opposite_scratch);
    build_wave_decomposition_from_levels(order, unit_scratch, waves, out);
}

// None keeps the colouring as built (DSATUR: a deterministic few-colour
// heuristic). Nodes and Degree retain its colour count and reduce class-size or incident-edge
// load imbalance. No mode proves global minimum colours or equitable classes.
enum class LayerBalance { None, Nodes, Degree };

// One conflict-graph colouring, held as a partition of the axis's units.
struct Colouring {
    // layer_of[unit] in [0, layer_count).
    std::vector<int> layer_of;
    // Units of each layer, ascending unit index (WeightAscending: visiting
    // order); concatenated in some layer order they are one layered `order`.
    std::vector<std::vector<int>> layers;
};

// DSATUR (Brelaz 1979) over the implicit conflict relation: two units conflict
// when they share an opposite-dimension entry; neighbours are enumerated by
// walking incident edges and de-duplicated with a stamp array, so the
// conflict matrix is never built. Vertex choice is deterministic and
// seed-independent (max saturation, max conflict degree, smallest index), so
// the colouring is a pure function of (matrix, axis): one colouring for the
// whole ensemble.
inline Colouring dsatur_colouring(
    const AxisIncidence& axis) {
    const int unit_count = axis.unit_count;
    Colouring result;
    result.layer_of.assign(static_cast<std::size_t>(unit_count), -1);
    if (unit_count <= 0) {
        return result;
    }

    // Pass 1: exact conflict degree per unit (deduplicated).
    std::vector<int> degree(static_cast<std::size_t>(unit_count), 0);
    std::vector<int> stamp(static_cast<std::size_t>(unit_count), -1);
    int max_degree = 0;
    for (int unit = 0; unit < unit_count; ++unit) {
        int count = 0;
        stamp[static_cast<std::size_t>(unit)] = unit;
        for (int slot = axis.unit_ptr[unit]; slot < axis.unit_ptr[unit + 1];
             ++slot) {
            const int opposite = axis.unit_ind[slot];
            for (int back = axis.opposite_ptr[opposite];
                 back < axis.opposite_ptr[opposite + 1]; ++back) {
                const int neighbour = axis.opposite_ind[back];
                if (stamp[static_cast<std::size_t>(neighbour)] != unit) {
                    stamp[static_cast<std::size_t>(neighbour)] = unit;
                    ++count;
                }
            }
        }
        degree[static_cast<std::size_t>(unit)] = count;
        if (count > max_degree) {
            max_degree = count;
        }
    }

    // Cache low colours up to an incidence-sized budget: at most
    // 8 * (units + nnz) bytes, including one word for an isolated unit.
    // A high-conflict opposite entry must not allocate a quadratic bitmap.
    // Uncached colours use the same membership test through incident edges.
    const std::size_t units = static_cast<std::size_t>(unit_count);
    const std::size_t word_budget = units +
        static_cast<std::size_t>(axis.unit_ptr[unit_count]);
    const std::size_t colour_words = std::min(
        (static_cast<std::size_t>(max_degree) + 64U) / 64U,
        word_budget / units);
    std::vector<uint64_t> saturation_bits(
        static_cast<std::size_t>(unit_count) * colour_words, 0ULL);
    std::vector<int> saturation(static_cast<std::size_t>(unit_count), 0);

    // One heap entry per uncoloured unit, ordered by (-saturation, -degree,
    // unit) and updated in place: stale entries would hold quadratic memory on
    // a clique. Saturation only increases, so a key change needs only sift-up. Heap positions are construction scratch.
    std::vector<int> queue(units), position(units);
    std::iota(queue.begin(), queue.end(), 0);
    const auto higher_priority = [&](int left, int right) {
        const auto a = static_cast<std::size_t>(left);
        const auto b = static_cast<std::size_t>(right);
        if (saturation[a] != saturation[b]) return saturation[a] > saturation[b];
        if (degree[a] != degree[b]) return degree[a] > degree[b];
        return left < right;
    };
    std::sort(queue.begin(), queue.end(), higher_priority);
    for (std::size_t index = 0; index < units; ++index)
        position[static_cast<std::size_t>(queue[index])] = static_cast<int>(index);
    const auto exchange = [&](std::size_t a, std::size_t b) {
        std::swap(queue[a], queue[b]);
        position[static_cast<std::size_t>(queue[a])] = static_cast<int>(a);
        position[static_cast<std::size_t>(queue[b])] = static_cast<int>(b);
    };
    const auto promote = [&](int candidate) {
        auto index = static_cast<std::size_t>(position[static_cast<std::size_t>(candidate)]);
        while (index != 0) {
            const std::size_t parent = (index - 1U) / 2U;
            if (!higher_priority(queue[index], queue[parent])) break;
            exchange(index, parent);
            index = parent;
        }
    };

    // Reuse stamps after degree discovery without adding the unit count, which
    // could overflow an int on an exceptionally large axis.
    std::fill(stamp.begin(), stamp.end(), -1);
    std::vector<int> neighbour_buffer;
    std::vector<int> colour_stamp;
    int layer_count = 0;
    while (!queue.empty()) {
        const int unit = queue.front();
        exchange(0, queue.size() - 1U);
        queue.pop_back();
        std::size_t index = 0;
        while (2U * index + 1U < queue.size()) {
            std::size_t child = 2U * index + 1U;
            if (child + 1U < queue.size() &&
                higher_priority(queue[child + 1U], queue[child])) ++child;
            if (!higher_priority(queue[child], queue[index])) break;
            exchange(index, child);
            index = child;
        }

        const uint64_t* bits =
            saturation_bits.data() +
            static_cast<std::size_t>(unit) * colour_words;
        int colour = 0;
        while (static_cast<std::size_t>(colour) / 64U < colour_words &&
               (bits[static_cast<std::size_t>(colour) / 64U] &
                (1ULL << (static_cast<unsigned>(colour) % 64U))) != 0ULL) {
            ++colour;
        }
        if (static_cast<std::size_t>(colour) / 64U == colour_words) {
            // All cached colours are forbidden. Mark the remaining colours
            // directly from assigned neighbours and take their first gap.
            if (colour_stamp.empty())
                colour_stamp.assign(static_cast<std::size_t>(max_degree) + 1U, -1);
            for (int slot = axis.unit_ptr[unit]; slot < axis.unit_ptr[unit + 1]; ++slot) {
                const int opposite = axis.unit_ind[slot];
                for (int back = axis.opposite_ptr[opposite];
                     back < axis.opposite_ptr[opposite + 1]; ++back) {
                    const int used = result.layer_of[static_cast<std::size_t>(axis.opposite_ind[back])];
                    if (used >= 0) colour_stamp[static_cast<std::size_t>(used)] = unit;
                }
            }
            while (colour_stamp[static_cast<std::size_t>(colour)] == unit) ++colour;
        }
        const bool new_colour = colour == layer_count;
        result.layer_of[static_cast<std::size_t>(unit)] = colour;
        if (new_colour) ++layer_count;

        // Propagate the new colour to the uncoloured conflict neighbours.
        neighbour_buffer.clear();
        stamp[static_cast<std::size_t>(unit)] = unit;
        for (int slot = axis.unit_ptr[unit]; slot < axis.unit_ptr[unit + 1];
             ++slot) {
            const int opposite = axis.unit_ind[slot];
            for (int back = axis.opposite_ptr[opposite];
                 back < axis.opposite_ptr[opposite + 1]; ++back) {
                const int neighbour = axis.opposite_ind[back];
                if (stamp[static_cast<std::size_t>(neighbour)] ==
                    unit) {
                    continue;
                }
                stamp[static_cast<std::size_t>(neighbour)] = unit;
                if (result.layer_of[static_cast<std::size_t>(neighbour)] >= 0) {
                    continue;
                }
                neighbour_buffer.push_back(neighbour);
            }
        }
        const std::size_t word = static_cast<std::size_t>(colour) / 64U;
        const uint64_t mask = 1ULL << (static_cast<unsigned>(colour) % 64U);
        for (const int neighbour : neighbour_buffer) {
            if (word < colour_words) {
                uint64_t& neighbour_word = saturation_bits[
                    static_cast<std::size_t>(neighbour) * colour_words + word];
                if ((neighbour_word & mask) != 0ULL) continue;
                neighbour_word |= mask;
            } else if (!new_colour) {
                // A newly opened colour cannot have occurred earlier. For a
                // reused uncached colour, exclude the unit just assigned and
                // ask whether this neighbour already saw that exact colour.
                bool already_seen = false;
                for (int slot = axis.unit_ptr[neighbour];
                     slot < axis.unit_ptr[neighbour + 1] && !already_seen; ++slot) {
                    const int opposite = axis.unit_ind[slot];
                    for (int back = axis.opposite_ptr[opposite];
                         back < axis.opposite_ptr[opposite + 1]; ++back) {
                        const int other = axis.opposite_ind[back];
                        if (other != unit && result.layer_of[static_cast<std::size_t>(other)] == colour) {
                            already_seen = true;
                            break;
                        }
                    }
                }
                if (already_seen) continue;
            }
            ++saturation[static_cast<std::size_t>(neighbour)];
            promote(neighbour);
        }
    }

    result.layers.assign(static_cast<std::size_t>(layer_count), {});
    for (int unit = 0; unit < unit_count; ++unit) {
        result.layers[static_cast<std::size_t>(
                          result.layer_of[static_cast<std::size_t>(unit)])]
            .push_back(unit);
    }
    return result;
}

// The trace-identity guarantee: every pair of layers carries at least one
// conflicting cross pair, so distinct layer orders are distinct traces (else
// swapping two layers would commute and one decoder would wear two
// fingerprints). It holds for any first-fit colouring as a theorem: DSATUR
// gives each unit the smallest colour not used by a coloured conflict
// neighbour, so a unit of colour j has a neighbour of every colour i < j.
// This function therefore verifies rather than repairs; the throw guards a
// colouring that is not first-fit. O(sum of conflict degrees).
inline void verify_layer_pairs_conflict(
    const AxisIncidence& axis,
    const Colouring& colouring) {
    const int layer_count = static_cast<int>(colouring.layers.size());
    if (layer_count < 2) {
        return;
    }
    // One stamp per colour, reused for each source layer. Even a clique
    // needs O(colours) verification scratch, never a dense colour-pair matrix.
    std::vector<int> adjacent(static_cast<std::size_t>(layer_count), -1);
    bool commuting_pair = false;
    for (int own = 0; own < layer_count; ++own) {
        for (const int unit : colouring.layers[static_cast<std::size_t>(own)]) {
            for (int slot = axis.unit_ptr[unit]; slot < axis.unit_ptr[unit + 1]; ++slot) {
                const int opposite = axis.unit_ind[slot];
                for (int back = axis.opposite_ptr[opposite]; back < axis.opposite_ptr[opposite + 1]; ++back) {
                    const int neighbour = axis.opposite_ind[back];
                    if (neighbour == unit) continue;
                    const int other = colouring.layer_of[static_cast<std::size_t>(neighbour)];
                    if (other == own) {
                        LDPC_THROW("layered colouring is not proper: two units of one layer conflict");
                    }
                    adjacent[static_cast<std::size_t>(other)] = own;
                }
            }
        }
        for (int other = own + 1; other < layer_count; ++other)
            commuting_pair |= adjacent[static_cast<std::size_t>(other)] != own;
    }
    // An improper colouring is diagnosed ahead of commuting pairs.
    if (commuting_pair) {
        LDPC_THROW("layered colouring has two commuting layers, so distinct layer orders would be trace-equivalent");
    }
}

// Canonical layer labelling: ascending smallest-unit-index. DSATUR's own colour
// indices depend on its visiting order, so relabelling here is what makes
// member zero's identity layer order reproducible from the partition alone.
inline void canonicalise_layers(Colouring& colouring) {
    std::sort(colouring.layers.begin(), colouring.layers.end(),
              [](const std::vector<int>& left, const std::vector<int>& right) {
                  if (left.empty() || right.empty()) {
                      return right.empty() && !left.empty();
                  }
                  return left.front() < right.front();
              });
    for (std::size_t layer = 0; layer < colouring.layers.size(); ++layer) {
        for (const int unit : colouring.layers[layer]) {
            colouring.layer_of[static_cast<std::size_t>(unit)] =
                static_cast<int>(layer);
        }
    }
}

// Setup-only local improvement over the implicit conflict relation. Each move
// strictly decreases sum(class_load^2), preserves nonempty classes and never
// introduces a conflict. Eight passes bound work; local minima are permitted.
// Unlike DSATUR, a balanced partition need not have a conflict between every
// pair of classes, so distinct class permutations need not be distinct traces.
inline void balance_colouring(const AxisIncidence& axis, Colouring& colouring,
                              LayerBalance balance) {
    if (balance == LayerBalance::None || colouring.layers.size() < 2) return;
    const auto count = static_cast<std::size_t>(axis.unit_count);
    const auto colours = colouring.layers.size();
    std::vector<int> weights(count, 1), order(count), sizes(colours);
    std::vector<std::int64_t> loads(colours, 0);
    for (std::size_t unit = 0; unit < count; ++unit) {
        order[unit] = static_cast<int>(unit);
        if (balance == LayerBalance::Degree)
            weights[unit] = std::max(1, axis.unit_ptr[unit + 1] - axis.unit_ptr[unit]);
        const auto colour = static_cast<std::size_t>(colouring.layer_of[unit]);
        loads[colour] += weights[unit];
        ++sizes[colour];
    }
    // Place expensive work first; ties retain ascending unit IDs.
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return weights[static_cast<std::size_t>(a)] > weights[static_cast<std::size_t>(b)];
    });
    std::vector<int> forbidden(colours, -1);
    for (int pass = 0; pass < 8; ++pass) {
        std::fill(forbidden.begin(), forbidden.end(), -1);
        bool moved = false;
        for (int unit : order) {
            const auto index = static_cast<std::size_t>(unit);
            const auto source = static_cast<std::size_t>(colouring.layer_of[index]);
            if (sizes[source] == 1) continue;
            // Walk the implicit conflict relation, without constructing H H^T.
            for (int e = axis.unit_ptr[unit]; e < axis.unit_ptr[unit + 1]; ++e) {
                const int opposite = axis.unit_ind[e];
                for (int f = axis.opposite_ptr[opposite]; f < axis.opposite_ptr[opposite + 1]; ++f) {
                    const auto neighbour = static_cast<std::size_t>(axis.opposite_ind[f]);
                    forbidden[static_cast<std::size_t>(colouring.layer_of[neighbour])] = unit;
                }
            }
            auto target = source;
            for (std::size_t colour = 0; colour < colours; ++colour)
                if (forbidden[colour] != unit && loads[colour] < loads[target])
                    target = colour;
            const int weight = weights[index];
            // Delta sum(load^2) = 2*w*(load_target - load_source + w).
            // Compare without squaring or multiplying, avoiding overflow.
            if (loads[source] - loads[target] <= weight) continue;
            loads[source] -= weight;
            loads[target] += weight;
            --sizes[source];
            ++sizes[target];
            colouring.layer_of[index] = static_cast<int>(target);
            moved = true;
        }
        if (!moved) break;
    }
    for (auto& layer : colouring.layers) layer.clear();
    for (std::size_t unit = 0; unit < count; ++unit)
        colouring.layers[static_cast<std::size_t>(colouring.layer_of[unit])].push_back(static_cast<int>(unit));
    canonicalise_layers(colouring);
}

// The name of one axis's units, for the messages about `layers=`. The horizontal
// axis schedules check rows and the vertical axis schedules bit columns: the
// same convention the notation table at the top of this file fixes, and the
// one `Colouring::layers` is already expressed in, so a supplied group and a
// colouring-derived one live in one index space and are interchangeable.
inline const char* axis_unit_noun(bool horizontal) noexcept {
    return horizontal ? "check row" : "bit column";
}

// A caller-supplied layer partition, validated as a disjoint exact cover of
// the axis's units and returned in the caller's own group order.
//
// This is the second of the plan's two layer sources (the caller's `layers=`).
// It is not run through `dsatur_colouring`, `canonicalise_layers`
// or `verify_layer_pairs_conflict`:
//
//   * the partition is the caller's, so it is not coloured again;
//   * `canonicalise_layers` sorts layers by their smallest unit index, which
//     would reorder a supplied list, and the order of the layers is the
//     schedule;
//   * `verify_layer_pairs_conflict` proves a first-fit colouring's property
//     ("every layer pair carries a conflicting cross pair"). A supplied
//     partition need not be a proper colouring at all; `layers=` asks for an
//     exact cover, not for conflict-freeness. Correctness does not depend on
//     it: every within-layer vectorisation in this tree tiles the wave
//     decomposition (`AxisLayerPlan::wave_decomposition`), which runs the
//     level pass over the realised order and therefore yields conflict-free
//     tiles for any order. A supplied partition that happens to be
//     conflict-free simply gets larger waves, and a conflicting one gets
//     finer ones, never a wrong answer.
//
// The index space is the scheduled axis's own units (`axis_unit_noun`): a
// group holds check rows on the horizontal axis and bit columns on the
// vertical one, the space of `Colouring::layers`.
//
// The diagnostic names the first violation, in scan order: an empty group, an
// out-of-range unit, a repeat, then (after the whole scan) the first unit
// no group named.
inline Colouring colouring_from_groups(
    const std::vector<std::vector<int>>& groups,
    int unit_count,
    bool horizontal) {
    const std::string noun = axis_unit_noun(horizontal);
    Colouring result;
    result.layer_of.assign(static_cast<std::size_t>(std::max(unit_count, 0)),
                           -1);
    for (std::size_t layer = 0; layer < groups.size(); ++layer) {
        const std::vector<int>& group = groups[layer];
        if (group.empty()) {
            const std::string message =
                "layers[" + std::to_string(layer) +
                "] is empty; every layer must carry at least one " + noun;
            LDPC_THROW(message.c_str());
        }
        for (std::size_t slot = 0; slot < group.size(); ++slot) {
            const int unit = group[slot];
            if (unit < 0 || unit >= unit_count) {
                const std::string message =
                    "layers[" + std::to_string(layer) + "][" +
                    std::to_string(slot) + "] names " + noun + " " +
                    std::to_string(unit) + ", which is outside [0, " +
                    std::to_string(unit_count) + ")";
                LDPC_THROW(message.c_str());
            }
            const int already =
                result.layer_of[static_cast<std::size_t>(unit)];
            if (already >= 0) {
                const std::string message =
                    "layers[" + std::to_string(layer) + "][" +
                    std::to_string(slot) + "] repeats " + noun + " " +
                    std::to_string(unit) + ", which layers[" +
                    std::to_string(already) +
                    "] already carries; the layers must be disjoint";
                LDPC_THROW(message.c_str());
            }
            result.layer_of[static_cast<std::size_t>(unit)] =
                static_cast<int>(layer);
        }
    }
    for (int unit = 0; unit < unit_count; ++unit) {
        if (result.layer_of[static_cast<std::size_t>(unit)] < 0) {
            const std::string message =
                "the supplied layers do not cover the axis: " + noun + " " +
                std::to_string(unit) + " is in no layer, and the layers must " +
                "cover all " + std::to_string(unit_count) + " of them";
            LDPC_THROW(message.c_str());
        }
    }
    result.layers = groups;
    return result;
}

// WeightAscending: first fit in ascending incidence weight over one implicit
// neighbour walk. Scratch is O(units), independent of the number of conflict
// pairs.
inline Colouring weight_ascending_colouring(const AxisIncidence& axis) {
    const int n = axis.unit_count;
    std::vector<int> stamps(static_cast<std::size_t>(n), -1);
    auto neighbours = [&](int unit, auto&& visit) {
        // Reset stamps for each walk. The token is unit, but a unit can be
        // visited in several passes, so resetting avoids token reuse.
        for (int edge = axis.unit_ptr[unit]; edge < axis.unit_ptr[unit + 1]; ++edge) {
            const int opposite = axis.unit_ind[edge];
            for (int back = axis.opposite_ptr[opposite]; back < axis.opposite_ptr[opposite + 1]; ++back)
                stamps[static_cast<std::size_t>(axis.opposite_ind[back])] = -1;
        }
        stamps[static_cast<std::size_t>(unit)] = unit;
        for (int edge = axis.unit_ptr[unit]; edge < axis.unit_ptr[unit + 1]; ++edge) {
            const int opposite = axis.unit_ind[edge];
            for (int back = axis.opposite_ptr[opposite]; back < axis.opposite_ptr[opposite + 1]; ++back) {
                const int other = axis.opposite_ind[back];
                if (stamps[static_cast<std::size_t>(other)] == unit) continue;
                stamps[static_cast<std::size_t>(other)] = unit;
                visit(other);
            }
        }
    };
    std::vector<int> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    // Incidence weight, not conflict degree; the stable sort keeps unit index on ties.
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return axis.unit_ptr[a + 1] - axis.unit_ptr[a] < axis.unit_ptr[b + 1] - axis.unit_ptr[b];
    });
    Colouring result;
    result.layer_of.assign(static_cast<std::size_t>(n), -1);
    std::vector<int> used(static_cast<std::size_t>(n), -1);
    int count = 0;
    for (const int unit : order) {
        neighbours(unit, [&](int other) {
            const int colour = result.layer_of[static_cast<std::size_t>(other)];
            if (colour >= 0) used[static_cast<std::size_t>(colour)] = unit;
        });
        int colour = 0;
        while (colour < count && used[static_cast<std::size_t>(colour)] == unit) ++colour;
        if (colour == count) ++count;
        result.layer_of[static_cast<std::size_t>(unit)] = colour;
    }
    result.layers.resize(static_cast<std::size_t>(count));
    // A layer lists its units in visiting order: that order is the schedule.
    for (const int unit : order)
        result.layers[static_cast<std::size_t>(result.layer_of[static_cast<std::size_t>(unit)])].push_back(unit);
    return result;
}

inline Colouring build_colouring(const AxisIncidence& axis,
                                 LayerBalance balance = LayerBalance::None,
                                 SerialEnsembleColouringSpec spec = {}) {
    if (balance != LayerBalance::None && balance != LayerBalance::Nodes &&
        balance != LayerBalance::Degree) {
        LDPC_THROW("invalid layer balance");
    }
    validate_colouring_spec(spec);
    // Auto colours with DSATUR; single_path_colouring is the one resolution to anything else.
    if (spec.strategy == SerialEnsembleColouring::Auto) spec.strategy = SerialEnsembleColouring::Dsatur;
    const bool by_weight = spec.strategy == SerialEnsembleColouring::WeightAscending;
    if (by_weight && balance != LayerBalance::None)
        LDPC_THROW("layer balance relabels and canonicalises the classes, so it cannot be combined with WeightAscending");
    Colouring colouring = spec.strategy == SerialEnsembleColouring::Dsatur
        ? dsatur_colouring(axis) : weight_ascending_colouring(axis);
    verify_layer_pairs_conflict(axis, colouring);
    // WeightAscending's creation order is its schedule; canonicalising would sort it away.
    if (!by_weight) canonicalise_layers(colouring);
    balance_colouring(axis, colouring, balance);
    return colouring;
}

inline Colouring build_colouring(const PCM& pcm,
                                 bool horizontal,
                                 std::vector<int>& storage_ptr,
                                 std::vector<int>& storage_ind,
                                 LayerBalance balance = LayerBalance::None,
                                 SerialEnsembleColouringSpec spec = {}) {
    const AxisIncidence axis =
        axis_incidence(pcm, horizontal, storage_ptr,
                                        storage_ind);
    return build_colouring(axis, balance, spec);
}

}  // namespace axis_layering
}  // namespace ldpc

#endif  // LDPC_UTILS_AXIS_LAYERING_HPP
