// serial_ensemble_kernels.cpp: every vector kernel of the serial ensembles against the scalar member.
//
// The kernels differ in what a lane is:
//   a shot  a batch of float32, float64 or int16 members that visit checks, bits or some of each
//   a row   one shot of members that visit checks, in float32, float64 or int16 (the node lane)
//   a bit   one shot of int16 members that visit bits (the wave)
//
// All get the same cases, and each gives the scalar member's posterior words, rounds and flags for every shot and
// member, on a used scratch, at every width, for one thread and for teams. The entries are called directly, so graphs
// that a decoder's gate declines run too. No float kernel raises a floating-point flag that the scalar member does not.
//
// Exit 77 where the build or the processor has none of the kernels.

#include "support/batch_fixture.hpp"
#include "support/check.hpp"
#include "support/parity_support.hpp"

#include "ldpc/core/pcm.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend_internal.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace ldpc::ensemble_simd;
using ldpc_test::at, ldpc_test::expect, ldpc_test::require, ldpc_test::require_equal, ldpc_test::SplitMix64;
using Kind = HorizontalBackendKind;
using Rows = std::vector<std::vector<int>>;

ldpc_test::Tally tally;

#if defined(__aarch64__)
constexpr bool kNeon = true;
#else
constexpr bool kNeon = false;
#endif

template <typename T>
constexpr bool kInteger = std::is_same_v<T, std::int16_t>;
template <typename T>
constexpr const char* kName = kInteger<T> ? "int16 " : std::is_same_v<T, float> ? "float32 " : "float64 ";

int draw(SplitMix64& rng, int count) { return static_cast<int>(rng.bounded(static_cast<std::size_t>(count))); }

// ---------------------------------------------------------------------------
// The cases
// ---------------------------------------------------------------------------

template <typename T>
struct Case : std::conditional_t<kInteger<T>, ldpc_test::Int16BatchFixture, ldpc_test::FloatBatchFixture<T>> {
    ldpc::PCM pcm;
    std::vector<std::uint8_t> axes;  // one a member
    bool vertical = false;           // some member visits bits
    int max_column_degree = 0;
    // Steps that take two rows at once, two entries a step: the rows, or a row and -1.
    std::vector<int> pair_plan, pair_steps;

    // A prior of one, and one whose messages a kernel must clip.
    double one() const {
        if constexpr (kInteger<T>) return 1 << this->frac_bits;
        return 1.0;
    }
    static constexpr double kLimit = kInteger<T>               ? kFixedPointMagnitudeMax
                                     : std::is_same_v<T, float> ? 1.0e37
                                                                : 1.0e307;

    HorizontalBatchInput<T> rows_input(int threads = 1) const {
        HorizontalBatchInput<T> result = this->input();
        result.thread_count = threads;
        if (!pair_plan.empty()) {
            result.member_pair_plan = pair_plan.data();
            result.member_pair_steps = pair_steps.data();
            result.member_pair_plan_stride = static_cast<std::size_t>(this->check_count) * 2U;
        }
        return result;
    }
    template <typename Input>
    Input with_columns(const HorizontalBatchInput<T>& rows) const {
        Input result;
        result.horizontal = rows;
        result.csc_ptr = pcm.csc_ptr.data();
        result.csc_ind = pcm.csc_ind.data();
        result.csc_edge = pcm.csc_edge.data();
        result.max_column_degree = max_column_degree;
        if constexpr (requires { result.member_axes; }) result.member_axes = axes.data();
        return result;
    }
};

Rows transposed(const Rows& rows, int bits) {
    Rows result(static_cast<std::size_t>(bits));
    for (int row = 0; row < std::ssize(rows); ++row) {
        for (const int bit : at(rows, row)) at(result, bit).push_back(row);
    }
    return result;
}

struct Graph {
    std::string name;
    Rows rows;
    int bits;
    int layers = 0;  // of equal size, whose rows share no bit
};

// `layers` classes of `count` rows. The rows of a layer share no bit and all layers use the same bits, so each layer is
// one wave of that size.
Graph layered(SplitMix64& rng, int layers, int count, int least, int most) {
    Graph graph{std::to_string(layers) + " layers of " + std::to_string(count), {}, count * most, layers};
    for (int row = 0; row < layers * count; ++row) {
        std::vector<int> columns(static_cast<std::size_t>(least + draw(rng, most - least + 1)));
        std::iota(columns.begin(), columns.end(), row % count * most);
        graph.rows.push_back(columns);
    }
    return graph;
}

Graph random_graph(SplitMix64& rng, int checks, int bits, int most) {
    Graph graph{std::to_string(checks) + " random rows of up to " + std::to_string(most), {}, bits};
    for (int row = 0; row < checks; ++row) {
        std::vector<int> columns = ldpc_test::shuffled(rng, bits);
        columns.resize(static_cast<std::size_t>(draw(rng, std::min(most, bits) + 1)));
        if (row % 2 == 0) std::sort(columns.begin(), columns.end());
        graph.rows.push_back(columns);
    }
    return graph;
}

// The graphs for kernels of `width` lanes: layers around the width; short, long and empty rows; rows of one edge.
std::vector<Graph> graphs(SplitMix64& rng, int width) {
    std::vector<Graph> result;
    for (const int count : {1, 5, width - 1, width, width + 1, 2 * width + 1, 3 * width}) {
        const int least = draw(rng, 2);
        result.push_back(layered(rng, 1 + draw(rng, 4), count, least, 3 + draw(rng, 4)));
    }
    result.push_back(random_graph(rng, 1 + draw(rng, 70), 1 + draw(rng, 90), 5));
    result.push_back(random_graph(rng, 9 + draw(rng, 7), 7 + draw(rng, 5), 6));
    result.push_back(random_graph(rng, 7, 60, 40));
    result.push_back({"a row of 140 edges", {{}, {3, 4, 5}, {0, 1, 2, 3}}, 150});
    for (int bit = 5; bit < 145; ++bit) result.back().rows[0].push_back(bit);
    result.push_back({"no edge", Rows(9), 7});
    result.push_back({"rows of one edge", {}, 20});
    for (int row = 0; row < 20; ++row) result.back().rows.push_back({row});
    return result;
}

// Priors of both signs: from 1/4 to 4 steps with a zero in every eleventh bit, with ties and many zeros, or mostly at
// the limit.
enum class Priors { Mixed, Ties, Limit };

template <typename T>
void draw_priors(SplitMix64& rng, Case<T>& fixture, Priors kind) {
    const int step = kind == Priors::Ties ? 3 : 11;
    for (int bit = 0; bit < fixture.bit_count; ++bit) {
        double value = fixture.one() * (kind == Priors::Ties ? 0.5 * (1 + bit % 2) : (4 + draw(rng, 64)) / 16.0);
        if (bit % step == 0) value = 0.0;
        if (kind == Priors::Limit && draw(rng, 10) < 7) value = Case<T>::kLimit;
        fixture.channel_llrs.push_back(static_cast<T>(draw(rng, 2) != 0 ? -value : value));
    }
}

// One shot in four has no syndrome. A batch without a negative prior answers it without a decode, and every other batch
// has none.
template <typename T>
void draw_syndromes(SplitMix64& rng, Case<T>& fixture) {
    const std::size_t offset = rng.bounded(4);
    if (draw(rng, 2) != 0) {
        for (T& prior : fixture.channel_llrs) prior = static_cast<T>(std::abs(prior));
    }
    for (std::size_t shot = 0; shot < fixture.shot_count; ++shot) {
        // Dense syndromes, and sparse ones, which converge early.
        const int rarity = shot % 3U == 0U ? 2 : 9;
        for (int row = 0; row < fixture.check_count; ++row) {
            fixture.syndromes.push_back((shot + offset) % 4U != 3U && draw(rng, rarity) == 0 ? 1U : 0U);
        }
    }
    if (draw(rng, 2) != 0) fixture.pack_syndromes();
}

// Member 0 takes its units in their order. Of the others, every other one shuffles whole layers.
template <typename T>
void draw_orders(SplitMix64& rng, Case<T>& fixture, int layers) {
    fixture.member_order_stride = static_cast<std::size_t>(std::max(fixture.check_count, fixture.bit_count));
    for (int member = 0; member < fixture.member_count; ++member) {
        const bool bits = at(fixture.axes, member) != 0;
        const int units = bits ? fixture.bit_count : fixture.check_count;
        const int blocks = layers > 0 && member % 2 != 0 && units % layers == 0 ? layers : units;
        std::vector<int> order = ldpc_test::shuffled(rng, blocks);
        if (member == 0) std::iota(order.begin(), order.end(), 0);
        const std::size_t end = fixture.member_orders.size() + fixture.member_order_stride;
        for (const int block : order) {
            for (int unit = 0; unit < units / blocks; ++unit) {
                fixture.member_orders.push_back(block * (units / blocks) + unit);
            }
        }
        fixture.member_orders.resize(end, -1);
    }
}

// Reference: a plan by its definition, two adjacent rows of the order without a common bit at one step.
template <typename T>
void plan_row_pairs(Case<T>& fixture) {
    const auto disjoint = [&](int first, int second) {
        const auto row = [&](int index) {
            return std::pair(fixture.csr_ind.begin() + at(fixture.csr_ptr, index),
                             fixture.csr_ind.begin() + at(fixture.csr_ptr, index + 1));
        };
        const auto [a, a_end] = row(first);
        const auto [b, b_end] = row(second);
        return std::find_first_of(a, a_end, b, b_end) == a_end;
    };
    for (int member = 0; member < fixture.member_count; ++member) {
        const int* const order = fixture.member_orders.data() + static_cast<std::size_t>(member) *
                                                                    fixture.member_order_stride;
        const std::size_t end = fixture.pair_plan.size() + static_cast<std::size_t>(fixture.check_count) * 2U;
        int steps = 0;
        // Member 0 of several has no plan, because a cohort may mix both.
        for (int place = 0; place < fixture.check_count && (member > 0 || fixture.member_count == 1); ++steps) {
            const bool pair = place + 1 < fixture.check_count && disjoint(order[place], order[place + 1]);
            fixture.pair_plan.insert(fixture.pair_plan.end(), {order[place], pair ? order[place + 1] : -1});
            tally(pair ? "two rows at once" : "a row alone in a plan");
            place += pair ? 2 : 1;
        }
        fixture.pair_plan.resize(end, -1);
        fixture.pair_steps.push_back(steps);
    }
}

// What the members visit.
enum class Axis { Checks, Bits, Both };

template <typename T>
Case<T> make_case(SplitMix64& rng, const Graph& graph, Axis axis, std::size_t shots, std::uint64_t transform,
                  int members = 0) {
    Case<T> fixture;
    // The layers of a graph for bits are layers of columns.
    const bool columns = axis != Axis::Checks;
    fixture.bit_count = columns ? static_cast<int>(graph.rows.size()) : graph.bits;
    fixture.set_rows(columns ? transposed(graph.rows, graph.bits) : graph.rows);
    fixture.pcm = ldpc::PCM(fixture.check_count, fixture.bit_count, fixture.csr_ptr, fixture.csr_ind);
    fixture.pcm.ensure_csc();
    for (int bit = 0; bit < fixture.bit_count; ++bit) {
        fixture.max_column_degree = std::max(
            fixture.max_column_degree, at(fixture.pcm.csc_ptr, bit + 1) - at(fixture.pcm.csc_ptr, bit));
    }
    fixture.shot_count = shots;
    fixture.member_count = members > 0 ? members : 1 + draw(rng, 6);
    fixture.correction_limit = members > 0 ? members : 1 + draw(rng, fixture.member_count);
    fixture.max_iterations = 1 + draw(rng, 9);
    fixture.vertical = columns;
    for (int member = 0; member < fixture.member_count; ++member) {
        fixture.axes.push_back(axis == Axis::Bits || (axis == Axis::Both && member % 2 != 0) ? 1U : 0U);
    }
    if constexpr (kInteger<T>) fixture.frac_bits = 5 + draw(rng, 4);
    if (draw(rng, 3) == 0) fixture.schedule_flags = kScheduleFlagsPacked;
    ldpc_test::apply_min_sum_transform(fixture, transform);
    const int kind = draw(rng, 6);
    draw_priors(rng, fixture, kind < 3 ? Priors::Mixed : kind < 5 ? Priors::Ties : Priors::Limit);
    draw_syndromes(rng, fixture);
    draw_orders(rng, fixture, graph.layers);
    if (draw(rng, 4) == 0) fixture.reverse_members();
    if (!columns && !kInteger<T> && draw(rng, 3) == 0) plan_row_pairs(fixture);
    const char* const visits = axis == Axis::Checks ? ", checks, " : axis == Axis::Bits ? ", bits, " : ", both, ";
    fixture.label = kName<T> + graph.name + visits +
                    std::to_string(shots) + " shots, " + std::to_string(fixture.member_count) + " members, limit " +
                    std::to_string(fixture.correction_limit) + ", transform " + std::to_string(transform);
    return fixture;
}

// ---------------------------------------------------------------------------
// The kernels
// ---------------------------------------------------------------------------

template <typename T>
using Output = HorizontalBatchOutput<T>;
// One call. The threads apply to a batch, or to a team in which each thread has its members.
template <typename T>
using Run = std::function<HorizontalBatchReport(const Case<T>&, int threads, Output<T>&)>;

template <typename T>
struct Kernel {
    std::string name;
    std::size_t lanes;
    Run<T> run, team;
};

// The scalar member on `rows`, which are those of `fixture` with other limits.
template <typename T>
HorizontalBatchReport run_scalar(const Case<T>& fixture, const HorizontalBatchInput<T>& rows, Output<T>& output) {
    if constexpr (kInteger<T>) {
        if (!fixture.vertical) return run_horizontal_batch_scalar_i16(rows, output);
        return run_vertical_cross_shot_batch_scalar_i16(fixture.template with_columns<VerticalBatchInputI16>(rows),
                                                        output);
    } else {
        if (!fixture.vertical) return detail::run_horizontal_batch_scalar<T>(rows, output);
        return detail::run_any_axis_batch_scalar<T>(fixture.template with_columns<AnyAxisBatchInput<T>>(rows), output);
    }
}

// The kernels whose lanes are shots, at the narrow and the wide width, with the kept and the rebuilt row summary for
// members that visit bits.
template <typename T>
std::vector<Kernel<T>> shot_kernels(bool vertical) {
    std::vector<Kernel<T>> result;
    const auto add = [&](std::size_t width, std::uint32_t flags, auto scratch, auto&& call) {
        const std::string name = std::to_string(width) + " shots" + (flags != 0 ? ", rebuilt summary" : "");
        result.push_back({name, width, [=](const Case<T>& fixture, int threads, Output<T>& output) {
                              HorizontalBatchInput<T> rows = fixture.rows_input(threads);
                              // NEON has one width, which only the default names.
                              rows.vector_width = kNeon ? 0 : width;
                              rows.schedule_flags |= flags;
                              return call(fixture, rows, output, *scratch);
                          }, {}});
    };
    const auto widths = [](bool available, std::size_t narrow, std::size_t widest) {
        std::vector<std::size_t> list;
        if (available) list.push_back(narrow);
        if (available && widest != narrow) list.push_back(widest);
        return list;
    };
    if constexpr (kInteger<T>) {
        if (!vertical) {
            for (const std::size_t width : widths(horizontal_i16_available(), horizontal_narrow_vector_width(sizeof(T)),
                                                  horizontal_widest_vector_width(sizeof(T)))) {
                add(width, 0, std::make_shared<HorizontalBatchScratchI16>(),
                    [](const Case<T>&, const auto& rows, auto& output, auto& scratch) {
                        return run_horizontal_batch_prevalidated_force_i16(rows, output, scratch);
                    });
            }
            return result;
        }
        for (const std::size_t width : widths(vertical_cross_shot_i16_available(),
                                              vertical_cross_shot_i16_narrow_vector_width(),
                                              vertical_cross_shot_i16_widest_vector_width())) {
            for (const std::uint32_t flags : {std::uint32_t{0}, std::uint32_t{kScheduleVerticalReferenceSummary}}) {
                add(width, flags, std::make_shared<HorizontalBatchScratchI16>(),
                    [](const Case<T>& fixture, const auto& rows, auto& output, auto& scratch) {
                        return run_vertical_cross_shot_batch_i16(
                            fixture.template with_columns<VerticalBatchInputI16>(rows), output, scratch);
                    });
            }
        }
    } else if (vertical) {
        // These widths count float32 lanes.
        for (const std::size_t width : widths(any_axis_vertical_runtime_available(), any_axis_selected_vector_width(),
                                              any_axis_widest_vector_width())) {
            for (const std::uint32_t flags : {std::uint32_t{0}, std::uint32_t{kScheduleVerticalReferenceSummary}}) {
                add(width * sizeof(float) / sizeof(T), flags, std::make_shared<AnyAxisBatchScratch<T>>(),
                    [](const Case<T>& fixture, const auto& rows, auto& output, auto& scratch) {
                        return run_any_axis_batch_prevalidated_force<T>(
                            fixture.template with_columns<AnyAxisBatchInput<T>>(rows), output, scratch);
                    });
            }
        }
    } else {
        const bool available = horizontal_selected_backend_kind() != Kind::Scalar;
        for (const std::size_t width : widths(available, horizontal_narrow_vector_width(sizeof(T)),
                                              horizontal_widest_vector_width(sizeof(T)))) {
            add(width, 0, std::make_shared<HorizontalBatchScratch<T>>(),
                [](const Case<T>&, const auto& rows, auto& output, auto& scratch) {
                    if constexpr (std::is_same_v<T, float>) {
                        return run_horizontal_batch_prevalidated_force_f32(rows, output, scratch);
                    } else {
                        return run_horizontal_batch_prevalidated_force_f64(rows, output, scratch);
                    }
                });
        }
    }
    return result;
}

// The kernels of one shot: the node lane's objects, or the wave's.
template <typename T>
std::vector<Kernel<T>> single_shot_kernels(bool vertical) {
    std::vector<Kernel<T>> result;
    const auto add = [&](const std::string& name, std::size_t lanes, auto scratch, auto prepare, auto run, auto team) {
        const auto call = [=](auto entry) {
            return [=](const Case<T>& fixture, int threads, Output<T>& output) {
                const auto input = prepare(fixture, threads, *scratch);
                return entry(input, output, *scratch);
            };
        };
        result.push_back({name, lanes, call(run), call(team)});
    };
    const auto node_lane = [&](std::size_t lanes, auto scratch, auto prepare) {
        return std::tuple(lanes, scratch, [=](const Case<T>& fixture, int threads, auto& used) {
            const HorizontalBatchInput<T> input = fixture.rows_input(threads);
            const HorizontalNodeLaneShape shape = prepare(input, lanes, used);
            require_equal(fixture, shape.total_units,
                          static_cast<std::size_t>(fixture.check_count * fixture.member_count), "prepared rows");
            return input;
        });
    };
    if constexpr (std::is_same_v<T, float>) {
        if (vertical || !horizontal_node_lane_compiled() || !horizontal_node_lane_runtime_available()) return result;
        for (const bool wide : {true, false}) {
            if (!wide && !horizontal_node_lane_avx2_usable()) continue;
            const auto [lanes, scratch, prepare] = node_lane(
                horizontal_node_lane_vector_width(), std::make_shared<HorizontalNodeLaneScratchF32>(),
                horizontal_node_lane_prepare_f32);
            add(wide ? "rows" : "rows, AVX2", lanes, scratch, prepare,
                [=](const auto& input, auto& output, auto& used) {
                    return run_horizontal_batch_node_lane_f32(input, output, used, wide);
                },
                [=](const auto& input, auto& output, auto& used) {
                    return run_horizontal_batch_node_lane_parallel_f32(input, output, used, wide);
                });
        }
    } else if constexpr (std::is_same_v<T, double>) {
        if (vertical || !horizontal_node_lane_f64_compiled() || !horizontal_node_lane_f64_runtime_available()) {
            return result;
        }
        const auto [lanes, scratch, prepare] = node_lane(
            horizontal_node_lane_f64_vector_width(), std::make_shared<HorizontalNodeLaneScratchF64>(),
            horizontal_node_lane_prepare_f64);
        add("rows", lanes, scratch, prepare,
            [](const auto& input, auto& output, auto& used) {
                return run_horizontal_batch_node_lane_f64(input, output, used);
            },
            [](const auto& input, auto& output, auto& used) {
                return run_horizontal_batch_node_lane_parallel_f64(input, output, used);
            });
    } else if (!vertical) {
        // The member team of the scalar rounds, whose long rows run on the edge object.
        result.push_back({"scalar team", 1, {}, [](const Case<T>& fixture, int threads, Output<T>& output) {
                              HorizontalScalarMemberScratchI16 scratch;
                              return run_horizontal_batch_scalar_member_parallel_i16(fixture.rows_input(threads),
                                                                                     output, scratch);
                          }});
        if (!horizontal_node_lane_i16_compiled() || !horizontal_node_lane_i16_runtime_available()) return result;
        for (const bool wide : {true, false}) {
            if (!wide && !horizontal_node_lane_i16_avx2_usable()) continue;
            const auto [lanes, scratch, prepare] = node_lane(
                horizontal_node_lane_i16_vector_width(), std::make_shared<HorizontalNodeLaneScratchI16>(),
                horizontal_node_lane_prepare_i16);
            add(wide ? "rows" : "rows, AVX2", lanes, scratch, prepare,
                [=](const auto& input, auto& output, auto& used) {
                    return run_horizontal_batch_node_lane_i16(input, output, used, wide);
                },
                [=](const auto& input, auto& output, auto& used) {
                    return run_horizontal_batch_node_lane_parallel_i16(input, output, used, wide);
                });
        }
    } else {
        // With the wave, on the object that this processor takes or on AVX2, and without it.
        for (const char* name : {"bits", "bits, AVX2", "bits without the wave"}) {
            const bool wave = name != std::string("bits without the wave"), wide = name != std::string("bits, AVX2");
            const auto prepare = [=](const Case<T>& fixture, int threads, auto& used) {
                auto input = fixture.template with_columns<VerticalBatchInputI16>(fixture.rows_input(threads));
                input.wave_enabled = wave;
                const VerticalWaveI16Shape shape = vertical_i16_prepare(fixture.pcm, input, used, wide, true);
                tally("member with a wave", static_cast<std::uint64_t>(shape.adopted_members));
                tally("member without a wave", static_cast<std::uint64_t>(shape.declined_members));
                return input;
            };
            add(name, 0, std::make_shared<VerticalI16Scratch>(), prepare,
                [](const auto& input, auto& output, auto& used) { return run_vertical_batch_i16(input, output, used); },
                [](const auto& input, auto& output, auto& used) {
                    return run_vertical_batch_parallel_i16(input, output, used);
                });
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// The comparison
// ---------------------------------------------------------------------------

constexpr int kFlags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;

template <typename T>
void check_case(const Case<T>& fixture, const std::vector<Kernel<T>>& kernels) {
    if (kernels.empty()) return;  // a cap or the processor leaves this format none
    tally(std::string(kName<T>) + "case");
    std::uint64_t zero = 0, rounds = 0;
    for (std::size_t shot = 0; shot < fixture.shot_count; ++shot) zero += fixture.takes_zero_shortcut(shot) ? 1U : 0U;
    tally("shot without a decode", zero);
    const std::uint64_t decoded = fixture.shot_count - zero;

    Output<T> expected, team;
    std::feclearexcept(FE_ALL_EXCEPT);
    const HorizontalBatchReport scalar = run_scalar(fixture, fixture.rows_input(), expected);
    require(fixture, scalar.selected_backend == Kind::Scalar, "the oracle is another object");
    if (kernels.back().team) {
        ldpc_test::round_barrier_reference(fixture.rows_input(), team, [&](const auto& rows, Output<T>& output) {
            run_scalar(fixture, rows, output);
        });
        tally("team whose rounds differ from the sequence",
              team.iterations != expected.iterations || team.converged != expected.converged);
    }
    const int scalar_flags = std::fetestexcept(kFlags);
    for (std::size_t state = 0; state < expected.iterations.size(); ++state) {
        rounds += static_cast<std::uint64_t>(expected.iterations[state]);
        tally(expected.converged[state] == 0 ? "member at the budget" : "converged member");
    }

    // One thread, two, and more than the members in turn.
    static int turn = 0;
    turn = (turn + 1) % 3;
    for (const Kernel<T>& kernel : kernels) {
        const auto check = [&](const Run<T>& run, int threads, const Output<T>& reference) {
            const std::string arm = kernel.name + ", " + std::to_string(threads) + " threads";
            Output<T> output;
            std::feclearexcept(FE_ALL_EXCEPT);
            const HorizontalBatchReport report = run(fixture, threads, output);
            require_equal(fixture, std::fetestexcept(kFlags) & ~scalar_flags, 0, arm + ": floating-point flags");
            ldpc_test::compare_outputs(
                fixture, arm, output, reference, fixture.shot_count,
                [&](std::size_t shot) { return fixture.takes_zero_shortcut(shot); }, [](T) { tally("word"); });
            return report;
        };
        if (kernel.team) {
            if (kernel.run) check(kernel.run, 1, expected);
            check(kernel.team, turn == 0 ? fixture.member_count + 1 : turn, team);
            continue;
        }
        const HorizontalBatchReport report = check(kernel.run, turn == 0 ? 4 : turn, expected);
        require(fixture, report.selected_backend != Kind::Scalar &&
                             report.selected_vector_width == static_cast<int>(kernel.lanes),
                kernel.name + ": the report names another object");
        require_equal(fixture, report.adopted_shots, decoded, kernel.name + ": shots in lanes");
        require_equal(fixture, report.zero_syndrome_fastpath_shots, zero, kernel.name + ": shots without a decode");
        require_equal(fixture, report.active_lane_iterations, rounds, kernel.name + ": rounds of the lanes");
        tally(kernel.name + ", a lane takes a second shot", report.refill_events);
        tally(kernel.name + ", full tile", decoded >= kernel.lanes);
        tally(kernel.name + ", partial tile", decoded % kernel.lanes != 0);
    }
}

// A chain on which the members converge at different rounds, so that the order of the members matters.
//
// Row i ties bits i and i + 1 with even parity, and a last row fixes the last bit to one. A round moves the correction
// one link a row; member m visits the last m rows in descending order first and so converges m rounds earlier.
template <typename T>
Case<T> chain(int links, int members, int limit, bool reversed) {
    SplitMix64 rng(1);
    Graph graph{"chain", {}, links + 1};
    for (int row = 0; row < links; ++row) graph.rows.push_back({row, row + 1});
    graph.rows.push_back({links});
    Case<T> fixture = make_case<T>(rng, graph, Axis::Checks, 1, 0, members);
    fixture.correction_limit = limit;
    fixture.max_iterations = links + 6;
    fixture.channel_llrs.assign(graph.rows.size(), static_cast<T>(fixture.one()));
    fixture.syndromes.assign(graph.rows.size(), 0U);
    fixture.syndromes.back() = 1U;
    fixture.syndromes_packed.clear();
    fixture.pair_plan.clear();
    fixture.processing_order.clear();
    if (reversed) fixture.reverse_members();
    fixture.member_orders.clear();
    for (int member = 0; member < members; ++member) {
        for (int index = 0; index < member; ++index) fixture.member_orders.push_back(links - index);
        for (int row = 0; row <= links - member; ++row) fixture.member_orders.push_back(row);
    }
    return fixture;
}

template <typename T>
bool check_format() {
    SplitMix64 rng(0x5eed'7c00'0000'0001ULL);
    bool any = false;
    for (const Axis axis : {Axis::Checks, Axis::Bits, Axis::Both}) {
        if (kInteger<T> && axis == Axis::Both) continue;
        const bool columns = axis != Axis::Checks;
        const std::vector<Kernel<T>> shots = shot_kernels<T>(columns);
        const std::vector<Kernel<T>> single = axis == Axis::Both ? std::vector<Kernel<T>>{}
                                                                 : single_shot_kernels<T>(columns);
        any = any || !shots.empty() || !single.empty();
        for (std::uint64_t transform = 0; transform < 8; ++transform) {
            const int width = shots.empty() ? 8 : static_cast<int>(shots.back().lanes);
            for (const Graph& graph : graphs(rng, 16)) {
                // The int16 entries for bits take no graph without an edge.
                const bool edges = std::ranges::any_of(graph.rows, [](const auto& row) { return !row.empty(); });
                if (kInteger<T> && columns && !edges) continue;
                if (!single.empty()) {
                    for (int repeat = 0; repeat < 3; ++repeat) {
                        check_case(make_case<T>(rng, graph, axis, 1, transform), single);
                    }
                }
                if (shots.empty()) continue;
                const int batches[] = {1, 3, width / 2, width - 1, width, width + 1, width + 5, 2 * width + 3};
                const auto count = static_cast<std::size_t>(batches[draw(rng, 8)]);
                check_case(make_case<T>(rng, graph, axis, count, transform), shots);
            }
        }
        const std::vector<Kernel<T>>& kernels = single.empty() ? shots : single;
        check_case(make_case<T>(rng, layered(rng, 3, 20, 1, 4), axis, 1, 3, 64), kernels);
        if (columns) continue;
        for (const int links : {8, 17, 33}) {
            for (const int members : {2, 6}) {
                for (const int limit : {1, 2, members}) {
                    for (const bool reversed : {false, true}) {
                        for (const auto* list : {&single, &shots}) {
                            check_case(chain<T>(links, members, limit, reversed), *list);
                        }
                    }
                }
            }
        }
    }
    return any;
}

}  // namespace

int main() {
    const bool float32 = check_format<float>(), float64 = check_format<double>(), int16 = check_format<std::int16_t>();
    if (!float32 && !float64 && !int16) {
        std::cout << "SKIP: no vector kernel\n";
        return 77;
    }
    tally.print();
    tally.expect_met({"converged member", "member at the budget", "shot without a decode", "two rows at once",
                      "a row alone in a plan", "team whose rounds differ from the sequence", "member without a wave"});
    if (vertical_i16_available()) tally.expect_met({"member with a wave"});
    return ldpc_test::finish();
}
