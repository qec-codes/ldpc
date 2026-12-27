// sector_marginal_table.hpp
//
// Remembers the outcome of a first horizontal int16 visit for small syndromes,
// where the sector decoder starts from its initial priors and the result
// depends only on the sector, the path and the local syndrome. These three form
// the key; a correction never does.
//
// - The table belongs to one decoder plan, and its outcomes to one set of
//   priors: a decoder that takes others clears it. Every workspace that
//   decodes one shot at a time shares it: the single-shot team's and those of
//   a batch that deals whole shots.
// - One visit fills a slot. It claims the slot first, so no other worker
//   writes it, and publishes it when the outcome is complete. A visit that
//   finds the slot claimed runs as if there were none.
// - The storage limit covers both sectors together. On a larger graph the
//   ordinary iteration runs and no table is allocated.

#ifndef LDPC_DECODERS_SECTOR_SECTOR_MARGINAL_TABLE_HPP
#define LDPC_DECODERS_SECTOR_SECTOR_MARGINAL_TABLE_HPP

#include "../core/detail/packed_byte_codec.hpp"
#include "shared/sector_model.hpp"
#include "shared/sector_options.hpp"
#include "shared/sector_pass_plan.hpp"
#include "simd/sector_simd.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ldpc::sector_detail {

class MarginalTable {
    using Q = std::int16_t;
    using Visit = sector_simd::LocalVisitArgs<Q>;
    struct Key {
        std::uint64_t syndrome = 0;
        int column = -1;
    };

    struct Path {
        int iterations;
        std::size_t words;
        Q* first;
        std::uint32_t* status;
    };

public:
    static constexpr std::size_t byte_limit = 16U << 20;
    static constexpr int row_limit = 64;  // a syndrome in one word

    struct Slot {
        Q* values = nullptr;
        std::uint32_t* status = nullptr;

        explicit operator bool() const noexcept { return values != nullptr; }
        bool ready() const noexcept {
            return status && std::atomic_ref(*status).load(std::memory_order_acquire) > kFilling;
        }

        void save(const Visit& visit) noexcept {
            const int n = visit.geo.columns, edges = visit.geo.edges;
            std::copy_n(visit.tile.posterior, n, values);
            std::copy_n(visit.tile.messages, edges, values + n);
            if (visit.history && visit.iterations > 1) std::copy_n(visit.history, n, values + n + edges);
            // A completed visit runs at least one iteration. One lane needs
            // one satisfaction bit, leaving all 31 non-negative int bits.
            std::atomic_ref(*status).store((static_cast<std::uint32_t>(visit.iterations_executed) << 1) | visit.satisfied_mask,
                                           std::memory_order_release);
        }

        void restore(Visit& visit) const noexcept {
            const int n = visit.geo.columns, edges = visit.geo.edges;
            std::copy_n(values, n, visit.tile.posterior);
            std::copy_n(values + n, edges, visit.tile.messages);
            // On the first iteration the round minimum is the posterior itself.
            if (visit.history) std::copy_n(visit.iterations > 1 ? values + n + edges : values, n, visit.history);
            const std::uint32_t outcome = std::atomic_ref(*status).load(std::memory_order_relaxed);
            visit.iterations_executed = static_cast<int>(outcome >> 1);
            visit.active_lane_iterations = outcome >> 1;
            visit.satisfied_mask = outcome & 1U;
        }
    };

    // A column signature is a possible single-fault projection. Include the
    // zero projection too. Different physical faults can have the same local
    // syndrome, even when the other sector and their logical labels differ.
    template <typename T>
    static std::unique_ptr<MarginalTable[]> prepare(
            const SectorModel& model, const SectorPassPlan& plan, const SectorOptions<T>& options) {
        // The arrival cutoff is inert without correction_limit, so it leaves the table on.
        if (options.stop_at_first_valid_path || options.correction_limit) return {};
        // A marked window consumes its enclosing model at construction. Only
        // the model marker and the certified sector survive lazy preparation.
        if (model.logical_sector() != -1 && plan.proof_sector() >= 0) return {};
        const auto paths = static_cast<std::size_t>(options.paths);
        const bool history = options.llr_history == LlrHistoryMode::RoundMinimum;
        std::size_t bytes = 2 * sizeof(MarginalTable), lengths[2] = {};
        for (int s = 0; s < 2; ++s) {
            const auto& g = model.local_graph(s);
            if (g.rows <= 0 || g.rows > row_limit || g.columns <= 0 || g.columns > 1024) return {};
            const auto stride = static_cast<std::size_t>(g.columns) + 1;
            bytes += static_cast<std::size_t>(g.columns) * sizeof(std::uint64_t);
            bytes += paths * (sizeof(Path) + stride * sizeof(std::uint32_t)) + std::bit_ceil(2 * stride) * sizeof(Key);
            for (int p = 0; p < options.paths; ++p) {
                if (sector_path_message_precision(options, p) != SerialEnsembleMessagePrecision::Int16 ||
                    sector_path_axis(options, p, s) != SectorAxis::Horizontal) return {};
                const auto n = words(g, history, budget(plan, p, s));
                if (bytes > byte_limit || n > (byte_limit - bytes) / sizeof(Q) / stride) return {};
                lengths[s] += stride * n;
                bytes += stride * n * sizeof(Q);
            }
        }
        auto table = std::make_unique<MarginalTable[]>(2);
        for (int s = 0; s < 2; ++s) {
            const auto& g = model.local_graph(s);
            auto& t = table[static_cast<std::size_t>(s)];
            const auto stride = static_cast<std::size_t>(g.columns) + 1;
            t.build_index(g, stride);
            t.values_ = std::make_unique_for_overwrite<Q[]>(lengths[s]);
            t.status_.resize(paths * stride);
            t.paths_.reserve(paths);
            Q* next = t.values_.get();
            for (int p = 0; p < options.paths; ++p) {
                const int iterations = budget(plan, p, s);
                const auto n = words(g, history, iterations);
                t.paths_.push_back({iterations, n, next, t.status_.data() + static_cast<std::size_t>(p) * stride});
                next += stride * n;
            }
        }
        return table;
    }

    const std::uint64_t* columns() const noexcept { return columns_.data(); }

    // Forgets every outcome, for a decoder whose priors change between calls.
    void clear() noexcept { std::fill(status_.begin(), status_.end(), 0U); }

    static std::uint64_t pack(const std::uint8_t* row, int rows) noexcept {
        std::uint64_t key = 0;
        for (int i = 0; i < rows; i += 8) {
            const auto n = static_cast<std::size_t>(std::min(8, rows - i));
            key |= std::uint64_t{detail::pack_binary_byte(row + i, n)} << i;
        }
        return key;
    }

    // The slot of a first visit: ready, or claimed for the caller, whose visit saves it. None where the table keeps no
    // such visit, or while another worker fills the slot.
    Slot find(std::uint64_t key, int path, int iterations) noexcept {
        const auto& entry = lookup(key);
        const auto& p = paths_[static_cast<std::size_t>(path)];
        if (entry.column < 0 || p.iterations != iterations) return {};
        const Slot slot{p.first + static_cast<std::size_t>(entry.column) * p.words, p.status + entry.column};
        std::uint32_t seen = std::atomic_ref(*slot.status).load(std::memory_order_acquire);
        if (seen == 0 && std::atomic_ref(*slot.status).compare_exchange_strong(
                seen, kFilling, std::memory_order_relaxed, std::memory_order_acquire)) return slot;
        return seen > kFilling ? slot : Slot{};
    }

private:
    // A slot's status is 0 while empty, this while a worker fills it, and the visit's outcome (save) from then on.
    static constexpr std::uint32_t kFilling = 1;

    int shift_ = 0;
    std::vector<Key> keys_;
    std::vector<std::uint64_t> columns_;
    std::vector<Path> paths_;
    std::vector<std::uint32_t> status_;
    std::unique_ptr<Q[]> values_;

    static int budget(const SectorPassPlan& plan, int path, int sector) {
        const auto& visits = plan.visits(path);
        for (const auto& v : visits)
            if (v.sector == sector) return v.iterations;
        return 0;
    }

    static std::size_t words(const SectorGraph& g, bool history, int iterations) noexcept {
        return static_cast<std::size_t>(g.edge_count) + static_cast<std::size_t>(g.columns) *
               (history && iterations > 1 ? 2U : 1U);
    }

    // At most half full. A collision probes to the exact key or an empty cell.
    Key& lookup(std::uint64_t key) noexcept {
        std::size_t i = (key * UINT64_C(0x9e3779b97f4a7c15)) >> shift_;
        while (keys_[i].column >= 0 && keys_[i].syndrome != key) i = (i + 1) & (keys_.size() - 1);
        return keys_[i];
    }

    void build_index(const SectorGraph& g, std::size_t stride) {
        columns_.resize(stride - 1);
        keys_.resize(std::bit_ceil(2 * stride));
        shift_ = 64 - std::countr_zero(keys_.size());
        for (std::size_t c = 0; c < stride - 1; ++c) {
            std::uint64_t key = 0;
            for (int e = g.csc_ptr[c]; e < g.csc_ptr[c + 1]; ++e)
                key ^= UINT64_C(1) << g.csc_row[static_cast<std::size_t>(e)];
            columns_[c] = key;
            lookup(key) = {key, static_cast<int>(c)};
        }
        lookup(0) = {0, g.columns};
    }
};

}  // namespace ldpc::sector_detail

#endif
