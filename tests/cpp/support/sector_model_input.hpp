// The models, syndromes and batch calls of the sector probes.

#ifndef LDPC_TESTS_CPP_SUPPORT_SECTOR_MODEL_INPUT_HPP
#define LDPC_TESTS_CPP_SUPPORT_SECTOR_MODEL_INPUT_HPP

#include "ldpc/decoders/sector/sector_decoder.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace ldpc_test {

struct Fault {
    double p;
    std::vector<int> dets;
    std::vector<int> obs;
};

inline ldpc::SectorModelInput make_input(const std::vector<Fault>& faults, const std::vector<std::uint8_t>& sector,
                                         int observables) {
    ldpc::SectorModelInput in;
    in.detector_count = static_cast<int>(sector.size());
    in.observable_count = observables;
    in.detector_sector = sector;
    in.parent_det_ptr.push_back(0);
    in.parent_obs_ptr.push_back(0);
    for (const Fault& f : faults) {
        in.parent_det_ind.insert(in.parent_det_ind.end(), f.dets.begin(), f.dets.end());
        in.parent_obs_ind.insert(in.parent_obs_ind.end(), f.obs.begin(), f.obs.end());
        in.parent_det_ptr.push_back(static_cast<int>(in.parent_det_ind.size()));
        in.parent_obs_ptr.push_back(static_cast<int>(in.parent_obs_ind.size()));
        in.probabilities.push_back(f.p);
    }
    return in;
}

// The even detectors in sector 0, the odd ones in sector 1.
inline std::vector<std::uint8_t> interleaved(int detectors) {
    std::vector<std::uint8_t> sector;
    for (int d = 0; d < detectors; ++d) sector.push_back(static_cast<std::uint8_t>(d & 1));
    return sector;
}

// Two interleaved sectors and parents of degree 1 to 4, most of them mixed. The detectors of a parent may repeat, which
// folds them, and there is no observable.
inline ldpc::SectorModelInput random_model(std::mt19937_64& rng, int detectors, int parents,
                                           double max_probability = 0.2) {
    const std::vector<std::uint8_t> sector = interleaved(detectors);
    std::uniform_real_distribution<double> probability(0.005, max_probability);
    std::vector<Fault> faults;
    for (int j = 0; j < parents; ++j) {
        Fault fault{};
        for (int k = 1 + static_cast<int>(rng() % 4); k > 0; --k)
            fault.dets.push_back(static_cast<int>(rng() % static_cast<std::uint64_t>(detectors)));
        fault.p = probability(rng);
        faults.push_back(std::move(fault));
    }
    return make_input(faults, sector, 0);
}

// The same with observables; `allow_extremes` adds priors of 0, of 1 and of 0.7, repeated detectors and a silent parent on
// observable 0.
inline ldpc::SectorModelInput random_model(std::mt19937_64& rng, int detectors, int parents, int observables,
                                           bool allow_extremes) {
    const std::vector<std::uint8_t> sector = interleaved(detectors);
    std::vector<Fault> faults;
    std::uniform_real_distribution<double> prob(0.005, 0.25);
    for (int j = 0; j < parents; ++j) {
        Fault f;
        f.p = prob(rng);
        if (allow_extremes && (rng() % 17) == 0) f.p = (rng() & 1) ? 1.0 : 0.0;
        if (allow_extremes && (rng() % 23) == 0) f.p = 0.7;  // negative LLR
        const int deg = 1 + static_cast<int>(rng() % 4);
        for (int k = 0; k < deg; ++k) f.dets.push_back(static_cast<int>(rng() % static_cast<std::uint64_t>(detectors)));
        if (allow_extremes && (rng() % 29) == 0) f.dets.push_back(f.dets.front());  // duplicate target folds
        if ((rng() % 3) == 0 && observables > 0) f.obs.push_back(static_cast<int>(rng() % static_cast<std::uint64_t>(observables)));
        faults.push_back(f);
    }
    if (allow_extremes) faults.push_back({0.3, {}, {0}});  // detector-silent logical parent
    return make_input(faults, sector, observables);
}

// Parents of 1 to 4 distinct detectors, which fix their observables. Observable o reads sector 0 (`reads[o]` is 1), sector 1
// (2) or both (3): a parent flips it by a random function of its detectors in that sector, or by the sum of the two.
inline ldpc::SectorModelInput factored_model(std::mt19937_64& rng, int detectors, int parents, const std::vector<int>& reads) {
    std::uniform_real_distribution<double> probability(0.01, 0.2);
    std::map<std::vector<int>, bool> flips;  // of an observable, a sector and the detectors there
    std::vector<Fault> faults;
    for (int j = 0; j < parents; ++j) {
        std::set<int> dets;
        for (int k = 1 + static_cast<int>(rng() % 4); k > 0; --k)
            dets.insert(static_cast<int>(rng() % static_cast<std::uint64_t>(detectors)));
        Fault fault{probability(rng), {dets.begin(), dets.end()}, {}};
        for (int o = 0; o < static_cast<int>(reads.size()); ++o) {
            bool flip = false;
            for (int s = 0; s < 2; ++s) {
                std::vector<int> key{o, s};
                for (const int d : dets) if ((d & 1) == s) key.push_back(d);
                if ((reads[static_cast<std::size_t>(o)] >> s & 1) == 0 || key.size() == 2) continue;
                const auto [at, drawn] = flips.try_emplace(std::move(key), false);
                if (drawn) at->second = (rng() & 1U) != 0;
                flip = flip != at->second;
            }
            if (flip) fault.obs.push_back(o);
        }
        faults.push_back(std::move(fault));
    }
    return make_input(faults, interleaved(detectors), static_cast<int>(reads.size()));
}

// Two repetition chains, one a sector, of `per_sector` detectors and 2 per_sector - 1 columns each. `coupled` joins them by
// the parents {d, d + 1} of the even d, and then every parent on detector 0 flips the observable, which so factors through
// sector 0's group parities, as `hard_reweight` requires. Without it only {0} does.
inline std::shared_ptr<const ldpc::SectorModel> chain_model(int per_sector, bool coupled = false) {
    const int detectors = 2 * per_sector;
    std::vector<std::uint8_t> sector;
    std::vector<Fault> faults;
    const auto logical = [](bool flips) { return flips ? std::vector<int>{0} : std::vector<int>{}; };
    for (int d = 0; d < detectors; ++d) {
        sector.push_back(static_cast<std::uint8_t>(d & 1));
        faults.push_back({0.02 + 0.001 * (d % 7), {d}, logical(d == 0)});
        if (d + 2 < detectors) faults.push_back({0.03 + 0.001 * (d % 5), {d, d + 2}, logical(coupled && d == 0)});
        if (coupled && d % 2 == 0) faults.push_back({0.025 + 0.001 * (d % 3), {d, d + 1}, logical(d == 0)});
    }
    return std::make_shared<const ldpc::SectorModel>(make_input(faults, sector, 1));
}

// A list of set positions as a row of `width` bytes.
inline std::vector<std::uint8_t> row_of(std::span<const int> set, int width) {
    std::vector<std::uint8_t> row(static_cast<std::size_t>(width), 0U);
    for (const int j : set) row[static_cast<std::size_t>(j)] = 1U;
    return row;
}

// Reference: the syndrome of a vector over the input's parents.
inline std::vector<std::uint8_t> syndrome_of(const ldpc::SectorModelInput& in, const std::vector<std::uint8_t>& bits) {
    std::vector<std::uint8_t> syndrome(static_cast<std::size_t>(in.detector_count), 0U);
    for (std::size_t j = 0; j < bits.size(); ++j)
        if (bits[j])
            for (int k = in.parent_det_ptr[j]; k < in.parent_det_ptr[j + 1]; ++k)
                syndrome[static_cast<std::size_t>(in.parent_det_ind[static_cast<std::size_t>(k)])] ^= 1U;
    return syndrome;
}

// The syndrome of parents drawn at `scale` times their probabilities.
inline std::vector<std::uint8_t> sample(const ldpc::SectorModelInput& in, std::mt19937_64& rng, double scale = 1.0) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<std::uint8_t> bits;
    for (const double p : in.probabilities) bits.push_back(uniform(rng) < scale * p ? 1U : 0U);
    return syndrome_of(in, bits);
}

inline std::vector<std::vector<std::uint8_t>> samples(const ldpc::SectorModelInput& in, std::mt19937_64& rng, int shots,
                                                      double scale) {
    std::vector<std::vector<std::uint8_t>> out;
    for (int shot = 0; shot < shots; ++shot) out.push_back(sample(in, rng, scale));
    return out;
}

// The rows of a batch call one after another. The routes go to `routes`, or behind the rows where it is null.
template <typename T>
std::vector<std::uint8_t> batch(ldpc::SectorDecoder<T>& decoder, const std::vector<std::vector<std::uint8_t>>& syndromes,
                                int threads, std::vector<std::uint8_t>* routes = nullptr, bool logical = false) {
    const auto width =
        static_cast<std::size_t>(logical ? decoder.model().observable_count() : decoder.model().input_parent_count());
    const auto detectors = static_cast<std::size_t>(decoder.model().detector_count());
    const std::size_t shots = syndromes.size();
    std::vector<std::uint8_t> input, rows(shots * width, 0U), taken(shots, 0U);
    for (const auto& syndrome : syndromes) input.insert(input.end(), syndrome.begin(), syndrome.end());
    decoder.batch_decode(ldpc::detail::make_syndrome_rows(input.data(), detectors, shots, detectors),
                         ldpc::detail::make_mutable_rows(rows.data(), width, shots, width), taken.data(), threads, logical);
    if (routes != nullptr) *routes = std::move(taken);
    else rows.insert(rows.end(), taken.begin(), taken.end());
    return rows;
}

}  // namespace ldpc_test

#endif  // LDPC_TESTS_CPP_SUPPORT_SECTOR_MODEL_INPUT_HPP
