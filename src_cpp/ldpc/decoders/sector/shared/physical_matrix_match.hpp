// shared/physical_matrix_match.hpp
//
// Checks that a matrix has the columns of a SectorModel's original error mechanisms, and says what a logical-sector
// window proves. The CPU and CUDA windows both prepare through it, so keep one rule for both.
//
// A window with proof = logical_sector is accepted only after the dimensions match SectorModel::input_parent_count and
// the row shifts of the mechanisms that always happen agree.

#ifndef LDPC_DECODERS_SECTOR_SHARED_PHYSICAL_MATRIX_MATCH_HPP
#define LDPC_DECODERS_SECTOR_SHARED_PHYSICAL_MATRIX_MATCH_HPP
#include "sector_model.hpp"
#include "sector_pass_plan.hpp"
#include "sector_projection.hpp"
#include "../../../core/pcm.hpp"
#include <algorithm>
#include <vector>

namespace ldpc::sector_detail {
// Fixed-zero parents always publish zero. Fixed-one parents matter through
// their combined row offset; stochastic supports retain original IDs.
inline bool input_parent_matrix_matches(const SectorModel& model,
                                        const PCM& matrix,
                                        int row_count,
                                        const std::vector<int>& parent_ptr,
                                        const std::vector<int>& parent_ind,
                                        const std::vector<std::uint8_t>& row_shift) {
    if (matrix.check_count != row_count ||
        matrix.bit_count != model.input_parent_count()) return false;
    // bit_count == input_parent_count here, checked directly above.
    const std::vector<int> stochastic = input_to_parent_index(model);
    std::vector<int> row;
    for (int r = 0; r < matrix.check_count; ++r) {
      row.clear();
      unsigned shift = 0;
      for (int e = matrix.csr_ptr[std::size_t(r)]; e < matrix.csr_ptr[std::size_t(r) + 1]; ++e) {
        const int col = matrix.csr_ind[std::size_t(e)], parent = stochastic[std::size_t(col)];
        if (parent >= 0)
          row.push_back(parent);
        else
          shift ^= model.fixed_bits()[std::size_t(col)];
      }
      std::sort(row.begin(), row.end());
      size_t write = 0;
      for (size_t begin = 0; begin < row.size();) {
        size_t end = begin + 1;
        while (end < row.size() && row[end] == row[begin])
          ++end;
        if ((end - begin) & 1)
          row[write++] = row[begin];
        begin = end;
      }
      row.resize(write);
      const int begin = parent_ptr[std::size_t(r)],
                end = parent_ptr[std::size_t(r) + 1];
      if (shift != row_shift[std::size_t(r)] ||
          row.size() != std::size_t(end - begin) ||
          !std::equal(row.begin(), row.end(), parent_ind.begin() + begin))
        return false;
    }
    return true;
}

// Check the detectors x input-parents matrix against the model's detector supports and syndrome offset.
inline bool physical_matrix_matches(const SectorModel& model, const PCM& matrix) {
    return input_parent_matrix_matches(model, matrix, model.detector_count(),
                                       model.det_parent_ptr(), model.det_parent_ind(),
                                       model.syndrome_shift());
}

// The same check for the observables x input-parents matrix a logical-sector window projects through: each row's
// stochastic parents of odd multiplicity are the model's observable's, and its fixed-one parents its offset.
inline bool logical_matrix_matches(const SectorModel& model, const PCM& matrix) {
    return input_parent_matrix_matches(model, matrix, model.observable_count(),
                                       model.obs_parent_ptr(), model.obs_parent_ind(),
                                       model.logical_shift());
}

// A logical-sector window's proof scope, certified on its enclosing model: an unmarked (whole) model whose
// observables factor through exactly one sector by the algebraic test (a window's marker never certifies), and
// whose input-parent detector and observable matrices are the window's original ones. The rows are that sector's
// original detectors: the rows the window's flags prove.
struct LogicalSectorScope {
    int sector = -1;
    std::vector<std::uint8_t> rows;
};
inline LogicalSectorScope logical_sector_scope(const SectorModel& model, const PCM& detectors, const PCM* observables) {
    if (model.logical_sector() != -1)
        LDPC_THROW("window: proof = logical_sector certifies a whole SectorModel only: a window's model cannot show "
                   "the logical support");
    LogicalSectorScope scope;
    scope.sector = SectorPassPlan::algebraic_support(model).inferred();
    if (scope.sector < 0)
        LDPC_THROW("sector: proof = logical_sector requires the observables to factor through exactly one sector");
    if (!observables || !physical_matrix_matches(model, detectors) || !logical_matrix_matches(model, *observables))
        LDPC_THROW("window: a logical-sector window's original detector and observable matrices must be its "
                   "enclosing model's");
    scope.rows.resize(model.detector_sector().size());
    for (std::size_t r = 0; r < scope.rows.size(); ++r)
        scope.rows[r] = static_cast<std::uint8_t>(model.detector_sector()[r] == scope.sector);
    return scope;
}
} // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_PHYSICAL_MATRIX_MATCH_HPP
