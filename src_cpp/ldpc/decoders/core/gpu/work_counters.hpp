// work_counters.hpp
//
// Optional counters of the work of a CUDA decode. A member round is one BP
// iteration that ran; a published member round is clipped at the cutoff of the
// complete-round rule.
#pragma once
#include <array>
#include <cstddef>
namespace ldpc::gpu {
using WorkCount = unsigned long long;
static_assert(sizeof(WorkCount) == 8);
enum WorkField : std::size_t {
    ExecutedMemberRounds, PublishedMemberRounds, AdmittedCandidates,
    PublishedShotRounds, WorkFieldCount
};
using WorkCounters = std::array<WorkCount, WorkFieldCount>;
}
