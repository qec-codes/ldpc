// Internal native qualification seam; absent from the public umbrella.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
namespace ldpc::gpu {
template <class Real> class SectorDecoderT;
void sector_lift_index_probe(bool bounded);
void sector_integer_history_probe(bool bounded);
// Whether the owner sums integer evidence codes in int32 (degree x storage cap < 2^24).
bool sector_integer_evidence_probe(const SectorDecoderT<float>& owner);
// arrival_cutoff under correction_limit, after a joined call of `shots` in one chunk: per shot its ticket
// count, and per (shot, path) whether the path proved by BP (a Threshold or Lift answer) and whether it holds an
// admitted convergence.
struct SectorArrivalRecord {
    std::vector<int> tickets;
    // admitted: a kept convergence checkpoint; repaired: a path that ran to its end before K tickets and was
    // repaired (its candidate competes beside the admitted ones).
    std::vector<std::uint8_t> proved, admitted, repaired;
};
SectorArrivalRecord sector_arrival_probe(const SectorDecoderT<float>& owner, std::size_t shots);
// Sets the owner's batch-one capacity to zero, the reading a 512-thread entry that cannot be resident gives (an
// architecture whose instance exceeds 128 registers), and drops its cached graphs.
void sector_no_batch_one_probe(SectorDecoderT<float>& owner);
// Sets the owner's cluster batch-one capacity to zero, so a batch-one call runs the 512-thread task.
void sector_no_cluster_probe(SectorDecoderT<float>& owner);
// Whether a call of `shots` forks the soft and hard paths into two graph branches; the seam that turns it off; the
// seam that branches a branching cohort on a model below the width admission; and that admission's column count.
bool sector_fork_probe(const SectorDecoderT<float>& owner, std::size_t shots);
void sector_no_fork_probe(SectorDecoderT<float>& owner);
void sector_narrow_fork_probe(SectorDecoderT<float>& owner);
int sector_branch_columns_probe();
}
