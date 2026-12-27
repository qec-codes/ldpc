// History probe device entries compile separately from every production module.
// The owner fixture retains private workspace access through external stubs;
// trace kernels use the same shared history recurrence as production entries.
#define LDPC_SECTOR_THREADS 128
#define LDPC_SECTOR_HISTORY_BODY
#define LDPC_HISTORY_PROBE_DEFINITIONS
#include "ldpc/decoders/sector/gpu/sector_kernels.cuh"

namespace ldpc::gpu {
using namespace sector_kernels;
#include "sector_history_probe.cuh"
} // namespace ldpc::gpu
