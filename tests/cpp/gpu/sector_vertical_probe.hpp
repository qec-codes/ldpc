// Internal test seam, outside ldpc.hpp. Defined only when
// LDPC_BUILD_CPP_TESTS enables the private CUDA probe build.
#pragma once
namespace ldpc::gpu {
void sector_vertical_cache_probe(bool bounded);
void sector_history_rows_probe(bool bounded);
// Exact work publication at both exits of a preemptible iteration.
void sector_preempt_work_probe();
// The int8 interface tables read on the device against the host reads (sector_code_probe.inc).
void sector_code_table_probe();
// cheaper()'s content tie at the batch-one and 128-thread widths (sector_code_probe.inc).
void sector_tie_scan_probe();
}
