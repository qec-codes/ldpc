"""The kernel each serial decoder runs on a processor with AVX2 and no AVX-512.

``ROUTES`` names, for each decoder, precision and axis, the object that decodes one shot (``decode()``), a batch of
one, a batch of two shots (below the shots every tile holds: f64 4, f32 8, i16 16, i8 32) and a batch of 64. A child
process capped at ``LDPC_SIMD_BACKEND=avx2`` decodes a distance 5 surface-code sample on one thread and prints what
the decoders' counters say ran; that must be the row of ``ldpc.capabilities()`` the table names. The ensembles have
eight members; the single shots run their layers on a team of the members.
"""

import json
import os

import pytest

import ldpc
from _helpers import route_object_runs
from _subprocess import run_ldpc_python

SCALAR = ("scalar", "Scalar/w1")
#: (decoder, precision, axis): (object, what the counters say) of decode(), batches of 1, 2 and 64 shots
ROUTES = {
    ("ensemble", "f32", "horizontal"): [("horizontal_edge_avx2", "Avx2/w8")] * 3 + [("serial_ensemble_avx2", "Avx2/w8")],
    ("ensemble", "f32", "vertical"): [SCALAR] * 3 + [("serial_ensemble_vertical_avx2", "Avx2/w8")],
    ("ensemble", "f64", "horizontal"): [("horizontal_edge_avx2", "Avx2/w4")] * 3
    + [("serial_ensemble_avx2_f64", "Avx2/w4")],
    ("ensemble", "f64", "vertical"): [SCALAR] * 3 + [("serial_ensemble_vertical_avx2", "Avx2/w4")],
    ("ensemble", "i16", "horizontal"): [("serial_ensemble_nodelane_i16_avx2", "Avx2NodeLane/w16")] * 2
    + [("serial_ensemble_edge_i16_avx2", "Avx2/w16"), ("serial_ensemble_avx2_i16", "Avx2/w16")],
    ("ensemble", "i16", "vertical"): [SCALAR] * 2 + [("serial_ensemble_vertical_crossshot_i16", "Avx2/w16")] * 2,
    ("ensemble", "i8", "horizontal"): [("simd_executor_avx2", "Avx2/w8")] * 3 + [("simd_executor_avx2", "Avx2/w32")],
    ("ensemble", "i8", "vertical"): [SCALAR] * 3 + [("simd_executor_avx2", "Avx2/w32")],
    ("bp", "f32", "horizontal"): [("horizontal_edge_avx2", "EdgeSimd/w8")] * 3
    + [("simd_executor_avx2", "NativeCrossShot/w8")],
    ("bp", "f32", "vertical"): [SCALAR] * 2 + [("simd_executor_avx2", "NativeCrossShot/w8")] * 2,
    ("bp", "f64", "horizontal"): [("horizontal_edge_avx2", "EdgeSimd/w4")] * 3
    + [("simd_executor_avx2", "NativeCrossShot/w4")],
    ("bp", "f64", "vertical"): [SCALAR] * 2 + [("simd_executor_avx2", "NativeCrossShot/w4")] * 2,
}

_CHILD = """
import json, sys
import numpy as np
import ldpc
from _circuits import sampled_problem

pcm, probs, syndromes = sampled_problem("surface_uniform_d5_x_p1e-3")
shots = np.ascontiguousarray(syndromes[syndromes.any(axis=1)][:64], dtype=np.uint8)
assert len(shots) == 64
SCHEDULES = {"horizontal": "SerialHorizontalCheckwise", "vertical": "SerialVerticalBitwise"}


def ensemble(precision, axis):
    single, batch = (ldpc._EnsembleBpDecoder(
        pcm, channel_probs=probs, max_iterations=30, ensemble_size=8, precision=precision, schedule=SCHEDULES[axis],
        collect_statistics=True, **run) for run in (dict(_execution_policy="PathParallelLatency", layered=True), {}))

    def ran(decoder):
        counters = decoder.counters
        return (f"{counters['selected_backend'].name}/w{counters['selected_vector_width']}",
                int(counters["adopted_shots"]) == 0 and int(counters["scalar_fallback_shots"]) > 0)

    single.decode(shots[0])
    out = [ran(single)]
    for decoder, count in ((single, 1), (batch, 2), (batch, 64)):
        decoder.batch_decode(np.ascontiguousarray(shots[:count]), num_threads=1)
        out.append(ran(decoder))
    return out


def bp(precision, axis):
    decoder = ldpc.BpDecoder(pcm, channel_probs=probs, max_iterations=20, precision=precision,
                             schedule=getattr(ldpc.BpSchedule, SCHEDULES[axis]), layered=True)

    def one_shot():
        if decoder._serial_horizontal_edge_simd_active:
            return f"EdgeSimd/w{decoder._serial_horizontal_edge_simd_width}"
        return "Scalar/w1"

    decoder.decode(shots[0])
    out = [(one_shot(), True)]
    for count in (1, 2, 64):
        lanes = int(decoder.explain(count, "batch")["lane_width"] or 1)
        decoder.batch_decode(np.ascontiguousarray(shots[:count]), num_threads=1)
        if not decoder._last_flat_batch_used_native:  # every shot ran as decode() runs it
            out.append((one_shot(), True))
        else:
            vector = decoder._last_flat_batch_native_vector_bytes
            assert vector in (0, 32), vector
            out.append((f"NativeCrossShot/w{lanes}" if vector else "Scalar/w1", False))
    return out


print(json.dumps({" ".join(row): {"ensemble": ensemble, "bp": bp}[row[0]](*row[1:]) for row in json.loads(sys.argv[1])}))
"""


def _object(decoder: str, precision: str, axis: str, ran: str, per_shot: bool) -> str:
    """The one AVX2 row of the capability table that what the counters say resolves to."""
    name, width = ran.split("/w")
    if name == "Scalar":
        return "scalar"
    routes = (("node_lane",) if "NodeLane" in name else ("cross_shot",) if not per_shot
              else ("vertical_wave",) if axis == "vertical" else ("edge",) if decoder == "bp" else ("edge", "intra_frame"))
    (found,) = {row["object"] for row in ldpc.capabilities()
                if decoder in row["used_by"] and row["precision"] == precision and row["isa"] == "avx2"
                and row["route"] in routes and row["axis"] in (axis, "any") and row["lane_width"] == int(width)
                and row["runtime_available"]}
    return found


def test_each_serial_decoder_runs_the_avx2_object_of_the_table() -> None:
    if not route_object_runs("avx2"):
        pytest.skip("AVX2 is unavailable on this CPU or build")
    env = dict(os.environ, LDPC_SIMD_BACKEND="avx2", OMP_NUM_THREADS="1")
    done = run_ldpc_python(_CHILD, args=[json.dumps(list(ROUTES))], env=env,
                           timeout=300)
    assert done.returncode == 0, done.stderr
    ran = json.loads(done.stdout)
    seen = {row: [(_object(*row, witness, per_shot or call < 2), witness)
                  for call, (witness, per_shot) in enumerate(ran[" ".join(row)])] for row in ROUTES}
    assert seen == ROUTES
