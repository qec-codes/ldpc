"""Native geometry agrees with independent conflicts and ordered DAG depth."""
import inspect

import numpy as np
import pytest

from ldpc import PCM
from ldpc.schedules import AxisScheduleSpec
from ldpc.utils import colouring


def pcm_from_dense(matrix):
    rows, columns = np.nonzero(matrix)
    ptr = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=len(matrix)))))
    return PCM(*matrix.shape, ptr.tolist(), columns.tolist())


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_native_waves_match_independent_longest_dependency_paths(axis):
    rng = np.random.default_rng(4608)
    for _ in range(12):
        matrix = rng.random((17, 13)) < .16
        pcm = pcm_from_dense(matrix)
        incidence = matrix if axis == "horizontal" else matrix.T
        supports = [set(np.flatnonzero(row)) for row in incidence]
        order = rng.permutation(len(supports)).tolist()
        depth = {}
        for unit in order:
            depth[unit] = 1 + max((depth[previous] for previous in depth
                                 if supports[unit] & supports[previous]), default=0)
        waves = AxisScheduleSpec(pcm, axis=axis, order=order).waves
        assert AxisScheduleSpec(matrix.astype(np.uint8), axis=axis, order=order).waves == waves  # a dense matrix, as colouring takes
        assert len(waves) == max(depth.values())
        assert waves == tuple(tuple(unit for unit in order if depth[unit] == level)
                              for level in range(1, len(waves) + 1))
        original = colouring(pcm, axis=axis)
        assert original == colouring(pcm, axis=axis, balance="none")
        for balance in ("none", "nodes", "degree"):
            classes = colouring(pcm, axis=axis, balance=balance)
            assert classes == colouring(pcm, axis=axis, balance=balance)
            assert len(classes) == len(original)
            assert sorted(unit for group in classes for unit in group) == list(range(len(supports)))
            weights = ([max(1, len(support)) for support in supports] if balance == "degree"
                       else [1] * len(supports))
            objective = lambda groups: sum(sum(weights[u] for u in g) ** 2 for g in groups)
            assert objective(classes) <= objective(original)
            for group in (*waves, *classes):
                assert group
                occupied = set()
                for unit in group:
                    assert not occupied & supports[unit]
                    occupied |= supports[unit]
            layered = [unit for group in classes for unit in group]
            assert len(AxisScheduleSpec(pcm, axis=axis, order=layered).waves) <= len(classes)


def test_empty_axes_and_colour_lower_bound():
    assert colouring(PCM(0, 0, [0], [])) == ()
    for axis, units in (("horizontal", 0), ("vertical", 3)):
        assert sorted(sum(colouring(np.zeros((0, 3), np.uint8), axis=axis, balance="degree"), ())) == list(range(units))
    # Three rows touching one column form a clique: three colours is minimal.
    pcm = PCM(3, 1, [0, 1, 2, 3], [0, 0, 0])
    assert len(colouring(pcm)) == 3
    assert AxisScheduleSpec(pcm, order=[2, 0, 1]).waves == ((2,), (0,), (1,))
    with pytest.raises(ValueError, match="axis"):
        colouring(pcm, axis="diagonal")
    with pytest.raises(ValueError, match="balance"):
        colouring(pcm, balance="uniform")


def test_balanced_nodes_reach_an_attainable_equitable_partition():
    # A triangle needs three colours; six isolated rows can fill all three.
    matrix = np.zeros((9, 3), dtype=np.uint8)
    matrix[:3] = [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    pcm = pcm_from_dense(matrix)
    assert tuple(map(len, colouring(pcm))) == (7, 1, 1)
    assert tuple(map(len, colouring(pcm, balance="nodes"))) == (3, 3, 3)


@pytest.mark.parametrize("rewritten", [False, True])
def test_extraction_preserves_native_basis_and_detached_storage(rewritten):
    stim = pytest.importorskip("stim")
    pytest.importorskip("scipy")
    from ldpc.sector import SectorModel
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3,
                                     rounds=3, after_clifford_depolarization=.003)
    model = SectorModel._from_circuit(circuit, max_row_xors=2)
    for sector in (0, 1):
        shape = (model.native.local_csr if rewritten else model.native.sector_csr)(sector)
        pcm = model._sector_matrix(sector, rewritten=rewritten, format="pcm")
        assert (pcm.check_count, pcm.bit_count) == shape[:2]
        np.testing.assert_array_equal(pcm.csr_ptr, shape[2])
        np.testing.assert_array_equal(pcm.csr_ind, shape[3])
        dense = model.sector_matrix(sector, rewritten=rewritten, dense=True)
        sparse = model.sector_matrix(sector, rewritten=rewritten)
        np.testing.assert_array_equal(dense, sparse.toarray())
        np.testing.assert_array_equal(dense, model.sector_matrix(sector, dense=True,
                                                               rewritten=rewritten))
        dense[:] = 0
        sparse.data[:] = 0
        assert np.any(model.sector_matrix(sector, rewritten=rewritten, dense=True))
    with pytest.raises(ValueError, match="sector"):
        model.sector_matrix(2)
    with pytest.raises(ValueError, match="format"):
        model._sector_matrix(0, format="coo")
    # The public method keeps its signature: dense= and rewritten=, no format=.
    assert list(inspect.signature(SectorModel.sector_matrix).parameters) == ["self", "sector", "dense", "rewritten"]
