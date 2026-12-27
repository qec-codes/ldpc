"""Priors at or above one half read "not flipped" on every schedule and precision.

The probability-to-LLR clamp (``decoders/core/channel_llr.hpp``) caps a
crossover probability just below one half, so the prior stays positive and
never claims a bit is more likely flipped than not. The flooding schedules
decide a bit as flipped when its LLR lies inside a small band around zero
(``llr <= 16 * epsilon``), while the serial schedules use ``v <= 0``. The cap
therefore has to land outside that band, or the flooding schedules alone read a
clamped prior as flipped: in float32 the band is 1.9e-6 wide, far wider
than the one-ulp step below one half. The cap is therefore 0.5 - 17 ulps in
float32: a probability above it, the sixteen in-band values below one half
included, clamps to it; one below it keeps its own prior.

At a zero iteration budget the published hard decision is the prior's own, so
every (schedule, precision, backend) cell must publish the same all-zero
vector for a syndrome no bit at or above one half explains on its own. After
real rounds the schedules are different algorithms, so the nonzero-budget
cells compare float32 with float64 and CUDA with the CPU, schedule by
schedule; every decoder names ``layered=False``, since the two backends
resolve an omitted ``layered`` to different orders. These cells pin the
``channel_probs`` route. A caller's own ``channel_llrs`` are the caller's values and are never clamped:
an LLR inside the band reads as flipped on the flooding schedules by their
decision rule. The last cell pins that the clamped prior, read back from the
CPU decoder's ``channel_llrs`` and handed in as LLRs, publishes on each backend
what that backend's probabilities did, so CUDA clamps to the CPU's value.

Notation
--------
``p``       the probability on bits 0 and 3 (the others are 0.05): one half,
            one float32 ulp above it, 0.8, 0.9, one ulp below one, and one
            float32 ulp below one half, whose own prior (1.2e-7) lies inside
            the float32 band and so clamps with the others.
``budget``  ``max_iterations``; 0 publishes the priors' own decision.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc

H = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], dtype=np.uint8)
SYNDROME = np.array([0, 0, 1], dtype=np.uint8)
SCHEDULES = ("Flooding", "SingleScanFlooding", "SerialVerticalBitwise",
             "SerialHorizontalCheckwise")
PRECISIONS = ("f32", "f64")
BACKENDS = ("auto",) + (
    ("cuda",) if "cuda" in ldpc._decoder_support_matrix()["BpDecoder"] else ())

PRIORS = (
    0.5,
    float(np.nextafter(np.float32(0.5), np.float32(1))),
    0.8,
    0.9,
    float(np.nextafter(np.float32(1), np.float32(0))),
    float(np.nextafter(np.float32(0.5), np.float32(0))),   # in the float32 band
)


def _decoder(p, schedule, precision, backend, budget, **channel):
    channel = channel or {"channel_probs": [p, 0.05, 0.05, p, 0.05]}
    return ldpc.BpDecoder(H, max_iterations=budget, schedule=schedule,
                           precision=precision, backend=backend, layered=False,
                           **channel)


def _decode(p, schedule, precision, backend, budget, **channel):
    decoder = _decoder(p, schedule, precision, backend, budget, **channel)
    single = np.asarray(decoder.decode(SYNDROME))
    batch = np.asarray(decoder.batch_decode(np.stack([SYNDROME] * 3)))
    assert (batch == single).all()
    return single.tolist()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", PRIORS)
def test_zero_budget_reads_half_and_above_as_not_flipped(p, backend):
    published = {(schedule, precision): _decode(p, schedule, precision, backend, 0)
                 for schedule in SCHEDULES for precision in PRECISIONS}
    assert published == {cell: [0, 0, 0, 0, 0] for cell in published}


@pytest.mark.parametrize("budget", (1, 5))
@pytest.mark.parametrize("p", PRIORS)
def test_nonzero_budget_float32_matches_float64_and_cuda_matches_cpu(p, budget):
    for schedule in SCHEDULES:
        cells = {(precision, backend): _decode(p, schedule, precision, backend, budget)
                 for precision in ("f32", "f64") for backend in BACKENDS}
        reference = cells[("f64", "auto")]
        assert cells == {cell: reference for cell in cells}, schedule


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("p", PRIORS)
def test_clamped_prior_through_channel_llrs_publishes_the_same(p, precision, backend):
    llrs = np.asarray(_decoder(p, "Flooding", precision, "auto", 0).channel_llrs)
    assert llrs[0] > 0 and llrs[0] == llrs[3]
    for schedule in SCHEDULES:
        for budget in (0, 1):
            assert (_decode(p, schedule, precision, backend, budget,
                            channel_llrs=llrs.tolist())
                    == _decode(p, schedule, precision, backend, budget)), (schedule, budget)
