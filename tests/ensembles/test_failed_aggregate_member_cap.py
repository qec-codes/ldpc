"""``failure_aggregate='first_two'`` reads two members: a larger set publishes the row and the repair of its first two."""

from __future__ import annotations

import numpy as np
import pytest

from _helpers import EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, layered_pcm

PCM = layered_pcm()


def _decoder(cls, members):
    return cls(PCM, channel_probs=np.full(PCM.shape[1], 0.05), ensemble_size=members, correction_limit=members,
               max_iterations=1, seed=24301, failure_aggregate="first_two")


@pytest.mark.parametrize("cls", (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder))
@pytest.mark.parametrize("members", (3, 4, 16, 64))
def test_a_larger_set_publishes_the_row_of_its_first_two_members(cls, members):
    """On shots that no member proves. One member publishes its own posterior, not scaled."""
    errors = (np.random.default_rng(24301).random((256, PCM.shape[1])) < 0.4).astype(np.uint8)
    syndromes = np.unique(errors @ PCM.T % 2, axis=0)
    pair, wide = _decoder(cls, 2), _decoder(cls, members)
    assert [member.order for member in wide.members[:2]] == [member.order for member in pair.members]
    failed = 0
    for syndrome in syndromes:
        rows = [np.asarray(decoder.decode(syndrome)) for decoder in (pair, wide)]
        if wide.last_selected_member != -1:
            continue
        failed += 1
        np.testing.assert_array_equal(*rows)
        if cls is EnsembleBpDecoder:
            assert wide.last_aggregate_llrs.tobytes() == pair.last_aggregate_llrs.tobytes()
            one = _decoder(cls, 1)
            one.decode(syndrome)
            assert one.last_aggregate_llrs.tobytes() == one.last_posterior_llrs.tobytes()
    assert failed
