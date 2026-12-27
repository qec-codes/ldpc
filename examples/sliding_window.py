"""Decode a long memory experiment in sliding windows: recorded shots in one call, then rounds as they arrive.

    python -m pip install "ldpc[examples]"
    python examples/sliding_window.py
"""

import stim

import ldpc

d, p = 5, 0.001
circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_x", distance=d, rounds=4 * d, after_clifford_depolarization=p,
    before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)
dets, actual = circuit.compile_detector_sampler(seed=1).sample(100_000, separate_observables=True)

# Each step reads `window` rounds and keeps the result of the first `commit`. The class decodes inside the windows, and one
# call decodes all windows of all shots.
window, commit = (3 * d + 1) // 2, d
for decoder_class in (ldpc.BpLsdDecoder, ldpc.Vibe):
    decoder = decoder_class(circuit, window=window, commit=commit)
    failures = (decoder.batch_decode(dets) != actual).any(axis=1).sum()
    whole = (decoder_class(circuit).batch_decode(dets) != actual).any(axis=1).sum()
    print(f"{decoder_class.__name__:12} {failures} of {len(dets):,} shots fail in windows, {whole} without")

# A stream is for detectors that arrive while the experiment runs; recorded shots need none. On the CPU it takes 1,024 shots
# side by side and can take more on several cores. While it is open the decoder takes no batch.
live = dets[:100]
expected = decoder.batch_decode(live)
with decoder.start_stream(len(live)) as stream:
    while stream.next_round is not None:
        arrived = stream.next_round
        for result in stream.push(live[:, stream.next_rows]):  # the windows that this round completes, often none
            flips = result["logical_delta"].sum()
            print(f"  round {arrived:2} is in: window {result['window']} is decoded, {flips} logical flips")
    predicted, satisfied = stream.finish()
print("same predictions as in one call:", (predicted == expected).all())
