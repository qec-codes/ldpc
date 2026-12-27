"""Decode a Stim circuit with Vibe, one shot or a batch: to the logical flips, or to the likely errors behind them.

Decode one shot as it arrives, its paths side by side on the cores. Decode recorded shots as a batch, far faster per shot.
"""

import ldpc
import stim

p = 0.001
circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_x", distance=5, rounds=5, after_clifford_depolarization=p,
    before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)
shots, flips = circuit.compile_detector_sampler(seed=1).sample(100_000, separate_observables=True)
shot = shots[shots.sum(axis=1).argmax()]  # the one with the most detections

# Logical flips, one entry for each observable. A shot fails where the prediction differs from the sampled flip.
decoder = ldpc.Vibe(circuit)
print("flips of one shot:", decoder.decode(shot))
predicted = decoder.batch_decode(shots)
print((predicted != flips).any(axis=1).sum(), "of", len(shots), "shots fail")

# Errors of the circuit's detector error model. Errors with the same flips share an entry.
error = decoder.decode_correction(shot)
errors = decoder.batch_decode_correction(shots)

# compile_dem holds that model as matrices: the detectors and the observables that each error flips.
model = ldpc.dem.compile_dem(circuit)
checks, observables = model.dense()
print("detections of one shot:", *shot.nonzero()[0])
for column in error.nonzero()[0]:
    print("  error", column, "flips", *model.mechanisms[column].detectors)
print((ldpc.mod2.matmul(errors, checks.T) == shots).all(axis=1).sum(), "shots are explained by their errors")
print((ldpc.mod2.matmul(errors, observables.T) != flips).any(axis=1).sum(), "shots fail by their errors")
