"""Decode a parity-check matrix: random bit flips on a bivariate bicycle code, by BP alone, by BP+OSD and by BP+LSD.

    python -m pip install "ldpc[examples]"
    python examples/decode_matrix.py

A shot is solved if its correction explains the syndrome. It fails if it is not solved, or if the correction and the errors
together flip a logical.
"""

import numpy as np

import ldpc
from ldpc import mod2

p, shots = 0.03, 100_000

# The checks of the code [[144, 12, 12]]: x and y are cyclic shifts, a = x^3 + y + y^2 and b = y^3 + x + x^2.
x = np.kron(np.roll(np.eye(12, dtype=int), 1, axis=1), np.eye(6, dtype=int))
y = np.kron(np.eye(12, dtype=int), np.roll(np.eye(6, dtype=int), 1, axis=1))
a, b = x @ x @ x + y + y @ y, y @ y @ y + x + x @ x
hx, hz = np.hstack([a, b]), np.hstack([b.T, a.T])
logical_x, logical_z = mod2.logicals(hx, hz)

# Every qubit flips with probability p. The Z checks see the flips, and the logical Zs tell which of them matter.
errors = np.random.default_rng(seed=1).random((shots, hz.shape[1])) < p
syndromes = mod2.matmul(errors, hz.T)

print(f"{hz.shape[0]} checks, {hz.shape[1]} qubits, {logical_z.shape[0]} logicals, {shots:,} shots at p = {p}")
for decoder_class in (ldpc.BpDecoder, ldpc.BpOsdDecoder, ldpc.BpLsdDecoder):
    decoder = decoder_class(hz, channel_probs=p)
    corrections, details = decoder.batch_decode(syndromes, details=True)
    solved = details.converged
    wrong = mod2.matmul(errors ^ corrections, logical_z.T).any(axis=1)
    print(f"{decoder_class.__name__:13} solved {solved.mean():6.1%}, failed {(wrong | ~solved).mean():6.2%}")

# One shot at a time works the same way.
print("qubits to flip in the first shot:", np.flatnonzero(decoder.decode(syndromes[0])))
