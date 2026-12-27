# Belief propagation

This page shows how to run belief propagation (BP) by itself, and how to set its schedule, update rule and iterations in
decoders that use BP.

```python
import ldpc

H = [[1, 1, 0], [0, 1, 1]]
decoder = ldpc.BpDecoder(H, channel_probs=0.05, max_iterations=20)
correction = decoder.decode([1, 0])
print(correction, decoder.converged, decoder.iter)
```

## How BP works

Each column of `H` is a fault or bit, and each row is a check. They pass **messages** as log-likelihood ratios
`log((1 - p) / p)` (positive for "no fault"). Each fault keeps a **total** equal to its own ratio plus the last message from
each of its checks. One **iteration** updates every message once, in both directions:

| Update | New message |
| --- | --- |
| Check to fault (check to bit) | Computed from the check's syndrome bit and its other faults using the [check update](#check-update) |
| Fault to check (bit to check) | The fault's total minus this check's last message |

After an iteration, each fault is set by the sign of its total. BP stops when these faults match the syndrome (`converged`),
or after `max_iterations` (30 by default). An unconverged shot needs a [repair](repair.md).

## Schedules

A serial schedule uses new messages immediately and usually needs fewer iterations. A flooding schedule computes all messages
from the previous iteration.

![One iteration of the flooding, horizontal and vertical schedules, with the messages from checks to faults and back](figures/schedules.svg)

*One iteration on the matrix above. Circles are the three faults and squares are the two checks. A serial schedule runs both
updates at one check or fault before moving on.*

| `schedule=` | Updates | Typical use |
| --- | --- | --- |
| `"SerialHorizontalCheckwise"` | Horizontal: check by check | The default |
| `"SerialVerticalBitwise"` | Vertical: fault by fault | To match version 2's `"serial"` |
| `"SingleScanFlooding"` | All at once, in one sweep | To match version 2's `"parallel"` |
| `"Flooding"` | All at once, in two sweeps | The textbook form |

A vertical schedule is slower than horizontal, and many times slower for single shots. In `"i8"` it also fails more often
than in `"f32"`. With `method="sector_passing"`, `"Flooding"` needs `max_iterations` or `iterations_per_pass`, and
`"SingleScanFlooding"` is not available.

Pass [`layered=True`](layers.md) to parallelise serial updates, or [`layers=`](layers.md#your-own-layers) to set a custom
order.

## Check update

| `check_update=` | Messages from checks to faults |
| --- | --- |
| `"MinSum"` | Uses the smallest incoming magnitude (default) |
| `"ProductSum"` | Exact rule for floats, slower. Use `precision="f64"`, and pass `allow_approximate_math=True` on CUDA |

Min-sum overestimates messages, so `min_sum_normalization` scales them down:

| Decoder | Default | Advice |
| --- | --- | --- |
| `Vibe(circuit)` and sector passing (any class) | 0.875 | Keep default |
| The BP classes on a circuit's whole matrix or a classical LDPC code | 1.0 | Use 0.875 for fewer failures |
| The BP classes on one sector only | 1.0 | 0.875 on superdense and bivariate bicycle codes, 1.0 on surface codes |

Use [`tune`](choosing.md#tuning-on-your-own-circuit) to pick a scale for your circuit.

## Iterations

When a repair follows BP, `max_iterations=20` is usually enough. More iterations take longer and rarely solve a stuck shot.
Small codes can fail more often at 10 iterations. On a whole matrix, `max_iterations=0` skips BP in the BP classes.

## Changing the probabilities

On a whole matrix, the three BP classes accept new probabilities, one per column or one for all. The update runs in place on
the CPU and rebuilds on CUDA:

```python
bp = ldpc.BpDecoder([[1, 1, 1]], channel_probs=[0.01, 0.2, 0.01])
first = bp.decode([1])
bp.update_channel_probs([0.01, 0.01, 0.2])
second = bp.decode([1])
print(first, second)
```

Pass log-likelihood ratios from 1e-5 to 27 to `bp.update_llrs(llrs)` instead. On the CPU this is faster and skips validation.

With `fractional_bits="auto"`, updates keep the initial bit count. Rebuild the decoder if the probabilities change a lot.

See [`BpDecoder`](sphinx/api/bp_decoder.rst) for its methods, [options](options.md) for the keywords, and the
[papers](sphinx/references.rst#belief-propagation).
