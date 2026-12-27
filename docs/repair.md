# Repair with OSD and LSD

OSD and LSD find a correction when BP does not converge.

```python
import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=6,
                                 after_clifford_depolarization=0.001)
sampler = circuit.compile_detector_sampler(seed=1)
dets, actual = sampler.sample(100_000, separate_observables=True)
decoder = ldpc.BpLsdDecoder(circuit, max_iterations=20, refinement=32)
predicted = decoder.batch_decode(dets)
print((predicted != actual).any(axis=1).sum(), "of", len(dets), "shots failed")
```

On quantum codes BP often stalls, because different faults explain a syndrome equally well. The repair starts from BP's
likelihoods, and its correction satisfies every check.

## OSD-0 and LSD-0

![OSD-0 solves with 30 independent faults out of 61. LSD-0 solves in three small clusters.](figures/repair.svg)

*BP left this distance-6 surface code shot unsolved at p = 0.05. The repair uses BP's final values (`llr_history="final"`).
The default is each fault's lowest value. Lines are faults and dots are checks.*

- **OSD-0**, ordered statistics (`BpOsdDecoder`, `repair="osd"`), solves all checks at once. It scans faults from most to
  least likely and skips any linearly dependent on those already kept. Here it keeps 30 faults for 30 checks.
- **LSD-0**, localised statistics (`BpLsdDecoder`, `repair="lsd"`), starts a cluster at each unsatisfied check. Each cluster
  adds its likeliest adjacent faults and merges with clusters it touches until it can be solved. Three remain.

The two fail about equally often. At order 0, no other solution is tried ([papers](sphinx/references.rst#repair)).

Keep the default `llr_history` for whole circuits. If you decode one check type of a surface code, try
`llr_history="final"`: at distance 9 and p = 0.001, 158 of 50,400,000 shots failed in place of 187 (BP+LSD on an NVIDIA
GH200).

## Defaults

| Call | Repair | `refinement` (default, maximum) |
| --- | --- | --- |
| `Vibe(circuit)`, sector passing | LSD-0, on each unsolved path | 32, 4,096 (CUDA 1,024) |
| `Vibe` on a matrix or with `method="full"` | LSD-0, when no member solves the shot | 0, 1,024 |
| `Vibe` on a circuit that does not split | LSD-0, when no member solves the shot | 32, 1,024 |
| `BpLsdDecoder`, `BpOsdDecoder` | LSD-0, OSD-0 | 0, 1,024 |
| `LsdDecoder`, `OsdDecoder` | LSD-0, OSD-0 on each shot, without BP | 0, 1,024 |

For BP only, set `repair=None` in `Vibe` or use `BpDecoder`. With `window=` or `method=`, the row of that method applies.
[Circuits with one sector](sector_passing.md#observables-in-one-or-both-sectors) differ.

## Refinement

Refinement and higher orders look for a more likely correction after order 0.

![OSD-0 and LSD-0 find seven faults. Refinement flips a loop or a higher order tries spare faults, and both reach five.](figures/repair_search.svg)

*This shows the same shot. All faults are equally likely, so five are more likely than seven.*

| | `refinement=N` | [Higher order](#higher-orders) |
| --- | --- | --- |
| What it does | Finds up to N loops (fault sets flipping no checks) and flips any that lower weight | Tries spare faults and keeps the lowest-cost solution |
| Where it runs | OSD: once. LSD: clusters of weight at least 40 (30 on sectors) | OSD: once. LSD: every cluster |
| Decoders | All repairs, only LSD-0 in sector passing ([CUDA limits](gpu.md#limits)) | `BpOsdDecoder`, `BpLsdDecoder` on the whole matrix (CPU, no window) |

A cluster's weight is the sum of log((1 - p) / p) over the faults in its solution. When both are set, refinement runs last.
It never makes a correction less likely, up to rounding ([paper](sphinx/references.rst#citing-ldpc)). A higher order can.

For `Vibe(circuit)`, raise `refinement` before adding paths. Try this on superdense codes from distance 9 near p = 3e-3,
surface codes from distance 13 near 5e-3, and with more iterations on BB90 and BB144
([settings](choosing.md#speed-and-accuracy-settings)). On smaller codes, values above 32 do not help and can cause slightly
more failures.

## Higher orders

```python
osd = ldpc.BpOsdDecoder(circuit, osd_method="OSD_CS", osd_order=10)
lsd = ldpc.BpLsdDecoder(circuit, lsd_method="LSD_CS", lsd_order=10)
```

| Method | Search at order N | Maximum N |
| --- | --- | --- |
| `OSD_CS`, `LSD_CS` | Each spare fault individually, and every pair of the N most likely | No limit (time grows as N squared) |
| `OSD_E`, `LSD_E` | Every subset of the N most likely spare faults | 20 |

A spare fault is one outside the order-0 basis. LSD first expands each cluster by at most N faults. Higher orders require
`precision="f32"` or `"f64"`.

### Refinement and higher orders

The table shows failures on the same shots at p = 1e-3 on the whole matrix (ldpc 3.0.0, Neoverse-V2 cores). Order 20 uses
`OSD_CS` or `LSD_CS`.

| Circuit, shots | Class | Defaults | `refinement=32` | `refinement=512` | Order 20 |
| --- | --- | --: | --: | --: | --: |
| Superdense d5, 1,000,000 | `BpOsdDecoder` | 3,138 | 2,316 | 1,972 | 1,852 |
|  | `BpLsdDecoder` | 3,143 | 2,584 | 2,401 | 2,523 |
| Superdense d7, 1,000,000 | `BpOsdDecoder` | 1,189 | 980 | 529 | 592 |
|  | `BpLsdDecoder` | 1,189 | 875 | 606 | 1,030 |
| Surface d5, 5,000,000 | `BpOsdDecoder` | 500 | 427 | 417 | 376 |
|  | `BpLsdDecoder` | 500 | 475 | 485 | 427 |

- **Superdense codes:** use `refinement=512` and keep `BpLsdDecoder` at order 0. At distance 7, order 20 with
  `refinement=512` fails 855 times, versus 606 with `refinement=512` on its own. For `BpOsdDecoder` at distance 5, order 20
  has slightly fewer failures.
- **Surface codes:** use order 20. Adding refinement changes little.
- **Bivariate bicycle codes:** keep order 0. Neither option changes much.

On superdense codes, `Vibe(circuit)` fails less often than any of these ([benchmarks](benchmarks.md)).
