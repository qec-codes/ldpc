# Sector passing

Decode the X checks and Z checks of a circuit separately, passing results between them. The two groups of checks are called
**sectors**. A Y error touches both, so what one sector finds helps the other
([papers](sphinx/references.rst#sector-passing)). The prediction needs only the **logical sector**, whose faults flip the
observables. `Vibe` does this by default. Other classes use `method="sector_passing"`.

```python
import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=6,
                                 after_clifford_depolarization=0.001)
sampler = circuit.compile_detector_sampler(seed=1)
dets, actual = sampler.sample(100_000, separate_observables=True)
decoder = ldpc.Vibe(circuit)                                    # eight paths
one_path = ldpc.BpLsdDecoder(circuit, method="sector_passing")  # one
predicted = decoder.batch_decode(dets)
print((predicted != actual).any(axis=1).sum(), "of", len(dets), "shots failed")
```

With `method="sector_passing"`, `BpOsdDecoder` uses OSD-0 and `BpDecoder` does not repair.

## X and Z sectors

A circuit's detector error model lists the faults and the detectors each one flips. One qubit of the Steane code has three
faults, with total probability 0.03 here.

```
error(0.0101) D2 L0      # X
error(0.0101) D2 D5 L0   # Y
error(0.0101) D5         # Z
```

![The 21-column fault matrix of the Steane code splits into two seven-column sectors, linked by one arrow per qubit.](figures/sector_split.svg)

*Rows are detectors, L0 is the observable, and coloured cells are 1s. Each sector keeps its own detectors and merges faults
flipping the same ones into a column.*

Y faults appear in both sectors. A logical-sector column combines X and Y at initial probability 2 %. That rises to about
50 % if the other sector finds a fault on that qubit, and falls to 1 % if it finds none.

## Passes and options

A **path** is one run of the method. The eight paths of `Vibe` vary the check order and passing rule, and the lowest-weight
result wins.

![Passes 1 and 2 decode each sector, followed by tests, pass 3, optional passes, repair, and lowest-weight selection.](figures/sector_passing.svg)

*This shows one path, with each step's keyword in blue. With five passes, for example `iterations_per_pass=[1, 2, 4, 2, 4]`,
the dashed passes run too.*

1. **Passes 1 and 2** decode each sector separately, starting from the fault probabilities.
2. **Each later pass** keeps its sector's messages and uses what the previous pass found in the other sector. The last pass
   decodes the logical sector.
3. **A test** runs after pass 2 and each later pass. A path stops once it solves the logical sector. At the first test, a
   [hard path](#soft-and-hard-paths) must solve both sectors.
4. **The [repair](#repair)** runs if the last pass leaves the sector unsolved.

The default [options](options.md) apply when one sector contains all observables.
[Other cases](#observables-in-one-or-both-sectors) can differ.

## Soft and hard paths

`prior_policy` sets how a pass uses the other sector:

- **Soft** (`"feedback"`) uses the other sector's beliefs as BP messages.
- **Hard** (`"hard_reweight"`) raises the probability of faults that match the other sector's solution, as in the two-pass
  decoder of [tesseract](sphinx/references.rst#sector-passing). `hard_reweight_weight` sets how strongly the path trusts that
  solution. The default is 0.75, and 1 trusts it completely.

When `Vibe` runs its default three passes, its paths alternate between soft and hard. With any other pass count, all paths
are soft unless you set `prior_policy` to one value or one value per path.

## Repair

[LSD-0](repair.md) with `refinement=32` repairs what BP leaves unsolved. It repairs the sector a pass reads on a hard path,
and the logical sector at the end of a path. Across several paths, if BP solves none, it also repairs the logical sector from
each path's first pass. `repair="osd"` runs OSD-0 without refinement. `repair=None` skips repair.

A result that satisfies all checks ranks ahead of one that satisfies only the logical sector. Otherwise, the
[lowest weight](options.md#choosing-the-correction) wins.

### Joint repair

If path [votes](options.md#choosing-the-correction) do not settle a shot and the paths disagree on the observables, the
decoder repairs both sectors together. For each of up to eight path solutions, it solves the other sector and then the
logical sector again. It combines the two solutions and swaps small sets of faults when that makes the correction more
likely. The most likely correction wins unless it has more than 128 faults, in which case the path result is kept.

Joint repair does not run in these cases:

- when every path is [soft](#soft-and-hard-paths), or with `repair=None`
- in a [window](windows.md) narrower than the circuit, except on the CPU with `proof="syndrome"`
- [on CUDA](gpu.md#differences-from-the-cpu) in any window or with `proof="syndrome"`
- with `precision="i8"` and [two or three fractional bits](quantization.md#saturation-in-8-bit-sector-passing)

## Decoding one sector only

You can also decode only the logical sector as a matrix. Batches are faster, though more shots fail, and an unsolved single
shot runs all 30 BP iterations before repair.

```python
from ldpc.sector import SectorModel

sector = SectorModel.from_circuit(circuit).sector_problem()
decoder = ldpc.BpLsdDecoder(sector.check_matrix, channel_probs=sector.channel_probs,
                            logical_observables=sector.logical_observables)
predicted = decoder.batch_decode(dets[:, sector.detectors])
```

The best `min_sum_normalization` depends on the code ([table](bp.md#check-update)).

## Observables in one or both sectors

If one of two sectors holds every observable, `Vibe` works as described above. Otherwise there are three cases, and without a
window `explain()["note"]` names the one in use:

- **All detectors in one sector:** the CPU returns the first path that solves the shot, while CUDA compares all paths by
  weight. The CPU compares them too if two faults flip the same detectors and different observables. Unsolved shots are
  repaired, and the lowest weight wins.
- **Each observable needs one of the two sectors (CPU, no window, at least five paths):** half of the paths decode each
  sector. If you set `passes`, `prior_policy`, `axes`, `layered`, `proof`, `stop_at_first_valid_path`,
  `member_cutoff="arrival"`, a per-path list, or an `iterations_per_pass` list whose length is not 3, the decoder uses the
  next case.
- **Observables that need both sectors, and all other cases:** by default every path is soft, runs four passes of 1, 2, 4
  and 2 iterations, and must satisfy all checks. All paths run, unless you set `stop_at_first_valid_path=True` or decode in
  [windows](windows.md#options-and-backends).

If any fault has probability `p` above 1/2, every path is soft. Usually fewer shots fail if you use `1 - p` and flip its
detectors in every syndrome and its observables in every prediction.

## Assigning detectors to sectors

`Vibe` finds the sectors from the circuit's gates and detector coordinates. `explain()["partition"]` shows how. If it
finds none, it decodes the whole matrix. Circuits that measure their checks in X, Y and Z in turn are split by round. If the
coordinates of a detector error model give only colours and no split by round works, the model is refused: pass its circuit,
a `partition` or `method="full"`.

To split by hand, assign each detector 0 or 1 in a list or a function of its index and coordinates:

```python
def sector_of(detector, coordinates):
    x, y, t = coordinates
    return int((x + y) % 4 == 0)

decoder = ldpc.Vibe(circuit, partition=sector_of)
```

Set `method="sector_passing"` to try more ways to split and raise an error if none works. Detector error models without
coordinates can be split with [`split_detectors`](sphinx/api/sectors.rst).
