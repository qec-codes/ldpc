# Layers and colourings

This page shows how to read, choose and save the order in which a serial schedule updates the checks or the faults.

```python
import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=5,
                                 after_clifford_depolarization=0.001)
vibe = ldpc.Vibe(circuit)
order = ldpc.schedules.AxisScheduleSpec.from_sector(vibe, 0)     # sector 0, first path
print([len(layer) for layer in order.layers])                    # 4 layers of 18 checks
```

## Horizontal and vertical layers

A layer is a group of updates that can run in parallel without changing the result:

- **Horizontal:** a layer holds checks that share no fault.
- **Vertical:** a layer holds faults that share no check.

![A chain of five faults and four checks: two layers of checks that share no fault, and two layers of faults that share no check](figures/layers.svg)

*One iteration on a small code. Circles are the five faults and squares are the four checks. Each shaded box shows one update
and what it reads and writes. Boxes in the same step do not overlap.*

Finding layers is graph colouring. Two checks that share a fault get different colours, and each colour is a layer. Fewer,
larger layers run faster because a CPU updates several checks of a layer in one step and a GPU updates all of them. The layer
order changes the result a little.

Use `colouring` for check or fault layers on any matrix:

```python
H = ldpc.sector.SectorModel.from_circuit(circuit).sector_matrix(0, rewritten=True)
checks = ldpc.utils.colouring(H)                     # 4 layers of the 72 checks
faults = ldpc.utils.colouring(H, axis="vertical")    # 12 layers of the 301 faults
print(len(checks), len(faults))
```

## Defaults

| Decoder | CPU | CUDA |
| --- | --- | --- |
| `Vibe(circuit)`, and any class with `method="sector_passing"` | Layers of checks | Layers of checks |
| `BpDecoder`, `BpLsdDecoder`, `BpOsdDecoder` on a matrix | No layers (checks run in row order) | Layers of checks |
| `Vibe(H, channel_probs=p)` or `method="full"` | No layers (second member uses a random check order) | Layers of checks |
| `schedule="Flooding"` or `"SingleScanFlooding"` | No layers (all updates run at once) | No layers |

All paths of sector passing use the same layers. Every second path reverses the previous path's layer order, and `seed` sets
the orders from the third path onwards. A surface code has four layers per sector and few layer orders, so some paths use the
same order in one sector.

`Vibe(circuit)` uses these layers on the CPU and on CUDA, and the fault layers with `axes="vertical"`. Each cell lists the
two sectors. All circuits use uniform noise, and the BB codes include both check types:

| Circuit | Checks | Layers of checks | Faults | Layers of faults |
| --- | --: | --: | --: | --: |
| Superdense d5 | 54, 36 | 6, 6 | 414, 294 | 32, 33 |
| Superdense d9 | 300, 240 | 6, 6 | 2,788, 2,404 | 37, 38 |
| Surface d5 | 72, 48 | 4, 4 | 301, 201 | 12, 12 |
| Surface d9 | 400, 320 | 4, 4 | 1,945, 1,589 | 12, 12 |
| BB72 | 180, 252 | 12, 16 | 1,800, 2,232 | 38, 37 |
| BB144 | 936, 792 | 15, 16 | 8,784, 7,992 | 39, 38 |

## Options and helpers

| Name | Where | What it does |
| --- | --- | --- |
| `layered=True`, `False` | `Vibe` and the BP classes | Turns the layers on or off |
| `schedule="SerialVerticalBitwise"` | The BP classes | Visits faults instead of checks |
| `axes="vertical"`, or a list with one entry per path | `Vibe` | Visits faults instead of checks |
| `layers=[[0, 2], [1, 3]]` | The BP classes on a matrix | Sets custom layers in this order |
| `ldpc.utils.colouring(H)` | Helper | Returns layers for `H` |
| `AxisScheduleSpec(H, layers=..., layer_order=...)` | Helper | Validates layers. Set `strict_independence=True` to reject conflicts |
| `AxisScheduleSpec.coloured(H)` | Helper | Builds a schedule from `colouring(H)` |
| `AxisScheduleSpec.generated(H, count=8, seed=0)` | Helper | Builds path orders. Set `layered=True` to permute whole layers |
| `AxisScheduleSpec.from_sector(decoder, 0)` | Helper | Reads sector 0's order. Set `path=1` for the second path |

On a matrix on the CPU, `layered=True` and `layers=` in the BP classes require `precision="f32"` or `"f64"`.

`colouring` uses DSATUR. Each step picks the node with the most neighbour colours and assigns the first free colour. Pass
`strategy="WeightAscending"` to visit nodes with fewer entries first, which usually needs more layers. Pass `balance="nodes"`
or `"degree"` to balance DSATUR layers. `Vibe(circuit)` also looks for check layers that fill vector registers better, and
keeps the DSATUR layers if it finds none.

## Your own layers

```python
own = [range(k, 72, 24) for k in range(24)]          # each check in every second round
decoder = ldpc.BpLsdDecoder(H, channel_probs=0.001, layers=own)
```

List each check in exactly one group. Checks in a group that share a fault run one after another in the given order.

## Other orders

Keep the default order of `Vibe(circuit)`. With `layered=False` a shot takes longer. With `axes="vertical"` it takes about 3
to 7 times as long in batches and about 12 to 43 times as long for a single shot (superdense d5 and d9, surface d9 and BB144
at p = 0.001, one thread of an AMD Ryzen 9 9950X), and bivariate bicycle codes fail more often. On a GPU, [large superdense
codes on a matrix](gpu.md#layers-on-a-matrix) are the one case where `layered=False` helps.

## Saving an order

An order is tied to one matrix, and `from_json` rejects any other:

```python
AxisScheduleSpec = ldpc.schedules.AxisScheduleSpec
order = AxisScheduleSpec.coloured(H)
same = AxisScheduleSpec.from_json(H, order.to_json())
layers = [same.layers[i] for i in same.layer_order]
decoder = ldpc.BpLsdDecoder(H, channel_probs=0.001, layers=layers)
```

`order.describe()` returns the layers as text, and `order.inspect()` returns them as arrays.
