#!/usr/bin/env python3
"""The figure and the tables of docs/benchmarks.md from the rows of benchmarks/run.py.

    python benchmarks/plot.py benchmarks/data/results.csv docs/figures/benchmarks.svg docs/benchmarks.md

Without a page, only the figure is drawn. The tables stand in the page between its two comments.
"""
import csv
import math
from pathlib import Path
import re
import sys

OSD = "ldpc.BpOsdDecoder(circuit, method='sector_passing')"
LSD, VIBE, CUDA = "ldpc.BpLsdDecoder(circuit, method='sector_passing')", "ldpc.Vibe(circuit)", "ldpc.Vibe(circuit, backend='cuda')"
PANELS = (("One shot, µs per round", "shot_us_round", "lower is better",
           (("a dash", "Vibe, 1 thread", VIBE, "1"), ("a", "Vibe, 8 threads", VIBE, "8"),
            ("b dash", "BP+LSD with sector passing, 1 thread", LSD, "1"))),
          ("Batch, rounds per second", "batch_rounds_s", "higher is better",
           (("a", "Vibe, 8 cores", VIBE, "1"), ("c", "Vibe on the GPU", CUDA, "1"),
            ("b", "BP+LSD with sector passing, 8 cores", LSD, "1"))))
STYLE = """text{font-family:system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;font-size:15px}.page{fill:#fff}.ink{fill:#191919}
.ink2{fill:#595959}.big{font-size:18px;font-weight:600}path{fill:none;stroke-width:2;stroke-linejoin:round}.dash{stroke-dasharray:6 4}
circle{stroke:#fff;stroke-width:2}path.a{stroke:#257de0}circle.a{fill:#257de0}path.b{stroke:#f47230}circle.b{fill:#f47230}path.c{stroke:#00b894}
circle.c{fill:#00b894}.grid{stroke:#e3e2dc;stroke-width:1!important}
@media (prefers-color-scheme: dark){.page{fill:#0d1117}.ink{fill:#efefef}.ink2{fill:#a8a8a8}.grid{stroke:#2a2f36}circle{stroke:#0d1117}path.a{stroke:#338ced}
circle.a{fill:#338ced}path.b{stroke:#e76624}circle.b{fill:#e76624}path.c{stroke:#00a888}circle.c{fill:#00a888}}"""


def svg(rows: list[dict]) -> str:
    """The superdense and surface rows of a table as an SVG: one shot above, a batch below, each against the distance."""
    said = "Time of one shot and speed of a batch of Vibe and BP+LSD against the code distance"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 810 640" width="810" height="640" role="img" aria-label="{said}">',
           f'<style>{STYLE}</style><rect width="810" height="640" class="page"/>']
    text = lambda x, y, kind, words, anchor="start": out.append(  # noqa: E731
        f'<text x="{x:.0f}" y="{y:.0f}" class="{kind}" text-anchor="{anchor}">{words}</text>')
    for top, (title, column, better, lines) in zip((56, 376), PANELS):
        points = {(family, line): sorted((int(row["rounds"]), float(row[column])) for row in rows if row[column] and row["circuit"].startswith(start)
                                         and (row["decoder"], row["threads"]) == line[2:])
                  for family, start in (("Superdense colour code", "superdense"), ("Surface code", "stim.")) for line in lines}
        values, distances = ([point[k] for held in points.values() for point in held] for k in (1, 0))
        low, high, first, last = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values))), min(distances), max(distances)
        text(10, top - 30, "ink big", title)
        text(800, top - 30, "ink2", better, "end")
        for left, family in zip((60, 470), dict.fromkeys(family for family, _ in points)):
            across = lambda d: left + 20 + 290 * (d - first) / max(1, last - first)  # noqa: B023, E731
            up = lambda v: top + 200 - 180 * (math.log10(v) - low) / (high - low)  # noqa: B023, E731
            text(left, top - 4, "ink", family)
            for power in range(low, high + 1):
                out.append(f'<path d="M{left} {up(10.0**power):.1f}h330" class="grid"/>')
                text(left - 8, up(10.0**power) + 5, "ink2", f"{10.0**(power - 6):g}M" if column == "batch_rounds_s" else f"{10.0**power:g}", "end")
            for d in sorted(set(distances)):
                text(across(d), top + 220, "ink2", f"d = {d}" if d == first else d, "middle")
            for line in lines:
                spots = [(across(d), up(v)) for d, v in points[family, line]]
                out.append(f'<path d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in spots)}" class="{line[0]}"/>' if spots else "")
                out.extend(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" class="{line[0][0]}"/>' for x, y in spots)
        for k, (kind, label, *_) in enumerate(lines):
            out.append(f'<path d="M{60 + 210 * k} {top + 245}h40" class="{kind}"/><circle cx="{80 + 210 * k}" cy="{top + 245}" r="5" class="{kind[0]}"/>')
            text(108 + 210 * k, top + 250, "ink", label)
    return "\n".join([*filter(None, out), "</svg>", ""])


TABLES = (("One shot, µs per round", "shot_us_round", (("BP+OSD", OSD, "1"), ("BP+LSD", LSD, "1"), ("`Vibe`, 1 thread", VIBE, "1"),
                                                     ("`Vibe`, 8 threads", VIBE, "8"))),
          ("Batch, rounds/s", "batch_rounds_s", (("BP+OSD, 8 cores", OSD, "1"), ("BP+LSD, 8 cores", LSD, "1"), ("`Vibe`, 8 cores", VIBE, "1"),
                                                 ("`Vibe`, GPU", CUDA, "1"))),
          ("Failures / shots", "failures", (("BP+OSD", OSD, "1"), ("BP+LSD", LSD, "1"), ("`Vibe`", VIBE, "1"))))
CIRCUITS = {"superdense": "Superdense colour code, d = {}", "stim.": "Rotated surface code, d = {}", "bb72": "BB code [[72,12,6]]",
            "bb90": "BB code [[90,8,10]]", "bb144": "BB code [[144,12,12]]"}


def tables(rows: list[dict]) -> str:
    """The time of one shot, the speed of a batch and the failures, a table each: circuits down, decoders across."""
    def shown(row: dict, column: str) -> str:
        if column == "failures":
            return f"{int(row['failures']):,} / {int(row['shots']):,}"
        value = float(row[column])
        size, end = (1e6, "M") if value >= 1e6 else (1e3, "k") if value >= 1e3 else (1, "")
        return f"{value / size:.{max(0, 2 - math.floor(math.log10(value / size)))}f}{end}"

    held, out = {(row["circuit"], row["decoder"], row["threads"]): row for row in rows}, []
    for title, column, heads in TABLES:
        out += [f"| {' | '.join((title, *(head for head, *_ in heads)))} |", f"| --- |{' --: |' * len(heads)}"]
        for start, name in CIRCUITS.items():
            for d, circuit in sorted({(int(row["rounds"]), row["circuit"]) for row in rows if row["circuit"].startswith(start)}):
                out.append(f"| {name.format(d)} | {' | '.join(shown(held[(circuit, *key)], column) for _, *key in heads)} |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    table, figure, *pages = map(Path, sys.argv[1:])
    with open(table, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for card in (False, True):
        if len(names := {row["hardware"] for row in rows if ("cuda" in row["decoder"]) == card}) > 1:
            sys.exit(f"{table} has rows of {' and '.join(sorted(names))}; the figure and the tables take one processor and one card")
    if cores := {row["batch_threads"] for row in rows if row["batch_rounds_s"] and "cuda" not in row["decoder"]} - {"8"}:
        sys.exit(f"{table} has batches on {' and '.join(sorted(cores))} cores; the figure and the tables take those on 8")
    figure.write_text(svg(rows), encoding="utf-8")
    for page in pages:
        page.write_text(re.sub(r"(?s)(<!-- results.csv -->\n).*(<!-- end -->)", lambda ends: f"{ends[1]}\n{tables(rows)}\n{ends[2]}",
                               page.read_text(encoding="utf-8")), encoding="utf-8")
