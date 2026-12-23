#!/usr/bin/env python3
"""Charts of one benchmark report directory (results.csv + manifest.json).

    python3 scripts/plot_bench.py                 # every docs/benchmarks/{ci,hosts}/*
    python3 scripts/plot_bench.py bench/out/isa   # or the directories given

Writes speedup.png (the dispatch target, operation by operation),
throughput.png (GFLOPS next to upstream PFFFT) and targets.png (several SIMD
targets). Drawing needs matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BENCHMARKS = REPO / "docs" / "benchmarks"
TIMES = ("hwy_med_ns", "pffft_med_ns")
COLUMNS = ("dtype", "kind", "op", "n", "target", "speedup", *TIMES)

FLOAT_PANELS = [
    ("Real, ordered", ("f32", "real", "ordered_fwd")),
    ("Real, unordered", ("f32", "real", "unordered_fwd")),
    ("Complex, ordered", ("f32", "complex", "ordered_fwd")),
    ("Complex, unordered", ("f32", "complex", "unordered_fwd")),
    ("Convolution", ("f32", "real", "zconvolve_acc")),
]
DOUBLE_PANELS = [
    ("Real, ordered", ("f64", "real", "ordered_fwd")),
    ("Complex, ordered", ("f64", "complex", "ordered_fwd")),
    ("Complex, unordered", ("f64", "complex", "unordered_fwd")),
]
OPERATIONS = [op for _, op in FLOAT_PANELS + DOUBLE_PANELS]
# Drawn next to the dispatch target where the CPU ran them.
COMPARED_TARGETS = ("AVX2", "NEON", "SSE2")

# Categorical colors in fixed order, each with its own marker.
SERIES_STYLE = [("#257de0", "o"), ("#f47230", "^"), ("#00b894", "s")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


@dataclass
class Run:
    cpu: str
    dispatch: str
    rows: list[dict]


def load_run(where: Path) -> Run:
    with (where / "results.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{where / 'results.csv'}: missing column(s) {', '.join(missing)}")
        rows = list(reader)
    meta = json.loads((where / "manifest.json").read_text(encoding="utf-8"))
    return Run(meta["cpu_model"], meta["dispatch_target"], rows)


def report_dirs(base: Path = BENCHMARKS) -> list[Path]:
    return [p.parent for group in ("ci", "hosts")
            for p in sorted((base / group).glob("*/results.csv"))]


def shown_targets(rows: list[dict], dispatch: str) -> list[str]:
    ran = {r["target"] for r in rows}
    return [dispatch] + [t for t in COMPARED_TARGETS if t in ran and t != dispatch]


def _is_positive(text: str) -> bool:
    try:
        return 0.0 < float(text) < math.inf
    except (TypeError, ValueError):
        return False


def validate(run: Run) -> None:
    """Refuses data that would draw a wrong or mislabelled chart."""
    for r in run.rows:
        for column in ("speedup", *TIMES):
            if not _is_positive(r[column]):
                raise ValueError(f"{run.cpu}: {column} {r[column]!r} is not a positive number")
    sizes = sorted({r["n"] for r in run.rows}, key=int)
    have = {(r["target"], r["dtype"], r["kind"], r["op"], r["n"]) for r in run.rows}
    for target in shown_targets(run.rows, run.dispatch):
        if not any(key[0] == target for key in have):
            raise ValueError(f"{run.cpu}: no results for its dispatch target {target}")
        for dtype, kind, op in OPERATIONS:
            for n in sizes:
                if (target, dtype, kind, op, n) not in have:
                    raise ValueError(f"{run.cpu}: {target} lacks {dtype} {kind} {op} N = {n}")


def _of(rows: list[dict], target: str, op: tuple[str, str, str]) -> list[dict]:
    found = [r for r in rows
             if r["target"] == target and (r["dtype"], r["kind"], r["op"]) == op]
    return sorted(found, key=lambda r: int(r["n"]))


def series(rows: list[dict], target: str, op: tuple[str, str, str]) -> dict[int, float]:
    return {int(r["n"]): float(r["speedup"]) for r in _of(rows, target, op)}


def gflops(rows: list[dict], target: str, op: tuple[str, str, str],
           column: str) -> dict[int, float]:
    """Nominal GFLOPS from a time column: 5·N·log2(N) flops, half that for real."""
    per_point = 5.0 if op[1] == "complex" else 2.5
    out = {}
    for r in _of(rows, target, op):
        n = int(r["n"])
        out[n] = per_point * n * math.log2(n) / float(r[column])
    return out


def geomean_series(rows: list[dict], target: str) -> dict[int, float]:
    """Per size, the geometric mean over every operation measured on `target`."""
    by_size: dict[int, dict[tuple, float]] = {}
    for r in rows:
        if r["target"] == target:
            key = (r["dtype"], r["kind"], r["op"])
            by_size.setdefault(int(r["n"]), {})[key] = float(r["speedup"])
    every_op = set().union(*by_size.values())
    out = {}
    for n, values in sorted(by_size.items()):
        if set(values) != every_op:
            raise ValueError(f"{target}: N = {n} lacks some operations")
        out[n] = math.exp(sum(map(math.log, values.values())) / len(values))
    return out


def _size_label(n: int) -> str:
    if n >= 1 << 20 and n % (1 << 20) == 0:
        return f"{n >> 20}M"
    return f"{n >> 10}k" if n >= 1024 and n % 1024 == 0 else str(n)


def _axes_style(ax, sizes: list[int]) -> None:
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([_size_label(n) for n in sizes])
    ax.set_xlim(-0.3, len(sizes) - 0.7)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0, labelbottom=True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _ratio_axis(ax, values: list[float]) -> None:
    """Log scale around the line of equal speed."""
    from matplotlib.ticker import NullLocator

    low, high = min(min(values) * 0.93, 0.9), max(max(values) * 1.08, 1.1)
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ticks = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.0]
    if high / low < 1.6:
        ticks = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    shown = [t for t in ticks if low <= t <= high]
    ax.set_yticks(shown)
    ax.set_yticklabels([f"{t:g}×" for t in shown])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(1.0, color=INK, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)


def _draw(ax, sizes: list[int], values: dict[int, float], slot: int):
    color, marker = SERIES_STYLE[slot]
    xs = [sizes.index(n) for n in values]
    return ax.plot(xs, list(values.values()), color=color, marker=marker, markersize=5,
                   linewidth=2, markeredgecolor="white", markeredgewidth=0.7, zorder=3)[0]


def _finish(fig, height: float, title: str, subtitle: str, legend: dict, path: Path,
            **margins) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image  # installed with matplotlib

    fig.text(0.05, 1 - 0.3 / height, title, fontsize=14, color=INK, weight="bold")
    fig.text(0.05, 1 - 0.58 / height, subtitle, fontsize=9.5, color=MUTED)
    fig.legend(legend.values(), legend.keys(), loc="upper left", ncol=len(legend),
               frameon=False, fontsize=9.5, labelcolor=INK,
               bbox_to_anchor=(0.04, 1 - 0.68 / height))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.45 / height,
                        top=1 - 1.45 / height, **margins)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    # A palette PNG is a fraction of the size, and these files live in the repository.
    with Image.open(path) as image:
        flat = image.convert("RGB").quantize(colors=48, dither=Image.Dither.NONE)
    flat.save(path)


def _sizes(run: Run) -> list[int]:
    return sorted({int(r["n"]) for r in run.rows})


def _speedup(run: Run, path: Path) -> None:
    """Rows: real, complex, convolution. Columns: float, double."""
    import matplotlib.pyplot as plt

    names = ["ordered", "unordered", "convolution"]
    grid = [("Real", "real", names[:2]), ("Complex", "complex", names[:2]),
            ("Convolution", "real", names[2:])]
    ops = {"ordered": "ordered_fwd", "unordered": "unordered_fwd", "convolution": "zconvolve_acc"}
    sizes = _sizes(run)
    values = [float(r["speedup"]) for r in run.rows if r["target"] == run.dispatch]
    fig, axes = plt.subplots(3, 2, figsize=(8, 8), sharex=True, sharey=True, squeeze=False)
    legend = {}
    for row, (title, kind, members) in enumerate(grid):
        for col, (dtype, label) in enumerate((("f32", "float"), ("f64", "double"))):
            ax = axes[row][col]
            lines = {name: series(run.rows, run.dispatch, (dtype, kind, ops[name]))
                     for name in members}
            lines = {name: line for name, line in lines.items() if line}
            if not lines:
                ax.set_visible(False)
                continue
            _axes_style(ax, sizes)
            _ratio_axis(ax, values)
            ax.set_title(f"{title} · {label}", fontsize=10, color=INK, loc="left", pad=6)
            for name, line in lines.items():
                legend[name] = _draw(ax, sizes, line, names.index(name))
    _finish(fig, 8, "Speed relative to upstream PFFFT",
            f"{run.cpu} · {run.dispatch}. Above 1× HwyMyPFFFT is faster. x axis: size N.",
            legend, path, hspace=0.32, wspace=0.08)


def _throughput(run: Run, path: Path) -> None:
    """GFLOPS of the ordered forward transform, ours next to upstream."""
    import matplotlib.pyplot as plt

    sizes = _sizes(run)
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.2), sharex=True, sharey="row", squeeze=False)
    legend = {}
    for row, (dtype, label) in enumerate((("f32", "float"), ("f64", "double"))):
        for col, kind in enumerate(("real", "complex")):
            ax = axes[row][col]
            _axes_style(ax, sizes)
            ax.set_title(f"{kind.capitalize()} · {label}", fontsize=10, color=INK, loc="left",
                         pad=6)
            for slot, (name, column) in enumerate(zip(("HwyMyPFFFT", "PFFFT"), TIMES)):
                line = gflops(run.rows, run.dispatch, (dtype, kind, "ordered_fwd"), column)
                legend[name] = _draw(ax, sizes, line, slot)
        for ax in axes[row]:
            ax.set_ylim(bottom=0)
    _finish(fig, 6.2, "Throughput, ordered forward transform (GFLOPS)",
            f"{run.cpu} · {run.dispatch}. Higher is faster. x axis: size N.",
            legend, path, hspace=0.3, wspace=0.08)


def _targets(run: Run, path: Path) -> None:
    """One line per SIMD target: geometric mean over every operation."""
    import matplotlib.pyplot as plt

    sizes = _sizes(run)
    lines = {t: geomean_series(run.rows, t) for t in shown_targets(run.rows, run.dispatch)}
    values = [v for line in lines.values() for v in line.values()]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _axes_style(ax, sizes)
    _ratio_axis(ax, values)
    legend = {}
    for target, line in lines.items():
        # Blue: what dispatch picks; aqua: SSE2; orange: the other one.
        first = target == run.dispatch
        slot = 0 if first else 2 if target == "SSE2" else 1
        legend[f"{target} (dispatch)" if first else target] = _draw(ax, sizes, line, slot)
    _finish(fig, 4.2, "Each SIMD target against upstream PFFFT",
            f"{run.cpu}. Geometric mean of all operations: above 1× HwyMyPFFFT is faster.",
            legend, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="*", type=Path, help="report directories")
    args = ap.parse_args(argv)
    dirs = args.dirs or report_dirs()
    try:
        if not dirs:
            raise ValueError("no report directory with a results.csv")
        runs = [load_run(where) for where in dirs]
        for run in runs:
            validate(run)
    except (OSError, KeyError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    try:
        import matplotlib
    except ImportError:
        print("ERROR: drawing needs matplotlib (pip install matplotlib)", file=sys.stderr)
        return 1
    matplotlib.use("Agg")
    for where, run in zip(dirs, runs):
        _speedup(run, where / "speedup.png")
        _throughput(run, where / "throughput.png")
        _targets(run, where / "targets.png")
        print(f"wrote {where}/{{speedup,throughput,targets}}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
