#!/usr/bin/env python3
"""Charts of the per-target benchmark: upstream PFFFT time / HwyMyPFFFT time.

    python3 scripts/plot_bench.py [--data-dir docs/bench/data] [--out-dir docs/bench]

<data-dir>/runs.csv lists the inputs (columns file, arch, cpu); each file is a
results.csv written by scripts/bench_isa.py. Writes float.png and double.png
(each CPU on its dispatch target) and targets.png (each CPU, several targets).
Drawing needs matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COLUMNS = ("dtype", "kind", "op", "n", "target", "speedup")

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
# Drawn next to the dispatch target where a CPU ran them.
COMPARED_TARGETS = ("AVX2", "NEON", "SSE2")

# Categorical colors in fixed order, each with its own marker.
SERIES_STYLE = [("#257de0", "o"), ("#f47230", "^"), ("#00b894", "s"),
                ("#f2a600", "D"), ("#ee7fac", "v")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


@dataclass
class Run:
    arch: str
    cpu: str
    rows: list[dict]


def _read(path: Path, required: tuple[str, ...]) -> list[dict]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name}: missing column(s) {', '.join(missing)}")
        return list(reader)


def load_runs(data_dir: Path) -> list[Run]:
    return [Run(r["arch"], r["cpu"], _read(data_dir / r["file"], COLUMNS))
            for r in _read(data_dir / "runs.csv", ("file", "arch", "cpu"))]


def default_target(rows: list[dict]) -> str:
    """The target dynamic dispatch picks: the benchmark runs targets best first."""
    return rows[0]["target"]


def shown_targets(rows: list[dict]) -> list[str]:
    first = default_target(rows)
    ran = {r["target"] for r in rows}
    return [first] + [t for t in COMPARED_TARGETS if t in ran and t != first]


def series(rows: list[dict], target: str, op: tuple[str, str, str]) -> dict[int, float]:
    found = {int(r["n"]): float(r["speedup"]) for r in rows
             if r["target"] == target and (r["dtype"], r["kind"], r["op"]) == op}
    return dict(sorted(found.items()))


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
    if n >= 1 << 20:
        return f"{n >> 20}M"
    return f"{n >> 10}k" if n >= 1024 else str(n)


def _axes_style(ax, sizes: list[int], limits: tuple[float, float], ticks: list[float]) -> None:
    from matplotlib.ticker import NullLocator

    ax.set_yscale("log")
    ax.set_ylim(*limits)
    shown = [t for t in ticks if limits[0] <= t <= limits[1]]
    ax.set_yticks(shown)
    ax.set_yticklabels([f"{t:.1f}" for t in shown])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([_size_label(n) for n in sizes])
    ax.set_xlim(-0.3, len(sizes) - 0.7)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.axhline(1.0, color=INK, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _draw(ax, sizes: list[int], values: dict[int, float], style: tuple[str, str]):
    color, marker = style
    xs = [sizes.index(n) for n in values]
    return ax.plot(xs, list(values.values()), color=color, marker=marker, markersize=5,
                   linewidth=2, markeredgecolor="white", markeredgewidth=0.7, zorder=3)[0]


def _limits(values: list[float]) -> tuple[float, float]:
    return min(min(values) * 0.93, 0.95), max(max(values) * 1.08, 1.05)


def _finish(fig, height: float, title: str, subtitle: str, path: Path, **margins) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image  # installed with matplotlib

    fig.text(0.05, 1 - 0.3 / height, title, fontsize=14, color=INK, weight="bold")
    fig.text(0.05, 1 - 0.6 / height, subtitle, fontsize=9.5, color=MUTED)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.4 / height, **margins)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    # A palette PNG is a fraction of the size, and these files live in the repository.
    with Image.open(path) as image:
        flat = image.convert("RGB").quantize(colors=48, dither=Image.Dither.NONE)
    flat.save(path)


def _by_cpu(runs: list[Run], panels, title: str, path: Path) -> None:
    """One row per operation, one column per architecture, one line per CPU."""
    import matplotlib.pyplot as plt

    archs = list(dict.fromkeys(r.arch for r in runs))
    lines = [[series(r.rows, default_target(r.rows), op) for r in runs] for _, op in panels]
    sizes = sorted({n for row in lines for values in row for n in values})
    limits = _limits([v for row in lines for values in row for v in values.values()])
    height = 2.1 * len(panels) + 2.3
    fig, axes = plt.subplots(len(panels), len(archs), figsize=(8, height), sharex=True,
                             sharey=True, squeeze=False)
    for col, arch in enumerate(archs):
        handles, labels = [], []
        for row, (name, _) in enumerate(panels):
            ax = axes[row][col]
            _axes_style(ax, sizes, limits, [0.4, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0])
            ax.set_title(f"{name} · {arch}", fontsize=10, color=INK, loc="left", pad=6)
            for index, run in enumerate(runs):
                if run.arch != arch:
                    continue
                line = _draw(ax, sizes, lines[row][index], SERIES_STYLE[index])
                if row == 0:
                    handles.append(line)
                    labels.append(f"{run.cpu} · {default_target(run.rows)}")
        fig.legend(handles, labels, loc="upper left", frameon=False, fontsize=9, labelcolor=INK,
                   bbox_to_anchor=(0.04 + 0.48 * col, 1 - 0.8 / height))
    _finish(fig, height, title,
            "Upstream PFFFT time / HwyMyPFFFT time: above 1.00 HwyMyPFFFT is faster. "
            "x axis: size N.", path, top=1 - 1.9 / height, hspace=0.3, wspace=0.08)


def _by_target(runs: list[Run], path: Path) -> None:
    """One panel per CPU (a column per architecture), one line per target."""
    import matplotlib.pyplot as plt

    archs = list(dict.fromkeys(r.arch for r in runs))
    columns = [[r for r in runs if r.arch == arch] for arch in archs]
    lines = {(r.cpu, t): geomean_series(r.rows, t) for r in runs for t in shown_targets(r.rows)}
    sizes = sorted({n for values in lines.values() for n in values})
    limits = _limits([v for values in lines.values() for v in values.values()])
    rows = max(map(len, columns))
    height = 2.6 * rows + 1.1
    fig, axes = plt.subplots(rows, len(archs), figsize=(8, height), sharex=True, sharey=True,
                             squeeze=False)
    for col, column in enumerate(columns):
        for row in range(rows):
            ax = axes[row][col]
            if row >= len(column):
                ax.set_visible(False)
                continue
            run = column[row]
            _axes_style(ax, sizes, limits, [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
            ax.tick_params(labelbottom=row == len(column) - 1)
            ax.set_title(f"{run.cpu} · {run.arch}", fontsize=10.5, color=INK, loc="left", pad=20)
            handles, labels = [], []
            for target in shown_targets(run.rows):
                # Blue: what dispatch picks; aqua: SSE2; orange: the other one.
                first = target == default_target(run.rows)
                slot = 0 if first else 2 if target == "SSE2" else 1
                handles.append(_draw(ax, sizes, lines[run.cpu, target], SERIES_STYLE[slot]))
                labels.append(f"{target} (dispatch)" if first else target)
            ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(-0.03, 0.98), ncol=3,
                      frameon=False, fontsize=8.5, labelcolor=INK, handlelength=1.5,
                      columnspacing=0.8, handletextpad=0.4)
    _finish(fig, height, "Each SIMD target against upstream PFFFT",
            "Geometric mean of the eight operations: above 1.00 HwyMyPFFFT is faster.",
            path, top=1 - 1.3 / height, hspace=0.36, wspace=0.08)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=REPO / "docs" / "bench" / "data", type=Path)
    ap.add_argument("--out-dir", default=REPO / "docs" / "bench", type=Path)
    args = ap.parse_args(argv)
    try:
        import matplotlib
    except ImportError:
        print("ERROR: drawing needs matplotlib (pip install matplotlib)", file=sys.stderr)
        return 1
    matplotlib.use("Agg")

    runs = load_runs(args.data_dir)
    if len(runs) > len(SERIES_STYLE):
        print(f"ERROR: at most {len(SERIES_STYLE)} runs fit in one chart", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _by_cpu(runs, FLOAT_PANELS, "float: speed relative to upstream PFFFT",
            args.out_dir / "float.png")
    _by_cpu(runs, DOUBLE_PANELS, "double: speed relative to upstream PFFFT",
            args.out_dir / "double.png")
    _by_target(runs, args.out_dir / "targets.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
