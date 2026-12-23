#!/usr/bin/env python3
"""Rewrite the benchmark tables of README.md and docs/benchmarks/README.md from
the data in docs/benchmarks/{ci,hosts}/<name>/ (results.csv + manifest.json).

    python3 scripts/sync_bench_docs.py          # update the documents
    python3 scripts/sync_bench_docs.py --check  # exit 1 if they are out of date

Only the text between the BENCH_SYNC markers is touched.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = "<!-- BENCH_SYNC:START -->"
END = "<!-- BENCH_SYNC:END -->"
GROUPS = ("ci", "hosts")
CHARTS = (("throughput.png", "Throughput"), ("speedup.png", "Speed relative to PFFFT"),
          ("targets.png", "Every SIMD target"))

CATEGORIES = (
    ("float real", (("f32", "real", "ordered_fwd"), ("f32", "real", "unordered_fwd"))),
    ("float complex", (("f32", "complex", "ordered_fwd"), ("f32", "complex", "unordered_fwd"))),
    ("float convolution", (("f32", "real", "zconvolve_acc"),)),
    ("double real", (("f64", "real", "ordered_fwd"),)),
    ("double complex", (("f64", "complex", "ordered_fwd"), ("f64", "complex", "unordered_fwd"))),
)


def _plain(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


@dataclass(frozen=True)
class Report:
    group: str
    name: str
    path: Path
    rows: list
    manifest: dict

    @property
    def title(self) -> str:
        model = self.manifest["cpu_model"]
        if self.group == "ci":
            return f"CI {self.name} · {model}"
        if _plain(self.name) == _plain(model):
            return model
        return f"{self.name.replace('-', ' ').capitalize()} · {model}"

    @property
    def target(self) -> str:
        return self.manifest["dispatch_target"]


def load_reports(root: Path) -> list[Report]:
    reports = []
    for group in GROUPS:
        for path in sorted((root / "docs" / "benchmarks" / group).glob("*/results.csv")):
            meta = path.parent / "manifest.json"
            if not meta.is_file():
                raise ValueError(f"{meta.relative_to(root)} is missing")
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            _check_rows(rows, path.relative_to(root))
            reports.append(Report(group, path.parent.name, path.parent, rows,
                                  json.loads(meta.read_text(encoding="utf-8"))))
    return reports


def _check_rows(rows: list, where: Path) -> None:
    """A table must not average a ratio that is not a number, or one cell twice."""
    seen = set()
    for r in rows:
        try:
            usable = 0.0 < float(r["speedup"]) < math.inf
        except ValueError:
            usable = False
        if not usable:
            raise ValueError(f"{where}: speedup {r['speedup']!r} is not a positive number")
        cell = (r["target"], r["dtype"], r["kind"], r["op"], r["n"])
        if cell in seen:
            raise ValueError(f"{where}: {' '.join(cell)} appears twice")
        seen.add(cell)


def category_stats(rows: list, target: str) -> dict:
    """Per category: (geometric mean, lowest, highest) speed-up over all sizes."""
    stats = {}
    for name, members in CATEGORIES:
        values = [float(r["speedup"]) for r in rows
                  if r["target"] == target and (r["dtype"], r["kind"], r["op"]) in members]
        if not values:
            raise ValueError(f"no {name} results for target {target}")
        geomean = math.exp(sum(map(math.log, values)) / len(values))
        stats[name] = (geomean, min(values), max(values))
    return stats


def _ratio(value: float) -> str:
    return f"**{value:.2f}**" if round(value, 2) > 1.0 else f"{value:.2f}"


def _header(first: list[str]) -> list[str]:
    names = first + [name for name, _ in CATEGORIES]
    align = [":---"] * len(first) + [":---:"] * len(CATEGORIES)
    return ["| " + " | ".join(names) + " |", "| " + " | ".join(align) + " |"]


def readme_block(reports: list[Report]) -> str:
    if not reports:
        return "No benchmark data is committed yet."
    lines = _header(["Machine", "Target"])
    for report in reports:
        cells = [_ratio(s[0]) for s in category_stats(report.rows, report.target).values()]
        lines.append(f"| {report.title} | `{report.target}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _section(report: Report) -> list[str]:
    meta = report.manifest
    base = f"{report.group}/{report.name}"
    commit = str(meta["commit"])[:7]
    if meta.get("dirty"):
        commit += " with uncommitted changes"
    elif meta.get("dirty") is None:
        commit += " (working tree state unknown)"
    run = meta.get("github_run_id")
    cpu = meta.get("cpu_pinned", -1)
    pinned = f"pinned to CPU {cpu}" if cpu >= 0 else "not pinned"
    origin = (f"CI run [{run}](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/{run})"
              if run else f"measured by hand, {pinned}")
    lines = [
        f"### {report.title}",
        "",
        f"Commit `{commit}`, {str(meta['timestamp_utc'])[:10]}, {meta['compiler']}, "
        f"{meta['rounds']} rounds, {origin}.",
        f"Files: [results.csv]({base}/results.csv) · [manifest.json]({base}/manifest.json)"
        + (f" · [summary.md]({base}/summary.md)" if (report.path / "summary.md").is_file() else ""),
        "",
        f"Dispatch target `{report.target}`, geometric mean (lowest to highest) over all sizes:",
        "",
        *_header([""]),
    ]
    stats = category_stats(report.rows, report.target)
    lines.append("| ratio | " + " | ".join(
        f"{_ratio(mean)} ({low:.2f}–{high:.2f})" for mean, low, high in stats.values()) + " |")
    drift = sorted(float(r["aa_drift_pct"]) for r in report.rows
                   if r["target"] == report.target)
    middle = len(drift) // 2
    median = drift[middle] if len(drift) % 2 else (drift[middle - 1] + drift[middle]) / 2
    lines += ["", f"A/A noise: median {median:.2f}%, worst cell {drift[-1]:.1f}%."]
    for chart, label in CHARTS:
        if (report.path / chart).is_file():
            lines += ["", f"![{label}: {report.title}]({base}/{chart})"]
    return lines


def docs_block(reports: list[Report]) -> str:
    if not reports:
        return "No benchmark data is committed yet."
    out = []
    for report in reports:
        out += _section(report) + [""]
    return "\n".join(out).rstrip()


def replace_block(text: str, body: str, path: Path) -> str:
    head, start, rest = text.partition(START)
    _, end, tail = rest.partition(END)
    if not start or not end or text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"{path.name}: needs exactly one pair of BENCH_SYNC markers")
    return f"{head}{start}\n{body}\n{end}{tail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument("--check", action="store_true", help="only report drift")
    args = parser.parse_args(argv)
    try:
        reports = load_reports(args.root)
        documents = [(args.root / "README.md", readme_block(reports)),
                     (args.root / "docs" / "benchmarks" / "README.md", docs_block(reports))]
        updates = []
        for path, body in documents:
            old = path.read_text(encoding="utf-8")
            new = replace_block(old, body, path)
            if new != old:
                updates.append((path, new))
    except (OSError, KeyError, ValueError) as error:
        print(f"ERROR: {error!s}", file=sys.stderr)
        return 1
    for path, new in updates:
        name = path.relative_to(args.root)
        if args.check:
            print(f"OUT OF DATE: {name} (run python3 scripts/sync_bench_docs.py)",
                  file=sys.stderr)
        else:
            path.write_text(new, encoding="utf-8")
            print(f"updated {name}")
    return 1 if args.check and updates else 0


if __name__ == "__main__":
    sys.exit(main())
