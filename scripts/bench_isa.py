#!/usr/bin/env python3
"""Benchmark every SIMD target this CPU runs and write one report.

hwymypffft_bench forces each Highway target in turn, against the upstream PFFFT
variant of the same width. The exit status is non-zero only when a run fails
(numerical gate, wrong target): timings are reported, never judged, because
hosted runners are too noisy for that.
"""

import argparse
import csv
import platform
import statistics
import subprocess
import sys
from pathlib import Path


def cpu_model() -> str:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or "unknown CPU"
    names = [line.split(":", 1)[1].strip() for line in out.splitlines()
             if line.startswith("Model name:")]
    return " + ".join(names) or "unknown CPU"


def render_report(rows: list[dict], targets: list[str], host: str) -> str:
    """Markdown: what was compared, then one N x target table per operation."""
    out = [
        f"## Multi-ISA benchmark: {host}",
        "",
        "Cell = upstream PFFFT median time / HwyMyPFFFT median time "
        "(above 1.00 the port is faster).",
        "`A/A` is the drift between two identical HwyMyPFFFT runs, the noise floor.",
        "",
        "| Target | Upstream variant | A/A median % | A/A max % |",
        "| --- | --- | ---: | ---: |",
    ]
    for target in targets:
        mine = [r for r in rows if r["target"] == target]
        if not mine:
            out.append(f"| {target} | - | - | - |")
            continue
        refs = ", ".join(sorted({r["ref_variant"] for r in mine}))
        drift = [float(r["aa_drift_pct"]) for r in mine]
        out.append(f"| {target} | {refs} | {statistics.median(drift):.2f} | {max(drift):.2f} |")

    groups = dict.fromkeys((r["dtype"], r["kind"], r["op"]) for r in rows)
    for dtype, kind, op in groups:
        cells = {(int(r["n"]), r["target"]): float(r["speedup"]) for r in rows
                 if (r["dtype"], r["kind"], r["op"]) == (dtype, kind, op)}
        out += ["", f"### {dtype} {kind} {op}", "",
                "| N | " + " | ".join(targets) + " |",
                "| ---: |" + " ---: |" * len(targets)]
        for n in sorted({n for n, _ in cells}):
            values = [f"{cells[n, t]:.2f}" if (n, t) in cells else "-" for t in targets]
            out.append(f"| {n} | " + " | ".join(values) + " |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench-bin", required=True)
    ap.add_argument("--out-dir", default="bench/out/isa")
    ap.add_argument("--sizes", default="64,256,1024,4096,16384,65536,262144,1048576")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--rt-samples", type=int, default=200)
    ap.add_argument("--cpu", type=int, default=-1, help="pin to this CPU")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = subprocess.check_output([args.bench_bin, "--list-targets"], text=True).split()
    if not targets:
        print("ERROR: the benchmark lists no runnable target", file=sys.stderr)
        return 1

    rows: list[dict] = []
    failed: list[str] = []
    for target in targets:
        path = out_dir / f"{target}.csv"
        cmd = [args.bench_bin, "--target", target, "--sizes", args.sizes,
               "--rounds", str(args.rounds), "--rt-samples", str(args.rt_samples),
               "--csv", str(path)]
        if args.cpu >= 0:
            cmd += ["--cpu", str(args.cpu)]
        print("Running:", " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            failed.append(target)
        if path.exists():
            with path.open(newline="") as handle:
                rows += list(csv.DictReader(handle))

    if rows:
        with (out_dir / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = render_report(rows, targets, f"{platform.machine()}, {cpu_model()}")
    if failed:
        report += "\n**FAILED:** " + ", ".join(failed) + "\n"
    (out_dir / "summary.md").write_text(report)
    print(report)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
