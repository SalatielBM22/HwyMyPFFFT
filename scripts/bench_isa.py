#!/usr/bin/env python3
"""Benchmark every SIMD target this CPU runs and write one report directory.

hwymypffft_bench forces each Highway target in turn, against the upstream PFFFT
variant of the same width. Writes one CSV per target, results.csv (--sizes),
mixed.csv (--mixed-sizes), summary.md and manifest.json.
The exit status is non-zero only when a run fails (numerical
gate, wrong target): timings are reported, never judged, because hosted runners
are too noisy for that.
"""

import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

import bench_manifest

REPO = Path(__file__).resolve().parent.parent


def list_targets(bench_bin: str) -> list[str]:
    """Best first: the first one is what dynamic dispatch picks."""
    return subprocess.check_output([bench_bin, "--list-targets"], text=True).split()


def _tables(rows: list[dict], targets: list[str]) -> list[str]:
    """The noise floor per target, then one N x target table per operation."""
    out = ["| Target | Upstream variant | A/A median % | A/A max % |",
           "| --- | --- | ---: | ---: |"]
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
    return out


def render_report(rows: list[dict], targets: list[str], host: str,
                  mixed: list[dict] | None = None) -> str:
    """Markdown: what was compared, the power-of-two tables, then the mixed sizes."""
    out = [
        f"## Multi-ISA benchmark: {host}",
        "",
        "Cell = upstream PFFFT median time / HwyMyPFFFT median time "
        "(above 1.00 the port is faster).",
        "`A/A` is the drift between two identical HwyMyPFFFT runs, the noise floor.",
        "",
        *_tables(rows, targets),
    ]
    if mixed:
        out += ["", "## Mixed sizes (factors of 3 and 5)", "", *_tables(mixed, targets)]
    return "\n".join(out) + "\n"


def time_target(args, target: str, sizes: str, path: Path) -> list[dict] | None:
    """The rows of one benchmark run, or None when it failed."""
    path.unlink(missing_ok=True)
    cmd = [args.bench_bin, "--target", target, "--sizes", sizes,
           "--rounds", str(args.rounds), "--rt-samples", str(args.rt_samples),
           "--csv", str(path)]
    if args.cpu >= 0:
        cmd += ["--cpu", str(args.cpu)]
    print("Running:", " ".join(cmd), flush=True)
    if subprocess.run(cmd).returncode != 0:
        # Its CSV stays for diagnosis; a run that failed is not a result.
        return None
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench-bin", required=True)
    ap.add_argument("--out-dir", default="bench/out/isa")
    ap.add_argument("--sizes", default="64,256,1024,4096,16384,65536,262144,1048576")
    # Kept apart from --sizes: the README means are over results.csv alone.
    ap.add_argument("--mixed-sizes", default="96,480,960,1536,4800,19200,48000",
                    help="sizes with factors of 3 and 5, reported in mixed.csv; empty skips them")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--rt-samples", type=int, default=200)
    ap.add_argument("--cpu", type=int, default=-1, help="pin to this CPU")
    ap.add_argument("--label", default=platform.machine(), help="name recorded in the manifest")
    ap.add_argument("--build-dir", help="CMake build tree (default: where --bench-bin is)")
    ap.add_argument("--default-bench-bin",
                    help="benchmark of the default build, when --bench-bin has other options: "
                         "its first target is the one recorded as dispatch target")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = list_targets(args.bench_bin)
    default_targets = (list_targets(args.default_bench_bin) if args.default_bench_bin
                       else targets)
    if not targets or not default_targets:
        print("ERROR: a benchmark lists no runnable target", file=sys.stderr)
        return 1

    rows: list[dict] = []
    mixed: list[dict] = []
    failed: list[str] = []
    (out_dir / "results.csv").unlink(missing_ok=True)
    (out_dir / "mixed.csv").unlink(missing_ok=True)
    for target in targets:
        got = time_target(args, target, args.sizes, out_dir / f"{target}.csv")
        extra = []
        if got is not None and args.mixed_sizes:
            extra = time_target(args, target, args.mixed_sizes, out_dir / f"{target}-mixed.csv")
        if got is None or extra is None:
            failed.append(target)
        rows += got or []
        mixed += extra or []

    write_rows(out_dir / "results.csv", rows)
    write_rows(out_dir / "mixed.csv", mixed)
    manifest = bench_manifest.build_manifest(
        repo=REPO, build_dir=Path(args.build_dir or Path(args.bench_bin).parent),
        label=args.label, cpu_pinned=args.cpu, rounds=args.rounds, rt_samples=args.rt_samples,
        sizes=[int(n) for n in args.sizes.split(",")], targets=targets,
        dispatch_target=default_targets[0])
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = render_report(rows, targets,
                           f"{platform.machine()}, {manifest['cpu_model']}", mixed)
    if failed:
        report += "\n**FAILED:** " + ", ".join(failed) + "\n"
    (out_dir / "summary.md").write_text(report)
    print(report)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
