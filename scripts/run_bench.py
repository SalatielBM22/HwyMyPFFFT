#!/usr/bin/env python3
"""Run Gate 5 single-process benchmark and record manifest.json + results.csv."""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def run_capture(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def sanitize_paths(text: str, repo: Path, build_dir: Path) -> str:
    """Redact host-specific absolute paths so manifest.json stays portable."""
    out = text
    for abs_p, token in (
        (str(build_dir.resolve()), "<BUILD>"),
        (str(repo.resolve()), "<REPO>"),
        (str(Path.home().resolve()), "<HOME>"),
    ):
        if abs_p:
            out = out.replace(abs_p, token)
    prefix = os.environ.get("PREFIX", "")
    if prefix:
        out = out.replace(prefix, "<PREFIX>")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-bin", required=True)
    ap.add_argument("--out-dir", default="bench/out")
    ap.add_argument("--cpu", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=31)
    ap.add_argument("--rt-samples", type=int, default=2500)
    ap.add_argument("--build-dir", default="build-rel")
    ap.add_argument("--pffft-src", default="", help="Optional path to upstream pffft git checkout")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    manifest_path = out_dir / "manifest.json"

    cmd = [
        args.bench_bin,
        "--cpu", str(args.cpu),
        "--rounds", str(args.rounds),
        "--rt-samples", str(args.rt_samples),
        "--csv", str(csv_path),
    ]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        return res.returncode

    build_dir = Path(args.build_dir)
    hwy_src = build_dir / "_deps" / "highway-src"
    pffft_src = Path(args.pffft_src) if args.pffft_src else (build_dir / "_deps" / "pffft_upstream-src")

    compile_flags = ""
    cc_path = build_dir / "compile_commands.json"
    if cc_path.exists():
        for entry in json.loads(cc_path.read_text(encoding="utf-8")):
            if entry.get("file", "").endswith("src/pffft_hwy.cpp"):
                compile_flags = sanitize_paths(entry.get("command", ""), repo, build_dir)
                break

    cxx_ver = sanitize_paths(run_capture(["clang++", "--version"]), repo, build_dir)
    pffft_sha = (
        run_capture(["git", "rev-parse", "HEAD"], cwd=pffft_src)
        if pffft_src.exists()
        else "4d219e1fa29609b74b6026aa41b902b91d67db1c (pinned in CMakeLists.txt)"
    )

    manifest = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_pinned": args.cpu,
            "lscpu": run_capture(["lscpu"]),
        },
        "toolchain": {
            "cxx_version": cxx_ver,
            "cmake_version": run_capture(["cmake", "--version"]),
            "pffft_hwy_compile_cmd": compile_flags,
        },
        "revisions": {
            "hwymypffft_sha": run_capture(["git", "rev-parse", "HEAD"], cwd=repo),
            "hwymypffft_dirty": bool(run_capture(["git", "status", "--porcelain"], cwd=repo)),
            "highway_sha": run_capture(["git", "rev-parse", "HEAD"], cwd=hwy_src),
            "pffft_upstream_sha": pffft_sha,
        },
        "protocol": {
            "single_process": True,
            "interleaving": "Fisher-Yates per round",
            "rounds": args.rounds,
            "rt_samples": args.rt_samples,
            "aa_independent_allocation": True,
            "csv_path": str(csv_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path} and {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
