#!/usr/bin/env python3
"""Checks the copyright notices at the top of every C and C++ source.

    python3 scripts/check_headers.py

Every file names this project's author; the files ported from PFFFT also keep
the upstream authors. The licence text itself is in LICENSE.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# compat/include, compat/upstream and third_party/pocketfft hold verbatim
# upstream files under their own copyright and license notices.
FOLDERS = ("include", "src", "tests", "bench", "compat/src")
SUFFIXES = {".h", ".c", ".hpp", ".cpp"}
HEADER_LINES = 5
PROJECT = "Copyright (c) 2026 SalatielBM22"
UPSTREAM = ("Márton Danóczy", "Julien Pommier")
PORTED = frozenset({
    "compat/src/api.hpp",
    "compat/src/pffft_types.cpp",
    "src/plan_setup.hpp",
    "src/pffft_hwy-inl.hpp",
    "src/pffft_hwy.cpp",
    *(f"src/kernels/{name}-inl.hpp" for name in (
        "convolve", "finalize_cplx", "finalize_real", "radices_cplx", "radices_cplx4",
        "radices_real",
        "radices_real_bwd", "radices_real_fwd", "reorder", "simd_ops", "split_cplx",
        "split_real", "zero_phase")),
})


def sources(root: Path) -> list[Path]:
    return sorted(p for folder in FOLDERS for p in (root / folder).rglob("*")
                  if p.suffix in SUFFIXES and p.is_file())


def problems(root: Path) -> list[str]:
    found = []
    for path in sources(root):
        name = path.relative_to(root).as_posix()
        head = "\n".join(path.read_text(encoding="utf-8").splitlines()[:HEADER_LINES])
        needed = (PROJECT, *UPSTREAM) if name in PORTED else (PROJECT,)
        missing = [notice for notice in needed if notice not in head]
        if missing:
            found.append(f"{name}: missing {', '.join(missing)}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args(argv)
    count = len(sources(args.root))
    found = problems(args.root)
    if not count:
        found = [f"no sources under {args.root}"]
    for line in found:
        print(line, file=sys.stderr)
    if found:
        return 1
    print(f"OK: {count} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
