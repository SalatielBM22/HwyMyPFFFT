#!/usr/bin/env python3
"""Commits the reports of a benchmark run to main and pushes them.

    python3 scripts/publish_bench.py --artifacts DIR --commit SHA --run-id ID

DIR holds one bench-<name> directory per machine. Each attempt resets the
checkout to origin/main and rebuilds the commit there, so it never merges two
generated tables. The checkout is thrown away: run this only in CI.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHES = ("x86-64", "arm64")
FILES = ("results.csv", "manifest.json", "summary.md", "speedup.png", "throughput.png",
         "targets.png")
ATTEMPTS = 3


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, check=check, capture_output=True, text=True)


def superseded(repo: Path, commit: str) -> str | None:
    """The newer commit whose reports are already published, if there is one."""
    for arch in ARCHES:
        path = repo / "docs" / "benchmarks" / "ci" / arch / "manifest.json"
        if not path.is_file():
            continue
        published = json.loads(path.read_text(encoding="utf-8")).get("commit", "")
        if published != commit and _git(repo, "merge-base", "--is-ancestor", commit, published,
                                        check=False).returncode == 0:
            return published
    return None


def _stage(repo: Path, artifacts: Path) -> None:
    for arch in ARCHES:
        where = repo / "docs" / "benchmarks" / "ci" / arch
        where.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            shutil.copyfile(artifacts / f"bench-{arch}" / name, where / name)
    # The script of the commit being published to, which may be newer than this one.
    for extra in ([], ["--check"]):
        subprocess.run([sys.executable, str(repo / "scripts" / "sync_bench_docs.py"),
                        "--root", str(repo), *extra], check=True)
    _git(repo, "add", "README.md", "docs/benchmarks")


def publish(*, repo: Path, artifacts: Path, commit: str, run_id: str, pause: float = 10.0,
            before_push=lambda: None) -> int:
    missing = [f"bench-{arch}/{name}" for arch in ARCHES for name in FILES
               if not (artifacts / f"bench-{arch}" / name).is_file()]
    if missing:
        print(f"ERROR: incomplete reports, nothing published: {', '.join(missing)}",
              file=sys.stderr)
        return 1
    message = f"docs(benchmarks): results of run {run_id} for {commit[:7]} [skip ci]"
    for attempt in range(1, ATTEMPTS + 1):
        _git(repo, "fetch", "origin", "main")
        _git(repo, "reset", "--hard", "origin/main")
        newer = superseded(repo, commit)
        if newer:
            print(f"main already has the reports of the newer commit {newer[:7]}; nothing to do")
            return 0
        _stage(repo, artifacts)
        if _git(repo, "diff", "--cached", "--quiet", check=False).returncode == 0:
            print("the reports are already published")
            return 0
        _git(repo, "commit", "-m", message)
        before_push()
        push = _git(repo, "push", "origin", "HEAD:main", check=False)
        if push.returncode == 0:
            print(f"published: {message}")
            return 0
        print(f"attempt {attempt} could not push:\n{push.stderr}", file=sys.stderr)
        time.sleep(pause * attempt)
    print(f"ERROR: could not push after {ATTEMPTS} attempts", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=ROOT, help="checkout of this repository")
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--commit", required=True, help="commit that was benchmarked")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    try:
        return publish(repo=args.repo, artifacts=args.artifacts, commit=args.commit,
                       run_id=args.run_id)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None) or error
        print(f"ERROR: {detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
