"""Provenance of a benchmark run: the manifest.json that sits next to results.csv.

Host paths are replaced by <BUILD>, <REPO>, <HOME> and <PREFIX>, so a manifest
can be committed. A tool that is missing is recorded as "unknown".
"""

from __future__ import annotations

import datetime
import os
import platform
import subprocess
from pathlib import Path

UNKNOWN = "unknown"


def _capture(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        # The C locale keeps the labels that are parsed out of lscpu in English.
        return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.DEVNULL,
                                       env={**os.environ, "LC_ALL": "C"}).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cpu_model(cpu: int = -1) -> str:
    """The pinned CPU's model; else every model lscpu names, or what Python knows."""
    if cpu >= 0:
        for line in (_capture(["lscpu", "-e=CPU,MODELNAME"]) or "").splitlines()[1:]:
            number, _, name = line.strip().partition(" ")
            if number == str(cpu) and name.strip() not in ("", "-"):
                return name.strip()
    found = [line.split(":", 1)[1].strip()
             for line in (_capture(["lscpu"]) or "").splitlines()
             if line.startswith("Model name:")]
    names = [name for name in dict.fromkeys(found) if name not in ("", "-")]
    return " + ".join(names) or platform.processor() or platform.machine() or UNKNOWN


def _redact(text: str, repo: Path, build_dir: Path) -> str:
    # The build directory is usually inside the repository, so it goes first.
    roots = [(str(build_dir), "<BUILD>"), (str(repo), "<REPO>"),
             (str(Path.home()), "<HOME>"), (os.environ.get("PREFIX", ""), "<PREFIX>")]
    for path, token in roots:
        if not path:
            continue
        # A tool may print the path behind a symlink as well as the given one. A
        # relative one is matched only once resolved: "build" is also a word.
        spellings = {str(Path(path).resolve())} | ({path} if os.path.isabs(path) else set())
        for spelling in sorted(spellings, key=len, reverse=True):
            if len(spelling) > 1:
                text = text.replace(spelling, token)
    return text


def _compiler(build_dir: Path) -> str | None:
    """First line of `--version` of the C++ compiler CMake configured."""
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return None
    for line in cache.read_text(errors="replace").splitlines():
        if line.startswith("CMAKE_CXX_COMPILER:"):
            output = _capture([line.split("=", 1)[1], "--version"])
            return output.splitlines()[0] if output else None
    return None


def _revision(checkout: Path) -> str | None:
    # A fetched dependency has its own .git; without it git would answer for
    # whatever repository contains the build directory.
    if not (checkout / ".git").exists():
        return None
    return _capture(["git", "rev-parse", "HEAD"], cwd=checkout)


def build_manifest(*, repo: Path, build_dir: Path, label: str, cpu_pinned: int, rounds: int,
                   rt_samples: int, sizes: list[int], targets: list[str],
                   dispatch_target: str, env=os.environ) -> dict:
    changed = _capture(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo)
    commit = env.get("BENCH_COMMIT") or _capture(["git", "rev-parse", "HEAD"], cwd=repo)
    compiler = _compiler(build_dir)
    deps = build_dir / "_deps"
    lscpu = _capture(["lscpu"])
    return {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "label": label,
        "commit": commit or UNKNOWN,
        "dirty": None if changed is None else bool(changed),
        "github_run_id": env.get("GITHUB_RUN_ID", ""),
        "machine": f"{platform.system()} {platform.machine()}",
        "cpu_model": cpu_model(cpu_pinned),
        "cpu_pinned": cpu_pinned,
        "compiler": _redact(compiler, repo, build_dir) if compiler else UNKNOWN,
        "highway_sha": _revision(deps / "highway-src") or UNKNOWN,
        "pffft_sha": _revision(deps / "pffft_upstream-src") or UNKNOWN,
        "rounds": rounds,
        "rt_samples": rt_samples,
        "sizes": sizes,
        "targets": targets,
        "dispatch_target": dispatch_target,
        "lscpu": lscpu or UNKNOWN,
    }
