#!/usr/bin/env python3
"""Install a build into a temporary prefix and use it like a distributed package.

tests/install_consumer is configured against that prefix alone, so it fails if
a header, a library or a CMake file is missing. The prefix is also checked for
files that are not this project's to install.

    python3 scripts/check_install.py --build build-rel
"""

import argparse
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONSUMER = ROOT / "tests" / "install_consumer"

# Upstream PFFFT is a test oracle; installing its headers would shadow a real one.
FOREIGN = ("pffft", "pffastconv", "pfdsp")


def run(cmd) -> str:
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode != 0:
        print(result.stdout[-4000:])
        raise SystemExit(f"FAIL: exit {result.returncode}: {' '.join(map(str, cmd))}")
    return result.stdout


def foreign_files(prefix: pathlib.Path) -> list:
    return [path.relative_to(prefix).as_posix() for path in prefix.rglob("*")
            if any(part.lower().startswith(FOREIGN) for part in path.relative_to(prefix).parts)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", required=True, type=pathlib.Path, help="a built tree")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        prefix, build = pathlib.Path(tmp) / "prefix", pathlib.Path(tmp) / "consumer"
        run(["cmake", "--install", args.build, "--prefix", prefix])
        found = foreign_files(prefix) if prefix.exists() else []
        if found:
            print(f"FAIL: installed files of another project: {sorted(found)[:5]}")
            return 1
        run(["cmake", "-S", CONSUMER, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
             f"-DCMAKE_PREFIX_PATH={prefix}",
             # Only the prefix may satisfy find_package.
             "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF"])
        run(["cmake", "--build", build, "-j"])
        for name in ("consumer_cpp", "consumer_c"):
            print(f"OK {name}: {run([build / name]).strip()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
