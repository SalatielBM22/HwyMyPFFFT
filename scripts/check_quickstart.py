#!/usr/bin/env python3
"""Build and run the README quick start the way a user would.

The three code blocks of the "Quick Start" section are used verbatim: the CMake
block goes into a throwaway project, and the C++ and C programs are compiled
with the compiler's default language standard. Only the download of this
repository is redirected to the local checkout.

    python3 scripts/check_quickstart.py [--highway build/_deps/highway-src]
"""

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

# A C program links a C++ library, so its project must enable both languages.
C_PROJECT_LINE = "project(app LANGUAGES C CXX)"


def quick_start_blocks(readme: str) -> dict:
    section = re.search(r"^## Quick Start\n(.*?)^## ", readme, re.M | re.S)
    if not section:
        raise SystemExit("README.md has no '## Quick Start' section")
    blocks = dict(re.findall(r"^```(\w+)\n(.*?)^```", section.group(1), re.M | re.S))
    missing = {"cmake", "cpp", "c"} - blocks.keys()
    if missing:
        raise SystemExit(f"Quick Start is missing code blocks: {sorted(missing)}")
    return blocks


def run(cmd, **kwargs) -> str:
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            **kwargs)
    if result.returncode != 0:
        print(result.stdout[-4000:])
        raise RuntimeError(f"exit {result.returncode}: {' '.join(map(str, cmd))}")
    return result.stdout


def consumer(work, name, project_line, source_name, source, cmake_block, highway, expect):
    src = work / name
    src.mkdir()
    (src / source_name).write_text(source)
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.22)\n"
        f"{project_line}\n"
        f"add_executable(app {source_name})\n"
        f"{cmake_block}")
    configure = ["cmake", "-S", src, "-B", src / "build", "-DCMAKE_BUILD_TYPE=Release",
                 f"-DFETCHCONTENT_SOURCE_DIR_HWYMYPFFFT={ROOT}"]
    if highway:
        configure.append(f"-DFETCHCONTENT_SOURCE_DIR_HIGHWAY={highway}")
    run(configure)
    run(["cmake", "--build", src / "build", "-j"])
    output = run([src / "build" / "app"])
    if not re.search(expect, output):
        raise RuntimeError(f"unexpected output: {output!r}")
    print(f"OK {name}: {output.strip()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--highway", help="existing Highway checkout, to skip the download")
    args = parser.parse_args()
    highway = str(pathlib.Path(args.highway).resolve()) if args.highway else None

    readme = (ROOT / "README.md").read_text()
    blocks = quick_start_blocks(readme)
    if C_PROJECT_LINE not in readme:
        print(f"FAIL: README does not tell C users to write `{C_PROJECT_LINE}`")
        return 1

    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        for case in (
            ("cpp", "project(app LANGUAGES CXX)", "main.cpp", blocks["cpp"],
             r"bin8=512\.0 roundtrip\[0\]=1\.0"),
            ("c", C_PROJECT_LINE, "main.c", blocks["c"], r"status=0 dc=1\.0"),
        ):
            name, project_line, source_name, source, expect = case
            try:
                consumer(work, name, project_line, source_name, source, blocks["cmake"], highway,
                         expect)
            except RuntimeError as error:
                print(f"FAIL {name}: {error}")
                failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
