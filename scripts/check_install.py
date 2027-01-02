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

# Upstream PFFFT is a test oracle; installing its files would shadow a real one.
# The compatibility headers keep upstream's names, inside this project's folder.
FOREIGN = ("pffft", "pffastconv", "pfdsp")
COMPAT_HEADERS = ("include", "hwymypffft", "compat")
HIGHWAY_VERSION = "1.4.0"  # the GIT_TAG in CMakeLists.txt


def run(cmd) -> str:
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode != 0:
        print(result.stdout[-4000:])
        raise SystemExit(f"FAIL: exit {result.returncode}: {' '.join(map(str, cmd))}")
    return result.stdout


def foreign_files(prefix: pathlib.Path) -> list:
    return [path.relative_to(prefix).as_posix() for path in prefix.rglob("*")
            if path.relative_to(prefix).parts[:len(COMPAT_HEADERS)] != COMPAT_HEADERS
            and any(part.lower().removeprefix("lib").startswith(FOREIGN)
                    for part in path.relative_to(prefix).parts)]


def cache_value(build: pathlib.Path, name: str) -> str:
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith(f"{name}:"):
            return line.split("=", 1)[1]
    return ""


def bundled_highway_problems(prefix: pathlib.Path) -> list:
    """Highway is shipped with the library, so its own files have to be right."""
    problems = []
    if not (prefix / "share" / "licenses" / "hwy" / "LICENSE").is_file():
        problems.append("Highway is installed without its license")
    for pc in prefix.rglob("libhwy.pc"):
        if f"Version: {HIGHWAY_VERSION}" not in pc.read_text():
            problems.append(f"{pc.name} does not say version {HIGHWAY_VERSION}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", required=True, type=pathlib.Path, help="a built tree")
    args = parser.parse_args()

    c_api = cache_value(args.build, "HWYMYPFFFT_BUILD_C_API") != "OFF"
    compat = cache_value(args.build, "HWYMYPFFFT_BUILD_PFFFT_COMPAT") != "OFF"
    fastconv = compat and cache_value(args.build, "HWYMYPFFFT_BUILD_PFFASTCONV") != "OFF"
    ext = cache_value(args.build, "HWYMYPFFFT_BUILD_EXT") == "ON"
    with tempfile.TemporaryDirectory() as tmp:
        prefix, build = pathlib.Path(tmp) / "prefix", pathlib.Path(tmp) / "consumer"
        run(["cmake", "--install", args.build, "--prefix", prefix])
        found = foreign_files(prefix) if prefix.exists() else []
        if found:
            print(f"FAIL: installed files of another project: {sorted(found)[:5]}")
            return 1
        problems = bundled_highway_problems(prefix)
        pocketfft_lic = prefix / "share" / "licenses" / "pocketfft" / "LICENSE.md"
        if ext and not pocketfft_lic.is_file():
            problems.append("HwyMyPFFFT::ext is installed without pocketfft LICENSE.md")
        if not ext and pocketfft_lic.exists():
            problems.append("pocketfft LICENSE.md installed when HWYMYPFFFT_BUILD_EXT=OFF")
        if not ext and (prefix / "include" / "hwymypffft" / "ext").exists():
            problems.append("ext headers installed when HWYMYPFFFT_BUILD_EXT=OFF")
        if any(p.name == "pocketfft_hdronly.h" for p in prefix.rglob("*")):
            problems.append("private pocketfft_hdronly.h was installed")
        if problems:
            print(f"FAIL: {'; '.join(problems)}")
            return 1
        # The package's own directory is all a consumer is given: Highway has to
        # be found beside it.
        package = next(prefix.rglob("HwyMyPFFFTConfig.cmake"), None)
        if package is None:
            print("FAIL: no HwyMyPFFFTConfig.cmake was installed")
            return 1
        run(["cmake", "-S", CONSUMER, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
             f"-DHwyMyPFFFT_DIR={package.parent}",
             f"-DCONSUMER_C={'ON' if c_api else 'OFF'}",
             f"-DCONSUMER_PFFFT={'ON' if compat else 'OFF'}",
             f"-DCONSUMER_PFFASTCONV={'ON' if fastconv else 'OFF'}",
             f"-DCONSUMER_EXT={'ON' if ext else 'OFF'}",
             "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF"])
        highway = pathlib.Path(cache_value(build, "hwy_DIR")).resolve()
        if not highway.is_relative_to(prefix.resolve()):
            print(f"FAIL: the consumer took Highway from {highway}, not from the package")
            return 1
        run(["cmake", "--build", build, "-j"])
        names = ["consumer_cpp", "consumer_core"] + ["consumer_c"] * c_api
        names += ["consumer_pffft", "consumer_pffft_cpp"] * compat
        names += ["consumer_pffastconv"] * fastconv
        names += ["consumer_ext"] * ext
        for name in names:
            print(f"OK {name}: {run([build / name]).strip()}")
        print("OK consumer_shared: built")
    return 0


if __name__ == "__main__":
    sys.exit(main())
