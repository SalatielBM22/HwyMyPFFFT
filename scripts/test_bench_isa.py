"""Tests for the per-target benchmark: report rendering and, when BENCH_BIN
names a built hwymypffft_bench, its target selection (CTest sets it)."""

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import bench_isa

BENCH_BIN = os.environ.get("BENCH_BIN")


def row(target, n, speedup, ref="SSE1", op="ordered_fwd", drift="0.50"):
    return {
        "dtype": "f32", "kind": "real", "op": op, "n": str(n), "target": target,
        "lanes": "4", "speedup": speedup, "aa_drift_pct": drift, "ref_variant": ref,
    }


class Report(unittest.TestCase):
    def test_one_table_per_operation_with_a_column_per_target(self):
        text = bench_isa.render_report(
            [row("AVX2", 256, "1.2500", ref="v3"), row("AVX2", 64, "0.9000", ref="v3"),
             row("SSE2", 64, "0.8000"), row("SSE2", 256, "1.0049")],
            targets=["AVX2", "SSE2"], host="test cpu")
        self.assertIn("test cpu", text)
        self.assertIn("### f32 real ordered_fwd", text)
        self.assertIn("| N | AVX2 | SSE2 |", text)
        lines = text.splitlines()
        self.assertLess(lines.index("| 64 | 0.90 | 0.80 |"),
                        lines.index("| 256 | 1.25 | 1.00 |"))

    def test_states_reference_variant_and_noise_per_target(self):
        text = bench_isa.render_report(
            [row("AVX2", 64, "1.0", ref="v3", drift="0.20"),
             row("AVX2", 256, "1.0", ref="v3", drift="7.40")],
            targets=["AVX2"], host="h")
        self.assertIn("| AVX2 | v3 | 3.80 | 7.40 |", text)

    def test_a_missing_cell_is_marked(self):
        text = bench_isa.render_report(
            [row("AVX2", 64, "1.0"), row("SSE2", 256, "1.0")],
            targets=["AVX2", "SSE2"], host="h")
        self.assertIn("| 64 | 1.00 | - |", text)


FAKE_BENCH = """
import sys
a = sys.argv[1:]
if "--list-targets" in a:
    print("GOOD BAD EARLY")
    sys.exit(0)
target = a[a.index("--target") + 1]
if target == "EARLY":
    sys.exit(1)
with open(a[a.index("--csv") + 1], "w") as out:
    out.write("dtype,kind,op,n,target,lanes,speedup,aa_drift_pct,ref_variant\\n")
    for n in a[a.index("--sizes") + 1].split(","):
        out.write(f"f32,real,ordered_fwd,{n},{target},4,1.0,0.1,SSE1\\n")
sys.exit(target == "BAD" or "7" in a[a.index("--sizes") + 1].split(","))
"""


@unittest.skipIf(os.name == "nt", "the fake benchmark is a shebang script")
class FailingTargets(unittest.TestCase):
    def fake(self, folder: Path, name: str, body: str) -> str:
        path = folder / name
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(0o755)
        return str(path)

    def run_fake(self, tmp: Path, *extra):
        binary = self.fake(tmp, "bench", FAKE_BENCH)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return bench_isa.main(["--bench-bin", binary, "--out-dir", str(tmp / "out"), *extra])

    def test_only_targets_that_passed_reach_the_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "EARLY.csv").write_text("dtype,target\nf32,EARLY\n")  # an earlier run
            self.assertEqual(self.run_fake(Path(tmp)), 1)
            with (out / "results.csv").open(newline="") as handle:
                timed = {r["target"] for r in csv.DictReader(handle)}
            summary = (out / "summary.md").read_text()
        self.assertEqual(timed, {"GOOD"})
        self.assertIn("**FAILED:** BAD, EARLY", summary)

    def test_mixed_sizes_get_their_own_file_and_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            self.run_fake(Path(tmp), "--sizes", "64", "--mixed-sizes", "96,480")
            timed = {}
            for name in ("results.csv", "mixed.csv"):
                with (out / name).open(newline="") as handle:
                    timed[name] = {r["n"] for r in csv.DictReader(handle)}
            summary = (out / "summary.md").read_text()
        # results.csv feeds the README means, so the mixed sizes stay out of it.
        self.assertEqual(timed, {"results.csv": {"64"}, "mixed.csv": {"96", "480"}})
        main, _, mixed = summary.partition("## Mixed sizes")
        self.assertNotIn("| 96 |", main)
        self.assertIn("| 96 |", mixed)

    def test_a_failing_mixed_size_fails_the_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.run_fake(Path(tmp), "--mixed-sizes", "7"), 1)
            summary = (Path(tmp) / "out" / "summary.md").read_text()
        self.assertIn("**FAILED:** GOOD, BAD, EARLY", summary)

    def test_no_mixed_sizes_leaves_no_earlier_mixed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "mixed.csv").write_text("dtype,target\nf32,GOOD\n")  # an earlier run
            self.run_fake(Path(tmp), "--mixed-sizes", "")
            self.assertFalse((out / "mixed.csv").exists())

    def test_a_default_build_without_targets_stops_before_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = self.fake(Path(tmp), "empty", "")
            self.assertEqual(self.run_fake(Path(tmp), "--default-bench-bin", empty), 1)
            self.assertFalse((Path(tmp) / "out" / "GOOD.csv").exists())


@unittest.skipUnless(BENCH_BIN, "BENCH_BIN not set")
class BenchBinary(unittest.TestCase):
    def run_bench(self, *args):
        return subprocess.run([BENCH_BIN, *args], capture_output=True, text=True, timeout=600)

    # 16384: the convolution gate must hold there on every target. Tonal inputs
    # leave float convolutions, upstream's own included, below the 120 dB limit.
    def test_every_listed_target_is_the_one_timed(self):
        listed = self.run_bench("--list-targets")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        targets = listed.stdout.split()
        self.assertTrue(targets)
        with tempfile.TemporaryDirectory() as tmp:
            for target in targets:
                out = Path(tmp) / f"{target}.csv"
                run = self.run_bench("--target", target, "--sizes", "128,16384", "--rounds", "3",
                                     "--rt-samples", "10", "--csv", str(out))
                self.assertEqual(run.returncode, 0, f"{target}: {run.stdout}{run.stderr}")
                with out.open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual({r["target"] for r in rows}, {target})
                self.assertEqual({r["n"] for r in rows}, {"128", "16384"})
                self.assertTrue(all(r["ref_variant"] for r in rows))

    def test_a_run_leaves_results_summary_and_manifest_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stdout(io.StringIO()):
                status = bench_isa.main(["--bench-bin", BENCH_BIN, "--out-dir", tmp,
                                         "--label", "x", "--sizes", "128", "--mixed-sizes", "96",
                                         "--rounds", "3", "--rt-samples", "10"])
            self.assertEqual(status, 0)
            made = sorted(p.name for p in Path(tmp).iterdir())
            meta = json.loads((Path(tmp) / "manifest.json").read_text())
        self.assertLessEqual({"results.csv", "mixed.csv", "summary.md", "manifest.json"}, set(made))
        self.assertEqual((meta["label"], meta["sizes"], meta["rounds"]), ("x", [128], 3))
        self.assertEqual(meta["dispatch_target"], meta["targets"][0])

    # The manifest takes the first listed target for the one dispatch picks.
    def test_the_first_listed_target_is_the_one_dispatch_picks(self):
        first = self.run_bench("--list-targets").stdout.split()[0]
        run = self.run_bench("--sizes", "128", "--rounds", "3", "--rt-samples", "10")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn(f"target={first} |", run.stdout)

    def test_unknown_target_is_refused(self):
        run = self.run_bench("--target", "NOT_A_TARGET", "--sizes", "128")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("NOT_A_TARGET", run.stderr)


if __name__ == "__main__":
    unittest.main()
