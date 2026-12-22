"""Tests for the per-target benchmark: report rendering and, when BENCH_BIN
names a built hwymypffft_bench, its target selection (CTest sets it)."""

import csv
import os
import subprocess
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

    def test_unknown_target_is_refused(self):
        run = self.run_bench("--target", "NOT_A_TARGET", "--sizes", "128")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("NOT_A_TARGET", run.stderr)


if __name__ == "__main__":
    unittest.main()
