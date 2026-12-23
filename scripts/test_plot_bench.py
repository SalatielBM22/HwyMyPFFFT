"""Tests for the benchmark charts: what gets plotted from the CSV files, and,
when matplotlib is installed, that the three images are written."""

import csv
import tempfile
import unittest
from pathlib import Path

import plot_bench

try:
    import matplotlib  # noqa: F401
    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False

REPO_DATA = Path(__file__).resolve().parent.parent / "docs" / "bench" / "data"
FIELDS = ["dtype", "kind", "op", "n", "target", "speedup"]


def row(target, n, speedup, op="ordered_fwd", dtype="f32", kind="real"):
    return {"dtype": dtype, "kind": kind, "op": op, "n": str(n), "target": target,
            "speedup": speedup}


def write_run(data_dir: Path, rows, runs="file,arch,cpu\none.csv,x86-64,Test CPU\n"):
    (data_dir / "runs.csv").write_text(runs)
    with (data_dir / "one.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class Data(unittest.TestCase):
    def test_load_runs_reads_the_listed_files_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp), [row("AVX2", 64, "0.9")])
            runs = plot_bench.load_runs(Path(tmp))
        self.assertEqual([(r.arch, r.cpu) for r in runs], [("x86-64", "Test CPU")])
        self.assertEqual(runs[0].rows[0]["speedup"], "0.9")

    def test_load_runs_names_the_missing_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "runs.csv").write_text("file,arch,cpu\none.csv,x86-64,C\n")
            (Path(tmp) / "one.csv").write_text("dtype,kind,op,n,target\n")
            with self.assertRaisesRegex(ValueError, "one.csv.*speedup"):
                plot_bench.load_runs(Path(tmp))

    def test_default_target_is_the_first_one_benchmarked(self):
        rows = [row("AVX3_SPR", 64, "1"), row("AVX2", 64, "1")]
        self.assertEqual(plot_bench.default_target(rows), "AVX3_SPR")

    def test_shown_targets_adds_only_the_representative_ones(self):
        rows = [row(t, 64, "1") for t in ("AVX3_SPR", "AVX3_DL", "AVX2", "SSE4", "SSE2")]
        self.assertEqual(plot_bench.shown_targets(rows), ["AVX3_SPR", "AVX2", "SSE2"])
        arm = [row(t, 64, "1") for t in ("SVE2_128", "NEON_BF16", "NEON")]
        self.assertEqual(plot_bench.shown_targets(arm), ["SVE2_128", "NEON"])
        avx2 = [row(t, 64, "1") for t in ("AVX2", "SSE2")]
        self.assertEqual(plot_bench.shown_targets(avx2), ["AVX2", "SSE2"])

    def test_series_picks_one_target_and_operation_sorted_by_size(self):
        rows = [row("AVX2", 256, "1.5"), row("AVX2", 64, "0.5"),
                row("SSE2", 64, "9"), row("AVX2", 64, "9", dtype="f64")]
        self.assertEqual(plot_bench.series(rows, "AVX2", ("f32", "real", "ordered_fwd")),
                         {64: 0.5, 256: 1.5})

    def test_geomean_is_over_the_operations_of_each_size(self):
        rows = [row("AVX2", 64, "0.5"), row("AVX2", 64, "2.0", op="zconvolve_acc"),
                row("AVX2", 256, "4.0"), row("AVX2", 256, "1.0", op="zconvolve_acc")]
        got = plot_bench.geomean_series(rows, "AVX2")
        self.assertEqual(list(got), [64, 256])
        self.assertAlmostEqual(got[64], 1.0)
        self.assertAlmostEqual(got[256], 2.0)

    def test_geomean_refuses_sizes_with_different_operations(self):
        rows = [row("AVX2", 64, "1"), row("AVX2", 64, "1", op="zconvolve_acc"),
                row("AVX2", 256, "1")]
        with self.assertRaisesRegex(ValueError, "AVX2.*256"):
            plot_bench.geomean_series(rows, "AVX2")


class CommittedData(unittest.TestCase):
    """The repository's own data must stay loadable and complete."""

    def test_every_shown_series_covers_the_same_sizes(self):
        runs = plot_bench.load_runs(REPO_DATA)
        listed = (REPO_DATA / "runs.csv").read_text()
        for path in REPO_DATA.glob("*.csv"):
            if path.name != "runs.csv":
                self.assertIn(path.name, listed)
        sizes = [64, 256, 1024, 4096, 16384, 65536, 262144, 1048576]
        for run in runs:
            for target in plot_bench.shown_targets(run.rows):
                self.assertEqual(list(plot_bench.geomean_series(run.rows, target)), sizes,
                                 f"{run.cpu} {target}")
            for _, op in plot_bench.FLOAT_PANELS + plot_bench.DOUBLE_PANELS:
                got = plot_bench.series(run.rows, plot_bench.default_target(run.rows), op)
                self.assertEqual(list(got), sizes, f"{run.cpu} {op}")


@unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib is not installed")
class Images(unittest.TestCase):
    def test_writes_the_three_charts_small_enough_to_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(plot_bench.main(["--data-dir", str(REPO_DATA), "--out-dir", tmp]), 0)
            for name in ("float.png", "double.png", "targets.png"):
                size = (Path(tmp) / name).stat().st_size
                self.assertGreater(size, 10_000, name)
                self.assertLess(size, 100_000, name)


if __name__ == "__main__":
    unittest.main()
