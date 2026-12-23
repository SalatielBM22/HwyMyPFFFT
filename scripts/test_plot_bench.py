"""Tests for the benchmark charts: what gets plotted from the CSV files, and,
when matplotlib is installed, that the three images are written."""

import contextlib
import csv
import io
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


def write_run(data_dir: Path, rows, runs="file,arch,cpu,dispatch\none.csv,x86-64,Test CPU,AVX2\n"):
    (data_dir / "runs.csv").write_text(runs)
    with (data_dir / "one.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


OPS = [op for _, op in plot_bench.FLOAT_PANELS + plot_bench.DOUBLE_PANELS]


def full(target, sizes=(64, 256), speedup="1.0"):
    """A complete set of results for one target: every operation at every size."""
    return [row(target, n, speedup, op=op, dtype=dtype, kind=kind)
            for dtype, kind, op in OPS for n in sizes]


def make_run(rows, dispatch="AVX2", cpu="Test CPU", arch="x86-64"):
    return plot_bench.Run(arch, cpu, dispatch, rows)


class Data(unittest.TestCase):
    def test_load_runs_reads_the_listed_files_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp), [row("AVX2", 64, "0.9")])
            runs = plot_bench.load_runs(Path(tmp))
        self.assertEqual([(r.arch, r.cpu, r.dispatch) for r in runs],
                         [("x86-64", "Test CPU", "AVX2")])
        self.assertEqual(runs[0].rows[0]["speedup"], "0.9")

    def test_load_runs_names_the_missing_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "runs.csv").write_text("file,arch,cpu,dispatch\none.csv,x86-64,C,AVX2\n")
            (Path(tmp) / "one.csv").write_text("dtype,kind,op,n,target\n")
            with self.assertRaisesRegex(ValueError, "one.csv.*speedup"):
                plot_bench.load_runs(Path(tmp))

    def test_shown_targets_adds_only_the_representative_ones(self):
        rows = [row(t, 64, "1") for t in ("AVX3_SPR", "AVX3_DL", "AVX2", "SSE4", "SSE2")]
        self.assertEqual(plot_bench.shown_targets(rows, "AVX3_SPR"), ["AVX3_SPR", "AVX2", "SSE2"])
        arm = [row(t, 64, "1") for t in ("SVE2_128", "NEON_BF16", "NEON")]
        self.assertEqual(plot_bench.shown_targets(arm, "SVE2_128"), ["SVE2_128", "NEON"])
        avx2 = [row(t, 64, "1") for t in ("AVX2", "SSE2")]
        self.assertEqual(plot_bench.shown_targets(avx2, "AVX2"), ["AVX2", "SSE2"])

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


class Validation(unittest.TestCase):
    """Data that would draw a wrong or mislabelled chart is refused."""

    def refused(self, runs, message):
        with self.assertRaisesRegex(ValueError, message):
            plot_bench.validate(runs)

    def test_accepts_complete_runs(self):
        plot_bench.validate([make_run(full("AVX2") + full("SSE2")),
                             make_run(full("NEON"), "NEON", "Other CPU", "ARM64")])

    def test_two_runs_of_the_same_cpu(self):
        self.refused([make_run(full("AVX2")), make_run(full("AVX2"))], "two runs of Test CPU")

    def test_dispatch_target_absent_from_the_results(self):
        self.refused([make_run(full("SSE4"))], "Test CPU: no results for .*AVX2")

    def test_operation_missing_at_every_size(self):
        rows = [r for r in full("AVX2") if (r["dtype"], r["kind"]) != ("f64", "complex")]
        self.refused([make_run(rows)], "AVX2.*f64 complex")

    def test_results_cut_short(self):
        self.refused([make_run(full("AVX2") + full("SSE2")[:-3])], "SSE2.*256")

    def test_speedup_that_is_not_a_positive_number(self):
        for bad in ("0", "-1", "nan", "inf", "", "x"):
            self.refused([make_run(full("AVX2", speedup=bad))], "speedup")

    def test_nothing_to_draw(self):
        self.refused([], "no runs")
        self.refused([make_run([])], "Test CPU: no results")


class CommittedData(unittest.TestCase):
    """The repository's own data must stay loadable and complete."""

    def test_every_shown_series_covers_the_same_sizes(self):
        runs = plot_bench.load_runs(REPO_DATA)
        listed = (REPO_DATA / "runs.csv").read_text()
        for path in REPO_DATA.glob("*.csv"):
            if path.name != "runs.csv":
                self.assertIn(path.name, listed)
        sizes = [64, 256, 1024, 4096, 16384, 65536, 262144, 1048576]
        plot_bench.validate(runs)
        for run in runs:
            for target in plot_bench.shown_targets(run.rows, run.dispatch):
                self.assertEqual(list(plot_bench.geomean_series(run.rows, target)), sizes,
                                 f"{run.cpu} {target}")
            for _, op in plot_bench.FLOAT_PANELS + plot_bench.DOUBLE_PANELS:
                got = plot_bench.series(run.rows, run.dispatch, op)
                self.assertEqual(list(got), sizes, f"{run.cpu} {op}")


class BadData(unittest.TestCase):
    def test_main_reports_one_line_and_writes_no_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "out"
            data.mkdir()
            write_run(data, full("AVX2", speedup="0"))
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                status = plot_bench.main(["--data-dir", str(data), "--out-dir", str(out)])
            self.assertEqual(status, 1)
            self.assertRegex(errors.getvalue(), r"\AERROR: .*speedup.*\n\Z")
            self.assertFalse(out.exists() and any(out.iterdir()))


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
