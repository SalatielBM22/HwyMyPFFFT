"""Tests for the benchmark charts: what gets plotted from a report directory,
and, when matplotlib is installed, that the images are written."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import plot_bench

try:
    import matplotlib  # noqa: F401
    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False

BENCHMARKS = Path(__file__).resolve().parent.parent / "docs" / "benchmarks"
FIELDS = ["dtype", "kind", "op", "n", "target", "speedup", "hwy_med_ns", "pffft_med_ns"]
OPS = [op for _, op in plot_bench.FLOAT_PANELS + plot_bench.DOUBLE_PANELS]


def row(target, n, speedup, op="ordered_fwd", dtype="f32", kind="real"):
    return {"dtype": dtype, "kind": kind, "op": op, "n": str(n), "target": target,
            "speedup": speedup, "hwy_med_ns": "100.0", "pffft_med_ns": "200.0"}


def full(target, sizes=(64, 256), speedup="1.0"):
    """A complete set of results for one target: every operation at every size."""
    return [row(target, n, speedup, op=op, dtype=dtype, kind=kind)
            for dtype, kind, op in OPS for n in sizes]


def make_run(rows, dispatch="AVX2", cpu="Test CPU"):
    return plot_bench.Run(cpu, dispatch, rows)


def write_report(where: Path, rows, dispatch="AVX2"):
    where.mkdir(parents=True, exist_ok=True)
    with (where / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (where / "manifest.json").write_text(
        json.dumps({"cpu_model": "Test CPU", "dispatch_target": dispatch}))


class Data(unittest.TestCase):
    def test_load_run_reads_results_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_report(Path(tmp), [row("AVX2", 64, "0.9")])
            run = plot_bench.load_run(Path(tmp))
        self.assertEqual((run.cpu, run.dispatch), ("Test CPU", "AVX2"))
        self.assertEqual(run.rows[0]["speedup"], "0.9")

    def test_load_run_names_the_missing_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_report(Path(tmp), [])
            (Path(tmp) / "results.csv").write_text("dtype,kind,op,n,target\n")
            with self.assertRaisesRegex(ValueError, "results.csv.*speedup"):
                plot_bench.load_run(Path(tmp))

    def test_shown_targets_adds_only_the_representative_ones(self):
        rows = [row(t, 64, "1") for t in ("AVX3_SPR", "AVX3_DL", "AVX2", "SSE4", "SSE2")]
        self.assertEqual(plot_bench.shown_targets(rows, "AVX3_SPR"), ["AVX3_SPR", "AVX2", "SSE2"])
        arm = [row(t, 64, "1") for t in ("SVE2_128", "NEON_BF16", "NEON")]
        self.assertEqual(plot_bench.shown_targets(arm, "NEON_BF16"), ["NEON_BF16", "NEON"])
        avx2 = [row(t, 64, "1") for t in ("AVX2", "SSE2")]
        self.assertEqual(plot_bench.shown_targets(avx2, "AVX2"), ["AVX2", "SSE2"])

    def test_series_picks_one_target_and_operation_sorted_by_size(self):
        rows = [row("AVX2", 256, "1.5"), row("AVX2", 64, "0.5"),
                row("SSE2", 64, "9"), row("AVX2", 64, "9", dtype="f64")]
        self.assertEqual(plot_bench.series(rows, "AVX2", ("f32", "real", "ordered_fwd")),
                         {64: 0.5, 256: 1.5})

    def test_throughput_counts_half_the_flops_for_real_transforms(self):
        rows = [row("AVX2", 64, "1"), row("AVX2", 64, "1", kind="complex")]
        real = plot_bench.gflops(rows, "AVX2", ("f32", "real", "ordered_fwd"), "hwy_med_ns")
        cplx = plot_bench.gflops(rows, "AVX2", ("f32", "complex", "ordered_fwd"), "pffft_med_ns")
        self.assertAlmostEqual(real[64], 2.5 * 64 * 6 / 100.0)
        self.assertAlmostEqual(cplx[64], 5.0 * 64 * 6 / 200.0)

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

    def refused(self, run, message):
        with self.assertRaisesRegex(ValueError, message):
            plot_bench.validate(run)

    def test_accepts_a_complete_run(self):
        plot_bench.validate(make_run(full("AVX2") + full("SSE2")))

    def test_dispatch_target_absent_from_the_results(self):
        self.refused(make_run(full("SSE4")), "Test CPU: no results for .*AVX2")

    def test_operation_missing_at_every_size(self):
        rows = [r for r in full("AVX2") if (r["dtype"], r["kind"]) != ("f64", "complex")]
        self.refused(make_run(rows), "AVX2.*f64 complex")

    def test_results_cut_short(self):
        self.refused(make_run(full("AVX2") + full("SSE2")[:-3]), "SSE2.*256")

    def test_speedup_that_is_not_a_positive_number(self):
        for bad in ("0", "-1", "nan", "inf", "", "x"):
            self.refused(make_run(full("AVX2", speedup=bad)), "speedup")

    def test_times_that_are_not_positive_numbers(self):
        for column in ("hwy_med_ns", "pffft_med_ns"):
            rows = full("AVX2")
            rows[0][column] = "0"
            self.refused(make_run(rows), column)

    def test_a_size_is_shortened_only_when_exact(self):
        self.assertEqual([plot_bench._size_label(n) for n in (64, 1024, 1536, 3072, 4096, 1 << 20)],
                         ["64", "1k", "1536", "3k", "4k", "1M"])

    def test_nothing_to_draw(self):
        self.refused(make_run([]), "Test CPU: no results")


class CommittedData(unittest.TestCase):
    """The repository's own data must stay loadable and complete."""

    def test_every_report_directory_is_complete(self):
        for where in plot_bench.report_dirs(BENCHMARKS):
            with self.subTest(where.name):
                run = plot_bench.load_run(where)
                plot_bench.validate(run)
                sizes = sorted({int(r["n"]) for r in run.rows})
                for target in plot_bench.shown_targets(run.rows, run.dispatch):
                    self.assertEqual(list(plot_bench.geomean_series(run.rows, target)), sizes)


class BadData(unittest.TestCase):
    def test_main_reports_one_line_and_writes_no_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_report(Path(tmp), full("AVX2", speedup="0"))
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                status = plot_bench.main([tmp])
            self.assertEqual(status, 1)
            self.assertRegex(errors.getvalue(), r"\AERROR: .*speedup.*\n\Z")
            self.assertEqual(list(Path(tmp).glob("*.png")), [])


@unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib is not installed")
class Images(unittest.TestCase):
    def test_writes_the_three_charts_small_enough_to_commit(self):
        from matplotlib import image

        sizes = (64, 256, 1024, 4096)
        with tempfile.TemporaryDirectory() as tmp:
            write_report(Path(tmp), full("AVX2", sizes) + full("SSE2", sizes, "0.8"))
            self.assertEqual(plot_bench.main([tmp]), 0)
            for name in ("throughput.png", "speedup.png", "targets.png"):
                path = Path(tmp) / name
                self.assertLess(path.stat().st_size, 120_000, name)
                # Not a blank canvas. PNG size alone varies with the platform's compressor.
                self.assertGreater(image.imread(path)[..., :3].std(), 0.02, name)


if __name__ == "__main__":
    unittest.main()
