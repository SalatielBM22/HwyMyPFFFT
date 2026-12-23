"""Tests for the benchmark docs sync: what the synced tables say for a given
docs/benchmarks tree, and that --check catches drift."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import sync_bench_docs as sync

FIELDS = ["dtype", "kind", "op", "n", "target", "speedup", "aa_drift_pct"]
OPS = [(d, k, o) for _, members in sync.CATEGORIES for d, k, o in members]
MARKED = f"# Title\n\n{sync.START}\nold\n{sync.END}\n\ntail\n"


def rows(target, speedup, sizes=(64, 256)):
    return [{"dtype": d, "kind": k, "op": o, "n": str(n), "target": target,
             "speedup": str(speedup), "aa_drift_pct": "0.50"}
            for d, k, o in OPS for n in sizes]


def manifest(**extra):
    base = {"cpu_model": "Test CPU", "dispatch_target": "AVX2", "commit": "a" * 40,
            "dirty": False, "timestamp_utc": "2026-01-02T03:04:05+00:00",
            "compiler": "clang version 1", "github_run_id": "", "cpu_pinned": 1,
            "rounds": 15}
    return {**base, **extra}


def write_report(root: Path, group: str, name: str, data_rows, meta):
    where = root / "docs" / "benchmarks" / group / name
    where.mkdir(parents=True)
    with (where / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(data_rows)
    if meta is not None:
        (where / "manifest.json").write_text(json.dumps(meta))
    return where


def make_root(tmp: str) -> Path:
    root = Path(tmp)
    (root / "docs" / "benchmarks").mkdir(parents=True)
    (root / "README.md").write_text(MARKED)
    (root / "docs" / "benchmarks" / "README.md").write_text(MARKED)
    return root


def run_main(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = sync.main(list(args))
    return status, out.getvalue() + err.getvalue()


class Tables(unittest.TestCase):
    def test_a_category_is_the_geometric_mean_over_sizes_of_the_dispatch_target(self):
        data = rows("AVX2", 2.0, sizes=(64,)) + rows("AVX2", 0.5, sizes=(256,))
        data += rows("SSE2", 9.0)
        stats = sync.category_stats(data, "AVX2")
        self.assertEqual(list(stats), [name for name, _ in sync.CATEGORIES])
        for geomean, low, high in stats.values():
            self.assertAlmostEqual(geomean, 1.0)
            self.assertEqual((low, high), (0.5, 2.0))

    def test_no_rows_for_the_dispatch_target_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "NEON"):
            sync.category_stats(rows("AVX2", 1.0), "NEON")

    def test_write_fills_both_documents_and_check_then_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            write_report(root, "ci", "x86-64", rows("AVX2", 1.25), manifest())
            write_report(root, "hosts", "phone", rows("NEON", 0.8),
                         manifest(cpu_model="Phone CPU", dispatch_target="NEON"))
            self.assertEqual(run_main("--root", tmp)[0], 0)
            readme = (root / "README.md").read_text()
            docs = (root / "docs" / "benchmarks" / "README.md").read_text()
            self.assertEqual(run_main("--root", tmp, "--check")[0], 0)
        self.assertIn("| CI x86-64 · Test CPU | `AVX2` | **1.25** |", readme)
        self.assertIn("| Phone · Phone CPU | `NEON` | 0.80 |", readme)
        self.assertNotIn("old", readme)
        self.assertTrue(readme.endswith("tail\n"))
        self.assertIn("[results.csv](ci/x86-64/results.csv)", docs)
        self.assertIn("aaaaaaa", docs)

    def test_check_reports_drift_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            write_report(root, "ci", "x86-64", rows("AVX2", 1.25), manifest())
            status, text = run_main("--root", tmp, "--check")
            self.assertEqual((root / "README.md").read_text(), MARKED)
        self.assertEqual(status, 1)
        self.assertIn("README.md", text)

    def test_a_host_named_after_its_cpu_is_not_named_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            write_report(root, "hosts", "cortex-a78", rows("NEON", 0.9),
                         manifest(cpu_model="Cortex-A78", dispatch_target="NEON"))
            run_main("--root", tmp)
            readme = (root / "README.md").read_text()
        self.assertIn("| Cortex-A78 | `NEON` |", readme)

    def test_noise_is_that_of_the_dispatch_target_only(self):
        noisy = rows("SSE2", 1.0)
        for r in noisy:
            r["aa_drift_pct"] = "9.00"
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            write_report(root, "ci", "x86-64", rows("AVX2", 1.0) + noisy, manifest())
            run_main("--root", tmp)
            docs = (root / "docs" / "benchmarks" / "README.md").read_text()
        self.assertIn("median 0.50%, worst cell 0.5%", docs)

    def test_unusable_ratios_are_refused(self):
        twice = rows("AVX2", 1.0)
        for data, word in ((rows("AVX2", "nan"), "speedup"), (rows("AVX2", "0"), "speedup"),
                           (twice + twice[:1], "twice")):
            with self.subTest(word), tempfile.TemporaryDirectory() as tmp:
                root = make_root(tmp)
                write_report(root, "ci", "x86-64", data, manifest())
                status, text = run_main("--root", tmp)
                self.assertEqual(status, 1)
                self.assertIn(word, text)

    def test_only_a_ratio_above_one_is_bold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            write_report(root, "ci", "x86-64", rows("AVX2", 0.996), manifest())
            run_main("--root", tmp)
            readme = (root / "README.md").read_text()
        self.assertIn("| 1.00 |", readme)
        self.assertNotIn("**", readme)

    def test_each_category_lands_in_its_own_column(self):
        data = rows("AVX2", 1.0)
        ratios = {("f32", "real"): "0.1", ("f32", "complex"): "0.2", ("f64", "real"): "0.4",
                  ("f64", "complex"): "0.5"}
        for r in data:
            r["speedup"] = "0.3" if r["op"] == "zconvolve_acc" else ratios[r["dtype"], r["kind"]]
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            write_report(root, "ci", "x86-64", data, manifest())
            run_main("--root", tmp)
            readme = (root / "README.md").read_text()
        self.assertIn("| 0.10 | 0.20 | 0.30 | 0.40 | 0.50 |", readme)

    def test_how_a_hand_run_was_made_is_not_overstated(self):
        for extra, words in (({"cpu_pinned": -1}, "not pinned"),
                             ({"dirty": None}, "working tree state unknown")):
            with self.subTest(words), tempfile.TemporaryDirectory() as tmp:
                root = make_root(tmp)
                write_report(root, "hosts", "phone", rows("AVX2", 1.0), manifest(**extra))
                run_main("--root", tmp)
                self.assertIn(words, (root / "docs" / "benchmarks" / "README.md").read_text())

    def test_a_second_pair_of_markers_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "README.md").write_text(MARKED + MARKED)
            status, text = run_main("--root", tmp)
        self.assertEqual(status, 1)
        self.assertIn("BENCH_SYNC", text)

    def test_charts_are_linked_only_when_they_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            where = write_report(root, "ci", "x86-64", rows("AVX2", 1.0), manifest())
            (where / "speedup.png").write_bytes(b"png")
            run_main("--root", tmp)
            docs = (root / "docs" / "benchmarks" / "README.md").read_text()
        self.assertIn("(ci/x86-64/speedup.png)", docs)
        self.assertNotIn("throughput.png", docs)

    def test_a_dirty_tree_is_said_in_the_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            write_report(root, "hosts", "phone", rows("AVX2", 1.0), manifest(dirty=True))
            run_main("--root", tmp)
            docs = (root / "docs" / "benchmarks" / "README.md").read_text()
        self.assertIn("uncommitted changes", docs)

    def test_results_without_a_manifest_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            write_report(root, "ci", "x86-64", rows("AVX2", 1.0), None)
            status, text = run_main("--root", tmp)
        self.assertEqual(status, 1)
        self.assertIn("manifest.json", text)

    def test_an_empty_block_is_filled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "README.md").write_text(f"a\n{sync.START}\n{sync.END}\nb\n")
            write_report(root, "ci", "x86-64", rows("AVX2", 1.0), manifest())
            self.assertEqual(run_main("--root", tmp)[0], 0)
            readme = (root / "README.md").read_text()
            self.assertEqual(run_main("--root", tmp, "--check")[0], 0)
        self.assertTrue(readme.startswith(f"a\n{sync.START}\n| Machine"))
        self.assertTrue(readme.endswith(f"|\n{sync.END}\nb\n"))

    def test_a_document_without_markers_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "README.md").write_text("no markers here\n")
            status, text = run_main("--root", tmp)
        self.assertEqual(status, 1)
        self.assertIn("BENCH_SYNC", text)


if __name__ == "__main__":
    unittest.main()
