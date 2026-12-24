"""Tests for publishing the reports of a run on main, against a real git remote."""

import contextlib
import csv
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import publish_bench
from test_sync_bench_docs import FIELDS, MARKED, manifest, rows

FILES = ("mixed.csv", "summary.md", "speedup.png", "throughput.png", "targets.png")


def git(cwd, *args) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def commit_file(repo: Path, name: str, text: str) -> str:
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text)
    git(repo, "add", name)
    git(repo, "commit", "-qm", name)
    return git(repo, "rev-parse", "HEAD")


def clone(origin: Path, where: Path) -> Path:
    git(where.parent, "clone", "-q", str(origin), str(where))
    git(where, "config", "user.name", "t")
    git(where, "config", "user.email", "t@t")
    return where


def artifacts(root: Path, commit: str, speedup: float = 1.25) -> Path:
    for arch in ("x86-64", "arm64"):
        where = root / f"bench-{arch}"
        where.mkdir(parents=True, exist_ok=True)
        with (where / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows("AVX2", speedup))
        (where / "manifest.json").write_text(json.dumps(manifest(commit=commit)))
        for name in FILES:
            (where / name).write_text(name)
    return root


class Publish(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.origin = self.tmp / "origin.git"
        git(self.tmp, "init", "-q", "--bare", "-b", "main", str(self.origin))
        seed = clone(self.origin, self.tmp / "seed")
        git(seed, "checkout", "-q", "-B", "main")
        script = publish_bench.ROOT / "scripts" / "sync_bench_docs.py"
        commit_file(seed, "scripts/sync_bench_docs.py", script.read_text(encoding="utf-8"))
        commit_file(seed, "docs/benchmarks/README.md", MARKED)
        self.head = commit_file(seed, "README.md", MARKED)
        git(seed, "push", "-q", "origin", "main")
        self.seed = seed
        self.work = clone(self.origin, self.tmp / "work")

    def publish(self, commit, **extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = publish_bench.publish(
                repo=self.work, artifacts=artifacts(self.tmp / "art", commit), commit=commit,
                run_id="7", pause=0, **extra)
        return status, out.getvalue() + err.getvalue()

    def remote(self, *args) -> str:
        return git(self.origin, *args)

    def test_pushes_the_reports_and_the_tables(self):
        self.assertEqual(self.publish(self.head)[0], 0)
        self.assertEqual(self.remote("log", "-1", "--format=%s", "main"),
                         f"docs(benchmarks): results of run 7 for {self.head[:7]} [skip ci]")
        self.assertIn("**1.25**", self.remote("show", "main:README.md"))
        self.assertIn("speedup.png",
                      self.remote("ls-tree", "--name-only", "main:docs/benchmarks/ci/arm64"))

    def test_a_push_that_loses_a_race_is_rebuilt_on_the_new_main(self):
        raced = []

        def someone_else_pushes():
            if not raced:
                # The same lines the tables occupy, so a rebase would conflict.
                raced.append(commit_file(self.seed, "README.md",
                                         MARKED.replace("old", "edited elsewhere")))
                git(self.seed, "push", "-q", "origin", "main")

        status, text = self.publish(self.head, before_push=someone_else_pushes)
        self.assertEqual(status, 0, text)
        self.assertEqual(self.remote("rev-parse", "main~1"), raced[0])
        self.assertIn("**1.25**", self.remote("show", "main:README.md"))

    def test_an_older_run_does_not_replace_newer_reports(self):
        newer = commit_file(self.seed, "src.txt", "x")
        git(self.seed, "push", "-q", "origin", "main")
        self.assertEqual(self.publish(newer)[0], 0)
        published = self.remote("rev-parse", "main")
        status, text = self.publish(self.head)
        self.assertEqual(status, 0)
        self.assertIn("newer", text)
        self.assertEqual(self.remote("rev-parse", "main"), published)

    def seed_published(self, commit):
        commit_file(self.seed, "docs/benchmarks/ci/x86-64/manifest.json",
                    json.dumps(manifest(commit=commit)))
        git(self.seed, "push", "-q", "origin", "main")

    def test_a_short_hash_of_the_same_commit_is_not_newer(self):
        self.seed_published(self.head[:7])
        status, text = self.publish(self.head)
        self.assertEqual(status, 0, text)
        self.assertNotIn("newer", text)
        self.assertIn("**1.25**", self.remote("show", "main:README.md"))

    # A squash merge leaves the published manifest naming a commit main never had.
    def test_a_published_commit_git_does_not_know_does_not_block(self):
        self.seed_published("f" * 40)
        status, text = self.publish(self.head)
        self.assertEqual(status, 0, text)
        self.assertIn("**1.25**", self.remote("show", "main:README.md"))

    def test_reports_of_another_commit_or_empty_files_publish_nothing(self):
        other = artifacts(self.tmp / "other", "b" * 40)
        empty = artifacts(self.tmp / "empty", self.head)
        (empty / "bench-x86-64" / "speedup.png").write_bytes(b"")
        for art, word in ((other, "manifest.json"), (empty, "speedup.png")):
            with self.subTest(word), contextlib.redirect_stderr(io.StringIO()) as err:
                status = publish_bench.publish(repo=self.work, artifacts=art, commit=self.head,
                                               run_id="7", pause=0)
                self.assertEqual(status, 1)
                self.assertIn(word, err.getvalue())
                self.assertEqual(self.remote("rev-parse", "main"), self.head)

    def test_a_fetch_that_fails_is_tried_again(self):
        away = self.tmp / "away.git"
        self.origin.rename(away)
        with mock.patch.object(publish_bench.time, "sleep",
                               lambda _: away.rename(self.origin) if away.exists() else None):
            status, text = self.publish(self.head)
        self.assertEqual(status, 0, text)
        self.assertIn("**1.25**", self.remote("show", "main:README.md"))
        self.assertEqual(self.remote("show", "main:docs/benchmarks/ci/arm64/mixed.csv"),
                         "mixed.csv")

    def test_it_does_not_wait_after_the_last_attempt(self):
        self.origin.rename(self.tmp / "gone.git")
        with mock.patch.object(publish_bench.time, "sleep") as sleep:
            status, _ = self.publish(self.head)
        self.assertEqual(status, 1)
        self.assertEqual(sleep.call_count, publish_bench.ATTEMPTS - 1)

    def test_an_incomplete_report_publishes_nothing(self):
        art = artifacts(self.tmp / "broken", self.head)
        (art / "bench-arm64" / "targets.png").unlink()
        with contextlib.redirect_stderr(io.StringIO()) as err:
            status = publish_bench.publish(repo=self.work, artifacts=art, commit=self.head,
                                           run_id="7", pause=0)
        self.assertEqual(status, 1)
        self.assertIn("targets.png", err.getvalue())
        self.assertEqual(self.remote("rev-parse", "main"), self.head)


if __name__ == "__main__":
    unittest.main()
