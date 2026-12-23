"""Tests for the benchmark manifest: provenance fields and path redaction."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bench_manifest


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                   check=True, capture_output=True)


class Manifest(unittest.TestCase):
    def build(self, repo, env=None, build_dir=None):
        return bench_manifest.build_manifest(
            repo=repo, build_dir=build_dir or repo / "build", label="x86-64", cpu_pinned=1,
            rounds=15, rt_samples=200, sizes=[64, 256], targets=["AVX2", "SSE2"],
            dispatch_target="AVX2", env=env or {})

    def test_records_the_run_and_the_committed_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            git(repo, "init", "-q")
            (repo / "a").write_text("1")
            git(repo, "add", "a")
            git(repo, "commit", "-qm", "one")
            (repo / "untracked").write_text("x")
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                           text=True).strip()
            clean = self.build(repo)
            (repo / "a").write_text("2")
            dirty = self.build(repo)
        self.assertEqual(clean["commit"], head)
        self.assertFalse(clean["dirty"])
        self.assertTrue(dirty["dirty"])
        self.assertEqual(
            (clean["label"], clean["rounds"], clean["sizes"], clean["dispatch_target"]),
            ("x86-64", 15, [64, 256], "AVX2"))
        self.assertTrue(clean["cpu_model"])

    def test_the_environment_names_the_commit_and_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            made = self.build(Path(tmp), env={"BENCH_COMMIT": "f" * 40, "GITHUB_RUN_ID": "42"})
        self.assertEqual((made["commit"], made["github_run_id"]), ("f" * 40, "42"))

    def test_reads_the_compiler_the_build_used_without_leaking_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            build = repo / "build"
            build.mkdir()
            fake = repo / "c++"
            fake.write_text(f"#!{sys.executable}\nimport sys\nprint('clang version 99', sys.argv[0])\n")
            fake.chmod(0o755)
            (build / "CMakeCache.txt").write_text(f"CMAKE_CXX_COMPILER:FILEPATH={fake}\n")
            made = self.build(repo, build_dir=build)
        self.assertEqual(made["compiler"], "clang version 99 <REPO>/c++")

    def test_missing_tools_are_said_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            made = self.build(Path(tmp))
        self.assertEqual(made["compiler"], "unknown")
        self.assertEqual(made["commit"], "unknown")
        self.assertEqual(made["highway_sha"], "unknown")
        self.assertIsNone(made["dirty"])

    def test_a_relative_build_directory_does_not_eat_words(self):
        with mock.patch.dict("os.environ", {"PREFIX": ""}):
            text = bench_manifest._redact("builder 1.0", Path("/nowhere/repo"), Path("build"))
        self.assertEqual(text, "builder 1.0")

    def test_a_symlinked_prefix_is_still_redacted(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, real = Path(tmp) / "repo", Path(tmp) / "real"
            build = repo / "build"
            build.mkdir(parents=True)
            real.mkdir()
            link = Path(tmp) / "link"
            link.symlink_to(real)
            fake = repo / "c++"
            fake.write_text(f"#!{sys.executable}\nprint('clang in {real.resolve()}/bin')\n")
            fake.chmod(0o755)
            (build / "CMakeCache.txt").write_text(f"CMAKE_CXX_COMPILER:FILEPATH={fake}\n")
            with mock.patch.dict("os.environ", {"PREFIX": str(link)}):
                made = self.build(repo, build_dir=build)
        self.assertEqual(made["compiler"], "clang in <PREFIX>/bin")


class CpuModel(unittest.TestCase):
    """big.LITTLE: a pinned run belongs to one core type."""

    def lscpu(self, cmd, cwd=None):
        if "-e=CPU,MODELNAME" in cmd:
            return "CPU MODELNAME\n  0 Cortex-A55\n  7 Cortex-A78"
        return "Model name:    Cortex-A55\nModel name:    Cortex-A78"

    def test_blank_and_repeated_names_are_dropped(self):
        def lscpu(cmd, cwd=None):
            if "-e=CPU,MODELNAME" in cmd:
                return "CPU MODELNAME\n  0 -"
            return "Model name: A78\nModel name: -\nModel name: A78"
        with mock.patch.object(bench_manifest, "_capture", lscpu):
            self.assertEqual(bench_manifest.cpu_model(0), "A78")

    def test_lscpu_is_asked_in_the_c_locale(self):
        with mock.patch.object(subprocess, "check_output", return_value="") as run:
            bench_manifest.cpu_model(0)
        locales = [c.kwargs["env"]["LC_ALL"] for c in run.call_args_list if c.args[0][0] == "lscpu"]
        self.assertEqual(locales, ["C", "C"])

    def test_a_pinned_run_is_named_after_the_core_it_ran_on(self):
        with mock.patch.object(bench_manifest, "_capture", self.lscpu):
            self.assertEqual(bench_manifest.cpu_model(7), "Cortex-A78")

    def test_otherwise_every_core_type_is_named(self):
        with mock.patch.object(bench_manifest, "_capture", self.lscpu):
            self.assertEqual(bench_manifest.cpu_model(-1), "Cortex-A55 + Cortex-A78")
            self.assertEqual(bench_manifest.cpu_model(99), "Cortex-A55 + Cortex-A78")


if __name__ == "__main__":
    unittest.main()
