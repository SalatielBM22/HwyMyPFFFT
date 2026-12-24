"""Tests for the copyright header check."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import check_headers

OURS = "// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)\n// Licensed under BSD 3-Clause.\n"
PORTED = (OURS + "// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)\n"
          "// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)\n")


def tree(tmp: str, files: dict) -> Path:
    root = Path(tmp)
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def run_main(root: Path):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = check_headers.main(["--root", str(root)])
    return status, out.getvalue() + err.getvalue()


class Headers(unittest.TestCase):
    def test_every_source_needs_the_project_notice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = tree(tmp, {"src/a.cpp": OURS, "include/x/b.h": "#pragma once\n",
                              "tests/c.c": "\n\n\n\n\n" + OURS, "src/readme.md": "",
                              "bench/d.cpp": "int d;\n"})
            problems = check_headers.problems(root)
        self.assertEqual(sorted(p.split(":")[0] for p in problems), ["bench/d.cpp", "include/x/b.h", "tests/c.c"])

    def test_ported_files_keep_the_upstream_notices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = tree(tmp, {"src/plan_setup.hpp": OURS,
                              "src/kernels/radices_cplx-inl.hpp": PORTED,
                              "src/kernels/new-inl.hpp": OURS})
            problems = check_headers.problems(root)
        self.assertEqual(len(problems), 1, problems)
        self.assertRegex(problems[0], r"\Asrc/plan_setup.hpp: .*Danóczy.*Pommier")

    def test_compat_sources_are_checked_and_vendored_headers_are_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = tree(tmp, {"compat/src/a.cpp": "int a;\n",
                              "compat/include/pffft/pffft.h": "/* upstream's own notice */\n"})
            problems = check_headers.problems(root)
        self.assertEqual([p.split(":")[0] for p in problems], ["compat/src/a.cpp"])

    def test_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = tree(tmp, {"src/a.cpp": OURS})
            self.assertEqual(run_main(good)[0], 0)
            (good / "src" / "b.cpp").write_text("int x;\n")
            status, text = run_main(good)
        self.assertEqual(status, 1)
        self.assertIn("src/b.cpp", text)

    def test_a_tree_without_sources_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run_main(Path(tmp))[0], 1)

    def test_the_repository_passes(self):
        self.assertEqual(check_headers.problems(check_headers.ROOT), [])
        # A renamed or split port must stay on the list, or its authors go unchecked.
        self.assertEqual([n for n in check_headers.PORTED
                          if not (check_headers.ROOT / n).is_file()], [])


if __name__ == "__main__":
    unittest.main()
