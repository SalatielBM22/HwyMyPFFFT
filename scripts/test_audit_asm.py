#!/usr/bin/env python3
"""Unit tests for scripts/audit_asm.py on synthetic disassembly."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_asm  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def x86(insns):
    return audit_asm.audit_function("k", insns, "x86_64")


def a64(insns):
    return audit_asm.audit_function("k", insns, "aarch64")


class X86StackTraffic(unittest.TestCase):
    def test_spill_in_loop_is_counted(self):
        r = x86([
            (0x00, "vmovups", "%ymm0, 0x20(%rsp)"),
            (0x05, "jne", "0x0 <k>"),
            (0x07, "retq", ""),
        ])
        self.assertEqual(r["vec_spills"], 1)

    def test_rbp_as_index_register_is_not_a_spill(self):
        r = x86([
            (0x00, "vmovups", "(%r15,%rbp,4), %xmm5"),
            (0x06, "vmovups", "%xmm5, (%rbp,%rax)"),
            (0x0c, "jb", "0x0 <k>"),
            (0x0e, "retq", ""),
        ])
        self.assertEqual(r["vec_spills"], 0)

    def test_rbp_counts_once_it_is_the_frame_pointer(self):
        r = x86([
            (0x00, "movq", "%rsp, %rbp"),
            (0x03, "vmovups", "%ymm0, -0x40(%rbp)"),
            (0x08, "jne", "0x3 <k+0x3>"),
            (0x0a, "retq", ""),
        ])
        self.assertEqual(r["vec_spills"], 1)

    def test_folded_stack_operand_is_counted(self):
        r = x86([
            (0x00, "vaddps", "0x40(%rsp), %ymm0, %ymm1"),
            (0x06, "jne", "0x0 <k>"),
            (0x08, "retq", ""),
        ])
        self.assertEqual(r["vec_spills"], 1)


class ControlFlow(unittest.TestCase):
    def test_backward_jump_to_epilogue_is_not_a_loop(self):
        r = x86([
            (0x00, "testq", "%rax, %rax"),
            (0x03, "jne", "0x9 <k+0x9>"),
            (0x05, "vzeroupper", ""),
            (0x08, "retq", ""),
            (0x09, "testq", "%rcx, %rcx"),
            (0x0c, "je", "0x5 <k+0x5>"),
            (0x0e, "retq", ""),
        ])
        self.assertEqual(r["vzeroupper_in_loop"], 0)

    def test_vzeroupper_inside_a_cycle_is_counted(self):
        r = x86([
            (0x00, "vzeroupper", ""),
            (0x03, "jne", "0x0 <k>"),
            (0x05, "retq", ""),
        ])
        self.assertEqual(r["vzeroupper_in_loop"], 1)

    def test_call_inside_a_cycle_is_reported(self):
        r = x86([
            (0x00, "callq", "0x5 <k+0x5>"),
            (0x05, "jne", "0x0 <k>"),
            (0x07, "retq", ""),
        ])
        self.assertEqual(len(r["calls_in_loop"]), 1)

    def test_indirect_jump_fails_closed(self):
        r = x86([(0x00, "jmpq", "*%rax")])
        self.assertTrue(r["indirect_branch"])


class Aarch64StackTraffic(unittest.TestCase):
    def test_unscaled_q_spill_in_loop_is_counted(self):
        r = a64([
            (0x00, "stur", "q0, [sp, #0x8]"),
            (0x04, "b.ne", "0x0 <k>"),
            (0x08, "ret", ""),
        ])
        self.assertEqual(r["vec_spills"], 1)

    def test_prologue_save_outside_loop_is_ignored(self):
        r = a64([
            (0x00, "stp", "q8, q9, [sp, #-0x40]!"),
            (0x04, "fadd", "v0.4s, v1.4s, v2.4s"),
            (0x08, "b.ne", "0x4 <k+0x4>"),
            (0x0c, "ret", ""),
        ])
        self.assertEqual(r["vec_spills"], 0)


class FastMathGate(unittest.TestCase):
    def run_gate(self, entries):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "compile_commands.json"
            p.write_text(json.dumps(entries), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                return audit_asm.check_compile_commands(p)

    def entry(self, flags):
        src = str(REPO_ROOT / "src" / "pffft_hwy.cpp")
        return {"file": src, "command": f"clang++ {flags} -c {src}"}

    def test_clean_flags_pass(self):
        self.assertTrue(self.run_gate([self.entry("-O3")]))

    def test_fast_math_fails_for_any_checkout_directory_name(self):
        self.assertFalse(self.run_gate([self.entry("-O3 -ffast-math")]))

    def test_no_project_sources_fails_closed(self):
        self.assertFalse(self.run_gate([{"file": "/elsewhere/a.cpp", "command": "c++"}]))

    def test_missing_file_fails_closed(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(audit_asm.check_compile_commands(Path("/nonexistent/cc.json")))


class Budget(unittest.TestCase):
    def test_kernel_without_budget_allows_nothing(self):
        self.assertFalse(audit_asm.within_budget("A", 1, {}))

    def test_budget_is_a_ceiling(self):
        self.assertTrue(audit_asm.within_budget("A", 4, {"A": 4}))
        self.assertFalse(audit_asm.within_budget("A", 5, {"A": 4}))


if __name__ == "__main__":
    unittest.main()
