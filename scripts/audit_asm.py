#!/usr/bin/env python3
"""Loop-scoped assembly audit for HwyMyPFFFT hot SIMD kernels (Gate 4).

Disassembles libhwymypffft.a via llvm-objdump and inspects every backward-
branching hot loop [lo..=hi] inside each exported/HWY_NOINLINE kernel for:
  - Vector register stack spills (str/stp/ldr/ldp q|d on AArch64; [rsp/rbp] on x86-64)
  - Native FMA emission (fmla/fmls on AArch64; vfmadd*/vfmsub*/vfnm* on x86-64)
  - vzeroupper inside loops (x86-64)
  - Function calls (bl/call) inside hot loops
  - Stack frame size per kernel
  - Absence of -ffast-math / -Ofast in compile_commands.json for HwyMyPFFFT
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

AARCH64_BRANCH_RE = re.compile(
    r"\b(?:b(?:\.[a-z]+)?|cbz|cbnz|tbz|tbnz)\s+(?:[^,]+,\s*)*(?:0x)?([0-9a-fA-F]+)\b"
)
X86_BRANCH_RE = re.compile(r"\b(?:j[a-z]{1,3}|loop[a-z]*)\s+(?:0x)?([0-9a-fA-F]+)\b")
INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{2,8}\s+)+(\S+)(.*)$")
FUNC_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:\s*$")


def audit_function(name: str, insns: list[tuple[int, str, str]], arch: str) -> dict:
    addr_to_idx = {addr: i for i, (addr, _, _) in enumerate(insns)}
    loops: list[tuple[int, int]] = []
    frame_bytes = 0

    for idx, (addr, mnem, ops) in enumerate(insns):
        if arch == "aarch64":
            m_sp = re.search(r"sub\s+sp,\s*sp,\s*#(?:0x([0-9a-fA-F]+)|(\d+))", f"{mnem} {ops}")
            if m_sp:
                val = int(m_sp.group(1), 16) if m_sp.group(1) else int(m_sp.group(2))
                frame_bytes = max(frame_bytes, val)
            m_br = AARCH64_BRANCH_RE.search(f"{mnem} {ops}")
        else:
            m_sp = re.search(r"sub[ql]?\s+\$0x([0-9a-fA-F]+),\s*%rsp", f"{mnem} {ops}")
            if m_sp:
                frame_bytes = max(frame_bytes, int(m_sp.group(1), 16))
            m_br = X86_BRANCH_RE.search(f"{mnem} {ops}")

        if m_br:
            target = int(m_br.group(1), 16)
            if target in addr_to_idx and addr_to_idx[target] <= idx:
                lo = addr_to_idx[target]
                # Exclude tail-jumps to a shared epilogue (block ending in ret without loop).
                block_slice = insns[lo : idx + 1]
                has_ret = any(m == "ret" for _, m, _ in block_slice)
                if not (mnem in ("b", "jmp") and has_ret):
                    loops.append((lo, idx))

    # Merge overlapping loop ranges to get unique hot-loop instruction indices
    hot_indices: set[int] = set()
    for lo, hi in loops:
        hot_indices.update(range(lo, hi + 1))

    vec_spills = 0
    fma_count = 0
    vzeroupper_in_loop = 0
    calls_in_loop: list[str] = []

    for idx in sorted(hot_indices):
        _, mnem, ops = insns[idx]
        line = f"{mnem} {ops}"
        if arch == "aarch64":
            if mnem in ("fmla", "fmls", "fmadd", "fmsub", "fnmadd", "fnmsub"):
                fma_count += 1
            if mnem in ("str", "stp", "ldr", "ldp") and "[sp" in ops:
                # 128-bit vector spills use q0..q31 (d8..d15 in prologue/epilogue are AAPCS64 callee-saves).
                if re.search(r"\bq\d+", ops):
                    vec_spills += 1
            if mnem in ("bl", "blr"):
                calls_in_loop.append(line.strip())
        else:
            if mnem.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")):
                fma_count += 1
            if mnem == "vzeroupper":
                vzeroupper_in_loop += 1
            if mnem.startswith(("vmov", "movap", "movup")) and re.search(r"\[r[sb]p|%r[sb]p", ops):
                vec_spills += 1
            if mnem == "call" or mnem == "callq":
                calls_in_loop.append(line.strip())

    return {
        "name": name,
        "insns": len(insns),
        "loops": len(loops),
        "hot_insns": len(hot_indices),
        "frame_bytes": frame_bytes,
        "vec_spills": vec_spills,
        "fma_count": fma_count,
        "vzeroupper_in_loop": vzeroupper_in_loop,
        "calls_in_loop": calls_in_loop,
    }


def check_compile_commands(cc_path: Path) -> bool:
    if not cc_path.exists():
        print(f"WARN: {cc_path} not found, skipping flag check")
        return True
    entries = json.loads(cc_path.read_text(encoding="utf-8"))
    bad = []
    for e in entries:
        f = e.get("file", "")
        if "/HwyMyPFFFT/src/" not in f and "/HwyMyPFFFT/tests/" not in f:
            continue
        cmd = e.get("command", "")
        if re.search(r"(^|\s)(-ffast-math|-Ofast|-funsafe-math-optimizations)(\s|$)", cmd):
            bad.append((f, cmd))
    if bad:
        for f, _ in bad:
            print(f"FAIL: forbidden fast-math flag on {f}")
        return False
    print("OK: zero -ffast-math / -Ofast flags in HwyMyPFFFT compile_commands.json")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, help="Path to libhwymypffft.a")
    ap.add_argument("--namespace", default="hwymypffft::N_NEON::", help="Target namespace filter")
    ap.add_argument("--compile-commands", default="", help="Optional compile_commands.json")
    ap.add_argument("--arch", default="aarch64", choices=["aarch64", "x86_64"])
    args = ap.parse_args()

    ok = True
    if args.compile_commands:
        ok = check_compile_commands(Path(args.compile_commands)) and ok

    raw = subprocess.check_output(
        ["llvm-objdump", "-d", "--demangle", args.archive],
        text=True,
        stderr=subprocess.DEVNULL,
    )

    funcs: list[tuple[str, list[tuple[int, str, str]]]] = []
    cur_name = None
    cur_insns: list[tuple[int, str, str]] = []
    for line in raw.splitlines():
        m_f = FUNC_RE.match(line)
        if m_f:
            if cur_name is not None:
                funcs.append((cur_name, cur_insns))
            cur_name = m_f.group(1)
            cur_insns = []
            continue
        if cur_name is not None:
            m_i = INSN_RE.match(line)
            if m_i:
                cur_insns.append((int(m_i.group(1), 16), m_i.group(2), m_i.group(3)))
    if cur_name is not None:
        funcs.append((cur_name, cur_insns))

    hot_patterns = (
        "PassCplx", "RadF", "RadB", "CplxFinalize", "CplxPreprocess",
        "RealFinalize", "RealPreprocess", "RunReorder",
        "ZConvolveAccumulate", "ZConvolveNoAccu",
    )

    print(
        f"{'Kernel':<54} {'Loops':>5} {'HotI':>5} {'FrameB':>6} "
        f"{'VSpill':>6} {'FMA':>5} {'Calls':>5} {'Status':>6}"
    )
    print("-" * 102)
    audited = 0
    for name, insns in funcs:
        if args.namespace not in name:
            continue
        if not any(p in name for p in hot_patterns):
            continue
        res = audit_function(name, insns, args.arch)
        short = name.split(args.namespace, 1)[1]
        short = re.sub(r"hwy::N_[A-Z0-9_]+::Simd<([^,]+),\s*(\d+)ul,\s*0>", r"Simd<\1,\2>", short)
        short = short.split("(", 1)[0]
        if len(short) > 53:
            short = short[:50] + "..."

        # Exclude RealFinalize/RealPreprocess cos/sin edge helper calls on non-inner-loop if any,
        # but flag any allocator or spill!
        bad_calls = [c for c in res["calls_in_loop"] if any(x in c for x in ("new", "malloc", "free", "abort"))]
        status = "PASS"
        if res["vec_spills"] > 0 or res["vzeroupper_in_loop"] > 0 or bad_calls:
            status = "FAIL"
            ok = False
        audited += 1
        print(
            f"{short:<54} {res['loops']:>5} {res['hot_insns']:>5} {res['frame_bytes']:>6} "
            f"{res['vec_spills']:>6} {res['fma_count']:>5} {len(res['calls_in_loop']):>5} {status:>6}"
        )
        if res["calls_in_loop"]:
            print(f"    calls inside loop: {res['calls_in_loop']}")

    print(f"\nAudited {audited} hot kernels in {args.namespace} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok and audited > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
