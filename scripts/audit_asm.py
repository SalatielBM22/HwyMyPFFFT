#!/usr/bin/env python3
"""Loop-scoped assembly audit for HwyMyPFFFT hot SIMD kernels (Gate 4).

Disassembles libhwymypffft.a with llvm-objdump, builds a control-flow graph per
kernel and inspects only the instructions that sit on a cycle (the real loops):

  - vector-register traffic to the stack: spills, reloads and, on x86-64,
    stack operands folded into arithmetic
  - vzeroupper (x86-64)
  - function calls
  - indirect branches (rejected: the loop structure cannot be proven)

Stack traffic may be budgeted per kernel (--budget); everything else is zero
tolerance. It also rejects fast-math flags on project sources. See docs/AUDIT.md
for the policy and the known blind spots.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(\S+)\s*(.*)$")
FUNC_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:\s*$")
TARGET_RE = re.compile(r"0x([0-9a-fA-F]+)\s*(?:<|$)")
FAST_MATH_RE = re.compile(
    r"(^|\s)(-ffast-math|-Ofast|-funsafe-math-optimizations)(\s|$)"
)
SIMD_TYPE_RE = re.compile(r"hwy::N_\w+::Simd<([^,<>]+),\s*(\d+)(?:ul|u)?,\s*-?\d+>")

HOT_PATTERNS = (
    "PassCplx", "RadF", "RadB", "CplxFinalize", "CplxPreprocess",
    "RealFinalize", "RealPreprocess", "RunReorder",
    "ZConvolveAccumulate", "ZConvolveNoAccu", "GatherBlocks", "SpreadBlocks",
    "SplitReal",
)

AARCH64_MEM_OPS = (
    "str", "stp", "ldr", "ldp", "stur", "ldur", "stnp", "ldnp", "st1", "ld1",
)


def control_flow(mnem: str, ops: str, arch: str) -> tuple[int | None, bool, bool]:
    """Returns (branch target, falls through, is indirect branch)."""
    match = TARGET_RE.search(ops)
    target = int(match.group(1), 16) if match else None
    if arch == "x86_64":
        if mnem.startswith("j"):
            indirect = ops.lstrip().startswith("*")
            return (None if indirect else target), not mnem.startswith("jmp"), indirect
        if mnem.startswith("ret") or mnem == "ud2":
            return None, False, False
        return None, True, False
    if mnem == "b":
        return target, False, False
    if mnem.startswith("b.") or mnem in ("cbz", "cbnz", "tbz", "tbnz"):
        return target, True, False
    if mnem == "br":
        return None, False, True
    if mnem in ("ret", "brk"):
        return None, False, False
    return None, True, False


def cycles(succ: list[list[int]]) -> list[list[int]]:
    """Strongly connected components that contain a cycle (iterative Tarjan)."""
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    found: list[list[int]] = []

    def visit(node: int) -> None:
        index[node] = low[node] = len(index)
        stack.append(node)
        on_stack.add(node)

    for root in range(len(succ)):
        if root in index:
            continue
        visit(root)
        work = [(root, iter(succ[root]))]
        while work:
            node, edges = work[-1]
            nxt = next(edges, None)
            if nxt is None:
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    component: list[int] = []
                    while not component or component[-1] != node:
                        component.append(stack.pop())
                        on_stack.discard(component[-1])
                    if len(component) > 1 or node in succ[node]:
                        found.append(component)
            elif nxt not in index:
                visit(nxt)
                work.append((nxt, iter(succ[nxt])))
            elif nxt in on_stack:
                low[node] = min(low[node], index[nxt])
    return found


def has_frame_pointer(insns: list[tuple[int, str, str]], arch: str) -> bool:
    for _, mnem, ops in insns:
        compact = ops.replace(" ", "")
        if arch == "x86_64":
            if mnem in ("mov", "movq") and compact == "%rsp,%rbp":
                return True
        elif mnem in ("mov", "add") and compact.startswith("x29,sp"):
            return True
    return False


def is_stack_traffic(mnem: str, ops: str, arch: str, frame_pointer: bool) -> bool:
    if arch == "x86_64":
        base = r"\(%(rsp|rbp)[,)]" if frame_pointer else r"\(%rsp[,)]"
        return bool(re.search(r"%[xyz]mm\d", ops) and re.search(base, ops))
    base = r"\[(sp|x29)\b" if frame_pointer else r"\[sp\b"
    return bool(
        mnem in AARCH64_MEM_OPS
        and re.search(base, ops)
        and re.search(r"(^|[\s,{])[qdsv]\d+", ops)
    )


def audit_function(name: str, insns: list[tuple[int, str, str]], arch: str) -> dict:
    addr_to_idx = {addr: i for i, (addr, _, _) in enumerate(insns)}
    succ: list[list[int]] = [[] for _ in insns]
    frame_bytes = 0
    indirect = False

    for idx, (_, mnem, ops) in enumerate(insns):
        if arch == "x86_64":
            m_sp = re.search(r"^\$0x([0-9a-fA-F]+),\s*%rsp", ops) if mnem.startswith("sub") else None
        else:
            m_sp = re.search(r"^sp,\s*sp,\s*#0x([0-9a-fA-F]+)", ops) if mnem == "sub" else None
        if m_sp:
            frame_bytes = max(frame_bytes, int(m_sp.group(1), 16))

        target, falls_through, is_indirect = control_flow(mnem, ops, arch)
        indirect = indirect or is_indirect
        if target in addr_to_idx:
            succ[idx].append(addr_to_idx[target])
        if falls_through and idx + 1 < len(insns):
            succ[idx].append(idx + 1)

    loops = cycles(succ)
    hot = sorted(i for component in loops for i in component)
    frame_pointer = has_frame_pointer(insns, arch)

    vec_spills = 0
    fma_count = 0
    vzeroupper_in_loop = 0
    calls_in_loop: list[str] = []

    for idx in hot:
        _, mnem, ops = insns[idx]
        if is_stack_traffic(mnem, ops, arch, frame_pointer):
            vec_spills += 1
        if arch == "x86_64":
            if mnem.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")):
                fma_count += 1
            if mnem == "vzeroupper":
                vzeroupper_in_loop += 1
            if mnem.startswith("call"):
                calls_in_loop.append(f"{mnem} {ops}".strip())
        else:
            if mnem in ("fmla", "fmls", "fmadd", "fmsub", "fnmadd", "fnmsub"):
                fma_count += 1
            if mnem in ("bl", "blr"):
                calls_in_loop.append(f"{mnem} {ops}".strip())

    return {
        "name": name,
        "insns": len(insns),
        "loops": len(loops),
        "hot_insns": len(hot),
        "frame_bytes": frame_bytes,
        "vec_spills": vec_spills,
        "fma_count": fma_count,
        "vzeroupper_in_loop": vzeroupper_in_loop,
        "calls_in_loop": calls_in_loop,
        "indirect_branch": indirect,
    }


def parse_disassembly(text: str) -> list[tuple[str, list[tuple[int, str, str]]]]:
    funcs: list[tuple[str, list[tuple[int, str, str]]]] = []
    for line in text.splitlines():
        m_func = FUNC_RE.match(line)
        if m_func:
            funcs.append((m_func.group(1), []))
            continue
        m_insn = INSN_RE.match(line)
        if m_insn and funcs:
            funcs[-1][1].append(
                (int(m_insn.group(1), 16), m_insn.group(2), m_insn.group(3))
            )
    return funcs


def kernel_name(symbol: str, namespace: str) -> str:
    short = symbol.split(namespace, 1)[1]
    short = SIMD_TYPE_RE.sub(r"Simd<\1,\2>", short)
    return short.split("(", 1)[0]


def within_budget(name: str, count: int, budget: dict[str, int]) -> bool:
    return count <= budget.get(name, 0)


def check_compile_commands(cc_path: Path, root: Path = REPO_ROOT) -> bool:
    """Fails closed: a missing file or no project source is a failure."""
    if not cc_path.exists():
        print(f"FAIL: {cc_path} not found, cannot verify compiler flags")
        return False
    project_dirs = [root / d for d in ("src", "tests", "bench")]
    checked = 0
    ok = True
    for entry in json.loads(cc_path.read_text(encoding="utf-8")):
        source = (Path(entry.get("directory", ".")) / entry.get("file", "")).resolve()
        if not any(source.is_relative_to(d) for d in project_dirs):
            continue
        checked += 1
        command = entry.get("command") or " ".join(entry.get("arguments", []))
        if FAST_MATH_RE.search(command):
            print(f"FAIL: forbidden fast-math flag on {source}")
            ok = False
    if checked == 0:
        print(f"FAIL: no source under {root} listed in {cc_path}")
        return False
    if ok:
        print(f"OK: no fast-math flags on {checked} project translation units")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, help="Path to libhwymypffft.a")
    ap.add_argument("--namespace", default="hwymypffft::N_NEON::", help="Target namespace filter")
    ap.add_argument("--compile-commands", default="", help="Optional compile_commands.json")
    ap.add_argument("--arch", default="aarch64", choices=["aarch64", "x86_64"])
    ap.add_argument("--budget", default="", help="Optional JSON of allowed stack operations per kernel")
    args = ap.parse_args()

    ok = True
    if args.compile_commands:
        ok = check_compile_commands(Path(args.compile_commands))

    budget: dict[str, int] = {}
    if args.budget:
        table = json.loads(Path(args.budget).read_text(encoding="utf-8"))
        budget = table.get(args.arch, {}).get(args.namespace, {})

    raw = subprocess.check_output(
        ["llvm-objdump", "-d", "--demangle", "--no-show-raw-insn", args.archive],
        text=True,
    )

    print(
        f"{'Kernel':<52} {'Loops':>5} {'HotI':>5} {'FrameB':>6} {'Stack':>5} "
        f"{'Budget':>6} {'FMA':>4} {'Calls':>5} {'VZU':>3} {'Status':>6}"
    )
    print("-" * 106)
    audited = 0
    failed = 0
    notes: list[str] = []
    seen: set[str] = set()
    for symbol, insns in parse_disassembly(raw):
        if args.namespace not in symbol:
            continue
        name = kernel_name(symbol, args.namespace)
        if not any(p in name for p in HOT_PATTERNS):
            continue
        res = audit_function(name, insns, args.arch)
        allowed = budget.get(name, 0)
        status = "PASS" if res["vec_spills"] == 0 else "BUDGET"
        if (
            not within_budget(name, res["vec_spills"], budget)
            or res["vzeroupper_in_loop"]
            or res["calls_in_loop"]
            or res["indirect_branch"]
        ):
            status = "FAIL"
            failed += 1
        elif res["vec_spills"] < allowed:
            notes.append(f"lower budget for {name}: {allowed} -> {res['vec_spills']}")
        audited += 1
        seen.add(name)
        short = name if len(name) <= 52 else name[:49] + "..."
        print(
            f"{short:<52} {res['loops']:>5} {res['hot_insns']:>5} {res['frame_bytes']:>6} "
            f"{res['vec_spills']:>5} {allowed:>6} {res['fma_count']:>4} "
            f"{len(res['calls_in_loop']):>5} {res['vzeroupper_in_loop']:>3} {status:>6}"
        )
        if res["calls_in_loop"]:
            print(f"    calls inside loop: {res['calls_in_loop']}")
        if res["indirect_branch"]:
            print("    indirect branch: loop structure cannot be verified")

    notes.extend(f"stale budget entry: {n}" for n in sorted(set(budget) - seen))
    for note in notes:
        print(f"NOTE: {note}")

    ok = ok and failed == 0 and audited > 0
    print(
        f"\nAudited {audited} hot kernels in {args.namespace}, {failed} failed "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
