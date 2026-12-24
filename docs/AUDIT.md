# Assembly audit (Gate 4)

`scripts/audit_asm.py` disassembles `libhwymypffft.a`, builds a control-flow graph for each hot kernel of one Highway target and inspects only the instructions that lie on a cycle.

| Check inside loops | Allowed |
| :--- | :--- |
| Vector-register stack traffic (spill, reload, folded stack operand) | Budget per kernel, default 0 |
| `vzeroupper` | 0 |
| Function calls | 0 |
| Indirect branches (anywhere in the kernel) | 0: loop structure cannot be verified |

It also fails on `-ffast-math`, `-Ofast` or `-funsafe-math-optimizations` in project sources, and fails closed if the compile database is missing or lists none of them.

## Stack budget

`scripts/spill_budget.json` maps `arch -> namespace -> kernel -> maximum instructions`. It is a ratchet:

- A kernel that is not listed must have zero.
- Exceeding an entry fails. Going below it prints `NOTE: lower budget`, so tighten the entry.
- Counts depend on compiler version and flags. CI pins the runner image (`ubuntu-26.04`); other toolchains may report different numbers.
- Raising an entry requires a reason and a measurement in the pull request.

Current x86-64 AVX2 entries, taken from the CI toolchain (Clang 21.1.8). Clang 20 emits one instruction fewer in `RealFinalize` (69 instead of 70) and two fewer in `CplxFinalizeSplit`, and passes with a `NOTE`; Clang 18.1.3 exceeds the budget in ten kernels:

| Kernels | Why |
| :--- | :--- |
| `Cplx/Real` `Finalize/Preprocess`, 8 lanes | 8 complex vectors are 16 live YMM registers before the twiddle multiply and DFT-8, which is the whole AVX2 register file |
| `CplxFinalizeSplit`, 8 lanes | The body of `CplxFinalize`, inlined a second time for long transforms that run block by block; same 16 live registers, plus two stack operations for the cursor (74 on Clang 21.1.8, 72 on Clang 20) |
| `PassCplx8` | 16 live inputs plus temporaries; folding the second broadcast constant did not reduce the count. The variant that also writes the interleaved output (`<1, true, ...>`, the last backward pass) has 6 in `float` and 10 in `double`: it replaces a sweep of its own, which made backward `double` 8 to 14% faster and left `float` unchanged (one x86-64 Xeon, AVX2) |

Moving this traffic into the finalize tile (`tile_scratch`, reached through a pointer) would hide it from the audit without removing it. Do not count that as a fix.

## Blind spots

- A stack address materialized into a general-purpose register and then dereferenced is not recognized.
- Only the namespace given on the command line is audited. CI audits `N_AVX2` on x86-64 and `N_NEON`, `N_NEON_WITHOUT_AES` and `N_NEON_BF16` on ARM64.
- SSE2, SSE4 and AVX-512 builds have stack traffic in a few kernels (Clang 20: `PassCplx8` and `RadB5` on SSE; on AVX-512 the `float` 16-lane `RealFinalize`, `CplxFinalize`, `RealPreprocess` and `CplxPreprocess`, with 30 to 140 vector stack instructions in their loops and frames of 1.4 to 3.8 KB). They are not gated.
- The AVX-512 spills came in with the register transposes and the dedicated 16-point DFT. They were accepted because the kernels are faster with them (measurements in pull request #6).
- SVE targets are not audited.

## Tests

```bash
python3 -m unittest discover -s scripts -p 'test_*.py'
```
