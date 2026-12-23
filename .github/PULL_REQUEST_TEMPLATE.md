## What and why

## Checks

- [ ] `ctest` passes (release, and ASan + UBSan)
- [ ] `python3 -m unittest discover -s scripts -p 'test_*.py'`
- [ ] `python3 scripts/check_headers.py` and `python3 scripts/sync_bench_docs.py --check`
- [ ] Kernels or flags changed: mpmath oracle and assembly audit (x86-64 AVX2, ARM64 NEON)
- [ ] Speed claimed: old and new measured on the same machine, with the A/A drift
- [ ] `CHANGELOG.md` updated if a user can see the change
- [ ] External contributor: I have read [`CLA.md`](../CLA.md) and will sign if the CLA check asks

## Measured on

<!-- CPU, compiler. Say what was not checked. -->
