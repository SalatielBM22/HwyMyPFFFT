#!/usr/bin/env python3
"""Verify HwyMyPFFFT (core, Bluestein, and ext) against 199-bit mpmath oracle."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_mpmath  # noqa: E402

mp.mp.dps = 60  # 199-bit significand precision (>85 bits above binary128)


def _precision_bounds(dtype: str, ld_digits: int, relaxed: bool = False) -> tuple[mp.mpf, float, float]:
    """Return (machine_eps, min_snr_db, max_eps_ratio) parameterized by mantissa digits."""
    if dtype == "f32":
        return mp.mpf(2) ** (-23), (115.0 if relaxed else 120.0), 64.0
    if dtype == "f64":
        return mp.mpf(2) ** (-52), (280.0 if relaxed else 290.0), 64.0
    # long double parameterized by std::numeric_limits<long double>::digits (53, 64, 113).
    eps = mp.mpf(2) ** (-(ld_digits - 1))
    if ld_digits <= 53:
        snr_min = 280.0
    elif ld_digits <= 64:
        snr_min = 345.0
    else:
        snr_min = 630.0
    return eps, snr_min, 64.0


def _score_vectors(
    got_vals: list[mp.mpf],
    ref_vals: list[mp.mpf],
    dtype: str,
    ld_digits: int,
    relaxed: bool = False,
) -> tuple[bool, dict[str, float]]:
    if len(got_vals) != len(ref_vals):
        raise ValueError(f"Length mismatch: got {len(got_vals)} vs ref {len(ref_vals)}")
    sig_sq = mp.mpf(0)
    err_sq = mp.mpf(0)
    max_abs_err = mp.mpf(0)
    max_ref_mag = mp.mpf(0)
    for got, ref in zip(got_vals, ref_vals):
        d = got - ref
        sig_sq += ref * ref
        err_sq += d * d
        ad = abs(d)
        if ad > max_abs_err:
            max_abs_err = ad
        ar = abs(ref)
        if ar > max_ref_mag:
            max_ref_mag = ar

    eps, snr_min, eps_max = _precision_bounds(dtype, ld_digits, relaxed=relaxed)
    rms_rel = float(mp.sqrt(err_sq / sig_sq)) if sig_sq > 0 else float(mp.sqrt(err_sq))
    snr_db = float(10 * mp.log10(sig_sq / err_sq)) if err_sq > 0 else 750.0
    max_eps = float((max_abs_err / max_ref_mag) / eps) if max_ref_mag > 0 else 0.0
    rel_l2_eps = float((mp.sqrt(err_sq / sig_sq) / eps)) if sig_sq > 0 else 0.0
    passed = (snr_db >= snr_min) and (max_eps <= eps_max)
    return passed, {
        "snr_db": snr_db,
        "rms_rel": rms_rel,
        "max_eps": max_eps,
        "rel_l2_eps": rel_l2_eps,
    }


def _load_vec(path: Path, dtype: str) -> list[mp.mpf]:
    if dtype == "ld":
        return oracle_mpmath.decode_hex_floats(path.read_text(encoding="utf-8"))
    return oracle_mpmath.decode_quantized(path.read_bytes(), dtype)  # type: ignore[arg-type]


def verify_case(
    in_path: Path,
    out_path: Path,
    dtype: str,
    kind: str,
    direction: str,
    n: int,
    real_hermitian: bool = False,
) -> tuple[bool, dict[str, float]]:
    inp_vals = _load_vec(in_path, dtype)
    out_vals = _load_vec(out_path, dtype)

    if kind == "complex":
        cplx_in = [mp.mpc(inp_vals[2 * i], inp_vals[2 * i + 1]) for i in range(n)]
        sign = -1 if direction == "forward" else 1
        ref_spec = oracle_mpmath.dft_reference(cplx_in, sign=sign)
        ref_flat: list[mp.mpf] = []
        for z in ref_spec:
            ref_flat.append(z.real)
            ref_flat.append(z.imag)
    elif real_hermitian and direction == "forward":
        cplx_in = [mp.mpc(v, 0) for v in inp_vals]
        ref_spec = oracle_mpmath.dft_reference(cplx_in, sign=-1)
        ref_flat = []
        for k in range(n // 2 + 1):
            ref_flat.append(ref_spec[k].real)
            ref_flat.append(ref_spec[k].imag)
    elif real_hermitian and direction == "backward":
        cplx_in = [mp.mpc(0, 0)] * n
        cplx_in[0] = mp.mpc(inp_vals[0], 0)
        for k in range(1, n // 2 + 1):
            re_k = inp_vals[2 * k]
            im_k = mp.mpf(0) if (n % 2 == 0 and k == n // 2) else inp_vals[2 * k + 1]
            cplx_in[k] = mp.mpc(re_k, im_k)
            if k != n - k:
                cplx_in[n - k] = mp.mpc(re_k, -im_k)
        ref_time = oracle_mpmath.dft_reference(cplx_in, sign=1)
        ref_flat = [z.real for z in ref_time]
    else:
        cplx_in = [mp.mpc(v, 0) for v in inp_vals]
        ref_spec = oracle_mpmath.dft_reference(cplx_in, sign=-1)
        ref_flat = [ref_spec[0].real, ref_spec[n // 2].real]
        for k in range(1, n // 2):
            ref_flat.append(ref_spec[k].real)
            ref_flat.append(ref_spec[k].imag)

    return _score_vectors(out_vals, ref_flat, dtype, ld_digits=64, relaxed=real_hermitian)


def verify_ext_suite(ext_bin: Path, dump_dir: Path) -> bool:
    subprocess.run([str(ext_bin), "--dump-oracle-dir", str(dump_dir)], check=True)
    ld_digits = int((dump_dir / "ld_digits.txt").read_text(encoding="utf-8").strip())
    print(f"-- HwyMyPFFFT::ext (ND, DCT/DST I-IV, Hartley, long double={ld_digits}b) --")
    all_ok = True

    def report(dtype: str, label: str, sz: str, ok: bool, m: dict[str, float]) -> None:
        nonlocal all_ok
        status = "PASS" if ok else "FAIL"
        print(
            f"{dtype:5s} {label:11s} {sz:7s} "
            f"{m['snr_db']:9.2f} {m['rms_rel']:11.3e} {m['max_eps']:9.2f} {status}"
        )
        if not ok:
            all_ok = False

    for dtype in ("f32", "f64", "ld"):
        suf = ".hex" if dtype == "ld" else ".bin"
        # 1. ND 2D c2c
        for r, c in ((16, 7), (32, 16)):
            stem = f"ext_{dtype}_c2c2d_{r}x{c}"
            inp = _load_vec(dump_dir / f"{stem}_in{suf}", dtype)
            out = _load_vec(dump_dir / f"{stem}_out{suf}", dtype)
            cplx = [mp.mpc(inp[2 * i], inp[2 * i + 1]) for i in range(r * c)]
            ref = oracle_mpmath.dft_2d_reference(cplx, r, c, sign=-1)
            ref_flat = [v for z in ref for v in (z.real, z.imag)]
            ok, m = _score_vectors(out, ref_flat, dtype, ld_digits, relaxed=True)
            report(dtype, "c2c2d", f"{r}x{c}", ok, m)

        # 2. ND 2D r2c
        for r, c in ((17, 32), (7, 11)):
            stem = f"ext_{dtype}_r2c2d_{r}x{c}"
            inp = _load_vec(dump_dir / f"{stem}_in{suf}", dtype)
            out = _load_vec(dump_dir / f"{stem}_out{suf}", dtype)
            ref_full = oracle_mpmath.dft_2d_reference([mp.mpc(v, 0) for v in inp], r, c, sign=-1)
            hc = c // 2 + 1
            ref_flat = []
            for rr in range(r):
                for cc in range(hc):
                    z = ref_full[rr * c + cc]
                    ref_flat.append(z.real)
                    ref_flat.append(z.imag)
            ok, m = _score_vectors(out, ref_flat, dtype, ld_digits, relaxed=True)
            report(dtype, "r2c2d", f"{r}x{c}", ok, m)

        # 3. DCT/DST I-IV (Frigo & Johnson 2005 §VIII-B O(sqrt(log N)) L2 error bound)
        for n in (8, 17, 32, 64, 127):
            l2_eps_limit = 8.0 * math.sqrt(math.log2(max(n, 2)))
            for t in (1, 2, 3, 4):
                for ortho in (False, True):
                    tag_o = "ortho" if ortho else "raw"
                    sd = f"ext_{dtype}_dct{t}_{tag_o}_{n}"
                    inp = _load_vec(dump_dir / f"{sd}_in{suf}", dtype)
                    out = _load_vec(dump_dir / f"{sd}_out{suf}", dtype)
                    ref = oracle_mpmath.dct_reference(inp, t, ortho=ortho)
                    ok, m = _score_vectors(out, ref, dtype, ld_digits, relaxed=True)
                    ok = ok and (m["rel_l2_eps"] <= l2_eps_limit)
                    report(dtype, f"dct{t}-{tag_o[0]}", str(n), ok, m)

                    ss = f"ext_{dtype}_dst{t}_{tag_o}_{n}"
                    inp = _load_vec(dump_dir / f"{ss}_in{suf}", dtype)
                    out = _load_vec(dump_dir / f"{ss}_out{suf}", dtype)
                    ref = oracle_mpmath.dst_reference(inp, t, ortho=ortho)
                    ok, m = _score_vectors(out, ref, dtype, ld_digits, relaxed=True)
                    ok = ok and (m["rel_l2_eps"] <= l2_eps_limit)
                    report(dtype, f"dst{t}-{tag_o[0]}", str(n), ok, m)

        # 4. Hartley 1D & 2D genuine
        for n in (17, 64, 97):
            sh = f"ext_{dtype}_hartley1d_{n}"
            inp = _load_vec(dump_dir / f"{sh}_in{suf}", dtype)
            out = _load_vec(dump_dir / f"{sh}_out{suf}", dtype)
            ref = oracle_mpmath.hartley_1d_reference(inp)
            ok, m = _score_vectors(out, ref, dtype, ld_digits, relaxed=True)
            report(dtype, "hartley1d", str(n), ok, m)

        sh2 = f"ext_{dtype}_hartley2d_7x11"
        inp = _load_vec(dump_dir / f"{sh2}_in{suf}", dtype)
        out = _load_vec(dump_dir / f"{sh2}_out{suf}", dtype)
        ref = oracle_mpmath.hartley_2d_genuine_reference(inp, 7, 11)
        ok, m = _score_vectors(out, ref, dtype, ld_digits, relaxed=True)
        report(dtype, "hartley2d", "7x11", ok, m)

    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Run >128-bit (199-bit mpmath) oracle verification.")
    parser.add_argument("--parity-bin", type=Path, required=True, help="Path to hwymypffft_parity binary")
    parser.add_argument("--bluestein-bin", type=Path, default=None, help="Optional path to hwymypffft_bluestein binary")
    parser.add_argument("--ext-bin", type=Path, default=None, help="Optional path to hwymypffft_ext_tests binary")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="hwymypffft_oracle_") as tmp:
        dump_dir = Path(tmp)
        subprocess.run([str(args.parity_bin), "--dump-oracle-dir", str(dump_dir)], check=True)

        all_ok = True
        print(f"{'dtype':5s} {'kind':7s} {'dir':4s} {'N':5s} {'SNR_dB':9s} {'rms_rel':11s} {'max_eps':9s} {'status'}")
        for dtype in ("f32", "f64"):
            for kind, direction in (("complex", "forward"), ("complex", "backward"), ("real", "forward")):
                dir_tag = "fwd" if direction == "forward" else "bwd"
                sizes = (16, 48) if kind == "complex" else ()
                for n in sizes + (32, 64, 96, 128, 160, 256):
                    stem = f"{dtype}_{kind}_{dir_tag}_{n}"
                    in_p = dump_dir / f"{stem}_in.bin"
                    out_p = dump_dir / f"{stem}_out.bin"
                    ok, m = verify_case(in_p, out_p, dtype, kind, direction, n)
                    status = "PASS" if ok else "FAIL"
                    print(
                        f"{dtype:5s} {kind:7s} {dir_tag:4s} {n:5d} "
                        f"{m['snr_db']:9.2f} {m['rms_rel']:11.3e} {m['max_eps']:9.2f} {status}"
                    )
                    if not ok:
                        all_ok = False

        if args.bluestein_bin is not None:
            subprocess.run([str(args.bluestein_bin), "--dump-oracle-dir", str(dump_dir)], check=True)
            print("-- GeneralPlan<T> (Bluestein / Smooth x Prime / Hermitian R2C-C2R) --")
            for dtype in ("f32", "f64"):
                for direction in ("forward", "backward"):
                    dir_tag = "fwd" if direction == "forward" else "bwd"
                    for n in (17, 97, 112, 257, 352, 624):
                        stem = f"bluestein_{dtype}_complex_{dir_tag}_{n}"
                        ok, m = verify_case(
                            dump_dir / f"{stem}_in.bin",
                            dump_dir / f"{stem}_out.bin",
                            dtype, "complex", direction, n, real_hermitian=True,
                        )
                        status = "PASS" if ok else "FAIL"
                        print(
                            f"{dtype:5s} {'cplx-g':7s} {dir_tag:4s} {n:5d} "
                            f"{m['snr_db']:9.2f} {m['rms_rel']:11.3e} {m['max_eps']:9.2f} {status}"
                        )
                        if not ok:
                            all_ok = False
                    for n in (19, 70, 96, 112, 127, 224, 352, 624):
                        stem = f"bluestein_{dtype}_real_{dir_tag}_{n}"
                        ok, m = verify_case(
                            dump_dir / f"{stem}_in.bin",
                            dump_dir / f"{stem}_out.bin",
                            dtype, "real", direction, n, real_hermitian=True,
                        )
                        status = "PASS" if ok else "FAIL"
                        print(
                            f"{dtype:5s} {'real-g':7s} {dir_tag:4s} {n:5d} "
                            f"{m['snr_db']:9.2f} {m['rms_rel']:11.3e} {m['max_eps']:9.2f} {status}"
                        )
                        if not ok:
                            all_ok = False

        if args.ext_bin is not None:
            if not verify_ext_suite(args.ext_bin, dump_dir):
                all_ok = False

    if not all_ok:
        print("ORACLE VERIFICATION FAILED", file=sys.stderr)
        return 1
    print("All >128-bit (199-bit mpmath) quantized-input oracle checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
