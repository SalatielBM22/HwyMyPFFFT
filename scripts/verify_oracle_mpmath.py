#!/usr/bin/env python3
"""Verify HwyMyPFFFT outputs against >128-bit (169-bit mpmath) quantized-input oracle."""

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

mp.mp.dps = 50  # 169-bit significand precision


def verify_case(
    in_path: Path,
    out_path: Path,
    dtype: str,
    kind: str,
    direction: str,
    n: int,
    real_hermitian: bool = False,
) -> tuple[bool, dict[str, float]]:
    inp_vals = oracle_mpmath.decode_quantized(in_path.read_bytes(), dtype)  # type: ignore[arg-type]
    out_vals = oracle_mpmath.decode_quantized(out_path.read_bytes(), dtype)  # type: ignore[arg-type]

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
        # Reconstruct full Hermitian spectrum of length n from 2*(n//2 + 1) input scalars.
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
        # PFFFT real ordered layout: [DC, Nyq, Re(1), Im(1), ..., Re(N/2-1), Im(N/2-1)]
        ref_flat = [ref_spec[0].real, ref_spec[n // 2].real]
        for k in range(1, n // 2):
            ref_flat.append(ref_spec[k].real)
            ref_flat.append(ref_spec[k].imag)

    sig_sq = mp.mpf(0)
    err_sq = mp.mpf(0)
    max_abs_err = mp.mpf(0)
    max_ref_mag = mp.mpf(0)
    for got, ref in zip(out_vals, ref_flat):
        d = got - ref
        sig_sq += ref * ref
        err_sq += d * d
        ad = abs(d)
        if ad > max_abs_err:
            max_abs_err = ad
        ar = abs(ref)
        if ar > max_ref_mag:
            max_ref_mag = ar

    eps = 2.0 ** (-23) if dtype == "f32" else 2.0 ** (-52)
    rms_rel = float(mp.sqrt(err_sq / sig_sq)) if sig_sq > 0 else float(mp.sqrt(err_sq))
    snr_db = float(10 * mp.log10(sig_sq / err_sq)) if err_sq > 0 else 350.0
    max_eps = float(max_abs_err / max_ref_mag) / eps if max_ref_mag > 0 else 0.0

    # Strict acceptance bounds: f32 SNR >= 115 dB (Bluestein) / 120 dB (5-smooth),
    # f64 SNR >= 280 dB (Bluestein) / 290 dB (5-smooth) against 169-bit oracle.
    snr_min = (115.0 if real_hermitian else 120.0) if dtype == "f32" else (280.0 if real_hermitian else 290.0)
    eps_max = 64.0
    passed = (snr_db >= snr_min) and (max_eps <= eps_max)
    return passed, {"snr_db": snr_db, "rms_rel": rms_rel, "max_eps": max_eps}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 169-bit mpmath oracle verification.")
    parser.add_argument("--parity-bin", type=Path, required=True, help="Path to hwymypffft_parity binary")
    parser.add_argument("--bluestein-bin", type=Path, default=None, help="Optional path to hwymypffft_bluestein binary")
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

    if not all_ok:
        print("ORACLE VERIFICATION FAILED", file=sys.stderr)
        return 1
    print("All >128-bit (169-bit mpmath) quantized-input oracle checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
