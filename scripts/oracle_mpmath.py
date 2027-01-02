#!/usr/bin/env python3
"""199-bit mpmath quantized-input reference oracle for HwyMyPFFFT (core & ext)."""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Literal

import mpmath as mp

# 60 decimal digits (~199 bits) gives >85 bits of headroom above IEEE binary128 (113 bits).
mp.mp.dps = 60

_HEX_FLOAT_RE = re.compile(
    r"^\s*([+-]?)0[xX]([0-9a-fA-F]+)(?:\.([0-9a-fA-F]*))?[pP]([+-]?\d+)\s*$"
)


def parse_hex_float_mpf(text: str) -> mp.mpf:
    """Parse a C99 hexadecimal floating-point literal directly into mpmath.mpf.

    Never uses Python float.fromhex (which truncates to 53-bit binary64), so
    64-bit x87 extended and 113-bit binary128 long double values are preserved
    bit-for-bit.
    """
    m = _HEX_FLOAT_RE.match(text)
    if m is None:
        raise ValueError(f"Invalid C99 hex-float literal: {text!r}")
    sign, int_hex, frac_hex, exp_str = m.groups()
    frac_hex = frac_hex or ""
    mantissa = int(int_hex + frac_hex, 16)
    if mantissa == 0:
        return mp.mpf("-0.0") if sign == "-" else mp.mpf(0)
    bit_exp = int(exp_str) - 4 * len(frac_hex)
    val = mp.ldexp(mp.mpf(mantissa), bit_exp)
    return -val if sign == "-" else val


def decode_hex_floats(text: str) -> list[mp.mpf]:
    return [parse_hex_float_mpf(line) for line in text.splitlines() if line.strip()]


def decode_quantized(raw: bytes, dtype: Literal["f32", "f64"]) -> list[mp.mpf]:
    fmt = "<f" if dtype == "f32" else "<d"
    step = 4 if dtype == "f32" else 8
    if len(raw) % step != 0:
        raise ValueError(f"Buffer byte length {len(raw)} not divisible by {step}")
    return [mp.mpf(struct.unpack(fmt, raw[i : i + step])[0]) for i in range(0, len(raw), step)]


def dft_reference(samples: list[mp.mpc], sign: int = -1, scale: mp.mpf | None = None) -> list[mp.mpc]:
    n = len(samples)
    if scale is None:
        scale = mp.mpf(1)
    two_pi_over_n = mp.mpf(sign) * (mp.mpf(2) * mp.pi / mp.mpf(n))
    out: list[mp.mpc] = []
    for k in range(n):
        acc = mp.mpc(0, 0)
        for idx, x in enumerate(samples):
            theta = two_pi_over_n * mp.mpf((idx * k) % n)
            acc += x * mp.mpc(mp.cos(theta), mp.sin(theta))
        out.append(acc * scale)
    return out


def dft_2d_reference(samples: list[mp.mpc], rows: int, cols: int, sign: int = -1) -> list[mp.mpc]:
    # Separable exact 2D DFT: transform rows, then columns.
    tmp = [mp.mpc(0, 0)] * (rows * cols)
    for r in range(rows):
        row_out = dft_reference(samples[r * cols : (r + 1) * cols], sign=sign)
        tmp[r * cols : (r + 1) * cols] = row_out
    out = [mp.mpc(0, 0)] * (rows * cols)
    for c in range(cols):
        col_in = [tmp[r * cols + c] for r in range(rows)]
        col_out = dft_reference(col_in, sign=sign)
        for r in range(rows):
            out[r * cols + c] = col_out[r]
    return out


def dct_reference(samples: list[mp.mpf], dct_type: int, ortho: bool = False) -> list[mp.mpf]:
    """Exact DCT-I..IV matching pocketfft/SciPy unnormalized + ortho endpoint weights."""
    n = len(samples)
    x = list(samples)
    sqrt2 = mp.sqrt(2)
    inv_sqrt2 = mp.mpf(1) / sqrt2

    if dct_type == 1:
        if ortho:
            x[0] *= sqrt2
            x[n - 1] *= sqrt2
        out: list[mp.mpf] = []
        denom = mp.mpf(n - 1)
        for k in range(n):
            acc = x[0] + ((-1) ** k) * x[n - 1]
            for j in range(1, n - 1):
                acc += 2 * x[j] * mp.cos(mp.pi * k * j / denom)
            out.append(acc)
        if ortho:
            out[0] *= inv_sqrt2
            out[n - 1] *= inv_sqrt2
        return out

    if dct_type == 2:
        out = []
        denom = mp.mpf(2 * n)
        for k in range(n):
            acc = mp.mpf(0)
            for j in range(n):
                acc += x[j] * mp.cos(mp.pi * k * (2 * j + 1) / denom)
            out.append(2 * acc)
        if ortho:
            out[0] *= inv_sqrt2
        return out

    if dct_type == 3:
        if ortho:
            x[0] *= sqrt2
        out = []
        denom = mp.mpf(2 * n)
        for k in range(n):
            acc = x[0]
            for j in range(1, n):
                acc += 2 * x[j] * mp.cos(mp.pi * (2 * k + 1) * j / denom)
            out.append(acc)
        return out

    if dct_type == 4:
        out = []
        denom = mp.mpf(4 * n)
        for k in range(n):
            acc = mp.mpf(0)
            for j in range(n):
                acc += x[j] * mp.cos(mp.pi * (2 * k + 1) * (2 * j + 1) / denom)
            out.append(2 * acc)
        return out

    raise ValueError(f"Unsupported DCT type: {dct_type}")


def dst_reference(samples: list[mp.mpf], dst_type: int, ortho: bool = False) -> list[mp.mpf]:
    """Exact DST-I..IV matching pocketfft/SciPy unnormalized + ortho endpoint weights."""
    n = len(samples)
    x = list(samples)
    sqrt2 = mp.sqrt(2)
    inv_sqrt2 = mp.mpf(1) / sqrt2

    if dst_type == 1:
        out: list[mp.mpf] = []
        denom = mp.mpf(n + 1)
        for k in range(n):
            acc = mp.mpf(0)
            for j in range(n):
                acc += x[j] * mp.sin(mp.pi * (k + 1) * (j + 1) / denom)
            out.append(2 * acc)
        return out

    if dst_type == 2:
        out = []
        denom = mp.mpf(2 * n)
        for k in range(n):
            acc = mp.mpf(0)
            for j in range(n):
                acc += x[j] * mp.sin(mp.pi * (k + 1) * (2 * j + 1) / denom)
            out.append(2 * acc)
        if ortho:
            out[n - 1] *= inv_sqrt2
        return out

    if dst_type == 3:
        if ortho:
            x[n - 1] *= sqrt2
        out = []
        denom = mp.mpf(2 * n)
        for k in range(n):
            acc = ((-1) ** k) * x[n - 1]
            for j in range(n - 1):
                acc += 2 * x[j] * mp.sin(mp.pi * (2 * k + 1) * (j + 1) / denom)
            out.append(acc)
        return out

    if dst_type == 4:
        out = []
        denom = mp.mpf(4 * n)
        for k in range(n):
            acc = mp.mpf(0)
            for j in range(n):
                acc += x[j] * mp.sin(mp.pi * (2 * k + 1) * (2 * j + 1) / denom)
            out.append(2 * acc)
        return out

    raise ValueError(f"Unsupported DST type: {dst_type}")


def hartley_1d_reference(samples: list[mp.mpf]) -> list[mp.mpf]:
    """Exact 1D Discrete Hartley Transform: sum x_j * (cos + sin)(2*pi*k*j/N)."""
    spec = dft_reference([mp.mpc(v, 0) for v in samples], sign=-1)
    return [z.real - z.imag for z in spec]


def hartley_2d_genuine_reference(samples: list[mp.mpf], rows: int, cols: int) -> list[mp.mpf]:
    """Exact 2D genuine DHT: Re(DFT_2D(x)) - Im(DFT_2D(x))."""
    spec = dft_2d_reference([mp.mpc(v, 0) for v in samples], rows, cols, sign=-1)
    return [z.real - z.imag for z in spec]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute >128-bit DFT reference over quantized inputs.")
    parser.add_argument("--input-bin", type=Path, required=True, help="Raw little-endian IEEE 754 input bytes")
    parser.add_argument("--dtype", choices=["f32", "f64"], default="f64")
    parser.add_argument("--kind", choices=["real", "complex"], default="complex")
    parser.add_argument("--direction", choices=["forward", "backward"], default="forward")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    vals = decode_quantized(args.input_bin.read_bytes(), args.dtype)
    if args.kind == "complex":
        if len(vals) % 2 != 0:
            raise ValueError("Complex buffer must contain an even number of scalars")
        cplx = [mp.mpc(vals[2 * i], vals[2 * i + 1]) for i in range(len(vals) // 2)]
    else:
        cplx = [mp.mpc(v, 0) for v in vals]

    sign = -1 if args.direction == "forward" else 1
    spectrum = dft_reference(cplx, sign=sign)
    payload = {
        "n": len(cplx),
        "dtype": args.dtype,
        "kind": args.kind,
        "direction": args.direction,
        "real": [mp.nstr(z.real, 25) for z in spectrum],
        "imag": [mp.nstr(z.imag, 25) for z in spectrum],
    }
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
