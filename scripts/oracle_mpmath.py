#!/usr/bin/env python3
"""169-bit mpmath quantized-input reference oracle for HwyMyPFFFT."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Literal

import mpmath as mp

mp.mp.dps = 50  # 169-bit significand precision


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
