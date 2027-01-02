#!/usr/bin/env python3
"""Unit tests for oracle_mpmath hex-float lossless parsing and R2R references."""

from __future__ import annotations

import unittest

import mpmath as mp
import oracle_mpmath


class TestOracleMpmath(unittest.TestCase):
    def test_hex_float_preserves_64bit_x87_and_113bit_quad(self) -> None:
        # 1 + 2^-63 (distinct from 1.0 in x87 64-bit, truncated to 1.0 by float.fromhex)
        lit_x87 = "0x8.000000000000001p-3"
        val_x87 = oracle_mpmath.parse_hex_float_mpf(lit_x87)
        expected_x87 = mp.mpf(1) + mp.ldexp(mp.mpf(1), -63)
        self.assertEqual(val_x87, expected_x87)
        self.assertNotEqual(val_x87, mp.mpf(1))

        # 1 + 2^-112 (distinct from 1.0 in IEEE binary128, truncated to 1.0 by float.fromhex)
        lit_quad = "0x1.0000000000000000000000000001p+0"
        val_quad = oracle_mpmath.parse_hex_float_mpf(lit_quad)
        expected_quad = mp.mpf(1) + mp.ldexp(mp.mpf(1), -112)
        self.assertEqual(val_quad, expected_quad)
        self.assertNotEqual(val_quad, mp.mpf(1))

        # Negative and zero literals
        self.assertEqual(oracle_mpmath.parse_hex_float_mpf("-0x1.8p+2"), mp.mpf(-6))
        self.assertEqual(oracle_mpmath.parse_hex_float_mpf("0x0p+0"), mp.mpf(0))

    def test_r2r_self_inverse_identities(self) -> None:
        x = [mp.mpf(1), mp.mpf(-2), mp.mpf(3), mp.mpf(0.5), mp.mpf(-1.25)]
        n = len(x)
        # DCT-IV self-inverse up to 2*n
        y = oracle_mpmath.dct_reference(x, 4)
        z = oracle_mpmath.dct_reference(y, 4)
        for a, b in zip(x, z):
            self.assertLess(abs(b - 2 * n * a), mp.mpf("1e-50"))

        # Hartley self-inverse up to n
        hy = oracle_mpmath.hartley_1d_reference(x)
        hz = oracle_mpmath.hartley_1d_reference(hy)
        for a, b in zip(x, hz):
            self.assertLess(abs(b - n * a), mp.mpf("1e-50"))


if __name__ == "__main__":
    unittest.main()
