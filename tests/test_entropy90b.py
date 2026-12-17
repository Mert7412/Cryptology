"""Unit tests for NIST SP 800-90B health tests and entropy diagnostics."""

from __future__ import annotations

import os
import unittest

from entropylab.stats.entropy90b import analyze_entropy_90b


class TestEntropy90B(unittest.TestCase):
    def test_constant_stream_fails_health_and_zero_entropy(self) -> None:
        diag = analyze_entropy_90b(b"\x00" * 4096)
        self.assertFalse(diag.rct_passed)
        self.assertFalse(diag.apt_passed)
        self.assertAlmostEqual(diag.shannon_entropy_byte, 0.0, places=6)
        self.assertAlmostEqual(diag.mcv_min_entropy_byte, 0.0, places=6)
        self.assertAlmostEqual(diag.autocorrelation_lags[0], 1.0, places=6)

    def test_alternating_stream_negative_lag1_autocorr(self) -> None:
        diag = analyze_entropy_90b(b"\xAA" * 4096)
        self.assertFalse(diag.rct_passed)
        self.assertAlmostEqual(diag.autocorrelation_lags[0], -1.0, places=4)
        self.assertAlmostEqual(diag.autocorrelation_lags[1], 1.0, places=4)

    def test_uniform_csprng_passes_health_and_high_entropy(self) -> None:
        diag = analyze_entropy_90b(os.urandom(32_768))
        self.assertTrue(diag.rct_passed)
        self.assertTrue(diag.apt_passed)
        self.assertGreater(diag.shannon_entropy_byte, 7.98)
        self.assertGreater(diag.mcv_min_entropy_byte, 7.3)
        self.assertGreater(diag.mcv_min_entropy_bit, 0.98)
        self.assertLess(abs(diag.autocorrelation_lags[0]), 0.02)


if __name__ == "__main__":
    unittest.main()
