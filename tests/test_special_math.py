"""Unit tests for IEEE-754 special mathematical functions."""

from __future__ import annotations

import math
import unittest

from entropylab.stats.special_math import chi_square_p_value, erfc, igamc, normal_cdf


class TestSpecialMath(unittest.TestCase):
    def test_igamc_analytical_identities(self) -> None:
        # Q(1, x) = exp(-x)
        for x in (0.05, 0.5, 1.0, 3.7, 15.0, 40.0):
            self.assertAlmostEqual(igamc(1.0, x), math.exp(-x), places=11)

        # Q(1/2, x) = erfc(sqrt(x))
        for x in (0.01, 0.25, 1.0, 4.0, 9.0):
            self.assertAlmostEqual(igamc(0.5, x), erfc(math.sqrt(x)), places=11)

        # Q(2, x) = (1 + x) * exp(-x)
        for x in (0.2, 1.5, 6.0, 20.0):
            self.assertAlmostEqual(igamc(2.0, x), (1.0 + x) * math.exp(-x), places=11)

        # Q(3, x) = (1 + x + x^2 / 2) * exp(-x)
        for x in (0.3, 2.5, 10.0):
            expected = (1.0 + x + 0.5 * x * x) * math.exp(-x)
            self.assertAlmostEqual(igamc(3.0, x), expected, places=11)

    def test_igamc_boundaries_and_errors(self) -> None:
        self.assertEqual(igamc(5.0, 0.0), 1.0)
        self.assertEqual(igamc(5.0, float("inf")), 0.0)
        self.assertEqual(igamc(5.0, 1e6), 0.0)
        with self.assertRaises(ValueError):
            igamc(0.0, 1.0)

    def test_normal_cdf_and_chi_square(self) -> None:
        self.assertAlmostEqual(normal_cdf(0.0), 0.5, places=12)
        self.assertAlmostEqual(normal_cdf(1.959963984540054), 0.975, places=10)
        self.assertAlmostEqual(normal_cdf(-1.959963984540054), 0.025, places=10)
        # Chi-square with df=2 equals exp(-chi2/2).
        self.assertAlmostEqual(chi_square_p_value(5.991464547107979, 2), 0.05, places=10)


if __name__ == "__main__":
    unittest.main()
