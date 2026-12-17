"""IEEE-754 special mathematical functions for NIST SP 800-22 & SP 800-90B tests.

Provides pure-Python implementations of ``erfc``, standard normal CDF, and the
regularized upper incomplete gamma function ``igamc(a, x)`` with full double precision.
"""

from __future__ import annotations

import math

_SQRT2 = math.sqrt(2.0)
_EPS = 1e-14
_FPMIN = 1e-300
_MAX_ITER = 1000


def erfc(x: float) -> float:
    """Complementary error function erfc(x)."""
    return math.erfc(x)


def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x)."""
    return 0.5 * math.erfc(-x / _SQRT2)


def igamc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma function Q(a, x) = Gamma(a, x) / Gamma(a).

    Uses the power series for P(a, x) when x < a + 1 and modified Lentz's
    continued fraction for Q(a, x) when x >= a + 1 (Press et al., §6.2).
    """
    if a <= 0.0:
        raise ValueError(f"igamc requires a > 0, got {a}")
    if math.isnan(x) or x < 0.0:
        return 0.0
    if x == 0.0:
        return 1.0
    if math.isinf(x):
        return 0.0

    log_prefactor = a * math.log(x) - x - math.lgamma(a)
    if log_prefactor < -745.0:
        # Underflow boundary of IEEE-754 float64: exp(log_prefactor) == 0.
        return 1.0 if x < a + 1.0 else 0.0
    prefactor = math.exp(log_prefactor)

    if x < a + 1.0:
        # Power series for P(a, x), then Q(a, x) = 1 - P(a, x).
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(_MAX_ITER):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * _EPS:
                break
        p_lower = total * prefactor
        return max(0.0, min(1.0, 1.0 - p_lower))

    # Modified Lentz's continued fraction for Q(a, x).
    b = x + 1.0 - a
    c = 1.0 / _FPMIN
    d = 1.0 / b if abs(b) > _FPMIN else 1.0 / _FPMIN
    h = d
    for i in range(1, _MAX_ITER + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = b + an / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= _EPS:
            break
    return max(0.0, min(1.0, prefactor * h))


def chi_square_p_value(chi2: float, df: float) -> float:
    """Upper-tail chi-square P-value: P(X >= chi2) = igamc(df / 2, chi2 / 2)."""
    if chi2 < 0.0:
        return 1.0
    return igamc(0.5 * df, 0.5 * chi2)
