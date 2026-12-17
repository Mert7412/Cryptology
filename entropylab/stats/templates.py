"""Programmatic aperiodic m-bit template generator for NIST SP 800-22 §2.7."""

from __future__ import annotations

from functools import lru_cache


def is_aperiodic(pattern: int, length: int) -> bool:
    """Return True iff ``pattern`` (width ``length``) has no proper prefix equal to a suffix.

    Aperiodic (borderless) templates cannot overlap themselves, guaranteeing the
    mean and variance formulas in NIST SP 800-22 Rev. 1a §2.7.
    """
    for k in range(1, length):
        prefix = pattern >> (length - k)
        suffix = pattern & ((1 << k) - 1)
        if prefix == suffix:
            return False
    return True


@lru_cache(maxsize=16)
def aperiodic_templates(m: int) -> tuple[int, ...]:
    """Return all aperiodic ``m``-bit templates in ascending integer order.

    For ``m = 9`` this generates all 148 templates matching NIST SP 800-22 Appendix B.
    """
    if m < 2 or m > 16:
        raise ValueError(f"Template length m must be in [2, 16], got {m}")
    return tuple(pat for pat in range(1 << m) if is_aperiodic(pat, m))


@lru_cache(maxsize=16)
def template_lookup_table(m: int) -> tuple[int, ...]:
    """Return a 2^m lookup table mapping each m-bit window to its template index or -1."""
    templates = aperiodic_templates(m)
    lut = [-1] * (1 << m)
    for idx, pat in enumerate(templates):
        lut[pat] = idx
    return tuple(lut)
