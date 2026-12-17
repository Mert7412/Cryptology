"""Statistical randomness testing package (NIST SP 800-22 Rev. 1a & SP 800-90B)."""

from __future__ import annotations

from entropylab.stats.bitseq import BitSequence
from entropylab.stats.entropy90b import analyze_entropy_90b
from entropylab.stats.nist import NIST_TEST_CATALOG, run_all_nist_tests
from entropylab.stats.special_math import chi_square_p_value, erfc, igamc, normal_cdf
from entropylab.stats.suite import aggregate_two_level, evaluate_generator_nist

__all__ = [
    "BitSequence",
    "NIST_TEST_CATALOG",
    "analyze_entropy_90b",
    "aggregate_two_level",
    "evaluate_generator_nist",
    "run_all_nist_tests",
    "chi_square_p_value",
    "erfc",
    "igamc",
    "normal_cdf",
]
