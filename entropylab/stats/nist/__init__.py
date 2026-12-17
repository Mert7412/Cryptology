"""Unified registry and runner for all 15 NIST SP 800-22 Rev. 1a statistical tests."""

from __future__ import annotations

from typing import Callable

from entropylab.models import TestOutcome
from entropylab.stats.bitseq import BitSequence
from entropylab.stats.nist.frequency_runs import (
    block_frequency,
    frequency_monobit,
    longest_run_of_ones,
    runs,
)
from entropylab.stats.nist.structural import (
    berlekamp_massey_gf2,
    binary_matrix_rank,
    linear_complexity,
    maurer_universal,
    spectral_dft,
)
from entropylab.stats.nist.templates_walks import (
    approximate_entropy,
    cumulative_sums,
    non_overlapping_template_matching,
    overlapping_template_matching,
    random_excursions,
    random_excursions_variant,
    serial,
)

NISTTestFn = Callable[[BitSequence, float], TestOutcome]

# Ordered catalog of all 15 NIST SP 800-22 Rev. 1a statistical tests.
NIST_TEST_CATALOG: tuple[tuple[str, str, str, NISTTestFn], ...] = (
    ("monobit", "Frequency (Monobit)", "2.1", lambda s, a: frequency_monobit(s, alpha=a)),
    ("block_frequency", "Block Frequency", "2.2", lambda s, a: block_frequency(s, alpha=a)),
    ("runs", "Runs", "2.3", lambda s, a: runs(s, alpha=a)),
    ("longest_run", "Longest Run of Ones", "2.4", lambda s, a: longest_run_of_ones(s, alpha=a)),
    ("matrix_rank", "Binary Matrix Rank", "2.5", lambda s, a: binary_matrix_rank(s, alpha=a)),
    ("spectral", "Discrete Fourier Transform", "2.6", lambda s, a: spectral_dft(s, alpha=a)),
    (
        "non_overlapping_template",
        "Non-overlapping Template",
        "2.7",
        lambda s, a: non_overlapping_template_matching(s, alpha=a),
    ),
    (
        "overlapping_template",
        "Overlapping Template",
        "2.8",
        lambda s, a: overlapping_template_matching(s, alpha=a),
    ),
    ("maurer_universal", "Maurer's Universal", "2.9", lambda s, a: maurer_universal(s, alpha=a)),
    ("linear_complexity", "Linear Complexity", "2.10", lambda s, a: linear_complexity(s, alpha=a)),
    ("serial", "Serial", "2.11", lambda s, a: serial(s, alpha=a)),
    ("approximate_entropy", "Approximate Entropy", "2.12", lambda s, a: approximate_entropy(s, alpha=a)),
    ("cumulative_sums", "Cumulative Sums", "2.13", lambda s, a: cumulative_sums(s, alpha=a)),
    ("random_excursions", "Random Excursions", "2.14", lambda s, a: random_excursions(s, alpha=a)),
    (
        "random_excursions_variant",
        "Random Excursions Variant",
        "2.15",
        lambda s, a: random_excursions_variant(s, alpha=a),
    ),
)


def run_all_nist_tests(
    seq: BitSequence,
    alpha: float = 0.01,
    test_ids: tuple[str, ...] | None = None,
) -> list[TestOutcome]:
    """Execute all 15 (or a selected subset of) NIST SP 800-22 tests on one sequence."""
    selected = set(test_ids) if test_ids is not None else None
    outcomes: list[TestOutcome] = []
    for tid, _, _, fn in NIST_TEST_CATALOG:
        if selected is None or tid in selected:
            outcomes.append(fn(seq, alpha))
    return outcomes


__all__ = [
    "NIST_TEST_CATALOG",
    "run_all_nist_tests",
    "frequency_monobit",
    "block_frequency",
    "runs",
    "longest_run_of_ones",
    "binary_matrix_rank",
    "spectral_dft",
    "non_overlapping_template_matching",
    "overlapping_template_matching",
    "maurer_universal",
    "linear_complexity",
    "berlekamp_massey_gf2",
    "serial",
    "approximate_entropy",
    "cumulative_sums",
    "random_excursions",
    "random_excursions_variant",
]
