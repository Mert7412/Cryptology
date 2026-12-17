"""Typed immutable data models shared across EntropyLab layers.

All dataclasses serialize cleanly to JSON-compatible dictionaries via ``to_dict()``
so domain modules remain decoupled from CLI, Web API, and reporting concerns.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class GeneratorSpec:
    """Static metadata describing a random number generator implementation."""

    id: str
    name: str
    category: str  # "TRNG", "CSPRNG", "Non-Crypto PRNG", or "Flawed / Control"
    entropy_source: str
    cryptographic: bool
    seedable: bool
    description: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TestOutcome:
    """Result of a single NIST SP 800-22 statistical test on one bit sequence."""

    test_id: str
    name: str
    nist_section: str
    p_value: float
    passed: bool
    alpha: float = 0.01
    applicable: bool = True
    sub_p_values: tuple[float, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sub_p_values"] = list(self.sub_p_values)
        return data


@dataclass(frozen=True)
class MultiSequenceOutcome:
    """Two-level NIST SP 800-22 §4.2 summary aggregated across m independent sequences."""

    test_id: str
    name: str
    nist_section: str
    num_sequences: int
    applicable_sequences: int
    pass_count: int
    pass_proportion: float
    min_proportion: float
    proportion_passed: bool
    p_value_uniformity: float
    uniformity_passed: bool
    overall_passed: bool
    histogram_bins: tuple[int, ...]
    mean_p_value: float
    min_p_value: float
    median_p_value: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["histogram_bins"] = list(self.histogram_bins)
        return data


@dataclass(frozen=True)
class EntropyDiagnostics:
    """NIST SP 800-90B health tests and empirical entropy/correlation metrics."""

    sample_bytes: int
    ones_ratio: float
    shannon_entropy_byte: float
    mcv_min_entropy_byte: float
    mcv_min_entropy_bit: float
    collision_min_entropy_bit: float
    markov_min_entropy_bit: float
    byte_chi_square: float
    byte_chi_square_p: float
    rct_passed: bool
    rct_max_run: int
    rct_cutoff: int
    apt_passed: bool
    apt_max_count: int
    apt_cutoff: int
    autocorrelation_lags: tuple[float, ...]
    byte_histogram: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["autocorrelation_lags"] = list(self.autocorrelation_lags)
        data["byte_histogram"] = list(self.byte_histogram)
        return data


@dataclass(frozen=True)
class AttackReport:
    """Structured outcome of a cryptographic randomness failure demonstration."""

    demo_id: str
    title: str
    vulnerability: str
    succeeded: bool
    elapsed_ms: float
    summary: str
    mitigation: str
    artifacts: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
