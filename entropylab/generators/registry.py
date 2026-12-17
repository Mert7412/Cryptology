"""Open/closed registry mapping generator IDs to constructors and metadata."""

from __future__ import annotations

from typing import Callable

from entropylab.generators.base import RandomGenerator
from entropylab.generators.csprng import (
    CTRDRBGAES256Generator,
    ChaCha20CSPRNGGenerator,
    HMACDRBGSHA256Generator,
    HashDRBGSHA256Generator,
    OSCSPRNGGenerator,
)
from entropylab.generators.non_crypto import (
    BiasedControlGenerator,
    MersenneTwisterGenerator,
    RANDULCGGenerator,
    XorShift32Generator,
)
from entropylab.generators.trng import (
    CPUJitterConditionedGenerator,
    CPUJitterRawGenerator,
    CPUJitterVonNeumannGenerator,
)
from entropylab.models import GeneratorSpec

GeneratorFactory = Callable[[bytes | int | None], RandomGenerator]


class GeneratorRegistry:
    """Central catalog of all registered random number generators."""

    def __init__(self) -> None:
        self._specs: dict[str, GeneratorSpec] = {}
        self._factories: dict[str, GeneratorFactory] = {}

    def register(self, cls: type[RandomGenerator]) -> None:
        """Register a ``RandomGenerator`` subclass by its ``spec.id``."""
        spec = cls.spec
        if spec.seedable:
            factory: GeneratorFactory = lambda seed, _c=cls: _c(seed=seed)  # type: ignore[call-arg]
        else:
            factory = lambda _seed, _c=cls: _c()
        self._specs[spec.id] = spec
        self._factories[spec.id] = factory

    def list_specs(self) -> list[GeneratorSpec]:
        """Return metadata for all registered generators in registration order."""
        return list(self._specs.values())

    def ids(self) -> list[str]:
        """Return ordered generator identifiers."""
        return list(self._specs.keys())

    def get_spec(self, generator_id: str) -> GeneratorSpec:
        if generator_id not in self._specs:
            raise KeyError(f"Unknown generator '{generator_id}'. Available: {', '.join(self._specs)}")
        return self._specs[generator_id]

    def create(self, generator_id: str, seed: bytes | int | None = None) -> RandomGenerator:
        """Instantiate a generator by ID, forwarding ``seed`` when supported."""
        if generator_id not in self._factories:
            raise KeyError(f"Unknown generator '{generator_id}'. Available: {', '.join(self._specs)}")
        return self._factories[generator_id](seed)


def _build_default_registry() -> GeneratorRegistry:
    reg = GeneratorRegistry()
    for cls in (
        # Stage 1-3 Physical CPU Timing Jitter TRNG Pipeline
        CPUJitterRawGenerator,
        CPUJitterVonNeumannGenerator,
        CPUJitterConditionedGenerator,
        # Cryptographically Secure PRNGs (OS + All 3 NIST SP 800-90A DRBGs + ChaCha20)
        OSCSPRNGGenerator,
        HashDRBGSHA256Generator,
        HMACDRBGSHA256Generator,
        CTRDRBGAES256Generator,
        ChaCha20CSPRNGGenerator,
        # Non-Cryptographic PRNGs
        MersenneTwisterGenerator,
        XorShift32Generator,
        # Historically Broken & Synthetic Controls
        RANDULCGGenerator,
        BiasedControlGenerator,
    ):
        reg.register(cls)
    return reg


REGISTRY = _build_default_registry()
