"""Pure-Python 3-stage CPU timing jitter TRNG pipeline.

Harvests physical nanosecond timing nondeterminism from ``time.perf_counter_ns()``
(backed by the CPU monotonic TSC clock on Linux) across a small memory/ALU probe:
  1. ``CPUJitterRawGenerator``        — Unconditioned raw delta LSBs (exposes bias/correlation).
  2. ``CPUJitterVonNeumannGenerator`` — Classic Von Neumann debiaser (removes 1st-order bias).
  3. ``CPUJitterConditionedGenerator``— NIST SP 800-90B SHA-256 cryptographic conditioner (2:1).
"""

from __future__ import annotations

import hashlib
import time

from entropylab.generators.base import RandomGenerator, validate_byte_count
from entropylab.models import GeneratorSpec


class _JitterSampler:
    """Internal physical timing-jitter collector shared by all three TRNG stages."""

    __slots__ = ("_scratch", "_idx")

    def __init__(self) -> None:
        # Small L1-sized scratch buffer creates data-dependent cache/pipeline jitter.
        self._scratch = bytearray(4096)
        self._idx = int(time.perf_counter_ns()) & 4095

    def sample_raw_bytes(self, num_bytes: int) -> bytes:
        """Collect ``num_bytes`` of raw unconditioned LSB jitter bits."""
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""

        perf_ns = time.perf_counter_ns
        scratch = self._scratch
        idx = self._idx
        out = bytearray(num_bytes)

        for byte_pos in range(num_bytes):
            acc = 0
            for _ in range(8):
                t0 = perf_ns()
                idx = (idx + 73 + scratch[idx]) & 4095
                scratch[idx] = (scratch[idx] + 17 + byte_pos) & 0xFF
                t1 = perf_ns()
                acc = (acc << 1) | ((t1 - t0) & 1)
            out[byte_pos] = acc

        self._idx = idx
        return bytes(out)

    def sample_deltas(self, count: int) -> list[int]:
        """Collect raw nanosecond timing deltas for diagnostic inspection."""
        perf_ns = time.perf_counter_ns
        scratch = self._scratch
        idx = self._idx
        deltas: list[int] = []
        for i in range(count):
            t0 = perf_ns()
            idx = (idx + 73 + scratch[idx]) & 4095
            scratch[idx] = (scratch[idx] + 17 + i) & 0xFF
            t1 = perf_ns()
            deltas.append(t1 - t0)
        self._idx = idx
        return deltas


# Precomputed Von Neumann pair extractor for every 8-bit raw byte (4 bit-pairs).
# Each pair: 01 -> emit 0, 10 -> emit 1, 00/11 -> discard.
def _build_vn_lut() -> tuple[tuple[int, int], ...]:
    table: list[tuple[int, int]] = []
    for byte_val in range(256):
        bits = 0
        count = 0
        for shift in (6, 4, 2, 0):
            pair = (byte_val >> shift) & 0b11
            if pair == 0b01:
                bits <<= 1
                count += 1
            elif pair == 0b10:
                bits = (bits << 1) | 1
                count += 1
        table.append((bits, count))
    return tuple(table)


_VN_LUT = _build_vn_lut()


class CPUJitterRawGenerator(RandomGenerator):
    """Stage 1 TRNG: Raw unconditioned LSB timing jitter."""

    spec = GeneratorSpec(
        id="trng_jitter_raw",
        name="CPU Timing Jitter (Raw)",
        category="TRNG",
        entropy_source="CPU nanosecond clock jitter (unconditioned LSB)",
        cryptographic=False,
        seedable=False,
        description=(
            "Raw physical timing-delta LSBs from perf_counter_ns() without "
            "debiasing or conditioning; demonstrates raw noise bias and correlation."
        ),
    )

    def __init__(self) -> None:
        self._sampler = _JitterSampler()

    def next_bytes(self, num_bytes: int) -> bytes:
        return self._sampler.sample_raw_bytes(num_bytes)

    def sample_deltas(self, count: int = 2000) -> list[int]:
        """Expose raw nanosecond deltas for UI and ablation diagnostics."""
        return self._sampler.sample_deltas(count)


class CPUJitterVonNeumannGenerator(RandomGenerator):
    """Stage 2 TRNG: Von Neumann debiased CPU timing jitter (no crypto hash)."""

    spec = GeneratorSpec(
        id="trng_jitter_vn",
        name="CPU Timing Jitter (Von Neumann)",
        category="TRNG",
        entropy_source="CPU nanosecond clock jitter + Von Neumann debiasing",
        cryptographic=False,
        seedable=False,
        description=(
            "Applies classic Von Neumann pair debiasing (01->0, 10->1) to raw CPU "
            "jitter; removes 1st-order bit bias while exposing throughput cost and "
            "any residual serial dependence."
        ),
    )

    def __init__(self) -> None:
        self._sampler = _JitterSampler()

    def next_bytes(self, num_bytes: int) -> bytes:
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""

        out = bytearray()
        bit_buf = 0
        bit_len = 0
        lut = _VN_LUT

        # Ideal unbiased yield is 1/4 of input bits (4x raw bytes needed).
        while len(out) < num_bytes:
            needed = max(64, (num_bytes - len(out)) * 5)
            for raw_byte in self._sampler.sample_raw_bytes(needed):
                bits, cnt = lut[raw_byte]
                if cnt:
                    bit_buf = (bit_buf << cnt) | bits
                    bit_len += cnt
                    while bit_len >= 8:
                        bit_len -= 8
                        out.append((bit_buf >> bit_len) & 0xFF)
                        bit_buf &= (1 << bit_len) - 1
                        if len(out) == num_bytes:
                            return bytes(out)
        return bytes(out)


class CPUJitterConditionedGenerator(RandomGenerator):
    """Stage 3 TRNG: NIST SP 800-90B SHA-256 conditioned CPU timing jitter."""

    spec = GeneratorSpec(
        id="trng_jitter_cond",
        name="CPU Timing Jitter (SHA-256 Cond.)",
        category="TRNG",
        entropy_source="CPU timing jitter + SHA-256 conditioner (2:1 compression)",
        cryptographic=True,
        seedable=False,
        description=(
            "Conditions raw CPU timing jitter through SHA-256 at a 2:1 input-to-output "
            "compression ratio (512 raw bits -> 256 output bits) following NIST SP 800-90B "
            "vetted conditioning principles."
        ),
    )

    def __init__(self, compression_ratio: int = 2) -> None:
        if compression_ratio < 1:
            raise ValueError("compression_ratio must be >= 1")
        self._sampler = _JitterSampler()
        self._ratio = compression_ratio
        self._block_in = 32 * compression_ratio  # 64 raw bytes -> 32 conditioned bytes

    def next_bytes(self, num_bytes: int) -> bytes:
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""

        blocks = (num_bytes + 31) // 32
        raw = self._sampler.sample_raw_bytes(blocks * self._block_in)
        out = bytearray()
        sha256 = hashlib.sha256
        step = self._block_in

        for offset in range(0, len(raw), step):
            out.extend(sha256(raw[offset : offset + step]).digest())

        return bytes(out[:num_bytes])
