"""Non-cryptographic PRNGs and deliberately flawed/synthetic control generators.

Used as experimental baselines to contrast statistical quality against cryptographic
security:
  - ``MersenneTwisterGenerator`` (MT19937): passes standard NIST tests, yet state is
    completely cloned from 624 outputs.
  - ``XorShift32Generator``: linear over GF(2), exposing Binary Matrix Rank & Linear
    Complexity failures.
  - ``RANDULCGGenerator``: historically broken IBM RANDU LCG with severe spectral defects.
  - ``BiasedControlGenerator``: calibrated P(1)=0.51 synthetic bias to validate test power.
"""

from __future__ import annotations

import os
import struct

from entropylab.generators.base import RandomGenerator, validate_byte_count
from entropylab.models import GeneratorSpec

_MASK_32 = 0xFFFFFFFF


def _seed_to_uint32(seed: bytes | int | None, default: int) -> int:
    if seed is None:
        return int.from_bytes(os.urandom(4), "big") or default
    if isinstance(seed, bytes):
        return (int.from_bytes(seed[:4].ljust(4, b"\x01"), "big") & _MASK_32) or default
    return (int(seed) & _MASK_32) or default


class MersenneTwisterGenerator(RandomGenerator):
    """Explicit pure-Python MT19937 (Matsumoto & Nishimura, 1998)."""

    N = 624
    M = 397
    MATRIX_A = 0x9908B0DF
    UPPER_MASK = 0x80000000
    LOWER_MASK = 0x7FFFFFFF

    spec = GeneratorSpec(
        id="prng_mt19937",
        name="Mersenne Twister (MT19937)",
        category="Non-Crypto PRNG",
        entropy_source="Deterministic GF(2)-linear twisted feedback shift register",
        cryptographic=False,
        seedable=True,
        description=(
            "Standard 32-bit MT19937 PRNG. Passes most NIST SP 800-22 statistical tests "
            "yet is cryptographically broken: 624 outputs completely reveal internal state."
        ),
    )

    def __init__(self, seed: bytes | int | None = 5489) -> None:
        self._mt = [0] * self.N
        self._index = self.N
        self.reseed(seed)

    def reseed(self, seed: bytes | int | None = None) -> None:
        s = _seed_to_uint32(seed, 5489)
        mt = self._mt
        mt[0] = s
        for i in range(1, self.N):
            mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & _MASK_32
        self._index = self.N

    def _twist(self) -> None:
        mt = self._mt
        n, m, mat_a = self.N, self.M, self.MATRIX_A
        u_mask, l_mask = self.UPPER_MASK, self.LOWER_MASK
        for i in range(n):
            y = (mt[i] & u_mask) | (mt[(i + 1) % n] & l_mask)
            mt[i] = mt[(i + m) % n] ^ (y >> 1) ^ (mat_a if (y & 1) else 0)
        self._index = 0

    def next_uint32(self) -> int:
        if self._index >= self.N:
            self._twist()
        y = self._mt[self._index]
        self._index += 1
        # Standard invertible tempering transform (target of the untempering attack).
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & _MASK_32

    def next_bytes(self, num_bytes: int) -> bytes:
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""
        words = (num_bytes + 3) // 4
        out = struct.pack(f">{words}I", *(self.next_uint32() for _ in range(words)))
        return out[:num_bytes]


class XorShift32Generator(RandomGenerator):
    """Marsaglia (2003) 32-bit XorShift PRNG."""

    spec = GeneratorSpec(
        id="prng_xorshift32",
        name="XorShift32 (Marsaglia)",
        category="Non-Crypto PRNG",
        entropy_source="32-bit GF(2)-linear xorshift recurrence (period 2^32 - 1)",
        cryptographic=False,
        seedable=True,
        description=(
            "Fast 32-bit shift-register PRNG (<<13, >>17, <<5). Its small GF(2)-linear "
            "state exposes clear failures on Binary Matrix Rank and Linear Complexity."
        ),
    )

    def __init__(self, seed: bytes | int | None = 2463534242) -> None:
        self._state = 2463534242
        self.reseed(seed)

    def reseed(self, seed: bytes | int | None = None) -> None:
        self._state = _seed_to_uint32(seed, 2463534242)

    def next_uint32(self) -> int:
        x = self._state
        x ^= (x << 13) & _MASK_32
        x ^= x >> 17
        x ^= (x << 5) & _MASK_32
        self._state = x & _MASK_32
        return self._state

    def next_bytes(self, num_bytes: int) -> bytes:
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""
        words = (num_bytes + 3) // 4
        out = bytearray(words * 4)
        x = self._state
        pack_into = struct.pack_into
        for i in range(words):
            x ^= (x << 13) & _MASK_32
            x ^= x >> 17
            x ^= (x << 5) & _MASK_32
            pack_into(">I", out, i * 4, x)
        self._state = x
        return bytes(out[:num_bytes])


class RANDULCGGenerator(RandomGenerator):
    """Historically broken IBM RANDU LCG: X_{n+1} = 65539 * X_n mod 2^31."""

    MODULUS = 1 << 31
    MULTIPLIER = 65539

    spec = GeneratorSpec(
        id="prng_lcg_randu",
        name="IBM RANDU (Broken LCG)",
        category="Flawed / Control",
        entropy_source="Linear congruential recurrence X_{n+1} = 65539*X_n mod 2^31",
        cryptographic=False,
        seedable=True,
        description=(
            "Notorious 1960s LCG whose triples lie on only 15 parallel hyperplanes "
            "(X_{k+2} - 6 X_{k+1} + 9 X_k = 0 mod 2^31); emits lower 24 bits to expose "
            "classical LCG structural & low-bit weaknesses."
        ),
    )

    def __init__(self, seed: bytes | int | None = 1) -> None:
        self._state = 1
        self.reseed(seed)

    def reseed(self, seed: bytes | int | None = None) -> None:
        # RANDU requires an odd non-zero seed so period stays 2^29.
        val = _seed_to_uint32(seed, 1) & 0x7FFFFFFF
        self._state = val | 1

    def next_uint32(self) -> int:
        self._state = (self._state * self.MULTIPLIER) & 0x7FFFFFFF
        return self._state

    def next_bytes(self, num_bytes: int) -> bytes:
        """Emit 3 bytes per recurrence step (bits [23:0] of the 31-bit LCG state)."""
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""
        triples = (num_bytes + 2) // 3
        out = bytearray(triples * 3)
        x = self._state
        mult = self.MULTIPLIER
        for i in range(0, triples * 3, 3):
            x = (x * mult) & 0x7FFFFFFF
            out[i] = (x >> 16) & 0xFF
            out[i + 1] = (x >> 8) & 0xFF
            out[i + 2] = x & 0xFF
        self._state = x
        return bytes(out[:num_bytes])


class BiasedControlGenerator(RandomGenerator):
    """Calibrated synthetic fault control with configurable bit bias P(1) = p."""

    spec = GeneratorSpec(
        id="synth_biased",
        name="Biased Control (p = 0.51)",
        category="Flawed / Control",
        entropy_source="os.urandom perturbed to P(bit=1) = 0.51",
        cryptographic=False,
        seedable=False,
        description=(
            "Calibrated negative control generating independent Bernoulli(0.51) bits "
            "from os.urandom to verify NIST SP 800-22 detector sensitivity."
        ),
    )

    def __init__(self, prob_one: float = 0.51) -> None:
        if not (0.0 < prob_one < 1.0):
            raise ValueError("prob_one must be strictly between 0 and 1")
        self._prob_one = prob_one
        # Exact threshold over uniform 16-bit draws: P(u < thresh) == prob_one.
        self._threshold = int(round(prob_one * 65536))

    def next_bytes(self, num_bytes: int) -> bytes:
        validate_byte_count(num_bytes)
        if num_bytes == 0:
            return b""

        # Fast rejection-free generation: 16 random bits per output bit -> 16x raw bytes.
        raw = os.urandom(num_bytes * 16)
        thresh = self._threshold
        vals = struct.unpack(f">{num_bytes * 8}H", raw)
        out = bytearray(num_bytes)

        for byte_idx in range(num_bytes):
            base = byte_idx * 8
            out[byte_idx] = (
                ((vals[base] < thresh) << 7)
                | ((vals[base + 1] < thresh) << 6)
                | ((vals[base + 2] < thresh) << 5)
                | ((vals[base + 3] < thresh) << 4)
                | ((vals[base + 4] < thresh) << 3)
                | ((vals[base + 5] < thresh) << 2)
                | ((vals[base + 6] < thresh) << 1)
                | (vals[base + 7] < thresh)
            )
        return bytes(out)
