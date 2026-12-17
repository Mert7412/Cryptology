"""MT19937 state recovery via exact inverse tempering (624-output cloning attack).

Directly demonstrates the central cryptology theorem: passing statistical tests
(NIST SP 800-22) is necessary but NOT sufficient for cryptographic security.
"""

from __future__ import annotations

import struct
import time

from entropylab.generators.non_crypto import MersenneTwisterGenerator
from entropylab.models import AttackReport

_MASK_32 = 0xFFFFFFFF


def _untemper_right(y: int, shift: int) -> int:
    """Invert ``y = x ^ (x >> shift)`` on a 32-bit unsigned integer."""
    x = y
    pos = shift
    while pos < 32:
        x = y ^ (x >> shift)
        pos += shift
    return x & _MASK_32


def _untemper_left(y: int, shift: int, mask: int) -> int:
    """Invert ``y = x ^ ((x << shift) & mask)`` on a 32-bit unsigned integer."""
    x = y
    pos = shift
    while pos < 32:
        x = y ^ ((x << shift) & mask)
        pos += shift
    return x & _MASK_32


def untemper_mt19937(y: int) -> int:
    """Invert all four MT19937 tempering steps to recover the raw internal state word."""
    y = _untemper_right(y, 18)
    y = _untemper_left(y, 15, 0xEFC60000)
    y = _untemper_left(y, 7, 0x9D2C5680)
    y = _untemper_right(y, 11)
    return y & _MASK_32


def clone_mt19937(observed_outputs: list[int]) -> MersenneTwisterGenerator:
    """Clone an MT19937 instance from exactly 624 consecutive 32-bit outputs."""
    if len(observed_outputs) != MersenneTwisterGenerator.N:
        raise ValueError(f"Exactly {MersenneTwisterGenerator.N} consecutive outputs are required")
    clone = MersenneTwisterGenerator(seed=0)
    clone._mt = [untemper_mt19937(val) for val in observed_outputs]  # noqa: SLF001
    clone._index = MersenneTwisterGenerator.N  # noqa: SLF001
    return clone


def run_mt19937_state_demo(seed: int = 20260409) -> AttackReport:
    """Observe 624 MT19937 outputs, clone internal state, and predict future AES keys/IVs."""
    t0 = time.perf_counter()

    victim = MersenneTwisterGenerator(seed=seed)
    # Victim emits 624 public 32-bit values (e.g., request IDs, challenge tokens, shuffle seeds).
    observed = [victim.next_uint32() for _ in range(624)]

    # Attacker untempers the 624 observed outputs to reconstruct the full 19,968-bit state.
    attacker_clone = clone_mt19937(observed)

    # Victim now generates a "secret" 256-bit AES key and 96-bit GCM nonce from MT19937.
    victim_aes_key = victim.next_bytes(32)
    victim_iv = victim.next_bytes(12)
    victim_next_words = [victim.next_uint32() for _ in range(10)]

    # Attacker predicts all future secret material with zero knowledge of the original seed.
    predicted_aes_key = attacker_clone.next_bytes(32)
    predicted_iv = attacker_clone.next_bytes(12)
    predicted_next_words = [attacker_clone.next_uint32() for _ in range(10)]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    succeeded = (
        predicted_aes_key == victim_aes_key
        and predicted_iv == victim_iv
        and predicted_next_words == victim_next_words
    )

    return AttackReport(
        demo_id="mt19937_state_attack",
        title="MT19937 State Cloning vs. Statistical Randomness Paradox",
        vulnerability=(
            "MT19937's tempering function is bijective and its twist recurrence is GF(2)-linear; "
            "624 observed 32-bit outputs allow complete state reconstruction."
        ),
        succeeded=succeeded,
        elapsed_ms=elapsed_ms,
        summary=(
            "Untempered 624 consecutive MT19937 outputs, cloned the 19,968-bit internal state, "
            "and predicted subsequent 256-bit AES keys and 96-bit IVs with 100% accuracy."
        ),
        mitigation=(
            "Never use Python's random module (MT19937) for keys, tokens, salts, nonces, or IVs; "
            "always use the secrets module / os.urandom or a NIST SP 800-90A CSPRNG."
        ),
        artifacts={
            "observed_outputs_count": len(observed),
            "observed_sample_hex": struct.pack(">4I", *observed[:4]).hex(),
            "victim_aes256_key_hex": victim_aes_key.hex(),
            "predicted_aes256_key_hex": predicted_aes_key.hex(),
            "victim_iv96_hex": victim_iv.hex(),
            "predicted_iv96_hex": predicted_iv.hex(),
            "key_exact_match": predicted_aes_key == victim_aes_key,
            "iv_exact_match": predicted_iv == victim_iv,
            "future_words_matched": sum(
                1 for a, b in zip(victim_next_words, predicted_next_words, strict=True) if a == b
            ),
            "future_words_total": len(victim_next_words),
        },
    )
