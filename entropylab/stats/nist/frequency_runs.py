"""NIST SP 800-22 Rev. 1a Tests 1–4: Frequency and Runs family.

Implements:
  - §2.1 Frequency (Monobit) Test
  - §2.2 Frequency Test within a Block
  - §2.3 Runs Test
  - §2.4 Test for the Longest Run of Ones in a Block
"""

from __future__ import annotations

import math

from entropylab.models import TestOutcome
from entropylab.stats.bitseq import BitSequence
from entropylab.stats.special_math import chi_square_p_value, erfc

_SQRT2 = math.sqrt(2.0)


def _build_byte_ones_run_lut() -> tuple[tuple[int, int, int, bool], ...]:
    """Precompute (leading_ones, max_run, trailing_ones, all_ones) for every byte."""
    lut: list[tuple[int, int, int, bool]] = []
    for byte_val in range(256):
        leading = 0
        for shift in range(7, -1, -1):
            if (byte_val >> shift) & 1:
                leading += 1
            else:
                break
        trailing = 0
        for shift in range(8):
            if (byte_val >> shift) & 1:
                trailing += 1
            else:
                break
        best = cur = 0
        for shift in range(7, -1, -1):
            if (byte_val >> shift) & 1:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        lut.append((leading, best, trailing, byte_val == 0xFF))
    return tuple(lut)


_BYTE_RUN_LUT = _build_byte_ones_run_lut()


def frequency_monobit(seq: BitSequence, alpha: float = 0.01) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.1 Frequency (Monobit) Test."""
    n = seq.n_bits
    if n < 1:
        return TestOutcome("monobit", "Frequency (Monobit)", "2.1", 0.0, False, alpha, applicable=False)

    ones = seq.as_int.bit_count()
    s_n = 2 * ones - n
    s_obs = abs(s_n) / math.sqrt(n)
    p_val = erfc(s_obs / _SQRT2)
    return TestOutcome(
        test_id="monobit",
        name="Frequency (Monobit)",
        nist_section="2.1",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"n": n, "ones": ones, "s_n": s_n, "s_obs": s_obs},
    )


def block_frequency(seq: BitSequence, block_size: int = 128, alpha: float = 0.01) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.2 Frequency Test within a Block."""
    n = seq.n_bits
    if block_size < 1 or n < block_size:
        return TestOutcome("block_frequency", "Block Frequency", "2.2", 0.0, False, alpha, applicable=False)

    num_blocks = n // block_size
    inv_m = 1.0 / block_size
    chi_sum = 0.0

    if block_size % 8 == 0:
        step = block_size // 8
        data = seq.data
        from_bytes = int.from_bytes
        for i in range(num_blocks):
            ones = from_bytes(data[i * step : (i + 1) * step], "big").bit_count()
            diff = ones * inv_m - 0.5
            chi_sum += diff * diff
    else:
        # Arbitrary non-byte-aligned block size (e.g., NIST §2.2.8 worked example M=3).
        val = seq.as_int
        mask = (1 << block_size) - 1
        usable_shift = n - num_blocks * block_size
        val >>= usable_shift
        for _ in range(num_blocks):
            ones = (val & mask).bit_count()
            diff = ones * inv_m - 0.5
            chi_sum += diff * diff
            val >>= block_size

    chi2 = 4.0 * block_size * chi_sum
    p_val = chi_square_p_value(chi2, num_blocks)
    return TestOutcome(
        test_id="block_frequency",
        name="Block Frequency",
        nist_section="2.2",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"M": block_size, "N": num_blocks, "chi2": chi2},
    )


def runs(seq: BitSequence, alpha: float = 0.01) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.3 Runs Test."""
    n = seq.n_bits
    if n < 2:
        return TestOutcome("runs", "Runs", "2.3", 0.0, False, alpha, applicable=False)

    x = seq.as_int
    ones = x.bit_count()
    pi = ones / n
    tau = 2.0 / math.sqrt(n)
    if abs(pi - 0.5) >= tau:
        # Per §2.3.4 step 2: if frequency prerequisite fails, P-value is set to 0.0.
        return TestOutcome(
            test_id="runs",
            name="Runs",
            nist_section="2.3",
            p_value=0.0,
            passed=False,
            alpha=alpha,
            details={"pi": pi, "tau": tau, "prerequisite_failed": True},
        )

    # XOR with 1-bit right shift flips a bit at every transition between adjacent bits;
    # mask off the MSB (bit n-1) since x >> 1 shifts a zero into it.
    transitions = ((x ^ (x >> 1)) & ((1 << (n - 1)) - 1)).bit_count()
    v_obs = transitions + 1

    denom = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    p_val = erfc(abs(v_obs - 2.0 * n * pi * (1.0 - pi)) / denom)
    return TestOutcome(
        test_id="runs",
        name="Runs",
        nist_section="2.3",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"pi": pi, "v_obs": v_obs},
    )


# NIST SP 800-22 Rev. 1a §2.4.4 / §3.4 parameter table: (min_n, M, K, min_v, probs)
_LONGEST_RUN_PARAMS: tuple[tuple[int, int, int, int, tuple[float, ...]], ...] = (
    (750_000, 10_000, 6, 10, (0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727)),
    (
        6_272,
        128,
        5,
        4,
        (0.1174035788, 0.242955959, 0.249363483, 0.17517706, 0.102701071, 0.112398847),
    ),
    (128, 8, 3, 1, (0.21484375, 0.3671875, 0.23046875, 0.1875)),
)


def _max_run_in_bytes(chunk: bytes) -> int:
    """Compute longest consecutive run of 1-bits inside a byte slice via LUT."""
    lut = _BYTE_RUN_LUT
    best = 0
    carry = 0
    for b in chunk:
        lead, mid, trail, all_ones = lut[b]
        if all_ones:
            carry += 8
            if carry > best:
                best = carry
        else:
            cross = carry + lead
            if cross > best:
                best = cross
            if mid > best:
                best = mid
            carry = trail
    return best


def longest_run_of_ones(seq: BitSequence, alpha: float = 0.01) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.4 Test for the Longest Run of Ones in a Block."""
    n = seq.n_bits
    params = next((row for row in _LONGEST_RUN_PARAMS if n >= row[0]), None)
    if params is None:
        return TestOutcome("longest_run", "Longest Run of Ones", "2.4", 0.0, False, alpha, applicable=False)

    _, block_size, k_deg, min_v, probs = params
    num_blocks = n // block_size
    step = block_size // 8  # All NIST table values (8, 128, 10000) are exact multiples of 8.
    data = seq.data

    counts = [0] * (k_deg + 1)
    for i in range(num_blocks):
        longest = _max_run_in_bytes(data[i * step : (i + 1) * step])
        if longest <= min_v:
            counts[0] += 1
        elif longest >= min_v + k_deg:
            counts[k_deg] += 1
        else:
            counts[longest - min_v] += 1

    chi2 = sum((counts[i] - num_blocks * probs[i]) ** 2 / (num_blocks * probs[i]) for i in range(k_deg + 1))
    p_val = chi_square_p_value(chi2, k_deg)
    return TestOutcome(
        test_id="longest_run",
        name="Longest Run of Ones",
        nist_section="2.4",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"M": block_size, "N": num_blocks, "K": k_deg, "counts": counts, "chi2": chi2},
    )
