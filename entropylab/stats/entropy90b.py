"""NIST SP 800-90B continuous health tests and empirical entropy diagnostics.

Implements:
  - §4.4.1 Repetition Count Test (RCT)
  - §4.4.2 Adaptive Proportion Test (APT)
  - Byte Shannon entropy & byte uniformity chi-square (df=255)
  - §6.3.1 Most Common Value (MCV) min-entropy (byte and binary)
  - §6.3.2 Binary Collision min-entropy estimator
  - §6.3.3 Binary Markov min-entropy estimator
  - Lag-k bit autocorrelation (k = 1..max_lag)
"""

from __future__ import annotations

import math

from entropylab.models import EntropyDiagnostics
from entropylab.stats.special_math import chi_square_p_value

_Z_99 = 2.5758293035489004  # 99.5th percentile of N(0, 1) used in SP 800-90B confidence bounds.


def _apt_binomial_cutoff(window: int, p: float, alpha: float = 2.0**-20) -> int:
    """Compute exact smallest cutoff C where P(1 + Bin(W-1, p) >= C) <= alpha."""
    n = window - 1
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lgamma_n1 = math.lgamma(n + 1)

    # Accumulate upper tail from k = n down until tail probability exceeds alpha.
    tail = 0.0
    cutoff = window
    for k in range(n, -1, -1):
        log_pmf = lgamma_n1 - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q
        pmf = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
        if tail + pmf > alpha:
            cutoff = k + 2  # +1 for first symbol in window, +1 since k itself broke alpha
            break
        tail += pmf
    return min(window, cutoff)


def repetition_count_test(data: bytes, target_min_entropy_byte: float = 4.0) -> tuple[bool, int, int]:
    """NIST SP 800-90B §4.4.1 Repetition Count Test on byte samples."""
    if not data:
        return True, 0, 1
    cutoff = 1 + math.ceil(20.0 / target_min_entropy_byte)
    max_run = cur_run = 1
    prev = data[0]
    for b in data[1:]:
        if b == prev:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            prev = b
            cur_run = 1
    return max_run < cutoff, max_run, cutoff


def adaptive_proportion_test(
    data: bytes,
    window: int = 512,
    target_min_entropy_byte: float = 4.0,
) -> tuple[bool, int, int]:
    """NIST SP 800-90B §4.4.2 Adaptive Proportion Test over non-overlapping windows."""
    p = 2.0 ** (-target_min_entropy_byte)
    cutoff = _apt_binomial_cutoff(window, p)
    if len(data) < window:
        return True, 0, cutoff

    max_count = 0
    for start in range(0, len(data) - window + 1, window):
        chunk = data[start : start + window]
        cnt = chunk.count(chunk[0])
        if cnt > max_count:
            max_count = cnt
    return max_count < cutoff, max_count, cutoff


def _mcv_min_entropy(max_count: int, total: int, max_bits: float) -> float:
    """NIST SP 800-90B §6.3.1 Most Common Value conservative min-entropy."""
    if total <= 1:
        return 0.0
    p_hat = max_count / total
    p_u = min(1.0, p_hat + _Z_99 * math.sqrt(p_hat * (1.0 - p_hat) / (total - 1)))
    if p_u <= 0.0:
        return max_bits
    return min(max_bits, -math.log2(p_u))


def _binary_collision_min_entropy(data: bytes) -> float:
    """NIST SP 800-90B §6.3.2 Binary Collision min-entropy estimator."""
    # Scan bits until first repeated symbol within each tuple (length 2 for 00/11, length 3 otherwise).
    bits_len = len(data) * 8
    if bits_len < 6:
        return 0.0

    # Use up to 100,000 bits for fast, statistically stable estimation.
    limit_bytes = min(len(data), 12_500)
    t_two = 0
    t_three = 0
    pos = 0
    total_bits = limit_bytes * 8

    def get_bit(idx: int) -> int:
        return (data[idx >> 3] >> (7 - (idx & 7))) & 1

    while pos + 2 < total_bits:
        if get_bit(pos) == get_bit(pos + 1):
            t_two += 1
            pos += 2
        else:
            t_three += 1
            pos += 3

    v = t_two + t_three
    if v < 2:
        return 0.0

    mean = (2.0 * t_two + 3.0 * t_three) / v
    # Sample variance of binary-valued {2, 3} collision lengths.
    p3 = t_three / v
    std = math.sqrt(max(0.0, p3 * (1.0 - p3) * v / (v - 1)))
    x_low = mean - _Z_99 * std / math.sqrt(v)

    # For binary alphabet, E[t] = 2 + 2*p*(1-p) in [2, 2.5].
    if x_low >= 2.5:
        return 1.0
    if x_low <= 2.0:
        return 0.0
    disc = max(0.0, 0.25 - 0.5 * (x_low - 2.0))
    p_est = 0.5 + math.sqrt(disc)
    return min(1.0, -math.log2(p_est))


def _binary_markov_min_entropy(data: bytes) -> float:
    """NIST SP 800-90B §6.3.3 Binary Markov min-entropy estimator (chain length d=128)."""
    n_bits = len(data) * 8
    if n_bits < 2:
        return 0.0

    x = int.from_bytes(data, "big")
    ones = x.bit_count()
    zeros = n_bits - ones
    p0 = zeros / n_bits
    p1 = ones / n_bits

    # Count all 4 adjacent bit transitions using C-speed big-int shifts.
    mask = (1 << (n_bits - 1)) - 1
    prev_bits = (x >> 1) & mask
    next_bits = x & mask
    c11 = (prev_bits & next_bits).bit_count()
    c10 = (prev_bits & (~next_bits & mask)).bit_count()
    c01 = ((~prev_bits & mask) & next_bits).bit_count()
    c00 = (n_bits - 1) - (c11 + c10 + c01)

    denom0 = c00 + c01
    denom1 = c10 + c11
    p00 = c00 / denom0 if denom0 else 0.0
    p01 = c01 / denom0 if denom0 else 0.0
    p10 = c10 / denom1 if denom1 else 0.0
    p11 = c11 / denom1 if denom1 else 0.0

    # Exact maximum probability over all 128-bit paths in a 2-state Markov chain (§6.3.3).
    def path_prob(init: float, *factors: tuple[float, int]) -> float:
        if init <= 0.0:
            return 0.0
        log_p = math.log(init)
        for prob, exp in factors:
            if exp == 0:
                continue
            if prob <= 0.0:
                return 0.0
            log_p += exp * math.log(prob)
        return math.exp(log_p) if log_p > -745.0 else 0.0

    candidates = (
        path_prob(p0, (p00, 127)),
        path_prob(p0, (p01, 64), (p10, 63)),
        path_prob(p0, (p01, 1), (p11, 126)),
        path_prob(p1, (p10, 1), (p00, 126)),
        path_prob(p1, (p10, 64), (p01, 63)),
        path_prob(p1, (p11, 127)),
    )
    p_max = max(candidates)
    if p_max <= 0.0:
        return 1.0
    return min(1.0, -math.log2(p_max) / 128.0)


def bit_autocorrelation(data: bytes, max_lag: int = 32) -> tuple[float, ...]:
    """Compute normalized lag-k bit autocorrelation r_k in [-1, 1] for k = 1..max_lag."""
    n_bits = len(data) * 8
    if n_bits <= max_lag:
        return ()

    x = int.from_bytes(data, "big")
    lags: list[float] = []
    for k in range(1, max_lag + 1):
        n_eff = n_bits - k
        mask = (1 << n_eff) - 1
        diffs = ((x ^ (x >> k)) & mask).bit_count()
        # Agreement (+1) minus disagreement (-1) normalized by n_eff.
        lags.append((n_eff - 2 * diffs) / n_eff)
    return tuple(lags)


def analyze_entropy_90b(data: bytes, max_lag: int = 32) -> EntropyDiagnostics:
    """Run full NIST SP 800-90B health tests and empirical entropy analysis on ``data``."""
    n_bytes = len(data)
    if n_bytes == 0:
        raise ValueError("Cannot analyze empty byte buffer")

    n_bits = n_bytes * 8
    hist = [0] * 256
    for b in data:
        hist[b] += 1

    ones = int.from_bytes(data, "big").bit_count()
    ones_ratio = ones / n_bits

    # Byte Shannon entropy & uniformity chi-square (df=255)
    inv_n = 1.0 / n_bytes
    shannon = -sum((c * inv_n) * math.log2(c * inv_n) for c in hist if c > 0)
    expected = n_bytes / 256.0
    chi2 = sum((c - expected) ** 2 / expected for c in hist)
    chi2_p = chi_square_p_value(chi2, 255)

    # NIST SP 800-90B min-entropy estimators
    mcv_byte = _mcv_min_entropy(max(hist), n_bytes, 8.0)
    mcv_bit = _mcv_min_entropy(max(ones, n_bits - ones), n_bits, 1.0)
    coll_bit = _binary_collision_min_entropy(data)
    markov_bit = _binary_markov_min_entropy(data)

    # Continuous health tests
    rct_ok, rct_max, rct_cut = repetition_count_test(data)
    apt_ok, apt_max, apt_cut = adaptive_proportion_test(data)

    # Autocorrelation on first 256 KiB (2 Mbits) to keep latency sub-50ms even on huge buffers.
    ac_slice = data[: min(n_bytes, 262_144)]
    lags = bit_autocorrelation(ac_slice, max_lag=max_lag)

    return EntropyDiagnostics(
        sample_bytes=n_bytes,
        ones_ratio=ones_ratio,
        shannon_entropy_byte=shannon,
        mcv_min_entropy_byte=mcv_byte,
        mcv_min_entropy_bit=mcv_bit,
        collision_min_entropy_bit=coll_bit,
        markov_min_entropy_bit=markov_bit,
        byte_chi_square=chi2,
        byte_chi_square_p=chi2_p,
        rct_passed=rct_ok,
        rct_max_run=rct_max,
        rct_cutoff=rct_cut,
        apt_passed=apt_ok,
        apt_max_count=apt_max,
        apt_cutoff=apt_cut,
        autocorrelation_lags=lags,
        byte_histogram=tuple(hist),
    )
