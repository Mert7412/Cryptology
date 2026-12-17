"""NIST SP 800-22 Rev. 1a Tests 7, 8, and 11–15: Templates, Entropy, and Random Walks.

Implements:
  - §2.7 Non-overlapping Template Matching Test
  - §2.8 Overlapping Template Matching Test (with Hamano-Kaneko / Polya-Aeppli probabilities)
  - §2.11 Serial Test
  - §2.12 Approximate Entropy Test
  - §2.13 Cumulative Sums (Cusum) Test (Forward & Backward)
  - §2.14 Random Excursions Test (8 states)
  - §2.15 Random Excursions Variant Test (18 states)
"""

from __future__ import annotations

import math

from entropylab.models import TestOutcome
from entropylab.stats.bitseq import BitSequence
from entropylab.stats.special_math import chi_square_p_value, erfc, normal_cdf
from entropylab.stats.templates import aperiodic_templates, template_lookup_table

_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Precomputed Byte Tables for Cumulative Sums & Random Excursions
# ---------------------------------------------------------------------------


def _build_byte_walk_tables() -> tuple[tuple[int, ...], tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int], ...]]:
    """Build per-byte signed (+1/-1) net sums and forward/backward max/min excursions."""
    net_sums: list[int] = []
    fwd_ext: list[tuple[int, int, int]] = []
    bwd_ext: list[tuple[int, int, int]] = []

    for b in range(256):
        bits = [1 if ((b >> s) & 1) else -1 for s in range(7, -1, -1)]
        cur = mx = mn = 0
        for step in bits:
            cur += step
            if cur > mx:
                mx = cur
            if cur < mn:
                mn = cur
        net_sums.append(cur)
        fwd_ext.append((cur, mx, mn))

        cur = mx = mn = 0
        for step in reversed(bits):
            cur += step
            if cur > mx:
                mx = cur
            if cur < mn:
                mn = cur
        bwd_ext.append((cur, mx, mn))

    return tuple(net_sums), tuple(fwd_ext), tuple(bwd_ext)


_BYTE_NET_SUM, _BYTE_FWD_WALK, _BYTE_BWD_WALK = _build_byte_walk_tables()


# ---------------------------------------------------------------------------
# §2.7 Non-overlapping Template Matching Test
# ---------------------------------------------------------------------------


def non_overlapping_template_matching(
    seq: BitSequence,
    template_len: int = 9,
    num_blocks: int = 8,
    single_template: str | None = None,
    alpha: float = 0.01,
) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.7 Non-overlapping Template Matching Test."""
    n = seq.n_bits
    if single_template is not None:
        template_len = len(single_template)
        target_pat = int(single_template, 2)
        templates = (target_pat,)
        lut_list = [-1] * (1 << template_len)
        lut_list[target_pat] = 0
        lut: tuple[int, ...] = tuple(lut_list)
    else:
        templates = aperiodic_templates(template_len)
        lut = template_lookup_table(template_len)

    block_size = n // num_blocks
    if block_size < template_len:
        return TestOutcome("non_overlapping_template", "Non-overlapping Template", "2.7", 0.0, False, alpha, applicable=False)

    num_tpl = len(templates)
    mask = (1 << template_len) - 1
    mu = (block_size - template_len + 1) / (1 << template_len)
    var = block_size * (1.0 / (1 << template_len) - (2 * template_len - 1) / (1 << (2 * template_len)))
    if var <= 0.0:
        return TestOutcome("non_overlapping_template", "Non-overlapping Template", "2.7", 0.0, False, alpha, applicable=False)

    # Accumulate sum of squared deviations across the N independent blocks.
    chi2_acc = [0.0] * num_tpl
    m_minus_1 = template_len - 1

    if block_size % 8 == 0:
        step_bytes = block_size // 8
        data = seq.data
        for blk in range(num_blocks):
            counts = [0] * num_tpl
            next_ok = [0] * num_tpl
            w = 0
            pos = 0
            chunk = data[blk * step_bytes : (blk + 1) * step_bytes]
            for byte_val in chunk:
                for shift in (7, 6, 5, 4, 3, 2, 1, 0):
                    w = ((w << 1) | ((byte_val >> shift) & 1)) & mask
                    if pos >= m_minus_1:
                        tid = lut[w]
                        if tid >= 0 and pos >= next_ok[tid]:
                            counts[tid] += 1
                            next_ok[tid] = pos + template_len
                    pos += 1
            for tid in range(num_tpl):
                diff = counts[tid] - mu
                chi2_acc[tid] += (diff * diff) / var
    else:
        bits = seq.to_list()
        for blk in range(num_blocks):
            counts = [0] * num_tpl
            next_ok = [0] * num_tpl
            w = 0
            base = blk * block_size
            for pos in range(block_size):
                w = ((w << 1) | bits[base + pos]) & mask
                if pos >= m_minus_1:
                    tid = lut[w]
                    if tid >= 0 and pos >= next_ok[tid]:
                        counts[tid] += 1
                        next_ok[tid] = pos + template_len
            for tid in range(num_tpl):
                diff = counts[tid] - mu
                chi2_acc[tid] += (diff * diff) / var

    p_vals = tuple(chi_square_p_value(c, num_blocks) for c in chi2_acc)
    if num_tpl == 1:
        rep_p = p_vals[0]
        passed = rep_p >= alpha
        pass_rate = 1.0 if passed else 0.0
    else:
        sorted_p = sorted(p_vals)
        rep_p = sorted_p[num_tpl // 2]
        pass_cnt = sum(1 for p in p_vals if p >= alpha)
        pass_rate = pass_cnt / num_tpl
        # Multiple-testing threshold across 148 templates (NIST §4.2.1 bound).
        min_prop = (1.0 - alpha) - 3.0 * math.sqrt(alpha * (1.0 - alpha) / num_tpl)
        passed = pass_rate >= min_prop

    return TestOutcome(
        test_id="non_overlapping_template",
        name="Non-overlapping Template",
        nist_section="2.7",
        p_value=rep_p,
        passed=passed,
        alpha=alpha,
        sub_p_values=p_vals,
        details={
            "m": template_len,
            "N": num_blocks,
            "M": block_size,
            "num_templates": num_tpl,
            "min_p": min(p_vals),
            "median_p": rep_p,
            "template_pass_rate": pass_rate,
        },
    )


# ---------------------------------------------------------------------------
# §2.8 Overlapping Template Matching Test
# ---------------------------------------------------------------------------

# NIST STS 2.1.2 Hamano-Kaneko (2007) exact finite-block probabilities for (M=1032, m=9, K=5).
_HAMANO_KANEKO_M1032_M9 = (0.364091, 0.185659, 0.139381, 0.100571, 0.0704323, 0.139865)


def _polya_aeppli_probs(m: int, block_size: int, k_bins: int) -> tuple[float, ...]:
    """Compute SP 800-22 Rev. 1a §2.8.4 Polya-Aeppli probabilities pi_0..pi_K."""
    lam = (block_size - m + 1) / (1 << m)
    eta = 0.5 * lam
    exp_neg_eta = math.exp(-eta)
    probs = [exp_neg_eta]
    for u in range(1, k_bins):
        # pi_u = (exp(-eta) / 2^u) * sum_{l=1..u} C(u-1, l-1) * eta^l / l!
        series = 0.0
        for ell in range(1, u + 1):
            series += math.comb(u - 1, ell - 1) * (eta**ell) / math.factorial(ell)
        probs.append(exp_neg_eta * series / (1 << u))
    probs.append(max(1e-12, 1.0 - sum(probs)))
    return tuple(probs)


def overlapping_template_matching(
    seq: BitSequence,
    template_len: int = 9,
    block_size: int = 1032,
    k_bins: int = 5,
    use_hamano_kaneko: bool = True,
    alpha: float = 0.01,
) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.8 Overlapping Template Matching Test (template 1^m)."""
    n = seq.n_bits
    num_blocks = n // block_size
    if block_size < template_len or num_blocks < 1:
        return TestOutcome("overlapping_template", "Overlapping Template", "2.8", 0.0, False, alpha, applicable=False)

    if use_hamano_kaneko and template_len == 9 and block_size == 1032 and k_bins == 5:
        probs = _HAMANO_KANEKO_M1032_M9
    else:
        probs = _polya_aeppli_probs(template_len, block_size, k_bins)

    counts = [0] * (k_bins + 1)

    # Every maximal run of r >= m consecutive 1-bits yields (r - m + 1) overlapping matches of 1^m.
    if block_size % 8 == 0:
        step = block_size // 8
        data = seq.data
        for blk in range(num_blocks):
            matches = 0
            run = 0
            for byte_val in data[blk * step : (blk + 1) * step]:
                if byte_val == 0xFF:
                    run += 8
                elif byte_val == 0x00:
                    if run >= template_len:
                        matches += run - template_len + 1
                    run = 0
                else:
                    for shift in (7, 6, 5, 4, 3, 2, 1, 0):
                        if (byte_val >> shift) & 1:
                            run += 1
                        else:
                            if run >= template_len:
                                matches += run - template_len + 1
                            run = 0
            if run >= template_len:
                matches += run - template_len + 1
            counts[min(matches, k_bins)] += 1
    else:
        bits = seq.to_list()
        for blk in range(num_blocks):
            base = blk * block_size
            matches = 0
            run = 0
            for pos in range(block_size):
                if bits[base + pos]:
                    run += 1
                else:
                    if run >= template_len:
                        matches += run - template_len + 1
                    run = 0
            if run >= template_len:
                matches += run - template_len + 1
            counts[min(matches, k_bins)] += 1

    chi2 = sum((counts[i] - num_blocks * probs[i]) ** 2 / (num_blocks * probs[i]) for i in range(k_bins + 1))
    p_val = chi_square_p_value(chi2, k_bins)
    return TestOutcome(
        test_id="overlapping_template",
        name="Overlapping Template",
        nist_section="2.8",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"m": template_len, "M": block_size, "N": num_blocks, "counts": counts, "chi2": chi2},
    )


# ---------------------------------------------------------------------------
# Shared Circular m-Bit Histogram for §2.11 Serial & §2.12 Approximate Entropy
# ---------------------------------------------------------------------------


def _circular_pattern_counts(seq: BitSequence, m: int) -> list[int]:
    """Count all n circular overlapping m-bit patterns in a single pass."""
    n = seq.n_bits
    counts = [0] * (1 << m)
    mask = (1 << m) - 1

    if seq.is_byte_aligned and n >= 8 * ((m + 7) // 8 + 1):
        data = seq.data
        # Prime the (m - 1)-bit sliding window from the last (m - 1) bits of the sequence
        # so that stepping through bit 0..n-1 counts every circularly wrapped m-bit pattern.
        tail_bytes = (m + 7) // 8 + 1
        w = int.from_bytes(data[-tail_bytes:], "big") & ((1 << (m - 1)) - 1) if m > 1 else 0
        for byte_val in data:
            w = ((w << 1) | ((byte_val >> 7) & 1)) & mask
            counts[w] += 1
            w = ((w << 1) | ((byte_val >> 6) & 1)) & mask
            counts[w] += 1
            w = ((w << 1) | ((byte_val >> 5) & 1)) & mask
            counts[w] += 1
            w = ((w << 1) | ((byte_val >> 4) & 1)) & mask
            counts[w] += 1
            w = ((w << 1) | ((byte_val >> 3) & 1)) & mask
            counts[w] += 1
            w = ((w << 1) | ((byte_val >> 2) & 1)) & mask
            counts[w] += 1
            w = ((w << 1) | ((byte_val >> 1) & 1)) & mask
            counts[w] += 1
            w = ((w << 1) | (byte_val & 1)) & mask
            counts[w] += 1
        return counts

    bits = seq.to_list()
    w = 0
    for i in range(m - 1):
        w = (w << 1) | bits[(n - (m - 1) + i) % n]
    for bit in bits:
        w = ((w << 1) | bit) & mask
        counts[w] += 1
    return counts


def _collapse_counts(counts_m: list[int]) -> list[int]:
    """Derive exact circular (m-1)-bit counts from m-bit counts by summing suffix pairs."""
    return [counts_m[i] + counts_m[i + 1] for i in range(0, len(counts_m), 2)]


def serial(seq: BitSequence, block_len: int | None = None, alpha: float = 0.01) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.11 Serial Test (returns both P1 and P2)."""
    n = seq.n_bits
    if n < 8:
        return TestOutcome("serial", "Serial", "2.11", 0.0, False, alpha, applicable=False)

    if block_len is None:
        max_m = max(2, int(math.log2(n)) - 3)
        block_len = min(16, max_m)
    if block_len < 2 or block_len >= n:
        return TestOutcome("serial", "Serial", "2.11", 0.0, False, alpha, applicable=False)

    def psi_sq(counts: list[int], k: int) -> float:
        if k == 0:
            return 0.0
        return ((1 << k) / n) * sum(c * c for c in counts) - n

    c_m = _circular_pattern_counts(seq, block_len)
    c_m1 = _collapse_counts(c_m)
    c_m2 = _collapse_counts(c_m1) if block_len >= 3 else []

    psi_m = psi_sq(c_m, block_len)
    psi_m1 = psi_sq(c_m1, block_len - 1)
    psi_m2 = psi_sq(c_m2, block_len - 2) if block_len >= 3 else 0.0

    del1 = psi_m - psi_m1
    del2 = psi_m - 2.0 * psi_m1 + psi_m2

    p1 = chi_square_p_value(del1, 1 << (block_len - 1))
    p2 = chi_square_p_value(del2, 1 << (block_len - 2))
    rep_p = min(p1, p2)
    return TestOutcome(
        test_id="serial",
        name="Serial",
        nist_section="2.11",
        p_value=rep_p,
        passed=(p1 >= alpha and p2 >= alpha),
        alpha=alpha,
        sub_p_values=(p1, p2),
        details={"m": block_len, "delta_psi2": del1, "delta2_psi2": del2, "p1": p1, "p2": p2},
    )


def approximate_entropy(seq: BitSequence, block_len: int | None = None, alpha: float = 0.01) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.12 Approximate Entropy Test."""
    n = seq.n_bits
    if n < 8:
        return TestOutcome("approximate_entropy", "Approximate Entropy", "2.12", 0.0, False, alpha, applicable=False)

    if block_len is None:
        max_m = max(2, int(math.log2(n)) - 6)
        block_len = min(10, max_m)
    if block_len < 1 or block_len + 1 >= n:
        return TestOutcome("approximate_entropy", "Approximate Entropy", "2.12", 0.0, False, alpha, applicable=False)

    c_m1 = _circular_pattern_counts(seq, block_len + 1)
    c_m = _collapse_counts(c_m1)

    inv_n = 1.0 / n
    log = math.log
    phi_m = sum((c * inv_n) * log(c * inv_n) for c in c_m if c > 0)
    phi_m1 = sum((c * inv_n) * log(c * inv_n) for c in c_m1 if c > 0)

    apen = phi_m - phi_m1
    chi2 = 2.0 * n * (math.log(2.0) - apen)
    p_val = chi_square_p_value(chi2, 1 << block_len)
    return TestOutcome(
        test_id="approximate_entropy",
        name="Approximate Entropy",
        nist_section="2.12",
        p_value=p_val,
        passed=p_val >= alpha,
        alpha=alpha,
        details={"m": block_len, "phi_m": phi_m, "phi_m1": phi_m1, "apen": apen, "chi2": chi2},
    )


# ---------------------------------------------------------------------------
# §2.13 Cumulative Sums (Cusum) Test
# ---------------------------------------------------------------------------


def _cusum_p_value(n: int, z: int) -> float:
    """Exact NIST SP 800-22 §2.13.4 P-value for max partial-sum excursion z."""
    if z == 0:
        return 1.0
    sqrt_n = math.sqrt(n)

    k1_lo = int(math.floor((-n / z + 1.0) / 4.0))
    k1_hi = int(math.floor((n / z - 1.0) / 4.0))
    sum1 = sum(
        normal_cdf((4 * k + 1) * z / sqrt_n) - normal_cdf((4 * k - 1) * z / sqrt_n)
        for k in range(k1_lo, k1_hi + 1)
    )

    k2_lo = int(math.floor((-n / z - 3.0) / 4.0))
    k2_hi = int(math.floor((n / z - 1.0) / 4.0))
    sum2 = sum(
        normal_cdf((4 * k + 3) * z / sqrt_n) - normal_cdf((4 * k + 1) * z / sqrt_n)
        for k in range(k2_lo, k2_hi + 1)
    )
    return max(0.0, min(1.0, 1.0 - sum1 + sum2))


def cumulative_sums(seq: BitSequence, alpha: float = 0.01) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.13 Cumulative Sums Test (Forward and Backward)."""
    n = seq.n_bits
    if n < 2:
        return TestOutcome("cumulative_sums", "Cumulative Sums", "2.13", 0.0, False, alpha, applicable=False)

    if seq.is_byte_aligned:
        data = seq.data
        s = z_fwd = 0
        fwd = _BYTE_FWD_WALK
        for b in data:
            delta, mx, mn = fwd[b]
            hi = s + mx
            lo = -(s + mn)
            if hi > z_fwd:
                z_fwd = hi
            if lo > z_fwd:
                z_fwd = lo
            s += delta

        s = z_bwd = 0
        bwd = _BYTE_BWD_WALK
        for b in reversed(data):
            delta, mx, mn = bwd[b]
            hi = s + mx
            lo = -(s + mn)
            if hi > z_bwd:
                z_bwd = hi
            if lo > z_bwd:
                z_bwd = lo
            s += delta
    else:
        bits = seq.to_list()
        s = z_fwd = 0
        for b in bits:
            s += 1 if b else -1
            if abs(s) > z_fwd:
                z_fwd = abs(s)
        s = z_bwd = 0
        for b in reversed(bits):
            s += 1 if b else -1
            if abs(s) > z_bwd:
                z_bwd = abs(s)

    p_fwd = _cusum_p_value(n, z_fwd)
    p_bwd = _cusum_p_value(n, z_bwd)
    return TestOutcome(
        test_id="cumulative_sums",
        name="Cumulative Sums",
        nist_section="2.13",
        p_value=min(p_fwd, p_bwd),
        passed=(p_fwd >= alpha and p_bwd >= alpha),
        alpha=alpha,
        sub_p_values=(p_fwd, p_bwd),
        details={"z_forward": z_fwd, "z_backward": z_bwd, "p_forward": p_fwd, "p_backward": p_bwd},
    )


# ---------------------------------------------------------------------------
# §2.14 Random Excursions & §2.15 Random Excursions Variant
# ---------------------------------------------------------------------------

_RE_STATES = (-4, -3, -2, -1, 1, 2, 3, 4)
_REV_STATES = tuple(x for x in range(-9, 10) if x != 0)


def _excursion_state_probs(x: int) -> tuple[float, ...]:
    """Exact NIST SP 800-22 §2.14.4 visit-count probabilities pi_0..pi_5 for state x."""
    ax = abs(x)
    q = 1.0 / (2.0 * ax)
    p0 = 1.0 - q
    probs = [p0]
    for k in range(1, 5):
        probs.append((q / (2.0 * ax)) * (p0 ** (k - 1)))
    probs.append(q * (p0**4))
    return tuple(probs)


_RE_PROBS = {x: _excursion_state_probs(x) for x in _RE_STATES}


def _trace_excursion_walk(seq: BitSequence) -> tuple[int, dict[int, list[int]], dict[int, int]]:
    """Trace cumulative walk S'=(0, S_1..S_n, 0), skipping bytes far from [-9, +9].

    Returns ``(num_cycles, per_cycle_hist, total_state_visits)``.
    """
    per_cycle_hist: dict[int, list[int]] = {x: [0] * 6 for x in _RE_STATES}
    total_visits: dict[int, int] = {x: 0 for x in _REV_STATES}
    cur_cycle = {x: 0 for x in _RE_STATES}
    cycles = 0
    s = 0

    def close_cycle() -> None:
        nonlocal cycles
        cycles += 1
        for st in _RE_STATES:
            cnt = cur_cycle[st]
            per_cycle_hist[st][cnt if cnt < 5 else 5] += 1
            cur_cycle[st] = 0

    if seq.is_byte_aligned:
        net_sum = _BYTE_NET_SUM
        for byte_val in seq.data:
            # A byte changes s by at most +-8; if |s| > 17 it cannot touch [-9, +9] or 0.
            if s > 17 or s < -17:
                s += net_sum[byte_val]
                continue
            for shift in (7, 6, 5, 4, 3, 2, 1, 0):
                s += 1 if ((byte_val >> shift) & 1) else -1
                if s == 0:
                    close_cycle()
                elif -9 <= s <= 9:
                    total_visits[s] += 1
                    if -4 <= s <= 4:
                        cur_cycle[s] += 1
    else:
        for b in seq.to_list():
            s += 1 if b else -1
            if s == 0:
                close_cycle()
            elif -9 <= s <= 9:
                total_visits[s] += 1
                if -4 <= s <= 4:
                    cur_cycle[s] += 1

    # Final appended 0 closes the last cycle unless S_n already ended at 0.
    if s != 0:
        close_cycle()

    return cycles, per_cycle_hist, total_visits


def random_excursions(
    seq: BitSequence,
    min_cycles: int | None = None,
    alpha: float = 0.01,
) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.14 Random Excursions Test (8 states)."""
    n = seq.n_bits
    if n < 2:
        return TestOutcome("random_excursions", "Random Excursions", "2.14", 0.0, False, alpha, applicable=False)

    # NIST §2.14.7 requires J >= max(0.005 * sqrt(n), 500) for full-length streams.
    threshold = max(500, int(0.005 * math.sqrt(n))) if min_cycles is None else min_cycles
    cycles, hist, _ = _trace_excursion_walk(seq)
    if cycles < threshold:
        return TestOutcome(
            "random_excursions",
            "Random Excursions",
            "2.14",
            0.0,
            False,
            alpha,
            applicable=False,
            details={"cycles": cycles, "required_cycles": threshold},
        )

    p_vals: list[float] = []
    state_p: dict[str, float] = {}
    for st in _RE_STATES:
        probs = _RE_PROBS[st]
        chi2 = sum((hist[st][k] - cycles * probs[k]) ** 2 / (cycles * probs[k]) for k in range(6))
        p_st = chi_square_p_value(chi2, 5)
        p_vals.append(p_st)
        state_p[str(st)] = p_st

    min_p = min(p_vals)
    return TestOutcome(
        test_id="random_excursions",
        name="Random Excursions",
        nist_section="2.14",
        p_value=min_p,
        passed=all(p >= alpha for p in p_vals),
        alpha=alpha,
        sub_p_values=tuple(p_vals),
        details={"cycles": cycles, "state_p_values": state_p},
    )


def random_excursions_variant(
    seq: BitSequence,
    min_cycles: int | None = None,
    alpha: float = 0.01,
) -> TestOutcome:
    """NIST SP 800-22 Rev. 1a §2.15 Random Excursions Variant Test (18 states)."""
    n = seq.n_bits
    if n < 2:
        return TestOutcome(
            "random_excursions_variant", "Random Excursions Variant", "2.15", 0.0, False, alpha, applicable=False
        )

    threshold = max(500, int(0.005 * math.sqrt(n))) if min_cycles is None else min_cycles
    cycles, _, total_visits = _trace_excursion_walk(seq)
    if cycles < threshold:
        return TestOutcome(
            "random_excursions_variant",
            "Random Excursions Variant",
            "2.15",
            0.0,
            False,
            alpha,
            applicable=False,
            details={"cycles": cycles, "required_cycles": threshold},
        )

    p_vals: list[float] = []
    state_p: dict[str, float] = {}
    for st in _REV_STATES:
        denom = math.sqrt(2.0 * cycles * (4.0 * abs(st) - 2.0))
        p_st = erfc(abs(total_visits[st] - cycles) / denom)
        p_vals.append(p_st)
        state_p[str(st)] = p_st

    min_p = min(p_vals)
    return TestOutcome(
        test_id="random_excursions_variant",
        name="Random Excursions Variant",
        nist_section="2.15",
        p_value=min_p,
        passed=all(p >= alpha for p in p_vals),
        alpha=alpha,
        sub_p_values=tuple(p_vals),
        details={"cycles": cycles, "state_p_values": state_p},
    )
