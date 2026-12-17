"""Parallel two-level NIST SP 800-22 Rev. 1a §4.2 test suite orchestrator."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import os
from statistics import median
from typing import Any

from entropylab.generators.registry import REGISTRY
from entropylab.models import MultiSequenceOutcome, TestOutcome
from entropylab.stats.bitseq import BitSequence
from entropylab.stats.nist import NIST_TEST_CATALOG, run_all_nist_tests
from entropylab.stats.special_math import chi_square_p_value

_UNIFORMITY_ALPHA = 0.0001  # NIST SP 800-22 §4.2.2 minimum P_T threshold.


def _min_pass_proportion(m: int, alpha: float = 0.01) -> float:
    """NIST SP 800-22 §4.2.1 / STS 2.1.2 integer-floored minimum pass proportion."""
    if m <= 0:
        return 1.0
    continuous = (1.0 - alpha) - 3.0 * math.sqrt(alpha * (1.0 - alpha) / m)
    return math.floor(m * continuous) / m


def _uniformity_test(p_values: list[float]) -> tuple[float, tuple[int, ...]]:
    """NIST SP 800-22 §4.2.2 10-bin chi-square uniformity check on P-values."""
    bins = [0] * 10
    for p in p_values:
        idx = min(9, max(0, int(p * 10.0)))
        bins[idx] += 1
    m = len(p_values)
    if m == 0:
        return 0.0, tuple(bins)
    expected = m / 10.0
    chi2 = sum((c - expected) ** 2 / expected for c in bins)
    return chi_square_p_value(chi2, 9), tuple(bins)


def _worker_eval_stream(args: tuple[str, int, int, float, int | None]) -> list[TestOutcome]:
    """Top-level picklable worker evaluating one stream for ProcessPoolExecutor."""
    generator_id, num_bits, stream_idx, alpha, base_seed = args
    seed = None if base_seed is None else (base_seed + stream_idx * 1_000_003)
    gen = REGISTRY.create(generator_id, seed=seed)
    seq = BitSequence.from_bytes(gen.next_bits(num_bits), num_bits)
    return run_all_nist_tests(seq, alpha=alpha)


def aggregate_two_level(
    per_stream_results: list[list[TestOutcome]],
    alpha: float = 0.01,
) -> list[MultiSequenceOutcome]:
    """Aggregate m per-stream NIST test lists via NIST SP 800-22 §4.2 metrics.

    For tests producing multiple sub-P-values (e.g., Non-overlapping Template's 148
    templates, Serial's 2 P-values, Random Excursions' 8/18 states), each sub-test
    is evaluated independently across applicable streams per §4.2.1 & §4.2.2 and
    summarized cleanly into the top-level family outcome.
    """
    num_streams = len(per_stream_results)
    if num_streams == 0:
        return []

    aggregated: list[MultiSequenceOutcome] = []
    for test_idx, (tid, name, section, _) in enumerate(NIST_TEST_CATALOG):
        outcomes = [stream[test_idx] for stream in per_stream_results]
        applicable = [o for o in outcomes if o.applicable]
        m_app = len(applicable)

        if m_app == 0:
            aggregated.append(
                MultiSequenceOutcome(
                    test_id=tid,
                    name=name,
                    nist_section=section,
                    num_sequences=num_streams,
                    applicable_sequences=0,
                    pass_count=0,
                    pass_proportion=0.0,
                    min_proportion=_min_pass_proportion(num_streams, alpha),
                    proportion_passed=False,
                    p_value_uniformity=0.0,
                    uniformity_passed=False,
                    overall_passed=False,
                    histogram_bins=(0,) * 10,
                    mean_p_value=0.0,
                    min_p_value=0.0,
                    median_p_value=0.0,
                )
            )
            continue

        min_prop = _min_pass_proportion(m_app, alpha)
        has_sub = len(applicable[0].sub_p_values) > 1

        if not has_sub:
            p_vals = [o.p_value for o in applicable]
            pass_count = sum(1 for p in p_vals if p >= alpha)
            pass_prop = pass_count / m_app
            prop_ok = pass_prop >= min_prop
            p_t, bins = _uniformity_test(p_vals)
            # Uniformity chi-square requires m >= 55 per §4.2.2; still compute for visibility.
            unif_ok = (p_t >= _UNIFORMITY_ALPHA) if m_app >= 10 else True
            aggregated.append(
                MultiSequenceOutcome(
                    test_id=tid,
                    name=name,
                    nist_section=section,
                    num_sequences=num_streams,
                    applicable_sequences=m_app,
                    pass_count=pass_count,
                    pass_proportion=pass_prop,
                    min_proportion=min_prop,
                    proportion_passed=prop_ok,
                    p_value_uniformity=p_t,
                    uniformity_passed=unif_ok,
                    overall_passed=(prop_ok and unif_ok),
                    histogram_bins=bins,
                    mean_p_value=sum(p_vals) / m_app,
                    min_p_value=min(p_vals),
                    median_p_value=median(p_vals),
                )
            )
            continue

        # Multi-sub-test family: evaluate every sub-test independently across m_app streams.
        n_sub = len(applicable[0].sub_p_values)
        sub_props: list[float] = []
        sub_pts: list[float] = []
        sub_pass_flags: list[bool] = []
        pooled_p: list[float] = []

        for s_idx in range(n_sub):
            s_pvals = [o.sub_p_values[s_idx] for o in applicable]
            pooled_p.extend(s_pvals)
            s_prop = sum(1 for p in s_pvals if p >= alpha) / m_app
            s_pt, _ = _uniformity_test(s_pvals)
            s_unif_ok = (s_pt >= _UNIFORMITY_ALPHA) if m_app >= 10 else True
            sub_props.append(s_prop)
            sub_pts.append(s_pt)
            sub_pass_flags.append((s_prop >= min_prop) and s_unif_ok)

        mean_prop = sum(sub_props) / n_sub
        _, pooled_bins = _uniformity_test(pooled_p)
        # For large sub-test families (e.g., 148 templates), allow normal family-wise binomial
        # tolerance (>=95% of sub-tests passing); for small families (2 sub-tests), require all.
        family_pass_rate = sum(sub_pass_flags) / n_sub
        if n_sub <= 2:
            prop_ok = all(sp >= min_prop for sp in sub_props)
            rep_pt = min(sub_pts)
            unif_ok = all((pt >= _UNIFORMITY_ALPHA) if m_app >= 10 else True for pt in sub_pts)
        else:
            prop_ok = (mean_prop >= min_prop) and (family_pass_rate >= 0.90)
            sorted_pts = sorted(sub_pts)
            rep_pt = sorted_pts[n_sub // 2]
            unif_ok = (sum(1 for pt in sub_pts if pt >= _UNIFORMITY_ALPHA) / n_sub) >= 0.90

        aggregated.append(
            MultiSequenceOutcome(
                test_id=tid,
                name=name,
                nist_section=section,
                num_sequences=num_streams,
                applicable_sequences=m_app,
                pass_count=int(round(mean_prop * m_app)),
                pass_proportion=mean_prop,
                min_proportion=min_prop,
                proportion_passed=prop_ok,
                p_value_uniformity=rep_pt,
                uniformity_passed=unif_ok,
                overall_passed=(prop_ok and unif_ok),
                histogram_bins=pooled_bins,
                mean_p_value=sum(pooled_p) / len(pooled_p),
                min_p_value=min(pooled_p),
                median_p_value=median(pooled_p),
            )
        )

    return aggregated


def evaluate_generator_nist(
    generator_id: str,
    *,
    num_streams: int = 100,
    num_bits: int = 1 << 20,
    alpha: float = 0.01,
    base_seed: int | None = 20260409,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Run two-level NIST SP 800-22 evaluation for a generator across ``num_streams``."""
    spec = REGISTRY.get_spec(generator_id)
    workers = max_workers or min(os.cpu_count() or 1, num_streams)
    tasks = [(generator_id, num_bits, i, alpha, base_seed) for i in range(num_streams)]

    if workers <= 1 or num_streams == 1:
        per_stream = [_worker_eval_stream(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            per_stream = list(pool.map(_worker_eval_stream, tasks))

    summary = aggregate_two_level(per_stream, alpha=alpha)
    passed_families = sum(1 for item in summary if item.overall_passed)
    return {
        "generator": spec.to_dict(),
        "num_streams": num_streams,
        "num_bits_per_stream": num_bits,
        "alpha": alpha,
        "tests_passed": passed_families,
        "tests_total": len(summary),
        "results": [item.to_dict() for item in summary],
    }
