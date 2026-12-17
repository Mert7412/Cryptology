"""Reproducible 5-protocol experimental study runner for EntropyLab.

Executes:
  Protocol 1 — Throughput & Latency Benchmark (MB/s across all 12 generators)
  Protocol 2 — NIST SP 800-90B Continuous Health & Min-Entropy Diagnostics (1 Mebibit each)
  Protocol 3 — Full NIST SP 800-22 Rev. 1a Two-Level Evaluation (m streams x n bits)
  Protocol 4 — 3-Stage Physical CPU Timing Jitter Conditioning Ablation
  Protocol 5 — Cryptographic Key, Nonce, and IV Failure Demonstrations
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import time
from typing import Any, Callable

from entropylab.crypto_demos import run_all_demos
from entropylab.generators import CPUJitterRawGenerator, REGISTRY
from entropylab.stats import analyze_entropy_90b, evaluate_generator_nist


def _collect_system_info() -> dict[str, Any]:
    """Capture hardware and software testbed details for reproducibility."""
    cpu_model = platform.processor() or "Unknown CPU"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 1,
    }


def benchmark_generators(seed: int = 20260409) -> list[dict[str, Any]]:
    """Measure generation throughput (MB/s) and SP 800-90B diagnostics across all 12 generators."""
    results: list[dict[str, Any]] = []
    for spec in REGISTRY.list_specs():
        gen = REGISTRY.create(spec.id, seed=seed if spec.seedable else None)
        # Adaptive throughput sample size so slow TRNGs and fast CSPRNGs both time accurately.
        bench_bytes = 32_768 if spec.category == "TRNG" else 524_288
        t0 = time.perf_counter()
        gen.next_bytes(bench_bytes)
        dt = max(1e-9, time.perf_counter() - t0)
        mb_per_sec = (bench_bytes / (1024.0 * 1024.0)) / dt

        # Uniform 128 KiB (1,048,576 bits) sample for NIST SP 800-90B health & entropy profiling.
        diag_bytes = 131_072
        sample = gen.next_bytes(diag_bytes)
        diag = analyze_entropy_90b(sample, max_lag=32)

        results.append(
            {
                "generator": spec.to_dict(),
                "throughput_mb_s": mb_per_sec,
                "benchmark_bytes": bench_bytes,
                "benchmark_seconds": dt,
                "entropy_90b": diag.to_dict(),
            }
        )
    return results


def run_full_experiment(
    *,
    num_streams: int = 100,
    num_bits: int = 1 << 20,
    alpha: float = 0.01,
    out_dir: str | Path = "results",
    base_seed: int = 20260409,
    max_workers: int | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run all five experimental protocols and save JSON + CSV outputs."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log = progress_cb or (lambda _msg: None)
    t_start = time.perf_counter()

    log("Protocol 1 & 2: Benchmarking throughput and NIST SP 800-90B diagnostics...")
    bench_results = benchmark_generators(seed=base_seed)

    log(f"Protocol 3: Running NIST SP 800-22 ({num_streams} streams x {num_bits:,} bits) across 12 generators...")
    nist_results: list[dict[str, Any]] = []
    for idx, spec in enumerate(REGISTRY.list_specs(), start=1):
        t_gen = time.perf_counter()
        log(f"  [{idx:02d}/12] Evaluating {spec.id} ({spec.name})...")
        res = evaluate_generator_nist(
            spec.id,
            num_streams=num_streams,
            num_bits=num_bits,
            alpha=alpha,
            base_seed=base_seed,
            max_workers=max_workers,
        )
        res["elapsed_seconds"] = time.perf_counter() - t_gen
        nist_results.append(res)
        log(f"          -> {res['tests_passed']}/{res['tests_total']} tests passed ({res['elapsed_seconds']:.1f}s)")

    log("Protocol 4: Capturing raw CPU timing jitter distribution & bitmap samples...")
    raw_jitter = CPUJitterRawGenerator()
    deltas = raw_jitter.sample_deltas(20_000)
    delta_hist = dict(Counter(deltas).most_common(25))

    bitmap_ids = ("csprng_hash_drbg", "trng_jitter_cond", "trng_jitter_raw", "prng_lcg_randu", "synth_biased")
    bitmaps_hex: dict[str, str] = {}
    for gid in bitmap_ids:
        spec = REGISTRY.get_spec(gid)
        g = REGISTRY.create(gid, seed=base_seed if spec.seedable else None)
        # 64 x 64 bits = 4096 bits = 512 bytes for crisp visual noise maps.
        bitmaps_hex[gid] = g.next_bytes(512).hex()

    log("Protocol 5: Executing cryptographic key/nonce/IV failure demonstrations...")
    demos = [report.to_dict() for report in run_all_demos()]

    payload: dict[str, Any] = {
        "metadata": {
            **_collect_system_info(),
            "num_streams": num_streams,
            "num_bits_per_stream": num_bits,
            "total_bits_tested": num_streams * num_bits * len(nist_results),
            "alpha": alpha,
            "base_seed": base_seed,
            "total_elapsed_seconds": time.perf_counter() - t_start,
        },
        "benchmarks": bench_results,
        "nist_800_22": nist_results,
        "jitter_deltas": {
            "sample_count": len(deltas),
            "min_ns": min(deltas),
            "median_ns": sorted(deltas)[len(deltas) // 2],
            "max_ns": max(deltas),
            "distinct_values": len(set(deltas)),
            "top_bins_ns": {str(k): v for k, v in delta_hist.items()},
        },
        "bitmaps_64x64_hex": bitmaps_hex,
        "crypto_demos": demos,
    }

    json_file = out_path / "experiment_results.json"
    json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_summary_csv(payload, out_path / "summary.csv")
    log(f"Saved results to {json_file} and {out_path / 'summary.csv'}")
    return payload


def _write_summary_csv(payload: dict[str, Any], csv_path: Path) -> None:
    """Export a flat generator-level summary table to CSV."""
    bench_map = {b["generator"]["id"]: b for b in payload["benchmarks"]}
    fieldnames = [
        "generator_id",
        "name",
        "category",
        "cryptographic",
        "throughput_mb_s",
        "ones_ratio",
        "shannon_byte",
        "mcv_min_entropy_byte",
        "mcv_min_entropy_bit",
        "markov_min_entropy_bit",
        "rct_passed",
        "apt_passed",
        "nist_tests_passed",
        "nist_tests_total",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for entry in payload["nist_800_22"]:
            gid = entry["generator"]["id"]
            b = bench_map[gid]
            e = b["entropy_90b"]
            writer.writerow(
                {
                    "generator_id": gid,
                    "name": entry["generator"]["name"],
                    "category": entry["generator"]["category"],
                    "cryptographic": entry["generator"]["cryptographic"],
                    "throughput_mb_s": f"{b['throughput_mb_s']:.4f}",
                    "ones_ratio": f"{e['ones_ratio']:.5f}",
                    "shannon_byte": f"{e['shannon_entropy_byte']:.5f}",
                    "mcv_min_entropy_byte": f"{e['mcv_min_entropy_byte']:.4f}",
                    "mcv_min_entropy_bit": f"{e['mcv_min_entropy_bit']:.4f}",
                    "markov_min_entropy_bit": f"{e['markov_min_entropy_bit']:.4f}",
                    "rct_passed": e["rct_passed"],
                    "apt_passed": e["apt_passed"],
                    "nist_tests_passed": entry["tests_passed"],
                    "nist_tests_total": entry["tests_total"],
                }
            )
