"""Pure-Python vector SVG -> PDF figure generator and LaTeX table exporter.

Reads ``results/experiment_results.json`` and produces:
  - 5 publication-grade vector PDF figures (via clean SVG + ``rsvg-convert -f pdf``)
  - 4 auto-populated ``booktabs`` LaTeX tables guaranteeing exact numeric consistency
"""

from __future__ import annotations

from html import escape
import json
import math
from pathlib import Path
import subprocess
from typing import Any

from entropylab.stats.bitseq import BitSequence
from entropylab.stats.nist import (
    approximate_entropy,
    block_frequency,
    cumulative_sums,
    frequency_monobit,
    longest_run_of_ones,
    runs,
    serial,
    spectral_dft,
)

# Colorblind-friendly scientific palette (Okabe-Ito inspired).
_CAT_COLORS: dict[str, str] = {
    "TRNG": "#0072B2",
    "CSPRNG": "#009E73",
    "Non-Crypto PRNG": "#E69F00",
    "Flawed / Control": "#D55E00",
}

_SHORT_TEST_LABELS: dict[str, str] = {
    "monobit": "Monobit",
    "block_frequency": "BlockFreq",
    "runs": "Runs",
    "longest_run": "LongRun",
    "matrix_rank": "MatRank",
    "spectral": "DFT/Spec",
    "non_overlapping_template": "NonOvlp",
    "overlapping_template": "Overlap",
    "maurer_universal": "Maurer",
    "linear_complexity": "LinComp",
    "serial": "Serial",
    "approximate_entropy": "ApEn",
    "cumulative_sums": "Cusum",
    "random_excursions": "RandExc",
    "random_excursions_variant": "ExcVar",
}

_SHORT_GEN_LABELS: dict[str, str] = {
    "trng_jitter_raw": "Jitter TRNG (Raw)",
    "trng_jitter_vn": "Jitter TRNG (Von Neumann)",
    "trng_jitter_cond": "Jitter TRNG (SHA-256)",
    "csprng_os": "OS CSPRNG (urandom)",
    "csprng_hash_drbg": "Hash_DRBG (SHA-256)",
    "csprng_hmac_drbg": "HMAC_DRBG (SHA-256)",
    "csprng_ctr_drbg": "CTR_DRBG (AES-256)",
    "csprng_chacha20": "ChaCha20 CSPRNG",
    "prng_mt19937": "Mersenne Twister",
    "prng_xorshift32": "XorShift32",
    "prng_lcg_randu": "IBM RANDU (LCG)",
    "synth_biased": "Biased Control (p=0.51)",
}


def _svg_wrap(width: int, height: int, body: list[str]) -> str:
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, Arial, sans-serif">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
    )
    return header + "\n".join(body) + "\n</svg>\n"


def _save_svg_and_pdf(svg_text: str, fig_dir: Path, stem: str) -> Path:
    svg_path = fig_dir / f"{stem}.svg"
    pdf_path = fig_dir / f"{stem}.pdf"
    svg_path.write_text(svg_text, encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)],
        check=True,
    )
    return pdf_path


def _heat_color(prop: float, overall_passed: bool, applicable: int) -> str:
    """Map pass proportion & overall pass status to a crisp scientific cell fill."""
    if applicable == 0:
        return "#E5E7EB"
    if overall_passed:
        return "#1B9E77" if prop >= 0.98 else "#41B696"
    if prop >= 0.90:
        return "#F4A261"
    if prop >= 0.50:
        return "#E76F51"
    return "#C1121F"


def _make_nist_heatmap(data: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 1: 12 Generators x 15 NIST SP 800-22 pass-proportion & uniformity heatmap."""
    entries = data["nist_800_22"]
    tests = [r["test_id"] for r in entries[0]["results"]]

    left_pad, top_pad = 195, 92
    cell_w, cell_h = 46, 30
    width = left_pad + len(tests) * cell_w + 26
    height = top_pad + len(entries) * cell_h + 62

    body: list[str] = [
        f'<text x="{width // 2}" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#111827">'
        f'NIST SP 800-22 Rev. 1a Two-Level Results ({data["metadata"]["num_streams"]} Streams × '
        f'{data["metadata"]["num_bits_per_stream"]:,} Bits, α = {data["metadata"]["alpha"]})</text>',
    ]

    # Column headers (rotated slightly for crisp fit)
    for j, tid in enumerate(tests):
        cx = left_pad + j * cell_w + cell_w // 2
        label = _SHORT_TEST_LABELS.get(tid, tid)
        body.append(
            f'<text x="{cx}" y="{top_pad - 12}" text-anchor="start" font-size="10.5" font-weight="600" '
            f'fill="#1F2937" transform="rotate(-35 {cx} {top_pad - 12})">{escape(label)}</text>'
        )

    # Grid rows
    for i, entry in enumerate(entries):
        gid = entry["generator"]["id"]
        cat = entry["generator"]["category"]
        y = top_pad + i * cell_h
        # Category color indicator stripe
        body.append(f'<rect x="10" y="{y + 4}" width="6" height="{cell_h - 8}" rx="2" fill="{_CAT_COLORS[cat]}"/>')
        label = _SHORT_GEN_LABELS.get(gid, entry["generator"]["name"])
        body.append(
            f'<text x="22" y="{y + 19}" font-size="11" font-weight="600" fill="#111827">{escape(label)}</text>'
        )

        for j, res in enumerate(entry["results"]):
            x = left_pad + j * cell_w
            app = res["applicable_sequences"]
            prop = res["pass_proportion"]
            fill = _heat_color(prop, res["overall_passed"], app)
            txt_fill = "#FFFFFF" if (app > 0 and (res["overall_passed"] or prop < 0.90)) else "#111827"
            body.append(
                f'<rect x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" height="{cell_h - 2}" rx="3" fill="{fill}"/>'
            )
            if app == 0:
                cell_txt = "N/A"
            else:
                # Suffix 'u' flags proportion pass but P_T uniformity failure (< 0.0001).
                mark = "u" if (res["proportion_passed"] and not res["uniformity_passed"]) else ""
                cell_txt = f"{prop * 100:.0f}%{mark}"
            body.append(
                f'<text x="{x + cell_w // 2}" y="{y + 19}" text-anchor="middle" font-size="10" '
                f'font-weight="600" fill="{txt_fill}">{cell_txt}</text>'
            )

    # Legend bar at bottom
    ly = top_pad + len(entries) * cell_h + 24
    legend = [
        ("#1B9E77", "Pass (Prop & P_T >= 0.0001)"),
        ("#F4A261", "Marginal / P_T Fail ('u')"),
        ("#E76F51", "Partial Fail (50–89%)"),
        ("#C1121F", "Severe Fail (<50%)"),
        ("#E5E7EB", "N/A (J < 500 cycles)"),
    ]
    lx = 22
    for color, desc in legend:
        body.append(f'<rect x="{lx}" y="{ly}" width="13" height="13" rx="2" fill="{color}"/>')
        body.append(f'<text x="{lx + 18}" y="{ly + 11}" font-size="10" fill="#374151">{escape(desc)}</text>')
        lx += 176 if "Prop" in desc else 150

    return _save_svg_and_pdf(_svg_wrap(width, height, body), fig_dir, "fig_nist_heatmap")


def _make_pvalue_histograms(data: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 2: 2x2 P-value uniformity histograms across 4 contrasting generators."""
    by_id = {e["generator"]["id"]: e for e in data["nist_800_22"]}
    panels = [
        ("csprng_hash_drbg", "monobit", "Hash_DRBG (SHA-256) — Monobit"),
        ("trng_jitter_vn", "spectral", "Jitter TRNG (Von Neumann) — Spectral"),
        ("prng_xorshift32", "matrix_rank", "XorShift32 — Binary Matrix Rank"),
        ("prng_lcg_randu", "block_frequency", "IBM RANDU (LCG) — Block Frequency"),
    ]
    width, height = 760, 440
    body: list[str] = [
        f'<text x="{width // 2}" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#111827">'
        f"P-Value Decile Uniformity Distributions (NIST SP 800-22 §4.2.2)</text>"
    ]

    pw, ph = 330, 165
    origins = [(45, 52), (410, 52), (45, 250), (410, 250)]

    for (gid, tid, title), (ox, oy) in zip(panels, origins, strict=True):
        entry = by_id[gid]
        res = next(r for r in entry["results"] if r["test_id"] == tid)
        bins = res["histogram_bins"]
        total = max(1, sum(bins))
        expected = total / 10.0
        y_max = max(max(bins), expected * 1.4, 1.0)
        cat_col = _CAT_COLORS[entry["generator"]["category"]]

        # Panel frame & title
        body.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#F9FAFB" stroke="#D1D5DB"/>')
        body.append(
            f'<text x="{ox + pw // 2}" y="{oy - 7}" text-anchor="middle" font-size="11" font-weight="700" '
            f'fill="#111827">{escape(title)}  (P_T = {res["p_value_uniformity"]:.4f})</text>'
        )

        # Bars
        inner_x, inner_y = ox + 32, oy + 12
        inner_w, inner_h = pw - 44, ph - 36
        bar_w = inner_w / 10.0
        for b_idx, cnt in enumerate(bins):
            bh = (cnt / y_max) * inner_h
            bx = inner_x + b_idx * bar_w + 3
            by = inner_y + inner_h - bh
            body.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 6:.1f}" height="{bh:.1f}" '
                f'fill="{cat_col}" opacity="0.88"/>'
            )
            body.append(
                f'<text x="{bx + (bar_w - 6) / 2:.1f}" y="{inner_y + inner_h + 12}" text-anchor="middle" '
                f'font-size="8.5" fill="#4B5563">.{b_idx}</text>'
            )

        # Ideal uniform expectation dashed line (m / 10)
        ey = inner_y + inner_h - (expected / y_max) * inner_h
        body.append(
            f'<line x1="{inner_x}" y1="{ey:.1f}" x2="{inner_x + inner_w}" y2="{ey:.1f}" '
            f'stroke="#111827" stroke-width="1.3" stroke-dasharray="5,3"/>'
        )
        body.append(
            f'<text x="{inner_x + inner_w - 3}" y="{ey - 4:.1f}" text-anchor="end" font-size="8.5" '
            f'fill="#111827">ideal={expected:.0f}</text>'
        )
        # Y-axis max label
        body.append(f'<text x="{inner_x - 4}" y="{inner_y + 8}" text-anchor="end" font-size="8.5" fill="#4B5563">{int(y_max)}</text>')
        body.append(f'<text x="{inner_x - 4}" y="{inner_y + inner_h}" text-anchor="end" font-size="8.5" fill="#4B5563">0</text>')

    return _save_svg_and_pdf(_svg_wrap(width, height, body), fig_dir, "fig_pvalue_distributions")


def _make_throughput_entropy(data: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 3: Dual-panel log-scale throughput (MB/s) and SP 800-90B min-entropy."""
    benches = data["benchmarks"]
    width, height = 820, 410
    body: list[str] = [
        f'<text x="{width // 2}" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#111827">'
        f"Generator Throughput (Log Scale) vs. NIST SP 800-90B Min-Entropy (1 Mebibit Sample)</text>"
    ]

    left_lbl = 175
    top = 56
    row_h = 26
    left_w = 260
    right_x = left_lbl + left_w + 55
    right_w = 270

    body.append(f'<text x="{left_lbl + left_w // 2}" y="44" text-anchor="middle" font-size="11" font-weight="700" fill="#1F2937">Throughput (MB/s, log10 scale)</text>')
    body.append(f'<text x="{right_x + right_w // 2}" y="44" text-anchor="middle" font-size="11" font-weight="700" fill="#1F2937">Byte Entropy (bits/byte, ideal = 8.0)</text>')

    # Log range for throughput: 10^-2 to 10^3 MB/s
    log_min, log_max = -2.0, 3.0
    for dec in (-2, -1, 0, 1, 2, 3):
        gx = left_lbl + ((dec - log_min) / (log_max - log_min)) * left_w
        body.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + len(benches) * row_h}" stroke="#E5E7EB"/>')
        lbl = f"10^{dec}" if dec < 0 else str(10**dec)
        body.append(f'<text x="{gx:.1f}" y="{top + len(benches) * row_h + 14}" text-anchor="middle" font-size="9" fill="#4B5563">{lbl}</text>')

    for val in (0, 2, 4, 6, 8):
        gx = right_x + (val / 8.0) * right_w
        body.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + len(benches) * row_h}" stroke="#E5E7EB"/>')
        body.append(f'<text x="{gx:.1f}" y="{top + len(benches) * row_h + 14}" text-anchor="middle" font-size="9" fill="#4B5563">{val}</text>')

    for idx, b in enumerate(benches):
        gid = b["generator"]["id"]
        cat = b["generator"]["category"]
        col = _CAT_COLORS[cat]
        y = top + idx * row_h
        label = _SHORT_GEN_LABELS.get(gid, b["generator"]["name"])
        body.append(f'<text x="{left_lbl - 8}" y="{y + 16}" text-anchor="end" font-size="10.5" fill="#111827">{escape(label)}</text>')

        # Left bar: log throughput
        tp = max(1e-2, b["throughput_mb_s"])
        log_tp = max(log_min, min(log_max, math.log10(tp)))
        bw = ((log_tp - log_min) / (log_max - log_min)) * left_w
        body.append(f'<rect x="{left_lbl}" y="{y + 5}" width="{max(2.0, bw):.1f}" height="14" rx="2" fill="{col}" opacity="0.9"/>')
        tp_str = f"{tp:.2f}" if tp < 10 else f"{tp:.1f}"
        body.append(f'<text x="{left_lbl + bw + 4:.1f}" y="{y + 15}" font-size="9" fill="#374151">{tp_str}</text>')

        # Right bars: Shannon (light top bar) + MCV Min-Entropy (solid bottom bar)
        e = b["entropy_90b"]
        sh_w = (e["shannon_entropy_byte"] / 8.0) * right_w
        mc_w = (e["mcv_min_entropy_byte"] / 8.0) * right_w
        body.append(f'<rect x="{right_x}" y="{y + 3}" width="{sh_w:.1f}" height="7" rx="1" fill="#94A3B8"/>')
        body.append(f'<rect x="{right_x}" y="{y + 11}" width="{mc_w:.1f}" height="9" rx="1" fill="{col}"/>')
        body.append(f'<text x="{right_x + max(sh_w, mc_w) + 4:.1f}" y="{y + 17}" font-size="9" fill="#374151">{e["mcv_min_entropy_byte"]:.2f}</text>')

    # Legend
    ly = height - 22
    lx = 30
    for cat, col in _CAT_COLORS.items():
        body.append(f'<rect x="{lx}" y="{ly}" width="11" height="11" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx + 15}" y="{ly + 9}" font-size="9.5" fill="#374151">{escape(cat)}</text>')
        lx += 125
    body.append(f'<rect x="{lx + 10}" y="{ly + 2}" width="14" height="7" fill="#94A3B8"/>')
    body.append(f'<text x="{lx + 28}" y="{ly + 9}" font-size="9.5" fill="#374151">Shannon H1 (top) vs. MCV Min-Entropy (bottom)</text>')

    return _save_svg_and_pdf(_svg_wrap(width, height, body), fig_dir, "fig_throughput_entropy")


def _make_bitmaps_and_autocorr(data: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 4: 64x64 visual bitmaps + lag 1..32 autocorrelation curves."""
    bench_map = {b["generator"]["id"]: b for b in data["benchmarks"]}
    order = [
        ("csprng_hash_drbg", "Hash_DRBG (SHA-256)"),
        ("trng_jitter_cond", "Jitter TRNG (SHA-256)"),
        ("trng_jitter_raw", "Jitter TRNG (Raw)"),
        ("prng_lcg_randu", "IBM RANDU (LCG)"),
        ("synth_biased", "Biased Control (p=0.51)"),
    ]
    width, height = 800, 410
    body: list[str] = [
        f'<text x="{width // 2}" y="22" text-anchor="middle" font-size="14" font-weight="bold" fill="#111827">'
        f"Visual Bitstream Structure (64×64 Bitmaps) &amp; Lag-32 Bit Autocorrelation</text>"
    ]

    # Top row: 5 monochrome 64x64 bitmaps (cell size = 2px -> 128x128px each)
    cell = 2
    gap = 24
    start_x = (width - (5 * 128 + 4 * gap)) // 2
    top_y = 48

    for idx, (gid, title) in enumerate(order):
        ox = start_x + idx * (128 + gap)
        body.append(f'<text x="{ox + 64}" y="{top_y - 6}" text-anchor="middle" font-size="10" font-weight="600" fill="#1F2937">{escape(title)}</text>')
        body.append(f'<rect x="{ox - 1}" y="{top_y - 1}" width="130" height="130" fill="#FFFFFF" stroke="#9CA3AF"/>')
        raw = bytes.fromhex(data["bitmaps_64x64_hex"][gid])
        # Group consecutive 1-bits on each row into horizontal SVG rects for compact vector PDF.
        for row in range(64):
            row_bytes = raw[row * 8 : (row + 1) * 8]
            col = 0
            while col < 64:
                bit = (row_bytes[col >> 3] >> (7 - (col & 7))) & 1
                if bit:
                    run_start = col
                    while col < 64 and ((row_bytes[col >> 3] >> (7 - (col & 7))) & 1):
                        col += 1
                    body.append(
                        f'<rect x="{ox + run_start * cell}" y="{top_y + row * cell}" '
                        f'width="{(col - run_start) * cell}" height="{cell}" fill="#111827"/>'
                    )
                else:
                    col += 1

    # Bottom panel: Lag 1..32 autocorrelation curves
    ax_x, ax_y, ax_w, ax_h = 65, 222, 695, 145
    body.append(f'<rect x="{ax_x}" y="{ax_y}" width="{ax_w}" height="{ax_h}" fill="#F9FAFB" stroke="#D1D5DB"/>')
    body.append(f'<text x="{ax_x + ax_w // 2}" y="{ax_y - 7}" text-anchor="middle" font-size="11" font-weight="700" fill="#1F2937">Bit Autocorrelation r_k (Lag k = 1 .. 32)</text>')

    # Dynamic y-scale capped comfortably around observed extrema (at least +-0.10)
    max_abs = max(
        0.10,
        max(abs(v) for gid, _ in order for v in bench_map[gid]["entropy_90b"]["autocorrelation_lags"]),
    )
    y_lim = min(1.0, math.ceil(max_abs * 20.0) / 20.0)
    zero_y = ax_y + ax_h / 2.0
    body.append(f'<line x1="{ax_x}" y1="{zero_y:.1f}" x2="{ax_x + ax_w}" y2="{zero_y:.1f}" stroke="#6B7280" stroke-dasharray="4,3"/>')
    body.append(f'<text x="{ax_x - 6}" y="{ax_y + 10}" text-anchor="end" font-size="9" fill="#4B5563">+{y_lim:.2f}</text>')
    body.append(f'<text x="{ax_x - 6}" y="{zero_y + 3:.1f}" text-anchor="end" font-size="9" fill="#4B5563">0.00</text>')
    body.append(f'<text x="{ax_x - 6}" y="{ax_y + ax_h}" text-anchor="end" font-size="9" fill="#4B5563">-{y_lim:.2f}</text>')

    line_colors = {
        "csprng_hash_drbg": "#009E73",
        "trng_jitter_cond": "#0072B2",
        "trng_jitter_raw": "#CC79A7",
        "prng_lcg_randu": "#D55E00",
        "synth_biased": "#E69F00",
    }

    for k in (1, 4, 8, 12, 16, 20, 24, 28, 32):
        kx = ax_x + ((k - 1) / 31.0) * ax_w
        body.append(f'<text x="{kx:.1f}" y="{ax_y + ax_h + 13}" text-anchor="middle" font-size="9" fill="#4B5563">{k}</text>')

    for gid, _ in order:
        lags = bench_map[gid]["entropy_90b"]["autocorrelation_lags"]
        pts = []
        for idx_k, val in enumerate(lags):
            px = ax_x + (idx_k / 31.0) * ax_w
            py = zero_y - (val / y_lim) * (ax_h * 0.45)
            pts.append(f"{px:.1f},{py:.1f}")
        body.append(
            f'<polyline fill="none" stroke="{line_colors[gid]}" stroke-width="1.8" points="{" ".join(pts)}"/>'
        )

    # Bottom legend
    lx = 65
    ly = height - 15
    for gid, title in order:
        body.append(f'<line x1="{lx}" y1="{ly - 3}" x2="{lx + 16}" y2="{ly - 3}" stroke="{line_colors[gid]}" stroke-width="2.5"/>')
        body.append(f'<text x="{lx + 20}" y="{ly}" font-size="9.5" fill="#374151">{escape(title)}</text>')
        lx += 144

    return _save_svg_and_pdf(_svg_wrap(width, height, body), fig_dir, "fig_bitmaps_autocorr")


def _make_jitter_ablation(data: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 5: 3-Stage Physical CPU Jitter Conditioning Ablation."""
    bench_map = {b["generator"]["id"]: b for b in data["benchmarks"]}
    nist_map = {e["generator"]["id"]: e for e in data["nist_800_22"]}
    stages = [
        ("trng_jitter_raw", "Stage 1: Raw Jitter", "#D55E00"),
        ("trng_jitter_vn", "Stage 2: Von Neumann", "#E69F00"),
        ("trng_jitter_cond", "Stage 3: SHA-256 Cond.", "#009E73"),
    ]
    width, height = 760, 290
    body: list[str] = [
        f'<text x="{width // 2}" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#111827">'
        f"CPU Timing Jitter TRNG Conditioning Ablation (Raw → Von Neumann → SHA-256)</text>"
    ]

    metrics = [
        ("NIST Tests Passed (/15)", lambda gid: nist_map[gid]["tests_passed"], 15.0, "{:.0f}/15"),
        ("MCV Min-Entropy (bits/B)", lambda gid: bench_map[gid]["entropy_90b"]["mcv_min_entropy_byte"], 8.0, "{:.2f}"),
        ("Bit Bias |P(1) - 0.5| (%)", lambda gid: abs(bench_map[gid]["entropy_90b"]["ones_ratio"] - 0.5) * 100.0, 45.0, "{:.2f}%"),
    ]

    panel_w = 215
    panel_h = 175
    for p_idx, (title, getter, vmax, fmt) in enumerate(metrics):
        ox = 35 + p_idx * (panel_w + 26)
        oy = 58
        body.append(f'<rect x="{ox}" y="{oy}" width="{panel_w}" height="{panel_h}" fill="#F9FAFB" stroke="#D1D5DB"/>')
        body.append(f'<text x="{ox + panel_w // 2}" y="{oy - 8}" text-anchor="middle" font-size="11" font-weight="700" fill="#1F2937">{escape(title)}</text>')

        bar_w = 44
        for s_idx, (gid, s_lbl, col) in enumerate(stages):
            val = getter(gid)
            capped = min(val, vmax)
            bh = (capped / vmax) * (panel_h - 38)
            bx = ox + 22 + s_idx * 62
            by = oy + panel_h - 14 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="{bar_w}" height="{max(2.0, bh):.1f}" rx="3" fill="{col}"/>')
            body.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#111827">{fmt.format(val)}</text>')
            short = ("Raw", "Von N.", "SHA-256")[s_idx]
            body.append(f'<text x="{bx + bar_w / 2:.1f}" y="{oy + panel_h - 2}" text-anchor="middle" font-size="9.5" fill="#4B5563">{short}</text>')

    # Caption footer with physical timing delta range
    jd = data["jitter_deltas"]
    body.append(
        f'<text x="{width // 2}" y="{height - 16}" text-anchor="middle" font-size="10" fill="#4B5563">'
        f'Physical timing probe (N={jd["sample_count"]:,}): min={jd["min_ns"]} ns, median={jd["median_ns"]} ns, '
        f'max={jd["max_ns"]} ns ({jd["distinct_values"]} distinct delta bins)</text>'
    )
    return _save_svg_and_pdf(_svg_wrap(width, height, body), fig_dir, "fig_jitter_ablation")


def _tex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def _write_latex_tables(data: dict[str, Any], tab_dir: Path) -> None:
    """Export all 4 auto-populated booktabs LaTeX tables from experimental JSON."""
    tab_dir.mkdir(parents=True, exist_ok=True)
    bench_map = {b["generator"]["id"]: b for b in data["benchmarks"]}

    # --- Table 1: Generator Taxonomy, Throughput, SP 800-90B, and NIST Pass Summary ---
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Generator Taxonomy, Throughput, NIST SP 800-90B Diagnostics (1 Mebibit), and NIST SP 800-22 Summary.}",
        r"\label{tab:generators}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}llrrrrcc@{}}",
        r"\toprule",
        r"\textbf{Generator} & \textbf{Category} & \textbf{MB/s} & \textbf{$H_1$ (B)} & \textbf{$H_\infty$ (B)} & \textbf{$P(1)$} & \textbf{RCT/APT} & \textbf{NIST} \\",
        r"\midrule",
    ]
    for entry in data["nist_800_22"]:
        gid = entry["generator"]["id"]
        b = bench_map[gid]
        e = b["entropy_90b"]
        name = _tex_escape(_SHORT_GEN_LABELS.get(gid, entry["generator"]["name"]))
        cat = _tex_escape(entry["generator"]["category"])
        health = ("P" if e["rct_passed"] else "F") + "/" + ("P" if e["apt_passed"] else "F")
        nist_s = f"{entry['tests_passed']}/{entry['tests_total']}"
        lines.append(
            f"{name} & {cat} & {b['throughput_mb_s']:.2f} & {e['shannon_entropy_byte']:.3f} & "
            f"{e['mcv_min_entropy_byte']:.2f} & {e['ones_ratio']:.4f} & {health} & {nist_s} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tab_dir / "tab_generators.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 2: Compact 12 x 15 NIST SP 800-22 Pass-Proportion Matrix ---
    entries = data["nist_800_22"]
    test_ids = [r["test_id"] for r in entries[0]["results"]]
    hdrs = [r"\rotatebox{65}{\textbf{" + _SHORT_TEST_LABELS[t] + "}}" for t in test_ids]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{NIST SP 800-22 Rev.~1a Pass Proportions (\\%) across $m={data['metadata']['num_streams']}$ Streams of $n=2^{{20}}$ Bits ($\\alpha={data['metadata']['alpha']}$). Bold entries pass both proportion (§4.2.1) and $P_T$ uniformity (§4.2.2); $^u$ denotes uniformity failure.}}",
        r"\label{tab:nist_matrix}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}l" + "r" * len(test_ids) + r"@{}}",
        r"\toprule",
        r"\textbf{Generator} & " + " & ".join(hdrs) + r" \\",
        r"\midrule",
    ]
    for entry in entries:
        gid = entry["generator"]["id"]
        row_cells = [_tex_escape(_SHORT_GEN_LABELS.get(gid, gid))]
        for r in entry["results"]:
            if r["applicable_sequences"] == 0:
                row_cells.append("--")
            else:
                pct = f"{r['pass_proportion'] * 100:.0f}"
                if r["overall_passed"]:
                    row_cells.append(f"\\textbf{{{pct}}}")
                elif r["proportion_passed"] and not r["uniformity_passed"]:
                    row_cells.append(f"{pct}$^u$")
                else:
                    row_cells.append(pct)
        lines.append(" & ".join(row_cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (tab_dir / "tab_nist_matrix.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 3: Validation Against Official NIST SP 800-22 Rev. 1a Worked Examples ---
    pi_100 = BitSequence.from_bitstring(
        "11001001000011111101101010100010001000010110100011"
        "00001000110100110001001100011001100010100010111000"
    )
    lr_128 = BitSequence.from_bitstring(
        "1100110000010101011011000100110011100000000000100100110101010001"
        "0001001111010110100000001101011111001100111001101101100010110010"
    )
    ser_10 = BitSequence.from_bitstring("0011011101")
    val_rows = [
        ("Frequency (Monobit)", "§2.1.8 ($\\pi_{100}$)", 0.109599, frequency_monobit(pi_100).p_value),
        ("Block Frequency ($M=10$)", "§2.2.8 ($\\pi_{100}$)", 0.706438, block_frequency(pi_100, block_size=10).p_value),
        ("Runs", "§2.3.8 ($\\pi_{100}$)", 0.500798, runs(pi_100).p_value),
        ("Longest Run ($M=8$)", "§2.4.8 ($128$-bit)", 0.180609, longest_run_of_ones(lr_128).p_value),
        ("Spectral DFT (Exact)", "§2.6.8 ($\\pi_{100}$)", 0.646355, spectral_dft(pi_100).p_value),
        ("Serial ($m=3, P_1$)", "§2.11.4 ($10$-bit)", 0.808792, serial(ser_10, block_len=3).details["p1"]),
        ("Serial ($m=3, P_2$)", "§2.11.4 ($10$-bit)", 0.670320, serial(ser_10, block_len=3).details["p2"]),
        ("Approx. Entropy ($m=2$)", "§2.12.8 ($\\pi_{100}$)", 0.235301, approximate_entropy(pi_100, block_len=2).p_value),
        ("Cusum (Forward)", "§2.13.8 ($\\pi_{100}$)", 0.219194, cumulative_sums(pi_100).details["p_forward"]),
        ("Cusum (Backward)", "§2.13.8 ($\\pi_{100}$)", 0.114866, cumulative_sums(pi_100).details["p_backward"]),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Validation of EntropyLab Against Official NIST SP 800-22 Rev.~1a Worked Examples.}",
        r"\label{tab:validation}",
        r"\small",
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"\textbf{NIST Test} & \textbf{Reference Vector} & \textbf{Reference $P$} & \textbf{EntropyLab $P$} & \textbf{$|\Delta P|$} \\",
        r"\midrule",
    ]
    for name, vec, ref_p, got_p in val_rows:
        lines.append(f"{name} & {vec} & {ref_p:.6f} & {got_p:.6f} & {abs(ref_p - got_p):.1e} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tab_dir / "tab_validation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 4: Cryptographic Failure Demonstrations ---
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Summary of Live Cryptographic Randomness Failure Demonstrations.}",
        r"\label{tab:crypto_demos}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrl@{}}",
        r"\toprule",
        r"\textbf{Demonstration} & \textbf{Observed Leakage} & \textbf{Time (ms)} & \textbf{OK} & \textbf{Recovered Secret} \\",
        r"\midrule",
    ]
    meta_map = {
        "ecdsa_nonce_attack": ("ECDSA P-256 Nonce Attack", "2 reused-nonce / 1 LCG sig", "Exact 256-bit P-256 key $d$"),
        "iv_reuse_attack": ("AES-CTR/GCM IV Reuse", "2 CTR/GCM ciphertexts", "Plaintext $P_2$, GHASH $H$, forged tag"),
        "mt19937_state_attack": ("MT19937 State Cloning", "624 32-bit outputs", "19,968-bit state, AES-256 key \\& IV"),
    }
    for demo in data["crypto_demos"]:
        short_title, obs, secret = meta_map.get(
            demo["demo_id"], (_tex_escape(demo["title"]), "Observed outputs", "Secret state")
        )
        status = r"\textbf{Yes}" if demo["succeeded"] else "No"
        lines.append(f"{short_title} & {obs} & {demo['elapsed_ms']:.2f} & {status} & {secret} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (tab_dir / "tab_crypto_demos.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all_figures_and_tables(
    results_json: str | Path = "results/experiment_results.json",
    report_dir: str | Path = "report",
) -> list[Path]:
    """Generate all vector PDF figures and LaTeX tables from experimental JSON."""
    data = json.loads(Path(results_json).read_text(encoding="utf-8"))
    report_path = Path(report_dir)
    fig_dir = report_path / "figures"
    tab_dir = report_path / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        _make_nist_heatmap(data, fig_dir),
        _make_pvalue_histograms(data, fig_dir),
        _make_throughput_entropy(data, fig_dir),
        _make_bitmaps_and_autocorr(data, fig_dir),
        _make_jitter_ablation(data, fig_dir),
    ]
    _write_latex_tables(data, tab_dir)
    return outputs
