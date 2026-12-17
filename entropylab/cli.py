"""Command-line interface for EntropyLab built with Click and Rich."""

from __future__ import annotations

import json
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from entropylab.crypto_demos import run_all_demos
from entropylab.generators import REGISTRY
from entropylab.reporting import (
    benchmark_generators,
    generate_all_figures_and_tables,
    run_full_experiment,
)
from entropylab.stats import (
    BitSequence,
    analyze_entropy_90b,
    evaluate_generator_nist,
    run_all_nist_tests,
)
from entropylab.web import run_server

console = Console()


@click.group()
def cli() -> None:
    """EntropyLab: Pure-Python RNG, NIST SP 800-22/90B Testing, and Cryptographic Attack Suite."""


@cli.command("list")
def list_generators_cmd() -> None:
    """List all 12 registered random number generators."""
    table = Table(title="EntropyLab Registered Random Number Generators")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Name")
    table.add_column("Category", style="magenta")
    table.add_column("Crypto", justify="center")
    table.add_column("Seedable", justify="center")
    table.add_column("Entropy Source")

    for spec in REGISTRY.list_specs():
        table.add_row(
            spec.id,
            spec.name,
            spec.category,
            "Yes" if spec.cryptographic else "No",
            "Yes" if spec.seedable else "No",
            spec.entropy_source,
        )
    console.print(table)


@cli.command("test")
@click.argument("target")
@click.option("--bits", default=1 << 20, show_default=True, help="Bits per stream (default 2^20 = 1,048,576).")
@click.option("--streams", default=1, show_default=True, help="Number of independent streams (m).")
@click.option("--alpha", default=0.01, show_default=True, help="Significance level.")
@click.option("--seed", default=20260409, type=int, help="Deterministic base seed for seedable generators.")
@click.option("--json-out", type=click.Path(), default=None, help="Optional path to export JSON output.")
def test_cmd(target: str, bits: int, streams: int, alpha: float, seed: int, json_out: str | None) -> None:
    """Run all 15 NIST SP 800-22 tests and SP 800-90B diagnostics on a generator ID or binary file."""
    file_path = Path(target)
    if file_path.is_file():
        raw = file_path.read_bytes()
        seq = BitSequence.from_bytes(raw, min(bits, len(raw) * 8))
        outcomes = run_all_nist_tests(seq, alpha=alpha)
        diag = analyze_entropy_90b(seq.data)
        _print_single_stream(f"File: {file_path}", outcomes, diag.to_dict())
        if json_out:
            Path(json_out).write_text(
                json.dumps({"nist": [o.to_dict() for o in outcomes], "entropy_90b": diag.to_dict()}, indent=2),
                encoding="utf-8",
            )
        return

    spec = REGISTRY.get_spec(target)
    if streams == 1:
        gen = REGISTRY.create(target, seed=seed if spec.seedable else None)
        buf = gen.next_bits(bits)
        seq = BitSequence.from_bytes(buf, bits)
        outcomes = run_all_nist_tests(seq, alpha=alpha)
        diag = analyze_entropy_90b(seq.data)
        _print_single_stream(spec.name, outcomes, diag.to_dict())
        payload = {"generator": spec.to_dict(), "nist": [o.to_dict() for o in outcomes], "entropy_90b": diag.to_dict()}
    else:
        payload = evaluate_generator_nist(target, num_streams=streams, num_bits=bits, alpha=alpha, base_seed=seed)
        table = Table(title=f"NIST SP 800-22 Two-Level: {spec.name} (m={streams}, n={bits:,})")
        table.add_column("§")
        table.add_column("Test")
        table.add_column("Pass Prop", justify="right")
        table.add_column("P_T Unif", justify="right")
        table.add_column("Status", justify="center")
        for r in payload["results"]:
            status = "[green]PASS[/green]" if r["overall_passed"] else "[red]FAIL[/red]"
            table.add_row(
                r["nist_section"],
                r["name"],
                f"{r['pass_proportion'] * 100:.1f}% ({r['pass_count']}/{r['applicable_sequences']})",
                f"{r['p_value_uniformity']:.4f}",
                status,
            )
        console.print(table)
        console.print(f"Summary: [bold]{payload['tests_passed']}/{payload['tests_total']}[/bold] tests passed.")

    if json_out:
        Path(json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _print_single_stream(title: str, outcomes: list, diag: dict) -> None:
    table = Table(title=f"NIST SP 800-22 Single Stream — {title}")
    table.add_column("§")
    table.add_column("Test")
    table.add_column("P-Value", justify="right")
    table.add_column("Status", justify="center")
    for o in outcomes:
        if not o.applicable:
            status = "[yellow]N/A[/yellow]"
        elif o.passed:
            status = "[green]PASS[/green]"
        else:
            status = "[red]FAIL[/red]"
        table.add_row(o.nist_section, o.name, f"{o.p_value:.6f}" if o.applicable else "—", status)
    console.print(table)
    console.print(
        f"SP 800-90B: Shannon={diag['shannon_entropy_byte']:.4f} b/B | "
        f"MCV H_inf={diag['mcv_min_entropy_byte']:.3f} b/B | "
        f"P(1)={diag['ones_ratio']:.5f} | "
        f"RCT={'PASS' if diag['rct_passed'] else 'FAIL'} | "
        f"APT={'PASS' if diag['apt_passed'] else 'FAIL'}"
    )


@cli.command("benchmark")
def benchmark_cmd() -> None:
    """Benchmark throughput (MB/s) and NIST SP 800-90B entropy across all 12 generators."""
    results = benchmark_generators()
    table = Table(title="Generator Throughput & NIST SP 800-90B Diagnostics (1 Mebibit)")
    table.add_column("Generator")
    table.add_column("Category")
    table.add_column("MB/s", justify="right")
    table.add_column("Shannon", justify="right")
    table.add_column("MCV H_inf", justify="right")
    table.add_column("P(1)", justify="right")
    table.add_column("RCT/APT", justify="center")
    for r in results:
        e = r["entropy_90b"]
        health = ("P" if e["rct_passed"] else "F") + "/" + ("P" if e["apt_passed"] else "F")
        table.add_row(
            r["generator"]["name"],
            r["generator"]["category"],
            f"{r['throughput_mb_s']:.2f}",
            f"{e['shannon_entropy_byte']:.4f}",
            f"{e['mcv_min_entropy_byte']:.3f}",
            f"{e['ones_ratio']:.5f}",
            health,
        )
    console.print(table)


@cli.command("experiment")
@click.option("--streams", default=100, show_default=True, help="Streams per generator (NIST §4.2 recommends >=55).")
@click.option("--bits", default=1 << 20, show_default=True, help="Bits per stream (default 2^20 = 1,048,576).")
@click.option("--alpha", default=0.01, show_default=True, help="Significance level.")
@click.option("--out", default="results", show_default=True, help="Output directory for JSON and CSV.")
@click.option("--workers", default=None, type=int, help="Max worker processes (defaults to CPU core count).")
def experiment_cmd(streams: int, bits: int, alpha: float, out: str, workers: int | None) -> None:
    """Run the full 5-protocol experimental study across all 12 generators."""
    run_full_experiment(
        num_streams=streams,
        num_bits=bits,
        alpha=alpha,
        out_dir=out,
        max_workers=workers,
        progress_cb=lambda msg: console.print(msg),
    )


@cli.command("demo")
def demo_cmd() -> None:
    """Execute all three cryptographic key, nonce, and IV failure demonstrations."""
    for report in run_all_demos():
        badge = "[green]VERIFIED[/green]" if report.succeeded else "[red]FAILED[/red]"
        console.rule(f"{report.title} ({badge} · {report.elapsed_ms:.2f} ms)")
        console.print(f"[bold]Summary:[/bold] {report.summary}")
        console.print(f"[bold]Mitigation:[/bold] {report.mitigation}")
        for k, v in report.artifacts.items():
            console.print(f"  [cyan]{k}[/cyan]: {v}")


@cli.command("figures")
@click.option("--results", default="results/experiment_results.json", show_default=True)
@click.option("--report-dir", default="report", show_default=True)
def figures_cmd(results: str, report_dir: str) -> None:
    """Generate publication-quality vector PDF figures and LaTeX tables from experimental JSON."""
    pdfs = generate_all_figures_and_tables(results_json=results, report_dir=report_dir)
    for p in pdfs:
        console.print(f"Generated [green]{p}[/green]")
    console.print(f"Exported LaTeX tables to [green]{Path(report_dir) / 'tables'}[/green]")


@cli.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8080, show_default=True)
@click.option("--results", default="results/experiment_results.json", show_default=True)
def serve_cmd(host: str, port: int, results: str) -> None:
    """Launch the offline interactive EntropyLab web dashboard."""
    console.print(f"Serving EntropyLab dashboard at [bold cyan]http://{host}:{port}[/bold cyan] (Ctrl+C to stop)")
    run_server(host=host, port=port, results_file=results)
