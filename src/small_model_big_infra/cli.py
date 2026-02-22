"""Command-line interface for the SLM benchmark suite.

Provides three subcommands:
  - slm-bench run: Execute benchmarks and save results
  - slm-bench compare: Compare models side-by-side
  - slm-bench report: Generate analysis report
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import click

from small_model_big_infra.analysis import (
    build_comparison_dataframe,
    compute_pareto_frontier,
    generate_deployment_recommendations,
    summarize_by_model,
)
from small_model_big_infra.benchmark import run_full_benchmark
from small_model_big_infra.models import QuantizationLevel
from small_model_big_infra.simulator import simulate_all

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    """Configure logging based on verbosity flag."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _quant_from_str(value: str) -> QuantizationLevel:
    """Parse quantization string to enum."""
    mapping = {
        "q4": QuantizationLevel.Q4_K_M,
        "q4_k_m": QuantizationLevel.Q4_K_M,
        "q5": QuantizationLevel.Q5_K_M,
        "q5_k_m": QuantizationLevel.Q5_K_M,
        "q8": QuantizationLevel.Q8_0,
        "q8_0": QuantizationLevel.Q8_0,
        "fp16": QuantizationLevel.FP16,
    }
    key = value.lower().strip()
    if key not in mapping:
        msg = f"Unknown quantization: {value}. Options: {list(mapping.keys())}"
        raise click.BadParameter(msg)
    return mapping[key]


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging.")
@click.pass_context
def cli(ctx: click.Context, verbose: bool) -> None:
    """SLM Benchmark: Evaluate small language models on infrastructure NLP tasks."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    _setup_logging(verbose)


@cli.command()
@click.option(
    "--quantization", "-q",
    default="q4",
    help="Quantization level: q4, q5, q8, fp16 (default: q4).",
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    default=None,
    help="Output path for results JSON.",
)
@click.pass_context
def run(ctx: click.Context, quantization: str, output: str | None) -> None:
    """Execute the benchmark suite across all models and tasks."""
    quant = _quant_from_str(quantization)
    logger.info("Running benchmark with quantization=%s", quant.value)

    benchmark_run = run_full_benchmark(quant)

    result_json = benchmark_run.to_json()

    if output:
        out_path = Path(output)
        benchmark_run.save(out_path)
        logger.info("Results saved to %s", out_path)
    else:
        click.echo(result_json)


@cli.command()
@click.option(
    "--quantization", "-q",
    default="q4",
    help="Quantization level for comparison.",
)
@click.option("--format", "fmt", type=click.Choice(["table", "json"]), default="table")
@click.pass_context
def compare(ctx: click.Context, quantization: str, fmt: str) -> None:
    """Compare models side-by-side on all tasks."""
    quant = _quant_from_str(quantization)
    logger.info("Running comparison at quantization=%s", quant.value)

    benchmark_run = run_full_benchmark(quant)
    df = build_comparison_dataframe(benchmark_run)

    if fmt == "json":
        click.echo(df.to_json(orient="records", indent=2))
    else:
        # Format as aligned text table
        summary = summarize_by_model(benchmark_run)
        lines: list[str] = []
        lines.append("")
        lines.append("=" * 72)
        lines.append("  SLM Infrastructure Benchmark -- Model Comparison")
        lines.append(f"  Quantization: {quant.value}")
        lines.append("=" * 72)
        lines.append("")
        header = f"{'Model':<20} {'Accuracy':>10} {'Std':>8} {'Latency':>12} {'Tasks':>6}"
        lines.append(header)
        lines.append("-" * 60)
        for model_id, stats in sorted(summary.items()):
            lines.append(
                f"{model_id:<20} "
                f"{stats['mean_accuracy']:>10.4f} "
                f"{stats['std_accuracy']:>8.4f} "
                f"{stats['mean_latency_ms']:>10.2f}ms "
                f"{stats['num_tasks']:>6}"
            )
        lines.append("")

        # Per-task breakdown
        lines.append("Per-Task Breakdown:")
        lines.append("-" * 72)
        task_header = (
            f"{'Task':<22} {'Model':<16} {'Exact':>8} {'Partial':>8} {'Latency':>10}"
        )
        lines.append(task_header)
        lines.append("-" * 72)
        for _, row in df.iterrows():
            lines.append(
                f"{row['task']:<22} "
                f"{row['model_id']:<16} "
                f"{row['exact_accuracy']:>8.4f} "
                f"{row['partial_accuracy']:>8.4f} "
                f"{row['mean_latency_ms']:>8.2f}ms"
            )
        lines.append("")
        click.echo("\n".join(lines))


@cli.command()
@click.option(
    "--quantization", "-q",
    default="q4",
    help="Quantization level for analysis.",
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    default=None,
    help="Output path for report JSON.",
)
@click.pass_context
def report(ctx: click.Context, quantization: str, output: str | None) -> None:
    """Generate analysis report with Pareto frontier and deployment recommendations."""
    quant = _quant_from_str(quantization)
    logger.info("Generating report at quantization=%s", quant.value)

    benchmark_run = run_full_benchmark(quant)
    pareto = compute_pareto_frontier(benchmark_run)
    recommendations = generate_deployment_recommendations(benchmark_run)
    sim_results = simulate_all()
    model_summary = summarize_by_model(benchmark_run)

    report_data: dict[str, Any] = {
        "benchmark": benchmark_run.to_dict(),
        "pareto_frontier": [
            {
                "model_id": p.model_id,
                "quantization": p.quantization,
                "accuracy": p.accuracy,
                "latency_ms": p.latency_ms,
                "pareto_optimal": p.is_pareto_optimal,
            }
            for p in pareto
        ],
        "deployment_recommendations": [
            {
                "memory_budget_mb": r.memory_budget_mb,
                "model": r.recommended_model,
                "quantization": r.recommended_quant,
                "accuracy": r.expected_accuracy,
                "tps": r.expected_tps,
                "memory_mb": r.memory_usage_mb,
                "rationale": r.rationale,
            }
            for r in recommendations
        ],
        "simulation_summary": [
            {
                "model": s.model_id,
                "hardware": s.hardware,
                "quant": s.quantization,
                "tps": s.tokens_per_second,
                "ttft_ms": s.time_to_first_token_ms,
                "memory_mb": s.memory_footprint_mb,
                "viable": s.deployment_viable,
            }
            for s in sim_results
        ],
        "model_summary": model_summary,
    }

    result_json = json.dumps(report_data, indent=2)

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result_json)
        logger.info("Report saved to %s", out_path)
    else:
        click.echo(result_json)
