"""Analysis module: Pareto frontier, deployment recommendations, comparison tables.

Computes accuracy-vs-latency Pareto frontiers, generates memory-constrained
deployment recommendations, and produces summary statistics for reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from small_model_big_infra.benchmark import BenchmarkRun, TaskResult
from small_model_big_infra.simulator import SimulationResult, simulate_all


@dataclass(frozen=True)
class ParetoPoint:
    """A point on the accuracy-latency Pareto frontier."""

    model_id: str
    quantization: str
    accuracy: float
    latency_ms: float
    is_pareto_optimal: bool


@dataclass(frozen=True)
class DeploymentRecommendation:
    """Deployment recommendation for a memory-constrained environment."""

    memory_budget_mb: int
    recommended_model: str
    recommended_quant: str
    expected_accuracy: float
    expected_tps: float
    memory_usage_mb: float
    rationale: str


def compute_pareto_frontier(
    run: BenchmarkRun,
) -> list[ParetoPoint]:
    """Identify Pareto-optimal model-quantization combinations.

    A point is Pareto-optimal if no other point has both higher accuracy
    and lower latency.

    Args:
        run: Completed benchmark run with task results.

    Returns:
        List of ParetoPoint with optimality flags.
    """
    # Aggregate per model-quant combination
    combos: dict[tuple[str, str], list[TaskResult]] = {}
    for tr in run.task_results:
        key = (tr.model_id, tr.quantization)
        combos.setdefault(key, []).append(tr)

    points: list[ParetoPoint] = []
    for (model_id, quant), results in combos.items():
        accuracies = [r.mean_partial_accuracy for r in results]
        latencies = [r.mean_latency_ms for r in results]
        avg_acc = float(np.mean(accuracies))
        avg_lat = float(np.mean(latencies))
        points.append(ParetoPoint(
            model_id=model_id,
            quantization=quant,
            accuracy=round(avg_acc, 4),
            latency_ms=round(avg_lat, 2),
            is_pareto_optimal=False,  # Will be set below
        ))

    # Identify Pareto front: a point is optimal if no other dominates it
    optimal_points: list[ParetoPoint] = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            # q dominates p if q has >= accuracy AND <= latency (strict in at least one)
            if (
                q.accuracy >= p.accuracy
                and q.latency_ms <= p.latency_ms
                and (q.accuracy > p.accuracy or q.latency_ms < p.latency_ms)
            ):
                dominated = True
                break
        optimal_points.append(ParetoPoint(
            model_id=p.model_id,
            quantization=p.quantization,
            accuracy=p.accuracy,
            latency_ms=p.latency_ms,
            is_pareto_optimal=not dominated,
        ))

    return sorted(optimal_points, key=lambda p: (-p.accuracy, p.latency_ms))


def generate_deployment_recommendations(
    run: BenchmarkRun,
    memory_budgets: list[int] | None = None,
) -> list[DeploymentRecommendation]:
    """Generate deployment recommendations for various memory constraints.

    For each memory budget, identifies the best model-quantization combination
    that fits within the budget and maximizes accuracy.

    Args:
        run: Completed benchmark run.
        memory_budgets: List of memory budgets in MB (default: common tiers).

    Returns:
        List of recommendations, one per budget tier.
    """
    if memory_budgets is None:
        memory_budgets = [2048, 4096, 8192, 16384]

    sim_results = simulate_all()
    pareto = compute_pareto_frontier(run)

    # Build accuracy lookup from benchmark
    acc_lookup: dict[tuple[str, str], float] = {}
    for p in pareto:
        acc_lookup[(p.model_id, p.quantization)] = p.accuracy

    recommendations: list[DeploymentRecommendation] = []
    for budget in memory_budgets:
        # Filter simulations that fit in budget
        viable = [
            s for s in sim_results
            if s.memory_footprint_mb <= budget and s.tokens_per_second > 5.0
        ]
        if not viable:
            recommendations.append(DeploymentRecommendation(
                memory_budget_mb=budget,
                recommended_model="none",
                recommended_quant="N/A",
                expected_accuracy=0.0,
                expected_tps=0.0,
                memory_usage_mb=0.0,
                rationale=f"No model fits within {budget}MB with acceptable throughput.",
            ))
            continue

        # Pick the one with best accuracy (among viable)
        best: SimulationResult | None = None
        best_acc = -1.0
        for s in viable:
            acc = acc_lookup.get((s.model_id, s.quantization), 0.5)
            if acc > best_acc:
                best_acc = acc
                best = s

        assert best is not None
        recommendations.append(DeploymentRecommendation(
            memory_budget_mb=budget,
            recommended_model=best.model_id,
            recommended_quant=best.quantization,
            expected_accuracy=round(best_acc, 4),
            expected_tps=best.tokens_per_second,
            memory_usage_mb=best.memory_footprint_mb,
            rationale=(
                f"{best.model_id} at {best.quantization} uses "
                f"{best.memory_footprint_mb:.0f}MB ({best.memory_footprint_mb/budget*100:.0f}% "
                f"of budget) with {best.tokens_per_second:.1f} tok/s throughput."
            ),
        ))

    return recommendations


def build_comparison_dataframe(run: BenchmarkRun) -> pd.DataFrame:
    """Build a comparison DataFrame from benchmark results.

    Args:
        run: Completed benchmark run.

    Returns:
        DataFrame with columns for model, task, quantization, accuracy, latency.
    """
    rows: list[dict[str, Any]] = []
    for tr in run.task_results:
        rows.append({
            "model_id": tr.model_id,
            "task": tr.task_type.value,
            "quantization": tr.quantization,
            "exact_accuracy": round(tr.mean_exact_accuracy, 4),
            "partial_accuracy": round(tr.mean_partial_accuracy, 4),
            "mean_latency_ms": round(tr.mean_latency_ms, 2),
            "p95_latency_ms": round(tr.p95_latency_ms, 2),
            "num_samples": len(tr.sample_results),
        })
    return pd.DataFrame(rows)


def summarize_by_model(run: BenchmarkRun) -> dict[str, dict[str, float]]:
    """Produce per-model summary statistics across all tasks.

    Args:
        run: Completed benchmark run.

    Returns:
        Dict mapping model_id to aggregated metrics.
    """
    model_results: dict[str, list[TaskResult]] = {}
    for tr in run.task_results:
        model_results.setdefault(tr.model_id, []).append(tr)

    summary: dict[str, dict[str, float]] = {}
    for model_id, results in model_results.items():
        accuracies = [r.mean_partial_accuracy for r in results]
        latencies = [r.mean_latency_ms for r in results]
        summary[model_id] = {
            "mean_accuracy": round(float(np.mean(accuracies)), 4),
            "std_accuracy": round(float(np.std(accuracies)), 4),
            "mean_latency_ms": round(float(np.mean(latencies)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            "num_tasks": len(results),
        }
    return summary
