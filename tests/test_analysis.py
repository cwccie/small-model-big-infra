"""Tests for the analysis module."""

from __future__ import annotations

from small_model_big_infra.analysis import (
    build_comparison_dataframe,
    compute_pareto_frontier,
    generate_deployment_recommendations,
    summarize_by_model,
)
from small_model_big_infra.benchmark import run_full_benchmark
from small_model_big_infra.models import QuantizationLevel


class TestParetoFrontier:
    def test_pareto_has_entries(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        pareto = compute_pareto_frontier(run)
        assert len(pareto) > 0

    def test_pareto_has_optimal_points(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        pareto = compute_pareto_frontier(run)
        optimal = [p for p in pareto if p.is_pareto_optimal]
        assert len(optimal) >= 1

    def test_pareto_accuracy_range(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        pareto = compute_pareto_frontier(run)
        for p in pareto:
            assert 0.0 <= p.accuracy <= 1.0
            assert p.latency_ms > 0


class TestDeploymentRecommendations:
    def test_default_budgets(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        recs = generate_deployment_recommendations(run)
        assert len(recs) == 4  # 4 default budget tiers

    def test_custom_budgets(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        recs = generate_deployment_recommendations(run, memory_budgets=[1024, 8192])
        assert len(recs) == 2

    def test_recommendation_has_rationale(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        recs = generate_deployment_recommendations(run)
        for rec in recs:
            assert rec.rationale


class TestComparisonDataframe:
    def test_dataframe_shape(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        df = build_comparison_dataframe(run)
        assert len(df) == 12  # 3 models x 4 tasks
        assert "model_id" in df.columns
        assert "exact_accuracy" in df.columns

    def test_dataframe_values(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        df = build_comparison_dataframe(run)
        assert all(0.0 <= v <= 1.0 for v in df["exact_accuracy"])
        assert all(v > 0 for v in df["mean_latency_ms"])


class TestSummarizeByModel:
    def test_summary_has_all_models(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        summary = summarize_by_model(run)
        assert "phi-4-mini" in summary
        assert "gemma-3-4b" in summary
        assert "qwen3-3b" in summary

    def test_summary_metrics(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        summary = summarize_by_model(run)
        for _model_id, stats in summary.items():
            assert "mean_accuracy" in stats
            assert "mean_latency_ms" in stats
            assert stats["num_tasks"] == 4
