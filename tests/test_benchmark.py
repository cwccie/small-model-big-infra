"""Tests for the benchmark harness."""

from __future__ import annotations

from small_model_big_infra.benchmark import (
    BenchmarkHarness,
    run_full_benchmark,
)
from small_model_big_infra.models import QuantizationLevel, create_mock_model
from small_model_big_infra.tasks import TaskType


class TestBenchmarkHarness:
    def test_run_single_model_single_task(self) -> None:
        model = create_mock_model("phi-4-mini")
        harness = BenchmarkHarness(
            models=[model],
            task_types=[TaskType.CONFIG_PARSING],
        )
        run = harness.run()
        assert len(run.task_results) == 1
        result = run.task_results[0]
        assert result.task_type == TaskType.CONFIG_PARSING
        assert result.model_id == "phi-4-mini"
        assert len(result.sample_results) == 3

    def test_run_all_models_all_tasks(self) -> None:
        run = run_full_benchmark(QuantizationLevel.Q4_K_M)
        # 3 models x 4 tasks = 12 task results
        assert len(run.task_results) == 12

    def test_task_result_has_metrics(self) -> None:
        run = run_full_benchmark()
        for tr in run.task_results:
            assert 0.0 <= tr.mean_exact_accuracy <= 1.0
            assert 0.0 <= tr.mean_partial_accuracy <= 1.0
            assert tr.mean_latency_ms > 0
            assert tr.total_tokens > 0


class TestBenchmarkRun:
    def test_to_dict(self) -> None:
        run = run_full_benchmark()
        data = run.to_dict()
        assert "metadata" in data
        assert "results" in data
        assert len(data["results"]) == 12

    def test_to_json(self) -> None:
        run = run_full_benchmark()
        json_str = run.to_json()
        assert '"metadata"' in json_str
        assert '"results"' in json_str

    def test_save_and_load(self, tmp_path) -> None:
        run = run_full_benchmark()
        out_path = tmp_path / "results.json"
        run.save(out_path)
        assert out_path.exists()
        assert out_path.stat().st_size > 100
