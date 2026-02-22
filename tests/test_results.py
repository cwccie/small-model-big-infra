"""Tests for pre-computed results module."""

from __future__ import annotations

from small_model_big_infra.results import get_precomputed_results, save_precomputed_results


class TestPrecomputedResults:
    def test_structure(self) -> None:
        data = get_precomputed_results()
        assert "metadata" in data
        assert "results" in data
        assert "simulation_summary" in data
        assert "deployment_recommendations" in data

    def test_result_count(self) -> None:
        data = get_precomputed_results()
        assert len(data["results"]) == 12  # 3 models x 4 tasks

    def test_all_models_present(self) -> None:
        data = get_precomputed_results()
        model_ids = {r["model_id"] for r in data["results"]}
        assert model_ids == {"phi-4-mini", "gemma-3-4b", "qwen3-3b"}

    def test_all_tasks_present(self) -> None:
        data = get_precomputed_results()
        task_types = {r["task_type"] for r in data["results"]}
        assert task_types == {
            "config_parsing",
            "log_classification",
            "cve_analysis",
            "intent_extraction",
        }

    def test_save(self, tmp_path) -> None:
        out = tmp_path / "results.json"
        save_precomputed_results(out)
        assert out.exists()
        assert out.stat().st_size > 100
