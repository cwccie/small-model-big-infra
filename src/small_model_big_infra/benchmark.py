"""Benchmark harness for per-task, per-model evaluation.

Orchestrates evaluation runs across all combinations of models, tasks,
and quantization levels, collecting accuracy, latency, and memory metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from small_model_big_infra.models import (
    BaseModel,
    InferenceResult,
    QuantizationLevel,
    create_mock_model,
)
from small_model_big_infra.tasks import (
    EvaluationDataset,
    Sample,
    TaskDefinition,
    TaskType,
    get_task_definition,
    score_exact_match,
    score_partial_credit,
)


@dataclass
class SampleResult:
    """Result of evaluating a single sample."""

    sample: Sample
    model_id: str
    quantization: str
    predicted: dict[str, Any]
    exact_score: float
    partial_score: float
    latency_ms: float
    tokens_generated: int


@dataclass
class TaskResult:
    """Aggregated results for one task type with one model."""

    task_type: TaskType
    model_id: str
    quantization: str
    sample_results: list[SampleResult]
    mean_exact_accuracy: float = 0.0
    mean_partial_accuracy: float = 0.0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        if self.sample_results:
            exact_scores = [r.exact_score for r in self.sample_results]
            partial_scores = [r.partial_score for r in self.sample_results]
            latencies = [r.latency_ms for r in self.sample_results]

            self.mean_exact_accuracy = float(np.mean(exact_scores))
            self.mean_partial_accuracy = float(np.mean(partial_scores))
            self.mean_latency_ms = float(np.mean(latencies))
            self.p95_latency_ms = float(np.percentile(latencies, 95))
            self.total_tokens = sum(r.tokens_generated for r in self.sample_results)


@dataclass
class BenchmarkRun:
    """Complete benchmark run across all models and tasks."""

    task_results: list[TaskResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the benchmark run to a dictionary."""
        results = []
        for tr in self.task_results:
            results.append({
                "task_type": tr.task_type.value,
                "model_id": tr.model_id,
                "quantization": tr.quantization,
                "mean_exact_accuracy": round(tr.mean_exact_accuracy, 4),
                "mean_partial_accuracy": round(tr.mean_partial_accuracy, 4),
                "mean_latency_ms": round(tr.mean_latency_ms, 2),
                "p95_latency_ms": round(tr.p95_latency_ms, 2),
                "total_tokens": tr.total_tokens,
                "num_samples": len(tr.sample_results),
            })
        return {
            "metadata": self.metadata,
            "results": results,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: Path) -> None:
        """Write results to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())


class BenchmarkHarness:
    """Orchestrates benchmark evaluation across models and tasks.

    Args:
        models: List of model instances to evaluate.
        task_types: Task types to benchmark (default: all).
        dataset: Optional custom evaluation dataset.
    """

    def __init__(
        self,
        models: list[BaseModel],
        task_types: list[TaskType] | None = None,
        dataset: EvaluationDataset | None = None,
    ):
        self.models = models
        self.task_types = task_types or list(TaskType)
        self.dataset = dataset or EvaluationDataset.build_full()

    def run(self) -> BenchmarkRun:
        """Execute the full benchmark suite.

        Returns:
            BenchmarkRun with results for every model-task combination.
        """
        run = BenchmarkRun(
            metadata={
                "num_models": len(self.models),
                "num_tasks": len(self.task_types),
                "total_samples": len(self.dataset.samples),
            }
        )

        for model in self.models:
            for task_type in self.task_types:
                task_def = get_task_definition(task_type)
                samples = self.dataset.filter_by_task(task_type)
                task_result = self._evaluate_task(model, task_def, samples)
                run.task_results.append(task_result)

        return run

    def _evaluate_task(
        self,
        model: BaseModel,
        task_def: TaskDefinition,
        samples: list[Sample],
    ) -> TaskResult:
        """Evaluate a single model on a single task.

        Args:
            model: Model instance to evaluate.
            task_def: Task definition with prompt template.
            samples: Evaluation samples for this task.

        Returns:
            TaskResult with per-sample and aggregated metrics.
        """
        sample_results: list[SampleResult] = []

        for sample in samples:
            prompt = task_def.prompt_template.format(input=sample.input_text)
            result: InferenceResult = model.generate(prompt)
            predicted = result.parsed_output

            exact = score_exact_match(sample.expected_output, predicted)
            partial = score_partial_credit(sample.expected_output, predicted)

            sample_results.append(SampleResult(
                sample=sample,
                model_id=model.model_id,
                quantization=model.quantization.value,
                predicted=predicted,
                exact_score=exact,
                partial_score=partial,
                latency_ms=result.latency_ms,
                tokens_generated=result.tokens_generated,
            ))

        return TaskResult(
            task_type=task_def.task_type,
            model_id=model.model_id,
            quantization=model.quantization.value,
            sample_results=sample_results,
        )


def run_full_benchmark(
    quantization: QuantizationLevel = QuantizationLevel.Q4_K_M,
) -> BenchmarkRun:
    """Convenience function to run the complete benchmark suite.

    Creates mock models for all three SLMs at the specified quantization
    level and evaluates across all task types.

    Args:
        quantization: GGUF quantization level for all models.

    Returns:
        Complete BenchmarkRun with all results.
    """
    models = [
        create_mock_model("phi-4-mini", quantization),
        create_mock_model("gemma-3-4b", quantization),
        create_mock_model("qwen3-3b", quantization),
    ]
    harness = BenchmarkHarness(models=models)
    return harness.run()
