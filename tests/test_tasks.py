"""Tests for task definitions and scoring functions."""

from __future__ import annotations

from small_model_big_infra.tasks import (
    CONFIG_PARSING_SAMPLES,
    CVE_ANALYSIS_SAMPLES,
    INTENT_EXTRACTION_SAMPLES,
    LOG_CLASSIFICATION_SAMPLES,
    EvaluationDataset,
    TaskType,
    get_all_task_definitions,
    get_task_definition,
    parse_model_output,
    score_exact_match,
    score_partial_credit,
)


class TestScoreExactMatch:
    def test_perfect_match(self) -> None:
        expected = {"a": 1, "b": "hello"}
        predicted = {"a": 1, "b": "hello"}
        assert score_exact_match(expected, predicted) == 1.0

    def test_no_match(self) -> None:
        expected = {"a": 1, "b": "hello"}
        predicted = {"a": 2, "b": "world"}
        assert score_exact_match(expected, predicted) == 0.0

    def test_partial_match(self) -> None:
        expected = {"a": 1, "b": "hello", "c": True}
        predicted = {"a": 1, "b": "world", "c": True}
        assert abs(score_exact_match(expected, predicted) - 2.0 / 3.0) < 1e-9

    def test_empty_expected(self) -> None:
        assert score_exact_match({}, {}) == 1.0
        assert score_exact_match({}, {"a": 1}) == 0.0

    def test_missing_keys(self) -> None:
        expected = {"a": 1, "b": 2}
        predicted = {"a": 1}
        assert score_exact_match(expected, predicted) == 0.5


class TestScorePartialCredit:
    def test_list_intersection(self) -> None:
        expected = {"items": ["a", "b", "c"]}
        predicted = {"items": ["b", "c", "d"]}
        # intersection = {b, c}, union = {a, b, c, d}
        # credit = 2/4 = 0.5
        assert abs(score_partial_credit(expected, predicted) - 0.5) < 1e-9

    def test_scalar_match(self) -> None:
        expected = {"severity": "critical", "port": 22}
        predicted = {"severity": "critical", "port": 22}
        assert score_partial_credit(expected, predicted) == 1.0

    def test_empty_expected(self) -> None:
        assert score_partial_credit({}, {}) == 1.0

    def test_missing_predicted_keys(self) -> None:
        expected = {"a": 1, "b": 2}
        predicted = {}
        assert score_partial_credit(expected, predicted) == 0.0


class TestParseModelOutput:
    def test_valid_json(self) -> None:
        raw = '{"key": "value", "num": 42}'
        result = parse_model_output(raw)
        assert result == {"key": "value", "num": 42}

    def test_markdown_fenced(self) -> None:
        raw = '```json\n{"key": "value"}\n```'
        result = parse_model_output(raw)
        assert result == {"key": "value"}

    def test_invalid_json(self) -> None:
        raw = "This is not JSON at all"
        result = parse_model_output(raw)
        assert result == {}

    def test_empty_string(self) -> None:
        result = parse_model_output("")
        assert result == {}


class TestTaskDefinitions:
    def test_all_task_types_have_definitions(self) -> None:
        for task_type in TaskType:
            defn = get_task_definition(task_type)
            assert defn.task_type == task_type
            assert defn.name
            assert defn.description
            assert defn.prompt_template
            assert "{input}" in defn.prompt_template

    def test_all_definitions_have_samples(self) -> None:
        for defn in get_all_task_definitions():
            assert len(defn.samples) >= 2, f"{defn.name} has fewer than 2 samples"

    def test_sample_counts(self) -> None:
        assert len(CONFIG_PARSING_SAMPLES) == 3
        assert len(LOG_CLASSIFICATION_SAMPLES) == 3
        assert len(CVE_ANALYSIS_SAMPLES) == 3
        assert len(INTENT_EXTRACTION_SAMPLES) == 3


class TestEvaluationDataset:
    def test_build_full(self) -> None:
        dataset = EvaluationDataset.build_full()
        assert len(dataset.samples) == 12  # 3 samples x 4 tasks

    def test_filter_by_task(self) -> None:
        dataset = EvaluationDataset.build_full()
        config_samples = dataset.filter_by_task(TaskType.CONFIG_PARSING)
        assert len(config_samples) == 3
        assert all(s.task_type == TaskType.CONFIG_PARSING for s in config_samples)

    def test_filter_by_difficulty(self) -> None:
        dataset = EvaluationDataset.build_full()
        easy = dataset.filter_by_difficulty("easy")
        assert len(easy) > 0
        assert all(s.difficulty == "easy" for s in easy)
