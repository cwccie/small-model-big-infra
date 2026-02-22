"""Tests for model registry and mock implementations."""

from __future__ import annotations

import pytest

from small_model_big_infra.models import (
    ALL_SPECS,
    GEMMA3_4B_SPEC,
    PHI4_MINI_SPEC,
    QWEN3_3B_SPEC,
    MockModel,
    QuantizationLevel,
    create_mock_model,
    get_model_spec,
)


class TestModelSpec:
    def test_all_specs_exist(self) -> None:
        assert len(ALL_SPECS) == 3

    def test_phi4_mini_spec(self) -> None:
        assert PHI4_MINI_SPEC.model_id == "phi-4-mini"
        assert PHI4_MINI_SPEC.parameter_count_billions == 3.8
        assert PHI4_MINI_SPEC.vendor == "Microsoft"

    def test_gemma3_spec(self) -> None:
        assert GEMMA3_4B_SPEC.model_id == "gemma-3-4b"
        assert GEMMA3_4B_SPEC.parameter_count_billions == 4.0
        assert GEMMA3_4B_SPEC.vendor == "Google"

    def test_qwen3_spec(self) -> None:
        assert QWEN3_3B_SPEC.model_id == "qwen3-3b"
        assert QWEN3_3B_SPEC.parameter_count_billions == 3.0
        assert QWEN3_3B_SPEC.vendor == "Alibaba"

    def test_get_model_spec_valid(self) -> None:
        spec = get_model_spec("phi-4-mini")
        assert spec == PHI4_MINI_SPEC

    def test_get_model_spec_invalid(self) -> None:
        with pytest.raises(KeyError, match="Unknown model"):
            get_model_spec("nonexistent-model")


class TestMockModel:
    def test_create_mock_model(self) -> None:
        model = create_mock_model("phi-4-mini")
        assert model.model_id == "phi-4-mini"
        assert model.quantization == QuantizationLevel.Q4_K_M

    def test_generate_returns_result(self) -> None:
        model = create_mock_model("gemma-3-4b", QuantizationLevel.Q8_0)
        result = model.generate("Parse this config")
        assert result.model_id == "gemma-3-4b"
        assert result.latency_ms > 0
        assert result.tokens_generated > 0
        assert result.quantization == QuantizationLevel.Q8_0

    def test_generate_deterministic(self) -> None:
        model = create_mock_model("qwen3-3b")
        r1 = model.generate("test prompt")
        r2 = model.generate("test prompt")
        assert r1.raw_output == r2.raw_output
        assert r1.latency_ms == r2.latency_ms

    def test_generate_different_prompts_different_results(self) -> None:
        model = create_mock_model("phi-4-mini")
        r1 = model.generate("prompt A")
        r2 = model.generate("prompt B")
        # Latency should differ due to hash-based jitter
        assert r1.latency_ms != r2.latency_ms

    def test_response_bank(self) -> None:
        bank = {"custom prompt": {"result": "custom_value"}}
        model = create_mock_model("phi-4-mini", response_bank=bank)
        result = model.generate("custom prompt")
        assert result.parsed_output == {"result": "custom_value"}

    def test_quantization_affects_speed(self) -> None:
        model_q4 = create_mock_model("phi-4-mini", QuantizationLevel.Q4_K_M)
        model_fp16 = create_mock_model("phi-4-mini", QuantizationLevel.FP16)
        # Q4 should be faster (lower latency) than FP16
        r_q4 = model_q4.generate("benchmark prompt for speed comparison")
        r_fp16 = model_fp16.generate("benchmark prompt for speed comparison")
        assert r_q4.latency_ms < r_fp16.latency_ms

    def test_memory_estimate(self) -> None:
        model = create_mock_model("phi-4-mini", QuantizationLevel.Q4_K_M)
        mem = model._estimate_memory_mb()
        # 3.8B params * 4.5 bits / 8 = ~2.14 GB + 200MB overhead
        assert 2000 < mem < 3000

    def test_quality_factor_ordering(self) -> None:
        model = MockModel(PHI4_MINI_SPEC)
        q4 = QuantizationLevel.Q4_K_M
        fp16 = QuantizationLevel.FP16
        model.quantization = q4
        q4_factor = model._quantization_quality_factor()
        model.quantization = fp16
        fp16_factor = model._quantization_quality_factor()
        assert q4_factor < fp16_factor
