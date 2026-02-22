"""Tests for the CPU inference simulator."""

from __future__ import annotations

from small_model_big_infra.models import (
    GEMMA3_4B_SPEC,
    PHI4_MINI_SPEC,
    QWEN3_3B_SPEC,
    QuantizationLevel,
)
from small_model_big_infra.simulator import (
    ALL_HARDWARE,
    EPYC_7763,
    XEON_E5_2680,
    estimate_memory_mb,
    estimate_tokens_per_second,
    simulate,
    simulate_all,
)


class TestMemoryEstimation:
    def test_q4_smaller_than_fp16(self) -> None:
        mem_q4 = estimate_memory_mb(PHI4_MINI_SPEC, QuantizationLevel.Q4_K_M)
        mem_fp16 = estimate_memory_mb(PHI4_MINI_SPEC, QuantizationLevel.FP16)
        assert mem_q4 < mem_fp16

    def test_larger_model_more_memory(self) -> None:
        mem_3b = estimate_memory_mb(QWEN3_3B_SPEC, QuantizationLevel.Q4_K_M)
        mem_4b = estimate_memory_mb(GEMMA3_4B_SPEC, QuantizationLevel.Q4_K_M)
        assert mem_3b < mem_4b

    def test_reasonable_ranges(self) -> None:
        # Q4 3B model should be roughly 1.5-3 GB
        mem = estimate_memory_mb(QWEN3_3B_SPEC, QuantizationLevel.Q4_K_M)
        assert 1500 < mem < 3000


class TestTokensPerSecond:
    def test_q4_faster_than_fp16(self) -> None:
        tps_q4 = estimate_tokens_per_second(
            PHI4_MINI_SPEC, QuantizationLevel.Q4_K_M, XEON_E5_2680
        )
        tps_fp16 = estimate_tokens_per_second(
            PHI4_MINI_SPEC, QuantizationLevel.FP16, XEON_E5_2680
        )
        assert tps_q4 > tps_fp16

    def test_epyc_faster_than_xeon(self) -> None:
        tps_xeon = estimate_tokens_per_second(
            PHI4_MINI_SPEC, QuantizationLevel.Q4_K_M, XEON_E5_2680
        )
        tps_epyc = estimate_tokens_per_second(
            PHI4_MINI_SPEC, QuantizationLevel.Q4_K_M, EPYC_7763
        )
        assert tps_epyc > tps_xeon

    def test_positive_throughput(self) -> None:
        for hw in ALL_HARDWARE:
            tps = estimate_tokens_per_second(
                GEMMA3_4B_SPEC, QuantizationLevel.Q4_K_M, hw
            )
            assert tps > 0


class TestSimulate:
    def test_basic_simulation(self) -> None:
        result = simulate("phi-4-mini", QuantizationLevel.Q4_K_M, XEON_E5_2680)
        assert result.model_id == "phi-4-mini"
        assert result.hardware == "Xeon E5-2680 v4"
        assert result.tokens_per_second > 0
        assert result.memory_footprint_mb > 0
        assert result.time_to_first_token_ms > 0

    def test_deployment_viability(self) -> None:
        # Q4 small models should be viable on modern hardware
        result = simulate("qwen3-3b", QuantizationLevel.Q4_K_M, EPYC_7763)
        assert result.deployment_viable is True

    def test_simulate_all_count(self) -> None:
        results = simulate_all()
        # 3 models x 3 hardware x 3 quant levels = 27
        assert len(results) == 27
        assert all(r.tokens_per_second > 0 for r in results)
