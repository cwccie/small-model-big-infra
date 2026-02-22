"""CPU inference simulator for estimating real-world performance.

Models simulated inference times based on parameter count, quantization
level, and hardware profile. Provides memory footprint estimation and
throughput projections for deployment planning.
"""

from __future__ import annotations

from dataclasses import dataclass

from small_model_big_infra.models import (
    ALL_SPECS,
    ModelSpec,
    QuantizationLevel,
    get_model_spec,
)


@dataclass(frozen=True)
class HardwareProfile:
    """CPU hardware specification for inference simulation."""

    name: str
    cores: int
    threads: int
    base_clock_ghz: float
    l3_cache_mb: int
    memory_bandwidth_gbps: float
    architecture: str

    @property
    def compute_score(self) -> float:
        """Relative compute performance score normalized to reference hardware."""
        # Reference: 8-core Xeon E5-2680 v4 = 1.0
        return (self.threads * self.base_clock_ghz * 0.15) + (
            self.memory_bandwidth_gbps * 0.01
        )


# Pre-defined hardware profiles
XEON_E5_2680 = HardwareProfile(
    name="Xeon E5-2680 v4",
    cores=14,
    threads=28,
    base_clock_ghz=2.4,
    l3_cache_mb=35,
    memory_bandwidth_gbps=76.8,
    architecture="x86_64",
)

EPYC_7763 = HardwareProfile(
    name="EPYC 7763",
    cores=64,
    threads=128,
    base_clock_ghz=2.45,
    l3_cache_mb=256,
    memory_bandwidth_gbps=204.8,
    architecture="x86_64",
)

APPLE_M2 = HardwareProfile(
    name="Apple M2",
    cores=8,
    threads=8,
    base_clock_ghz=3.49,
    l3_cache_mb=16,
    memory_bandwidth_gbps=100.0,
    architecture="arm64",
)

ALL_HARDWARE: tuple[HardwareProfile, ...] = (XEON_E5_2680, EPYC_7763, APPLE_M2)


@dataclass(frozen=True)
class SimulationResult:
    """Results from a CPU inference simulation."""

    model_id: str
    hardware: str
    quantization: str
    tokens_per_second: float
    time_to_first_token_ms: float
    memory_footprint_mb: float
    memory_bandwidth_utilization: float
    estimated_daily_queries: int
    deployment_viable: bool


def _quantization_bits(quant: QuantizationLevel) -> float:
    """Return effective bits per parameter for a quantization level."""
    mapping = {
        QuantizationLevel.Q4_K_M: 4.5,
        QuantizationLevel.Q5_K_M: 5.5,
        QuantizationLevel.Q8_0: 8.0,
        QuantizationLevel.FP16: 16.0,
    }
    return mapping[quant]


def _speed_multiplier(quant: QuantizationLevel) -> float:
    """Speed multiplier from quantization (lower bits = faster decode)."""
    mapping = {
        QuantizationLevel.Q4_K_M: 2.8,
        QuantizationLevel.Q5_K_M: 2.2,
        QuantizationLevel.Q8_0: 1.5,
        QuantizationLevel.FP16: 1.0,
    }
    return mapping[quant]


def estimate_memory_mb(spec: ModelSpec, quant: QuantizationLevel) -> float:
    """Estimate total memory footprint in MB.

    Accounts for model weights, KV cache overhead, and runtime buffers.

    Args:
        spec: Model specification.
        quant: Quantization level.

    Returns:
        Estimated memory usage in megabytes.
    """
    bits = _quantization_bits(quant)
    weight_bytes = spec.parameter_count_billions * 1e9 * bits / 8
    weight_mb = weight_bytes / 1e6
    # KV cache estimate: ~10% of weights for 2K context
    kv_cache_mb = weight_mb * 0.10
    # Runtime overhead (allocator, buffers, etc.)
    overhead_mb = 200.0
    return weight_mb + kv_cache_mb + overhead_mb


def estimate_tokens_per_second(
    spec: ModelSpec,
    quant: QuantizationLevel,
    hardware: HardwareProfile,
) -> float:
    """Estimate inference throughput in tokens per second.

    Model: base_tps * quant_speedup * hardware_scaling * memory_bound_factor

    Args:
        spec: Model specification with base FP16 throughput.
        quant: Quantization level.
        hardware: Target CPU hardware profile.

    Returns:
        Estimated tokens per second.
    """
    base_tps = spec.tokens_per_second_fp16
    quant_factor = _speed_multiplier(quant)

    # Hardware scaling relative to reference (Xeon E5)
    reference_score = XEON_E5_2680.compute_score
    hw_factor = hardware.compute_score / reference_score

    # Memory bandwidth bound: if model doesn't fit in L3, throughput is
    # limited by memory bandwidth
    model_mb = estimate_memory_mb(spec, quant)
    l3_mb = hardware.l3_cache_mb
    if model_mb > l3_mb:
        # Bandwidth-limited: scale down proportionally
        bw_ratio = hardware.memory_bandwidth_gbps / 76.8  # vs reference
        bw_factor = min(1.0, bw_ratio * (l3_mb / model_mb) + 0.3)
    else:
        bw_factor = 1.2  # Cache-resident bonus

    return base_tps * quant_factor * hw_factor * bw_factor


def simulate(
    model_id: str,
    quant: QuantizationLevel,
    hardware: HardwareProfile,
    avg_output_tokens: int = 150,
) -> SimulationResult:
    """Run a full inference simulation for a model-hardware-quant combination.

    Args:
        model_id: Model identifier from registry.
        quant: Quantization level.
        hardware: Target hardware profile.
        avg_output_tokens: Average tokens per response for throughput calc.

    Returns:
        SimulationResult with all performance projections.
    """
    spec = get_model_spec(model_id)
    tps = estimate_tokens_per_second(spec, quant, hardware)
    memory_mb = estimate_memory_mb(spec, quant)

    # Time to first token: prompt processing (~5x decode speed for small prompts)
    ttft_ms = (100 / (tps * 5)) * 1000

    # Memory bandwidth utilization
    model_bytes_per_token = (spec.parameter_count_billions * 1e9 * _quantization_bits(quant) / 8)
    bw_used_gbps = (model_bytes_per_token * tps) / 1e9
    bw_util = min(1.0, bw_used_gbps / hardware.memory_bandwidth_gbps)

    # Daily throughput estimate (assume 80% utilization, 8h/day operation)
    seconds_per_day = 8 * 3600 * 0.8
    seconds_per_query = avg_output_tokens / tps
    daily_queries = int(seconds_per_day / seconds_per_query) if seconds_per_query > 0 else 0

    # Deployment viable if: fits in memory, >5 tok/s, <500ms TTFT
    viable = memory_mb < 16000 and tps > 5.0 and ttft_ms < 500

    return SimulationResult(
        model_id=model_id,
        hardware=hardware.name,
        quantization=quant.value,
        tokens_per_second=round(tps, 1),
        time_to_first_token_ms=round(ttft_ms, 1),
        memory_footprint_mb=round(memory_mb, 0),
        memory_bandwidth_utilization=round(bw_util, 3),
        estimated_daily_queries=daily_queries,
        deployment_viable=viable,
    )


def simulate_all() -> list[SimulationResult]:
    """Run simulations for all model-hardware-quantization combinations.

    Returns:
        List of SimulationResult for every valid combination.
    """
    results: list[SimulationResult] = []
    quant_levels = [QuantizationLevel.Q4_K_M, QuantizationLevel.Q5_K_M, QuantizationLevel.Q8_0]

    for spec in ALL_SPECS:
        for hw in ALL_HARDWARE:
            for quant in quant_levels:
                result = simulate(spec.model_id, quant, hw)
                results.append(result)

    return results
