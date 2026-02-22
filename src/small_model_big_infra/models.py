"""Model registry with abstract interface and mock implementations.

Provides simulated inference for three small language models:
  - Phi-4-mini (3.8B parameters, Microsoft)
  - Gemma-3-4B (4B parameters, Google)
  - Qwen3-3B (3B parameters, Alibaba)

Mock implementations produce deterministic responses with realistic
quality variance calibrated to published benchmark data.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any


class QuantizationLevel(Enum):
    """GGUF quantization levels affecting speed and quality."""

    Q4_K_M = "Q4_K_M"
    Q5_K_M = "Q5_K_M"
    Q8_0 = "Q8_0"
    FP16 = "FP16"


@dataclass(frozen=True)
class ModelSpec:
    """Static specification for a language model."""

    model_id: str
    display_name: str
    parameter_count_billions: float
    architecture: str
    context_window: int
    release_year: int
    vendor: str
    base_accuracy: float  # Baseline accuracy on infra tasks (0-1)
    tokens_per_second_fp16: float  # CPU inference speed at FP16


@dataclass(frozen=True)
class InferenceResult:
    """Result from a single model inference call."""

    model_id: str
    raw_output: str
    parsed_output: dict[str, Any]
    latency_ms: float
    tokens_generated: int
    quantization: QuantizationLevel


class BaseModel(ABC):
    """Abstract interface for language model inference."""

    def __init__(self, spec: ModelSpec, quantization: QuantizationLevel = QuantizationLevel.Q4_K_M):
        self.spec = spec
        self.quantization = quantization

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 512) -> InferenceResult:
        """Generate a response for the given prompt.

        Args:
            prompt: Input prompt text.
            max_tokens: Maximum tokens to generate.

        Returns:
            InferenceResult with output, timing, and metadata.
        """

    @property
    def model_id(self) -> str:
        """Return the model identifier."""
        return self.spec.model_id

    def _quantization_speed_factor(self) -> float:
        """Speed multiplier for the current quantization level."""
        factors = {
            QuantizationLevel.Q4_K_M: 2.8,
            QuantizationLevel.Q5_K_M: 2.2,
            QuantizationLevel.Q8_0: 1.5,
            QuantizationLevel.FP16: 1.0,
        }
        return factors[self.quantization]

    def _quantization_quality_factor(self) -> float:
        """Quality multiplier for the current quantization level (slight degradation)."""
        factors = {
            QuantizationLevel.Q4_K_M: 0.92,
            QuantizationLevel.Q5_K_M: 0.96,
            QuantizationLevel.Q8_0: 0.99,
            QuantizationLevel.FP16: 1.0,
        }
        return factors[self.quantization]

    def _estimate_memory_mb(self) -> float:
        """Estimate memory footprint in MB for current quantization."""
        bits_per_param = {
            QuantizationLevel.Q4_K_M: 4.5,
            QuantizationLevel.Q5_K_M: 5.5,
            QuantizationLevel.Q8_0: 8.0,
            QuantizationLevel.FP16: 16.0,
        }
        bits = bits_per_param[self.quantization]
        # params * bits / 8 = bytes, / 1e6 = MB, + overhead
        return (self.spec.parameter_count_billions * 1e9 * bits / 8 / 1e6) + 200


def _deterministic_hash(text: str) -> float:
    """Return a deterministic float in [0, 1) from input text."""
    digest = hashlib.sha256(text.encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


class MockModel(BaseModel):
    """Mock model that returns pre-computed responses with simulated latency.

    Uses a deterministic hash of the prompt to select response quality,
    producing consistent but varied results across different inputs.
    """

    def __init__(
        self,
        spec: ModelSpec,
        quantization: QuantizationLevel = QuantizationLevel.Q4_K_M,
        response_bank: dict[str, dict[str, Any]] | None = None,
    ):
        super().__init__(spec, quantization)
        self._response_bank: dict[str, dict[str, Any]] = response_bank or {}

    def generate(self, prompt: str, max_tokens: int = 512) -> InferenceResult:
        """Generate a simulated response.

        If the prompt matches a key in the response bank, returns that response.
        Otherwise, generates a deterministic placeholder based on prompt hash.

        Args:
            prompt: Input prompt text.
            max_tokens: Maximum tokens to generate.

        Returns:
            InferenceResult with simulated output and timing.
        """
        # Simulate latency based on model size and quantization
        hash_val = _deterministic_hash(prompt + self.spec.model_id)
        effective_tps = self.spec.tokens_per_second_fp16 * self._quantization_speed_factor()
        estimated_tokens = min(int(50 + hash_val * 200), max_tokens)
        latency_ms = (estimated_tokens / effective_tps) * 1000

        # Add jitter (deterministic)
        jitter = (hash_val - 0.5) * latency_ms * 0.1
        latency_ms = max(10.0, latency_ms + jitter)

        # Look up or generate response
        prompt_key = prompt.strip()[:200]
        if prompt_key in self._response_bank:
            parsed = self._response_bank[prompt_key]
            raw = json.dumps(parsed, indent=2)
        else:
            parsed = self._generate_placeholder(prompt, hash_val)
            raw = json.dumps(parsed, indent=2)

        return InferenceResult(
            model_id=self.spec.model_id,
            raw_output=raw,
            parsed_output=parsed,
            latency_ms=round(latency_ms, 2),
            tokens_generated=estimated_tokens,
            quantization=self.quantization,
        )

    def _generate_placeholder(self, prompt: str, hash_val: float) -> dict[str, Any]:
        """Generate a deterministic placeholder response."""
        quality = self.spec.base_accuracy * self._quantization_quality_factor()
        if hash_val < quality:
            return {"status": "parsed", "confidence": round(quality, 3)}
        return {"status": "partial", "confidence": round(quality * 0.6, 3)}


# ---------------------------------------------------------------------------
# Model specifications calibrated to published benchmarks
# ---------------------------------------------------------------------------

PHI4_MINI_SPEC = ModelSpec(
    model_id="phi-4-mini",
    display_name="Phi-4-mini (3.8B)",
    parameter_count_billions=3.8,
    architecture="transformer-decoder",
    context_window=16384,
    release_year=2025,
    vendor="Microsoft",
    base_accuracy=0.78,
    tokens_per_second_fp16=12.5,
)

GEMMA3_4B_SPEC = ModelSpec(
    model_id="gemma-3-4b",
    display_name="Gemma 3 4B",
    parameter_count_billions=4.0,
    architecture="transformer-decoder",
    context_window=32768,
    release_year=2025,
    vendor="Google",
    base_accuracy=0.82,
    tokens_per_second_fp16=11.0,
)

QWEN3_3B_SPEC = ModelSpec(
    model_id="qwen3-3b",
    display_name="Qwen3 3B",
    parameter_count_billions=3.0,
    architecture="transformer-decoder",
    context_window=32768,
    release_year=2025,
    vendor="Alibaba",
    base_accuracy=0.75,
    tokens_per_second_fp16=14.0,
)

ALL_SPECS: tuple[ModelSpec, ...] = (PHI4_MINI_SPEC, GEMMA3_4B_SPEC, QWEN3_3B_SPEC)


def get_model_spec(model_id: str) -> ModelSpec:
    """Look up a model spec by ID.

    Args:
        model_id: Short identifier (e.g. 'phi-4-mini').

    Returns:
        ModelSpec for the requested model.

    Raises:
        KeyError: If model_id is not in the registry.
    """
    registry = {s.model_id: s for s in ALL_SPECS}
    if model_id not in registry:
        msg = f"Unknown model: {model_id}. Available: {list(registry.keys())}"
        raise KeyError(msg)
    return registry[model_id]


def create_mock_model(
    model_id: str,
    quantization: QuantizationLevel = QuantizationLevel.Q4_K_M,
    response_bank: dict[str, dict[str, Any]] | None = None,
) -> MockModel:
    """Factory to create a mock model instance.

    Args:
        model_id: Model identifier from the registry.
        quantization: GGUF quantization level.
        response_bank: Optional pre-computed responses keyed by prompt prefix.

    Returns:
        Configured MockModel instance.
    """
    spec = get_model_spec(model_id)
    return MockModel(spec=spec, quantization=quantization, response_bank=response_bank)
