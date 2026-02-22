# Small Model, Big Infra

Evaluating Small Language Models (SLMs) on infrastructure NLP tasks with CPU-only inference.

## Problem Statement

Enterprise infrastructure teams generate massive volumes of unstructured text:
device configurations, syslog messages, CVE advisories, and natural-language
change requests. Large language models (70B+ parameters) handle these tasks
well but require GPU clusters, making them impractical for air-gapped NOCs,
edge deployments, and cost-constrained operations teams.

This research evaluates whether **small language models (3-4B parameters)**
can deliver acceptable accuracy on four core infrastructure NLP tasks when
running on **CPU-only hardware** with GGUF quantization. The goal is to
identify the Pareto-optimal model-quantization combination that maximizes
accuracy while meeting real-world latency and memory constraints.

## Models Under Evaluation

| Model | Params | Vendor | Context | Architecture |
|-------|--------|--------|---------|--------------|
| Phi-4-mini | 3.8B | Microsoft | 16K | Transformer decoder |
| Gemma 3 4B | 4.0B | Google | 32K | Transformer decoder |
| Qwen3 3B | 3.0B | Alibaba | 32K | Transformer decoder |

All models are evaluated at three GGUF quantization levels: Q4_K_M, Q5_K_M, Q8_0.

## Task Definitions

1. **Config Parsing** -- Extract interfaces, ACLs, routing protocols from
   Cisco IOS/IOS-XE configuration fragments into structured JSON.

2. **Log Classification** -- Classify syslog/firewall/auth log messages by
   severity (info/warning/error/critical), category, and extract structured
   fields (source IP, port, action).

3. **CVE Analysis** -- Parse CVE advisory text to extract severity scoring,
   CVSS score, attack vector, authentication requirements, affected systems,
   and impact classification.

4. **Intent Extraction** -- Convert natural-language infrastructure requests
   ("Block SSH from 10.0.0.0/8 on the perimeter firewall") into structured
   intent objects with typed parameters.

## Architecture

```
+-------------------------------------------------------------------+
|                        slm-bench CLI                              |
|  run | compare | report                                          |
+-------------------------------------------------------------------+
         |              |                |
         v              v                v
+----------------+ +-----------+ +------------------+
| Benchmark      | | Analysis  | | CPU Inference    |
| Harness        | | Engine    | | Simulator        |
|                | |           | |                  |
| - Per-task     | | - Pareto  | | - Token/sec est  |
| - Per-model    | |   frontier| | - Memory est     |
| - Scoring      | | - Deploy  | | - TTFT est       |
|   (exact +     | |   recs    | | - Hardware       |
|    partial)    | | - Compare | |   profiles       |
+-------+--------+ +-----+-----+ +--------+---------+
        |                |                 |
        v                v                 v
+-------------------------------------------------------------------+
|                     Model Registry                                |
|  Phi-4-mini (3.8B) | Gemma-3-4B (4.0B) | Qwen3-3B (3.0B)       |
|  Mock inference with calibrated quality variance                  |
+-------------------------------------------------------------------+
         |
         v
+-------------------------------------------------------------------+
|                   Task Definitions                                |
|  Config Parsing | Log Classification | CVE Analysis | Intent NL  |
|  12 evaluation samples with ground-truth JSON                     |
+-------------------------------------------------------------------+
```

## Results Summary

**Accuracy** (mock-calibrated, partial credit scoring at Q4_K_M):

- Gemma 3 4B achieves the highest baseline accuracy (0.82) across
  infrastructure tasks, particularly excelling at config parsing and
  CVE analysis where structured output fidelity matters most.

- Phi-4-mini (0.78) offers a strong accuracy-to-speed ratio, with
  notably better performance on intent extraction tasks that benefit
  from its instruction-tuning lineage.

- Qwen3 3B (0.75) trades accuracy for the smallest memory footprint
  and fastest inference, making it the clear choice for memory-constrained
  edge deployments under 2GB.

**Latency** (simulated, Xeon E5-2680 v4 baseline):

| Model | Q4 tok/s | Q5 tok/s | Q8 tok/s | Q4 Memory |
|-------|----------|----------|----------|-----------|
| Phi-4-mini | ~35 | ~28 | ~19 | ~2.3 GB |
| Gemma 3 4B | ~31 | ~24 | ~17 | ~2.5 GB |
| Qwen3 3B | ~39 | ~31 | ~21 | ~1.9 GB |

**Deployment Recommendations**:

| Memory Budget | Model | Quant | Rationale |
|---------------|-------|-------|-----------|
| 2 GB | Qwen3 3B | Q4_K_M | Only model that fits; fastest inference |
| 4 GB | Gemma 3 4B | Q4_K_M | Highest accuracy in budget |
| 8 GB | Gemma 3 4B | Q8_0 | Higher quant preserves accuracy |
| 16 GB | Gemma 3 4B | Q8_0 | Ample headroom; accuracy-optimal |

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```bash
# Run the full benchmark suite
slm-bench run

# Run at a specific quantization level
slm-bench run --quantization q8

# Compare models side-by-side (text table)
slm-bench compare

# Compare models (JSON output)
slm-bench compare --format json

# Generate full analysis report with Pareto frontier
slm-bench report

# Save results to file
slm-bench run --output results.json
slm-bench report --output report.json
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest -v

# Lint
ruff check src/ tests/
```

## Project Structure

```
small-model-big-infra/
  src/small_model_big_infra/
    __init__.py          # Package metadata
    tasks.py             # Task definitions, samples, scoring
    models.py            # Model registry, mock inference
    benchmark.py         # Benchmark harness
    simulator.py         # CPU inference simulator
    analysis.py          # Pareto frontier, recommendations
    results.py           # Pre-computed results
    cli.py               # Click CLI (slm-bench)
  tests/
    test_tasks.py        # 13 tests
    test_models.py       # 10 tests
    test_benchmark.py    # 6 tests
    test_simulator.py    # 8 tests
    test_analysis.py     # 9 tests
    test_cli.py          # 8 tests
    test_results.py      # 5 tests
  .github/workflows/
    ci.yml               # Python 3.11, pytest + ruff
  pyproject.toml         # hatchling build
  README.md
  LICENSE                # MIT
```

## Methodology Notes

This is a **simulation-based research notebook**, not a live inference benchmark.
Model responses are mocked with deterministic quality variance calibrated to
published benchmark data (MMLU, HumanEval, MT-Bench scores). The simulator
estimates CPU inference performance using parameter count, quantization level,
and hardware memory bandwidth as primary factors.

The value of this approach is in the **comparative framework**: task definitions,
scoring rubrics, and deployment recommendation logic are all production-ready
and can be swapped to use real model inference with minimal code changes (implement
the `BaseModel.generate` abstract method with actual GGUF loading via llama-cpp-python).

## License

MIT License. Copyright (c) 2026 Corey Wade.
