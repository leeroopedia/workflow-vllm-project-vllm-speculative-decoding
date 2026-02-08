# vLLM Speculative Decoding

> Accelerate LLM inference by generating multiple tokens per forward pass using speculative decoding with vLLM.

## Overview

### What is this?

Speculative decoding is a technique that speeds up text generation from large language models without changing the output quality. A fast "drafter" (a small model, learned head, or heuristic) proposes several candidate tokens at once, and the full-size target model verifies them in a single forward pass. When candidates are accepted, you get multiple tokens for the cost of one verification step, cutting latency significantly.

### Why use this?

Standard autoregressive decoding generates one token at a time, which is slow for large models because each step is bottlenecked by memory bandwidth rather than compute. Speculative decoding breaks this one-token-per-step constraint. Without it, reducing latency requires either a smaller (lower-quality) model or expensive hardware upgrades.

### When to use this?

Use speculative decoding when per-request latency matters more than aggregate throughput. It is most effective for:

- Interactive chatbots and conversational AI
- Code completion and IDE integrations
- Real-time text generation (autocomplete, writing assistants)
- Any scenario where users are waiting for streamed output

**Example use cases:**
- Reduce chat response time from 10s to 4s using EAGLE with a Llama 3.1 70B model
- Speed up code generation with n-gram speculation (no extra model needed)
- Deploy a draft-model pipeline where a 1B model proposes tokens verified by an 8B model

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.x (at least 24 GB VRAM for 8B-parameter models)
- [vLLM](https://github.com/vllm-project/vllm) 0.8.0+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vllm-project-vllm-speculative-decoding.git
cd workflow-vllm-project-vllm-speculative-decoding
pip install -r requirements.txt
```

### Basic Usage

```bash
# N-gram method (easiest — no extra model download needed)
python scripts/run_speculative_decoding.py \
    --method ngram \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --print-output

# EAGLE method (best acceptance rates)
python scripts/run_speculative_decoding.py \
    --config config/eagle.yaml \
    --print-output

# Using a YAML config file
python scripts/run_speculative_decoding.py --config config/ngram.yaml
```

---

## Project Structure

```
workflow-vllm-project-vllm-speculative-decoding/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                          # YAML configs for each method
│   ├── eagle.yaml                   # EAGLE (learned draft head)
│   ├── eagle3.yaml                  # EAGLE3 (improved variant)
│   ├── ngram.yaml                   # N-gram prompt lookup
│   ├── draft_model.yaml             # Separate draft model
│   └── mtp.yaml                     # Multi-Token Prediction
├── src/
│   ├── __init__.py
│   ├── config_loader.py             # YAML config parsing and validation
│   ├── methods/
│   │   ├── __init__.py
│   │   └── configs.py               # Build speculative_config per method
│   ├── engine/
│   │   ├── __init__.py
│   │   └── loader.py                # vLLM LLM + SamplingParams creation
│   └── metrics/
│       ├── __init__.py
│       └── analyzer.py              # Acceptance metrics collection
└── scripts/
    ├── run_speculative_decoding.py   # Main entry point
    └── compare_methods.py            # Side-by-side method comparison
```

**Why this structure?** Speculative decoding involves three distinct concerns — choosing/configuring a speculation method, initializing the engine, and analyzing acceptance metrics. Separating these into `src/methods/`, `src/engine/`, and `src/metrics/` keeps each piece testable and swappable. The `config/` directory provides ready-to-use YAML files per method so users can get started by editing a config rather than writing code.

---

## Configuration

Each YAML config file in `config/` controls a complete speculative decoding run. You can also override any setting via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `method` | Speculation strategy: `eagle`, `eagle3`, `ngram`, `mtp`, `draft_model` | `eagle` |
| `model` | Target model HuggingFace ID or local path | `meta-llama/Llama-3.1-8B-Instruct` |
| `num_speculative_tokens` | Tokens to speculate per draft step (2-5 typical) | `3` |
| `eagle_model` | EAGLE/EAGLE3 checkpoint path (required for eagle methods) | — |
| `draft_model` | Draft model path (required for draft_model method) | — |
| `prompt_lookup_max` | Max n-gram length (ngram method only) | `5` |
| `prompt_lookup_min` | Min n-gram length (ngram method only) | `2` |
| `temperature` | Sampling temperature; 0.0 = greedy (recommended) | `0.0` |
| `max_tokens` | Maximum output tokens | `256` |
| `tensor_parallel_size` | Number of GPUs for tensor parallelism | `1` |
| `gpu_memory_utilization` | GPU memory fraction for KV cache | `0.9` |

### Method Selection Guide

| Method | Extra Model? | Memory Overhead | Setup Effort | Best For |
|--------|:---:|:---:|:---:|---|
| **EAGLE/EAGLE3** | EAGLE checkpoint | Low | Medium | Highest acceptance rate |
| **N-gram** | None | None | Minimal | Repetitive/structured text |
| **Draft Model** | Smaller LLM | High | Medium | Maximum flexibility |
| **MTP** | None (built-in) | Low | Minimal | Models with MTP heads |

---

## Detailed Usage

### Step-by-Step Guide

**Step 1 — Choose a method.** Pick based on your model and resources. N-gram is the easiest starting point. EAGLE gives the best speedups if a checkpoint is available for your model.

**Step 2 — Obtain the draft model (if needed).** EAGLE and draft model methods require downloading an additional model. N-gram and MTP do not.

```bash
# EAGLE checkpoints are auto-downloaded from HuggingFace.
# For draft model, specify any compatible smaller model:
python scripts/run_speculative_decoding.py \
    --method draft_model \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --draft-model meta-llama/Llama-3.2-1B-Instruct
```

**Step 3 — Run generation.** Use a config file or CLI arguments:

```bash
# Config file approach
python scripts/run_speculative_decoding.py --config config/eagle.yaml --print-output

# CLI approach
python scripts/run_speculative_decoding.py \
    --method eagle \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --eagle-model yuhuili/EAGLE-LLaMA3.1-Instruct-8B \
    --num-speculative-tokens 3 \
    --temperature 0.0 \
    --max-tokens 256 \
    --print-output
```

**Step 4 — Evaluate metrics.** Metrics are printed automatically after generation:

```
============================================================
SPECULATIVE DECODING METRICS
============================================================
Total draft rounds:        142
Total draft tokens:        426
Total accepted tokens:     312
Overall acceptance rate:   73.24%
Mean acceptance length:     3.197
  Position 0 acceptance:   91.55%
  Position 1 acceptance:   72.54%
  Position 2 acceptance:   55.63%
============================================================
```

A mean acceptance length > 1.0 indicates speedup. Higher is better.

### Comparing Methods

```bash
python scripts/compare_methods.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --methods eagle ngram \
    --eagle-model yuhuili/EAGLE-LLaMA3.1-Instruct-8B
```

### Custom Prompts

```bash
python scripts/run_speculative_decoding.py \
    --config config/ngram.yaml \
    --prompts "Tell me about quantum computing" "Explain neural networks" \
    --print-output
```

### Advanced Options

```bash
# Multi-GPU with chunked prefill
python scripts/run_speculative_decoding.py \
    --config config/eagle.yaml \
    --tensor-parallel-size 4 \
    --enable-chunked-prefill \
    --gpu-memory-utilization 0.85
```

---

## Understanding the Output Metrics

| Metric | Meaning |
|--------|---------|
| **Total draft rounds** | Number of draft-then-verify cycles |
| **Total draft tokens** | Candidate tokens proposed by the drafter |
| **Total accepted tokens** | Tokens accepted by the target verifier |
| **Overall acceptance rate** | `accepted / drafted` — higher is better |
| **Mean acceptance length** | Average tokens produced per round (1 + accepted/drafts) |
| **Per-position acceptance** | Acceptance rate at each speculative position — drops off for later positions, helping you tune `num_speculative_tokens` |

**Tuning tip:** If position N acceptance drops below ~30%, setting `num_speculative_tokens` to N may give better throughput.

---

## References

- [vLLM Project](https://github.com/vllm-project/vllm) — High-throughput LLM serving engine
- [vLLM Documentation](https://docs.vllm.ai) — Official docs
- [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://github.com/SafeAILab/EAGLE) — EAGLE method
- [Speculative Decoding (Leviathan et al., 2023)](https://arxiv.org/abs/2211.17192) — Original speculative decoding paper

---

## License

This project is provided under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).
