#!/usr/bin/env python3
"""Run speculative decoding with vLLM.

End-to-end script that loads a configuration, initializes the engine with
speculative decoding, generates text, and reports acceptance metrics.

Usage:
    # Using a YAML config file:
    python scripts/run_speculative_decoding.py --config config/eagle.yaml

    # Using CLI arguments (EAGLE method):
    python scripts/run_speculative_decoding.py \\
        --method eagle \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --eagle-model yuhuili/EAGLE-LLaMA3.1-Instruct-8B \\
        --num-speculative-tokens 3

    # N-gram method (no extra model needed):
    python scripts/run_speculative_decoding.py \\
        --method ngram \\
        --model meta-llama/Llama-3.1-8B-Instruct

    # Show all options:
    python scripts/run_speculative_decoding.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config_loader import load_config
from src.engine.loader import create_llm, create_sampling_params
from src.methods.configs import SUPPORTED_METHODS, build_speculative_config
from src.metrics.analyzer import collect_spec_decode_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_PROMPTS = [
    "Explain the concept of speculative decoding in large language models.",
    "Write a short Python function that calculates the Fibonacci sequence.",
    "What are the main differences between TCP and UDP protocols?",
    "Describe the process of photosynthesis in simple terms.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config file (takes precedence over individual args)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML config file (e.g., config/eagle.yaml). "
        "Overrides individual CLI arguments.",
    )

    # Method selection
    parser.add_argument(
        "--method",
        type=str,
        default="eagle",
        choices=list(SUPPORTED_METHODS),
        help="Speculative decoding method (default: eagle).",
    )

    # Model parameters
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="Target model HuggingFace ID or local path.",
    )
    parser.add_argument(
        "--eagle-model",
        type=str,
        default=None,
        help="EAGLE/EAGLE3 checkpoint path or HF repo ID.",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default=None,
        help="Draft model path or HF repo ID (for draft_model method).",
    )

    # Speculation parameters
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=3,
        help="Number of tokens to speculate per step (default: 3).",
    )
    parser.add_argument(
        "--prompt-lookup-max",
        type=int,
        default=5,
        help="Max n-gram length for ngram method (default: 5).",
    )
    parser.add_argument(
        "--prompt-lookup-min",
        type=int,
        default=2,
        help="Min n-gram length for ngram method (default: 2).",
    )

    # Generation parameters
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. 0.0 = greedy (default: 0.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum output tokens (default: 256).",
    )
    parser.add_argument(
        "--top-p", type=float, default=1.0, help="Nucleus sampling (default: 1.0)."
    )

    # Engine parameters
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs for tensor parallelism (default: 1).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="GPU memory fraction for KV cache (default: 0.9).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=16384,
        help="Maximum context length (default: 16384).",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graphs (useful for debugging).",
    )
    parser.add_argument(
        "--enable-chunked-prefill",
        action="store_true",
        help="Enable chunked prefill for throughput.",
    )

    # Prompt input
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Custom prompts. If not provided, built-in examples are used.",
    )

    parser.add_argument(
        "--print-output",
        action="store_true",
        help="Print the generated text for each prompt.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Load configuration ──────────────────────────────────────────────
    if args.config:
        cfg = load_config(args.config)
        method = cfg["method"]
        model = cfg["model"]
        eagle_model = cfg.get("eagle_model")
        draft_model = cfg.get("draft_model")
        num_spec = cfg.get("num_speculative_tokens", 3)
        prompt_lookup_max = cfg.get("prompt_lookup_max", 5)
        prompt_lookup_min = cfg.get("prompt_lookup_min", 2)
        sampling_cfg = cfg.get("sampling", {})
        temperature = sampling_cfg.get("temperature", 0.0)
        max_tokens = sampling_cfg.get("max_tokens", 256)
        top_p = sampling_cfg.get("top_p", 1.0)
        engine_cfg = cfg.get("engine", {})
        tp = engine_cfg.get("tensor_parallel_size", 1)
        gpu_mem = engine_cfg.get("gpu_memory_utilization", 0.9)
        max_model_len = engine_cfg.get("max_model_len", 16384)
        enforce_eager = engine_cfg.get("enforce_eager", False)
        trust_remote_code = engine_cfg.get("trust_remote_code", True)
        enable_chunked_prefill = engine_cfg.get("enable_chunked_prefill", False)
    else:
        method = args.method
        model = args.model
        eagle_model = args.eagle_model
        draft_model = args.draft_model
        num_spec = args.num_speculative_tokens
        prompt_lookup_max = args.prompt_lookup_max
        prompt_lookup_min = args.prompt_lookup_min
        temperature = args.temperature
        max_tokens = args.max_tokens
        top_p = args.top_p
        tp = args.tensor_parallel_size
        gpu_mem = args.gpu_memory_utilization
        max_model_len = args.max_model_len
        enforce_eager = args.enforce_eager
        trust_remote_code = True
        enable_chunked_prefill = args.enable_chunked_prefill

    prompts = args.prompts or DEFAULT_PROMPTS

    # ── Step 1-3: Build speculative config ──────────────────────────────
    logger.info("Method: %s | Target model: %s", method, model)

    spec_config = build_speculative_config(
        method=method,
        num_speculative_tokens=num_spec,
        eagle_model=eagle_model,
        draft_model=draft_model,
        prompt_lookup_max=prompt_lookup_max,
        prompt_lookup_min=prompt_lookup_min,
        enforce_eager=enforce_eager,
        max_model_len=max_model_len,
    )
    logger.info("Speculative config: %s", spec_config)

    # ── Step 4: Initialize engine ───────────────────────────────────────
    llm = create_llm(
        model=model,
        speculative_config=spec_config,
        tensor_parallel_size=tp,
        gpu_memory_utilization=gpu_mem,
        max_model_len=max_model_len,
        enforce_eager=enforce_eager,
        trust_remote_code=trust_remote_code,
        enable_chunked_prefill=enable_chunked_prefill,
    )

    sampling_params = create_sampling_params(
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
    )

    # ── Step 5: Run speculative generation ──────────────────────────────
    logger.info("Generating with %d prompt(s)...", len(prompts))
    outputs = llm.generate(prompts, sampling_params=sampling_params)

    total_output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    logger.info("Generated %d total output tokens", total_output_tokens)

    if args.print_output:
        for i, output in enumerate(outputs):
            print("-" * 60)
            print(f"Prompt:    {prompts[i]}")
            print(f"Response:  {output.outputs[0].text}")
        print("-" * 60)

    # ── Step 6: Evaluate acceptance metrics ─────────────────────────────
    metrics = collect_spec_decode_metrics(llm, num_speculative_tokens=num_spec)
    print("\n" + "=" * 60)
    print("SPECULATIVE DECODING METRICS")
    print("=" * 60)
    print(metrics.summary())
    print("=" * 60)

    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()
