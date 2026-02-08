#!/usr/bin/env python3
"""Compare speculative decoding methods side-by-side.

Runs the same prompts through multiple speculative decoding methods
and reports comparative acceptance metrics. Useful for deciding which
method works best for your model and workload.

Usage:
    python scripts/compare_methods.py \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --methods eagle ngram

    python scripts/compare_methods.py --help
"""

import argparse
import gc
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine.loader import create_llm, create_sampling_params
from src.methods.configs import SUPPORTED_METHODS, build_speculative_config
from src.metrics.analyzer import SpecDecodeMetrics, collect_spec_decode_metrics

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
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="Target model HuggingFace ID or local path.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["eagle", "ngram"],
        choices=list(SUPPORTED_METHODS),
        help="Methods to compare (default: eagle ngram).",
    )
    parser.add_argument(
        "--eagle-model",
        type=str,
        default=None,
        help="EAGLE checkpoint (for eagle/eagle3 methods).",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default=None,
        help="Draft model (for draft_model method).",
    )
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=3,
        help="Tokens to speculate per step (default: 3).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max output tokens (default: 256).",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs (default: 1).",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Custom prompts (uses built-in defaults if omitted).",
    )
    return parser.parse_args()


def run_method(
    method: str,
    args: argparse.Namespace,
    prompts: list[str],
) -> SpecDecodeMetrics:
    """Run a single speculative decoding method and return its metrics."""
    logger.info("Running method: %s", method)

    spec_config = build_speculative_config(
        method=method,
        num_speculative_tokens=args.num_speculative_tokens,
        eagle_model=args.eagle_model,
        draft_model=args.draft_model,
    )

    llm = create_llm(
        model=args.model,
        speculative_config=spec_config,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    sampling_params = create_sampling_params(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    llm.generate(prompts, sampling_params=sampling_params)
    metrics = collect_spec_decode_metrics(
        llm, num_speculative_tokens=args.num_speculative_tokens
    )

    # Free GPU memory before loading the next method
    del llm
    gc.collect()

    return metrics


def main() -> None:
    args = parse_args()
    prompts = args.prompts or DEFAULT_PROMPTS

    results: dict[str, SpecDecodeMetrics] = {}
    for method in args.methods:
        results[method] = run_method(method, args, prompts)

    # ── Comparison table ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SPECULATIVE DECODING METHOD COMPARISON")
    print("=" * 70)
    print(
        f"{'Method':<15} {'Drafts':>8} {'Accepted':>10} "
        f"{'Rate':>8} {'Avg Length':>12}"
    )
    print("-" * 70)
    for method, m in results.items():
        print(
            f"{method:<15} {m.num_drafts:>8} {m.num_accepted_tokens:>10} "
            f"{m.acceptance_rate:>7.2%} {m.mean_acceptance_length:>11.3f}"
        )
    print("=" * 70)

    best = max(results, key=lambda k: results[k].mean_acceptance_length)
    print(f"\nBest method: {best} (mean acceptance length: "
          f"{results[best].mean_acceptance_length:.3f})")


if __name__ == "__main__":
    main()
