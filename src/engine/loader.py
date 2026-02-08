"""Initialize the vLLM engine with speculative decoding enabled.

This module wraps vLLM's LLM class construction, applying the
speculative_config produced by :mod:`src.methods`.
"""

from __future__ import annotations

import logging
from typing import Any

from vllm import LLM, SamplingParams

logger = logging.getLogger(__name__)


def create_llm(
    model: str,
    speculative_config: dict[str, Any],
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.9,
    max_model_len: int = 16384,
    enforce_eager: bool = False,
    trust_remote_code: bool = True,
    enable_chunked_prefill: bool = False,
) -> LLM:
    """Create a vLLM LLM instance configured for speculative decoding.

    Args:
        model: HuggingFace model ID or local path for the target model.
        speculative_config: Speculation configuration dict (from
            :func:`src.methods.build_speculative_config`).
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        gpu_memory_utilization: Fraction of GPU memory for the KV cache.
        max_model_len: Maximum context length.
        enforce_eager: Disable CUDA graphs (useful for debugging).
        trust_remote_code: Allow custom model code from HuggingFace Hub.
        enable_chunked_prefill: Enable chunked prefill for throughput.

    Returns:
        An initialized ``LLM`` instance with speculative decoding enabled.
    """
    logger.info("Initializing target model: %s", model)
    logger.info(
        "Speculative config: method=%s, num_speculative_tokens=%s",
        speculative_config.get("method"),
        speculative_config.get("num_speculative_tokens"),
    )

    llm = LLM(
        model=model,
        speculative_config=speculative_config,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=enforce_eager,
        trust_remote_code=trust_remote_code,
        enable_chunked_prefill=enable_chunked_prefill,
        disable_log_stats=False,
    )
    logger.info("Engine initialized with speculative decoding")
    return llm


def create_sampling_params(
    temperature: float = 0.0,
    max_tokens: int = 256,
    top_p: float = 1.0,
    top_k: int = -1,
) -> SamplingParams:
    """Create sampling parameters for generation.

    Args:
        temperature: Controls randomness. 0.0 = greedy (recommended for
            higher acceptance rates with speculative decoding).
        max_tokens: Maximum number of output tokens.
        top_p: Nucleus sampling threshold.
        top_k: Top-k filtering (-1 to disable).

    Returns:
        A ``SamplingParams`` instance.
    """
    return SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        top_k=top_k,
    )
