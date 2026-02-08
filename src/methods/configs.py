"""Build speculative_config dicts for each supported method.

Each method produces a dictionary that vLLM's LLM constructor accepts
via its ``speculative_config`` parameter.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

SUPPORTED_METHODS = ("eagle", "eagle3", "ngram", "mtp", "draft_model")


def build_speculative_config(
    method: str,
    num_speculative_tokens: int = 3,
    eagle_model: str | None = None,
    draft_model: str | None = None,
    prompt_lookup_max: int = 5,
    prompt_lookup_min: int = 2,
    enforce_eager: bool = False,
    max_model_len: int | None = None,
) -> dict[str, Any]:
    """Build a speculative_config dict for the given method.

    Args:
        method: Speculation strategy — one of ``SUPPORTED_METHODS``.
        num_speculative_tokens: Tokens to speculate per draft step (2-5 typical).
        eagle_model: Path or HF repo ID for EAGLE/EAGLE3 checkpoint.
        draft_model: Path or HF repo ID for the draft model.
        prompt_lookup_max: Max n-gram length for the ngram method.
        prompt_lookup_min: Min n-gram length for the ngram method.
        enforce_eager: Disable CUDA graphs for the draft model (debug).
        max_model_len: Override max context length for the draft model.

    Returns:
        Dictionary suitable for ``LLM(speculative_config=...)``.

    Raises:
        ValueError: If the method is not supported or required parameters
            are missing.
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unknown speculative method '{method}'. "
            f"Supported: {SUPPORTED_METHODS}"
        )

    if method in ("eagle", "eagle3"):
        return _build_eagle_config(method, num_speculative_tokens, eagle_model)
    elif method == "ngram":
        return _build_ngram_config(
            num_speculative_tokens, prompt_lookup_max, prompt_lookup_min
        )
    elif method == "mtp":
        return _build_mtp_config(num_speculative_tokens)
    else:  # draft_model
        return _build_draft_model_config(
            num_speculative_tokens, draft_model, enforce_eager, max_model_len
        )


def _build_eagle_config(
    method: str,
    num_speculative_tokens: int,
    eagle_model: str | None,
) -> dict[str, Any]:
    """Build config for EAGLE or EAGLE3 method."""
    if method == "eagle" and eagle_model is None:
        eagle_model = "yuhuili/EAGLE-LLaMA3.1-Instruct-8B"
        logger.info("Using default EAGLE checkpoint: %s", eagle_model)
    elif method == "eagle3" and eagle_model is None:
        eagle_model = "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"
        logger.info("Using default EAGLE3 checkpoint: %s", eagle_model)

    return {
        "method": method,
        "model": eagle_model,
        "num_speculative_tokens": num_speculative_tokens,
    }


def _build_ngram_config(
    num_speculative_tokens: int,
    prompt_lookup_max: int,
    prompt_lookup_min: int,
) -> dict[str, Any]:
    """Build config for n-gram prompt lookup method."""
    return {
        "method": "ngram",
        "num_speculative_tokens": num_speculative_tokens,
        "prompt_lookup_max": prompt_lookup_max,
        "prompt_lookup_min": prompt_lookup_min,
    }


def _build_mtp_config(num_speculative_tokens: int) -> dict[str, Any]:
    """Build config for Multi-Token Prediction method."""
    return {
        "method": "mtp",
        "num_speculative_tokens": num_speculative_tokens,
    }


def _build_draft_model_config(
    num_speculative_tokens: int,
    draft_model: str | None,
    enforce_eager: bool,
    max_model_len: int | None,
) -> dict[str, Any]:
    """Build config for draft model method."""
    if draft_model is None:
        raise ValueError(
            "draft_model path/ID is required for the 'draft_model' method."
        )

    config: dict[str, Any] = {
        "method": "draft_model",
        "model": draft_model,
        "num_speculative_tokens": num_speculative_tokens,
    }
    if enforce_eager:
        config["enforce_eager"] = True
    if max_model_len is not None:
        config["max_model_len"] = max_model_len
    return config
