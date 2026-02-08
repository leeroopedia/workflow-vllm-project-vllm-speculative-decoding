"""Speculative decoding method configurations.

Each method module provides a function to build the speculative_config
dict that gets passed to the vLLM LLM constructor.
"""

from src.methods.configs import build_speculative_config, SUPPORTED_METHODS

__all__ = ["build_speculative_config", "SUPPORTED_METHODS"]
