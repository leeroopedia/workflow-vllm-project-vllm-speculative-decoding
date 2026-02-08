"""Load and validate workflow configuration from YAML files."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to a YAML config file (e.g., ``config/eagle.yaml``).

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required keys are missing.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    _validate_config(config)
    logger.info("Loaded config from %s (method=%s)", config_path, config["method"])
    return config


def _validate_config(config: dict[str, Any]) -> None:
    """Check that required keys are present in the config."""
    required = ["method", "model"]
    for key in required:
        if key not in config:
            raise ValueError(f"Config missing required key: '{key}'")

    method = config["method"]
    if method in ("eagle", "eagle3") and "eagle_model" not in config:
        raise ValueError(
            f"Config for method '{method}' requires 'eagle_model' key."
        )
    if method == "draft_model" and "draft_model" not in config:
        raise ValueError(
            "Config for method 'draft_model' requires 'draft_model' key."
        )
