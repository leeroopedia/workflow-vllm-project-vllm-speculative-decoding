"""Collect and analyze speculative decoding acceptance metrics.

After generation, vLLM exposes Prometheus-style metrics that reveal how
effectively the draft model's proposals are being accepted by the target
model verifier.  This module extracts those metrics into a simple
dataclass for inspection and reporting.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.v1.metrics.reader import Counter, Vector

if TYPE_CHECKING:
    from vllm import LLM
    from vllm.v1.metrics.reader import Metric

logger = logging.getLogger(__name__)


@dataclass
class SpecDecodeMetrics:
    """Aggregated speculative decoding metrics.

    Attributes:
        num_drafts: Total number of draft rounds executed.
        num_draft_tokens: Total tokens proposed by the drafter.
        num_accepted_tokens: Total tokens accepted by the verifier.
        acceptance_counts_per_pos: Per-position acceptance counts.
    """

    num_drafts: int = 0
    num_draft_tokens: int = 0
    num_accepted_tokens: int = 0
    acceptance_counts_per_pos: list[int] = field(default_factory=list)

    @property
    def mean_acceptance_length(self) -> float:
        """Mean number of tokens accepted per draft round.

        A value > 1.0 indicates speedup over standard decoding.
        The +1 accounts for the guaranteed target-model token.
        """
        if self.num_drafts == 0:
            return 1.0
        return 1.0 + (self.num_accepted_tokens / self.num_drafts)

    @property
    def acceptance_rate(self) -> float:
        """Overall fraction of draft tokens that were accepted."""
        if self.num_draft_tokens == 0:
            return 0.0
        return self.num_accepted_tokens / self.num_draft_tokens

    @property
    def per_position_rates(self) -> list[float]:
        """Acceptance rate at each speculative token position."""
        if self.num_drafts == 0:
            return [0.0] * len(self.acceptance_counts_per_pos)
        return [c / self.num_drafts for c in self.acceptance_counts_per_pos]

    def summary(self) -> str:
        """Return a human-readable summary string."""
        lines = [
            f"Total draft rounds:        {self.num_drafts}",
            f"Total draft tokens:        {self.num_draft_tokens}",
            f"Total accepted tokens:     {self.num_accepted_tokens}",
            f"Overall acceptance rate:    {self.acceptance_rate:.2%}",
            f"Mean acceptance length:     {self.mean_acceptance_length:.3f}",
        ]
        for i, rate in enumerate(self.per_position_rates):
            lines.append(f"  Position {i} acceptance:   {rate:.2%}")
        return "\n".join(lines)


def collect_spec_decode_metrics(
    llm: LLM,
    num_speculative_tokens: int = 0,
) -> SpecDecodeMetrics:
    """Extract speculative decoding metrics from the engine.

    Args:
        llm: The vLLM ``LLM`` instance (after generation).
        num_speculative_tokens: Expected number of speculative positions
            (used to initialize the per-position array).

    Returns:
        A :class:`SpecDecodeMetrics` instance with aggregated values.
    """
    metrics_list: list[Metric] = llm.get_metrics()
    result = SpecDecodeMetrics(
        acceptance_counts_per_pos=[0] * num_speculative_tokens
    )

    for metric in metrics_list:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, Counter)
            result.num_drafts += metric.value
        elif metric.name == "vllm:spec_decode_num_draft_tokens":
            assert isinstance(metric, Counter)
            result.num_draft_tokens += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens":
            assert isinstance(metric, Counter)
            result.num_accepted_tokens += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            assert isinstance(metric, Vector)
            for pos in range(min(len(metric.values), num_speculative_tokens)):
                result.acceptance_counts_per_pos[pos] += metric.values[pos]

    logger.info(
        "Speculative decoding metrics: acceptance_length=%.3f, rate=%.2f%%",
        result.mean_acceptance_length,
        result.acceptance_rate * 100,
    )
    return result
