"""GQA query-head aggregation for the oracle utility (protocol §3.4, frozen).

Per KV head, utility aggregates over the associated query-head set Q(h_KV):
  - SUM is primary (native),
  - MAX is the worst-consumer diagnostic (never primary),
  - MEAN reproduces upstream ExpectedAttentionPress (used only for the
    equivalence test against upstream).
Per-query-head heterogeneity is reported as supporting analysis.
"""
from __future__ import annotations

import torch

VALID = ("sum", "max", "mean")


def aggregate_query_heads(group_scores: torch.Tensor, mode: str) -> torch.Tensor:
    """group_scores: [bsz, n_kv, n_groups, q_len] -> [bsz, n_kv, q_len]."""
    if mode == "sum":
        return group_scores.sum(dim=2)
    if mode == "max":
        return group_scores.max(dim=2).values
    if mode == "mean":
        return group_scores.mean(dim=2)
    raise ValueError(f"aggregation must be one of {VALID}, got {mode!r}")
