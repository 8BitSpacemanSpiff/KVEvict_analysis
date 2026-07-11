"""LU-KV projected-value-aware oracle importance (handoff §13.1).

The LU-KV `lu_ea` variant is
    LUPress(press=ExpectedAttentionPress(epsilon=2e-2), sink=4, window=1)
so the projected-value-aware importance is upstream `ExpectedAttentionPress.score`:
per-query-head expected future attention (query mean/cov + averaged RoPE rotation
over `n_future_positions`), rescaled by ||V|| (`use_vnorm`). LUPress itself only
does head-wise *budget allocation*, which G1 replaces with its own proportional
allocation rule (§3.2) — so we wrap the scorer, not LUPress.

We ADAPT rather than reimplement: `OracleImportance` subclasses
`ExpectedAttentionPress` and reuses `get_query_statistics` and every upstream
parameter unchanged (n_future_positions=512, n_sink=4, use_covariance=True,
use_vnorm=True, epsilon). The ONLY change is the GQA aggregation over query heads:
upstream hardcodes MEAN, but protocol §3.4 (which outranks upstream, §2) freezes
SUM as primary and MAX as the worst-consumer diagnostic. We therefore intercept
the per-query-head softmaxed scores BEFORE aggregation and aggregate ourselves;
with aggregation="mean" this reproduces upstream exactly (see the equivalence
test, handoff §13.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import repeat_kv

from kvpress import ExpectedAttentionPress

from .gqa_aggregation import aggregate_query_heads


def prepare_model_for_oracle(model) -> None:
    """Attach the model-level rotary embedding to each attention module, exactly
    as kvpress `base_press` does (transformers 4.53 LlamaAttention has no
    `rotary_emb` of its own; `get_query_statistics` needs `module.rotary_emb`).
    Idempotent — points each attn at the same shared module."""
    for layer in model.model.layers:
        layer.self_attn.rotary_emb = model.model.rotary_emb


@dataclass
class OracleImportance(ExpectedAttentionPress):
    """LU-KV projected-value-aware oracle importance with protocol GQA aggregation.

    Defaults match `lu_ea` (epsilon=2e-2). `aggregation` is 'sum' (primary),
    'max' (diagnostic), or 'mean' (upstream-equivalent, for the equivalence test).
    """

    aggregation: str = "sum"
    epsilon: float = 2e-2  # lu_ea uses ExpectedAttentionPress(epsilon=2e-2)

    def _group_scores(self, module, hidden_states, keys, values):
        """Per-query-head softmaxed expected-attention scores BEFORE aggregation.

        Mirrors ExpectedAttentionPress.score up to (but not including) the
        `.mean(dim=2)` group-averaging. Returns
        (group_scores[bsz, n_kv, n_groups, q_len], values_without_sink).
        """
        assert keys.size(2) > self.n_sink, f"need more than n_sink={self.n_sink} tokens"
        keys = keys[:, :, self.n_sink:]
        values = values[:, :, self.n_sink:]

        mean_query, cov_query = self.get_query_statistics(module, hidden_states)

        bsz, num_key_value_heads, q_len, d = keys.shape
        num_key_value_groups = module.config.num_attention_heads // num_key_value_heads
        keysT = repeat_kv(keys, num_key_value_groups).transpose(2, 3)
        scores = torch.matmul(mean_query.unsqueeze(2), keysT).squeeze(2) / math.sqrt(d)
        if self.use_covariance:
            scores += torch.einsum("bhin, bhij, bhjn->bhn", keysT, cov_query, keysT) / d / 2
        scores = F.softmax(scores, dim=-1)
        scores = scores.view(bsz, num_key_value_heads, num_key_value_groups, q_len)
        return scores, values

    def importance(self, module, hidden_states, keys, values, aggregation=None):
        """Per-KV-head oracle importance [bsz, n_kv, seq_len] (with sink tokens
        restored at max score, as upstream)."""
        agg = aggregation or self.aggregation
        group_scores, values_ns = self._group_scores(module, hidden_states, keys, values)
        scores = aggregate_query_heads(group_scores, agg)
        if self.use_vnorm:
            scores = (scores + self.epsilon) * values_ns.norm(dim=-1)
        scores = F.pad(scores, (self.n_sink, 0), value=scores.max().item())
        return scores

    def per_query_head_scores(self, module, hidden_states, keys, values):
        """Per-query-head expected-attention scores [bsz, n_kv, n_groups, q_len]
        for GQA heterogeneity analysis (§3.4 supporting)."""
        group_scores, _ = self._group_scores(module, hidden_states, keys, values)
        return group_scores

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        """ScorerPress interface — uses the configured `aggregation`."""
        return self.importance(module, hidden_states, keys, values)
