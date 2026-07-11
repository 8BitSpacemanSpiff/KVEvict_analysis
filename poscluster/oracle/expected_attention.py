"""Expected-Attention importance — a DEPLOYABLE heuristic, NOT the LU-KV oracle.

This wraps upstream `ExpectedAttentionPress` (the inner press of the `lu_ea`
variant). It *predicts* future attention from current query mean/covariance and
rescales by the raw value-vector norm ‖V‖. It does **not** use actual future
attention, does not take the max over future queries, and does not apply the head
output projection W_O — so it is a heuristic selector, not the Eq. 4 oracle
importance (see poscluster/oracle/lukv_oracle.py for the true oracle).

Kept because it reproduces upstream `ExpectedAttentionPress` exactly (mean
aggregation) and is a legitimate deployable-selector arm for the grouping×selection
factorial.

GQA aggregation (protocol §3.4): epsilon and the value-norm rescale are applied
PER QUERY HEAD, then aggregated. With the raw (shared) value norm this makes
sum = G·mean (identical ranking); mean reproduces upstream; max is the
worst-consumer diagnostic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import repeat_kv

from kvpress import ExpectedAttentionPress

from .gqa_aggregation import aggregate_query_heads


def prepare_model_for_expected_attention(model) -> None:
    """Attach the model-level rotary to each attention module (kvpress base_press
    does this; transformers 4.53 LlamaAttention has no rotary_emb of its own)."""
    for layer in model.model.layers:
        layer.self_attn.rotary_emb = model.model.rotary_emb


@dataclass
class ExpectedAttentionImportance(ExpectedAttentionPress):
    """Deployable Expected-Attention importance with protocol GQA aggregation.

    Defaults match `lu_ea`'s inner press (epsilon=2e-2). `aggregation` is 'sum'
    (primary), 'max' (diagnostic), or 'mean' (upstream-equivalent).
    """

    aggregation: str = "sum"
    epsilon: float = 2e-2

    def _group_scores(self, module, hidden_states, keys, values):
        """Per-query-head softmaxed expected-attention scores BEFORE aggregation
        and BEFORE epsilon/vnorm. Returns (group_scores[b,n_kv,n_groups,q_len],
        values_without_sink)."""
        assert keys.size(2) > self.n_sink, f"need more than n_sink={self.n_sink} tokens"
        keys = keys[:, :, self.n_sink:]
        values = values[:, :, self.n_sink:]
        mean_query, cov_query = self.get_query_statistics(module, hidden_states)
        bsz, n_kv, q_len, d = keys.shape
        n_groups = module.config.num_attention_heads // n_kv
        keysT = repeat_kv(keys, n_groups).transpose(2, 3)
        scores = torch.matmul(mean_query.unsqueeze(2), keysT).squeeze(2) / math.sqrt(d)
        if self.use_covariance:
            scores += torch.einsum("bhin, bhij, bhjn->bhn", keysT, cov_query, keysT) / d / 2
        scores = F.softmax(scores, dim=-1)
        scores = scores.view(bsz, n_kv, n_groups, q_len)
        return scores, values

    def importance(self, module, hidden_states, keys, values, aggregation=None):
        """Per-KV-head importance [b, n_kv, seq_len]. Epsilon and value-norm are
        applied PER QUERY HEAD, then aggregated (fixes the earlier epsilon-stage
        bug so `sum` = G·`mean`)."""
        agg = aggregation or self.aggregation
        group_scores, values_ns = self._group_scores(module, hidden_states, keys, values)
        vnorm = values_ns.norm(dim=-1)  # [b, n_kv, q_len]; shared across the query group
        if self.use_vnorm:
            per_q = (group_scores + self.epsilon) * vnorm.unsqueeze(2)
        else:
            per_q = group_scores + self.epsilon
        scores = aggregate_query_heads(per_q, agg)  # over query heads (dim=2)
        scores = F.pad(scores, (self.n_sink, 0), value=scores.max().item())
        return scores

    def per_query_head_scores(self, module, hidden_states, keys, values):
        """Per-query-head expected-attention scores [b, n_kv, n_groups, q_len]
        (before epsilon/vnorm) for GQA heterogeneity analysis."""
        group_scores, _ = self._group_scores(module, hidden_states, keys, values)
        return group_scores

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        return self.importance(module, hidden_states, keys, values)
