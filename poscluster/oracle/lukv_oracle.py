"""SUPPLEMENTARY remaining-prefill projected-attention diagnostic — NOT the gate
oracle. The canonical G1 oracle is the DECODE-based oracle in decode_oracle.py
(K_max=64 generated tokens). This module is retained because (a) its
`projected_value_norm` helper is reused by the decode oracle, and (b) the
remaining-prefill variant is a documented mechanistic diagnostic
(docs/G1_PREFILL_DIAGNOSTIC.md). Do not use `lukv_oracle_importance` for the gate.

Remaining-prefill importance (diagnostic form of Eq. 4).

    I_{l,h,j} = max_{k in future queries} ( A_{l,h,k,j} · || v_{l,h,j} W_O^{(l,h)} || )

per query head h and key j, where:
  - A_{l,h,k,j} is the POST-SOFTMAX attention weight from a future query k to key j,
  - the max is over future queries (here: remaining-prefill positions k > j; the
    paper uses a future *decoding* window K_max — see FUTURE-QUERY NOTE below),
  - the value term is the OUTPUT-PROJECTED value ‖v_j W_O^{(l,h)}‖ (head-specific
    output-projection block), NOT the raw value-vector norm.

Per-query-head importances are then aggregated over each KV head's query-head set
(protocol §3.4): SUM primary, MAX diagnostic. This uses ACTUAL future attention
(computed here), unlike the deployable Expected-Attention heuristic.

FUTURE-QUERY NOTE (researcher-visible choice): the LU-KV paper defines the future
set as a decode window K_max; we use all remaining-prefill queries k > j (a
deterministic, continuation-free analogue that the reviewer accepted). A bounded
window is supported via `future_window`. No artificial sink protection: the oracle
reports real importance for every token (the last token has no future query → 0).

SINK NOTE: unlike the Expected-Attention selector, the oracle does NOT pad sink
tokens with a global max — it reports their genuine Eq. 4 importance.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


def max_future_attention(q: torch.Tensor, k: torch.Tensor, query_chunk: int = 1024,
                         future_window: int | None = None) -> torch.Tensor:
    """max over future queries k>j of post-softmax causal attention A[k,j].

    q, k: [b, n_heads, seq, d] (post-RoPE, repeat_kv-expanded keys). Computed in
    fp32, query-chunked so the full [q,k] matrix is never materialized. Returns
    [b, n_heads, seq] (per key j).
    """
    q = q.float()
    k = k.float()
    b, h, seq, d = q.shape
    scale = 1.0 / math.sqrt(d)
    running = torch.zeros(b, h, seq, device=q.device, dtype=torch.float32)
    kt = k.transpose(2, 3)  # [b,h,d,seq]
    for s in range(0, seq, query_chunk):
        e = min(s + query_chunk, seq)
        scores = torch.matmul(q[:, :, s:e], kt) * scale  # [b,h,blk,seq]
        idx = torch.arange(seq, device=q.device)
        qpos = torch.arange(s, e, device=q.device).unsqueeze(1)  # [blk,1]
        causal = idx.unsqueeze(0) > qpos                          # key > query -> mask
        scores = scores.masked_fill(causal.view(1, 1, e - s, seq), float("-inf"))
        attn = F.softmax(scores, dim=-1)                          # over keys, fp32
        # zero self (k==j) so the column-max counts only strictly-future queries
        diag = (idx.unsqueeze(0) == qpos).view(1, 1, e - s, seq)
        attn = attn.masked_fill(diag, 0.0)
        if future_window is not None:
            # key j counted only for queries k in (j, j+future_window]
            too_far = (qpos - idx.unsqueeze(0)) > future_window
            attn = attn.masked_fill(too_far.view(1, 1, e - s, seq), 0.0)
        running = torch.maximum(running, attn.max(dim=2).values)   # max over queries in block
    return running


def projected_value_norm(values: torch.Tensor, o_proj_weight: torch.Tensor,
                         n_heads: int, n_groups: int) -> torch.Tensor:
    """‖v_j W_O^{(h)}‖ per query head h and key j.

    values: [b, n_kv, seq, d]. o_proj_weight: [hidden, n_heads*d] (transformers
    o_proj maps concatenated head outputs -> hidden). Returns [b, n_heads, seq].
    """
    values = values.float()
    W = o_proj_weight.float()
    b, n_kv, seq, d = values.shape
    out = torch.empty(b, n_heads, seq, device=values.device, dtype=torch.float32)
    for hh in range(n_heads):
        g = hh // n_groups                              # KV head feeding query head hh
        Wblk = W[:, hh * d:(hh + 1) * d]                # [hidden, d]
        proj = torch.matmul(values[:, g], Wblk.t())     # [b, seq, hidden]
        out[:, hh] = proj.norm(dim=-1)
    return out


@torch.no_grad()
def lukv_oracle_per_head(module, hidden_states, keys, values, position_embeddings,
                         query_chunk: int = 1024, future_window: int | None = None):
    """Per-query-head Eq. 4 oracle importance [b, n_heads, seq] and n_groups.

    Computes the expensive future-attention column-max and projected value once,
    so multiple GQA aggregations reuse it.
    module: LlamaAttention (q_proj, o_proj, config). keys/values: cache tensors
    [b, n_kv, seq, d] (post-RoPE keys). position_embeddings: (cos, sin).
    """
    cfg = module.config
    n_heads = cfg.num_attention_heads
    b, n_kv, seq, d = keys.shape
    n_groups = n_heads // n_kv
    # queries (recomputed to match the model exactly: q_proj + same RoPE)
    q = module.q_proj(hidden_states).view(b, seq, n_heads, d).transpose(1, 2)
    cos, sin = position_embeddings
    q, _ = apply_rotary_pos_emb(q, q, cos, sin)
    k_rep = repeat_kv(keys, n_groups)
    maxfut = max_future_attention(q, k_rep, query_chunk=query_chunk, future_window=future_window)
    pvn = projected_value_norm(values, module.o_proj.weight, n_heads, n_groups)
    return maxfut * pvn, n_groups  # [b, n_heads, seq], int


def aggregate_oracle(per_head, n_groups, aggregation: str) -> torch.Tensor:
    """GQA aggregate per-head oracle importance -> per KV head [b, n_kv, seq]."""
    b, n_heads, seq = per_head.shape
    ph = per_head.view(b, n_heads // n_groups, n_groups, seq)
    if aggregation == "sum":
        return ph.sum(dim=2)
    if aggregation == "max":
        return ph.max(dim=2).values
    if aggregation == "mean":
        return ph.mean(dim=2)
    raise ValueError(f"aggregation must be sum/max/mean, got {aggregation!r}")


@torch.no_grad()
def lukv_oracle_importance(module, hidden_states, keys, values, position_embeddings,
                           aggregation: str = "sum", query_chunk: int = 1024,
                           future_window: int | None = None) -> torch.Tensor:
    """True Eq. 4 oracle importance per KV head [b, n_kv, seq]."""
    per_head, n_groups = lukv_oracle_per_head(
        module, hidden_states, keys, values, position_embeddings, query_chunk, future_window)
    return aggregate_oracle(per_head, n_groups, aggregation)
