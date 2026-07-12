"""Prefill received-attention-mass recorder (Early-Established Anchor Status §4).

Accumulates, inside a query-chunked eager attention (numerically identical to full
eager), the column sums Σ_q A[q, i] per query head per key token — never materializing
the full N×N matrix outside the active chunk. Query heads are mapped to KV heads via
the GQA grouping afterwards. Also records the diagonal A[i,i] (to derive strict-future
mass) and odd/even-query column sums (a query-split stability gate).

Received mass for KV head h, key i:  M_{ih} = Σ_{r∈G(h)} Σ_{q≥i} A^r_{q,i}
Strict-future:                       M^>_{ih} = M_{ih} − Σ_{r∈G(h)} A^r_{i,i}
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import transformers.models.llama.modeling_llama as llama


class ReceivedMassRecorder:
    """Per-layer buffers keyed by attention module.layer_idx (query-head resolution)."""

    def __init__(self, target_layers, n_query_heads, n_kv_heads, seq_len, device):
        self.target = set(int(x) for x in target_layers)
        self.Hq, self.Hkv, self.N = int(n_query_heads), int(n_kv_heads), int(seq_len)
        self.group = self.Hq // self.Hkv
        z = lambda: torch.zeros(self.Hq, self.N, dtype=torch.float32, device=device)
        self.inclusive = {l: z() for l in self.target}
        self.diag = {l: z() for l in self.target}
        self.odd = {l: z() for l in self.target}
        self.even = {l: z() for l in self.target}

    def record(self, layer_idx, aw, start, end):
        """aw: [b=1, Hq, chunk, kv_len] fp32 softmax weights for query block [start:end]."""
        if layer_idx not in self.target:
            return
        a = aw[0].float()                                   # [Hq, chunk, kv_len]
        self.inclusive[layer_idx] += a.sum(dim=1)           # Σ over chunk queries -> [Hq, kv_len]
        q_idx = torch.arange(start, end, device=a.device)
        odd_mask = (q_idx % 2 == 1)
        self.odd[layer_idx] += a[:, odd_mask, :].sum(dim=1)
        self.even[layer_idx] += a[:, ~odd_mask, :].sum(dim=1)
        # diagonal A[q, q] for q in [start,end): local l -> key (start+l)
        loc = torch.arange(end - start, device=a.device)
        diagvals = a[:, loc, start + loc]                   # [Hq, chunk]
        self.diag[layer_idx][:, start:end] += diagvals

    def to_kv_heads(self, buf_by_layer):
        """Aggregate a {layer: [Hq, N]} buffer to {layer: [Hkv, N]} by summing GQA groups."""
        out = {}
        for l, b in buf_by_layer.items():
            out[l] = b.view(self.Hkv, self.group, self.N).sum(dim=1)   # Σ over group query heads
        return out


def _make_recording_chunked(chunk_size, recorder):
    repeat_kv = llama.repeat_kv

    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        b, h, q_len, hd = query.shape
        kv_len = key_states.shape[-2]
        out = torch.empty_like(query)
        layer_idx = getattr(module, "layer_idx", None)
        record = (q_len > 1) and (layer_idx in recorder.target)     # prefill only
        for start in range(0, q_len, chunk_size):
            end = min(start + chunk_size, q_len)
            q = query[:, :, start:end, :]
            aw = torch.matmul(q, key_states.transpose(2, 3)) * scaling
            if attention_mask is not None:
                aw = aw + attention_mask[:, :, start:end, :kv_len]
            aw = nn.functional.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
            if record:
                recorder.record(layer_idx, aw, start, end)
            out[:, :, start:end, :] = torch.matmul(aw, value_states)
        return out.transpose(1, 2).contiguous(), None

    return forward


@contextlib.contextmanager
def recording_received_mass(chunk_size, recorder):
    """Patch eager attention with a chunked+recording version for one forward."""
    orig = llama.eager_attention_forward
    llama.eager_attention_forward = _make_recording_chunked(chunk_size, recorder)
    try:
        yield
    finally:
        llama.eager_attention_forward = orig
