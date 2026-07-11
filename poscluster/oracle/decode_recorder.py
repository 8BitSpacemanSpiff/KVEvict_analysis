"""Decode-step attention recorder for the LU-KV oracle, driven by `model.generate`.

Rather than a hand-rolled sampling loop, we let `model.generate(do_sample=True,
temperature=0.7, max_new_tokens=K_max)` own token selection / logits processing /
EOS handling (faithful to the official LU-KV `curve_data/step1_llama.py`), and
record attention with a context-managed patch of the eager attention interface —
the analogue of the official `custom_attn_forward_wrapper`.

The patch:
  - PREFILL forwards (q_len > 1, e.g. the context+question prompt): compute
    attention query-chunked so long (16k) contexts fit; do NOT record.
  - DECODE forwards (q_len == 1): compute attention normally and, for target
    layers, record per query head the running max over decode steps of
    (attention_to_context * per-layer-normalized W_O-projected value norm).

Per-query-head running maxima are aggregated later (sum primary / max diagnostic).
"""
from __future__ import annotations

import contextlib
import math

import torch
from torch.nn import functional as F
import transformers.models.llama.modeling_llama as llama


class DecodeRecorder:
    """Holds per-query-head running max over decode steps of decode attention to a
    CONTEXT SPAN [context_start, context_start+context_len), per target layer. The
    span excludes instruction / question / answer-cue / generated tokens."""

    def __init__(self, context_start, context_len, target_layers, vnorm_by_layer, n_heads, device):
        self.context_start = int(context_start)
        self.context_len = int(context_len)
        self.target = set(int(x) for x in target_layers)
        self.vnorm = vnorm_by_layer               # {layer: [n_heads, context_len] fp32}
        self.n_heads = n_heads
        self.device = device
        self.running = {l: torch.zeros(n_heads, context_len, device=device, dtype=torch.float32)
                        for l in self.target}
        self.active = False
        self.recorded_decode_queries = 0

    def reset(self):
        for l in self.target:
            self.running[l].zero_()
        self.recorded_decode_queries = 0

    def record(self, layer_idx, attn_weights):
        # attn_weights: [b, n_heads, 1, kv_len] for a single decode query
        if not self.active or layer_idx not in self.target:
            return
        s = self.context_start
        a = attn_weights[0, :, 0, s:s + self.context_len].float()   # [n_heads, n_ctx]
        weighted = a * self.vnorm[layer_idx]
        self.running[layer_idx] = torch.maximum(self.running[layer_idx], weighted)
        if layer_idx == min(self.target):
            self.recorded_decode_queries += 1


def _chunked_prefill_attention(module, query, key, value, attention_mask, scaling, chunk):
    """Query-chunked eager attention (bit-identical to full eager), returns
    (attn_output, None). Used for long prefill forwards."""
    repeat_kv = llama.repeat_kv
    k = repeat_kv(key, module.num_key_value_groups)
    v = repeat_kv(value, module.num_key_value_groups)
    b, h, q_len, d = query.shape
    kv_len = k.shape[-2]
    out = torch.empty_like(query)
    for s in range(0, q_len, chunk):
        e = min(s + chunk, q_len)
        aw = torch.matmul(query[:, :, s:e], k.transpose(2, 3)) * scaling
        if attention_mask is not None:
            aw = aw + attention_mask[:, :, s:e, :kv_len]
        aw = F.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
        out[:, :, s:e, :] = torch.matmul(aw, v)
    return out.transpose(1, 2).contiguous(), None


@contextlib.contextmanager
def recording_attention(recorder: DecodeRecorder, chunk: int = 2048):
    """Patch the eager attention interface to chunk long prefills and record
    decode-step attention. Model config must be eager."""
    orig = llama.eager_attention_forward

    def patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        q_len = query.shape[2]
        if q_len == 1:
            # decode step: native eager (returns attn weights), then record
            attn_output, attn_weights = orig(module, query, key, value, attention_mask,
                                             scaling, dropout=dropout, **kwargs)
            recorder.record(getattr(module, "layer_idx", -1), attn_weights)
            return attn_output, attn_weights
        # prefill: query-chunked, no recording
        return _chunked_prefill_attention(module, query, key, value, attention_mask, scaling, chunk)

    llama.eager_attention_forward = patched
    try:
        yield
    finally:
        llama.eager_attention_forward = orig
