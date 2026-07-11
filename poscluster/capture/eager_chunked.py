"""Query-chunked eager attention — numerically identical to transformers 4.53.0
`eager_attention_forward`, with bounded memory so the 16k-token G0 stratum fits.

Full eager materializes the whole `[b, heads, seq, seq]` score + fp32 softmax
matrix (32 GiB at seq=16384), which OOMs an 80 GB A100. Softmax is row-wise per
query, and `attn_output = softmax(QKᵀ)·V` is computed per query independently, so
processing queries in blocks yields **bit-identical** output while capping the
transient softmax to `[b, heads, chunk, seq]`. This is the faithful way to honor
the frozen `attn_implementation = "eager"` decision on long prompts; it is
validated bit-identical to full eager in tests before use.

Only the attention *output* path is chunked; the pre-/post-RoPE keys captured by
`capture_keys` are produced earlier in `LlamaAttention.forward` and are untouched.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import transformers.models.llama.modeling_llama as llama


def _make_chunked(chunk_size: int):
    repeat_kv = llama.repeat_kv

    def chunked_eager_attention_forward(module, query, key, value, attention_mask,
                                        scaling, dropout=0.0, **kwargs):
        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        b, h, q_len, hd = query.shape
        kv_len = key_states.shape[-2]
        out = torch.empty_like(query)
        for start in range(0, q_len, chunk_size):
            end = min(start + chunk_size, q_len)
            q = query[:, :, start:end, :]
            aw = torch.matmul(q, key_states.transpose(2, 3)) * scaling
            if attention_mask is not None:
                aw = aw + attention_mask[:, :, start:end, :kv_len]
            aw = nn.functional.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
            out[:, :, start:end, :] = torch.matmul(aw, value_states)
        attn_output = out.transpose(1, 2).contiguous()
        return attn_output, None

    return chunked_eager_attention_forward


@contextlib.contextmanager
def chunked_eager(chunk_size: int = 2048):
    """Temporarily replace the module-global eager_attention_forward with a
    query-chunked, numerically-identical version. Model config must be eager."""
    orig = llama.eager_attention_forward
    llama.eager_attention_forward = _make_chunked(chunk_size)
    try:
        yield
    finally:
        llama.eager_attention_forward = orig
