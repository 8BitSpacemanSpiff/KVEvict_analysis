"""Pre-/post-RoPE key capture for transformers 4.53.0 Llama models.

Strategy (handoff §8.2, option 2 — context-managed monkey patch restricted to
capture runs). In `LlamaAttention.forward` the keys pass through exactly one
call:

    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)  # pre-RoPE
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)  # post-RoPE

so the *input* `k` and *output* `k_embed` of `apply_rotary_pos_emb` are precisely
the two target tensors (§8.1), both with native KV-head layout
`[batch, num_kv_heads, seq, head_dim]` (repeat_kv happens later, inside the
attention interface). We temporarily replace the module-level
`apply_rotary_pos_emb` with a recorder, and wrap each *target* attention
module's `forward` so it stamps its `layer_idx` into a contextvar — giving the
recorder exact layer identity without relying on call ordering.

Nothing here modifies model numerics: the recorder calls the original function
and returns its output unchanged; only target layers set the contextvar, so
non-target layers are untouched.
"""
from __future__ import annotations

import contextlib
import contextvars
from typing import Iterable

import torch
import transformers.models.llama.modeling_llama as llama

_ACTIVE_LAYER: contextvars.ContextVar = contextvars.ContextVar("poscluster_active_layer", default=None)


@contextlib.contextmanager
def capture_keys(model, target_layers: Iterable[int]):
    """Context manager yielding a dict {layer_idx: {'pre':T, 'post':T}}.

    Tensors are detached, moved to CPU, and keep native KV-head layout
    [batch, num_kv_heads, seq, head_dim]. Call a single forward pass on `model`
    inside the `with` block to populate it.
    """
    targets = set(int(x) for x in target_layers)
    captures: dict[int, dict[str, torch.Tensor]] = {}

    orig_apply = llama.apply_rotary_pos_emb

    def recording_apply(q, k, cos, sin, *args, **kwargs):
        q_embed, k_embed = orig_apply(q, k, cos, sin, *args, **kwargs)
        layer = _ACTIVE_LAYER.get()
        if layer is not None and layer in targets:
            captures[layer] = {
                "pre": k.detach().to("cpu").clone(),
                "post": k_embed.detach().to("cpu").clone(),
            }
        return q_embed, k_embed

    # locate decoder layers (LlamaForCausalLM -> model.model.layers)
    base = model.model if hasattr(model, "model") else model
    layers = base.layers

    original_forwards: dict[int, callable] = {}

    def make_wrapper(layer_idx, attn_module):
        orig_forward = attn_module.forward

        def wrapped(*a, **kw):
            token = _ACTIVE_LAYER.set(layer_idx)
            try:
                return orig_forward(*a, **kw)
            finally:
                _ACTIVE_LAYER.reset(token)

        return orig_forward, wrapped

    llama.apply_rotary_pos_emb = recording_apply
    try:
        for l in targets:
            attn = layers[l].self_attn
            orig_forward, wrapped = make_wrapper(l, attn)
            original_forwards[l] = orig_forward
            attn.forward = wrapped
        yield captures
    finally:
        llama.apply_rotary_pos_emb = orig_apply
        for l, orig_forward in original_forwards.items():
            layers[l].self_attn.forward = orig_forward
