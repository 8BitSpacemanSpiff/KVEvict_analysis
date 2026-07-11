"""Decode-based LU-KV oracle for LongBench examples (one context-question unit).

Given a LongBench example's OFFICIAL prompt (instruction + context + question +
answer cue) and the frozen CONTEXT token span, per (layer, KV head):
  1. prefill the full prompt -> capture post-RoPE keys for the CONTEXT SPAN only
     (grouping candidates) and the per-layer-normalized W_O-projected value norms
     for the context span;
  2. `model.generate(prompt, do_sample, temperature=0.7, max_new_tokens=64)` owns
     token selection / EOS;
  3. record, per context token j, the running max over the actual single-token
     decode queries of (A_{t,h,j} * normalized_vnorm_{h,j});
  4. aggregate over query heads (SUM primary / MAX diagnostic) -> per KV head.

Grouping/oracle operate ONLY on the context span; instruction, question, answer-
cue and generated tokens are excluded (they are never returned as keys/importance).
"""
from __future__ import annotations

import torch

from ..capture.eager_chunked import chunked_eager
from .decode_recorder import DecodeRecorder, recording_attention
from .lukv_oracle import projected_value_norm


@torch.no_grad()
def prefill_prompt(model, prompt_ids, ctx_start, ctx_end, layers, heads, chunk=2048):
    """Prefill the full prompt; return context-span keys + per-layer-normalized
    projected value norms for the context span. ctx_end is inclusive."""
    from transformers import DynamicCache
    grabbed = {}

    def mk(l):
        def hook(mod, a, kw, out):
            c = kw["past_key_value"]
            grabbed[l] = (mod, c.key_cache[l], c.value_cache[l])
        return hook

    handles = [model.model.layers[l].self_attn.register_forward_hook(mk(l), with_kwargs=True) for l in layers]
    try:
        with chunked_eager(chunk):
            model(input_ids=prompt_ids, use_cache=True, past_key_values=DynamicCache())
    finally:
        for h in handles:
            h.remove()

    n_heads = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_groups = n_heads // n_kv
    a, b = ctx_start, ctx_end + 1
    keys_by_lh, vnorm_by_layer = {}, {}
    for l in layers:
        mod, keys, values = grabbed[l]
        kspan = keys[:, :, a:b]          # [1, n_kv, n_ctx, d]
        vspan = values[:, :, a:b]
        for h in heads:
            keys_by_lh[(l, h)] = kspan[0, h].detach().to("cpu").clone()   # [n_ctx, d]
        pvn = projected_value_norm(vspan, mod.o_proj.weight, n_heads, n_groups)[0]  # [n_heads, n_ctx]
        vnorm_by_layer[l] = (pvn / (pvn.sum() + 1e-9)).to(model.device)
    return keys_by_lh, vnorm_by_layer, (b - a), n_groups


def _aggregate(per_qhead, n_groups, aggregation):
    n_heads, ctx = per_qhead.shape
    v = per_qhead.view(n_heads // n_groups, n_groups, ctx)
    return v.sum(dim=1) if aggregation == "sum" else v.max(dim=1).values


@torch.no_grad()
def decode_oracle_example(model, tok, prompt_ids, ctx_start, ctx_end, layers, heads,
                          max_new_tokens=64, temperature=0.7, chunk=2048, seed=0):
    """Return context-span keys + decode-oracle importance for one LongBench example.

    keys_by_lh[(l,h)] = [n_ctx, d]; oracle_sum/oracle_max[(l,h)] = [n_ctx]; generated.
    """
    keys_by_lh, vnorm_by_layer, n_ctx, n_groups = prefill_prompt(
        model, prompt_ids, ctx_start, ctx_end, layers, heads, chunk)
    n_heads = model.config.num_attention_heads
    recorder = DecodeRecorder(ctx_start, n_ctx, layers, vnorm_by_layer, n_heads, model.device)
    attn_mask = torch.ones_like(prompt_ids)
    recorder.reset()
    torch.manual_seed(seed)
    try:
        recorder.active = True
        with recording_attention(recorder, chunk):
            out = model.generate(input_ids=prompt_ids, attention_mask=attn_mask, do_sample=True,
                                 temperature=temperature, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.eos_token_id, use_cache=True,
                                 return_dict_in_generate=True)
    finally:
        recorder.active = False
    gen_ids = out.sequences[0, prompt_ids.shape[1]:].tolist()
    osum, omax = {}, {}
    for l in layers:
        s = _aggregate(recorder.running[l], n_groups, "sum").to("cpu")   # [n_kv, n_ctx]
        m = _aggregate(recorder.running[l], n_groups, "max").to("cpu")
        for h in heads:
            osum[(l, h)] = s[h].clone()
            omax[(l, h)] = m[h].clone()
    generated = {"seed": seed, "token_ids": gen_ids, "answer_text": tok.decode(gen_ids),
                 "num_generated_tokens": len(gen_ids),
                 "recorded_decode_queries": recorder.recorded_decode_queries}
    return keys_by_lh, osum, omax, generated, n_ctx
