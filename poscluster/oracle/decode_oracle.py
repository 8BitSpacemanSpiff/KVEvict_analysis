"""Decode-based LU-KV oracle importance (the ACTUAL π*, matching the official
LU-KV curve-data procedure, evaluation/curve_data/step1_llama.py).

For each document (context) and each frozen question:
  1. prefill the CONTEXT only -> capture post-RoPE keys (for grouping) and the
     per-layer-normalized W_O-projected value norms (from context values),
  2. append `question + " Answer:"` and generate K_max=64 tokens
     (do_sample=True, temperature=0.7, seeded),
  3. during the 64 DECODE steps, record per context token j the running
     max over steps of (attention A_{t,h,j} * normalized_vnorm_{h,j}), per query
     head h,
  4. aggregate over query heads (SUM primary per protocol §3.4; MAX = official
     LU-KV aggregation / diagnostic) -> per KV head,
  5. average the per-question oracle over the frozen questions.

The context keys used for grouping are captured BEFORE the question is appended;
the question/continuation affect only the oracle labels, never the grouping
(T12). Generated token ids and the per-question seed are saved for reproducibility.
"""
from __future__ import annotations

import contextlib

import torch

from ..capture.eager_chunked import chunked_eager
from .lukv_oracle import projected_value_norm


def _clone_cache(cache):
    from transformers import DynamicCache
    new = DynamicCache()
    new.key_cache = [k.clone() for k in cache.key_cache]
    new.value_cache = [v.clone() for v in cache.value_cache]
    if hasattr(cache, "_seen_tokens"):
        new._seen_tokens = cache._seen_tokens
    return new


@torch.no_grad()
def prefill_context(model, context_ids, layers, heads, chunk=2048):
    """Prefill the context; return (cache, keys_by_lh, vnorm_by_layer).

    keys_by_lh[(l,h)] = post-RoPE key [ctx, d] (cpu). vnorm_by_layer[l] =
    per-layer-normalized projected value norm [n_heads, ctx] (cuda, fp32).
    """
    from transformers import DynamicCache
    grabbed = {}

    def mk(l):
        def hook(mod, a, kw, out):
            c = kw["past_key_value"]
            grabbed[l] = (mod, c.key_cache[l], c.value_cache[l])
        return hook

    handles = [model.model.layers[l].self_attn.register_forward_hook(mk(l), with_kwargs=True) for l in layers]
    cache = DynamicCache()
    try:
        with chunked_eager(chunk):
            out = model(input_ids=context_ids, use_cache=True, past_key_values=cache)
    finally:
        for h in handles:
            h.remove()
    cache = out.past_key_values
    ctx_len = context_ids.shape[1]

    n_heads = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_groups = n_heads // n_kv
    keys_by_lh, vnorm_by_layer = {}, {}
    for l in layers:
        mod, keys, values = grabbed[l]
        for h in heads:
            keys_by_lh[(l, h)] = keys[0, h].detach().to("cpu").clone()   # [ctx, d] bf16
        pvn = projected_value_norm(values, mod.o_proj.weight, n_heads, n_groups)[0]  # [n_heads, ctx] fp32
        vnorm_by_layer[l] = (pvn / (pvn.sum() + 1e-9))                                # per-layer normalized
    return cache, keys_by_lh, vnorm_by_layer, ctx_len


@torch.no_grad()
def decode_record(model, context_cache, q_ids, ctx_len, layers, vnorm_by_layer, seed,
                  max_new_tokens=64, temperature=0.7):
    """Decode K_max tokens from context+question; return per-query-head oracle
    importance {l: [n_heads, ctx_len]} (max over steps of attn*vnorm) and the
    generated token ids."""
    cache = _clone_cache(context_cache)
    # prefill the question suffix (not recorded)
    out = model(input_ids=q_ids, past_key_values=cache, use_cache=True)
    logits = out.logits[:, -1]
    cache = out.past_key_values
    n_heads = model.config.num_attention_heads
    per_qhead = {l: torch.zeros(n_heads, ctx_len, device=model.device, dtype=torch.float32)
                 for l in layers}
    gen = []
    g = torch.Generator(device=model.device)
    g.manual_seed(seed)
    for _ in range(max_new_tokens):
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=g)
        gen.append(int(nxt.item()))
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True, output_attentions=True)
        logits = out.logits[:, -1]
        cache = out.past_key_values
        for l in layers:
            a = out.attentions[l][0, :, 0, :ctx_len].float()        # [n_heads, ctx]
            weighted = a * vnorm_by_layer[l]                        # per query head * normalized vnorm
            per_qhead[l] = torch.maximum(per_qhead[l], weighted)
        if nxt.item() == model.config.eos_token_id:
            break
    return per_qhead, gen


def aggregate_to_kv(per_qhead_layer, n_groups, aggregation):
    """[n_heads, ctx] -> [n_kv, ctx] via sum/max over each KV head's query group."""
    n_heads, ctx = per_qhead_layer.shape
    v = per_qhead_layer.view(n_heads // n_groups, n_groups, ctx)
    if aggregation == "sum":
        return v.sum(dim=1)
    if aggregation == "max":
        return v.max(dim=1).values
    raise ValueError(aggregation)


@torch.no_grad()
def decode_oracle_document(model, tok, context_ids, questions, layers, heads,
                           max_new_tokens=64, temperature=0.7, chunk=2048, base_seed=0):
    """Full decode oracle for one document over its frozen questions.

    questions: list of {"text": str, "seed": int}. Returns:
      keys_by_lh, oracle_sum_by_lh[(l,h)] [ctx], oracle_max_by_lh[(l,h)] [ctx],
      generated (per-question token ids), ctx_len.
    """
    cache, keys_by_lh, vnorm_by_layer, ctx_len = prefill_context(model, context_ids, layers, heads, chunk)
    n_heads = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_groups = n_heads // n_kv

    sum_acc = {l: torch.zeros(n_kv, ctx_len, device=model.device, dtype=torch.float32) for l in layers}
    max_acc = {l: torch.zeros(n_kv, ctx_len, device=model.device, dtype=torch.float32) for l in layers}
    generated = []
    for qi, q in enumerate(questions):
        q_ids = tok(q["text"] + " Answer:", return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        per_qhead, gen = decode_record(model, cache, q_ids, ctx_len, layers, vnorm_by_layer,
                                       seed=q.get("seed", base_seed + qi),
                                       max_new_tokens=max_new_tokens, temperature=temperature)
        for l in layers:
            sum_acc[l] += aggregate_to_kv(per_qhead[l], n_groups, "sum")
            max_acc[l] += aggregate_to_kv(per_qhead[l], n_groups, "max")
        generated.append({"question_index": qi, "seed": q.get("seed", base_seed + qi), "token_ids": gen})

    nq = len(questions)
    oracle_sum, oracle_max = {}, {}
    for l in layers:
        s = (sum_acc[l] / nq).to("cpu")   # average over questions
        m = (max_acc[l] / nq).to("cpu")
        for hi, h in enumerate(heads):
            oracle_sum[(l, h)] = s[h].clone()
            oracle_max[(l, h)] = m[h].clone()
    return keys_by_lh, oracle_sum, oracle_max, generated, ctx_len
