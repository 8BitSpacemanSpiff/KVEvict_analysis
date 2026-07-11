"""Decode-based LU-KV oracle importance (official procedure, per-question).

For each document (context) and each frozen question:
  1. prefill the CONTEXT only -> capture post-RoPE keys (grouping) and the
     per-layer-normalized W_O-projected value norms,
  2. `model.generate(context + question + " Answer:", do_sample=True,
     temperature=0.7, max_new_tokens=K_max)` — generation owns token selection /
     logits processing / EOS (faithful to official step1_llama.py),
  3. a recording attention patch tracks, per context token j and query head h, the
     running max over decode steps of (A_{t,h,j} * normalized_vnorm_{h,j}),
  4. aggregate over query heads (SUM primary / MAX diagnostic) -> per KV head.

Per-question oracle vectors are kept SEPARATE (not averaged here): utility is
computed per question and averaged within the document at analysis time, because
top-k selection is nonlinear (reviewer #1). Generated token ids + decoded answers
+ seeds are returned for reproducibility/audit.
"""
from __future__ import annotations

import torch

from ..capture.eager_chunked import chunked_eager
from .decode_recorder import DecodeRecorder, recording_attention
from .lukv_oracle import projected_value_norm


@torch.no_grad()
def prefill_context(model, context_ids, layers, heads, chunk=2048):
    """Prefill context; return keys_by_lh and vnorm_by_layer (per-layer-normalized
    projected value norm [n_heads, ctx])."""
    grabbed = {}

    def mk(l):
        def hook(mod, a, kw, out):
            c = kw["past_key_value"]
            grabbed[l] = (mod, c.key_cache[l], c.value_cache[l])
        return hook

    handles = [model.model.layers[l].self_attn.register_forward_hook(mk(l), with_kwargs=True) for l in layers]
    from transformers import DynamicCache
    try:
        with chunked_eager(chunk):
            model(input_ids=context_ids, use_cache=True, past_key_values=DynamicCache())
    finally:
        for h in handles:
            h.remove()
    ctx_len = context_ids.shape[1]
    n_heads = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    n_groups = n_heads // n_kv
    keys_by_lh, vnorm_by_layer = {}, {}
    for l in layers:
        mod, keys, values = grabbed[l]
        for h in heads:
            keys_by_lh[(l, h)] = keys[0, h].detach().to("cpu").clone()
        pvn = projected_value_norm(values, mod.o_proj.weight, n_heads, n_groups)[0]  # [n_heads, ctx]
        vnorm_by_layer[l] = (pvn / (pvn.sum() + 1e-9)).to(model.device)
    return keys_by_lh, vnorm_by_layer, ctx_len, n_groups


def _aggregate(per_qhead, n_groups, aggregation):
    n_heads, ctx = per_qhead.shape
    v = per_qhead.view(n_heads // n_groups, n_groups, ctx)
    return v.sum(dim=1) if aggregation == "sum" else v.max(dim=1).values


@torch.no_grad()
def decode_oracle_document(model, tok, context_ids, questions, layers, heads,
                           max_new_tokens=64, temperature=0.7, chunk=2048):
    """Return per-question oracle vectors.

    keys_by_lh[(l,h)] = [ctx] key; oracle_sum_by_lhq[(l,h)] = [n_q, ctx];
    oracle_max_by_lhq[(l,h)] = [n_q, ctx]; generated = per-question audit info.
    """
    keys_by_lh, vnorm_by_layer, ctx_len, n_groups = prefill_context(model, context_ids, layers, heads, chunk)
    n_heads = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    recorder = DecodeRecorder(ctx_len, layers, vnorm_by_layer, n_heads, model.device)
    eos = tok.eos_token_id

    nq = len(questions)
    osum = {(l, h): torch.zeros(nq, ctx_len) for l in layers for h in heads}
    omax = {(l, h): torch.zeros(nq, ctx_len) for l in layers for h in heads}
    generated = []
    q_text_key = "question" if questions and "question" in questions[0] else "text"
    for qi, q in enumerate(questions):
        q_ids = tok(q[q_text_key] + " Answer:", return_tensors="pt",
                    add_special_tokens=False)["input_ids"].to(model.device)
        full = torch.cat([context_ids, q_ids], dim=1)
        attn_mask = torch.ones_like(full)
        recorder.reset()
        torch.manual_seed(q.get("seed", qi))
        try:
            recorder.active = True
            with recording_attention(recorder, chunk):
                out = model.generate(input_ids=full, attention_mask=attn_mask, do_sample=True,
                                     temperature=temperature, max_new_tokens=max_new_tokens,
                                     pad_token_id=eos, use_cache=True, return_dict_in_generate=True)
        finally:
            recorder.active = False   # never leave the recorder armed on failure
        gen_ids = out.sequences[0, full.shape[1]:].tolist()
        for l in layers:
            s = _aggregate(recorder.running[l], n_groups, "sum").to("cpu")   # [n_kv, ctx]
            m = _aggregate(recorder.running[l], n_groups, "max").to("cpu")
            for h in heads:
                osum[(l, h)][qi] = s[h]
                omax[(l, h)][qi] = m[h]
        generated.append({"question_index": qi, "seed": q.get("seed", qi),
                          "token_ids": gen_ids, "answer_text": tok.decode(gen_ids),
                          "num_generated_tokens": len(gen_ids),          # distinct from...
                          "recorded_decode_queries": recorder.recorded_decode_queries})  # ...q_len==1 forwards
    return keys_by_lh, osum, omax, generated, ctx_len
