"""Attention parity (reviewer #6): the prefill diagnostic recomputes attention in
FP32 (q_proj+RoPE then q·kᵀ/√d softmax). Verify it matches the eager model's
native attention on a short sequence, and report max error / cosine / ranking
agreement. (The DECODE oracle instead uses the model's native output_attentions,
so it needs no recomputation.)

Needs GPU + gated model; skipped otherwise.
"""
import math
import os

import pytest
import torch
from torch.nn import functional as F

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 15


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_recomputed_attention_matches_eager_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    ids = tok("Rotary embeddings encode position into keys. " * 20,
              return_tensors="pt")["input_ids"][:, :160].cuda()

    grab = {}

    def hook(mod, a, kw, out):
        c = kw["past_key_value"]
        grab.update(module=mod, hs=kw["hidden_states"], keys=c.key_cache[LAYER],
                    pe=kw["position_embeddings"])

    h = model.model.layers[LAYER].self_attn.register_forward_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=True, output_attentions=True)
    finally:
        h.remove()

    attn_model = out.attentions[LAYER][0].float()          # [n_heads, seq, seq]
    mod, hs, keys, pe = grab["module"], grab["hs"], grab["keys"], grab["pe"]
    n_heads = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    b, _, seq, d = keys.shape
    q = mod.q_proj(hs).view(b, seq, n_heads, d).transpose(1, 2)
    cos, sin = pe
    q, _ = apply_rotary_pos_emb(q, q, cos, sin)
    k = repeat_kv(keys, n_heads // n_kv).float()
    scores = torch.matmul(q.float(), k.transpose(2, 3)) / math.sqrt(d)
    j = torch.arange(seq, device=ids.device)
    scores = scores.masked_fill((j[None] > j[:, None]).view(1, 1, seq, seq), float("-inf"))
    attn_mine = F.softmax(scores, dim=-1)[0]

    diff = (attn_mine - attn_model).abs()
    cos_sim = F.cosine_similarity(attn_mine.flatten(), attn_model.flatten(), dim=0).item()
    # per-key max-future-attention ranking agreement (the quantity the oracle uses)
    mf_mine = attn_mine.masked_fill(torch.eye(seq, device=ids.device).bool()[None], 0).max(dim=1).values
    mf_model = attn_model.masked_fill(torch.eye(seq, device=ids.device).bool()[None], 0).max(dim=1).values
    rank_agree = (mf_mine.argsort(dim=-1) == mf_model.argsort(dim=-1)).float().mean().item()
    print(f"attention parity: max_abs={diff.max():.2e} mean_abs={diff.mean():.2e} "
          f"cos={cos_sim:.6f} maxfut_rank_agree={rank_agree:.3f}")

    assert cos_sim > 0.999          # fp32-vs-bf16 attention agree in direction
    assert diff.max() < 5e-2        # bf16-scale per-entry difference
