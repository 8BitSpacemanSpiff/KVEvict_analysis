"""Decode-oracle parity: two INDEPENDENT runs (reviewer #2).

Reference: unpatched native eager `model.generate(..., output_attentions=True)`;
oracle built from DECODE-step attentions only (excluding the initial multi-token
prefill entry). Candidate: the recording patch, same prompt + RNG,
`output_attentions=False`. Verifies: identical generated tokens; recorder
decode-query count == max(num_generated - 1, 0); oracle tensors and top-k rankings
match. Covers a full-length generation AND an early-EOS generation.

Also confirms the query-chunked prefill does not alter generation vs native eager.
Needs GPU + gated model; skipped otherwise.
"""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"
LAYERS = [15]


def _reference(model, full, vnorm, ctx_len, layers, seed, max_new, eos):
    torch.manual_seed(seed)
    out = model.generate(input_ids=full, attention_mask=torch.ones_like(full),
                         do_sample=True, temperature=0.7, max_new_tokens=max_new,
                         pad_token_id=eos, eos_token_id=eos, use_cache=True,
                         return_dict_in_generate=True, output_attentions=True)
    gen = out.sequences[0, full.shape[1]:]
    ref = {l: torch.zeros_like(vnorm[l]) for l in layers}
    # out.attentions[0] is the prefill (multi-token) step -> excluded; [1:] are decode
    for step in out.attentions[1:]:
        for l in layers:
            a = step[l][0, :, -1, :ctx_len].float()
            ref[l] = torch.maximum(ref[l], a * vnorm[l])
    return gen.tolist(), ref


def _candidate(model, full, vnorm, ctx_len, layers, seed, max_new, eos, n_heads):
    from poscluster.oracle.decode_recorder import DecodeRecorder, recording_attention
    rec = DecodeRecorder(ctx_len, layers, vnorm, n_heads, model.device)
    torch.manual_seed(seed)
    try:
        rec.active = True
        with recording_attention(rec):
            out = model.generate(input_ids=full, attention_mask=torch.ones_like(full),
                                 do_sample=True, temperature=0.7, max_new_tokens=max_new,
                                 pad_token_id=eos, eos_token_id=eos, use_cache=True,
                                 return_dict_in_generate=True)
    finally:
        rec.active = False
    gen = out.sequences[0, full.shape[1]:]
    return gen.tolist(), rec


def _check(model, tok, full, vnorm, ctx_len, seed, max_new, eos):
    n_heads = model.config.num_attention_heads
    ref_tokens, ref = _reference(model, full, vnorm, ctx_len, LAYERS, seed, max_new, eos)
    cand_tokens, rec = _candidate(model, full, vnorm, ctx_len, LAYERS, seed, max_new, eos, n_heads)
    assert ref_tokens == cand_tokens                                   # native == patched generation
    assert rec.recorded_decode_queries == max(len(cand_tokens) - 1, 0)  # q_len==1 forwards
    for l in LAYERS:
        torch.testing.assert_close(rec.running[l], ref[l], rtol=1e-4, atol=1e-4)
        k = max(1, ctx_len // 5)
        assert torch.equal(rec.running[l].sum(0).topk(k).indices.sort().values,
                           ref[l].sum(0).topk(k).indices.sort().values)  # top-k ranking agrees
    return cand_tokens


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_parity_full_and_early_eos():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from poscluster.oracle.decode_oracle import prefill_context

    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    ctx = tok("Paris is the capital of France. The Eiffel Tower is in Paris. " * 6,
              return_tensors="pt")["input_ids"].cuda()
    vnorm = prefill_context(model, ctx, LAYERS, [0, 4])[1]
    ctx_len = ctx.shape[1]
    q = tok(" What is the capital of France? Answer:", return_tensors="pt",
            add_special_tokens=False)["input_ids"].cuda()
    full = torch.cat([ctx, q], dim=1)

    # (a) full-length generation: reaches max_new_tokens (EOS unlikely within 12)
    full_tokens = _check(model, tok, full, vnorm, ctx_len, seed=7, max_new=12, eos=tok.eos_token_id)
    assert len(full_tokens) == 12                     # actually reached max_new_tokens

    # (b) early-EOS: stop at the first period token -> generation ends BEFORE max_new
    period = tok(".", add_special_tokens=False)["input_ids"][-1]
    early_tokens = _check(model, tok, full, vnorm, ctx_len, seed=7, max_new=40, eos=period)
    assert len(early_tokens) < 40                     # stopped early
    assert early_tokens[-1] == period                 # ended on the selected EOS token
