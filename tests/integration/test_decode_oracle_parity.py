"""Decode-oracle parity: two INDEPENDENT runs over a LongBench-style prompt.

Reference: unpatched native `generate(output_attentions=True)`; oracle from DECODE
steps only (`attentions[1:]`), sliced to the CONTEXT SPAN. Candidate: the recording
patch (context-span recorder), same prompt + RNG. Verifies identical tokens,
`recorded_decode_queries == max(num_generated-1, 0)`, matching oracle + top-k
ranking over the context span; full-length and early-EOS cases. GPU + gated model.
"""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_REV = "0e9e39f249a16976918f6564b8830bc894c89659"
LAYERS = [15]


def _reference(model, full, vnorm, cs, ce, layers, seed, max_new, eos):
    torch.manual_seed(seed)
    out = model.generate(input_ids=full, attention_mask=torch.ones_like(full),
                         do_sample=True, temperature=0.7, max_new_tokens=max_new,
                         pad_token_id=eos, eos_token_id=eos, use_cache=True,
                         return_dict_in_generate=True, output_attentions=True)
    gen = out.sequences[0, full.shape[1]:]
    ref = {l: torch.zeros_like(vnorm[l]) for l in layers}
    for step in out.attentions[1:]:                      # decode steps only (exclude prefill[0])
        for l in layers:
            a = step[l][0, :, -1, cs:ce + 1].float()
            ref[l] = torch.maximum(ref[l], a * vnorm[l])
    return gen.tolist(), ref


def _candidate(model, full, vnorm, cs, n_ctx, layers, seed, max_new, eos, n_heads):
    from poscluster.oracle.decode_recorder import DecodeRecorder, recording_attention
    rec = DecodeRecorder(cs, n_ctx, layers, vnorm, n_heads, model.device)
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
    return out.sequences[0, full.shape[1]:].tolist(), rec


def _check(model, full, vnorm, cs, ce, seed, max_new, eos):
    n_heads = model.config.num_attention_heads
    n_ctx = ce - cs + 1
    ref_tokens, ref = _reference(model, full, vnorm, cs, ce, LAYERS, seed, max_new, eos)
    cand_tokens, rec = _candidate(model, full, vnorm, cs, n_ctx, LAYERS, seed, max_new, eos, n_heads)
    assert ref_tokens == cand_tokens
    assert rec.recorded_decode_queries == max(len(cand_tokens) - 1, 0)
    for l in LAYERS:
        torch.testing.assert_close(rec.running[l], ref[l], rtol=1e-4, atol=1e-4)
        k = max(1, n_ctx // 5)
        assert torch.equal(rec.running[l].sum(0).topk(k).indices.sort().values,
                           ref[l].sum(0).topk(k).indices.sort().values)
    return cand_tokens


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_parity_full_and_early_eos():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from poscluster.longbench.prompts import prompt_token_spans
    from poscluster.oracle.decode_oracle import prefill_prompt

    tok = AutoTokenizer.from_pretrained(MID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(
        MID, revision=MODEL_REV, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    context = "Paris is the capital of France. The Eiffel Tower is in Paris. " * 6
    sp = prompt_token_spans(tok, "hotpotqa", context, "What is the capital of France?")
    full = torch.tensor([sp["input_ids"]], device="cuda")
    cs, ce = sp["context_token_start"], sp["context_token_end"]
    vnorm = prefill_prompt(model, full, cs, ce, LAYERS, [0, 4])[1]

    full_tokens = _check(model, full, vnorm, cs, ce, seed=7, max_new=12, eos=tok.eos_token_id)
    assert len(full_tokens) == 12
    period = tok(".", add_special_tokens=False)["input_ids"][-1]
    early_tokens = _check(model, full, vnorm, cs, ce, seed=7, max_new=40, eos=period)
    assert len(early_tokens) < 40
    assert early_tokens[-1] == period
