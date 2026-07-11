"""Decode-oracle recorder parity (reviewer #2): the recording attention patch must
record exactly the model's decode-step attention. We run a single
`model.generate(...)` with BOTH the recording patch AND `output_attentions=True`,
then compare the patch's per-query-head running-max to an independent reference
computed from `generate`'s returned attentions (token ids, decode-query count, and
oracle running maxima). Needs GPU + gated model; skipped otherwise.
"""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"
LAYERS = [15]


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_recorder_matches_output_attentions_reference():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from poscluster.oracle.decode_oracle import prefill_context
    from poscluster.oracle.decode_recorder import DecodeRecorder, recording_attention

    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    ctx = tok("Paris is the capital of France. The Eiffel Tower is in Paris. " * 6,
              return_tensors="pt")["input_ids"].cuda()
    heads = [0, 4]
    keys, vnorm, ctx_len, n_groups = prefill_context(model, ctx, LAYERS, heads)

    q = tok(" What is the capital of France? Answer:", return_tensors="pt",
            add_special_tokens=False)["input_ids"].cuda()
    full = torch.cat([ctx, q], dim=1)
    rec = DecodeRecorder(ctx_len, LAYERS, vnorm, model.config.num_attention_heads, model.device)
    rec.active = True
    torch.manual_seed(123)
    with recording_attention(rec):
        out = model.generate(input_ids=full, attention_mask=torch.ones_like(full),
                             do_sample=True, temperature=0.7, max_new_tokens=12,
                             pad_token_id=tok.eos_token_id, use_cache=True,
                             return_dict_in_generate=True, output_attentions=True)

    gen = out.sequences[0, full.shape[1]:]
    n_steps = len(out.attentions)                 # one entry per generated token
    # reference running-max from generate's returned decode attentions
    ref = {l: torch.zeros_like(rec.running[l]) for l in LAYERS}
    for step_attns in out.attentions:             # per generated step
        for l in LAYERS:
            a = step_attns[l][0, :, -1, :ctx_len].float()   # last query row -> context
            ref[l] = torch.maximum(ref[l], a * vnorm[l])

    assert rec.decode_queries == len(gen) == n_steps
    for l in LAYERS:
        torch.testing.assert_close(rec.running[l], ref[l], rtol=1e-4, atol=1e-4)
