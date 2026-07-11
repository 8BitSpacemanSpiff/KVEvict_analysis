"""Validate query-chunked eager is bit-identical to full eager (needs GPU + gated
model; skipped otherwise). Guards the frozen G0 eager-at-16k capture path."""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN for gated model")
def test_chunked_eager_bit_identical_to_full_eager():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from poscluster.capture.hooks import capture_keys
    from poscluster.capture.eager_chunked import chunked_eager

    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    ids = tok("Rotary embeddings entangle position into keys. " * 60,
              return_tensors="pt")["input_ids"][:, :512].cuda()
    pos = torch.arange(ids.shape[1]).unsqueeze(0).cuda()
    layers = [2, 8, 15, 22, 29]

    with torch.no_grad(), capture_keys(model, layers) as cf:
        lf = model(input_ids=ids, position_ids=pos, use_cache=False).logits.clone()
    full = {l: {s: cf[l][s].clone() for s in ("pre", "post")} for l in layers}
    with torch.no_grad(), chunked_eager(2048), capture_keys(model, layers) as cc:
        lc = model(input_ids=ids, position_ids=pos, use_cache=False).logits.clone()

    for l in layers:
        for s in ("pre", "post"):
            assert torch.equal(full[l][s], cc[l][s]), f"key mismatch at layer {l} {s}"
    assert torch.equal(lf, lc), "logit mismatch"
