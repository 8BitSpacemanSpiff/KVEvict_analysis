"""Integration test for the true LU-KV Eq. 4 oracle on the real model.

The core (max-future-attention, projected-value-norm) is unit-tested against
brute force in tests/unit/test_lukv_oracle_core.py. Here we check the module-level
integration: recomputed queries (q_proj + RoPE) drive the pipeline, output is
finite, correct shape, chunk-invariant, and sum/max aggregations differ. Needs
GPU + gated model; skipped otherwise.
"""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"


def _capture(model, tok, layer, n=256):
    ids = tok("Rotary embeddings entangle position into key geometry. " * 25,
              return_tensors="pt")["input_ids"][:, :n].cuda()
    grab = {}

    def hook(mod, a, kw, out):
        c = kw["past_key_value"]
        grab.update(module=mod, hs=kw["hidden_states"], keys=c.key_cache[layer],
                    values=c.value_cache[layer], pe=kw["position_embeddings"])

    h = model.model.layers[layer].self_attn.register_forward_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            model(input_ids=ids, use_cache=True)
    finally:
        h.remove()
    return grab


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_lukv_oracle_integration():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from poscluster.oracle.lukv_oracle import lukv_oracle_importance

    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    g = _capture(model, tok, 15)
    args = (g["module"], g["hs"], g["keys"], g["values"], g["pe"])

    I_sum = lukv_oracle_importance(*args, aggregation="sum", query_chunk=100000)
    I_chunk = lukv_oracle_importance(*args, aggregation="sum", query_chunk=48)
    I_max = lukv_oracle_importance(*args, aggregation="max", query_chunk=48)

    n_kv = model.config.num_key_value_heads
    assert I_sum.shape == (1, n_kv, g["keys"].shape[2])
    assert torch.isfinite(I_sum).all()
    assert torch.equal(I_sum, I_chunk)                 # chunk-invariant (fp32 core)
    assert not torch.allclose(I_sum, I_max)            # sum != max
    assert (I_sum >= 0).all()
    assert I_sum[0, 0, -1].item() == 0.0               # last token: no future query
