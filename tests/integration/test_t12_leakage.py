"""E0-T12 leakage separation (handoff §11, §17.2): future information must not
change the deployed grouping/selection.

The LU-KV oracle uses ACTUAL future attention. The deployed structural decision
(clustering of post-RoPE keys) must be causally independent of the future: key_j
depends only on tokens ≤ j, so changing tokens AFTER a prefix leaves the prefix
keys — and therefore their clustering — bit-identical, while the oracle importance
of prefix tokens changes (future queries changed). This demonstrates that the
oracle's future ground-truth is separated from the deployed path.

Needs GPU + gated model; skipped otherwise.
"""
import os

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"
LAYER = 15
PREFIX = 200          # positions [0, PREFIX) are the causal prefix
N = 256               # positions [PREFIX, N) are "future" and get corrupted


def _capture(model, ids, layer):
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
def test_t12_future_corruption_leaves_grouping_but_changes_oracle():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from poscluster.oracle.lukv_oracle import lukv_oracle_importance
    from poscluster.groupings.learned_clusters import learned_clusters
    from poscluster.metrics.clustering_metrics import ari

    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()

    ids = tok("Rotary embeddings entangle position into key geometry. " * 60,
              return_tensors="pt")["input_ids"][:, :N].cuda()
    seq = ids.shape[1]
    prefix = seq - 40                       # corrupt the last 40 "future" tokens
    ids_b = ids.clone()
    torch.manual_seed(0)
    ids_b[0, prefix:] = torch.randint(1000, 20000, (seq - prefix,), device=ids.device)

    a = _capture(model, ids, LAYER)
    b = _capture(model, ids_b, LAYER)

    # (1) causal: prefix post-RoPE keys are bit-identical -> clustering identical
    ka = a["keys"][0, 0, :prefix].float().cpu().numpy()
    kb = b["keys"][0, 0, :prefix].float().cpu().numpy()
    assert torch.equal(a["keys"][:, :, :prefix], b["keys"][:, :, :prefix])
    la = learned_clusters(ka, 16, 101)[0]
    lb = learned_clusters(kb, 16, 101)[0]
    assert ari(la, lb) == 1.0  # grouping unchanged by future corruption

    # (2) the oracle importance of prefix tokens DOES change (uses future attention)
    oa = lukv_oracle_importance(a["module"], a["hs"], a["keys"], a["values"], a["pe"],
                                aggregation="sum", query_chunk=100000)[0, 0, :prefix]
    ob = lukv_oracle_importance(b["module"], b["hs"], b["keys"], b["values"], b["pe"],
                                aggregation="sum", query_chunk=100000)[0, 0, :prefix]
    assert not torch.allclose(oa, ob)  # future ground-truth affects the oracle
