"""E0-T12 leakage separation for the DECODE oracle (handoff §11, §17.2; reviewer #5).

The decode oracle uses actual future-decoding attention driven by an appended
question. The deployed grouping (clustering of context post-RoPE keys) is captured
BEFORE any question and must be independent of the question/continuation: with the
context fixed, changing only the appended question leaves the context keys — and
their clustering — bit-identical, while the decode-oracle importance changes.

Needs GPU + gated model; skipped otherwise.
"""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_t12_question_change_leaves_grouping_but_changes_decode_oracle():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from poscluster.oracle.decode_oracle import decode_oracle_document
    from poscluster.groupings.learned_clusters import learned_clusters
    from poscluster.metrics.clustering_metrics import ari

    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()

    ctx = tok("Paris is the capital of France. The Eiffel Tower is in Paris. "
              "Berlin is the capital of Germany. " * 8, return_tensors="pt")["input_ids"].cuda()
    layers, heads = [15], [0, 4]

    qA = [{"text": " What is the capital of France?", "seed": 1},
          {"text": " Describe Paris.", "seed": 2}]
    qB = [{"text": " What is the capital of Germany?", "seed": 3},
          {"text": " Describe Berlin.", "seed": 4}]

    kA, sA, mA, _, _ = decode_oracle_document(model, tok, ctx, qA, layers, heads, max_new_tokens=16)
    kB, sB, mB, _, _ = decode_oracle_document(model, tok, ctx, qB, layers, heads, max_new_tokens=16)

    # (1) context keys are identical (captured before the question) -> clustering identical
    assert torch.equal(kA[(15, 0)], kB[(15, 0)])
    la = learned_clusters(kA[(15, 0)].float().numpy(), 16, 101)[0]
    lb = learned_clusters(kB[(15, 0)].float().numpy(), 16, 101)[0]
    assert ari(la, lb) == 1.0

    # (2) decode-oracle importance changes with the question (uses future decoding)
    assert not torch.allclose(sA[(15, 0)], sB[(15, 0)])
