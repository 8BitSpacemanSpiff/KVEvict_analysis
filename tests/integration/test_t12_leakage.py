"""E0-T12 leakage separation on a LongBench-style example (reviewer #8).

Context fixed, only the question varies. The context-span keys (grouping) must be
identical (ARI=1), while the decode-derived oracle importance changes — future
question/answer affects only oracle labels, never grouping. GPU + gated model.
"""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_REV = "0e9e39f249a16976918f6564b8830bc894c89659"


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_t12_question_change_fixed_context():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from poscluster.longbench.prompts import prompt_token_spans
    from poscluster.oracle.decode_oracle import decode_oracle_example
    from poscluster.groupings.learned_clusters import learned_clusters
    from poscluster.metrics.clustering_metrics import ari

    tok = AutoTokenizer.from_pretrained(MID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(
        MID, revision=MODEL_REV, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    context = ("Passage 1: Paris is the capital of France and home to the Eiffel Tower. "
               "Passage 2: Berlin is the capital of Germany. " * 10)
    layers, heads = [15], [0, 4]

    def run(question):
        sp = prompt_token_spans(tok, "hotpotqa", context, question)
        ids = torch.tensor([sp["input_ids"]], device="cuda")
        return decode_oracle_example(model, tok, ids, sp["context_token_start"],
                                     sp["context_token_end"], layers, heads,
                                     max_new_tokens=12, seed=1)

    kA, sA, mA, _, _ = run("What is the capital of France?")
    kB, sB, mB, _, _ = run("What is the capital of Germany?")

    assert torch.equal(kA[(15, 0)], kB[(15, 0)])                       # context keys identical
    la = learned_clusters(kA[(15, 0)].float().numpy(), 16, 101)[0]
    lb = learned_clusters(kB[(15, 0)].float().numpy(), 16, 101)[0]
    assert ari(la, lb) == 1.0                                         # grouping identical
    assert not torch.allclose(sA[(15, 0)], sB[(15, 0)])              # oracle changes with question
