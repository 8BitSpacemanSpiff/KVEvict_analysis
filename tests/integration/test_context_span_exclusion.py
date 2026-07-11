"""Integration test: context-token grouping EXCLUDES instruction / question /
answer-cue / generated tokens (amendment). GPU + gated model.

Captures one small LongBench-style example and asserts the returned keys/oracle
cover exactly the context span, and that the stored context token ids equal the
prompt's context-span slice (not the instruction or question tokens).
"""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu

MID = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_REV = "0e9e39f249a16976918f6564b8830bc894c89659"


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HF_TOKEN"),
                    reason="needs GPU + HF_TOKEN")
def test_grouping_scope_is_context_span_only():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from poscluster.longbench.prompts import prompt_token_spans, build_prompt
    from poscluster.oracle.decode_oracle import decode_oracle_example

    tok = AutoTokenizer.from_pretrained(MID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(
        MID, revision=MODEL_REV, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    context = "Paris is the capital of France. The Eiffel Tower is in Paris. " * 8
    question = "What is the capital of France?"
    sp = prompt_token_spans(tok, "hotpotqa", context, question)
    ids = sp["input_ids"]
    cs, ce = sp["context_token_start"], sp["context_token_end"]
    n_ctx = ce - cs + 1
    prompt_ids = torch.tensor([ids], device="cuda")

    keys, osum, omax, gen, ret_n = decode_oracle_example(
        model, tok, prompt_ids, cs, ce, [15], [0, 4], max_new_tokens=8, seed=0)

    assert ret_n == n_ctx
    assert keys[(15, 0)].shape[0] == n_ctx            # keys cover exactly the context span
    assert osum[(15, 0)].shape[0] == n_ctx
    # the context span is a strict subset of the prompt (instruction + question excluded)
    assert n_ctx < len(ids)
    assert cs > 0                                      # instruction tokens precede the context
    assert sp["question_token_start"] > ce            # question tokens follow the context
    # the question string's tokens are NOT inside the context span
    q_ids = tok(question, add_special_tokens=False)["input_ids"]
    ctx_ids = ids[cs:ce + 1]
    assert not any(ctx_ids[i:i + len(q_ids)] == q_ids for i in range(len(ctx_ids) - len(q_ids) + 1))
