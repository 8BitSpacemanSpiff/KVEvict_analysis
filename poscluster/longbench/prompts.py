"""Official LongBench prompt templates + context/question token-span boundaries.

Builds the prompt with the official `dataset2prompt.json` template (unchanged) and
computes the TOKEN spans of the context and question within the full prompt, so
G1 grouping candidates can be restricted to the frozen context-token span
(excluding instruction / question / answer-cue / generated tokens).
"""
from __future__ import annotations

import hashlib
import json
import os

_DIR = os.path.dirname(__file__)
DATASET2PROMPT = json.load(open(os.path.join(_DIR, "dataset2prompt.json")))
DATASET2MAXLEN = json.load(open(os.path.join(_DIR, "dataset2maxlen.json")))
PROMPT_TEMPLATE_SOURCE = "THUDM/LongBench main config/dataset2prompt.json"
PROMPT_TEMPLATE_SHA256 = hashlib.sha256(
    open(os.path.join(_DIR, "dataset2prompt.json"), "rb").read()).hexdigest()


def build_prompt(dataset: str, context: str, question: str) -> str:
    # str.format substitutes the values verbatim; braces inside context/question
    # are not re-interpreted (only the template's {context}/{input} are).
    return DATASET2PROMPT[dataset].format(context=context, input=question)


def _char_to_token_span(offsets, c_start, c_end):
    ts = next((i for i, (a, b) in enumerate(offsets) if b is not None and b > c_start), None)
    te = next((i for i, (a, b) in enumerate(offsets) if a is not None and a >= c_end), len(offsets)) - 1
    return ts, te


def prompt_token_spans(tok, dataset: str, context: str, question: str):
    """Return dict with the full prompt, token ids, and (start,end] token spans of
    context and question (end inclusive)."""
    prompt = build_prompt(dataset, context, question)
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]

    ctx_cs = prompt.index(context)
    ctx_ce = ctx_cs + len(context)
    q_cs = prompt.index(question, ctx_ce)
    q_ce = q_cs + len(question)

    ctx_ts, ctx_te = _char_to_token_span(offs, ctx_cs, ctx_ce)
    q_ts, q_te = _char_to_token_span(offs, q_cs, q_ce)
    assert ctx_ts is not None and 0 <= ctx_ts <= ctx_te < len(ids), "bad context span"
    assert q_ts is not None and ctx_te < q_ts <= q_te < len(ids), "question must follow context"
    return {"prompt": prompt, "input_ids": ids,
            "context_token_start": int(ctx_ts), "context_token_end": int(ctx_te),
            "question_token_start": int(q_ts), "question_token_end": int(q_te),
            "prompt_token_count": len(ids),
            "prompt_template_sha256": PROMPT_TEMPLATE_SHA256}
