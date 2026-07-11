"""Question-manifest validator (reviewer #2). Runs BEFORE the model is loaded so a
malformed/unapproved manifest fails fast, before any GPU time.

For every document in the requested split it asserts: exactly 8 questions with
unique indices 0-7; exactly 2 per quartile; distinct in-quartile evidence spans;
`evidence_token_ids_sha256` recomputed from the ACTUAL context ids matches; a
non-empty answer that is absent from the question; all questions approved; and
manifest version + tokenizer/model identity match the capture configuration.
"""
from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np


def _evhash(ids, ts, te):
    return hashlib.sha256(np.array(ids[ts:te + 1], dtype=np.int64).tobytes()).hexdigest()


def validate_questions_manifest(questions_manifest, holdout_manifest, tok, model_id, split="validation"):
    assert str(questions_manifest.get("manifest_version", "")).startswith("3"), "unexpected questions manifest version"
    assert model_id in (questions_manifest.get("model_id"), questions_manifest.get("tokenizer")), \
        "questions manifest tokenizer/model does not match capture model"

    docs = [d for d in holdout_manifest["documents"] if d.get("split") == split]
    problems = []
    for doc in docs:
        did = doc["document_id"]
        qs = questions_manifest["documents"].get(did)
        if qs is None:
            problems.append(f"{did}: no questions"); continue
        if len(qs) != 8:
            problems.append(f"{did}: expected 8 questions, got {len(qs)}")
        if sorted(q["question_index"] for q in qs) != list(range(8)):
            problems.append(f"{did}: question indices are not a unique 0..7")
        qc = Counter(q["quartile"] for q in qs)
        if any(qc[qq] != 2 for qq in range(4)):
            problems.append(f"{did}: not exactly 2 questions per quartile ({dict(qc)})")

        text = open(doc["text_path"], encoding="utf-8").read()
        ids = tok(text, truncation=True, max_length=doc["target_tokens"])["input_ids"]
        spans = set()
        for q in qs:
            tag = f"{did} q{q.get('question_index')}"
            if q.get("human_review_status") != "approved":
                problems.append(f"{tag}: not approved ({q.get('human_review_status')})"); continue
            ts, te = q.get("evidence_token_start"), q.get("evidence_token_end")
            if ts is None or not (0 <= ts <= te < len(ids)):
                problems.append(f"{tag}: evidence span out of context"); continue
            if min(ts * 4 // len(ids), 3) != q["quartile"]:
                problems.append(f"{tag}: evidence span not in labelled quartile")
            if (ts, te) in spans:
                problems.append(f"{tag}: duplicate evidence span")
            spans.add((ts, te))
            if q.get("evidence_token_ids_sha256") != _evhash(ids, ts, te):
                problems.append(f"{tag}: evidence token-id hash mismatch vs actual context")
            ans = (q.get("answer") or "").strip().lower()
            if not ans:
                problems.append(f"{tag}: empty answer")
            elif ans in q.get("question", "").lower():
                problems.append(f"{tag}: answer appears in the question")
    if problems:
        raise SystemExit("Question manifest INVALID (canonical capture refused):\n  - " + "\n  - ".join(problems))
    return True
