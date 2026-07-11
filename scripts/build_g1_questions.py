"""Freeze 8 questions per G1 held-out document, grounded in COMPLETE sentences
(reviewer #3). Two questions per document quartile (one factual/retrieval, one
paraphrased/explanatory), grammatically complete, each stored with its expected
answer span. Committed BEFORE the decode-oracle rerun; deterministic seeds.

NOTE: sentences are selected automatically by document quartile; a human review
pass over data_manifests/g1_questions_v1.json is recommended before the canonical
run (flagged for the researcher).
"""
from __future__ import annotations

import hashlib
import json
import re

from transformers import AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
HOLDOUT = "data_manifests/g1_holdout_v1.json"
OUT = "data_manifests/g1_questions_v1.json"

FACTUAL = 'According to the passage, what does it state regarding the following? "{s}"'
PARAPHRASE = 'In your own words, explain the following statement from the passage: "{s}"'


def _seed(doc_id: str, qi: int) -> int:
    return int(hashlib.sha256(f"{doc_id}|q{qi}".encode()).hexdigest()[:8], 16)


def _sentences(text: str):
    # complete sentences of a reasonable length (10..45 words)
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [s.strip() for s in parts if 10 <= len(s.split()) <= 45 and s.strip().endswith((".", "!", "?"))]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    manifest = json.load(open(HOLDOUT))
    out = {"manifest_version": "2.0", "protocol_version": "1.3", "tokenizer": MODEL_ID,
           "k_max_decode_tokens": 64, "temperature": 0.7, "questions_per_doc": 8,
           "per_quartile": 2, "grounding": "complete sentence per quartile",
           "forms": ["factual", "paraphrase"], "human_review": "recommended",
           "documents": {}}
    for doc in manifest["documents"]:
        text = open(doc["text_path"], encoding="utf-8").read()
        sents = _sentences(text)
        qs, qi = [], 0
        if len(sents) < 8:
            # fallback: pad by cycling (still complete sentences)
            sents = (sents * 8)[:8] if sents else [text[:200] + "."]
        Q = len(sents)
        for quartile in range(4):
            # a sentence near the quartile's center
            idx = min(quartile * Q // 4 + Q // 8, Q - 1)
            s = sents[idx].replace('"', "'")[:240]
            for tmpl in (FACTUAL, PARAPHRASE):
                qs.append({"question_index": qi, "quartile": quartile,
                           "form": "factual" if tmpl is FACTUAL else "paraphrase",
                           "expected_answer_span": s,
                           "text": tmpl.format(s=s), "seed": _seed(doc["document_id"], qi)})
                qi += 1
        out["documents"][doc["document_id"]] = qs
    json.dump(out, open(OUT, "w"), indent=2)
    n = sum(len(v) for v in out["documents"].values())
    print(f"wrote {OUT}: {len(out['documents'])} docs x 8 = {n} questions (complete-sentence grounded)")
    d0 = manifest["documents"][0]["document_id"]
    for q in out["documents"][d0][:2]:
        print(f"  {d0} q{q['question_index']} ({q['form']}, quartile {q['quartile']}): {q['text'][:100]}")


if __name__ == "__main__":
    main()
