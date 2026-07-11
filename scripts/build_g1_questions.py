"""Build DRAFT G1 questions with token spans derived from the ORIGINAL tokenizer
offset mapping (reviewer #1) — never decode-then-re-tokenize.

For each held-out document:
  - `enc = tok(text, truncation, max_length=target, return_offsets_mapping=True)`
    gives the EXACT captured `ids` and char offsets into the original text;
  - sentences are found in the original text within the captured char range and
    mapped to TOKEN spans via those offsets (guaranteed to index the captured ids);
  - per TOKEN quartile we require TWO DISTINCT evidence sentences; if a quartile
    lacks two, that document is flagged `needs_manual_evidence` (we never
    duplicate a sentence or borrow from another quartile).

Every question is a DRAFT (`human_review_status="pending"`) whose text omits the
answer (the evidence sentence is masked at the answer). Each record stores the
evidence token span, the answer, and `evidence_token_ids_sha256` so the capture-
time validator can recompute and match it against the actual context ids.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
from transformers import AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
HOLDOUT = "data_manifests/g1_holdout_v1.json"
OUT = "data_manifests/g1_questions_v1.json"


def _seed(doc_id, qi):
    return int(hashlib.sha256(f"{doc_id}|q{qi}".encode()).hexdigest()[:8], 16)


def _evidence_hash(ids, ts, te):
    return hashlib.sha256(np.array(ids[ts:te + 1], dtype=np.int64).tobytes()).hexdigest()


def _draft_answer(sentence):
    for m in re.finditer(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}|\d[\d,\.]*)\b", sentence):
        if m.start() > 0:
            return m.group(0)
    words = re.findall(r"[A-Za-z]+", sentence)
    return words[-1] if words else ""


def _quartile_evidence(text, ids, offsets):
    """Return {quartile: [(ts, te, sentence_text), ...]} using original offsets."""
    T = len(ids)
    covered_end = max((b for (a, b) in offsets if b is not None), default=len(text))
    region = text[:covered_end]
    quart = {q: [] for q in range(4)}
    start = 0
    for m in re.finditer(r"[.!?](?:\s+|$)", region):
        cend = m.end()
        s = region[start:cend].strip()
        cstart = start
        start = cend
        if not (8 <= len(s.split()) <= 40):
            continue
        # token span from ORIGINAL offsets
        ts = next((i for i, (a, b) in enumerate(offsets) if b is not None and b > cstart), None)
        te = next((i for i, (a, b) in enumerate(offsets) if a is not None and a >= cend), T) - 1
        if ts is None or te < ts or te >= T:
            continue
        quart[min(ts * 4 // max(1, T), 3)].append((ts, te, s))
    return quart


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    manifest = json.load(open(HOLDOUT))
    tokenizer_rev = manifest.get("tokenizer_revision")
    out = {"manifest_version": "3.1", "protocol_version": "1.3", "tokenizer": MODEL_ID,
           "tokenizer_revision": tokenizer_rev, "model_id": MODEL_ID,
           "k_max_decode_tokens": 64, "temperature": 0.7, "questions_per_doc": 8, "per_quartile": 2,
           "grounding": "token-quartile evidence via ORIGINAL offset mapping; spans hashed",
           "human_review": "REQUIRED — capture validator refuses unapproved/malformed manifests",
           "status": "DRAFT — all questions pending human review", "documents": {}}
    flagged = []
    for doc in manifest["documents"]:
        text = open(doc["text_path"], encoding="utf-8").read()
        enc = tok(text, truncation=True, max_length=doc["target_tokens"], return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        quart = _quartile_evidence(text, ids, offsets)
        needs_manual = any(len({(a, b) for (a, b, _) in quart[q]}) < 2 for q in range(4))
        if needs_manual:
            flagged.append(doc["document_id"])
        qs, qi = [], 0
        for quartile in range(4):
            cand = quart[quartile]
            # two DISTINCT spans; if unavailable, emit placeholders needing manual evidence
            seen, picks = set(), []
            for (ts, te, s) in cand:
                if (ts, te) not in seen:
                    seen.add((ts, te)); picks.append((ts, te, s))
                if len(picks) == 2:
                    break
            for k in range(2):
                form = "factual" if k == 0 else "paraphrase"
                if k < len(picks):
                    ts, te, s = picks[k]
                    ans = _draft_answer(s)
                    masked = s.replace(ans, "_____", 1) if ans else s
                    q = (f"Based on the passage, what fills the blank? \"{masked}\"" if form == "factual"
                         else f"In your own words, restate the passage's claim: \"{masked}\"")
                    rec = {"question_index": qi, "quartile": quartile, "form": form,
                           "question": q, "answer": ans, "evidence_text": s,
                           "evidence_token_start": int(ts), "evidence_token_end": int(te),
                           "evidence_token_ids_sha256": _evidence_hash(ids, ts, te),
                           "context_token_count": len(ids),
                           "human_review_status": "pending", "seed": _seed(doc["document_id"], qi)}
                else:
                    rec = {"question_index": qi, "quartile": quartile, "form": form,
                           "question": "", "answer": "", "evidence_text": "",
                           "evidence_token_start": None, "evidence_token_end": None,
                           "evidence_token_ids_sha256": None, "context_token_count": len(ids),
                           "human_review_status": "needs_manual_evidence",
                           "seed": _seed(doc["document_id"], qi)}
                qs.append(rec)
                qi += 1
        out["documents"][doc["document_id"]] = qs
    json.dump(out, open(OUT, "w"), indent=2)
    n = sum(len(v) for v in out["documents"].values())
    print(f"wrote {OUT}: {len(out['documents'])} docs x 8 = {n} DRAFT questions (all pending human review)")
    if flagged:
        print(f"  NEEDS MANUAL EVIDENCE (quartile with <2 distinct sentences): {flagged}")


if __name__ == "__main__":
    main()
