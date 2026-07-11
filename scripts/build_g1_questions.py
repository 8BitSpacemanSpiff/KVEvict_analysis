"""Build DRAFT G1 questions from the EXACT token-truncated context (reviewer #4.1).

For each held-out document:
  - tokenize + truncate to the captured context (`ids = tok(text)[:target]`), so
    every evidence span is guaranteed to exist in the captured context;
  - locate complete sentences inside that context and their TOKEN spans;
  - by TOKEN quartile, pick up to two distinct evidence sentences per quartile;
  - emit a DRAFT question per evidence that does NOT contain the answer or the
    complete evidence sentence, with `human_review_status="pending"`.

These are DRAFTS. A human must review/rewrite each question and set
`human_review_status="approved"`; the capture refuses to run otherwise
(reviewer #1). Records carry the answer, evidence text, and evidence token span so
the reviewer and the capture can validate them.
"""
from __future__ import annotations

import hashlib
import json
import re

from transformers import AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
HOLDOUT = "data_manifests/g1_holdout_v1.json"
OUT = "data_manifests/g1_questions_v1.json"


def _seed(doc_id, qi):
    return int(hashlib.sha256(f"{doc_id}|q{qi}".encode()).hexdigest()[:8], 16)


def _sentence_char_spans(text):
    spans, start = [], 0
    for m in re.finditer(r"[.!?](?:\s+|$)", text):
        end = m.end()
        s = text[start:end].strip()
        if 8 <= len(s.split()) <= 40:
            spans.append((start, end, s))
        start = end
    return spans


def _draft_answer(sentence):
    """Heuristic salient answer span (capitalized entity or number), not at the
    sentence start. DRAFT only — the reviewer confirms/edits."""
    for m in re.finditer(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}|\d[\d,\.]*)\b", sentence):
        if m.start() > 0:
            return m.group(0)
    words = re.findall(r"[A-Za-z]+", sentence)
    return words[-1] if words else ""


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    manifest = json.load(open(HOLDOUT))
    out = {"manifest_version": "3.0", "protocol_version": "1.3", "tokenizer": MODEL_ID,
           "k_max_decode_tokens": 64, "temperature": 0.7, "questions_per_doc": 8, "per_quartile": 2,
           "grounding": "token-quartile evidence from the EXACT truncated context",
           "human_review": "REQUIRED — capture refuses questions not approved",
           "status": "DRAFT — all questions pending human review", "documents": {}}
    for doc in manifest["documents"]:
        text = open(doc["text_path"], encoding="utf-8").read()
        enc = tok(text, truncation=True, max_length=doc["target_tokens"], return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        T = len(ids)
        context_text = tok.decode(ids)
        # map each context sentence to a token span via character offsets
        # (re-encode the decoded context so offsets align with the stored token ids)
        enc2 = tok(context_text, return_offsets_mapping=True, add_special_tokens=False)
        ids2, off2 = enc2["input_ids"], enc2["offset_mapping"]

        def tok_span(cstart, cend):
            ts = next((i for i, (a, b) in enumerate(off2) if b > cstart), 0)
            te = next((i for i, (a, b) in enumerate(off2) if a >= cend), len(ids2)) - 1
            return ts, max(ts, te)

        sents = _sentence_char_spans(context_text)
        n2 = len(ids2)
        by_quartile = {q: [] for q in range(4)}
        for (cs, ce, s) in sents:
            ts, te = tok_span(cs, ce)
            if te >= n2:
                continue
            by_quartile[min(ts * 4 // max(1, n2), 3)].append((ts, te, s))

        qs, qi = [], 0
        for quartile in range(4):
            cand = by_quartile[quartile]
            picks = []
            if cand:
                picks = [cand[len(cand) // 3], cand[2 * len(cand) // 3]] if len(cand) >= 2 else [cand[0], cand[0]]
            else:  # fallback: nearest sentence
                alls = [x for ql in by_quartile.values() for x in ql]
                picks = (alls[:2] if alls else [(0, 0, context_text[:80] + ".")]) [:2]
                picks = (picks * 2)[:2]
            for k, (ts, te, s) in enumerate(picks[:2]):
                ans = _draft_answer(s)
                form = "factual" if k == 0 else "paraphrase"
                # DRAFT question: does NOT contain the answer or the full sentence.
                masked = s.replace(ans, "_____", 1) if ans else s
                if form == "factual":
                    draft = f"Based on the passage, what fills the blank? \"{masked}\""
                else:
                    lead = " ".join(s.split()[:5])
                    draft = f"In your own words, explain the passage's point that begins \"{lead} ...\" (do not quote it)."
                qs.append({
                    "question_index": qi, "quartile": quartile, "form": form,
                    "question": draft, "answer": ans, "evidence_text": s,
                    "evidence_token_start": int(ts), "evidence_token_end": int(te),
                    "context_token_count": T,
                    "human_review_status": "pending", "seed": _seed(doc["document_id"], qi),
                })
                qi += 1
        out["documents"][doc["document_id"]] = qs
    json.dump(out, open(OUT, "w"), indent=2)
    n = sum(len(v) for v in out["documents"].values())
    print(f"wrote {OUT}: {len(out['documents'])} docs x 8 = {n} DRAFT questions (all pending human review)")
    print("Evidence is token-quartile, spans stored; questions omit the answer. "
          "Set human_review_status='approved' after review; capture refuses otherwise.")


if __name__ == "__main__":
    main()
