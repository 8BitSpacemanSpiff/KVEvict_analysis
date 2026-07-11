"""Freeze 8 questions per G1 held-out document (2 per quartile), committed BEFORE
the decode-oracle rerun. Each question is grounded in a short snippet drawn from
its document quartile so decode attention probes diverse segments; seeds are
deterministic per (document, question). The context keys for grouping are captured
before any question is appended (T12), so questions affect only oracle labels.
"""
from __future__ import annotations

import hashlib
import json

from transformers import AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
HOLDOUT = "data_manifests/g1_holdout_v1.json"
OUT = "data_manifests/g1_questions_v1.json"

TEMPLATES = [
    'According to the passage, what does it say about: "{snippet}"?',
    'Explain the part of the text concerning: "{snippet}".',
]
SNIPPET_TOKENS = 12


def _seed(doc_id: str, qi: int) -> int:
    return int(hashlib.sha256(f"{doc_id}|q{qi}".encode()).hexdigest()[:8], 16)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    manifest = json.load(open(HOLDOUT))
    out = {"manifest_version": "1.0", "protocol_version": "1.3", "tokenizer": MODEL_ID,
           "k_max_decode_tokens": 64, "temperature": 0.7, "questions_per_doc": 8,
           "per_quartile": 2, "snippet_tokens": SNIPPET_TOKENS,
           "note": "2 questions per document quartile, grounded in a quartile snippet; "
                   "decode oracle only (keys/grouping captured before questions).",
           "documents": {}}
    for doc in manifest["documents"]:
        ids = tok(open(doc["text_path"], encoding="utf-8").read(),
                  truncation=True, max_length=doc["target_tokens"])["input_ids"]
        T = len(ids)
        qs = []
        qi = 0
        for quartile in range(4):
            mid = quartile * T // 4 + T // 8            # quartile midpoint
            a = max(0, mid - SNIPPET_TOKENS // 2)
            snippet = tok.decode(ids[a:a + SNIPPET_TOKENS]).replace("\n", " ").strip()
            snippet = snippet.replace('"', "'")[:120]
            for tmpl in TEMPLATES:
                qs.append({"question_index": qi, "quartile": quartile,
                           "snippet": snippet, "text": tmpl.format(snippet=snippet),
                           "seed": _seed(doc["document_id"], qi)})
                qi += 1
        out["documents"][doc["document_id"]] = qs
    json.dump(out, open(OUT, "w"), indent=2)
    n = sum(len(v) for v in out["documents"].values())
    print(f"wrote {OUT}: {len(out['documents'])} docs x 8 questions = {n}")
    d0 = manifest["documents"][0]["document_id"]
    for q in out["documents"][d0][:2]:
        print(f"  {d0} q{q['question_index']} (quartile {q['quartile']}): {q['text'][:90]}")


if __name__ == "__main__":
    main()
