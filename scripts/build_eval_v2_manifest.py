"""Build a FRESH eval_v2 held-out manifest (reviewer): disjoint from G0 AND the
current g1 holdout (whose eval docs were already oracle-captured and are hereby
demoted to a secondary holdout). eval_v2 must NOT be captured, questioned, or
inspected until the full methodology (oracle pipeline, questions, statistics,
allocation study) is frozen.

Run this only after the corrected pipeline is reviewed and committed.
"""
from __future__ import annotations

import hashlib
import json
import os

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
EXCLUDE = ["data_manifests/g0_documents_v1.json", "data_manifests/g1_holdout_v1.json"]
DATA_DIR = "data/eval_v2"
MANIFEST = "data_manifests/eval_v2_v1.json"

PER_CELL = 2          # 2 per (domain, stratum) -> 8 docs
STRATA = {"4k": 4096, "16k": 16384}
HEADROOM = 64
SCAN_CAP = 20000

SOURCES = [
    {"domain": "encyclopedic", "path": "wikimedia/wikipedia", "config": "20231101.en",
     "textfield": "text", "id_fields": ["id", "title"]},
    {"domain": "technical", "path": "ccdv/arxiv-summarization", "config": None,
     "textfield": "article", "id_fields": []},
]


def sha256_text(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    excluded = set()
    for p in EXCLUDE:
        for d in json.load(open(p))["documents"]:
            excluded.add(d["text_sha256"])

    documents = []
    for src in SOURCES:
        need = {s: PER_CELL for s in STRATA}
        kw = {"name": src["config"]} if src["config"] else {}
        ds = load_dataset(src["path"], split="train", streaming=True, **kw)
        scanned = 0
        for row in ds:
            if scanned >= SCAN_CAP or all(v == 0 for v in need.values()):
                break
            scanned += 1
            text = row[src["textfield"]]
            if not text or len(text) < 4000 or sha256_text(text) in excluded:
                continue
            n = len(tok(text)["input_ids"])
            for stratum in ("16k", "4k"):
                target = STRATA[stratum]
                if need[stratum] > 0 and n >= target + HEADROOM:
                    idx = PER_CELL - need[stratum]
                    doc_id = f"{src['domain'][:3]}_{stratum}_ev2_{idx+1:02d}"
                    open(os.path.join(DATA_DIR, f"{doc_id}.txt"), "w", encoding="utf-8").write(text)
                    documents.append({"document_id": doc_id, "domain": src["domain"],
                                      "stratum": stratum, "split": "eval_v2", "target_tokens": target,
                                      "token_count_full": n, "text_path": os.path.join(DATA_DIR, f"{doc_id}.txt"),
                                      "text_sha256": sha256_text(text),
                                      "source_url": f"https://huggingface.co/datasets/{src['path']}"})
                    need[stratum] -= 1
                    break

    assert not ({d["text_sha256"] for d in documents} & excluded), "eval_v2 overlaps an excluded set!"
    manifest = {"manifest_version": "1.0", "protocol_version": "1.3", "tokenizer": MODEL_ID,
                "split": "eval_v2", "disjoint_from": EXCLUDE,
                "status": "SEALED — do not capture/inspect until methodology frozen",
                "n_documents": len(documents), "documents": documents}
    json.dump(manifest, open(MANIFEST, "w"), indent=2)
    print(f"wrote {MANIFEST}: {len(documents)} sealed eval_v2 docs (disjoint from G0 + g1 holdout)")


if __name__ == "__main__":
    main()
