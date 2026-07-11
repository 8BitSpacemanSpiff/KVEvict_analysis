"""Build the G1 held-out document manifest (protocol §3.3): disjoint from G0,
same model/tokenizer, both prompt lengths. Split into a validation set (for the
frozen δ-margin runs, §3.5.1) and an evaluation set.

Disjointness is enforced by skipping any document whose text SHA-256 appears in
the committed G0 manifest. Reuses the same pinned streaming sources and the same
truncation rule as G0.
"""
from __future__ import annotations

import hashlib
import json
import os

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
G0_MANIFEST = "data_manifests/g0_documents_v1.json"
DATA_DIR = "data/g1"
MANIFEST = "data_manifests/g1_holdout_v1.json"

PER_CELL = 4           # per (domain, stratum): 2 validation + 2 eval
STRATA = {"4k": 4096, "16k": 16384}
HEADROOM = 64
SCAN_CAP = 12000

SOURCES = [
    {"domain": "encyclopedic", "path": "wikimedia/wikipedia", "config": "20231101.en",
     "textfield": "text", "id_fields": ["id", "title"]},
    {"domain": "technical", "path": "ccdv/arxiv-summarization", "config": None,
     "textfield": "article", "id_fields": []},
]


def sha256_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    g0 = json.load(open(G0_MANIFEST))
    g0_hashes = {d["text_sha256"] for d in g0["documents"]}
    tokenizer_revision = g0.get("tokenizer_revision")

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
            if not text or len(text) < 4000:
                continue
            if sha256_text(text) in g0_hashes:   # disjointness
                continue
            ids = tok(text)["input_ids"]
            n = len(ids)
            for stratum in ("16k", "4k"):
                target = STRATA[stratum]
                if need[stratum] > 0 and n >= target + HEADROOM:
                    filled = PER_CELL - need[stratum]
                    split = "validation" if filled < PER_CELL // 2 else "eval"
                    idx = filled
                    doc_id = f"{src['domain'][:3]}_{stratum}_{split[:3]}_{idx+1:02d}"
                    text_path = os.path.join(DATA_DIR, f"{doc_id}.txt")
                    open(text_path, "w", encoding="utf-8").write(text)
                    first_ids = ids[:target]
                    import numpy as np
                    token_ids_sha = hashlib.sha256(
                        np.array(first_ids, dtype="int64").tobytes()).hexdigest()
                    ref = src["path"] + (f":{src['config']}" if src["config"] else "")
                    ref += f":train#scanidx={scanned-1}"
                    for k in src["id_fields"]:
                        if k in row:
                            ref += f":{k}={str(row[k])[:80]}"
                    documents.append({
                        "document_id": doc_id, "domain": src["domain"], "stratum": stratum,
                        "split": split, "target_tokens": target, "post_tokenization_length": target,
                        "token_count_full": n, "source": ref,
                        "source_url": f"https://huggingface.co/datasets/{src['path']}",
                        "dataset_identifier": src["path"] + (f":{src['config']}" if src["config"] else ""),
                        "text_path": text_path, "text_sha256": sha256_text(text),
                        "token_ids_sha256": token_ids_sha})
                    need[stratum] -= 1
                    break
        unmet = {s: v for s, v in need.items() if v > 0}
        if unmet:
            print(f"WARNING: domain {src['domain']} unmet after {scanned}: {unmet}")

    # verify disjointness
    assert not ({d["text_sha256"] for d in documents} & g0_hashes), "G1 overlaps G0!"
    from collections import Counter
    manifest = {
        "manifest_version": "1.0", "protocol_version": "1.3", "tokenizer": MODEL_ID,
        "tokenizer_revision": tokenizer_revision,
        "truncation_rule": g0.get("truncation_rule"),
        "disjoint_from": {"manifest": G0_MANIFEST,
                          "g0_manifest_sha256": hashlib.sha256(open(G0_MANIFEST, "rb").read()).hexdigest()},
        "splits": ["validation", "eval"], "per_cell": PER_CELL,
        "n_documents": len(documents),
        "n_by_split": dict(Counter(d["split"] for d in documents)),
        "documents": documents,
    }
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    json.dump(manifest, open(MANIFEST, "w"), indent=2)
    print(f"wrote {MANIFEST}: {len(documents)} docs")
    print("by (domain,stratum,split):",
          dict(Counter((d["domain"], d["stratum"], d["split"]) for d in documents)))


if __name__ == "__main__":
    main()
