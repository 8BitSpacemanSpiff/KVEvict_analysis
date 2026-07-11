"""Build the exact G0 document manifest (handoff §12.1, §9 open item).

Sources two domains from pinned public datasets (streaming, no trust_remote_code):
  - encyclopedic : wikimedia/wikipedia  (20231101.en)   [CC BY-SA]
  - technical    : ccdv/arxiv-summarization (article)   [arXiv papers]

Selects natural documents whose Llama-3.1 tokenization is long enough for two
length strata (~4k and ~16k tokens), stores the raw source text locally
(data/g0/<id>.txt, git-ignored), and writes data_manifests/g0_documents_v1.json
with, per document: id + source, domain, stratum, post-tokenization token count,
text SHA-256, and the SHA-256 of the exact first-N token ids used for capture.
Also records the excluded development-prompt hash.

Capture is deterministic from this manifest: same stored text + same tokenizer +
first target_tokens = same input ids.

Usage:
    python scripts/build_g0_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import os

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
DATA_DIR = "data/g0"
MANIFEST = "data_manifests/g0_documents_v1.json"

# per (domain, stratum) how many docs, and the token target
PER_STRATUM = 5
STRATA = {"4k": 4096, "16k": 16384}
# require a little headroom over target so first-N truncation is exact
HEADROOM = 64
SCAN_CAP = 6000  # max streamed rows to scan per domain before giving up

SOURCES = [
    {"domain": "encyclopedic", "path": "wikimedia/wikipedia", "config": "20231101.en",
     "textfield": "text", "id_fields": ["id", "title"]},
    {"domain": "technical", "path": "ccdv/arxiv-summarization", "config": None,
     "textfield": "article", "id_fields": []},
]


def sha256_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


TRUNCATION_RULE = (
    "input_ids = tokenizer(text)['input_ids'][:target_tokens]; tokenizer default "
    "add_special_tokens=True (leading BOS at position 0); source text chosen so "
    "token_count_full >= target_tokens + 64, so the first-N slice is exact."
)


def _resolve_revision(tok, model_id: str) -> str:
    # tokenizer + model come from the same repo revision; resolve via hub.
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id).sha
    except Exception:
        return getattr(tok, "name_or_path", model_id)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer_revision = _resolve_revision(tok, MODEL_ID)

    # dev prompt exclusion hash (rebuild same text as run_e0.build_dev_prompt @768)
    from poscluster.tests.run_e0 import build_dev_prompt
    dev_text = build_dev_prompt(tok, 768)
    dev_sha = sha256_text(dev_text)

    documents = []
    for src in SOURCES:
        needed = {s: PER_STRATUM for s in STRATA}
        kw = {"name": src["config"]} if src["config"] else {}
        ds = load_dataset(src["path"], split="train", streaming=True, **kw)
        scanned = 0
        for row in ds:
            if scanned >= SCAN_CAP or all(v == 0 for v in needed.values()):
                break
            scanned += 1
            text = row[src["textfield"]]
            if not text or len(text) < 4000:
                continue
            ids = tok(text)["input_ids"]
            n = len(ids)
            # assign to the largest stratum it can fill (16k first)
            for stratum in ("16k", "4k"):
                target = STRATA[stratum]
                if needed[stratum] > 0 and n >= target + HEADROOM:
                    idx = PER_STRATUM - needed[stratum]
                    doc_id = f"{src['domain'][:3]}_{stratum}_{idx+1:02d}"
                    text_path = os.path.join(DATA_DIR, f"{doc_id}.txt")
                    with open(text_path, "w", encoding="utf-8") as f:
                        f.write(text)
                    first_ids = ids[:target]
                    token_ids_sha = hashlib.sha256(
                        bytes(memoryview(__import__("numpy").array(first_ids, dtype="int64")))).hexdigest()
                    source_ref = f"{src['path']}"
                    if src["config"]:
                        source_ref += f":{src['config']}"
                    source_ref += f":train#scanidx={scanned-1}"
                    for k in src["id_fields"]:
                        if k in row:
                            source_ref += f":{k}={str(row[k])[:80]}"
                    documents.append({
                        "document_id": doc_id,
                        "domain": src["domain"],
                        "stratum": stratum,
                        "target_tokens": target,
                        "post_tokenization_length": target,
                        "token_count_full": n,
                        "source": source_ref,
                        "source_url": f"https://huggingface.co/datasets/{src['path']}",
                        "dataset_identifier": src["path"] + (f":{src['config']}" if src["config"] else ""),
                        "text_path": text_path,
                        "text_sha256": sha256_text(text),          # raw source-file hash
                        "token_ids_sha256": token_ids_sha,          # exact tokenized-input hash
                    })
                    needed[stratum] -= 1
                    break
        unmet = {s: v for s, v in needed.items() if v > 0}
        if unmet:
            print(f"WARNING: domain {src['domain']} unmet strata after scanning {scanned}: {unmet}")

    manifest = {
        "manifest_version": "1.0",
        "protocol_version": "1.3",
        "tokenizer": MODEL_ID,
        "tokenizer_revision": tokenizer_revision,
        "truncation_rule": TRUNCATION_RULE,
        "strata": STRATA,
        "per_stratum_per_domain": PER_STRATUM,
        "domains": sorted({d["domain"] for d in documents}),
        "n_documents": len(documents),
        "excluded_dev_prompt_sha256": dev_sha,
        "sources": [{"domain": s["domain"], "path": s["path"], "config": s["config"],
                     "license_note": "wikipedia: CC BY-SA; arxiv-summarization: arXiv papers"} for s in SOURCES],
        "documents": documents,
    }
    json.dump(manifest, open(MANIFEST, "w"), indent=2)
    print(f"wrote {MANIFEST}: {len(documents)} documents")
    from collections import Counter
    print("by (domain,stratum):", dict(Counter((d["domain"], d["stratum"]) for d in documents)))


if __name__ == "__main__":
    main()
