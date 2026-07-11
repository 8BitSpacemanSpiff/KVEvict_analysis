"""Deterministic LongBench validation manifest for G1 (protocol amendment).

Selects, for each of the six QA datasets, examples whose OFFICIAL prompt length
falls in the 4K (3K-6K tokens) or 16K (12K-20K tokens) band — no truncation.
Deterministic: examples sorted by stable `_id`, round-robin across datasets to
balance, fixed seed for any residual tie-break. Stores full provenance per example
and caches the official context/question/answers locally (git-ignored) with hashes
so capture is reproducible and hash-checked.

Does NOT touch eval or eval_v2.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from poscluster.longbench.prompts import prompt_token_spans, PROMPT_TEMPLATE_SHA256

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_REV = "0e9e39f249a16976918f6564b8830bc894c89659"
LONGBENCH_REV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"   # pinned (reviewer #2)
DATASETS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique"]
STRATA = {"4k": (3000, 6000), "16k": (12000, 20000)}
PER_STRATUM = 16
DATA_DIR = "data/longbench"
MANIFEST = "data_manifests/g1_longbench_v1.json"
# Selection is a DETERMINISTIC ID-ORDERED subset (sort by stable _id, round-robin
# across datasets) — NOT a random sample; there is no RNG in the selection.


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    lb_rev = LONGBENCH_REV

    # collect qualifying examples per (stratum, dataset), sorted by stable _id
    pool = {s: {d: [] for d in DATASETS} for s in STRATA}
    for d in DATASETS:
        ds = load_dataset("THUDM/LongBench", d, split="test", revision=LONGBENCH_REV, trust_remote_code=True)
        for i, r in enumerate(ds):
            # cheap char pre-filter (token ~ char/3.5) before tokenizing
            clen = len(r["context"]) + len(r["input"])
            if clen < 8000 or clen > 90000:
                continue
            try:
                sp = prompt_token_spans(tok, d, r["context"], r["input"])
            except Exception:
                continue
            n = sp["prompt_token_count"]
            for s, (lo, hi) in STRATA.items():
                if lo <= n <= hi:
                    pool[s][d].append((r["_id"], i, r, sp, n))
                    break
        for s in STRATA:
            pool[s][d].sort(key=lambda x: x[0])  # stable by _id

    documents = []
    for s in STRATA:
        # round-robin across datasets for balance; deterministic
        picked, cursors = [], {d: 0 for d in DATASETS}
        order = DATASETS[:]
        while len(picked) < PER_STRATUM and any(cursors[d] < len(pool[s][d]) for d in DATASETS):
            for d in order:
                if len(picked) >= PER_STRATUM:
                    break
                if cursors[d] < len(pool[s][d]):
                    picked.append(pool[s][d][cursors[d]])
                    cursors[d] += 1
        for (_id, idx, r, sp, n) in picked:
            doc_id = f"{r['dataset']}_{s}_{_id[:10]}"
            local = os.path.join(DATA_DIR, f"{doc_id}.json")
            json.dump({"dataset": r["dataset"], "_id": _id, "context": r["context"],
                       "input": r["input"], "answers": r["answers"]}, open(local, "w"))
            ex_ids_sha = hashlib.sha256(np.array(sp["input_ids"], dtype=np.int64).tobytes()).hexdigest()
            documents.append({
                "document_id": doc_id, "dataset": r["dataset"], "example_id": _id,
                "longbench_split": "test", "split": "validation", "stratum": s,
                "source_dataset": "THUDM/LongBench", "source_dataset_revision": lb_rev,
                "context_sha256": _h(r["context"]), "question_sha256": _h(r["input"]),
                "answers_sha256": _h(json.dumps(r["answers"], sort_keys=True)),
                "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
                "tokenizer": MODEL_ID, "tokenizer_revision": MODEL_REV,
                "model_id": MODEL_ID, "model_revision": MODEL_REV,
                "prompt_token_count": n,
                "context_token_start": sp["context_token_start"], "context_token_end": sp["context_token_end"],
                "question_token_start": sp["question_token_start"], "question_token_end": sp["question_token_end"],
                "example_token_ids_sha256": ex_ids_sha,
                "local_example_path": local,
            })

    from collections import Counter
    manifest = {"manifest_version": "1.0", "protocol_version": "1.3",
                "amendment": "docs/AMENDMENT_G1_longbench.md",
                "dataset": "THUDM/LongBench", "source_dataset_revision": lb_rev,
                "datasets": DATASETS, "strata": {k: list(v) for k, v in STRATA.items()},
                "per_stratum": PER_STRATUM, "selection": "deterministic_id_ordered_roundrobin",
                "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
                "model_id": MODEL_ID, "model_revision": MODEL_REV,
                "tokenizer": MODEL_ID, "tokenizer_revision": MODEL_REV,
                "split": "validation", "n_documents": len(documents), "documents": documents}
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    json.dump(manifest, open(MANIFEST, "w"), indent=2)
    print(f"wrote {MANIFEST}: {len(documents)} examples")
    print("by (stratum,dataset):", dict(Counter((d["stratum"], d["dataset"]) for d in documents)))
    print("token-count range:", min(d["prompt_token_count"] for d in documents),
          "-", max(d["prompt_token_count"] for d in documents))


if __name__ == "__main__":
    main()
