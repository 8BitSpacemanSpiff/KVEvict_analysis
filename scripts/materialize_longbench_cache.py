"""Recovery-only: rematerialize the git-ignored local LongBench example cache.

The canonical manifest `data_manifests/g1_longbench_v1.json` is committed, but the
per-example JSON files it points to (`local_example_path`, under the git-ignored
`data/longbench/`) are NOT committed and are lost when a VM is destroyed. This
script rebuilds exactly those files from the PINNED LongBench revision, verifying
every committed hash before writing anything.

It DOES NOT touch or rewrite the manifest (unlike build_longbench_manifest.py),
and it does NOT touch eval/eval_v2. It writes each local file in the exact same
shape build_longbench_manifest.py used:

    {"dataset", "_id", "context", "input", "answers"}

Verify-all-then-write: if any _id is missing or any context/question/answers hash
differs from the manifest, the script refuses and writes nothing.

Run:
    python scripts/materialize_longbench_cache.py
    python scripts/verify_longbench_source.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

from datasets import load_dataset

MANIFEST = "data_manifests/g1_longbench_v1.json"
LONGBENCH_REV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"  # pinned (reviewer #2)


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    m = json.load(open(MANIFEST))
    # guardrails: never operate against the wrong revision or split
    assert m["source_dataset_revision"] == LONGBENCH_REV, "manifest revision != pinned"
    assert m["split"] == "validation", "manifest split != validation"

    docs = m["documents"]
    by_dataset: dict[str, list] = {}
    for d in docs:
        by_dataset.setdefault(d["dataset"], []).append(d)

    # ---- Pass 1: load, locate, and verify EVERY example (write nothing yet) ----
    resolved: list[tuple[dict, dict]] = []  # (doc, row)
    problems: list[str] = []
    for dataset, ds_docs in by_dataset.items():
        ds = load_dataset(
            "THUDM/LongBench", dataset, split="test",
            revision=LONGBENCH_REV, trust_remote_code=True,
        )
        idx = {r["_id"]: r for r in ds}
        for doc in ds_docs:
            did = doc["document_id"]
            r = idx.get(doc["example_id"])
            if r is None:
                problems.append(f"{did}: _id {doc['example_id']} not in pinned revision")
                continue
            if _h(r["context"]) != doc["context_sha256"]:
                problems.append(f"{did}: context hash mismatch")
            if _h(r["input"]) != doc["question_sha256"]:
                problems.append(f"{did}: question hash mismatch")
            if _h(json.dumps(r["answers"], sort_keys=True)) != doc["answers_sha256"]:
                problems.append(f"{did}: answers hash mismatch")
            resolved.append((doc, r))

    if problems:
        print(f"MATERIALIZE REFUSED ({len(problems)} problems) — nothing written:")
        for p in problems[:40]:
            print("  -", p)
        sys.exit(1)

    if len(resolved) != m["n_documents"]:
        print(f"MATERIALIZE REFUSED: resolved {len(resolved)} != n_documents {m['n_documents']}")
        sys.exit(1)

    # ---- Pass 2: all verified — write the local cache files ----
    written = 0
    for doc, r in resolved:
        local = doc["local_example_path"]
        os.makedirs(os.path.dirname(local), exist_ok=True)
        # identical shape/order to build_longbench_manifest.py
        json.dump(
            {"dataset": r["dataset"], "_id": r["_id"], "context": r["context"],
             "input": r["input"], "answers": r["answers"]},
            open(local, "w"),
        )
        # defensive: re-read and re-hash what we just wrote
        ex = json.load(open(local))
        assert _h(ex["context"]) == doc["context_sha256"], f"{doc['document_id']}: post-write context hash"
        assert _h(ex["input"]) == doc["question_sha256"], f"{doc['document_id']}: post-write question hash"
        written += 1

    print(f"MATERIALIZE OK: wrote {written} local example files under data/longbench/ "
          f"from LongBench @ {LONGBENCH_REV[:12]} (all context/question/answers hashes verified).")


if __name__ == "__main__":
    main()
