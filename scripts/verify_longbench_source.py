"""Verify the committed LongBench manifest against the PINNED LongBench revision
(reviewer #2): reload every selected example from THUDM/LongBench @ LONGBENCH_REV
and confirm its _id exists and its context/question/answers hashes match the
manifest. If all match, the manifest is retained unchanged.
"""
import hashlib
import json
import sys

from datasets import load_dataset

MANIFEST = "data_manifests/g1_longbench_v1.json"
LONGBENCH_REV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"


def _h(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main():
    m = json.load(open(MANIFEST))
    assert m["source_dataset_revision"] == LONGBENCH_REV, "manifest revision != pinned"
    by_dataset = {}
    for d in m["documents"]:
        by_dataset.setdefault(d["dataset"], []).append(d)

    problems, checked = [], 0
    for dataset, docs in by_dataset.items():
        ds = load_dataset("THUDM/LongBench", dataset, split="test",
                          revision=LONGBENCH_REV, trust_remote_code=True)
        idx = {r["_id"]: r for r in ds}
        for doc in docs:
            checked += 1
            r = idx.get(doc["example_id"])
            if r is None:
                problems.append(f"{doc['document_id']}: _id not in pinned revision"); continue
            if _h(r["context"]) != doc["context_sha256"]:
                problems.append(f"{doc['document_id']}: context hash mismatch")
            if _h(r["input"]) != doc["question_sha256"]:
                problems.append(f"{doc['document_id']}: question hash mismatch")
            if _h(json.dumps(r["answers"], sort_keys=True)) != doc["answers_sha256"]:
                problems.append(f"{doc['document_id']}: answers hash mismatch")

    if problems:
        print(f"SOURCE VERIFICATION FAILED ({len(problems)} problems):")
        for p in problems[:20]:
            print("  -", p)
        sys.exit(1)
    print(f"SOURCE VERIFICATION OK: all {checked} examples match LongBench @ {LONGBENCH_REV[:12]} "
          f"(context/question/answers hashes).")


if __name__ == "__main__":
    main()
