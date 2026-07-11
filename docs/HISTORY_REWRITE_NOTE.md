# Note: git history rewrite (2026-07-11)

## What happened

During early F1 work, a 256 MB model weight blob for the open dev-proxy model
(`HuggingFaceTB/SmolLM2-135M-Instruct`) was accidentally committed under
`.hf_cache/` before that directory was added to `.gitignore`. GitHub rejects any
commit whose tree contains a file larger than 100 MB, so the repository could not
be pushed as-is.

To publish, `.hf_cache/` was purged from **all** commits with:

```
git filter-repo --path .hf_cache --invert-paths --force
```

This rewrote all 21 commits. **Every commit hash changed.** Annotated tags
(`g0-protocol-freeze-v1.3`, `upstream-smoke-pass`) were moved onto the rewritten
commits automatically by `filter-repo`.

Nothing scientific was removed — only the accidental HF cache. No key/oracle
tensors, corpus text, or secrets were ever tracked (all gitignored); no token was
ever committed.

## Effect on provenance

Some machine-readable records written **before** the rewrite embed a `git_commit`
field that points to a now-nonexistent (pre-rewrite) hash, e.g.:

- `docs/G0_FREEZE_RECORD.json` → `git_commit_at_freeze_prep`
- `results/g0/*/provenance.json` → `git_commit`
- `results/g1_oracle/*/provenance.json` → `git_commit`
- `results/g0_analysis/*/g0_decision.json` → `git_commit`
- per-capture `metadata.json` → `git_commit`

These stale hashes are **secondary pointers**, not the integrity anchors.

## The integrity anchors are unchanged

Scientific integrity of the freeze is anchored by **content hashes**, which the
history rewrite does not affect:

| Artifact | SHA-256 |
|---|---|
| Gate protocol v1.3 (FROZEN) | `9d73ef7fd9b3f2890d827940e236019d6d6436f8f91e90e3fb7a2ee174a316b0` |
| G0 document manifest | `8064f472b43b38ed01baf9f19eb6b8f3f17493a28f42040e77352a076565250e` |
| T3 spec | `5664bb4cb0c2105f21beb4669c8e63a4bc5b9fac5aa21f478f42369c20d0daf8` |
| E0 report (all_passed) | internal hash `987d5b43138adbaf7841b3f460efbf3245a61e7afc2b5602b89c2b60c6fd5eaa` |

Per-document key tensors additionally carry a `tensor_sha256` in each capture's
`metadata.json`, and the raw source texts carry `text_sha256` / `token_ids_sha256`
in the manifests. All of these are intact and remain the basis for reproducibility
and freeze verification. The `git_commit` fields should be read as "the working
state at the time of the run," not as verifiable anchors, for records created
before this note.
