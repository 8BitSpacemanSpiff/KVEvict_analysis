# positional-kv-clustering

Reproducible research harness for **"Positional Structure in Key-Space Clustering for KV-Cache Eviction."**

> Do key-space clusters provide semantic structure useful for KV-cache compression, or are their
> gains largely explained by RoPE-induced positional partitioning and coverage?

This repository implements the **frozen gate protocol** in `docs/Gate_Protocol_Positional_Clustering_v1.3.md`
under the **implementation contract** in `docs/Claude_Code_Development_Handoff_Positional_Clustering.md`.
Those two documents are the source of truth (in that order). This code does not redesign the
experiment; methodology changes require a researcher amendment recorded in the protocol's Amendment Log.

## Status

Current stage: **F1 — Upstream smoke and capture proof** (handoff §19).
Protocol status: **DRAFT v1.3 — NOT FROZEN.** No frozen G0 document has been captured.
`docs/upstream_provenance.json` records pinned upstream commits and source-doc hashes.

## Layout

```
poscluster/        our package (capture / clustering / interventions / groupings /
                   selectors / oracle / metrics / statistics / gates / reporting / utils)
upstream/          pinned LU-KV fork (git-ignored; see docs/upstream_provenance.json)
configs/           versioned YAML run configs (no scientific param lives only as a CLI default)
tests/             unit / integration / golden / statistics
docs/              frozen protocol, handoff, provenance, doc hashes
results/           per-run output dirs (never overwritten)
```

## Gate order (do not skip)

```
E0 self-tests (must all pass)  ->  G0 geometry gate  ->  G1 function gate  ->  full study
```

The G0 runner refuses to execute without the hash of a passing E0 report.

## Upstream

- LU-KV (fork of NVIDIA KVPress): https://github.com/baidu-baige/LU-KV — pinned in provenance.
- The untouched upstream state is preserved; do not merge upstream KVPress main during the study.

See `docs/F1_REPORT.md` for the F1 outcome and known limitations.
