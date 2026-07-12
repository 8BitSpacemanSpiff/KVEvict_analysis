# Artifact Storage (new VM recovery + G1A)

Date: 2026-07-12 · Host: `eab3cf453d1f` (A100-80GB)

## Persistent location

All large artifacts live on the **persistent** disk (`/dev/rbd0`, attached network
block device, survives VM shutdown), under:

```
/home/persistent/kvevict/artifacts/
```

Environment for a fresh shell:

```bash
source /home/persistent/kvevict/env.sh   # sets PERSIST_ROOT, HF_HOME, KVEVICT_ARTIFACTS, REPO
```

> NOTE: `/dev/rbd0` is a provider-managed persistent volume, not object storage. If
> the volume itself could be reclaimed with the VM, copy the two `.tar.zst` archives
> below to an object-store bucket before teardown. The repo/model caches can be
> rebuilt; the capture archive is the irreplaceable artifact (bit-exact regen needs
> gated model + GPU).

## Archives

### 1. G1 capture tensors (canonical, bit-exact recovery)

- Run ID: **`20260712T054705Z`**  (in-repo: `results/g1_longbench_capture/20260712T054705Z/`)
- Archive: `artifacts/g1_longbench_capture_20260712T054705Z.tar.zst`  (1.2 GB, 132 entries, 32 `g1.safetensors`)
- SHA-256: `3f66fb7b96e91b2751cc36833c09db5b5341a1a3e3e7a55c337fb73cb9ef0971`
- Per-tensor sums: `artifacts/g1_longbench_capture_20260712T054705Z_SHA256SUMS.txt` (32 lines)
- Bit-exact to canonical `20260711T203258Z` (docs/NEW_VM_CAPTURE_RECOVERY_REPORT.md).

### 2. G1A allocation study outputs (large per-unit rows)

- Run ID: **`20260712T063652Z`**  (in-repo: `results/g1_allocation_validation/20260712T063652Z/`)
- Archive: `artifacts/g1_allocation_validation_20260712T063652Z.tar.zst`  (6.7 MB, includes the git-ignored `allocation_raw.jsonl` (24 MB) + `allocation_seedcollapsed.jsonl` (11 MB))
- SHA-256: `7ad18c646990ef6c385b76b525eb84ac781bcf8de17c8aaa679a0a10d9a52a56`
- Committed summaries: `allocation_summary.json`, `allocation_correlations.json`, `provenance.json`.

### Environment record

- `artifacts/env_record_newvm.json` — python/torch/cuda/transformers/etc. (torch 2.11.0+cu128; see docs/NEW_VM_STACK_DEVIATION.md).

## Verify from a fresh shell

```bash
source /home/persistent/kvevict/env.sh
cd "$KVEVICT_ARTIFACTS"
sha256sum -c g1_longbench_capture_20260712T054705Z.tar.zst.sha256
sha256sum -c g1_allocation_validation_20260712T063652Z.tar.zst.sha256
tar --zstd -tf g1_longbench_capture_20260712T054705Z.tar.zst | grep -c g1.safetensors   # -> 32
```

## Run-ID index

| Purpose | Run ID | In-repo path |
|---|---|---|
| Canonical capture (historical, metadata only) | `20260711T203258Z` | `results/g1_longbench_capture/20260711T203258Z/` |
| Recovered capture (bit-exact) | `20260712T054705Z` | `results/g1_longbench_capture/20260712T054705Z/` |
| Canonical G1 validation (historical) | `20260711T203937Z` | `results/g1_validation/20260711T203937Z/` |
| Recovery G1 validation (exact match) | `20260712T060026Z` | `results/g1_recovery_validation/20260712T060026Z/` |
| G1A allocation study | `20260712T063652Z` | `results/g1_allocation_validation/20260712T063652Z/` |

## Phase E — cross-layer residual-stability (added 2026-07-12)

- Capture run: **`20260712T113415Z`** (`results/stability_capture/20260712T113415Z/`) — 32 docs, per-token
  residual scalars for all 32 blocks; archive `artifacts/stability_capture_20260712T113415Z.tar.zst`
  (171 MB) SHA `f9ec53d435a7ceda6a6278789f3004933aeef0c0205f3ac8c01765b7a15642b2`; per-file sums in `..._SHA256SUMS.txt`. Schema: docs/PHASE_E_CAPTURE_SCHEMA.md.
- Analysis run: **`20260712T113803Z`** (`results/stability_validation/20260712T113803Z/`) — E1–E4; archived
  `artifacts/stability_validation_20260712T113803Z.tar.zst`. Result: docs/CROSS_LAYER_STABILITY_RESULT.md (NOT SUPPORTED).

## Early-Established Anchor Status (added 2026-07-12)

- Capture run **`20260712T134608Z`** (`results/early_anchor_capture/20260712T134608Z/`) — 32 docs, scalar-only
  (per token×layer×head anchor distances/percentiles + received mass), no key tensors. Archive
  `artifacts/early_anchor_capture_20260712T134608Z.tar.zst` (4.9 GB) SHA `740fba86c9722f57317809b3d1d633d9c1af3fd2c3d1796d66ab217a8e637272`; per-file sums in
  `..._SHA256SUMS.txt`. Schema docs/EARLY_ESTABLISHED_ANCHOR_CAPTURE_SCHEMA.md.
- Analysis run **`20260712T140257Z`** — archived `artifacts/early_anchor_validation_20260712T140257Z.tar.zst`.
  Result docs/EARLY_ESTABLISHED_ANCHOR_RESULT.md (split verdict).
