# New-VM Software Stack Deviation Record

Date: 2026-07-12
Author: recovery run on new GPU VM (host `eab3cf453d1f`)

## Summary

The recovery/continuation VM ships an NVIDIA driver that is **older** than the
driver required by the accepted PyTorch build. A single, deliberate deviation
was made to the software stack to make the GPU usable. This is recorded here per
the handoff instruction ("Do not change the stack without recording the
deviation").

## What changed

| Component | Accepted (canonical) | New VM (this run) | Changed? |
|---|---|---|---|
| PyTorch **version** | 2.11.0 | 2.11.0 | no |
| PyTorch **CUDA build** | `+cu130` (CUDA 13.0) | `+cu128` (CUDA 12.8) | **yes** |
| NVIDIA driver | (supported CUDA 13.0, ≥580) | 570.86.10 (CUDA 12.8 / API 12080) | environment |
| GPU | A100 (accepted stack) | A100-SXM4-80GB | equivalent class |
| transformers | 4.53.0 | 4.53.0 | no |
| Attention backend | eager | eager (to be used) | no |
| Model dtype | bfloat16 | bfloat16 | no |
| Analysis dtype | float32 | float32 | no |
| scikit-learn | (per accepted) | 1.7.2 | see note |
| scipy | — | 1.15.3 | see note |
| safetensors | — | 0.8.0-rc.0 | see note |
| datasets | (unpinned in handoff) | 2.21.0 | **yes — see below** |
| torchvision | (inherited) | 0.26.0+cu128 | build only |

## datasets version pin (data-loading only, non-numerical)

The handoff's `pip install datasets` (unpinned) resolved to **datasets 5.0.0**, which
**removed script-based dataset loading**. `THUDM/LongBench` ships a `LongBench.py`
loading script, so `load_dataset(..., trust_remote_code=True)` fails on 5.0.0 with
`RuntimeError: Dataset scripts are no longer supported`. This breaks
`build_longbench_manifest.py`, `verify_longbench_source.py`, and the recovery
materialize script.

Pinned to **`datasets==2.21.0`**, which (a) still supports loading-script datasets and
(b) satisfies `kvpress 0.2.10`'s constraint `datasets<3,>=2.21.0` (kvpress is a repo
dependency and the source of the upstream KeyDiff/ExpectedAttention presses for the
allocation study). This is a **data-loading** change only: the LongBench content is
hash-verified against the committed manifest (context/question/answers SHA-256), so
any loader that yields byte-identical content is scientifically equivalent. Verified:
`SOURCE VERIFICATION OK: all 32 examples match LongBench @ 5e628be450b7`.

## torchvision build

`--system-site-packages` leaked the conda `torchvision 0.26.0+cu130`, whose compiled
ops are ABI-incompatible with the cu128 torch (`operator torchvision::nms does not
exist` on import, which transformers triggers transitively). Installed the matching
`torchvision==0.26.0+cu128` into the venv to shadow it — same torchvision *version*,
cu128 build. Not used numerically by the capture path.

## Why

The accepted `torch 2.11.0+cu130` is compiled for CUDA 13.0 and requires driver
≥ ~580. This VM's driver is `570.86.10` (max CUDA 12.8), so
`torch.cuda.is_available()` was **False** with the cu130 build (explicit runtime
error: "The NVIDIA driver on your system is too old (found version 12080)").

Option chosen (by the researcher): install the **same PyTorch version (2.11.0)**
built against **CUDA 12.8** (`torch==2.11.0+cu128`) so the GPU is usable while
holding the torch *version* fixed. This minimizes numerical drift relative to
swapping to a different torch version.

## Scientific consequence

- Bit-exact reproduction of `g1.safetensors` SHA-256 is **no longer guaranteed**,
  because CUDA kernels differ between the cu130 and cu128 toolkits.
- The recovery capture (Part C) will therefore be validated by **numerical
  agreement**, not SHA equality:
  - generated token IDs: must be **exact** (hard stop if they differ);
  - context-token hashes: must be **exact**;
  - post-RoPE keys / oracle vectors: report **max absolute error**, **cosine
    similarity**, and **top-k overlap at 12.5% and 25%**;
  - the reproduced G1 point estimates must still match canonical within the
    handoff tolerance (`1e-4`) — if not, STOP for researcher review.

## Recorded environment (new VM)

```json
{
  "python": "3.10.20",
  "torch": "2.11.0+cu128",
  "cuda_runtime": "12.8",
  "cuda_available": true,
  "gpu": "NVIDIA A100-SXM4-80GB",
  "transformers": "4.53.0",
  "sklearn": "1.7.2",
  "scipy": "1.15.3",
  "safetensors": "0.8.0-rc.0"
}
```

(Also saved to persistent artifacts: `$KVEVICT_ARTIFACTS/env_record_newvm.json`.)

Note on sklearn/scipy/safetensors: these were installed to the handoff's
unpinned spec (`scikit-learn`, `scipy`, `safetensors` with no version). If the
canonical run pinned specific versions, compare against
`docs/upstream_provenance.json` / `results/.../provenance.json` before treating
any G1 replication mismatch as scientific.

## Persistence note

The handoff assumed `/workspace/persistent`. On this VM `/workspace` is an
ephemeral overlay; the persistent disk is **`/home`** (`/dev/rbd0`, 1 TB).
`PERSIST_ROOT` was therefore set to `/home/persistent/kvevict`.
