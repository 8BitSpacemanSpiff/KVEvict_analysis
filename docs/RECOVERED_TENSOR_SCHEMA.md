# Recovered Tensor Schema Audit (Phase C)

Date: 2026-07-12 · Capture: `results/g1_longbench_capture/20260712T054705Z/` (bit-exact recovery)

## Per-document `captures/<document_id>/g1.safetensors`

`n = n_context_tokens` (context span only; per doc, ~4.5K for the 4K stratum,
~16K for the 16K stratum). Layers L ∈ {2, 8, 15, 22, 29}; KV heads H ∈ {0, 2, 4, 6}.

| tensor name | shape | dtype | span | layer | head | RoPE | context-only | reusable for |
|---|---|---|---|---|---|---|---|---|
| `layer_{L}/head_{H}/post_rope` | [n, 128] | bfloat16 | context | L | H | **post** | yes | D, F, G, H |
| `layer_{L}/head_{H}/oracle_sum` | [n] | float32 | context | L | H | — (importance) | yes | all (selector/importance) |
| `layer_{L}/head_{H}/oracle_max` | [n] | float32 | context | L | H | — (importance) | yes | diagnostic |
| `context_position_ids` | [n] | int64 | context | — | — | — | yes | join key (0..n-1) |
| `context_token_ids` | [n] | int64 | context | — | — | — | yes | token id / sink / punct |

`metadata.json` (per doc) additionally gives: `context_token_start` (absolute prompt
index of the first context token, e.g. 81), `context_token_end`, `n_context_tokens`,
`num_generated_tokens`, `recorded_decode_queries`, `tensor_sha256`, model rev, etc.
Absolute RoPE position of context token i = `context_token_start + i`.

## Present vs. absent (relative to the four research questions)

| tensor | present? | notes |
|---|---|---|
| post-RoPE keys | ✅ yes | 5 layers × 4 heads, context span |
| decode-oracle importance | ✅ yes | `oracle_sum` (primary), `oracle_max` (diagnostic) |
| token positions | ✅ yes | context-relative; absolute = start + i (metadata) |
| token IDs | ✅ yes | enables sink / recent / punctuation / special / id features |
| **pre-RoPE keys** | ⚠️ **not stored — but exactly reconstructable** | see below |
| **residual-stream states** (block in/out) | ❌ **absent** | not reconstructable → needs a new validation-only capture (Phase E) |
| normalized hidden states | ❌ absent | same (Phase E) |
| query / value vectors | ❌ absent | not required by Phases D/F/G |

## Pre-RoPE keys are reconstructable offline (no new capture for Phase D)

RoPE is an orthogonal, position-dependent rotation `k_post = R(pos)·k_pre`, fully
specified by the resolved model config (θ=500000, `llama3` scaling, head_dim 128) and
reimplemented in `poscluster/capture/rope.py` (`apply_rope`, validated against the
model by the E0-T3 self-test). Its inverse is `apply_rope(k_post, −pos)` (cos even,
sin odd). Reconstruction of pre-RoPE keys from the stored post-RoPE keys was validated
by round-trip on real data:

```
round-trip max abs err : 1.907e-06   (rel 6.3e-08)
norm preservation      : exact (rotation is orthogonal)
||pre − post|| / ||post|| : 0.813     (RoPE rotation is substantial, as expected)
```

The only residual error is bfloat16 quantization of the stored post-RoPE keys
(negligible for anisotropy/geometry statistics computed in float32). **Phase D
(all four key spaces, incl. the pre-vs-post-RoPE contrast) can therefore run entirely
from existing tensors.** A helper `poscluster/capture/rope.py:invert_rope` /
`poscluster/analysis/keyspaces.py` exposes the four spaces.

## Capture-gap conclusion → phase feasibility

| Phase | Needs new capture? |
|---|---|
| C audit | done (this doc) |
| D anisotropy × importance | **No** — post-RoPE stored; pre-RoPE reconstructed offline |
| F SimBin-style reconstruction | **No** — post-RoPE keys stored |
| G offline mechanism factorial | **No** — post-RoPE keys + oracle stored (pre-RoPE reconstructed) |
| H allocation (incl. new A5 Webster) | **No** — existing tensors |
| **E cross-layer stability** | **YES** — residual streams absent; minimal validation-only hidden-state capture required (joined to existing oracle by doc × position; must not change generation) |
| I task-aligned downstream | **YES** — requires generation under each eviction method (separate, gated) |

Recommended order (cheapest-first, per handoff §3): D → F → G (all offline) → then a
single new residual-stream capture for E → then decide on I. Eval stays locked.
