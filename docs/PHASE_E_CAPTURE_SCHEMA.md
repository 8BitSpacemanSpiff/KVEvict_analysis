# Phase E Capture Schema — cross-layer residual-stream stability

Date: 2026-07-12 · Validation-only · Model `meta-llama/Llama-3.1-8B-Instruct` @
`0e9e39f…` · Transformers 4.53.0 · dtype bfloat16 (model) / float32 (scalars) ·
attention: eager via `chunked_eager` (bit-identical to full eager).

Captured by a single **instrumented forward** per document with **read-only forward
hooks** (logit-identity verified: max abs diff `0.0`). `output_hidden_states` is NOT
used. h_in[l] = h_out[l−1] (h_in[0] = embedding output); each block output is reduced
to per-token FP32 scalars immediately — full hidden-state tensors are never written.

## Per-document `captures/<document_id>/stability.safetensors`

`n = n_context_tokens` (context span only); `L = 32` transformer blocks.

| tensor | shape | dtype | meaning |
|---|---|---|---|
| `input_norm` | [L, n] | float32 | ‖h_in[l]‖ per block, per context token |
| `output_norm` | [L, n] | float32 | ‖h_out[l]‖ |
| `absolute_update` | [L, n] | float32 | ‖h_out[l] − h_in[l]‖ |
| `relative_update` | [L, n] | float32 | ‖Δ‖ / (‖h_in[l]‖ + 1e-6)  **(primary metric)** |
| `direction_change` | [L, n] | float32 | 1 − cos(h_in[l], h_out[l]) |
| `update_to_output_ratio` | [L, n] | float32 | ‖Δ‖ / (‖h_out[l]‖ + 1e-6) |
| `cumulative_path_length` | [n] | float32 | Σ_l ‖h_out[l] − h_in[l]‖ |
| `normalized_path_length` | [n] | float32 | cumulative / (Σ_l ‖h_in[l]‖ + 1e-6) |
| `net_displacement` | [n] | float32 | ‖h_final − h_initial‖ |
| `relative_net_displacement` | [n] | float32 | net / (‖h_initial‖ + 1e-6) |
| `path_efficiency` | [n] | float32 | net / (cumulative + 1e-6) ∈ [0,1] |
| `layer_ids` | [L] | int64 | 0..31 |
| `token_positions` | [n] | int64 | context-relative 0..n−1 |
| `context_token_ids` | [n] | int64 | token ids of the context span |

Note: `normalized_direction_change` is intentionally NOT a separate tensor — it would
duplicate `direction_change` (handoff §1.6). All scalars are float32 even though the
model runs in bfloat16.

## `metadata.json` (per document)

document_id, dataset, example_id, stratum, split=validation, n_context_tokens,
context_token_start, context_token_end, n_layers=32, attn_implementation=eager,
model_id, model_revision, dtype=bfloat16, analysis_dtype=float32, transformers,
tensor_sha256, context_token_ids_sha256, config_hash, git_commit/dirty/canonical.

## Join to the G1 decode-oracle capture

Join key: **(document_id, context token position)**; the residual scalars are SHARED
across heads, so a block-l residual pairs with oracle importance at the same layer l
for the five oracle layers **{2, 8, 15, 22, 29}** (all 32 layers are retained for the
cumulative path metrics). `context_token_ids` must match the G1 capture's
`context_token_ids` for the same document (verified on load); one residual row per
(document, layer, token), no duplicates.

Oracle source: `results/g1_longbench_capture/20260712T054705Z` — `oracle_max` /
`oracle_sum` per (document, layer∈{2,8,15,22,29}, head∈{0,2,4,6}, token).
