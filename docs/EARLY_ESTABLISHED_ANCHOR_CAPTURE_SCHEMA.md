# Early-Established Anchor — Capture Schema

Validation-only. Model `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f…`, Transformers
4.53.0, eager via chunked-eager (bit-identical), BF16 model / FP32 scalars. One
instrumented forward per doc; **read-only hooks (logit diff 0.0), deterministic
(rerun diff 0.0)**. `capture_keys` yields pre-RoPE keys transiently on CPU; scalars are
reduced and **no key tensors are written to disk**. `L=32` layers, `H=8` KV heads,
`n=n_context_tokens`.

## Estimand choices (operational; NOT changes to frozen definitions)
- Token universe = frozen **context span** (aligns with the decode-oracle join).
- Received mass = total prefill column sums Σ_{q≥i} A[q,i] over ALL prefill queries.
- Eligibility `N_elig_i = N_prompt − abs_pos_i` (literal "N−i" in absolute positions).

## `captures/<doc>/early_anchor.safetensors`
| tensor | shape | dtype | meaning |
|---|---|---|---|
| pre_rope_key_norm | [n, L, H] | f32 | ‖pre-RoPE key‖ |
| euclidean_distance_all / _no_sink | [n, L, H] | f32 | ‖k−μ‖ (all / pos-0–3-excluded anchor) |
| angular_distance_all / _no_sink | [n, L, H] | f32 | 1−u·a (all / de-sinked anchor) |
| euclidean_percentile_all / _no_sink | [n, L, H] | f32 | within-(doc,layer,head) rankpct |
| angular_percentile_all / _no_sink | [n, L, H] | f32 | rankpct |
| received_mass_raw | [n, L, H] | f32 | Σ_q A[q,i] (KV-head, GQA-summed) |
| received_mass_strict_future | [n, L, H] | f32 | raw − diagonal A[i,i] |
| received_mass_opportunity_normalized | [n, L, H] | f32 | raw / (group·N_elig) |
| received_mass_odd / _even | [n, L, H] | f32 | odd/even-query column sums |
| R_euclidean / R_angular | [n, L] | f32 | median over KV heads of the all-anchor percentile |
| token_positions / abs_position / sink_indicator / recent_indicator | [n] | i64 | |
| relative_position / n_eligible | [n] | f32 | i/(n−1); N_prompt−abs_pos |
| context_token_ids | [n] | i64 | oracle-join key |
| doc__cone / doc__anchor_norm_all / doc__anchor_norm_no_sink / doc__anchor_cos_all_vs_no_sink | [L, H] | f32 | per-doc/layer/head diagnostics (cone = exact mean pairwise cosine) |

## Size
~44 MB per 3K-token doc → ~234 MB per 16K doc → **~4.4 GB** for the 32 docs. Archived
externally with SHA-256; per-file safetensors sums recorded. Join to the G1 oracle by
(document_id, context token position); `context_token_ids` verified equal on load.
