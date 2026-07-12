# Early-Established Anchor — Capture Schema

Validation-only. Model `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f…`, Transformers
4.53.0, eager via chunked-eager (bit-identical), BF16 model / FP32 scalars. One
instrumented forward/doc; **read-only hooks (short & long-doc logit diff 0.0),
deterministic (rerun diff 0.0)**; **no key tensors written to disk**. `L=32`, `H=8`
KV heads, `n=n_context_tokens`, `group=H_q/H_kv=4`.

## Estimand choices (operational; NOT changes to frozen definitions)
- Token universe = frozen **context span** (aligns with the decode-oracle join).
- **PRIMARY anchor = context anchor** (mean over the context keys). Its sink-excluded
  variant drops the first 4 *context* tokens → `no_context_prefix4` (NOT the model's
  absolute sinks, since context_token_start is usually ≫ 4).
- **SENSITIVITY anchor = prompt anchor** (mean over ALL prompt keys); its de-sinked
  variant excludes ABSOLUTE positions 0–3 → `prompt_anchor_no_sink4`. Distances are
  evaluated on context tokens and ranked within the context span.
- Received mass = total prefill column sums Σ_{q≥i} A[q,i]; `N_elig_i=N_prompt−abs_pos_i`;
  odd/even halves each normalized by their OWN eligible-query count.

## `captures/<doc>/early_anchor.safetensors`
Per token×layer×head `[n, L, H]` f32: `pre_rope_key_norm`; `euclidean_distance_all`,
`euclidean_distance_no_context_prefix4`, `angular_distance_all`,
`angular_distance_no_context_prefix4`; percentiles `euclidean_percentile_all`,
`euclidean_percentile_no_context_prefix4`, `angular_percentile_all`,
`angular_percentile_no_context_prefix4`; prompt-anchor percentiles
`euclidean_percentile_prompt_anchor_all`, `euclidean_percentile_prompt_anchor_no_sink4`,
`angular_percentile_prompt_anchor_all`, `angular_percentile_prompt_anchor_no_sink4`;
received mass `received_mass_raw`, `received_mass_strict_future`,
`received_mass_opportunity_normalized`, `received_mass_odd`, `received_mass_even`,
`received_mass_odd_opportunity_normalized`, `received_mass_even_opportunity_normalized`
(20 per-head metrics).

Per token×layer `[n, L]`: `R_euclidean`, `R_angular` (median over KV heads of the
context-anchor all-token percentile — the PRIMARY status).

Per token `[n]`: `token_positions`, `abs_position` (i64); `relative_position`,
`n_eligible` (f32); `context_prefix4_indicator`, `prompt_sink_indicator`
(=abs_position<4; often all-0 for context rows — expected), `recent_indicator` (i64);
`context_token_ids` (i64, oracle-join key).

Per doc×layer×head `[L, H]`: `doc__cone` (exact mean pairwise cosine), `doc__anchor_norm_all`,
`doc__anchor_norm_no_context_prefix4`, `doc__anchor_cos_all_vs_no_context_prefix4`,
`doc__prompt_anchor_norm_all`, `doc__prompt_anchor_norm_no_sink4`,
`doc__prompt_anchor_cos_all_vs_no_sink4`.

`context_token_start_distribution.json` (run root) records the cs distribution across the
32 docs (why context-prefix ≠ prompt-sink).

## Size
~62 MB / 3K-tok doc → ~333 MB / 16K doc → **~6.5 GB** for 32 docs. Archived externally
with SHA-256; per-file safetensors sums recorded.
