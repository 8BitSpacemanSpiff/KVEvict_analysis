# Phase F.1 — SimBin Bin-Content Audit (position vs content)

Date: 2026-07-12 · Validation-only · CPU-only · Branch: feature/geometry-simbin-study

- Capture: `results/g1_longbench_capture/20260712T054705Z` · 32 docs · primary SimBin grouping (centred post-RoPE LSH, ~sqrt(T) bins, 3 frozen seeds median-collapsed).
- eval scored: **False** · generation: **False**. Position vs content is judged by causal interventions + matched controls, NOT by oracle-retention performance.

## 1. Position alignment

### AMI/ARI between SimBin bins and equal-width relative-position bins (overall, 95% CI)

| metric | value | random-matched control |
|---|---|---|
| AMI vs 8 position bins | +0.101 [+0.099, +0.104] | — |
| AMI vs 16 position bins | +0.134 [+0.130, +0.138] | -0.000 [-0.000, +0.000] |
| AMI vs 32 position bins | +0.164 [+0.160, +0.167] | — |
| AMI vs matched-count position bins | +0.185 [+0.182, +0.188] | — |
| ARI vs 16 position bins | +0.027 [+0.024, +0.029] | — |

### Within-bin positional concentration (overall)

- normalized within-bin position variance: +0.774 [+0.756, +0.792] (1.0 = as spread as the whole sequence; <1 = concentrated)
- 90% position span per bin: +0.751 [+0.744, +0.758] (of the [0,1] sequence)
- mean max contiguous run per bin: +3.906 [+3.825, +3.982] tokens

### Held-out position predictability from bin identity (probe, split by document)

| layer/head | balanced acc | macro F1 | chance |
|---|---:|---:|---:|
| L2H0 | 0.199 | 0.182 | 0.125 |
| L2H2 | 0.224 | 0.216 | 0.125 |
| L2H4 | 0.237 | 0.221 | 0.125 |
| L2H6 | 0.211 | 0.195 | 0.125 |
| L8H0 | 0.227 | 0.223 | 0.125 |
| L8H2 | 0.232 | 0.221 | 0.125 |
| L8H4 | 0.270 | 0.261 | 0.125 |
| L8H6 | 0.290 | 0.279 | 0.125 |
| L15H0 | 0.215 | 0.205 | 0.125 |
| L15H2 | 0.233 | 0.223 | 0.125 |
| L15H4 | 0.272 | 0.263 | 0.125 |
| L15H6 | 0.248 | 0.240 | 0.125 |
| L22H0 | 0.245 | 0.237 | 0.125 |
| L22H2 | 0.243 | 0.235 | 0.125 |
| L22H4 | 0.236 | 0.222 | 0.125 |
| L22H6 | 0.222 | 0.211 | 0.125 |
| L29H0 | 0.203 | 0.188 | 0.125 |
| L29H2 | 0.235 | 0.226 | 0.125 |
| L29H4 | 0.205 | 0.199 | 0.125 |
| L29H6 | 0.221 | 0.197 | 0.125 |

### Same-bin probability vs |Δ relative position| (periodic ⇒ RoPE sectors)

Median P(same bin) across 20 distance bins (near → far), per layer:

| layer | sparkline (near→far) | P@near | P@far |
|---|---|---:|---:|
| 2 | `█▆▄▅▄▃▂▂▂▁▂▂▁▂▁▁▁▁▁▁` | 0.016 | 0.009 |
| 8 | `█▃▃▂▂▂▂▂▂▁▁▁▁▁▁▁▁▁▁▁` | 0.027 | 0.009 |
| 15 | `█▄▃▃▂▂▂▁▁▁▁▁▁▁▁▁▁▁▁▁` | 0.030 | 0.009 |
| 22 | `█▃▃▂▂▂▁▁▁▁▁▁▁▁▁▁▁▂▁▁` | 0.025 | 0.009 |
| 29 | `█▄▄▃▃▂▂▃▂▂▂▁▂▁▁▁▁▁▂▁` | 0.019 | 0.009 |

## 2. Content / semantic residual

`semantic_gain = within-bin pre-RoPE cosine − position-AND-occupancy-matched random cosine`; positive ⇒ content structure BEYOND position. Random-label control ≈ 0.

| scope | within-bin cosine | pos+occ-matched cosine | semantic_gain | random-label control |
|---|---|---|---|---|
| overall | +0.7316 [+0.7289, +0.7340] | +0.7126 [+0.7092, +0.7157] | +0.0190 [+0.0180, +0.0199] | -0.0001 [-0.0001, -0.0000] |
| layer 2 | +0.7602 [+0.7588, +0.7618] | +0.7519 [+0.7505, +0.7534] | +0.0083 [+0.0080, +0.0086] | — |
| layer 8 | +0.7055 [+0.7018, +0.7090] | +0.6817 [+0.6773, +0.6861] | +0.0237 [+0.0226, +0.0248] | — |
| layer 15 | +0.6827 [+0.6773, +0.6874] | +0.6544 [+0.6482, +0.6599] | +0.0283 [+0.0270, +0.0296] | — |
| layer 22 | +0.7106 [+0.7059, +0.7149] | +0.6885 [+0.6825, +0.6939] | +0.0222 [+0.0207, +0.0238] | — |
| layer 29 | +0.7990 [+0.7959, +0.8019] | +0.7866 [+0.7829, +0.7900] | +0.0123 [+0.0115, +0.0132] | — |

- Token-identity: same-bin same-token rate +0.0130 [+0.0121, +0.0141] vs random +0.0082 [+0.0076, +0.0087].

## 3. Causal interventions — assignment stability (AMI vs primary I2)

Lower AMI ⇒ the intervention changed the grouping more. `semgain` shows whether the content residual survives. I5 (global offset) is a self-test: LSH with FIXED hyperplanes is NOT rotation-invariant, so I5<1 is expected and is not evidence either way.

| intervention | stability (AMI vs I2) | position AMI | semantic_gain |
|---|---|---|---|
| I0_pre_rope | +0.080 [+0.076, +0.083] | +0.041 [+0.038, +0.044] | +0.0269 [+0.0255, +0.0285] |
| I1_post_rope | +0.399 [+0.394, +0.405] | +0.114 [+0.112, +0.117] | +0.0152 [+0.0144, +0.0161] |
| I2_centred_post_rope | +1.000 [+1.000, +1.000] | +0.134 [+0.130, +0.138] | +0.0190 [+0.0180, +0.0199] |
| I3_permute_positions | +0.063 [+0.058, +0.068] | +0.025 [+0.023, +0.028] | +0.0175 [+0.0166, +0.0184] |
| I4_scale_positions | +0.082 [+0.078, +0.086] | +0.126 [+0.123, +0.130] | +0.0179 [+0.0171, +0.0188] |
| I5_global_offset | +0.130 [+0.127, +0.133] | +0.134 [+0.130, +0.138] | +0.0191 [+0.0182, +0.0200] |
| content_perm | +0.087 [+0.083, +0.090] | +0.095 [+0.093, +0.098] | +0.0004 [+0.0003, +0.0005] |

### Decisive contrast — position-permutation vs content-permutation

- **Position permutation (I3)**: stability +0.063 [+0.058, +0.068]; semantic_gain +0.0175 [+0.0166, +0.0184] (does content structure SURVIVE re-assigned positions?).
- **Content permutation**: stability +0.087 [+0.083, +0.090]; semantic_gain +0.0004 [+0.0003, +0.0005] (breaking token content should destroy the content residual).
- Reading: if semantic_gain survives I3 but collapses under content-permutation, there is content structure beyond position; if I3 collapses the grouping far more than content permutation, it is primarily positional.

## 4. Decision labels (per layer/head)

| head→ | H0 | H2 | H4 | H6 |
|---|---|---|---|---|
| L2 | POSITION-DOMINANT | POSITION-DOMINANT | POSITION-DOMINANT | POSITION-DOMINANT |
| L8 | POSITION-DOMINANT | MIXED | POSITION-DOMINANT | POSITION-DOMINANT |
| L15 | MIXED | MIXED | MIXED | MIXED |
| L22 | MIXED | MIXED | POSITION-DOMINANT | POSITION-DOMINANT |
| L29 | POSITION-DOMINANT | MIXED | POSITION-DOMINANT | POSITION-DOMINANT |

Label counts: POSITION-DOMINANT=12, MIXED=8.

## 5. Supported / unsupported conclusions

- **Position structure is real but partial.** SimBin bins share moderate AMI with relative-position bins (AMI16 +0.134 [+0.130, +0.138]); within-bin position variance is high (bins are NOT contiguous position blocks — see §1), consistent with RoPE inducing non-contiguous positional sectors (periodicity in §1 curve).
- **Content structure beyond position is small.** semantic_gain overall = +0.0190 [+0.0180, +0.0199] (CI excludes 0); it SURVIVES position permutation and collapses under content permutation. The effect is small in magnitude (~0.02 cosine), so 'content-driven' is a weak claim.
- **Not claimed:** semantic/topic membership (no sentence-segmentation or embedding probe run here — deferred; token-identity enrichment is negligible). Global-offset (I5) is a self-test only. Fixed-C k-means and sqrt(T)-bin estimands are not mixed.
- **Per §9:** labels are assigned per layer/head (§4); no single global label is used.

### Eval status
- No generation, no eval (`eval_scored=False`, `generation=False`). Eval remains locked.
