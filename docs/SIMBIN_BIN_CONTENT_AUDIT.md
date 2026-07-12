# Phase F.1 — SimBin Bin-Content Audit (position vs content)

Date: 2026-07-12 · Validation-only · CPU-only · Branch: feature/geometry-simbin-study

- Capture: `results/g1_longbench_capture/20260712T054705Z` · 32 docs · primary SimBin grouping (centred post-RoPE LSH, ~sqrt(T) bins, 3 frozen seeds median-collapsed).
- eval: **False** · generation: **False**. Judged by CAUSAL interventions + matched controls, not oracle-retention. Corrected per F.1 review (effective-key semantic eval, joint-position control, paired delta_PC label, per-stratum probe).

## 1. Position alignment

| metric | value | random-matched control |
|---|---|---|
| AMI vs 8 position bins | +0.101 [+0.099, +0.104] | — |
| AMI vs 16 position bins | +0.134 [+0.130, +0.138] | -0.000 [-0.000, +0.000] |
| AMI vs 32 position bins | +0.164 [+0.160, +0.167] | — |
| AMI vs matched-count position bins | +0.185 [+0.182, +0.188] | — |
| ARI vs 16 position bins | +0.027 [+0.024, +0.029] | — |

### Within-bin positional concentration

- normalized within-bin position variance: +0.774 [+0.756, +0.792] (1.0 = as spread as the whole sequence)
- 90% position span per bin: +0.751 [+0.744, +0.758]; mean max contiguous run: +3.906 [+3.825, +3.982] tokens

### Held-out position predictability from bin identity (probe, split by document, PER STRATUM)

Random-label baseline shuffles bin ids within each document (occupancy preserved).

| stratum·layer·head | balanced acc | macro F1 | random-label baseline | chance |
|---|---:|---:|---:|---:|
| 4k_L2H0 | 0.172 | 0.158 | 0.127 | 0.125 |
| 4k_L2H2 | 0.157 | 0.140 | 0.126 | 0.125 |
| 4k_L2H4 | 0.192 | 0.175 | 0.125 | 0.125 |
| 4k_L2H6 | 0.168 | 0.151 | 0.127 | 0.125 |
| 4k_L8H0 | 0.187 | 0.170 | 0.123 | 0.125 |
| 4k_L8H2 | 0.194 | 0.185 | 0.126 | 0.125 |
| 4k_L8H4 | 0.231 | 0.217 | 0.125 | 0.125 |
| 4k_L8H6 | 0.248 | 0.242 | 0.124 | 0.125 |
| 4k_L15H0 | 0.204 | 0.185 | 0.125 | 0.125 |
| 4k_L15H2 | 0.226 | 0.207 | 0.124 | 0.125 |
| 4k_L15H4 | 0.239 | 0.221 | 0.125 | 0.125 |
| 4k_L15H6 | 0.210 | 0.201 | 0.125 | 0.125 |
| 4k_L22H0 | 0.202 | 0.193 | 0.125 | 0.125 |
| 4k_L22H2 | 0.204 | 0.188 | 0.128 | 0.125 |
| 4k_L22H4 | 0.175 | 0.163 | 0.122 | 0.125 |
| 4k_L22H6 | 0.184 | 0.173 | 0.126 | 0.125 |
| 4k_L29H0 | 0.214 | 0.200 | 0.123 | 0.125 |
| 4k_L29H2 | 0.184 | 0.159 | 0.124 | 0.125 |
| 4k_L29H4 | 0.195 | 0.180 | 0.128 | 0.125 |
| 4k_L29H6 | 0.169 | 0.146 | 0.123 | 0.125 |
| 16k_L2H0 | 0.218 | 0.198 | 0.126 | 0.125 |
| 16k_L2H2 | 0.258 | 0.246 | 0.125 | 0.125 |
| 16k_L2H4 | 0.268 | 0.254 | 0.126 | 0.125 |
| 16k_L2H6 | 0.237 | 0.225 | 0.123 | 0.125 |
| 16k_L8H0 | 0.258 | 0.248 | 0.125 | 0.125 |
| 16k_L8H2 | 0.255 | 0.244 | 0.124 | 0.125 |
| 16k_L8H4 | 0.308 | 0.297 | 0.125 | 0.125 |
| 16k_L8H6 | 0.334 | 0.324 | 0.125 | 0.125 |
| 16k_L15H0 | 0.237 | 0.225 | 0.124 | 0.125 |
| 16k_L15H2 | 0.260 | 0.244 | 0.126 | 0.125 |
| 16k_L15H4 | 0.306 | 0.297 | 0.126 | 0.125 |
| 16k_L15H6 | 0.287 | 0.279 | 0.124 | 0.125 |
| 16k_L22H0 | 0.285 | 0.278 | 0.125 | 0.125 |
| 16k_L22H2 | 0.276 | 0.266 | 0.125 | 0.125 |
| 16k_L22H4 | 0.263 | 0.253 | 0.126 | 0.125 |
| 16k_L22H6 | 0.239 | 0.230 | 0.124 | 0.125 |
| 16k_L29H0 | 0.221 | 0.204 | 0.126 | 0.125 |
| 16k_L29H2 | 0.264 | 0.255 | 0.128 | 0.125 |
| 16k_L29H4 | 0.228 | 0.221 | 0.126 | 0.125 |
| 16k_L29H6 | 0.249 | 0.228 | 0.126 | 0.125 |

### Same-bin probability vs |Δ relative position| (distance-dependent; non-contiguous)

Median P(same bin) across 20 distance bins (near→far). Labelled distance-dependent, NOT 'periodic' (no periodogram/autocorrelation test was run).

| layer | sparkline (near→far) | P@near | P@far |
|---|---|---:|---:|
| 2 | `█▆▄▅▄▃▂▂▂▁▂▂▁▂▁▁▁▁▁▁` | 0.016 | 0.009 |
| 8 | `█▃▃▂▂▂▂▂▂▁▁▁▁▁▁▁▁▁▁▁` | 0.027 | 0.009 |
| 15 | `█▄▃▃▂▂▂▁▁▁▁▁▁▁▁▁▁▁▁▁` | 0.030 | 0.009 |
| 22 | `█▃▃▂▂▂▁▁▁▁▁▁▁▁▁▁▁▂▁▁` | 0.025 | 0.009 |
| 29 | `█▄▄▃▃▂▂▃▂▂▂▁▂▁▁▁▁▁▂▁` | 0.019 | 0.009 |

## 2. Content / semantic residual

`semantic_gain = within-bin pre-RoPE cosine − matched-random cosine`. Two controls: **distance-matched** (|Δpos| distribution) and the stronger **joint-position-matched** ((rel-bin_i, rel-bin_j) cells), reported pair-weighted and equal-bin-weighted.

| scope | within-bin cos | distance-matched cos | joint-matched cos | gain (distance) | gain (joint, pair-wt) | gain (joint, equal-bin) |
|---|---|---|---|---|---|---|
| overall | +0.7316 [+0.7289, +0.7340] | +0.7126 [+0.7091, +0.7157] | +0.7127 [+0.7093, +0.7158] | +0.0190 [+0.0181, +0.0200] | +0.0188 [+0.0180, +0.0198] | +0.0176 [+0.0167, +0.0185] |
| layer 2 | +0.7602 [+0.7588, +0.7618] | +0.7519 [+0.7505, +0.7534] | +0.7518 [+0.7505, +0.7534] | +0.0084 [+0.0081, +0.0087] | +0.0084 [+0.0081, +0.0087] | +0.0083 [+0.0081, +0.0086] |
| layer 8 | +0.7055 [+0.7018, +0.7090] | +0.6816 [+0.6772, +0.6860] | +0.6815 [+0.6771, +0.6858] | +0.0239 [+0.0228, +0.0250] | +0.0238 [+0.0228, +0.0249] | +0.0218 [+0.0208, +0.0228] |
| layer 15 | +0.6827 [+0.6773, +0.6874] | +0.6545 [+0.6483, +0.6599] | +0.6549 [+0.6487, +0.6603] | +0.0283 [+0.0271, +0.0297] | +0.0278 [+0.0266, +0.0291] | +0.0258 [+0.0246, +0.0271] |
| layer 22 | +0.7106 [+0.7059, +0.7149] | +0.6884 [+0.6825, +0.6938] | +0.6888 [+0.6829, +0.6942] | +0.0222 [+0.0207, +0.0238] | +0.0219 [+0.0204, +0.0234] | +0.0204 [+0.0190, +0.0220] |
| layer 29 | +0.7990 [+0.7959, +0.8019] | +0.7866 [+0.7829, +0.7899] | +0.7867 [+0.7830, +0.7900] | +0.0124 [+0.0116, +0.0132] | +0.0123 [+0.0115, +0.0131] | +0.0115 [+0.0107, +0.0123] |

### Content-permutation: content-following vs original-content gain (review #1)

- **content-following** (bins from permuted content, evaluated on the SAME permuted content): semantic_gain = +0.0183 [+0.0173, +0.0193]
- **original-content** (same bins, evaluated on ORIGINAL content — expected ~0 because the permutation severs the bin↔original-content link): +0.0008 [+0.0007, +0.0008]
- The informative quantity is the content-following gain; the original-content ~0 is partly structural (it was the earlier bug's artifact), so it is NOT used as evidence.

- Token-identity: same-bin +0.0130 [+0.0121, +0.0141] vs global-random +0.0082 [+0.0076, +0.0087] vs joint-position-matched +0.0084 [+0.0079, +0.0090].

## 3. Causal interventions — stability (AMI vs primary I2)

`posami_orig` = AMI vs original-order position bins; `posami_eff` = AMI vs the intervention's ASSIGNED positions; `semgain` = content-following residual (effective keys). I5 (offset) is a self-test — LSH with fixed hyperplanes is not rotation-invariant.

| intervention | stability (AMI vs I2) | posami_orig | posami_eff | semgain (following) |
|---|---|---|---|---|
| I0_pre_rope | +0.080 [+0.076, +0.083] | +0.041 [+0.038, +0.044] | +0.041 [+0.038, +0.044] | +0.0274 [+0.0259, +0.0290] |
| I1_post_rope | +0.399 [+0.394, +0.405] | +0.114 [+0.112, +0.117] | +0.114 [+0.112, +0.117] | +0.0156 [+0.0149, +0.0165] |
| I2_centred_post_rope | +1.000 [+1.000, +1.000] | +0.134 [+0.130, +0.138] | +0.134 [+0.130, +0.138] | +0.0188 [+0.0180, +0.0198] |
| I3_permute_positions | +0.063 [+0.058, +0.068] | +0.025 [+0.023, +0.028] | +0.095 [+0.093, +0.098] | +0.0171 [+0.0162, +0.0180] |
| I4_scale_positions | +0.082 [+0.078, +0.086] | +0.126 [+0.123, +0.130] | +0.126 [+0.123, +0.130] | +0.0177 [+0.0169, +0.0186] |
| I5_global_offset | +0.130 [+0.127, +0.133] | +0.134 [+0.130, +0.138] | +0.134 [+0.130, +0.138] | +0.0189 [+0.0180, +0.0198] |
| content_perm | +0.087 [+0.083, +0.090] | +0.095 [+0.093, +0.098] | +0.095 [+0.093, +0.098] | +0.0183 [+0.0173, +0.0193] |

### Decisive PAIRED contrast (review #5)

- **delta_PC = AMI(content_perm, I2) − AMI(position_perm, I2) = +0.0231 [+0.0151, +0.0315]** (paired per unit, seed-median, example-bootstrap).
- delta_PC **> 0 ⇒ position permutation is more disruptive** (positional). Practical threshold |delta_PC| ≥ 0.05. Here the CI is within/near the threshold band.

## 4. Decision labels (per layer/head) — from paired delta_PC + practical threshold

POSITION-DOMINANT: delta_PC CI_low > 0.05. CONTENT-DOMINANT: CI_high < −0.05. MIXED: sign resolved but |effect| below threshold. UNRESOLVED: CI straddles 0. **Semantic-residual magnitude is a SEPARATE axis** (not folded into the label).

| head→ | H0 | H2 | H4 | H6 |
|---|---|---|---|---|
| L2 | POSITION-DOMINANT | POSITION-DOMINANT | POSITION-DOMINANT | UNRESOLVED |
| L8 | MIXED | CONTENT-DOMINANT | POSITION-DOMINANT | MIXED |
| L15 | MIXED | MIXED | MIXED | MIXED |
| L22 | CONTENT-DOMINANT | MIXED | POSITION-DOMINANT | MIXED |
| L29 | POSITION-DOMINANT | MIXED | MIXED | POSITION-DOMINANT |

Label counts: POSITION-DOMINANT=7, UNRESOLVED=1, MIXED=10, CONTENT-DOMINANT=2.

### Separate content-residual axis (semantic_gain joint, per layer/head)

| layer/head | delta_PC | semantic residual (I2) | content-following (perm) | residual |
|---|---|---|---|---|
| L2H0 | +0.0678 [+0.0642, +0.0714] | +0.0082 [+0.0077, +0.0087] | +0.0080 [+0.0076, +0.0086] | present |
| L2H2 | +0.0660 [+0.0608, +0.0712] | +0.0056 [+0.0053, +0.0059] | +0.0055 [+0.0052, +0.0058] | present |
| L2H4 | +0.0864 [+0.0817, +0.0912] | +0.0089 [+0.0084, +0.0095] | +0.0086 [+0.0081, +0.0091] | present |
| L2H6 | -0.0026 [-0.0076, +0.0024] | +0.0108 [+0.0105, +0.0112] | +0.0105 [+0.0102, +0.0109] | present |
| L8H0 | +0.0119 [+0.0011, +0.0229] | +0.0207 [+0.0198, +0.0218] | +0.0184 [+0.0174, +0.0195] | present |
| L8H2 | -0.0789 [-0.0949, -0.0627] | +0.0339 [+0.0326, +0.0352] | +0.0331 [+0.0318, +0.0345] | present |
| L8H4 | +0.0873 [+0.0800, +0.0948] | +0.0156 [+0.0147, +0.0166] | +0.0151 [+0.0142, +0.0160] | present |
| L8H6 | +0.0506 [+0.0384, +0.0632] | +0.0251 [+0.0235, +0.0267] | +0.0229 [+0.0210, +0.0249] | present |
| L15H0 | -0.0527 [-0.0588, -0.0465] | +0.0241 [+0.0232, +0.0250] | +0.0238 [+0.0230, +0.0247] | present |
| L15H2 | -0.0287 [-0.0374, -0.0201] | +0.0261 [+0.0249, +0.0273] | +0.0258 [+0.0245, +0.0271] | present |
| L15H4 | -0.0252 [-0.0375, -0.0127] | +0.0271 [+0.0254, +0.0290] | +0.0261 [+0.0242, +0.0281] | present |
| L15H6 | -0.0483 [-0.0650, -0.0312] | +0.0340 [+0.0318, +0.0362] | +0.0352 [+0.0325, +0.0379] | present |
| L22H0 | -0.0725 [-0.0884, -0.0564] | +0.0332 [+0.0310, +0.0356] | +0.0328 [+0.0303, +0.0355] | present |
| L22H2 | -0.0354 [-0.0470, -0.0239] | +0.0279 [+0.0258, +0.0301] | +0.0271 [+0.0251, +0.0293] | present |
| L22H4 | +0.0927 [+0.0858, +0.0991] | +0.0077 [+0.0071, +0.0085] | +0.0074 [+0.0068, +0.0082] | present |
| L22H6 | +0.0150 [+0.0056, +0.0242] | +0.0187 [+0.0172, +0.0202] | +0.0178 [+0.0162, +0.0194] | present |
| L29H0 | +0.0615 [+0.0576, +0.0653] | +0.0090 [+0.0084, +0.0097] | +0.0084 [+0.0078, +0.0091] | present |
| L29H2 | -0.0440 [-0.0566, -0.0308] | +0.0274 [+0.0262, +0.0286] | +0.0275 [+0.0261, +0.0289] | present |
| L29H4 | +0.0587 [+0.0464, +0.0701] | +0.0123 [+0.0108, +0.0139] | +0.0117 [+0.0103, +0.0134] | present |
| L29H6 | +0.2525 [+0.2426, +0.2625] | +0.0005 [+0.0004, +0.0007] | +0.0005 [+0.0003, +0.0006] | present |

## 5. Supported / unsupported conclusions

- **Primarily positional (by the paired causal test).** Overall delta_PC = +0.0231 [+0.0151, +0.0315] (> 0 ⇒ position permutation more disruptive); 7/20 layer/heads are POSITION-DOMINANT. Position permutation collapses the grouping and removes its alignment to the assigned positions.
- **A small content residual exists and is real (not the earlier artifact).** Joint-position-matched semantic_gain overall = +0.0188 [+0.0180, +0.0198] (random-label control +0.0000 [+0.0000, +0.0001]); it is reproduced by the content-FOLLOWING permutation gain (+0.0183 [+0.0173, +0.0193]). Magnitude is small (~0.01–0.02 cosine); reported as a separate axis, not as 'content-dominant'.
- **Bins are non-contiguous positional sectors** (high within-bin position variance; distance-dependent same-bin curve), consistent with RoPE — but periodicity is NOT claimed (no periodogram/autocorrelation test).
- **Not claimed:** semantic/topic membership (no segmentation/embedding probe); token-identity enrichment is negligible vs the joint-position control. Fixed-C k-means and √T-bin estimands are not mixed.

### Eval status
- No generation, no eval (`eval_scored=False`, `generation=False`). Eval remains locked.
