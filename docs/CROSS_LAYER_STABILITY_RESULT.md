# Phase E — Cross-Layer Stability Result

Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study

- Stability capture: `results/stability_capture/20260712T113415Z` · oracle: `results/g1_longbench_capture/20260712T054705Z` · 32 docs · eval: **False** · generation: **False**.
- **Question:** do low-importance tokens undergo less representational change across depth? Primary metric **relative_update**, primary importance **max_head_oracle_max** (max over sampled KV heads of the projected-value-aware decode oracle), layers {2,8,15,22,29}.

## Verdict: **NOT_SUPPORTED**

- pooled E1 Spearman(importance, relative_update) = +0.0081 [-0.0088, +0.0243] (CI INCLUDES zero)
- layers with predicted (+) direction: **2/5**; survives position-match: False; sink/recent: False; key-norm control: False.

## E1 / E2 by layer — the association SIGN-FLIPS across depth

| layer | E1 Spearman(imp, relative_update) | E2 Spearman(imp, direction_change) | E1 partial \| key-norm | position-matched (low−high) |
|---|---|---|---|---|
| 2 | -0.0505 [-0.0653, -0.0357] | -0.0209 [-0.0393, -0.0030] | -0.0281 [-0.0408, -0.0151] | +0.0155 [+0.0116, +0.0193] |
| 8 | +0.1079 [+0.0835, +0.1321] | +0.1225 [+0.0984, +0.1466] | +0.1102 [+0.0867, +0.1337] | -0.0116 [-0.0140, -0.0093] |
| 15 | -0.1027 [-0.1246, -0.0796] | -0.0807 [-0.1070, -0.0530] | -0.0364 [-0.0549, -0.0178] | +0.0113 [+0.0096, +0.0130] |
| 22 | -0.1072 [-0.1469, -0.0668] | -0.0646 [-0.1030, -0.0260] | -0.1245 [-0.1524, -0.0962] | +0.0103 [+0.0071, +0.0133] |
| 29 | +0.1933 [+0.1510, +0.2351] | +0.1875 [+0.1473, +0.2272] | +0.0981 [+0.0579, +0.1402] | -0.0281 [-0.0324, -0.0240] |

The layer values alternate sign (e.g. L8 +0.11, L15 −0.10, L29 +0.19), so the pooled estimate is ~0. This is inconsistency across depth, not a stable effect in either direction.

## E1 pooled under sink/recent exclusions and strata

| condition | E1 pooled | | stratum | E1 pooled |
|---|---|---|---|---|
| all | +0.0081 [-0.0088, +0.0243] | 16k | +0.0080 [-0.0153, +0.0288] |
| ex_sink | +0.0080 [-0.0089, +0.0241] | 4k | +0.0083 [-0.0175, +0.0327] |
| ex_recent | +0.0078 [-0.0093, +0.0240] |  |  |
| ex_both | +0.0076 [-0.0094, +0.0239] |  |  |

## E3 / E4 — path-level metrics are a residual-NORM confound

| metric | Spearman vs aggregated importance |
|---|---|
| E3 cumulative_path_length (raw) | -0.1566 [-0.1901, -0.1198] |
| E3 normalized_path_length | +0.0342 [-0.0040, +0.0729] |
| E4 net_displacement (raw) | -0.1080 [-0.1403, -0.0757] |
| E4 −path_efficiency | +0.0551 [+0.0253, +0.0853] |

Raw cumulative path and net displacement correlate NEGATIVELY with importance (important tokens travel *less* in absolute terms — opposite of E3/E4 as written), but the effect **disappears once path length is normalized by input residual norm** (normalized_path +0.0342 [-0.0040, +0.0729], CI ~0). So the raw path association is a residual-norm artifact, not a genuine stability signal.

## E1 partial correlations (controlling for norm / position)

- E1_partial_rel_given_keynorm: +0.0039 [-0.0114, +0.0199]
- E1_partial_rel_given_norms_pos: -0.0097 [-0.0236, +0.0059]
- E1_posmatched: -0.0005 [-0.0023, +0.0011]

## Exploratory link to corrected F.1 (frozen AFTER the primary result; §9)

| layer | E1 (imp vs relative_update) | F.1 semantic residual (mean over heads) |
|---|---|---|
| 2 | -0.0505 | +0.0084 |
| 8 | +0.1079 | +0.0238 |
| 15 | -0.1027 | +0.0278 |
| 22 | -0.1072 | +0.0219 |
| 29 | +0.1933 | +0.0123 |

Spearman over the 5 sampled layers = -0.300 — **only 5 points; purely descriptive, no causal or depth-law claim** (residual update is shared across heads, so this is layer-level, not 20 independent units).

## Conclusions (per handoff §8, §13)

- **'Unimportant tokens change less' is NOT SUPPORTED.** The pooled importance↔relative-update association is ~0 with a CI spanning zero, the sign flips across depth (2/5 layers positive), and it fails position-matching, sink/recent exclusion, and the key-norm control.
- **The one sizeable path-level effect is a norm confound** (raw path ∝ −importance, but normalized path ~0).
- Per §13: **retain D / D.1 / F.1 as the geometry result; do NOT force a 'stable unimportant tokens' narrative.** The strongest standalone paper direction remains the geometry/mechanism analysis, not cross-layer stability.

### Eval status
- No generation, no eval (`eval_scored=False`, `generation=False`). Eval remains locked.
