# Phase D — Anisotropy × Importance Result

Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study

- Capture: `results/g1_longbench_capture/20260712T054705Z` · importance: `oracle_sum` (decode oracle) · docs: 32 · eval scored: **False**
- Key spaces: pre/post-RoPE × raw/centred (pre-RoPE reconstructed offline). 'Centred concentration' = low-dimensional concentration, NOT a cone claim.

## A1 — Global anisotropy / concentration per key space (mean over units, 95% CI)

| metric | pre_raw | post_raw | pre_centered | post_centered |
|---|---|---|---|---|
| mean_resultant_length | +0.841 [+0.839, +0.843] | +0.687 [+0.682, +0.692] | +0.024 [+0.023, +0.024] | +0.010 [+0.010, +0.011] |
| mean_pairwise_cosine | +0.709 [+0.706, +0.712] | +0.476 [+0.469, +0.483] | +0.001 [+0.000, +0.001] | +0.000 [+0.000, +0.001] |
| mean_axis_alignment | +0.841 [+0.838, +0.843] | +0.687 [+0.682, +0.692] | NA | NA |
| uncentered_top1 | +0.718 [+0.714, +0.721] | +0.480 [+0.473, +0.487] | +0.119 [+0.116, +0.122] | +0.066 [+0.064, +0.068] |
| uncentered_effective_rank | +5.767 [+5.682, +5.867] | +19.954 [+19.269, +20.664] | +49.009 [+48.191, +49.790] | +76.184 [+75.462, +76.926] |
| centered_top1 | +0.119 [+0.116, +0.122] | +0.066 [+0.064, +0.068] | +0.119 [+0.116, +0.122] | +0.066 [+0.064, +0.068] |
| centered_effective_rank | +49.009 [+48.191, +49.790] | +76.184 [+75.462, +76.926] | +49.009 [+48.191, +49.790] | +76.184 [+75.462, +76.926] |

### RoPE effect on anisotropy (post_raw − pre_raw, clustered bootstrap)

| metric | post − pre | sign |
|---|---|---|
| mean_resultant_length | -0.154 [-0.159, -0.148] | － |
| mean_pairwise_cosine | -0.233 [-0.242, -0.225] | － |
| uncentered_top1 | -0.238 [-0.246, -0.230] | － |
| uncentered_effective_rank | +14.187 [+13.508, +14.877] | ＋ |
| centered_top1 | -0.053 [-0.056, -0.050] | － |
| centered_effective_rank | +27.175 [+26.574, +27.833] | ＋ |

### Mean resultant length by layer

| layer | pre_raw | post_raw | pre_centered | post_centered |
|---|---|---|---|---|
| 2 | 0.867 | 0.709 | 0.027 | 0.008 |
| 8 | 0.822 | 0.642 | 0.021 | 0.014 |
| 15 | 0.804 | 0.663 | 0.015 | 0.010 |
| 22 | 0.826 | 0.676 | 0.021 | 0.011 |
| 29 | 0.884 | 0.745 | 0.034 | 0.010 |

## A2–A5 — Importance × geometry (Spearman ρ of metric vs oracle importance)

Spearman over each unit, mean across units with example-clustered bootstrap 95% CI. Negative ρ ⇒ the metric is smaller for high-importance tokens. Post-RoPE space.

### Condition: all

| metric | Spearman ρ | sign | quintile(low−high) | posn-matched(low−high) |
|---|---|---|---|---|
| distance_to_mean | -0.211 [-0.224, -0.197] | － | +1.015 [+0.952, +1.073] | +0.748 [+0.712, +0.784] |
| axis_alignment | -0.286 [-0.314, -0.258] | － | +0.036 [+0.032, +0.039] | +0.017 [+0.016, +0.019] |
| key_norm | -0.396 [-0.414, -0.378] | － | +2.580 [+2.459, +2.700] | +1.615 [+1.552, +1.680] |
| raw_margin | -0.094 [-0.100, -0.088] | － | +0.069 [+0.064, +0.073] | +0.052 [+0.050, +0.054] |
| normalized_margin | +0.005 [+0.002, +0.008] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |
| minimum_margin | +0.002 [+0.000, +0.003] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |

### Condition: ex_sink

| metric | Spearman ρ | sign | quintile(low−high) | posn-matched(low−high) |
|---|---|---|---|---|
| distance_to_mean | -0.211 [-0.224, -0.197] | － | +1.015 [+0.952, +1.073] | +0.749 [+0.713, +0.785] |
| axis_alignment | -0.285 [-0.314, -0.258] | － | +0.036 [+0.032, +0.039] | +0.017 [+0.016, +0.019] |
| key_norm | -0.396 [-0.414, -0.377] | － | +2.573 [+2.452, +2.693] | +1.613 [+1.550, +1.678] |
| raw_margin | -0.094 [-0.099, -0.088] | － | +0.069 [+0.064, +0.073] | +0.052 [+0.050, +0.054] |
| normalized_margin | +0.005 [+0.002, +0.008] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |
| minimum_margin | +0.002 [+0.000, +0.003] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |

### Condition: ex_recent

| metric | Spearman ρ | sign | quintile(low−high) | posn-matched(low−high) |
|---|---|---|---|---|
| distance_to_mean | -0.218 [-0.231, -0.203] | － | +1.041 [+0.977, +1.101] | +0.750 [+0.713, +0.787] |
| axis_alignment | -0.280 [-0.308, -0.253] | － | +0.035 [+0.032, +0.038] | +0.017 [+0.016, +0.019] |
| key_norm | -0.398 [-0.416, -0.380] | － | +2.590 [+2.466, +2.712] | +1.611 [+1.548, +1.677] |
| raw_margin | -0.097 [-0.102, -0.091] | － | +0.070 [+0.066, +0.074] | +0.052 [+0.050, +0.054] |
| normalized_margin | +0.005 [+0.002, +0.008] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |
| minimum_margin | +0.001 [+0.000, +0.003] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |

### Condition: ex_both

| metric | Spearman ρ | sign | quintile(low−high) | posn-matched(low−high) |
|---|---|---|---|---|
| distance_to_mean | -0.218 [-0.231, -0.203] | － | +1.041 [+0.977, +1.101] | +0.750 [+0.714, +0.787] |
| axis_alignment | -0.280 [-0.308, -0.252] | － | +0.035 [+0.031, +0.038] | +0.017 [+0.016, +0.018] |
| key_norm | -0.398 [-0.416, -0.379] | － | +2.583 [+2.459, +2.705] | +1.609 [+1.546, +1.675] |
| raw_margin | -0.097 [-0.102, -0.091] | － | +0.070 [+0.066, +0.074] | +0.052 [+0.050, +0.054] |
| normalized_margin | +0.005 [+0.002, +0.008] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |
| minimum_margin | +0.001 [+0.000, +0.003] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |

## Headline finding (radial vs angular — see Phase D.1 for the KeyDiff verdict)

Two DISTINCT geometric axes relate to oracle importance, and they must not be conflated (this reconciliation is Phase D.1):

- **Radial (magnitude):** importance ∝ −key-norm (ρ=-0.396 [-0.414, -0.378]) and −Euclidean distance-to-mean (ρ=-0.211 [-0.224, -0.197]). Important tokens are small-norm and central. Partial correlations (D.1) show **key norm has the largest absolute partial correlation among the three tested geometric variables** (partial ρ≈−0.12), though the radial predictors are collinear (see D.1 collinearity diagnostics); Euclidean distance adds ~nothing beyond norm.
- **Angular (direction / cosine):** importance ∝ −axis-alignment (ρ=-0.286 [-0.314, -0.258]) — important tokens point in more distinctive directions. This is the axis KeyDiff uses.

> **RETRACTION.** A previous version of this doc claimed "KeyDiff keeps the less-important outliers." That was drawn from the RADIAL Euclidean/distance metric and does NOT describe KeyDiff, which ranks by ANGULAR cosine dissimilarity. The exact KeyDiff score is reconciled in Phase D.1 below: it in fact **agrees weakly-positively** with importance (ρ≈+0.28). No causal KeyDiff-vs-SimBin claim is made here; that is deferred to Phases F–G.

## Hypothesis verdicts

- **A1 — post-RoPE more anisotropic than pre-RoPE:** post−pre MRL = -0.154 [-0.159, -0.148]. NOT supported (RoPE reduces raw-key directional concentration).
- **A2 — low-importance tokens closer to the post-RoPE mean:** ρ(distance_to_mean, importance) = -0.211 [-0.224, -0.197]. Supported only if ρ>0 (distance grows with importance); observed ρ<0 ⇒ low-importance are FARTHER (A2 reversed).
- **A3 — low-importance tokens more axis-aligned:** ρ(axis_alignment, importance) = -0.286 [-0.314, -0.258]. Supported if ρ<0 (alignment higher for low importance). Position-matched: +0.017 [+0.016, +0.019].
- **A4 — low-importance smaller centred residual norm:** identical to distance_to_mean (‖k−μ‖); ρ = -0.211 [-0.224, -0.197] (see A2).
- **A5 — low-importance smaller hyperplane margins (less stable hashing):** ρ(raw_margin)=-0.094 [-0.100, -0.088], ρ(normalized_margin)=+0.005 [+0.002, +0.008]. Supported if ρ>0 (smaller margins for low importance).
- **A6 — mean subtraction removes a shared nuisance while retaining structure:** centred effective rank rises vs uncentred (post: uncentred +19.954 [+19.269, +20.664] → centred +76.184 [+75.462, +76.926]); the shared mean carries most uncentred concentration (do NOT equate with removing RoPE).

### Robustness
- Sink/recent sensitivity: compare `all` vs `ex_both` conditions above; an effect that vanishes under `ex_both` is a sink/recent artifact.
- distance_to_mean ρ: all=-0.211 [-0.224, -0.197], ex_both=-0.218 [-0.231, -0.203].

## Phase D.1 — KeyDiff angular vs radial reconciliation

Separates KeyDiff's ANGULAR cosine score from RADIAL magnitude metrics, and asks whether the EXACT KeyDiff score agrees or disagrees with the decode oracle. (32 docs, example-clustered bootstrap 95% CI.)

**Rank-equivalence (handoff D.1 §4):** pairwise KeyDiff `−Σ_j cos(k_i,k_j)` and normalized-anchor `−cos(k_i, mean_j normalize(k_j))` are rank-identical (min ρ = 1.0000); the raw-anchor approximation is near-identical (min ρ = 0.9932). The efficient normalized-anchor score is exact for ranking.

### corr(metric, importance) — KeyDiff score POSITIVE ⇒ keeps important (AGREES)

| metric | vs oracle_sum | vs oracle_max | family |
|---|---|---|---|
| pairwise_objective_score | +0.278 [+0.251, +0.306] | +0.273 [+0.245, +0.300] | angular (pairwise objective) |
| normalized_anchor_exact_objective | +0.278 [+0.251, +0.306] | +0.273 [+0.245, +0.300] | angular (exact upstream KeyDiff) |
| raw_anchor_paper_evaluated_variant | +0.286 [+0.258, +0.314] | +0.280 [+0.253, +0.307] | angular (paper raw-mean variant) |
| isolated_block_anchor_keydiff | +0.251 [+0.240, +0.263] | +0.245 [+0.234, +0.257] | angular (isolated 128-blocks) |
| euclidean_residual | -0.211 [-0.224, -0.197] | -0.194 [-0.207, -0.180] | radial |
| key_norm | -0.396 [-0.414, -0.378] | -0.374 [-0.392, -0.355] | radial |

### Partial correlations vs oracle_sum (separating the axes, handoff D.1 §7)

| held-out signal | partial ρ | independent? |
|---|---|---|
| angular KeyDiff \| (Euclidean, norm) | +0.089 [+0.076, +0.103] | yes (+) |
| Euclidean distance \| (angular, norm) | +0.008 [+0.000, +0.014] | ~none |
| key norm \| (angular, Euclidean) | -0.115 [-0.124, -0.104] | yes (−, strongest) |

### Collinearity diagnostics for the three partial-correlation predictors

Rank-based, mean over units (predictors: angular = normalized_anchor_exact_objective, euclidean_residual, key_norm).

| predictor pair | mean Spearman | | predictor | mean VIF |
|---|---|---|---|---|
| angular–euclidean | +0.373 | | angular | 7.09 |
| angular–key_norm | -0.172 | | euclidean | 22.43 |
| euclidean–key_norm | +0.805 | | key_norm | 19.23 |

Condition number of the rank-correlation design: mean 9.34, max 18.64.

### Corrected reading (no causal claim)

- The **exact KeyDiff score AGREES weakly-positively** with decode-oracle importance (normalized-anchor ρ = +0.278 [+0.251, +0.306]; isolated-block B=128 ρ = +0.251 [+0.240, +0.263]). KeyDiff keeps the (weakly) more important tokens; it does NOT preferentially keep the less-important ones.
- Among the three tested geometric variables, **key norm has the largest absolute partial correlation** with importance (partial ρ = -0.115 [-0.124, -0.104], small norm ⇒ important); angular distinctiveness adds a weak independent positive signal (+0.089 [+0.076, +0.103]); Euclidean distance adds ~nothing once norm is controlled. The gap in magnitudes |partial_norm| − |partial_angular| = +0.017 [+0.004, +0.029] (example-clustered bootstrap). Interpret alongside the collinearity diagnostics above (radial predictors are correlated).
- **Observation (hypothesis for F–G, not a causal claim):** KeyDiff normalizes keys and is therefore blind to key norm — the variable with the largest partial correlation here. Whether preserving radial/recency information explains any SimBin-style advantage is tested offline in Phases F–G, not asserted here.
- **Isolated-block statistic (anchor-scope diagnostic ONLY), NOT a trajectory.** The B=128 row (ρ = +0.251 [+0.240, +0.263]) uses an INDEPENDENT anchor within each contiguous 128-token slice. Operational blockwise KeyDiff (kvpress BlockPress) instead scores `current_retained_cache + incoming_block` together, evicts, and carries the surviving cache forward — its anchor is over the survivors, not a fresh isolated slice. This row is retained solely to show how the anchor SCOPE (global vs 128-local) shifts the importance association; it is NOT an approximation of the upstream trajectory.
- **Not yet done (handoff D.1 §6a-c, exact §8):** correlations with the SEPARATE importance components — max future attention, summed future attention, projected-value norm — need a small decode-oracle *component* capture (only the combined A×‖vW_O‖ oracle, sum+max, is stored); and the exact upstream BlockPress eviction trajectory (distinct from the isolated-block statistic above).

### Eval status
- No eval data loaded or scored (`eval_scored=False`). Eval remains locked.
