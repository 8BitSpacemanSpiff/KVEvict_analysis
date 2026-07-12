# Phase D — Anisotropy × Importance Result

Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study

- Capture: `results/g1_longbench_capture/20260712T054705Z` · importance: `oracle_sum` (decode oracle) · docs: 32 · eval scored: **False**
- Key spaces: pre/post-RoPE × raw/centred (pre-RoPE reconstructed offline). 'Centred concentration' = low-dimensional concentration, NOT a cone claim.

## A1 — Global anisotropy / concentration per key space (mean over units, 95% CI)

| metric | pre_raw | post_raw | pre_centered | post_centered |
|---|---|---|---|---|
| mean_resultant_length | +0.841 [+0.839, +0.843] | +0.687 [+0.682, +0.692] | +0.024 [+0.023, +0.024] | +0.010 [+0.010, +0.011] |
| mean_pairwise_cosine | +0.709 [+0.706, +0.712] | +0.476 [+0.469, +0.483] | +0.001 [+0.000, +0.001] | +0.000 [+0.000, +0.001] |
| mean_axis_alignment | +0.841 [+0.838, +0.843] | +0.687 [+0.682, +0.692] | +0.000 [+0.000, +0.001] | -0.000 [-0.000, +0.000] |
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
| distance_to_mean | -0.211 [-0.224, -0.197] | － | +1.015 [+0.952, +1.073] | +0.748 [+0.713, +0.784] |
| axis_alignment | -0.285 [-0.314, -0.258] | － | +0.036 [+0.032, +0.039] | +0.017 [+0.016, +0.019] |
| key_norm | -0.396 [-0.414, -0.377] | － | +2.573 [+2.452, +2.693] | +1.613 [+1.550, +1.679] |
| raw_margin | -0.094 [-0.099, -0.088] | － | +0.069 [+0.064, +0.073] | +0.052 [+0.050, +0.054] |
| normalized_margin | +0.005 [+0.002, +0.008] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |
| minimum_margin | +0.002 [+0.000, +0.003] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |

### Condition: ex_recent

| metric | Spearman ρ | sign | quintile(low−high) | posn-matched(low−high) |
|---|---|---|---|---|
| distance_to_mean | -0.218 [-0.231, -0.203] | － | +1.041 [+0.977, +1.101] | +0.747 [+0.709, +0.785] |
| axis_alignment | -0.280 [-0.308, -0.253] | － | +0.035 [+0.032, +0.038] | +0.017 [+0.016, +0.019] |
| key_norm | -0.398 [-0.416, -0.380] | － | +2.590 [+2.466, +2.712] | +1.614 [+1.550, +1.679] |
| raw_margin | -0.097 [-0.102, -0.091] | － | +0.070 [+0.066, +0.074] | +0.052 [+0.049, +0.054] |
| normalized_margin | +0.005 [+0.002, +0.008] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] |
| minimum_margin | +0.001 [+0.000, +0.003] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |

### Condition: ex_both

| metric | Spearman ρ | sign | quintile(low−high) | posn-matched(low−high) |
|---|---|---|---|---|
| distance_to_mean | -0.218 [-0.231, -0.203] | － | +1.041 [+0.977, +1.101] | +0.748 [+0.711, +0.786] |
| axis_alignment | -0.280 [-0.308, -0.252] | － | +0.035 [+0.031, +0.038] | +0.017 [+0.016, +0.019] |
| key_norm | -0.398 [-0.416, -0.379] | － | +2.583 [+2.459, +2.705] | +1.612 [+1.549, +1.678] |
| raw_margin | -0.097 [-0.102, -0.091] | － | +0.070 [+0.066, +0.074] | +0.052 [+0.049, +0.054] |
| normalized_margin | +0.005 [+0.002, +0.008] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] |
| minimum_margin | +0.001 [+0.000, +0.003] | ＋ | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] |

## Headline finding

**Important tokens are geometrically central; unimportant tokens are outliers.** Oracle importance correlates NEGATIVELY with distance-to-mean (ρ=-0.211 [-0.224, -0.197]) and with key norm (ρ=-0.396 [-0.414, -0.378]): higher-importance context tokens sit CLOSER to the post-RoPE mean with SMALLER norm, while low-importance tokens are far-from-mean, high-norm outliers. The effect survives relative-position matching (see position-matched columns) and sink/recent exclusion (`ex_both`), so it is not a position or sink artifact.

**Mechanistic implication for KeyDiff.** Global KeyDiff retains the MOST distinctive keys (largest distance from the mean/anchor). Since distinctiveness is negatively related to true decode-oracle importance here, KeyDiff preferentially keeps the LESS important tokens — a concrete reason a mean-centred angular method with distributed recency can beat it. (Tested further in Phases F–G; not asserted as the sole cause.)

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

### Eval status
- No eval data loaded or scored (`eval_scored=False`). Eval remains locked.
