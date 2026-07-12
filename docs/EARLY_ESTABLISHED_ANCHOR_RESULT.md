# Early-Established Anchor Status — Result

Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study

- Capture: `results/early_anchor_capture/20260712T134608Z` · oracle: `results/g1_longbench_capture/20260712T054705Z` · 32 docs · eval: **False** · generation: **False**.
- Co-primary **Euclidean** (radial) and **angular** (OpenLLaMA cosine-to-anchor replication) distance-from-anchor status; PRIMARY = context anchor.

## §8 Rank stability (adjacent-layer, median over KV heads)

- **Euclidean: MIXED** — median adjacent ρ = 0.706, min adjacent ρ = 0.040 (thresholds: SUPPORTED ≥0.70 & no pair <0.50).
- **Angular: MIXED** — median adjacent ρ = 0.867, min adjacent ρ = 0.212.

| adj pair (ℓ→ℓ+1) | Euclidean ρ | angular ρ |
|---|---|---|
| 0→1 | +0.040 [-0.005, +0.087] | +0.212 [+0.168, +0.257] |
| 1→2 | +0.096 [+0.061, +0.135] | +0.279 [+0.244, +0.319] |
| 2→3 | +0.056 [+0.018, +0.096] | +0.327 [+0.286, +0.373] |
| 3→4 | +0.519 [+0.495, +0.544] | +0.617 [+0.599, +0.639] |
| 4→5 | +0.505 [+0.481, +0.530] | +0.695 [+0.676, +0.716] |
| 5→6 | +0.502 [+0.481, +0.525] | +0.676 [+0.655, +0.700] |
| 6→7 | +0.640 [+0.622, +0.659] | +0.727 [+0.712, +0.744] |
| 7→8 | +0.681 [+0.671, +0.692] | +0.801 [+0.792, +0.811] |
| 8→9 | +0.756 [+0.745, +0.769] | +0.879 [+0.871, +0.888] |
| 9→10 | +0.736 [+0.724, +0.749] | +0.878 [+0.870, +0.887] |
| 10→11 | +0.695 [+0.679, +0.712] | +0.868 [+0.860, +0.876] |
| 11→12 | +0.740 [+0.730, +0.752] | +0.823 [+0.813, +0.834] |
| 12→13 | +0.471 [+0.448, +0.497] | +0.640 [+0.621, +0.661] |
| 13→14 | +0.868 [+0.863, +0.874] | +0.930 [+0.925, +0.935] |
| 14→15 | +0.762 [+0.753, +0.773] | +0.867 [+0.856, +0.878] |
| 15→16 | +0.791 [+0.781, +0.801] | +0.902 [+0.897, +0.908] |
| 16→17 | +0.784 [+0.774, +0.795] | +0.907 [+0.902, +0.913] |
| 17→18 | +0.651 [+0.633, +0.671] | +0.845 [+0.838, +0.853] |
| 18→19 | +0.677 [+0.653, +0.702] | +0.834 [+0.824, +0.845] |
| 19→20 | +0.778 [+0.770, +0.788] | +0.897 [+0.891, +0.904] |
| 20→21 | +0.690 [+0.677, +0.702] | +0.868 [+0.859, +0.876] |
| 21→22 | +0.703 [+0.691, +0.716] | +0.876 [+0.871, +0.881] |
| 22→23 | +0.874 [+0.867, +0.882] | +0.942 [+0.938, +0.946] |
| 23→24 | +0.856 [+0.843, +0.868] | +0.932 [+0.925, +0.938] |
| 24→25 | +0.746 [+0.730, +0.762] | +0.868 [+0.859, +0.877] |
| 25→26 | +0.764 [+0.748, +0.781] | +0.902 [+0.893, +0.910] |
| 26→27 | +0.829 [+0.818, +0.839] | +0.932 [+0.926, +0.937] |
| 27→28 | +0.749 [+0.732, +0.766] | +0.830 [+0.816, +0.842] |
| 28→29 | +0.684 [+0.653, +0.715] | +0.878 [+0.866, +0.888] |
| 29→30 | +0.706 [+0.681, +0.732] | +0.862 [+0.845, +0.875] |
| 30→31 | +0.726 [+0.710, +0.741] | +0.842 [+0.830, +0.852] |

## §9 Early-layer sufficiency (ρ(R_layer, importance_m); Δ_suff = ρ_0m − ρ_mm)

| m | ρ(R₀,I_m) mass | ρ(R_m,I_m) mass | Δ_suff mass | ρ(R₀,I_m) oracle | ρ(R_m,I_m) oracle | Δ_suff oracle |
|---|---|---|---|---|---|---|
| 15 | -0.068 [-0.083, -0.054] | +0.081 [+0.050, +0.113] | -0.149 [-0.178, -0.121] | -0.025 [-0.041, -0.009] | +0.062 [+0.024, +0.102] | -0.087 [-0.122, -0.052] |
| 22 | -0.065 [-0.082, -0.050] | +0.134 [+0.105, +0.165] | -0.199 [-0.232, -0.166] | -0.198 [-0.224, -0.173] | +0.160 [+0.128, +0.193] | -0.358 [-0.405, -0.312] |
| 29 | +0.071 [+0.055, +0.087] | +0.192 [+0.167, +0.218] | -0.121 [-0.145, -0.098] | +0.073 [+0.057, +0.090] | +0.202 [+0.175, +0.229] | -0.129 [-0.156, -0.100] |

> Oracle-based sufficiency is **PROVISIONAL**: UNAVAILABLE: G1 stored aggregated oracle only; needs a generation extension (per spec §10). Prefill odd/even mass stability used instead; oracle-based sufficiency reported PROVISIONALLY.

## §12 One-block absorption (controlled ρ(mass, toward-anchor movement | R, position))

- Euclidean pooled: +0.0178 [+0.0115, +0.0238]
- Angular pooled: -0.0042 [-0.0083, -0.0001]
- Positive ⇒ attention-associated inward movement; ~0 ⇒ no detectable absorption; negative ⇒ outward. Observational only.

## §10 Prefill received-mass split stability (odd vs even queries, opportunity-normalized)

- odd/even Spearman: +0.952 [+0.949, +0.954] (interpretable ≥0.80 / noisy 0.60–0.80 / do-not-use <0.60).
- Decode-oracle self-split gate: UNAVAILABLE: G1 stored aggregated oracle only; needs a generation extension (per spec §10). Prefill odd/even mass stability used instead; oracle-based sufficiency reported PROVISIONALLY.

## §11 Frequency / lexical association

- ρ(log-frequency, Euclidean status) pooled: -0.124 [-0.138, -0.111]; angular: -0.244 [-0.257, -0.232].
- ρ(status, importance): raw +0.096 [+0.077, +0.117]; | frequency +0.086 [+0.067, +0.107]; | frequency+position +0.073 [+0.054, +0.093].
- Held-out token-identity repeatability (predict a token id's status in held-out docs from its training-doc mean):

| layer | held-out Spearman | coverage | n_pred |
|---|---|---|---:|
| layer0 | +0.956 | 0.713 | 109785 |
| layer8 | +0.304 | 0.713 | 109785 |
| layer15 | +0.206 | 0.713 | 109785 |
| layer29 | +0.459 | 0.713 | 109785 |

## §13 Cone profile (exact mean pairwise cosine, mean over heads) & §14 middle-vs-edge

| layer | cone |
|---|---|
| 0 | +0.764 [+0.762, +0.767] |
| 4 | +0.813 [+0.811, +0.815] |
| 8 | +0.709 [+0.705, +0.712] |
| 12 | +0.766 [+0.762, +0.770] |
| 16 | +0.685 [+0.681, +0.688] |
| 20 | +0.684 [+0.679, +0.688] |
| 24 | +0.735 [+0.731, +0.739] |
| 28 | +0.727 [+0.723, +0.730] |

- Middle-vs-edge adjacent-stability contrast S_E = +0.4260 (pre-registered; positive ⇒ middle layers more stable).

## Conclusions — split verdict

- **Early-ESTABLISHED-and-carried-forward: NOT supported.** Rank stability is Euclidean **MIXED** / angular **MIXED**, but the instability is concentrated in the FIRST layers (adjacent ρ: 0→1 (+0.04), 1→2 (+0.10), 2→3 (+0.06)) — the status is REORGANIZED over layers 0–3, not fixed at layer 0. And Δ_suff is NEGATIVE for every deep layer (mass -0.20…-0.12): layer-0 status predicts deep importance WORSE than the same-layer status, i.e. establishment is deeper, not earliest.
- **Lexical, but transient.** **Layer-0 anchor status is strongly lexical but transient. It is substantially reorganized in layers 0–3, while a more stable and importance-relevant status appears deeper.** (Held-out token-identity repeatability at layer 0 = +0.96, decaying in middle layers.)
- **No evidence for received-attention absorption: received-attention mass does not predict one-block movement toward the anchor after starting-rank and position controls.** Controlled ρ ≈ 0 (Euclidean +0.018 [+0.011, +0.024], angular -0.004 [-0.008, -0.000]); the odd/even received-mass split gate is clean (+0.95 [+0.95, +0.95]).
- **Net:** the *lexical* claim holds only at layer 0 and does not carry forward; the *early-established* (layer-0 → carried-forward) claim is NOT supported; and there is no evidence for attention-driven absorption. The stable, importance-relevant status emerges deeper (middle-vs-edge stability contrast S_E = +0.43). **Decode-oracle sufficiency rows remain explicitly PROVISIONAL — the decode-query self-split gate (§10) is unavailable.**

### Eval status
- No generation, no eval (`eval_scored=False`, `generation=False`). Eval remains locked.
