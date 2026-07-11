# G0 result — geometry gate: PASS

**Run:** `results/g0_analysis/20260711T163642Z/` (decision `g0_decision.json`).
**Capture:** frozen `results/g0/20260711T162724Z` (20 docs, eager/bf16).
**Protocol:** FROZEN v1.3. **E0:** all_passed. **Backend:** eager (query-chunked 16k).

## Decision

| Criterion | Required | Observed | Pass |
|-----------|----------|----------|:----:|
| **P1** positive pairs (Δ_lh > 0) | ≥ 14 of 20 | **19** | ✅ |
| **P2** clustered-doc bootstrap 95% CI of aggregate median Δ | > 0 | **[0.462, 0.540]** (point 0.511) | ✅ |
| **P3** synthetic reproduction within positive set | ≥ 0.70 | **1.00** (19/19) | ✅ |
| **P4** layer coverage (median_h Δ_lh > 0) | ≥ 4 of 5 | **5 of 5** | ✅ |
| **OVERALL** | all | **PASS** | ✅ |

## Effect summary

- **Pre-RoPE AMI ≈ 0.01–0.02** (keys carry almost no position-bin structure) →
  **post-RoPE AMI ≈ 0.24–0.79**. ΔAMI per pair: min −0.011, median **0.511**, max 0.664.
- Only one non-positive pair: **(layer 29, head 6) Δ_lh = −0.011** (marginal).
- **Synthetic rotation reproduces the effect**: Δ_synth_lh > 0 for all 20 pairs
  (min 0.011, median 0.431) → the positive effect follows the *assigned* rotary
  positions, not token content.
- **Fixed-centroid reassignment** under synthetic position moves: mean **0.760**
  (range 0.56–0.92) — most keys change cluster when moved to a new position,
  consistent with position-driven assignment (reported diagnostic, §2.5).
- **Layer coverage**: positive median at every sampled depth (layer medians
  0.29 / 0.58 / 0.54 / 0.51 / 0.46 for layers 2/8/15/22/29).

Per-config values: `table_g0_1.csv`; gate summary: `table_g0_2.csv`;
per-(doc,layer,head,C,seed) AMIs: `metrics.jsonl`.

## What this does and does NOT establish (protocol §7)

A G0 pass says: **RoPE induces substantial position-aligned cluster structure in
key space.** It licenses continuing to **G1** — nothing more. It does **not**
show that clusters lack semantics, that position dominates semantics, that
positional structure causes eviction gains, or that clustering can be replaced by
position bins. Synthetic rotation is a geometric intervention, not a
trained-at-different-base counterfactual (§7.2).

## Next

G1 — the functional gate (§3): under an oracle selector, do position bins
reproduce the grouping utility of learned clusters? Requires the LU-KV
projected-value oracle wrapper and the frozen δ-margin validation runs before any
G1 evaluation data is scored (§3.5, handoff §13).
