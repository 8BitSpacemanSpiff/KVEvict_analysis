# G1 remaining-prefill projected-attention DIAGNOSTIC (NOT the LU-KV oracle)

**SUPPLEMENTARY DIAGNOSTIC — superseded for the gate by the decode oracle.** The
second code review established this used the wrong future-query horizon
(remaining-prefill `k>j`, not a decode window `K_max=64`), so it is NOT the LU-KV
oracle. Retained as a mechanistic diagnostic. The gate uses the decode oracle
(`docs/G1_DECODE_ORACLE_FINDING.md`). **δ NOT frozen; eval NOT authorized.**

- Oracle: `oracle_sum` = LU-KV Eq. 4, `I_j = max_{k>j, in-prompt} A_{k,j}·‖v_j W_O^{(h)}‖`,
  REMAINING-PREFILL attention (not decode), W_O-projected value, GQA sum aggregation.
- Capture: `results/g1_capture/20260711T181514Z` (8 validation docs, disjoint from G0).
- Record: `results/g1_validation/20260711T181721Z/g1_delta_validation.json`.

## Result (fraction of no-grouping ceiling; mean over units; percentile CIs)

| budget | C | headroom = cluster − random | 95% CI | position − cluster | 95% CI |
|--------|---|----------------------------:|--------|-------------------:|--------|
| 12.5% | 8  | **−0.0372** | [−0.0523, −0.0232] | **+0.0259** | [+0.0134, +0.0396] |
| 12.5% | 16 | **−0.0497** | [−0.0656, −0.0339] | **+0.0349** | [+0.0216, +0.0486] |
| 12.5% | 32 | **−0.0571** | [−0.0738, −0.0405] | **+0.0371** | [+0.0240, +0.0507] |
| 25%   | 8  | **−0.0268** | [−0.0390, −0.0158] | **+0.0184** | [+0.0084, +0.0296] |
| 25%   | 16 | **−0.0361** | [−0.0494, −0.0230] | **+0.0254** | [+0.0142, +0.0374] |
| 25%   | 32 | **−0.0419** | [−0.0561, −0.0277] | **+0.0275** | [+0.0163, +0.0394] |

- **Cluster headroom CIs are entirely below zero in all 6 configs** — learned
  clusters robustly retain *less* true-oracle utility than occupancy-matched
  random partitions.
- **Position−cluster CIs are entirely above zero in all 6 configs** — equal-width
  position bins robustly beat learned clusters.
- Position beats cluster (G_PC>0) and cluster is below its OWN matched random
  (H_C<0). The cross-comparison position-vs-**cluster-matched** random is NOT the
  right control (position must be compared to its OWN matched random, H_P); that
  is added in the decode-oracle rerun. The earlier 'position ≥ random ≥ cluster'
  statement was unsupported and is withdrawn.

## Consequence

`headroom` (the GroupingRetention denominator, §4) is robustly negative, so
`δ = γ·headroom` cannot define a valid equivalence margin → §3.5.1 fallback: the
equivalence test is moot; `delta_frozen=false`, `eval_authorized=false`. The eval
command refuses to run.

## Reading (protocol §3.7)

Matches **"Position beats clusters → cluster geometry actively obscures a better
positional partition"** (position−cluster CI entirely positive) plus the
near-ceiling "grouping is a cheap tax" regime. Per reviewer #6, this is an
**interaction result under the frozen proportional-to-occupancy allocation
(§3.2)**: random spreads importance so per-group top-k ≈ global top-k; learned
clustering concentrates importance, which occupancy-proportional quotas under-fund
→ clusters fall below random and below position. It does **not** establish that
clusters contain no useful structure — the open question is Grouping × Allocation
× Selection.

## Robustness to the earlier bugs

The direction (clusters ≤ random; position ≥ cluster) was already present with the
Expected-Attention proxy, and it is **stronger and cleaner under the correct Eq. 4
oracle** (all CIs strictly exclude zero; classification is `negative_headroom`,
not the earlier buggy `near_zero`). The proxy run is preserved for comparison.

## Decision needed (do not score eval yet)

1. Confirm the oracle future-query horizon: we use all remaining-prefill queries
   `k>j`; the paper uses a decode window `K_max` (unspecified length). A bounded
   `future_window` is supported.
2. Given robust negative headroom: (a) pivot to the selector/allocation framing;
   (b) authorize a **descriptive** eval-split run (not an equivalence test) via a
   signed amendment; or (c) open the Grouping×Allocation study.
