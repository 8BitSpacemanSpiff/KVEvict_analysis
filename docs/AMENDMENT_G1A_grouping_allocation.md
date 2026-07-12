# Amendment G1A — Grouping × Allocation

Protocol: v1.3 · Parent: docs/AMENDMENT_G1_longbench.md · Status: pre-registered
Date: 2026-07-12 · Branch: feature/g1-grouping-allocation

## Motivation

Canonical G1 (docs/G1_LONGBENCH_RESULT.md) found that both learned spherical-k-means
clusters and equal-width relative-position bins *lose* oracle utility relative to
their occupancy-matched random partitions, under **occupancy-proportional** slot
allocation (H_C < 0 and H_P < 0, CIs below 0, all six budget×C configs). Position
bins and learned clusters are approximately tied (G_PC ≈ 0). This was reproduced
bit-exactly on the new VM (docs/NEW_VM_G1_REPLICATION_REPORT.md).

## Question

Is the loss caused by **structured grouping itself**, or by **allocating slots by
group occupancy** rather than by where oracle utility actually concentrates?

## Frozen data

Exactly the recovered version of the same 32 LongBench **validation** examples and
the canonical decode-oracle tensors:
`results/g1_longbench_capture/20260712T054705Z` (bit-exact to the canonical
`20260711T203258Z`; see NEW_VM_CAPTURE_RECOVERY_REPORT.md). Importance key:
`oracle_sum` (true LU-KV decode oracle, sum primary).

## No eval

No eval or eval_v2 examples may be loaded, captured, or scored. This amendment is
**validation-only** and requires **no new model forward pass** (allocation study is
CPU-only over the recovered tensors).

## Groupings (protocol §3.1)

1. Learned spherical-k-means clusters (post-RoPE keys).
2. Equal-width relative-position bins.
3. Occupancy-matched random partitions (matched to each grouping's own occupancy).
4. No-grouping ceiling (single group = global top-B).

## Cluster counts / budgets / grid

- C ∈ {8, 16, 32}
- Budgets ∈ {12.5%, 25%}
- Layers ∈ {2, 8, 15, 22, 29}; KV heads ∈ {0, 2, 4, 6}
- Clustering seeds: the existing three frozen seeds {101, 202, 303}.

## Token selector (held fixed)

Inside every group, tokens are selected by the **true decode oracle** (`oracle_sum`),
for every allocator. This isolates *allocation*: only the number of slots per group
varies. No deployable token selector is introduced in this experiment.

## Allocation rules (protocol §15)

- **A0 Occupancy-proportional** (frozen baseline): slots_g ∝ occupancy_g
  (existing Hamilton/largest-remainder `poscluster.groupings.allocation.allocate`).
- **A1 Equal**: ≈equal slots per group, capacity-capped, budget-conserving,
  deterministic overflow redistribution.
- **A2 Oracle-mass-proportional** (diagnostic, oracle-informed, NOT deployable):
  slots_g ∝ Σ oracle importance in g.
- **A3 Oracle-optimal marginal** (invariant): greedily assign each of B slots to the
  highest available next-token oracle score across groups. **Invariant:
  U_A3_grouped == U_no_grouping** within numerical tolerance, every unit.
- **A4 KeyDiff-profiled** (first deployable candidate): profile_mass_g =
  Σ (KeyDiff cosine-distance retention weight) in g; slots ∝ profile_mass with
  deterministic capacity-aware rounding. Selection inside each group is still the
  decode oracle. Expected-Attention allocation is deferred (would need inputs not
  yet captured; avoid another model capture at this stage).

  **KeyDiff score / retention weight (resolved 2026-07-12).** The per-token score
  is the *exact* pinned upstream `KeyDiffPress` score, `s_i = −cos(k_i, anchor)`
  where `anchor = mean_j normalize(k_j)` (verified equal to upstream in
  `tests/unit/test_keydiff_profile_equivalence.py`). Empirically `s_i < 0` for
  ~100% of tokens (keys cluster around their mean direction; max score ≈ −0.29 over
  120 units), so a literal `max(s_i, 0)` profile is identically zero and would make
  A4 ≡ A0 by construction. The **non-negative retention weight** is therefore the
  KeyDiff **cosine distance** `w_i = 1 − cos(k_i, anchor) = 1 + s_i ∈ [0, 2]` —
  KeyDiff's own stated retention criterion ("distance from the average key
  pattern"), monotonic in the exact upstream score. `profile_mass_g = Σ_{i∈g} w_i`.
  This is an allocation-weight (downstream aggregation) choice; it does not modify
  the upstream scoring definition.

## Metrics (protocol §17)

Retained utility f = U_grouped/U_none; regret = U_none − U_grouped;
normalized_regret = 1 − f; Recovery(A) = (U_A − U_occupancy)/(U_oracle_optimal −
U_occupancy) [NA if denom ≤ 0]; group importance-density dispersion (CV, Gini,
max/median); quota_mismatch_L1 vs oracle-optimal quotas; Spearman mechanism
correlations with example-clustered bootstrap CIs.

## Statistics (protocol §19)

Per (doc, layer, head, C, budget); collapse clustering seeds by median (retain
range); example-clustered bootstrap over the 32 documents; 95% percentile CIs; all
three C reported; per-budget two-of-three-C interpretation rule. Layers/heads/seeds
are NOT treated as independent documents. Primary paired comparisons (per grouping):
A4 − A0, A2 − A0, A1 − A0.

## Pre-registered hypotheses

- **H1**: A3 (oracle-optimal) recovers the no-grouping ceiling for every grouping
  (implementation + mechanism invariant).
- **H2**: The negative utility of learned clusters and position bins under A0 is
  explained by larger importance-density dispersion and quota mismatch.
- **H3**: A2 (oracle-mass) recovers a substantial fraction of A0 regret (diagnostic).
- **H4**: A4 (KeyDiff) recovers a positive fraction of A0 regret for structured
  groupings (not required to match A2/A3).
