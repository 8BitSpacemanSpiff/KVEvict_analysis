# G1 δ-margin validation — near-zero/negative headroom (equivalence test MOOT)

**Split:** validation (8 held-out docs, disjoint from G0). **Status:** δ NOT frozen
as a usable margin — the §3.5.1 fallback applies. **No eval data scored.**

## Result (validation, ε=2e-2, fraction of no-grouping ceiling, mean over units)

| budget | C | headroom = U(cluster)−U(Rand_cluster) | pos−cluster | δ=γ·headroom (γ=0.2) | δ>2·noise? |
|--------|---|--------------------------------------:|------------:|--------------------:|:----------:|
| 12.5%  | 8 | **−0.0198** | +0.0142 | −0.0040 | No |
| 12.5%  | 16| **−0.0268** | +0.0194 | −0.0054 | No |
| 12.5%  | 32| **−0.0320** | +0.0224 | −0.0064 | No |
| 25%    | 8 | **−0.0142** | +0.0103 | −0.0028 | No |
| 25%    | 16| **−0.0192** | +0.0142 | −0.0038 | No |
| 25%    | 32| **−0.0226** | +0.0161 | −0.0045 | No |

Headroom is **negative** in every configuration: learned clusters retain *less*
oracle utility than their occupancy-matched random control. All groupings sit at
~93–99% of the no-grouping ceiling. δ = γ·headroom is negative → the equivalence
interval [−δ,+δ] is degenerate; the test cannot be run (§3.5.1 fallback).

## Robust to the oracle epsilon

The `lu_ea` oracle uses `ExpectedAttentionPress(epsilon=2e-2)`; the base
`expected_attention` uses epsilon=0. Checked both on a validation doc (C=16, 12.5%,
mean over 5 layers):

| epsilon | mean headroom (cluster−rand) | mean pos−cluster |
|---------|-----------------------------:|-----------------:|
| 2e-2    | −0.017 | +0.009 |
| 0.0     | −0.069 | −0.011 |

ε=0 makes it **more** negative — the conclusion does not depend on the epsilon
ambiguity.

## Mechanism (not a bug)

Under the frozen **proportional-to-occupancy allocation (§3.2)**, a random partition
spreads importance uniformly, so each group's top-k ≈ the global top-k ≈ the
no-grouping ceiling (~99.9%). Learned clustering instead **concentrates**
importance into some clusters; proportional allocation gives those clusters slots
∝ size, not ∝ importance, so it under-serves the importance-dense clusters and
over-serves sparse ones → U(cluster) < U(random). Unit tests confirm the utility
machinery (grouped ≤ ceiling; ceiling = global top-k; occupancy-matched sampler
exact). The effect is small in absolute terms (all groupings near ceiling) but
consistent across budgets, C, seeds, and epsilon.

## Reading (protocol §3.7)

Closest to **"Position ≈ random ≈ clusters → grouping contributes little; utility
lives in the selector/allocation; paper pivots to selector-centric framing,"**
combined with the near-ceiling "grouping is a cheap tax" reading. Learned-cluster
headroom (the GroupingRetention denominator, §4) is ≤ 0 → report that fact, not
the ratio. Notably, the allocation rule is implicated: clustering's value (if any)
would require importance-aware allocation, which is a separate frozen axis here.

## Decision needed before proceeding

1. Confirm the oracle epsilon for the record (finding is robust either way).
2. Per §3.5.1 the equivalence test is moot. Options: (a) accept the §3.7
   selector/allocation-centric reading and pivot; (b) still score the eval split
   to report U-tables confirming the pattern (not an equivalence test); (c)
   reconsider the allocation axis (out of frozen scope without an amendment).
