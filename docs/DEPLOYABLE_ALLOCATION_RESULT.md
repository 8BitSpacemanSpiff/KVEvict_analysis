# Phase B-prime Stage 1 — Fully Deployable Allocation Test (RESULT)

Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study · Spec: `docs/PHASE_B_PRIME_SPEC.md`

Offline, CPU-only, over the recovered decode-oracle capture `results/g1_longbench_capture/20260712T054705Z` (32 validation docs, `oracle_sum`). Layers [2,8,15,22,29] × KV heads [0,2,4,6]; families **learned** (seeds 101/202/303, seed-median) and **position**; C ∈ {16,32}; budgets {12.5%,25%}. **eval / holdout / eval_v2 remain LOCKED** (`eval_scored=False`). No model forward pass.

The one change from G1A: the within-group selector is an **actual KeyDiff** score (deployable), not the oracle. All arms normalized by the oracle no-grouping ceiling `U_none` (top-B by oracle importance), so `f` is directly comparable to G1A's `f_A*`.

## Arms
| Arm | Allocation | Within-group selector |
|---|---|---|
| D0 | occupancy-proportional | within-group KeyDiff |
| D1 | **A4 KeyDiff-profiled** | within-group KeyDiff |
| D2 | oracle-mass (diagnostic) | within-group KeyDiff |
| D3 | oracle-optimal (diagnostic ceiling) | within-group KeyDiff |
| global | none (no grouping) | global top-B by KeyDiff |

## Primary contrast — D1 − D0 (does allocation help under a deployable selector?)

Pooled (both families + both C), clustered-document bootstrap 95% CI:

| budget | D1 − D0 (pooled) | per-cell CI_low>0 |
|---|---|---|
| 25.0% | **+0.0062 [+0.0045, +0.0080]** | 4/4 |
| 12.5% | **+0.0055 [+0.0041, +0.0070]** | 4/4 |

Positive and CI-excludes-0 in **all 8** (family × budget × C) cells. **Allocation is a real lever even with a deployable within-group selector** — A4 beats occupancy.

## Secondary contrast — D1 − global KeyDiff (is grouped-KeyDiff competitive?)

| budget | D1 − global (pooled) | per-cell CI_high<0 |
|---|---|---|
| 25.0% | **−0.0264 [−0.0414, −0.0122]** | 4/4 |
| 12.5% | **−0.0324 [−0.0474, −0.0181]** | 4/4 |

Negative and CI-excludes-0 in **all 8** cells. **Grouped-KeyDiff (even with A4 allocation) stays clearly behind plain no-grouping global KeyDiff.**

## Mean f (fraction of oracle ceiling) — where the headroom actually is

| budget | D0 | D1 | global | D2 (oracle-mass) | D3 (oracle-optimal) |
|---|---|---|---|---|---|
| 25.0% | ~0.55–0.56 | ~0.56 | **0.591** | **0.75–0.78** | 0.71–0.76 |
| 12.5% | ~0.42–0.44 | ~0.43–0.45 | **0.468** | **0.63–0.68** | 0.60–0.66 |

- **Allocation headroom is large:** oracle-informed allocation (D2/D3) reaches f ≈ 0.72–0.78 vs D0's ~0.55 — roughly **+0.17 to +0.26** of the oracle ceiling, and well above global KeyDiff (0.591).
- **The deployable profile captures almost none of it:** D1 − D0 ≈ +0.006 recovers only **~4%** of the D0→D3 deployable-allocation headroom. The KeyDiff-derived allocation *profile* is a very weak proxy for the oracle-mass profile that D2/D3 use.
- **Grouping itself costs vs no-grouping:** global (0.591) > D0 (~0.55). Partitioning into occupancy-allocated groups already loses ~0.04 of ceiling vs plain global KeyDiff; A4 allocation recovers ~0.006 of that, still net behind.

## Gate verdict: **G-REAL-BUT-NOT-COMPETITIVE**

- D1 reliably beats D0 (pooled CI_low > 0 at both budgets; ≥3/4 cells per family — actually 4/4 both families). ✔
- D1 stays behind global KeyDiff (pooled `D1 − global` CI_high < 0 at both budgets). ✔

Per the frozen spec this is the middle branch: **allocation is a genuine mechanism, but grouped-KeyDiff is not a competitive deployable method** (simple global KeyDiff, no grouping, is better). **Stage 2 (larger downstream) does NOT run** — it was gated on G-GO.

## Interpretation

This settles the deployable question the Phase J memo flagged as the thinnest positive result. Two things are simultaneously true and both matter for the paper:

1. **Allocation is the lever, confirmed with a deployable selector** — A4 > occupancy is real (+0.006, tight CI, 8/8 cells), and the oracle-informed ceiling (D2/D3 ≈ 0.72–0.78) shows the *potential* headroom in allocation dwarfs any grouping-mechanism effect.
2. **No deployable instantiation captures that headroom, and grouping underperforms no-grouping.** The KeyDiff allocation profile recovers ~4% of the deployable-allocation headroom, and grouped-KeyDiff loses to global KeyDiff at every cell. There is no deployable win here.

**Paper framing (final): mechanistic analysis / negative-result.** The contribution is (a) SimBin-style grouping has no advantage over exact KeyDiff (offline F/G and downstream Phase I), (b) the cluster/position headroom deficit is an *allocation* phenomenon not a grouping one (G1A + this), and (c) crucially, **the large allocation headroom is oracle-informed and not recoverable by a deployable KeyDiff profile — grouping+allocation is not a competitive method versus simple global KeyDiff.** That is an honest, complete story that does not overclaim a method.

### Next
- Do **not** run Stage 2, D.2, oracle self-split, or unlock eval. Proceed to finalize the analysis paper (Option A framing, now empirically grounded by this negative deployable result). Any future method work would need a *better allocation signal* than KeyDiff — an open direction, not a claim.
