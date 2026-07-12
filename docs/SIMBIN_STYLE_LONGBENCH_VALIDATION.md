# Phase I — SimBin-style Downstream LongBench Validation

Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study

> **⚠ Regime note (budget = RETAINED fraction).** The budget labels below are **tokens retained**: `budget = round(frac·n)`. So **"25%" = retain 25% = EVICT 75%** and **"12.5%" = retain 12.5% = EVICT 87.5%** — a **severe-compression** regime. This is **not** the canonical KeyDiff/SimBin **evict-25% (retain-75%)** operating point, and these numbers must **not** be read as a mild-regime KeyDiff/SimBin reproduction. At the native retain-75% regime, exact KeyDiff is near-lossless (KeyDiff − full = +0.005 [−0.003, +0.015] on HotpotQA) while SimBin still does not beat KeyDiff. See `docs/BUDGET_REGIME_AUDIT.md`.
>
> **⚠ Implementation-mismatch note.** The SimBin arm here centres over the *candidate* cache before eviction; the corrected variant (carried post-eviction running mean, `docs/SIMBIN_MEAN_TIMING_CORRECTION.md`) changes the grouping trajectory materially but the downstream result is unchanged (still −0.030 vs KeyDiff at retain-75%, all `L_t` variants). The one axis not yet excluded is the exact within-bin representative rule (this uses oldest-within-bin).

- 32 frozen validation docs · model @ `0e9e39f249a16976918f6564b8830bc894c89659` · Transformers 4.53.0 · **greedy** · block 128 · protect sink 4 + recent 128 (all arms) · SimBin seeds [0, 1, 2] (median).
- eval scored: **False** · generation: **True**. Metric: LongBench qa_f1 (macro over the 6 QA datasets). Per-layer eviction (operational spec §10).

## Macro qa_f1 by arm and budget (example-clustered bootstrap 95% CI)

| budget | full_kv | recent | keydiff | simbin | **simbin − keydiff (paired)** |
|---|---|---|---|---|---|
| 12.5% | 0.154 [0.106, 0.210] | 0.112 [0.062, 0.170] | 0.133 [0.059, 0.230] | 0.109 [0.065, 0.159] | **-0.0242 [-0.1251, 0.0569]** |
| 25.0% | 0.154 [0.106, 0.210] | 0.106 [0.068, 0.148] | 0.128 [0.088, 0.170] | 0.100 [0.060, 0.146] | **-0.0278 [-0.0602, 0.0027]** |

## Retained combined-oracle utility (fraction of max-head oracle mass in cache)

| budget | recent | keydiff | simbin |
|---|---|---|---|
| 12.5% | 0.218 [0.174, 0.271] | 0.271 [0.244, 0.300] | 0.215 [0.173, 0.266] |
| 25.0% | 0.356 [0.296, 0.421] | 0.459 [0.428, 0.491] | 0.351 [0.297, 0.411] |

## Per-dataset qa_f1 (mean)

### Budget 12.5%

| dataset | full_kv | keydiff | simbin |
|---|---|---|---|
| 2wikimqa | 0.208 | 0.250 | 0.136 |
| hotpotqa | 0.154 | 0.053 | 0.048 |
| multifieldqa_en | 0.218 | 0.268 | 0.164 |
| musique | 0.095 | 0.000 | 0.350 |
| narrativeqa | 0.048 | 0.000 | 0.048 |
| qasper | 0.088 | 0.046 | 0.036 |

### Budget 25.0%

| dataset | full_kv | keydiff | simbin |
|---|---|---|---|
| 2wikimqa | 0.208 | 0.164 | 0.129 |
| hotpotqa | 0.154 | 0.124 | 0.049 |
| multifieldqa_en | 0.218 | 0.163 | 0.177 |
| musique | 0.095 | 0.180 | 0.105 |
| narrativeqa | 0.048 | 0.095 | 0.048 |
| qasper | 0.088 | 0.050 | 0.061 |

## Trigger for oracle-split extension & Phase D.2

Trigger = SimBin beats KeyDiff downstream (paired CI > 0) **AND** retains LESS combined oracle utility than KeyDiff.

- **12.5%:** beats KeyDiff = False (paired -0.0242 [-0.1251, 0.0569]); retains less oracle = True (simbin 0.215 [0.173, 0.266] vs keydiff 0.271 [0.244, 0.300]) → **not triggered**.
- **25.0%:** beats KeyDiff = False (paired -0.0278 [-0.0602, 0.0027]); retains less oracle = True (simbin 0.351 [0.297, 0.411] vs keydiff 0.459 [0.428, 0.491]) → **not triggered**.

**Decision: DO NOT run the oracle-split extension and Phase D.2** (triggered at ≥1 budget: False).

## Conclusions

- Primary contrast (25% budget): simbin − keydiff macro qa_f1 = **-0.0278 [-0.0602, 0.0027]**.
- SimBin operational (per-layer concat-head centred LSH + Webster + oldest) vs global exact KeyDiff, both under identical budget + sink/recent protection, greedy generation.
- This is the DOWNSTREAM test the offline F/G null could not settle: oracle utility is a proxy; task accuracy is the target. The paired contrast + trigger above decide whether the SimBin advantage is real on task accuracy and whether it is a *different-tokens* effect (less oracle utility retained yet higher accuracy).

### Eval status
- Greedy validation generation only; **no final eval / holdout / eval_v2** (`eval_scored=False`). Eval remains locked.

### Next
- Proceed to **Phase J (paper decision)**; run the oracle-split extension + D.2 only if triggered above.
