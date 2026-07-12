# Phase B-prime — Fully Deployable Allocation Test (FROZEN SPEC)

Date: 2026-07-12 · Branch: feature/geometry-simbin-study · Validation-only · **eval / holdout / eval_v2 remain LOCKED.**

Purpose: G1A established that a KeyDiff-derived allocation *profile* (A4) improves retained oracle utility **when an oracle selector chooses tokens inside each group**. That is not yet a deployable method. B-prime replaces the within-group oracle selector with an **actual within-group KeyDiff selector** and asks whether the allocation lever survives end-to-end. Stage 1 is offline (reuses the recovered tensors, no capture, no generation). Stage 2 (larger downstream) runs **only if Stage 1 passes its gate**.

---

## Stage 1 — Fully deployable offline allocation test

### Data & grid (reuse, frozen)
- Capture: `results/g1_longbench_capture/20260712T054705Z` (32 validation docs, decode LU-KV oracle). `importance_key = oracle_sum`. Keys = `post_rope` per (layer, head).
- Layers [2, 8, 15, 22, 29] · KV heads [0, 2, 4, 6].
- Grouping families: **learned** (k-means, seeds {101, 202, 303}, seed-median collapse) and **position** (seed-independent). The matched-random control is **dropped** — the B-prime contrasts are D1-vs-D0 and D1-vs-global-KeyDiff, not vs random.
- **C ∈ {16, 32}** only (no full factorial; C=8 dropped).
- Budgets {0.125, 0.25}.
- **No sink/recent protection** in Stage 1 (matches G1A's pure utility computation, keeps the `U_none` normalization identical and the contrast apples-to-apples). Protection enters in Stage 2 (matched across arms).

### The deployable selector
Within-group selection uses the **exact upstream KeyDiff score** `keydiff_scores(keys)` = −cos(k_i, mean_j normalize(k_j)) (higher = more distinctive = retained), the same function A4 already uses for its allocation profile. Deployable utility:

> `U = Σ importance[ retained ]`, where `retained` = the top-`alloc[g]` tokens **by KeyDiff score** within each group g (stable descending argsort). Contrast with G1A's `utility_from_allocation`, which selected top-`alloc[g]` by **oracle importance**.

### Arms (allocation × within-group selector)
| Arm | Allocation | Within-group selector | Role |
|---|---|---|---|
| **D0** | A0 occupancy-proportional | within-group KeyDiff | deployable baseline |
| **D1** | A4 KeyDiff-profiled | within-group KeyDiff | **the deployable method under test** |
| **D2** | A2 oracle-mass | within-group KeyDiff | diagnostic (oracle-informed allocation) |
| **D3** | A3 oracle-optimal | within-group KeyDiff | diagnostic ceiling (best allocation given a deployable selector) |
| **B_global** | none (no grouping) | global top-B by KeyDiff | simpler deployable reference |

Normalization (identical to G1A): `f_X = U_X / U_none`, where `U_none` = oracle no-grouping ceiling (top-B by oracle importance). This makes B-prime f-values directly comparable to G1A's `f_A*`.

### Contrasts (clustered-document bootstrap, 10 000 draws, seed 0 — the frozen G1 `_clustered_bootstrap_ci`)
- **Primary:** per (family, budget, C) and pooled-per-budget: mean(`f_D1 − f_D0`).
- **Secondary:** per (family, budget, C) and pooled-per-budget: mean(`f_D1 − f_B_global`).
- Report also mean f for D0/D1/D2/D3/global, and the deployable allocation-recovery `(U_D1 − U_D0)/(U_D3 − U_D0)` (NA when denominator ≤ 0).

### Gate (decides Stage 2)
Let the pooled-per-budget primary CI be the headline; per-cell CIs are supporting.
- **G-STOP → choose Option A.** D1 does **not** reliably beat D0: pooled `f_D1 − f_D0` CI includes 0 (or is negative) at both budgets, or positive cells are a minority. Frame the paper as a mechanistic negative-result analysis; allocation is not a deployable lever.
- **G-REAL-BUT-NOT-COMPETITIVE.** D1 beats D0 (pooled CI_low > 0) **but** stays behind global KeyDiff (`f_D1 − f_B_global` CI_high < 0). Allocation is a real mechanism but grouped-KeyDiff is not yet a competitive method → still an analysis paper, with allocation as a positive mechanistic finding, not a SOTA method.
- **G-GO → run Stage 2.** D1 beats D0 (pooled CI_low > 0) **and** approaches/beats global KeyDiff (`f_D1 − f_B_global` CI includes 0 or CI_low > 0).

"Reliably beats D0" quantified: pooled CI_low > 0 at **both** budgets, and per-cell CI_low > 0 in ≥ 3 of the 4 (budget × C) cells for **each** family.

### Outputs
`results/deployable_allocation/<ts>/`: `deployable_raw.jsonl` (gitignored), `deployable_seedcollapsed.jsonl` (gitignored), `deployable_summary.json`, `provenance.json`, `SHA256SUMS.txt`. Report `docs/DEPLOYABLE_ALLOCATION_RESULT.md` with the gate verdict. Then **checkpoint** — do not start Stage 2 without the gate passing and a go-ahead.

---

## Stage 2 — Larger clean downstream validation (only if Stage 1 = G-GO)

- Freeze a **larger balanced validation manifest ≈128 docs**, reasonable representation of all six QA tasks. eval / holdout / eval_v2 stay LOCKED.
- Arms only: (1) full KV; (2) global KeyDiff; (3) grouped KeyDiff + occupancy allocation; (4) grouped KeyDiff + A4 allocation. Same grouping definition for arms 3 & 4; sink/recent protection matched across all compressed arms; budgets {0.125, 0.25}; greedy; standard LongBench prompts/lengths/metric.
- **Primary downstream contrast:** arm 4 − arm 3 (A4 allocation vs occupancy allocation, both grouped KeyDiff). SimBin is **not** re-tested (Phase I settled it).
- **Before** the larger run, audit why full-KV macro qa_f1 ≈ 0.154 (templates, per-task generation lengths, stopping, answer normalization, metric impl, truncation / context-span construction). Freeze any generation correction using **full KV only** — never tune on compressed-method outcomes.
- Downstream gain (arm4 > arm3, CI_low > 0) → stronger allocation paper. No gain → mechanistic analysis paper.

## Sequencing
Stage 1 → gate. G-STOP → Option A analysis paper. G-REAL-BUT-NOT-COMPETITIVE → analysis paper w/ allocation mechanism. G-GO → Stage 1 report + checkpoint → (generation audit → 128-doc manifest freeze → Stage 2). Option C (D.2 / oracle self-split / eval unlock) only fires if the deployable method becomes positive downstream and its relationship to the oracle becomes load-bearing.
