# Phase J — Paper Decision Memo

Date: 2026-07-12 · Branch: feature/geometry-simbin-study · **Decision memo — the paper call is the researcher's; this is the evidence-grounded recommendation.**

> **Decision (2026-07-12): Option B, narrowed to "B-prime" — a fully deployable allocation test.** Do NOT unlock eval or run D.2 yet, and do NOT ship under the claim that A4 is already a deployable method. The A4 gain in G1A was measured with the **oracle** `oracle_sum` selector *inside* each group; A4 only sets the per-group quota. B-prime first re-tests the allocation profile with an **actual within-group KeyDiff selector** (offline, reusing tensors), gated on D1 beating D0, then a larger clean downstream run. Operational spec: `docs/PHASE_B_PRIME_SPEC.md`. The two corrections below are applied.
>
> **B-prime Stage 1 outcome (2026-07-12): gate = G-REAL-BUT-NOT-COMPETITIVE — Stage 2 does NOT run.** With a deployable within-group KeyDiff selector, A4 allocation beats occupancy (D1−D0 = +0.006 [+0.004,+0.008] @25%, +0.006 @12.5%; 8/8 cells positive) — allocation is a real lever — **but grouped-KeyDiff stays behind plain global KeyDiff** (D1−global = −0.026 [−0.041,−0.012] @25%, −0.032 @12.5%; 8/8 cells behind). The oracle-informed allocation ceiling is large (D2/D3 f ≈ 0.72–0.78 vs D0 ≈ 0.55), but the deployable KeyDiff profile captures only ~4% of it. **There is no deployable method win. Final framing = mechanistic analysis / negative-result paper (Option A), now empirically grounded.** See `docs/DEPLOYABLE_ALLOCATION_RESULT.md`. Do not run Stage 2 / D.2 / oracle self-split; do not unlock eval.

All results below are on the **decode LU-KV oracle proxy** with **eval / holdout / eval_v2 LOCKED** (every phase `eval_scored=False`). No claim here is a task-accuracy SOTA claim.

---

## 1. What the program set out to test

The animating hypothesis was that a **SimBin-style grouping mechanism** — centred post-RoPE LSH bins + Webster apportionment + oldest-within-bin eviction — captures KV-cache structure that a simple per-token distinctiveness rule (KeyDiff) misses, and therefore evicts *better*. Phases D–I dissected whether that mechanism has any real lever, offline (oracle utility) and downstream (LongBench qa_f1).

## 2. The verdict on SimBin: no advantage, at any level

| Level | Contrast | Result | Verdict |
|---|---|---|---|
| Offline oracle utility (F/G) | SimBin primary − global KeyDiff | −0.153 [−0.184, −0.121] @25%; −0.152 [−0.178, −0.125] @12.5% | **SimBin worse** |
| Downstream qa_f1 (Phase I) | SimBin − KeyDiff (paired) | −0.028 [−0.060, +0.003] @25%; −0.024 [−0.125, +0.057] @12.5% | **No advantage** |
| Retained oracle (Phase I) | SimBin vs KeyDiff | 0.351 vs 0.459 @25%; 0.215 vs 0.271 @12.5% | SimBin retains **less** |

> **⚠ Regime scope.** All "25% / 12.5%" figures above and in F/G are **retained** fractions — i.e. **evict-75% / evict-87.5%**, a *severe*-compression regime, not the canonical KeyDiff/SimBin evict-25% point (`docs/BUDGET_REGIME_AUDIT.md`). A minimal HotpotQA check at the native **retain-75% (evict-25%)** regime shows (a) exact KeyDiff is near-lossless vs full KV (+0.005 [−0.003, +0.015]) and (b) SimBin still does **not** beat KeyDiff (−0.032 [−0.085, +0.007], n=7). So the SimBin-vs-KeyDiff null is not a severe-regime artifact, but the KeyDiff-vs-full comparisons here must be read as *severe*-regime and not presented as a mild-regime reproduction.
>
> **⚠ SimBin implementation-mismatch resolution (`docs/SIMBIN_MEAN_TIMING_CORRECTION.md`).** The reconstruction already used fixed ordered hyperplanes + dynamic `b_t≈½·log₂L_t` (not a prompt-frozen bin count). The one genuine mismatch — candidate-cache centring vs a carried post-eviction running mean — was corrected and tested: it changes the grouping trajectory materially (139 labels / 12 retained indices per event) but not the downstream result (corrected SimBin −0.030 vs KeyDiff at retain-75%, unchanged; all three `L_t` variants identical). The null is robust to mean-timing and `√L`. The one axis not excluded is the exact within-bin representative rule (this uses oldest-within-bin; F/G showed KeyDiff-within-bin is stronger offline). Claims are scoped accordingly — this reconstruction did not reproduce a SimBin advantage; a residual within-bin-rule mismatch remains possible.

The Phase I "different-tokens advantage" trigger (beat KeyDiff **and** retain less oracle) required the *conjunction*. SimBin retains less oracle **and scores lower** — it drops tokens the oracle wants and is not compensated elsewhere. **Trigger not met → oracle-split extension and Phase D.2 correctly do not run.** The offline null (F/G) is now confirmed downstream.

**Why SimBin loses, mechanistically (all recorded):**
- The weak link is **oldest-within-bin**: KeyDiff-*within*-bin beats oldest by +0.126 [+0.101, +0.150]. Oldest also evicts every sink (sink retention 0.000).
- LSH bins *do* beat raw position bins (+0.138), and Webster beats equal (+0.037) — but these gains are swamped by the selector deficit. Centring is inert (−0.006); Webster ≈ Hamilton (0).
- The bins **exhibit mixed position/content geometry with a modest overall positional tilt and several strongly position-dominant heads**: F.1 paired position-perm is more disruptive than content-perm, but the overall causal contrast delta_PC = +0.023 [+0.015, +0.032] sits **below the pre-declared 0.05 dominance threshold**; of 20 units, 10 were labelled mixed, 7 position-dominant, 2 content-dominant, 1 unresolved (AMI vs matched position bins +0.185). The genuine content residual is small (~0.01–0.02 cosine).

## 3. The result that *did* survive: allocation, not grouping

The one clearly-positive, coherent finding is **G1A (grouping × allocation)**:
- Oracle-optimal allocation (A3) recovers the full-KV ceiling **exactly** (f = 1.0000).
- Oracle-mass allocation (A2) recovers ~0.73 (learned) / ~0.57 (position) of the A0 regret.
- **KeyDiff-profiled** allocation (A4): a deployable KeyDiff-derived allocation *profile* recovers a positive fraction **under an oracle within-group selector** (CIs excluding 0, both grouping families); **end-to-end deployable validation remains pending** (A4 sets only the per-group quota — the token choice inside each group is still the oracle `oracle_sum` selector). This is the gap B-prime closes.
- Equal allocation (A1) does not help; density-dispersion ↔ regret ρ ≈ +0.46 (learned) / +0.28 (position).

This reframes the whole canonical-G1 negative (clusters and position bins both score *below* matched-random headroom, H_C < 0 and H_P < 0 across all 6 configs): the deficit is **not** that grouping lacks structure — it is that occupancy-proportional quotas under-serve concentrated importance. **The lever is budget allocation across groups; the grouping mechanism is largely interchangeable and mostly encodes position.**

Supporting geometry (D / D.1), which makes the allocation story mechanistic rather than empirical:
- Importance is strongest along the **radial** axis: raw key-norm partial ρ(key_norm, importance) = **−0.115** [−0.124, −0.104] (larger norm → less important). KeyDiff angular distinctiveness adds a weak independent partial ρ(KeyDiff score, importance) = **+0.089** [+0.076, +0.103] (more distinctive → more important); Euclidean-to-mean adds ≈0.
- **Exact KeyDiff agrees weakly-positively** with decode importance (ρ = +0.278 [+0.251, +0.306]) — retracting the earlier "KeyDiff keeps less-important outliers" claim. This is *why* KeyDiff-within-bin and KeyDiff-profiled allocation both work.
- RoPE **reduces** raw directional concentration (post−pre MRL −0.154), contradicting the "RoPE sharpens anisotropy" premise.

Non-surviving side-narratives (correctly not forced into the paper): cross-layer stability is a **null** (pooled ρ +0.008, CI spans 0, sign-flips by layer); early-established-anchor is **negative** (layer-0 status predicts deep importance *worse*, Δ_suff < 0 every deep layer; lexical only at L0, transient over layers 0–3).

## 4. Is there a paper? — Recommendation

**Recommendation: YES — but as a mechanistic *analysis / negative-result* paper, not a method-beats-SOTA paper.** The honest and defensible thesis:

> **"For KV-cache eviction, the grouping mechanism is not the lever — allocation is."** A careful oracle-grounded dissection shows that LSH/SimBin-style grouping, learned clusters, and position bins are largely interchangeable (bins show mixed position/content geometry with a modest positional tilt), that a SimBin-style centred-LSH + oldest-within-bin rule confers **no** advantage over exact KeyDiff either offline or downstream, and that the cluster/position headroom deficit is explained by budget **allocation**: oracle-optimal quotas recover 100% of the full-KV ceiling, and a KeyDiff-derived allocation profile recovers a positive fraction under an oracle within-group selector (deployable end-to-end validation pending, B-prime). KeyDiff's effectiveness is reconciled to key-space geometry (weak radial/angular alignment with decode importance).

This is a genuine contribution: it kills a plausible-but-wrong mechanism (SimBin grouping) with converging offline+downstream evidence, and redirects to the axis that matters (allocation), with the geometry to explain why. Negative/reframing results of this rigor are publishable at an analysis venue (workshop or findings-track).

**It is NOT ready to submit as-is.** Blocking gaps, in priority order:
1. **Oracle-as-proxy is load-bearing and every phase flags it.** The clean way to close it is the deferred **Phase D.2 exact-trajectory / decode self-split gate** — but that needs the canonical decode-oracle self-split capture that has been repeatedly blocked on manual approval, and ultimately an **eval-unlock decision that is yours to make**. Until then, framing must stay "oracle-utility + validation-set qa_f1," never "accuracy SOTA."
2. **Downstream signal is weak and noisy.** Full-KV macro qa_f1 is only ~0.15 (and the earlier G1 audit F1 was 0.117), n = 32 docs, per-dataset cells are 2–3 docs. The paired SimBin−KeyDiff CI at 25% is [−0.060, +0.003] — a *tight null*, which is enough to say "no advantage," but the absolute F1 floor is a methodology caveat a reviewer will raise. Strengthen with more validation docs and/or a cleaner generation setup before any positive allocation claim leans on downstream numbers.
3. **A2/A3 are oracle-informed, not deployable.** Only A4 (KeyDiff-profiled) is a real method. The paper's *deployable* claim rests on A4's "small-but-real positive recovery"; that is currently the thinnest positive result and should be hardened (larger n, downstream confirmation of A4, not just oracle utility).

**If you would rather not unlock eval or invest further:** the paper still stands as a **pure oracle-grounded analysis** ("under a decode LU-KV oracle, grouping is not the lever; allocation is; SimBin grouping shows no offline or held-out-generation advantage over KeyDiff"), with every claim scoped to the proxy. That is smaller but fully supported by what is already captured and locked-eval-clean.

## 5. Concrete next actions (your call — none run without your go-ahead)

- **A. Ship the analysis paper on current evidence** (proxy-scoped). No eval unlock. Lowest risk, smaller claim.
- **B. Strengthen A4 + downstream** (more validation docs, cleaner generation) to make the *deployable* allocation claim carry weight — still no eval unlock.
- **C. Close the oracle-as-proxy gap**: run the canonical decode self-split capture + Phase D.2 exact trajectory, which requires the manual-approval capture and a decision to unlock eval for the final headline. Largest claim, largest cost, and the eval-unlock is yours alone.

No further experiments will run until you choose among A / B / C (or redirect). Eval, holdout, and eval_v2 remain locked.
