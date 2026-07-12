# Budget-Label Audit & Mild-Regime HotpotQA Check

Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study · **eval / holdout / eval_v2 remain LOCKED.**

Audit of what "25% / 12.5% budget" means across Phase I and F/G, against realized cache sizes, plus a minimal HotpotQA check at the mild / fixed-cache regimes those phases never tested.

## 1. Semantics — the labels are RETAINED fraction

In **both** Phase I (`run_simbin_downstream.py`) and F/G offline (`run_simbin_offline.py`), and in G1/G1A:

```
budget = round(frac * n)      # = number of tokens KEPT
```
Eviction trims the cache to exactly `budget` tokens (`Evictor.apply` keeps `budget`; SimBin evicts `E = cur − budget`). So `frac` is the **retained** fraction, and eviction = `1 − frac`.

### Realized cache audit (Phase I, from `downstream_raw.jsonl`, 32 docs)
| Label | **Retained** | **Evicted** | Absolute cache (tokens) | Prompt n | 260-floor bound |
|---|---|---|---|---|---|
| "25% budget" | **25.0%** | **75.0%** | median 2240, range 758–4406 | median 8960 | 0/32 |
| "12.5% budget" | **12.5%** | **87.5%** | median 1120, range 379–2203 | median 8960 | 0/32 |

- `budget` is floored at `n_sink + n_recent + block = 260`, but the floor **never bound** (all prompts ≥ 3033 tokens), so realized retained fraction = the label exactly.
- F/G offline is identical: `B = round(frac·n)` retained, `E = n − B` evicted, `frac ∈ {0.25, 0.125}`.

### Verdict
> **"25% budget" = retain 25% = EVICT 75%. "12.5% budget" = retain 12.5% = EVICT 87.5%.**
> These are **severe-compression** operating points. Neither Phase I nor F/G tested the canonical KeyDiff/SimBin **evict-25% (retain-75%)** regime, nor any fixed 8K/6K cache.

"Cache budget = retained fraction" is standard KV-eviction terminology (H2O/SnapKV/KeyDiff), so the numbers were not *wrong*, but the **operating point was severe** and must not be read as a reproduction of the mild regime KeyDiff/SimBin papers headline.

## 2. Mild / fixed-cache HotpotQA check

7 frozen HotpotQA validation docs (4 × ~4k, 3 × ~14–16k). Arms: full KV, exact upstream KeyDiff, operational SimBin (3-seed median). **Matched to Phase I semantics**: blockwise per-layer eviction, block 128, sink 4 + recent 128 on all compressed arms, greedy, chunked-eager, qa_f1. `budget = tokens retained`. Example-clustered bootstrap 95% CI (n = 7 docs — CIs are wide; treat as directional). Run `results/budget_regime_check/20260712T165913Z`.

| Condition | Realized retained / evicted | Compressed docs | full | keydiff | simbin | keydiff − full | simbin − keydiff |
|---|---|---|---|---|---|---|---|
| **retain 75%** | 0.75 / **0.25** | 7/7 | 0.154 | **0.159** | 0.127 | **+0.005 [−0.003, +0.015]** | −0.032 [−0.085, +0.007] |
| fixed 8192 | 0.80 (0.52–1.00) / 0.20 | 3/7 | 0.154 | 0.148 | 0.095 | −0.006 [−0.018, 0.000] | −0.052 [−0.131, 0.000] |
| fixed 6144 | 0.75 (0.39–1.00) / 0.25 | 3/7 | 0.154 | 0.173 | 0.078 | +0.019 [0.000, +0.044] | −0.095 [−0.222, 0.000] |

(For the fixed-cache rows the 4 short docs have n < cache, so they run full-KV; only the 3 long docs actually compress — the paired stats are diluted by 4 zero-effect docs and rest on n = 3 compression. The **retain-75% row (7/7 compressed) is the clean, interpretable one.**)

### Findings
1. **Exact KeyDiff is essentially lossless at its native regime.** At retain-75% (evict-25%), KeyDiff − full = **+0.005 [−0.003, +0.015]** — indistinguishable from full KV, matching the KeyDiff paper's near-lossless claim at mild eviction. This is the operating point Phase I never ran; Phase I's severe evict-75%/87.5% points understate KeyDiff's native quality.
2. **SimBin does not overtake KeyDiff at the mild regime either.** SimBin − KeyDiff = −0.032 [−0.085, +0.007] at retain-75% (and more negative under the fixed caches). Consistent with the severe-regime Phase I null (−0.024/−0.028) and the F/G offline deficit — the SimBin-vs-KeyDiff result is **not** a severe-compression artifact; SimBin has no advantage at any tested regime.
3. Small n (7 docs; 3 under fixed caches) — directional, not a powered comparison. Not an eval claim.

## 3. Claim corrections applied (so severe results aren't sold as the mild regime)

Patched in place, each with an explicit "retained/evicted" statement:
- `docs/SIMBIN_STYLE_LONGBENCH_VALIDATION.md` (Phase I) — header now states budgets are **retained** fractions = evict-75%/87.5% (severe), not the canonical evict-25% regime.
- `docs/SIMBIN_STYLE_MECHANISM_RESULT.md` (F/G) — same clarification on the offline budgets.
- `docs/PHASE_J_PAPER_DECISION.md` — regime caveat added; SimBin-vs-KeyDiff null explicitly scoped to severe compression, with the retain-75% check cited as showing (a) KeyDiff is near-lossless natively and (b) SimBin still doesn't win mild.
- G1/G1A budgets are also retained fractions, but those are oracle-*utility* studies, not KeyDiff/SimBin method reproductions — noted here, not relabeled.

**Bottom line:** the program's KeyDiff/SimBin comparisons were run at retain-12.5%/25% (**evict-87.5%/75%**), a severe regime. At KeyDiff's native retain-75%/evict-25% regime it is near-lossless; SimBin shows no advantage at severe **or** mild compression. No result is a reproduction of a mild-regime KeyDiff/SimBin "25%-eviction" number, and all docs now say so.
