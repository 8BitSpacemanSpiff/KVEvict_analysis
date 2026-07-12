# SimBin Mean-Timing Correction & Implementation-Mismatch Resolution

Date: 2026-07-12 · Validation-only · Branch: feature/geometry-simbin-study · **eval / holdout / eval_v2 remain LOCKED.**

Follow-up to a raised concern that the SimBin reconstruction mis-implemented the algorithm. This resolves which parts were real mismatches and tests whether correcting them changes the SimBin-vs-KeyDiff verdict.

## What was already correct (verified against code, not assumed)

The concern listed three suspected mismatches. Reading `poscluster/simbin_style/eviction_cache.py` (`SimBinEvictor`) + `hyperplanes.py`:

| Suspected mismatch | Actual code | Status |
|---|---|---|
| Bin count frozen from full prompt length | `bits = num_bits_for_length(cur)` — **dynamic**, from the current candidate cache length `cur`; `b_t = round(½·log₂ L_t)` | already dynamic ✓ (not prompt-frozen) |
| Not using a fixed ordered hyperplane bank | `make_hyperplanes(dim, max_bits, seed)` generated once & cached; sliced `[:, :bits]` | already a fixed ordered bank, first `b_t` planes ✓ |
| Mean-update timing | `Kc = keys − keys.mean(dim=1)` — **centres over the candidate cache (survivors + incoming block) before eviction**, recomputed fresh each event, no carry | **genuine mismatch** ✗ |

So two of the three concerns were already implemented as prescribed. The single genuine mismatch is **mean-update timing**. The `L_t` definition (which token count feeds `b_t`) was `cur` = candidate-after-append, and was genuinely one of several plausible choices — so it is tested as a factor below.

## The correction (`SimBinRunningMeanEvictor`)

Carries the **retained-cache mean forward** as the next event's centring anchor: at event *t*, hash/bin the candidate cache using the mean of the cache **retained after event t−1**; evict; recompute the mean from the newly retained cache. The first event bootstraps with the candidate mean (no prior retained cache). Everything else — fixed ordered hyperplane bank, Webster apportionment, oldest-within-bin, sink4+recent128 protection — is unchanged, isolating mean timing. `l_mode ∈ {candidate, retained, processed}` selects `L_t` (candidate-after-append / retained-cache size / total processed positions).

## Part 1 — Divergence diagnostic (required, pre-generation)

One prompt (`hotpotqa_16k_0118217cf8`, n=15616), retain-75% (budget 11712), layer 15, 31 eviction events. First event where previous (candidate-mean) and corrected (running-mean) traces differ:

| l_mode | first divergence | bits (prev→fix) | labels changed | Webster quota | retained-index symdiff |
|---|---|---|---|---|---|
| candidate | **event 1** | 7 → 7 | 139 | differs | 12 |
| retained | event 1 | 7 → 7 | 139 | differs | 12 |
| processed | event 1 | 7 → 7 | 139 | differs | 12 |

- Event 0 is identical (both bootstrap the candidate mean); divergence begins at the **first event using the carried mean**, then cascades over all 31 events.
- **Mean timing is load-bearing at the trajectory level**: 139 bucket labels, the quota vector, and 12 retained tokens change at event 1.
- **`L_t` is not a distinguishing knob at retain-75%**: candidate (~11840), retained (11712), and processed (~11840) all round to 7 bits, so all three modes are identical. (`L_t` could still matter at very different lengths/regimes; it does not here.)

## Part 2 — Downstream (retain-75%, HotpotQA, 7 frozen val docs, 3-seed median, matched Phase I semantics)

| arm | macro qa_f1 (95% CI) | − exact KeyDiff | − prev SimBin |
|---|---|---|---|
| full_kv | 0.154 [0.081, 0.248] | −0.005 [−0.015, +0.003] | |
| **exact KeyDiff** | **0.159 [0.084, 0.251]** | — | |
| SimBin prev (candidate mean) | 0.127 [0.073, 0.178] | −0.032 [−0.085, +0.007] | — |
| SimBin fix (candidate) | 0.129 [0.074, 0.181] | −0.030 [−0.084, +0.012] | +0.002 [0.000, +0.005] |
| SimBin fix (retained) | 0.129 | −0.030 [−0.084, +0.012] | +0.002 [0.000, +0.005] |
| SimBin fix (processed) | 0.129 | −0.030 [−0.084, +0.012] | +0.002 [0.000, +0.005] |

- The correction moves the score by **+0.002 [0.000, +0.005]** — consistently positive across seeds but negligible.
- Corrected SimBin still **trails exact KeyDiff by −0.030** [−0.084, +0.012] (essentially unchanged from prev's −0.032). All three `L_t` variants are identical.
- n = 7 (CIs wide); directional, not a powered comparison; no eval.

## Resolution of the implementation-mismatch question

> **Updated claim (supersedes "SimBin has no advantage over KeyDiff"):** The operational SimBin reconstruction already used **fixed ordered hyperplanes** and a **dynamic `b_t ≈ ½·log₂ L_t`** bin count (the earlier worry that bits were frozen from prompt length does not match the code). The one genuine mismatch — **candidate-cache centring instead of a carried post-eviction mean** — has now been corrected and tested. The correction **materially changes the grouping trajectory** (139 labels / 12 retained indices per event) **but not the downstream result**: mean-timing-corrected SimBin, across all three `L_t` definitions, still does **not** beat exact KeyDiff at the native retain-75% regime (−0.030, CI includes 0, n=7), and KeyDiff remains near-lossless vs full KV (+0.005). **The SimBin-vs-KeyDiff null is therefore robust to mean-update timing and the `√L` length choice.**
>
> **One implementation axis remains untested:** the exact **within-bin representative rule**. This reconstruction uses **oldest-within-bin**; the offline F/G factorial already showed KeyDiff-*within*-bin is substantially stronger than oldest (+0.126 [+0.101, +0.150] retained-oracle). If the authors' representative rule differs from oldest, that — not mean timing or `√L` — is the remaining candidate for any unreproduced advantage. We scope the claim accordingly: *this reconstruction, with mean-timing corrected and across `L_t` variants, did not reproduce a SimBin advantage over exact KeyDiff; a residual mismatch in the within-bin selector rule is the one axis not yet excluded.*

Note: this analysis is built from the operational description, not an authoritative SimBin reference implementation; the within-bin-rule caveat reflects that residual uncertainty.

Artifacts: `results/simbin_meanfix_check/20260712T173421Z/` (raw gitignored; SHA in `SHA256SUMS.txt`).
