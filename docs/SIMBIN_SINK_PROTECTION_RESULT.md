# SimBin Sink-Protection Check (offline mechanism)

Date: 2026-07-12 · Validation-only · CPU-only · Branch: feature/geometry-simbin-study · **eval / holdout / eval_v2 remain LOCKED.**

Tests whether NOT evicting sink tokens closes SimBin's retained-oracle deficit vs KeyDiff. Reuses the F/G offline tensors + exact primitives (`results/g1_longbench_capture/20260712T054705Z`, 32 val docs, layers [2,8,15,22,29] × heads [0,2,4,6], hp-seeds {0,1,2} median, primary bin scale). `budget_frac = RETAINED` (evict 75%/87.5%). Metric = retained oracle_sum fraction of the top-B ceiling.

## Where sinks were being evicted

- **Downstream SimBin** (Phase I, budget-regime, meanfix) **already protects** sink4 + recent128 — those experiments never evict sinks.
- **Offline F/G SimBin** (`lsh_post_centered_webster_oldest`) had **no protection**: oldest-within-bin evicts the smallest-position tokens per bin = the sinks (F/G note "sink retention 0.000"). This check adds sink-protected variants to that offline path.

## Results (oracle_sum fraction, example-clustered bootstrap 95% CI)

| budget | SimBin unprot (repro F/G) | SimBin +sink4 | SimBin +sink4+recent128 | KeyDiff | KeyDiff +sink4 |
|---|---|---|---|---|---|
| 25% | **0.438** | 0.440 | 0.442 | 0.591 | 0.591 |
| 12.5% | **0.316** | 0.319 | 0.322 | 0.468 | 0.468 |

- **Reproduction:** unprotected SimBin = 0.438 / 0.316 — matches the F/G documented primary exactly; sink retention 0.000 (unprot) → 1.000 (sink4), confirming the mechanism and the fix.

**Contrasts:**

| contrast | 25% | 12.5% |
|---|---|---|
| sink4 effect on SimBin (sink4 − unprot) | +0.0017 [+0.0012, +0.0022] | +0.0021 [+0.0015, +0.0027] |
| sink4+recent effect on SimBin | +0.0040 [+0.0028, +0.0054] | +0.0060 [+0.0036, +0.0085] |
| **SimBin+sink4 − KeyDiff+sink4 (matched)** | **−0.151 [−0.182, −0.120]** | **−0.150 [−0.176, −0.123]** |
| SimBin+sink4+recent − KeyDiff+sink4+recent | −0.161 [−0.191, −0.131] | −0.162 [−0.185, −0.138] |

## Conclusion

**Not evicting sinks gives SimBin a negligible improvement (+0.002 to +0.006 retained oracle utility) and does NOT close the ~0.15 deficit vs KeyDiff.** With matched sink protection on both, SimBin still trails KeyDiff by −0.151 / −0.150 — essentially unchanged from the original F/G gap (−0.153 / −0.152). KeyDiff itself barely changes under sink protection (0.591 → 0.591): it already effectively retains sinks, because sinks tend to be distinctive (high KeyDiff score).

**Sink eviction was not the driver of SimBin's deficit.** The weak link remains **oldest-within-bin**: F/G showed KeyDiff-*within*-bin beats oldest by +0.126 [+0.101, +0.150]. Protecting the ~4 sink tokens (or sink+recent) touches a tiny slice of the budget and cannot move a ~0.15 gap that comes from *which* tokens the within-bin selector keeps across the whole non-protected pool.

Artifacts: `results/simbin_sink_protection/20260712T180101Z/` (raw gitignored; SHA in `SHA256SUMS.txt`).
