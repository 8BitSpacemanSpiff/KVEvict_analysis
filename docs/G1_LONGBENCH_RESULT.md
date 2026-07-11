# G1 result — standard LongBench decode oracle (equivalence test MOOT)

The canonical G1 validation on standard **LongBench** QA (amendment
`docs/AMENDMENT_G1_longbench.md`), decode LU-KV oracle, context-span-only grouping.
**δ NOT frozen; eval NOT authorized.**

- Capture: `results/g1_longbench_capture/20260711T203258Z` — 32 validation examples
  (16/stratum), pinned model `0e9e39f2`, LongBench `5e628be4`, `canonical=true`.
- Validation: `results/g1_validation/20260711T203937Z` — commit `5be2f79`,
  `git_dirty=false`, `canonical=true`.
- Stats: single-vector per example; seed-median; three clustered bootstraps;
  per-budget two-of-three-C.

## Result (fraction of ceiling; 95% CIs)

| budget | C | H_C = cluster − R_c | H_P = position − R_p | G_PC = position − cluster |
|--------|---|--------------------:|---------------------:|--------------------------:|
| 12.5% | 8  | **−0.070** [−0.076,−0.064] | **−0.072** [−0.080,−0.066] | −0.003 [−0.008,+0.003] indet |
| 12.5% | 16 | **−0.104** [−0.112,−0.096] | **−0.095** [−0.103,−0.087] | +0.010 [+0.003,+0.016] pos |
| 12.5% | 32 | **−0.143** [−0.153,−0.134] | **−0.124** [−0.135,−0.114] | +0.019 [+0.013,+0.026] pos |
| 25%   | 8  | **−0.041** [−0.045,−0.038] | **−0.046** [−0.051,−0.041] | −0.004 [−0.007,−0.001] neg |
| 25%   | 16 | **−0.062** [−0.066,−0.058] | **−0.059** [−0.064,−0.055] | +0.003 [−0.001,+0.006] indet |
| 25%   | 32 | **−0.087** [−0.093,−0.081] | **−0.078** [−0.084,−0.073] | +0.008 [+0.004,+0.013] pos |

- **H_C < 0 in all 6 configs** (CIs exclude 0): learned clusters retain *less*
  oracle utility than their occupancy-matched random control.
- **H_P < 0 in all 6 configs** (CIs exclude 0): position bins are ALSO worse than
  their own occupancy-matched random control.
- **G_PC** is mixed (negative/indeterminate at low C, small-positive at higher C):
  position ≈ cluster, with at most a slight position edge as C grows.

## Decision

`per_budget_2of3`: both budgets have all three C with negative H_C →
`status = negative_cluster_headroom_2of3_all_budgets`; `delta_frozen=false`,
`eval_authorized=false` (§3.5.1 fallback — no positive cluster headroom, no valid
equivalence margin). The eval command refuses.

## Reading (§3.7) and mechanism

Under the decode oracle + frozen occupancy-proportional allocation, **neither
learned clusters nor equal-width position bins beat random occupancy-matched
partitions**, and the two structured groupings are ≈ tied. This is the
"grouping contributes little; utility lives in the selector/allocation" reading in
its stronger form (both structured groupings *below* random) — a **Grouping ×
Allocation interaction**: random spreads importance so per-group top-k ≈ global
top-k; structure that concentrates importance is under-served by
occupancy-proportional quotas. It replicates the earlier custom-question and
remaining-prefill diagnostics on the standard benchmark with the correct oracle.

## Audit metric (full-KV LongBench)

`results/g1_longbench_capture/20260711T203258Z/longbench_audit_score.json` —
overall **0.117** (qasper 0.12, multifieldqa_en 0.23, hotpotqa 0.08, 2wikimqa 0.09,
narrativeqa 0.05, musique 0.05). This is **low**: the oracle's generation is
sampled (do_sample, T=0.7, matching LU-KV) on the completion-style prompt with a
chat model, scored on the raw 64-token output. The headroom result is about *where
decode queries attend* and is robust regardless of final answer F1, but the low
audit score is flagged: if "meaningful task behaviour" is required, greedy decoding
and/or the chat template are options to reconsider (a methodology decision).

## Next (eval locked)
(a) pivot to the selector/allocation framing; (b) open the Grouping × Allocation
study (vary allocation — §3.2 amendment); or (c) authorize a descriptive eval run
via signed amendment. Optionally reconsider oracle generation (greedy/chat) given
the low audit score.
