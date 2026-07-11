# G1 δ-margin validation — DECODE LU-KV oracle (equivalence test MOOT)

The gate-relevant G1 validation, using the **decode-based LU-KV oracle** (official
procedure: append `question + " Answer:"`, generate `K_max=64` tokens at
temperature 0.7, oracle = max over decode steps of attention × per-layer-normalized
W_O-projected value norm; 8 frozen questions/doc averaged within document).
**δ NOT frozen; eval NOT authorized.**

- Capture: `results/g1_decode_capture/20260711T184623Z` (8 validation docs).
- Questions: `data_manifests/g1_questions_v1.json` (frozen before the run).
- Record: `results/g1_validation/20260711T185312Z/g1_delta_validation.json`.
- Stats: clustering seeds collapsed by **median** per unit (§3.1); **three**
  clustered-document bootstraps with percentile CIs.

## Result (fraction of ceiling; seed-median units; 95% CIs)

| budget | C | H_C = cluster − rand_cluster | H_P = position − rand_position | G_PC = position − cluster |
|--------|---|-----------------------------:|-------------------------------:|--------------------------:|
| 12.5% | 8  | **−0.0605** [−0.072,−0.048] neg | **−0.0594** [−0.069,−0.050] neg | +0.0011 [−0.010,+0.015] indet |
| 12.5% | 16 | **−0.0912** [−0.100,−0.083] neg | **−0.0816** [−0.087,−0.076] neg | +0.0097 [−0.001,+0.021] indet |
| 12.5% | 32 | **−0.1334** [−0.144,−0.123] neg | **−0.1139** [−0.122,−0.106] neg | +0.0196 [+0.010,+0.031] pos |
| 25%   | 8  | **−0.0380** [−0.045,−0.030] neg | **−0.0396** [−0.047,−0.032] neg | −0.0015 [−0.010,+0.009] indet |
| 25%   | 16 | **−0.0567** [−0.063,−0.050] neg | **−0.0535** [−0.058,−0.049] neg | +0.0031 [−0.006,+0.013] indet |
| 25%   | 32 | **−0.0828** [−0.090,−0.076] neg | **−0.0731** [−0.078,−0.068] neg | +0.0097 [+0.002,+0.018] pos |

- **H_C < 0 in all 6 configs** (CIs exclude 0): learned clusters retain *less*
  decode-oracle utility than their occupancy-matched random control.
- **H_P < 0 in all 6 configs** (CIs exclude 0): **position bins are ALSO worse
  than their own occupancy-matched random control.**
- **G_PC** (position − cluster) is **indeterminate** in 4/6 configs and only
  weakly positive at C=32 — position and cluster are essentially **tied**.

## What changed from the (superseded) remaining-prefill diagnostic

The prefill diagnostic (`docs/G1_PREFILL_DIAGNOSTIC.md`) appeared to show "position
beats cluster." Two corrections overturn that:
1. **Correct oracle horizon** — decode window (`K_max=64`), not remaining-prefill.
2. **Correct control for position** — position must be compared to *its own*
   occupancy-matched random (`H_P`), not to the cluster-matched random. Under
   `H_P`, position bins have **negative** headroom too.

So the corrected, statistically-proper conclusion is **not** "position beats
cluster." It is: under the decode oracle + frozen proportional-to-occupancy
allocation, **neither learned clusters nor position bins beat random
occupancy-matched partitions**, and the two structured groupings are ≈ tied.

## Reading (protocol §3.7) and mechanism

Matches **"Position ≈ random ≈ clusters → grouping contributes little; utility
lives in the selector/allocation; pivot to selector-centric framing,"** here in
its stronger form: both structured groupings are *below* random. Mechanism
(reviewer #6): random partitions spread importance so per-group top-k ≈ global
top-k ≈ ceiling; any structure (cluster OR position) that concentrates importance
is under-served by occupancy-proportional quotas. This is a **Grouping ×
Allocation interaction**, not evidence that either grouping lacks structure.

`H_C < 0` → δ = γ·H_C is not a valid equivalence margin → §3.5.1 fallback:
`delta_frozen=false`, `eval_authorized=false`; the eval command refuses.

## Decision needed (eval remains locked)

Given both H_C and H_P are robustly negative and position ≈ cluster:
(a) pivot to the selector/allocation-centric framing; or (b) open the
Grouping × Allocation study (vary the allocation rule — needs a §3.2 amendment);
or (c) authorize a **descriptive** eval-split run (not an equivalence test) via a
signed amendment to confirm the pattern on held-out eval.
