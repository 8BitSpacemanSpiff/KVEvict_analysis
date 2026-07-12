# New-VM G1 Result Replication Report

Date: 2026-07-12

Reproduces the accepted G1 δ-margin validation on the new VM from the
**bit-exact recovered** capture, and compares to the committed canonical result.
Does **not** overwrite or relabel the original canonical G1 result.

## Inputs

| | Canonical | Recovery |
|---|---|---|
| Capture run | `results/g1_longbench_capture/20260711T203258Z` | `results/g1_longbench_capture/20260712T054705Z` (bit-exact, see NEW_VM_CAPTURE_RECOVERY_REPORT.md) |
| Validation result | `results/g1_validation/20260711T203937Z/g1_delta_validation.json` | `results/g1_recovery_validation/20260712T060026Z/g1_delta_validation.json` |
| Config | `configs/g1_validation.yaml` | `configs/g1_validation_recovery.yaml` (identical params) |
| Software | torch 2.11.0+cu130 | torch 2.11.0+cu128 (deviation; numerically inert here) |

## Result: EXACT MATCH

**Max absolute difference across every point estimate AND every confidence-interval
bound (H_C, H_P, G_PC × 6 configs) = `0.000e+00`.** (Bit-exact oracle tensors +
fixed bootstrap seed ⇒ identical bootstrap distribution.) The 1e-4 stop-condition
tolerance is satisfied with zero error.

| budget | C | canon H_C | rec H_C | canon H_P | rec H_P | canon G_PC | rec G_PC |
|---|---|---|---|---|---|---|---|
| 12.5% | 8  | -0.069638 | -0.069638 | -0.072364 | -0.072364 | -0.002722 | -0.002722 |
| 12.5% | 16 | -0.104165 | -0.104165 | -0.094648 | -0.094648 | +0.009512 | +0.009512 |
| 12.5% | 32 | -0.143298 | -0.143298 | -0.124120 | -0.124120 | +0.019147 | +0.019147 |
| 25%   | 8  | -0.041311 | -0.041311 | -0.045538 | -0.045538 | -0.004226 | -0.004226 |
| 25%   | 16 | -0.061767 | -0.061767 | -0.059013 | -0.059013 | +0.002749 | +0.002749 |
| 25%   | 32 | -0.086807 | -0.086807 | -0.078373 | -0.078373 | +0.008431 | +0.008431 |

(Full-precision committed values; the handoff's 3-decimal table rounds these.)

## Gate-level fields (all match)

| field | canonical | recovery |
|---|---|---|
| delta_frozen | False | False |
| status | negative_cluster_headroom_2of3_all_budgets | negative_cluster_headroom_2of3_all_budgets |
| eval_authorized | False | False |
| n_validation_docs | 32 | 32 |
| importance_key | oracle_sum | oracle_sum |

## Interpretation (unchanged from canonical)

- Learned clusters lose oracle utility vs occupancy-matched random partitions
  (H_C < 0, CI entirely below 0 for all 6 configs).
- Position bins lose oracle utility vs their matched random partitions
  (H_P < 0, CI entirely below 0 for all 6 configs).
- Position bins ≈ learned clusters overall (G_PC small; sign varies with C).
- δ not frozen; **eval remains locked** (`eval_authorized=False`).

The accepted **Grouping × Allocation interaction** interpretation is reproduced
and stands. Proceed to the allocation study (feature/g1-grouping-allocation).
