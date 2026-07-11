# Response to the G1 code review

All three blocking findings and the high/secondary items were addressed in the
reviewer's required patch order. Eval was NOT scored. Validation was re-run with
the corrected true oracle.

| # | Finding | Resolution |
|---|---------|-----------|
| **1** | "Oracle" was Expected Attention, not LU-KV Eq. 4 | **Relabeled** the wrapper as `ExpectedAttentionImportance` (deployable heuristic); fields → `expected_attention_{sum,max}`; test → `test_expected_attention_equivalence`. **Implemented** the true oracle `poscluster/oracle/lukv_oracle.py`: `I_j = max_{k>j} A_{k,j}·‖v_j W_O^{(h)}‖` (actual future attention, W_O-projected value), confirmed against the paper's Eq. 4. |
| **2** | GQA sum applied ε at the wrong stage | Epsilon + value-norm now applied **per query head** before aggregation. `mean` == upstream (bf16 reorder residual ~2e-3); `sum` == G·`mean` **exactly** (verified). |
| **3A** | `near_zero = headroom <= 3·sd` labels every negative as near-zero | **3-way classification** from the headroom bootstrap CI: `positive` (ci_low>0) / `negative` (ci_high<0) / `indeterminate`. |
| **3B** | Bootstrap SD came from the wrong estimand | **Two separate clustered-document bootstraps** with percentile CIs: `headroom = cluster − random` and `position_gap = position − cluster`. |
| **4** | `FROZEN=true` unconditional | New schema `{validation_complete, delta_frozen, status, eval_authorized}`; `delta_frozen` only if positive headroom + delta>noise. **Eval mode refuses** unless `delta_frozen` or a signed amendment. |
| **5** | Random seeds reused across units | Per-unit seed `stable_hash(doc,layer,head,C,clustering_seed,budget,control_type,draw)`; derived seeds saved in every record. |
| **6** | Negative headroom ≠ "grouping useless"; allocation interaction | Documented in the finding as a Grouping×Allocation interaction under the frozen proportional allocation; not over-claimed. |
| **7** | Invalid ceiling silently hidden (`U_none or 1.0`) | Now **asserts** `U_none` finite & >0 and importance finite & non-negative before scoring (raises otherwise). |
| **8** | Sink treatment implicit | True oracle uses **no artificial sink padding** — real Eq. 4 importance for every token (documented). |
| **9** | Add statistical unit tests | Added: Eq. 4 core vs brute force (chunk-invariant, future-window, projected norm); per-unit seed uniqueness; separate bootstrap CIs; positive→frozen / negative→never-frozen; invalid-importance rejection; **T12** future-leakage separation. |

**Future-query horizon (open, flagged):** we use all remaining-prefill queries
`k>j`; the paper's `K_max` decode window length is unspecified. A bounded
`future_window` is supported; awaiting confirmation.

Test status: 31 CPU unit tests + 4 GPU integration tests (expected-attention
equivalence, true-oracle integration, T12 leakage, chunked-eager) pass.
