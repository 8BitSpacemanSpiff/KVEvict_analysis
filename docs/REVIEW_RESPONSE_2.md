# Response to the second G1 code review (decode-oracle rerun)

All six findings addressed in the reviewer's order. Eval NOT scored.

| # | Finding | Resolution |
|---|---------|-----------|
| **1** | Wrong future-query horizon (remaining-prefill, not decode) | Implemented the **decode-based** LU-KV oracle (`poscluster/oracle/decode_oracle.py`) matching the official `curve_data/step1_llama.py`: append `question+" Answer:"`, generate `K_max=64` (do_sample, temp 0.7, seeded), oracle = max over decode steps of attention × per-layer-normalized W_O-projected value norm, GQA sum(primary)/max(diag). Context keys captured before the question. Generated token ids + seeds saved. The remaining-prefill run is retained + **relabeled** `docs/G1_PREFILL_DIAGNOSTIC.md`. |
| **2** | Claimed ordering "position ≥ random ≥ cluster" unsupported | **Withdrawn.** The decode-oracle result reports the three correct paired estimands; position does **not** beat random (H_P<0), and position ≈ cluster. |
| **3** | Position needs its OWN matched-random baseline | Added the three clustered bootstraps: **H_C = C − R_c**, **H_P = P − R_p**, **G_PC = P − C**, each with point + 95% CI + status. |
| **4** | Seeds averaged as independent | Clustering seeds now **collapsed by median** within (doc,layer,head,C,budget) with ranges reported; documents bootstrapped over seed-collapsed units. Per-question oracle averaged within document at capture. |
| **5** | T12 must use the decode oracle | Rewrote T12: context fixed, vary only the appended question; context grouping bit-identical (ARI=1), decode-oracle importance changes. |
| **6** | Add attention parity test | `tests/integration/test_attention_parity.py`: recomputed fp32 attention vs eager model — max_abs 6.7e-3, cos 0.999997, max-future rank agreement 0.81 (documented). The decode oracle itself uses the model's native `output_attentions` (no recomputation). |

**Questions (frozen before rerun):** `data_manifests/g1_questions_v1.json` — 8 per
doc, 2 per document quartile, grounded in quartile snippets; deterministic seeds.

**Result (decode oracle):** H_C<0 and H_P<0 in all 6 configs (CIs exclude 0);
G_PC indeterminate/≈0. Neither clusters nor position bins beat their matched-random
controls; position ≈ cluster. δ not frozen; eval locked. See
`docs/G1_DECODE_ORACLE_FINDING.md`.

**Project decisions honored:** decode-only K_max=64; prefill run kept as
supplementary; eval locked; paper pivot not decided. Test status: 31 unit + 5 GPU
integration tests pass.
