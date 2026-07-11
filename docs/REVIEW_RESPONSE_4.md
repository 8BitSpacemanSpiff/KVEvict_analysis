# Response to the fourth G1 review — CODE + tests (canonical capture NOT run)

Four blockers + smaller items fixed. Ran ONLY CPU tests and short dev-scale GPU
tests (parity, T12) — **the canonical validation capture was NOT run** and stays
blocked pending manual approval of the questions.

| # | Blocker | Fix |
|---|---------|-----|
| **1** | Questions must come from the exact token-truncated context, not quote the answer/full sentence, be approved | `build_g1_questions.py` rebuilt: tokenizes+truncates to the captured context, locates sentences + **token spans**, picks 2 distinct evidence per **token quartile**, emits DRAFT questions that omit the answer, `human_review_status="pending"`, storing answer + evidence + `evidence_token_start/end`. **Capture refuses** any question not `approved` or whose evidence span is out-of-context. |
| **2** | Parity test not independent; wrong decode-query count | `test_decode_oracle_parity.py` rewritten: **reference** = unpatched native `generate(output_attentions=True)`, oracle from **decode steps only** (`attentions[1:]`); **candidate** = recording patch, same RNG. Asserts identical tokens, `recorded_decode_queries == max(num_generated-1, 0)`, oracle + top-k ranking match. Covers full-length **and early-EOS**. |
| **3** | Capture didn't filter split | `configs/g1_capture.yaml` gains `data.split: validation` + `expected_n_docs: 8`; capture filters to the split and **asserts exactly 8 validation docs, all validation**; never touches eval/eval_v2. |
| **4** | Ratio-of-means instead of average-of-ratios | `g1._score_pair` now computes `f_g(q) = U_g(q)/U_none(q)` **per question**, then averages the fractions; seeds median the fractions. New numerical unit test proves it equals average-of-ratios and differs from ratio-of-means. |

**Smaller items:** capture asserts the frozen **context token-ID hash**
(`token_ids_sha256`); recorder disarmed in a `finally`; **`num_generated_tokens`
recorded separately from `recorded_decode_queries`**; stale docstrings fixed
(`g1.py` methodology; `lukv_oracle.py` marked SUPPLEMENTARY, not the gate oracle).

**Tests run (allowed):** 33 CPU unit + 6 short GPU integration — all pass,
including the independent native-vs-recorder parity and the average-of-ratios test.

**Held (awaiting review + approval):**
- **Manual approval of all 64 validation questions** — the regenerated
  `g1_questions_v1.json` is all DRAFT/`pending`; I cannot self-approve. Please
  review/rewrite (they are auto-drafted cloze/lead prompts) and set
  `human_review_status="approved"`.
- Canonical decode-oracle capture + validation (from the clean commit).
- `eval_v2` remains unbuilt/sealed.
- Grouping × Allocation study — awaits your §3.2 amendment.

Eval remains locked.
