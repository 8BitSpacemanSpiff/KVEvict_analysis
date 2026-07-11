# Response to the fifth G1 review — CODE + tests (canonical capture NOT run)

Three blockers + two statistical cleanups + the reporting fix, all addressed. Ran
ONLY CPU + short GPU/parity tests. **Canonical capture NOT run** — blocked until
the 64 validation questions are manually approved (I cannot self-approve).

| # | Item | Fix |
|---|------|-----|
| **1** | Evidence spans could point to wrong captured tokens (decode→re-tokenize) | `build_g1_questions.py` now derives spans from the **original** `return_offsets_mapping` — never decode-then-re-tokenize. Each record stores `evidence_token_ids_sha256`; verified that the builder hash **recomputes-matches** the validator's hash from the actual context ids. No duplication and no cross-quartile borrowing: a quartile with <2 distinct sentences yields `needs_manual_evidence` placeholders (none needed on the current holdout). |
| **2** | Capture only checked approval + span bounds | New `question_validator.py` runs **before the model loads** and asserts: exactly 8 questions, unique indices 0–7, **exactly 2 per quartile**, distinct in-quartile spans, `evidence_token_ids_sha256` recomputed from actual context ids, **non-empty answer absent from the question**, all approved, and manifest version + tokenizer/model identity match. Verified it **rejects** the current pending manifest. |
| **3** | Parity test coverage vacuous | Now asserts `len(full_tokens) == 12` (actually reached max_new) and, for early-EOS, `len(early_tokens) < 40` **and** `early_tokens[-1] == period`. Passes. |
| **4** | `rand_position` seed depended on the clustering seed | Position quantities (`f_position`, `f_rand_position`) computed **once per (doc,layer,head,C,budget)**; `rand_position` draw seeds exclude the clustering seed. |
| **5** | Delta rule was all-six-configs | Replaced with the protocol's **per-budget two-of-three-C** rule (`per_budget_2of3` in the record); every C still reported; `delta_frozen` requires ≥2/3 positive-with-margin C in **each** budget. |
| **6** | "max over 64 decode steps" | Metadata now: "up to 64 generated tokens; oracle = max over the recorded single-token (q_len==1) decode queries." `num_generated_tokens` and `recorded_decode_queries` already stored separately. |

**Tests (allowed):** 33 CPU unit + short GPU (parity, T12) — all pass. Validator
verified to reject the pending manifest and to hash-match evidence spans.

**Still blocked on you:**
- **Manual approval of the 64 validation questions** — regenerated
  `g1_questions_v1.json` is all `pending`; the drafts are auto-generated masked-
  cloze prompts. Please review/rewrite into proper retrieval questions and set
  `human_review_status="approved"`. Capture refuses otherwise. I can generate
  stronger model-written candidates for your approval on request; I won't self-approve.
- Canonical decode-oracle capture + validation (from the clean commit).
- `eval_v2` sealed; Grouping × Allocation awaits your §3.2 amendment. Eval locked.
