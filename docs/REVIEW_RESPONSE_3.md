# Response to the third G1 review — CODE CHANGES ONLY (not yet run)

Per instruction: the code changes below are implemented for review. **No capture,
validation, or eval was run.** The canonical decode-oracle rerun waits for your
approval. Files compile and import; unit/GPU tests were **not** executed yet.

| # | Finding | Change |
|---|---------|--------|
| **1** | Per-question utility must be select-then-average (top-k is nonlinear) | Capture now stores **per-question** oracle vectors `oracle_sum_perq`/`oracle_max_perq` `[n_q, ctx]` (no averaging). `g1._score_pair` computes utility **per question**, averages within document/seed, then median over seeds, then document bootstrap. New unit test `test_score_pair_per_question_select_then_average`. (Requires a fresh capture — the old files discarded per-question vectors.) |
| **2** | Custom sampling loop ≠ `model.generate` | `decode_oracle.py` now uses **`model.generate(do_sample=True, temperature=0.7, max_new_tokens=64, pad_token_id=eos)`** for token selection/EOS. Attention is recorded by a context-managed patch of the eager interface (`decode_recorder.py`) — the analogue of the official `custom_attn_forward_wrapper` (chunks long prefills, records decode-step attention). Parity test `test_decode_oracle_parity.py` compares the recorder to an `output_attentions` reference (token ids, decode-query count, oracle maxima). |
| **3** | Questions were arbitrary 12-token fragments | `build_g1_questions.py` now grounds each question in a **complete sentence** per quartile, 4 factual + 4 paraphrased, with an **expected answer span** stored. Generated answers are also saved (`decode_oracle` returns `answer_text`). Human review flagged as recommended before the canonical run. |
| **4** | Artifacts recorded the parent commit (dirty-tree run) | `poscluster/utils/provenance.py`: `require_clean_tree()` **aborts** a scientific run if `git status --porcelain` is non-empty; runs record full SHA + `git_dirty=false` + `canonical` + config/manifest/source hashes. Wired into `g1_capture` and the `g1` gate (override only via explicit `allow_dirty`). |
| eval | Eval contexts were already oracle-captured | `build_eval_v2_manifest.py` creates a **fresh sealed `eval_v2`** holdout, disjoint from G0 **and** the g1 holdout; marked "do not capture/inspect until methodology frozen." The current g1 eval docs are demoted to a secondary holdout. (Builder not run.) |

## Aggregation order now implemented (reviewer #1)

```
oracle vector per question (kept separate at capture)
  -> utility per question  (group + top-k select + sum)
  -> average over questions within (doc, layer, head, C, seed)
  -> median over clustering seeds within (doc, layer, head, C, budget)
  -> clustered-document bootstrap (H_C, H_P, G_PC)
```

## Not done yet (awaiting your go-ahead)

- Run `build_g1_questions.py` (regenerate questions) — needs a quick look, since
  sentence selection is automatic.
- Run the decode-oracle **capture** and **validation** from a clean commit.
- Run the unit + GPU test suite.
- `build_eval_v2_manifest.py` (kept sealed).
- The **Grouping × Allocation** study (occupancy-proportional vs equal vs
  oracle-profile-optimal vs EA-profiled vs KeyDiff-profiled) — a §3.2 amendment;
  I will scaffold it only after you open the amendment.

Eval remains locked.
