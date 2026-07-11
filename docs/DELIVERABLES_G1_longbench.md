# G1 LongBench switch — deliverables for review (canonical capture NOT run)

Implementation, manifest, and short tests complete. **Canonical G1 capture/validation
NOT run.** Eval and eval_v2 untouched. Per the required deliverable list:

### 1. Protocol amendment
`docs/AMENDMENT_G1_longbench.md` — G1 custom questions replaced by standard
LongBench examples (one context–question unit; official template; bootstrap unit =
example; context-span-only grouping). Kept as a separate doc so the G0-frozen
protocol hash is undisturbed.

### 2. Exact commit hash
See the commit that adds this file (printed on push). Runs abort unless the tree
is clean and record the full SHA + `git_dirty=false`.

### 3. LongBench source revision
`THUDM/LongBench` @ `5e628be450b7e67fb7ae6e201bd6d8f7056f7672` (recorded in the
manifest and every capture artifact). Prompt templates: official
`config/dataset2prompt.json`, sha256 `56d22ad4f382169c…` (`poscluster/longbench/`).

### 4. Deterministic validation manifest
`data_manifests/g1_longbench_v1.json` — 32 examples; fixed `select_seed`,
`_id`-sorted, round-robin balanced. Each record carries dataset, `_id`, split,
source revision, context/question/answer hashes, prompt-template hash, tokenizer +
model name/revision, prompt token count, context & question token spans, stratum,
and `example_token_ids_sha256`. Local official examples cached (git-ignored) with
hashes for reproducible, hash-checked capture.

### 5. Dataset / stratum counts
- **4K band (3K–6K tok), 16 examples:** qasper 4, multifieldqa_en 4, hotpotqa 4, 2wikimqa 4.
- **16K band (12K–20K tok), 16 examples:** narrativeqa 3, multifieldqa_en 3, hotpotqa 3, 2wikimqa 3, qasper 2, musique 2.
- Token range 3033–17626. (narrativeqa/musique prompts are long → absent from 4K; balanced as evenly as supply allows, per amendment.)

### 6. Prompt / context-boundary example
`qasper_4k_0012658ce2`: prompt 4670 tokens → **context tokens [81..4573]** (4493,
the only grouping candidates), question tokens [4649..4667]; instruction [0..80]
and answer-cue excluded. Verified by `test_context_span_exclusion`.

### 7. Unit-test results
**33 CPU unit tests pass**, incl. the deterministic LongBench manifest/hash test,
per-unit random-seed uniqueness, seed-median aggregation, separate-bootstrap
estimands, two-of-three-C decision, budget conservation, and single-vector
ceiling/normalization.

### 8. GPU parity-test result
`test_decode_oracle_parity` **passes**: native `generate(output_attentions)` vs
patched recorder — identical tokens, `recorded_decode_queries == generated-1`,
oracle + top-k ranking match over the context span; full-length (==12) and
early-EOS (<40, ends on EOS).

### 9. T12 result
`test_t12_leakage` **passes**: fixed context + varied question → context keys
identical, clustering ARI=1, decode oracle changes.

### 10. Eval / eval_v2 untouched
No eval or eval_v2 capture, scoring, download, or inspection. `g1.gates` eval mode
still refuses without a signed amendment + frozen δ.

### 11. Exact canonical command (to run later, on approval)
```bash
# 1) capture (validation split only, pinned revision, from a clean commit)
python -m poscluster.oracle.g1_capture --config configs/g1_capture.yaml
# 2) point configs/g1_validation.yaml:capture_run at results/g1_longbench_capture/<run_id>
# 3) validation (seed-median, three bootstraps, per-budget 2-of-3-C; δ frozen only if H_C CI>0)
python -m poscluster.gates.g1 --config configs/g1_validation.yaml
```

**Held:** canonical capture + validation await your review of this code and the
selected LongBench subset. Custom-question workflow archived under `experimental/`.
