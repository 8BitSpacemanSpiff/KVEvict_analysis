# Protocol Amendment — G1 dataset: LongBench (2026-07-11)

**Type:** pre-result amendment to the frozen Gate Protocol v1.3 (Amendment Log §10).
**Status:** applied before any G1 gate result is scored on LongBench.

## Change

> G1 custom eight-question-per-document validation is replaced by fixed standard
> LongBench QA examples. Each LongBench example is one independent context–question
> unit. The official question and prompt template are used unchanged. Statistical
> bootstrap units are LongBench examples. Controlled positional balance is studied
> separately with Passage Retrieval, RULER or NIAH.

## Consequences (carried forward unchanged)

- The DECODE-based LU-KV oracle (Eq. 4, `max` over recorded single-token decode
  queries, W_O-projected value, FP32, correct GQA, no sink padding) is retained.
- Capture / statistics / testing / reproducibility requirements are retained.
- **G1 grouping candidates are ONLY the frozen context-token span** of each
  LongBench prompt — task instruction, question, answer-cue and generated tokens
  are excluded from clusters, position bins, random controls and the ceiling.
- Because each example has one official question, there is **no per-question
  averaging**; the bootstrap unit is the example.
- The custom question builder / approval / evidence-span validator / eight-question
  aggregation are moved to `experimental/` and are not on the LongBench path.
- Eval and `eval_v2` remain locked/untouched.

## Datasets (initial G1 validation)

`narrativeqa, qasper, multifieldqa_en, hotpotqa, 2wikimqa, musique` — official
`THUDM/LongBench` context/question/prompt-template/reference-answer, unchanged.
Length strata by natural prompt length (no truncation): **4K band ≈ 3K–6K tokens**,
**16K band ≈ 12K–20K tokens**; 16 examples/stratum for the initial gate, balanced
across datasets. Revised bands, if needed for supply, are documented and frozen
before capture. `passage_retrieval_en` / RULER / NIAH are a separate later
controlled positional experiment.

**Selection:** a **deterministic ID-ordered subset** (examples sorted by stable
`_id`, round-robin across datasets); there is no random sampling. LongBench is
pinned to revision `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`.

**Interpretation caveat:** the task composition differs between the 4K and 16K
strata (e.g. narrativeqa/musique appear only at 16K because their prompts are
long). Therefore **4K-vs-16K differences are descriptive robustness results, not a
pure causal effect of context length.** The pooled G1 comparison across all
examples remains the primary result.

## Amendment Log entry (append to protocol §10)

| Date | Section | Change | Reason | Data affected? |
|------|---------|--------|--------|----------------|
| 2026-07-11 | §3.3 G1 data | Replace custom 8-questions/doc with standard LongBench QA examples (one context–question unit per example; official template; bootstrap unit = example; context-span-only grouping). | Standard, third-party, non-authored questions remove question-construction bias and use the official retrieval benchmark. Pre-result. | None (pre-result; no G1 gate scored under the old scheme) |
