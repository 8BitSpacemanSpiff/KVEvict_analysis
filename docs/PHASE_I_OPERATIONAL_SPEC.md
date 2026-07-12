# Phase I — Operational Specification (FROZEN before implementation)

Status: **FROZEN pre-registration.** Date 2026-07-12. Branch feature/geometry-simbin-study.
Purpose: task-aligned downstream validation of SimBin-style KV eviction vs global KeyDiff
under a real bounded KV cache, on the frozen 32 LongBench validation documents. **Standard
greedy generation. Final eval (holdout/eval_v2) remains UNTOUCHED.**

## 0. Universe & generation
- **Documents:** exactly the frozen 32 validation docs in `data_manifests/g1_longbench_v1.json`
  (context/question/answers hash-verified). No eval, no holdout.
- **Model:** `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f…`, Transformers 4.53.0, BF16,
  eager (chunked-eager, bit-identical) for prefill.
- **Prompt:** the same `prompt_token_spans` template used in G1 (context + question + answer cue).
- **Generation:** **greedy** (`do_sample=False`, `num_beams=1`), `max_new_tokens` = the LongBench
  per-dataset standard (`{narrativeqa:128, qasper:128, multifieldqa_en:64, hotpotqa:32,
  2wikimqa:32, musique:32}`). Stop on EOS. Deterministic.
- **Metric:** LongBench official per-dataset metric (all six are QA → `qa_f1_score` after the
  standard normalization). Report per-dataset and the macro average over datasets.

## 1. Frozen SimBin operational semantics (every ambiguity resolved)

1. **Key space:** post-RoPE keys as stored in the KV cache. Per (layer, KV head).
2. **Centring / when the mean is recomputed:** at **every block boundary**, the mean is
   **recomputed over the CURRENT key set** = (retained cache ∪ incoming block) for that
   (layer, head); keys are centred by this fresh mean before hashing. (Matches the SimBin
   algorithm; no frozen/stale mean.)
3. **Rehash policy:** at every block boundary **ALL current keys (retained ∪ incoming) are
   re-centred and re-hashed** with the current bit count. Full rehash each block (bins are
   recomputed, not carried).
4. **Hyperplanes:** SVD-orthogonal from a seeded Gaussian, generated **ONCE per (layer, head,
   seed)** as a **nested max-bit basis** (`max_bits = ceil(0.5·log2(max_prompt_len)) = 8`);
   for a given `num_bits` use the first `num_bits` columns. **Fixed globally** (never
   regenerated per block). **3 frozen seeds {0,1,2}; results median-collapsed across seeds.**
5. **Bin count / √T uses which length:** `num_bits = round(0.5·log2(K_now))`, where
   `K_now = |retained cache ∪ incoming block|` — i.e. the **current key-set size being hashed**
   (recomputed each block). Possible bins = 2^num_bits ≈ √K_now.
6. **Allocation (Webster) timing:** at every block boundary, after appending the incoming
   block, if `size > budget` then `E = size − budget` evictions are **Webster-apportioned by
   bin occupancy** and the **oldest-within-bin** tokens are evicted. Cache is held ≤ budget
   after each block.
7. **Block size:** **128** (uniform across all methods).
8. **Cache budget:** target retained size `= max(round(frac · prompt_len), protected_floor)`,
   for `frac ∈ {0.25, 0.125}`; identical for every method. `protected_floor` = protected
   tokens (below).
9. **Sink / recent protection (uniform across ALL arms for fairness):** the first **4**
   context tokens (sinks) and the most recent **128** tokens are **never evicted** (excluded
   from the eviction pool; counted within the budget). Applied identically to SimBin, KeyDiff,
   and baselines so the comparison isolates grouping/allocation, not protection.
10. **Eviction granularity = PER LAYER (same retained token set across all KV heads).** A real
    transformers KV cache is one shared tensor `[batch, kv_heads, seq, dim]` per layer, so
    ragged per-head eviction is not supported operationally. Therefore, for the real cache:
    - **SimBin (operational):** partition using the **per-layer concatenated-head centred key**
      `k̃_i = concat_h(k_{ih} − μ_{ℓh}) ∈ R^{H·d}` (H·d = 1024); one hyperplane basis of dim
      1024 per (layer, seed); one partition per layer; Webster + oldest-within-bin as above.
    - **KeyDiff (operational):** per-layer score = **mean over KV heads** of the exact
      normalized-anchor score; keep highest up to budget.
    This is an operational choice for a shared cache and is DISTINCT from the offline per-head
    utility estimand (F/G, which was a scalar, not a live cache); it is documented as such and
    not presented as identical to the offline SimBin.

## 2. Arms (all under the same budget + protection)
- **full_kv** — no eviction (accuracy ceiling / reference).
- **recent** — evict globally oldest (StreamingLLM-style sink+recent window).
- **keydiff** — global exact normalized-anchor KeyDiff (`−cos(k, mean normalize(k))`),
  blockwise: at each boundary keep the highest-score tokens up to budget (BlockPress-style,
  scoring retained ∪ incoming).
- **simbin** — centred post-RoPE LSH + Webster-evictions + oldest-within-bin (the frozen
  semantics above), median over 3 hyperplane seeds.
- (optional) **simbin_keydiff_within_bin** — SimBin bins, KeyDiff-within-bin selector, if time.

## 3. Diagnostics recorded per (doc, arm, budget)
- LongBench score; realized cache size; #generated tokens; generation failures.
- **Retained combined decode-oracle utility** (from the existing G1 oracle tensors restricted
  to the retained context set at the 5 oracle layers) — needed for the trigger test below.
- Bin occupancy CV/entropy (SimBin); sink/recent retention; per-seed range (SimBin).

## 4. Statistics
Per document; example-clustered bootstrap over the 32 docs; 95% CIs; per-dataset + macro.
Primary paired contrast: **simbin − keydiff** LongBench macro score.

## 5. Trigger for the oracle-split extension and Phase D.2
Run the decode-oracle self-split extension and Phase D.2 **only if** SimBin **beats** KeyDiff
downstream (paired CI > 0) **while retaining LESS combined oracle utility** than KeyDiff.
Otherwise both remain deferred.

## 6. Validation before the real run
Blockwise trajectory correctness: (a) budget invariant — cache ≤ budget after every block;
(b) protection invariant — sink4 + recent128 never evicted; (c) eviction conservation; (d)
determinism (fixed seeds); (e) a short greedy generation matches an un-evicted run when
budget ≥ prompt length (no-op eviction); (f) non-interference of the eviction hooks on logits
when budget ≥ prompt length. Then dry-run one document per arm, then all 32.

## 7. Outputs
`docs/PHASE_I_OPERATIONAL_SPEC.md` (this), `docs/SIMBIN_STYLE_LONGBENCH_VALIDATION.md`,
`results/simbin_downstream_validation/<run_id>/`. Archive raw generations + scalars with
SHA-256; commit summaries + checksums. **Then proceed to Phase J (paper decision).**
