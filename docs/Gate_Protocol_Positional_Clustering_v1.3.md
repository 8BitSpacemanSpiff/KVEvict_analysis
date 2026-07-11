# Gate Protocol: Positional Structure in Key-Space Clustering for KV-Cache Eviction

**Status:** FROZEN v1.3 — frozen 2026-07-11 (researcher GO after F1). This document and the pre-freeze clarifications in the Amendment Log (§10) are now immutable; the accompanying document manifest, T3 spec, and environment are pinned. (v1.1: P1/P3 thresholds ≥14/20; prediction baselines; δ as practical equivalence. v1.2: per-pair median reduction; clustered document bootstrap; all-C/all-seed G1; occupancy-specific random controls. v1.3: synthetic interventions restricted to changes in relative rotary geometry; global-offset invariance added as a negative control; P3 tests reproduction within real-positive pairs; P4 replaced by layer-coverage; held-out position prediction and bootstrap recomputation clarified.)
**Freeze policy:** Once frozen, this document is immutable. Any change requires an entry in the Amendment Log (§10) stating what changed, why, and whether any already-collected data is affected. Amendments made after seeing results must be labeled post-hoc in any eventual writeup.

---

## 1. Working Question

> Do key-space clusters provide semantic structure useful for KV-cache compression, or are their gains largely explained by RoPE-induced positional partitioning and coverage?

The paper's central claim is **functional**, not geometric: positional structure — not semantic clustering — is responsible for eviction utility. Establishing it requires both gates below. G0 alone establishes only geometry.

### 1.1 Scope (frozen)

**In scope (contingent on gates):** quantitative decomposition of positional/semantic/lexical structure in key clusters; content–position counterfactuals; grouping × selection factorial with oracle column; equivalence testing of position bins vs. learned clusters.

**Explicitly out of scope for this paper:**
- Anchor-drift / centroid-contamination study — runs as **exploratory** work in parallel. Promotion into the paper requires (a) a strong observed effect and (b) independent replication on a held-out model or dataset. No pre-committed numeric threshold. If promoted, the mandatory control is excess drift: `D_excess(t) = d(c_t^compressed, c_t^full)` — raw temporal drift cannot distinguish eviction bias from ordinary content shift.
- Global / shrunk / de-RoPE centroid anchor family (Paper B).
- Query-shaped diversity eviction as a selector arm. It enters only after passing its own proxy-validation gate. The G1/Experiment-3 harness must accept a new selector as a config change (§8.3).
- RoPE frequency-band ablation (optional advanced analysis; only if G0 passes strongly).

### 1.2 Positioning constraint (frozen)

The introduction/related work must explicitly draw the novelty boundary: prior work (A2ATS, AnTKV, RoPE-decoupling methods) establishes that RoPE entangles position into post-RoPE key geometry for quantization/codebook purposes; ClusterKV explicitly interprets its key clusters as semantic. What is untested is **which component of cluster structure drives retention utility**. Do not claim the assumption "has never been verified"; claim the positional-vs-semantic decomposition and its functional consequence are unresolved.

---

## 2. Gate G0 — Does RoPE induce positional clustering?

**Question answered:** Does rotary position embedding create position-aligned cluster structure in key space?
**Question NOT answered:** whether clusters lack semantics, whether position dominates semantics, whether positional structure causes eviction gains, or whether clustering can be replaced by position bins. A G0 pass licenses continuing to G1, nothing more.

### 2.1 Model and data

- **Model:** Llama-3.1-8B-Instruct (primary). Mistral-7B-v0.3 as fallback if capture tooling issues arise. (Same model must carry into G1.)
- **Documents:** ≥ 20 natural-text documents spanning ≥ 2 domains (e.g., long-form articles + technical docs), at ≥ 2 prompt lengths (e.g., ~4k and ~16k tokens), truncated to fit context.
- **Capture:** pre-RoPE and post-RoPE key tensors per layer/KV-head, with token position, token ID, and document ID.

### 2.2 Layer/head sampling (systematic, not curated)

- Layers: early / middle / late — layers {2, 8, 15, 22, 29} (5 layers).
- KV heads: 4 per selected layer, chosen by fixed index {0, 2, 4, 6}, **not** by inspection.
- Total: 20 layer–head pairs (within the specified 12–16+ range; report all, no dropping).

### 2.3 Clustering

- **Algorithm:** spherical k-means on L2-normalized keys (cosine geometry).
- **Cluster counts:** C ∈ {8, 16, 32}, all reported.
- **Seeds:** 3 seeds per configuration; report median and range.
- No additional clustering algorithms at gate stage.

### 2.4 Conditions

For the **same captured pre-RoPE keys**:
1. **Pre-RoPE** (no rotation).
2. **Real post-RoPE** at original positions.
3. **Synthetic relative-geometry interventions:** same keys assigned to alternative positions, `k̃(p') = R_{p'} · k_pre`, under both of the following frozen schemes:
   - **Uniform random position permutation:** reassign the observed position indices across tokens, preserving the position distribution while breaking the original content–position pairing.
   - **Position scaling:** `p'_i = 2p_i` (or the model-supported modulo-safe equivalent if required by the RoPE implementation), which systematically changes relative rotary phase separation.

   For every synthetic condition, positional AMI is computed against the **synthetically assigned positions `p'`**, never the tokens' original positions.
4. **Global-offset invariance negative control:** apply `p'_i = p_i + Δ` with one common Δ for every token. Because this is a shared orthogonal rotation, spherical k-means must be invariant up to cluster-label permutation when the same seed and equivalent initialization are used. Assert unchanged AMI and adjusted Rand index = 1 within numerical tolerance. This condition is an implementation self-test and is **excluded** from `Δ_synth_lh` and all gate decisions.
5. **Optional:** synthetic rotation under alternative bases θ ∈ {10k, 100k, 500k}. Geometric intervention only — says nothing about trained adaptation (§7.2).

### 2.5 Two analyses, fixed roles (frozen)

- **Re-fit clustering after rotation — PRIMARY for Q1.** Measures whether RoPE creates position-organized cluster structure.
- **Fixed-centroid reassignment — causal assignment-stability DIAGNOSTIC.** Centroids fit on real post-RoPE keys; the same key is synthetically moved between positions; measure reassignment rate `1 − P(c(x,p1) = c(x,p2))`.

Decide nothing else from these; do not swap their roles post hoc.

### 2.6 Primary metrics

Position labels: relative-position bins `r_i = floor(R · i/T)`, R = 16 (fixed).
1. **Adjusted Mutual Information** (AMI, not raw NMI) between cluster assignment and position bin.
2. Position-bin prediction accuracy from cluster ID, reported as **held-out balanced accuracy**. The cluster→position majority mapping is fitted on a document-training split and evaluated on disjoint held-out documents; bin occupancies may be unequal under truncation and variable document lengths. Compare against (a) global majority-class balanced accuracy and (b) a permutation null with cluster labels shuffled within document (≥ 1000 permutations). Each permutation repeats the complete fit-on-training / evaluate-on-held-out procedure. "Above chance" means exceeding the 95th percentile of this permutation null.
3. **ΔAMI = AMI(post-RoPE) − AMI(pre-RoPE)** per layer/head — the headline quantity.
4. Fixed-centroid reassignment rate under synthetic position moves.
5. Consistency: distribution of ΔAMI across all 20 layer–head pairs, all documents.

### 2.7 G0 pass conditions (all required)

**Per-pair reduction (frozen):** each layer–head pair (l,h) yields exactly one number per condition contrast by taking the median over all repeated measurements:

```
Δ_lh          = median over {documents d, cluster counts C, seeds s} of [ AMI_post(d,l,h,C,s) − AMI_pre(d,l,h,C,s) ]
Δ_synth_lh    = median over {d, C, s, causal schemes m}             of [ AMI_synth(d,l,h,C,s,m) − AMI_pre(d,l,h,C,s) ]
```

Here, `m` includes only the random-permutation and position-scaling interventions from §2.4.3. The global-offset condition in §2.4.4 is an invariance self-test and never enters `Δ_synth_lh`.


No condition on any subset of documents, C values, seeds, or schemes may substitute for these medians in the gate decision.

- P1. `#{(l,h) : Δ_lh > 0} ≥ 14` of 20 (frozen threshold; no post-hoc adjustment).
- P2. **Clustered document bootstrap** 95% CI above zero for the aggregate median Δ. For each bootstrap replicate, resample documents with replacement while keeping **all layer–head results from a sampled document together**; then recompute every `Δ_lh` from the resampled documents and finally take the median over the 20 recomputed pair values. The 95% CI of this aggregate statistic must lie above zero.
- P3. Let `P = {(l,h) : Δ_lh > 0}` be the real-positive pair set. Synthetic rotation must reproduce a positive effect in at least 70% of that set:

  ```
  #{(l,h) ∈ P : Δ_synth_lh > 0} / |P| ≥ 0.70
  ```

  Because P1 requires `|P| ≥ 14`, this tests reproduction of the observed positive phenomenon rather than allowing agreements among negative pairs to satisfy the gate.
- P4. **Layer coverage:** positive median effect must appear in at least 4 of the 5 sampled layers:

  ```
  #{l : median_h(Δ_lh) > 0} ≥ 4 of 5
  ```

  This prevents a result confined to one depth regime while avoiding the redundancy of the former "more than two pairs" condition.

**Fail:** any of P1–P4 unmet → the broad positional-clustering hypothesis is weakened; stop, reassess, do not proceed to G1 without an amendment-log entry explaining why.

### 2.8 Estimated cost

One capture run per document set + CPU clustering. Order of a weekend on a single GPU node.

---

## 3. Gate G1 — Is the positional component functionally responsible?

**Question answered:** Under an oracle selector, does simple positional partitioning reproduce the grouping utility of learned clusters?
**Question NOT answered:** downstream task performance. See circularity note §3.6.

### 3.1 Design

| # | Grouping | Selector |
|---|----------|----------|
| 1 | Learned key clusters (spherical k-means; configuration rule below) | Oracle |
| 2 | Equal-width position bins (bin count = C, matched per configuration) | Oracle |
| 3a | Random partitions matched to the **learned-cluster occupancy vector** (n_1, …, n_C) | Oracle |
| 3b | Random partitions matched to the **position-bin occupancy vector** | Oracle |
| 4 | **No grouping (ceiling)** | Oracle |

Row 4 is the unconstrained optimum; every grouping's U(g, oracle) is read against it. Its inclusion distinguishes "position ≈ clusters, both near ceiling" from "position ≈ clusters, both paying a large grouping tax" — different papers.

**Clustering configuration rule (frozen):** G1 runs **all** C ∈ {8, 16, 32} and **all 3 clustering seeds** from G0. No C or seed may be selected by its G0 geometry result (in particular, never by largest positional AMI). Per configuration, position bins use the same group count C. The §3.7 interpretation must hold for **at least 2 of the 3** C values to be claimed; if the outcome flips across C, report the dependence as a finding rather than choosing a value. Seed-level results enter as medians with ranges reported.

**Random baselines (frozen):** each grouping is compared against the random control matched to **its own** occupancy vector — clusters vs. 3a, position bins vs. 3b — so that group-size imbalance is never mistaken for useful structure. Both random controls are reported: `U(R_cluster-size, oracle)` and `U(R_position-size, oracle)`, each as the median over ≥ 20 random draws.

### 3.2 Allocation rule (frozen)

Retention slots per group: **proportional to group occupancy**, identical across rows 1–3. Allocation is a hidden third component of any grouped method; it is fixed here and becomes an explicit ablation axis only in the full study. Any "position ≈ clusters" result under a *varying* allocation rule is uninterpretable.

### 3.3 Budgets and data

- Cache budgets: 25% and 12.5% of full cache.
- Held-out capture set: disjoint documents from G0, same model, both prompt lengths.

### 3.4 Utility metric and oracle

- **Primary oracle utility:** LU-KV-style projected-value-aware importance; fallback: future attention mass. `U(g, oracle) = Σ_{i ∈ S_g} I_i` at matched budget.
- **GQA aggregation (frozen):** per KV head, utility aggregates over the associated query-head set Q(h_KV). **Sum (native) is primary. Max is the worst-consumer diagnostic** (sensitive to attention spikes; never primary). Report per-query-head heterogeneity as supporting analysis — a token weak under sum but critical to one specialized head is a candidate outlier-failure finding.
- **Counterfactual validation subset:** small leave-one-out set (retain vs. remove token, rerun, measure NLL/KL/answer impact). Sampling **stratified**, oversampling (a) middle proxy-score deciles, (b) tokens near the retention cutoff, (c) tokens where candidate selectors disagree. Report both global correlation and pairwise ranking accuracy / AUC **near the cutoff** — the decision-relevant quantity.

### 3.5 Equivalence testing (frozen procedure)

Claim "position bins ≈ learned clusters" only via an equivalence test, never via failure to reject:
1. **Margin δ (practical equivalence, not noise):** δ is the largest utility difference considered scientifically negligible, defined as a fixed fraction of the available grouping headroom:

   ```
   δ = γ · [U(cluster, oracle) − U(R_cluster-size, oracle)]_validation
   ```

   with γ and the headroom estimate both taken from **dedicated validation runs** and **frozen before G1 evaluation data is scored**. Seed/document-resampling variability from the validation runs informs the choice of γ as a sanity check (δ should comfortably exceed pure noise, or the experiment is underpowered and needs more data — widen the data, never δ), but variability does not define δ: a noisier experiment must not earn an easier equivalence claim. Fallback: if validation headroom is itself near zero, the equivalence test is moot and the outcome is read directly from §3.7 row "position ≈ random ≈ clusters".
2. **Test:** paired bootstrap CI for U(position, oracle) − U(cluster, oracle) must lie entirely within [−δ, +δ].
3. Across: both budgets, all clustering seeds, and (in the full study, not the gate) a second model.

### 3.6 Circularity acknowledgment (must appear in any writeup)

In G1 the oracle both selects and scores: U(g, oracle) is by construction the maximum oracle mass achievable under the partition constraint. This is precisely G1's question (the constraint cost of each grouping) — but it implies **G1 results predict nothing about LongBench/RULER**. The counterfactual subset (§3.4) is the partial hedge; downstream tasks enter only in the full study.

### 3.7 G1 outcome interpretation (fixed in advance)

| Outcome | Reading |
|---|---|
| Position ≈ clusters (equivalence holds); random clearly worse; both near ceiling | Main mechanism supported: positional coverage reproduces clustering's grouping utility. Full study justified as designed. |
| Clusters clearly beat position under oracle | Residual non-positional structure is load-bearing. Paper pivots: characterize that residual; "clustering is unnecessary" is unsupported. |
| Position ≈ random ≈ clusters | Grouping contributes little; utility lives in the selector/allocation. Paper pivots to selector-centric framing. |
| Position beats clusters | Cluster geometry actively obscures a better positional partition. Strongest possible version of the thesis. |
| Everything far below no-grouping ceiling | Grouping is a tax; honest framing becomes "grouping buys cheap selection, at measurable utility cost." |

---

## 4. Frozen ratio definitions (for G1 and the full study)

Report raw U values alongside every ratio.

**Selector gap recovery within grouping g:**

```
GapRecovered(g) = [U(g, KeyDiff) − U(g, oldest)] / [U(g, oracle) − U(g, oldest)]
```
0 = no better than oldest-first; 1 = reaches within-group oracle; < 0 = worse than oldest-first.

**Grouping retention (does position preserve clustering's headroom):**

```
GroupingRetention = [U(position, oracle) − U(R_position-size, oracle)] / [U(cluster, oracle) − U(R_cluster-size, oracle)]
```
Each grouping is measured against the random control matched to its own occupancy vector (§3.1); random occupancy-matched partitions are the zero-information baseline and learned clustering defines measured headroom. If the denominator is near zero, report that fact instead of the ratio.

---

## 5. Full study (contingent — outline only, not frozen)

Runs only if G0 and G1 both pass. Frozen elements above (allocation default, GQA aggregation, ratio definitions, equivalence procedure) carry forward unchanged.

- **Q1 decomposition:** AMI with position / frequency / sentence / section labels; **conditional semantic association** via predictive ablation (c ~ position, frequency vs. + semantic features, and reversed) as primary statistic; semantic **positive controls** (same labels + pipeline applied to sentence embeddings / pooled final hidden states — if semantics is undetectable there, the probe is invalid on keys).
- **Content–position counterfactuals:** (1) rotation-only intervention (from G0 machinery); (2) text-relocation in real prompts — same span moved, controlling context via fixed-text variable-length filler prefixes and naturally repeated spans (treated as naturalistic evidence, not matched-by-construction; pre-RoPE consistency reported as the residual-context estimate). The gap between (1) and (2) separates rotary geometry from contextual adaptation.
- **Grouping × selection factorial:** groupings {learned clusters, position bins, occupancy-matched random, none} × selectors {oldest, random, KeyDiff, oracle}; LongBench + RULER/NIAH; ≥ 2 budgets; second model family for external validity.
- **Cross-family RoPE-base comparison:** external validity only — confounded by training data, architecture, tokenizer, curriculum; never described as causal. Causal θ evidence comes only from synthetic rotation (§2.4.5).
- **RoPE frequency bands:** optional; per-band ΔAMI contribution; only after the basic pre/post analysis succeeds.

---

## 6. Model/infrastructure invariants

- Same model checkpoint across G0, G1, and the primary full-study runs.
- Clustering per KV head (GQA); every semantic interpretation of a KV head's clusters must acknowledge it serves multiple query heads.
- Selector interface in the harness: pluggable by config (enables later entry of query-shaped diversity or other selectors without redesign).

## 7. Standing interpretation limits

1. **G0 ≠ semantic claim.** A G0 pass says "RoPE induces substantial position-aligned cluster structure" — nothing about semantics, dominance, or eviction.
2. **Synthetic rotation ≠ trained counterfactual.** Rotating fixed pre-RoPE keys is a valid geometric intervention but not a model-faithful counterfactual of training at a different base; trained adaptation is visible only in (confounded) cross-family comparison.
3. **Oracle utility ≠ downstream performance** (§3.6).
4. **Equivalence requires the margin procedure** (§3.5); "no significant difference" is never sufficient.

## 8. Decision flow

```
G0 (geometry gate, ~weekend)
 ├─ fail → stop; amendment-log entry; hypothesis weakened
 └─ pass → G1 (functional gate, oracle-only grouping comparison)
      ├─ fail/pivot per §3.7 table
      └─ pass → full study (§5) → drift promotion decision (§1.1, replication-gated)
```

## 9. Open items to resolve before freeze

- Confirm LU-KV oracle implementation availability vs. attention-mass fallback.
- Confirm capture hooks for pre-RoPE keys in the chosen inference stack.
- Fix the exact document set (IDs committed to the repo).
- Run the δ-margin validation runs (§3.5.1) — δ must be frozen before G1 scoring.

## 10. Amendment Log

All entries below are **pre-freeze clarifications** — decided and applied before
any G0 key tensor was captured, so no already-collected data is affected. Not
post-hoc.

| Date | Section | Change | Reason | Data affected? |
|------|---------|--------|--------|----------------|
| 2026-07-11 | §9.1 / handoff §9.1 | T3 acceptance made dtype-aware (see `docs/SPEC_T3_rope_reconstruction.md`): removed fixed BF16 abs threshold (5e-3); Gate A = FP32 `assert_close(atol=5e-6, rtol=1e-5)`; Gate B = native-BF16 cosine ≥ 0.99999 (abs informational); Gate C = capture/execute BF16, cast FP32 for analysis. | Transformers 4.53.0 casts cos/sin to activation dtype; a fixed FP32-scale abs residual is inappropriate for native BF16 output. Approved by researcher. | None (pre-freeze) |
| 2026-07-11 | §2.1 capture / handoff §7 | Attention backend frozen to `attn_implementation="eager"` for all scientific captures (G0/G1/decomposition/relocation). 16k stratum uses a query-chunked eager implementation that is bit-identical to full eager (validated). | eager OOMs on 16k under full-matrix softmax; captured keys are backend-dependent past layer 0, so one backend must be pinned. Approved by researcher (`docs/REVIEW_G0_backend_decision.md`). | None (pre-freeze) |
| 2026-07-11 | §2.5 diagnostic | Fixed-centroid reassignment uses Euclidean nearest-centroid (matches sklearn KMeans), making the global-offset ARI=1 self-test provably exact. | Implementation correctness; cosine-to-renormalized-centroid disagreed with KMeans assignment. | None (pre-freeze) |