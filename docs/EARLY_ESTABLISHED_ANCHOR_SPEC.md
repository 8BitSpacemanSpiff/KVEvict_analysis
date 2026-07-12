# Frozen Specification — Early-Established Anchor Status

Status: **FROZEN pre-registration** (committed before implementation). Date 2026-07-12.
Branch: feature/geometry-simbin-study. Preserved commits: `phase-f1-corrected-89d2d24`,
`phase-e-complete-26ddc93` (pushed tags). Validation-only; **no final eval, no
downstream generation**.

## Hypothesis

**Early-established anchor status.** A token's layer-relative distance-from-anchor
status is substantially established at the earliest key-projection layers, is
associated with lexical statistics, and is not meaningfully produced by
received-attention dynamics later in the network. ("Born generic" is informal; the
formal claim is *early-established*, since layer-0 keys already depend on token
embeddings + parameters.)

## Amendment (position/opportunity confound — frozen)

In causal prefill, **earlier tokens have more eligible future queries** and therefore
greater raw received-mass exposure. This planted opportunity-confound inflates **raw**
received mass for **early** tokens (not late). The normalized and position-partialled
estimators MUST remove this artificial position effect; raw mass is reported only as
a confounded quantity, never as the primary absorption evidence.

## §2 Co-primary status metrics (never combined/averaged)

Pre-RoPE keys `k_{iℓh}`; per doc/layer/head raw anchor `μ_{ℓh} = (1/N)Σ_j k_{jℓh}`.
- **Euclidean (radial, NEW):** `d^E = ‖k - μ‖₂`.
- **Angular (replication of OpenLLaMA cosine-to-anchor):** unit keys `u = k/(‖k‖+ε)`;
  normalized-key anchor `a = Σ_j u_j / (‖Σ_j u_j‖+ε)`; `d^A = 1 − uᵀa`.
- Percentile ranks within doc×layer×head: `r^E, r^A = rankpct(d)`.
- Token status = **median across KV heads**: `R^E_{iℓ} = median_h r^E`, `R^A` likewise.
- Report **signed** associations throughout — never absolute magnitudes only.

## §3 Capture (fresh full-depth, layers 0–31, all KV heads)

Same 32 frozen LongBench validation docs, pinned Llama-3.1-8B-Instruct rev, manifest
hashes, Transformers 4.53.0, eager (chunked-eager), BF16 model / FP32 scalars. Layer 0
= pre-RoPE keys in the first block. **No key tensors written to disk** (reduced to
scalars transiently). Per token×layer×head: pre-RoPE key norm; Euclidean dist (all /
sink-excluded anchor); angular dist (all / sink-excluded); raw received mass;
opportunity-normalized mass; odd-query mass; even-query mass; position; token id; doc
id; context length. Per doc×layer×head: raw/normalized key sums+counts (all & pos-0–3-
excluded); anchor norms (all & de-sinked); cos(all, de-sinked) anchors; exact
closed-form mean pairwise cosine; checksums/provenance.

## §4 Received-attention mass (GQA-correct, column sums inside chunks)

For KV head h with mapped query heads G(h):
- Inclusive `M_{iℓh} = Σ_{r∈G(h)} Σ_{q≥i} A^{ℓ,r}_{q,i}`.
- Strict-future sensitivity `M^> = Σ_{q>i} …`.
- Opportunity-normalized `M̄ = M / (|G(h)|·N^elig_i + ε)`, `N^elig_i = N−i` (inclusive),
  `N−i−1` (strict-future). Never materialize full N×N outside the active chunk. GQA
  mapping is tested against the model.

## §5 Position-partialled received mass

Within doc×layer×head: rank-transform mass and `p_i=i/(N−1)`; regress mass-rank on the
**predeclared basis** `{p, p², p³, log(1+N−i)}`; residual `M^{⊥p}`. Same basis partials
position from movement-toward-anchor. Nonparametric sensitivity: 32 position strata.
The regression basis is frozen — not changed after seeing results.

## §8 Rank stability (frozen thresholds; Euclidean & angular SEPARATE)

Primary: every adjacent pair `ℓ→ℓ+1`, `ρ_S(R_ℓ, R_{ℓ+1})`, all-anchor & sink-excluded.
Long intervals 2→8,8→15,15→22,22→29 retained. Full cross-head matrices `C_{h,h'}` per
adjacent pair (diagonal, best-match head, row max, matrix mean, head-aggregated).
- **Supported:** median adjacent-pair ρ ≥ 0.70; no adjacent-pair median < 0.50;
  bootstrap CIs exclude the unstable range.
- **Not supported:** overall median < 0.40, or most adjacent CIs include low stability.
- **Mixed:** otherwise (incl. strong depth dependence).

## §9 Early-layer sufficiency

Primary early boundary **layer 0** (layer 2 retained for comparison). For deep
`m∈{15,22,29}`: `ρ_{0→m}=ρ_S(R_{i0}, I_{im})` vs `ρ_{m→m}=ρ_S(R_{im}, I_{im})`; signed
`Δ_suff^m = ρ_{0→m} − ρ_{m→m}`. Magnitude-retention ratio only when signs agree and
same-layer denom not near zero. Run separately for: LU-KV decode oracle; prefill
received mass; opportunity-normalized mass; position-partialled mass. **No pooling
across importance labels.**

## §10 Decode-oracle stability gate

Split decode queries into balanced deterministic halves (several splits for max-based
labels); `ρ_oracle = ρ_S(I^A, I^B)`. **≥0.80 interpretable; 0.60–0.80 noisy; <0.60 do
not use for the early-sufficiency verdict.** Odd/even-query gate applied to prefill mass
too. If query-level data absent, extend the GPU run to capture split-specific oracle
scalar summaries only.

## §11 Frequency / lexical repeatability

Global capture frequency `f(v)=Σ 1[token_id=v]` over the 32 docs; `x=log(1+f)`. Report
`ρ_S(x, R^E)`, `ρ_S(x, R^A)` per layer; frequent-vs-rare gaps by frequency quintiles
(occurrence- & type-weighted); `ρ(R,I)` vs `ρ(R,I|x)` vs `ρ(R,I|x,p,p²,p³)`. **Held-out
token-identity repeatability** (split by docs; predict held-out per-token-id mean
percentile): held-out Spearman, coverage, min-occurrence threshold, by layer,
Euclidean & angular separately.

## §12 One-block absorption (observational)

`T^E_{i,ℓ→ℓ+1} = R^E_{iℓ} − R^E_{i,ℓ+1}` (positive = toward anchor). Report
`ρ(M, T)`, `ρ(M̄, T)`, primary controlled `ρ(M̄, T | R_{iℓ}, p, p², p³)`, and the
position-partialled-mass version `ρ(M^{⊥p}, T | R_{iℓ})`. Euclidean & angular separate.
Positive ⇒ attention-associated inward movement; ~0 ⇒ none; negative ⇒ outward. Not
causal.

## §13 Exact cone profile

`C_{ℓh} = (‖Σ_i u_i‖² − N)/(N(N−1))` (exact mean cosine over distinct pairs). Per layer:
all / sink-excluded / 4K / 16K / per head / head-aggregated.

## §14 Multiple comparisons & depth contrast

Primary inference head-aggregated + document-bootstrapped. Per-head: Benjamini–Hochberg
within each metric family (Euclidean/angular × {rank-stability, absorption,
frequency}); report raw p, adjusted q, effect sizes, CIs. Pre-registered
**middle-vs-edge** contrast `C_middle = (S_8+S_15+S_22)/3 − (S_2+S_29)/2`; bootstrap
docs + layer-label permutation null. No visual inference.

## §6/§7 Gates (must pass before any real-data verdict)

Full synthetic suite: rank-stability plant (70% stable / 20% drift / 10% random),
sink-corruption plant, absorption plant, **opportunity-confound plant** (raw mass ∝
position spuriously; normalized & position-partialled ≈ 0), and general gates
(ρ=1 identical, ~0 permuted, deterministic ties, constant→undefined flag, one-to-one
joins, GQA correctness, no duplicate rows, masking preserves positions, bootstrap
recovers planted intervals). Capture non-interference (short+long): identical token
ids, logit diff within tolerance, chunked==full eager on short, deterministic repeat,
no NaN/Inf. Record exact max differences.

## §15 Outputs

`docs/EARLY_ESTABLISHED_ANCHOR_SPEC.md` (this), `…_CAPTURE_SCHEMA.md`, `…_RESULT.md`,
`results/early_anchor_validation/<run_id>/`. Per-token export rows (doc_id, positions,
token_id, capture_frequency, layer, kv_head, key norm, Euclidean/angular dist+percentile
all/no-sink, received mass raw/strict/opportunity/position-residual, decode oracle
max/sum, sink/recent indicators; optional F.1 bucket ids). Raw rows + logs archived
externally with SHA-256; summaries/schemas/manifests/checksums committed.

## §16 Execution order

1 preserve+push branch/tags (DONE) → 2 commit this spec → 3 capture impl → 4 synthetic
gates → 5 non-interference → 6 capture 32 docs → 7 freeze artifacts → 8 analyse (no
threshold changes) → 9 report → 10 review before Phase I.
