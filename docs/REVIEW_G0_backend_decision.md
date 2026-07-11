# Review request — attention backend & precision for the frozen G0 capture

**Prepared for:** researcher review / sign-off
**Prepared by:** Claude Code (implementation)
**Date:** 2026-07-11
**Status:** BLOCKS the G0 freeze. Protocol is **NOT frozen**; **no G0 scientific
data has been captured.** This is a handoff §20 stop condition, surfaced rather
than silently resolved.
**Decision requested:** which attention backend (and precision) the one frozen G0
capture should use. See §7 for the exact questions.

---

## 1. TL;DR / recommendation

The frozen G0 config specifies `attention_backend: eager`. Two facts break that
choice:

1. **Eager OOMs on the required 16k-token stratum** (a 32 GiB `[1,32,16384,16384]`
   softmax on an 80 GB A100).
2. **Eager is the *least* representative backend of the deployed model.** The
   upstream LU-KV evaluation runs **`flash_attention_2`**; several presses even
   assert eager is unsupported. Eager is used upstream only to *extract attention
   weights* (ObservedAttentionPress, curve-data), not for normal inference.

Captured keys are **not backend-invariant** past layer 0 (deeper-layer keys
depend on `hidden_states`, which accumulate small eager-vs-sdpa attention
differences, amplified by bf16). **However, the actual gate quantity — ΔAMI —
is backend-robust: the P1 sign decision agreed on 20/20 layer–head pairs**
between eager and sdpa on a real 4k document.

**Recommendation:** fix a single memory-safe backend for the entire study, and
prefer the one that matches deployment.

> **Recommended: `flash_attention_2` for all G0 capture** (install `flash-attn`),
> to match the deployed LU-KV inference path. **`sdpa` is the fallback** if the
> flash-attn build is problematic — it is memory-safe, already available, and
> gives the same backend-robust gate result. Do **not** use eager (unrepresentative
> and cannot do 16k). Keep the whole study on one backend; report the
> backend-dependence honestly and include the ΔAMI robustness check below.

---

## 2. Where the project stands (context)

- **F1 accepted.** Untouched upstream KeyDiff smoke + full E0 self-tests (T1–T11)
  pass on the real target `meta-llama/Llama-3.1-8B-Instruct` (rev `0e9e39f2`).
- **T3 rule frozen** (approved): FP32 correctness gate (`assert_close`
  atol 5e-6/rtol 1e-5; worst-case max_abs 1.9073e-6) + native-BF16 fidelity gate
  (cos ≥ 0.99999). See `docs/SPEC_T3_rope_reconstruction.md`.
- **G0 document manifest committed:** 20 natural docs, 2 domains (Wikipedia
  encyclopedic / arXiv technical), 2 strata (4k & 16k, ×5 each), full per-doc
  provenance + dev-prompt exclusion.
- **G0 capture CLI built & dry-run-validated.** Backend is now configurable.
- **Remaining before the frozen capture:** resolve THIS decision, then flip to
  FROZEN, tag `g0-protocol-freeze-v1.3`, and run the one capture.

Everything above is reversible / pre-freeze.

---

## 3. The issue in detail

In transformers 4.53.0 `LlamaAttention.forward`, keys are formed by `k_proj` and
passed once through `apply_rotary_pos_emb` **before** the attention interface is
selected. So *layer-0* keys are backend-independent. But each layer's *input*
`hidden_states` is the previous layer's output, which includes `attn_output` —
and eager vs sdpa vs flash compute `attn_output` with different numerical
reduction orders/precision. Those tiny differences **accumulate with depth** and
are **amplified when stored in bf16**.

This is not a bug; it is the expected consequence of comparing two numerically
distinct-but-mathematically-equivalent attention kernels on a deep bf16 network.

---

## 4. Evidence (Llama-3.1-8B-Instruct, real weights)

### 4.1 Capture is deterministic

eager-vs-eager (bf16), post-RoPE keys, max_abs difference at every sampled layer:
**exactly 0.0**. The capture pipeline itself introduces no nondeterminism.

### 4.2 Backend divergence grows with depth; it is a bf16 amplification

402-token probe, post-RoPE keys, layers {2,8,15,22,29}, head 0:

| layer | eager-vs-sdpa max_abs (bf16) | eager-vs-sdpa max_abs (fp32) |
|------:|-----------------------------:|-----------------------------:|
| 2  | 0.16 | 3e-5 |
| 8  | 1.00 | 2.2e-4 |
| 15 | 5.12 | 9.2e-4 |
| 22 | 3.61 | 1.0e-3 |
| 29 | 7.12 | 2.1e-3 |

The underlying fp32 keys agree to ~1e-3; bf16 rounding inflates it.

### 4.3 Cluster *labels* are backend-sensitive, but the *gate quantity* is stable

402-token probe, C=16, seed=101:

| layer | mean cos(eager,sdpa) | ARI(eager,sdpa) labels |
|------:|---------------------:|-----------------------:|
| 2  | 0.99999 | 0.51 |
| 29 | 0.99924 | 0.72 |

Cluster label sets differ substantially (ARI 0.5–0.7). But ARI on raw labels is
not what the gate uses.

### 4.4 DECISIVE: ΔAMI (the P1/P2 gate quantity) is backend-robust

Real 4k document `enc_4k_01` (seq 4096), full grid layers {2,8,15,22,29} ×
kv-heads {0,2,4,6} = 20 pairs, C=16, seed=101. `Δ = AMI_post − AMI_pre`:

- **P1 sign agreement (Δ > 0?) between eager and sdpa: 20 / 20 pairs.**
- ΔAMI |eager − sdpa|: **mean 0.028, max 0.084.**
- The only negative pair (L29,h6: −0.036 eager / −0.033 sdpa) agrees in sign.

Because P1 counts `#{(l,h): Δ_lh > 0} ≥ 14 of 20`, and all 20 signs agree here,
**the P1 pass/fail decision does not flip with the backend** on this document.
(Raw data: `results/backend_study/deltaami_eager_vs_sdpa_4k.json`.) The
per-backend AMI *offset* largely cancels in the post−pre difference — which is
exactly why the protocol headlines ΔAMI, not raw AMI.

---

## 5. What the deployed model uses

From the pinned LU-KV fork (`upstream/LU-KV`):

- `evaluation/evaluate.py`: sets `attn_implementation="flash_attention_2"` when
  available (else the transformers default); `eager` **only** for
  ObservedAttentionPress.
- `kvpress/presses/{adakv,duo_attention,criticalkv,kvzip}_press.py`: assert
  `_attn_implementation != "eager"`.
- `evaluation/curve_data/step1_llama.py`: uses `eager` + **float16** — an offline
  step that needs attention scores, not the inference path.

So the deployed inference backend is **flash_attention_2**, not eager. (Note the
curve-data step uses fp16, whereas capture/E0 here use bf16 — a separate
precision consistency question worth confirming; see §7 Q3.)

`flash-attn` is **not currently installed** in the pinned venv (it was skipped as
an optional heavy build). `sdpa` is available now and is numerically close to
flash (both are exact-softmax fused kernels).

---

## 6. Options

| Option | What | Pros | Cons |
|--------|------|------|------|
| **A. Fix flash_attention_2 (recommended)** | Install flash-attn; capture all 20 docs with flash | Matches deployed path; memory-safe; one backend | Requires a flash-attn build in the pinned env |
| **A′. Fix sdpa (fallback)** | Capture all docs with sdpa | Memory-safe; available now; ΔAMI-robust | Not literally the deployed kernel (but close) |
| **B. Capture forward in fp32** | Upcast weights to fp32 for capture | Backend divergence ~1e-3; clustering stabilizes | Changes the model from its deployed bf16 precision (a different scientific object); ~2× memory/time |
| **C. Keep eager, engineer 16k** | Chunked attention / alloc tuning | Matches the current config text | Fragile; eager is unrepresentative; risks a per-stratum backend split |

All of A/A′/B fix **one** backend for the whole study (internal consistency).
Option C risks a 4k-eager / 16k-other split, the worst outcome for consistency.

Note the interaction with frozen **T3 Gate C** ("store native bf16; cast to fp32
for analysis"): bf16→fp32 casting does **not** recover precision lost in the bf16
forward, so Gate C alone does not remove the backend sensitivity — option B would
(by changing the forward precision).

---

## 7. Decision requested

1. **Backend for G0 capture:** flash_attention_2 (A), sdpa (A′), fp32 forward
   (B), or engineer eager (C)?
2. If **A**, approve installing `flash-attn` into the pinned venv (records a new
   env dependency + provenance entry).
3. **Precision:** confirm bf16 for capture/storage (consistent with E0 and the
   deployed eval), or require fp32 forward (option B). Also: is the fp16 used in
   upstream curve-data a concern for cross-comparison later?
4. **Robustness reporting:** is the ΔAMI backend-robustness check (§4.4), run on
   the 4k stratum where eager fits and reported alongside the gate, sufficient —
   or do you want it on more documents / more seeds before freeze?
5. **Config wording:** on approval I will set `model.attention_backend`
   accordingly in `configs/g0_capture.yaml`, record the decision in the protocol
   Amendment Log (§10) as a pre-freeze clarification, then proceed to freeze + tag
   + capture.

---

## 8. Reproduce / artifacts

- Escalation summary: `docs/ESCALATION_attention_backend.md`.
- ΔAMI robustness raw data: `results/backend_study/deltaami_eager_vs_sdpa_4k.json`.
- Manifest: `data_manifests/g0_documents_v1.json`.
- Capture path (backend-configurable): `poscluster/capture/{cli,llama_capture,hooks}.py`.
- Nothing frozen; no G0 capture directory exists yet.
