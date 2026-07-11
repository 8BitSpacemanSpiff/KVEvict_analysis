# F1 — Upstream smoke and capture proof — completion report

**Status:** F1 complete, **validated on the real scientific target**
(Llama-3.1-8B-Instruct). **Protocol status: DRAFT v1.3 — NOT FROZEN.** No frozen
G0 document captured. Awaiting researcher approval before proceeding (handoff §19).

## Summary

Built and validated E0 capture + RoPE-intervention infrastructure end-to-end on
an excluded dev prompt. Untouched upstream LU-KV/KeyDiff runs on the pinned
environment **and on the real target**. **All 11 E0 self-tests (T1–T11) pass on
`meta-llama/Llama-3.1-8B-Instruct`** (revision `0e9e39f2`); only T12 (leakage
separation, needs the oracle/selector) is deferred to a later milestone. All
researcher decisions required for F1 are resolved (T3 rule approved; attention
backend frozen to `eager`). Remaining work before the G0 freeze is documentary
and dataset-related.

## Commits / provenance

| Item | Value |
|------|-------|
| Project commit (main) | `3c20b4dce92e` |
| LU-KV pinned commit | `ea6d7fa37bc461694d1a62aee8be25cdb86fe882` |
| kvpress fork version | `0.2.10` (fork of NVIDIA/kvpress) |
| Gate protocol sha256 | `2cb0745c331e8b2122…` |
| Handoff sha256 | `6488f826260e4d9214…` |
| E0 partial report hash | `e8d05c45964c936e…` (`all_passed=true`) |

Branches: `main` (integration), `upstream-reproduction` (preserved untouched
smoke, tag `upstream-smoke-pass`), `feature/e0-capture`.

## Files added

- **Package**: `poscluster/capture/{hooks,rope,llama_capture,writer,schema}.py`,
  `poscluster/clustering/spherical_kmeans.py`, `poscluster/metrics/clustering_metrics.py`,
  `poscluster/interventions/{global_offset,permutation,scaling,position_labels}.py`,
  `poscluster/utils/{hashing,seeds}.py`, `poscluster/tests/run_e0.py`.
- **Configs/scripts**: `configs/e0_dev.yaml`, `configs/e0_llama31.yaml`, `scripts/upstream_smoke.py`,
  `scripts/run_upstream_smoke.sh`, `Makefile`, `pyproject.toml`.
- **Tests**: `tests/unit/{test_rope_llama3,test_global_offset_math,test_interventions}.py`.
- **Docs/provenance**: `docs/{Gate_Protocol…,Claude_Code_Development_Handoff…,README_FIRST}.md`,
  `docs/upstream_provenance.json`, `docs/DOC_HASHES.txt`, `docs/F1_REPORT.md`.
- **Artifacts**: `results/upstream_smoke/*`, `results/self_tests/<run>/report.{json,md}`.

## Exact commands run

```bash
# clone + pin
git clone https://github.com/baidu-baige/LU-KV.git upstream/LU-KV && \
  git -C upstream/LU-KV checkout ea6d7fa37bc461694d1a62aee8be25cdb86fe882
# env (reuses system torch 2.11/cu130; pins transformers 4.53.0)
python3 -m venv --system-site-packages .venv
.venv/bin/pip install transformers==4.53.0 safetensors scikit-learn scipy pyyaml \
  cachetools'<6' protobuf'<6' datasets pandas accelerate requests sentencepiece pytest
.venv/bin/pip install -e upstream/LU-KV --no-deps
# untouched upstream smoke (real target)
MODEL=meta-llama/Llama-3.1-8B-Instruct bash scripts/run_upstream_smoke.sh
# CANONICAL E0 self-tests on the scientific target (produced the quoted numbers)
python -m poscluster.tests.run_e0 --config configs/e0_llama31.yaml
#   -> result: results/self_tests/20260711T151849Z/report.json
#      (E0-T3 gate_A worst-case FP32 max_abs = 1.9073e-6; report_hash in JSON)
# (dev-proxy variant, non-canonical: configs/e0_dev.yaml on SmolLM2-135M)
# unit tests
python -m pytest tests/unit -q
```

## Test results

**Upstream smoke:** untouched `kvpress` `KeyDiffPress` via the
`kv-press-text-generation` pipeline generated a correct answer at
compression_ratio=0.5 — on **`meta-llama/Llama-3.1-8B-Instruct`** (real target)
and on `HuggingFaceTB/SmolLM2-135M-Instruct` (open proxy used during
bring-up; same transformers 4.53.0 `LlamaAttention`/RoPE path).

**E0 (11/11 pass) on the real target** `meta-llama/Llama-3.1-8B-Instruct`
(rev `0e9e39f2`), 768-token excluded dev prompt, G0 grid layers {2,8,15,22,29} ×
kv-heads {0,2,4,6}:

| Test | Result | Key number |
|------|--------|-----------|
| E0-T1 shapes / native KV heads | PASS | `[1, 8, 768, 128]` |
| E0-T2 position IDs | PASS | contiguous 0…767 |
| E0-T3 RoPE reconstruction — Gate A (FP32 correctness) | PASS | **worst-case max_abs `1.9073e-6`** across all 20 pairs, min cos `1.0` (assert_close atol 5e-6/rtol 1e-5; llama3 scaling) |
| E0-T3 — Gate B (native BF16 fidelity) | PASS | min cos `1.0`; BF16 path reproduces model bit-for-bit (max_abs `0.0`) |
| E0-T4 serialization round-trip | PASS | exact tensor equality |
| E0-T5 determinism | PASS | identical labels + hash |
| E0-T6 global-offset cosine invariance | PASS | max Δcos `< 1e-4` |
| E0-T7 global-offset ARI = 1 | PASS | ARI `1.0` (provable, Euclidean assign) |
| E0-T8 global-offset AMI invariance | PASS | ΔAMI `0` |
| E0-T9 permutation intervention | PASS | geometry changed; multiset preserved; hash reproducible |
| E0-T10 scaling intervention (p'=2p) | PASS | positions correct; max scaled 1534 < 131072 |
| E0-T11 GQA mapping | PASS | 32 q-heads / 8 kv-heads, 4 q per kv |

(T12 leakage separation deferred — needs oracle/selector, a later milestone.)

**Unit tests:** 11 passed — llama3 rope-scaling branch vs transformers' own init,
global-offset math, permutation/scaling/relative-bin interventions.

## Code-path finding (handoff §8.2, F1.4)

In transformers 4.53.0 `LlamaAttention.forward`, keys pass through exactly one
`apply_rotary_pos_emb(query_states, key_states, cos, sin)` call:
- **pre-RoPE** = its `k` input = `k_proj(h).view(...).transpose(1,2)` →
  `[b, num_kv_heads, seq, head_dim]` (native KV heads);
- **post-RoPE** = its `k_embed` output, still native KV heads (`repeat_kv` runs
  later inside `eager_attention_forward`).

Capture taps this one function (context-managed monkeypatch, restored on exit);
no model numerics are modified. Llama has no k-norm.

## Decisions (both resolved)

1. ~~**HF access to the gated scientific target.**~~ **RESOLVED.** Token provided
   (account `PseudoHunt`, access granted). Untouched KeyDiff smoke and the full
   E0 suite (T1–T11) pass on `meta-llama/Llama-3.1-8B-Instruct`
   (rev `0e9e39f2`); the llama3 rope-scaling path reconstructs exactly
   (worst-case FP32 max_abs `1.9073e-6`, cos `1.0`). Token stored only in
   gitignored `.hf_token`.
2. ~~**T3 dtype-aware tolerance.**~~ **APPROVED & FROZEN** — see
   `docs/SPEC_T3_rope_reconstruction.md`. The fixed BF16 absolute threshold is
   removed. Gate A (FP32 correctness): `torch.testing.assert_close(atol=5e-6,
   rtol=1e-5)` per tensor — passes with worst-case max_abs `1.9073e-6`. Gate B
   (native BF16 fidelity): min cosine ≥ 0.99999 — passes at `1.0` (BF16 path
   reproduces the model bit-for-bit). Gate C: capture/execute in BF16, cast to
   FP32 before normalization/clustering/AMI.

## Deferred (not blockers for G0)

- **T12 leakage separation:** `DEFERRED — mandatory precondition for G1, not
  G0.` G0 has no oracle-derived ranking, no selector, and no future-attention
  labels, so leakage separation cannot apply until the oracle/selector lands.
- **Torch 2.11 / CUDA 13.0 stack parity:** not a blocker for G0 (all G0
  conditions run in the same pinned environment and compare representations
  produced within it). It remains a risk for reproducing published LU-KV
  numbers. Before G1 / downstream baselines, run either a small parity check
  against LU-KV's originally tested stack or an official-table reproduction
  under the current stack. Do **not** claim reproduction equivalence from the
  smoke test alone.

## Environment note

`transformers` was pinned to **4.53.0** in an isolated venv (base env had 5.7.0,
whose Llama attention is rewritten). System `torch 2.11.0+cu130` reused (see the
parity caveat above).

## Backend sensitivity (non-gating validation)

On one **excluded 4K development document** (`enc_4k_01`, seq 4096), C=16,
seed 101, eager and SDPA agreed on the **sign of ΔAMI for all 20/20** sampled
layer–head pairs; magnitudes were highly correlated but **not identical** (mean
|Δ| 0.028, max 0.084; 4 pairs differ by >0.05). This is **not** proof of general
backend invariance — it is a single-document environment-sensitivity check.
Because captured keys past layer 0 depend on backend-specific attention numerics
(bf16-amplified), **`eager` is frozen for all scientific captures** (G0, G1
oracle, semantic-decomposition, text-relocation), and backend equivalence is not
assumed. See `docs/REVIEW_G0_backend_decision.md` and
`docs/ESCALATION_attention_backend.md`. eager on the 16k stratum uses a
query-chunked implementation that is **bit-identical** to full eager
(`poscluster/capture/eager_chunked.py`, validated in
`tests/integration/test_chunked_eager.py`).

## Go/no-go

**GO for G0** (researcher, post-F1) after: T3 rule committed, canonical F1 report
reissued, G0 document manifest committed, full hashes recorded, protocol flipped
to FROZEN, and the annotated freeze tag `g0-protocol-freeze-v1.3` created. No
further architecture/methodology review required before the first capture.

Remaining execution steps (in progress):
1. ✅ Commit approved T3 wording to the spec (`docs/SPEC_T3_rope_reconstruction.md`).
2. ✅ Reissue this canonical F1 report with the single worst-case FP32 number.
3. Commit the exact G0 document manifest (ID+source, domain, 4K/16K stratum,
   post-tokenization token count, file SHA-256, dev-prompt exclusion).
4. Record full (unabbreviated) commit and artifact hashes in machine-readable JSON.
5. Flip protocol status to FROZEN.
6. Create annotated tag `g0-protocol-freeze-v1.3`.
7. Run the one frozen G0 capture.
