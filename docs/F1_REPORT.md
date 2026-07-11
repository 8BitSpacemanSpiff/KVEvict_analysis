# F1 — Upstream smoke and capture proof — completion report

**Status:** F1 complete, **validated on the real scientific target**
(Llama-3.1-8B-Instruct). **Protocol status: DRAFT v1.3 — NOT FROZEN.** No frozen
G0 document captured. Awaiting researcher approval before proceeding (handoff §19).

## Summary

Built and validated E0 capture + RoPE-intervention infrastructure end-to-end on
an excluded dev prompt. Untouched upstream LU-KV/KeyDiff runs on the pinned
environment **and on the real target**. **All 11 E0 self-tests (T1–T11) pass on
`meta-llama/Llama-3.1-8B-Instruct`** (revision `0e9e39f2`); only T12 (leakage
separation, needs the oracle/selector) is deferred to a later milestone. One
decision remains for researcher sign-off before freeze (see **Decisions needed**).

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
# untouched upstream smoke
bash scripts/run_upstream_smoke.sh
# partial E0 self-tests
python -m poscluster.tests.run_e0 --config configs/e0_dev.yaml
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
| E0-T3 RoPE reconstruction (fp32 gate) | PASS | max_abs `1.9e-6`, cos `1.0` (llama3 scaling) |
| E0-T3 bf16 storage residual (informational) | recorded | cos `0.9999979`, within bf16 ulp |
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

## Decisions needed before freeze (do not proceed without these)

1. ~~**HF access to the gated scientific target.**~~ **RESOLVED.** Token provided
   (account `PseudoHunt`, access granted). Untouched KeyDiff smoke and the full
   E0 suite (T1–T11) now pass on `meta-llama/Llama-3.1-8B-Instruct`
   (rev `0e9e39f2`); the llama3 rope-scaling path reconstructs exactly
   (fp32 max_abs `1.9e-6`, cos `1.0`). Token stored only in gitignored `.hf_token`.
2. **T3 dtype-aware tolerance (handoff §9.1, §9 open item).** *(still open)* The suggested bf16
   abs criteria (max_abs 5e-3) are unmeetable: the model computes post-RoPE in
   bf16, so the stored reference carries a bf16-ulp floor (~2⁻⁸·|key| ≈ 0.04–0.13
   max-abs) while direction stays cos ≥ 0.99999. Adopted design: **gate T3 on an
   fp32 correctness check** (proves the RoPE math exact: max_abs 9.5e-7) and
   record the bf16 storage residual as an informational dtype-aware metric with a
   cosine gate. This is stricter on correctness, not a loosening — **please
   confirm** so it can be recorded as the frozen T3 acceptance rule.

## Environment note

`transformers` was pinned to **4.53.0** in an isolated venv (base env had 5.7.0,
whose Llama attention is rewritten). System `torch 2.11.0+cu130` reused; not the
version LU-KV was originally tested against — flagged as a risk to re-verify once
the gated model runs (handoff §20: CUDA/PyTorch stack).

## Next proposed task

Real-target smoke + E0 (T1–T11) are green. Remaining before frozen G0, **each
requiring explicit researcher approval** (handoff §19, §21):
1. Confirm decision (2) — the dtype-aware T3 acceptance rule — so it can be frozen.
2. Fix the exact G0 document set (§9 open item): ≥20 natural documents, ≥2 domains,
   ~4k & ~16k length strata, IDs committed to a data manifest.
3. Add T12 leakage-separation self-test once the oracle/selector interface lands.
4. Re-verify the torch 2.11/cu130 vs upstream-tested stack on the real model
   (no anomalies seen so far).
Then, on approval, flip protocol status to FROZEN and run the one-and-only G0
capture. **Do not proceed to frozen G0 capture without that approval.**
