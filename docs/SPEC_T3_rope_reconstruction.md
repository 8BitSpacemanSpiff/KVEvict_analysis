# SPEC — E0-T3 RoPE reconstruction acceptance (FROZEN)

**Status:** Frozen implementation specification. Approved by researcher as
Decision 2 (post-F1). Supersedes the suggested BF16 absolute criteria in
`Gate_Protocol_Positional_Clustering_v1.3.md` §9.1 / handoff §9.1. The fixed BF16
absolute threshold (`5e-3`) is **removed**.

## Rationale

Transformers 4.53.0 computes RoPE frequencies in FP32 but casts the resulting
cos/sin tensors back to the activation dtype before applying them to keys
(`LlamaRotaryEmbedding.forward` returns `cos.to(x.dtype)`; `apply_rotary_pos_emb`
multiplies in that dtype). BF16 has only 7 explicit mantissa bits, so absolute
rounding error grows with value magnitude. Demanding an FP32-scale absolute
residual from the native BF16 output is therefore inappropriate. The FP32
reconstruction path is the **correctness oracle**; the native BF16 path is the
**scientific representation** actually produced by the model.

## Rule

### Gate A — mathematical correctness (FP32)

Reconstruct post-RoPE keys in FP32 from captured pre-RoPE keys using the exact
checkpoint configuration, position IDs, Llama-3 scaling parameters, and the
Transformers 4.53.0 rotary equations. Reference = the model's own post-RoPE keys
produced by an **FP32** model execution. For every tested layer/head tensor:

```python
torch.testing.assert_close(reconstructed_fp32, reference_fp32, atol=5e-6, rtol=1e-5)
```

Record `worst_case_max_abs`, `worst_case_mean_abs`, `minimum_cosine_similarity`
across all tested tensors.

### Gate B — native BF16 fidelity

Compare the native captured BF16 post-RoPE tensor against the reconstruction
carried through the **same BF16 execution/storage path** (cos/sin cast to BF16,
multiply in BF16). Requirement:

```text
minimum cosine similarity across all tested tensors >= 0.99999
```

BF16 max/mean absolute residuals are recorded as **informational only** — never
gated on a fixed BF16 maximum absolute difference.

### Gate C — scientific-analysis dtype (applies to G0)

- Capture and store the model's native **BF16** pre-/post-RoPE keys.
- Execute synthetic rotations (permutation, scaling, global-offset) through the
  model-equivalent **BF16** path.
- Cast tensors to **FP32** before L2 normalization, clustering, cosine
  computation, and AMI analysis.

## Reporting

Keep per-tensor (per layer/head) values in the JSON report. In the Markdown
report, quote only the **single worst-case FP32 value across all 20 tested
layer–head pairs** from the canonical Llama-3.1-8B run.

## Canonical result (Llama-3.1-8B-Instruct, rev 0e9e39f2)

Gate A passes with worst-case FP32 `max_abs = 1.9073e-6` (atol 5e-6 / rtol 1e-5);
Gate B passes with min cosine `>= 0.99999`. See `results/self_tests/<run>/report.json`
`E0-T3` `per_pair` for all 20 values.
