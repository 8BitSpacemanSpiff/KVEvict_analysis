# Claude Code Development Handoff
## Positional Structure in Key-Space Clustering for KV-Cache Eviction

**Document version:** 1.0  
**Date:** 2026-07-11  
**Status:** Implementation contract  
**Primary companion:** `Gate_Protocol_Positional_Clustering_v1.3.md`  
**Target venues:** ICASSP / MLSys  

---

## 0. Directive to Claude Code

Implement the experiment code described in this document and in the companion frozen gate protocol. The task is to build a reproducible research codebase, not to redesign the methodology.

### Non-negotiable behavior

1. Read this document and the complete gate protocol before changing code.
2. Start from the official LU-KV repository, which is a fork of NVIDIA KVPress.
3. Preserve an untouched upstream-reproduction branch and record all upstream commit hashes.
4. Do not alter a gate definition, model/head/layer selection, metric, threshold, dataset split, or statistical procedure without an explicit amendment from the researcher.
5. Do not silently replace a requested implementation with an approximation.
6. If upstream behavior conflicts with the protocol, stop and document the contradiction before proceeding.
7. Implement self-tests before running any frozen scientific data.
8. Every run must be reproducible from a config file and must emit machine-readable results, hashes, logs, and provenance.
9. Published numbers may be imported only as clearly labelled reference metadata. Main claims must use reproduced or reimplemented baselines under the common harness.
10. Commit after every accepted milestone. Do not combine unrelated changes in one commit.

### Immediate objective

Build and validate **E0: key-capture and RoPE-intervention infrastructure**. The first executable scientific stage is **G0**, but no G0 document may be captured until every E0 self-test passes and the protocol status is changed to FROZEN.

---

## 1. Research objective

The study asks:

> Do key-space clusters provide semantic structure useful for KV-cache compression, or are their gains largely explained by RoPE-induced positional partitioning and coverage?

The study has two gates:

- **G0 — Geometry:** Does RoPE induce position-aligned cluster structure in key space?
- **G1 — Function:** Under an oracle selector, do simple position bins reproduce the grouping utility of learned clusters?

A G0 pass alone is not evidence that clustering is unnecessary. The functional claim requires G1 and later downstream experiments.

---

## 2. Source-of-truth hierarchy

When two instructions differ, use this order:

1. `Gate_Protocol_Positional_Clustering_v1.3.md`
2. This implementation handoff
3. Upstream LU-KV code behavior
4. Upstream KVPress code behavior
5. Paper prose
6. Reasonable engineering judgment

Do not infer a methodological change from an upstream implementation detail. Record it and ask for a decision.

---

## 3. Upstream repositories and pinning

### 3.1 Primary codebase: LU-KV

Repository: `https://github.com/baidu-baige/LU-KV`

Why it is the primary base:

- It is the authors' public LU-KV implementation.
- It is a fork of NVIDIA KVPress.
- It provides LU-KV variants including `lu_keydiff`.
- It includes LongBench and RULER scripts.
- It includes curve-data generation.
- It uses the Apache-2.0 license.

Relevant upstream commands currently documented:

```bash
cd evaluation
bash lukv_longbench.sh
bash lukv_ruler.sh
bash baseline_longbench.sh
bash baseline_ruler.sh
bash curve_data/generate_curve.sh
```

### 3.2 Underlying framework: NVIDIA KVPress

Repository: `https://github.com/NVIDIA/kvpress`

KVPress supplies the press abstraction, evaluation framework, KeyDiff press, and related baselines. LU-KV's pinned fork is authoritative for the reproduction branch. Do not merge the latest KVPress main branch into LU-KV during the study unless explicitly approved.

### 3.3 Optional native systems baseline: ClusterKV

Repository: `https://github.com/sjtu-zhao-lab/ClusterKV`

ClusterKV is not the primary development base. Keep it as a pinned third-party reference for later native accuracy/efficiency comparison. It has CUDA/CMake/RAFT dependencies and a different recallable-cache execution model, so it must remain isolated from the common mechanism harness.

### 3.4 Repository initialization

Recommended layout:

```text
positional-kv-clustering/
├── upstream/
│   ├── LU-KV/                    # git submodule or pinned fork
│   └── ClusterKV/                # optional pinned submodule
├── poscluster/                   # our package
├── configs/
├── scripts/
├── tests/
├── data_manifests/
├── results/
├── tables/
├── figures/
├── docs/
└── pyproject.toml
```

Recommended branches:

```text
upstream-reproduction
feature/e0-capture
feature/g0-geometry
feature/g1-function
feature/downstream-sanity
```

At initialization, create `docs/upstream_provenance.json` containing:

```json
{
  "lukv_url": "https://github.com/baidu-baige/LU-KV",
  "lukv_commit": "<sha>",
  "kvpress_parent_commit_if_known": "<sha-or-null>",
  "clusterkv_url": "https://github.com/sjtu-zhao-lab/ClusterKV",
  "clusterkv_commit": "<sha-or-null>",
  "created_at": "<ISO-8601>",
  "created_by": "<name>"
}
```

---

## 4. Baseline-integrity policy

### 4.1 Reproduction before modification

Before adding our code:

1. Install the untouched LU-KV fork using its documented dependencies.
2. Run one lightweight, untouched LU-KV/KeyDiff command successfully.
3. Save the command, output, environment, and commit hash.
4. Tag the state as `upstream-smoke-pass`.

### 4.2 Paper-number policy

Numbers from papers or native repositories may be entered into a reference table only with these fields:

```text
method
value
source_type = reported | official-native-run | common-harness-run
source_url_or_citation
model
benchmark
budget
context_length
protocol_notes
```

Only `common-harness-run` comparisons support the main claim that one method outperforms another.

---

## 5. Milestones and stop conditions

| Milestone | Scope | Completion condition | Stop condition |
|---|---|---|---|
| M0 | Upstream bootstrap | Untouched LU-KV smoke run succeeds; commits and environment saved | Upstream cannot run or dependencies conflict |
| M1 | E0 capture/self-tests | All capture, RoPE, invariance, and serialization tests pass | Any mismatch in pre/post-RoPE reconstruction or GQA indexing |
| M2 | G0 geometry | Complete frozen G0 run; gate decision JSON produced | Any P1-P4 failure; no G1 without amendment |
| M3 | G1 function | Complete oracle grouping comparison and equivalence decision | Oracle unavailable without approved fallback; equivalence margin not frozen |
| M4 | Small downstream sanity | One compact grouping-by-selector downstream matrix completed | G0/G1 pass but deployable signal absent; diagnose before scale-out |

The junior-researcher handoff should occur only after M4 unless the senior researcher explicitly changes the handoff point.

---

## 6. Package architecture

Create the following package. Names may vary only when upstream conventions require it; preserve the separation of responsibilities.

```text
poscluster/
├── capture/
│   ├── hooks.py
│   ├── llama_capture.py
│   ├── rope.py
│   ├── writer.py
│   └── schema.py
├── clustering/
│   ├── spherical_kmeans.py
│   ├── assignments.py
│   └── centroids.py
├── interventions/
│   ├── permutation.py
│   ├── scaling.py
│   ├── global_offset.py
│   └── position_labels.py
├── groupings/
│   ├── learned_clusters.py
│   ├── position_bins.py
│   ├── random_matched.py
│   └── no_grouping.py
├── selectors/
│   ├── base.py
│   ├── oldest.py
│   ├── random_selector.py
│   ├── keydiff_adapter.py
│   └── oracle.py
├── oracle/
│   ├── lukv_adapter.py
│   ├── attention_mass.py
│   └── gqa_aggregation.py
├── metrics/
│   ├── clustering_metrics.py
│   ├── prediction.py
│   ├── utility.py
│   └── ratios.py
├── statistics/
│   ├── bootstrap.py
│   ├── equivalence.py
│   └── permutation_null.py
├── gates/
│   ├── g0.py
│   ├── g1.py
│   └── decisions.py
├── reporting/
│   ├── result_schema.py
│   ├── tables.py
│   ├── plots.py
│   └── provenance.py
└── utils/
    ├── hashing.py
    ├── seeds.py
    ├── device.py
    └── logging.py
```

Keep capture, oracle labels, deployed selectors, and statistics in separate modules to make leakage impossible by construction.

---

## 7. Configuration contract

Every run must be driven by a versioned YAML file. No scientific parameter may exist only as a command-line default.

Example G0 config:

```yaml
experiment: g0
protocol_version: "1.3"
model:
  id: meta-llama/Llama-3.1-8B-Instruct
  revision: null
  transformers_version: "4.53.0"
  dtype: bfloat16
  attention_backend: eager
capture:
  layers: [2, 8, 15, 22, 29]
  kv_heads: [0, 2, 4, 6]
  save_pre_rope: true
  save_post_rope: true
  storage_dtype: bfloat16
  cpu_analysis_dtype: float32
data:
  manifest: data_manifests/g0_documents_v1.json
clustering:
  algorithm: spherical_kmeans
  cluster_counts: [8, 16, 32]
  seeds: [101, 202, 303]
  max_iter: 300
  tolerance: 1.0e-4
position_labels:
  bins: 16
interventions:
  permutation:
    enabled: true
    seeds: [1101]
  scaling:
    enabled: true
    factor: 2
  global_offset_control:
    enabled: true
    offset: 257
statistics:
  bootstrap_replicates: 10000
  permutation_replicates: 1000
output_dir: results/g0/<run_id>
```

If `eager` attention is required only for capture, document that scientific tensors are equivalent to the intended inference path and keep production evaluation on the upstream-supported backend.

---

## 8. Capture implementation requirements

### 8.1 Target tensors

For each selected layer and KV head, capture:

- key states immediately after `k_proj` reshaping and **before RoPE**;
- key states immediately **after RoPE** and before any `repeat_kv` expansion;
- token IDs;
- actual position IDs;
- attention mask metadata;
- document ID and token count;
- model/config revision;
- layer index and KV-head index.

Expected logical shape per capture:

```text
[sequence_length, head_dim]
```

Capture native KV heads, not repeated query-head copies.

### 8.2 Hook strategy

Inspect the exact `transformers==4.53.0` Llama attention implementation used by LU-KV. Implement one of these, in preference order:

1. A narrow model subclass or attention wrapper that exposes pre-/post-RoPE keys.
2. A context-managed monkey patch restricted to capture runs.
3. A minimal local patch to the pinned Transformers source, documented by diff.

A normal module output hook is insufficient if it cannot access the exact pre-RoPE key state. Do not infer pre-RoPE keys by inverse rotation when a direct capture is possible.

### 8.3 Memory discipline

- Capture only the frozen layers and KV heads.
- Stream each document to disk immediately.
- Never retain all documents on GPU.
- Convert to CPU before serialization.
- Analysis loads one document/layer/head at a time.

### 8.4 Storage format

Use SafeTensors for arrays and JSON for metadata.

Example:

```text
captures/<document_id>/
├── keys.safetensors
└── metadata.json
```

Tensor names:

```text
layer_02/head_00/pre_rope
layer_02/head_00/post_rope
...
```

Metadata must include SHA-256 hashes of the raw input text, token IDs, and tensor file.

### 8.5 Capture schema

```json
{
  "schema_version": "1.0",
  "document_id": "doc_001",
  "domain": "technical",
  "requested_length_bucket": "4k",
  "actual_token_count": 4096,
  "model_id": "meta-llama/Llama-3.1-8B-Instruct",
  "model_revision": "<resolved revision>",
  "transformers_version": "4.53.0",
  "dtype": "bfloat16",
  "layers": [2, 8, 15, 22, 29],
  "kv_heads": [0, 2, 4, 6],
  "rope_theta": 500000.0,
  "rope_scaling": {},
  "text_sha256": "...",
  "token_ids_sha256": "...",
  "tensor_sha256": "...",
  "git_commit": "...",
  "config_hash": "..."
}
```

Do not hard-code the RoPE base shown in the example. Read the resolved model configuration.

---

## 9. RoPE reconstruction and interventions

### 9.1 Independent reconstruction self-test

Recompute the real post-RoPE key from captured pre-RoPE keys using:

- the actual resolved model RoPE configuration;
- the exact position IDs;
- FP32 arithmetic for the check.

Acceptance criteria must be dtype-aware and recorded. Suggested initial BF16 criteria:

```text
max_abs_error <= 5e-3
mean_abs_error <= 5e-4
mean_cosine_similarity >= 0.99999
```

Tighten if upstream numerics permit. Do not loosen after frozen data are seen without an amendment.

### 9.2 Uniform random position permutation

- Permute the observed position IDs within each document.
- Preserve the multiset of positions.
- Keep every pre-RoPE key fixed.
- Apply RoPE at the reassigned position.
- Compute position labels from the reassigned positions.
- Save the permutation seed and vector hash.

### 9.3 Position scaling

- Use `p'_i = 2 p_i`.
- Confirm the model's rotary implementation supports the resulting indices.
- If a modulo-safe or equivalent implementation is required, stop and document the exact mathematical substitution before running G0.
- Compute synthetic relative-position labels from `p'` using the protocol's 16-bin rule.

### 9.4 Global-offset negative control

A common offset is not a causal intervention. It is a correctness test.

For `p'_i = p_i + Delta`, assert:

1. Pairwise cosine matrices are unchanged within tolerance.
2. If original learned centroids and data are both rotated by the same orthogonal transformation, assignments are exactly identical.
3. Re-fitting with equivalently rotated initialization yields ARI = 1 up to label permutation.
4. AMI with position bins is unchanged within tolerance.

Do not include this condition in `Delta_synth_lh`.

---

## 10. Spherical k-means implementation

### 10.1 Primary implementation

Use L2-normalized keys and deterministic K-means in FP32. Scikit-learn KMeans on normalized vectors is acceptable for the gate. Configure:

- `n_clusters` from `{8,16,32}`;
- `n_init=1` because seeds are explicitly enumerated;
- deterministic `random_state`;
- fixed `max_iter` and tolerance;
- no MiniBatchKMeans in the primary gate.

Record convergence status and inertia for every run.

### 10.2 Label permutation

Cluster labels have no intrinsic identity. Use ARI/AMI for comparisons or an optimal label matching only when exact assignment comparison is required.

### 10.3 Empty/degenerate handling

- Raise on NaN or infinite keys.
- Raise if normalized key norm is zero beyond a pre-specified tolerance.
- Report collapsed or empty clusters.
- Do not silently reduce C.
- If K-means fails to converge, record the failure and do not discard the configuration.

---

## 11. E0 self-test suite

All tests run on an excluded 512-1,024-token development prompt. This prompt must never enter G0/G1.

| Test | Requirement | Acceptance criterion |
|---|---|---|
| E0-T1 | Capture shapes | Correct sequence/head dimensions; native KV heads only |
| E0-T2 | Position IDs | Captured IDs match tokenizer/model path exactly |
| E0-T3 | RoPE reconstruction | Meets frozen numeric tolerances |
| E0-T4 | Serialization | Reloaded tensors equal saved tensors exactly |
| E0-T5 | Determinism | Same config/seed gives identical labels and result hashes |
| E0-T6 | Global-offset cosine | Pairwise cosine matrices unchanged |
| E0-T7 | Global-offset labels | ARI = 1 with transformed initialization |
| E0-T8 | Global-offset AMI | Difference within numerical tolerance |
| E0-T9 | Permutation intervention | Relative geometry changes; permutation metadata correct |
| E0-T10 | Scaling intervention | Relative geometry changes; assigned positions correct |
| E0-T11 | GQA mapping | KV head to query-head mapping matches model config |
| E0-T12 | Leakage separation | Modifying oracle/future data cannot change deployed clustering outputs |

Generate:

```text
results/self_tests/<run_id>/report.json
results/self_tests/<run_id>/report.md
```

The JSON must include a Boolean `all_passed`. The G0 runner must refuse to execute unless it is given the hash of a passing E0 report.

---

## 12. G0 implementation

Implement the frozen protocol exactly.

### 12.1 Required data

- Model: Llama-3.1-8B-Instruct.
- At least 20 natural documents.
- At least two domains.
- Approximately 4K and 16K prompt-length strata.
- Layers: `[2,8,15,22,29]`.
- KV heads: `[0,2,4,6]`.
- C: `[8,16,32]`.
- Seeds: three frozen seeds.

### 12.2 Metrics

For every document/layer/head/C/seed/condition, save:

- AMI between cluster label and 16 relative-position bins;
- clustering inertia and convergence;
- cluster occupancy vector;
- held-out position prediction statistics where applicable;
- fixed-centroid reassignment rate for synthetic moves.

### 12.3 Held-out position prediction

- Split at the document level.
- Fit cluster-to-position majority mapping on training documents.
- Evaluate balanced accuracy on held-out documents.
- Run at least 1,000 within-document cluster-label permutations.
- Every permutation repeats the complete train/evaluate process.

### 12.4 Gate reductions

Implement exactly:

```text
Delta_lh = median over documents, C, seeds of (AMI_post - AMI_pre)
Delta_synth_lh = median over documents, C, seeds, causal schemes of (AMI_synth - AMI_pre)
```

Causal schemes include only permutation and scaling.

### 12.5 Clustered document bootstrap

Use 10,000 bootstrap replicates unless runtime is prohibitive and approval is received.

For each replicate:

1. Sample documents with replacement.
2. Keep all layer/head/config results belonging to each sampled document together.
3. Recompute every `Delta_lh` from the sampled documents.
4. Take the median across the 20 pair values.

Save the complete bootstrap distribution or a compressed deterministic representation plus seed.

### 12.6 Gate decision

Produce a machine-readable decision:

```json
{
  "gate": "G0",
  "protocol_version": "1.3",
  "p1": {"observed": 0, "required": 14, "passed": false},
  "p2": {"ci_low": 0.0, "ci_high": 0.0, "passed": false},
  "p3": {"observed_fraction": 0.0, "required": 0.70, "passed": false},
  "p4": {"positive_layers": 0, "required": 4, "passed": false},
  "overall_passed": false,
  "config_hash": "...",
  "git_commit": "...",
  "e0_report_hash": "..."
}
```

The runner must not reinterpret or soften a failed gate.

---

## 13. G1 implementation

Do not begin G1 until G0 passes and the decision file is committed.

### 13.1 Oracle

First locate and wrap the exact LU-KV projected-value-aware oracle implementation. Prefer adaptation over reimplementation.

Required behavior:

- preserve LU-KV's projected-value normalization and attention horizon;
- aggregate query heads belonging to each KV head;
- sum aggregation is primary;
- max aggregation is diagnostic;
- future attention mass is a fallback only after explicit approval.

Create an equivalence test comparing the wrapper to the upstream LU-KV implementation on a fixed capture.

### 13.2 Groupings

Implement:

1. Learned spherical-k-means clusters.
2. Equal-width relative position bins with group count C.
3. Random partition matching the learned-cluster occupancy vector exactly.
4. Random partition matching the position-bin occupancy vector exactly.
5. No grouping.

Random partitions must be uniform over assignments consistent with the specified occupancy vector. Document the sampler and test it.

### 13.3 Allocation

Allocate retained slots proportionally to group occupancy.

Requirements:

- exact matched total budget;
- deterministic largest-remainder or upstream-consistent integer allocation;
- no group may receive more slots than occupancy;
- overflow redistribution must conserve the total budget;
- unit tests for awkward group sizes and empty groups.

### 13.4 Oracle selection and utility

Within each group, oracle selection keeps the highest oracle-importance tokens. `U(g, oracle)` is the sum of retained oracle importance.

Run budgets:

- 25% retained;
- 12.5% retained.

Run all C values and all clustering seeds. Run at least 20 random matched partitions per configuration.

### 13.5 Equivalence testing

Do not score G1 evaluation data until `gamma` and `delta` are frozen from dedicated validation runs.

```text
delta = gamma * [U(cluster, oracle) - U(random_cluster_size, oracle)]_validation
```

Then calculate a paired bootstrap CI for:

```text
U(position, oracle) - U(cluster, oracle)
```

Equivalence holds only if the entire interval is inside `[-delta, +delta]`.

### 13.6 G1 outputs

Produce raw utility tables, percentages of the no-grouping ceiling, grouping tax, GroupingRetention, equivalence decisions, seed ranges, and C-dependent outcomes.

---

## 14. Selector interface and downstream readiness

Define a common selector interface:

```python
class Selector(Protocol):
    def select(
        self,
        *,
        keys: torch.Tensor,
        values: torch.Tensor | None,
        positions: torch.Tensor,
        budget: int,
        metadata: dict,
    ) -> torch.Tensor:
        """Return retained token indices as a 1-D integer tensor."""
```

Initial selectors:

- oldest-first;
- random;
- KeyDiff adapter using upstream code;
- oracle.

The grouping-by-selector harness must be configurable without editing experiment logic. Future query-shaped selectors are explicitly out of scope until separately approved.

---

## 15. Result and provenance contract

Every run directory must contain:

```text
<run_dir>/
├── config.yaml
├── resolved_config.yaml
├── environment.json
├── provenance.json
├── stdout.log
├── stderr.log
├── metrics.jsonl
├── summary.json
├── failures.jsonl
└── artifacts/
```

`environment.json` must include:

- Python, PyTorch, Transformers, CUDA, driver, flash-attn, sklearn versions;
- GPU model and memory;
- hostname;
- model and tokenizer resolved revisions;
- upstream and project commit hashes.

`provenance.json` must include:

- config hash;
- data-manifest hash;
- protocol file hash;
- E0 report hash for G0/G1;
- parent run IDs;
- start/end timestamps.

Do not overwrite run directories. Failed runs remain preserved.

---

## 16. Table-generation deliverables

Implement scripts that generate publication-ready CSVs from result JSON, not by manually copying terminal output.

Required initial tables:

### Table G0-1: Layer/head geometry

```text
layer,kv_head,C,pre_ami,post_ami,delta_ami,synthetic_delta_ami,reassignment_rate,position_balanced_accuracy
```

### Table G0-2: Gate summary

```text
criterion,required,observed,passed
```

### Table G1-1: Grouping utility

```text
budget,C,seed,grouping,raw_utility,pct_no_grouping_ceiling,random_reference,grouping_tax
```

### Table G1-2: Equivalence

```text
budget,C,position_minus_cluster,ci_low,ci_high,delta,equivalent
```

### Table Full-1: Grouping by selector

```text
grouping,selector,budget,oracle_utility,downstream_score,gap_recovered
```

All ratios must be generated from raw values using the frozen formulas. Never enter ratios manually.

---

## 17. Testing and continuous integration

### 17.1 Test categories

```text
tests/unit/
tests/integration/
tests/golden/
tests/statistics/
```

### 17.2 Required tests

- RoPE reconstruction against captured model output.
- Global-offset exact assignment invariance.
- Position permutation reproducibility.
- Position scaling metadata correctness.
- R=1 / no-grouping consistency where applicable.
- Occupancy-matched random sampler exact counts.
- Budget conservation after integer rounding and overflow.
- Cluster-label permutation invariance of metrics.
- Bootstrap reproducibility under fixed seed.
- Equivalence test known-positive and known-negative synthetic cases.
- Oracle wrapper equivalence against upstream LU-KV.
- Future-label corruption cannot change deployed KeyDiff/clustering selection.

### 17.3 CI policy

CPU unit tests must run on every commit. GPU integration tests may run manually but must be invoked by one command and produce JUnit/JSON output.

---

## 18. Commands that must exist

Claude Code must provide working commands with `--help` documentation:

```bash
# Upstream smoke
bash scripts/run_upstream_smoke.sh

# Capture excluded dev prompt and run E0
python -m poscluster.capture.cli --config configs/e0_dev.yaml
python -m poscluster.tests.run_e0 --config configs/e0_dev.yaml

# Capture frozen G0 documents
python -m poscluster.capture.cli --config configs/g0_capture.yaml

# Run G0 analysis and gate
python -m poscluster.gates.g0 --config configs/g0.yaml
python -m poscluster.reporting.tables --run-dir results/g0/<run_id>

# Run G1 validation/evaluation
python -m poscluster.gates.g1 --config configs/g1_validation.yaml
python -m poscluster.gates.g1 --config configs/g1_eval.yaml

# Run tests
pytest -q
```

Provide a top-level `Makefile` or `justfile` with at least:

```text
setup
upstream-smoke
test
test-gpu
e0
g0-capture
g0-analysis
g1-validation
g1-eval
tables
```

---

## 19. First development task

Perform only the following first task before implementing G0 statistics:

### Task F1 — Upstream smoke and capture proof

1. Clone and pin LU-KV.
2. Install it without upgrading versions beyond upstream requirements unless unavoidable.
3. Run one untouched KeyDiff/LU-KV smoke example.
4. Identify the exact Llama attention code path for pre-/post-RoPE keys.
5. Implement capture for one excluded 512-1,024-token prompt, one layer, one KV head.
6. Independently reconstruct post-RoPE keys.
7. Implement the global-offset invariance self-test.
8. Save a complete E0 partial report.
9. Commit the result.

### F1 acceptance criteria

- Untouched upstream command succeeds.
- Capture file reloads exactly.
- Pre-/post-RoPE reconstruction meets tolerance.
- Pairwise cosine matrix is invariant under global offset.
- ARI is 1 under transformed-centroid assignment and equivalent re-fit initialization.
- No frozen G0 data have been touched.

At completion, report:

```text
files added/changed
upstream commit
project commit
exact commands run
test results
known limitations
next proposed task
```

Do not proceed automatically to full G0 capture until the researcher approves F1.

---

## 20. Escalation conditions

Stop and ask for a decision when any of these occurs:

- the exact upstream LU-KV oracle cannot be located or reproduced;
- the pinned LU-KV environment cannot run on the available CUDA/PyTorch stack;
- pre-RoPE keys cannot be directly captured without changing model numerics;
- eager and FlashAttention paths produce meaningfully different captured keys;
- position scaling exceeds a supported RoPE domain or requires a nontrivial substitute;
- global-offset invariance fails after numerical/debugging checks;
- a requested statistical rule is underspecified;
- an upstream bug forces a methodological choice;
- data access or model licensing prevents a frozen run.

Do not resolve these by silently changing the protocol.

---

## 21. Definition of done for the senior-led phase

The senior-led code phase is complete when:

1. M0 upstream smoke is reproducible.
2. E0 self-tests all pass.
3. G0 is run exactly once on the frozen study manifest and its decision is committed.
4. If G0 passes, G1 is run with a frozen equivalence margin.
5. A compact downstream sanity matrix has been completed with a deployable selector.
6. The repository can be cloned on a clean GPU VM and the complete path can be rerun from documented commands.
7. The junior receives a runbook containing only scale-out tasks, not unresolved core implementation work.

---

## 22. References and verified upstream facts

- LU-KV official repository: https://github.com/baidu-baige/LU-KV  
  Verified as a fork of NVIDIA KVPress; provides LU-KV, LongBench/RULER evaluation scripts, baseline scripts, and curve-data generation.
- LU-KV paper: https://arxiv.org/abs/2602.08585
- NVIDIA KVPress: https://github.com/NVIDIA/kvpress  
  Provides KV-cache compression presses and includes `KeyDiffPress`.
- ClusterKV official repository: https://github.com/sjtu-zhao-lab/ClusterKV
- ClusterKV paper: https://arxiv.org/abs/2412.03213
- KeyDiff paper: https://arxiv.org/abs/2504.15364

---

## Appendix A — Handoff checklist

### Before coding

- [ ] Gate protocol v1.3 copied into `docs/` and hash recorded.
- [ ] LU-KV commit pinned.
- [ ] Environment exported.
- [ ] Excluded development prompt identified.
- [ ] No G0 document tensor captured.

### Before freezing G0

- [ ] All E0 tests pass.
- [ ] Document manifest committed.
- [ ] Model/tokenizer revisions resolved and committed.
- [ ] Seeds committed.
- [ ] Protocol status changed to FROZEN.
- [ ] Clean commit created.

### Before G1

- [ ] G0 decision committed and passed.
- [ ] LU-KV oracle wrapper matches upstream.
- [ ] Validation split committed.
- [ ] Gamma and delta frozen.
- [ ] Random occupancy sampler tests pass.

### Before junior handoff

- [ ] Small downstream sanity matrix completed.
- [ ] Tables generated automatically.
- [ ] Clean-VM reproduction tested.
- [ ] Junior runbook created.

