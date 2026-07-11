# ESCALATION — attention backend for G0 capture (BLOCKS freeze)

**Raised:** during G3/G4 (pre-freeze), after F1 GO. **Status:** open — needs a
researcher decision. **Protocol NOT frozen; no G0 data captured.**

This is a handoff §20 stop condition: *"eager and FlashAttention paths produce
meaningfully different captured keys ... Do not resolve these by silently
changing the protocol."*

## What happened

The frozen config (`configs/g0_capture.yaml`, per handoff §7) specifies
`attention_backend: eager`. **Eager attention OOMs on the 16k-token stratum**:
`eager_attention_forward` materializes the full `[1, 32, 16384, 16384]` softmax
matrix → a 32 GiB allocation on top of the 8B weights, exceeding the 80 GB A100.
(4k stratum captures fine on eager.)

Memory-safe backends (`sdpa`, flash) avoid the full matrix. But switching backend
changes the captured keys — because keys past layer 0 depend on `hidden_states`,
which accumulate small eager-vs-sdpa attention numerical differences through the
network.

## Characterization (Llama-3.1-8B-Instruct, 402-token probe, layers {2,8,15,22,29}, head 0)

**Capture is deterministic** — eager-vs-eager max_abs = exactly 0.0 at every layer.

**Backend difference in post-RoPE keys grows with depth and is a bf16 amplification:**

| layer | eager-vs-sdpa max_abs (bf16) | eager-vs-sdpa max_abs (fp32) |
|------:|-----------------------------:|-----------------------------:|
| 2  | 0.16 | 3e-5 |
| 8  | 1.00 | 2.2e-4 |
| 15 | 5.12 | 9.2e-4 |
| 22 | 3.61 | 1.0e-3 |
| 29 | 7.12 | 2.1e-3 |

So the *underlying* fp32 keys agree to ~1e-3; bf16 rounding blows the difference
up to single-digit max-abs.

**Impact on the science (bf16, C=16, seed=101):**

| layer | mean cosine(eager,sdpa) | cluster ARI(eager,sdpa) | position-AMI eager | position-AMI sdpa | \|ΔAMI\| |
|------:|------------------------:|------------------------:|-------------------:|------------------:|--------:|
| 2  | 0.99999 | 0.51 | 0.649 | 0.617 | 0.032 |
| 8  | –       | –    | 0.598 | 0.650 | 0.053 |
| 15 | –       | –    | 0.710 | 0.667 | 0.044 |
| 22 | –       | –    | 0.381 | 0.441 | 0.060 |
| 29 | 0.99924 | 0.72 | 0.724 | 0.747 | 0.023 |

Reading: **cluster labels are materially backend-sensitive** (ARI 0.51–0.72), but
the **gate quantity — position-AMI — is much more stable** (|diff| 0.02–0.06).
Since P1/P2 use `Δ_lh = AMI_post − AMI_pre` within a single backend, the shared
backend offset partially cancels; but a 0.02–0.06 wobble can still flip a
near-zero `Δ_lh` at the P1 margin.

## The decision needed

A backend must be fixed for the entire frozen study (eager cannot serve the 16k
stratum). Options:

- **(A) Fix `sdpa` (or flash) for all G0 capture** — memory-safe, internally
  consistent. Document keys as backend-dependent in bf16; keep the whole study on
  one backend; run a small eager-vs-sdpa ΔAMI robustness check on the 4k stratum
  (where eager fits) and report it. *Recommended.* Matches the upstream-supported
  inference backend better than eager anyway.
- **(B) Capture the forward in fp32** (weights upcast) — shrinks backend
  divergence to ~1e-3 and stabilizes clustering, but changes the model from its
  deployed bf16 precision (a different scientific object) and doubles memory/time.
- **(C) Keep eager for 4k, engineer eager to fit 16k** (chunked attention / memory
  config) — fragile; still leaves a per-stratum backend split unless all strata
  use it.

This interacts with the frozen T3 Gate C ("store native bf16; cast to fp32 for
analysis") — note that bf16→fp32 casting does NOT recover the precision lost in
the bf16 forward, so Gate C alone does not remove the backend sensitivity.

## What I did NOT do

Did not pick a backend, did not freeze the protocol, did not capture G0 data.
The capture path is now backend-configurable (`model.attention_backend` in the
G0 config) so the chosen policy drops in without code changes.
