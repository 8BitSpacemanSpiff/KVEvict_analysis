# G0 supplementary — cluster-count sensitivity (NON-GATING)

Motivated by the LSH/IVF heuristic C ≈ √N: does the G0 positional-clustering
effect persist at large, deployment-relevant cluster counts? Reuses the frozen G0
captures; position bins fixed at R=16 for comparability. **Does not affect the
frozen G0 gate decision (P1–P4 PASS).** √T: 4k→64, 16k→128.

Median ΔAMI(post−pre); positive pairs of 20:

| Stratum | C=8 | C=16 | C=32 | C=64 | C=128 |
|---|---|---|---|---|---|
| 4k  (√T=64)  | 0.438 (19/20) | 0.544 (19) | 0.563 (19) | **0.505 (19) √T** | 0.436 (19) |
| 16k (√T=128) | 0.432 (20/20) | 0.452 (20) | 0.491 (20) | 0.508 (20) | **0.488 (20) √T** |

Findings: the effect is strongly positive at every C (0.43–0.56); √T sits near the
peak, not a tail; the positive-pair count never degrades. A mild inverted-U peaks
near C=32–64 and eases at C=128 — partly a bins-vs-clusters granularity artifact
(128 clusters vs 16 position bins), not a real weakening. Conclusion: the G0
finding is not a small-C artifact and holds at C≈√T.

Artifacts: `results/g0_supplementary/c_sweep_table.csv`, `c_sweep_metrics.jsonl`.
