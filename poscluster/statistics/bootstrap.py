"""Clustered document bootstrap for the G0 aggregate median Δ (protocol §2.7 P2,
handoff §12.5).

For each replicate: resample documents with replacement, keeping ALL layer–head
results from a sampled document together; recompute every Δ_lh from the resampled
documents; then take the median over the 20 recomputed pair values. The 95% CI of
this aggregate statistic must lie above zero.
"""
from __future__ import annotations

import numpy as np


def clustered_document_bootstrap(
    diffs_by_pair_doc: dict,
    pairs: list,
    docs: list,
    n_replicates: int = 10000,
    seed: int = 0,
    ci: tuple = (2.5, 97.5),
) -> dict:
    """diffs_by_pair_doc[pair][doc] -> 1-D array of per-(C,seed) (AMI_post − AMI_pre).

    Returns the point aggregate median and the bootstrap CI of that aggregate.
    """
    rng = np.random.default_rng(seed)
    n = len(docs)
    docs = list(docs)

    # point estimate: Δ_lh = median over {d, C, s}; aggregate = median over pairs
    point_pair = []
    for p in pairs:
        vals = np.concatenate([diffs_by_pair_doc[p][d] for d in docs])
        point_pair.append(np.median(vals))
    point_aggregate = float(np.median(point_pair))

    stats = np.empty(n_replicates)
    for r in range(n_replicates):
        idx = rng.integers(0, n, n)
        sampled = [docs[i] for i in idx]
        pair_meds = np.empty(len(pairs))
        for j, p in enumerate(pairs):
            vals = np.concatenate([diffs_by_pair_doc[p][d] for d in sampled])
            pair_meds[j] = np.median(vals)
        stats[r] = np.median(pair_meds)

    lo, hi = np.percentile(stats, ci)
    return {
        "point_aggregate_median": point_aggregate,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_pct": list(ci),
        "n_replicates": n_replicates,
        "bootstrap_mean": float(stats.mean()),
        "above_zero": bool(lo > 0.0),
    }
