"""Phase F.1 — what do SimBin-style bins encode? (position vs content).

Position and content metrics for a fixed grouping label vector, plus position- and
occupancy-matched random controls so a content effect is only claimed BEYOND position.
All measures are per (doc, layer, head, seed); aggregation lives in the experiment.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from ..groupings.random_matched import random_matched


def ami(a, b):
    return float(adjusted_mutual_info_score(a, b, average_method="arithmetic"))


def ari(a, b):
    return float(adjusted_rand_score(a, b))


def rel_position_bins(n: int, res: int) -> np.ndarray:
    return np.minimum((res * np.arange(n) // n).astype(np.int64), res - 1)


# ------------------------------- position ---------------------------------- #
def within_bin_position_stats(labels: np.ndarray, n: int) -> dict:
    """Occupancy-weighted within-bin positional concentration (relative positions)."""
    rel = np.arange(n) / max(n - 1, 1)          # relative position in [0,1]
    global_var = rel.var() if n > 1 else 1.0
    nvars, spans, runs, w = [], [], [], []
    for g in np.unique(labels):
        idx = np.nonzero(labels == g)[0]
        if len(idx) < 2:
            continue
        r = rel[idx]
        nvars.append(r.var() / global_var if global_var > 0 else 0.0)
        spans.append(np.quantile(r, 0.95) - np.quantile(r, 0.05))     # 90% span
        # longest contiguous run of consecutive ordinals in this bin
        s = np.sort(idx)
        breaks = np.nonzero(np.diff(s) != 1)[0]
        seglens = np.diff(np.concatenate([[-1], breaks, [len(s) - 1]]))
        runs.append(int(seglens.max()))
        w.append(len(idx))
    w = np.asarray(w, dtype=np.float64)
    if w.sum() == 0:
        return {"norm_position_variance": None, "position_90_span": None, "max_contiguous_run": None}
    return {
        "norm_position_variance": float(np.average(nvars, weights=w)),
        "position_90_span": float(np.average(spans, weights=w)),
        "max_contiguous_run": float(np.average(runs, weights=w)),
    }


def same_bin_vs_distance(labels: np.ndarray, n: int, n_bins: int = 20, n_pairs: int = 40000,
                         seed: int = 0) -> dict:
    """P(same bin | |Δ relative position|) curve — periodicity flags RoPE sectors."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    m = i != j
    i, j = i[m], j[m]
    dist = np.abs(i - j) / (n - 1)
    same = (labels[i] == labels[j]).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(dist, edges) - 1, 0, n_bins - 1)
    curve = np.array([same[b == k].mean() if (b == k).any() else np.nan for k in range(n_bins)])
    centers = (edges[:-1] + edges[1:]) / 2
    return {"distance_centers": centers.tolist(), "p_same_bin": curve.tolist(),
            "overall_p_same": float(same.mean())}


# ------------------------------- content ----------------------------------- #
def _unit(K):
    K = np.asarray(K, dtype=np.float64)
    return K / np.clip(np.linalg.norm(K, axis=1, keepdims=True), 1e-12, None)


def within_bin_and_matched_cosine(labels: np.ndarray, keys: np.ndarray, n: int,
                                  n_pairs: int = 40000, n_dist_bins: int = 20, seed: int = 0) -> dict:
    """Mean cosine of same-bin key pairs and of controls matched to the same-bin
    position-distance distribution (and occupancy). `keys` should be PRE-RoPE for the
    content question. Returns the semantic residual (same-bin − matched-random)."""
    U = _unit(keys)
    rng = np.random.default_rng(seed)

    # sample same-bin pairs
    order = np.argsort(labels, kind="stable")
    sorted_lab = labels[order]
    same_i, same_j = [], []
    for g in np.unique(labels):
        idx = np.nonzero(labels == g)[0]
        if len(idx) < 2:
            continue
        k = min(len(idx) * 4, max(200, n_pairs // max(1, len(np.unique(labels)))))
        a = idx[rng.integers(0, len(idx), k)]
        b = idx[rng.integers(0, len(idx), k)]
        mm = a != b
        same_i.append(a[mm]); same_j.append(b[mm])
    if not same_i:
        return {"within_bin_cosine": None, "occ_matched_cosine": None,
                "pos_occ_matched_cosine": None, "semantic_gain": None}
    si = np.concatenate(same_i); sj = np.concatenate(same_j)
    same_cos = (U[si] * U[sj]).sum(1)
    same_dist = np.abs(si - sj) / (n - 1)

    # occupancy-matched random pairs (fully random)
    ri = rng.integers(0, n, len(si)); rj = rng.integers(0, n, len(si))
    mm = ri != rj; ri, rj = ri[mm], rj[mm]
    occ_cos = (U[ri] * U[rj]).sum(1)

    # position-AND-occupancy-matched random pairs: match the same-bin distance histogram
    edges = np.linspace(0, 1, n_dist_bins + 1)
    sb = np.clip(np.digitize(same_dist, edges) - 1, 0, n_dist_bins - 1)
    # precompute random pairs and their distance bin
    RI = rng.integers(0, n, len(si) * 3); RJ = rng.integers(0, n, len(si) * 3)
    mm = RI != RJ; RI, RJ = RI[mm], RJ[mm]
    rdist = np.abs(RI - RJ) / (n - 1)
    rb = np.clip(np.digitize(rdist, edges) - 1, 0, n_dist_bins - 1)
    pm_i, pm_j = [], []
    for k in range(n_dist_bins):
        need = int((sb == k).sum())
        pool = np.nonzero(rb == k)[0]
        if need == 0 or len(pool) == 0:
            continue
        pick = pool[rng.integers(0, len(pool), need)]
        pm_i.append(RI[pick]); pm_j.append(RJ[pick])
    if pm_i:
        pmi = np.concatenate(pm_i); pmj = np.concatenate(pm_j)
        pm_cos = (U[pmi] * U[pmj]).sum(1)
    else:
        pm_cos = occ_cos
    return {
        "within_bin_cosine": float(same_cos.mean()),
        "occ_matched_cosine": float(occ_cos.mean()),
        "pos_occ_matched_cosine": float(pm_cos.mean()),
        "semantic_gain": float(same_cos.mean() - pm_cos.mean()),   # residual beyond position
    }


def token_type_enrichment(labels: np.ndarray, token_ids: np.ndarray, n: int,
                          n_pairs: int = 40000, seed: int = 0) -> dict:
    """Same-bin same-token-ID rate vs position-matched random (content-identity proxy)."""
    rng = np.random.default_rng(seed)
    # same-bin pairs
    si, sj = [], []
    for g in np.unique(labels):
        idx = np.nonzero(labels == g)[0]
        if len(idx) < 2:
            continue
        k = min(len(idx) * 4, 2000)
        a = idx[rng.integers(0, len(idx), k)]; b = idx[rng.integers(0, len(idx), k)]
        mm = a != b; si.append(a[mm]); sj.append(b[mm])
    if not si:
        return {"same_bin_same_token_rate": None, "random_same_token_rate": None}
    si = np.concatenate(si); sj = np.concatenate(sj)
    same_rate = float((token_ids[si] == token_ids[sj]).mean())
    ri = rng.integers(0, n, len(si)); rj = rng.integers(0, n, len(si))
    mm = ri != rj
    rand_rate = float((token_ids[ri[mm]] == token_ids[rj[mm]]).mean())
    return {"same_bin_same_token_rate": same_rate, "random_same_token_rate": rand_rate}
