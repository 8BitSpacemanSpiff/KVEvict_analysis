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


def _sample_same_bin_pairs(labels, n, rng, per_bin_cap=4):
    si, sj = [], []
    G = len(np.unique(labels))
    for g in np.unique(labels):
        idx = np.nonzero(labels == g)[0]
        if len(idx) < 2:
            continue
        k = min(len(idx) * per_bin_cap, max(200, 40000 // max(1, G)))
        a = idx[rng.integers(0, len(idx), k)]
        b = idx[rng.integers(0, len(idx), k)]
        mm = a != b
        si.append(a[mm]); sj.append(b[mm])
    if not si:
        return None, None
    return np.concatenate(si), np.concatenate(sj)


def _joint_cell(relbin, i, j, R):
    """Symmetric joint relative-position cell id for a pair (order-independent)."""
    a = np.minimum(relbin[i], relbin[j]); b = np.maximum(relbin[i], relbin[j])
    return a * R + b


def within_bin_and_matched_cosine(labels: np.ndarray, keys: np.ndarray, n: int, R: int = 16,
                                  n_dist_bins: int = 20, seed: int = 0) -> dict:
    """Mean cosine of same-bin key pairs and of matched-random controls. `keys` must be
    the EFFECTIVE pre-RoPE keys for the (possibly permuted) arrangement. Matching uses
    the ordinal slot position. Reports a distance-matched control and a stronger
    JOINT relative-position (bin_i, bin_j) matched control, pair- and equal-bin-weighted."""
    U = _unit(keys)
    rng = np.random.default_rng(seed)
    relbin = rel_position_bins(n, R)
    si, sj = _sample_same_bin_pairs(labels, n, rng)
    if si is None:
        return {k: None for k in ["within_bin_cosine", "position_distance_matched_cosine",
                                  "joint_position_matched_cosine", "semantic_gain_distance",
                                  "semantic_gain_joint_pairweighted", "semantic_gain_joint_equalbin"]}
    same_cos = (U[si] * U[sj]).sum(1)
    same_dist = np.abs(si - sj) / (n - 1)

    # big random pool
    npool = max(len(si) * 6, 60000)
    RI = rng.integers(0, n, npool); RJ = rng.integers(0, n, npool)
    keep = RI != RJ; RI, RJ = RI[keep], RJ[keep]
    Rcos = (U[RI] * U[RJ]).sum(1)

    # --- distance-matched control ---
    edges = np.linspace(0, 1, n_dist_bins + 1)
    sb = np.clip(np.digitize(same_dist, edges) - 1, 0, n_dist_bins - 1)
    rdist = np.abs(RI - RJ) / (n - 1)
    rb = np.clip(np.digitize(rdist, edges) - 1, 0, n_dist_bins - 1)
    dm = []
    for k in range(n_dist_bins):
        need = int((sb == k).sum()); pool = np.nonzero(rb == k)[0]
        if need and len(pool):
            dm.append(Rcos[pool[rng.integers(0, len(pool), need)]])
    dist_cos = np.concatenate(dm) if dm else Rcos[:len(si)]

    # --- joint (bin_i, bin_j) matched control ---
    scell = _joint_cell(relbin, si, sj, R)
    rcell = _joint_cell(relbin, RI, RJ, R)
    hist = np.bincount(scell, minlength=R * R)
    jm, per_cell_gain = [], []
    for c in np.nonzero(hist)[0]:
        need = int(hist[c]); pool = np.nonzero(rcell == c)[0]
        within_c = same_cos[scell == c]
        if len(pool) == 0:                          # deterministic fallback -> distance-matched
            ctrl_c = dist_cos[:need] if len(dist_cos) else Rcos[:need]
        else:
            ctrl_c = Rcos[pool[rng.integers(0, len(pool), need)]]
        jm.append(ctrl_c)
        per_cell_gain.append(float(within_c.mean() - ctrl_c.mean()))
    joint_cos = np.concatenate(jm) if jm else Rcos[:len(si)]
    return {
        "within_bin_cosine": float(same_cos.mean()),
        "position_distance_matched_cosine": float(dist_cos.mean()),
        "joint_position_matched_cosine": float(joint_cos.mean()),
        "semantic_gain_distance": float(same_cos.mean() - dist_cos.mean()),
        "semantic_gain_joint_pairweighted": float(same_cos.mean() - joint_cos.mean()),
        "semantic_gain_joint_equalbin": float(np.mean(per_cell_gain)) if per_cell_gain else None,
    }


def token_type_enrichment(labels: np.ndarray, token_ids: np.ndarray, n: int, R: int = 16,
                          seed: int = 0) -> dict:
    """Same-bin same-token-ID rate vs (a) global random and (b) joint relative-position
    matched random controls (content-identity proxy)."""
    rng = np.random.default_rng(seed)
    relbin = rel_position_bins(n, R)
    si, sj = _sample_same_bin_pairs(labels, n, rng)
    if si is None:
        return {"same_bin_same_token_rate": None, "global_random_same_token_rate": None,
                "joint_position_matched_same_token_rate": None}
    same_rate = float((token_ids[si] == token_ids[sj]).mean())
    npool = max(len(si) * 6, 60000)
    RI = rng.integers(0, n, npool); RJ = rng.integers(0, n, npool)
    keep = RI != RJ; RI, RJ = RI[keep], RJ[keep]
    global_rate = float((token_ids[RI[:len(si)]] == token_ids[RJ[:len(si)]]).mean())
    scell = _joint_cell(relbin, si, sj, R); rcell = _joint_cell(relbin, RI, RJ, R)
    hist = np.bincount(scell, minlength=R * R)
    match_i, match_j = [], []
    for c in np.nonzero(hist)[0]:
        need = int(hist[c]); pool = np.nonzero(rcell == c)[0]
        if len(pool):
            pick = pool[rng.integers(0, len(pool), need)]
            match_i.append(RI[pick]); match_j.append(RJ[pick])
    if match_i:
        mi = np.concatenate(match_i); mj = np.concatenate(match_j)
        joint_rate = float((token_ids[mi] == token_ids[mj]).mean())
    else:
        joint_rate = global_rate
    return {"same_bin_same_token_rate": same_rate,
            "global_random_same_token_rate": global_rate,
            "joint_position_matched_same_token_rate": joint_rate}
