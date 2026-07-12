"""Early-Established Anchor Status — synthetic gate suite (§6). Must pass before any
real-data verdict. CPU-only. Tests that the estimators recover planted structure and
that the position/opportunity confound is removed."""
import numpy as np
import pytest

from poscluster.analysis.early_anchor import (
    rank_percentile, spearman, position_basis, rank_residual_on_position,
    partial_corr_position, absorption_controlled, movement_toward_anchor,
    euclidean_distances, angular_distances, anchor_cosine, cone_profile,
)


# --------------------------- rank-stability plant -------------------------- #
def test_rank_stability_plant_recovers_ordering():
    rng = np.random.default_rng(0)
    n, Ln = 1500, 6
    base = rng.random(n)
    kind = np.array(["stable"] * int(0.7 * n) + ["drift"] * int(0.2 * n) + ["random"] * (n - int(0.7 * n) - int(0.2 * n)))
    rng.shuffle(kind)
    latent = np.zeros((n, Ln))
    drift_rate = rng.random(n)
    for l in range(Ln):
        for t in range(n):
            if kind[t] == "stable":
                latent[t, l] = base[t] + 1e-3 * rng.standard_normal()
            elif kind[t] == "drift":
                latent[t, l] = base[t] + 0.25 * drift_rate[t] * l
            else:
                latent[t, l] = rng.random()
    R = np.stack([rank_percentile(latent[:, l]) for l in range(Ln)], axis=1)   # [n, L]

    def stab(mask):
        return float(np.mean([spearman(R[mask, l], R[mask, l + 1]) for l in range(Ln - 1)]))
    s_stable = stab(kind == "stable"); s_drift = stab(kind == "drift"); s_random = stab(kind == "random")
    assert s_stable > 0.9
    assert s_stable > s_drift > s_random
    assert abs(s_random) < 0.2


# --------------------------- sink-corruption plant ------------------------- #
def test_sink_corruption_plant_recovers_under_no_sink_anchor():
    rng = np.random.default_rng(1)
    n, d = 600, 16
    # true structure lives in non-sink tokens around a direction; sinks are huge outliers
    keys = rng.standard_normal((n, d)) + np.array([2.0] + [0] * (d - 1))
    sink = np.zeros(n, bool); sink[:4] = True
    keys[:4] = np.array([0.0, 300.0] + [0] * (d - 2))           # sinks ROTATE the raw anchor (orthogonal axis)
    dE_all, mu_all = euclidean_distances(keys)
    dE_ns, mu_ns = euclidean_distances(keys, exclude=sink)
    # anchor cosine reduced by the sink corruption
    assert anchor_cosine(mu_all, mu_ns) < 0.9
    # under the all-token anchor the ranks are distorted vs the sink-excluded (true) ranks
    r_all = rank_percentile(dE_all[~sink]); r_ns = rank_percentile(dE_ns[~sink])
    true_dist = np.linalg.norm(keys[~sink] - keys[~sink].mean(0), axis=1)
    r_true = rank_percentile(true_dist)
    assert spearman(r_ns, r_true) > spearman(r_all, r_true)      # no-sink recovers the true ranks
    assert spearman(r_ns, r_true) > 0.9


# ----------------------------- absorption plant ---------------------------- #
def test_absorption_plant_positive_for_planted_null_for_control():
    rng = np.random.default_rng(2)
    n = 2000
    pos = np.arange(n); N = n
    R_l = rng.random(n)                                          # starting distance percentile
    M = rng.random(n)                                           # received mass (position-independent here)
    planted = np.zeros(n, bool); planted[: n // 2] = True
    T = np.where(planted, 0.4 * (M - 0.5) + 0.03 * rng.standard_normal(n), 0.03 * rng.standard_normal(n))
    a_pl = absorption_controlled(M[planted], T[planted], R_l[planted], pos[planted], N)
    a_null = absorption_controlled(M[~planted], T[~planted], R_l[~planted], pos[~planted], N)
    assert a_pl > 0.3                                            # recovers planted inward movement
    assert abs(a_null) < 0.1                                     # ~0 for the null subset


# ------------------------- opportunity-confound plant ---------------------- #
def test_opportunity_confound_removed_by_normalization_and_partialling():
    rng = np.random.default_rng(3)
    n = 3000
    pos = np.arange(n); N = n; group = 4
    n_elig = (N - pos).astype(np.float64)
    c = 0.01                                                    # constant per-opportunity probability
    M_raw = c * group * n_elig + 1e-4 * rng.standard_normal(n)  # inflated for EARLY tokens
    M_norm = M_raw / (group * n_elig + 1e-9)                    # ≈ c (constant)
    outcome = rank_percentile(pos) + 0.01 * rng.standard_normal(n)   # spuriously position-linked
    # raw mass strongly (negatively) tracks position; normalized mass does not
    assert abs(spearman(M_raw, pos)) > 0.95
    assert abs(spearman(M_norm, pos)) < 0.2
    # raw mass spuriously correlates with the position-linked outcome
    assert abs(spearman(M_raw, outcome)) > 0.9
    # position-partialling removes the confound (residual mass vs residual outcome ~0)
    resid_M = rank_residual_on_position(M_raw, pos, N)
    resid_out = rank_residual_on_position(outcome, pos, N)
    denom = np.linalg.norm(resid_M) * np.linalg.norm(resid_out)
    part = float(resid_M @ resid_out / denom)
    assert abs(part) < 0.2
    # normalized mass, being ~constant, carries no position-linked signal
    assert abs(partial_corr_position(M_norm, outcome, pos, N)) < 0.2


# ------------------------------- general gates ----------------------------- #
def test_general_gates():
    x = np.arange(200.0)
    assert spearman(x, x) == pytest.approx(1.0, abs=1e-9)                     # identical -> 1
    assert abs(spearman(x, np.random.default_rng(0).permutation(x))) < 0.2   # permuted -> ~0
    assert np.isnan(spearman(np.ones(50), x))                                # constant -> undefined
    # deterministic ties
    a = np.array([1, 1, 2, 2, 3, 3.0])
    assert np.array_equal(rank_percentile(a), rank_percentile(a.copy()))
    # position basis shape and movement sign
    Z = position_basis(np.arange(10), 10); assert Z.shape == (10, 5)
    T = movement_toward_anchor(np.array([0.8, 0.2]), np.array([0.5, 0.5]))
    assert T[0] > 0 and T[1] < 0                                              # toward vs away


def test_cone_and_angular_consistency():
    rng = np.random.default_rng(4)
    K = rng.standard_normal((500, 32))
    # cone = exact mean pairwise cosine; isotropic keys -> near 0
    assert abs(cone_profile(K)) < 0.05
    aligned = np.array([1.0] + [0] * 31) + 0.1 * rng.standard_normal((500, 32))
    assert cone_profile(aligned) > 0.5
    dA, a = angular_distances(K)
    assert np.all(dA >= -1e-6) and np.all(dA <= 2 + 1e-6)


def test_bootstrap_recovers_planted_interval():
    from poscluster.gates.g1 import _clustered_bootstrap_ci
    rng = np.random.default_rng(5)
    docs = [f"d{i}" for i in range(30)]
    by_doc = {d: (0.5 + 0.05 * rng.standard_normal(8)).tolist() for d in docs}   # true mean ~0.5
    ci = _clustered_bootstrap_ci(by_doc, docs, 2000, 0)
    assert ci["ci_low"] < 0.5 < ci["ci_high"] and 0.45 < ci["point"] < 0.55
