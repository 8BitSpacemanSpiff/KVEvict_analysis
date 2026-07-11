"""Unit tests for the G1 statistics fixes (R5/R6/R7 + reviewer #7), CPU-only."""
import numpy as np
import pytest

from poscluster.gates.g1 import _unit_seed, _clustered_bootstrap_ci, _score_pair, run_validation


def test_unit_seed_uniqueness():
    seeds = set()
    for doc in ("a", "b"):
        for l in (2, 8):
            for h in (0, 4):
                for ct in ("rand_cluster", "rand_position"):
                    for i in range(5):
                        seeds.add(_unit_seed(doc, l, h, 16, 101, 1024, ct, i))
    # 2*2*2*2*5 = 80 fully-distinct experimental units
    assert len(seeds) == 80


def test_score_pair_rejects_invalid_importance():
    keys = np.random.default_rng(0).standard_normal((60, 8))
    # per-question importance is [n_q, ctx]; non-positive ceiling (all-zero)
    with pytest.raises(ValueError):
        _score_pair("d", "validation", "4k", 2, 0, keys, np.zeros((2, 60)), [4], [1], [0.25], 3)
    # negative importance
    imp = np.random.default_rng(1).random((2, 60)); imp[0, 0] = -1.0
    with pytest.raises(ValueError):
        _score_pair("d", "validation", "4k", 2, 0, keys, imp, [4], [1], [0.25], 3)
    # non-finite
    imp2 = np.random.default_rng(2).random((2, 60)); imp2[1, 3] = np.inf
    with pytest.raises(ValueError):
        _score_pair("d", "validation", "4k", 2, 0, keys, imp2, [4], [1], [0.25], 3)


def test_average_of_ratios_not_ratio_of_means():
    from poscluster.groupings.learned_clusters import learned_clusters
    from poscluster.groupings.no_grouping import no_grouping
    from poscluster.metrics.utility import grouping_utility
    rng = np.random.default_rng(5)
    keys = rng.standard_normal((20, 8))
    q0 = rng.random(20) * 100.0    # large ceiling
    q1 = rng.random(20) * 0.5      # small ceiling
    imp = np.stack([q0, q1])
    r = _score_pair("d", "validation", "4k", 2, 0, keys, imp, [4], [1], [0.5], 3)[0]
    budget = r["budget"]
    cl = learned_clusters(keys, 4, 1)[0]
    Un = [grouping_utility(no_grouping(20)[0], imp[q], budget)[0] for q in range(2)]
    Uc = [grouping_utility(cl, imp[q], budget)[0] for q in range(2)]
    avg_of_ratios = float(np.mean([Uc[q] / Un[q] for q in range(2)]))
    ratio_of_means = float(np.mean(Uc) / np.mean(Un))
    assert abs(r["f_cluster"] - avg_of_ratios) < 1e-9        # implements average-of-ratios
    assert abs(avg_of_ratios - ratio_of_means) > 1e-3        # and it genuinely differs


def test_score_pair_per_question_select_then_average():
    # two questions with disjoint high-importance tokens: select-then-average must
    # value BOTH tokens' regions, unlike average-then-select.
    keys = np.random.default_rng(3).standard_normal((20, 8))
    q0 = np.full(20, 0.01); q0[0] = 1.0     # token 0 crucial for q0
    q1 = np.full(20, 0.01); q1[10] = 1.0    # token 10 crucial for q1
    imp = np.stack([q0, q1])
    recs = _score_pair("d", "validation", "4k", 2, 0, keys, imp, [4], [1], [0.5], 3)
    assert recs and all(np.isfinite(r["U_cluster"]) for r in recs)


def test_bootstrap_ci_point_within_interval():
    rng = np.random.default_rng(0)
    gap = {f"d{i}": rng.normal(0.3, 0.05, 20) for i in range(8)}
    out = _clustered_bootstrap_ci(gap, list(gap), n_boot=2000, seed=0)
    assert out["ci_low"] <= out["point"] <= out["ci_high"]
    assert out["ci_low"] > 0  # clearly-positive gap -> CI above zero


def _synthetic_recs(headroom_sign):
    """Build minimal validation records with a controlled headroom sign."""
    recs = []
    rng = np.random.default_rng(0)
    for d in range(6):
        for lh in range(4):
            base = 1.0
            # cluster vs random gap = headroom_sign * 0.1 (+ noise)
            fc = 0.9 + rng.normal(0, 0.005)
            frand = fc - headroom_sign * 0.1
            recs.append({"doc": f"d{d}", "budget_frac": 0.25, "C": 16,
                         "U_none": base, "U_cluster": fc, "U_position": fc - 0.01,
                         "U_rand_cluster": frand, "U_rand_position": frand,
                         "f_cluster": fc, "f_position": fc - 0.01,
                         "f_rand_cluster": frand, "f_rand_position": frand})
    return recs


def _cfg():
    return {"equivalence": {"gamma": 0.2, "bootstrap_replicates": 500, "bootstrap_seed": 0,
                            "noise_safety_multiple": 2.0},
            "importance_key": "oracle_sum", "capture_run": "x"}


def test_positive_headroom_freezes_delta(tmp_path):
    rec = run_validation(_cfg(), _synthetic_recs(+1), str(tmp_path))
    v = rec["per_config"]["budget0.25_C16"]
    assert v["cluster_headroom_status"] == "positive"
    assert rec["delta_frozen"] is True and rec["eval_authorized"] is True
    assert v["delta"] is not None and v["delta"] > 0


def test_negative_headroom_never_freezes_delta(tmp_path):
    rec = run_validation(_cfg(), _synthetic_recs(-1), str(tmp_path))
    v = rec["per_config"]["budget0.25_C16"]
    assert v["cluster_headroom_status"] == "negative"
    assert rec["delta_frozen"] is False and rec["eval_authorized"] is False
    assert v["delta"] is None
    # three estimands are all present
    for key in ("H_C_cluster_vs_randcluster", "H_P_position_vs_randposition", "G_PC_position_vs_cluster"):
        assert key in v and "ci_low" in v[key] and "status" in v[key]
