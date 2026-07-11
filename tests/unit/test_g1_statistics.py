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
    # non-positive ceiling (all-zero importance)
    with pytest.raises(ValueError):
        _score_pair("d", "validation", "4k", 2, 0, keys, np.zeros(60), [4], [1], [0.25], 3)
    # negative importance
    imp = np.random.default_rng(1).random(60); imp[0] = -1.0
    with pytest.raises(ValueError):
        _score_pair("d", "validation", "4k", 2, 0, keys, imp, [4], [1], [0.25], 3)
    # non-finite
    imp2 = np.random.default_rng(2).random(60); imp2[3] = np.inf
    with pytest.raises(ValueError):
        _score_pair("d", "validation", "4k", 2, 0, keys, imp2, [4], [1], [0.25], 3)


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
