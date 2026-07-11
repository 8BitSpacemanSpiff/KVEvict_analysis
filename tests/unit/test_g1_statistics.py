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
    # single context-span importance [n_ctx]; non-positive ceiling (all-zero)
    with pytest.raises(ValueError):
        _score_pair("d", "validation", "4k", 2, 0, keys, np.zeros(60), [4], [1], [0.25], 3)
    imp = np.random.default_rng(1).random(60); imp[0] = -1.0
    with pytest.raises(ValueError):
        _score_pair("d", "validation", "4k", 2, 0, keys, imp, [4], [1], [0.25], 3)
    imp2 = np.random.default_rng(2).random(60); imp2[3] = np.inf
    with pytest.raises(ValueError):
        _score_pair("d", "validation", "4k", 2, 0, keys, imp2, [4], [1], [0.25], 3)


def test_score_pair_fractions_within_ceiling():
    # one LongBench example = one vector; f_g = U_g/U_none in (0,1]; grouped <= ceiling.
    rng = np.random.default_rng(5)
    keys = rng.standard_normal((80, 8))
    imp = rng.random(80)
    recs = _score_pair("d", "validation", "4k", 2, 0, keys, imp, [8, 16], [101, 202], [0.25, 0.125], 5)
    assert recs
    for r in recs:
        for k in ("f_cluster", "f_position", "f_rand_cluster", "f_rand_position"):
            assert 0.0 <= r[k] <= 1.0 + 1e-9
        assert r["U_cluster"] <= r["U_none"] + 1e-6


def test_bootstrap_ci_point_within_interval():
    rng = np.random.default_rng(0)
    gap = {f"d{i}": rng.normal(0.3, 0.05, 20) for i in range(8)}
    out = _clustered_bootstrap_ci(gap, list(gap), n_boot=2000, seed=0)
    assert out["ci_low"] <= out["point"] <= out["ci_high"]
    assert out["ci_low"] > 0  # clearly-positive gap -> CI above zero


def _synthetic_recs(headroom_sign):
    """Build minimal SEED-COLLAPSED validation records with a controlled headroom
    sign across all three C values (so the 2-of-3-C rule can be exercised)."""
    recs = []
    rng = np.random.default_rng(0)
    for d in range(6):
        for lh in range(4):
            for C in (8, 16, 32):
                fc = 0.9 + rng.normal(0, 0.005)
                frand = fc - headroom_sign * 0.1
                recs.append({"doc": f"d{d}", "budget_frac": 0.25, "C": C,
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
