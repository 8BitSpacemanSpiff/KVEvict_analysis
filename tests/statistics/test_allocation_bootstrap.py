"""Statistics tests for the allocation study: Spearman clustered bootstrap and the
seed-median collapse (amendment G1A §19, §20)."""
import numpy as np

from poscluster.metrics.allocation_metrics import spearman_clustered_bootstrap
from poscluster.experiments.g1_allocation_study import _collapse_seeds, _median_records


def _units(rng, docs, per_doc, fn):
    xs, ys, ds = [], [], []
    for d in docs:
        for _ in range(per_doc):
            x = rng.random()
            xs.append(x); ys.append(fn(x, rng)); ds.append(d)
    return np.array(xs), np.array(ys), np.array(ds)


def test_spearman_bootstrap_detects_strong_positive():
    rng = np.random.default_rng(0)
    docs = [f"d{i}" for i in range(20)]
    x, y, d = _units(rng, docs, 6, lambda x, r: x + 0.01 * r.standard_normal())
    res = spearman_clustered_bootstrap(x, y, d, n_boot=2000, seed=0)
    assert res["spearman"] > 0.9
    assert res["ci_low"] > 0.0            # CI excludes zero for a strong association
    assert res["ci_low"] <= res["spearman"] <= res["ci_high"] + 1e-9
    assert res["n_docs"] == 20


def test_spearman_bootstrap_near_zero_for_independent():
    rng = np.random.default_rng(1)
    docs = [f"d{i}" for i in range(25)]
    x, y, d = _units(rng, docs, 5, lambda x, r: r.random())
    res = spearman_clustered_bootstrap(x, y, d, n_boot=2000, seed=0)
    assert res["ci_low"] < 0.0 < res["ci_high"]   # CI straddles zero


def test_spearman_bootstrap_reproducible():
    rng = np.random.default_rng(2)
    docs = [f"d{i}" for i in range(15)]
    x, y, d = _units(rng, docs, 4, lambda x, r: x)
    a = spearman_clustered_bootstrap(x, y, d, n_boot=1000, seed=7)
    b = spearman_clustered_bootstrap(x, y, d, n_boot=1000, seed=7)
    assert a == b


def test_median_records_medians_numeric_fields():
    recs = []
    for u in [2.0, 4.0, 6.0]:
        r = {"doc": "d", "layer": 2, "head": 0, "family": "random", "seed": 101,
             "C": 8, "budget_frac": 0.25, "budget": 10, "U_none": 100.0,
             "density_cv": u, "density_gini": u / 10, "density_max_median": u,
             "regret_A0": u, "n_nonempty_groups": 8}
        for a in ["A0_occupancy", "A1_equal", "A2_oracle_mass", "A3_oracle_optimal", "A4_keydiff"]:
            r[f"U_{a}"] = u; r[f"f_{a}"] = u / 100.0; r[f"qmm_{a}"] = u
        recs.append(r)
    m = _median_records(recs)
    assert m["U_none"] == 100.0              # constant across records
    assert m["density_cv"] == 4.0            # median of 2,4,6
    assert m["f_A4_keydiff"] == 0.04         # median of 0.02,0.04,0.06


def test_collapse_seeds_medians_over_seeds_and_keeps_range():
    recs = []
    for s, val in [(101, 1.0), (202, 2.0), (303, 3.0)]:
        r = {"doc": "d1", "layer": 2, "head": 0, "family": "learned", "seed": s,
             "C": 8, "budget_frac": 0.25, "budget": 10, "U_none": 100.0,
             "density_cv": val, "density_gini": val / 10, "density_max_median": val,
             "regret_A0": val, "n_nonempty_groups": 8}
        for a in ["A0_occupancy", "A1_equal", "A2_oracle_mass", "A3_oracle_optimal", "A4_keydiff"]:
            r[f"U_{a}"] = val * 10; r[f"f_{a}"] = val / 10.0; r[f"qmm_{a}"] = val
        recs.append(r)
    out = _collapse_seeds(recs)
    assert len(out) == 1
    o = out[0]
    assert o["seed"] == "median"
    assert o["f_A0_occupancy"] == 0.2        # median of 0.1,0.2,0.3
    assert o["U_none"] == 100.0
    assert o["f_A0_seed_range"] == [0.1, 0.3]


def test_collapse_seeds_position_family_passthrough():
    r = {"doc": "d1", "layer": 2, "head": 0, "family": "position", "seed": None,
         "C": 8, "budget_frac": 0.25, "budget": 10, "U_none": 100.0,
         "density_cv": 1.0, "density_gini": 0.1, "density_max_median": 1.0,
         "regret_A0": 1.0, "n_nonempty_groups": 8}
    for a in ["A0_occupancy", "A1_equal", "A2_oracle_mass", "A3_oracle_optimal", "A4_keydiff"]:
        r[f"U_{a}"] = 10.0; r[f"f_{a}"] = 0.1; r[f"qmm_{a}"] = 1.0
    out = _collapse_seeds([r])
    assert len(out) == 1 and out[0]["f_A0_seed_range"] == [0.1, 0.1]
