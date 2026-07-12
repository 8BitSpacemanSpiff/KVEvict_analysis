"""Grouping × Allocation validation study (amendment G1A).

Validation-only, CPU-only, over the recovered G1 decode-oracle tensors. Holds the
oracle selector fixed inside each group and varies only the slot allocator
(A0..A4) across three grouping families (learned clusters, position bins, matched
random). Reuses the frozen grouping/utility code, the clustering seeds, seed-median
collapse, and the G1 clustered-document bootstrap. NEVER loads or scores eval.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import yaml
from joblib import Parallel, delayed
from safetensors.torch import load_file

from ..groupings.no_grouping import no_grouping
from ..groupings.position_bins import position_bins
from ..groupings.random_matched import random_matched
from ..groupings.learned_clusters import learned_clusters
from ..groupings.allocators import (
    alloc_occupancy, alloc_equal, alloc_oracle_mass, alloc_oracle_optimal,
    alloc_keydiff, utility_from_allocation,
)
from ..metrics.allocation_metrics import (
    density_dispersion, quota_mismatch_l1, recovery, spearman_clustered_bootstrap,
)
from ..utils.hashing import sha256_json
from ..gates.g1 import _clustered_bootstrap_ci, _unit_seed  # reuse frozen bootstrap + seed rule

ALLOCATORS = ["A0_occupancy", "A1_equal", "A2_oracle_mass", "A3_oracle_optimal", "A4_keydiff"]
A3_INVARIANT_TOL = 1e-6


def _eval_alloc(labels, imp, keys, budget, G):
    """All five allocators for one grouping; returns dict of alloc vectors."""
    occ = np.bincount(labels, minlength=G).astype(np.int64)
    return {
        "A0_occupancy": alloc_occupancy(occ, budget),
        "A1_equal": alloc_equal(occ, budget),
        "A2_oracle_mass": alloc_oracle_mass(labels, imp, budget),
        "A3_oracle_optimal": alloc_oracle_optimal(labels, imp, budget),
        "A4_keydiff": alloc_keydiff(labels, keys, budget),
    }


def _grouping_record(doc_id, layer, head, family, seed, C, frac, budget,
                     labels, imp, keys, U_none):
    G = int(labels.max()) + 1
    allocs = _eval_alloc(labels, imp, keys, budget, G)
    U = {a: utility_from_allocation(labels, imp, allocs[a])[0] for a in ALLOCATORS}
    # A3 invariant guard (H1): oracle-optimal grouped == no-grouping ceiling
    if abs(U["A3_oracle_optimal"] - U_none) > A3_INVARIANT_TOL * max(1.0, U_none):
        raise AssertionError(
            f"A3 invariant violated: {doc_id} L{layer}H{head} {family} C{C} b{frac}: "
            f"U_A3={U['A3_oracle_optimal']} != U_none={U_none}")
    disp = density_dispersion(labels, imp, G)
    qmm = {a: quota_mismatch_l1(allocs[a], allocs["A3_oracle_optimal"], budget) for a in ALLOCATORS}
    rec = {
        "doc": doc_id, "layer": layer, "head": head, "family": family, "seed": seed,
        "C": C, "budget_frac": frac, "budget": budget, "U_none": U_none,
        "density_cv": disp["cv"], "density_gini": disp["gini"],
        "density_max_median": disp["max_median_ratio"], "n_nonempty_groups": disp["n_nonempty_groups"],
    }
    for a in ALLOCATORS:
        rec[f"U_{a}"] = U[a]
        rec[f"f_{a}"] = U[a] / U_none
        rec[f"qmm_{a}"] = qmm[a]
    rec["regret_A0"] = U_none - U["A0_occupancy"]
    return rec


def _score_unit(doc_id, layer, head, keys, imp, C_list, seeds, budgets_frac, n_draws):
    seq = len(imp)
    recs = []
    for frac in budgets_frac:
        budget = int(round(frac * seq))
        if budget < 1:
            continue
        U_none = utility_from_allocation(no_grouping(seq)[0], imp, np.array([budget]))[0]
        assert U_none > 0, f"non-positive ceiling {doc_id} L{layer}H{head} b{frac}"
        for C in C_list:
            # position bins (seed-independent)
            pb_labels, pb_occ = position_bins(seq, C)
            recs.append(_grouping_record(doc_id, layer, head, "position", None, C, frac, budget,
                                         pb_labels, imp, keys, U_none))
            for s in seeds:
                cl_labels, cl_occ = learned_clusters(keys, C, s)
                recs.append(_grouping_record(doc_id, layer, head, "learned", s, C, frac, budget,
                                             cl_labels, imp, keys, U_none))
                # matched-random control: median over frozen random draws (matched to cluster occ)
                draw_recs = []
                for i in range(n_draws):
                    rseed = _unit_seed(doc_id, layer, head, C, s, budget, "alloc_rand", i)
                    rlabels, _ = random_matched(cl_occ, rseed)
                    draw_recs.append(_grouping_record(doc_id, layer, head, "random", s, C, frac,
                                                      budget, rlabels, imp, keys, U_none))
                recs.append(_median_records(draw_recs))
    return recs


_MEDIAN_KEYS = (["U_none", "density_cv", "density_gini", "regret_A0"] +
                [f"U_{a}" for a in ALLOCATORS] + [f"f_{a}" for a in ALLOCATORS] +
                [f"qmm_{a}" for a in ALLOCATORS])


def _median_records(recs):
    """Median numeric fields across a set of records sharing identity (random draws)."""
    base = dict(recs[0])
    for k in _MEDIAN_KEYS:
        base[k] = float(np.median([r[k] for r in recs]))
    dm = [r["density_max_median"] for r in recs if r["density_max_median"] is not None]
    base["density_max_median"] = float(np.median(dm)) if dm else None
    return base


def _collapse_seeds(recs):
    """Seed-median collapse within (doc, layer, head, family, C, budget_frac); keep
    the f_A0 seed range. Position family has seed=None (single record, passes through)."""
    groups = defaultdict(list)
    for r in recs:
        groups[(r["doc"], r["layer"], r["head"], r["family"], r["C"], r["budget_frac"])].append(r)
    out = []
    for key, rs in groups.items():
        base = dict(rs[0])
        for k in _MEDIAN_KEYS:
            base[k] = float(np.median([r[k] for r in rs]))
        dm = [r["density_max_median"] for r in rs if r["density_max_median"] is not None]
        base["density_max_median"] = float(np.median(dm)) if dm else None
        base["seed"] = "median"
        base["f_A0_seed_range"] = [float(min(r["f_A0_occupancy"] for r in rs)),
                                   float(max(r["f_A0_occupancy"] for r in rs))]
        out.append(base)
    return out


def score_documents(docs, layers, heads, C_list, seeds, budgets_frac, n_draws, n_jobs, importance_key):
    tasks = []
    for d in docs:
        t = load_file(os.path.join(d["dir"], "g1.safetensors"))
        for l in layers:
            for h in heads:
                keys = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
                imp = t[f"layer_{l:02d}/head_{h:02d}/{importance_key}"].numpy().astype(np.float64)
                if not np.all(np.isfinite(imp)) or np.any(imp < 0):
                    raise ValueError(f"bad oracle importance {d['document_id']} L{l}H{h}")
                tasks.append((d["document_id"], l, h, keys, imp))
    out = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_score_unit)(doc, l, h, keys, imp, C_list, seeds, budgets_frac, n_draws)
        for (doc, l, h, keys, imp) in tasks)
    return [r for chunk in out for r in chunk]


# ------------------------------- aggregation ------------------------------- #
def _paired_gaps(recs, family, allocator, baseline="A0_occupancy"):
    """Per (budget,C): clustered-document bootstrap of mean (f_allocator - f_baseline)."""
    docs = sorted({r["doc"] for r in recs if r["family"] == family})
    budgets = sorted({r["budget_frac"] for r in recs})
    Cs = sorted({r["C"] for r in recs})
    res = {}
    for frac in budgets:
        for C in Cs:
            by_doc = defaultdict(list)
            for r in recs:
                if r["family"] == family and r["budget_frac"] == frac and r["C"] == C:
                    by_doc[r["doc"]].append(r[f"f_{allocator}"] - r[f"f_{baseline}"])
            res[f"budget{frac}_C{C}"] = _clustered_bootstrap_ci(by_doc, docs, 10000, 0)
    return res


def _recovery_summary(recs, family, allocator):
    """Per (budget,C): mean and clustered-CI of Recovery(allocator) over units (NA-safe)."""
    docs = sorted({r["doc"] for r in recs if r["family"] == family})
    budgets = sorted({r["budget_frac"] for r in recs})
    Cs = sorted({r["C"] for r in recs})
    res = {}
    for frac in budgets:
        for C in Cs:
            by_doc = defaultdict(list)
            n_na = 0
            for r in recs:
                if r["family"] == family and r["budget_frac"] == frac and r["C"] == C:
                    rv = recovery(r[f"U_{allocator}"], r["U_A0_occupancy"], r["U_A3_oracle_optimal"])
                    if rv is None:
                        n_na += 1
                    else:
                        by_doc[r["doc"]].append(rv)
            docs_ok = [d for d in docs if by_doc[d]]
            if docs_ok:
                ci = _clustered_bootstrap_ci(by_doc, docs_ok, 10000, 0)
            else:
                ci = {"point": None, "ci_low": None, "ci_high": None, "bootstrap_sd": None}
            ci["n_na"] = n_na
            res[f"budget{frac}_C{C}"] = ci
    return res


def _density_summary(recs, family):
    docs = sorted({r["doc"] for r in recs if r["family"] == family})
    budgets = sorted({r["budget_frac"] for r in recs})
    Cs = sorted({r["C"] for r in recs})
    res = {}
    for frac in budgets:
        for C in Cs:
            sub = [r for r in recs if r["family"] == family and r["budget_frac"] == frac and r["C"] == C]
            def m(key):
                v = [r[key] for r in sub if r[key] is not None]
                return float(np.mean(v)) if v else None
            res[f"budget{frac}_C{C}"] = {"cv_mean": m("density_cv"), "gini_mean": m("density_gini"),
                                         "max_median_mean": m("density_max_median")}
    return res


def _mechanism_correlations(recs, family):
    """Spearman (clustered bootstrap) among density dispersion, A0 quota mismatch,
    and A0 regret, across units of a grouping family."""
    sub = [r for r in recs if r["family"] == family]
    docs = np.array([r["doc"] for r in sub])
    gini = np.array([r["density_gini"] for r in sub], dtype=float)
    cv = np.array([r["density_cv"] for r in sub], dtype=float)
    qmm0 = np.array([r["qmm_A0_occupancy"] for r in sub], dtype=float)
    regret = np.array([r["regret_A0"] for r in sub], dtype=float)
    return {
        "gini_vs_regret": spearman_clustered_bootstrap(gini, regret, docs),
        "cv_vs_regret": spearman_clustered_bootstrap(cv, regret, docs),
        "quota_mismatch_vs_regret": spearman_clustered_bootstrap(qmm0, regret, docs),
        "gini_vs_quota_mismatch": spearman_clustered_bootstrap(gini, qmm0, docs),
    }


def _two_of_three_positive(paired):
    """Per budget: does the A−A0 gap CI lie above 0 for >=2 of the 3 C values?"""
    by_budget = defaultdict(list)
    for k, v in paired.items():
        frac = k.split("_C")[0].replace("budget", "")
        by_budget[frac].append(v["ci_low"] > 0)
    return {frac: {"positive_2of3": sum(flags) >= 2, "n_positive": sum(flags)}
            for frac, flags in by_budget.items()}


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    from ..utils.provenance import require_clean_tree, git_stamp
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty)
    stamp = git_stamp(allow_dirty)

    assert cfg.get("mode", "validation") == "validation", "allocation study is validation-only"
    capture_run = cfg["capture_run"]
    summary = json.load(open(os.path.join(capture_run, "summary.json")))
    # HARD eval guard: refuse if the capture contains any non-validation split
    splits = {c["split"] for c in summary["captured"]}
    assert splits == {"validation"}, f"capture contains non-validation splits: {splits}"
    docs = [c for c in summary["captured"] if c["split"] == "validation"]
    assert docs, "no validation docs"

    importance_key = cfg.get("importance_key", "oracle_sum")
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    C_list = cfg["clustering"]["cluster_counts"]
    seeds = cfg["clustering"]["seeds"]
    budgets_frac = cfg["budgets_frac"]
    n_draws = cfg.get("random_draws", 20)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_dir, exist_ok=True)

    raw = score_documents(docs, layers, heads, C_list, seeds, budgets_frac, n_draws,
                          cfg.get("n_jobs", 20), importance_key)
    collapsed = _collapse_seeds(raw)

    families = ["learned", "position", "random"]
    summary_out = {
        "gate": "G1A-grouping-allocation", "protocol_version": "1.3", "split": "validation",
        "mode": "validation", "eval_scored": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_run": capture_run, "importance_key": importance_key,
        "n_docs": len({r["doc"] for r in collapsed}), "allocators": ALLOCATORS,
        "config_hash": sha256_json(cfg), "provenance": stamp,
        "families": {},
    }
    primary = ["A4_keydiff", "A2_oracle_mass", "A1_equal", "A3_oracle_optimal"]
    for fam in families:
        fam_block = {"paired_vs_A0": {}, "two_of_three_vs_A0": {}, "recovery": {},
                     "density": _density_summary(collapsed, fam)}
        for a in primary:
            paired = _paired_gaps(collapsed, fam, a)
            fam_block["paired_vs_A0"][a] = paired
            fam_block["two_of_three_vs_A0"][a] = _two_of_three_positive(paired)
            fam_block["recovery"][a] = _recovery_summary(collapsed, fam, a)
        summary_out["families"][fam] = fam_block

    correlations = {fam: _mechanism_correlations(collapsed, fam) for fam in ["learned", "position"]}

    # ---- write artifacts ----
    with open(os.path.join(out_dir, "allocation_raw.jsonl"), "w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, "allocation_seedcollapsed.jsonl"), "w") as f:
        for r in collapsed:
            f.write(json.dumps(r) + "\n")
    json.dump(summary_out, open(os.path.join(out_dir, "allocation_summary.json"), "w"), indent=2)
    json.dump(correlations, open(os.path.join(out_dir, "allocation_correlations.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "capture_run": capture_run, "importance_key": importance_key,
               "n_docs": summary_out["n_docs"], "allocators": ALLOCATORS,
               "config_hash": summary_out["config_hash"], **stamp},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)

    print(f"G1A allocation study -> {out_dir}")
    for fam in families:
        print(f"  [{fam}] A4-A0 two-of-three positive per budget: "
              f"{summary_out['families'][fam]['two_of_three_vs_A0']['A4_keydiff']}")
    return {"out_dir": out_dir, "summary": summary_out, "correlations": correlations}


def main():
    ap = argparse.ArgumentParser(description="G1A grouping × allocation validation study.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
