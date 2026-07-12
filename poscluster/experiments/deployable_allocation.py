"""Phase B-prime Stage 1 — fully deployable offline allocation test (docs/PHASE_B_PRIME_SPEC.md).

Validation-only, CPU-only, over the recovered G1 decode-oracle tensors. Extends G1A by
replacing the within-group ORACLE selector (allocators.utility_from_allocation) with an
actual within-group KeyDiff selector, and adds a global-KeyDiff (no-grouping) reference.
Varies only the allocator (A0/A4 primary; A2/A3 diagnostic) across two grouping families
(learned, position) at C in {16, 32}. NEVER loads or scores eval.

Arms (all normalized by the oracle no-grouping ceiling U_none = top-B by oracle importance):
  D0 = occupancy allocation      + within-group KeyDiff   (deployable baseline)
  D1 = KeyDiff-profiled (A4)      + within-group KeyDiff   (method under test)
  D2 = oracle-mass (A2)           + within-group KeyDiff   (diagnostic)
  D3 = oracle-optimal (A3)        + within-group KeyDiff   (deployable-selector ceiling)
  global = no grouping, global top-B by KeyDiff           (simpler deployable reference)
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
from ..groupings.learned_clusters import learned_clusters
from ..groupings.allocators import (
    alloc_occupancy, alloc_oracle_mass, alloc_oracle_optimal, alloc_keydiff,
    keydiff_scores, utility_from_allocation,
)
from ..utils.hashing import sha256_json
from ..gates.g1 import _clustered_bootstrap_ci

ARMS = ["D0_occ", "D1_keydiff", "D2_oracle_mass", "D3_oracle_optimal"]
_ALLOC_FN = {  # allocation vector per arm; token selection is within-group KeyDiff for all
    "D0_occ": lambda occ, labels, imp, keys, budget: alloc_occupancy(occ, budget),
    "D1_keydiff": lambda occ, labels, imp, keys, budget: alloc_keydiff(labels, keys, budget),
    "D2_oracle_mass": lambda occ, labels, imp, keys, budget: alloc_oracle_mass(labels, imp, budget),
    "D3_oracle_optimal": lambda occ, labels, imp, keys, budget: alloc_oracle_optimal(labels, imp, budget),
}


def deployable_utility(labels, importance, alloc, selector):
    """U = Σ importance over the top-`alloc[g]` tokens BY SELECTOR SCORE within each group.

    Selector = within-group KeyDiff (higher = kept). Tie-break: stable descending argsort,
    matching allocators.utility_from_allocation (which selects by importance instead)."""
    labels = np.asarray(labels)
    importance = np.asarray(importance, dtype=np.float64)
    selector = np.asarray(selector, dtype=np.float64)
    alloc = np.asarray(alloc, dtype=np.int64)
    retained = []
    for g in range(len(alloc)):
        k = int(alloc[g])
        if k <= 0:
            continue
        idx = np.nonzero(labels == g)[0]
        if k >= len(idx):
            retained.append(idx)
        else:
            retained.append(idx[np.argsort(selector[idx], kind="stable")[::-1][:k]])
    retained = np.concatenate(retained) if retained else np.array([], dtype=np.int64)
    return float(importance[retained].sum())


def global_keydiff_utility(importance, kd, budget):
    """Global top-`budget` by KeyDiff (no grouping); returns retained oracle importance."""
    importance = np.asarray(importance, dtype=np.float64)
    n = len(importance)
    if budget >= n:
        return float(importance.sum())
    top = np.argsort(np.asarray(kd, dtype=np.float64), kind="stable")[::-1][:budget]
    return float(importance[top].sum())


def _grouping_record(doc_id, layer, head, family, seed, C, frac, budget,
                     labels, imp, keys, kd, U_none, U_global):
    G = int(labels.max()) + 1
    occ = np.bincount(labels, minlength=G).astype(np.int64)
    rec = {"doc": doc_id, "layer": layer, "head": head, "family": family, "seed": seed,
           "C": C, "budget_frac": frac, "budget": budget, "U_none": U_none,
           "U_global": U_global, "f_global": U_global / U_none}
    for arm in ARMS:
        alloc = _ALLOC_FN[arm](occ, labels, imp, keys, budget)
        U = deployable_utility(labels, imp, alloc, kd)
        rec[f"U_{arm}"] = U
        rec[f"f_{arm}"] = U / U_none
    return rec


def _median_records(recs):
    base = dict(recs[0])
    keys = (["U_none", "U_global", "f_global"] +
            [f"U_{a}" for a in ARMS] + [f"f_{a}" for a in ARMS])
    for k in keys:
        base[k] = float(np.median([r[k] for r in recs]))
    base["seed"] = "median"
    return base


def _score_unit(doc_id, layer, head, keys, imp, C_list, seeds, budgets_frac):
    seq = len(imp)
    kd = keydiff_scores(keys)                     # deployable within-group / global selector
    recs = []
    for frac in budgets_frac:
        budget = int(round(frac * seq))
        if budget < 1:
            continue
        U_none = utility_from_allocation(no_grouping(seq)[0], imp, np.array([budget]))[0]
        assert U_none > 0, f"non-positive ceiling {doc_id} L{layer}H{head} b{frac}"
        U_global = global_keydiff_utility(imp, kd, budget)
        for C in C_list:
            pb_labels, _ = position_bins(seq, C)
            recs.append(_grouping_record(doc_id, layer, head, "position", None, C, frac, budget,
                                         pb_labels, imp, keys, kd, U_none, U_global))
            seed_recs = []
            for s in seeds:
                cl_labels, _ = learned_clusters(keys, C, s)
                seed_recs.append(_grouping_record(doc_id, layer, head, "learned", s, C, frac, budget,
                                                  cl_labels, imp, keys, kd, U_none, U_global))
            recs.append(_median_records(seed_recs))   # seed-median collapse for learned
    return recs


def score_documents(docs, layers, heads, C_list, seeds, budgets_frac, n_jobs, importance_key):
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
        delayed(_score_unit)(doc, l, h, keys, imp, C_list, seeds, budgets_frac)
        for (doc, l, h, keys, imp) in tasks)
    return [r for chunk in out for r in chunk]


# ------------------------------- aggregation ------------------------------- #
def _paired(recs, family, col_a, col_b, C=None):
    """Clustered-document bootstrap of mean(col_a - col_b) over units of a family (opt. one C)."""
    by_doc = defaultdict(list)
    docs = sorted({r["doc"] for r in recs if r["family"] == family})
    for r in recs:
        if r["family"] == family and (C is None or r["C"] == C):
            by_doc[r["doc"]].append(r[col_a] - r[col_b])
    return _clustered_bootstrap_ci(by_doc, docs, 10000, 0)


def _pooled(recs, col_a, col_b):
    """Clustered bootstrap pooling BOTH families and BOTH C within one budget slice `recs`."""
    by_doc = defaultdict(list)
    docs = sorted({r["doc"] for r in recs})
    for r in recs:
        by_doc[r["doc"]].append(r[col_a] - r[col_b])
    return _clustered_bootstrap_ci(by_doc, docs, 10000, 0)


def _mean_f(recs, family, col, C=None):
    v = [r[col] for r in recs if r["family"] == family and (C is None or r["C"] == C)]
    return float(np.mean(v)) if v else None


def _gate(summary):
    """Apply the frozen Stage-1 gate to the pooled + per-cell primary/secondary contrasts."""
    budgets = list(summary["pooled_primary_D1_minus_D0"].keys())
    pooled_pos = {b: summary["pooled_primary_D1_minus_D0"][b]["ci_low"] > 0 for b in budgets}
    beats_D0_pooled = all(pooled_pos.values())
    # per-cell: >=3 of 4 (budget x C) cells CI_low>0 for EACH family
    fam_ok = {}
    for fam in ["learned", "position"]:
        cells = [summary["per_cell_primary_D1_minus_D0"][fam][k]["ci_low"] > 0
                 for k in summary["per_cell_primary_D1_minus_D0"][fam]]
        fam_ok[fam] = sum(cells) >= 3
    beats_D0 = beats_D0_pooled and all(fam_ok.values())
    # secondary vs global (pooled): approaches/beats global => CI_high >= 0
    approaches_global = all(summary["pooled_secondary_D1_minus_global"][b]["ci_high"] >= 0 for b in budgets)
    behind_global = all(summary["pooled_secondary_D1_minus_global"][b]["ci_high"] < 0 for b in budgets)
    if not beats_D0:
        verdict = "G-STOP"
    elif behind_global:
        verdict = "G-REAL-BUT-NOT-COMPETITIVE"
    elif approaches_global:
        verdict = "G-GO"
    else:
        verdict = "G-REAL-BUT-NOT-COMPETITIVE"  # mixed: beats D0, neither clearly behind nor approaching
    return {"verdict": verdict, "beats_D0_pooled": beats_D0_pooled, "per_family_cells_ok": fam_ok,
            "beats_D0": beats_D0, "approaches_global": approaches_global, "behind_global": behind_global,
            "pooled_primary_ci_low": {b: summary["pooled_primary_D1_minus_D0"][b]["ci_low"] for b in budgets}}


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    from ..utils.provenance import require_clean_tree, git_stamp
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty); stamp = git_stamp(allow_dirty)
    assert cfg.get("mode", "validation") == "validation"
    capture_run = cfg["capture_run"]
    summ = json.load(open(os.path.join(capture_run, "summary.json")))
    splits = {c["split"] for c in summ["captured"]}
    assert splits == {"validation"}, f"non-validation splits: {splits}"
    docs = [c for c in summ["captured"] if c["split"] == "validation"]
    assert docs, "no validation docs"

    importance_key = cfg.get("importance_key", "oracle_sum")
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    C_list = cfg["cluster_counts"]; seeds = cfg["seeds"]; budgets_frac = cfg["budgets_frac"]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id); os.makedirs(out_dir, exist_ok=True)

    recs = score_documents(docs, layers, heads, C_list, seeds, budgets_frac,
                           cfg.get("n_jobs", 20), importance_key)

    families = ["learned", "position"]
    per_cell_primary = {f: {} for f in families}
    per_cell_secondary = {f: {} for f in families}
    mean_f = {f: {} for f in families}
    pooled_primary, pooled_secondary = {}, {}
    for frac in budgets_frac:
        bslice = [r for r in recs if r["budget_frac"] == frac]
        bkey = f"budget{frac}"
        pooled_primary[bkey] = _pooled(bslice, "f_D1_keydiff", "f_D0_occ")
        pooled_secondary[bkey] = _pooled(bslice, "f_D1_keydiff", "f_global")
        for fam in families:
            for C in C_list:
                ck = f"budget{frac}_C{C}"
                per_cell_primary[fam][ck] = _paired(bslice, fam, "f_D1_keydiff", "f_D0_occ", C)
                per_cell_secondary[fam][ck] = _paired(bslice, fam, "f_D1_keydiff", "f_global", C)
                mean_f[fam][ck] = {arm: _mean_f(bslice, fam, f"f_{arm}", C) for arm in
                                   ARMS + ["global"]}

    summary = {
        "phase": "B-prime-stage1-deployable-allocation", "split": "validation", "eval_scored": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_run": capture_run, "importance_key": importance_key,
        "within_group_selector": "keydiff", "n_docs": len({r["doc"] for r in recs}),
        "layers": layers, "heads": heads, "cluster_counts": C_list, "seeds": seeds,
        "budgets_frac": budgets_frac, "arms": ARMS + ["global"], "config_hash": sha256_json(cfg),
        "provenance": stamp,
        "pooled_primary_D1_minus_D0": pooled_primary,
        "pooled_secondary_D1_minus_global": pooled_secondary,
        "per_cell_primary_D1_minus_D0": per_cell_primary,
        "per_cell_secondary_D1_minus_global": per_cell_secondary,
        "mean_f": mean_f,
    }
    summary["gate"] = _gate(summary)

    with open(os.path.join(out_dir, "deployable_raw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(summary, open(os.path.join(out_dir, "deployable_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "capture_run": capture_run, "config_hash": summary["config_hash"], **stamp},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)

    print(f"B-prime Stage 1 -> {out_dir}")
    for bkey in pooled_primary:
        pp, ps = pooled_primary[bkey], pooled_secondary[bkey]
        print(f"  [{bkey}] D1-D0 pooled = {pp['point']:+.4f} [{pp['ci_low']:+.4f},{pp['ci_high']:+.4f}]  "
              f"D1-global = {ps['point']:+.4f} [{ps['ci_low']:+.4f},{ps['ci_high']:+.4f}]")
    print(f"  GATE VERDICT: {summary['gate']['verdict']}")
    return {"out_dir": out_dir, "summary": summary}


def main():
    ap = argparse.ArgumentParser(description="Phase B-prime Stage 1 deployable allocation test.")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
