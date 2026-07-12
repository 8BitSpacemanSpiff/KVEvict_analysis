"""Phase D.1 — KeyDiff angular vs radial reconciliation (handoff D.1). Validation-only,
CPU-only, from existing post-RoPE tensors. Separates KeyDiff's cosine score from the
Euclidean/norm radial metrics and reports whether the EXACT KeyDiff score agrees or
disagrees with the decode-oracle importance. No eval.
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

from ..analysis.keydiff_reconcile import (
    pairwise_objective_score, normalized_anchor_exact_objective,
    raw_anchor_paper_evaluated_variant, isolated_block_anchor_keydiff,
    euclidean_residual, key_norm, rank_equivalence, partial_spearman, predictor_diagnostics,
)
from ..analysis.importance_geometry import spearman_importance
from ..utils.hashing import sha256_json
from ..gates.g1 import _clustered_bootstrap_ci

ANGULAR = ["pairwise_objective_score", "normalized_anchor_exact_objective",
           "raw_anchor_paper_evaluated_variant", "isolated_block_anchor_keydiff"]
RADIAL = ["euclidean_residual", "key_norm"]
METRICS = ANGULAR + RADIAL
# only the combined decode oracle (A×‖v W_O‖; sum + max) is captured. Pure max/sum
# future attention and projected-value-norm (handoff D.1 §6 a-c) are NOT stored here.
IMPORTANCES = ["oracle_sum", "oracle_max"]
PRED_NAMES = ["angular", "euclidean", "key_norm"]


def _unit(doc_id, layer, head, K, imps):
    m = {
        "pairwise_objective_score": pairwise_objective_score(K),
        "normalized_anchor_exact_objective": normalized_anchor_exact_objective(K),
        "raw_anchor_paper_evaluated_variant": raw_anchor_paper_evaluated_variant(K),
        "isolated_block_anchor_keydiff": isolated_block_anchor_keydiff(K, 128),
        "euclidean_residual": euclidean_residual(K),
        "key_norm": key_norm(K),
    }
    rec = {"doc": doc_id, "layer": layer, "head": head, "n": int(K.shape[0])}
    rec["req_pairwise_vs_norm"] = rank_equivalence(
        m["pairwise_objective_score"], m["normalized_anchor_exact_objective"])
    rec["req_pairwise_vs_raw"] = rank_equivalence(
        m["pairwise_objective_score"], m["raw_anchor_paper_evaluated_variant"])
    rec["req_norm_vs_raw"] = rank_equivalence(
        m["normalized_anchor_exact_objective"], m["raw_anchor_paper_evaluated_variant"])
    for imp_name, imp in imps.items():
        for mk, mv in m.items():
            rec[f"sp__{mk}__{imp_name}"] = spearman_importance(mv, imp)

    prim = imps["oracle_sum"]
    ang = m["normalized_anchor_exact_objective"]
    euc = m["euclidean_residual"]
    nrm = m["key_norm"]
    rec["pc_angular_given_radial"] = partial_spearman(prim, ang, [euc, nrm])
    rec["pc_euclid_given_rest"] = partial_spearman(prim, euc, [ang, nrm])
    rec["pc_keynorm_given_rest"] = partial_spearman(prim, nrm, [ang, euc])
    # signed difference of ABSOLUTE partials: >0 ⇒ norm has the larger |partial|
    if not (np.isnan(rec["pc_keynorm_given_rest"]) or np.isnan(rec["pc_angular_given_radial"])):
        rec["abs_partial_norm_minus_angular"] = (
            abs(rec["pc_keynorm_given_rest"]) - abs(rec["pc_angular_given_radial"]))
    else:
        rec["abs_partial_norm_minus_angular"] = float("nan")
    # collinearity diagnostics among the three predictors (rank-based)
    diag = predictor_diagnostics([ang, euc, nrm], PRED_NAMES)
    for nm in PRED_NAMES:
        rec[f"vif_{nm}"] = diag["vif"][nm]
    rec["condition_number"] = diag["condition_number"]
    rec["corr_angular_euclidean"] = diag["corr_matrix"]["angular"]["euclidean"]
    rec["corr_angular_key_norm"] = diag["corr_matrix"]["angular"]["key_norm"]
    rec["corr_euclidean_key_norm"] = diag["corr_matrix"]["euclidean"]["key_norm"]
    return rec


def _agg(recs, docs, key):
    by_doc = defaultdict(list)
    for r in recs:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            by_doc[r["doc"]].append(v)
    d = [x for x in docs if by_doc[x]]
    return _clustered_bootstrap_ci(by_doc, d, 10000, 0) if d else {"point": None}


def _mean(recs, key):
    return float(np.mean([r[key] for r in recs]))


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    from ..utils.provenance import require_clean_tree, git_stamp
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty)
    stamp = git_stamp(allow_dirty)
    assert cfg.get("mode", "validation") == "validation", "D.1 is validation-only"

    capture_run = cfg["capture_run"]
    summary = json.load(open(os.path.join(capture_run, "summary.json")))
    assert {c["split"] for c in summary["captured"]} == {"validation"}
    docs_meta = [c for c in summary["captured"] if c["split"] == "validation"]
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_dir, exist_ok=True)

    tasks = []
    for c in docs_meta:
        t = load_file(os.path.join(c["dir"], "g1.safetensors"))
        for l in layers:
            for h in heads:
                K = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
                imps = {k: t[f"layer_{l:02d}/head_{h:02d}/{k}"].numpy().astype(np.float64)
                        for k in IMPORTANCES}
                tasks.append((c["document_id"], l, h, K, imps))
    recs = Parallel(n_jobs=cfg.get("n_jobs", 20), backend="loky")(
        delayed(_unit)(doc, l, h, K, imps) for (doc, l, h, K, imps) in tasks)
    docs = sorted({r["doc"] for r in recs})

    req = {k: {"min": float(np.min([r[k] for r in recs])), "mean": float(np.mean([r[k] for r in recs]))}
           for k in ["req_pairwise_vs_norm", "req_pairwise_vs_raw", "req_norm_vs_raw"]}
    corr = {imp: {mk: _agg(recs, docs, f"sp__{mk}__{imp}") for mk in METRICS} for imp in IMPORTANCES}
    partials = {k: _agg(recs, docs, k)
                for k in ["pc_angular_given_radial", "pc_euclid_given_rest", "pc_keynorm_given_rest"]}
    abs_partial_diff = _agg(recs, docs, "abs_partial_norm_minus_angular")
    collinearity = {
        "note": ("rank-based diagnostics for the three partial-correlation predictors "
                 "(angular=normalized_anchor_exact_objective, euclidean, key_norm), mean over units"),
        "vif_mean": {nm: _mean(recs, f"vif_{nm}") for nm in PRED_NAMES},
        "condition_number_mean": _mean(recs, "condition_number"),
        "condition_number_max": float(np.max([r["condition_number"] for r in recs])),
        "predictor_corr_mean": {
            "angular_euclidean": _mean(recs, "corr_angular_euclidean"),
            "angular_key_norm": _mean(recs, "corr_angular_key_norm"),
            "euclidean_key_norm": _mean(recs, "corr_euclidean_key_norm"),
        },
    }

    out = {
        "phase": "D.1-keydiff-reconciliation", "protocol_version": "1.3", "split": "validation",
        "mode": "validation", "eval_scored": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_run": capture_run, "n_docs": len(docs),
        "note_importance": ("KeyDiff score POSITIVE corr ⇒ keeps important (agrees). Only the "
                            "combined decode oracle (A×‖vW_O‖, sum+max) is captured; pure max/sum "
                            "future attention and projected-value-norm (handoff D.1 §6 a-c) require "
                            "a separate small component capture and are NOT included here."),
        "rank_equivalence": req, "corr_metric_vs_importance": corr,
        "partial_correlations_vs_oracle_sum": partials,
        "abs_partial_norm_minus_angular": abs_partial_diff,
        "collinearity": collinearity,
        "config_hash": sha256_json(cfg), "provenance": stamp,
    }
    with open(os.path.join(out_dir, "keydiff_reconcile_raw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(out, open(os.path.join(out_dir, "keydiff_reconcile_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "capture_run": capture_run, **stamp, "config_hash": out["config_hash"]},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    print(f"Phase D.1 -> {out_dir}")
    print(f"  rank-equiv pairwise vs normalized-anchor: min={req['req_pairwise_vs_norm']['min']:.4f}")
    for m in METRICS:
        v = corr["oracle_sum"][m]
        print(f"  corr({m}, oracle_sum) = {v['point']:+.3f} [{v['ci_low']:+.3f},{v['ci_high']:+.3f}]")
    print(f"  |partial_norm|-|partial_angular| = {abs_partial_diff['point']:+.3f} "
          f"[{abs_partial_diff['ci_low']:+.3f},{abs_partial_diff['ci_high']:+.3f}]")
    print(f"  VIF={collinearity['vif_mean']}  cond#(mean)={collinearity['condition_number_mean']:.2f}")
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="Phase D.1 KeyDiff reconciliation (validation-only).")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
