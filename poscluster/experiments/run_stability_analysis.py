"""Phase E — cross-layer stability analysis: do low-importance tokens change less?
Validation-only, CPU-only. Joins the residual-stability capture to the G1 decode oracle.
No eval, no generation.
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

from ..analysis.importance_geometry import spearman_importance, position_matched_diff, sink_recent_flags
from ..analysis.keydiff_reconcile import partial_spearman, predictor_diagnostics
from ..utils.hashing import sha256_json, sha256_tensor
from ..gates.g1 import _clustered_bootstrap_ci

CONDS = ["all", "ex_sink", "ex_recent", "ex_both"]


def _spear_conditions(imp, metric, n, n_sink=4, n_recent=128):
    sink, recent = sink_recent_flags(n, n_sink, n_recent)
    masks = {"all": np.ones(n, bool), "ex_sink": ~sink, "ex_recent": ~recent, "ex_both": ~(sink | recent)}
    return {c: spearman_importance(metric[m], imp[m]) for c, m in masks.items()}


def _unit(doc_id, stab, oracle, layers, heads, n_pos_bins):
    """stab: dict of stability scalars; oracle: dict layer->{'imp':[n],'keynorm':[n]}."""
    n = stab["relative_update"].shape[1]
    positions = np.arange(n)
    recs = []
    # per-layer local metrics (E1/E2) for the oracle layers
    for l in layers:
        imp = oracle[l]["imp"]
        rel = stab["relative_update"][l].numpy()
        dirc = stab["direction_change"][l].numpy()
        innorm = stab["input_norm"][l].numpy()
        keynorm = oracle[l]["keynorm"]
        rec = {"doc": doc_id, "layer": int(l), "kind": "layer"}
        for cond, v in _spear_conditions(imp, rel, n).items():
            rec[f"E1_rel__{cond}"] = v
        for cond, v in _spear_conditions(imp, dirc, n).items():
            rec[f"E2_dir__{cond}"] = v
        # position-matched (within relative-position bin) low-high relative_update contrast
        rec["E1_posmatched"] = position_matched_diff(rel, imp, n_pos_bins)   # low - high
        # partial: importance vs relative_update controlling for input_norm, key_norm, position
        rec["E1_partial_rel_given_norms_pos"] = partial_spearman(imp, rel, [innorm, keynorm, positions])
        rec["E1_partial_rel_given_keynorm"] = partial_spearman(imp, rel, [keynorm])
        diag = predictor_diagnostics([rel, innorm, keynorm], ["rel_update", "input_norm", "key_norm"])
        rec["vif_input_norm"] = diag["vif"]["input_norm"]
        rec["vif_key_norm"] = diag["vif"]["key_norm"]
        recs.append(rec)
    # path-level (E3/E4): importance aggregated across sampled layers = max over layers of max-head oracle_max
    agg_imp = np.max(np.stack([oracle[l]["imp"] for l in layers]), axis=0)
    prec = {"doc": doc_id, "layer": -1, "kind": "path"}
    prec["E3_cumpath"] = spearman_importance(stab["cumulative_path_length"].numpy(), agg_imp)
    prec["E3_normpath"] = spearman_importance(stab["normalized_path_length"].numpy(), agg_imp)
    prec["E4_netdisp"] = spearman_importance(stab["net_displacement"].numpy(), agg_imp)
    prec["E4_patheff"] = spearman_importance(-stab["path_efficiency"].numpy(), agg_imp)  # low imp -> more efficient?
    recs.append(prec)
    return recs


def _agg(recs, key, layer=None):
    sub = [r for r in recs if (layer is None or r.get("layer") == layer)]
    docs = sorted({r["doc"] for r in sub})
    by_doc = defaultdict(list)
    for r in sub:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            by_doc[r["doc"]].append(v)
    d = [x for x in docs if by_doc[x]]
    return _clustered_bootstrap_ci(by_doc, d, 10000, 0) if d else {"point": None}


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    from ..utils.provenance import require_clean_tree, git_stamp
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty)
    stamp = git_stamp(allow_dirty)
    assert cfg.get("mode", "validation") == "validation"

    stab_run = cfg["stability_run"]; oracle_run = cfg["oracle_run"]
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    n_pos_bins = cfg.get("position_bins", 32)
    stab_summary = json.load(open(os.path.join(stab_run, "summary.json")))
    oracle_summary = json.load(open(os.path.join(oracle_run, "summary.json")))
    stab_docs = {c["document_id"]: c for c in stab_summary["captured"]}
    oracle_docs = {c["document_id"]: c for c in oracle_summary["captured"]}
    common = sorted(set(stab_docs) & set(oracle_docs))
    assert len(common) == len(stab_docs) == len(oracle_docs), \
        f"doc mismatch: stab {len(stab_docs)} oracle {len(oracle_docs)} common {len(common)}"

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_dir, exist_ok=True)

    tasks = []
    for doc_id in common:
        st = load_file(os.path.join(stab_docs[doc_id]["dir"], "stability.safetensors"))
        og = load_file(os.path.join(oracle_docs[doc_id]["dir"], "g1.safetensors"))
        # STOP-condition join checks: one-to-one token alignment
        if not int((st["context_token_ids"] == og["context_token_ids"]).all()):
            raise RuntimeError(f"context token ids differ (stab vs oracle) for {doc_id}")
        oracle = {}
        for l in layers:
            imp = np.max(np.stack([og[f"layer_{l:02d}/head_{h:02d}/oracle_max"].numpy() for h in heads]), axis=0)
            keynorm = np.mean(np.stack([
                og[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy().__abs__().__pow__(2).sum(-1) ** 0.5
                for h in heads]), axis=0)
            oracle[l] = {"imp": imp.astype(np.float64), "keynorm": keynorm.astype(np.float64)}
        tasks.append((doc_id, {k: st[k] for k in st.keys()}, oracle))

    nested = Parallel(n_jobs=cfg.get("n_jobs", 20), backend="loky")(
        delayed(_unit)(doc_id, st, oracle, layers, heads, n_pos_bins) for (doc_id, st, oracle) in tasks)
    recs = [r for chunk in nested for r in chunk]

    # ---- aggregate ----
    E1_pooled = _agg(recs, "E1_rel__all")               # primary: pooled over all doc×layer units
    per_layer = {}
    for l in layers:
        per_layer[str(l)] = {
            "E1_rel__all": _agg(recs, "E1_rel__all", l), "E2_dir__all": _agg(recs, "E2_dir__all", l),
            "E1_posmatched": _agg(recs, "E1_posmatched", l),
            "E1_partial_rel_given_keynorm": _agg(recs, "E1_partial_rel_given_keynorm", l),
            "E1_partial_rel_given_norms_pos": _agg(recs, "E1_partial_rel_given_norms_pos", l),
            "vif_key_norm": _agg(recs, "vif_key_norm", l),
        }
    conditions = {c: _agg(recs, f"E1_rel__{c}") for c in CONDS}
    e2_conditions = {c: _agg(recs, f"E2_dir__{c}") for c in CONDS}
    partials = {"E1_partial_rel_given_keynorm": _agg(recs, "E1_partial_rel_given_keynorm"),
                "E1_partial_rel_given_norms_pos": _agg(recs, "E1_partial_rel_given_norms_pos"),
                "E1_posmatched": _agg(recs, "E1_posmatched")}
    path = {"E3_cumpath": _agg(recs, "E3_cumpath"), "E3_normpath": _agg(recs, "E3_normpath"),
            "E4_netdisp": _agg(recs, "E4_netdisp"), "E4_patheff": _agg(recs, "E4_patheff")}
    # by stratum
    strat = {}
    docmeta = {c["document_id"]: c["stratum"] for c in stab_summary["captured"]}
    for s in sorted(set(docmeta.values())):
        sr = [r for r in recs if docmeta[r["doc"]] == s]
        strat[s] = _agg(sr, "E1_rel__all")

    # ---- decision (E1 primary) ----
    n_layers_pos = sum(1 for l in layers if (per_layer[str(l)]["E1_rel__all"]["point"] or 0) > 0)
    pooled_pos = E1_pooled["ci_low"] is not None and E1_pooled["ci_low"] > 0
    survives_posmatch = (partials["E1_posmatched"]["ci_low"] or -1) > 0
    survives_sink_recent = (conditions["ex_both"]["ci_low"] or -1) > 0
    survives_keynorm = (partials["E1_partial_rel_given_keynorm"]["ci_low"] or -1) > 0
    if pooled_pos and n_layers_pos >= 4 and survives_posmatch and survives_sink_recent and survives_keynorm:
        verdict = "SUPPORTED"
    elif pooled_pos and (n_layers_pos < 4 or not survives_keynorm or not survives_posmatch):
        verdict = "PARTIALLY_SUPPORTED"
    elif not pooled_pos:
        verdict = "NOT_SUPPORTED"
    else:
        verdict = "PARTIALLY_SUPPORTED"

    out = {
        "phase": "E-cross-layer-stability", "protocol_version": "1.3", "split": "validation",
        "mode": "validation", "eval_scored": False, "generation": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stability_run": stab_run, "oracle_run": oracle_run, "n_docs": len(common),
        "layers": layers, "kv_heads": heads,
        "primary_metric": "relative_update", "primary_importance": "max_head_oracle_max",
        "E1_pooled": E1_pooled, "E1_by_layer": per_layer, "E1_conditions": conditions,
        "E2_conditions": e2_conditions, "E1_partials": partials, "path_E3_E4": path,
        "E1_by_stratum": strat, "n_layers_positive": n_layers_pos, "verdict": verdict,
        "decision_checks": {"pooled_ci_positive": bool(pooled_pos), "layers_positive": n_layers_pos,
                            "survives_position_match": bool(survives_posmatch),
                            "survives_sink_recent": bool(survives_sink_recent),
                            "survives_keynorm_control": bool(survives_keynorm)},
        "config_hash": sha256_json(cfg), "provenance": stamp,
    }
    with open(os.path.join(out_dir, "stability_raw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(out, open(os.path.join(out_dir, "stability_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "stability_run": stab_run, "oracle_run": oracle_run, **stamp,
               "config_hash": out["config_hash"]}, open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    print(f"Phase E stability analysis -> {out_dir}")
    print(f"  E1 pooled Spearman(importance, relative_update) = {E1_pooled['point']:+.4f} "
          f"[{E1_pooled['ci_low']:+.4f},{E1_pooled['ci_high']:+.4f}]  layers_positive={n_layers_pos}/5")
    print(f"  survives: posmatch={survives_posmatch} sink/recent={survives_sink_recent} keynorm={survives_keynorm}")
    print(f"  VERDICT: {verdict}")
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="Phase E cross-layer stability analysis (validation-only).")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
