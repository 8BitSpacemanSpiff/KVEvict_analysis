"""Phase D — anisotropic cone × importance analysis (handoff §9), validation-only,
CPU-only, from existing tensors (pre-RoPE reconstructed offline). No eval.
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
from transformers import AutoConfig

from ..capture.rope import RopeConfig
from ..analysis.keyspaces import key_spaces, mean_and_axis, SPACES
from ..analysis.anisotropy import global_metrics, token_metrics
from ..analysis.importance_geometry import (
    spearman_importance, position_matched_diff, bottom_top_quintile_diff, sink_recent_flags,
)
from ..simbin_style.hyperplanes import num_bits_for_length, make_hyperplanes, hyperplane_margins
from ..utils.hashing import sha256_json
from ..gates.g1 import _clustered_bootstrap_ci

GLOBAL_KEYS = ["mean_resultant_length", "mean_pairwise_cosine", "mean_axis_alignment",
               "uncentered_top1", "uncentered_top5", "uncentered_top10", "uncentered_effective_rank",
               "centered_top1", "centered_top5", "centered_top10", "centered_effective_rank"]
TOKEN_METRICS = ["distance_to_mean", "axis_alignment", "key_norm",
                 "raw_margin", "normalized_margin", "minimum_margin"]
CONDS = ["all", "ex_sink", "ex_recent", "ex_both"]


def _unit(doc_id, layer, head, post_rope, cs, imp, rc, hp_seeds, n_pairs, n_pos_bins):
    spaces = key_spaces(post_rope, cs, rc)
    rec = {"doc": doc_id, "layer": layer, "head": head, "n": int(len(imp))}
    for s in SPACES:
        mu, axis = mean_and_axis(spaces[s])
        g = global_metrics(spaces[s], axis, n_pairs=n_pairs, seed=0)
        for k in GLOBAL_KEYS:
            rec[f"{s}__{k}"] = g[k]
        if s.endswith("_centered"):
            # the raw-mean axis is ~0 for a centred space; axis alignment is undefined there
            rec[f"{s}__mean_axis_alignment"] = None

    post = spaces["post_raw"]
    postc = spaces["post_centered"]
    mu, axis = mean_and_axis(post)
    tm = token_metrics(post, mu, axis)
    n, d = post.shape
    bits = num_bits_for_length(n, "primary")
    marg = {k: np.zeros(n) for k in ("raw_margin", "normalized_margin", "minimum_margin")}
    for sd in hp_seeds:
        H = make_hyperplanes(d, bits, sd)
        mm = hyperplane_margins(postc, H)
        for k in marg:
            marg[k] += mm[k]
    for k in marg:
        marg[k] /= len(hp_seeds)

    metrics = {"distance_to_mean": tm["distance_to_mean"], "axis_alignment": tm["axis_alignment"],
               "key_norm": tm["key_norm"], "raw_margin": marg["raw_margin"],
               "normalized_margin": marg["normalized_margin"], "minimum_margin": marg["minimum_margin"]}
    sink, recent = sink_recent_flags(n)
    masks = {"all": np.ones(n, bool), "ex_sink": ~sink, "ex_recent": ~recent,
             "ex_both": ~(sink | recent)}
    for cond, mask in masks.items():
        for mname, mval in metrics.items():
            rec[f"sp__{cond}__{mname}"] = spearman_importance(mval[mask], imp[mask])
            rec[f"qd__{cond}__{mname}"] = bottom_top_quintile_diff(mval[mask], imp[mask])
            rec[f"pm__{cond}__{mname}"] = position_matched_diff(mval, imp, n_pos_bins, mask=mask)
    return rec


def _agg_global(recs, docs, key):
    by_doc = defaultdict(list)
    for r in recs:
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

    assert cfg.get("mode", "validation") == "validation", "anisotropy study is validation-only"
    capture_run = cfg["capture_run"]
    summary = json.load(open(os.path.join(capture_run, "summary.json")))
    assert {c["split"] for c in summary["captured"]} == {"validation"}, "non-validation split in capture"
    docs_meta = [c for c in summary["captured"] if c["split"] == "validation"]

    model_id = cfg["model"]["id"]
    model_rev = cfg["model"]["revision"]
    mcfg = AutoConfig.from_pretrained(model_id, revision=model_rev)
    rc = RopeConfig.from_model_config(mcfg)
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    hp_seeds = cfg.get("hyperplane_seeds", [0, 1, 2])
    n_pairs = cfg.get("pairwise_pairs", 20000)
    n_pos_bins = cfg.get("position_bins", 10)
    importance_key = cfg.get("importance_key", "oracle_sum")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_dir, exist_ok=True)

    tasks = []
    for c in docs_meta:
        meta = json.load(open(os.path.join(c["dir"], "metadata.json")))
        cs = meta["context_token_start"]
        t = load_file(os.path.join(c["dir"], "g1.safetensors"))
        for l in layers:
            for h in heads:
                post = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
                imp = t[f"layer_{l:02d}/head_{h:02d}/{importance_key}"].numpy().astype(np.float64)
                tasks.append((c["document_id"], l, h, post, cs, imp))

    recs = Parallel(n_jobs=cfg.get("n_jobs", 20), backend="loky")(
        delayed(_unit)(doc, l, h, post, cs, imp, rc, hp_seeds, n_pairs, n_pos_bins)
        for (doc, l, h, post, cs, imp) in tasks)

    docs = sorted({r["doc"] for r in recs})

    # ---- A1: global anisotropy per space (+ per layer) ----
    anisotropy = {"per_space": {}, "per_layer": {}, "pre_vs_post": {}}
    for s in SPACES:
        anisotropy["per_space"][s] = {k: _agg_global(recs, docs, f"{s}__{k}") for k in GLOBAL_KEYS}
    for l in layers:
        lrecs = [r for r in recs if r["layer"] == l]
        anisotropy["per_layer"][str(l)] = {
            f"{s}__mean_resultant_length": float(np.nanmean([r[f"{s}__mean_resultant_length"] for r in lrecs]))
            for s in SPACES}
    for k in GLOBAL_KEYS:  # post_raw − pre_raw contrast (RoPE effect on anisotropy)
        by_doc = defaultdict(list)
        for r in recs:
            by_doc[r["doc"]].append(r[f"post_raw__{k}"] - r[f"pre_raw__{k}"])
        anisotropy["pre_vs_post"][k] = _clustered_bootstrap_ci(by_doc, docs, 10000, 0)

    # ---- A2-A5: importance × geometry (Spearman / quintile / position-matched) ----
    imp_geo = {}
    for cond in CONDS:
        imp_geo[cond] = {}
        for mname in TOKEN_METRICS:
            imp_geo[cond][mname] = {
                "spearman": _agg_global(recs, docs, f"sp__{cond}__{mname}"),
                "quintile_low_minus_high": _agg_global(recs, docs, f"qd__{cond}__{mname}"),
                "position_matched_low_minus_high": _agg_global(recs, docs, f"pm__{cond}__{mname}"),
            }

    out = {
        "phase": "D-anisotropy-importance", "protocol_version": "1.3", "split": "validation",
        "mode": "validation", "eval_scored": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_run": capture_run, "importance_key": importance_key,
        "n_docs": len(docs), "layers": layers, "kv_heads": heads, "hyperplane_seeds": hp_seeds,
        "anisotropy": anisotropy, "importance_geometry": imp_geo,
        "config_hash": sha256_json(cfg), "provenance": stamp,
    }
    with open(os.path.join(out_dir, "anisotropy_raw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(out, open(os.path.join(out_dir, "anisotropy_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "capture_run": capture_run, **stamp,
               "config_hash": out["config_hash"]},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    print(f"Phase D anisotropy -> {out_dir}")
    for s in SPACES:
        mrl = anisotropy["per_space"][s]["mean_resultant_length"]["point"]
        er = anisotropy["per_space"][s]["centered_effective_rank"]["point"]
        print(f"  {s}: MRL={mrl:.3f}  centered_eff_rank={er:.1f}")
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="Phase D anisotropy × importance (validation-only).")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
