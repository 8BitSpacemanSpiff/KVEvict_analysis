"""G1 functional gate — utility scoring, δ-margin validation, and (later) the
equivalence decision (protocol §3, handoff §13).

This module scores U(g, oracle) for the five groupings (§3.1) under the frozen
proportional allocation (§3.2), and in `validation` mode estimates the grouping
headroom and FREEZES the equivalence margin δ before any evaluation data is
scored (§3.5.1). Eval mode (equivalence test) is a separate step and refuses to
run without a committed frozen-δ record.

Utility normalization for the equivalence machinery: to compare across the
heterogeneous (doc, layer, head) units (4k vs 16k; different heads have wildly
different raw importance sums), each unit's utilities are expressed as a
**fraction of that unit's no-grouping ceiling** U(none). Aggregation is the mean
over units; the clustered-document bootstrap resamples documents (keeping all
layer/head/seed results together). Raw-sum figures are also recorded. This choice
is documented in the frozen δ record for researcher review before eval.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import yaml
from joblib import Parallel, delayed
from safetensors.torch import load_file

from ..groupings.learned_clusters import learned_clusters
from ..groupings.no_grouping import no_grouping
from ..groupings.position_bins import position_bins
from ..groupings.random_matched import random_matched
from ..metrics.utility import grouping_utility
from ..utils.hashing import sha256_file, sha256_json

DRAW_BASE = 900000


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def _score_pair(doc_id, split, stratum, l, h, keys, imp, C_list, seeds, budgets_frac, n_draws):
    seq = len(imp)
    recs = []
    for frac in budgets_frac:
        budget = int(round(frac * seq))
        U_none, _ = grouping_utility(no_grouping(seq)[0], imp, budget)
        for C in C_list:
            pb_labels, pb_occ = position_bins(seq, C)
            for seed in seeds:
                cl_labels, cl_occ = learned_clusters(keys, C, seed)
                U_cluster, _ = grouping_utility(cl_labels, imp, budget)
                U_position, _ = grouping_utility(pb_labels, imp, budget)
                U_rc = np.median([grouping_utility(random_matched(cl_occ, DRAW_BASE + i)[0], imp, budget)[0]
                                  for i in range(n_draws)])
                U_rp = np.median([grouping_utility(random_matched(pb_occ, DRAW_BASE + 5000 + i)[0], imp, budget)[0]
                                  for i in range(n_draws)])
                recs.append({"doc": doc_id, "split": split, "stratum": stratum, "layer": l, "head": h,
                             "C": C, "seed": seed, "budget_frac": frac, "budget": budget,
                             "U_none": float(U_none), "U_cluster": float(U_cluster),
                             "U_position": float(U_position),
                             "U_rand_cluster": float(U_rc), "U_rand_position": float(U_rp)})
    return recs


def score_documents(capture_run, docs, layers, heads, C_list, seeds, budgets_frac, n_draws, n_jobs):
    # pre-extract per-(doc,pair) arrays to avoid re-loading safetensors per task
    tasks = []
    for d in docs:
        t = load_file(os.path.join(d["dir"], "oracle.safetensors"))
        for l in layers:
            for h in heads:
                keys = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
                imp = t[f"layer_{l:02d}/head_{h:02d}/imp_sum"].numpy().astype(np.float64)
                tasks.append((d["document_id"], d["split"], d["stratum"], l, h, keys, imp))
    out = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_score_pair)(doc, sp, st, l, h, keys, imp, C_list, seeds, budgets_frac, n_draws)
        for (doc, sp, st, l, h, keys, imp) in tasks)
    return [r for chunk in out for r in chunk]


def _frac(recs):
    """Add per-unit fraction-of-ceiling columns (guard U_none>0)."""
    for r in recs:
        c = r["U_none"] if r["U_none"] > 0 else 1.0
        r["f_cluster"] = r["U_cluster"] / c
        r["f_position"] = r["U_position"] / c
        r["f_rand_cluster"] = r["U_rand_cluster"] / c
        r["f_rand_position"] = r["U_rand_position"] / c
    return recs


def run_validation(cfg, recs, out_dir):
    gamma = cfg["equivalence"]["gamma"]
    noise_k = cfg["equivalence"].get("noise_safety_multiple", 2.0)
    n_boot = cfg["equivalence"].get("bootstrap_replicates", 10000)
    budgets = sorted({r["budget_frac"] for r in recs})
    C_list = sorted({r["C"] for r in recs})
    docs = sorted({r["doc"] for r in recs})

    rng = np.random.default_rng(cfg["equivalence"].get("bootstrap_seed", 0))
    docarr = list(docs)

    frozen = {}
    for frac in budgets:
        for C in C_list:
            sub = [r for r in recs if r["budget_frac"] == frac and r["C"] == C]
            headroom = float(np.mean([r["f_cluster"] - r["f_rand_cluster"] for r in sub]))
            pos_gap = float(np.mean([r["f_position"] - r["f_cluster"] for r in sub]))
            delta = gamma * headroom
            # clustered-document bootstrap noise on the pos-vs-cluster gap (validation).
            # Precompute per-doc gap arrays so each replicate is a fast concat+mean.
            gap_by_doc = {dc: np.array([r["f_position"] - r["f_cluster"] for r in sub if r["doc"] == dc])
                          for dc in docarr}
            stats = np.empty(n_boot)
            for b in range(n_boot):
                samp = rng.integers(0, len(docarr), len(docarr))
                vals = np.concatenate([gap_by_doc[docarr[i]] for i in samp])
                stats[b] = vals.mean()
            noise_sd = float(stats.std())
            frozen[f"budget{frac}_C{C}"] = {
                "budget_frac": frac, "C": C,
                "headroom_frac_mean": headroom,
                "pos_minus_cluster_frac_mean": pos_gap,
                "gamma": gamma, "delta": delta,
                "validation_bootstrap_sd": noise_sd,
                "delta_exceeds_noise": bool(delta > noise_k * noise_sd),
                "noise_safety_multiple": noise_k,
                "headroom_near_zero": bool(headroom <= 3 * noise_sd),
            }

    all_exceed = all(v["delta_exceeds_noise"] for v in frozen.values())
    any_near_zero = any(v["headroom_near_zero"] for v in frozen.values())
    record = {
        "gate": "G1-delta-freeze",
        "protocol_version": "1.3",
        "split": "validation",
        "frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "methodology": ("utilities normalized as fraction of per-unit no-grouping ceiling; "
                        "mean over (doc,layer,head,seed) units; clustered-document bootstrap; "
                        "delta = gamma * validation grouping headroom (cluster - occupancy-matched random)."),
        "gamma": gamma,
        "n_validation_docs": len(docs),
        "per_config": frozen,
        "delta_comfortably_exceeds_noise_all_configs": all_exceed,
        "headroom_near_zero_any_config": any_near_zero,
        "capture_run": capture_run_of(cfg),
        "config_hash": sha256_json(cfg),
        "git_commit": _git_commit(),
        "FROZEN": True,
    }
    json.dump(record, open(os.path.join(out_dir, "g1_delta_freeze.json"), "w"), indent=2)
    # also dump the raw validation utility records
    with open(os.path.join(out_dir, "validation_utilities.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return record


def capture_run_of(cfg):
    return cfg["capture_run"]


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    assert cfg["mode"] == "validation", "this step only runs validation; eval is a separate gated step"
    capture_run = cfg["capture_run"]
    summary = json.load(open(os.path.join(capture_run, "summary.json")))
    split = cfg["split"]
    docs = [c for c in summary["captured"] if c["split"] == split]
    assert docs, f"no docs with split={split}"

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_dir, exist_ok=True)

    recs = score_documents(
        capture_run, docs, cfg["capture"]["layers"], cfg["capture"]["kv_heads"],
        cfg["clustering"]["cluster_counts"], cfg["clustering"]["seeds"],
        cfg["budgets_frac"], cfg["random_draws"], cfg.get("n_jobs", 20))
    recs = _frac(recs)
    record = run_validation(cfg, recs, out_dir)

    print(f"G1 δ-margin validation -> {out_dir}/g1_delta_freeze.json")
    print(f"  gamma = {record['gamma']}  | validation docs = {record['n_validation_docs']}")
    for k, v in record["per_config"].items():
        print(f"  {k}: headroom={v['headroom_frac_mean']:.4f} delta={v['delta']:.4f} "
              f"pos-cluster={v['pos_minus_cluster_frac_mean']:+.4f} "
              f"noise_sd={v['validation_bootstrap_sd']:.4f} "
              f"delta>noise={v['delta_exceeds_noise']} near_zero={v['headroom_near_zero']}")
    print(f"  delta>noise ALL configs: {record['delta_comfortably_exceeds_noise_all_configs']}")
    print(f"  headroom near zero ANY config: {record['headroom_near_zero_any_config']}")
    return record


def main():
    ap = argparse.ArgumentParser(description="G1 δ-margin validation (freezes δ before eval).")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
