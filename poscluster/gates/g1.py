"""G1 functional gate — utility scoring, δ-margin validation, and gated eval
(protocol §3, handoff §13).

Scores U(g, oracle) for the five groupings (§3.1) under the frozen proportional
allocation (§3.2) using the TRUE LU-KV oracle importance (default `oracle_sum`).
`validation` mode estimates the grouping headroom with a clustered-document
bootstrap and freezes δ ONLY when headroom is positive; `eval` mode refuses to
run unless δ was frozen (or an amendment authorizes a confirmatory test).

Utilities are normalized as a fraction of each unit's no-grouping ceiling and
averaged over (doc, layer, head, seed) units; the clustered-document bootstrap
resamples documents. Random controls use per-experimental-unit seeds.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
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
from ..utils.hashing import sha256_json


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def _unit_seed(*parts) -> int:
    """Deterministic per-experimental-unit seed from the full identity (R7)."""
    s = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def _clustered_bootstrap_ci(gap_by_doc, docs, n_boot, seed, ci=(2.5, 97.5)):
    """Percentile CI of the mean paired gap, resampling documents (clustered)."""
    rng = np.random.default_rng(seed)
    arrs = {d: np.asarray(gap_by_doc[d]) for d in docs}
    point = float(np.mean(np.concatenate([arrs[d] for d in docs])))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(docs), len(docs))
        stats[b] = np.concatenate([arrs[docs[i]] for i in idx]).mean()
    lo, hi = np.percentile(stats, ci)
    return {"point": point, "ci_low": float(lo), "ci_high": float(hi),
            "bootstrap_sd": float(stats.std())}


def _score_pair(doc_id, split, stratum, l, h, keys, imp, C_list, seeds, budgets_frac, n_draws):
    if not np.all(np.isfinite(imp)):
        raise ValueError(f"non-finite oracle importance: {doc_id} L{l}H{h}")
    if np.any(imp < 0):
        raise ValueError(f"negative oracle importance: {doc_id} L{l}H{h}")
    seq = len(imp)
    recs = []
    for frac in budgets_frac:
        budget = int(round(frac * seq))
        U_none, _ = grouping_utility(no_grouping(seq)[0], imp, budget)
        if not np.isfinite(U_none) or U_none <= 0:
            raise ValueError(f"invalid no-grouping ceiling U_none={U_none}: {doc_id} L{l}H{h} b{frac}")
        for C in C_list:
            pb_labels, pb_occ = position_bins(seq, C)
            for seed in seeds:
                cl_labels, cl_occ = learned_clusters(keys, C, seed)
                U_cluster, _ = grouping_utility(cl_labels, imp, budget)
                U_position, _ = grouping_utility(pb_labels, imp, budget)
                rc_seeds = [_unit_seed(doc_id, l, h, C, seed, budget, "rand_cluster", i) for i in range(n_draws)]
                rp_seeds = [_unit_seed(doc_id, l, h, C, seed, budget, "rand_position", i) for i in range(n_draws)]
                U_rc = float(np.median([grouping_utility(random_matched(cl_occ, s)[0], imp, budget)[0] for s in rc_seeds]))
                U_rp = float(np.median([grouping_utility(random_matched(pb_occ, s)[0], imp, budget)[0] for s in rp_seeds]))
                recs.append({"doc": doc_id, "split": split, "stratum": stratum, "layer": l, "head": h,
                             "C": C, "seed": seed, "budget_frac": frac, "budget": budget,
                             "U_none": float(U_none), "U_cluster": float(U_cluster),
                             "U_position": float(U_position), "U_rand_cluster": U_rc, "U_rand_position": U_rp,
                             "rand_cluster_seeds": rc_seeds, "rand_position_seeds": rp_seeds})
    return recs


def score_documents(docs, layers, heads, C_list, seeds, budgets_frac, n_draws, n_jobs, importance_key):
    tasks = []
    for d in docs:
        t = load_file(os.path.join(d["dir"], "g1.safetensors"))
        for l in layers:
            for h in heads:
                keys = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
                imp = t[f"layer_{l:02d}/head_{h:02d}/{importance_key}"].numpy().astype(np.float64)
                tasks.append((d["document_id"], d["split"], d["stratum"], l, h, keys, imp))
    out = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_score_pair)(doc, sp, st, l, h, keys, imp, C_list, seeds, budgets_frac, n_draws)
        for (doc, sp, st, l, h, keys, imp) in tasks)
    return [r for chunk in out for r in chunk]


def _add_fracs(recs):
    for r in recs:
        c = r["U_none"]  # already asserted > 0 and finite
        r["f_cluster"] = r["U_cluster"] / c
        r["f_position"] = r["U_position"] / c
        r["f_rand_cluster"] = r["U_rand_cluster"] / c
        r["f_rand_position"] = r["U_rand_position"] / c
    return recs


def run_validation(cfg, recs, out_dir):
    gamma = cfg["equivalence"]["gamma"]
    n_boot = cfg["equivalence"].get("bootstrap_replicates", 10000)
    bseed = cfg["equivalence"].get("bootstrap_seed", 0)
    noise_k = cfg["equivalence"].get("noise_safety_multiple", 2.0)
    budgets = sorted({r["budget_frac"] for r in recs})
    C_list = sorted({r["C"] for r in recs})
    docs = sorted({r["doc"] for r in recs})

    per_config = {}
    for frac in budgets:
        for C in C_list:
            sub = [r for r in recs if r["budget_frac"] == frac and r["C"] == C]
            headroom_by_doc = defaultdict(list)
            posgap_by_doc = defaultdict(list)
            for r in sub:
                headroom_by_doc[r["doc"]].append(r["f_cluster"] - r["f_rand_cluster"])
                posgap_by_doc[r["doc"]].append(r["f_position"] - r["f_cluster"])
            # TWO separate clustered bootstraps (R5)
            head_ci = _clustered_bootstrap_ci(headroom_by_doc, docs, n_boot, bseed)
            pos_ci = _clustered_bootstrap_ci(posgap_by_doc, docs, n_boot, bseed + 1)
            # 3-way classification from the headroom CI (R5)
            if head_ci["ci_low"] > 0:
                status = "positive_headroom"
            elif head_ci["ci_high"] < 0:
                status = "negative_headroom"
            else:
                status = "indeterminate_or_near_zero"
            delta = gamma * head_ci["point"] if status == "positive_headroom" else None
            per_config[f"budget{frac}_C{C}"] = {
                "budget_frac": frac, "C": C,
                "headroom": head_ci, "position_gap": pos_ci,
                "status": status, "gamma": gamma, "delta": delta,
                "delta_exceeds_noise": bool(delta is not None and delta > noise_k * pos_ci["bootstrap_sd"]),
            }

    all_positive = all(v["status"] == "positive_headroom" for v in per_config.values())
    all_delta_noise = all(v["delta_exceeds_noise"] for v in per_config.values())
    delta_frozen = bool(all_positive and all_delta_noise)
    overall_status = ("positive_headroom" if all_positive else
                      "negative_headroom" if all(v["status"] == "negative_headroom" for v in per_config.values())
                      else "mixed_or_indeterminate")

    record = {
        "gate": "G1-delta-validation",
        "protocol_version": "1.3",
        "split": "validation",
        "validated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "importance_key": cfg["importance_key"],
        "methodology": ("U normalized to per-unit no-grouping ceiling; mean over "
                        "(doc,layer,head,seed); TWO clustered-document bootstraps "
                        "(headroom=cluster-random, position_gap=position-cluster), "
                        "percentile CIs; delta=gamma*headroom frozen only if headroom CI>0."),
        "gamma": gamma, "n_validation_docs": len(docs),
        "per_config": per_config,
        # frozen-status schema (R6)
        "validation_complete": True,
        "delta_frozen": delta_frozen,
        "status": overall_status,
        "eval_authorized": delta_frozen,
        "config_hash": sha256_json(cfg), "git_commit": _git_commit(),
        "capture_run": cfg["capture_run"],
    }
    json.dump(record, open(os.path.join(out_dir, "g1_delta_validation.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "validation_utilities.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return record


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    mode = cfg["mode"]
    capture_run = cfg["capture_run"]
    summary = json.load(open(os.path.join(capture_run, "summary.json")))
    importance_key = cfg.get("importance_key", "oracle_sum")
    cfg["importance_key"] = importance_key

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_dir, exist_ok=True)

    if mode == "validation":
        docs = [c for c in summary["captured"] if c["split"] == "validation"]
    elif mode == "eval":
        # EVAL GATE (R6): refuse unless a committed validation froze delta
        vpath = cfg["eval_requires"]["frozen_validation"]
        vrec = json.load(open(vpath))
        if not vrec.get("delta_frozen") and not cfg["eval_requires"].get("amendment_authorization"):
            raise SystemExit(
                f"EVAL REFUSED: {vpath} has delta_frozen={vrec.get('delta_frozen')} "
                f"(status={vrec.get('status')}). Score eval only with a frozen delta or a "
                f"signed amendment authorization (eval_requires.amendment_authorization).")
        docs = [c for c in summary["captured"] if c["split"] == "eval"]
    else:
        raise SystemExit(f"unknown mode {mode!r}")

    assert docs, f"no docs for mode {mode}"
    recs = score_documents(docs, cfg["capture"]["layers"], cfg["capture"]["kv_heads"],
                           cfg["clustering"]["cluster_counts"], cfg["clustering"]["seeds"],
                           cfg["budgets_frac"], cfg["random_draws"], cfg.get("n_jobs", 20),
                           importance_key)
    recs = _add_fracs(recs)

    if mode == "validation":
        record = run_validation(cfg, recs, out_dir)
        print(f"G1 δ-validation -> {out_dir}/g1_delta_validation.json  (importance={importance_key})")
        for k, v in record["per_config"].items():
            hc = v["headroom"]
            print(f"  {k}: headroom={hc['point']:+.4f} CI[{hc['ci_low']:+.4f},{hc['ci_high']:+.4f}] "
                  f"status={v['status']} delta={v['delta']}")
        print(f"  delta_frozen={record['delta_frozen']} status={record['status']} "
              f"eval_authorized={record['eval_authorized']}")
        return record
    else:
        # eval scoring would proceed here (only reached if gate passed)
        with open(os.path.join(out_dir, "eval_utilities.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"G1 eval scored -> {out_dir} (gate passed).")
        return {"eval_scored": True, "out_dir": out_dir}


def main():
    ap = argparse.ArgumentParser(description="G1 gate: validation (freeze δ) or eval (gated).")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
