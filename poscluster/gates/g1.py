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


def _score_pair(doc_id, split, stratum, l, h, keys, imp_perq, C_list, seeds, budgets_frac, n_draws):
    """imp_perq: [n_q, ctx] per-question oracle vectors. Utility is computed PER
    QUESTION and averaged within the document (select-then-average, reviewer #1)."""
    if not np.all(np.isfinite(imp_perq)):
        raise ValueError(f"non-finite oracle importance: {doc_id} L{l}H{h}")
    if np.any(imp_perq < 0):
        raise ValueError(f"negative oracle importance: {doc_id} L{l}H{h}")
    n_q, seq = imp_perq.shape

    recs = []
    for frac in budgets_frac:
        budget = int(round(frac * seq))
        # per-question ceilings; NORMALIZE per question, then average the fractions
        # (average-of-ratios, NOT ratio-of-means) — reviewer #4.
        U_none_q = np.array([grouping_utility(no_grouping(seq)[0], imp_perq[q], budget)[0] for q in range(n_q)])
        if not np.all(np.isfinite(U_none_q)) or np.any(U_none_q <= 0):
            raise ValueError(f"invalid per-question ceiling: {doc_id} L{l}H{h} b{frac} U_none_q={U_none_q}")

        def frac_mean(labels):
            uq = np.array([grouping_utility(labels, imp_perq[q], budget)[0] for q in range(n_q)])
            return float(np.mean(uq / U_none_q)), float(np.mean(uq))

        for C in C_list:
            pb_labels, pb_occ = position_bins(seq, C)
            # position quantities are INDEPENDENT of the clustering seed -> compute once
            # per (C, budget); rand_position seeds exclude the clustering seed (reviewer #4).
            f_position, U_position = frac_mean(pb_labels)
            rp_seeds = [_unit_seed(doc_id, l, h, C, budget, "rand_position", i) for i in range(n_draws)]
            f_rp = float(np.median([frac_mean(random_matched(pb_occ, s)[0])[0] for s in rp_seeds]))
            for seed in seeds:
                cl_labels, cl_occ = learned_clusters(keys, C, seed)
                f_cluster, U_cluster = frac_mean(cl_labels)
                rc_seeds = [_unit_seed(doc_id, l, h, C, seed, budget, "rand_cluster", i) for i in range(n_draws)]
                f_rc = float(np.median([frac_mean(random_matched(cl_occ, s)[0])[0] for s in rc_seeds]))
                recs.append({"doc": doc_id, "split": split, "stratum": stratum, "layer": l, "head": h,
                             "C": C, "seed": seed, "budget_frac": frac, "budget": budget, "n_questions": n_q,
                             # fraction-of-ceiling (average-of-ratios) — used by the gate:
                             "f_cluster": f_cluster, "f_position": f_position,
                             "f_rand_cluster": f_rc, "f_rand_position": f_rp,
                             # raw question-mean utilities (audit only):
                             "U_cluster": U_cluster, "U_position": U_position,
                             "U_none_q_mean": float(U_none_q.mean())})
    return recs


def score_documents(docs, layers, heads, C_list, seeds, budgets_frac, n_draws, n_jobs, importance_key):
    tasks = []
    perq_key = importance_key + "_perq"
    for d in docs:
        t = load_file(os.path.join(d["dir"], "g1.safetensors"))
        for l in layers:
            for h in heads:
                keys = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
                imp = t[f"layer_{l:02d}/head_{h:02d}/{perq_key}"].numpy().astype(np.float64)  # [n_q, ctx]
                tasks.append((d["document_id"], d["split"], d["stratum"], l, h, keys, imp))
    out = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_score_pair)(doc, sp, st, l, h, keys, imp, C_list, seeds, budgets_frac, n_draws)
        for (doc, sp, st, l, h, keys, imp) in tasks)
    return [r for chunk in out for r in chunk]


def _collapse_seeds(recs):
    """Collapse clustering-seed repetitions by MEDIAN within
    (doc, layer, head, C, budget) (protocol §3.1). Records already carry per-unit
    fraction-of-ceiling columns (average-of-ratios); we median THOSE fractions and
    report the seed range."""
    groups = defaultdict(list)
    for r in recs:
        groups[(r["doc"], r["layer"], r["head"], r["C"], r["budget_frac"])].append(r)
    out = []
    for (doc, l, h, C, frac), rs in groups.items():
        def med(key):
            return float(np.median([x[key] for x in rs]))
        def rng(key):
            vals = [x[key] for x in rs]
            return [float(min(vals)), float(max(vals))]
        out.append({"doc": doc, "layer": l, "head": h, "C": C, "budget_frac": frac,
                    "f_cluster": med("f_cluster"), "f_position": med("f_position"),
                    "f_rand_cluster": med("f_rand_cluster"), "f_rand_position": med("f_rand_position"),
                    "seed_range_f_cluster": rng("f_cluster")})
    return out


def _classify(ci):
    if ci["ci_low"] > 0:
        return "positive"
    if ci["ci_high"] < 0:
        return "negative"
    return "indeterminate"


def run_validation(cfg, recs, out_dir):
    """recs are already seed-collapsed (one per doc,layer,head,C,budget)."""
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
            # THREE paired estimands, each a clustered-document bootstrap (reviewer #3)
            hc_by_doc, hp_by_doc, gpc_by_doc = (defaultdict(list) for _ in range(3))
            for r in sub:
                hc_by_doc[r["doc"]].append(r["f_cluster"] - r["f_rand_cluster"])       # H_C
                hp_by_doc[r["doc"]].append(r["f_position"] - r["f_rand_position"])      # H_P
                gpc_by_doc[r["doc"]].append(r["f_position"] - r["f_cluster"])           # G_PC
            H_C = _clustered_bootstrap_ci(hc_by_doc, docs, n_boot, bseed)
            H_P = _clustered_bootstrap_ci(hp_by_doc, docs, n_boot, bseed + 1)
            G_PC = _clustered_bootstrap_ci(gpc_by_doc, docs, n_boot, bseed + 2)
            status = _classify(H_C)  # cluster headroom drives the equivalence-margin decision
            delta = gamma * H_C["point"] if status == "positive" else None
            per_config[f"budget{frac}_C{C}"] = {
                "budget_frac": frac, "C": C,
                "H_C_cluster_vs_randcluster": {**H_C, "status": _classify(H_C)},
                "H_P_position_vs_randposition": {**H_P, "status": _classify(H_P)},
                "G_PC_position_vs_cluster": {**G_PC, "status": _classify(G_PC)},
                "cluster_headroom_status": status, "gamma": gamma, "delta": delta,
                "delta_exceeds_noise": bool(delta is not None and delta > noise_k * H_C["bootstrap_sd"]),
            }

    # Protocol §3.7 / §3.1: the interpretation must hold for >=2 of the 3 C values
    # (all C reported); decide PER BUDGET (reviewer #5), not all-six.
    per_budget = {}
    for frac in budgets:
        cs = [v for v in per_config.values() if v["budget_frac"] == frac]
        pos = [v for v in cs if v["cluster_headroom_status"] == "positive"]
        neg = [v for v in cs if v["cluster_headroom_status"] == "negative"]
        pos_noise = [v for v in pos if v["delta_exceeds_noise"]]
        per_budget[f"budget{frac}"] = {
            "budget_frac": frac, "n_C": len(cs),
            "positive_HC_C": sorted(v["C"] for v in pos),
            "negative_HC_C": sorted(v["C"] for v in neg),
            "interpretation_positive_2of3": bool(len(pos) >= 2),
            "interpretation_negative_2of3": bool(len(neg) >= 2),
            "delta_freezable_2of3": bool(len(pos_noise) >= 2),
        }
    delta_frozen = bool(all(v["delta_freezable_2of3"] for v in per_budget.values()))
    if all(v["interpretation_positive_2of3"] for v in per_budget.values()):
        overall = "positive_cluster_headroom_2of3_all_budgets"
    elif all(v["interpretation_negative_2of3"] for v in per_budget.values()):
        overall = "negative_cluster_headroom_2of3_all_budgets"
    else:
        overall = "mixed_across_budgets"

    record = {
        "gate": "G1-delta-validation", "protocol_version": "1.3", "split": "validation",
        "validated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "importance_key": cfg["importance_key"],
        "methodology": ("Per question: U_g(q)/U_none(q) (average-of-ratios); averaged over "
                        "questions within (doc,layer,head,C,seed); clustering seeds COLLAPSED "
                        "BY MEDIAN within (doc,layer,head,C,budget) with ranges; THREE "
                        "clustered-document bootstraps with percentile CIs: H_C=cluster-randcluster, "
                        "H_P=position-randposition, G_PC=position-cluster; delta=gamma*H_C frozen "
                        "only if H_C CI>0."),
        "gamma": gamma, "n_validation_docs": len(docs), "per_config": per_config,
        "per_budget_2of3": per_budget,
        "validation_complete": True, "delta_frozen": delta_frozen, "status": overall,
        "eval_authorized": delta_frozen,
        "config_hash": sha256_json(cfg), "capture_run": cfg["capture_run"],
        "provenance": cfg.get("_git_stamp", {"git_commit": _git_commit()}),
    }
    json.dump(record, open(os.path.join(out_dir, "g1_delta_validation.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "validation_utilities_seedcollapsed.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return record


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    mode = cfg["mode"]
    from ..utils.provenance import require_clean_tree, git_stamp
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty)   # canonical gate runs must be from a clean tree (reviewer #4)
    cfg["_git_stamp"] = git_stamp(allow_dirty)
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
    recs = _collapse_seeds(recs)   # seed-median collapse (protocol §3.1)

    if mode == "validation":
        record = run_validation(cfg, recs, out_dir)
        print(f"G1 δ-validation -> {out_dir}/g1_delta_validation.json  (importance={importance_key})")
        for k, v in record["per_config"].items():
            hc, hp, g = v["H_C_cluster_vs_randcluster"], v["H_P_position_vs_randposition"], v["G_PC_position_vs_cluster"]
            print(f"  {k}: H_C={hc['point']:+.4f}[{hc['ci_low']:+.4f},{hc['ci_high']:+.4f}]({hc['status']}) "
                  f"H_P={hp['point']:+.4f}[{hp['ci_low']:+.4f},{hp['ci_high']:+.4f}]({hp['status']}) "
                  f"G_PC={g['point']:+.4f}[{g['ci_low']:+.4f},{g['ci_high']:+.4f}]({g['status']})")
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
