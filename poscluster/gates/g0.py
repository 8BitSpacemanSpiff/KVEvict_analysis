"""G0 geometry-gate analysis and decision (protocol §2.4–§2.7, handoff §12).

Implements the frozen gate EXACTLY:

Conditions per captured pre-RoPE key set (§2.4):
  - pre-RoPE (no rotation)
  - real post-RoPE (original positions)
  - synthetic permutation  (RoPE at within-doc permuted positions p')
  - synthetic scaling      (RoPE at p' = 2p)
Synthetic AMI is computed against the *assigned* positions p' (§2.4.3). The
global-offset control (§2.4.4) is an E0 self-test and never enters the gate.

Analysis roles (§2.5): re-fit clustering after rotation is PRIMARY (used for AMI);
fixed-centroid reassignment is a reported DIAGNOSTIC only.

Per-pair reductions (§2.7, frozen):
  Δ_lh       = median over {d, C, s}      of (AMI_post − AMI_pre)
  Δ_synth_lh = median over {d, C, s, m}   of (AMI_synth_m − AMI_pre),  m∈{perm,scaling}

Gate (all required):
  P1  #{(l,h): Δ_lh > 0} ≥ 14 of 20
  P2  clustered-document bootstrap 95% CI of the aggregate median Δ lies above 0
  P3  among P={Δ_lh>0}, #{Δ_synth_lh>0}/|P| ≥ 0.70
  P4  #{l: median_h(Δ_lh) > 0} ≥ 4 of 5

Refuses to run without a passing E0 report and a FROZEN protocol.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid oversubscription under joblib

import argparse
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import torch
import yaml
from joblib import Parallel, delayed
from safetensors.torch import load_file

from ..capture.rope import RopeConfig, apply_rope
from ..clustering.spherical_kmeans import spherical_kmeans, assign_to_centroids
from ..interventions.permutation import permute_positions
from ..interventions.position_labels import relative_bins
from ..interventions.scaling import scale_positions
from ..metrics.clustering_metrics import ami
from ..statistics.bootstrap import clustered_document_bootstrap
from ..utils.hashing import sha256_file, sha256_json


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def _process_doc(cap_dir, doc_id, layers, heads, C_list, seeds, R_bins,
                 rope_theta, rope_scaling, head_dim, perm_seed, max_position):
    """Worker: return AMI records + reassignment diagnostic for one document."""
    t = load_file(os.path.join(cap_dir, "keys.safetensors"))
    positions = t["position_ids"].numpy()
    seq = len(positions)
    rc = RopeConfig(head_dim=head_dim, rope_theta=rope_theta, rope_scaling=rope_scaling or None)

    ordinal_bins = relative_bins(positions, R=R_bins)               # pre/post labels
    perm = permute_positions(positions, perm_seed)
    scale = scale_positions(positions, 2, max_position)
    perm_bins = relative_bins(perm["new_positions"], R=R_bins)
    scale_bins = relative_bins(scale["new_positions"], R=R_bins)
    perm_pos = torch.as_tensor(perm["new_positions"], dtype=torch.float32)
    scale_pos = torch.as_tensor(scale["new_positions"], dtype=torch.float32)

    recs = []
    reassign = []
    for l in layers:
        for h in heads:
            pre_bf = t[f"layer_{l:02d}/head_{h:02d}/pre_rope"]        # bf16
            post = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
            pre = pre_bf.float().numpy()
            # synthetic rotations via bf16 path then cast fp32 for analysis (Gate C)
            synth_perm = apply_rope(pre_bf, perm_pos, rc).float().numpy()
            synth_scale = apply_rope(pre_bf, scale_pos, rc).float().numpy()
            for C in C_list:
                for s in seeds:
                    a_pre = ami(spherical_kmeans(pre, C, s).labels, ordinal_bins)
                    post_res = spherical_kmeans(post, C, s)
                    a_post = ami(post_res.labels, ordinal_bins)
                    a_perm = ami(spherical_kmeans(synth_perm, C, s).labels, perm_bins)
                    a_scale = ami(spherical_kmeans(synth_scale, C, s).labels, scale_bins)
                    recs.append({"doc": doc_id, "layer": l, "head": h, "C": C, "seed": s,
                                 "ami_pre": a_pre, "ami_post": a_post,
                                 "ami_synth_perm": a_perm, "ami_synth_scale": a_scale})
                    # fixed-centroid reassignment diagnostic (§2.5): centroids on real
                    # post; move same keys to permuted positions; measure label change.
                    labels_real = post_res.labels
                    labels_moved = assign_to_centroids(synth_perm, post_res.centroids)
                    reassign.append({"layer": l, "head": h, "C": C, "seed": s,
                                     "rate": float(np.mean(labels_real != labels_moved))})
    return recs, reassign


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    config_hash = sha256_json(cfg)

    # guards: FROZEN protocol + passing E0
    protocol_text = open(cfg["provenance"]["protocol_file"]).read()
    if not ("**Status:** FROZEN" in protocol_text or "Status: FROZEN" in protocol_text):
        raise SystemExit("Protocol is not FROZEN; refusing G0 analysis.")
    e0 = json.load(open(cfg["provenance"]["e0_report"]))
    if not e0.get("all_passed"):
        raise SystemExit("E0 report not all_passed; refusing G0 analysis (handoff §11).")
    e0_hash = e0.get("report_hash") or sha256_json(e0)

    capture_run = cfg["capture_run"]
    summary = json.load(open(os.path.join(capture_run, "summary.json")))
    cap_prov = json.load(open(os.path.join(capture_run, "provenance.json")))
    docs = summary["captured"]
    layers = cfg["capture"]["layers"]
    heads = cfg["capture"]["kv_heads"]
    C_list = cfg["clustering"]["cluster_counts"]
    seeds = cfg["clustering"]["seeds"]
    R_bins = cfg["position_labels"]["bins"]
    perm_seed = cfg["interventions"]["permutation_seed"]

    # read model rope config from any doc metadata
    md0 = json.load(open(os.path.join(docs[0]["dir"], "metadata.json")))
    rope_theta, rope_scaling, head_dim = md0["rope_theta"], md0["rope_scaling"], md0["head_dim"]
    max_position = cfg.get("max_position_embeddings", 131072)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_dir, exist_ok=True)

    results = Parallel(n_jobs=cfg.get("n_jobs", 20), backend="loky")(
        delayed(_process_doc)(
            d["dir"], d["document_id"], layers, heads, C_list, seeds, R_bins,
            rope_theta, rope_scaling, head_dim, perm_seed, max_position)
        for d in docs
    )
    all_recs = [r for recs, _ in results for r in recs]
    all_reassign = [r for _, rr in results for r in rr]

    with open(os.path.join(out_dir, "metrics.jsonl"), "w") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")

    # ---- per-pair reductions ----
    pairs = [(l, h) for l in layers for h in heads]
    doc_ids = [d["document_id"] for d in docs]
    # diffs_by_pair_doc[pair][doc] = array of (ami_post - ami_pre) over C,s
    post_pre = defaultdict(lambda: defaultdict(list))
    synth_diffs = defaultdict(list)   # pair -> pooled (ami_synth_m - ami_pre) over d,C,s,m
    for r in all_recs:
        p = (r["layer"], r["head"])
        post_pre[p][r["doc"]].append(r["ami_post"] - r["ami_pre"])
        synth_diffs[p].append(r["ami_synth_perm"] - r["ami_pre"])
        synth_diffs[p].append(r["ami_synth_scale"] - r["ami_pre"])
    post_pre = {p: {d: np.array(v) for d, v in dd.items()} for p, dd in post_pre.items()}

    delta_lh = {p: float(np.median(np.concatenate([post_pre[p][d] for d in doc_ids]))) for p in pairs}
    delta_synth_lh = {p: float(np.median(synth_diffs[p])) for p in pairs}

    # ---- P1 ----
    positive = [p for p in pairs if delta_lh[p] > 0]
    p1_obs = len(positive)
    p1 = {"observed": p1_obs, "required": 14, "passed": p1_obs >= 14}

    # ---- P2 clustered document bootstrap ----
    boot = clustered_document_bootstrap(
        post_pre, pairs, doc_ids,
        n_replicates=cfg["statistics"]["bootstrap_replicates"],
        seed=cfg["statistics"].get("bootstrap_seed", 0))
    p2 = {"ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
          "point_aggregate_median": boot["point_aggregate_median"],
          "passed": boot["above_zero"]}

    # ---- P3 ----
    if positive:
        synth_pos = sum(1 for p in positive if delta_synth_lh[p] > 0)
        frac = synth_pos / len(positive)
    else:
        synth_pos, frac = 0, 0.0
    p3 = {"observed_fraction": frac, "required": 0.70, "positive_set_size": len(positive),
          "synth_positive_in_set": synth_pos, "passed": frac >= 0.70}

    # ---- P4 layer coverage ----
    pos_layers = 0
    layer_medians = {}
    for l in layers:
        med = float(np.median([delta_lh[(l, h)] for h in heads]))
        layer_medians[l] = med
        if med > 0:
            pos_layers += 1
    p4 = {"positive_layers": pos_layers, "required": 4, "of": len(layers),
          "layer_medians": layer_medians, "passed": pos_layers >= 4}

    overall = p1["passed"] and p2["passed"] and p3["passed"] and p4["passed"]

    # reassignment diagnostic aggregate (reported)
    reassign_by_pair = defaultdict(list)
    for r in all_reassign:
        reassign_by_pair[(r["layer"], r["head"])].append(r["rate"])
    reassign_mean = {f"{l}_{h}": float(np.mean(reassign_by_pair[(l, h)])) for l, h in pairs}

    decision = {
        "gate": "G0",
        "protocol_version": "1.3",
        "protocol_status": "FROZEN",
        "run_id": run_id,
        "p1": p1, "p2": p2, "p3": p3, "p4": p4,
        "overall_passed": overall,
        "n_documents": len(docs),
        "n_pairs": len(pairs),
        "delta_lh": {f"{l}_{h}": delta_lh[(l, h)] for l, h in pairs},
        "delta_synth_lh": {f"{l}_{h}": delta_synth_lh[(l, h)] for l, h in pairs},
        "reassignment_rate_mean": reassign_mean,
        "config_hash": config_hash,
        "git_commit": _git_commit(),
        "e0_report_hash": e0_hash,
        "capture_run": capture_run,
        "capture_provenance": {"data_manifest_hash": cap_prov["data_manifest_hash"],
                               "protocol_frozen": cap_prov["protocol_frozen"],
                               "model_revision": cap_prov["model_revision"]},
    }
    json.dump(decision, open(os.path.join(out_dir, "g0_decision.json"), "w"), indent=2)

    # ---- Table G0-1 / G0-2 ----
    _write_tables(out_dir, all_recs, delta_lh, delta_synth_lh, reassign_by_pair, decision, C_list, seeds, doc_ids)

    print(f"G0 analysis -> {out_dir}/g0_decision.json")
    for k in ("p1", "p2", "p3", "p4"):
        print(f"  {k.upper()}: {decision[k]}")
    print(f"  OVERALL PASSED: {overall}")
    return decision


def _write_tables(out_dir, recs, delta_lh, delta_synth_lh, reassign_by_pair, decision, C_list, seeds, doc_ids):
    import csv
    # G0-1: per layer/head/C summary (median over docs,seeds of AMIs + deltas)
    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(list))
    for r in recs:
        key = (r["layer"], r["head"], r["C"])
        agg[key]["pre"].append(r["ami_pre"])
        agg[key]["post"].append(r["ami_post"])
        agg[key]["dsy"].append(((r["ami_synth_perm"] - r["ami_pre"]) + (r["ami_synth_scale"] - r["ami_pre"])) / 2)
    with open(os.path.join(out_dir, "table_g0_1.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "kv_head", "C", "pre_ami", "post_ami", "delta_ami",
                    "synthetic_delta_ami", "reassignment_rate"])
        for (l, h, C), d in sorted(agg.items()):
            pre_m = float(np.median(d["pre"])); post_m = float(np.median(d["post"]))
            w.writerow([l, h, C, round(pre_m, 5), round(post_m, 5), round(post_m - pre_m, 5),
                        round(float(np.median(d["dsy"])), 5),
                        round(float(np.mean(reassign_by_pair[(l, h)])), 5)])
    # G0-2: gate summary
    with open(os.path.join(out_dir, "table_g0_2.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["criterion", "required", "observed", "passed"])
        w.writerow(["P1_positive_pairs", "≥14 of 20", decision["p1"]["observed"], decision["p1"]["passed"]])
        w.writerow(["P2_bootstrap_ci_low", ">0", round(decision["p2"]["ci_low"], 5), decision["p2"]["passed"]])
        w.writerow(["P3_synth_reproduction", "≥0.70", round(decision["p3"]["observed_fraction"], 4), decision["p3"]["passed"]])
        w.writerow(["P4_layer_coverage", "≥4 of 5", decision["p4"]["positive_layers"], decision["p4"]["passed"]])
        w.writerow(["OVERALL", "all", decision["overall_passed"], decision["overall_passed"]])


def main():
    ap = argparse.ArgumentParser(description="G0 geometry-gate analysis + decision.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
