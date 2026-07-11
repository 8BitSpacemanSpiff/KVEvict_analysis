"""SUPPLEMENTARY (non-gating) cluster-count sensitivity for G0.

Motivation: LSH/IVF-style systems use C ~= sqrt(N). This checks whether the G0
positional-clustering effect (post-RoPE ΔAMI > 0) persists at large,
deployment-relevant cluster counts, not just the frozen gate's C∈{8,16,32}.

- Reuses the frozen G0 captures (no recapture) and the gate's already-computed
  pre/post AMI for C∈{8,16,32} (results/g0_analysis/<run>/metrics.jsonl);
  only C∈{64,128} are computed fresh.
- Position bins fixed at R=16 for comparability with the gate (so AMI is
  many-clusters-per-bin at large C — reported honestly).
- sqrt(T): 4k docs -> round(sqrt(4096))=64; 16k docs -> round(sqrt(16384))=128.
- Does NOT touch the frozen G0 gate decision (P1-P4). Reported per stratum.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import glob
import json
from collections import defaultdict

import numpy as np
from joblib import Parallel, delayed
from safetensors.torch import load_file

from poscluster.clustering.spherical_kmeans import spherical_kmeans
from poscluster.interventions.position_labels import relative_bins
from poscluster.metrics.clustering_metrics import ami

CAPTURE_RUN = "results/g0/20260711T162724Z"
GATE_RUN = sorted(glob.glob("results/g0_analysis/*/"))[-1].rstrip("/")
NEW_C = [64, 128]
SEEDS = [101, 202, 303]
LAYERS = [2, 8, 15, 22, 29]
HEADS = [0, 2, 4, 6]
R = 16
OUT = "results/g0_supplementary"


def sqrt_c(seq_len: int) -> int:
    return int(round(seq_len ** 0.5))


def worker(doc_dir, doc_id):
    t = load_file(os.path.join(doc_dir, "keys.safetensors"))
    positions = t["position_ids"].numpy()
    bins = relative_bins(positions, R=R)
    recs = []
    for l in LAYERS:
        for h in HEADS:
            pre = t[f"layer_{l:02d}/head_{h:02d}/pre_rope"].float().numpy()
            post = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
            for C in NEW_C:
                for s in SEEDS:
                    a_pre = ami(spherical_kmeans(pre, C, s).labels, bins)
                    a_post = ami(spherical_kmeans(post, C, s).labels, bins)
                    recs.append({"doc": doc_id, "layer": l, "head": h, "C": C, "seed": s,
                                 "ami_pre": a_pre, "ami_post": a_post})
    return recs


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = json.load(open(os.path.join(CAPTURE_RUN, "summary.json")))
    stratum = {d["document_id"]: d["stratum"] for d in summary["captured"]}
    seqlen = {"4k": 4096, "16k": 16384}

    # existing {8,16,32} from the gate metrics
    recs = []
    for line in open(os.path.join(GATE_RUN, "metrics.jsonl")):
        r = json.loads(line)
        recs.append({"doc": r["doc"], "layer": r["layer"], "head": r["head"],
                     "C": r["C"], "seed": r["seed"], "ami_pre": r["ami_pre"], "ami_post": r["ami_post"]})

    # new {64,128}
    new = Parallel(n_jobs=20, backend="loky")(
        delayed(worker)(d["dir"], d["document_id"]) for d in summary["captured"])
    for chunk in new:
        recs.extend(chunk)

    with open(os.path.join(OUT, "c_sweep_metrics.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    # aggregate: per (stratum, C) -> median ΔAMI + #positive pairs (of 20)
    # delta per (doc,l,h,C,seed)
    all_C = [8, 16, 32, 64, 128]
    rows = []
    for strat in ("4k", "16k"):
        sqrtc = sqrt_c(seqlen[strat])
        for C in all_C:
            deltas = []
            per_pair = defaultdict(list)
            for r in recs:
                if r["C"] != C or stratum[r["doc"]] != strat:
                    continue
                d = r["ami_post"] - r["ami_pre"]
                deltas.append(d)
                per_pair[(r["layer"], r["head"])].append(d)
            if not deltas:
                continue
            pair_meds = {p: float(np.median(v)) for p, v in per_pair.items()}
            n_pos = sum(1 for v in pair_meds.values() if v > 0)
            rows.append({
                "stratum": strat, "C": C, "is_sqrtT": (C == sqrtc),
                "median_delta_ami": round(float(np.median(deltas)), 4),
                "positive_pairs_of_20": n_pos,
                "min_pair_median": round(min(pair_meds.values()), 4),
                "max_pair_median": round(max(pair_meds.values()), 4),
            })

    with open(os.path.join(OUT, "c_sweep_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"{'stratum':>7} {'C':>4} {'sqrtT':>6} {'medΔAMI':>9} {'pos/20':>7} {'[min,max pair med]':>22}")
    for r in rows:
        tag = " <-sqrtT" if r["is_sqrtT"] else ""
        print(f"{r['stratum']:>7} {r['C']:>4} {str(r['is_sqrtT']):>6} {r['median_delta_ami']:>9} "
              f"{r['positive_pairs_of_20']:>4}/20 [{r['min_pair_median']:>7},{r['max_pair_median']:>7}]{tag}")
    print(f"\nwrote {OUT}/c_sweep_table.csv  (gate decision UNCHANGED; supplementary)")


if __name__ == "__main__":
    main()
