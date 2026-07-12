"""Phase F.1 — SimBin bin-content audit: do the bins encode position or content?
Validation-only, CPU-only, offline (reconstructed pre-RoPE). No generation, no eval.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from transformers import AutoConfig

from ..capture.rope import RopeConfig
from ..analysis.keyspaces import key_spaces
from ..analysis.bin_content import (
    ami, ari, rel_position_bins, within_bin_position_stats, same_bin_vs_distance,
    within_bin_and_matched_cosine, token_type_enrichment,
)
from ..analysis.bin_interventions import intervention_labels
from ..simbin_style.hyperplanes import num_bits_for_length, make_hyperplanes, hash_codes
from ..simbin_style.bin_statistics import occupancy_stats
from ..groupings.random_matched import random_matched
from ..utils.hashing import sha256_json
from ..gates.g1 import _clustered_bootstrap_ci

INTERVENTIONS = ["I0_pre_rope", "I1_post_rope", "I2_centred_post_rope", "I3_permute_positions",
                 "I3_permute_positions_frozenmean", "I4_scale_positions", "I5_global_offset",
                 "content_perm", "content_perm_frozenmean"]


def _median(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.median(v)) if v else None


def _unit(doc_id, layer, head, post, cs, token_ids, rc, seeds, max_pos):
    spaces = key_spaces(post, cs, rc)
    pre = spaces["pre_raw"]
    post_raw = spaces["post_raw"]
    n, d = post_raw.shape
    abs_pos = np.arange(cs, cs + n)
    bits = num_bits_for_length(n, "primary")
    possible = 2 ** bits
    pos8 = rel_position_bins(n, 8)
    pos16 = rel_position_bins(n, 16)
    pos32 = rel_position_bins(n, 32)

    acc = defaultdict(list)
    curve_acc = []
    for sd in seeds:
        H = make_hyperplanes(d, bits, sd)
        lab = hash_codes(spaces["post_centered"], H)          # primary SimBin labels (I2)
        occ = np.bincount(lab)
        g_ne = int((occ > 0).sum())
        pos_m = rel_position_bins(n, max(2, g_ne))
        # position alignment
        acc["pos_ami_8"].append(ami(lab, pos8))
        acc["pos_ami_16"].append(ami(lab, pos16))
        acc["pos_ami_32"].append(ami(lab, pos32))
        acc["pos_ami_matched"].append(ami(lab, pos_m))
        acc["pos_ari_16"].append(ari(lab, pos16))
        for k, v in within_bin_position_stats(lab, n).items():
            acc[k].append(v)
        c = same_bin_vs_distance(lab, n, seed=sd)
        acc["overall_p_same"].append(c["overall_p_same"])
        curve_acc.append(c["p_same_bin"])
        # content (pre-RoPE)
        for k, v in within_bin_and_matched_cosine(lab, pre, n, seed=sd).items():
            acc[k].append(v)
        for k, v in token_type_enrichment(lab, token_ids, n, seed=sd).items():
            acc[k].append(v)
        # random-matched control
        rlab, _ = random_matched(occ, sd)
        acc["rand_pos_ami_16"].append(ami(rlab, pos16))
        acc["rand_semantic_gain"].append(within_bin_and_matched_cosine(rlab, pre, n, seed=sd)["semantic_gain"])
        # interventions
        labs, _ = intervention_labels(pre, post_raw, abs_pos, H, rc, sd, max_pos)
        for name in INTERVENTIONS:
            xl = labs.get(name)
            if xl is None:
                continue
            acc[f"stab_{name}"].append(ami(xl, labs["I2_centred_post_rope"]))
            acc[f"posami_{name}"].append(ami(xl, pos16))
            acc[f"semgain_{name}"].append(within_bin_and_matched_cosine(xl, pre, n, seed=sd)["semantic_gain"])
            acc[f"entropy_{name}"].append(occupancy_stats(xl, possible)["normalized_entropy"])

    rec = {"doc": doc_id, "layer": layer, "head": head, "n": int(n), "bits": int(bits),
           "nonempty_bins": int(g_ne)}
    for k, vals in acc.items():
        rec[k] = _median(vals)
    curve = np.nanmedian(np.array(curve_acc, dtype=np.float64), axis=0)
    rec["p_same_curve"] = [None if np.isnan(x) else float(x) for x in curve]
    return rec


def _agg(recs, key):
    docs = sorted({r["doc"] for r in recs})
    by_doc = defaultdict(list)
    for r in recs:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            by_doc[r["doc"]].append(v)
    d = [x for x in docs if by_doc[x]]
    return _clustered_bootstrap_ci(by_doc, d, 10000, 0) if d else {"point": None}


def _probe(tasks_by_lh, rc, seed=0, res=8, folds=4):
    """Held-out position predictability from bin identity (split by DOCUMENT)."""
    out = {}
    for (l, h), items in tasks_by_lh.items():
        X_docs, y_docs = [], []
        for (doc_id, post, cs) in items:
            spaces = key_spaces(post, cs, rc)
            n, d = spaces["post_raw"].shape
            H = make_hyperplanes(d, num_bits_for_length(n, "primary"), seed)
            lab = hash_codes(spaces["post_centered"], H)
            X_docs.append(lab)
            y_docs.append(rel_position_bins(n, res))
        docs_idx = np.arange(len(items))
        rng = np.random.default_rng(0)
        rng.shuffle(docs_idx)
        fold = np.array_split(docs_idx, folds)
        bal, mf1 = [], []
        maxbin = 1 << num_bits_for_length(int(np.median([len(x) for x in X_docs])), "primary")
        for f in range(folds):
            te = set(fold[f].tolist()); tr = [i for i in docs_idx if i not in te]
            Xtr = np.concatenate([np.eye(maxbin)[np.clip(X_docs[i], 0, maxbin - 1)] for i in tr])
            ytr = np.concatenate([y_docs[i] for i in tr])
            Xte = np.concatenate([np.eye(maxbin)[np.clip(X_docs[i], 0, maxbin - 1)] for i in fold[f]])
            yte = np.concatenate([y_docs[i] for i in fold[f]])
            clf = LogisticRegression(max_iter=200, C=1.0, multi_class="auto")
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            bal.append(balanced_accuracy_score(yte, pred))
            mf1.append(f1_score(yte, pred, average="macro"))
        out[f"L{l}H{h}"] = {"balanced_accuracy": float(np.mean(bal)), "macro_f1": float(np.mean(mf1)),
                            "chance": 1.0 / res}
    return out


def _decision(layer_recs) -> str:
    """Per-(layer,head) label from aggregated metrics."""
    pos_ami = _agg(layer_recs, "pos_ami_16")["point"] or 0.0
    stab_posperm = _agg(layer_recs, "stab_I3_permute_positions")["point"]
    stab_content = _agg(layer_recs, "stab_content_perm")["point"]
    semgain = _agg(layer_recs, "semantic_gain")
    rand_semgain = _agg(layer_recs, "rand_semantic_gain")["point"] or 0.0
    sg = semgain["point"] or 0.0
    sg_lo = semgain.get("ci_low", 0.0) or 0.0
    content_beyond = (sg - rand_semgain) if sg is not None else 0.0
    pos_perm_drop = 1.0 - (stab_posperm if stab_posperm is not None else 1.0)
    content_perm_drop = 1.0 - (stab_content if stab_content is not None else 1.0)
    strong_pos = (pos_ami > 0.15) or (pos_perm_drop > 0.3)
    strong_content = (sg_lo > 0.0) and (content_beyond > 0.02) and (content_perm_drop > pos_perm_drop)
    if strong_pos and strong_content:
        return "MIXED"
    if strong_pos:
        return "POSITION-DOMINANT"
    if strong_content:
        return "CONTENT-DOMINANT"
    return "UNRESOLVED"


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    from ..utils.provenance import require_clean_tree, git_stamp
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty)
    stamp = git_stamp(allow_dirty)
    assert cfg.get("mode", "validation") == "validation", "bin-content audit is validation-only"

    capture_run = cfg["capture_run"]
    summary = json.load(open(os.path.join(capture_run, "summary.json")))
    assert {c["split"] for c in summary["captured"]} == {"validation"}
    docs_meta = [c for c in summary["captured"] if c["split"] == "validation"]
    mcfg = AutoConfig.from_pretrained(cfg["model"]["id"], revision=cfg["model"]["revision"])
    rc = RopeConfig.from_model_config(mcfg)
    max_pos = int(getattr(mcfg, "max_position_embeddings", 131072))
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    seeds = cfg.get("hyperplane_seeds", [0, 1, 2])

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_dir, exist_ok=True)

    tasks = []
    probe_items = defaultdict(list)
    for c in docs_meta:
        meta = json.load(open(os.path.join(c["dir"], "metadata.json")))
        cs = meta["context_token_start"]
        t = load_file(os.path.join(c["dir"], "g1.safetensors"))
        tok_ids = t["context_token_ids"].numpy()
        for l in layers:
            for h in heads:
                post = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
                tasks.append((c["document_id"], l, h, post, cs, tok_ids))
                probe_items[(l, h)].append((c["document_id"], post, cs))

    recs = Parallel(n_jobs=cfg.get("n_jobs", 20), backend="loky")(
        delayed(_unit)(doc, l, h, post, cs, tok, rc, seeds, max_pos)
        for (doc, l, h, post, cs, tok) in tasks)

    probe = _probe(probe_items, rc)

    metrics = ["pos_ami_8", "pos_ami_16", "pos_ami_32", "pos_ami_matched", "pos_ari_16",
               "norm_position_variance", "position_90_span", "max_contiguous_run", "overall_p_same",
               "within_bin_cosine", "pos_occ_matched_cosine", "semantic_gain",
               "same_bin_same_token_rate", "random_same_token_rate",
               "rand_pos_ami_16", "rand_semantic_gain"]
    interv_metrics = ([f"stab_{i}" for i in INTERVENTIONS] + [f"posami_{i}" for i in INTERVENTIONS]
                      + [f"semgain_{i}" for i in INTERVENTIONS] + [f"entropy_{i}" for i in INTERVENTIONS])

    overall = {k: _agg(recs, k) for k in metrics + interv_metrics}
    by_layer = {}
    labels_lh = {}
    for l in layers:
        lrecs = [r for r in recs if r["layer"] == l]
        by_layer[str(l)] = {k: _agg(lrecs, k) for k in metrics + [f"stab_{i}" for i in INTERVENTIONS]}
    for l in layers:
        for h in heads:
            lh = [r for r in recs if r["layer"] == l and r["head"] == h]
            labels_lh[f"L{l}H{h}"] = _decision(lh)
    # representative periodic curve per layer (median over that layer's units)
    curves = {}
    for l in layers:
        cs_arr = np.array([r["p_same_curve"] for r in recs if r["layer"] == l], dtype=np.float64)
        curves[str(l)] = np.nanmedian(cs_arr, axis=0).tolist()

    out = {
        "phase": "F.1-bin-content-audit", "protocol_version": "1.3", "split": "validation",
        "mode": "validation", "eval_scored": False, "generation": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_run": capture_run, "n_docs": len({r["doc"] for r in recs}),
        "layers": layers, "kv_heads": heads, "hyperplane_seeds": seeds,
        "interventions": INTERVENTIONS, "overall": overall, "by_layer": by_layer,
        "probe_position_predictability": probe, "decision_labels": labels_lh,
        "p_same_curve_by_layer": curves,
        "config_hash": sha256_json(cfg), "provenance": stamp,
    }
    with open(os.path.join(out_dir, "bin_content_raw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(out, open(os.path.join(out_dir, "bin_content_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "capture_run": capture_run, **stamp, "config_hash": out["config_hash"]},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    print(f"Phase F.1 bin-content audit -> {out_dir}")
    print(f"  overall pos_ami_16 = {overall['pos_ami_16']['point']:+.3f}  "
          f"semantic_gain = {overall['semantic_gain']['point']:+.4f}  "
          f"(rand {overall['rand_semantic_gain']['point']:+.4f})")
    print(f"  stab I3(pos-perm)={overall['stab_I3_permute_positions']['point']:.3f}  "
          f"content_perm={overall['stab_content_perm']['point']:.3f}  "
          f"I5(offset self-test)={overall['stab_I5_global_offset']['point']:.3f}")
    from collections import Counter
    print("  decision labels:", dict(Counter(labels_lh.values())))
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="Phase F.1 SimBin bin-content audit (validation-only).")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
