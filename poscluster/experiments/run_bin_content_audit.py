"""Phase F.1 — SimBin bin-content audit: do the bins encode position or content?
Validation-only, CPU-only, offline (reconstructed pre-RoPE). No generation, no eval.

Corrected per F.1 review: each intervention's semantic gain is evaluated against its
EFFECTIVE pre-RoPE keys; content_perm reports both content-following and
original-content gain; a paired delta_PC contrast drives the dominance label; the
position probe runs per length stratum with a random-label baseline.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict, Counter
from datetime import datetime, timezone

import numpy as np
import yaml
from joblib import Parallel, delayed
from safetensors.torch import load_file
from sklearn.metrics import balanced_accuracy_score, f1_score
from transformers import AutoConfig

from ..capture.rope import RopeConfig
from ..analysis.keyspaces import key_spaces
from ..analysis.bin_content import (
    ami, ari, rel_position_bins, within_bin_position_stats, same_bin_vs_distance,
    within_bin_and_matched_cosine, token_type_enrichment,
)
from ..analysis.bin_interventions import intervention_variants
from ..interventions.position_labels import relative_bins
from ..simbin_style.hyperplanes import num_bits_for_length, make_hyperplanes, hash_codes
from ..simbin_style.bin_statistics import occupancy_stats
from ..groupings.random_matched import random_matched
from ..utils.hashing import sha256_json
from ..gates.g1 import _clustered_bootstrap_ci

INTERVENTIONS = ["I0_pre_rope", "I1_post_rope", "I2_centred_post_rope", "I3_permute_positions",
                 "I4_scale_positions", "I5_global_offset", "content_perm"]
CONTENT_KEYS = ["within_bin_cosine", "position_distance_matched_cosine", "joint_position_matched_cosine",
                "semantic_gain_distance", "semantic_gain_joint_pairweighted", "semantic_gain_joint_equalbin"]
TOKEN_KEYS = ["same_bin_same_token_rate", "global_random_same_token_rate",
              "joint_position_matched_same_token_rate"]
POS_KEYS = ["pos_ami_8", "pos_ami_16", "pos_ami_32", "pos_ami_matched", "pos_ari_16",
            "norm_position_variance", "position_90_span", "max_contiguous_run", "overall_p_same"]
SG = "semantic_gain_joint_pairweighted"   # primary semantic residual (strongest control)
DELTA_TAU = 0.05                          # predeclared practical threshold on delta_PC


def _median(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.median(v)) if v else None


def _unit(doc_id, layer, head, post, cs, token_ids, rc, seeds, max_pos, stratum):
    spaces = key_spaces(post, cs, rc)
    pre, post_raw = spaces["pre_raw"], spaces["post_raw"]
    n, d = post_raw.shape
    abs_pos = np.arange(cs, cs + n)
    bits = num_bits_for_length(n, "primary"); possible = 2 ** bits
    pos8, pos16, pos32 = rel_position_bins(n, 8), rel_position_bins(n, 16), rel_position_bins(n, 32)
    acc = defaultdict(list); curve_acc = []
    for sd in seeds:
        H = make_hyperplanes(d, bits, sd)
        V = intervention_variants(pre, post_raw, abs_pos, H, rc, sd, max_pos)
        lab = V["I2_centred_post_rope"]["labels"]
        occ = np.bincount(lab); g_ne = int((occ > 0).sum())
        acc["pos_ami_8"].append(ami(lab, pos8)); acc["pos_ami_16"].append(ami(lab, pos16))
        acc["pos_ami_32"].append(ami(lab, pos32))
        acc["pos_ami_matched"].append(ami(lab, rel_position_bins(n, max(2, g_ne))))
        acc["pos_ari_16"].append(ari(lab, pos16))
        for k, v in within_bin_position_stats(lab, n).items():
            acc[k].append(v)
        c = same_bin_vs_distance(lab, n, seed=sd)
        acc["overall_p_same"].append(c["overall_p_same"]); curve_acc.append(c["p_same_bin"])
        for k, v in within_bin_and_matched_cosine(lab, pre, n, seed=sd).items():
            acc[k].append(v)
        for k, v in token_type_enrichment(lab, token_ids, n, seed=sd).items():
            acc[k].append(v)
        rlab, _ = random_matched(occ, sd)
        acc["rand_pos_ami_16"].append(ami(rlab, pos16))
        acc["rand_semantic_gain"].append(within_bin_and_matched_cosine(rlab, pre, n, seed=sd)[SG])
        # interventions — semantic gain vs EFFECTIVE keys; position AMI vs orig + effective
        for name, var in V.items():
            if var is None:
                continue
            xl = var["labels"]
            acc[f"stab_{name}"].append(ami(xl, lab))
            acc[f"posami_orig_{name}"].append(ami(xl, pos16))
            acc[f"posami_eff_{name}"].append(ami(xl, relative_bins(var["eff_pos"], 16)))
            acc[f"semgain_{name}"].append(within_bin_and_matched_cosine(xl, var["eff_pre"], n, seed=sd)[SG])
            acc[f"entropy_{name}"].append(occupancy_stats(xl, possible)["normalized_entropy"])
        # content_perm: content-following (eff_pre) vs original-content (pre)  [review #1]
        cp = V["content_perm"]
        acc["semgain_cp_following"].append(within_bin_and_matched_cosine(cp["labels"], cp["eff_pre"], n, seed=sd)[SG])
        acc["semgain_cp_originalcontent"].append(within_bin_and_matched_cosine(cp["labels"], pre, n, seed=sd)[SG])
        # paired contrast: AMI(content_perm, I2) - AMI(position_perm, I2)  [review #5]
        acc["delta_PC"].append(ami(cp["labels"], lab) - ami(V["I3_permute_positions"]["labels"], lab))
    rec = {"doc": doc_id, "layer": layer, "head": head, "n": int(n), "bits": int(bits),
           "nonempty_bins": int(g_ne), "stratum": stratum}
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


def _probe(items_by_key, rc, res=8, folds=4):
    """Position predictability from bin identity, split by DOCUMENT, run PER STRATUM
    (consistent num_bits) with a random-label (occupancy-preserving) baseline.

    Lightweight probe: a per-bin majority-position classifier (learned on train docs,
    applied to test docs). For one-hot bin features this is the argmax of the same
    per-bin class distribution a multinomial logistic regression would learn, at O(n)
    cost instead of fitting a dense 2^bits-wide model."""
    out = {}
    for key, items in items_by_key.items():
        if len(items) < folds:
            continue
        X, y = [], []
        for (doc_id, post, cs) in items:
            spaces = key_spaces(post, cs, rc)
            n, d = spaces["post_raw"].shape
            H = make_hyperplanes(d, num_bits_for_length(n, "primary"), 0)
            X.append(hash_codes(spaces["post_centered"], H)); y.append(rel_position_bins(n, res))
        maxbin = int(max(x.max() for x in X)) + 1
        idx = np.arange(len(items)); np.random.default_rng(0).shuffle(idx)
        fold = np.array_split(idx, folds)

        def run_cv(label_lists):
            bal, mf1 = [], []
            for f in range(folds):
                te = set(fold[f].tolist()); tr = [i for i in idx if i not in te]
                Xtr = np.concatenate([label_lists[i] for i in tr]); ytr = np.concatenate([y[i] for i in tr])
                Xte = np.concatenate([label_lists[i] for i in fold[f]]); yte = np.concatenate([y[i] for i in fold[f]])
                gm = int(np.bincount(ytr, minlength=res).argmax())
                maj = np.full(maxbin, gm, dtype=np.int64)          # unseen bins -> global majority
                for b in np.unique(Xtr):
                    maj[b] = int(np.bincount(ytr[Xtr == b], minlength=res).argmax())
                pred = maj[np.clip(Xte, 0, maxbin - 1)]
                bal.append(balanced_accuracy_score(yte, pred)); mf1.append(f1_score(yte, pred, average="macro"))
            return float(np.mean(bal)), float(np.mean(mf1))
        ba, mf = run_cv(X)
        rng = np.random.default_rng(1)
        Xshuf = [x.copy() for x in X]
        for x in Xshuf:
            rng.shuffle(x)                          # occupancy-preserving label shuffle
        ba_rand, _ = run_cv(Xshuf)
        st, l, h = key
        out[f"{st}_L{l}H{h}"] = {"balanced_accuracy": ba, "macro_f1": mf, "chance": 1.0 / res,
                                 "random_label_balanced_accuracy": ba_rand}
    return out


def _decision(lh_recs) -> dict:
    """Dominance label from the paired delta_PC CI + practical threshold (review #6);
    semantic residual magnitude reported as a SEPARATE axis."""
    dpc = _agg(lh_recs, "delta_PC")
    sg = _agg(lh_recs, SG)                          # I2 within-bin content residual
    cp_follow = _agg(lh_recs, "semgain_cp_following")
    lo, hi, pt = dpc.get("ci_low"), dpc.get("ci_high"), dpc.get("point")
    if lo is None:
        label = "UNRESOLVED"
    elif lo > DELTA_TAU:
        label = "POSITION-DOMINANT"      # position permutation clearly more disruptive
    elif hi < -DELTA_TAU:
        label = "CONTENT-DOMINANT"
    elif lo > 0 or hi < 0:
        label = "MIXED"                  # sign resolved but below practical threshold
    else:
        label = "UNRESOLVED"             # CI straddles 0
    resid = "present" if (sg.get("ci_low") is not None and sg["ci_low"] > 0) else "absent/uncertain"
    return {"label": label, "delta_PC": dpc, "semantic_residual": sg,
            "content_following_gain": cp_follow, "content_residual_axis": resid}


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

    tasks, probe_items = [], defaultdict(list)
    for c in docs_meta:
        meta = json.load(open(os.path.join(c["dir"], "metadata.json")))
        cs = meta["context_token_start"]; stratum = meta.get("stratum", c.get("stratum", "?"))
        t = load_file(os.path.join(c["dir"], "g1.safetensors"))
        tok_ids = t["context_token_ids"].numpy()
        for l in layers:
            for h in heads:
                post = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
                tasks.append((c["document_id"], l, h, post, cs, tok_ids, stratum))
                probe_items[(stratum, l, h)].append((c["document_id"], post, cs))

    recs = Parallel(n_jobs=cfg.get("n_jobs", 20), backend="loky")(
        delayed(_unit)(doc, l, h, post, cs, tok, rc, seeds, max_pos, st)
        for (doc, l, h, post, cs, tok, st) in tasks)
    probe = _probe(probe_items, rc)

    metrics = POS_KEYS + CONTENT_KEYS + TOKEN_KEYS + ["rand_pos_ami_16", "rand_semantic_gain",
                                                      "delta_PC", "semgain_cp_following",
                                                      "semgain_cp_originalcontent"]
    iv = ([f"stab_{i}" for i in INTERVENTIONS] + [f"posami_orig_{i}" for i in INTERVENTIONS]
          + [f"posami_eff_{i}" for i in INTERVENTIONS] + [f"semgain_{i}" for i in INTERVENTIONS])
    overall = {k: _agg(recs, k) for k in metrics + iv}
    by_layer = {str(l): {k: _agg([r for r in recs if r["layer"] == l], k)
                         for k in metrics + [f"stab_{i}" for i in INTERVENTIONS]} for l in layers}
    labels_lh = {f"L{l}H{h}": _decision([r for r in recs if r["layer"] == l and r["head"] == h])
                 for l in layers for h in heads}
    curves = {str(l): np.nanmedian(np.array([r["p_same_curve"] for r in recs if r["layer"] == l],
                                            dtype=np.float64), axis=0).tolist() for l in layers}

    out = {
        "phase": "F.1-bin-content-audit-v2", "protocol_version": "1.3", "split": "validation",
        "mode": "validation", "eval_scored": False, "generation": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_run": capture_run, "n_docs": len({r["doc"] for r in recs}),
        "layers": layers, "kv_heads": heads, "hyperplane_seeds": seeds, "delta_tau": DELTA_TAU,
        "interventions": INTERVENTIONS, "overall": overall, "by_layer": by_layer,
        "probe_position_predictability": probe, "decision_labels": labels_lh,
        "p_same_curve_by_layer": curves, "config_hash": sha256_json(cfg), "provenance": stamp,
    }
    with open(os.path.join(out_dir, "bin_content_raw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(out, open(os.path.join(out_dir, "bin_content_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "capture_run": capture_run, **stamp, "config_hash": out["config_hash"]},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    print(f"Phase F.1 (v2) -> {out_dir}")
    print(f"  delta_PC = {overall['delta_PC']['point']:+.4f} "
          f"[{overall['delta_PC']['ci_low']:+.4f},{overall['delta_PC']['ci_high']:+.4f}]  "
          f"(>0 => position more disruptive)")
    print(f"  semantic_gain(joint) = {overall[SG]['point']:+.4f}  rand {overall['rand_semantic_gain']['point']:+.4f}")
    print(f"  content_perm following={overall['semgain_cp_following']['point']:+.4f}  "
          f"original-content={overall['semgain_cp_originalcontent']['point']:+.4f}")
    print("  labels:", dict(Counter(v["label"] for v in labels_lh.values())))
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="Phase F.1 SimBin bin-content audit v2 (validation-only).")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
