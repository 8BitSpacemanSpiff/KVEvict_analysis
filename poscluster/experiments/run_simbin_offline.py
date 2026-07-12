"""Phase F/G — offline SimBin-style mechanism factorial (handoff §17, §16, §11-13).

Validation-only, CPU-only, from existing post-RoPE tensors (pre-RoPE reconstructed
offline). Holds the decode oracle as the utility measure and evaluates retained
oracle utility for grouping × allocation × selector arms vs global exact KeyDiff.
No generation, no eval. Hyperplane seeds are median-collapsed; examples bootstrapped.
"""
from __future__ import annotations

import argparse
import hashlib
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
from ..analysis.keyspaces import key_spaces
from ..analysis.keydiff_reconcile import normalized_anchor_exact_objective
from ..simbin_style.hyperplanes import num_bits_for_length, make_hyperplanes, hash_codes
from ..simbin_style.webster import webster_evictions, hamilton_evictions, equal_evictions
from ..simbin_style.selectors import retained_mask, global_retained_mask
from ..simbin_style.bin_statistics import occupancy_stats
from ..groupings.position_bins import position_bins
from ..groupings.random_matched import random_matched
from ..utils.hashing import sha256_json
from ..gates.g1 import _clustered_bootstrap_ci

ALLOC = {"webster": webster_evictions, "hamilton": hamilton_evictions, "equal": equal_evictions}
GLOBAL_ARMS = ["global_keydiff", "global_oldest", "global_random", "global_oracle", "full_kv"]
# (arm, key-space, allocator, selector)
LSH_ARMS = [
    ("lsh_post_centered_webster_oldest", "post_centered", "webster", "oldest"),   # PRIMARY
    ("lsh_post_uncentered_webster_oldest", "post_raw", "webster", "oldest"),
    ("lsh_pre_centered_webster_oldest", "pre_centered", "webster", "oldest"),
    ("lsh_post_centered_webster_random", "post_centered", "webster", "random"),
    ("lsh_post_centered_webster_keydiff", "post_centered", "webster", "keydiff"),
    ("lsh_post_centered_hamilton_oldest", "post_centered", "hamilton", "oldest"),
    ("lsh_post_centered_equal_oldest", "post_centered", "equal", "oldest"),
]
MATCHED_ARMS = ["position_matched_webster_oldest", "random_matched_webster_oldest"]
PRIMARY = "lsh_post_centered_webster_oldest"
ALL_ARMS = GLOBAL_ARMS + [a[0] for a in LSH_ARMS] + MATCHED_ARMS


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _unit(doc_id, layer, head, post, cs, o_sum, o_max, rc, budgets, bin_scales, hp_seeds):
    spaces = key_spaces(post, cs, rc)
    keydiff = normalized_anchor_exact_objective(spaces["post_raw"])   # KeyDiff on post-RoPE keys
    n, d = spaces["post_raw"].shape
    positions = np.arange(n)

    def util(mask):
        return float(o_sum[mask].sum()), float(o_max[mask].sum())

    recs = []
    for frac in budgets:
        B = int(round(frac * n))
        E = n - B
        if B < 1 or E < 1:
            continue
        top_sum = float(np.sort(o_sum)[::-1][:B].sum())
        top_max = float(np.sort(o_max)[::-1][:B].sum())
        # global (bin-independent) baselines
        gb = {}
        for sel in ["keydiff", "oldest", "random", "oracle"]:
            m = global_retained_mask(n, E, sel, positions, keydiff, o_sum, _seed(doc_id, layer, head, frac, sel))
            gb[f"global_{sel}"] = util(m)
        gb["full_kv"] = (float(o_sum.sum()), float(o_max.sum()))

        for scale in bin_scales:
            bits = num_bits_for_length(n, scale)
            possible = 2 ** bits
            rec = {"doc": doc_id, "layer": layer, "head": head, "budget_frac": frac,
                   "bin_scale": scale, "n": int(n), "B": B, "E": E, "bits": int(bits)}
            for arm, (us, um) in gb.items():
                rec[f"f_sum__{arm}"] = us / top_sum
                rec[f"f_max__{arm}"] = um / top_max

            seed_sum = defaultdict(list)
            seed_max = defaultdict(list)
            binstat_acc = defaultdict(list)
            recent_acc, sink_acc = [], []
            for hp in hp_seeds:
                H = make_hyperplanes(d, bits, hp)
                labels = {sp: hash_codes(spaces[sp], H) for sp in ("post_centered", "post_raw", "pre_centered")}
                for arm, sp, alloc, sel in LSH_ARMS:
                    lab = labels[sp]
                    occ = np.bincount(lab)
                    e = ALLOC[alloc](occ, E)
                    m = retained_mask(lab, e, sel, positions, keydiff, o_sum, _seed(doc_id, layer, head, frac, hp, arm))
                    us, um = util(m)
                    seed_sum[arm].append(us / top_sum)
                    seed_max[arm].append(um / top_max)
                    if arm == PRIMARY:
                        recent_acc.append(float(m[max(0, n - 128):].mean()))
                        sink_acc.append(float(m[:4].mean()))
                        for k, v in occupancy_stats(lab, possible).items():
                            binstat_acc[k].append(v)
                # matched controls (to the post_centered LSH grouping)
                lab_pc = labels["post_centered"]
                occ_pc = np.bincount(lab_pc)
                g_ne = int((occ_pc > 0).sum())
                pos_lab, pos_occ = position_bins(n, g_ne)
                e = webster_evictions(pos_occ, E)
                m = retained_mask(pos_lab, e, "oldest", positions, keydiff, o_sum, hp)
                us, um = util(m)
                seed_sum["position_matched_webster_oldest"].append(us / top_sum)
                seed_max["position_matched_webster_oldest"].append(um / top_max)
                rlab, r_occ = random_matched(occ_pc, _seed(doc_id, layer, head, frac, hp, "randmatch"))
                e = webster_evictions(r_occ, E)
                m = retained_mask(rlab, e, "oldest", positions, keydiff, o_sum, hp)
                us, um = util(m)
                seed_sum["random_matched_webster_oldest"].append(us / top_sum)
                seed_max["random_matched_webster_oldest"].append(um / top_max)

            for arm in [a[0] for a in LSH_ARMS] + MATCHED_ARMS:
                rec[f"f_sum__{arm}"] = float(np.median(seed_sum[arm]))
                rec[f"f_max__{arm}"] = float(np.median(seed_max[arm]))
            rec[f"f_sum__{PRIMARY}__seed_range"] = [float(np.min(seed_sum[PRIMARY])),
                                                    float(np.max(seed_sum[PRIMARY]))]
            for k, v in binstat_acc.items():
                rec[f"binstat__{k}"] = float(np.median(v))
            rec["recent_retention"] = float(np.median(recent_acc))
            rec["sink_retention"] = float(np.median(sink_acc))
            recs.append(rec)
    return recs


def _agg(recs, docs, key):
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
    assert cfg.get("mode", "validation") == "validation", "SimBin offline study is validation-only"

    capture_run = cfg["capture_run"]
    summary = json.load(open(os.path.join(capture_run, "summary.json")))
    assert {c["split"] for c in summary["captured"]} == {"validation"}
    docs_meta = [c for c in summary["captured"] if c["split"] == "validation"]

    mcfg = AutoConfig.from_pretrained(cfg["model"]["id"], revision=cfg["model"]["revision"])
    rc = RopeConfig.from_model_config(mcfg)
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    budgets = cfg["budgets_frac"]
    bin_scales = cfg.get("bin_scales", ["small", "primary", "large"])
    hp_seeds = cfg.get("hyperplane_seeds", [0, 1, 2])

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
                o_sum = t[f"layer_{l:02d}/head_{h:02d}/oracle_sum"].numpy().astype(np.float64)
                o_max = t[f"layer_{l:02d}/head_{h:02d}/oracle_max"].numpy().astype(np.float64)
                tasks.append((c["document_id"], l, h, post, cs, o_sum, o_max))

    nested = Parallel(n_jobs=cfg.get("n_jobs", 20), backend="loky")(
        delayed(_unit)(doc, l, h, post, cs, o_sum, o_max, rc, budgets, bin_scales, hp_seeds)
        for (doc, l, h, post, cs, o_sum, o_max) in tasks)
    recs = [r for chunk in nested for r in chunk]
    docs = sorted({r["doc"] for r in recs})

    # aggregate per (budget, bin_scale)
    per_config = {}
    for frac in budgets:
        for scale in bin_scales:
            sub = [r for r in recs if r["budget_frac"] == frac and r["bin_scale"] == scale]
            block = {"n_docs": len({r["doc"] for r in sub}), "arms": {}, "arms_oracle_max": {},
                     "vs_global_keydiff": {}, "bin_stats": {},
                     "recent_retention": _agg(sub, docs, "recent_retention"),
                     "sink_retention": _agg(sub, docs, "sink_retention")}
            for arm in ALL_ARMS:
                block["arms"][arm] = _agg(sub, docs, f"f_sum__{arm}")               # oracle_sum fraction
                block["arms_oracle_max"][arm] = _agg(sub, docs, f"f_max__{arm}")    # oracle_max fraction
                by_doc = defaultdict(list)                                          # paired vs global KeyDiff
                for r in sub:
                    by_doc[r["doc"]].append(r[f"f_sum__{arm}"] - r["f_sum__global_keydiff"])
                block["vs_global_keydiff"][arm] = _clustered_bootstrap_ci(by_doc, docs, 10000, 0)
            for k in ["nonempty_bins", "empty_fraction", "cv_occupancy", "occupancy_entropy",
                      "normalized_entropy", "singleton_bins", "possible_bins"]:
                block["bin_stats"][k] = _agg(sub, docs, f"binstat__{k}")
            per_config[f"budget{frac}_{scale}"] = block

    # primary-vs-KeyDiff broken out by layer and by head (primary bin scale)
    breakdown = {"by_layer": {}, "by_head": {}}
    for frac in budgets:
        psub = [r for r in recs if r["budget_frac"] == frac and r["bin_scale"] == "primary"]
        for dim, field in (("by_layer", "layer"), ("by_head", "head")):
            breakdown[dim][f"budget{frac}"] = {}
            for val in sorted({r[field] for r in psub}):
                vsub = [r for r in psub if r[field] == val]
                by_doc = defaultdict(list)
                for r in vsub:
                    by_doc[r["doc"]].append(r[f"f_sum__{PRIMARY}"] - r["f_sum__global_keydiff"])
                breakdown[dim][f"budget{frac}"][str(val)] = _clustered_bootstrap_ci(
                    by_doc, sorted({r["doc"] for r in vsub}), 10000, 0)

    out = {
        "phase": "FG-simbin-offline", "protocol_version": "1.3", "split": "validation",
        "mode": "validation", "eval_scored": False, "generation": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_run": capture_run, "n_docs": len(docs), "arms": ALL_ARMS,
        "layers": layers, "kv_heads": heads, "budgets_frac": budgets, "bin_scales": bin_scales,
        "hyperplane_seeds": hp_seeds, "primary_arm": PRIMARY,
        "per_config": per_config, "breakdown_primary_vs_keydiff": breakdown,
        "config_hash": sha256_json(cfg), "provenance": stamp,
    }
    with open(os.path.join(out_dir, "simbin_offline_raw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(out, open(os.path.join(out_dir, "simbin_offline_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "capture_run": capture_run, **stamp, "config_hash": out["config_hash"]},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    print(f"Phase F/G SimBin offline -> {out_dir}")
    for frac in budgets:
        b = per_config[f"budget{frac}_primary"]
        p = b["arms"][PRIMARY]; kd = b["arms"]["global_keydiff"]
        d = b["vs_global_keydiff"][PRIMARY]
        print(f"  budget {frac}: primary f_sum={p['point']:+.3f}  global_keydiff={kd['point']:+.3f}  "
              f"primary-keydiff={d['point']:+.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}]")
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="Phase F/G SimBin offline mechanism study.")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
