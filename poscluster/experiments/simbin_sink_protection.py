"""SimBin sink-protection variant (offline mechanism study follow-up).

The offline F/G SimBin arm (lsh_post_centered_webster_oldest) has NO protection, so
oldest-within-bin evicts the sink tokens (F/G sink retention = 0.000). This reruns the
offline mechanism comparison with sink-protected SimBin variants, to test whether NOT
evicting sinks closes SimBin's retained-oracle deficit vs KeyDiff. Reuses the exact F/G
primitives and tensors (CPU-only, validation-only). No eval.

Per unit (doc,layer,head) x budget {25%,12.5%} x hp-seed {0,1,2}, primary bin scale,
retained oracle_sum fraction f = retained_mass / top-B ceiling. Arms:
  simbin_oldest                    unprotected (reproduces F/G primary)
  simbin_oldest_sink4              protect first 4 (sinks) from eviction
  simbin_oldest_sink4_recent128    protect sink4 + recent128 (operational-matched)
  global_keydiff                   unprotected KeyDiff
  global_keydiff_sink4             KeyDiff, matched sink4 protection
  global_keydiff_sink4_recent128   KeyDiff, matched sink4+recent128 protection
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
from ..simbin_style.webster import webster_evictions
from ..simbin_style.selectors import retained_mask, global_retained_mask
from ..utils.hashing import sha256_json
from ..gates.g1 import _clustered_bootstrap_ci

ARMS = ["simbin_oldest", "simbin_oldest_sink4", "simbin_oldest_sink4_recent128",
        "global_keydiff", "global_keydiff_sink4", "global_keydiff_sink4_recent128"]


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _protect(n, positions, sink, recent):
    prot = np.zeros(n, bool)
    if sink:
        prot |= positions < sink
    if recent:
        prot |= positions >= (n - recent)
    return prot


def _simbin_keep(labels, positions, E, prot):
    """Webster evictions over the NON-protected pool; evict oldest-within-bin among the
    non-protected. prot all-False reproduces the unprotected primary."""
    retained = np.ones(len(labels), bool)
    nonprot = np.nonzero(~prot)[0]
    if E > 0 and len(nonprot):
        lab_np = labels[nonprot]
        uniq = np.unique(lab_np)
        occ = np.array([(lab_np == u).sum() for u in uniq])
        e = webster_evictions(occ, min(int(E), int(occ.sum())))
        for g, ug in enumerate(uniq):
            eg = int(e[g])
            if eg <= 0:
                continue
            members = nonprot[lab_np == ug]
            oldest = members[np.argsort(positions[members])[:eg]]
            retained[oldest] = False
    return retained


def _global_keydiff_keep(keydiff, E, prot):
    """Evict the E lowest-KeyDiff tokens among the non-protected (single-bin baseline)."""
    retained = np.ones(len(keydiff), bool)
    nonprot = np.nonzero(~prot)[0]
    if E > 0 and len(nonprot):
        order = nonprot[np.argsort(keydiff[nonprot], kind="stable")]  # lowest score first
        retained[order[:int(E)]] = False
    return retained


def _unit(doc_id, layer, head, post, cs, o_sum, rc, budgets, hp_seeds):
    spaces = key_spaces(post, cs, rc)
    keydiff = normalized_anchor_exact_objective(spaces["post_raw"])
    n, d = spaces["post_raw"].shape
    positions = np.arange(n)
    prot_sink4 = _protect(n, positions, 4, 0)
    prot_sink4_rec = _protect(n, positions, 4, 128)
    recs = []
    for frac in budgets:
        B = int(round(frac * n)); E = n - B
        if B < 1 or E < 1:
            continue
        top_sum = float(np.sort(o_sum)[::-1][:B].sum())
        bits = num_bits_for_length(n, "primary")
        acc = defaultdict(list); sink_ret = defaultdict(list)
        for hp in hp_seeds:
            Hp = make_hyperplanes(d, bits, hp)
            lab = hash_codes(spaces["post_centered"], Hp)
            # unprotected primary via the exact F/G path (sanity reproduction)
            e_full = webster_evictions(np.bincount(lab), E)
            m0 = retained_mask(lab, e_full, "oldest", positions, keydiff, o_sum,
                               _seed(doc_id, layer, head, frac, hp, "simbin_oldest"))
            masks = {
                "simbin_oldest": m0,
                "simbin_oldest_sink4": _simbin_keep(lab, positions, E, prot_sink4),
                "simbin_oldest_sink4_recent128": _simbin_keep(lab, positions, E, prot_sink4_rec),
                "global_keydiff": global_retained_mask(n, E, "keydiff", positions, keydiff, o_sum,
                                                       _seed(doc_id, layer, head, frac, "gk")),
                "global_keydiff_sink4": _global_keydiff_keep(keydiff, E, prot_sink4),
                "global_keydiff_sink4_recent128": _global_keydiff_keep(keydiff, E, prot_sink4_rec),
            }
            for a, m in masks.items():
                acc[a].append(float(o_sum[m].sum()) / top_sum)
                sink_ret[a].append(float(m[:4].mean()))
        rec = {"doc": doc_id, "layer": layer, "head": head, "budget_frac": frac, "n": int(n),
               "bits": int(bits)}
        for a in ARMS:
            rec[f"f__{a}"] = float(np.median(acc[a]))
            rec[f"sinkret__{a}"] = float(np.median(sink_ret[a]))
        recs.append(rec)
    return recs


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    from ..utils.provenance import require_clean_tree, git_stamp
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty); stamp = git_stamp(allow_dirty)
    assert cfg.get("mode", "validation") == "validation"
    capture_run = cfg["capture_run"]
    summary = json.load(open(os.path.join(capture_run, "summary.json")))
    assert {c["split"] for c in summary["captured"]} == {"validation"}
    docs_meta = [c for c in summary["captured"] if c["split"] == "validation"]
    mcfg = AutoConfig.from_pretrained(cfg["model"]["id"], revision=cfg["model"]["revision"])
    rc = RopeConfig.from_model_config(mcfg)
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    budgets = cfg["budgets_frac"]; hp_seeds = cfg.get("hyperplane_seeds", [0, 1, 2])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id); os.makedirs(out_dir, exist_ok=True)

    tasks = []
    for c in docs_meta:
        meta = json.load(open(os.path.join(c["dir"], "metadata.json")))
        cs = meta["context_token_start"]
        t = load_file(os.path.join(c["dir"], "g1.safetensors"))
        for l in layers:
            for h in heads:
                post = t[f"layer_{l:02d}/head_{h:02d}/post_rope"].float().numpy()
                o_sum = t[f"layer_{l:02d}/head_{h:02d}/oracle_sum"].numpy().astype(np.float64)
                tasks.append((c["document_id"], l, h, post, cs, o_sum))
    nested = Parallel(n_jobs=cfg.get("n_jobs", 20), backend="loky")(
        delayed(_unit)(doc, l, h, post, cs, o_sum, rc, budgets, hp_seeds)
        for (doc, l, h, post, cs, o_sum) in tasks)
    recs = [r for chunk in nested for r in chunk]
    docs = sorted({r["doc"] for r in recs})

    def agg(frac, col):
        by = defaultdict(list)
        for r in recs:
            if r["budget_frac"] == frac:
                by[r["doc"]].append(r[col])
        return _clustered_bootstrap_ci(by, docs, 10000, 0)

    def paired(frac, a, b):
        by = defaultdict(list)
        for r in recs:
            if r["budget_frac"] == frac:
                by[r["doc"]].append(r[f"f__{a}"] - r[f"f__{b}"])
        return _clustered_bootstrap_ci(by, docs, 10000, 0)

    out = {"phase": "simbin-sink-protection", "split": "validation", "eval_scored": False,
           "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "capture_run": capture_run, "n_docs": len(docs), "arms": ARMS, "hp_seeds": hp_seeds,
           "regime_note": "budget_frac = RETAINED fraction (evict 75%/87.5%); offline oracle-utility",
           "per_budget": {}, "config_hash": sha256_json(cfg), "provenance": stamp}
    for frac in budgets:
        block = {"f": {a: agg(frac, f"f__{a}") for a in ARMS},
                 "sink_retention": {a: agg(frac, f"sinkret__{a}") for a in ARMS},
                 "contrasts": {
                     "sink4_effect_simbin": paired(frac, "simbin_oldest_sink4", "simbin_oldest"),
                     "sink4recent_effect_simbin": paired(frac, "simbin_oldest_sink4_recent128", "simbin_oldest"),
                     "simbin_sink4_minus_keydiff_sink4": paired(frac, "simbin_oldest_sink4", "global_keydiff_sink4"),
                     "simbin_sink4recent_minus_keydiff_sink4recent":
                         paired(frac, "simbin_oldest_sink4_recent128", "global_keydiff_sink4_recent128"),
                     "simbin_sink4_minus_keydiff_unprot": paired(frac, "simbin_oldest_sink4", "global_keydiff"),
                 }}
        out["per_budget"][str(frac)] = block

    with open(os.path.join(out_dir, "sinkprot_raw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(out, open(os.path.join(out_dir, "sinkprot_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "capture_run": capture_run, "config_hash": out["config_hash"], **stamp},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)

    print(f"SimBin sink-protection -> {out_dir}")
    for frac in budgets:
        b = out["per_budget"][str(frac)]
        def p(x): return f"{x['point']:.3f}"
        print(f"\n[budget {frac} = retain {frac:.0%} / evict {1-frac:.0%}]")
        print(f"  f: simbin_oldest={p(b['f']['simbin_oldest'])} (reproduce F/G) "
              f"sink4={p(b['f']['simbin_oldest_sink4'])} sink4+recent={p(b['f']['simbin_oldest_sink4_recent128'])} "
              f"| keydiff={p(b['f']['global_keydiff'])} keydiff_sink4={p(b['f']['global_keydiff_sink4'])}")
        print(f"  sink retention: simbin_oldest={p(b['sink_retention']['simbin_oldest'])} "
              f"sink4={p(b['sink_retention']['simbin_oldest_sink4'])}")
        for k, v in b["contrasts"].items():
            print(f"  {k} = {v['point']:+.4f} [{v['ci_low']:+.4f},{v['ci_high']:+.4f}]")
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="SimBin sink-protection offline mechanism check.")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
