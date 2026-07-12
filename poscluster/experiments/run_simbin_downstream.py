"""Phase I — SimBin-style downstream LongBench validation (operational spec). GPU
generation under blockwise KV eviction; greedy; frozen 32 validation docs. No eval."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import torch
import transformers
import yaml
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM

from ..longbench.prompts import prompt_token_spans, PROMPT_TEMPLATE_SHA256
from ..reporting.longbench_metrics import qa_f1_score, MAX_NEW_TOKENS
from ..simbin_style.eviction_cache import (
    generate_with_eviction, NoOpEvictor, RecentEvictor, KeyDiffEvictor, SimBinEvictor, realized_cache_len)
from ..utils.hashing import sha256_json, sha256_text
from ..utils.provenance import require_clean_tree, git_stamp
from ..gates.g1 import _clustered_bootstrap_ci

ORACLE_LAYERS = [2, 8, 15, 22, 29]
BUDGETS = [0.125, 0.25]
BLOCK, N_SINK, N_RECENT, SIMBIN_SEEDS = 128, 4, 128, [0, 1, 2]


def _retained_oracle(prefill_pos, og, cs, ce):
    """Mean over oracle layers of the fraction of combined-oracle mass (max-head oracle_max)
    retained in the arm's context cache."""
    fracs = []
    for l in ORACLE_LAYERS:
        imp = np.max(np.stack([og[f"layer_{l:02d}/head_{h:02d}/oracle_max"].numpy() for h in [0, 2, 4, 6]]), 0)
        pos = prefill_pos[l]
        ctx = pos[(pos >= cs) & (pos <= ce)] - cs
        tot = imp.sum()
        fracs.append(float(imp[ctx].sum() / tot) if tot > 0 else 0.0)
    return float(np.mean(fracs))


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    require_clean_tree(cfg.get("allow_dirty", False)); stamp = git_stamp(cfg.get("allow_dirty", False))
    manifest = json.load(open(cfg["data"]["manifest"]))
    assert manifest["split"] == "validation"
    model_id, model_rev = cfg["model"]["id"], cfg["model"]["revision"]
    oracle = {c["document_id"]: c for c in json.load(open(os.path.join(cfg["oracle_run"], "summary.json")))["captured"]}
    tok = AutoTokenizer.from_pretrained(model_id, revision=model_rev)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=model_rev, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").to("cuda").eval()
    nl = model.config.num_hidden_layers
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id); os.makedirs(out_dir, exist_ok=True)
    docs = manifest["documents"]
    if cfg.get("dry_run_docs"):
        docs = docs[: cfg["dry_run_docs"]]

    rows = []
    for doc in docs:
        ex = json.load(open(doc["local_example_path"]))
        assert sha256_text(ex["context"]) == doc["context_sha256"]
        sp = prompt_token_spans(tok, doc["dataset"], ex["context"], ex["input"])
        cs, ce = sp["context_token_start"], sp["context_token_end"]
        ids = torch.tensor([sp["input_ids"]], device="cuda"); n = ids.shape[1]
        ds = doc["dataset"]; maxnew = MAX_NEW_TOKENS[ds]; answers = ex["answers"]
        og = load_file(os.path.join(oracle[doc["document_id"]]["dir"], "g1.safetensors"))

        def score(gen):
            return qa_f1_score(tok.decode(gen, skip_special_tokens=True).strip(), answers)

        # full KV reference (budget-independent)
        g_full = generate_with_eviction(model, tok, ids, NoOpEvictor(nl), 10 ** 9, maxnew, BLOCK)
        full_score = score(g_full)
        for frac in BUDGETS:
            budget = max(round(frac * n), N_SINK + N_RECENT + BLOCK)
            for arm, mk in [("recent", lambda: RecentEvictor(nl, N_SINK, N_RECENT)),
                            ("keydiff", lambda: KeyDiffEvictor(nl, N_SINK, N_RECENT))]:
                g, pos = generate_with_eviction(model, tok, ids, mk(), budget, maxnew, BLOCK,
                                                return_prefill_state=True)
                rows.append({"doc": doc["document_id"], "dataset": ds, "budget_frac": frac, "arm": arm,
                             "score": score(g), "retained_oracle": _retained_oracle(pos, og, cs, ce),
                             "n_prompt": n, "budget": int(budget)})
            # SimBin: 3 seeds -> median score; retained oracle averaged
            ss, ros = [], []
            for sd in SIMBIN_SEEDS:
                g, pos = generate_with_eviction(model, tok, ids, SimBinEvictor(nl, N_SINK, N_RECENT, seed=sd),
                                                budget, maxnew, BLOCK, return_prefill_state=True)
                ss.append(score(g)); ros.append(_retained_oracle(pos, og, cs, ce))
            rows.append({"doc": doc["document_id"], "dataset": ds, "budget_frac": frac, "arm": "simbin",
                         "score": float(np.median(ss)), "score_seed_range": [min(ss), max(ss)],
                         "retained_oracle": float(np.mean(ros)), "n_prompt": n, "budget": int(budget)})
            rows.append({"doc": doc["document_id"], "dataset": ds, "budget_frac": frac, "arm": "full_kv",
                         "score": full_score, "retained_oracle": 1.0, "n_prompt": n, "budget": n})
        print(f"  {doc['document_id']} ({ds}, {n} tok) full={full_score:.3f}")

    # aggregate: per-dataset macro + paired simbin-keydiff
    def agg(arm, frac, key="score"):
        by = defaultdict(list)
        for r in rows:
            if r["arm"] == arm and r["budget_frac"] == frac:
                by[r["doc"]].append(r[key])
        docs_ = sorted(by)
        return _clustered_bootstrap_ci(by, docs_, 10000, 0)

    summary = {"per_budget": {}}
    for frac in BUDGETS:
        block = {"macro": {}, "retained_oracle": {}, "by_dataset": {}, "paired_simbin_minus_keydiff": {}}
        for arm in ["full_kv", "recent", "keydiff", "simbin"]:
            block["macro"][arm] = agg(arm, frac)
            block["retained_oracle"][arm] = agg(arm, frac, "retained_oracle")
        # paired simbin - keydiff (per doc)
        sk = defaultdict(list)
        for d in {r["doc"] for r in rows}:
            s = next((r["score"] for r in rows if r["doc"] == d and r["arm"] == "simbin" and r["budget_frac"] == frac), None)
            k = next((r["score"] for r in rows if r["doc"] == d and r["arm"] == "keydiff" and r["budget_frac"] == frac), None)
            if s is not None and k is not None:
                sk[d].append(s - k)
        block["paired_simbin_minus_keydiff"] = _clustered_bootstrap_ci(sk, sorted(sk), 10000, 0)
        for dsname in sorted({r["dataset"] for r in rows}):
            block["by_dataset"][dsname] = {a: float(np.mean([r["score"] for r in rows if r["arm"] == a
                                           and r["budget_frac"] == frac and r["dataset"] == dsname]))
                                           for a in ["full_kv", "keydiff", "simbin"]}
        summary["per_budget"][str(frac)] = block

    out = {"phase": "I-simbin-downstream", "split": "validation", "eval_scored": False,
           "generation": True, "greedy": True, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "model_revision": model_rev, "transformers": transformers.__version__,
           "n_docs": len({r["doc"] for r in rows}), "budgets": BUDGETS, "block": BLOCK,
           "protection": {"n_sink": N_SINK, "n_recent": N_RECENT}, "simbin_seeds": SIMBIN_SEEDS,
           "prompt_template_sha256": PROMPT_TEMPLATE_SHA256, "summary": summary,
           "config_hash": sha256_json(cfg), **stamp}
    with open(os.path.join(out_dir, "downstream_raw.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(out, open(os.path.join(out_dir, "downstream_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, **stamp, "config_hash": out["config_hash"]},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    print(f"Phase I downstream -> {out_dir}")
    for frac in BUDGETS:
        b = summary["per_budget"][str(frac)]
        print(f"  budget {frac}: full={b['macro']['full_kv']['point']:.3f} keydiff={b['macro']['keydiff']['point']:.3f} "
              f"simbin={b['macro']['simbin']['point']:.3f}  simbin-keydiff={b['paired_simbin_minus_keydiff']['point']:+.4f} "
              f"[{b['paired_simbin_minus_keydiff']['ci_low']:+.4f},{b['paired_simbin_minus_keydiff']['ci_high']:+.4f}]")
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="Phase I SimBin downstream LongBench validation.")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
