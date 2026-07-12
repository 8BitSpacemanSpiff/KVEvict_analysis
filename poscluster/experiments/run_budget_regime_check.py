"""Budget-regime check (audit follow-up): HotpotQA validation at MILD / FIXED-cache
operating points, to complement Phase I's severe retain-12.5%/25% (evict-87.5%/75%).

Same implementation semantics as Phase I run_simbin_downstream: blockwise per-layer
eviction, block 128, sink 4 + recent 128 protection on all compressed arms, greedy,
chunked-eager. Arms: full_kv, exact upstream KeyDiff, operational SimBin (3-seed median).
Conditions (budget = tokens RETAINED):
  - retain75 : budget = round(0.75 * n)   (evict 25%)
  - fix8192  : budget = 8192              (fixed 8K cache)
  - fix6144  : budget = 6144              (fixed 6K cache)
Validation-only, HotpotQA docs from the frozen manifest. No eval/holdout/eval_v2.
"""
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
from transformers import AutoTokenizer, AutoModelForCausalLM

from ..longbench.prompts import prompt_token_spans, PROMPT_TEMPLATE_SHA256
from ..reporting.longbench_metrics import qa_f1_score, MAX_NEW_TOKENS
from ..simbin_style.eviction_cache import (
    generate_with_eviction, NoOpEvictor, KeyDiffEvictor, SimBinEvictor)
from ..utils.hashing import sha256_json, sha256_text
from ..utils.provenance import require_clean_tree, git_stamp
from ..gates.g1 import _clustered_bootstrap_ci

BLOCK, N_SINK, N_RECENT, SIMBIN_SEEDS = 128, 4, 128, [0, 1, 2]
CONDITIONS = [("retain75", 0.75, None), ("fix8192", None, 8192), ("fix6144", None, 6144)]


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    require_clean_tree(cfg.get("allow_dirty", False)); stamp = git_stamp(cfg.get("allow_dirty", False))
    manifest = json.load(open(cfg["data"]["manifest"]))
    assert manifest["split"] == "validation"
    docs = [d for d in manifest["documents"] if d["dataset"] == "hotpotqa"]
    assert docs, "no hotpotqa docs"
    model_id, model_rev = cfg["model"]["id"], cfg["model"]["revision"]
    tok = AutoTokenizer.from_pretrained(model_id, revision=model_rev)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=model_rev, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").to("cuda").eval()
    nl = model.config.num_hidden_layers
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id); os.makedirs(out_dir, exist_ok=True)
    maxnew = MAX_NEW_TOKENS["hotpotqa"]

    rows = []
    for doc in docs:
        ex = json.load(open(doc["local_example_path"]))
        assert sha256_text(ex["context"]) == doc["context_sha256"]
        sp = prompt_token_spans(tok, doc["dataset"], ex["context"], ex["input"])
        ids = torch.tensor([sp["input_ids"]], device="cuda"); n = ids.shape[1]
        answers = ex["answers"]

        def score(gen):
            return qa_f1_score(tok.decode(gen, skip_special_tokens=True).strip(), answers)

        full_score = score(generate_with_eviction(model, tok, ids, NoOpEvictor(nl), 10 ** 9, maxnew, BLOCK))
        rows.append({"doc": doc["document_id"], "n_prompt": n, "condition": "full_kv",
                     "arm": "full_kv", "budget": n, "retained_frac": 1.0, "score": full_score})
        for cname, frac, fixed in CONDITIONS:
            budget = int(round(frac * n)) if fixed is None else int(fixed)
            realized = min(1.0, budget / n)
            base = {"doc": doc["document_id"], "n_prompt": n, "condition": cname,
                    "budget": budget, "retained_frac": realized}
            if budget >= n:      # no eviction possible -> identical to full KV
                for arm in ("keydiff", "simbin"):
                    rows.append({**base, "arm": arm, "score": full_score, "no_eviction": True})
                continue
            g = generate_with_eviction(model, tok, ids, KeyDiffEvictor(nl, N_SINK, N_RECENT), budget, maxnew, BLOCK)
            rows.append({**base, "arm": "keydiff", "score": score(g)})
            ss = [score(generate_with_eviction(model, tok, ids, SimBinEvictor(nl, N_SINK, N_RECENT, seed=sd),
                                               budget, maxnew, BLOCK)) for sd in SIMBIN_SEEDS]
            rows.append({**base, "arm": "simbin", "score": float(np.median(ss)),
                         "score_seed_range": [min(ss), max(ss)]})
        print(f"  {doc['document_id']} (n={n}) full={full_score:.3f}", flush=True)

    # persist raw BEFORE aggregation so the (expensive, deterministic) generations survive
    with open(os.path.join(out_dir, "regime_raw.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # aggregate per condition: macro means + paired bootstraps.
    # full_kv rows live under condition=="full_kv"; map the arm to its own slice.
    def by(cond, arm):
        c = "full_kv" if arm == "full_kv" else cond
        return {r["doc"]: r["score"] for r in rows if r["condition"] == c and r["arm"] == arm}

    def paired(cond, a, b):
        A, B = by(cond, a), by(cond, b)
        d = {k: [A[k] - B[k]] for k in A if k in B}
        return _clustered_bootstrap_ci(d, sorted(d), 10000, 0)

    def macro(cond, arm):
        A = by(cond, arm)
        d = {k: [v] for k, v in A.items()}
        return _clustered_bootstrap_ci(d, sorted(d), 10000, 0)

    summary = {"per_condition": {}}
    full_macro = macro("full_kv", "full_kv")
    for cname, frac, fixed in CONDITIONS:
        rf = [r["retained_frac"] for r in rows if r["condition"] == cname and r["arm"] == "keydiff"]
        summary["per_condition"][cname] = {
            "definition": (f"retain {frac:.0%}" if fixed is None else f"fixed {fixed} tokens"),
            "realized_retained_frac": {"mean": float(np.mean(rf)), "min": float(min(rf)), "max": float(max(rf))},
            "realized_evicted_frac": {"mean": float(1 - np.mean(rf)), "min": float(1 - max(rf)), "max": float(1 - min(rf))},
            "macro": {"full_kv": full_macro, "keydiff": macro(cname, "keydiff"), "simbin": macro(cname, "simbin")},
            "paired_simbin_minus_keydiff": paired(cname, "simbin", "keydiff"),
            "paired_keydiff_minus_full": paired(cname, "keydiff", "full_kv"),
            "paired_simbin_minus_full": paired(cname, "simbin", "full_kv"),
            "n_docs_compressed": int(sum(1 for r in rows if r["condition"] == cname and r["arm"] == "keydiff"
                                         and not r.get("no_eviction"))),
        }

    out = {"phase": "budget-regime-audit-check", "dataset": "hotpotqa", "split": "validation",
           "eval_scored": False, "generation": True, "greedy": True,
           "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "model_revision": model_rev, "transformers": transformers.__version__,
           "n_docs": len(docs), "block": BLOCK, "protection": {"n_sink": N_SINK, "n_recent": N_RECENT},
           "simbin_seeds": SIMBIN_SEEDS, "conditions": [c[0] for c in CONDITIONS],
           "prompt_template_sha256": PROMPT_TEMPLATE_SHA256, "summary": summary,
           "config_hash": sha256_json(cfg), **stamp}
    json.dump(out, open(os.path.join(out_dir, "regime_summary.json"), "w"), indent=2)
    json.dump({"run_id": run_id, **stamp, "config_hash": out["config_hash"]},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    print(f"Budget-regime check -> {out_dir}", flush=True)
    for cname, *_ in CONDITIONS:
        c = summary["per_condition"][cname]
        print(f"  [{cname}] retained~{c['realized_retained_frac']['mean']:.2f} "
              f"full={c['macro']['full_kv']['point']:.3f} keydiff={c['macro']['keydiff']['point']:.3f} "
              f"simbin={c['macro']['simbin']['point']:.3f} "
              f"simbin-keydiff={c['paired_simbin_minus_keydiff']['point']:+.4f} "
              f"[{c['paired_simbin_minus_keydiff']['ci_low']:+.4f},{c['paired_simbin_minus_keydiff']['ci_high']:+.4f}]",
              flush=True)
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="Budget-regime audit check (HotpotQA, mild/fixed cache).")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
