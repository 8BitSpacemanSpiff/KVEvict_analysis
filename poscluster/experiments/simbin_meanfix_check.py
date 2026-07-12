"""SimBin mean-timing correction check (audit follow-up).

Genuine mismatch found: the operational SimBinEvictor centres over the CANDIDATE cache
(survivors + incoming block) before eviction. The corrected SimBinRunningMeanEvictor
carries the RETAINED-cache mean forward as the next event's anchor (bootstrapping the
first event with the candidate mean). Fixed ordered hyperplane bank and dynamic
b_t = round(0.5*log2 L_t) already matched; L_t is ambiguous, so the corrected arm is run
for l_mode in {candidate, retained, processed}.

Part 1 (required, pre-generation): on ONE prompt + ONE layer, replay the blockwise
prefill for the previous vs corrected evictors and record the FIRST eviction event where
bucket labels / Webster quotas / retained indices differ.
Part 2: HotpotQA (7 frozen val docs) at retain-75%, arms full / exact-KeyDiff /
simbin_prev / simbin_fix_{candidate,retained,processed} (3-seed median), matched Phase I
semantics. Validation-only; no eval/holdout/eval_v2.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np
import torch
import transformers
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

from ..longbench.prompts import prompt_token_spans, PROMPT_TEMPLATE_SHA256
from ..reporting.longbench_metrics import qa_f1_score, MAX_NEW_TOKENS
from ..capture.eager_chunked import chunked_eager
from ..simbin_style.eviction_cache import (
    generate_with_eviction, NoOpEvictor, KeyDiffEvictor, SimBinEvictor, SimBinRunningMeanEvictor)
from ..utils.hashing import sha256_json, sha256_text
from ..utils.provenance import require_clean_tree, git_stamp
from ..gates.g1 import _clustered_bootstrap_ci

BLOCK, N_SINK, N_RECENT, SEEDS = 128, 4, 128, [0, 1, 2]
DIAG_LAYER = 15
L_MODES = ["candidate", "retained", "processed"]


class _FakeCache:
    def __init__(self, K0, V0):
        self.key_cache = [K0]
        self.value_cache = [V0]


def _capture_layer_kv(model, ids, layer):
    cache = DynamicCache()
    with torch.inference_mode():
        for start in range(0, ids.shape[1], BLOCK):
            end = min(start + BLOCK, ids.shape[1])
            pos = torch.arange(start, end, device=ids.device).unsqueeze(0)
            with chunked_eager(2048):
                out = model(input_ids=ids[:, start:end], position_ids=pos,
                            past_key_values=cache, use_cache=True)
            cache = out.past_key_values
    return cache.key_cache[layer][0].float(), cache.value_cache[layer][0].float()  # [H,n,d]


def _simulate_trace(evictor, K, V, budget):
    """Replay blockwise prefill for a single captured layer; return the eviction trace."""
    evictor.reset(1)
    evictor._trace = []
    evictor._trace_layer = 0
    n = K.shape[1]
    cache = None
    for start in range(0, n, BLOCK):
        end = min(start + BLOCK, n)
        blkK = K[:, start:end].unsqueeze(0)
        blkV = V[:, start:end].unsqueeze(0)
        if cache is None:
            cache = _FakeCache(blkK.clone(), blkV.clone())
        else:
            cache.key_cache[0] = torch.cat([cache.key_cache[0], blkK], dim=2)
            cache.value_cache[0] = torch.cat([cache.value_cache[0], blkV], dim=2)
        evictor.apply(cache, budget)
    return evictor._trace


def _first_divergence(trace_a, trace_b):
    """First event index where labels / quota / keep differ between two aligned traces."""
    m = min(len(trace_a), len(trace_b))
    for i in range(m):
        a, b = trace_a[i], trace_b[i]
        lab_diff = int(np.sum(a["labels"] != b["labels"])) if len(a["labels"]) == len(b["labels"]) else -1
        keep_diff = (set(a["keep"].tolist()) != set(b["keep"].tolist()))
        quota_diff = (a["quota"] != b["quota"])
        n_keep_sym = len(set(a["keep"].tolist()) ^ set(b["keep"].tolist()))
        if lab_diff != 0 or keep_diff or quota_diff:
            return {"event": i, "cur": a["cur"], "bits_a": a["bits"], "bits_b": b["bits"],
                    "labels_changed": lab_diff, "quota_differs": quota_diff,
                    "keep_symdiff": n_keep_sym, "n_events_a": len(trace_a), "n_events_b": len(trace_b)}
    return {"event": None, "note": "no divergence within aligned events",
            "n_events_a": len(trace_a), "n_events_b": len(trace_b)}


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    require_clean_tree(cfg.get("allow_dirty", False)); stamp = git_stamp(cfg.get("allow_dirty", False))
    manifest = json.load(open(cfg["data"]["manifest"]))
    assert manifest["split"] == "validation"
    docs = [d for d in manifest["documents"] if d["dataset"] == "hotpotqa"]
    model_id, model_rev = cfg["model"]["id"], cfg["model"]["revision"]
    tok = AutoTokenizer.from_pretrained(model_id, revision=model_rev)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=model_rev, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").to("cuda").eval()
    nl = model.config.num_hidden_layers
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(cfg["output_dir"], run_id); os.makedirs(out_dir, exist_ok=True)
    maxnew = MAX_NEW_TOKENS["hotpotqa"]

    def load(doc):
        ex = json.load(open(doc["local_example_path"]))
        assert sha256_text(ex["context"]) == doc["context_sha256"]
        sp = prompt_token_spans(tok, doc["dataset"], ex["context"], ex["input"])
        return torch.tensor([sp["input_ids"]], device="cuda"), ex["answers"]

    # ---- Part 1: divergence diagnostic on the longest prompt, one layer ----
    diag_doc = max(docs, key=lambda d: 1 if d["document_id"].endswith("") and "16k" in d["document_id"] else 0)
    diag_doc = sorted([d for d in docs if "16k" in d["document_id"]], key=lambda d: d["document_id"])[0]
    ids, _ = load(diag_doc); n = ids.shape[1]
    budget = int(round(0.75 * n))
    K, V = _capture_layer_kv(model, ids, DIAG_LAYER)
    prev = SimBinEvictor(1, N_SINK, N_RECENT, seed=0)
    trace_prev = _simulate_trace(prev, K, V, budget)
    diag = {"doc": diag_doc["document_id"], "n_prompt": int(n), "budget": budget, "layer": DIAG_LAYER,
            "n_events_prev": len(trace_prev), "vs_prev": {}}
    for lm in L_MODES:
        fix = SimBinRunningMeanEvictor(1, N_SINK, N_RECENT, seed=0, l_mode=lm)
        diag["vs_prev"][lm] = _first_divergence(trace_prev, _simulate_trace(fix, K, V, budget))
    print("=== DIVERGENCE DIAGNOSTIC (prev candidate-mean vs corrected running-mean) ===", flush=True)
    print(f"  doc={diag['doc']} n={n} budget={budget} layer={DIAG_LAYER} events(prev)={len(trace_prev)}", flush=True)
    for lm in L_MODES:
        d = diag["vs_prev"][lm]
        print(f"  l_mode={lm:9s} first-divergence: {d}", flush=True)
    del K, V
    torch.cuda.empty_cache()

    # ---- Part 2: HotpotQA retain-75% generation ----
    def score(gen, answers):
        return qa_f1_score(tok.decode(gen, skip_special_tokens=True).strip(), answers)

    rows = []
    for doc in docs:
        ids, answers = load(doc); n = ids.shape[1]
        budget = int(round(0.75 * n))
        fs = score(generate_with_eviction(model, tok, ids, NoOpEvictor(nl), 10 ** 9, maxnew, BLOCK), answers)
        rows.append({"doc": doc["document_id"], "n_prompt": n, "arm": "full_kv", "score": fs})
        rows.append({"doc": doc["document_id"], "n_prompt": n, "arm": "keydiff",
                     "score": score(generate_with_eviction(model, tok, ids,
                                    KeyDiffEvictor(nl, N_SINK, N_RECENT), budget, maxnew, BLOCK), answers)})
        arms = {"simbin_prev": lambda sd: SimBinEvictor(nl, N_SINK, N_RECENT, seed=sd)}
        for lm in L_MODES:
            arms[f"simbin_fix_{lm}"] = (lambda lm_: (lambda sd: SimBinRunningMeanEvictor(
                nl, N_SINK, N_RECENT, seed=sd, l_mode=lm_)))(lm)
        for arm, mk in arms.items():
            ss = [score(generate_with_eviction(model, tok, ids, mk(sd), budget, maxnew, BLOCK), answers)
                  for sd in SEEDS]
            rows.append({"doc": doc["document_id"], "n_prompt": n, "arm": arm,
                         "score": float(np.median(ss)), "score_seed_range": [min(ss), max(ss)]})
        print(f"  {doc['document_id']} (n={n}) full={fs:.3f}", flush=True)

    with open(os.path.join(out_dir, "meanfix_raw.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    ARMS = ["full_kv", "keydiff", "simbin_prev"] + [f"simbin_fix_{lm}" for lm in L_MODES]

    def by(arm):
        return {r["doc"]: r["score"] for r in rows if r["arm"] == arm}

    def macro(arm):
        return _clustered_bootstrap_ci({k: [v] for k, v in by(arm).items()}, sorted(by(arm)), 10000, 0)

    def paired(a, b):
        A, B = by(a), by(b)
        d = {k: [A[k] - B[k]] for k in A if k in B}
        return _clustered_bootstrap_ci(d, sorted(d), 10000, 0)

    summary = {"macro": {a: macro(a) for a in ARMS},
               "paired_vs_keydiff": {a: paired(a, "keydiff") for a in ARMS if a != "keydiff"},
               "paired_fix_vs_prev": {f"simbin_fix_{lm}": paired(f"simbin_fix_{lm}", "simbin_prev") for lm in L_MODES}}

    out = {"phase": "simbin-meanfix-check", "dataset": "hotpotqa", "regime": "retain-0.75 (evict-0.25)",
           "split": "validation", "eval_scored": False, "generation": True, "greedy": True,
           "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "model_revision": model_rev, "transformers": transformers.__version__,
           "n_docs": len(docs), "block": BLOCK, "protection": {"n_sink": N_SINK, "n_recent": N_RECENT},
           "seeds": SEEDS, "arms": ARMS, "l_modes": L_MODES, "diagnostic": diag,
           "prompt_template_sha256": PROMPT_TEMPLATE_SHA256, "summary": summary,
           "config_hash": sha256_json(cfg), **stamp}
    # numpy arrays in diag traces already reduced to scalars; json-safe
    json.dump(out, open(os.path.join(out_dir, "meanfix_summary.json"), "w"), indent=2, default=int)
    json.dump({"run_id": run_id, **stamp, "config_hash": out["config_hash"]},
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)

    print(f"\nSimBin mean-fix check -> {out_dir}", flush=True)
    for a in ARMS:
        m = summary["macro"][a]
        extra = ""
        if a != "keydiff":
            pk = summary["paired_vs_keydiff"][a]
            extra = f"  ({a}-keydiff = {pk['point']:+.4f} [{pk['ci_low']:+.4f},{pk['ci_high']:+.4f}])"
        print(f"  {a:20s} macro={m['point']:.3f} [{m['ci_low']:.3f},{m['ci_high']:.3f}]{extra}", flush=True)
    return {"out_dir": out_dir, "summary": out}


def main():
    ap = argparse.ArgumentParser(description="SimBin mean-timing correction check.")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
