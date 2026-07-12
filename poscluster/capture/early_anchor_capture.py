"""Early-Established Anchor Status — full-depth scalar capture (validation-only).

One instrumented forward per document captures, for every layer (0-31) and every KV
head: pre-RoPE key norm; co-primary Euclidean and angular distance-from-anchor
(all-token & sink-excluded anchors) and their within-(doc,layer,head) percentile ranks;
and GQA-correct prefill received-attention mass (raw / strict-future / opportunity-
normalized / odd / even). Token-level status = median percentile over KV heads.

Estimand choices (operational, documented — NOT changes to the frozen definitions):
  * token universe = the frozen CONTEXT SPAN (aligns with the decode-oracle join);
  * received mass = total prefill column sums Σ_{q≥i} A[q,i] over ALL prefill queries;
  * eligibility N_elig_i = N_prompt − abs_pos_i (the literal "N−i" in absolute positions).
No key tensors are written to disk (pre-RoPE keys exist only transiently on CPU while
their scalars are reduced). Attention is chunked-eager (bit-identical to full eager);
hooks are read-only (logit-identity verified elsewhere).
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from scipy.stats import rankdata
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

from ..longbench.prompts import prompt_token_spans, PROMPT_TEMPLATE_SHA256
from ..utils.hashing import sha256_file, sha256_json, sha256_text, sha256_tensor
from ..utils.provenance import require_clean_tree, git_stamp
from .hooks import capture_keys
from .received_mass import ReceivedMassRecorder, recording_received_mass

EPS = 1e-6
N_SINK = 4
N_RECENT = 128


def rankpct(x: np.ndarray) -> np.ndarray:
    """Within-array percentile rank in (0,1], deterministic average tie handling."""
    n = len(x)
    return (rankdata(x, method="average") / n).astype(np.float32) if n else x


def _euclid(K, exclude):
    mu = K[~exclude].mean(0) if (~exclude).any() else K.mean(0)
    return np.linalg.norm(K - mu, axis=1), mu


def _angular(U, exclude):
    s = U[~exclude].sum(0) if (~exclude).any() else U.sum(0)
    a = s / (np.linalg.norm(s) + EPS)
    return 1.0 - U @ a, a


def _head_scalars(kfull: np.ndarray, cs: int, ce: int):
    """kfull: [N_prompt, d] pre-RoPE keys for one (layer, head).

    PRIMARY = context-anchor (anchor over the context span cs:ce+1); the sink-excluded
    variant of the PRIMARY drops the first 4 *context* tokens -> named `no_context_prefix4`
    (NOT the model's absolute sinks). SENSITIVITY = prompt-anchor (anchor over the full
    prompt) with a true de-sinked variant excluding ABSOLUTE positions 0-3. All distances
    are evaluated on the context tokens and ranked within the context span."""
    N = kfull.shape[0]
    ctx = slice(cs, ce + 1)
    kctx = kfull[ctx]
    n = kctx.shape[0]
    knorm = np.linalg.norm(kctx, axis=1)

    # ---- PRIMARY: context anchor ----
    cprefix = np.arange(n) < N_SINK                          # first 4 CONTEXT tokens
    dE_all, mu_all = _euclid(kctx, np.zeros(n, bool))
    dE_ncp, mu_ncp = _euclid(kctx, cprefix)
    Uctx = kctx / (knorm[:, None] + EPS)
    dA_all, _ = _angular(Uctx, np.zeros(n, bool))
    dA_ncp, _ = _angular(Uctx, cprefix)
    sa = Uctx.sum(0)
    cone = float((sa @ sa - n) / (n * (n - 1))) if n > 1 else 0.0

    # ---- SENSITIVITY: prompt anchor (full-prompt keys; exclude ABSOLUTE 0-3) ----
    abs_sink = np.arange(N) < N_SINK
    Ufull = kfull / (np.linalg.norm(kfull, axis=1, keepdims=True) + EPS)
    dEp_all, mup_all = _euclid(kfull, np.zeros(N, bool))
    dEp_ns, mup_ns = _euclid(kfull, abs_sink)
    dAp_all, _ = _angular(Ufull, np.zeros(N, bool))
    dAp_ns, _ = _angular(Ufull, abs_sink)
    ctx_mask = np.arange(N)
    ctx_mask = (ctx_mask >= cs) & (ctx_mask <= ce)

    scal = {
        "pre_rope_key_norm": knorm.astype(np.float32),
        "euclidean_distance_all": dE_all.astype(np.float32),
        "euclidean_distance_no_context_prefix4": dE_ncp.astype(np.float32),
        "angular_distance_all": dA_all.astype(np.float32),
        "angular_distance_no_context_prefix4": dA_ncp.astype(np.float32),
        "euclidean_percentile_all": rankpct(dE_all),
        "euclidean_percentile_no_context_prefix4": rankpct(dE_ncp),
        "angular_percentile_all": rankpct(dA_all),
        "angular_percentile_no_context_prefix4": rankpct(dA_ncp),
        "euclidean_percentile_prompt_anchor_all": rankpct(dEp_all[ctx_mask]),
        "euclidean_percentile_prompt_anchor_no_sink4": rankpct(dEp_ns[ctx_mask]),
        "angular_percentile_prompt_anchor_all": rankpct(dAp_all[ctx_mask]),
        "angular_percentile_prompt_anchor_no_sink4": rankpct(dAp_ns[ctx_mask]),
    }
    diag = {"cone": cone,
            "anchor_norm_all": float(np.linalg.norm(mu_all)),
            "anchor_norm_no_context_prefix4": float(np.linalg.norm(mu_ncp)),
            "anchor_cos_all_vs_no_context_prefix4":
                float(mu_all @ mu_ncp / (np.linalg.norm(mu_all) * np.linalg.norm(mu_ncp) + EPS)),
            "prompt_anchor_norm_all": float(np.linalg.norm(mup_all)),
            "prompt_anchor_norm_no_sink4": float(np.linalg.norm(mup_ns)),
            "prompt_anchor_cos_all_vs_no_sink4":
                float(mup_all @ mup_ns / (np.linalg.norm(mup_all) * np.linalg.norm(mup_ns) + EPS))}
    return scal, diag


PER_HEAD = ["pre_rope_key_norm",
            "euclidean_distance_all", "euclidean_distance_no_context_prefix4",
            "angular_distance_all", "angular_distance_no_context_prefix4",
            "euclidean_percentile_all", "euclidean_percentile_no_context_prefix4",
            "angular_percentile_all", "angular_percentile_no_context_prefix4",
            "euclidean_percentile_prompt_anchor_all", "euclidean_percentile_prompt_anchor_no_sink4",
            "angular_percentile_prompt_anchor_all", "angular_percentile_prompt_anchor_no_sink4",
            "received_mass_raw", "received_mass_strict_future", "received_mass_opportunity_normalized",
            "received_mass_odd", "received_mass_even",
            "received_mass_odd_opportunity_normalized", "received_mass_even_opportunity_normalized"]


def capture_document(model, cfg_cap, prompt_ids, cs, ce):
    """Return (flat tensor dict, per-doc diagnostics). One forward, no key tensors kept."""
    mcfg = model.config
    Hq, Hkv = mcfg.num_attention_heads, mcfg.num_key_value_heads
    group = Hq // Hkv
    N_prompt = prompt_ids.shape[1]
    n_ctx = ce - cs + 1
    n_layers = mcfg.num_hidden_layers
    chunk = cfg_cap.get("attn_chunk_size", 2048)

    rec = ReceivedMassRecorder(range(n_layers), Hq, Hkv, N_prompt, "cuda")
    with torch.inference_mode(), capture_keys(model, range(n_layers)) as caps, \
            recording_received_mass(chunk, rec):
        model(prompt_ids)

    inc = rec.to_kv_heads(rec.inclusive); dg = rec.to_kv_heads(rec.diag)
    odd = rec.to_kv_heads(rec.odd); evn = rec.to_kv_heads(rec.even)
    abs_pos = cs + np.arange(n_ctx)
    n_elig = (N_prompt - abs_pos).astype(np.float64)             # inclusive eligible queries
    # odd/even eligible-query counts in [abs_pos, N_prompt-1] (deterministic from abs_pos)
    odd_elig = (N_prompt // 2 - abs_pos // 2).astype(np.float64)
    even_elig = ((N_prompt + 1) // 2 - (abs_pos + 1) // 2).astype(np.float64)

    per_head = {m: np.zeros((n_ctx, n_layers, Hkv), np.float32) for m in PER_HEAD}
    R_E = np.zeros((n_ctx, n_layers), np.float32)
    R_A = np.zeros((n_ctx, n_layers), np.float32)
    DIAG_KEYS = ["cone", "anchor_norm_all", "anchor_norm_no_context_prefix4",
                 "anchor_cos_all_vs_no_context_prefix4", "prompt_anchor_norm_all",
                 "prompt_anchor_norm_no_sink4", "prompt_anchor_cos_all_vs_no_sink4"]
    doc_diag = {k: np.zeros((n_layers, Hkv), np.float32) for k in DIAG_KEYS}
    for l in range(n_layers):
        pre = caps[l]["pre"][0]                                   # [Hkv, N_prompt, d] CPU bf16
        eperc, aperc = [], []
        for h in range(Hkv):
            kfull = pre[h].float().numpy()                       # [N_prompt, d] full prompt keys
            scal, diag = _head_scalars(kfull, cs, ce)
            for m in scal:
                per_head[m][:, l, h] = scal[m]
            M = inc[l][h, cs:ce + 1].cpu().numpy().astype(np.float64)
            strict = M - dg[l][h, cs:ce + 1].cpu().numpy().astype(np.float64)
            Mo = odd[l][h, cs:ce + 1].cpu().numpy().astype(np.float64)
            Me = evn[l][h, cs:ce + 1].cpu().numpy().astype(np.float64)
            per_head["received_mass_raw"][:, l, h] = M
            per_head["received_mass_strict_future"][:, l, h] = strict
            per_head["received_mass_opportunity_normalized"][:, l, h] = M / (group * n_elig + EPS)
            per_head["received_mass_odd"][:, l, h] = Mo
            per_head["received_mass_even"][:, l, h] = Me
            per_head["received_mass_odd_opportunity_normalized"][:, l, h] = Mo / (group * odd_elig + EPS)
            per_head["received_mass_even_opportunity_normalized"][:, l, h] = Me / (group * even_elig + EPS)
            eperc.append(scal["euclidean_percentile_all"]); aperc.append(scal["angular_percentile_all"])
            for dk in DIAG_KEYS:
                doc_diag[dk][l, h] = diag[dk]
        R_E[:, l] = np.median(np.stack(eperc), axis=0)           # median over KV heads (context anchor)
        R_A[:, l] = np.median(np.stack(aperc), axis=0)
        del caps[l]                                              # discard keys immediately

    flat = {m: torch.from_numpy(v) for m, v in per_head.items()}
    flat["R_euclidean"] = torch.from_numpy(R_E)
    flat["R_angular"] = torch.from_numpy(R_A)
    flat["token_positions"] = torch.arange(n_ctx, dtype=torch.int64)
    flat["relative_position"] = torch.from_numpy((np.arange(n_ctx) / max(n_ctx - 1, 1)).astype(np.float32))
    flat["abs_position"] = torch.from_numpy(abs_pos.astype(np.int64))
    flat["n_eligible"] = torch.from_numpy(n_elig.astype(np.float32))
    flat["context_prefix4_indicator"] = torch.from_numpy((np.arange(n_ctx) < N_SINK).astype(np.int64))
    flat["prompt_sink_indicator"] = torch.from_numpy((abs_pos < N_SINK).astype(np.int64))  # abs pos 0-3
    flat["recent_indicator"] = torch.from_numpy((np.arange(n_ctx) >= n_ctx - N_RECENT).astype(np.int64))
    for dk, v in doc_diag.items():
        flat[f"doc__{dk}"] = torch.from_numpy(v)
    return flat, N_prompt


def run(config_path: str) -> dict:
    import yaml
    cfg = yaml.safe_load(open(config_path))
    config_hash = sha256_json(cfg)
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty)
    stamp = git_stamp(allow_dirty)

    manifest = json.load(open(cfg["data"]["manifest"]))
    assert cfg["data"]["split"] == "validation" and manifest["split"] == "validation"
    model_id, model_rev = cfg["model"]["id"], cfg["model"]["revision"]
    assert manifest["model_revision"] == model_rev
    dtype = torch.bfloat16 if cfg["model"]["dtype"] == "bfloat16" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id, revision=model_rev)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=model_rev, torch_dtype=dtype,
        attn_implementation=cfg["model"].get("attention_backend", "eager")).to("cuda").eval()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_root, exist_ok=True)
    docs = [d for d in manifest["documents"] if d["split"] == "validation"]
    if cfg.get("dry_run_docs"):
        docs = docs[: cfg["dry_run_docs"]]

    # archive the context_token_start distribution (why context-prefix vs prompt-sink differ)
    cs_vals = sorted(d["context_token_start"] for d in docs)
    cs_dist = {"context_token_start_values": cs_vals, "min": int(cs_vals[0]), "max": int(cs_vals[-1]),
               "median": float(np.median(cs_vals)), "n_gt_4": int(sum(v > 4 for v in cs_vals)),
               "n_total": len(cs_vals)}
    json.dump(cs_dist, open(os.path.join(out_root, "context_token_start_distribution.json"), "w"), indent=2)
    print(f"context_token_start: min={cs_dist['min']} max={cs_dist['max']} median={cs_dist['median']} "
          f"n>4={cs_dist['n_gt_4']}/{cs_dist['n_total']} (prompt-sink vs context-prefix matters when >4)")

    captured = []
    for doc in docs:
        ex = json.load(open(doc["local_example_path"]))
        assert sha256_text(ex["context"]) == doc["context_sha256"], doc["document_id"]
        sp = prompt_token_spans(tok, doc["dataset"], ex["context"], ex["input"])
        assert sp["context_token_start"] == doc["context_token_start"]
        assert sp["context_token_end"] == doc["context_token_end"]
        cs, ce = sp["context_token_start"], sp["context_token_end"]
        prompt_ids = torch.tensor([sp["input_ids"]], device="cuda")
        flat, n_prompt = capture_document(model, cfg["capture"], prompt_ids, cs, ce)
        ctx_ids = torch.tensor(sp["input_ids"][cs:ce + 1], dtype=torch.int64)
        flat["context_token_ids"] = ctx_ids
        for k, v in flat.items():
            if v.dtype.is_floating_point and not torch.isfinite(v).all():
                raise RuntimeError(f"non-finite {k} in {doc['document_id']}")
        cap_dir = os.path.join(out_root, "captures", doc["document_id"])
        os.makedirs(cap_dir, exist_ok=True)
        tpath = os.path.join(cap_dir, "early_anchor.safetensors")
        save_file(flat, tpath)
        meta = {"document_id": doc["document_id"], "dataset": doc["dataset"], "example_id": doc["example_id"],
                "stratum": doc["stratum"], "split": "validation", "n_context_tokens": int(ce - cs + 1),
                "n_prompt_tokens": int(n_prompt), "context_token_start": cs, "context_token_end": ce,
                "n_layers": model.config.num_hidden_layers, "n_kv_heads": model.config.num_key_value_heads,
                "attn_implementation": cfg["model"].get("attention_backend", "eager"),
                "model_id": model_id, "model_revision": model_rev, "dtype": cfg["model"]["dtype"],
                "transformers": transformers.__version__, "tensor_sha256": sha256_file(tpath),
                "context_token_ids_sha256": sha256_tensor(ctx_ids), "config_hash": config_hash, **stamp}
        json.dump(meta, open(os.path.join(cap_dir, "metadata.json"), "w"), indent=2)
        captured.append({"document_id": doc["document_id"], "dataset": doc["dataset"], "split": "validation",
                         "stratum": doc["stratum"], "dir": cap_dir, "n_context_tokens": int(ce - cs + 1),
                         "tensor_sha256": meta["tensor_sha256"]})
        print(f"  captured {doc['document_id']} ({doc['stratum']}, ctx {ce - cs + 1} tok, prompt {n_prompt})")

    prov = {"run_id": run_id, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "config_hash": config_hash, "data_manifest": cfg["data"]["manifest"],
            "source_dataset_revision": manifest["source_dataset_revision"],
            "prompt_template_sha256": PROMPT_TEMPLATE_SHA256, "model_id": model_id, "model_revision": model_rev,
            "transformers": transformers.__version__, "capture": "early_established_anchor",
            "n_documents": len(captured), **stamp}
    json.dump(prov, open(os.path.join(out_root, "provenance.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "captured": captured}, open(os.path.join(out_root, "summary.json"), "w"), indent=2)
    print(f"Early-anchor capture -> {out_root} ({len(captured)} examples)")
    return prov


def main():
    ap = argparse.ArgumentParser(description="Early-Established Anchor Status capture.")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
