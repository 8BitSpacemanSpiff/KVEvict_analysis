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


def _head_scalars(k: np.ndarray):
    """k: [n_ctx, d] pre-RoPE keys for one (layer, head). Returns per-token scalar dict
    + the cone value + anchor diagnostics."""
    n, d = k.shape
    knorm = np.linalg.norm(k, axis=1)
    nonsink = np.arange(n) >= N_SINK
    # Euclidean (raw anchors)
    mu_all = k.mean(0); dE_all = np.linalg.norm(k - mu_all, axis=1)
    mu_ns = k[nonsink].mean(0) if nonsink.any() else mu_all
    dE_ns = np.linalg.norm(k - mu_ns, axis=1)
    # Angular (normalized-key anchors)
    u = k / (knorm[:, None] + EPS)
    sa = u.sum(0); a_all = sa / (np.linalg.norm(sa) + EPS); dA_all = 1.0 - u @ a_all
    sns = u[nonsink].sum(0) if nonsink.any() else sa
    a_ns = sns / (np.linalg.norm(sns) + EPS); dA_ns = 1.0 - u @ a_ns
    cone = float((np.linalg.norm(sa) ** 2 - n) / (n * (n - 1))) if n > 1 else 0.0
    scal = {
        "pre_rope_key_norm": knorm.astype(np.float32),
        "euclidean_distance_all": dE_all.astype(np.float32),
        "euclidean_distance_no_sink": dE_ns.astype(np.float32),
        "angular_distance_all": dA_all.astype(np.float32),
        "angular_distance_no_sink": dA_ns.astype(np.float32),
        "euclidean_percentile_all": rankpct(dE_all),
        "euclidean_percentile_no_sink": rankpct(dE_ns),
        "angular_percentile_all": rankpct(dA_all),
        "angular_percentile_no_sink": rankpct(dA_ns),
    }
    diag = {"cone": cone, "anchor_norm_all": float(np.linalg.norm(mu_all)),
            "anchor_norm_no_sink": float(np.linalg.norm(mu_ns)),
            "anchor_cos_all_vs_no_sink": float((mu_all @ mu_ns) /
                                               (np.linalg.norm(mu_all) * np.linalg.norm(mu_ns) + EPS))}
    return scal, diag


PER_HEAD = ["pre_rope_key_norm", "euclidean_distance_all", "euclidean_distance_no_sink",
            "angular_distance_all", "angular_distance_no_sink", "euclidean_percentile_all",
            "euclidean_percentile_no_sink", "angular_percentile_all", "angular_percentile_no_sink",
            "received_mass_raw", "received_mass_strict_future", "received_mass_opportunity_normalized",
            "received_mass_odd", "received_mass_even"]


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
    n_elig = (N_prompt - abs_pos).astype(np.float64)

    per_head = {m: np.zeros((n_ctx, n_layers, Hkv), np.float32) for m in PER_HEAD}
    R_E = np.zeros((n_ctx, n_layers), np.float32)
    R_A = np.zeros((n_ctx, n_layers), np.float32)
    doc_diag = {"cone": np.zeros((n_layers, Hkv), np.float32),
                "anchor_norm_all": np.zeros((n_layers, Hkv), np.float32),
                "anchor_norm_no_sink": np.zeros((n_layers, Hkv), np.float32),
                "anchor_cos_all_vs_no_sink": np.zeros((n_layers, Hkv), np.float32)}
    for l in range(n_layers):
        pre = caps[l]["pre"][0]                                   # [Hkv, N_prompt, d] CPU bf16
        kctx = pre[:, cs:ce + 1, :].float().numpy()              # [Hkv, n_ctx, d]
        eperc, aperc = [], []
        for h in range(Hkv):
            scal, diag = _head_scalars(kctx[h])
            for m in scal:
                per_head[m][:, l, h] = scal[m]
            M = inc[l][h, cs:ce + 1].cpu().numpy().astype(np.float64)
            strict = M - dg[l][h, cs:ce + 1].cpu().numpy().astype(np.float64)
            per_head["received_mass_raw"][:, l, h] = M
            per_head["received_mass_strict_future"][:, l, h] = strict
            per_head["received_mass_opportunity_normalized"][:, l, h] = M / (group * n_elig + EPS)
            per_head["received_mass_odd"][:, l, h] = odd[l][h, cs:ce + 1].cpu().numpy()
            per_head["received_mass_even"][:, l, h] = evn[l][h, cs:ce + 1].cpu().numpy()
            eperc.append(scal["euclidean_percentile_all"]); aperc.append(scal["angular_percentile_all"])
            for dk in doc_diag:
                doc_diag[dk][l, h] = diag[dk]
        R_E[:, l] = np.median(np.stack(eperc), axis=0)           # median over KV heads
        R_A[:, l] = np.median(np.stack(aperc), axis=0)
        del caps[l]                                              # discard keys immediately

    flat = {m: torch.from_numpy(v) for m, v in per_head.items()}
    flat["R_euclidean"] = torch.from_numpy(R_E)
    flat["R_angular"] = torch.from_numpy(R_A)
    flat["token_positions"] = torch.arange(n_ctx, dtype=torch.int64)
    flat["relative_position"] = torch.from_numpy((np.arange(n_ctx) / max(n_ctx - 1, 1)).astype(np.float32))
    flat["abs_position"] = torch.from_numpy(abs_pos.astype(np.int64))
    flat["n_eligible"] = torch.from_numpy(n_elig.astype(np.float32))
    flat["sink_indicator"] = torch.from_numpy((np.arange(n_ctx) < N_SINK).astype(np.int64))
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
