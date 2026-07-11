"""G1 capture (protocol §3.3–§3.4, handoff §13).

For each held-out document, a single prefill forward pass captures, per target
(layer, KV head):
  - post-RoPE keys (for the groupings: learned clusters / position bins),
  - **oracle_{sum,max}**: the TRUE LU-KV Eq. 4 oracle importance π* (actual
    future attention × W_O-projected value), SUM primary / MAX diagnostic,
  - **expected_attention_{sum,max}**: the deployable Expected-Attention heuristic
    (kept as a selector arm; NOT the oracle).

Uses the frozen eager backend (query-chunked for 16k). bf16 native; oracle/
analysis math in fp32 (T3 Gate C).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
from datetime import datetime, timezone

import torch
import transformers
import yaml
from safetensors.torch import save_file

from ..capture.eager_chunked import chunked_eager
from ..capture.llama_capture import load_model_and_tokenizer, resolved_revision
from ..utils.hashing import sha256_file, sha256_json, sha256_text, sha256_tensor
from ..utils.seeds import seed_everything
from .expected_attention import ExpectedAttentionImportance, prepare_model_for_expected_attention
from .lukv_oracle import lukv_oracle_importance


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def capture_doc(model, tok, text, layers, heads, ea_sum, ea_max, max_tokens, chunk,
                oracle_query_chunk, oracle_future_window):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    input_ids = enc["input_ids"].to(model.device)
    seq = input_ids.shape[1]
    grabbed = {}

    def make_hook(lidx):
        def hook(module, args, kwargs, output):
            cache = kwargs["past_key_value"]
            hs = kwargs["hidden_states"]
            keys = cache.key_cache[lidx]       # [1, n_kv, seq, d] post-RoPE
            values = cache.value_cache[lidx]
            pe = kwargs["position_embeddings"]
            # true LU-KV Eq.4 oracle (fp32 core)
            o_sum = lukv_oracle_importance(module, hs, keys, values, pe, aggregation="sum",
                                           query_chunk=oracle_query_chunk,
                                           future_window=oracle_future_window)
            o_max = lukv_oracle_importance(module, hs, keys, values, pe, aggregation="max",
                                           query_chunk=oracle_query_chunk,
                                           future_window=oracle_future_window)
            # deployable Expected-Attention heuristic
            ea_s = ea_sum.importance(module, hs, keys, values)
            ea_m = ea_max.importance(module, hs, keys, values)
            grabbed[lidx] = {
                "keys": keys.detach().to("cpu").clone(),
                "oracle_sum": o_sum.detach().to("cpu").float().clone(),
                "oracle_max": o_max.detach().to("cpu").float().clone(),
                "ea_sum": ea_s.detach().to("cpu").float().clone(),
                "ea_max": ea_m.detach().to("cpu").float().clone(),
            }
        return hook

    handles = [model.model.layers[l].self_attn.register_forward_hook(make_hook(l), with_kwargs=True)
               for l in layers]
    try:
        is_eager = getattr(model.config, "_attn_implementation", "eager") == "eager"
        ctx = chunked_eager(chunk) if is_eager else contextlib.nullcontext()
        with ctx:
            model(input_ids=input_ids, use_cache=True)
    finally:
        for h in handles:
            h.remove()

    flat = {}
    for l in layers:
        for h in heads:
            flat[f"layer_{l:02d}/head_{h:02d}/post_rope"] = grabbed[l]["keys"][0, h].contiguous()
            flat[f"layer_{l:02d}/head_{h:02d}/oracle_sum"] = grabbed[l]["oracle_sum"][0, h].contiguous()
            flat[f"layer_{l:02d}/head_{h:02d}/oracle_max"] = grabbed[l]["oracle_max"][0, h].contiguous()
            flat[f"layer_{l:02d}/head_{h:02d}/expected_attention_sum"] = grabbed[l]["ea_sum"][0, h].contiguous()
            flat[f"layer_{l:02d}/head_{h:02d}/expected_attention_max"] = grabbed[l]["ea_max"][0, h].contiguous()
    flat["position_ids"] = torch.arange(seq, dtype=torch.int64)
    flat["token_ids"] = input_ids[0].detach().to("cpu").to(torch.int64)
    return flat, seq


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    config_hash = sha256_json(cfg)
    seed_everything(cfg.get("seed", 0))

    manifest = json.load(open(cfg["data"]["manifest"]))
    manifest_hash = sha256_file(cfg["data"]["manifest"])
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    chunk = cfg["capture"].get("attn_chunk_size", 2048)
    oq = cfg["oracle"].get("query_chunk", 2048)
    ofw = cfg["oracle"].get("future_window", None)
    dtype = torch.bfloat16 if cfg["model"]["dtype"] == "bfloat16" else torch.float32

    model, tok = load_model_and_tokenizer(
        cfg["model"]["id"], dtype=dtype, device="cuda",
        attn_implementation=cfg["model"].get("attention_backend", "eager"))
    prepare_model_for_expected_attention(model)
    eps = cfg["oracle"].get("expected_attention_epsilon", 2e-2)
    ea_sum = ExpectedAttentionImportance(aggregation="sum", epsilon=eps)
    ea_max = ExpectedAttentionImportance(aggregation="max", epsilon=eps)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_root, exist_ok=True)
    git_commit = _git_commit()

    docs = manifest["documents"]
    if cfg.get("dry_run_docs"):
        docs = docs[: cfg["dry_run_docs"]]

    captured = []
    for doc in docs:
        text = open(doc["text_path"], encoding="utf-8").read()
        assert sha256_text(text) == doc["text_sha256"], doc["document_id"]
        flat, seq = capture_doc(model, tok, text, layers, heads, ea_sum, ea_max,
                                doc["target_tokens"], chunk, oq, ofw)
        cap_dir = os.path.join(out_root, "captures", doc["document_id"])
        os.makedirs(cap_dir, exist_ok=True)
        tensor_path = os.path.join(cap_dir, "g1.safetensors")
        save_file(flat, tensor_path)
        meta = {
            "document_id": doc["document_id"], "domain": doc["domain"],
            "stratum": doc["stratum"], "split": doc["split"], "actual_token_count": seq,
            "layers": layers, "kv_heads": heads,
            "oracle": "LU-KV Eq.4: max_{k>j} A[k,j] * ||v_j W_O^(h)||; future=remaining-prefill; "
                      "sum primary, max diagnostic; no sink padding",
            "oracle_future_window": ofw,
            "expected_attention": "ExpectedAttentionPress(epsilon=%s) heuristic; sum/max" % eps,
            "attn_implementation": cfg["model"].get("attention_backend", "eager"),
            "dtype": "bfloat16", "analysis_dtype": "float32",
            "tensor_sha256": sha256_file(tensor_path),
            "token_ids_sha256": sha256_tensor(flat["token_ids"]),
            "git_commit": git_commit, "config_hash": config_hash,
        }
        json.dump(meta, open(os.path.join(cap_dir, "metadata.json"), "w"), indent=2)
        captured.append({"document_id": doc["document_id"], "split": doc["split"],
                         "stratum": doc["stratum"], "domain": doc["domain"],
                         "actual_token_count": seq, "dir": cap_dir,
                         "tensor_sha256": meta["tensor_sha256"]})
        print(f"  captured {doc['document_id']} ({doc['split']}, {seq} tok)")

    provenance = {
        "run_id": run_id, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_hash": config_hash, "data_manifest": cfg["data"]["manifest"],
        "data_manifest_hash": manifest_hash, "git_commit": git_commit,
        "model_id": cfg["model"]["id"], "model_revision": resolved_revision(model),
        "attn_implementation": cfg["model"].get("attention_backend", "eager"),
        "transformers": transformers.__version__,
        "expected_attention_epsilon": eps, "oracle_future_window": ofw,
        "n_documents": len(captured),
    }
    json.dump(provenance, open(os.path.join(out_root, "provenance.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "captured": captured},
              open(os.path.join(out_root, "summary.json"), "w"), indent=2)
    print(f"G1 capture -> {out_root}  ({len(captured)} docs)")
    return provenance


def main():
    ap = argparse.ArgumentParser(description="G1 capture (keys + true oracle + expected-attention).")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
