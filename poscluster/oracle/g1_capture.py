"""G1 decode-oracle capture (protocol §3.3–§3.4, matching official LU-KV).

Per held-out document: capture context post-RoPE keys (grouping) BEFORE any
question, then compute the decode-based LU-KV oracle importance over the doc's
frozen questions (K_max=64 decode tokens each; oracle_sum primary / oracle_max
diagnostic). Generated token ids + seeds are saved for reproducibility.

The earlier remaining-prefill projected-attention run is retained separately as a
supplementary diagnostic (see docs/G1_VALIDATION_FINDING.md); it is NOT the LU-KV
oracle.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone

import torch
import transformers
import yaml
from safetensors.torch import save_file

from ..capture.llama_capture import load_model_and_tokenizer, resolved_revision
from ..utils.hashing import sha256_file, sha256_json, sha256_text, sha256_tensor
from ..utils.seeds import seed_everything
from .decode_oracle import decode_oracle_document


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    config_hash = sha256_json(cfg)
    seed_everything(cfg.get("seed", 0))
    from ..utils.provenance import require_clean_tree, git_stamp
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty)          # canonical runs must be from a clean tree (reviewer #4)
    stamp = git_stamp(allow_dirty)

    manifest = json.load(open(cfg["data"]["manifest"]))
    manifest_hash = sha256_file(cfg["data"]["manifest"])
    questions_manifest = json.load(open(cfg["data"]["questions"]))
    questions_hash = sha256_file(cfg["data"]["questions"])
    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    chunk = cfg["capture"].get("attn_chunk_size", 2048)
    kmax = cfg["oracle"].get("max_new_tokens", 64)
    temp = cfg["oracle"].get("temperature", 0.7)
    dtype = torch.bfloat16 if cfg["model"]["dtype"] == "bfloat16" else torch.float32

    # validate the question manifest BEFORE loading the model (reviewer #2) — fail
    # fast, before any GPU time. Uses the tokenizer only.
    from transformers import AutoTokenizer
    from .question_validator import validate_questions_manifest
    tok = AutoTokenizer.from_pretrained(cfg["model"]["id"])
    validate_questions_manifest(questions_manifest, manifest, tok, cfg["model"]["id"],
                                split=cfg["data"]["split"])

    model, tok = load_model_and_tokenizer(
        cfg["model"]["id"], dtype=dtype, device="cuda",
        attn_implementation=cfg["model"].get("attention_backend", "eager"))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_root, exist_ok=True)
    git_commit = _git_commit()

    # split filter: capture EXACTLY the requested split (reviewer #3)
    split = cfg["data"]["split"]
    docs = [d for d in manifest["documents"] if d.get("split") == split]
    assert split == "validation", f"canonical G1 capture is validation-only; got split={split!r}"
    assert docs, "no documents for split=validation"
    assert all(d["split"] == "validation" for d in docs)
    expected_n = cfg["data"].get("expected_n_docs")
    if expected_n is not None:
        assert len(docs) == expected_n, f"expected {expected_n} validation docs, got {len(docs)}"
    if cfg.get("dry_run_docs"):
        docs = docs[: cfg["dry_run_docs"]]

    captured = []
    for doc in docs:
        text = open(doc["text_path"], encoding="utf-8").read()
        assert sha256_text(text) == doc["text_sha256"], doc["document_id"]
        context_ids = tok(text, return_tensors="pt", truncation=True,
                          max_length=doc["target_tokens"])["input_ids"].to(model.device)
        # assert the frozen context token-ID hash (reviewer: verify tokenized input)
        ctx_ids_cpu = context_ids[0].detach().to("cpu").to(torch.int64)
        assert sha256_tensor(ctx_ids_cpu) == doc["token_ids_sha256"], \
            f"context token_ids hash mismatch for {doc['document_id']}"
        # (question approval + evidence-span integrity already enforced up-front by
        # validate_questions_manifest before the model was loaded — reviewer #2)
        questions = questions_manifest["documents"][doc["document_id"]]
        keys, osum, omax, generated, ctx_len = decode_oracle_document(
            model, tok, context_ids, questions, layers, heads,
            max_new_tokens=kmax, temperature=temp, chunk=chunk)

        # per-question oracle vectors kept separate (select-then-average, reviewer #1)
        flat = {}
        n_q = osum[(layers[0], heads[0])].shape[0]
        for l in layers:
            for h in heads:
                flat[f"layer_{l:02d}/head_{h:02d}/post_rope"] = keys[(l, h)].contiguous()
                flat[f"layer_{l:02d}/head_{h:02d}/oracle_sum_perq"] = osum[(l, h)].contiguous()  # [n_q, ctx]
                flat[f"layer_{l:02d}/head_{h:02d}/oracle_max_perq"] = omax[(l, h)].contiguous()
        flat["position_ids"] = torch.arange(ctx_len, dtype=torch.int64)
        flat["token_ids"] = context_ids[0].detach().to("cpu").to(torch.int64)

        cap_dir = os.path.join(out_root, "captures", doc["document_id"])
        os.makedirs(cap_dir, exist_ok=True)
        tensor_path = os.path.join(cap_dir, "g1.safetensors")
        save_file(flat, tensor_path)
        json.dump({"document_id": doc["document_id"], "generated": generated},
                  open(os.path.join(cap_dir, "generated.json"), "w"))
        meta = {
            "document_id": doc["document_id"], "domain": doc["domain"],
            "stratum": doc["stratum"], "split": doc["split"], "actual_token_count": ctx_len,
            "layers": layers, "kv_heads": heads,
            "oracle": "LU-KV DECODE oracle: up to %d generated tokens; oracle = max over the "
                      "recorded single-token (q_len==1) decode queries of A[t,h,j]*norm||v_j W_O^(h)||; "
                      "%d frozen questions/doc; sum primary, max diagnostic; no sink padding" % (kmax, len(questions)),
            "k_max": kmax, "temperature": temp, "n_questions": len(questions), "n_q_stored": n_q,
            "per_question_vectors": True, "generation": "model.generate(do_sample,temp,max_new_tokens)",
            "attn_implementation": cfg["model"].get("attention_backend", "eager"),
            "dtype": "bfloat16", "analysis_dtype": "float32",
            "tensor_sha256": sha256_file(tensor_path),
            "token_ids_sha256": sha256_tensor(flat["token_ids"]),
            "config_hash": config_hash, **stamp,
        }
        json.dump(meta, open(os.path.join(cap_dir, "metadata.json"), "w"), indent=2)
        captured.append({"document_id": doc["document_id"], "split": doc["split"],
                         "stratum": doc["stratum"], "domain": doc["domain"],
                         "actual_token_count": ctx_len, "dir": cap_dir,
                         "tensor_sha256": meta["tensor_sha256"]})
        print(f"  captured {doc['document_id']} ({doc['split']}, {ctx_len} tok, {len(questions)}q)")

    provenance = {
        "run_id": run_id, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_hash": config_hash, "data_manifest": cfg["data"]["manifest"],
        "data_manifest_hash": manifest_hash, "questions_manifest": cfg["data"]["questions"],
        "questions_manifest_hash": questions_hash,
        "model_id": cfg["model"]["id"], "model_revision": resolved_revision(model),
        "attn_implementation": cfg["model"].get("attention_backend", "eager"),
        "transformers": transformers.__version__, "oracle": "decode", "k_max": kmax,
        "temperature": temp, "n_documents": len(captured),
        "generation": "model.generate", "per_question_vectors": True, **stamp,
    }
    json.dump(provenance, open(os.path.join(out_root, "provenance.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "captured": captured},
              open(os.path.join(out_root, "summary.json"), "w"), indent=2)
    print(f"G1 decode-oracle capture -> {out_root}  ({len(captured)} docs)")
    return provenance


def main():
    ap = argparse.ArgumentParser(description="G1 decode-oracle capture.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
