"""G1 decode-oracle capture over standard LongBench examples (amendment
docs/AMENDMENT_G1_longbench.md).

Each example = one official context-question unit. The full official prompt is run
through the model, but grouping candidates + oracle importance are the frozen
CONTEXT token span only (instruction/question/answer-cue/generated tokens
excluded). Environment is pinned to the exact model/tokenizer revision; the run
aborts on a dirty tree, revision mismatch, template/token-hash mismatch, or a
non-validation split. Eval and eval_v2 are never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone

import numpy as np
import torch
import transformers
import yaml
from safetensors.torch import save_file
from transformers import AutoTokenizer

from ..longbench.prompts import prompt_token_spans, PROMPT_TEMPLATE_SHA256
from ..utils.hashing import sha256_file, sha256_json, sha256_text, sha256_tensor
from ..utils.provenance import require_clean_tree, git_stamp
from ..utils.seeds import seed_everything
from .decode_oracle import decode_oracle_example


def _sha_ids(ids):
    return __import__("hashlib").sha256(np.array(ids, dtype=np.int64).tobytes()).hexdigest()


def run(config_path: str) -> dict:
    cfg = yaml.safe_load(open(config_path))
    config_hash = sha256_json(cfg)
    seed_everything(cfg.get("seed", 0))
    allow_dirty = cfg.get("allow_dirty", False)
    require_clean_tree(allow_dirty)
    stamp = git_stamp(allow_dirty)

    manifest = json.load(open(cfg["data"]["manifest"]))
    manifest_hash = sha256_file(cfg["data"]["manifest"])
    model_id = cfg["model"]["id"]
    model_rev = cfg["model"]["revision"]

    # --- pinned-environment + manifest guards (reviewer #4/#5) ---
    assert cfg["data"]["split"] == "validation", "canonical G1 capture is validation-only"
    assert manifest["split"] == "validation"
    assert manifest["model_revision"] == model_rev, "manifest model revision != config"
    assert manifest["tokenizer_revision"] == model_rev, "manifest tokenizer revision != config"
    assert manifest["prompt_template_sha256"] == PROMPT_TEMPLATE_SHA256, "prompt-template hash mismatch"

    layers, heads = cfg["capture"]["layers"], cfg["capture"]["kv_heads"]
    chunk = cfg["capture"].get("attn_chunk_size", 2048)
    kmax = cfg["oracle"].get("max_new_tokens", 64)
    temp = cfg["oracle"].get("temperature", 0.7)
    dtype = torch.bfloat16 if cfg["model"]["dtype"] == "bfloat16" else torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, revision=model_rev)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=model_rev, torch_dtype=dtype,
        attn_implementation=cfg["model"].get("attention_backend", "eager")).to("cuda").eval()
    # REAL revision check (reviewer #1): fail on mismatch; if transformers does not
    # expose the resolved commit, the pinned revision= arg + token-ID hashes stand.
    resolved_model_rev = getattr(model.config, "_commit_hash", None)
    if resolved_model_rev is not None and resolved_model_rev != model_rev:
        raise RuntimeError(f"Resolved model revision {resolved_model_rev} != pinned {model_rev}")
    resolved_tok_rev = getattr(tok, "_commit_hash", None) or getattr(getattr(tok, "init_kwargs", {}), "get", lambda *_: None)("revision")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = os.path.join(cfg["output_dir"], run_id)
    os.makedirs(out_root, exist_ok=True)

    docs = [d for d in manifest["documents"] if d["split"] == "validation"]
    if cfg.get("dry_run_docs"):
        docs = docs[: cfg["dry_run_docs"]]

    captured = []
    for doc in docs:
        ex = json.load(open(doc["local_example_path"]))
        # verify frozen example content (context, question, ANSWERS — reviewer #3)
        assert sha256_text(ex["context"]) == doc["context_sha256"], doc["document_id"]
        assert sha256_text(ex["input"]) == doc["question_sha256"], doc["document_id"]
        assert sha256_text(json.dumps(ex["answers"], sort_keys=True)) == doc["answers_sha256"], \
            f"answers hash mismatch {doc['document_id']}"
        sp = prompt_token_spans(tok, doc["dataset"], ex["context"], ex["input"])
        assert sp["prompt_template_sha256"] == doc["prompt_template_sha256"]
        assert _sha_ids(sp["input_ids"]) == doc["example_token_ids_sha256"], \
            f"example token-id hash mismatch {doc['document_id']}"
        assert sp["context_token_start"] == doc["context_token_start"]
        assert sp["context_token_end"] == doc["context_token_end"]

        prompt_ids = torch.tensor([sp["input_ids"]], device="cuda")
        cs, ce = sp["context_token_start"], sp["context_token_end"]
        ex_seed = int(__import__("hashlib").sha256(doc["document_id"].encode()).hexdigest()[:8], 16)
        keys, osum, omax, generated, n_ctx = decode_oracle_example(
            model, tok, prompt_ids, cs, ce, layers, heads,
            max_new_tokens=kmax, temperature=temp, chunk=chunk, seed=ex_seed)

        flat = {}
        for l in layers:
            for h in heads:
                flat[f"layer_{l:02d}/head_{h:02d}/post_rope"] = keys[(l, h)].contiguous()
                flat[f"layer_{l:02d}/head_{h:02d}/oracle_sum"] = osum[(l, h)].contiguous()
                flat[f"layer_{l:02d}/head_{h:02d}/oracle_max"] = omax[(l, h)].contiguous()
        flat["context_position_ids"] = torch.arange(n_ctx, dtype=torch.int64)
        flat["context_token_ids"] = torch.tensor(sp["input_ids"][cs:ce + 1], dtype=torch.int64)

        cap_dir = os.path.join(out_root, "captures", doc["document_id"])
        os.makedirs(cap_dir, exist_ok=True)
        tpath = os.path.join(cap_dir, "g1.safetensors")
        save_file(flat, tpath)
        json.dump({"document_id": doc["document_id"], "generated": generated,
                   "reference_answers": ex["answers"]}, open(os.path.join(cap_dir, "generated.json"), "w"))
        meta = {
            "document_id": doc["document_id"], "dataset": doc["dataset"], "example_id": doc["example_id"],
            "stratum": doc["stratum"], "split": "validation", "n_context_tokens": n_ctx,
            "context_token_start": cs, "context_token_end": ce,
            "prompt_token_count": doc["prompt_token_count"], "layers": layers, "kv_heads": heads,
            "oracle": "LU-KV DECODE oracle over CONTEXT SPAN: up to %d generated tokens; oracle = max over "
                      "the recorded single-token (q_len==1) decode-query forwards of "
                      "A[t,h,j]*norm||v_j W_O^(h)||; sum primary, max diagnostic; no sink padding" % kmax,
            "grouping_scope": "context_span_only (instruction/question/answer-cue/generated excluded)",
            "k_max": kmax, "temperature": temp, "num_generated_tokens": generated["num_generated_tokens"],
            "recorded_decode_queries": generated["recorded_decode_queries"],
            "attn_implementation": cfg["model"].get("attention_backend", "eager"),
            "model_id": model_id, "model_revision": model_rev,
            "dtype": "bfloat16", "analysis_dtype": "float32",
            "tensor_sha256": sha256_file(tpath),
            "context_token_ids_sha256": sha256_tensor(flat["context_token_ids"]),
            "config_hash": config_hash, **stamp,
        }
        json.dump(meta, open(os.path.join(cap_dir, "metadata.json"), "w"), indent=2)
        captured.append({"document_id": doc["document_id"], "dataset": doc["dataset"],
                         "split": "validation", "stratum": doc["stratum"],
                         "n_context_tokens": n_ctx, "dir": cap_dir, "tensor_sha256": meta["tensor_sha256"]})
        print(f"  captured {doc['document_id']} ({doc['stratum']}, ctx {n_ctx} tok, "
              f"gen {generated['num_generated_tokens']}, decode_q {generated['recorded_decode_queries']})")

    provenance = {
        "run_id": run_id, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_hash": config_hash, "data_manifest": cfg["data"]["manifest"],
        "data_manifest_hash": manifest_hash, "source_dataset": manifest["dataset"],
        "source_dataset_revision": manifest["source_dataset_revision"],
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "model_id": model_id, "model_revision": model_rev,
        "resolved_model_revision": resolved_model_rev, "resolved_tokenizer_revision": resolved_tok_rev,
        "attn_implementation": cfg["model"].get("attention_backend", "eager"),
        "transformers": transformers.__version__, "oracle": "decode_longbench", "k_max": kmax,
        "temperature": temp, "n_documents": len(captured), **stamp,
    }
    json.dump(provenance, open(os.path.join(out_root, "provenance.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "captured": captured}, open(os.path.join(out_root, "summary.json"), "w"), indent=2)
    print(f"G1 LongBench decode-oracle capture -> {out_root}  ({len(captured)} examples)")
    return provenance


def main():
    ap = argparse.ArgumentParser(description="G1 LongBench decode-oracle capture.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
