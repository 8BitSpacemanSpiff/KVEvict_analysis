"""Phase E — cross-layer residual-stream stability capture (validation-only).

Instruments a single model forward with READ-ONLY forward hooks. The residual stream
entering block l equals the output of block l-1 (h_in[0] = embedding output), so we
hook the embedding + every decoder layer, capture each block output, and reduce it to
per-token FP32 scalars immediately — never saving full hidden-state tensors
(output_hidden_states is NOT used). Hooks never mutate/replace/detach the model path.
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
from transformers import AutoTokenizer, AutoModelForCausalLM

from ..longbench.prompts import prompt_token_spans, PROMPT_TEMPLATE_SHA256
from ..utils.hashing import sha256_file, sha256_json, sha256_text, sha256_tensor
from ..utils.provenance import require_clean_tree, git_stamp
from .eager_chunked import chunked_eager

EPS = 1e-6


class ResidualStabilityCapturer:
    """Stateful forward-hook target. Reduces each block's residual stream (context span,
    FP32) to per-token scalars, accumulating path metrics online."""

    def __init__(self, cs: int, ce: int, eps: float = EPS):
        self.cs, self.ce, self.eps = cs, ce, eps
        self.prev = None          # h_out[l-1] == h_in[l]  (context span, fp32, on GPU)
        self.initial = None       # h_in[0] (embedding output)
        self.rows = {k: [] for k in ("input_norm", "output_norm", "absolute_update",
                                     "relative_update", "direction_change", "update_to_output_ratio")}
        self.cumpath = None
        self.sum_input_norm = None

    def __call__(self, module, inp, out):
        h = (out[0] if isinstance(out, tuple) else out)          # [1, seq, hidden]
        h = h[0, self.cs:self.ce + 1].float()                    # [n_ctx, hidden] context span, FP32
        if self.prev is None:                                    # embedding output = h_in[0]
            self.initial = h.clone()
            self.prev = h
            self.cumpath = torch.zeros(h.shape[0], device=h.device)
            self.sum_input_norm = torch.zeros(h.shape[0], device=h.device)
            return None                                          # never modify the output
        h_in, h_out = self.prev, h
        in_n = h_in.norm(dim=-1); out_n = h_out.norm(dim=-1)
        diff = h_out - h_in; abs_u = diff.norm(dim=-1)
        cos = (h_in * h_out).sum(-1) / (in_n * out_n + self.eps)
        self.rows["input_norm"].append(in_n.cpu())
        self.rows["output_norm"].append(out_n.cpu())
        self.rows["absolute_update"].append(abs_u.cpu())
        self.rows["relative_update"].append((abs_u / (in_n + self.eps)).cpu())
        self.rows["direction_change"].append((1.0 - cos).cpu())
        self.rows["update_to_output_ratio"].append((abs_u / (out_n + self.eps)).cpu())
        self.cumpath += abs_u
        self.sum_input_norm += in_n
        self.prev = h
        return None

    def finalize(self) -> dict:
        h_final = self.prev
        net = (h_final - self.initial).norm(dim=-1)
        out = {k: torch.stack(v).to(torch.float32) for k, v in self.rows.items()}   # [n_layers, n_ctx]
        out["cumulative_path_length"] = self.cumpath.to(torch.float32).cpu()
        out["normalized_path_length"] = (self.cumpath / (self.sum_input_norm + self.eps)).to(torch.float32).cpu()
        out["net_displacement"] = net.to(torch.float32).cpu()
        out["relative_net_displacement"] = (net / (self.initial.norm(dim=-1) + self.eps)).to(torch.float32).cpu()
        out["path_efficiency"] = (net / (self.cumpath + self.eps)).to(torch.float32).cpu()
        return out


def _register(model, capturer):
    handles = [model.model.embed_tokens.register_forward_hook(capturer)]
    for layer in model.model.layers:
        handles.append(layer.register_forward_hook(capturer))
    return handles


def forward_scalars(model, prompt_ids, cs, ce, chunk=2048):
    """One instrumented forward -> (scalar dict, logits). Read-only hooks; attention runs
    under `chunked_eager` (bit-identical to full eager, bounded memory for long prompts)."""
    cap = ResidualStabilityCapturer(cs, ce)
    handles = _register(model, cap)
    try:
        with torch.inference_mode(), chunked_eager(chunk):
            logits = model(prompt_ids).logits
    finally:
        for h in handles:
            h.remove()
    return cap.finalize(), logits


def smoke_noninterference(model, prompt_ids, cs, ce, tol=0.0, chunk=2048):
    """Compare instrumented vs uninstrumented logits (must be identical: read-only hooks)."""
    with torch.inference_mode(), chunked_eager(chunk):
        base = model(prompt_ids).logits
    _, instr = forward_scalars(model, prompt_ids, cs, ce, chunk)
    max_abs = (instr.float() - base.float()).abs().max().item()
    return {"logits_max_abs_diff": max_abs, "identical": max_abs <= tol}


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
    attn = cfg["model"].get("attention_backend", "eager")

    tok = AutoTokenizer.from_pretrained(model_id, revision=model_rev)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=model_rev, torch_dtype=dtype, attn_implementation=attn).to("cuda").eval()
    resolved = getattr(model.config, "_commit_hash", None)
    if resolved is not None and resolved != model_rev:
        raise RuntimeError(f"resolved model revision {resolved} != pinned {model_rev}")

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
        assert sp["prompt_template_sha256"] == doc["prompt_template_sha256"]
        assert sp["context_token_start"] == doc["context_token_start"]
        assert sp["context_token_end"] == doc["context_token_end"]
        cs, ce = sp["context_token_start"], sp["context_token_end"]
        prompt_ids = torch.tensor([sp["input_ids"]], device="cuda")
        scalars, _ = forward_scalars(model, prompt_ids, cs, ce, cfg["capture"].get("attn_chunk_size", 2048))

        n_ctx = ce - cs + 1
        ctx_ids = torch.tensor(sp["input_ids"][cs:ce + 1], dtype=torch.int64)
        for k, v in scalars.items():
            if not torch.isfinite(v).all():
                raise RuntimeError(f"non-finite scalar {k} in {doc['document_id']}")
        flat = dict(scalars)
        flat["layer_ids"] = torch.arange(len(model.model.layers), dtype=torch.int64)
        flat["token_positions"] = torch.arange(n_ctx, dtype=torch.int64)
        flat["context_token_ids"] = ctx_ids
        cap_dir = os.path.join(out_root, "captures", doc["document_id"])
        os.makedirs(cap_dir, exist_ok=True)
        tpath = os.path.join(cap_dir, "stability.safetensors")
        save_file(flat, tpath)
        meta = {
            "document_id": doc["document_id"], "dataset": doc["dataset"], "example_id": doc["example_id"],
            "stratum": doc["stratum"], "split": "validation", "n_context_tokens": int(n_ctx),
            "context_token_start": cs, "context_token_end": ce, "n_layers": len(model.model.layers),
            "attn_implementation": attn, "model_id": model_id, "model_revision": model_rev,
            "dtype": cfg["model"]["dtype"], "analysis_dtype": "float32",
            "transformers": transformers.__version__, "tensor_sha256": sha256_file(tpath),
            "context_token_ids_sha256": sha256_tensor(ctx_ids), "config_hash": config_hash, **stamp,
        }
        json.dump(meta, open(os.path.join(cap_dir, "metadata.json"), "w"), indent=2)
        captured.append({"document_id": doc["document_id"], "dataset": doc["dataset"],
                         "split": "validation", "stratum": doc["stratum"], "dir": cap_dir,
                         "n_context_tokens": int(n_ctx), "tensor_sha256": meta["tensor_sha256"]})
        print(f"  captured {doc['document_id']} ({doc['stratum']}, ctx {n_ctx} tok)")

    provenance = {
        "run_id": run_id, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_hash": config_hash, "data_manifest": cfg["data"]["manifest"],
        "source_dataset": manifest["dataset"], "source_dataset_revision": manifest["source_dataset_revision"],
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256, "model_id": model_id, "model_revision": model_rev,
        "attn_implementation": attn, "transformers": transformers.__version__,
        "capture": "cross_layer_residual_stability", "n_documents": len(captured), **stamp,
    }
    json.dump(provenance, open(os.path.join(out_root, "provenance.json"), "w"), indent=2)
    json.dump({"run_id": run_id, "captured": captured}, open(os.path.join(out_root, "summary.json"), "w"), indent=2)
    print(f"Phase E residual-stability capture -> {out_root} ({len(captured)} examples)")
    return provenance


def main():
    ap = argparse.ArgumentParser(description="Phase E residual-stream stability capture.")
    ap.add_argument("--config", required=True)
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
